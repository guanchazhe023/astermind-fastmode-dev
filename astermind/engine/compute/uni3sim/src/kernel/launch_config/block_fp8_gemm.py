"""Shared contract of block-FP8 dense GEMM launches.

Lowering declares ``weight_quantization`` for a dense projection whose model
checkpoint stores 128x128 block-scaled e4m3 weights with dynamic 1x128
activation groups; a hardware launch package that owns a block-FP8 selector
routes the linear to it and emits one of the algorithms below; the GEMM
predictor prices those algorithms with its block-FP8 template.  Only names
and static source facts live here.
"""

from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import ceil_div


BLOCK_FP8_WEIGHT_QUANTIZATION = "fp8_e4m3_block128x128_act1x128_dynamic"

# FlashInfer/TensorRT-LLM ``fp8_gemm_run`` (vLLM 0.24, M < 32): the call
# launches ``scale_1x128_kernel<<<num_sms * 8, 256>>>`` before the swap-AB
# DeepGEMM kernel.
TRTLLM_SWAP_AB_ALGORITHM = "trtllm_fp8_blockscale_swapab_gemm"
TRTLLM_SCALE_1X128_CTAS_PER_SM = 8
TRTLLM_SCALE_1X128_THREADS = 256
# Dense BF16/E4M3/FP32 scale_1x128_kernel, 0 shared. H200 vLLM 0.24
# WP12 launch records report 28 registers. Independently reproduced with
# vLLM 0.30's FlashInfer 0.6.18.post1 fp8_blockscale_gemm_kernel.cuh
# (PyPI wheel): compile div_up and find_max_elem_in_warp with the dense
# specialization for sm_90a, nvcc 12.1 -O3 --expt-relaxed-constexpr.
# This describes the selected template, not a v0.30 provider observation.
TRTLLM_SCALE_1X128_REGISTERS_PER_THREAD = 28
# DeepGEMM ``fp8_gemm_nt`` -> ``sm90_fp8_gemm_1d2d_impl`` (vLLM 0.24, M >= 32).
DEEPGEMM_1D2D_ALGORITHM = "deepgemm_sm90_fp8_gemm_1d2d"
MXFP8_MARLIN_SOURCE_ALGORITHM = "vllm030_sm90_marlin_mxfp8_w8a16"
MXFP8_MARLIN_ALGORITHM = "marlin_mxfp8_group32_gemm"

# DeepSeek-V4 wo_a FP8 einsum (vLLM 0.30.0 deepseek_v4/nvidia/ops/o_proj.py
# ``deep_gemm_fp8_o_proj``): ``fp8_einsum("bhr,hdr->bhd")`` over the TP-local
# o_groups with the SM90 recipe ``(1, 128, 128)`` (block-row FP32 scales;
# o_proj.py:13-26).  Same DeepGEMM SM90 block-scaled kernel family as the
# dense 1D2D linear, batched over the groups; the fused inverse-RoPE +
# 1x128 activation quantisation is a separate kernel
# (``fused_inv_rope_fp8_quant``), so no in-call scale kernel is charged.
DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM = "deepgemm_sm90_fp8_einsum_batched"

# All these source templates store BF16 C, irrespective of the FP8 operand
# packing. Selector, KernelSpec and predictor share this physical family.
BLOCK_FP8_GEMM_ALGORITHMS = frozenset({
    TRTLLM_SWAP_AB_ALGORITHM, DEEPGEMM_1D2D_ALGORITHM,
    DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM,
})


def block_fp8_cluster_parameters(config):
    """Retain the source-selected multicast axis in GEMM coordinates."""
    if config.cluster == 1:
        return {}
    return {"operand_transport_tma": 1,
            "cluster_output_m_tiles": 1 if config.multicast_on_a else config.cluster,
            "cluster_output_n_tiles": config.cluster if config.multicast_on_a else 1}


# vLLM 0.24 ``per_token_group_quant_fp8`` -> ``per_token_group_quant_8bit``
# (csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu): the
# separate dynamic 1x128 activation quantiser in front of the DeepGEMM 1d2d
# linear and of both fused-MoE GEMMs.  One CTA quantises ``groups_per_block``
# groups (the largest of 16/8/4/2/1 dividing the group count), 16 threads per
# group; grid = groups / groups_per_block.
PER_TOKEN_GROUP_QUANT_ALGORITHM = "vllm_per_token_group_quant_8bit"
VLLM027_EXPERT_QUANT = "vllm_0_27_1_sm90_group128_cuda_ue8m0_row_major"
VLLM027_GROUP_CUDA = "vllm_0_27_1_sm90_group128_cuda_ue8m0_column_major"
VLLM027_GROUP_TRITON = "vllm_0_27_1_sm90_group128_triton_ue8m0_column_major"


def group_quant_cuda_geometry(rows, groups_per_row, group_size, element_bytes):
    """per_token_group_quant_8bit's unconditional non-autotuned host rule."""
    groups = rows * groups_per_row
    policy = (rows + rows % 2) * groups_per_row
    per_block = next(size for size in (16, 8, 4, 2, 1) if policy % size == 0)
    return ceil_div(groups, per_block), 16 * per_block, per_block * group_size * element_bytes, per_block


def expert_group128_quant_launch(rows, columns, group, dtype, *, fused, ue8m0):
    """Row-major vLLM 0.30 expert quantization, including its real tail policy."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig

    if group != 128 or columns % group:
        raise NotImplementedError("source FP8 group quantization requires complete 128-value groups")
    groups_per_row = columns // group
    if fused:
        if ue8m0 or rows >= 2**31 or groups_per_row > 65535:
            raise NotImplementedError("fused SiLU quantization requires FP32 scales and CUDA grid bounds")
        # fused_silu_mul_block_quant.cu launches one 128-thread block per group.
        return LaunchConfig(f"vllm_0_30_sm90_silu_mul_group128_fp8_quant_{dtype}",
            (rows, groups_per_row, 1), (group, 1, 1), parameters={"dynamic_shared_bytes": 0.0},
            execution_variant="fp8_group_quant")
    groups = rows * groups_per_row
    if groups >= 2**31:
        raise NotImplementedError("CUDA source num_groups must fit its signed-int host parameter")
    grid, threads, shared, slots = group_quant_cuda_geometry(rows, groups_per_row, group, 2)
    bounds = "bounds" if groups % slots else "full"
    scale = "ue8m0" if ue8m0 else "fp32"
    return LaunchConfig(f"vllm_0_30_sm90_group128_fp8_quant_{dtype}_{scale}_g{slots}_{bounds}_pdl",
        (grid, 1, 1), (threads, 1, 1), parameters={"dynamic_shared_bytes": float(shared)},
        execution_variant="fp8_group_quant")


def expert_group128_quant_gap(kernel):
    """Check the concrete implementation without inferring a new scale or fusion choice."""
    shape, launch = kernel.shape, kernel.launch
    if "rows" not in shape or "columns" not in shape:
        return "FP8 expert quantization requires its row and column extents"
    rows, columns = shape["rows"], shape["columns"]
    if kernel.dtype not in ("bf16", "fp16") or rows * columns != shape["element_count"]:
        return "FP8 expert quantization requires complete 16-bit source rows"
    try:
        expected = expert_group128_quant_launch(rows, columns, kernel.attributes["group_size"], kernel.dtype,
            fused=launch.algorithm.startswith("vllm_0_30_sm90_silu_mul_group128_fp8_quant_"),
            ue8m0="_ue8m0_" in launch.algorithm)
    except NotImplementedError as error:
        return str(error)
    if launch != expected:
        return "FP8 expert quantization disagrees with its row policy, type, bounds or staging"
    return None


def is_full_group128_quant_launch(launch):
    """Only the vLLM 0.30 full-CTA binary binds the reduction program."""
    return (launch is not None and launch.algorithm == PER_TOKEN_GROUP_QUANT_ALGORITHM
            and "source_bound_block_reduction" in launch.parameters)


def is_deepgemm_group128_quant_launch(launch, shape):
    """Row-aware producers of column-major FP32 activation scales."""
    return (launch is not None and "rows" in shape and "columns" in shape
            and (launch.algorithm in (VLLM027_GROUP_CUDA, VLLM027_GROUP_TRITON,
                                      "vllm_0_30_sm90_deepgemm_group128_cuda_reference")
                 or is_full_group128_quant_launch(launch)))


# vLLM 0.24 FP8 block-128 Triton fused MoE (``fused_experts_impl``): both
# GEMM inputs (the hidden states before W1, the activated intermediate before
# W2) go through ``moe_kernel_quantize_input`` -> ``per_token_group_quant_fp8``.
FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX = "vllm_triton_fused_moe_fp8_block128"
# SGLang 0.5.12 invoke_fused_moe_kernel also quantises each GEMM input with
# sglang_per_token_group_quant_fp8 (the per_token_group_quant_8bit kernel).
SGLANG_FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX = (
    "sglang_triton_fused_moe_fp8_block128")
PER_TOKEN_GROUP_QUANT_GROUP_SIZE = 128
PER_TOKEN_GROUP_QUANT_THREADS_PER_GROUP = 16


def per_token_group_quant_geometry(element_count: int) -> tuple[int, int]:
    """Return (CTAs, threads per CTA) of one ``per_token_group_quant_8bit``."""

    if (isinstance(element_count, bool) or not isinstance(element_count, int)
            or element_count <= 0
            or element_count % PER_TOKEN_GROUP_QUANT_GROUP_SIZE):
        raise ValueError(
            "per_token_group_quant needs a positive whole number of groups")
    groups = element_count // PER_TOKEN_GROUP_QUANT_GROUP_SIZE
    groups_per_block = next(
        width for width in (16, 8, 4, 2, 1) if groups % width == 0)
    return (groups // groups_per_block,
            groups_per_block * PER_TOKEN_GROUP_QUANT_THREADS_PER_GROUP)


def trtllm_grouped_tile(shape_m, shape_n, groups, num_sms):
    """FlashInfer's get_best_gemm_config, shared by dense and grouped SM90 GEMM."""
    block_m = 64 if shape_m <= 64 else 128
    def score(block_n):
        blocks = ceil_div(shape_m, block_m) * ceil_div(shape_n, block_n) * groups
        return ceil_div(blocks, num_sms), -((blocks - 1) % num_sms + 1), block_n
    return block_m, min(range(16, 129, 8), key=score)


def trtllm_activation_multicast(rows, columns, tile_columns, groups, num_sms):
    """FlashInfer jit_utils.cuh uses the same rule in logical coordinates for both orders."""
    return 2 if (groups == 1 and rows >= 1024 and columns % (2 * tile_columns) == 0
                 and num_sms % 2 == 0) else 1
