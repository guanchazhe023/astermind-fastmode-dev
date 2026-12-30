"""NVIDIA H20 launch selection for analytical dense and FP8 block GEMMs.

vLLM 0.24.0 prices a DeepSeek-V3 FP8 linear (128x128 e4m3 weight blocks,
dynamic 1x128 activation groups, BF16 output) through
``FlashInferFp8DeepGEMMDynamicBlockScaledKernel``
(``vllm/model_executor/kernels/linear/scaled_mm/flashinfer.py``), which
dispatches on the token count M with ``torch.cond(M < 32, ...)``:

* ``M < 32``: FlashInfer ``fp8_blockscale_gemm`` (TensorRT-LLM
  ``CutlassFp8BlockScaleGemmRunner::gemm`` with BF16 input): one
  ``scale_1x128_kernel<<<num_sms * 8, 256>>>`` activation quantisation
  followed by ``deep_gemm::fp8_gemm_kernel_swapAB`` whose configuration comes
  from ``deep_gemm::jit::get_best_gemm_config(N, M, K, 1, num_sms, false,
  true)`` (``flashinfer/data/csrc/nv_internal/tensorrt_llm/deep_gemm/
  jit_utils.cuh``);
* ``M >= 32``: ``per_token_group_quant_fp8`` (a separate kernel, outside this
  selector) and DeepGEMM ``fp8_gemm_nt`` -> ``sm90_fp8_gemm_1d2d_impl`` whose
  configuration comes from ``get_best_config<SM90ArchSpec>`` (DeepGEMM
  ``891d57b4`` ``csrc/jit_kernels/heuristics/sm90.hpp``, the commit pinned by
  vLLM 0.24.0 ``cmake/external_projects/deepgemm.cmake``).

Both heuristics use static source facts. H20 has no canonical dense
cuBLAS observations. The independent mechanism proxies specified for
this device do not supply runtime launch geometry.
"""

from dataclasses import dataclass
from typing import Mapping, NoReturn, Optional

import numpy as np

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
    block_fp8_cluster_parameters,
    BLOCK_FP8_WEIGHT_QUANTIZATION,
    DEEPGEMM_1D2D_ALGORITHM,
    DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM,
    TRTLLM_SWAP_AB_ALGORITHM,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_workload import (
    analytical_cublas_tiling,
    sm90_ll_bf16_gate_launch as _ll_bf16_gate_launch,
    unquantized_gemm_parameters,
    cublaslt_main_block_threads,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import GpuCtaRasterProgram
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    ceil_div,
    launch_strategy,
    require_dtype,
    require_shape,
    require_variant,
)
# vLLM ``_dynamic_flashinfer_deepgemm_blockscale_gemm_impl``: M < 32 -> swapAB.
_SWAP_AB_M_THRESHOLD = 32
# FlashInfer eligibility (``should_use_flashinfer_for_blockscale_fp8_gemm``).
_N_MULTIPLE = 64
_K_MULTIPLE = 128
_BLOCK_K = 128
# Shared-memory capacity constant hard-coded by both heuristics.
_SM90_SMEM_CAPACITY = 232448
_TMA_THREADS = 128


def select_mxfp8_marlin_source_launches(shape, hardware):
    """vLLM 0.30 marlin.cu, generated BF16/FE4M3/FE8M0 group_blocks=2 kernels."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import MXFP8_MARLIN_SOURCE_ALGORITHM
    b, rows, n, k = require_shape(shape, ("b", "m", "n", "k"))
    if b != 1 or hardware.hardware_id != "nvidia_h20" or k % 32:
        raise ValueError("H20 W8A16 Marlin requires a single group32 projection")
    sms = int(hardware.num_compute_units)
    result = []
    available = hardware.max_smem_per_block_bytes
    while rows:
        # The host caps each M chunk and launches the trailing short chunk separately.
        count = min(rows // 64, 128 if n <= 4096 else 16)
        m = count * 64 if count else rows
        tm = min(64, ceil_div(m, 16) * 16)
        configs = ((128, 128, 256), (64, 128, 128), (128, 64, 128)) if tm == 16 else (
            (64, 256, 256), (64, 128, 128), (128, 64, 128))

        def fits(tk, tn, limit):
            b_shared = 4 * tk * tn
            reduce_shared = tm * (tn + 8) * 2
            shared = (max(b_shared, reduce_shared, min(b_shared, reduce_shared) + 2 * tn)
                + 4 * tm * tk * 2 + 4 * (tk // 32) * tn * 2)
            return k % tk == 0 and n % tn == 0 and shared <= limit

        for tk, tn, threads in configs:
            if fits(tk, tn, available - 512):
                break
        else:
            raise NotImplementedError("no generated SM90 MXFP8 W8A16 tile fits the physical shard")
        if (n // tn) * ceil_div(m, tm) * 4 <= sms and fits(128, 64, available):
            tk, tn, threads = 128, 64, 128
        launch = LaunchConfig(algorithm=MXFP8_MARLIN_SOURCE_ALGORITHM,
            grid=(sms, 1, 1), block=(threads, 1, 1),
            tiling=TilingSpec(tile_shape={"m": 8 if m <= 8 else tm, "n": tn, "k": tk},
                pipeline_depth=4, split_k=1),
            parameters={"compulsory_traffic": 0.0, "weight_tile_rows": 0.0, "mte2_tile_bytes": 0.0,
                "aiv_mixed": 0.0, "n_major_traffic": 0.0, "split_k_partial_bytes_per_element": 0.0,
                "split_k_partial_dram_bytes_per_element": 0.0}, execution_variant="gemm")
        result.append((m, launch))
        rows -= m
    return tuple(result)


@dataclass(frozen=True)
class Fp8BlockGemmConfig:
    """One source-derived FP8 block-scaled GEMM launch (problem coordinates).

    ``tile_m``/``tile_n`` are the token/output-channel extents of one tile in
    GEMM coordinates (for swap-AB the kernel's BLOCK_N covers tokens and its
    BLOCK_M covers output channels).  ``multicast_on_a`` is the DeepGEMM
    ``kIsTMAMulticastOnA`` flag (activation multicast across the cluster).
    """

    algorithm: str
    tile_m: int
    tile_n: int
    stages: int
    cluster: int
    multicast_on_a: bool
    math_threads: int
    smem_bytes: int
    swizzle_cd: int


def _trtllm_swap_ab_smem(stages: int, k: int, block_m: int, block_n: int) -> int:
    smem_d = block_n * block_m * 2
    smem_a_per_stage = block_m * _BLOCK_K
    smem_scales_a = ceil_div(k, _BLOCK_K) * 4
    smem_b_per_stage = block_n * _BLOCK_K
    smem_scales_b = ceil_div(block_n * 4, 128) * 128
    smem_barrier = stages * 8 * 2
    return (smem_d + stages * smem_a_per_stage + stages * smem_scales_b
            + stages * smem_b_per_stage + ceil_div(smem_scales_a, 8) * 8
            + smem_barrier)


def trtllm_swap_ab_config(m: int, n: int, k: int,
                          num_sms: int) -> Fp8BlockGemmConfig:
    """``get_best_gemm_config(N, M, K, 1, num_sms, false, swap_ab=true)``."""

    shape_m, shape_n = n, m  # the heuristic is called with swapped M/N
    block_m = 64 if shape_m <= 64 else 128

    def waves(bm, bn):
        return ceil_div(ceil_div(shape_m, bm) * ceil_div(shape_n, bn), num_sms)

    def last_wave_util(bm, bn):
        util = (ceil_div(shape_m, bm) * ceil_div(shape_n, bn)) % num_sms
        return num_sms if util == 0 else util

    best_m = best_n = 0
    for block_n in range(16, 129, 8):
        if best_m == 0:
            success = True
        elif waves(block_m, block_n) < waves(best_m, best_n):
            success = True
        elif waves(block_m, block_n) == waves(best_m, best_n):
            util = last_wave_util(block_m, block_n)
            best_util = last_wave_util(best_m, best_n)
            success = util > best_util or (
                util == best_util and (
                    block_m > best_m
                    or (block_m == best_m and block_n < best_n)))
        else:
            success = False
        if success:
            best_m, best_n = block_m, block_n
    candidates = (6, 5, 4) if 128 % best_n else (8, 7, 6, 5, 4)
    stages = smem = None
    for candidate in candidates:
        size = _trtllm_swap_ab_smem(candidate, k, best_m, best_n)
        if size <= _SM90_SMEM_CAPACITY:
            stages, smem = candidate, size
            break
    if stages is None:
        raise ValueError(
            f"TRT-LLM swap-AB FP8 GEMM has no legal stage count for K={k}")
    multicast = 1
    if (shape_n >= 1024 and shape_m % (best_m * 2) == 0
            and num_sms % 2 == 0):
        multicast = 2
    return Fp8BlockGemmConfig(
        algorithm=TRTLLM_SWAP_AB_ALGORITHM,
        tile_m=best_n, tile_n=best_m, stages=stages, cluster=multicast,
        multicast_on_a=False,
        math_threads=(best_m // 64) * 128, smem_bytes=smem,
        swizzle_cd=0)


def _swizzle_mode(block_bytes: int) -> int:
    for mode in (128, 64, 32, 16):
        if block_bytes % mode == 0:
            return mode
    raise AssertionError("DeepGEMM swizzle mode is unreachable")


def _align(value: int, alignment: int) -> int:
    return ceil_div(value, alignment) * alignment


def _deepgemm_1d2d_pipeline(k: int, block_m: int, block_n: int):
    smem_cd = _align(block_m * block_n * 2, 1024)
    smem_barriers = 16 * 8 * 2
    smem_a_per_stage = block_m * _BLOCK_K
    smem_b_per_stage = block_n * _BLOCK_K
    smem_sfa_per_stage = _align(block_m * 4, 128)
    use_uniform_sfb = 1 if _BLOCK_K % block_n == 0 else 2
    smem_extra_sfb = _align(ceil_div(k, _BLOCK_K) * 4 * use_uniform_sfb, 8)
    smem_extra = smem_cd + smem_barriers + smem_extra_sfb
    smem_per_stage = smem_a_per_stage + smem_b_per_stage + smem_sfa_per_stage
    stages = min((_SM90_SMEM_CAPACITY - smem_extra) // smem_per_stage, 16)
    return smem_extra + stages * smem_per_stage, stages


def deepgemm_1d2d_config(m: int, n: int, k: int,
                         num_sms: int) -> Fp8BlockGemmConfig:
    """``get_best_config<SM90ArchSpec>`` for a Normal K-major 1D2D GEMM."""

    block_m_candidates = [64, 128]
    if m <= 16:
        block_m_candidates.append(16)
    if m <= 32:
        block_m_candidates.append(32)
    block_m_candidates.append(256)  # BF16 output supports 256
    block_n_candidates = list(range(16, 193, 16))
    candidates = []
    for cluster_m in (1, 2):
        for cluster_n in (1, 2):
            if cluster_m * cluster_n > 2:
                continue
            if num_sms % (cluster_m * cluster_n):
                continue
            for block_m in block_m_candidates:
                for block_n in block_n_candidates:
                    if (block_n > _BLOCK_K
                            and block_n % (block_n - _BLOCK_K) != 0
                            and _BLOCK_K % (block_n - _BLOCK_K) != 0):
                        continue
                    if block_m > 128 and block_n > 128:
                        continue
                    # K-major FP8 A/B swizzle is 128 B for every candidate.
                    _, stages = _deepgemm_1d2d_pipeline(k, block_m, block_n)
                    if stages < 3 or (
                            block_m * block_n < 128 * 192 and stages < 4):
                        continue
                    candidates.append((block_m, block_n, cluster_m, cluster_n))
    if not candidates:
        raise ValueError("DeepGEMM SM90 1D2D has no layout candidate")

    l2_bandwidth_per_cycle = int(min(64.0 * num_sms, 8e6 / 1.3e3))
    l1_bandwidth_per_cycle = 128 * num_sms

    def num_cycles(layout):
        block_m, block_n, cluster_m, cluster_n = layout
        num_blocks = ceil_div(m, block_m) * ceil_div(n, block_n)
        num_waves = ceil_div(num_blocks, num_sms)
        bytes_l2_ab = k * (block_m // cluster_n + block_n // cluster_m)
        bytes_l1_ab = k * (block_m + block_n)
        bytes_l1_tc = k * (max(64, block_m) + block_n) + block_m * block_n * 2
        bytes_cd = block_m * block_n * 2
        l2_cycles = ((bytes_l2_ab + bytes_cd) * num_blocks
                     // l2_bandwidth_per_cycle)
        l1_cycles = ((bytes_l1_ab + bytes_l1_tc + bytes_cd) * num_blocks
                     // l1_bandwidth_per_cycle)
        # C++: int64 / float, float wave efficiency, truncated to int64.
        efficiency = np.float32(num_blocks) / np.float32(num_waves * num_sms)
        cycles = int(np.float32(max(l1_cycles, l2_cycles)) / efficiency)
        if cluster_m * cluster_n > 1 and num_waves <= 1:
            return np.iinfo(np.int64).max
        return cycles

    best = candidates[0]
    best_cycles = num_cycles(best)
    for layout in candidates[1:]:
        cycles = num_cycles(layout)
        if cycles < best_cycles:
            best, best_cycles = layout, cycles
    block_m, block_n, cluster_m, cluster_n = best
    smem, stages = _deepgemm_1d2d_pipeline(k, block_m, block_n)
    return Fp8BlockGemmConfig(
        algorithm=DEEPGEMM_1D2D_ALGORITHM,
        tile_m=block_m, tile_n=block_n, stages=stages,
        cluster=cluster_m * cluster_n, multicast_on_a=cluster_n > 1,
        math_threads=128 if block_m <= 64 else 256,
        smem_bytes=smem, swizzle_cd=_swizzle_mode(block_n * 2))


def select_block_fp8_gemm_config(
        m: int, n: int, k: int, num_sms: int) -> Fp8BlockGemmConfig:
    """Return the vLLM 0.24 kernel configuration for one block-FP8 linear."""

    if n % _N_MULTIPLE or k % _K_MULTIPLE:
        raise NotImplementedError(
            "vLLM 0.24 FlashInfer/DeepGEMM block-FP8 linear requires "
            f"N % {_N_MULTIPLE} == 0 and K % {_K_MULTIPLE} == 0, got "
            f"N={n}, K={k}")
    if m < _SWAP_AB_M_THRESHOLD:
        return trtllm_swap_ab_config(m, n, k, num_sms)
    return deepgemm_1d2d_config(m, n, k, num_sms)


def owns_select_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> bool:
    """Route dense observation requests here for an explicit unsupported result."""

    if "bf16_gemm_model" in attributes:
        return True
    if "weight_quantization" not in attributes:
        return (variant in ("gemm", "gemv")
                and launch_strategy(attributes) == "observed")
    if attributes["weight_quantization"] not in (
            BLOCK_FP8_WEIGHT_QUANTIZATION, "mxfp8_e4m3_group32_ue8m0"):
        raise ValueError(
            "unsupported weight_quantization "
            f"{attributes['weight_quantization']!r}")
    return True


def _require_block_fp8_output_storage(attributes):
    if ("output_dtype" in attributes
            and attributes["output_dtype"] not in (None, "bf16")):
        raise ValueError("known packed block-FP8 GEMM launch requires BF16 output storage")


def _missing_dense_observation() -> NoReturn:
    raise NotImplementedError("nvidia_h20 has no canonical GEMM launch observations for this runtime")


def select_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig:
    """Select an analytical dense launch or a vLLM block-FP8 launch.

    Outside ``owns_select_gemm_launch`` this selector has no rule and fails.
    """

    if ("source_gemm_runtime" in attributes
            or "weight_quantization" not in attributes and variant in ("gemm", "gemv")
            and launch_strategy(attributes) == "observed"):
        _missing_dense_observation()
    if "bf16_gemm_model" in attributes:
        if (attributes["bf16_gemm_model"] != "tiled_reference"
                or launch_strategy(attributes) != "heuristic"
                or dtype != "bf16" or variant not in ("gemm", "gemv", "batched_gemm")
                or attributes["weight_dtype"] != "bf16"
                or attributes["weight_group_size"] != 0
                or attributes["has_bias"] is not False
                or "weight_quantization" in attributes
                or ("output_dtype" in attributes and attributes["output_dtype"] not in (None, "bf16", "fp32"))):
            raise ValueError("tiled BF16 reference requires an analytical unbiased BF16 projection")
        b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
        if "output_dtype" in attributes and attributes["output_dtype"] == "fp32":
            if b != 1 or variant != "gemm" or "trans_b" not in attributes or attributes["trans_b"] is not True:
                raise ValueError("mixed reference requires a single BF16 GEMM with stored [N,K] weight")
            if "gate_linear_source" in attributes:
                if attributes["gate_linear_source"] != "vllm_0_30_cuda_cutedsl":
                    raise ValueError("unsupported GateLinear source")
                if m <= 16:
                    return _ll_bf16_gate_launch(m, n, k)
            return _analytical_bf16_launch(b, m, n, k, variant, fp32_output=True)
        if variant == "batched_gemm":
            return select_target_gemm_launch(shape, dtype, variant, attributes, hardware)
        if b != 1:
            raise ValueError("ordinary tiled BF16 reference requires b=1")
        return _analytical_bf16_launch(b, m, n, k, "gemm")
    if (dtype == "bf16" and attributes["weight_dtype"] == "bf16"
            and "output_dtype" in attributes and attributes["output_dtype"] == "fp32"):
        b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
        if b != 1 or attributes["trans_b"] is not True:
            raise ValueError("mixed BF16 projection requires b=1 and stored [N,K] weights")
        return _analytical_bf16_launch(b, m, n, k, variant, fp32_output=True)
    if not owns_select_gemm_launch(
            shape, dtype, variant, attributes, hardware):
        raise ValueError(
            "H20 GEMM selector requires a declared BF16 reference or block-FP8 weights")
    _require_block_fp8_output_storage(attributes)
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    require_variant(variant, ("gemm",), "H20 block-FP8 GEMM")
    require_dtype(dtype, ("bf16",))
    if b != 1:
        raise ValueError("H20 block-FP8 linear is a single (b=1) GEMM")
    if hardware.max_smem_per_block_bytes < _SM90_SMEM_CAPACITY:
        raise ValueError(
            "H20 block-FP8 heuristics assume 232448 B opt-in shared memory")
    num_sms = int(hardware.num_compute_units)
    if attributes["weight_quantization"] == "mxfp8_e4m3_group32_ue8m0":
        if (n, k) != (1792, 5120) or m not in (1, 512):
            raise NotImplementedError(
                "MXFP8 Marlin is bound only to the observed K5120/N1792 M1/M512 domain")
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import MXFP8_MARLIN_ALGORITHM
        tile_m, tile_n, threads = (8, 64, 128) if m == 1 else (64, 256, 256)
        return LaunchConfig(
            algorithm=MXFP8_MARLIN_ALGORITHM,
            grid=(num_sms, 1, 1), block=(threads, 1, 1),
            tiling=TilingSpec(tile_shape={"m": tile_m, "n": tile_n, "k": 64},
                pipeline_depth=4, split_k=1),
            parameters={
                "compulsory_traffic": 0.0, "weight_tile_rows": 0.0,
                "mte2_tile_bytes": 0.0, "aiv_mixed": 0.0, "n_major_traffic": 0.0,
                "split_k_partial_bytes_per_element": 0.0,
                "split_k_partial_dram_bytes_per_element": 0.0,
            }, execution_variant="gemm")
    if "fp8_linear_runner" in attributes:
        if attributes["fp8_linear_runner"] != "sglang_deepgemm":
            raise ValueError(
                f"unknown fp8_linear_runner {attributes['fp8_linear_runner']!r}")
        # SGLang deepgemm_w8a8_block_fp8_linear_with_fallback: DeepGEMM
        # 1d2d at every M (no FlashInfer swap-AB branch).
        if n % _N_MULTIPLE or k % _K_MULTIPLE:
            raise NotImplementedError(
                "SGLang DeepGEMM block-FP8 linear requires N % 64 == 0 and "
                "K % 128 == 0 (else Triton fallback, not derived)")
        config = deepgemm_1d2d_config(m, n, k, num_sms)
    else:
        config = select_block_fp8_gemm_config(m, n, k, num_sms)
    return LaunchConfig(
        algorithm=config.algorithm,
        grid=(num_sms, 1, 1),
        block=(_TMA_THREADS + config.math_threads, 1, 1),
        cluster=(config.cluster, 1, 1),
        tiling=TilingSpec(
            tile_shape={"m": config.tile_m, "n": config.tile_n,
                        "k": _BLOCK_K},
            pipeline_depth=config.stages,
            split_k=1,
        ),
        parameters={
            **block_fp8_cluster_parameters(config),
            "compulsory_traffic": 0.0,
            "weight_tile_rows": 0.0,
            "mte2_tile_bytes": 0.0,
            "aiv_mixed": 0.0,
            "n_major_traffic": 0.0,
            "split_k_partial_bytes_per_element": 0.0,
            "split_k_partial_dram_bytes_per_element": 0.0,
        },
        execution_variant="gemm",
    )


def owns_select_target_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> bool:
    """Whether this package selects the target-model GEMM.

    The MLA absorbed projections are strided-batched GEMMs (``torch.bmm``
    over the local heads, ``vllm/model_executor/layers/attention/
    mla_attention.py`` ``forward_mqa`` / ``_v_up_proj``); the MoE router is
    owned where vLLM dispatches its dedicated DSV3 router kernel.
    """

    if variant == "batched_gemm":
        weight_dtype = attributes["weight_dtype"]
        if weight_dtype == "bf16":
            if attributes["weight_group_size"] != 0:
                raise ValueError(
                    "H20 BF16 batched GEMM requires unquantized weights")
            return True
        # DeepSeek-V4 wo_a FP8 einsum (deepseek_v4/nvidia/ops/o_proj.py).
        if weight_dtype == "fp8":
            _require_block_fp8_output_storage(attributes)
            if attributes["weight_group_size"] != 128:
                raise ValueError(
                    "H20 FP8 batched GEMM requires 128x128 block scales")
            return True
        raise ValueError(
            "H20 batched GEMM owns only BF16 and block-scaled FP8 "
            f"weights, got {weight_dtype!r}")
    if variant == "moe_router":
        uses_dsv3 = _uses_dsv3_router_gemm(shape, attributes)
        if "router_linear_runner" in attributes:
            if attributes["router_linear_runner"] != "sglang_linear_bf16_fp32_cublas":
                raise ValueError(f"unknown router_linear_runner {attributes['router_linear_runner']!r}")
            if not uses_dsv3:
                _missing_dense_observation()
        return uses_dsv3
    return False


# vLLM 0.24 ``GateLinear`` (vllm/model_executor/layers/fused_moe/router/
# gate_linear.py): tier 1 is ``ops.dsv3_router_gemm`` on Hopper when
# (hidden, experts) is an instantiated DSV3 shape, the router weight is BF16
# without bias, and the token count is at most ``_dsv3_max_batch`` (16 on
# Hopper).  Larger token counts take tier 3 (cuBLAS ``torch.mm`` with an FP32
# output), which this package does not own.
DSV3_ROUTER_SHAPES = frozenset({(7168, 256), (6144, 256), (7168, 384)})
DSV3_ROUTER_MAX_TOKENS_HOPPER = 16
# csrc/libtorch_stable/moe/dsv3_router_gemm_float_out.cu
# ``invokeRouterGemmFloatOutput``: gridDim = kNumExperts, blockDim = 128;
# each CTA reduces one expert column over the hidden dimension with SIMT FP32
# FMAs (VPT = 16 B / sizeof(bf16) = 8 elements per thread per K iteration)
# for every token of the batch, then a warp shuffle + shared-memory reduction.
DSV3_ROUTER_GEMM_ALGORITHM = "vllm_dsv3_router_gemm_float_out"
_DSV3_ROUTER_BLOCK_THREADS = 128


def _uses_dsv3_router_gemm(
        shape: Mapping[str, int], attributes: Mapping[str, object]) -> bool:
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    return ((k, n) in DSV3_ROUTER_SHAPES
            and b * m <= DSV3_ROUTER_MAX_TOKENS_HOPPER
            and attributes["weight_dtype"] == "bf16"
            and attributes["weight_group_size"] == 0)


def select_gemm_reducer_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig | None:
    """H20 has no observed cuBLAS main/reducer pair."""
    _missing_dense_observation()


def _select_dsv3_router_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str]) -> LaunchConfig:
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    require_dtype(dtype, ("bf16", "fp32"))
    if k % (8 * _DSV3_ROUTER_BLOCK_THREADS):
        raise ValueError("dsv3_router_gemm needs whole K iterations")
    return LaunchConfig(
        algorithm=DSV3_ROUTER_GEMM_ALGORITHM,
        grid=(n, 1, 1),
        block=(_DSV3_ROUTER_BLOCK_THREADS, 1, 1),
        tiling=None,
        parameters={
            "compulsory_traffic": 0.0,
            "weight_tile_rows": 0.0,
            "mte2_tile_bytes": 0.0,
            "aiv_mixed": 0.0,
            "n_major_traffic": 0.0,
            "split_k_partial_bytes_per_element": 0.0,
            "split_k_partial_dram_bytes_per_element": 0.0,
        },
        execution_variant="moe_router",
    )


def select_target_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig:
    """Select one strided-batched BF16 GEMM launch.

    A strided-batched GEMM is ``b`` independent problems, each with its own A
    and B operand: an output tile can never span two batch problems, so the
    launch holds the tiles of one (m, n) problem once per batch (cuBLAS puts
    the batch index on a grid axis).  The per-problem tile is the analytical
    cuBLAS tiler the projected package uses for one GEMM, applied to the
    per-batch rows ``m`` instead of the folded ``b * m``.
    """

    if not owns_select_target_gemm_launch(
            shape, dtype, variant, attributes, hardware):
        raise ValueError(
            "H20 target GEMM selector only owns strided-batched GEMMs and "
            "the vLLM DSV3 router GEMM")
    if variant == "moe_router":
        return _select_dsv3_router_gemm_launch(shape, dtype)
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    require_variant(variant, ("batched_gemm",), "H20 batched GEMM")
    if launch_strategy(attributes) != "heuristic":
        raise NotImplementedError(
            f"H20 batched GEMM has no captured launch selection for {dtype} {dict(shape)}")
    if attributes["weight_dtype"] == "fp8":
        # DeepSeek-V4 wo_a einsum (deepseek_v4/nvidia/ops/o_proj.py
        # deep_gemm_fp8_o_proj, SM90 recipe (1, 128, 128)): one DeepGEMM
        # SM90 block-scaled problem per o_group, configured by the same
        # source heuristic as the dense block-FP8 linear; the activation
        # quantisation is the separate fused_inv_rope_fp8_quant kernel.
        require_dtype(dtype, ("bf16",))
        if (attributes["batch_layout"] != "einsum_bhr_hdr_bhd"
                or attributes["c_batch_stride_elements"] != n):
            raise ValueError("H20 FP8 einsum requires token-major bhr,hdr->bhd output with group stride n")
        if hardware.max_smem_per_block_bytes < _SM90_SMEM_CAPACITY:
            raise ValueError(
                "H20 FP8 einsum heuristics assume 232448 B opt-in shared "
                "memory")
        config = select_block_fp8_gemm_config(
            m, n, k, int(hardware.num_compute_units))
        return LaunchConfig(
            algorithm=DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM,
            grid=(int(hardware.num_compute_units), 1, 1),
            block=(_TMA_THREADS + config.math_threads, 1, 1),
            cluster=(config.cluster, 1, 1),
            tiling=TilingSpec(
                tile_shape={"m": config.tile_m, "n": config.tile_n,
                            "k": _BLOCK_K},
                pipeline_depth=config.stages,
                split_k=1,
            ),
            parameters={
                **block_fp8_cluster_parameters(config),
                "compulsory_traffic": 0.0,
                "weight_tile_rows": 0.0,
                "mte2_tile_bytes": 0.0,
                "aiv_mixed": 0.0,
                "n_major_traffic": 0.0,
                "split_k_partial_bytes_per_element": 0.0,
                "split_k_partial_dram_bytes_per_element": 0.0,
            },
            execution_variant="batched_gemm",
            source_program=GpuCtaRasterProgram("none", 0, False, 1),
        )
    require_dtype(dtype, ("bf16",))
    return _analytical_bf16_launch(b, m, n, k, "batched_gemm")


def _analytical_bf16_launch(b, m, n, k, variant, *, fp32_output=False):
    """Frozen analytical tile program; no vendor geometry or split claim.

    Ordinary and strided-batched references share the existing static tiler.
    Every problem keeps its real rows and a separate batch grid axis.
    """
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import H200_BF16_BATCHED_TILED, H200_BF16_TILED

    implementation = H200_BF16_BATCHED_TILED if variant == "batched_gemm" else H200_BF16_TILED
    algorithm = implementation.launch_algorithms[1 if fp32_output else 0]
    tile_m, tile_n, tile_k, depth = analytical_cublas_tiling(m, n, k)
    return LaunchConfig(
        algorithm=algorithm,
        grid=(ceil_div(m, tile_m) * ceil_div(n, tile_n), b, 1),
        block=(cublaslt_main_block_threads(tile_m, tile_n), 1, 1),
        tiling=TilingSpec(
            tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
            pipeline_depth=depth,
            split_k=1,
        ),
        parameters=unquantized_gemm_parameters(),
        execution_variant=variant,
        # No vendor raster map was captured: the traffic model rasters each
        # batch problem's tile grid directly.
        source_program=GpuCtaRasterProgram("none", 0, False, 1,
            dense_operand_dtype=None if fp32_output else "bf16"),
    )
