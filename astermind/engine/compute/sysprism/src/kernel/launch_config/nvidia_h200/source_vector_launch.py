"""H200 versioned CUDA host dispatch, derived without duration observations.

Source: vLLM v0.30.0 csrc/libtorch_stable/{layernorm_kernels,
activation_kernels,pos_encoding_kernels,cache_kernels}.cu. This owner covers
BF16/FP16 inputs with each host program's actual layout requirements.
New normalization requires its ordinary (non batch-invariant) runtime branch;
SiLU,RoPE andcache host geometry does not consult that flag. Compiler
resources are deliberately absent until independently bound.
The SM90 0.30 activation branch uses 16-byte vectors; the32-byte path needs
SM100. v0.11.0/csrc/{layernorm_kernels,activation_kernels,
pos_encoding_kernels,cache_kernels}.cu supplies the explicitly selected0.11
scalar rules (https://github.com/vllm-project/vllm/tree/v0.11.0/csrc).
No hardware package or architecture-specific compiler facts are borrowed.
The exact v0.27.1 tag's csrc/libtorch_stable host wrappers independently
bind the same SM90 vector8/gcd8 and row-threshold branches as0.30.
"""

import math
from dataclasses import replace

from astermind.engine.compute.sysprism.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.sysprism.src.kernel.launch_config.launch_program import BlockStageProgram
from astermind.engine.compute.sysprism.src.kernel.launch_config.selection_primitives import (
    require_dtype, require_paged_kv_cache_contract, require_shape, row_rms_program, source_norm_grid_block)


SOURCE_VECTOR_VARIANTS = frozenset({
    "rmsnorm", "add_rmsnorm", "rotary", "rope", "activation", "silu",
    "kv_cache", "kvcache",
})

LEGACY_FUSED_NORM_GEOMETRY = "vllm_0_11_sm90_add_rmsnorm_geometry_partial"


SM90_WEIGHTED_VEC8_ADD_RMS = "observed_sm90_vllm_bf16_vec8_add_rmsnorm"


def fused_add_rms_issue_bound(rows, hidden, block):
    """Common warp-scheduler work in the compiled weighted BF16 vec8 program."""
    if rows <= 0 or hidden <= 0 or hidden % 256 or block not in (256, 1024):
        raise ValueError("SM90 weighted vec8 Add-RMS requires complete packs and a bound CUB width")
    # v0.30.0+cu129 _C_stable_libtorch.abi3.so. Each active warp in
    # 0x210..0x520 issues 50 instructions. 0x13d0..0x1790 issues 61.
    # Both loops have one path, even on the final partial CTA round.
    body_warps = hidden // (8 * 32)
    warps = block // 32
    # Entry 0x000..0x0e0 is unconditional. Both CUB branches perform
    # five butterfly shuffle/add pairs per warp and two CTA barriers.
    # Warp zero sums one partial per warp and executes MUFU.RCP / RSQ.
    # Control instructions, memory addressing and rounding inside the
    # counted loops already occupy this same issue resource.
    return float(rows * (body_warps * (50 + 61) + warps * (15 + 10 + 2) + warps - 1 + 2))


def bf16_neox_instruction_bounds(tokens, query_heads, key_heads, rotary_dim, block):
    """Count unconditional warp issues and integer lane operations in the SM90 NeoX entry."""
    query_pairs = query_heads * (rotary_dim // 2)
    key_pairs = key_heads * (rotary_dim // 2)
    if (tokens <= 0 or rotary_dim <= 0 or rotary_dim % 2 or key_heads < 0
            or block != min(query_pairs, 512) or block <= 0):
        raise ValueError("invalid SM90 NeoX pair program geometry")
    # One CTA serves one token. cu129, _C_stable_libtorch.abi3.so
    # 55d79bd387b8e83d8a525cfad40e293d72442f4f2aa1257883e6d84ea714752d.
    # Both values of inverse have the same unpredicated instruction census.
    # 0x000..1c0 and 0xbd0..c10 are reached by every warp. The Q setup
    # has 10 + 12 instructions and its loop has 57 per participating warp.
    warps = math.ceil(block / 32)

    def loop_warps(pairs):
        rounds, tail = divmod(pairs, block)
        return rounds * warps + math.ceil(tail / 32)

    issues = (28 + 4 + 10 + 12) * warps + 57 * loop_warps(query_pairs)
    # Count IABS, IADD3, IMAD, ISETP, LEA, LOP3, SEL, SHF and VIADD.
    # Predicated instructions, constant/ordinary moves, conversions and
    # uniform-register work are omitted. Take the minimum of the two
    # inverse branches (44 or 45 integer operations in a Q iteration).
    integer_ops = (13 + 2 + 5 + 8) * block + 44 * query_pairs
    if key_pairs:
        # All warps check tid against nk (0xc20..c50). Only active K
        # warps execute setup, the 56-instruction loop and terminal EXIT.
        key_warps = math.ceil(min(block, key_pairs) / 32)
        issues += 3 * warps + (11 + 14 + 1) * key_warps + 56 * loop_warps(key_pairs)
        integer_ops += 2 * block + (6 + 8) * min(block, key_pairs) + 44 * key_pairs
    bounds = {
        "warp_instructions_lower_bound": float(tokens * issues),
        "rotary_integer_lane_operations": float(tokens * integer_ops),
    }
    if rotary_dim % 64 == 0:
        # Both Q and K loops load two BF16 coefficients per pair, including
        # on their back edges. With 32-lane half-row alignment each warp
        # requests distinct words. Reuse across warps still consumes local
        # read service. Downstream L2 and HBM use the existing row projection.
        bounds["rotary_cache_path_bytes"] = float(4 * tokens * (query_pairs + key_pairs))
    return bounds


def sm90_resident_block_capacity(
        hardware, threads, registers, static_shared, dynamic_shared, configured_shared):
    """CUDA cuda_occupancy.h allocation bounds for ordinary SM90 thread blocks."""
    if (hardware.hardware_id != "nvidia_h200" or not 1 <= threads <= 1024
            or not 1 <= registers <= 255 or min(static_shared, dynamic_shared) < 0):
        raise ValueError("SM90 residency requires a compiled block and its resource counts")
    warps = math.ceil(threads / hardware.parallel_width)
    reg_unit = hardware.register_allocation_unit_per_warp
    regs_per_warp = reg_unit * math.ceil(registers * hardware.parallel_width / reg_unit)
    # CUDA allocates whole warps within four SM90 register-file partitions.
    reg_warps = 4 * (hardware.max_regs_per_unit // 4 // regs_per_warp)
    # CUDA's SM90 allocation granule is 128 B. The H200 driver reserves
    # another 1 KiB per CTA (device attribute reservedSharedMemPerBlock).
    shared = static_shared + dynamic_shared
    allocated = 128 * math.ceil((shared + 1024) / 128)
    if not 0 < configured_shared <= hardware.max_smem_per_unit_bytes:
        raise ValueError("invalid SM90 shared-memory configuration")
    blocks = min(hardware.max_blocks_per_unit, hardware.max_threads_per_unit // threads,
                 hardware.max_warps_per_unit // warps, reg_warps // warps,
                 configured_shared // allocated)
    # CUDA verifies allocation for a single CTA assuming balanced warp
    # allocation across all four partitions before computing residency.
    register_check = 4 * math.ceil(warps / 4) * regs_per_warp
    if blocks < 1 or register_check > hardware.max_regs_per_unit or shared > hardware.max_smem_per_block_bytes:
        raise ValueError("compiled block exceeds SM90 resource capacity")
    return blocks


def legacy_fused_norm_geometry(shape, dtype):
    """0.11 host geometry shared by aligned and scalar CUDA templates.

    Pointer alignment selects the compiled template, but never grid/block.
    This identity intentionally carries no compiled register/shared facts.
    """
    require_dtype(dtype, ("bf16", "fp16"))
    rows, hidden = require_shape(shape, ("rows", "hidden"))
    return LaunchConfig(LEGACY_FUSED_NORM_GEOMETRY, (rows, 1, 1),
        (min(hidden, 1024 if rows < 256 else 256), 1, 1), execution_variant="add_rmsnorm")


def select_fused_mtp_input_rmsnorm(shape, dtype, attributes):
    require_dtype(dtype, ("bf16",))
    rows, hidden, hc_mult = require_shape(shape, ("rows", "hidden", "hc_mult"))
    if hc_mult != 4 or hidden <= 0 or attributes["epsilon"] <= 0:
        raise ValueError("MTP input norm requires BF16 four-stream rows and positive epsilon")
    return LaunchConfig("vllm_0_30_sm90_fused_mtp_input_rmsnorm",
        (rows, hc_mult + 1, 1), (128, 1, 1),
        execution_variant="dsv4_mtp_input_norm")


def select_fused_q_kv_rmsnorm(rows, q_width, kv_width, variant):
    """FusedQKVRMSNormKernel.__call__ dispatches independent CTA per role/row."""
    block_d = 1 << (max(q_width, kv_width) - 1).bit_length()
    threads = 256 if block_d >= 2048 else 128
    return LaunchConfig("vllm_fused_q_kv_rmsnorm_triton", (rows, 2, 1),
        (threads, 1, 1), execution_variant=variant)


def select_k3_attention_residual(shape, attributes):
    """vLLM 0.30 attn_res.py uses Triton for SM90, one program per row."""
    rows, hidden, elements = require_shape(shape, ("rows", "hidden", "element_count"))
    if hidden != 7168 or elements != rows * hidden:
        raise ValueError("K3 attention residual requires complete checkpoint rows")
    group = 1 if rows >= 256 or attributes["num_blocks"] <= 1 else 4
    return LaunchConfig("vllm_0_30_sm90_triton_k3_attn_res", (rows, 1, 1),
        (128 if group == 1 else 256, 1, 1), execution_variant="kimi_k3_attn_res",
        parameters={"source_block_l": float(group), "source_block_d": float(1 << (hidden - 1).bit_length())})


def select_kimi_k3_situ_launch(shape, dtype, variant, attributes, hardware):
    """v0.30 SituAndMul.forward_cuda -> situ_and_mul scalar CUDA wrapper.

    csrc/libtorch_stable/activation_kernels.cu::situ_and_mul selects one
    token per CTA and min(d,1024) threads. Unlike ordinary SiLU on SM90, it
    does not use vector8 launch geometry. Compiler resources remain unbound.
    """
    if hardware is not None and hardware.hardware_id != "nvidia_h200":
        raise ValueError("K3 SiTU source requires H200 hardware")
    require_dtype(dtype, ("bf16",))
    if (variant != "kimi_k3_situ"
            or attributes["source_component"] != "vllm_0_30_kimi_k3_ordinary_mlp"):
        raise NotImplementedError("K3 SiTU source program is not bound")
    if (type(attributes["activation_beta"]) not in (int, float)
            or attributes["activation_beta"] != 4.0
            or type(attributes["activation_linear_beta"]) not in (int, float)
            or attributes["activation_linear_beta"] != 25.0):
        raise ValueError("K3 SiTU requires its beta4 and linear beta25 source contract")
    rows, width, elements = require_shape(shape, ("rows", "intermediate", "element_count"))
    if elements != rows * width:
        raise ValueError("K3 SiTU requires complete output rows")
    from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.moe_aux_launch import situ_plain_geometry
    grid, block = situ_plain_geometry(rows, width)
    return LaunchConfig("vllm_0_30_sm90_kimi_k3_situ_scalar", grid, block,
                        execution_variant=variant)


def select_torch_vector_launch(shape, dtype, variant, attributes, hardware):
    """SM90 Torch2.11 binary TensorIterator, 128 threads and eight values/lane.

    The independent versioned non-duration geometry evidence is retained in
    references/bf16_binary_tensor_iterator_task_floor_curve_sm90.json under
    provenance.launch_geometry_evidence; timing fields are not read by selection.
    """
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("Torch SM90 vector selection requires H200 HWSpec")
    if attributes["tensor_iterator_source"] == "pytorch_2_8_sm90":
        from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.torch_vector_launch import select_torch28_vector_launch
        return select_torch28_vector_launch(shape, dtype, variant, attributes, hardware)
    require_dtype(dtype, ("bf16",))
    if (variant != "elementwise"
            or attributes["tensor_iterator_source"] != "pytorch_2_11_sm90"
            or attributes["source_input_layout"] != "contiguous_aligned_16"):
        raise NotImplementedError("Torch vector program is not bound")
    if attributes["operation"] not in ("add", "mul"):
        raise NotImplementedError("Torch vector source requires binary add/mul")
    if (type(attributes["reads"]) is not int or type(attributes["writes"]) is not int
            or attributes["reads"] != 2 or attributes["writes"] != 1):
        raise ValueError("Torch binary source requires two reads and one write")
    elements, = require_shape(shape, ("element_count",))
    if 2 * elements >= 2**31:
        raise NotImplementedError("Torch vector source requires an unsplit32-bit iterator")
    return LaunchConfig("pytorch_2_11_sm90_binary_vector8",
        grid=(-(-elements // 1024), 1, 1), block=(128, 1, 1),
        execution_variant=variant)


def _legacy_scalar_silu_program(launch, rows, columns):
    # vLLM 0.11 activation_kernels.cu lines 14-38, 68-88. Each thread
    # loads one gate and one up value per iteration, including the last
    # partial iteration. The fixed SM90 binary uses two U16 loads/one store.
    stages = []
    for offset in range(0, columns, launch.block_size):
        active = min(launch.block_size, columns - offset)
        stages.extend(((f"gate_up_{offset}", "read", 4 * active),
            (f"exp_neg_gate_{offset}", "compute_sfu", active),
            (f"add_one_divide_{offset}", "compute_fma", 2 * active),
            (f"multiply_up_{offset}", "compute_fma", active),
            (f"output_{offset}", "write", 2 * active)))
    return BlockStageProgram(((rows, tuple(stages)),), 6 * rows * columns,
        ("vllm_0_11_scalar_silu_and_mul_one_gate_and_up_per_lane",
         "typed_sign_cast_rounding_division_lowering_and_warp_overlap_unpriced"))


def legacy_compiled_row_launch(shape, dtype, variant, attributes):
    """vLLM 0.11 fused normalization and scalar act_and_mul from the fixed SM90 binary."""
    from .legacy_vector_resources import select_legacy_vector_resources
    if variant == "silu":
        rows, columns = require_shape(shape, ("tok", "intermediate"))
        grid, block = (rows, 1, 1), (min(columns, 1024), 1, 1)
    elif variant == "add_rmsnorm":
        grid, block = source_norm_grid_block(shape, variant, "vllm_0_11_0")
    else:
        raise ValueError("unexpected compiled vLLM 0.11 row variant")
    launch = LaunchConfig(f"vllm_0_11_sm90_source_{variant}", grid, block, execution_variant=variant,
        parameters=select_legacy_vector_resources(shape, dtype, variant, attributes))
    program = (_legacy_scalar_silu_program(launch, rows, columns) if variant == "silu" else
               row_rms_program(launch, grid[0], shape["hidden"], fused=True, packed=False, dtype=dtype))
    return replace(launch, source_program=program)


def select_source_vector_launch(shape, dtype, variant, attributes, hardware):
    """Select a pinned host program, never infer runtime from tensor shape."""
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("H200 source vector selection requires H200 HWSpec")
    runtime = attributes["model_execution_version"]
    if runtime not in ("vllm_0_30_0", "vllm_0_27_1", "vllm_0_11_0"):
        raise NotImplementedError("source vector runtime is not bound")
    require_dtype(dtype, ("bf16", "fp16"))
    if variant not in SOURCE_VECTOR_VARIANTS:
        raise NotImplementedError(f"unbound H200 source vector variant: {variant}")
    if (runtime == "vllm_0_11_0" and variant == "add_rmsnorm"
            and attributes["source_input_layout"] == "contiguous"):
        return legacy_fused_norm_geometry(shape, dtype)
    # Require only layout/branch facts read by this exact host program.
    # Scalar0.11 RMSNorm/SiLU and scalar RoPE never dispatch by16B alignment.
    # New RMSNorm handles per-row alignment internally and arbitrary leading
    # strides; newer SiLU dispatches by d%8 on SM90,not by pointer alignment.
    layouts = {"contiguous_aligned_16"}
    if variant == "rmsnorm":
        layouts.add("contiguous")
        if runtime != "vllm_0_11_0":
            layouts.add("unit_final_stride")
    elif variant in ("silu", "activation"):
        layouts.add("contiguous")
    elif variant == "add_rmsnorm" and runtime != "vllm_0_11_0":
        # Pointer alignment changes its internal vector/scalar template,
        # not the host CTA geometry. No compiler resources are bound here.
        layouts.add("contiguous")
    elif variant in ("rope", "rotary"):
        layouts.update(("contiguous", "unit_final_stride"))
    elif variant in ("kv_cache", "kvcache"):
        # reshape_and_cache_flash reads each K/V token through its own
        # leading stride; the heads*head_dim payload within a token is dense.
        # Packed QKV views can retain gaps between those complete rows.
        layouts.update(("contiguous", "unit_final_stride"))
    if attributes["source_input_layout"] not in layouts:
        raise NotImplementedError("source vector input layout is not bound")
    if runtime == "vllm_0_11_0" and variant in ("add_rmsnorm", "silu"):
        if variant == "silu" and "swiglu_limit" in attributes and attributes["swiglu_limit"] is not None:
            raise NotImplementedError("vLLM 0.11 silu_and_mul only implements unclamped SiLU")
        return legacy_compiled_row_launch(shape, dtype, variant, attributes)
    # Only the0.27/0.30 normalization wrappers consult this runtime flag.
    # Do not require (or invent) it for source programs that never read it.
    if (runtime != "vllm_0_11_0" and variant in ("rmsnorm", "add_rmsnorm")
            and attributes["source_batch_invariant"] is not False):
        raise NotImplementedError("batch-invariant source vector program is not bound")
    if variant in ("rmsnorm", "add_rmsnorm"):
        grid, block_dim = source_norm_grid_block(shape, variant, runtime)
        rows, block = grid[0], block_dim[0]
    elif variant in ("silu", "activation"):
        rows, intermediate = require_shape(shape, ("tok", "intermediate"))
        vector_width = 8 if runtime != "vllm_0_11_0" and intermediate % 8 == 0 else 1
        block = min(intermediate // vector_width, 1024)
    elif variant in ("rope", "rotary"):
        rows, query_heads, kv_heads, head_dim = require_shape(
            shape, ("seq_len", "num_query_heads", "num_kv_heads", "head_dim"))
        if query_heads % kv_heads:
            raise ValueError("RoPE requires query heads divisible by KV heads")
        if variant == "rope":
            rotary_dim, = require_shape(shape, ("rotary_dim",))
            if type(attributes["is_neox"]) is not bool or type(attributes["key_present"]) is not bool:
                raise TypeError("RoPE source flags must be booleans")
        else:
            rotary_dim = head_dim
        if rotary_dim % 2 or rotary_dim > head_dim:
            raise ValueError("RoPE requires an even rotary dimension within head_dim")
        block = min(query_heads * rotary_dim // 2, 512)
    else:
        rows, heads, head_dim = require_shape(shape, ("seq_len", "num_kv_heads", "head_dim"))
        require_paged_kv_cache_contract(attributes, padded_slot_rows=rows
            if runtime == "vllm_0_30_0" and dtype == "bf16" else None)
        block = min(heads * head_dim, 512)
    if rows <= 0 or block <= 0:
        raise ValueError("source vector launch requires positive dimensions")
    parameters = {}
    if runtime == "vllm_0_30_0" and dtype == "bf16" and variant == "rope" and attributes["is_neox"]:
        parameters = bf16_neox_instruction_bounds(
            rows, query_heads, kv_heads if attributes["key_present"] else 0, rotary_dim, block)
    if runtime == "vllm_0_30_0" and variant == "rmsnorm" and "source_weighted_norm_input_rank" in attributes:
        rank = attributes["source_weighted_norm_input_rank"]
        if type(rank) is not int or rank not in (2, 3, 4):
            raise ValueError("vLLM weighted RMSNorm requires an input tensor of rank 2, 3 or 4")
        if dtype == "bf16" and rank == 3 and block == 16 and shape["hidden"] == 128:
            # cuobjdump 12.9.82 -arch sm_90 -res-usage on the official v0.30.0+cu129
            # vllm/_C_stable_libtorch.abi3.so (SHA256 55d79bd387b8e83d8a525cfad40e293d72442f4f2aa1257883e6d84ea714752d),
            # rms_norm_kernel<BFloat16,8,3,true>. CUPTI confirms 168 user
            # static bytes, no dynamic bytes, and a 64 KiB driver carveout for
            # this 16-thread launch (serving20_qps16_20261129/qwen32_qps16.sqlite).
            parameters = {"source_weighted_norm_input_rank": float(rank),
                "source_bound_resident_ctas_per_unit": float(sm90_resident_block_capacity(
                    hardware, block, 28, 168, 0, 64 * 1024))}
    if runtime == "vllm_0_11_0" and variant in ("rmsnorm", "rope", "kv_cache", "kvcache"):
        from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.legacy_vector_resources import select_legacy_vector_resources
        parameters = select_legacy_vector_resources(shape, dtype, variant, attributes)
    launch = LaunchConfig(
        algorithm=f"{runtime[:-2]}_sm90_source_{variant}",
        grid=(rows, 1, 1), block=(block, 1, 1),
        parameters=parameters, execution_variant=variant)
    if runtime == "vllm_0_30_0" and dtype == "fp16" and variant in ("rmsnorm", "add_rmsnorm"):
        return replace(launch, source_program=row_rms_program(launch, rows, shape["hidden"],
            fused=variant == "add_rmsnorm", packed=False, dtype=dtype))
    return launch


def select_mla_rope_launch(shape, dtype, attributes, hardware):
    """The same pinned scalar rotary_embedding wrapper over MLA's RoPE view.

    YaRN/default cache generation is outside this call. The prepared cache
    supplies the active width; Q's leading/head strides may span its NoPE
    prefix. Host grid/block do not depend on those strides or the cache
    values. No compiler-resource binding is inferred for this target ABI.
    """
    if (attributes["source_rope_program"] != "vllm_fused_rotary"
            or attributes["rope_layout"] != "interleaved"
            or attributes["rope_type"] not in ("default", "deepseek_yarn")):
        raise NotImplementedError("MLA RoPE requires its exact fused interleaved source program")
    heads, = require_shape(shape, ("num_key_heads",))
    launch = select_source_vector_launch({**shape, "num_kv_heads": heads}, dtype,
        "rotary", attributes, hardware)
    return LaunchConfig(f"{attributes['model_execution_version'][:-2]}_sm90_source_mla_rope",
        launch.grid, launch.block, execution_variant="mla_rope")
