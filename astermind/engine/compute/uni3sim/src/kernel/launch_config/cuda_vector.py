"""CUDA vector source replay shared by the device launch providers and KernelSpec.

Only explicitly admitted compiled programs are replayed. Physical residency
uses the target device's scheduling configuration, including when a caller
is validating a serialized launch without a live HWSpec.
"""

from typing import Mapping

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    ceil_div, require_boolean, require_dtype, require_non_empty_string, require_shape,
)
from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER,
    SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
    SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
    SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
    SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER,
    SOURCE_BOUND_TENSOR_ITERATOR_COPY_TASK_PARAMETER,
)


LEGACY_FUSED_NORM_GEOMETRY = "vllm_0_11_sm90_add_rmsnorm_geometry_partial"
SOURCE_BOUND_RESIDENT_CTAS_PER_UNIT_PARAMETER = "source_bound_resident_ctas_per_unit"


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


def legacy_fused_norm_geometry(shape, dtype):
    """0.11 host geometry shared by aligned and scalar CUDA templates.

    Pointer alignment selects the compiled template, but never grid/block.
    This identity intentionally carries no compiled register/shared facts.
    """
    require_dtype(dtype, ("bf16", "fp16"))
    rows, hidden = require_shape(shape, ("rows", "hidden"))
    return LaunchConfig(LEGACY_FUSED_NORM_GEOMETRY, (rows, 1, 1),
        (min(hidden, 1024 if rows < 256 else 256), 1, 1), execution_variant="add_rmsnorm")


def source_bound_pytorch_vec4_elementwise_issue(
        shape: Mapping[str, int], block_size: int, operation: str) -> float:
    """Return exact SM80 warp work for pinned BF16 vec4 add/mul.

    The pinned PyTorch 2.8.0 CUDA source maps this three-BF16-operand
    specialization to 128 threads and eight scalar elements per thread.  The
    ``vec_size=4`` policy therefore has *two* vector iterations, not eight.
    The fixed sm80 full-CTA body executes 50 warp instructions on each of its
    four physical warps, hence 200 per 1024-element CTA.  The scalarized
    512-element remainder executes 175 instructions on each of the same four
    warps.  This source count is also conserved by the non-duration Nsight
    executed-instruction counter across the version-bound full and half-tail
    launch programs.  Other remainders have a different predicated CFG and
    are deliberately rejected.
    """

    elements, = require_shape(shape, ("element_count",))
    if block_size != 128:
        raise ValueError(
            "typed A800 PyTorch vec4 issue requires block_size 128")
    if operation not in ("add", "mul"):
        raise ValueError(
            "typed A800 PyTorch vec4 issue requires add or mul")
    full_blocks, remainder = divmod(elements, 1024)
    if remainder == 0:
        tail_instructions = 0
    elif remainder == 512:
        tail_instructions = 700
    else:
        raise ValueError(
            "typed A800 PyTorch vec4 issue supports only remainder 0 or 512")
    return float(200 * full_blocks + tail_instructions)


def resident_cta_group_copies(
        rows: int, num_compute_units: int, resident_ctas: int) -> int:
    group_ctas = num_compute_units * resident_ctas
    full_groups, tail_ctas = divmod(rows, group_ctas)
    # Do not assume persistence between resident groups.  Within each group,
    # every active SM fetches the common gamma once for up to two resident
    # CTAs, as fixed by the source resource signature.
    return (full_groups * num_compute_units
            + min(tail_ctas, num_compute_units))


def sm80_neox_issue_bounds(tokens, query_pairs, key_pairs, block):
    """Unconditional warp issues and integer lane work in the v0.11 BF16 entry."""
    # vllm_rmsnorm_v0_11_0_sm80.json pins the containing _C.abi3.so.
    # In rotary_embedding_kernel<BFloat16,true>, every warp executes Q
    # setup (0x000..2a0) and the K check (0x700..750). Only live K warps
    # reach its setup at 0x760..840 and the terminal EXIT at 0xca0.
    warps = ceil_div(block, 32)
    key_threads = min(block, key_pairs)
    key_warps = ceil_div(key_threads, 32)
    # A 512-thread block has complete warps so ceil(pairs/32) counts all
    # participating warp iterations, including any partial last iteration.
    warp_rounds = ceil_div(query_pairs, 32) + ceil_div(key_pairs, 32)
    # Q (0x2b0..6f0) and K (0x850..c90) each have 64 unconditional
    # instructions per iteration. Forty ordinary integer instructions and
    # eight byte permutations execute per live lane. Exclude predicated
    # work, uniform arithmetic and FP conversions from the integer bound.
    return {
        "warp_instructions_lower_bound": float(tokens * (
            46 * warps + 16 * key_warps + 64 * warp_rounds)),
        "rotary_integer_lane_operations": float(tokens * (
            21 * block + 12 * key_threads + 48 * (query_pairs + key_pairs))),
    }


def source_bound_silu_issue_lower_bound(
        shape: Mapping[str, int], block_size: int) -> float:
    tokens, intermediate = require_shape(shape, ("tok", "intermediate"))
    if block_size != min(intermediate, 1024) or block_size != 1024:
        raise ValueError(
            "typed A800 SiLU issue requires the source launch block")
    return float(tokens * (480 + 47 * ceil_div(intermediate, 32)))


def source_bound_flash_attention_copy_issue(
        shape: Mapping[str, int], dtype: str,
        grid_size: int, block_size: int) -> float:
    """Return the pinned PyTorch SM80 direct-copy instruction program."""

    elements, = require_shape(shape, ("element_count",))
    if block_size != 128:
        raise ValueError(
            "A800 FLASH_ATTN direct-copy requires 128 threads per CTA")
    if dtype == "bf16":
        elements_per_thread = 4
        expected_grid = ceil_div(elements, block_size * elements_per_thread)
        if elements != expected_grid * block_size * elements_per_thread:
            raise ValueError(
                "A800 BF16 FLASH_ATTN direct-copy requires full CTAs")
        instructions = 836 * expected_grid
    elif dtype == "float32":
        elements_per_thread = 2
        cta_elements = block_size * elements_per_thread
        full_ctas, tail_elements = divmod(elements, cta_elements)
        expected_grid = full_ctas + int(tail_elements > 0)
        instructions = 364 * full_ctas
        if tail_elements:
            live_warps = ceil_div(tail_elements, 32)
            instructions += 44 + 40 * live_warps
            if live_warps == 2:
                instructions += 2
    else:
        raise ValueError(
            "A800 FLASH_ATTN direct-copy supports BF16 and FP32 templates")
    if grid_size != expected_grid:
        raise ValueError(
            "A800 FLASH_ATTN direct-copy grid disagrees with its source "
            "instruction program")
    return float(instructions)


def validate_source_bound_vector_launch(
        hardware_id: str, dtype: str, variant: str,
        shape: Mapping[str, int], attributes: Mapping[str, object],
        launch: LaunchConfig) -> None:
    """Check payload and execution geometry of a declared CUDA source program."""
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import configured_compute_units

    memory_parameter = SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER
    tensor_iterator_parameter = (
        SOURCE_BOUND_TENSOR_ITERATOR_COPY_TASK_PARAMETER)
    has_memory_task = memory_parameter in launch.parameters
    has_tensor_iterator_task = tensor_iterator_parameter in launch.parameters
    if not has_memory_task and not has_tensor_iterator_task:
        return
    if has_memory_task and has_tensor_iterator_task:
        raise ValueError(
            "source-bound Vector launch cannot select two task floors")
    is_flash_attention_copy = (
        variant == "elementwise"
        and launch.algorithm
        == "observed_flash_attention_copy:elementwise")
    is_norm_input_materialization_copy = (
        variant == "elementwise"
        and launch.algorithm
        == "observed_norm_input_materialization_copy:elementwise")
    if has_tensor_iterator_task:
        if (hardware_id not in ("nvidia_a800", "nvidia_h200")
                or not (is_flash_attention_copy
                        or is_norm_input_materialization_copy)
                or require_non_empty_string(attributes, "operation")
                != "copy"):
            raise ValueError(
                "source-bound TensorIterator task requires the observed "
                "NVIDIA A800/H200 FlashAttention or Norm input-materialization "
                "copy")
        if (is_norm_input_materialization_copy
                and require_non_empty_string(
                    attributes, "input_materialization")
                != "grouped_strided_to_contiguous"):
            raise ValueError(
                "source-bound TensorIterator Norm input copy requires the "
                "grouped-strided input materialization contract")
        if launch.grid[1:] != (1, 1) or launch.block != (128, 1, 1):
            raise ValueError(
                "source-bound TensorIterator task requires a one-dimensional "
                "128-thread launch")
        elements, = require_shape(shape, ("element_count",))
        expected_rank_and_width = {
            "bf16": (4.0, 4),
            "float32": (3.0, 2),
        }
        if dtype not in expected_rank_and_width:
            raise ValueError(
                "source-bound TensorIterator task requires BF16 or FP32")
        expected_rank, values_per_thread = expected_rank_and_width[dtype]
        expected_grid = ceil_div(elements, 128 * values_per_thread)
        if (launch.grid[0] != expected_grid
                or launch.parameters[tensor_iterator_parameter]
                != expected_rank):
            raise ValueError(
                "source-bound TensorIterator task disagrees with its "
                "source rank or launch geometry")
        return
    if (hardware_id not in ("nvidia_a800", "nvidia_h200")
            or (dtype != "bf16" and not is_flash_attention_copy)):
        raise ValueError(
            "source-bound memory-dependency task requires NVIDIA A800/H200 BF16")
    if launch.grid[1:] != (1, 1) or launch.block[1:] != (1, 1):
        raise ValueError(
            "source-bound memory-dependency task requires one-dimensional "
            "launch geometry")

    parameters = launch.parameters
    read_parameter = SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER
    grid = launch.grid[0]
    block = launch.block[0]
    if variant == "rmsnorm":
        rows, hidden = require_shape(shape, ("rows", "hidden"))
        expected_grid = rows
        expected_block = min(hidden, 1024)
        source_compute_units = configured_compute_units(hardware_id)
        tail_free_source_domain = hidden % 256 == 0
        expected_weight_l2_copies = None
        if (tail_free_source_domain and dtype == "bf16"
                and expected_block == 1024
                and hidden * 2 <= 32768):
            if hidden * 2 <= 4096:
                expected_weight_l2_copies = min(rows, source_compute_units)
            else:
                expected_weight_l2_copies = resident_cta_group_copies(
                    rows, source_compute_units, 2)
        has_weight_l2_copies = "norm_weight_l2_copies" in parameters
        has_pipeline = (
            SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER in parameters)
        valid = (
            parameters["input_reread_count"] == 1.0
            and parameters["norm_reduction_tree_flops"]
            == float(rows * (expected_block - 1))
            and parameters["norm_epsilon_add_flops"] == float(rows)
            and SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER
            not in parameters
            and has_pipeline == tail_free_source_domain
            and (
                not has_pipeline
                or parameters[
                    SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER] == 1.0
            )
            and (
                not tail_free_source_domain
                or parameters["source_bound_block_reduction"] == 1.0
            )
            and (
                tail_free_source_domain
                or (
                    "source_bound_block_reduction" not in parameters
                )
            )
            and has_weight_l2_copies
            == (expected_weight_l2_copies is not None)
            and (
                not has_weight_l2_copies
                or parameters["norm_weight_l2_copies"]
                == float(expected_weight_l2_copies)
            ))
    elif variant == "add_rmsnorm":
        rows, hidden = require_shape(shape, ("rows", "hidden"))
        expected_grid = rows
        expected_block = min(hidden, 256 if rows >= 256 else 1024)
        has_pipeline = (
            SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER in parameters)
        source_program_domain = dtype == "bf16" and hidden % 256 == 0
        valid = (
            parameters["input_reread_count"] == 1.0
            and parameters["norm_reduction_tree_flops"]
            == float(rows * (expected_block - 1))
            and parameters["norm_epsilon_add_flops"] == float(rows)
            and has_pipeline == source_program_domain
            and (
                not has_pipeline
                or parameters[
                    SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER] == 1.0
            )
            and (
                hidden % 256 != 0
                or parameters[
                    SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER
                ] == float(ceil_div(
                    min(expected_block, ceil_div(hidden, 8)), 32))
            ))
    elif variant == "rope":
        seq_len, query_heads, _, _, _ = require_shape(
            shape,
            ("seq_len", "num_query_heads", "num_kv_heads", "head_dim",
             "rotary_dim"))
        expected_grid = seq_len
        expected_block = min(
            query_heads * shape["rotary_dim"] // 2, 512)
        valid = (
            require_boolean(attributes, "is_neox")
            and require_boolean(attributes, "key_present")
            and shape["rotary_dim"] == shape["head_dim"])
        if "rotary_integer_lane_operations" in parameters:
            query_pairs = query_heads * shape["rotary_dim"] // 2
            key_pairs = shape["num_kv_heads"] * shape["rotary_dim"] // 2
            expected = sm80_neox_issue_bounds(seq_len, query_pairs, key_pairs, expected_block)
            valid = (valid and hardware_id == "nvidia_a800" and expected_block == 512
                     and all(parameters[name] == count for name, count in expected.items()))
    elif variant == "silu":
        tokens, intermediate = require_shape(shape, ("tok", "intermediate"))
        expected_grid = tokens
        expected_block = min(intermediate, 1024)
        has_issue_lower_bound = "warp_instructions_lower_bound" in parameters
        has_segmented_pipeline = (
            SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER
            in parameters)
        # The independently characterized first/resident/queued services
        # cover the fixed 1024-thread source program at full-device grids
        # 108, 216, and 1024, with grid 256 held out for validation.  Once
        # every SM has an initial CTA, the launch grid contributes only the
        # number of resident/queued cohorts; it does not select a different
        # source program.
        physical_compute_units = configured_compute_units(hardware_id)
        segmented_pipeline_domain = (
            tokens >= physical_compute_units and expected_block == 1024)
        valid = (
            has_issue_lower_bound
            and has_segmented_pipeline == segmented_pipeline_domain
            and (
                not has_segmented_pipeline
                or parameters[
                    SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER
                ] == 1.0
            )
            and (
                not has_issue_lower_bound
                or parameters["warp_instructions_lower_bound"]
                == source_bound_silu_issue_lower_bound(
                    shape, expected_block)
            ))
    elif variant == "elementwise_pytorch_vec4":
        elements, = require_shape(shape, ("element_count",))
        expected_grid = ceil_div(elements, 1024)
        expected_block = 128
        operation = require_non_empty_string(attributes, "operation")
        valid = (
            operation in ("add", "mul")
            and elements % 1024 in (0, 512)
            and parameters["warp_instructions"]
            == source_bound_pytorch_vec4_elementwise_issue(
                shape, expected_block, operation)
            and (
                elements % 1024 != 0
                or parameters[
                    SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER] == 4.0
            ))
    elif is_flash_attention_copy:
        expected_grid = grid
        expected_block = 128
        expected_issue = source_bound_flash_attention_copy_issue(
            shape, dtype, grid, block)
        valid = parameters["warp_instructions"] == expected_issue
    elif variant in ("kv_cache", "kvcache", "paged_kv_cache"):
        seq_len, kv_heads, head_dim = require_shape(
            shape, ("seq_len", "num_kv_heads", "head_dim"))
        elements_per_token = kv_heads * head_dim
        vector_packs = elements_per_token // 8
        expected_grid = seq_len
        expected_block = min(elements_per_token, 512)
        has_residency = (
            SOURCE_BOUND_RESIDENT_CTAS_PER_UNIT_PARAMETER in parameters)
        valid = (
            elements_per_token % 8 == 0
            and vector_packs <= expected_block
            and vector_packs % 32 == 0
            and parameters[
                SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER
            ] == float(ceil_div(vector_packs, 32))
            and has_residency == (expected_block == 512)
            and (
                not has_residency
                or parameters[
                    SOURCE_BOUND_RESIDENT_CTAS_PER_UNIT_PARAMETER] == 2.0
            ))
    else:
        raise ValueError(
            "source-bound memory-dependency task has an unsupported Vector "
            f"variant: {variant!r}")
    if grid != expected_grid or block != expected_block or not valid:
        raise ValueError(
            "source-bound memory-dependency task disagrees with its exact "
            "source launch identity")
    read_source_required = (
        (variant == "rmsnorm" and shape["hidden"] % 256 == 0)
        or (variant == "add_rmsnorm" and shape["hidden"] % 256 == 0)
        or variant == "silu"
        or (variant == "elementwise_pytorch_vec4"
            and shape["element_count"] % 1024 == 0)
        or variant in ("rope", "kv_cache", "kvcache", "paged_kv_cache")
    )
    if read_source_required and read_parameter not in parameters:
        raise ValueError(
            "source-bound memory-dependency task exact source identity "
            "requires L2 read transaction geometry")
    if read_parameter in parameters:
        if variant == "rmsnorm":
            expected_read_transactions = 2.0
            read_domain_valid = shape["hidden"] % 256 == 0
        elif variant == "add_rmsnorm":
            expected_read_transactions = 32.0
            read_domain_valid = shape["hidden"] % 256 == 0
        elif variant == "silu":
            expected_read_transactions = 4.0
            read_domain_valid = block == 1024
        elif variant == "rope":
            _, query_heads, kv_heads, _, rotary_dim = require_shape(
                shape,
                ("seq_len", "num_query_heads", "num_kv_heads",
                 "head_dim", "rotary_dim"))
            key_present = require_boolean(attributes, "key_present")
            query_pairs = query_heads * rotary_dim // 2
            key_pairs = (
                kv_heads * rotary_dim // 2 if key_present else 0)
            expected_read_transactions = 8.0
            read_domain_valid = (
                query_pairs % block == 0
                and (not key_present
                     or key_pairs % 32 == 0))
        elif variant == "elementwise_pytorch_vec4":
            expected_read_transactions = 32.0
            read_domain_valid = shape["element_count"] % 1024 == 0
        elif is_flash_attention_copy:
            expected_read_transactions = 8.0
            read_domain_valid = True
        elif variant in ("kv_cache", "kvcache", "paged_kv_cache"):
            expected_read_transactions = 16.0
            read_domain_valid = True
        else:
            raise ValueError(
                "source-bound L2 read transactions have an unsupported "
                f"Vector variant: {variant!r}")
        if (not read_domain_valid
                or parameters[read_parameter]
                != expected_read_transactions):
            raise ValueError(
                "source-bound L2 read transactions disagree with the exact "
                "tail-free source transaction geometry")
