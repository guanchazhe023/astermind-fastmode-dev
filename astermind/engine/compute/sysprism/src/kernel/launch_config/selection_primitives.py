"""Shared data and shape primitives for hardware launch selectors."""

import math
import re
from typing import Dict, Iterable, List, Mapping, Tuple

from astermind.engine.compute.sysprism.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.sysprism.src.kernel.launch_config.launch_program import BlockStageProgram, IndexedRowsProgram, StripedCopyProgram
from astermind.engine.compute.sysprism.src.kernel.launch_config.fused_moe_tiling import derive_fused_moe_tiling


class UnboundGemmLaunch(ValueError):
    """The selected native GEMM program cannot represent these operand extents."""


class UnboundMLALaunch(NotImplementedError):
    """The requested MLA geometry has no launch in the provider's source domain."""


_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


NORM_SQUARE_ACCUMULATE_OPERATIONS_PER_ELEMENT = 2.0
NORM_OUTPUT_MULTIPLY_OPERATIONS_PER_ELEMENT = 2.0


CANN_8_5_1_NORM_FULL_ROW_UB_ELEMENTS = 12_288
_CANN_8_5_1_NORM_BF16_ELEMENTS_PER_BLOCK = 16


def cann_rmsnorm_num_col_align(hidden: int) -> int:
    """Return the CANN 8.5.1 RMSNorm ``numColAlign`` for a BF16 column count.

    ``rms_norm_tiling.cpp:372`` rounds ``numCol`` up to the dtype block, which
    ``SetByDtype`` fixes at sixteen elements for BF16.
    """

    if hidden <= 0:
        raise ValueError("CANN RMSNorm numColAlign requires positive columns")
    return ceil_div(
        hidden, _CANN_8_5_1_NORM_BF16_ELEMENTS_PER_BLOCK
    ) * _CANN_8_5_1_NORM_BF16_ELEMENTS_PER_BLOCK


def cann_rmsnorm_split_d_tile_elements(hidden: int) -> int:
    """Return the CANN 8.5.1 BF16 Split-D tiler's column tile width."""

    max_tile = CANN_8_5_1_NORM_FULL_ROW_UB_ELEMENTS
    if cann_rmsnorm_num_col_align(hidden) <= max_tile:
        raise ValueError("CANN RMSNorm Split-D requires more than one tile")
    alignment = _CANN_8_5_1_NORM_BF16_ELEMENTS_PER_BLOCK
    tile_count = ceil_div(hidden, max_tile)
    tile_elements = ceil_div(hidden, tile_count * alignment) * alignment
    while 0 < hidden % tile_elements < alignment:
        tile_elements -= alignment
    return tile_elements


def k3_cache_insert_warps(rows, heads, *, query):
    """vLLM 0.30 launchPdlSlots. Only short absorbed queries split a row."""
    split = 3 if query and rows <= 64 else 1
    warps_per_token = (heads + 1) * split
    # Both CUDA kernels index the global warp and slot within a token as int.
    if warps_per_token >= 2**31 or rows * warps_per_token > 2**31:
        raise NotImplementedError("K3 cache insert exceeds its signed warp index range")
    return split, warps_per_token


def k3_nope_cache_insert_launch(shape, variant, *, query):
    rows, heads = require_shape(shape, ("rows", "heads"))
    split, warps = k3_cache_insert_warps(rows, heads, query=query)
    algorithm = ("vllm_0_30_sm90_k3_bf16_q_concat_cache_insert" if query
                 else "vllm_0_30_sm90_k3_bf16_k_concat_cache_insert")
    return LaunchConfig(algorithm, (ceil_div(rows * warps, 8), 1, 1), (256, 1, 1),
        execution_variant=variant, parameters={"source_warps_per_row": float(split)})


def row_reduction_stages(name, width, role="compute_reduction", lanes=1):
    """Pairwise row reductions preserve both live operations and dependency depth."""
    stages = []
    while width > 1:
        stages.append((f"{name}_{width}", role, lanes * (width // 2)))
        width = (width + 1) // 2
    return stages


def source_norm_grid_block(shape, variant, runtime):
    """Return the grid and block selected by the source Norm wrapper."""
    rows, hidden = require_shape(shape, ("rows", "hidden"))
    maximum = 1024 if rows < 256 or runtime == "vllm_0_11_0" and variant == "rmsnorm" else 256
    if variant == "rmsnorm":
        width = 1 if runtime == "vllm_0_11_0" else math.gcd(8, hidden)
        threads = min(hidden // width, maximum)
    elif variant == "add_rmsnorm":
        threads = min(hidden, maximum)
    else:
        raise ValueError(f"unexpected source Norm variant {variant!r}")
    return (rows, 1, 1), (threads, 1, 1)


def row_rms_program(launch, rows, hidden, *, fused=False, packed=True, dtype="bf16"):
    """Two native row passes and the CUB sum shared by scalar and vector templates."""
    if launch.grid != (rows, 1, 1) or launch.block[1:] != (1, 1) or packed and hidden % 8:
        raise ValueError("row normalization requires a complete CTA per contiguous 16-bit row")
    threads = launch.block_size
    stages = [("input", "read", (4 if fused else 2) * hidden)]
    if fused:
        stages.append(("add_residual", "compute_fma", hidden))
    stages.append(("sum_squares", "compute_fma", int(NORM_SQUARE_ACCUMULATE_OPERATIONS_PER_ELEMENT * hidden)))
    if fused:
        stages.append(("update_residual", "write", 2 * hidden))
    stages.extend((*row_reduction_stages("block_sum", threads, "compute_fma"),
        ("mean_epsilon", "compute_fma", 2), ("inverse_rms", "compute_sfu", 1),
        ("residual_and_gamma" if fused else "input_and_gamma", "read", 4 * hidden),
        ("affine", "compute_fma", int(NORM_OUTPUT_MULTIPLY_OPERATIONS_PER_ELEMENT * hidden)),
        ("output", "write", 2 * hidden)))
    logical = (8 if fused else 4) * rows * hidden + 2 * hidden
    return BlockStageProgram(((rows, tuple(stages)),), logical,
        ("rms_two_pass_row_worker_with_CUB_sum_dependency", "cold_second_pass_and_gamma_reads",
         f"compiler_vector_width_shuffle_sync_and_{dtype.upper()}_cast_services_unbound"))


TORCH213_FULL_BINARY_REGISTERS = {"add": 34, "mul": 40}
TORCH213_FULL_BINARY_ALGORITHM = "observed_torch213_sm90_full_vec8_binary"


def torch213_model_buffer_copy_offset(shape, dtype, views):
    """Return the SM90 strided iterator's maximum byte offset, or None for a dense transfer.

    ATen's no-cast BF16 and FP16 iterators move the same two bytes per
    element. A warp stripe must not cross a gap between row slabs.
    """
    if not isinstance(views, (tuple, list)) or len(views) != 5:
        raise ValueError("Torch model-buffer copy requires two same-type views")
    dims, src, dst, src_offset, dst_offset = views
    if (not isinstance(dims, (tuple, list)) or not dims
            or any(type(n) is not int or n <= 0 for n in dims)
            or math.prod(dims) != shape["element_count"] or dims[0] != shape["rows"]
            or math.prod(dims[1:]) != shape["hidden"]
            or any(type(v) is not int or v < 0 for v in (src_offset, dst_offset))):
        raise ValueError("Torch model-buffer copy dimensions disagree with the payload")
    if any(not isinstance(s, (tuple, list)) or len(s) != len(dims) for s in (src, dst)):
        raise ValueError("Torch model-buffer copy requires all strides")
    # expand(-1, C, -1).contiguous() in V4.1 repeats a dense [R,H] row.
    # TensorIterator keeps H innermost; repeated loads are charged per stream.
    broadcast_source = (dtype in ("bf16", "fp16") and len(dims) == 3
        and tuple(src) == (dims[-1] * 2, 0, 2) and tuple(dst) == (dims[1] * dims[2] * 2, dims[2] * 2, 2))
    # Rank-major all-gather -> token-major contiguous rows. Keep the
    # two leading axes separate so every contiguous inner shard is read
    # from its source rank's backing. A full warp stripe never spans ranks.
    token_rank_transpose = False
    if dtype in ("bf16", "fp16") and len(dims) >= 3 and dims[0] > 1 and dims[1] > 1:
        inner = 2 * math.prod(dims[2:])
        tail_strides = tuple(2 * math.prod(dims[axis + 1:]) for axis in range(2, len(dims)))
        token_rank_transpose = (tuple(src) == (inner, dims[0] * inner, *tail_strides)
            and tuple(dst) == (dims[1] * inner, inner, *tail_strides))
        if token_rank_transpose and math.prod(dims[2:]) % 128:
            raise NotImplementedError("Torch rank/token transpose requires aligned complete inner stripes")
    maximum = 0
    strided = False
    for strides in (src, dst):
        width = {"bf16": 2, "fp16": 2, "fp32": 4, "int32": 4, "uint8": 1}[dtype]
        for axis in reversed(range(len(dims))):
            n, stride = dims[axis], strides[axis]
            if broadcast_source and strides is src:
                if axis == 1:
                    strided = True
                    continue
            if type(stride) is not int or stride <= 0:
                raise ValueError("Torch model-buffer copy requires positive byte strides")
            if n > 1 and stride != width:
                transpose_axis = token_rank_transpose and strides is src and axis in (0, 1)
                if not transpose_axis and (axis != 0 or stride < width or stride % 32):
                    raise NotImplementedError("Torch model-buffer copy requires aligned, separate dense row slabs")
                strided = True
            width *= n
        maximum = max(maximum, sum((n - 1) * stride for n, stride in zip(dims, strides, strict=True)))
    if not strided:
        return None
    if dtype not in ("bf16", "fp16"):
        raise NotImplementedError(f"{dtype} model-buffer copies require a dense transfer")
    if shape["hidden"] % 128 or src_offset % 32 or dst_offset % 32:
        raise NotImplementedError("Torch strided model-buffer copy needs aligned whole 128-value row stripes")
    return maximum


def torch213_mla_cat_launch(shape, dtype, attributes):
    """ATen 2.13 Shape.cu, non-contiguous parallel_cat<OpaqueType<2>,64,64>.

    The non-contiguous branch uses 2 * SMs by batch size and 512 threads.
    This is source geometry, independent of compiler register allocation.
    The BMM writes into a fresh token-major tensor. The rotated Q slice
    retains the 192-value parent pitch. From CUDA allocation bases each
    32-lane load and store occupies two full 32-byte sectors, including
    both sides of each output seam.
    """
    rows, hidden, elements = require_shape(shape, ("rows", "hidden", "element_count"))
    views, sms = attributes["torch213_mla_cat_views"], attributes["torch213_cat_sms"]
    if (dtype != "bf16" or type(sms) is not int or sms <= 0 or hidden != 576 or elements != rows * hidden
            or "packed_weight_storage" in attributes or "model_input_shape" in attributes
            or attributes["gather_factor"] != 1 or attributes["index_count"] != 0 or attributes["index_bytes"] != 8
            or attributes["scattered"] is not False or attributes["materialized_output"] is not True
            or not isinstance(views, (tuple, list)) or len(views) != 3
            or any(not isinstance(v, (tuple, list)) or len(v) != 7 or any(type(x) is not int for x in v)
                   for v in views)):
        raise ValueError("Torch2.13 MLA cat needs complete BF16 views and a fresh materialized result")
    tokens, heads = views[0][:2]
    if (tokens <= 0 or heads <= 0 or rows <= 1 or rows != tokens * heads or tuple(map(tuple, views)) != (
            (tokens, heads, 512, heads * 1024, 1024, 2, 0),
            (tokens, heads, 64, heads * 384, 384, 2, 256),
            (tokens, heads, 576, heads * 1152, 1152, 2, 0))):
        raise ValueError("Torch2.13 MLA cat requires the token-major BMM, strided Q slice and fresh output")
    # The dense output bounds all three numels and last element offsets.
    if elements >= 2**31 - 1:
        raise NotImplementedError("Torch2.13 MLA cat requires 32-bit element indexing")

    # CatArrayBatchedCopy uses blockIdx.y for the input, and iterates
    # blockIdx.x * blockDim.x + threadIdx.x by gridDim.x * blockDim.x.
    # Keep every lane's entry predicate, even in blocks with no payload.
    grid_x, threads = 2 * sms, 512
    classes = []
    for label, view in zip(("nope", "rope"), views[:2], strict=True):
        full, tail = divmod(rows * view[2], threads)
        rounds, extra = divmod(full, grid_x)
        for count, loops, partial in ((extra, rounds + 1, 0), (int(bool(tail)), rounds, tail),
                (grid_x - extra - int(bool(tail)), rounds, 0)):
            if not count:
                continue
            stages = [(f"{label}_entry_bound", "compute_alu", threads)]
            for index in range(loops + int(bool(partial))):
                live = threads if index < loops else partial
                stages.extend(((f"{label}_load_{index}", "read", 2 * live),
                               (f"{label}_store_{index}", "write", 2 * live),
                               (f"{label}_loop_bound_{index}", "compute_alu", live)))
            classes.append((count, tuple(stages)))
    program = BlockStageProgram(tuple(classes), 4 * elements, (
        "ATen_2_13_CatArrayBatchedCopy_3D_scalar_grid_stride_aligned_cold_sectors",
        "source_loop_predicates_only_address_lowering_compiled_residency_and_cache_reuse_unobserved"))
    return LaunchConfig("pytorch_2_13_sm90_mla_cat_strided_bf16", (grid_x, 2, 1), (threads, 1, 1),
        parameters={"dynamic_shared_bytes": 0}, execution_variant="gather", source_program=program)


def torch213_full_binary_program(launch, elements, operation):
    """Compiled 128-thread BF16 branch with eight valid outputs per lane."""
    if (elements <= 0 or elements % 1024 or launch.grid != (elements // 1024, 1, 1)
            or launch.block != (128, 1, 1) or operation not in TORCH213_FULL_BINARY_REGISTERS):
        raise ValueError("SM90 full vec8 binary requires 1024 contiguous elements per CTA")
    warps = 4
    # Eight instructions reach the uniform branch. The add entry then
    # loads its scalar multiplier as part of the first address sequence.
    first_load = 15 if operation == "add" else 14
    stages = (
        ("entry", "warp_issue", warps * first_load),
        ("operands", "read", 4096),
        ("load_issue", "warp_issue", warps * 6),
        ("widen", "compute_alu", 128 * 24),
        ("opmath", "compute_fma", 1024),
        ("opmath_issue", "warp_issue", warps * 32),
        ("pack", "warp_issue", warps * 4),
        ("output", "write", 2048),
        ("store_exit_issue", "warp_issue", warps * 2),
    )
    dependencies = {
        "load_issue": (("entry",), ()),
        "widen": (("operands",), ()),
        "opmath": (("operands",), ("widen",)),
        "opmath_issue": (("operands", "load_issue"), ()),
        "pack": (("opmath", "opmath_issue", "widen"), ()),
        "store_exit_issue": (("pack",), ()),
    }
    program = BlockStageProgram(((elements // 1024, stages),), 6 * elements, (
        "torch213_sm90_full_vec8_two_independent_loads_widen_opmath_pack_store",
        "lane_conversions_and_FP32_operations_interleaved_with_aggregate_port_bounds",
        "ordinary_STG128_output_visibility_follows_HWSpec_absolute_store_return_time_unmeasured"),
        disjoint_single_pass=True)
    return program, dependencies


def pytorch_2_8_integer_copy_launch(elements: int, variant: str, architecture: str) -> LaunchConfig:
    """Pinned dynamic-cast Int-to-Long Copy on the verified sm80/sm90 entries.

    Both separately retained cubins use128 threads, four scalar slots and32
    registers. The architecture labels identify those compiled programs;
    this is not an inference that an arbitrary CUDA architecture shares them.
    """
    if architecture not in ("sm80", "sm90"):
        raise ValueError("integer Copy requires a verified Torch2.8 architecture")
    if elements <= 0 or 8 * (elements - 1) > 2**31 - 1:
        raise NotImplementedError("integer cast requires one contiguous 32-bit-indexable iterator")
    return LaunchConfig(algorithm="pytorch_2_8_" + architecture + "_int32_to_int64",
        execution_variant=variant, grid=(ceil_div(elements, 512), 1, 1), block=(128, 1, 1),
        parameters={"registers_per_thread": 32.0, "values_per_thread": 4.0},
        source_program=StripedCopyProgram(4, 4, 8, 4, 1, True))


def tiled_pointwise_program(elements, elements_per_block, element_bytes, operation):
    """Predicated contiguous output tiles with ordered operand and arithmetic phases."""
    if min(elements, elements_per_block, element_bytes) <= 0:
        raise ValueError("pointwise tiles require positive extents")
    reads = 1 if operation == "silu" else 2
    if operation not in ("silu", "mul", "add"):
        raise ValueError("pointwise tile requires a known arithmetic body")
    full, tail = divmod(elements, elements_per_block)
    classes = []
    for count, n in ((full, elements_per_block), (int(bool(tail)), tail)):
        if not count:
            continue
        stages = [("operands", "read", reads * n * element_bytes)]
        if operation == "silu":
            stages.extend((("exp", "compute_sfu", n), ("sigmoid_scale", "compute_fma", 2 * n)))
        else:
            stages.append((operation, "compute_fma", n))
        stages.append(("output", "write", n * element_bytes))
        classes.append((count, tuple(stages)))
    return BlockStageProgram(tuple(classes), (1 + reads) * elements * element_bytes, (
        "source_pointwise_tile_load_arithmetic_store",
        "conversion_address_issue_and_interblock_cache_reuse_unpriced"), disjoint_single_pass=True)


def split_feature_sum_program(elements, topk, elements_per_block, element_bytes):
    """Each block reduces top-k contiguous feature slices onto one output tile."""
    if min(elements, topk, elements_per_block, element_bytes) <= 0:
        raise ValueError("sum requires positive tile and reduction extents")
    full, tail = divmod(elements, elements_per_block)
    classes = []
    for count, n in ((full, elements_per_block), (int(bool(tail)), tail)):
        if not count:
            continue
        stages = []
        for route in range(topk):
            stages.append((f"route_{route}", "read", n * element_bytes))
            if route:
                stages.append((f"accumulate_{route}", "compute_fma", n))
        stages.append(("output", "write", n * element_bytes))
        classes.append((count, tuple(stages)))
    return BlockStageProgram(tuple(classes), element_bytes * elements * (1 + topk), (
        "source_parallel_output_features_with_ordered_routed_row_sum",
        "scalar_conversions_addressing_and_cache_hits_unpriced"))


def fp32_gating_topk_program(tokens, experts, topk, lanes_per_row, rows_per_block):
    """vLLM topkGatingSoftmax over FP32 row chunks in warp subgroups."""
    return gating_topk_program(tokens, experts, topk, lanes_per_row, rows_per_block,
        logits_bytes=4, scale_selected=False, renormalize=False)


def gating_topk_program(tokens, experts, topk, lanes_per_row, rows_per_block, *,
                        logits_bytes, scale_selected, renormalize):
    """One softmax subgroup per row, with the selected-weight epilogue of the caller."""
    if experts % lanes_per_row or not 0 < topk <= experts:
        raise ValueError("specialized gating requires complete row partitions and a valid top-k")
    if logits_bytes not in (2, 4) or type(renormalize) is not bool or type(scale_selected) is not bool:
        raise ValueError("gating requires a typed input and explicit selected-weight epilogue")
    if renormalize and not scale_selected:
        raise ValueError("normalization consumes the selected weights")
    full, tail = divmod(tokens, rows_per_block)
    classes = []
    for count, rows in ((full, rows_per_block), (int(bool(tail)), tail)):
        if not count:
            continue
        values, lanes = rows * experts, rows * lanes_per_row
        stages = [("load_logits", "read", logits_bytes * values)]
        if logits_bytes == 2:
            stages.append(("convert_logits_to_float", "compute_alu", values))
        if values > lanes:
            stages.append(("register_max", "compute_reduction", values - lanes))
        masks = tuple(1 << bit for bit in reversed(range((lanes_per_row - 1).bit_length())))
        for mask in masks:
            stages.append((f"butterfly_max_{mask}", "compute_reduction", lanes))
        stages.extend((("subtract_row_max", "compute_fma", values), ("exp", "compute_sfu", values),
            ("register_sum", "compute_fma", values)))
        for mask in masks:
            stages.append((f"butterfly_sum_{mask}", "compute_fma", lanes))
        stages.extend((("reciprocal", "compute_sfu", lanes), ("normalize", "compute_fma", values)))
        for k in range(topk):
            stages.append((f"register_argmax_{k}", "compute_reduction", values))
            for mask in masks:
                stages.append((f"butterfly_argmax_{k}_{mask}", "compute_reduction", lanes))
            stages.append((f"weight_expert_source_row_{k}", "write", 12 * rows))
            if renormalize:
                stages.append((f"add_selected_{k}", "compute_fma", rows))
            if k + 1 < topk:
                stages.append((f"invalidate_winner_{k}", "compute_alu", rows))
        if scale_selected:
            if renormalize:
                stages.extend((("positive_denominator", "compute_alu", rows),
                               ("selected_reciprocal", "compute_sfu", rows)))
            stages.extend((("read_selected", "read", 4 * rows * topk),
                           ("scale_selected", "compute_fma", rows * topk),
                           ("store_selected", "write", 4 * rows * topk)))
        classes.append((count, tuple(stages)))
    return BlockStageProgram(tuple(classes), tokens * (logits_bytes * experts + 12 * topk),
        ("specialized_topkGatingSoftmax_subgroup_butterfly_and_ordered_winner_removal",
         "compiler_tie_break_shuffle_and_mask_instruction_issue_unpriced"))


def transpose_head_copy_program(queries, heads, dim, tile):
    """MACA CUDALoops_copy.cuh transpose12_copy_64, one float4 per live lane.

    Eight lanes span 64 BF16 features. The other thread dimension selects
    distinct head rows. Each lane depends only on its own source load.
    """
    if min(queries, heads, dim) <= 0 or tile != 64 or dim % tile:
        raise ValueError("transpose12_copy_64 requires complete 64-value BF16 feature tiles")
    full, tail = divmod(heads, 64)
    planes = queries * (dim // tile)
    classes = []
    for blocks, live_heads in ((planes * full, 64), (planes if tail else 0, tail)):
        if blocks:
            payload = live_heads * tile * 2
            classes.append((blocks, (("copy_load", "read", payload),
                                     ("copy_store", "write", payload))))
    return BlockStageProgram(tuple(classes), 4 * queries * heads * dim, (
        "transpose12_source_BF16_plane_tiles_with_all_heads",
        "independent_head_rows_share_memory_ports_native_wave_issue_order_unobserved"))


def strided_block_rows(rows, hidden, launch, *, rows_in_loop, values_per_lane, element_bytes=2):
    """Compile ATen row-index loops into ordered index, table and result traffic.

    indexSelectSmallIndex reads its ID outside its feature loop. LargeIndex
    and indexing iterators read it for each output element. Price issued
    operand bytes without assuming cache locality for input-selected rows.
    """
    grid, threads = launch.grid_size, launch.block_size
    elements = rows * hidden
    extent = hidden if rows_in_loop else elements
    tile = threads * values_per_lane
    full, tail = divmod(extent, tile)
    rounds, longer = divmod(full, grid)
    classes = []
    indices = 0
    for count, complete, remainder in (
            (longer, rounds + 1, 0), (int(bool(tail)), rounds, tail),
            (grid - longer - int(bool(tail)), rounds, 0)):
        if not count:
            continue
        span = complete * tile + remainder
        if span <= 0:
            raise ValueError("indexing launch contains a block outside the source traversal")
        repetitions = rows if rows_in_loop else 1
        stages = []
        for iteration in range(repetitions):
            # A small-index CTA loops its selected IDs with the same lanes.
            # A flat CTA can visit several grid-stride sections of a row.
            # Each source iteration completes its dependent table read/store.
            if rows_in_loop:
                stages.append((f"id_{iteration}", "read", 8 * min(threads, span)))
            for offset in range(0, span, threads):
                n = min(threads, span - offset)
                if not rows_in_loop:
                    stages.append((f"id_{offset}", "read", 8 * n))
                stages.extend(((f"table_{iteration}_{offset}", "read", element_bytes*n),
                    (f"result_{iteration}_{offset}", "write", element_bytes*n)))
        classes.append((count, tuple(stages)))
        indices += count * span * repetitions
    if indices != elements:
        raise ValueError("index workers do not conserve the selected row payload")
    return BlockStageProgram(tuple(classes), 2 * element_bytes * elements + 8 * rows, (
        "source_worker_id_load_before_table_read_and_output_store",
        "per_lane_index_requests_without_inferred_broadcast_or_table_cache_credit",
        "strided_worker_segments_grouped_address_and_control_issue_unpriced"))


def cuda_vocab_embedding_geometry(rows, row_bytes, vector, index_dtype, sms, architecture, *, standalone):
    """vLLM 0.30 csrc/libtorch_stable/vocab_parallel_embedding_kernels.cu::launch."""
    if (architecture not in ("sm80", "sm90")
            or any(type(v) is not int or v <= 0 for v in (rows, row_bytes, vector, sms)) or row_bytes % vector
            or vector not in (1, 2, 4, 8, 16) or index_dtype not in ("int32", "int64")):
        raise ValueError("fused embedding needs valid aligned vectors, token IDs and hardware extent")
    vecs = row_bytes // vector
    return LaunchConfig(f"vllm_0_30_{architecture}_vocab_parallel_embedding_{index_dtype}_vec{vector}",
        (min(ceil_div(vecs, 256), 256), min(rows, 4 * sms), 1), (256, 1, 1),
        execution_variant="vocab_parallel_embedding" if standalone else None, parameters={"dynamic_shared_bytes": 0.0})


def pytorch_2_8_embedding_gather_domain(rows, hidden, vocab, elements, sm_count):
    """Contiguous 16-bit/Long source domain with at most one small-index value/thread."""
    return (rows > 0 and vocab > 0 and elements == rows * hidden
        and hidden > 0 and hidden % 128 == 0 and hidden <= sm_count * 8 * 128
        and max(2 * vocab * hidden, 2 * elements, 8 * rows) < 2**31)


def pytorch_2_8_row_gather_launch(rows, hidden, variant, architecture, *, small_index):
    """Same host geometry, with separately verified sm80/sm90 compiled entries."""
    if architecture not in ("sm80", "sm90") or type(small_index) is not bool:
        raise ValueError("row gather requires a verified architecture and explicit source branch")
    if small_index:
        if variant != "gather" or not 0 < rows <= 16:
            raise ValueError("small-index program requires at most16 embedding rows")
        return LaunchConfig(algorithm="pytorch_2_8_" + architecture + "_embedding_small_index",
            execution_variant=variant, block=(128, 1, 1), grid=(hidden // 128, 1, 1),
            parameters={"registers_per_thread": 24.0, "values_per_thread": 1.0},
            source_program=IndexedRowsProgram(True, 2))
    return LaunchConfig(algorithm="pytorch_2_8_" + architecture + "_vectorized_row_gather",
        execution_variant=variant, grid=(rows, ceil_div(2 * hidden, 4096), 1),
        block=(min(256, 32 * ceil_div(2 * hidden, 16 * 32)), 1, 1),
        parameters={"registers_per_thread": 24.0, "values_per_thread": 8.0},
        source_program=IndexedRowsProgram(False, 16))


_REGULAR_VECTOR_VARIANTS = (
    "rmsnorm", "add_rmsnorm", "elementwise", "rotary", "rope",
    "activation", "silu",
    "kv_cache", "kvcache", "reduce", "gather", "softmax",
    "gemm_reduce", "gemm_elementwise",
)

_CANN_VECTOR_VARIANTS = _REGULAR_VECTOR_VARIANTS + (
    "qkv_rmsnorm_rope",
    "moe_swiglu",
    "moe_init_routing", "moe_init_routing_v2", "moe_init_routing_v3",
    "moe_finalize_routing",
    "moe_compute_expert_tokens", "moe_transpose", "moe_cast",
    "moe_range", "moe_topk", "moe_softmax", "moe_gating",
    "moe_gating_topk", "moe_abs", "moe_token_unpermute",
)

_GPU_VECTOR_VARIANTS = _REGULAR_VECTOR_VARIANTS + (
    "elementwise_pytorch_vec4",
    "moe_topk", "moe_softmax", "moe_gating",
    "moe_act_and_mul", "moe_silu", "moe_mul", "moe_sum", "moe_align",
    "moe_align_opt_128", "moe_align_small_batch",
    "moe_count_and_sort", "moe_reduce", "moe_fill",
    "moe_routing_weight_norm", "moe_routing_weight_scale",
    "moe_routed_id_extent", "moe_expert_map_lookup", "moe_router_logit_cast",
    "moe_routed_id_widen",
    "moe_enable_if",
)


def ceil_div(value: int, divisor: int) -> int:
    for name, item in (("value", value), ("divisor", divisor)):
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"ceil_div {name} must be an integer, got {item!r}")
        if item <= 0:
            raise ValueError(f"ceil_div {name} must be positive, got {item}")
    return (value + divisor - 1) // divisor




def require_shape(shape: Mapping[str, int], names: Iterable[str]) -> Tuple[int, ...]:
    names = tuple(names)
    missing = [name for name in names if name not in shape]
    if missing:
        raise ValueError(f"missing launch shape fields: {', '.join(missing)}")
    raw_values = tuple(shape[name] for name in names)
    invalid_types = {
        name: value for name, value in zip(names, raw_values)
        if isinstance(value, bool) or not isinstance(value, int)
    }
    if invalid_types:
        raise TypeError(
            f"launch shape fields must be integers: {invalid_types}")
    values = raw_values
    if any(value <= 0 for value in values):
        raise ValueError(f"launch shape fields must be positive: {dict(zip(names, values))}")
    return values


def require_dtype(dtype: str, supported: Iterable[str]) -> str:
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("launch selection requires a non-empty dtype")
    normalized = dtype.strip().lower()
    allowed = frozenset(supported)
    if normalized not in allowed:
        raise ValueError(
            f"unsupported launch dtype {normalized!r}; expected "
            f"{sorted(allowed)}")
    return normalized


def require_variant(variant: str, supported: Iterable[str], owner: str) -> str:
    if not isinstance(variant, str) or not variant.strip():
        raise ValueError(f"{owner} launch requires a non-empty variant")
    normalized = variant.strip().lower()
    allowed = frozenset(supported)
    if normalized not in allowed:
        raise ValueError(
            f"unsupported {owner} launch variant {normalized!r}; expected "
            f"{sorted(allowed)}")
    return normalized


def require_cann_vector_variant(variant: str) -> str:
    """Validate vector variants implemented by the CANN launch package."""

    return require_variant(variant, _CANN_VECTOR_VARIANTS, "CANN VECTOR")


def require_gpu_vector_variant(variant: str) -> str:
    """Validate vector variants implemented by GPU launch packages."""

    return require_variant(variant, _GPU_VECTOR_VARIANTS, "GPU VECTOR")


def require_mapping(value: object, context: str) -> Dict[str, object]:
    """Require a JSON object, the shape every launch record is read from."""

    if not isinstance(value, dict):
        raise TypeError(f"{context} must be an object")
    return value


def require_sequence(value: object, context: str) -> List[object]:
    """Require a JSON array, the shape every launch record list is read from."""

    if not isinstance(value, list):
        raise TypeError(f"{context} must be an array")
    return value


def require_exact_fields(
        value: Mapping[str, object], expected: set, context: str) -> None:
    """Require a record's fields to be exactly ``expected``.

    Dataset records are versioned artifacts, so a missing or extra field is a
    contract violation rather than something to default or ignore.
    """

    if set(value) != expected:
        raise ValueError(
            f"{context} fields differ: expected={sorted(expected)}, "
            f"actual={sorted(value)}")


def require_sha256(value: object, context: str) -> str:
    """Require a lowercase SHA256 hex digest."""

    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{context} must be lowercase SHA256 hex")
    return value


def require_boolean(attributes: Mapping[str, object], name: str) -> bool:
    value = attributes[name]
    if not isinstance(value, bool):
        raise ValueError(f"launch attribute {name!r} must be boolean")
    return value


def require_non_empty_string(
        attributes: Mapping[str, object], name: str) -> str:
    value = attributes[name]
    if not isinstance(value, str):
        raise TypeError(f"launch attribute {name!r} must be a string")
    if not value:
        raise ValueError(f"launch attribute {name!r} must not be empty")
    return value


def require_positive_integer(attributes: Mapping[str, object], name: str) -> int:
    value = attributes[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"launch attribute {name!r} must be an integer")
    if value <= 0:
        raise ValueError(f"launch attribute {name!r} must be positive")
    return value


def require_non_negative_integer(
        attributes: Mapping[str, object], name: str) -> int:
    value = attributes[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"launch attribute {name!r} must be an integer")
    if value < 0:
        raise ValueError(f"launch attribute {name!r} cannot be negative")
    return value


def require_paged_kv_cache_contract(
        attributes: Mapping[str, object], *, padded_slot_rows: int | None = None) -> None:
    """Require the source-closed, unquantized paged-KV update semantics."""

    required = {
        "cache_layout",
        "cache_head_layout",
        "kv_cache_dtype",
        "cache_storage_matches_input",
        "slot_mapping_all_valid",
        "vector_copy_base_alignment_bytes",
    }
    missing = required - set(attributes)
    if missing:
        raise ValueError(
            f"KV-cache launch attributes are missing {sorted(missing)}")
    cache_layout = require_non_empty_string(attributes, "cache_layout")
    if cache_layout != "paged":
        raise NotImplementedError(
            "KV-cache launch selection supports only the paged cache layout")
    cache_head_layout = require_non_empty_string(
        attributes, "cache_head_layout")
    if cache_head_layout not in ("hnd", "nhd"):
        raise NotImplementedError(
            "KV-cache launch selection requires cache_head_layout to be "
            "'hnd' or 'nhd'")
    kv_cache_dtype = require_non_empty_string(attributes, "kv_cache_dtype")
    if kv_cache_dtype != "auto":
        raise NotImplementedError(
            "KV-cache launch selection supports only kv_cache_dtype='auto'")
    if not require_boolean(attributes, "cache_storage_matches_input"):
        raise NotImplementedError(
            "KV-cache launch selection requires cache storage to match the "
            "input dtype")
    all_valid = require_boolean(attributes, "slot_mapping_all_valid")
    if "valid_token_count" in attributes:
        valid = require_non_negative_integer(attributes, "valid_token_count")
        if padded_slot_rows is None or valid >= padded_slot_rows or all_valid:
            raise ValueError("paged KV padding requires a bound physical grid and a shorter valid slot prefix")
    elif not all_valid:
        raise NotImplementedError(
            "KV-cache traffic requires every launched slot mapping to be "
            "non-negative")
    alignment = require_positive_integer(
        attributes, "vector_copy_base_alignment_bytes")
    if alignment & (alignment - 1):
        raise ValueError(
            "KV-cache vector_copy_base_alignment_bytes must be a positive "
            "power of two")




def select_analytical_gpu_flash_attention_splits(
        work_items: int, launch_slots: int, num_n_blocks: int,
        max_splits: int = 128) -> int:
    """Apply FlashAttention 2.6.3's source-defined split-KV policy.

    The 80% early-exit and 85%-of-best-wave-efficiency rule are copied from
    Dao-AILab/flash-attention v2.6.3
    ``csrc/flash_attn/flash_api.cpp::num_splits_heuristic``.  They describe the
    production operator's discrete launch selection; neither value is an eval
    threshold or a latency-model parameter.
    """

    if min(work_items, launch_slots, num_n_blocks, max_splits) <= 0:
        raise ValueError("FLASH_ATTN split-selection inputs must be positive")
    if work_items >= 0.8 * launch_slots:
        return 1
    capped_splits = min(max_splits, launch_slots, num_n_blocks)
    efficiency = []
    max_efficiency = 0.0
    for splits in range(1, capped_splits + 1):
        eligible = (
            splits == 1
            or ceil_div(num_n_blocks, splits)
            != ceil_div(num_n_blocks, splits - 1)
        )
        waves = work_items * splits / launch_slots
        value = waves / math.ceil(waves) if eligible else 0.0
        efficiency.append(value)
        max_efficiency = max(max_efficiency, value)
    for splits, value in enumerate(efficiency, start=1):
        if value >= 0.85 * max_efficiency:
            return splits
    raise RuntimeError("FLASH_ATTN split selection found no eligible candidate")


def launch_strategy(attributes: Mapping[str, object]) -> str:
    value = attributes["launch_strategy"]
    if not isinstance(value, str):
        raise ValueError("launch_strategy must be a string")
    normalized = value.strip().lower()
    if normalized not in ("observed", "heuristic"):
        raise ValueError(
            f"unknown launch_strategy {value!r}; expected observed or "
            "heuristic")
    return normalized


def fused_moe_local_expert_count(experts: int, attributes: Mapping[str, object]) -> int:
    """Resolve a launch's local count without inventing a physical rank.

    The legacy equal-shard interface needs only E and EP: every rank has
    exactly E/EP experts. Uneven placement needs an explicit owned interval
    or rank; its base/remainder partition follows the canonical source rule.
    Optional ownership facts, when present, must agree with that rule.
    """
    from astermind.engine.compute.sysprism.src.kernel.kernel_spec import linear_expert_partition

    ep_size = require_positive_integer(attributes, "expert_parallel_size")
    if "expert_rank" in attributes:
        expected = linear_expert_partition(experts, ep_size, attributes["expert_rank"])
    else:
        expected = None
    if "owned_experts" in attributes:
        raw_owned = attributes["owned_experts"]
        if (not isinstance(raw_owned, (list, tuple))
                or any(type(expert) is not int for expert in raw_owned)):
            raise TypeError("FUSED_MOE owned_experts must contain integer expert IDs")
        owned = tuple(raw_owned)
        if expected is not None:
            valid = owned == expected
        else:
            valid = any(owned == linear_expert_partition(experts, ep_size, rank)
                for rank in range(ep_size))
        if not valid:
            raise ValueError("FUSED_MOE owned_experts must match canonical linear expert placement")
        return len(owned)
    if expected is not None:
        return len(expected)
    local_experts, remainder = divmod(experts, ep_size)
    if remainder:
        raise ValueError("uneven FUSED_MOE launch requires explicit expert ownership or rank")
    return local_experts


def select_gpu_fused_moe_launch(
    shape: Mapping[str, int],
    variant: str,
    attributes: Mapping[str, object],
    *,
    block_threads: int,
) -> LaunchConfig:
    """Shared Triton grouped-GEMM launch used by GPU-family backends."""
    tokens, experts, topk, hidden, intermediate = require_shape(
        shape, ("tokens", "experts", "topk", "hidden", "intermediate"))
    projection = require_variant(variant, ("w1", "w2"), "FUSED_MOE")
    if isinstance(block_threads, bool) or not isinstance(block_threads, int):
        raise TypeError("FUSED_MOE block_threads must be an integer")
    if block_threads <= 0:
        raise ValueError("FUSED_MOE block_threads must be positive")
    ep_size = require_positive_integer(attributes, "expert_parallel_size")
    local_experts = fused_moe_local_expert_count(experts, attributes)
    if local_experts == 0:
        raise NotImplementedError("empty expert ranks have a zero contribution rather than a grouped GEMM launch")
    if tokens <= local_experts:
        tile_m, tile_n, tile_k = 16, 32, 64
        group_size_m = 1
    else:
        tile_m, tile_n, tile_k = 64, 64, 32
        group_size_m = 8
    projections = derive_fused_moe_tiling(
        tokens, experts, topk, hidden, intermediate,
        tile_m, tile_n, tile_k, group_size_m=group_size_m,
    )
    parameters = {
        "group_size_m": float(projections[projection]["GSM"]),
        "padded_rows": float(projections[projection]["EM"]),
        "mte2_tile_bytes": 0.0,
        "weight_tile_rows": 0.0,
        "operand_replay_a": 1.0,
        "operand_replay_b": 1.0,
    }
    if ep_size > 1:
        # This repeated launch fact lets the generic predictor distinguish a
        # source-backed rank-local launch from a manually forged EP
        # KernelSpec.  Backends without EP launch evidence never return such
        # a LaunchConfig.
        parameters["expert_parallel_size"] = float(ep_size)
    return LaunchConfig(
        algorithm=f"triton_fused_moe_{projection}",
        grid=(projections[projection]["grid"], 1, 1),
        block=(block_threads, 1, 1),
        tiling=TilingSpec(tile_shape={"m": tile_m, "n": tile_n, "k": tile_k}),
        parameters=parameters,
        execution_variant=projection,
    )


def select_gpu_vector_launch(
    shape: Mapping[str, int], variant: str, attributes: Mapping[str, object],
) -> LaunchConfig:
    del attributes
    execution_variant = require_gpu_vector_variant(variant)
    if execution_variant in ("rmsnorm", "add_rmsnorm"):
        work_items, = require_shape(shape, ("rows",))
        grid = (work_items, 1, 1)
    elif execution_variant.startswith("moe_"):
        tokens, experts, topk, hidden, intermediate = require_shape(
            shape, ("tokens", "experts", "topk", "hidden", "intermediate"))
        if execution_variant.startswith("moe_align"):
            grid = (1, 1, 1)
        elif execution_variant in (
                "moe_count_and_sort", "moe_fill", "moe_enable_if"):
            grid = (ceil_div(tokens * topk + experts, 256), 1, 1)
        elif execution_variant in (
                "moe_act_and_mul", "moe_silu", "moe_mul"):
            grid = (ceil_div(tokens * topk * intermediate, 256), 1, 1)
        elif execution_variant in ("moe_sum", "moe_reduce"):
            grid = (ceil_div(tokens * hidden, 256), 1, 1)
        elif execution_variant in ("moe_topk", "moe_softmax", "moe_gating"):
            grid = (ceil_div(tokens * experts, 256), 1, 1)
        elif execution_variant in (
                "moe_routing_weight_norm", "moe_routing_weight_scale",
                "moe_routed_id_extent", "moe_expert_map_lookup",
                "moe_router_logit_cast", "moe_routed_id_widen"):
            grid = (ceil_div(tokens * topk, 256), 1, 1)
        else:
            raise ValueError(
                f"unhandled GPU MoE auxiliary launch: {execution_variant!r}")
    else:
        work_items, = require_shape(shape, ("element_count",))
        grid = (ceil_div(work_items, 256), 1, 1)
    block = 256
    return LaunchConfig(
        algorithm=execution_variant,
        grid=grid,
        block=(block, 1, 1),
        execution_variant=execution_variant,
    )
