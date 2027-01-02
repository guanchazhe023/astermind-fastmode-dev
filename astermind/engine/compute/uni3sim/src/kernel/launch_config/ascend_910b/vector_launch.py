"""Huawei 910B vector AIV launch geometry."""

from bisect import bisect_right
from collections import Counter
from dataclasses import replace
from heapq import heapify, heappop, heappush
from itertools import accumulate
from math import lcm
from typing import Mapping, Optional

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import VectorCoreStageProgram
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    CANN_8_5_1_NORM_FULL_ROW_UB_ELEMENTS, cann_rmsnorm_num_col_align,
    ceil_div, launch_strategy, require_cann_vector_variant, require_dtype,
    require_non_empty_string, require_paged_kv_cache_contract,
    require_positive_integer, require_shape)
from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    AIV_FP32_REPEATED_MERGE_SERVICES,
    CANN_ROTARY_MUL_ALGORITHM, CANN_ROTARY_MUL_HEAD_ATTRIBUTE,
    aiv_b32_scatter_geometry, aiv_ub_dma_geometry,
    SOURCE_CANN_BF16_ELEMENTWISE_DAG_PARAMETER,
    SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER,
    SOURCE_CANN_ROPE_INDEX_SELECT_COUNT_PARAMETER,
    SOURCE_VLLM_ASCEND_SPLIT_QKV_RMSNORM_ROPE_PROGRAM_PARAMETER,
)
from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import runtime_lru_cache


_CANN_TRANSPOSE_UB_BYTES = 192 * 1024  # Installed INT32 ND dynamic tiler and TIK arena layout.
# CANN 8.5.1 RmsNorm host tiler, ``rms_norm_tiling.cpp``: the BF16 block
# (:372 with SetByDtype), the MERGE_N selection bound SMALL_REDUCE_NUM (:47),
# the UB reservation UB_USED (:36, :362), the MERGE_N row-buffer weights
# (:543), and the is_performance rank/extent bounds (:72-74, :504).
_CANN_8_5_1_NORM_SMALL_REDUCE_NUM = 2_000
_CANN_8_5_1_NORM_UB_RESERVED_BYTES = 1_024
_CANN_8_5_1_NORM_MERGE_N_COL_ALIGN_WEIGHT = 16
_CANN_8_5_1_NORM_MERGE_N_ROW_OVERHEAD_BYTES = 260
_CANN_8_5_1_NORM_MERGE_N_PERFORMANCE_MAX_COLUMNS = 5_120
_CANN_8_5_1_NORM_MERGE_N_PERFORMANCE_MAX_LEADING = 512
_CANN_8_5_1_NORM_MERGE_N_PERFORMANCE_MAX_SECOND = 8
_CANN_NORM_GROUPED_INPUT_MATERIALIZATION = "grouped_strided_to_contiguous"
_CANN_8_5_1_NORM_SPLIT_D_ROW_FACTOR = 64
_CANN_8_5_1_RMS_RSTD_VALUES_PER_TRANSACTION = 8
_CANN_8_5_1_RMS_RSTD_TRANSACTION_BYTES = 32
_CANN_8_5_1_ADD_RMS_KEY30_MIN_HIDDEN = 2_001
_CANN_8_5_1_RMSNORM_TILING_PAYLOAD_BYTES = 28
_CANN_8_5_1_ADD_RMSNORM_TILING_PAYLOAD_BYTES = 80
_CANN_8_5_1_ELEMENTWISE_TILING_PAYLOAD_BYTES = 56
_CANN_8_5_1_RESHAPE_CACHE_EQUAL_KEY = 200_000_000
_CANN_8_5_1_RESHAPE_CACHE_FALLBACK_KEY = 202_000_000
_CANN_8_5_1_RESHAPE_CACHE_FAST_TOKEN_LIMIT = 999
_CANN_8_5_1_RESHAPE_CACHE_BLOCK_BYTES = 32
_CANN_8_5_1_ROPE_LARGE_TOKEN_THRESHOLD = 64
_CANN_8_5_1_ROPE_BF16_SLICE_ELEMENTS = 4_096
_CANN_8_5_1_ROPE_BF16_ALIGN_SLICE_ELEMENTS = 2_048
_CANN_8_5_1_ROPE_ROTARY_COEFFICIENT = 2
_CANN_8_5_1_ROPE_COS_FORMAT = 0
_CANN_8_5_1_ROPE_VECTOR_REPEAT_ELEMENTS = 64


def _cann_rope_source_tiling_key(seq_len, head_dim):
    """Replay ATB BF16 RoPE's shape-derived CANN tiling key."""
    return (
        24
        if (seq_len >= _CANN_8_5_1_ROPE_LARGE_TOKEN_THRESHOLD
            and head_dim % (
                _CANN_8_5_1_ROPE_ROTARY_COEFFICIENT * 16) == 0)
        else 22)


_CANN_8_5_1_GATHER_V3_TILING_PAYLOAD_BYTES = 192
_CANN_8_5_1_GATHER_V3_DIRECT_KEY = 10_330
_CANN_8_5_1_ELEMENTWISE_BLOCK_ALIGNMENT = 128
_CANN_8_5_1_ELEMENTWISE_MIN_BLOCK_ELEMENTS = 1_024
_CANN_8_5_1_ELEMENTWISE_MULTICORE_MIN_ELEMENTS = 1_536
_CANN_8_5_1_ADD_DOUBLE_BUFFER_BLOCK_MIN = 12_288
_CANN_8_5_1_ADD_DOUBLE_BUFFER_MAX_TILE = 6_016
_CANN_8_5_1_MUL_N_BUFFER_MAX_TILE = 9_728
_CANN_8_5_1_ELEMENTWISE_INPUT_PING_PONG_SLOTS = 2
_CANN_8_5_1_ELEMENTWISE_SOURCE_MAX_ELEMENTS = 16_777_216
# MulXfp16Op's dynamic ND broadcast compiler metadata for Ascend910B2.
_CANN_ROTARY_MUL_UB_ELEMENTS = 9_760
_CANN_ROTARY_MUL_COLUMNS = 64
_CANN_ROTARY_MUL_AIV_COUNT = 48
CANN_COMPARE_CAST_ALGORITHMS = {
    "notequal_int32_bool": "aclnn_notequal_int32_bool",
    "cast_bool_bf16": "aclnn_cast_bool_bf16",
}
_CANN_MOE_COMPUTE_EXPERT_TOKENS_SORTED_BOUND = 12_000
_CANN_MOE_COMPUTE_EXPERT_TOKENS_EXPERT_BOUND = 256
_CANN_MOE_COMPUTE_EXPERT_TOKENS_SPECIAL_SORTED = 65_536
_CANN_MOE_COMPUTE_EXPERT_TOKENS_SPECIAL_EXPERTS = 8
_CANN_MOE_COMPUTE_EXPERT_TOKENS_MAX_SORTED = 1 << 24
_CANN_MOE_COMPUTE_EXPERT_TOKENS_MAX_EXPERTS = 2_048
_CANN_MOE_FINALIZE_ROUTING_BF16_NO_BIAS_TILING_KEY = 20_036
_CANN_MOE_COMPUTE_EXPERT_TOKENS_EVIDENCE_REFERENCE = (
    "microbench/ascend_910b/references/"
    "moe_compute_expert_tokens_public_source.json")
_CANN_MOE_COMPUTE_EXPERT_TOKENS_EVIDENCE_SHA256 = (
    "d5973c750e4ca2df9640d487a774e6eb079b95c15add53cf439349f9ceea597a")
_CANN_MOE_CAST_ROLES = ("topk_ids", "expert_tokens", "finalize_weights")
_CANN_MOE_INIT_ROUTING_VARIANTS = (
    "moe_init_routing", "moe_init_routing_v2", "moe_init_routing_v3")
_CANN_8_5_0_SWIGLU_UB_BYTES = 196_608
_CANN_8_5_0_SWIGLU_BF16_BYTES = 2
_CANN_8_5_0_SWIGLU_UB_ALIGNMENT_BYTES = 32
_CANN_8_5_0_SWIGLU_L2_CACHE_LINE_BYTES = 512
_CANN_8_5_0_SWIGLU_COPY_MAX_BLOCK_COUNT = 4_095
_CANN_8_5_0_SWIGLU_COPY_MAX_BLOCK_LENGTH = 65_535
_CANN_8_5_0_SWIGLU_QUEUE_COUNT = 3
_CANN_8_5_0_SWIGLU_BF16_BUFFER_COUNT = 2
_VLLM_ASCEND_SPLIT_QKV_RMSNORM_ROPE_UB_BYTES = 85 * 1024


def _reshape_cache_source_tiling_key(
        seq_len: int, num_kv_heads: int, head_dim: int) -> int:
    """Return the CANN 8.5.1 ReshapeAndCache key for one concrete shape."""

    token_bytes = num_kv_heads * head_dim * 2
    if (seq_len <= _CANN_8_5_1_RESHAPE_CACHE_FAST_TOKEN_LIMIT
            and token_bytes % _CANN_8_5_1_RESHAPE_CACHE_BLOCK_BYTES == 0):
        return _CANN_8_5_1_RESHAPE_CACHE_EQUAL_KEY
    return _CANN_8_5_1_RESHAPE_CACHE_FALLBACK_KEY


def transpose_scenario11_worker_tiles(
        tokens: int, topk: int, cores: int) -> tuple[tuple[tuple[int, int], ...], ...] | None:
    """Return per-AIV input rectangles for the narrow aligned legacy INT32 transpose."""
    # The rank-2 host predicate at 0x18fdcf8 admits two block-aligned axes
    # with at most 65534 blocks per axis. Subkilobyte tensors select key 6.
    # Below 128 rows, the height is a single tile (0x191a7b0..0x191a7c4).
    if (cores != 48 or not 0 < topk < 128 or tokens <= 0
            or topk % 8 or tokens % 8 or tokens // 8 > 65534 or topk * tokens < 256):
        return None
    width = min(tokens, 176)  # 6144-block UB, INT32 path at 0x1919ba4.
    full, tail = divmod(tokens, width)
    # The dispatcher compares the full-tile aspect ratio against the
    # worker grid at 0x1919794..0x19197fc. Strict improvement retains
    # the first equally close candidate. Empty grid slots retain their IDs.
    candidates = (*range(1, cores // 2 + 1), cores)
    columns = min(candidates, key=lambda count: abs(count / (cores // count) - full))
    stride = cores // columns
    active = min(columns, full)
    quotient, remainder = divmod(full, active)
    workers = [()] * cores
    for i in range(active):
        tiles = ((topk, width),) * (quotient + int(i < remainder))
        if tail and i == active - 1:
            tiles += ((topk, tail),)
        workers[i * stride] = tiles
    return tuple(workers)


def transpose_scenario6_workers(
        tokens: int, topk: int, cores: int) -> tuple[tuple[int, int], ...] | None:
    """Select CANN 8.5.1 legacy Transpose for INT32 ND [topk,tokens], perm [1,0].

    ReduceAxisV2 (liboptiling.so 0x190534c) selects scenario 6 below
    1024 input bytes and appends a unit axis. UpdateCoreNum (0x1904f08)
    assigns complete 32-byte blocks to active AIVs, with one AIV for a
    sub-block input. The scenario-2 partition helper at 0x18fa990 spreads
    the remaining elements across the leading workers. The launch grid
    still includes all 48 AIVs.
    """
    records = topk * tokens
    if cores != 48 or min(topk, tokens) < 2 or records * 4 >= 1024:
        return None
    active = max(1, min(cores, records // 8))
    quotient, remainder = divmod(records, active)
    workers = []
    base = 0
    for worker in range(active):
        count = quotient + int(worker < remainder)
        # In TilingDataScenario2 (0x1905ee0..0x1905fc8), a prefix before
        # the final eight records can use the head, body or tail loops.
        # The single tail group is guaranteed when it starts at coordinate
        # zero and finishes before the end of the topk axis.
        if count > 8 and (base % topk != 0 or count - 8 >= topk):
            return None
        workers.append((base, count))
        base += count
    return tuple(workers)


def select_cann_public_rope_gather_v3_tiling(
        tokens: int, head_dim: int, dtype_bytes: int, vector_cores: int):
    """Return the CANN 8.5.1 GatherV3 program for public RoPE cache rows.

    ``torch_npu._npu_rotary_embedding`` calls IndexSelect twice on the public
    two-dimensional BF16 cos/sin cache.  CANN 8.5.1 launch captures at output
    token counts 1820, 1821, 2048, 2963, 3869 and 8192, including the Llama
    131072-row cache, all select the direct-row Tmpl0/10330 program with one
    output partition per AIV.  The full cache row count therefore does not
    select the all-cache or Robin programs for this ABI.  The returned fields
    are launch facts consumed identically by Dataset and Serving; no duration
    enters this selector.
    """

    for name, value in (
            ("tokens", tokens), ("head_dim", head_dim),
            ("dtype_bytes", dtype_bytes), ("vector_cores", vector_cores)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"CANN GatherV3 {name} must be an integer")
        if value <= 0:
            raise ValueError(f"CANN GatherV3 {name} must be positive")
    if dtype_bytes != 2:
        raise ValueError("public CANN RoPE GatherV3 requires BF16 rows")

    return {
        "tiling_key": _CANN_8_5_1_GATHER_V3_DIRECT_KEY,
        "real_core_num": min(tokens, vector_cores),
        "selected_row_bytes": tokens * head_dim * dtype_bytes,
        "tiling_payload_bytes": _CANN_8_5_1_GATHER_V3_TILING_PAYLOAD_BYTES,
    }


def _aligned_elementwise_factor(value: int) -> int:
    return (ceil_div(value, _CANN_8_5_1_ELEMENTWISE_BLOCK_ALIGNMENT)
            * _CANN_8_5_1_ELEMENTWISE_BLOCK_ALIGNMENT)


def _cann_rmsnorm_rstd_transfer_bytes(
        rows: int, rows_per_core: int, work_items: int) -> int:
    """Return the source-defined physical key-0/1 rstd DMA payload.

    CANN RMSNorm writes one FP32 rstd value per logical row, but its
    ``DataCopyCustom`` output is issued in at least one 32-byte transaction
    (eight FP32 values) for every AIV-owned row extent.  This is transfer
    geometry, distinct from the public logical rstd tensor size.
    """

    if rows <= 0 or rows_per_core <= 0 or work_items <= 0:
        raise ValueError("CANN RMSNorm rstd transfer requires positive rows")
    last_rows = rows - (work_items - 1) * rows_per_core
    if last_rows <= 0 or last_rows > rows_per_core:
        raise ValueError(
            "CANN RMSNorm rstd transfer worker ownership is inconsistent")
    worker_rows = (rows_per_core,) * (work_items - 1) + (last_rows,)
    return sum(
        ceil_div(row_count, _CANN_8_5_1_RMS_RSTD_VALUES_PER_TRANSACTION)
        * _CANN_8_5_1_RMS_RSTD_TRANSACTION_BYTES
        for row_count in worker_rows)


def _cann_rmsnorm_merge_n_row_factor(hidden: int, hardware):
    """Return the MERGE_N row-group extent, or ``None`` outside that mode.

    ``rms_norm_tiling.cpp:524-526`` selects ``MODE_MERGE_N`` for every
    Ascend 910B RMSNorm whose ``numColAlign`` is at most
    ``SMALL_REDUCE_NUM`` (``:47``), after and overriding the Split-D test.
    ``:540-545`` then fixes the row group at
    ``rowFactor = ubSize / (numColAlign * 16 + 260)`` over the ``UB_USED``
    remainder of physical UB (``:36``, ``:362``).  All of these are discrete
    host-tiler facts.
    """

    num_col_align = cann_rmsnorm_num_col_align(hidden)
    if num_col_align > _CANN_8_5_1_NORM_SMALL_REDUCE_NUM:
        return None
    unified_buffer_bytes = int(
        hardware.resource_by_role("ub").size_bytes)
    usable_bytes = unified_buffer_bytes - _CANN_8_5_1_NORM_UB_RESERVED_BYTES
    row_buffer_bytes = (
        num_col_align * _CANN_8_5_1_NORM_MERGE_N_COL_ALIGN_WEIGHT
        + _CANN_8_5_1_NORM_MERGE_N_ROW_OVERHEAD_BYTES)
    row_factor = usable_bytes // row_buffer_bytes
    if row_factor <= 0:
        raise ValueError(
            "CANN RMSNorm MERGE_N row factor must be positive")
    return row_factor


def _cann_rmsnorm_merge_n_row_groups(
        rows: int, rows_per_core: int, work_items: int, row_factor: int):
    """Return the per-AIV MERGE_N row-group extents.

    ``rms_norm_tiling.cpp:554-557`` derives ``rowLoop``/``rowTail`` from
    ``blockFactor`` and ``rowFactor`` separately for the tail AIV, and
    ``KernelRmsNormMergeN::Process`` (``:91-94``) runs ``rowLoop - 1`` full
    groups followed by the tail group.
    """

    if rows <= 0 or rows_per_core <= 0 or work_items <= 0 or row_factor <= 0:
        raise ValueError("CANN RMSNorm MERGE_N groups require positive rows")
    last_rows = rows - (work_items - 1) * rows_per_core
    if last_rows <= 0 or last_rows > rows_per_core:
        raise ValueError(
            "CANN RMSNorm MERGE_N worker ownership is inconsistent")
    groups = []
    for worker_rows in (
            (rows_per_core,) * (work_items - 1) + (last_rows,)):
        row_loop = ceil_div(worker_rows, row_factor)
        tail = worker_rows - (row_loop - 1) * row_factor
        groups.append((row_factor,) * (row_loop - 1) + (tail,))
    return tuple(groups)


def _cann_rmsnorm_merge_n_rstd_transfer_bytes(
        rows: int, rows_per_core: int, work_items: int,
        row_factor: int) -> int:
    """Return the physical MERGE_N rstd DataCopyCustom payload.

    ``KernelRmsNormMergeN::CopyOutRstd`` issues one transfer of the current
    group's row count, so the 32-byte minimum transaction applies once per row
    group rather than once per AIV extent.
    """

    return sum(
        ceil_div(group_rows, _CANN_8_5_1_RMS_RSTD_VALUES_PER_TRANSACTION)
        * _CANN_8_5_1_RMS_RSTD_TRANSACTION_BYTES
        for worker_groups in _cann_rmsnorm_merge_n_row_groups(
            rows, rows_per_core, work_items, row_factor)
        for group_rows in worker_groups)


def _cann_rmsnorm_merge_n_performance_flag(
        rows: int, hidden: int, attributes: Mapping[str, object]) -> int:
    """Return the host-tiler ``is_performance`` flag for a MERGE_N launch.

    ``rms_norm_tiling.cpp:503-507`` sets the flag from the *input tensor rank
    and leading extents*, never from a duration: a two- or three-dimensional x
    with a one-dimensional gamma, ``numCol <= 5120``, a leading dimension of at
    most 512 (and, when x is three-dimensional, a second dimension of at most
    8), and a BF16/FP16 non-mixed dtype.  ``KernelRmsNormMergeN`` reads it at
    ``:79`` and uses it to skip ``BroadCastGamma`` and to replace the two
    per-group ``BroadCast`` calls with ``Brcb``/``repeatByRow``.

    The NORM lowering publishes a grouped input materialization exactly when
    the caller passes the three-dimensional per-head view; every other NORM
    source is the two-dimensional token-major tensor.
    """

    if hidden > _CANN_8_5_1_NORM_MERGE_N_PERFORMANCE_MAX_COLUMNS:
        return 0
    if "input_materialization" in attributes:
        if attributes["input_materialization"] != (
                _CANN_NORM_GROUPED_INPUT_MATERIALIZATION):
            raise ValueError(
                "unsupported Norm input materialization for CANN MERGE_N: "
                f"{attributes['input_materialization']!r}")
        outer_groups = require_positive_integer(
            attributes, "input_outer_groups")
        rows_per_group = require_positive_integer(
            attributes, "input_rows_per_group")
        physical_rows = (attributes["model_input_shape"]["rows"]
            if "model_input_shape" in attributes else rows)
        if outer_groups * rows_per_group != physical_rows:
            raise ValueError(
                "CANN RMSNorm grouped input extents disagree with rows")
        return int(
            outer_groups
            <= _CANN_8_5_1_NORM_MERGE_N_PERFORMANCE_MAX_LEADING
            and rows_per_group
            <= _CANN_8_5_1_NORM_MERGE_N_PERFORMANCE_MAX_SECOND)
    return int(rows <= _CANN_8_5_1_NORM_MERGE_N_PERFORMANCE_MAX_LEADING)


def select_cann_elementwise_tiling(        elements: int, operation: str, vector_cores: int):
    """Return CANN 8.5.1 TBE Add/Mul ownership and UB queue facts.

    The formulas reproduce the vendor AutoTiling result for the supported
    BF16 one-dimensional domain.  They use only the shipped TBE scheduler's
    alignment/capacity rules and decoded host tiling payload fields; no kernel
    duration or performance counter participates.  The source loop always
    selects input storage with ``tile_index & 1``: two physical ping/pong
    slots per input stream.  This is distinct from the Mul q4/q1 published
    steady-service admission depth, which remains four source tiles.
    """

    if isinstance(elements, bool) or not isinstance(elements, int):
        raise TypeError("CANN elementwise element count must be an integer")
    if elements <= 0:
        raise ValueError("CANN elementwise element count must be positive")
    if operation not in ("add", "mul"):
        raise ValueError(
            f"unsupported source-closed CANN elementwise operation: {operation!r}")
    if isinstance(vector_cores, bool) or not isinstance(vector_cores, int):
        raise TypeError("CANN elementwise Vector core count must be an integer")
    if vector_cores <= 0:
        raise ValueError("CANN elementwise Vector core count must be positive")
    if elements > _CANN_8_5_1_ELEMENTWISE_SOURCE_MAX_ELEMENTS:
        return None

    if elements < _CANN_8_5_1_ELEMENTWISE_MULTICORE_MIN_ELEMENTS:
        block_factor = elements
        block_dim = 1
    else:
        block_factor = max(
            _CANN_8_5_1_ELEMENTWISE_MIN_BLOCK_ELEMENTS,
            _aligned_elementwise_factor(ceil_div(elements, vector_cores)),
        )
        block_dim = ceil_div(elements, block_factor)

    if operation == "add":
        if block_factor >= _CANN_8_5_1_ADD_DOUBLE_BUFFER_BLOCK_MIN:
            tiling_key = 210_010_000
            input_queue_depth = 2
            # ``AddWithCastCompute`` is emitted through the LEVEL_2
            # ``BroadcastOneDimSch``.  Its two CopyIn nodes receive the
            # scheduler's ping/pong buffers, but the single CopyOut node does
            # not: ``GetBufferIdsImpl`` creates PongMte3 buffers only for
            # LEVEL_0.  Do not turn the tiler's multi-tile selection into a
            # fictitious second VECOUT credit.
            output_queue_depth = 1
            tile_count = ceil_div(
                block_factor, _CANN_8_5_1_ADD_DOUBLE_BUFFER_MAX_TILE)
            ub_factor = _aligned_elementwise_factor(
                ceil_div(block_factor, tile_count))
        else:
            tiling_key = 210_000_000
            input_queue_depth = 1
            output_queue_depth = 1
            ub_factor = block_factor
    elif operation == "mul":
        if block_dim == 1:
            tiling_key = 210_000_000
            input_queue_depth = 1
            output_queue_depth = 1
            ub_factor = block_factor
        else:
            tiling_key = 210_020_000
            input_queue_depth = 4
            output_queue_depth = 1
            tile_count = ceil_div(
                block_factor, _CANN_8_5_1_MUL_N_BUFFER_MAX_TILE)
            ub_factor = _aligned_elementwise_factor(
                ceil_div(block_factor, tile_count))
    else:
        raise AssertionError(f"unhandled CANN elementwise operation: {operation!r}")

    return {
        "block_dim": block_dim,
        "block_factor": block_factor,
        "ub_factor": ub_factor,
        "tiling_key": tiling_key,
        "input_queue_depth": input_queue_depth,
        "input_ping_pong_slots": (
            _CANN_8_5_1_ELEMENTWISE_INPUT_PING_PONG_SLOTS),
        "output_queue_depth": output_queue_depth,
    }


def select_cann_moe_abs_tiling(elements: int, vector_cores: int) -> dict[str, int]:
    """Return the public ``Abs<int32>`` AIV partition used by FusedMoE.

    ``aclnnAbs_AbsAiCore_Abs`` does not use the generic Add/Mul small-work
    branch.  Its host payload always establishes a 1024-element minimum
    worker extent, then balances the remaining work over the available AIVs
    on 128-element boundaries.  This is a launch-only fact from the public
    CANN task payloads: for example, 1024/1280/2560 elements launch
    1/2/3 AIVs, while 65536/163840 launch 47/48 AIVs.  It contains neither a
    duration nor an accuracy-derived threshold.
    """

    if isinstance(elements, bool) or not isinstance(elements, int):
        raise TypeError("CANN FusedMoE Abs element count must be an integer")
    if elements <= 0:
        raise ValueError("CANN FusedMoE Abs element count must be positive")
    if isinstance(vector_cores, bool) or not isinstance(vector_cores, int):
        raise TypeError("CANN FusedMoE Abs Vector core count must be an integer")
    if vector_cores <= 0:
        raise ValueError("CANN FusedMoE Abs Vector core count must be positive")

    block_factor = max(
        _CANN_8_5_1_ELEMENTWISE_MIN_BLOCK_ELEMENTS,
        _aligned_elementwise_factor(ceil_div(elements, vector_cores)),
    )
    return {
        "block_dim": ceil_div(elements, block_factor),
        "block_factor": block_factor,
    }


def cann_argmax_v2_launch(shape, dtype, attributes):
    """CANN 8.5.1 ArgOpsTiling last-axis key 3 on the 48-AIV Ascend910B."""
    required = {"operation", "reduction_factor", "input_layout", "axis", "axis_dtype", "index_dtype"}
    if required - set(attributes):
        raise ValueError("ArgMaxV2 requires explicit axis, dtype, layout and reduction fields")
    rows, elements, width = require_shape(shape, ("rows", "element_count", "dtype_bytes"))
    vocab = attributes["reduction_factor"]
    if (dtype != "fp32" or width != 4 or attributes["operation"] != "argmax"
            or attributes["input_layout"] != "contiguous_nd"
            or type(attributes["axis"]) is not int or attributes["axis"] != -1
            or attributes["axis_dtype"] != "int64" or attributes["index_dtype"] != "int32"
            or type(vocab) is not int or vocab < 8192 or elements != rows * vocab
            or elements > 2**31 - 1):
        raise ValueError("910B ArgMaxV2 key 3 needs contiguous FP32 rows, an INT64 last axis and INT32 indices")
    # Host ArgOpsTiling aligns the larger of the input and output 32-byte
    # transfer units. The fat binary fixes core_num=48 and segment_len=8192.
    rows_per_core = 8 * ceil_div(ceil_div(rows, 48), 8)
    blocks = ceil_div(rows, rows_per_core)
    full_segments, tail = divmod(vocab, 8192)
    vector_repeats = vector_calls = index_reads = 0
    for count, size in ((full_segments, 8192), (int(tail > 0), tail)):
        if not count:
            continue
        # VCMAX produces interleaved value/index pairs per 64 FP32 inputs.
        # Thirty-two pairs fill a repeat on the next level. TIK loads the
        # winning indices in reverse order and merges with the prior segment.
        first = ceil_div(size, 64)
        if first >= 32:
            folds = ceil_div(first, 32) + 1
            index_levels = 3
        else:
            folds = 1
            index_levels = 2
        vector_repeats += count * (first + folds + 1)
        vector_calls += count * (index_levels + 1)
        index_reads += count * (index_levels + 2)
    full, remaining = divmod(rows, rows_per_core)
    classes = []
    for count, live in ((full, rows_per_core), (int(remaining > 0), remaining)):
        if count:
            # Aggregate each core's loops. The winning index is a true
            # segment-to-segment dependency. Its return latency is unpriced.
            stages = (("tiling", "read", 192), ("logits", "read", 4 * live * vocab),
                      ("vcmax", "vector", 64 * vector_repeats * live),
                      ("indices", "write", 4 * live))
            classes.append((count, 1, stages))
    # Fixed source arrays include the row IDs, data tile, interleaved
    # first-stage pairs, second/third and running results, and flowtable.
    local_allocation_bytes = 4 * (8192 + 8192 + 256 + 3 * 64 + 2 * 16) + 192
    program = VectorCoreStageProgram(tuple(classes), local_allocation_bytes, (
        "TIK_key3_VCMAX_repeats_at_generic_AIV_lane_capacity_opcode_throughput_unmeasured",
        "dependent_UB_index_backtracking_and_cross_segment_scalar_handoff_unpriced",
        "aggregated_worker_directional_transfers_assume_standard_MTE_capacity_and_cold_GM",
        "internal_DataCopyPad_overlap_mask_setup_and_scalar_control_unmeasured"),
        required_ub_bytes=192 * 1024)
    return LaunchConfig("cann_argmax_v2_fp32_int32_key3", (blocks, 1, 1), (1, 1, 1),
        parameters={"cann_tiling_key": 3.0, "rows_per_core": float(rows_per_core),
                    "segments_per_row": float(full_segments + int(tail > 0)),
                    "vcmax_calls_per_row": float(vector_calls),
                    "vcmax_repeats_per_row": float(vector_repeats),
                    "index_reads_per_row": float(index_reads)},
        execution_variant="reduce", source_program=program)


def _contiguous_vector_transform(elements, block_factor, read_bytes, write_bytes, operation, service="vector"):
    full, tail = divmod(elements, block_factor)
    classes = tuple((count, 1, (("load", "read", live * read_bytes),
                                (operation, service, live),
                                ("store", "write", live * write_bytes)))
                    for count, live in ((full, block_factor), (int(bool(tail)), tail)) if count)
    # Inputs and results must fit together. Smaller internal tiles may overlap
    # transfers; this coarse single-pass schedule preserves data dependencies.
    return VectorCoreStageProgram(classes, min(elements, block_factor) * (read_bytes + write_bytes),
        ("directional_AIV_vector_source_one_pass_per_block", "internal_UB_tiling_and_opcode_issue_partial"))


def split_qkv_rmsnorm_rope_launch(shape, attributes, cores):
    """Installed vLLM-Ascend Triton split_qkv_rmsnorm_rope_impl and its two tile loops."""
    rows, queries, keys, dim, rotary = require_shape(shape,
        ("seq_len", "num_query_heads", "num_kv_heads", "head_dim", "rotary_dim"))
    if type(attributes["bias"]) is not bool or type(attributes["is_neox"]) is not bool:
        raise TypeError("fused QKV bias and NeoX flags must be boolean")
    if not attributes["is_neox"]:
        raise NotImplementedError("Ascend fused QKV requires the NeoX rotary layout")
    if rotary > dim or rotary % 2:
        raise ValueError("Ascend fused QKV requires an even rotary width within the head")
    bias = attributes["bias"]
    q_width, k_width = queries * dim, keys * dim
    qk_width = q_width + k_width
    budget = _VLLM_ASCEND_SPLIT_QKV_RMSNORM_ROPE_UB_BYTES
    factor = 5 * q_width + 3 * k_width
    factor += 4 * rotary + queries * rotary if rotary != dim else 2 * rotary + queries * rotary // 2
    qk_tile = max(1, budget // (2 * factor))
    v_tile = budget // (2 * (k_width + 1))
    launch = LaunchConfig("vllm_ascend_split_qkv_rmsnorm_rope", (cores, 1, 1), (1, 1, 1),
        parameters={SOURCE_VLLM_ASCEND_SPLIT_QKV_RMSNORM_ROPE_PROGRAM_PARAMETER: 1.0,
                    "qk_batch_rows_per_tile": float(qk_tile), "v_batch_rows_per_tile": float(v_tile),
                    "source_ub_bytes": float(budget)}, execution_variant="qkv_rmsnorm_rope")
    if not v_tile:
        # The source does not clamp V like Q/K. The valid operand interface
        # still supplies Roofline while a zero V step cannot execute.
        return launch
    share = ceil_div(rows, cores)
    full, tail = divmod(rows, share)
    classes = []
    for count, owned in ((full, share), (int(bool(tail)), tail), (cores - full - int(bool(tail)), 0)):
        if not count:
            continue
        # Every AIV enters both loops with the same trip counts. GM accesses
        # to positions, QKV and outputs are masked. Cache row gathers and the
        # UB arithmetic use the entire source tile, even on the last AIV.
        stages = [("qk_gamma", "read", 4 * dim)]
        for start in range(0, share, qk_tile):
            live = min(qk_tile, max(0, owned - start))
            suffix = f"_{start}"
            if live:
                stages.extend((("positions" + suffix, "read", 8 * live),
                               ("qk" + suffix, "read", 2 * live * qk_width)))
            if bias:
                stages.append(("qk_bias" + suffix, "read", 4 * dim))
            stages.append(("position_cache" + suffix, "read", 2 * qk_tile * rotary))
            head_rows = qk_tile * (queries + keys)
            elements = head_rows * dim
            stages.extend((("widen" + suffix, "serialized:cast_bf16_to_fp32_serialized", elements),
                           ("square" + suffix, "vector", elements)))
            if dim > 1:
                stages.append(("sum" + suffix, "vector", head_rows * (dim - 1)))
            # Mean, epsilon, sqrt and reciprocal, followed by RMS scaling.
            stages.extend((("inverse_rms" + suffix, "vector", 4 * head_rows),
                           ("normalize" + suffix, "vector", elements)))
            for name, heads in (("q", queries), ("k", keys)):
                width = heads * dim
                stages.extend(((name + "_affine" + suffix, "vector", qk_tile * width * (1 + int(bias))),
                               (name + "_narrow" + suffix, "serialized:cast_fp32_to_bf16_serialized", qk_tile * width),
                               (name + "_rope" + suffix, "vector", 3 * qk_tile * heads * rotary)))
                if live:
                    stages.append((name + "_store" + suffix, "write", 2 * live * width))
        for start in range(0, owned, v_tile):
            size = 2 * min(v_tile, owned - start) * k_width
            stages.extend(((f"v_load_{start}", "read", size), (f"v_store_{start}", "write", size)))
        classes.append((count, 1, tuple(stages)))
    program = VectorCoreStageProgram(tuple(classes), 2 * max(qk_tile * factor, v_tile * (k_width + 1)), (
        "Triton_source_order_and_masked_GM_operands_with_full_tile_vector_work",
        "generic_vector_capacity_for_RMS_reduction_sqrt_reciprocal_affine_and_RoPE",
        "UB_cast_intrinsic_service_per_source_tensor_compiler_fusion_overlap_and_layout_copies_unbound",
        "issued_cache_reads_priced_cold_position_aliases_and_masked_lane_addresses_unobserved"),
        requires_all_cores=True)
    return replace(launch, source_program=program)


def _transpose_setup(fixed_bytes, worker_bytes):
    setup = (("header", "read", 64), ("reserve_helper", "vector", 128),
             ("reserve_arena", "vector", 128), ("fixed_flowtable", "read", fixed_bytes))
    if worker_bytes:
        setup += (("worker_flowtable", "read", worker_bytes),)
    return setup


def _transpose_worker_program(classes, ub_bytes, limitations):
    # The source reserves 4 KiB outside its arena. The other live local
    # tensors occupy 2048, 256 and 1024 bytes in that reserve.
    live = ub_bytes - 4096 + 2048 + 256 + 1024
    return VectorCoreStageProgram(tuple(classes), live, limitations, requires_all_cores=True,
                                  required_ub_bytes=ub_bytes)


def transpose_scenario13_selected(tokens, topk, cores, ub_bytes):
    """Sufficient host selection predicate for the narrow, aligned-column INT32 ABI.

    The installed package enables both vg_cond and mte_pad. In ReduceAxisV2,
    the rank-2 swap enters 0x19054e4, and products through 256 leave this
    key at 0x1905530. A row count below 16 takes either the ordinary branch
    at 0x19058a8 or the double-transpose branch at 0x19055e0. Both store
    key 13 at 0x19055f4. An unaligned row count rules out the subsequent
    aligned-axis promotion (0x18fdcf8). Cover even rows with aligned columns.
    """
    return (ub_bytes == _CANN_TRANSPOSE_UB_BYTES and cores == 48 and 1 < topk < 16
            and topk % 2 == 0 and topk % 8 != 0 and tokens > 0
            and tokens % 8 == 0 and topk * tokens > 256)


def transpose_scenario13_tile(tokens, topk, cores, ub_bytes):
    """CANN 8.5.1 rank-2 INT32, narrow rows with block-aligned columns.

    ReduceAxisV2 at 0x1905514..0x19055f4 and 0x190587c..0x1905918
    chooses the ordinary or double transpose. Restrict to even short
    rows so the final compacted GM extent and the two-pass alignments
    used by this lowering have explicit source semantics.
    """
    if not transpose_scenario13_selected(tokens, topk, cores, ub_bytes):
        return None
    # CompilerInfo on 910B2 enables the padded GM and B32 VNCHWCONV paths.
    # A narrow unaligned first axis selects the special transpose at
    # 0x19058e8 when the second axis exceeds 255 and the row/core test holds.
    twice = tokens > 255 and (topk <= 8 or tokens >= cores * 1024 // 4)
    ub_blocks = ub_bytes // 32
    if twice:
        # 0x19009f8, narrow rows split over columns in units of 128 INT32s.
        # Reserve the scratch address lists in both halves before sizing.
        unit = 128
        capacity = (ub_blocks - 128) * 32 // (2 * 4)
        max_units = capacity // topk // unit
        scratch = 16 * 8 * max(max_units, topk)
        units = (capacity - scratch) // topk // 2 // unit
        if units * unit * topk + 16 * 8 * max(units, topk) >= capacity:
            units //= 2
        width = max(unit, units * unit)
        if ceil_div(tokens, width) <= cores // 2:
            width = max(unit, (2 * tokens // cores // unit) * unit)
        if width // unit % 2 == 0:
            width -= unit
        # The source has a separate partial VNC step for unaligned tails.
        if tokens % unit:
            return None
        return twice, width

    # The candidate table in liboptiling.so at 0x2992708 lists nominal
    # row counts and column byte widths. Each candidate contains the whole
    # narrow row axis. A tie between partition axes means one tile here.
    candidates = ((128, 512), (64, 1024), (64, 512), (64, 256), (64, 128))
    start = int((4 * tokens) % 256 != 0)
    best_active, best_width = 0, 0
    for rows, column_bytes in candidates[start:]:
        bound = (ub_blocks - 128) * 16 // 4 // (rows + 8) // 8 * 8
        width = min(column_bytes // 4, max(1, bound))
        tiles = ceil_div(tokens, width)
        active = ceil_div(tiles, ceil_div(tiles, cores))
        if active > best_active:
            best_active, best_width = active, width
        if active >= cores // 2:
            break
    return twice, best_width


def _transpose13_local_stages(name, rows, width, twice):
    # Device TIK _move_data_s13_each_loop and _move_data_s13_by_col_twice_vnc.
    b32 = "exact:aiv_b32_scatter_transpose"
    blocks = width // 8
    if not twice:
        repeat = blocks + int(blocks % 2 == 0)
        key = aiv_b32_scatter_geometry(repeat, 8 * repeat, 24,
                                       int(repeat > 1), 24 * int(repeat > 1))
        return [(name + "_transpose", b32, key)]
    src_gap = int((blocks // 8) % 2 == 0)
    dst_gap = rows % 2
    dst_gap += int((rows + dst_gap) % 4 == 0)
    dst_pitch = (rows + dst_gap) * 8
    first = aiv_b32_scatter_geometry(blocks // 8, blocks + 8 * src_gap, dst_pitch, 1, dst_pitch)
    stages = [(f"{name}_transpose_{i}", b32, first) for i in range(ceil_div(8 * rows, 16))]
    dma = (aiv_ub_dma_geometry(blocks, rows, dst_gap, 0) if dst_gap
           else aiv_ub_dma_geometry(1, rows * blocks, 0, 0))
    compact = blocks * rows
    final = aiv_b32_scatter_geometry(compact // 16, 8, compact + 8 * int(compact // 8 % 2 == 0), 16, 2)
    stages.extend(((name + "_reorder", "exact:aiv_ub_block_copy_fenced", dma),
                   (name + "_final_transpose", b32, final)))
    return stages


def transpose_scenario13_program(tokens, topk, cores, ub_bytes):
    """Build the complete ordered S13 worker programs for measured native geometries."""
    tile = transpose_scenario13_tile(tokens, topk, cores, ub_bytes)
    if tile is None:
        return None
    twice, width = tile
    chunks = ceil_div(tokens, width)
    share = ceil_div(chunks, cores)
    active = ceil_div(chunks, share)
    setup = _transpose_setup(256, 0)
    classes = []
    # The final worker owns the final short group of tiles and any column tail.
    for count, tiles, tail in ((active - 1, share, 0),
                               (1, chunks - (active - 1) * share, tokens % width)):
        if not count:
            continue
        stages = list(setup)
        for index in range(tiles):
            size = tail if index == tiles - 1 and tail else width
            name = f"tile_{index}"
            payload = 4 * topk * size
            stages.append((name + "_in", "read", payload))
            stages.extend(_transpose13_local_stages(name, topk, size, twice))
            stages.append((name + "_out", "write", payload))
        classes.append((count, 1, tuple(stages)))
    if active < cores:
        classes.append((cores - active, 1, setup))
    return _transpose_worker_program(classes, ub_bytes, (
        "CANN_dynamic_INT32_ND_scenario13_block_aligned_columns",
        "fenced_native_UB_instruction_costs_and_source_order_approximate_device_overlap",
        "directional_GM_payload_excludes_descriptor_issue_cache_line_amplification_and_scalar_address_work"))


def transpose_scenario6_program(tokens, topk, cores, ub_bytes):
    """The 8.5.1 dynamic INT32 ND transpose with an already selected scenario 6."""
    # Both VNCHWCONV pointer lists depend on the installed UB capacity.
    if ub_bytes != _CANN_TRANSPOSE_UB_BYTES:
        return None
    workers = transpose_scenario6_workers(tokens, topk, cores)
    if workers is None or any(n > 15 for _, n in workers):
        return None
    setup = _transpose_setup(192, 112)
    populations = {}
    for _, n in workers:
        # Tiny workers emit their valid bytes. A longer worker emits its
        # prefix rounded up to a block, then overwrites the overlap with its
        # final eight compacted INT32s. Both start from separate UB gathers.
        groups = (("tiny", n),) if n <= 8 else (("prefix", n - 8), ("tail", 8))
        stages = list(setup)
        for name, count in groups:
            stages.extend(((name + "_gather", "read", 4 * count),
                           (name + "_compact", "exact:aiv_int32_strided_block_compaction", count)))
            if name != "prefix":
                stages.append((name + "_scalar_copy", "scalar", 2 * count))
            stages.append((name + "_output", "write", 4 * count if name == "tiny" else 32))
        sequence = tuple(stages)
        populations[sequence] = populations[sequence] + 1 if sequence in populations else 1
    if len(workers) < cores:
        populations[setup] = cores - len(workers)
    return _transpose_worker_program(((count, 1, stages) for stages, count in populations.items()), ub_bytes, (
        "CANN_dynamic_INT32_ND_scenario6_halfword_local_compaction",
        "flowtable_and_gather_payload_bytes_exclude_DMA_descriptor_and_cache_line_amplification",
        "scalar_index_address_issue_and_device_overlap_approximate"))


def transpose_scenario11_program(tokens, topk, cores, ub_bytes):
    """Replay each assigned INT32 rectangle through its padded 128-row UB transpose."""
    if ub_bytes != _CANN_TRANSPOSE_UB_BYTES:
        return None
    workers = transpose_scenario11_worker_tiles(tokens, topk, cores)
    if workers is None:
        return None
    setup = _transpose_setup(192, 64)
    populations = {}
    for tiles in workers:
        stages = list(setup)
        for index, (height, width) in enumerate(tiles):
            payload = 4 * height * width
            stages.extend(((f"rows_{index}", "read", payload),
                           (f"reorder_{index}", "exact:aiv_int32_128_row_tile_transpose", width),
                           (f"columns_{index}", "write", payload)))
        sequence = tuple(stages)
        populations[sequence] = populations[sequence] + 1 if sequence in populations else 1
    return _transpose_worker_program(((count, 1, stages) for stages, count in populations.items()), ub_bytes, (
        "CANN_dynamic_INT32_ND_padded_128_row_halfword_tile_reorder",
        "scalar_flowtable_decode_and_strided_GM_descriptor_issue_approximate",
        "GM_service_uses_directional_payload_excluding_transaction_amplification"))


def transpose_scenario57_program(key, tokens, topk, cores, ub_bytes):
    """Replay the whole local INT32 rectangle and the idle-worker flowtable reads."""
    # The host receipts bind explicit keys only for two 1024-byte INT32
    # inputs. Keep unobserved selector and partition domains unresolved.
    if ub_bytes != _CANN_TRANSPOSE_UB_BYTES or cores != 48 or topk * tokens * 4 != 1024:
        return None
    if key == 5 and topk == 4:
        # TilingParamS5 loads 159 fixed and three per-worker INT64 words.
        # One major iteration on AIV 0 covers the entire source rectangle.
        setup = _transpose_setup(32 * ceil_div(8 * (5 + 159), 32), 8 * 3)
        columns = tokens
    elif key == 7 and topk == 2:
        # TilingParamS7 subscenario 1 loads 11 fixed and 15 per-worker words.
        # Each live worker gathers one 32-byte block from both input rows.
        setup = _transpose_setup(32 * ceil_div(8 * (5 + 11), 32), 8 * 15)
        columns = 32 // 4
    else:
        return None
    active = tokens // columns
    payload = 4 * topk * columns
    geometry = (topk << 16) | columns
    live = setup + (("input_tile", "read", payload),
                    ("local_tile", "exact:aiv_int32_narrow_tile_transpose", geometry),
                    ("output_tile", "write", payload))
    return _transpose_worker_program(((active, 1, live), (cores - active, 1, setup)), ub_bytes, (
        "CANN_8_5_1_Flowtable_INT32_major_rank_two_rectangle",
        "directional_GM_payload_excludes_strided_transaction_amplification",
        "scalar_flowtable_decode_and_address_issue_approximate"))


def legacy_transpose_key(tokens, topk, cores, ub_bytes):
    """Select the installed host path where its rank-two predicate is known."""
    if transpose_scenario6_workers(tokens, topk, cores) is not None:
        return 6
    if ub_bytes != _CANN_TRANSPOSE_UB_BYTES:
        return None
    if transpose_scenario11_worker_tiles(tokens, topk, cores) is not None:
        return 11
    if transpose_scenario13_selected(tokens, topk, cores, ub_bytes):
        return 13
    return None


def legacy_transpose_program(key, tokens, topk, cores, ub_bytes):
    if key in (5, 7):
        return transpose_scenario57_program(key, tokens, topk, cores, ub_bytes)
    if key == 6:
        return transpose_scenario6_program(tokens, topk, cores, ub_bytes)
    if key == 11:
        return transpose_scenario11_program(tokens, topk, cores, ub_bytes)
    if key == 13:
        return transpose_scenario13_program(tokens, topk, cores, ub_bytes)
    return None


def bind_legacy_transpose_launch(launch, shape):
    """Reconstruct or validate a serialized dynamic INT32 Transpose program."""
    if (launch.execution_variant != "moe_transpose" or launch.grid[1:] != (1, 1)
            or launch.block != (1, 1, 1) or launch.cluster is not None or launch.tiling is not None):
        raise ValueError("CANN dynamic Transpose requires a linear AIV launch without CTA tiles or clusters")
    if not launch.parameters:
        if launch.source_program is not None:
            raise ValueError("a Transpose worker program requires an explicit tiling key")
        return launch
    if set(launch.parameters) != {"cann_tiling_key"}:
        raise ValueError("dynamic routing Transpose takes a single tiling key")
    key = launch.parameters["cann_tiling_key"]
    if not key.is_integer() or key not in (5, 6, 7, 11, 13):
        raise ValueError("supported dynamic routing Transpose keys are 5, 6, 7, 11 and 13")
    tokens, topk = shape["tokens"], shape["topk"]
    if min(tokens, topk) == 1:
        raise ValueError("a materialized routing transpose requires two non-singleton axes")
    cores = launch.grid[0]
    host_key = legacy_transpose_key(tokens, topk, cores, _CANN_TRANSPOSE_UB_BYTES)
    if host_key is not None and key != host_key:
        raise ValueError("declared Transpose scenario disagrees with its host partition")
    program = legacy_transpose_program(key, tokens, topk, cores, _CANN_TRANSPOSE_UB_BYTES)
    if launch.source_program is None:
        return launch if program is None else replace(launch, source_program=program)
    if launch.source_program != program:
        raise ValueError("Transpose worker program disagrees with its tiling key, grid or operand geometry")
    return launch


def _int32_range_program(elements, cores, ub_bytes):
    """Range_int32_double's dynamic TIK worker, including its empty-tail prologue."""
    lanes = 64  # One 256-byte INT32 vector.
    tile = ((ub_bytes - 2 * 256) // 256) * lanes
    if tile < lanes or ub_bytes < 6 * 256:
        raise ValueError("Range requires two resident vectors plus one output vector and its seed temporaries")
    share = ceil_div(elements, cores)
    full, tail = divmod(elements, share)
    # The source enters init_work_unit even for the zero-length remainder
    # when core_idx == core_num_for_full is a launched core.
    remainder_workers = int(full < cores)
    classes = []
    for count, extent, initializes in ((full, share, True), (remainder_workers, tail, True),
                                       (cores - full - remainder_workers, 0, False)):
        if not count:
            continue
        stages = [("tiling", "read", 32)]
        if initializes:
            stages.extend((("step", "vector", lanes), ("delta", "vector", lanes),
                           ("seed_multiply", "vector", lanes), ("offset", "vector", lanes),
                           ("seed_add", "vector", lanes)))
        for i, start in enumerate(range(0, extent, tile)):
            live = min(extent - start, tile)
            stages.append((f"seed_copy_{i}", "exact:local_ub_copy_contiguous", 256))
            adds = ceil_div(live, lanes) - 1
            if adds:
                # Every 64-lane result depends on the previous vector.
                stages.append((f"add_chain_{i}", "vector", adds * lanes))
            stages.extend(((f"output_{i}", "write", 4 * live),
                           (f"next_seed_{i}", "vector", lanes)))
        classes.append((count, 1, tuple(stages)))
    return VectorCoreStageProgram(tuple(classes), 512 + tile * 4, (
        "INT32_lane_work_uses_architectural_vector_capacity",
        "64_constant_scalar_seed_stores_compiler_lowering_and_dependent_vadd_latency_unpriced",
        "padded_DMA_destination_uses_valid_bytes_and_UB_copy_uses_contiguous_request_service"))


def _tensor_move_program(elements, element_bytes, cores, ub_bytes):
    """CANN 8.5.1 legacy dynamic TensorMove on a contiguous ND operand."""
    # Tiling4TensorMove in liboptiling.so (AArch64, 0x18bb4fc-0x18bb534)
    # aligns the ceiling share to a 32-byte block and publishes the grid.
    block = 32 // element_bytes
    share = ceil_div(ceil_div(elements, cores), block) * block
    launched = ceil_div(elements, share)
    # dynamic/tensor_move.py then redivides the concrete extent and aligns
    # core_data. Every launched core first fetches one 32-byte flowtable.
    if launched == 1:
        share = elements
    elif elements % launched:
        share = elements // (launched - 1)
    else:
        share = elements // launched
    share = ceil_div(max(share, 1), block) * block
    full, tail = divmod(elements, share)
    active = full + int(bool(tail))
    segment = (ceil_div((ub_bytes - 8192) // (2 * element_bytes), block) - 1) * block
    if segment <= 0:
        raise ValueError("TensorMove requires a 32-byte transfer after its 8 KiB UB reservation")
    classes = []
    for count, items in ((full, share), (int(bool(tail)), tail), (launched - active, 0)):
        if not count:
            continue
        stages = [("tiling", "read", 32)]
        for i, start in enumerate(range(0, items, segment)):
            size = min(items - start, segment) * element_bytes
            stages.extend(((f"load_{i}", "read", size), (f"store_{i}", "write", size)))
        classes.append((count, 1, tuple(stages)))
    return launched, VectorCoreStageProgram(tuple(classes),
        32 + min(elements, share, segment) * element_bytes,
        ("contiguous_tensor_move_directional_DMA", "scalar_address_and_flowtable_decode_unpriced"))


def full_sort_stages(name, aligned):
    """dav_c220 DoFullSort, with its one-instruction repeat field and live tail lengths."""
    runs = aligned // 32
    if aligned != 32 * runs or not 1 <= runs <= 255:
        return None
    stages = [(f"{name}_sort32", "exact:aiv_fp32_sort32", aligned),
              (f"{name}_copy", "exact:aiv_ub_datacopy_fenced", 8 * aligned)]
    list_size = 32
    tail = runs % 4
    while runs > 1:
        groups = (runs - tail) // 4
        level = name if aligned <= 128 else f"{name}_list{list_size}"
        if groups == 1:
            stages.append((f"{level}_merge", "exact:aiv_fp32_merge4", 4 * list_size))
        elif groups > 1:
            service = AIV_FP32_REPEATED_MERGE_SERVICES[list_size]
            stages.append((f"{level}_merge", f"exact:{service}", groups))
        if tail:
            last_size = aligned % list_size or list_size
            suffix = "tail" if groups else "merge"
            if tail == 1:
                # A single surviving list is copied T->D at the corresponding
                # offset before the entire D->T pass below.
                stages.append((f"{level}_tail_copy", "exact:aiv_ub_datacopy_fenced", 8 * last_size))
            else:
                # All preceding lanes have list_size records. Each level is
                # four times wider, so this tail's total uniquely encodes
                # its two, three or four live lengths and valid mask.
                service = (f"aiv_fp32_merge{tail}" if last_size == list_size
                           else "aiv_fp32_merge_short_tail")
                records = (tail - 1) * list_size + last_size
                stages.append((f"{level}_{suffix}", f"exact:{service}", records))
        stages.append((f"{level}_merged_copy", "exact:aiv_ub_datacopy_fenced", 8 * aligned))
        runs = ceil_div(runs, 4)
        list_size *= 4
        # DoFullSort lines 210-219 reserve the last group as a separate
        # repeat-one tail when the next queue count is divisible by four.
        tail = runs % 4 or 4
    return tuple(stages)


def validate_full_sort_stages(program, aligned, prefixes):
    """Require each worker to issue the source instructions in their original order."""
    plans = tuple(full_sort_stages(prefix, aligned) for prefix in prefixes)
    if any(plan is None for plan in plans):
        raise ValueError("full sort has no source plan for this extent")
    expected = tuple(stage for plan in plans for stage in plan)
    for _, _, stages in program.classes:
        sort_stages = tuple(stage for stage in stages if stage[1].startswith("exact:aiv_fp32_")
                            or stage[1] == "exact:aiv_ub_datacopy_fenced")
        if sort_stages != expected:
            raise ValueError("merge instruction or full-sort copy differs from the source sequence")
        for plan in plans:
            start = stages.index(plan[0])
            if stages[start:start + len(plan)] != plan:
                raise ValueError("full sort requires consecutive fenced stages")
    return {role for _, role, _ in expected}


def legacy_init_route_partition(tokens, topk, hidden, cores, ub_bytes):
    """Select the all-active three-input BF16 host key before building any device stages."""
    routes = tokens * topk
    aligned = ceil_div(routes, 32) * 32
    row_bytes = ceil_div(2 * hidden, 32) * 32
    # Tiling4VBSCompute, IsFullLoad, Tiling4GatherOutComputeSplitK/SplitN
    # from ops-transformer 8.5.0. All 176 installed 8.5.1 launch keys agree.
    if routes > (ub_bytes - 32 * cores) // 32 // 32 * 32:
        return 2, None
    sort_space = 48 * aligned
    split_k = tokens < cores and tokens < topk and sort_space + tokens * row_bytes < ub_bytes
    rows_per_core = tokens if split_k else ceil_div(tokens, cores)
    if hidden > 16376 or sort_space + rows_per_core * row_bytes >= ub_bytes:
        return 1, None
    return 0, (aligned, row_bytes, split_k, rows_per_core)


def _legacy_init_route_program(tokens, topk, hidden, cores, ub_bytes, counts):
    """MoeInitRouting's three-input BF16 ABI with every input route active."""
    key, partition = legacy_init_route_partition(tokens, topk, hidden, cores, ub_bytes)
    if key:
        return key, _legacy_workspace_program(tokens, topk, hidden, cores, ub_bytes, counts)
    aligned, row_bytes, split_k, rows_per_core = partition
    routes = tokens * topk
    expert_sort = full_sort_stages("expert", aligned)
    if expert_sort is None:
        return 0, None
    # The installed legacy MoeFullLoad sorts the *supplied* (expert,row)
    # pair, then inverts the sorted source indices with a second sort.
    prefix = [("expert_idx", "read", 4 * routes), ("row_idx", "read", 4 * routes)]
    body = [("cast_experts", "vector", routes), ("negate_experts", "serialized:muls_serialized", routes)]
    if aligned > routes:
        body.append(("pad_experts", "vector", aligned - routes))
    body.append(("pack_experts", "vector", aligned))
    body.extend(expert_sort)
    body.extend((("unpack_experts_and_rows", "vector", 2 * aligned), ("cast_rows", "vector", routes),
        ("restore_experts", "serialized:muls_serialized", routes), ("int_experts", "vector", routes),
        ("negate_rows", "serialized:muls_serialized", routes), ("inverse_ordinals", "vector", routes)))
    if aligned > routes:
        body.append(("pad_rows", "vector", aligned - routes))
    body.append(("pack_rows", "vector", aligned))
    body.extend(full_sort_stages("inverse", aligned))
    body.append(("unpack_inverse", "vector", 2 * aligned))
    k_per_core = ceil_div(topk, cores) if split_k else topk
    active = ceil_div(topk, k_per_core) if split_k else ceil_div(tokens, rows_per_core)
    classes = {}
    for core in range(active):
        rows = tokens if split_k else min(rows_per_core, tokens - core * rows_per_core)
        lanes = min(k_per_core, topk - core * k_per_core) if split_k else topk
        stages = [*prefix, ("hidden", "read", rows * hidden * 2), *body]
        if core == 0:
            stages.extend((("expanded_expert_idx", "write", 4 * routes), ("expanded_row_idx", "write", 4 * routes)))
        for route in range(rows * lanes):
            stages.extend(((f"get_index_{route}", "scalar", 1), (f"store_row_{route}", "write", 2 * hidden)))
        sequence = tuple(stages)
        classes[sequence] = classes[sequence] + 1 if sequence in classes else 1
    # InitBuffer creates three single-width and three double-width INT32
    # sort buffers plus each worker's aligned BF16 input rows.
    program = VectorCoreStageProgram(tuple((count, 1, stages) for stages, count in classes.items()),
        36 * aligned + row_bytes * rows_per_core, ("legacy_three_input_three_output_key0_MoeFullLoad",
        "two_replicated_sorts_per_active_AIV_and_one_indexed_store_per_live_route",
        "inactive_AIV_entry_work_in_full_grid_task_floor_only",
        "scalar_to_MTE3_order_preserved_queue_setup_and_flag_latency_unpriced"),
        inactive_cores=cores - active)
    return 0, program


def _workspace_vbs_lists(routes, cores, version):
    # Installed CANN 8.5.1 VBS tile-capacity fields on 910B2, for both the
    # canonical shapes and independent host-only neighboring-shape queries.
    tile = {1: 6080, 2: 6112, 3: 6080}[version]
    if routes <= tile:
        return ((routes,),)
    needed = ceil_div(routes, tile)
    workers = min(4 ** ceil_div((needed - 1).bit_length(), 2), cores)
    floor = routes // workers // 32 * 32
    per_core = floor
    if routes - (workers - 1) * floor > floor + 32:
        per_core = floor + 32
        workers = ceil_div(routes, per_core)
    while per_core > 0:
        loops = ceil_div(per_core, tile)
        last = routes - (workers - 1) * per_core
        tail_chunk = ceil_div(ceil_div(last, loops), 32) * 32
        tail = last - (loops - 1) * tail_chunk
        if tail > 0:
            chunk = min(tile, per_core)
            regular = (chunk,) * (loops - 1) + (per_core - (loops - 1) * chunk,)
            return (regular,) * (workers - 1) + ((tail_chunk,) * (loops - 1) + (tail,),)
        per_core -= 32
    raise ValueError("invalid CANN VBS last-core partition")


def _workspace_run_distributions(layout, counts):
    """Distribute the given expert histogram uniformly across sorted runs.

    Rank j of a run of length L occupies quantile j/L. At each expert's
    cumulative rank take the corresponding prefix of these merged quantiles,
    breaking ties in original run order. Only the prefix counts are needed.
    """
    lengths = tuple(length for chunks in layout for length in chunks)
    total = sum(lengths)
    denominator = lcm(*set(lengths))
    steps = tuple(denominator // length for length in lengths)
    distributions = [[] for _ in lengths]
    for boundary in accumulate(counts):
        prefix = [(boundary * length + total - 1) // total for length in lengths]
        excess = sum(prefix) - boundary
        if excess:
            # The longest prefix strictly below boundary/total contains at
            # most one excess record per run. Drop the largest trailing ranks.
            tails = [(-((size - 1) * steps[i]), -i) for i, size in enumerate(prefix) if size]
            heapify(tails)
            for _ in range(excess):
                _, negative_index = heappop(tails)
                index = -negative_index
                prefix[index] -= 1
                if prefix[index]:
                    heappush(tails, (-((prefix[index] - 1) * steps[index]), negative_index))
        for distribution, size in zip(distributions, prefix):
            distribution.append(size)
    return iter(distributions)


def _workspace_merge_rounds(distributions, window):
    """Suspend as soon as the first active sorted input window exhausts."""
    offsets = [0] * len(distributions)
    while True:
        active = [i for i, dist in enumerate(distributions) if offsets[i] < dist[-1]]
        if not active:
            return
        live = [min(window, distributions[i][-1] - offsets[i]) for i in active]
        # On equal keys the intrinsic consumes the earlier list first.
        pivot_key, pivot_input = min(
            (bisect_right(distributions[i], offsets[i] + loaded - 1), i)
            for i, loaded in zip(active, live))
        emitted = 0
        for i, loaded in zip(active, live):
            key = pivot_key if i <= pivot_input else pivot_key - 1
            end = distributions[i][key] if key >= 0 else 0
            take = min(loaded, max(0, end - offsets[i]))
            offsets[i] += take
            emitted += take
        yield live, emitted


def _workspace_merge_stages(name, distributions, window, final):
    stages = []
    for index, (live, emitted) in enumerate(_workspace_merge_rounds(distributions, window)):
        stage = f"{name}_{index}"
        # CopyIn reissues every remaining list prefix aligned to one 32B block.
        stages.append((stage + "_reload", "read", sum(ceil_div(n * 8, 32) * 32 for n in live)))
        if len(live) > 1:
            stages.append((stage + "_suspend", "serialized:aiv_fp32_suspending_merge", emitted))
        if final:
            aligned = ceil_div(emitted, 8) * 8
            stages.extend(((stage + "_extract", "vector", 2 * ceil_div(emitted, 32) * 32),
                           (stage + "_restore", "serialized:muls_serialized", aligned),
                           (stage + "_cast", "vector", aligned)))
        stages.append((stage + "_publish", "write", 8 * emitted))
    return stages


def _workspace_sort_phases(cores, counts, version, layout):
    work = [[] for _ in range(cores)]
    barriers = []
    collective = "collective:aiv_mix48_syncall"

    def fence(name):
        barriers.append(name)
        for stages in work:
            stages.append((name, collective, cores))

    if version == 1:
        initializers = ()
    elif version == 2 and len(layout) > 1:
        per_worker = ceil_div(ceil_div(len(counts), cores), 8) * 8
        initializers = ((i // per_worker, min(per_worker, len(counts) - i))
                        for i in range(0, len(counts), per_worker))
    else:
        initializers = ((cores - 1 if version == 2 else 0, len(counts)),)
    for worker, size in initializers:
        work[worker].extend((("count_zero", "vector", size), ("initialize_GM_counts", "write", 4 * size)))
    window = 2040 if version == 2 else 1024
    leaves = _workspace_run_distributions(layout, counts) if len(layout) > 1 else iter(())
    runs = []
    for core, chunks in enumerate(layout):
        stages = work[core]
        local = []
        for index, size in enumerate(chunks):
            if len(layout) > 1:
                local.append(next(leaves))
            name = f"workspace_sort_{index}"
            aligned = ceil_div(size, 32) * 32
            sort = full_sort_stages(name, aligned)
            if sort is None:
                return None
            single = len(layout) == 1
            cast_size = size if single else aligned
            stages.append((name + "_input", "read", 4 * size))
            if version == 1:
                stages.append((name + "_source_rows", "read", 4 * size))
            else:
                stages.append((name + "_ordinals", "vector", aligned if single else size))
            stages.append((name + "_cast", "vector", cast_size))
            if version == 3:
                stages.append((name + "_compare", "vector", ceil_div(cast_size, 64) * 64))
            stages.append((name + "_negate", "serialized:muls_serialized", cast_size))
            if version == 3:
                stages.extend(((name + "_min", "vector", cast_size), (name + "_select", "vector", cast_size)))
            if aligned != size:
                stages.append((name + "_pad", "vector", aligned - size))
            if single or version == 1:
                stages.append((name + "_pack", "vector", aligned))
            stages.extend(sort)
            if len(layout) == 1:
                stages.extend(((name + "_unpack", "vector", 2 * aligned),
                               (name + "_restore", "serialized:muls_serialized", size),
                               (name + "_cast_out", "vector", size)))
            stages.append((name + "_sorted_records", "write", 8 * size))
        if len(local) > 1:
            stages.extend(_workspace_merge_stages("local_run_merge", local, window, False))
        if local:
            runs.append(tuple(map(sum, zip(*local))))
    fence("VBS_visible")
    level = 0
    while len(runs) > 1:
        groups = [runs[j:j + 4] for j in range(0, len(runs), 4)]
        for worker, group in enumerate(groups):
            work[worker].extend(_workspace_merge_stages(f"VMS_{level}", group, window, len(groups) == 1))
        fence(f"VMS_{level}_visible")
        runs = [tuple(map(sum, zip(*group))) for group in groups]
        level += 1
    return work, barriers


def _legacy_workspace_program(tokens, topk, hidden, cores, ub_bytes, counts):
    """Legacy three-input routing key1/key2 with SplitN gather, all routes active."""
    routes = tokens * topk
    if cores != 48 or tokens < topk or hidden > 16376:
        return None
    layout = _workspace_vbs_lists(routes, cores, 1)
    if len(layout) > 1 and counts is None:
        return None
    phases = _workspace_sort_phases(cores, counts, 1, layout)
    if phases is None:
        return None
    work, barriers = phases
    barriers.append("inverse_visible")
    # Tiling4SrcToDstCompute and Tiling4GatherOutComputeSplitN. These two
    # TPipe instances are destroyed separately, and never share a live lease.
    src_share = ceil_div(routes, cores)
    src_tile = min(src_share, (ub_bytes - 1024 - cores * 32) // 128)
    gather_share = ceil_div(tokens, cores)
    gather_tile = min(gather_share, (ub_bytes // 2 - topk * 32) // (4 * topk + hidden * 2 + 32))
    if src_tile <= 0 or gather_tile <= 0:
        return None
    sorted_tile = max(max(chunks) for chunks in layout)
    if len(layout) > 1:
        sorted_tile = max(4 * 1024, sorted_tile)
    live = max(32 * ceil_div(sorted_tile, 32) * 32,
               32 * (src_tile + ceil_div(src_tile, 256) * 256) + 1024,
               2 * (gather_tile * ceil_div(hidden * 2, 32) * 32 + topk * ceil_div(gather_tile, 8) * 32))
    if live > ub_bytes:
        return None
    classes = {}
    for core, stages in enumerate(work):
        inverse_rows = min(src_share, routes - core * src_share)
        if inverse_rows > 0:
            stages.extend((("assist_table", "read", 1024), ("assist_offset", "vector", 256)))
        for offset in range(0, inverse_rows, src_tile):
            size = min(src_tile, inverse_rows - offset)
            stages.extend(((f"inverse_source_{offset}", "read", 32 * ceil_div(size, 8)),
                           (f"assist_ordinals_{offset}", "vector", 256 * ceil_div(size, 32)),
                           (f"inverse_visits_{offset}", "scalar", size), (f"inverse_scatter_{offset}", "write", 4 * size)))
        stages.append((barriers[-1], "collective:aiv_mix48_syncall", cores))
        rows = min(gather_share, tokens - core * gather_share)
        for offset in range(0, rows, gather_tile):
            size = min(gather_tile, rows - offset)
            stages.extend(((f"row_indices_{offset}", "read", 4 * size * topk),
                           (f"hidden_rows_{offset}", "read", 2 * hidden * size),
                           (f"visit_routed_rows_{offset}", "scalar", size * topk),
                           (f"expanded_rows_{offset}", "write", 2 * hidden * size * topk)))
        sequence = tuple(stages)
        classes[sequence] = classes[sequence] + 1 if sequence in classes else 1
    return VectorCoreStageProgram(tuple((n, 1, stages) for stages, n in classes.items()), live,
        ("legacy_three_input_two_index_streams_and_SplitN_hidden_tiles",
         "uniform_within_run_expert_distributions_for_unknown_order",
         "indexed_queue_issue_and_single_remaining_list_UB_copy_unpriced"),
        requires_all_cores=True, grid_barriers=tuple(barriers))


def workspace_sort_key(routes, cores, version):
    single = len(_workspace_vbs_lists(routes, cores, version)) == 1
    if version == 2:
        return 10001 if single else 10002
    if version == 3:
        return 1000000 if single else 1100000
    raise ValueError("public workspace sorting requires routing version 2 or 3")


def workspace_sort_program(tokens, topk, hidden, counts, cores, version):
    """CANN 8.5.1 single-/multi-producer BF16 Sort, histogram, inverse and gather."""
    routes = tokens * topk
    experts = len(counts)
    per_core = ceil_div(routes, cores)
    if cores != 48 or experts > 5120 or ceil_div(routes, per_core) != cores:
        return None
    layout = _workspace_vbs_lists(routes, cores, version)
    tile = max(max(chunks) for chunks in layout)
    # Each phase creates its own TPipe. The multi-core VBS and GM mergers
    # share buffers sized for four windows or the largest local sort.
    if len(layout) == 1:
        sort_buffer = 32 * ceil_div(tile, 32) * 32
    else:
        window = 2040 if version == 2 else 1024
        sort_buffer = (3 if version == 2 else 4) * 8 * ceil_div(max(tile, 4 * window), 32) * 32
    aligned_bins = ceil_div(experts, 8) * 8
    gather_buffer = 2 * (32 * ceil_div(4 * per_core, 32) + 32 * ceil_div(2 * hidden, 32))
    if version == 2:
        # srcToDstComputeParamsOp.perCorePerLoopRows in installed 8.5.1.
        # Its aligned row input and 256-record-padded output have 32B slots.
        chunk = min(per_core, 1514)
        inverse_buffer = 32 * (chunk + ceil_div(chunk, 256) * 256) + 1024
        count_buffer = 32 * (chunk + ceil_div(aligned_bins + 2, 8)) + 4 * aligned_bins
    else:
        # V3's two INT32 histograms, INT64 output, scalar total, and the
        # two scale slots reserved by the unquantized gather entry.
        chunk = per_core
        inverse_buffer = 32 * ceil_div(chunk, 8) + 32
        count_buffer = 32 * ceil_div(chunk, 8) + 8 * aligned_bins + 32 * ceil_div(8 * experts, 32) + 32
        gather_buffer += 64
    live = max(sort_buffer, inverse_buffer, count_buffer, gather_buffer)
    sort_phases = _workspace_sort_phases(cores, counts, version, layout)
    if sort_phases is None:
        return None
    work, sort_barriers = sort_phases
    # Each sorted, contiguous slice's exact first/last experts and number of
    # distinct bins follow from the public histogram, even for zero-count bins.
    ends = tuple(accumulate(counts))
    barriers = (*sort_barriers, "partial_counts_visible", "inverse_or_counts_visible")
    collective = "collective:aiv_mix48_syncall"
    classes = {}
    for core, stages in enumerate(work):
        begin = core * per_core
        end = min(begin + per_core, routes)
        rows = end - begin
        first = bisect_right(ends, begin)
        last = bisect_right(ends, end - 1)
        distinct = sum(value > 0 for value in counts[first:last + 1])
        # The supported host domain fits a single gather tile per core and
        # a single V3 count tile. V2 count and inverse reuse the same split.
        chunks = tuple(min(chunk, rows - offset) for offset in range(0, rows, chunk))
        if version == 3:
            stages.extend((("init_inverse_values", "vector", rows), ("init_inverse_GM", "write", 4 * rows)))
        else:
            stages.append(("local_count_zero", "vector", aligned_bins))
        for index, size in enumerate(chunks):
            reads = ceil_div(size, 8) * 8 if version == 2 else size
            stages.append((f"sorted_count_input_{index}", "read", 4 * reads))
        if version == 3:
            stages.append(("local_count_zero", "vector", experts))
        stages.extend((("count_sorted_runs", "scalar", rows + distinct),
                       ("atomic_counts_to_GM", "write", 4 * (last - first + 1 if version == 2 else experts)),
                       (barriers[-2], collective, cores)))
        if version == 3:
            if core == 0:
                stages.extend((("combined_int32_counts", "read", 4 * experts),
                               ("sum_and_widen", "scalar", 2 * experts + 1),
                               ("public_int64_counts", "write", 8 * experts), ("publish_total", "write", 4)))
            stages.extend(((barriers[-1], collective, cores), ("inverse_total", "read", 4)))
        else:
            stages.extend((("assist_table", "read", 1024), ("assist_offset", "vector", 256)))
        for index, size in enumerate(chunks):
            reads = ceil_div(size, 8) * 8 if version == 2 else size
            stages.append((f"inverse_source_indices_{index}", "read", 4 * reads))
            if version == 2:
                stages.append((f"assist_ordinals_{index}", "vector", 256 * ceil_div(size, 32)))
            stages.extend(((f"inverse_index_visits_{index}", "scalar", size),
                           (f"inverse_scatter_{index}", "write", 4 * size)))
        if version == 2:
            stages.append((barriers[-1], collective, cores))
        else:
            # No device-wide edge between RowIdxGather and GatherOut; each
            # worker uses the prior sorted-source workspace for both phases.
            stages.append(("gather_total", "read", 4))
        stages.append(("gather_indices", "read", 4 * rows))
        # One streaming cohort per worker. Compress its identical row visits
        # while conserving each V2 reused and each V3 fetched BF16 row.
        input_rows = (end - 1) // topk - begin // topk + 1 if version == 2 else rows
        stages += [("hidden_rows", "read", input_rows * 2 * hidden),
                   ("indexed_row_visits", "scalar", rows), ("expanded_rows", "write", rows * 2 * hidden)]
        sequence = tuple(stages)
        classes[sequence] = classes[sequence] + 1 if sequence in classes else 1
    return VectorCoreStageProgram(tuple((n, 1, stages) for stages, n in classes.items()), live,
        ("EP1_BF16_actual_VBS_worker_partition_and_full_grid_rendezvous",
         "global_merge_uses_uniform_run_quantiles_for_unknown_within_tile_order",
         "single_remaining_list_UB_copy_and_local_queue_control_unpriced",
         "scalar_visits_and_valid_directional_bytes_exclude_transaction_locality_and_queue_setup",
         "GM_atomic_conflict_and_indexed_DMA_issue_require_independent_service"),
        requires_all_cores=True, grid_barriers=barriers)


def _route_init_worker_program(tokens, topk, hidden, counts, cores, ub_bytes, version):
    # Installed CANN 8.5.1 full-load ABI. All participating workers sort the
    # same route IDs twice, then independently scatter their own source rows.
    routes = tokens * topk
    aligned = ceil_div(routes, 32) * 32
    experts = len(counts)
    if (not counts or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) != routes):
        raise ValueError("full-range routing requires the histogram of the selected physical row extent")
    count_bytes = 4 if version == 2 else 8
    per_core = ceil_div(routes, cores)
    active = ceil_div(routes, per_core)
    max_input_rows = tokens // cores + (1 if tokens % cores <= 1 else 2)
    expert_bytes = ceil_div(experts * count_bytes, 32) * 32
    live = (36 * aligned + expert_bytes * (1 if version == 2 else 2)
            + ceil_div(2 * hidden, 32) * 32 * max_input_rows + (0 if version == 2 else 1056))
    # Native host Tiling4VBSCompute uses one FP32 score/ID pair and four
    # buffers per record. V3 reserves one 32-byte slot per AIV first.
    workspace_key = workspace_sort_key(routes, cores, version)
    if workspace_key in (10002, 1100000) or live >= ub_bytes or version == 2 and hidden > 16376:
        program = workspace_sort_program(tokens, topk, hidden, counts, cores, version)
        if program is not None and program.live_buffer_bytes > ub_bytes:
            program = None
        return workspace_key, program
    key = 20000 if version == 2 else 2100000
    expert_sort = full_sort_stages("expert", aligned)
    if expert_sort is None:
        return key, None
    prefix = [("expert_ids", "read", 4 * routes), ("row_ordinals", "vector", routes),
              ("cast_experts", "vector", routes), ("negate_experts", "serialized:muls_serialized", routes)]
    if aligned > routes:
        prefix.append(("pad_experts", "vector", aligned - routes))
    prefix.append(("pack_experts", "vector", aligned))
    prefix.extend(expert_sort)
    prefix.extend((("unpack_experts", "vector", 2 * aligned), ("cast_order", "vector", routes),
        ("restore_experts", "serialized:muls_serialized", routes), ("int_experts", "vector", routes),
        ("negate_order", "serialized:muls_serialized", routes), ("inverse_ordinals", "vector", routes)))
    if aligned > routes:
        prefix.append(("pad_order", "vector", aligned - routes))
    prefix.append(("pack_order", "vector", aligned))
    prefix.extend(full_sort_stages("inverse", aligned))
    prefix.append(("unpack_inverse", "vector", 2 * aligned))
    classes = {}
    for core in range(active):
        begin = core * per_core
        end = min(routes, begin + per_core)
        reads = (end - 1) // topk - begin // topk + 1
        stages = list(prefix)
        if core == 0:
            stages.append(("expanded_indices", "write", 4 * routes))
        if core == active - 1:
            # V2 walks every intervening expert ID. V3 writes a count for
            # each distinct active expert. Both inspect all sorted route IDs.
            updates = (max(i for i, n in enumerate(counts) if n) + 1 if version == 2
                       else sum(n > 0 for n in counts))
            stages.extend((("zero_counts", "vector", expert_bytes // 4),
                ("scan_and_update_counts", "scalar", routes + updates),
                ("expert_counts", "write", experts * count_bytes)))
        stages.extend((("hidden_rows", "read", reads * 2 * hidden),
            ("index_rows", "scalar", end - begin), ("expanded_rows", "write", (end - begin) * 2 * hidden)))
        sequence = tuple(stages)
        classes[sequence] = classes[sequence] + 1 if sequence in classes else 1
    return key, VectorCoreStageProgram(tuple((count, 1, stages) for stages, count in classes.items()), live,
        ("EP1_unquantized_full_load_uses_two_full_sorts_per_active_worker", "scalar_index_visits_priced_at_AIV_scalar_capacity",
         "UB_queue_setup_cast_and_pack_issue_and_cross_worker_overlap_approximate"), inactive_cores=cores - active)


def _ungrouped_softmax_topk_rows(tokens, experts, topk, rows_per_core):
    # CANN MoeGatingTopKWithoutGroup<float> and AscendC dav_c220 DoFullSort.
    # One 256-byte GatherMask repeat reads 32 interleaved FP32/INT32 pairs.
    if topk > 32:
        return None
    aligned = ceil_div(experts, 32) * 32
    sort = full_sort_stages("sort", aligned)
    if sort is None:
        return None
    stages = [
        ("logits", "read", 4 * experts), ("max", "vector", experts),
        ("shift", "serialized:adds_serialized", experts), ("exp", "serialized:exp", experts),
        ("sum", "vector", experts), ("normalize", "serialized:muls_serialized", experts),
        # A full sort block has no padding Duplicate before the all-pipe barrier.
        ("normalized_copy", "exact:aiv_veccalc_copy_completion" if experts == aligned
         else "exact:local_ub_copy_contiguous", 4 * aligned),
    ]
    if experts < aligned:
        stages.append(("sort_pad_minus_infinity", "vector", aligned - experts))
    stages.extend(sort)
    stages.extend((("gather_ids", "vector", topk),
                   ("id_copy", "exact:aiv_vecout_copy_issue", 4 * aligned),
                   ("byte_indices", "vector", topk), ("indexed_weights", "vector", topk),
                   ("scaling", "serialized:muls_serialized", topk),
                   ("scores", "write", 4 * topk), ("indices", "write", 4 * topk)))
    full, tail = divmod(tokens, rows_per_core)
    classes = tuple((count, repeat, tuple(stages)) for count, repeat in
                    ((full, rows_per_core), (int(bool(tail)), tail)) if count)
    live_bytes = 14 * aligned * 4 + 3 * ceil_div(topk, 8) * 32
    return VectorCoreStageProgram(classes, live_bytes, (
        "source_ungrouped_FP32_softmax_and_fenced_full_sort",
        "pre_sort_all_pipe_barrier_control_unpriced",
        "ID_local_queue_issue_uses_source_expert_aligned_bytes_and_separate_short_GM_store",
        "ID_queue_wait_and_overlap_with_intervening_score_work_approximate",
        "ID_source_request_exceeds_topk_local_views_when_K_is_smaller_machine_transfer_extent_unobserved",
        "per_core_id_initialization_scalar_reduce_handoffs_and_ub_queue_setup_partial",
        "reduction_gather_issue_uses_generic_vector_lane_capacity"))


def _weighted_routed_rows(topk, hidden, populations, scale_width, live_buffer_bytes, limitations):
    """Selected rows flow through conversion, weighting, FP32 accumulation and output."""
    stages = [("indices", "read", 4 * topk), ("scales", "read", scale_width * topk)]
    for route in range(topk):
        stages.extend(((f"indexed_row_{route}", "read", 2 * hidden),
                       (f"widen_scale_{route}", "vector", 2 * hidden)))
        if route:
            stages.append((f"accumulate_{route}", "vector", hidden))
    stages.extend((("narrow", "vector", hidden), ("output", "write", 2 * hidden)))
    classes = tuple((count, repeats, tuple(stages)) for count, repeats in populations if count and repeats)
    return VectorCoreStageProgram(classes, live_buffer_bytes, limitations)


def _row_dma_tiles(rows, row_bytes, block_rows, ub_rows, *, indexed, split_one_row=False):
    """Independent vector workers with two UB slots serving row DMA tiles."""
    full, tail = divmod(rows, block_rows)
    classes = []
    for count, extent in ((full, block_rows), (int(bool(tail)), tail)):
        if count == 0:
            continue
        stages = []
        for index, start in enumerate(range(0, extent, ub_rows)):
            live = min(ub_rows, extent - start)
            if indexed:
                stages.append((f"indices_{index}", "read", 8 if split_one_row else 8 * live))
            stages.extend(((f"source_{index}", "read", live * row_bytes),
                           (f"destination_{index}", "write", live * row_bytes)))
        classes.append((count, 1, tuple(stages)))
    tile_bytes = ub_rows * row_bytes + (8 * (1 if split_one_row else ub_rows) if indexed else 0)
    return VectorCoreStageProgram(tuple(classes), 2 * tile_bytes, (
        "source_DSL_double_buffered_rows", "scalar_address_issue_and_tiling_metadata_unpriced",
        "logical_index_and_row_payloads_exclude_DMA_tail_transaction_padding"), 3 if indexed else 2)


def _cann_row_materialization(shape, attributes, cores, ub_bytes):
    if "source_operation" not in attributes:
        return None
    operation = attributes["source_operation"]
    if operation == "rotary_index_select_dim0":
        rows, width = require_shape(shape, ("rows", "hidden"))
        if ("source_rows" not in shape or shape["source_rows"] != 131072 or width != 128
                or attributes["index_bytes"] != 8 or attributes["index_count"] != rows
                or not attributes["scattered"] or not attributes["materialized_output"]):
            return None
        tiling = select_cann_public_rope_gather_v3_tiling(rows, width, 2, cores)
        workers = tiling["real_core_num"]
        per_core, longer = divmod(rows, workers)
        live_bytes = ceil_div(rows, workers) * (8 + 2 * width)
        if live_bytes > ub_bytes // 2:
            return None
        # Tmpl0/10330 loads the worker's INT64 indices, uses each to
        # select one BF16 row, then writes the contiguous output group.
        classes = tuple((count, 1, (("indices", "read", n * 8),
            ("selected_rows", "read", n * width * 2), ("output_rows", "write", n * width * 2)))
            for count, n in ((longer, per_core + 1), (workers - longer, per_core)) if count)
        return "cann_gather_v3_direct_int64", VectorCoreStageProgram(classes, live_bytes, (
            "valid_indexed_rows_only", "scalar_index_issue_queue_and_metadata_unpriced"))
    if operation == "cat_last_dim":
        rows, width = require_shape(shape, ("rows", "hidden"))
        if (attributes["index_count"] != 0 or attributes["scattered"] or not attributes["materialized_output"]
                or "rope_composite_full_width" not in attributes or not attributes["rope_composite_full_width"]):
            return None
        if "source_single_cat_operand" in attributes and attributes["source_single_cat_operand"] is True:
            _, program = _tensor_move_program(rows * width, 2, cores, ub_bytes)
            return "cann_dynamic_tensor_move", program
        if ("source_concat_half_width" not in attributes or attributes["source_concat_half_width"] != 64
                or width != 128):
            return None
        # The nonempty pair uses ConcatDsl READ_ALIGN_NO_UB on the outer
        # row axis. Cache-read and cache-write storage coexist in UB and
        # the host assigns a ceiling number of these tiles to each AIV.
        tile = min(rows, ub_bytes // (2 * width * 2))
        tiles_per_core = ceil_div(ceil_div(rows, tile), cores)
        block = tile * tiles_per_core
        full, tail = divmod(rows, block)
        classes = []
        for count, extent in ((full, block), (int(bool(tail)), tail)):
            if not count:
                continue
            stages = []
            for i, start in enumerate(range(0, extent, tile)):
                half_bytes = min(tile, extent - start) * width
                stages.extend(((f"left_{i}", "read", half_bytes), (f"right_{i}", "read", half_bytes),
                               (f"output_{i}", "write", 2 * half_bytes)))
            classes.append((count, 1, tuple(stages)))
        return "cann_dsl_aligned_concat", VectorCoreStageProgram(tuple(classes), 4 * tile * width, (
            "aligned_BF16_concat_DMA_payload", "UB_local_assembly_and_address_issue_unpriced"))
    if operation in ("contiguous_row_slice", "contiguous_head_slice"):
        rows, width = require_shape(shape, ("rows", "hidden"))
        stride = require_positive_integer(attributes, "source_row_stride_bytes")
        offset = attributes["source_slice_offset_bytes"]
        if (type(offset) is not int or offset < 0 or offset % 32 or stride % 32
                or 2 * width % 32 or attributes["index_count"] != 0):
            return None
        head_slice = operation == "contiguous_head_slice"
        if head_slice:
            heads = require_positive_integer(attributes, "source_head_count")
            pitch = require_positive_integer(attributes, "source_head_stride_bytes")
            if (width % heads or width // heads != 64 or pitch != 256
                    or offset % pitch + 2 * (width // heads) > pitch
                    or rows > 1 and (stride != 48 * pitch
                        or offset % stride // pitch + heads > stride // pitch)):
                return None
            if rows == 1:
                rows, width = heads, width // heads
                head_slice = False
        elif 2 * width + offset % stride > stride or stride <= 2 * width or rows == 1:
            return None
        # BOTH_ALIGN keys 524000000 (two axes) and 534000000 (three).
        # Singleton outer axes collapse. Both allocate two UB payload slots.
        active = ceil_div(cores, 4) if rows * width < 1 << 20 else cores
        block = ceil_div(rows, active)
        capacity = (ub_bytes - 1024) // (4 * width)
        if capacity <= 0:
            return None
        divisions = ceil_div(block, capacity)
        tile = ceil_div(block, divisions) if head_slice else block // divisions
        return "cann_dsl_aligned_row_slice", _row_dma_tiles(rows, 2 * width, block, tile, indexed=False)
    if operation == "embedding" and "source_embedding_rows" in attributes:
        rows, width = require_shape(shape, ("rows", "hidden"))
        table_rows = require_positive_integer(attributes, "source_embedding_rows")
        if (shape["element_count"] != rows * width
                or "elements" in shape and require_positive_integer(shape, "elements") != rows * width
                or "dtype_bytes" in shape and require_positive_integer(shape, "dtype_bytes") != 2
                or "source_rows" in shape and require_positive_integer(shape, "source_rows") != table_rows
                or "gather_factor" in attributes and require_positive_integer(attributes, "gather_factor") != 1):
            raise ValueError("CANN embedding requires one lookup per row and a consistent local table extent")
        if (require_positive_integer(attributes, "index_bytes") != 8
                or require_positive_integer(attributes, "index_count") != rows
                or attributes["scattered"] is not True or attributes["materialized_output"] is not True
                or "source_contiguous_id_vector" in attributes and attributes["source_contiguous_id_vector"] is not True):
            raise ValueError("CANN embedding requires contiguous INT64 indices and materialized output")
        if 2 * table_rows * width <= ub_bytes or width not in (2048, 2560, 4096, 5120):
            return None
        # 910B BF16/INT64 GatherV2 DSL keys 900015010 and 900015015,
        # validated for the standard vocabulary-table widths. GatherSchedule
        # divides the UB into four gather shares and one index share, aligns
        # to a 32-byte block and double-buffers both ports.
        if rows == 1:
            block = ceil_div(width, cores)
            return "cann_dsl_indexed_row", _row_dma_tiles(
                width, 2, block, block, indexed=True, split_one_row=True)
        block = ceil_div(rows, cores)
        gather_elements = (ub_bytes // 5 // 32 * 32)  # four shares / two slots / two-byte BF16
        tile_limit = gather_elements // width
        if not tile_limit:
            return None
        tile = ceil_div(block, ceil_div(block, tile_limit))
        return "cann_dsl_indexed_row", _row_dma_tiles(rows, 2 * width, block, tile, indexed=True)
    return None


def _full_route_unpermute(tokens, topk, hidden, cores, ub_bytes):
    """BF16 + FP32 probabilities key 25, using the complete hidden-row domain."""
    # MoeTokenUnpermute::TilingHiddenSize / SetBufferNum retain 5 KiB for
    # map/probability slices. Device Init uses a 512-element-aligned row.
    aligned = ceil_div(hidden, 512) * 512
    for slots in (4, 3, 2):
        row_bytes = (2 * slots + 10) * aligned
        if aligned <= ((ub_bytes - 5120) // (2 * slots + 10) - 1) // 512 * 512:
            break
    else:
        return None
    bulk, tail = divmod(tokens, cores)
    max_map_rows = (ub_bytes - row_bytes - 256) // (8 * topk)
    if not max_map_rows:
        return None
    live = row_bytes + 256 + 8 * topk * min(bulk, max_map_rows)
    return _weighted_routed_rows(topk, hidden, ((tail, bulk + 1), (cores - tail, bulk)),
        4, live, ("MoeTokenUnpermute_key25_full_expert_range_assumes_nonzero_selected_softmax_weights",
                  "per_row_map_bytes_aggregated_across_source_token_batches_queue_prefetch_partial"))


def select_moe_compute_expert_tokens_tiling_key(
        routed_items: int, experts: int) -> int:
    """Return the CANN host tiler's Int32SS/M/L program key."""

    for name, value in (("routed_items", routed_items), ("experts", experts)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"CANN MoeComputeExpertTokens {name} must be an integer")
        if value <= 0:
            raise ValueError(f"CANN MoeComputeExpertTokens {name} must be positive")
    if routed_items > _CANN_MOE_COMPUTE_EXPERT_TOKENS_MAX_SORTED:
        raise ValueError(
            "CANN MoeComputeExpertTokens sorted input exceeds the source "
            "limit of 2**24 elements")
    if experts > _CANN_MOE_COMPUTE_EXPERT_TOKENS_MAX_EXPERTS:
        raise ValueError(
            "CANN MoeComputeExpertTokens expert count exceeds the source "
            "limit of 2048")
    if ((routed_items <= _CANN_MOE_COMPUTE_EXPERT_TOKENS_SORTED_BOUND
         and experts <= _CANN_MOE_COMPUTE_EXPERT_TOKENS_EXPERT_BOUND)
            or (routed_items
                == _CANN_MOE_COMPUTE_EXPERT_TOKENS_SPECIAL_SORTED
                and experts
                == _CANN_MOE_COMPUTE_EXPERT_TOKENS_SPECIAL_EXPERTS)):
        return 1001
    if experts <= _CANN_MOE_COMPUTE_EXPERT_TOKENS_EXPERT_BOUND:
        return 1002
    return 1003


def _align_up(value: int, alignment: int) -> int:
    return ceil_div(value, alignment) * alignment


def _align_down(value: int, alignment: int) -> int:
    return value // alignment * alignment


def _select_cann_swiglu_buffer_tiling(
        rows: int, columns: int, vector_cores: int, buffer_count: int):
    input_bytes = _CANN_8_5_0_SWIGLU_BF16_BYTES
    ub_min_block_len = (
        _CANN_8_5_0_SWIGLU_UB_ALIGNMENT_BYTES // input_bytes)
    cache_line_len = (
        _CANN_8_5_0_SWIGLU_L2_CACHE_LINE_BYTES // input_bytes)
    single_element_bytes = (
        buffer_count * _CANN_8_5_0_SWIGLU_QUEUE_COUNT * input_bytes
        + _CANN_8_5_0_SWIGLU_BF16_BUFFER_COUNT * 4)
    max_tile_len = _align_down(
        _CANN_8_5_0_SWIGLU_UB_BYTES // single_element_bytes,
        ub_min_block_len)
    is_32_byte_aligned = columns % ub_min_block_len == 0
    copy_col_limit = (
        _CANN_8_5_0_SWIGLU_COPY_MAX_BLOCK_LENGTH
        if is_32_byte_aligned
        else _CANN_8_5_0_SWIGLU_COPY_MAX_BLOCK_LENGTH // input_bytes)
    base_col_len = min(columns, max_tile_len, copy_col_limit)
    if base_col_len < columns and base_col_len > cache_line_len:
        base_col_len = _align_down(base_col_len, cache_line_len)
    max_base_row_len = min(
        rows, _CANN_8_5_0_SWIGLU_COPY_MAX_BLOCK_COUNT)

    def must_use_one_row(candidate_col_len: int) -> bool:
        stride = columns * 2 - candidate_col_len
        if is_32_byte_aligned:
            return stride > (
                _CANN_8_5_0_SWIGLU_COPY_MAX_BLOCK_LENGTH
                * ub_min_block_len)
        return stride * input_bytes > (
            _CANN_8_5_0_SWIGLU_COPY_MAX_BLOCK_LENGTH)

    best = None
    best_rank = None
    while True:
        base_row_len = min(
            max_tile_len // _align_up(base_col_len, ub_min_block_len),
            max_base_row_len)
        if (base_row_len < 1
                or (base_row_len > 1
                    and must_use_one_row(base_col_len))):
            if best is None:
                raise ValueError(
                    "CANN 8.5.0 SwiGLU source tiler found no legal base tile")
            break

        tail_col_len = columns % base_col_len
        if not (base_row_len > 1 and must_use_one_row(tail_col_len)):
            total_tiles = (
                ceil_div(rows, base_row_len)
                * ceil_div(columns, base_col_len))
            block_dim = min(total_tiles, vector_cores)
            base_size = base_row_len * base_col_len
            complete_base_tiles = (
                rows // base_row_len) * (columns // base_col_len)
            rank = (
                block_dim, -total_tiles, base_size, complete_base_tiles)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = {
                    "base_row_len": base_row_len,
                    "base_col_len": base_col_len,
                    "total_tiles": total_tiles,
                    "block_dim": block_dim,
                    "tiles_per_core": ceil_div(total_tiles, block_dim),
                }

        if (base_col_len <= cache_line_len
                or base_row_len >= max_base_row_len):
            break
        if base_col_len % cache_line_len == 0:
            base_col_len -= cache_line_len
        else:
            base_col_len = _align_down(base_col_len, cache_line_len)

    if best is None:
        raise ValueError(
            "CANN 8.5.0 SwiGLU source tiler found no legal base tile")
    return best


def select_cann_swiglu_tiling(
        rows: int, columns: int, vector_cores: int):
    """Return the CANN ops-nn 8.5.0 BF16 SwiGLU host tiling result.

    This is a direct translation of ``GluSingleTilingCalculator`` in
    ``cann/ops-nn@9f8a66e795ef1842c2118cf5bbadfe3624bdd1ef`` at
    ``activation/swi_glu/op_host/swi_glu_tiling.cpp``.  It uses the Ascend
    910B platform's 192 KiB UB and source constants only; no duration,
    profiler counter, or per-shape observation participates.
    """

    for name, value in (
            ("rows", rows), ("columns", columns),
            ("vector_cores", vector_cores)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"CANN SwiGLU {name} must be an integer")
        if value <= 0:
            raise ValueError(f"CANN SwiGLU {name} must be positive")

    double_buffer = _select_cann_swiglu_buffer_tiling(
        rows, columns, vector_cores, 2)
    selected = double_buffer
    queue_depth = 2
    if double_buffer["tiles_per_core"] == 2:
        single_buffer = _select_cann_swiglu_buffer_tiling(
            rows, columns, vector_cores, 1)
        if (single_buffer["tiles_per_core"] == 1
                and single_buffer["block_dim"]
                >= double_buffer["block_dim"]):
            selected = single_buffer
            queue_depth = 1
    return {
        "base_row_len": selected["base_row_len"],
        "base_col_len": selected["base_col_len"],
        "total_tiles": selected["total_tiles"],
        "block_dim": selected["block_dim"],
        "queue_depth": queue_depth,
    }


def _cann_swiglu_source_parameters(
        rows: int, columns: int, vector_cores: int):
    launch_fact = select_cann_swiglu_tiling(rows, columns, vector_cores)
    total_tiles = launch_fact["total_tiles"]
    exact_cores = launch_fact["block_dim"]
    serial_invocations = ceil_div(total_tiles, exact_cores)
    parameters = {
        "lowered_vector_operations": float(3 * rows * columns),
        "vector_exp_serial_invocations": float(serial_invocations),
        "vector_div_serial_invocations": float(serial_invocations),
        "swiglu_base_row_len": float(launch_fact["base_row_len"]),
        "swiglu_base_col_len": float(launch_fact["base_col_len"]),
        "swiglu_total_tiles": float(total_tiles),
        "swiglu_queue_depth": float(launch_fact["queue_depth"]),
    }
    return launch_fact, parameters


def validate_cann_moe_swiglu_launch(
        hardware_id: str, dtype: str, shape: Mapping[str, int],
        attributes: Mapping[str, object], launch: LaunchConfig) -> None:
    """Validate the exact CANN MoE SwiGLU source launch contract."""

    if hardware_id != "ascend_910b" or dtype != "bf16":
        raise ValueError(
            "VECTOR/moe_swiglu source launch requires ascend_910b BF16")
    if (launch.algorithm != "aclnn_moe_swiglu"
            or launch.execution_variant != "moe_swiglu"):
        raise ValueError(
            "VECTOR/moe_swiglu source launch requires the exact CANN "
            "algorithm identity")
    tokens, topk, intermediate = require_shape(
        shape, ("tokens", "topk", "intermediate"))
    routed_rows = require_positive_integer(attributes, "routed_rows")
    if routed_rows > tokens * topk:
        raise ValueError(
            "VECTOR/moe_swiglu routed_rows cannot exceed tokens * topk")
    launch_fact, expected_parameters = _cann_swiglu_source_parameters(
        routed_rows, intermediate, 48)
    expected_grid = (launch_fact["block_dim"], 1, 1)
    if launch.grid != expected_grid or launch.block != (1, 1, 1):
        raise ValueError(
            "VECTOR/moe_swiglu geometry disagrees with the CANN source "
            f"tiler: expected grid={expected_grid}, block=(1, 1, 1), "
            f"actual grid={launch.grid}, block={launch.block}")
    if dict(launch.parameters) != expected_parameters:
        raise ValueError(
            "VECTOR/moe_swiglu parameters disagree with the CANN source "
            "tiler")


@runtime_lru_cache(maxsize=512)
def cann_rotary_mul_launch(elements, heads):
    """Bind the CANN 8.5.1 rotary Mul tile and its qualified AIV stages."""
    width = _CANN_ROTARY_MUL_COLUMNS
    cores = _CANN_ROTARY_MUL_AIV_COUNT
    if type(heads) is not int or heads not in (8, 32) or elements <= 0 or elements % (heads * width):
        raise ValueError("CANN rotary Mul requires whole rows of eight or 32 BF16 heads")
    rows = elements // (heads * width)
    if rows > 8192:
        return None

    tiles_per_worker = 1
    if rows == 1:
        if heads == 8:
            key, tile_factor = 221000000, 0
            tiles = ((heads * width, width),)
        else:
            key, tile_factor = 221000002, width
            tiles = ((width, width),) * heads
    elif rows <= cores:
        stripes = 1 << ((cores // rows).bit_length() - 1)
        if stripes >= heads:
            key, tile_factor = 212100003, width * heads // stripes
            payload = (tile_factor, tile_factor)
        else:
            key, tile_factor = 212100002, heads // stripes
            payload = (tile_factor * width, width)
        tiles = (payload,) * (rows * stripes)
    else:
        key = 212100001
        capacity = _CANN_ROTARY_MUL_UB_ELEMENTS // (heads * width)
        tiles_per_worker = ceil_div(rows, cores * capacity)
        if tiles_per_worker == 1:
            tile_factor = ceil_div(rows, cores)
            if heads == 8 and rows in (75, 81, 87, 93):
                # These four compiler payloads use three rows per tile.
                tile_factor = 3
        else:
            power_of_two = 1 << (capacity.bit_length() - 1)
            tile_factor = (power_of_two if rows <= cores * tiles_per_worker * power_of_two
                           else capacity)
        full, tail = divmod(rows, tile_factor)
        tiles = ((tile_factor * heads * width, tile_factor * width),) * full
        if tail:
            tiles += ((tail * heads * width, tail * width),)

    # The independent serialized Cast and Mul controls cover 32–8192
    # elements per invocation. Other sizes keep the generic approximation.
    if any(not 32 <= rhs <= lhs <= 8192 for lhs, rhs in tiles):
        return None
    workers = Counter(tiles[start:start + tiles_per_worker]
                      for start in range(0, len(tiles), tiles_per_worker))

    def stages(worker):
        for index, (lhs, rhs) in enumerate(worker):
            yield f"lhs_{index}", "read", 2 * lhs
            yield f"widen_lhs_{index}", "serialized:cast_bf16_to_fp32_serialized", lhs
            yield f"rhs_{index}", "read", 2 * rhs
            yield f"widen_rhs_{index}", "serialized:cast_bf16_to_fp32_serialized", rhs
            yield f"multiply_{index}", "serialized:mul_serialized", lhs
            yield f"round_{index}", "serialized:cast_fp32_to_bf16_serialized", lhs
            yield f"output_{index}", "write", 2 * lhs

    # Source operand lifetimes admit at most two FP32 inputs, a FP32
    # result and the BF16 ingress/egress payloads in one tile.
    live_bytes = max(16 * lhs + 6 * rhs for lhs, rhs in tiles)
    program = VectorCoreStageProgram(
        tuple((count, 1, tuple(stages(worker))) for worker, count in workers.items()),
        live_bytes,
        ("compiler_tiling_and_per_aiv_payload", "serialized_cast_and_FP32_multiply_service",
         "broadcast_lowering_scalar_queues_and_GM_acknowledgements_unpriced"),
    )
    parameters = {"cann_tiling_key": float(key)}
    if tile_factor:
        parameters.update(elementwise_block_factor=float(tiles_per_worker),
                          elementwise_ub_factor=float(tile_factor))
    return LaunchConfig(algorithm=CANN_ROTARY_MUL_ALGORITHM,
        grid=(sum(workers.values()), 1, 1), block=(1, 1, 1), execution_variant="elementwise",
        parameters=parameters, source_program=program)


def normalize_cann_vector_launch(launch, physical, attributes):
    """Validate self-contained CANN calls, rebinding exact legacy geometry."""
    if launch.execution_variant == "reduce" and attributes["operation"] == "argmax":
        expected = cann_argmax_v2_launch(physical, "fp32", attributes)
        if launch != expected:
            raise ValueError("ArgMaxV2 launch must match its source tiling and per-core VCMAX work")
        return expected
    if launch.algorithm == "aclnn_moe_transpose":
        return bind_legacy_transpose_launch(launch, physical)
    if (launch.algorithm == CANN_ROTARY_MUL_ALGORITHM
            or CANN_ROTARY_MUL_HEAD_ATTRIBUTE in attributes):
        if CANN_ROTARY_MUL_HEAD_ATTRIBUTE not in attributes:
            raise ValueError("CANN rotary Mul launch needs its declared broadcast heads")
        expected = cann_rotary_mul_launch(physical["element_count"], attributes[CANN_ROTARY_MUL_HEAD_ATTRIBUTE])
        if expected is not None:
            if launch != expected and launch != replace(expected, source_program=None):
                raise ValueError("CANN rotary Mul launch differs from its compiled tiles and stages")
            return expected
        if launch.algorithm != "aclnn_elementwise":
            raise ValueError("CANN rotary Mul outside the measured service domain uses generic elementwise")
        # The generic elementwise call still needs its ordinary tiling checks.
        return None
    if launch.algorithm == "vllm_ascend_split_qkv_rmsnorm_rope":
        expected = split_qkv_rmsnorm_rope_launch(physical, attributes, launch.grid[0])
        if (expected.parameters["v_batch_rows_per_tile"] == 0.0 and launch.source_program is None
                and launch == replace(expected, parameters={**expected.parameters, "v_batch_rows_per_tile": 1.0})):
            # Older serializers clamped this host tiling field to one.
            return expected
        if launch != expected and (launch.source_program is not None or launch != replace(expected, source_program=None)):
            raise ValueError("fused QKV launch disagrees with its source tiling and vector-core stages")
        return expected
    raise ValueError("no source binding for the supplied CANN launch")


def validate_vector_core_program(launch, physical, shape, attributes):
    """Check AIV roles, worker geometry and conservation of logical operands."""
    program = launch.source_program
    if sum(count for count, _, _ in program.classes) + program.inactive_cores != launch.grid_size or launch.block != (1, 1, 1):
        raise ValueError("vector core stage populations differ from the selected launch")
    variant = launch.execution_variant
    if variant == "moe_cast":
        if attributes["cast_role"] == "expert_tokens":
            elements = physical["experts"]
            expected = (4 * elements, 8 * elements, elements)
        elif attributes["cast_role"] == "finalize_weights":
            elements = physical["tokens"] * physical["topk"]
            if program.demand("serialized:cast_fp32_to_bf16_serialized") != elements:
                raise ValueError("finalizer weight Cast must narrow every FP32 route weight to BF16")
            expected = (4 * elements, 2 * elements, 0)
        else:
            raise ValueError("the routing ID cast does not bind typed input/output widths")
    elif variant == "elementwise" and attributes["operation"] == "copy":
        if (attributes["reads"], attributes["writes"]) != (1, 1):
            raise ValueError("vector core copy requires a single input and output")
        elements = physical["element_count"]
        payload = physical["dtype_bytes"] * elements
        # Each launching core fetches its source flowtable before
        # issuing the dependent element payload load and store.
        tiling_bytes = sum(count * repeats * size for count, repeats, stages in program.classes
            for name, role, size in stages if name == "tiling" and role == "read")
        expected = (payload + tiling_bytes, payload, 0)
    elif variant == "gather":
        payload = physical["rows"] * physical["hidden"] * shape["dtype_bytes"]
        indices = attributes["index_count"]
        if indices and (indices != physical["rows"] or attributes["index_bytes"] != 8):
            raise ValueError("indexed vector row copy requires one INT64 ID per output row")
        if indices == 1:
            indices = launch.grid_size
        tiling_bytes = sum(count * repeats * size for count, repeats, stages in program.classes
            for name, role, size in stages if name == "tiling" and role == "read")
        if tiling_bytes and (launch.algorithm != "cann_dynamic_tensor_move"
                or indices or tiling_bytes != 32 * launch.grid_size):
            raise ValueError("a contiguous TensorMove requires a 32-byte flowtable per vector core")
        expected = (payload + indices * attributes["index_bytes"] + tiling_bytes, payload, 0)
    elif variant == "moe_range":
        elements = physical["tokens"] * physical["topk"]
        cores = launch.grid_size
        share = (elements + cores - 1) // cores
        full, tail = divmod(elements, share)
        initializers = min(full + 1, cores)
        tile = (program.live_buffer_bytes - 512) // 4
        if tile < 64 or tile % 64 or launch.algorithm != "aclnn_moe_range":
            raise ValueError("INT32 Range requires the dynamic TIK program and aligned output buffer")
        vector_blocks = full * ((share + 63) // 64) + (tail + 63) // 64
        copies = full * ((share + tile - 1) // tile) + (tail + tile - 1) // tile
        if program.demand("exact:local_ub_copy_contiguous") != 256 * copies:
            raise ValueError("Range must seed each UB tile from one contiguous 256-byte vector")
        expected = (32 * cores, 4 * elements, 64 * (5 * initializers + vector_blocks))
    elif variant == "moe_abs":
        elements = physical["tokens"] * physical["topk"]
        expected = (4 * elements, 4 * elements, elements)
    elif variant == "moe_init_routing":
        tokens, topk, hidden = (physical[name] for name in ("tokens", "topk", "hidden"))
        routes = tokens * topk
        active = launch.grid_size - program.inactive_cores
        aligned = (routes + 31) // 32 * 32
        if program.grid_barriers:
            # The full hardware-aware selector is replayed by
            # has_legacy_init_worker_launch at the prediction boundary.
            if ("active_num" not in attributes or launch.parameters["cann_tiling_key"] not in (1, 2)
                    or program.demand("scalar") != 2 * routes):
                raise ValueError("legacy workspace routing needs one inverse and one gather visit per route")
            expected = tuple(program.demand(role) for role in ("read", "write", "vector"))
        else:
            if ("active_num" not in attributes or launch.parameters["cann_tiling_key"] != 0
                    or program.demand("exact:aiv_fp32_sort32") != 2 * active * aligned
                    or program.demand("scalar") != routes):
                raise ValueError("legacy InitRouting key0 requires two sorts per active worker and one index per route")
            hidden_reads = sum(count * repeat * units for count, repeat, stages in program.classes
                for name, role, units in stages if (name, role) == ("hidden", "read"))
            if hidden_reads not in (2 * tokens * hidden, 2 * tokens * hidden * active):
                raise ValueError("legacy InitRouting workers must read the hidden rows for their N or K partition")
            expected = (8 * active * routes + hidden_reads, (2 * hidden + 8) * routes,
                        active * (4 * routes + 2 * (aligned - routes) + 6 * aligned))
    elif variant in ("moe_init_routing_v2", "moe_init_routing_v3"):
        tokens, topk, hidden, experts = (physical[key] for key in ("tokens", "topk", "hidden", "experts"))
        routes = tokens * topk
        if program.grid_barriers:
            version = 2 if variant == "moe_init_routing_v2" else 3
            if (launch.parameters["cann_tiling_key"] != workspace_sort_key(routes, launch.grid_size, version)
                    or "tokens_per_expert" not in attributes or program != workspace_sort_program(
                        tokens, topk, hidden, attributes["tokens_per_expert"], launch.grid_size, version)):
                raise ValueError("workspace routing must match its published worker phases and physical AIV handoffs")
            expected = tuple(program.demand(role) for role in ("read", "write", "vector"))
        else:
            per_core = (routes + launch.grid_size - 1) // launch.grid_size
            active = (routes + per_core - 1) // per_core
            aligned = (routes + 31) // 32 * 32
            count_bytes = 4 if variant == "moe_init_routing_v2" else 8
            row_reads = sum((min(routes, offset + per_core) - 1) // topk - offset // topk + 1
                for offset in range(0, routes, per_core))
            if ("tokens_per_expert" not in attributes or launch.grid_size - active != program.inactive_cores
                    or program.demand("exact:aiv_fp32_sort32") != 2 * aligned * active
                    or launch.parameters["cann_tiling_key"] != (20000 if count_bytes == 4 else 2100000)):
                raise ValueError("full-load routing requires the selected key, histogram and two sorts per active AIV")
            counts = attributes["tokens_per_expert"]
            updates = (max(i for i, n in enumerate(counts) if n) + 1 if count_bytes == 4
                       else sum(n > 0 for n in counts))
            sort_roles = validate_full_sort_stages(program, aligned, ("expert", "inverse"))
            roles = {role for _, _, stages in program.classes for _, role, _ in stages if ":" in role}
            if (roles - sort_roles != {"serialized:muls_serialized"}
                    or program.demand("serialized:muls_serialized") != 3 * active * routes
                    or program.demand("scalar") != 2 * routes + updates):
                raise ValueError("full-load routing requires two source-ordered sorts and the selected histogram scan")
            vector_work = active * (5 * routes + 2 * (aligned - routes) + 6 * aligned)
            vector_work += ((experts * count_bytes + 31) // 32) * 8
            expected = (4 * active * routes + 2 * hidden * row_reads,
                        2 * hidden * routes + 4 * routes + experts * count_bytes, vector_work)
    elif variant == "moe_gating_topk":
        if attributes is None or "emit_router_output" not in attributes or attributes["emit_router_output"] is not False:
            raise ValueError("ungrouped gating worker requires the two-output FP32 score/INT32 ID contract")
        tokens, experts, topk = (physical[key] for key in ("tokens", "experts", "topk"))
        expected = (4 * tokens * experts, 8 * tokens * topk,
                    tokens * (2 * experts + (-experts % 32) + 3 * topk))
        aligned = (experts + 31) // 32 * 32
        sort_roles = validate_full_sort_stages(program, aligned, ("sort",))
        normalized_role = ("exact:aiv_veccalc_copy_completion" if experts == aligned
                           else "exact:local_ub_copy_contiguous")
        services = {normalized_role: 4 * aligned, "exact:aiv_vecout_copy_issue": 4 * aligned,
            "serialized:adds_serialized": experts, "serialized:exp": experts,
            "serialized:muls_serialized": experts + topk}
        if topk > 32:
            raise ValueError("the local output queue service requires one GatherMask repeat")
        before_sort = (("normalize", "serialized:muls_serialized", experts),
                       ("normalized_copy", normalized_role, 4 * aligned))
        if experts < aligned:
            before_sort += (("sort_pad_minus_infinity", "vector", aligned - experts),)
        output = (("gather_ids", "vector", topk), ("id_copy", "exact:aiv_vecout_copy_issue", 4 * aligned),
                  ("byte_indices", "vector", topk), ("indexed_weights", "vector", topk),
                  ("scaling", "serialized:muls_serialized", topk),
                  ("scores", "write", 4 * topk), ("indices", "write", 4 * topk))
        for _, _, stages in program.classes:
            sort_start = stages.index(("sort_sort32", "exact:aiv_fp32_sort32", aligned))
            if stages[sort_start - len(before_sort):sort_start] != before_sort or stages[-len(output):] != output:
                raise ValueError("normalized-score and queued ID copies require their own source roles and order")
        roles = {role for _, _, stages in program.classes for _, role, _ in stages if ":" in role}
        if roles - sort_roles != services.keys() or any(
                program.demand(role) != tokens * units for role, units in services.items()):
            raise ValueError("ungrouped gating requires the padded sort and source merge services for each row")
    elif variant in ("moe_token_unpermute", "moe_finalize_routing"):
        tokens, topk, hidden = (physical[name] for name in ("tokens", "topk", "hidden"))
        scale_width = 4 if variant == "moe_token_unpermute" else 2
        expected = (tokens * topk * (2 * hidden + 4 + scale_width),
                    2 * tokens * hidden, 3 * tokens * topk * hidden)
    else:
        raise ValueError("vector core program requires declared input and output semantics")
    if variant not in ("moe_init_routing", "moe_init_routing_v2", "moe_init_routing_v3") and (program.inactive_cores or program.demand("scalar")):
        raise ValueError("selected vector source does not declare inactive workers or scalar routing work")
    if tuple(program.demand(role) for role in ("read", "write", "vector")) != expected:
        raise ValueError("vector core program differs from semantic operand extents or operation work")


def validate_cann_vector_tiling(
        launch, shape, graph_padding, attributes=None):
    """Validate CANN 8.5.1 keys, payloads and queue depths against the source."""
    parameters = launch.parameters
    tiling_key = parameters["cann_tiling_key"]
    if launch.execution_variant == "rmsnorm":
        # rms_norm.cpp:31-34/49-58 binds key 0 to KernelRmsNorm, key 1
        # to KernelRmsNormSplitD and key 2 to KernelRmsNormMergeN.
        allowed_keys = (0, 1, 2)
        key_owner = "RmsNorm"
    elif launch.execution_variant == "add_rmsnorm":
        allowed_keys = (30, 31, 33)
        key_owner = "AddRmsNorm"
    elif launch.execution_variant == "moe_init_routing":
        key_owner = "legacy full-extent MoeInitRouting"
        allowed_keys = (0, 1, 2)
    elif launch.execution_variant in ("moe_init_routing_v2", "moe_init_routing_v3"):
        key_owner = launch.execution_variant
        allowed_keys = (10001, 10002, 20000) if key_owner == "moe_init_routing_v2" else (1000000, 1100000, 2100000)
    elif launch.execution_variant == "paged_kv_cache":
        allowed_keys = (200_000_000, 202_000_000)
        key_owner = "ReshapeAndCache"
    elif launch.execution_variant in ("rotary", "rope"):
        allowed_keys = (22, 24)
        key_owner = "ATB BF16 RoPE"
    elif launch.execution_variant == "moe_compute_expert_tokens":
        allowed_keys = (1001, 1002, 1003)
        key_owner = "MoeComputeExpertTokens"
    elif launch.execution_variant == "moe_finalize_routing":
        allowed_keys = (20036,)
        key_owner = "MoeFinalizeRoutingV2 BF16 no-bias"
    elif launch.execution_variant == "elementwise":
        allowed_keys = (210_000_000, 210_010_000, 210_020_000)
        key_owner = "TBE elementwise"
    else:
        raise ValueError(
            "VECTOR cann_tiling_key requires a supported CANN "
            "operator variant")
    if (not tiling_key.is_integer()
            or int(tiling_key) not in allowed_keys):
        raise ValueError(
            f"VECTOR cann_tiling_key must be one of the supported "
            f"CANN 8.5.1 {key_owner} keys {allowed_keys}")
    if launch.execution_variant == "paged_kv_cache":
        seq_len, num_kv_heads, head_dim = require_shape(
            shape, ("seq_len", "num_kv_heads", "head_dim"))
        expected_key = _reshape_cache_source_tiling_key(
            seq_len, num_kv_heads, head_dim)
        if int(tiling_key) != expected_key:
            raise ValueError(
                "VECTOR ReshapeAndCache cann_tiling_key disagrees with "
                "the source selector: "
                f"expected={expected_key}, actual={int(tiling_key)}")
    if launch.execution_variant in ("rotary", "rope"):
        physical_shape = shape
        if graph_padding:
            if attributes is None or "model_input_shape" not in attributes:
                raise ValueError(
                    "VECTOR CANN RoPE graph padding requires its physical "
                    "model_input_shape")
            physical_shape = attributes["model_input_shape"]
        seq_len, _, _, head_dim = require_shape(
            physical_shape,
            ("seq_len", "num_query_heads", "num_kv_heads", "head_dim"))
        expected_key = _cann_rope_source_tiling_key(seq_len, head_dim)
        if int(tiling_key) != expected_key:
            raise ValueError(
                "VECTOR CANN RoPE tiling key disagrees with the source "
                f"selector: expected={expected_key}, actual={int(tiling_key)}")
    if launch.execution_variant in _CANN_MOE_INIT_ROUTING_VARIANTS:
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import configured_static_launch_hardware
        source_attributes = dict(attributes or {})
        source_attributes.setdefault("launch_strategy", "observed")
        expected_launch = select_vector_launch(
            shape, "bf16", launch.execution_variant, source_attributes,
            configured_static_launch_hardware("ascend_910b"))
        expected_key = expected_launch.parameters.get("cann_tiling_key")
        if expected_key is None or tiling_key != expected_key:
            raise ValueError(
                "VECTOR CANN MoeInitRouting cann_tiling_key disagrees with "
                "the source selector: "
                f"expected={expected_key}, actual={tiling_key}")
    if launch.execution_variant in ("rmsnorm", "add_rmsnorm"):
        candidate_shapes = [shape]
        if graph_padding:
            if attributes is None or "model_input_shape" not in attributes:
                raise ValueError(
                    "VECTOR CANN normalization graph padding requires its "
                    "physical model_input_shape")
            physical_shape = attributes["model_input_shape"]
            if physical_shape != shape:
                candidate_shapes.append(physical_shape)
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import configured_static_launch_hardware
        source_attributes = dict(attributes or {})
        source_attributes.setdefault("launch_strategy", "observed")
        source_hardware = configured_static_launch_hardware("ascend_910b")
        opaque_merge_work = (
            launch.execution_variant == "rmsnorm"
            and "input_materialization" not in source_attributes)

        def is_unbound_merge_work(name):
            return opaque_merge_work and name in (
                "norm_merge_n_performance_flag",
                "lowered_vector_input_operations",
                "lowered_vector_reduce_operations",
                "lowered_vector_output_operations",
            )

        expected_launches = tuple(
            select_vector_launch(
                candidate_shape, "bf16", launch.execution_variant,
                source_attributes, source_hardware)
            for candidate_shape in candidate_shapes)
        if not any(
                all(
                        is_unbound_merge_work(name)
                    or parameters.get(name) == expected_value
                    for name, expected_value in expected.parameters.items())
                for expected in expected_launches):
            expected = expected_launches[0]
            for name, expected_value in expected.parameters.items():
                if is_unbound_merge_work(name):
                    continue
                if parameters.get(name) != expected_value:
                    message = (
                        "VECTOR CANN normalization tiling payload disagrees "
                        "with its source selector"
                        if name == "cann_tiling_payload_bytes" else
                        "VECTOR CANN normalization tiling disagrees with its "
                        "source selector")
                    raise ValueError(
                        f"{message} for {name}: expected={expected_value}, "
                        f"actual={parameters.get(name)}")
    if launch.execution_variant in ("rmsnorm", "add_rmsnorm"):
        # Select the configured materialization mechanism. Ordinary
        # RMSNorm uses a 28-byte reference access pending its ABI
        # and issued-load binding. AddRmsNorm has an 80-byte binding.
        payload_bytes = parameters["cann_tiling_payload_bytes"]
        expected_payload_bytes = (
            _CANN_8_5_1_RMSNORM_TILING_PAYLOAD_BYTES if launch.execution_variant == "rmsnorm"
            else _CANN_8_5_1_ADD_RMSNORM_TILING_PAYLOAD_BYTES)
        if payload_bytes != expected_payload_bytes:
            raise ValueError(
                "VECTOR CANN normalization tiling payload disagrees "
                "with its fixed CANN 8.5.1 source entry: "
                f"expected={expected_payload_bytes}, "
                f"actual={payload_bytes}")
    if launch.execution_variant == "moe_compute_expert_tokens":
        expected_key = select_moe_compute_expert_tokens_tiling_key(
            shape["tokens"] * shape["topk"], shape["experts"])
        if int(tiling_key) != expected_key:
            raise ValueError(
                "VECTOR MoeComputeExpertTokens cann_tiling_key "
                "disagrees with the source selector: "
                f"expected={expected_key}, actual={int(tiling_key)}")
        task_topology = parameters[
            "cann_moe_compute_expert_tokens_mix_aiv_1_0"]
        if task_topology != 1.0:
            raise ValueError(
                "VECTOR MoeComputeExpertTokens MIX_AIV 1:0 source "
                "topology must be exactly one")
    if launch.execution_variant == "elementwise":
        if attributes is None or "operation" not in attributes:
            raise ValueError(
                "VECTOR CANN elementwise tiling requires its source operation")
        operation = attributes["operation"]
        if operation in CANN_COMPARE_CAST_ALGORITHMS:
            source_operation = "add"
        elif operation in ("add", "mul"):
            source_operation = operation
        else:
            raise ValueError(
                "VECTOR CANN elementwise tiling has no source-bound schedule "
                f"for operation {operation!r}")
        physical_shape = shape
        if graph_padding:
            if "model_input_shape" not in attributes:
                raise ValueError(
                    "VECTOR CANN elementwise graph padding requires its "
                    "physical model_input_shape")
            physical_shape = attributes["model_input_shape"]
        elements, = require_shape(physical_shape, ("element_count",))
        # The source tiler is compiled for the 48-AIV Ascend 910B geometry.
        # Reuse the versioned HWSpec instead of treating the physical AIV
        # count as a tuning parameter.
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import configured_static_launch_hardware
        vector_cores = int(configured_static_launch_hardware(
            "ascend_910b").resource_by_role("compute_vector").total_units)
        expected = select_cann_elementwise_tiling(
            elements, source_operation, vector_cores)
        if expected is None:
            raise ValueError(
                "VECTOR CANN elementwise tiling is outside the source "
                "schedule domain")
        expected_parameters = {
            "cann_tiling_key": float(expected["tiling_key"]),
            "elementwise_block_factor": float(expected["block_factor"]),
            "elementwise_ub_factor": float(expected["ub_factor"]),
            "elementwise_input_queue_depth": float(
                expected["input_queue_depth"]),
            "elementwise_input_ping_pong_slots": float(
                expected["input_ping_pong_slots"]),
            "elementwise_output_queue_depth": float(
                expected["output_queue_depth"]),
        }
        for name, expected_value in expected_parameters.items():
            if parameters[name] != expected_value:
                raise ValueError(
                    "VECTOR CANN elementwise tiling disagrees with its "
                    f"source schedule for {name}: expected={expected_value}, "
                    f"actual={parameters[name]}")
        if launch.grid_size != expected["block_dim"]:
            raise ValueError(
                "VECTOR CANN elementwise blockDim disagrees with its source "
                f"schedule: expected={expected['block_dim']}, "
                f"actual={launch.grid_size}")
        # CANN 8.5.1 ``BroadcastSch<201>`` invokes
        # ``GET_TILING_DATA_WITH_STRUCT(BroadcastOneDimTilingData,
        # ...)``. The fixed source layout contains five int32, two
        # aligned int64, and 16 scalar bytes: 56 B in total.
        if parameters["cann_tiling_payload_bytes"] != _CANN_8_5_1_ELEMENTWISE_TILING_PAYLOAD_BYTES:
            raise ValueError(
                "VECTOR CANN elementwise tiling payload disagrees "
                "with its fixed CANN 8.5.1 BroadcastOneDim source "
                "entry: expected=56.0, actual="
                f"{parameters['cann_tiling_payload_bytes']}")
        block_factor = parameters["elementwise_block_factor"]
        ub_factor = parameters["elementwise_ub_factor"]
        input_depth = parameters[
            "elementwise_input_queue_depth"]
        input_ping_pong_slots = parameters[
            "elementwise_input_ping_pong_slots"]
        output_depth = parameters[
            "elementwise_output_queue_depth"]
        for name, value in (
                ("elementwise_block_factor", block_factor),
                ("elementwise_ub_factor", ub_factor),
                ("elementwise_input_queue_depth", input_depth),
                ("elementwise_input_ping_pong_slots",
                 input_ping_pong_slots),
                ("elementwise_output_queue_depth", output_depth)):
            if not value.is_integer() or value <= 0:
                raise ValueError(
                    f"VECTOR {name} must be a positive integer")
        elements = shape["element_count"]
        if int(block_factor) < int(ub_factor):
            raise ValueError(
                "VECTOR elementwise UB factor cannot exceed its "
                "block factor")
        # Under graph padding the launch is selected on the captured
        # model-input extent while ``shape`` carries logical work, so
        # the two element counts legitimately differ; the same
        # relaxation guards every other shape-derived VECTOR
        # cross-check in this function.
        if (not graph_padding
                and launch.grid_size != ceil_div(elements, int(block_factor))):
            raise ValueError(
                "VECTOR elementwise block factor disagrees with its "
                "launch grid")
        expected_depths = {
            210_000_000: (1, 2, 1),
            210_010_000: (2, 2, 1),
            210_020_000: (4, 2, 1),
        }[int(tiling_key)]
        if (int(input_depth), int(input_ping_pong_slots),
                int(output_depth)) != expected_depths:
            raise ValueError(
                "VECTOR elementwise queue/admission depths disagree "
                "with its CANN tiling key")


def select_vector_launch(shape: Mapping[str, int], dtype: Optional[str],
                         variant: Optional[str], attributes: Mapping[str, object],
                            hardware) -> LaunchConfig:
    if variant == "reduce" and "operation" in attributes and attributes["operation"] == "argmax":
        if hardware.resource_by_role("compute_vector").total_units != 48:
            raise ValueError("ArgMaxV2 requires the compiled 48-AIV 910B geometry")
        return cann_argmax_v2_launch(shape, dtype, attributes)
    require_dtype(dtype, ("bf16",))
    execution_variant = require_cann_vector_variant(variant)
    algorithm = f"aclnn_{execution_variant}"
    policy = launch_strategy(attributes)
    vector_cores = int(
        hardware.resource_by_role("compute_vector").total_units)
    parameters = {}
    elementwise_work_items = None
    elementwise_launch_facts = None
    if execution_variant == "elementwise":
        elementwise_work_items, = require_shape(shape, ("element_count",))
        operation = require_non_empty_string(attributes, "operation")
        if CANN_ROTARY_MUL_HEAD_ATTRIBUTE in attributes:
            if operation != "mul" or vector_cores != _CANN_ROTARY_MUL_AIV_COUNT:
                raise ValueError("CANN rotary Mul requires its BF16 operation and compiled 48-AIV hardware")
            rotary_launch = cann_rotary_mul_launch(
                elementwise_work_items, attributes[CANN_ROTARY_MUL_HEAD_ATTRIBUTE])
            if rotary_launch is not None:
                if ("injected_grid_size" in attributes
                        and attributes["injected_grid_size"] != rotary_launch.grid_size):
                    raise ValueError("injected CANN rotary Mul grid differs from the compiled launch")
                return rotary_launch
        if operation not in ("add", "mul", "copy", "fill", "read",
                             "notequal_int32_bool", "cast_bool_bf16"):
            raise ValueError(
                f"unsupported CANN elementwise operation: {operation!r}")
        if operation in ("copy", "fill", "read"):
            algorithm = "unidentified_cann_elementwise"
        if operation in CANN_COMPARE_CAST_ALGORITHMS:
            algorithm = CANN_COMPARE_CAST_ALGORITHMS[operation]
            # aclnnNeScalar_NotEqual and the dynamic Cast program are
            # pure-elementwise TBE graphs whose AutoTiling applies the same
            # 1024-element minimum block, 128-element aligned partition, and
            # 16,777,216-element source ceiling as the common schedule
            # (trace block_dims 1/2/27 reproduce exactly, moe_cast precedent).
            compare_tiling = select_cann_elementwise_tiling(
                elementwise_work_items, "add", vector_cores)
            if compare_tiling is None:
                raise NotImplementedError(
                    "Ascend 910B elementwise compare/cast exceeds the "
                    "source-backed CANN elementwise tiling domain")
            elementwise_launch_facts = compare_tiling
        if operation in ("add", "mul"):
            # CANN 8.5.1 AddWithCastCompute and MulXfp16Op both promote two
            # BF16 inputs to FP32 and round the result back to BF16.  The
            # common predictor already counts the arithmetic node, so publish
            # only those three source-level conversions as additional work.
            parameters["lowered_vector_operations"] = float(
                3 * elementwise_work_items)
        if operation in ("add", "mul"):
            elementwise_launch_facts = select_cann_elementwise_tiling(
                elementwise_work_items, operation, vector_cores)
            if elementwise_launch_facts is not None:
                parameters.update({
                    "cann_tiling_key": float(
                        elementwise_launch_facts["tiling_key"]),
                    "elementwise_block_factor": float(
                        elementwise_launch_facts["block_factor"]),
                    "elementwise_ub_factor": float(
                        elementwise_launch_facts["ub_factor"]),
                    "elementwise_input_queue_depth": float(
                        elementwise_launch_facts["input_queue_depth"]),
                    "elementwise_input_ping_pong_slots": float(
                        elementwise_launch_facts["input_ping_pong_slots"]),
                    "elementwise_output_queue_depth": float(
                        elementwise_launch_facts["output_queue_depth"]),
                    # ``BroadcastSch<201>`` deserializes its exact
                    # ``BroadcastOneDimTilingData`` before creating the
                    # scheduler. Its C++ layout is 56 B after the required
                    # int64 alignment; retain that source entry fact instead
                    # of silently reusing the unrelated 28-B RMSNorm model.
                    "cann_tiling_payload_bytes": float(
                        _CANN_8_5_1_ELEMENTWISE_TILING_PAYLOAD_BYTES),
                    SOURCE_CANN_BF16_ELEMENTWISE_DAG_PARAMETER: 1.0,
                })
    if policy not in ("heuristic", "observed"):
        raise AssertionError(f"unhandled launch policy: {policy!r}")
    exact_cores = None
    source_program = None
    if execution_variant in ("rmsnorm", "add_rmsnorm"):
        rows, hidden = require_shape(shape, ("rows", "hidden"))
        rows_per_core = (rows + vector_cores - 1) // vector_cores
        work_items = (rows + rows_per_core - 1) // rows_per_core
        elements = rows * hidden
        # The fixed CANN 8.5.1 host tiler publishes ``blockFactor`` as the
        # number of contiguous rows assigned to every non-tail AIV.  Retained
        # decoded payloads cover the supported row range and agree with the
        # runtime blockDim selected below.  This is a discrete ownership fact,
        # not a duration-derived scheduling coefficient.
        parameters["norm_block_factor"] = float(rows_per_core)
        # Both entries issue GET_TILING_DATA before dispatch. AddRmsNorm's
        # launch reflection binds its 80-byte payload. The ordinary RMSNorm
        # prologue uses a 28-byte reference access from reshape_and_cache
        # pending a matching declaration and device load sequence.
        parameters["cann_tiling_payload_bytes"] = float(
            _CANN_8_5_1_RMSNORM_TILING_PAYLOAD_BYTES
            if execution_variant == "rmsnorm"
            else _CANN_8_5_1_ADD_RMSNORM_TILING_PAYLOAD_BYTES)
        # CANN 8.5.1 requires one FP32 rstd output per row for every selected
        # RMSNorm/AddRmsNorm key.  The Python caller may discard the returned
        # tensor, but the eager device kernel still writes it.
        parameters["rstd_output_bytes"] = float(rows * 4)
        # Every fixed CANN 8.5.1 RMSNorm/AddRmsNorm implementation adds
        # epsilon once after the row reduction.  Keep this scalar source work
        # explicit, as on the GPU launch packages, rather than hiding it in a
        # full-row lowering pass or in the reciprocal-sqrt service.
        parameters["norm_epsilon_add_flops"] = float(rows)
        # The CANN 8.5.1 host tiler keeps a complete BF16 row in UB through
        # 12,288 elements (RMS key 0; Add-RMS keys 30/33).  Above that
        # source-defined boundary it selects split-D key 1/31.  Those kernels
        # discard the reduction input and issue one second GM CopyIn for the
        # output phase; this is cache-path traffic, not compulsory DRAM work.
        if hidden > CANN_8_5_1_NORM_FULL_ROW_UB_ELEMENTS:
            parameters["input_reread_count"] = 1.0
            # Split-D key 1 fixes row_factor to NUM_PER_REP_FP32=64; key 31
            # receives the same 64-row factor from the CANN 8.5.1 host tiler.
            # Gamma is copied once per row group and column tile, not once per
            # logical row.  Across all column tiles that is one complete gamma
            # vector per row group.
            full_core_groups = (
                (work_items - 1)
                * ceil_div(
                    rows_per_core,
                    _CANN_8_5_1_NORM_SPLIT_D_ROW_FACTOR))
            last_core_rows = rows - (work_items - 1) * rows_per_core
            weight_l2_copies = full_core_groups + ceil_div(
                last_core_rows, _CANN_8_5_1_NORM_SPLIT_D_ROW_FACTOR)
        else:
            # Normal key 0/30 loads gamma once in Process() and reuses it for
            # every row owned by that AIV.  Single-row key 33 naturally has
            # the same one-copy-per-launched-AIV result.
            weight_l2_copies = work_items
        parameters["norm_weight_l2_copies"] = float(weight_l2_copies)
        # CANN 8.5.1 lowers BF16 normalization to additional full-row Vector
        # passes that are absent from the semantic square/reduce/scale/mul
        # count in the common predictor.  Count logical element operations,
        # not profiler time or a fitted efficiency:
        #
        # * RMS key 0 has three extra casts; split-D key 1 has four because
        #   the output phase reloads and casts x from GM.
        # * Add-RMS key 33 (one row per AIV) has ten extra cast/mean/reduction
        #   passes.  Key 30 retains the FP32 sum and uses eight; split-D key
        #   31 restores a ninth pass after its GM reload.
        #
        # The 48-row key-33 boundary follows the fixed host tiler: one row per
        # physical AIV.  The 12,288-element split-D boundary is declared
        # above.  Retained aiv_vec_fops counters validate the resulting source
        # work but are not used to choose any coefficient.
        if execution_variant == "rmsnorm":
            merge_n_row_factor = _cann_rmsnorm_merge_n_row_factor(
                hidden, hardware)
            if merge_n_row_factor is not None:
                # ``rms_norm_tiling.cpp:524-526`` overrides every other mode on
                # this SoC once ``numColAlign <= SMALL_REDUCE_NUM``, and
                # ``:566-568`` publishes the mode itself as the tiling key.
                # ``KernelRmsNormMergeN`` then owns one ``rowFactor`` row group
                # per DataCopy instead of one row, so the rstd DataCopyCustom
                # boundary is the row group, not the whole AIV extent.
                tiling_key = 2
                parameters["cann_rmsnorm_rstd_transfer_bytes"] = float(
                    _cann_rmsnorm_merge_n_rstd_transfer_bytes(
                        rows, rows_per_core, work_items, merge_n_row_factor))
                parameters["norm_merge_n_row_factor"] = float(
                    merge_n_row_factor)
                parameters["norm_merge_n_performance_flag"] = float(
                    _cann_rmsnorm_merge_n_performance_flag(
                        rows, hidden, attributes))
                # ``rms_norm.cpp:34/54-55`` binds key 2 to
                # ``KernelRmsNormMergeN``.  Its row-group DataCopy, batched
                # ``ReduceSumMultiN`` and per-group depth-one queue lifetime
                # differ from every key-0 program, so publish a discrete
                # source identity rather than reusing a row-wise DAG.
                parameters["source_bound_rmsnorm_merge_n_dag"] = 1.0
            else:
                # ``KernelRmsNorm`` emits the rstd DataCopyCustom at one
                # 32-byte minimum transaction per AIV-owned row extent.  Keep
                # this physical DMA payload separate from the public logical
                # tensor.
                parameters["cann_rmsnorm_rstd_transfer_bytes"] = float(
                    _cann_rmsnorm_rstd_transfer_bytes(
                        rows, rows_per_core, work_items))
                tiling_key = (
                    1
                    if hidden > CANN_8_5_1_NORM_FULL_ROW_UB_ELEMENTS
                    else 0)
            if tiling_key == 2:
                pass
            elif (tiling_key == 0 and rows <= vector_cores):
                # The normal RMSNorm source owns one complete row on each
                # launched AIV in this domain.  BUFFER_NUM=1 and the literal
                # Process/SubProcess call order close one gamma-load,
                # x-load, compute, y-store, rstd-store worker DAG.  Publish
                # the identity only for one-row workers; key 0 with more
                # rows per AIV has a different repeated-row lifetime.
                parameters[
                    "source_bound_rmsnorm_single_row_dag"] = 1.0
            elif tiling_key == 0:
                # The same fixed normal source keeps gamma for the lifetime
                # of one AIV and processes its rows in rowFactor=64 groups.
                # This marker is separate from the one-row identity so the
                # predictor must close the repeated queue program rather than
                # silently reusing the narrower DAG.
                parameters[
                    "source_bound_rmsnorm_row_group_dag"] = 1.0
            elif tiling_key == 1:
                # The fixed Split-D source completes each at-most-64-row
                # reduction group before its vector normalization and second
                # GM input/output pass.  Publish this discrete identity so
                # Forward can retain that phase order instead of using an
                # aggregate roofline.
                parameters[
                    "source_bound_rmsnorm_split_d_dag"] = 1.0
            if tiling_key == 2:
                # ``KernelRmsNormMergeN`` owns a different source inventory
                # from the row-wise keys, so publish it literally.
                # ``Process`` casts one gamma vector per AIV (``:135-143``)
                # and, when the host tiler leaves ``is_performance`` at zero,
                # expands it once over the whole ``rowFactor`` tile
                # (``:88-90``, ``:151-157``).  The group reduction then issues
                # ``Muls``/``Adds``/``Sqrt``/``Duplicate``/``Div`` per row
                # (``:254-261``); the semantic square/reduce/scale/mul
                # inventory covers two of those passes, so publish the
                # remainder as lowered reduction work.  The output phase runs
                # two full-length passes (``BroadCast`` then ``Mul``,
                # ``:274-282``) in the general branch and one
                # (``repeatByRow``, ``:269``) in the is_performance branch.
                performance_flag = int(
                    parameters["norm_merge_n_performance_flag"])
                num_col_align = cann_rmsnorm_num_col_align(hidden)
                gamma_operations = work_items * hidden
                if not performance_flag:
                    gamma_operations += (
                        work_items * merge_n_row_factor * num_col_align)
                parameters["lowered_vector_input_operations"] = float(
                    elements + gamma_operations)
                parameters["lowered_vector_reduce_operations"] = float(
                    (1 if not performance_flag else 2) * rows)
                parameters["lowered_vector_output_operations"] = float(
                    (2 if not performance_flag else 1) * elements)
                input_passes = None
                reduce_passes = None
                output_passes = None
            else:
                input_passes = 1
                reduce_passes = 0
                output_passes = (
                    3 if hidden > CANN_8_5_1_NORM_FULL_ROW_UB_ELEMENTS
                    else 2)
        elif execution_variant == "add_rmsnorm":
            # ``KernelAddRmsNormSplitD::SubProcess`` initializes its
            # depth-one rstd output tensor with ``Duplicate(0.0, rowCount)``
            # before issuing the Former loop.  It is one Vector operation per
            # logical row, independent of the 8,192-column tile count.  Keep
            # it in the reduction lowering so the aggregate contract exactly
            # conserves the separately staged accumulator initialization.
            rstd_accumulator_initialization_operations = 0
            if hidden > CANN_8_5_1_NORM_FULL_ROW_UB_ELEMENTS:
                tiling_key = 31
                input_passes = 3
                reduce_passes = 1
                output_passes = 5
                rstd_accumulator_initialization_operations = rows
                # CANN 8.5.1 key 31 binds AddRmsNormSplitD.  Its fixed
                # 8,192-column-tile / at-most-64-row program has a distinct
                # former/reduce/latter queue lifetime from the full-row key
                # 30 implementation, so make the source identity explicit.
                parameters[
                    "source_bound_add_rmsnorm_split_d_dag"] = 1.0
            elif rows <= vector_cores:
                tiling_key = 33
                input_passes = 3
                reduce_passes = 3
                output_passes = 4
                # CANN 8.5.1 dispatch binds key 33 exclusively to
                # KernelAddRmsNormSingleN<bfloat16_t>.  That class fixes one
                # row per AIV and has a source-closed single-TBuf event DAG.
                # Publish a discrete source identity so the predictor cannot
                # borrow that DAG for another key or implementation.
                parameters[
                    "source_bound_add_rmsnorm_single_n_dag"] = 1.0
            else:
                if hidden < _CANN_8_5_1_ADD_RMS_KEY30_MIN_HIDDEN:
                    raise ValueError(
                        "CANN 8.5.1 AddRmsNorm with more than 48 rows and "
                        "hidden below 2001 selects an unsupported MergeN/"
                        "MultiN implementation")
                tiling_key = 30
                input_passes = 3
                reduce_passes = 1
                output_passes = 4
                # Key 30 binds the full-row BF16 KernelAddRmsNorm source.  It
                # reuses one gamma vector per AIV and processes rows in
                # source-defined groups of at most 64 with depth-one output
                # queues.  Publish only this discrete implementation identity;
                # the predictor reconstructs the source program analytically.
                parameters[
                    "source_bound_add_rmsnorm_row_group_dag"] = 1.0
        else:
            raise AssertionError(
                f"unexpected CANN normalization variant: "
                f"{execution_variant!r}")
        if input_passes is not None:
            parameters["lowered_vector_input_operations"] = float(
                input_passes * elements)
            if reduce_passes > 0:
                parameters["lowered_vector_reduce_operations"] = float(
                    reduce_passes * elements
                    + rstd_accumulator_initialization_operations)
            parameters["lowered_vector_output_operations"] = float(
                output_passes * elements)
        parameters["cann_tiling_key"] = float(tiling_key)
    elif execution_variant == "qkv_rmsnorm_rope":
        return split_qkv_rmsnorm_rope_launch(shape, attributes, vector_cores)
    elif execution_variant in ("rope", "rotary"):
        seq_len, num_query_heads, num_kv_heads, head_dim = require_shape(
            shape,
            ("seq_len", "num_query_heads", "num_kv_heads", "head_dim"))
        tokens_per_core = (seq_len + vector_cores - 1) // vector_cores
        work_items = (seq_len + tokens_per_core - 1) // tokens_per_core
        # ATB's public BF16 RoPE source selects key 24 only for the aligned
        # >=64-token program; every other two-dimensional-cache BF16 case uses
        # key 22.  The vLLM caller supplies NeoX full-dimension RoPE through
        # rotaryCoeff=2 and cosFormat=0.  In the aligned domain used by the
        # production cases, key 22 owns 4096-element Q/K slices and key 24
        # halves that capacity to 2048 elements for its two ping-pong buffers.
        # These are static host-tiler/kernel-source facts from
        # ascend-transformer-boost f10dc20391d8af04c3f8024aca0e0dfa94d2a0a5;
        # no workload duration participates in this selection or work count.
        aligned_rotary = (
            head_dim % (_CANN_8_5_1_ROPE_ROTARY_COEFFICIENT * 16) == 0)
        tiling_key = _cann_rope_source_tiling_key(seq_len, head_dim)
        parameters["cann_tiling_key"] = float(tiling_key)
        full_dimension_neox = execution_variant == "rotary"
        if execution_variant == "rope":
            full_dimension_neox = (
                shape["rotary_dim"] == head_dim
                and attributes["is_neox"]
                and attributes["key_present"])
        if aligned_rotary and full_dimension_neox:
            nominal_slice = (
                _CANN_8_5_1_ROPE_BF16_ALIGN_SLICE_ELEMENTS
                if tiling_key == 24
                else _CANN_8_5_1_ROPE_BF16_SLICE_ELEMENTS)
            slice_elements = (nominal_slice // head_dim) * head_dim
            q_elements = num_query_heads * head_dim
            k_elements = num_kv_heads * head_dim
            if (slice_elements > 0
                    and q_elements % _CANN_8_5_1_ROPE_VECTOR_REPEAT_ELEMENTS == 0
                    and k_elements % _CANN_8_5_1_ROPE_VECTOR_REPEAT_ELEMENTS == 0):
                total_elements = seq_len * (q_elements + k_elements)
                cos_sin_cast_elements = (
                    2 * seq_len * min(q_elements, slice_elements))
                base_tokens_per_worker, worker_remainder = divmod(
                    seq_len, work_items)
                second_mask_workers = (
                    work_items
                    if tiling_key == 24 and base_tokens_per_worker > 1
                    else (
                        worker_remainder
                        if tiling_key == 24
                        and base_tokens_per_worker == 1
                        else 0))
                scalar_mask_writes = head_dim * (
                    work_items + second_mask_workers)
                query_heads_per_slice = min(
                    q_elements, slice_elements) // head_dim
                mask_copy_payload_bytes = head_dim * 4
                mask_copy_operations = (
                    (work_items + second_mask_workers)
                    * (query_heads_per_slice - 1)
                    * mask_copy_payload_bytes)
                cos_sin_copy_payload_bytes = head_dim * 2
                cos_sin_copy_operations = (
                    seq_len * 2 * (query_heads_per_slice - 1)
                    * cos_sin_copy_payload_bytes)
                # QkComm/QkCommBF16 issue two UB-to-UB half-rotation
                # DataCopy requests for every Q/K slice.  Across all slices,
                # each request copies one byte per BF16 source element.
                half_rotation_copy_operations = (
                    2 * seq_len * (q_elements + k_elements))
                local_copy_operations = (
                    mask_copy_operations
                    + cos_sin_copy_operations
                    + half_rotation_copy_operations)
                # The common semantic model already carries three arithmetic
                # operations per Q/K element.  ATB's aligned BF16 lowering is
                # 3 BF16->FP32 casts, 3 Mul + 1 Add, and one FP32->BF16 cast
                # per Q/K element, plus two cache-row casts per token.  Each
                # worker also builds one scalar mask, and key 24 builds its
                # second ping-pong mask exactly when that worker owns more
                # than one token.  Publish only source-counted work beyond
                # the three common arithmetic ops.
                parameters["lowered_vector_operations"] = float(
                    5 * total_elements + cos_sin_cast_elements
                    + scalar_mask_writes + local_copy_operations)
                parameters["source_bound_atb_bf16_rope_dag"] = 1.0
                parameters["atb_rope_slice_elements"] = float(
                    slice_elements)
                parameters["atb_rope_rotary_coefficient"] = float(
                    _CANN_8_5_1_ROPE_ROTARY_COEFFICIENT)
                parameters["atb_rope_cos_format"] = float(
                    _CANN_8_5_1_ROPE_COS_FORMAT)
                # torch_npu's public in-place RoPE entry selects the two
                # cache rows before invoking AtbRopeKernel. The two GatherV3
                # launches have identical [T, D] BF16 payloads; this is a
                # source-level call-graph fact, not a duration correction for
                # the ATB kernel.
                parameters[
                    SOURCE_CANN_ROPE_INDEX_SELECT_COUNT_PARAMETER] = 2.0
                gather_tiling = select_cann_public_rope_gather_v3_tiling(
                    seq_len, head_dim, 2, vector_cores)
                parameters.update({
                    SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER: float(
                        gather_tiling["tiling_key"]),
                    "cann_rope_gather_v3_real_core_num": float(
                        gather_tiling["real_core_num"]),
                    "cann_rope_gather_v3_selected_row_bytes": float(
                        gather_tiling["selected_row_bytes"]),
                    "cann_rope_gather_v3_tiling_payload_bytes": float(
                        gather_tiling["tiling_payload_bytes"]),
                })
    elif execution_variant in ("kv_cache", "kvcache"):
        require_paged_kv_cache_contract(attributes)
        seq_len, num_kv_heads, head_dim = require_shape(
            shape, ("seq_len", "num_kv_heads", "head_dim"))
        # CANN 8.5.1 ReshapeAndCache host tiler:
        #
        # * key 200000000 is selected only for <=999 tokens when both the K
        #   and V token extents are 32-byte aligned and have equal head size;
        # * key 201000000 is the unequal-K/V-head-size specialization, which
        #   is unrepresentable by this contract's single ``head_dim``;
        # * every other supported shape selects key 202000000.
        #
        # The production contract is BF16-only here, so one token's K or V
        # payload is exactly num_kv_heads * head_dim * 2 bytes.  These are
        # source-level host-dispatch facts, not duration-derived thresholds.
        tiling_key = _reshape_cache_source_tiling_key(
            seq_len, num_kv_heads, head_dim)
        parameters["cann_tiling_key"] = float(tiling_key)
        work_items = min(seq_len, vector_cores)
    elif execution_variant in ("activation", "silu"):
        rows, columns, work_items = require_shape(
            shape, ("tok", "intermediate", "element_count"))
        if work_items != rows * columns:
            raise ValueError(
                "CANN SwiGLU element_count must equal tok * intermediate")
        # The fixed CANN 8.5.1 BF16 SwiGlu key 27 source executes two
        # BF16->FP32 input casts and one FP32->BF16 output cast in addition to
        # the common mathematical SiLU-and-mul demand.  Muls(-1) is already
        # one of the common predictor's three generic arithmetic operations,
        # so counting it again here would duplicate source work.  Publish
        # only the three source-proven cast passes.
        # The same selected-key chain proves one FP32 Exp and one FP32 Div
        # per element.  The public host tiler defines both the tile count and
        # blockDim, closing the critical-AIV intrinsic count consumed by the
        # typed service contract.  The larger retained aiv_vec_fops total
        # remains validation evidence, not a fitted coefficient for control
        # work.
        launch_fact, source_parameters = _cann_swiglu_source_parameters(
            rows, columns, vector_cores)
        parameters.update(source_parameters)
        total_tiles = launch_fact["total_tiles"]
        exact_cores = launch_fact["block_dim"]
        if ("injected_grid_size" in attributes
                and attributes["injected_grid_size"] != exact_cores):
            raise ValueError(
                "injected Ascend 910B SwiGLU grid size disagrees with "
                "the CANN 8.5.0 source tiler")
        work_items = total_tiles
        if exact_cores > vector_cores:
            raise ValueError(
                "source-derived Ascend 910B SwiGLU block_dim exceeds HWSpec "
                "AIVs")
    elif execution_variant == "gather":
        work_items, = require_shape(shape, ("element_count",))
        selection = _cann_row_materialization(shape, attributes, vector_cores,
            hardware.resource_by_role("ub").size_bytes)
        if selection is not None:
            algorithm, source_program = selection
            exact_cores = sum(count for count, _, _ in source_program.classes)
            if "injected_grid_size" in attributes and attributes["injected_grid_size"] != exact_cores:
                raise ValueError("injected row materialization grid disagrees with its CANN tiler")
    elif execution_variant == "elementwise":
        assert elementwise_work_items is not None
        work_items = elementwise_work_items
        if (operation == "copy" and "source_component" in attributes
                and attributes["source_component"] == "symbolic_ascend_fia_output_copy"):
            algorithm = "cann_dynamic_tensor_move"
            exact_cores, source_program = _tensor_move_program(work_items,
                2, vector_cores, hardware.resource_by_role("ub").size_bytes)
            if "injected_grid_size" in attributes and attributes["injected_grid_size"] != exact_cores:
                raise ValueError("injected FIA TensorMove grid disagrees with its CANN tiler")
        if elementwise_launch_facts is not None:
            exact_cores = elementwise_launch_facts["block_dim"]
            if ("injected_grid_size" in attributes
                    and attributes["injected_grid_size"] != exact_cores):
                raise ValueError(
                    "injected Ascend 910B elementwise grid size disagrees "
                    "with the CANN 8.5.1 TBE tiler")
    elif execution_variant.startswith("moe_"):
        tokens, experts, topk, hidden, intermediate = require_shape(
            shape, ("tokens", "experts", "topk", "hidden", "intermediate"))
        if execution_variant == "moe_swiglu":
                rows = require_positive_integer(attributes, "routed_rows")
                if rows > tokens * topk:
                    raise ValueError(
                        "Ascend 910B MoE SwiGLU routed_rows cannot exceed "
                        "tokens * topk")
                work_items = rows * intermediate
                # FusedMoe dispatches the same SwiGlu_3_high_performance_27 AIV
                # program as the standalone activation.  Its logical leading
                # dimension is the routed-row count rather than the input-token
                # count; the public host tiler otherwise consumes the identical
                # [rows, intermediate] matrix.
                launch_fact, source_parameters = _cann_swiglu_source_parameters(
                    rows, intermediate, vector_cores)
                parameters.update(source_parameters)
                total_tiles = launch_fact["total_tiles"]
                exact_cores = launch_fact["block_dim"]
                if ("injected_grid_size" in attributes
                        and attributes["injected_grid_size"] != exact_cores):
                    raise ValueError(
                        "injected Ascend 910B MoE SwiGLU grid size disagrees "
                        "with the CANN 8.5.0 source tiler")
        elif execution_variant in _CANN_MOE_INIT_ROUTING_VARIANTS:
            # CANN 8.5.1 MoeInitRouting host tiler assigns blockDim to the
            # platform AIV count unconditionally.  Its installed key-zero
            # manifest is a 0 AIC : 1 AIV mixed task, rather than an ordinary
            # AIV-only launch; preserve that source fact for the task-floor
            # contract selected by the predictor.
            work_items = tokens * topk
            exact_cores = vector_cores
            parameters["cann_moe_init_routing_mix_aiv_1_0"] = 1.0
            if execution_variant == "moe_init_routing" and "active_num" in attributes:
                if dtype != "bf16" or type(attributes["active_num"]) is not int or attributes["active_num"] != work_items:
                    raise ValueError("legacy InitRouting requires all BF16 routes and both INT32 metadata inputs")
                counts = attributes["tokens_per_expert"] if "tokens_per_expert" in attributes else None
                if counts is not None and (len(counts) != experts or any(type(n) is not int or n < 0
                        for n in counts) or sum(counts) != work_items):
                    raise ValueError("legacy InitRouting requires a conserving routing histogram")
                key, source_program = _legacy_init_route_program(tokens, topk, hidden, vector_cores,
                    hardware.resource_by_role("ub").size_bytes, counts)
                parameters["cann_tiling_key"] = float(key)
            # An EP rank still carries the global routing histogram for its
            # grouped GEMMs. It does not execute the full-range init program.
            if (execution_variant in ("moe_init_routing_v2", "moe_init_routing_v3")
                    and dtype == "bf16" and "tokens_per_expert" in attributes
                    and ("expert_parallel_size" not in attributes or attributes["expert_parallel_size"] == 1)
                    and ("active_expert_range" not in attributes or tuple(attributes["active_expert_range"]) == (0, experts))
                    and sum(attributes["tokens_per_expert"]) == tokens * topk):
                version = 2 if execution_variant == "moe_init_routing_v2" else 3
                key, source_program = _route_init_worker_program(tokens, topk, hidden, attributes["tokens_per_expert"],
                    vector_cores, hardware.resource_by_role("ub").size_bytes, version)
                parameters["cann_tiling_key"] = float(key)

        elif execution_variant == "moe_finalize_routing":
            # MoeFinalizeRoutingV2 host tiler partitions output rows using
            # normalCoreHandleNum=ceil(tokens/AIVs), then launches only the
            # cores which own at least one row.  FusedMoe's BF16 no-bias
            # entry point selects the installed CANN 8.5.1 key-20036
            # program; expose the program identity so the predictor can
            # validate its source-specific tensor ABI and arithmetic.
            work_items = tokens * topk
            rows_per_core = ceil_div(tokens, vector_cores)
            exact_cores = min(vector_cores, ceil_div(tokens, rows_per_core))
            parameters["cann_tiling_key"] = float(
                _CANN_MOE_FINALIZE_ROUTING_BF16_NO_BIAS_TILING_KEY)
            if dtype == "bf16":
                full, tail = divmod(tokens, rows_per_core)
                source_program = _weighted_routed_rows(topk, hidden,
                    ((full, rows_per_core), (int(bool(tail)), tail)), 2, 12 * hidden + 6 * topk,
                    ("key20036_no_bias_indexed_BF16_row_chain", "cross_row_prefetch_and_scalar_handoffs_unpriced"))
        elif execution_variant == "moe_compute_expert_tokens":
            routed_items = tokens * topk
            tiling_key = select_moe_compute_expert_tokens_tiling_key(
                routed_items, experts)
            parameters["cann_tiling_key"] = float(tiling_key)
            # The installed MoeComputeExpertTokens entry wraps all Int32SS/M/L
            # programs in KERNEL_TYPE_MIX_AIV_1_0.  Preserve this launch fact
            # separately from its full-AIV blockDim so Forward prices the
            # matching complete mixed-task topology.
            parameters["cann_moe_compute_expert_tokens_mix_aiv_1_0"] = 1.0
            # The host tiler launches every physical AIV for all three
            # programs.  Individual phases may use fewer cores internally,
            # but that must not alter the runtime blockDim.
            exact_cores = vector_cores
            work_items = routed_items + experts
        elif execution_variant == "moe_range":
            work_items = tokens * topk
            # The retained dynamic Range program takes running_core_num from
            # its CANN runtime tiling payload; CANN 8.5.1 supplies all AIVs.
            exact_cores = vector_cores
            source_program = _int32_range_program(work_items, vector_cores, hardware.resource_by_role("ub").size_bytes)
        elif execution_variant == "moe_transpose":
            work_items = tokens * topk
            # The retained dynamic Transpose program likewise launches the
            # platform core count and gates tail work inside the kernel.
            exact_cores = vector_cores
            ub_bytes = hardware.resource_by_role("ub").size_bytes
            key = legacy_transpose_key(tokens, topk, vector_cores, ub_bytes)
            if key is not None:
                parameters["cann_tiling_key"] = float(key)
                source_program = legacy_transpose_program(key, tokens, topk, vector_cores, ub_bytes)
        elif execution_variant == "moe_cast":
            cast_role = require_non_empty_string(attributes, "cast_role")
            if cast_role not in _CANN_MOE_CAST_ROLES:
                raise ValueError(
                    "Ascend 910B moe_cast cast_role must be one of "
                    f"{list(_CANN_MOE_CAST_ROLES)}, got {cast_role!r}")
            if cast_role in ("topk_ids", "finalize_weights"):
                work_items = tokens * topk
            elif cast_role == "expert_tokens":
                work_items = experts
            else:
                raise AssertionError(f"unhandled moe_cast role: {cast_role!r}")
            # Dynamic Cast is a pure-elementwise TBE graph.  Its source
            # AutoTiling uses the same 1024-element minimum block and
            # 128-element aligned equal partition as the common elementwise
            # schedule already encoded above.
            cast_tiling = select_cann_elementwise_tiling(
                work_items, "add", vector_cores)
            if cast_tiling is None:
                raise NotImplementedError(
                    "Ascend 910B moe_cast exceeds the source-backed CANN "
                    "elementwise tiling domain")
            exact_cores = cast_tiling["block_dim"]
            if cast_role == "expert_tokens":
                source_program = _contiguous_vector_transform(
                    experts, cast_tiling["block_factor"], 4, 8, "widen")
            elif cast_role == "finalize_weights":
                if dtype != "bf16":
                    raise ValueError("the selected finalizer weight Cast requires a BF16 output")
                # CANN 8.5.1 Cast_9f288b80 (key 210000000) converts ND FP32
                # gate weights to ND BF16 before MoeFinalizeRoutingV2.
                source_program = _contiguous_vector_transform(work_items,
                    cast_tiling["block_factor"], 4, 2, "narrow", "serialized:cast_fp32_to_bf16_serialized")
        elif execution_variant == "moe_gating_topk":
            # MoeGatingTopK's host tiler partitions the T input rows across
            # AIVs: per_core_rows=ceil(T/AIVs), blockDim=ceil(T/rows).
            rows_per_core = ceil_div(tokens, vector_cores)
            work_items = tokens * experts
            exact_cores = ceil_div(tokens, rows_per_core)
            if "emit_router_output" in attributes and attributes["emit_router_output"] is False:
                source_program = _ungrouped_softmax_topk_rows(tokens, experts, topk, rows_per_core)
        elif execution_variant == "moe_abs":
            # CANN 8.5.1 Abs<int32> is an AIV-only ElementwiseSch program.
            # Its public host payload always applies the 1024-item minimum;
            # unlike generic Add it has no <1536 single-worker branch.
            work_items = tokens * topk
            abs_tiling = select_cann_moe_abs_tiling(
                work_items, vector_cores)
            exact_cores = abs_tiling["block_dim"]
            source_program = _contiguous_vector_transform(
                work_items, abs_tiling["block_factor"], 4, 4, "abs")
        elif execution_variant == "moe_token_unpermute":
            # MoeTokenUnpermute host tiler sets usedCoreNum=min(T,AIVs).
            work_items = tokens * topk * hidden
            exact_cores = min(tokens, vector_cores)
            if (dtype == "bf16" and "expert_parallel_size" in attributes
                    and attributes["expert_parallel_size"] == 1):
                source_program = _full_route_unpermute(tokens, topk, hidden, exact_cores,
                    hardware.resource_by_role("ub").size_bytes)
        elif execution_variant in (
                "moe_topk", "moe_softmax", "moe_gating"):
            work_items = tokens * topk
        else:
            raise ValueError(
                f"unhandled CANN MoE auxiliary launch: {execution_variant!r}")
    else:
        work_items, = require_shape(shape, ("element_count",))
    if execution_variant in (
            "rmsnorm", "add_rmsnorm", "rope", "rotary",
            "kv_cache", "kvcache"):
        cores = work_items
    elif execution_variant in (
            "elementwise", "activation", "silu",
            "reduce", "gather", "softmax", "gemm_reduce",
            "gemm_elementwise", "moe_swiglu", *_CANN_MOE_INIT_ROUTING_VARIANTS,
            "moe_finalize_routing", "moe_compute_expert_tokens",
            "moe_transpose", "moe_cast", "moe_range", "moe_topk",
            "moe_softmax", "moe_gating", "moe_gating_topk", "moe_abs",
            "moe_token_unpermute"):
        cores = (
            exact_cores
            if exact_cores is not None
            else min(vector_cores, work_items))
    else:
        raise ValueError(
            f"unhandled CANN Vector core mapping: {execution_variant!r}")
    return LaunchConfig(
        algorithm=algorithm,
        grid=(cores, 1, 1),
        block=(1, 1, 1),
        parameters=parameters,
        execution_variant=execution_variant,
        source_program=source_program,
    )
