"""Huawei 910B grouped-matmul launch selection."""

from typing import Mapping, Optional

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import (
    CANN_GROUPED_MATMUL_BF16_FRAGMENT,
    CANN_GROUPED_MATMUL_K_PROGRAM_PARAMETER_NAMES,
    CANN_GROUPED_MATMUL_ROW_MAJOR_MAX_M_BLOCKS,
    validate_cann_grouped_matmul_k,
    cann_grouped_matmul_k_program,
    expert_compute_block_bounds,
    single_m_block_expert_bounds,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    ceil_div, fused_moe_local_expert_count, launch_strategy, require_dtype, require_positive_integer, require_shape,
    require_variant)
from astermind.engine.compute.uni3sim.src.kernel.launch_config import hardware_skeleton as _skeleton


_FUSED_MOE_EP_EVIDENCE_REFERENCE = (
    "microbench/ascend_910b/references/"
    "fused_moe_ep_vllm_ascend_0_18_0.json")
_FUSED_MOE_EP_EVIDENCE_SHA256 = (
    "e93af6cd9ef2471dc75e936abbd22324def1445f28e08562682e1be5a8dba6ea")

def _rank_local_routed_rows(
        attributes: Mapping[str, object], experts: int,
        global_routed_rows: int) -> int:
    raw_counts = attributes["local_tokens_per_expert"]
    if not isinstance(raw_counts, (list, tuple)):
        raise TypeError("local_tokens_per_expert must be a sequence")
    if len(raw_counts) != experts:
        raise ValueError(
            "local_tokens_per_expert has "
            f"{len(raw_counts)} entries, expected {experts}")
    counts = []
    for value in raw_counts:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                "local_tokens_per_expert values must be integers")
        if value < 0:
            raise ValueError(
                "local_tokens_per_expert values must be non-negative")
        counts.append(value)
    routed_rows = sum(counts)
    if routed_rows <= 0:
        raise NotImplementedError(
            "Ascend 910B upstream invokes GroupedMatmul for a zero-row EP "
            "rank, but its legal base-M is not source-backed")
    if routed_rows > global_routed_rows:
        raise ValueError(
            "local_tokens_per_expert sum cannot exceed tokens * topk")
    return routed_rows


def select_fused_moe_recipe(
        shape: Mapping[str, int], *, hardware, attributes=None) -> tuple[str, ...]:
    _, experts, _, hidden, _ = require_shape(
        shape, ("tokens", "experts", "topk", "hidden", "intermediate"))
    del hardware
    # vLLM-Ascend's unquantized public FusedMoE call dispatches the CANN
    # public chain, not the older standalone helper sequence retained in the
    # historical per-kernel dataset.  MoeInitRoutingV2 is selected by its
    # host CheckV2Case predicate: E=128, H=2048, full active-expert range,
    # int32 expert-token output and no quantization.  The latter three inputs
    # are fixed by this public vLLM entry point; E/H are the shape controls
    # available at this selector boundary.  This is a compiler/source ABI
    # dispatch, never a duration or case-name branch.
    init_variant = (
        "moe_init_routing_v2"
        if experts == 128 and hidden == 2048
        else "moe_init_routing_v3")
    recipe = (
        "moe_gating_topk", init_variant,
    )
    if init_variant == "moe_init_routing_v2":
        recipe += ("moe_cast",)
    return recipe + (
        "w1", "moe_swiglu", "w2", "moe_abs", "moe_token_unpermute",
    )


def select_fused_moe_cast_roles(
        shape: Mapping[str, int], *, hardware, attributes=None) -> tuple[str, ...]:
    """Return the source-ABI Cast role selected by public FusedMoE."""

    recipe = select_fused_moe_recipe(shape, hardware=hardware, attributes=attributes)
    if recipe.count("moe_cast") == 0:
        return ()
    if recipe.count("moe_cast") == 1:
        # V2 produces int32 expert-token metadata while GroupedMatmulV5
        # consumes the int64 form.  Its one public dynamic Cast is therefore
        # the E-element expert-token conversion, not a TOPK-id conversion.
        return ("expert_tokens",)
    raise AssertionError("Ascend public FusedMoE recipe has unexpected casts")


# 910B's retained CANN recipe has no ``moe_reduce`` invocation.
select_fused_moe_reduce_work_fractions = (
    _skeleton.select_no_fused_moe_reduce_work_fractions)


def validate_bf16_expert_weights(local_experts: int, hidden: int, intermediate: int) -> None:
    """W1 contracts the hidden axis and W2 contracts the local intermediate."""
    validate_cann_grouped_matmul_k(hidden)
    validate_cann_grouped_matmul_k(intermediate)


def _standalone_grouped_matmul(tokens, experts, topk, n, k, role, hardware, weight_format):
    """Launch-only reference for CANN's bias-free BF16 split-M program.

    ops-transformer f6c15f3, grouped_matmul_tiling.cpp, CalMMTiling,
    CalcStepKaKb, GMMSetMMTiling and FullLoadK. The physical X extent
    is known before routing counts are read.
    """
    rows = tokens * topk
    fragment = CANN_GROUPED_MATMUL_BF16_FRAGMENT
    if n % fragment or k % fragment:
        raise NotImplementedError("standalone BF16 GMM requires aligned N and K")
    base_n = 256
    # CalMMTiling fits two full BF16 panels per input. This also satisfies
    # Ascend C cc982f3 PreprocessL0DB's one-fragment test on the fixed
    # split, so GetL0Factors retains DB_ON for both inputs. GMMSetMMTiling
    # explicitly selects one FP32 accumulator slot.
    input_slots = 2
    panel_bytes = input_slots * 2  # bytes per BF16 element across slots
    k_limit = hardware.resource_by_role("l0b_buffer").size_bytes // (panel_bytes * base_n)
    base_k = k_limit // fragment * fragment
    if base_k < fragment:
        raise ValueError("L0B cannot double-buffer one BF16 Cube fragment")
    limit = min(hardware.resource_by_role("l0a_buffer").size_bytes // (panel_bytes * base_k),
                hardware.resource_by_role("l0c_buffer").size_bytes // (4 * base_n))
    base_m = min(256, ceil_div(rows, fragment) * fragment, limit // fragment * fragment)
    if base_m < fragment:
        raise ValueError("L0A or L0C cannot hold one BF16 Cube fragment")

    # The host takes its L1 capacity from PlatformAscendC. Assume the
    # same 256-byte RPC reservation documented by ops-nn 9f8a66e,
    # matmul_v3_base_tiling.cpp. Each side has two buffers and the
    # longer K window must contain an integer number of shorter windows.
    l1 = hardware.resource_by_role("l1_cache").size_bytes - 256
    l1_b = 256 * 1024
    l1_a = l1 - l1_b
    step_a = l1_a // (4 * base_m * base_k)
    step_b = l1_b // (4 * base_n * base_k)
    if min(step_a, step_b) <= 0:
        raise ValueError("L1 cannot double-buffer a grouped matmul panel")
    if step_a >= step_b:
        step_a = step_a // step_b * step_b
    else:
        step_b = step_b // step_a * step_a

    # FullLoadK overwrites the regular steps *after* CalcStepKaKb.
    # The pinned host uses the physical M extent and ND weight storage.
    # The wider SetSingleShape spans five base tiles in one iteration.
    single_n = base_n
    if rows >= 256 * experts and rows > 2048 and n == 2560 and 320 <= k <= 384:
        full_a = ceil_div(k, base_k)
        full_b = full_a // 2
        if 4 * base_k * (base_m * full_a + base_n * full_b) <= l1:
            if weight_format is None:
                raise NotImplementedError("FullLoadK requires the physical weight format")
            if weight_format == "ND":
                step_a, step_b, single_n = full_a, full_b, 1280

    # GMMProcess::Process rotates iterations across nonempty experts.
    workers = hardware.num_compute_units
    columns = ceil_div(n, single_n)
    # The group list uses signed offsets. The uint32 loop adds a carry
    # from the previous expert and increments once past the final tile.
    if (max(rows, n, k) >= 2**31
            or ceil_div(tokens, base_m) * columns + 2 * (workers - 1) >= 2**32):
        raise NotImplementedError("standalone GMM exceeds the device index range")
    # UpdateMnConfig accumulates uint32 products into uint64 bases.
    # Even empty experts advance W. An X/Y increment is consumed only
    # if another route remains. MMCompute forms tile offsets separately.
    # SetWOffset multiplies aligned K by the column offset only for NZ.
    # An unspecified layout must be safe for both representations.
    previous_rows = min(tokens, rows - 1)
    last_m = (tokens - 1) // base_m * base_m
    last_n = (columns - 1) * single_n
    if ((experts > 1 and max(k * n, previous_rows * max(k, n)) >= 2**32)
            or (weight_format != "ND" and last_n * k >= 2**32)
            or max(last_m * k, last_m * n + last_n) >= 2**32):
        raise NotImplementedError("standalone GMM may overflow a uint32 operand offset")
    lower, upper = expert_compute_block_bounds(
        tokens, experts, topk, base_m, columns, naive_assignment=False)
    # SetGlobalBufferW disables weight caching for a single M block in
    # non-OOM builds. Count experts, independent of the number of N blocks.
    single_min, single_max = single_m_block_expert_bounds(tokens, experts, topk, base_m)
    # MNBlockIdxCompute uses diagonal order above the row-major limit.
    # Each such expert needs at least limit+1 rows and can absorb at most
    # tokens-limit extra rows beyond the all-row-major capacity.
    row_limit = CANN_GROUPED_MATMUL_ROW_MAJOR_MAX_M_BLOCKS * base_m
    diagonal_min = diagonal_max = 0
    if tokens > row_limit:
        excess = rows - experts * row_limit
        if excess > 0:
            diagonal_min = ceil_div(excess, tokens - row_limit)
        diagonal_max = min(experts, rows // (row_limit + 1))
    tiles_per_iteration = single_n // base_n
    override = {}
    if single_n != base_n:
        override = {"cann_single_n": single_n, "cann_iterate_order": 1,
                    "min_compute_iterations": lower, "max_compute_iterations": upper}
    # MMCompute passes the actual tail to SetSingleShape. Full M tiles
    # are fragment-aligned, so rounding once per expert is equivalent.
    # Both projections have the same rows, regardless of the N tile count.
    min_fragments, max_fragments = expert_compute_block_bounds(
        tokens, experts, topk, fragment, 1, naive_assignment=False)
    return LaunchConfig(
        algorithm="cann_standalone_grouped_matmul", execution_variant=role,
        grid=(workers, 1, 1), block=(1, 1, 1),
        tiling=TilingSpec(tile_shape={"m": base_m, "n": base_n, "k": base_k}),
        parameters={"cann_depth_a1": 2 * step_a, "cann_depth_b1": 2 * step_b,
                    "cann_step_ka": step_a, "cann_step_kb": step_b,
                    "cann_step_m": 1, "cann_step_n": 1,
                    "cann_db_l0a": input_slots, "cann_db_l0b": input_slots, "cann_db_l0c": 1,
                    "min_compute_tiles": lower * tiles_per_iteration,
                    "max_compute_tiles": upper * tiles_per_iteration,
                    "min_single_m_block_experts": single_min, "max_single_m_block_experts": single_max,
                    "min_diagonal_experts": diagonal_min, "max_diagonal_experts": diagonal_max,
                    "min_cube_rows": min_fragments * fragment,
                    "max_cube_rows": max_fragments * fragment,
                    "min_busiest_core_tiles": ceil_div(lower, workers) * tiles_per_iteration,
                    "max_busiest_core_tiles": ceil_div(upper, workers) * tiles_per_iteration,
                    **override})


def select_standalone_expert_graph(shape: Mapping[str, int], hardware, *, weight_format=None):
    """Warm BF16 submissions of the standalone runner's _legacy_forward.

    Top-k IDs and weights are ready before the call. The two casts convert
    cumulative expert counts and finalization weights respectively. This
    launch comparison excludes pricing and the public Serving V2/V3 path.
    Both weights use the same host-visible storage format, no transpose
    and no tuning_config. Require the format where it affects FullLoadK.
    """
    from .vector_launch import (
        legacy_init_route_partition, select_cann_elementwise_tiling,
        select_cann_swiglu_tiling, select_moe_compute_expert_tokens_tiling_key,
    )

    fields = ("tokens", "experts", "topk", "hidden", "intermediate")
    if (hardware.hardware_id != "ascend_910b" or hardware.kernel_dtype != "bf16"
            or set(shape) != set(fields)):
        raise ValueError("standalone 910B BF16 experts require only five logical dimensions")
    tokens, experts, topk, hidden, intermediate = require_shape(shape, fields)
    if topk > experts:
        raise ValueError("topk cannot exceed the expert count")
    if weight_format not in (None, "ND", "FRACTAL_NZ"):
        raise ValueError("standalone GMM weight format must be ND or FRACTAL_NZ")
    rows = tokens * topk
    cores = int(hardware.resource_by_role("compute_vector").total_units)
    ub = hardware.resource_by_role("ub").size_bytes
    count_key = select_moe_compute_expert_tokens_tiling_key(rows, experts)
    init_key, _ = legacy_init_route_partition(tokens, topk, hidden, cores, ub)

    def vector(role, workers, **params):
        return role, LaunchConfig(
            algorithm=f"cann_standalone_{role}", execution_variant=role,
            grid=(workers, 1, 1), block=(1, 1, 1), parameters=params)

    def cast(role, elements):
        # Same TBE equal partition as the source Cast selector.
        partition = select_cann_elementwise_tiling(elements, "add", cores)
        if partition is None:
            raise NotImplementedError("standalone Cast exceeds the TBE tiling domain")
        return vector(role, partition["block_dim"])

    # arange(...).view(topk, tokens).transpose(0, 1).contiguous()
    # skips materialization when either dimension is one.
    calls = [vector("moe_range", cores)]
    if tokens > 1 and topk > 1:
        calls.append(vector("moe_transpose", cores))
    swiglu = select_cann_swiglu_tiling(rows, intermediate, cores)
    calls.extend((
        vector("moe_init_routing", cores, cann_tiling_key=init_key),
        vector("moe_compute_expert_tokens", cores, cann_tiling_key=count_key),
        cast("cast_expert_tokens", experts),
        ("w1", _standalone_grouped_matmul(
            tokens, experts, topk, 2 * intermediate, hidden, "w1", hardware, weight_format)),
        vector("moe_swiglu", swiglu["block_dim"], swiglu_base_row_len=swiglu["base_row_len"],
               swiglu_base_col_len=swiglu["base_col_len"], swiglu_queue_depth=swiglu["queue_depth"]),
        ("w2", _standalone_grouped_matmul(
            tokens, experts, topk, hidden, intermediate, "w2", hardware, weight_format)),
        cast("cast_finalize_weights", rows),
        vector("moe_finalize_routing", ceil_div(tokens, ceil_div(tokens, cores))),
    ))
    return tuple(calls)


def select_fused_moe_launch(shape: Mapping[str, int], dtype: Optional[str],
                            variant: Optional[str], attributes: Mapping[str, object],
                            hardware) -> LaunchConfig:
    tokens, experts, topk, hidden, intermediate = require_shape(
        shape, ("tokens", "experts", "topk", "hidden", "intermediate"))
    require_dtype(dtype, ("bf16",))
    projection = require_variant(variant, ("w1", "w2"), "FUSED_MOE")
    expert_parallel_size = require_positive_integer(
        attributes, "expert_parallel_size")
    # Native 0.18 validates its equal-sized storage in the dispatcher.
    # A projected GMM can also consume an explicit remainder partition.
    # Its grid and base-M depend on physical X rows, not the EP degree.
    if not fused_moe_local_expert_count(experts, attributes):
        raise NotImplementedError("an empty expert rank has a zero contribution and no grouped GEMM launch")
    global_routed_rows = tokens * topk
    if expert_parallel_size > 1:
        _rank_local_routed_rows(
            attributes, experts, global_routed_rows)
    validate_cann_grouped_matmul_k(hidden if projection == "w1" else intermediate)
    launch_strategy(attributes)
    core_count = int(hardware.num_compute_units)
    # CANN 8.5.1 BF16 GroupedMatmul launch payloads select a 16-row aligned
    # base-M capped at 128, with base-N=256 and base-K=64.  These are discrete
    # compiler launch facts; they are not inferred from kernel duration.
    # 0.18 init-routing retains a global T*K-row expanded_x allocation.
    # Native GMM's TCube descriptor follows that physical x extent, not the
    # device group-list sum. Local expert counts still determine math/traffic.
    # See grouped_matmul_ep_input_rows_cann_8_5_1.json's same-x/different-count
    # controls and W1/W2 output-shape observations.
    tile_m = min(128, ((global_routed_rows + 15) // 16) * 16)
    parameters = {
        "group_size_m": 0.0,
        "padded_rows": 0.0,
        # Traffic-derived residency curves have no descriptor/IR mapping
        # and must not be interpolated into production Forward.
        "weight_tile_rows": 0.0,
        # Retained schema field; zero explicitly means unavailable and is
        # not consumed by the aggregate-byte NPU Forward.
        "mte2_tile_bytes": 0.0,
        "operand_replay_a": 1.0,
        "operand_replay_b": 1.0,
    }
    program = cann_grouped_matmul_k_program(tile_m, global_routed_rows)
    if program is not None:
        for name, value in zip(CANN_GROUPED_MATMUL_K_PROGRAM_PARAMETER_NAMES,
                               program):
            parameters[name] = float(value)
    if expert_parallel_size > 1:
        parameters["expert_parallel_size"] = float(expert_parallel_size)
    return LaunchConfig(
        algorithm=f"cann_grouped_matmul_{projection}",
        grid=(core_count, 1, 1),
        block=(1, 1, 1),
        tiling=TilingSpec(tile_shape={"m": tile_m, "n": 256, "k": 64}),
        parameters=parameters,
        execution_variant=projection,
    )
