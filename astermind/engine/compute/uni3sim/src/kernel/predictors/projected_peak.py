"""Experimental fixed-launch costs with static arithmetic and selected memory services.

The two external-traffic scenarios expose reuse uncertainty. Neither assigns
a hit rate or reads the native service model. Price every dependent call.
"""

from math import ceil

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import CUDA129_EXTERNAL_BF16, CUDA129_EXTERNAL_BF16_REDUCER, identify_kernel
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES, KernelType, graph_replayed_launch
from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    CANN_AIV_TILING_MATERIALIZATION_48B_PROLOGUE,
    CANN_AIV_TILING_MATERIALIZATION_192B_PROLOGUE,
    MACA_INDUCTOR_LLAMA_ROTARY,
    SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
    SOURCE_BOUND_WARP_SLOT2_INSTRUCTIONS_PARAMETER,
    SOURCE_METAX_ROPE_VLLM_0_8_5_ABI10_PROGRAM_PARAMETER,
    SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER,
)
from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import add_tiled_l2_bounds, device_peak, peak_prediction


def _grouped(spec, units, cache_bytes, *, counted_ingress):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import (
        _cann_grouped_matmul_work, _cann_peak_worker_operations, _gpu_valid_tile_rows, _projection, _routing,
        _gpu_operand_replay_factors, _gpu_uses_naive_assignment, _source_routed_weight_read_traffic,
        _tile, grouped_dot_operations,
    )

    if (spec.variant not in ("w1", "w2") or spec.dtype != "bf16"
            or spec.attributes["expert_parallel_size"] != 1):
        raise NotImplementedError("projected grouped GEMM requires local BF16 projections")
    _, rows, k, n = _projection(spec)
    counts, local = _routing(spec)
    routed = spec.shape["tokens"] * spec.shape["topk"]
    if counts != local or sum(counts) != routed or any(c < 0 for c in counts):
        raise ValueError("local routing must conserve all tokens * topk")
    bm, bn, bk = _tile(spec)
    launch = spec.launch
    width = DTYPE_BYTES[spec.dtype]
    nt = ceil(n / bn)
    if launch.algorithm == f"triton_grouped_gemm:{spec.variant}":
        mt = len(_gpu_valid_tile_rows(spec, counts))
        blocks = mt * nt
        padded = ceil(launch.parameters["padded_rows"] / bm)
        if blocks > launch.grid_size or padded * nt != launch.grid_size:
            raise ValueError("routed tiles disagree with the physical grid")
        issued = grouped_dot_operations(mt, bm, bn, bk, k, n)
        # The busiest unit must retire at least this many indivisible
        # equal-sized dots, irrespective of the number of resident CTAs.
        per_unit = (issued // blocks) * ceil(blocks / units)
        weight_n = nt * bn  # Triton wraps N on B, masking only the final store.
        router_reads, router_unique = _source_routed_weight_read_traffic(
            spec, routed_rows=routed, n_tiles=nt)
    elif launch.algorithm == f"cann_grouped_matmul_{spec.variant}":
        work = _cann_grouped_matmul_work(spec)
        mt, issued = work.populated_m_tiles, work.tensor_operations
        rows = routed  # CANN packs the input rows before W1.
        weight_n = n
        router_reads = router_unique = 0
        per_unit = max(issued / units, _cann_peak_worker_operations(work, counts, k, n, bm, bn))
    else:
        raise NotImplementedError("unbound grouped matrix program")
    external = (rows * k + sum(c > 0 for c in counts) * k * n + routed * n) * width
    # Operand counters describe ingress requests. They say nothing about
    # off-chip misses, routing metadata or output stores.
    copies_a, copies_b = _gpu_operand_replay_factors(spec) if counted_ingress else (1, 1)
    tiled = (copies_a * routed * k * nt + copies_b * mt * k * weight_n + routed * n) * width
    if cache_bytes is not None:
        from astermind.engine.compute.uni3sim.src.kernel.cache_traffic_sim import simulate_moe_tile_program

        group = launch.parameters["group_size_m"]
        if not group or not float(group).is_integer() or _gpu_uses_naive_assignment(spec):
            raise NotImplementedError("missing sorted group traversal")
        replay = simulate_moe_tile_program(
            m_tiles=padded, n_tiles=nt, group_size_m=int(group), k_extent=k, block_k=bk,
            n_extent=n, block_n=bn, element_bytes=width, c_row_bytes=bn * width,
            block_m=bm, wave_size=min(blocks, units), tokens_per_expert=counts,
            capacity_bytes=cache_bytes)
        # W1 route IDs are unknown. Retain the unique token bound for A.
        activation = rows * k * width if spec.variant == "w1" else replay.a_dram_bytes
        replay_bytes = activation + replay.b_dram_bytes + routed * n * width
        if not external <= replay_bytes <= tiled:
            raise ValueError("grouped cache replay outside compulsory and requested work")
        external = replay_bytes
    return per_unit * units, external + router_unique, tiled + router_reads, routed * n * width


def _uses_cann_persistent_l2_inputs(spec):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import _uses_cann_persistent_program

    program = spec.launch.source_program
    return (spec.dtype == "bf16" and _uses_cann_persistent_program(spec)
            and program.operand_uses_l2("a") and program.operand_uses_l2("b"))


def _cann_dense_operations(spec, units, active):
    """Equivalent device work at the busiest AIC's static Cube bound."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import (
        _cann_single_core_split_k_program, _tile, _uses_cann_region_program,
    )

    rows = spec.shape["b"] * spec.shape["m"]
    n, k = spec.shape["n"], spec.shape["k"]
    aligned_m = ceil(rows / 16) * 16
    aligned_n = ceil(n / 16) * 16
    average = 2 * aligned_m * aligned_n * k * units / active
    launch = spec.launch
    if spec.dtype != "bf16":
        return average

    serial = launch.algorithm == "cann_matmul_v3_single_core_split_k"
    persistent = _uses_cann_persistent_l2_inputs(spec)
    if serial:
        program = _cann_single_core_split_k_program(spec)
        if program is None or program.scheduler_policy != "single_core_split_k":
            raise NotImplementedError("CANN single-core split requires its worker program")
    elif launch.algorithm == "ascend_cann_matmul":
        program = launch.source_program
        if not (persistent or _uses_cann_region_program(spec)):
            return average
    else:
        return average
    bm, bn, bk, _ = _tile(spec)
    if (program.aic_workers != launch.grid_size or program.aic_workers != active
            or launch.tiling.split_k != 1 or (not serial and program.single_core_k != k)
            or (program.base_m, program.base_n, program.base_k) != (bm, bn, bk)):
        raise ValueError("CANN worker grid or tile disagrees with the projected launch")

    if serial:
        # Each output rectangle belongs to one AIC across all K chunks.
        # A short final chunk contributes its actual K extent only.
        wm, wn = program.single_core_m, program.single_core_n
        if ceil(rows / wm) * ceil(n / wn) != active:
            raise ValueError("CANN single-core split requires one output block per AIC")
        if rows % bm or n % bn or k % bk:
            return average
        return 2 * min(rows, wm) * min(n, wn) * k * units

    if persistent:
        # The first rectangle spans both maximal extents. Other workers
        # can shift inward to repeat it, or guard their final N tiles.
        area = min(aligned_m, program.single_core_m) * min(aligned_n, program.single_core_n)
        return 2 * area * program.issued_k_extent * units

    # With whole, equal tiles, each region starts on the next AIC after
    # its predecessor's tail. The longest worker owns one rounded-up share.
    if ((program.single_core_m, program.single_core_n) != (bm, bn)
            or rows % bm or n % bn or k % bk):
        return average
    mt, nt = rows // bm, n // bn
    if (program.m_l2_regions * program.m_l2_block < mt
            or program.n_l2_regions * program.n_l2_block < nt):
        raise ValueError("CANN regions do not cover the projected output")
    return 2 * bm * bn * k * ceil(mt * nt / active) * units


def _resident_cann_gemm_external_bytes(spec, hardware, a, w, out):
    """Sufficient reuse interval for adjacent dense ND launches, at nominal capacity."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.cann_gemm_schedule import _L2_CACHE_LINE_BYTES

    capacity = hardware.projected_l2_capacity_bytes
    if (capacity is None or hardware.projected_memory_rates is None
            or "l2_cache" not in hardware.projected_memory_rates):
        raise ValueError("resident inputs require the NPU hierarchy and nominal L2 capacity")
    if not _uses_cann_persistent_l2_inputs(spec):
        raise NotImplementedError("resident inputs require a persistent BF16 program with both operands in L2")
    context = spec.l2_execution_context
    if (not context.same_program_operand_replays or context.cache_flushed_before_launch
            or spec.anonymous_l2_dirty_bytes):
        raise NotImplementedError("resident inputs require an uninterrupted identical operand replay")
    # CANN guards external ND ranges at the logical boundary. With whole
    # lines, the distinct objects between the previous last use and the
    # current first use are bounded by both inputs and two disjoint outputs.
    if any(size % _L2_CACHE_LINE_BYTES for size in (a, w, out)):
        raise NotImplementedError("resident inputs require whole cache-line allocations")
    if a + w + 2 * out > capacity:
        raise NotImplementedError("adjacent GEMM replay footprint exceeds nominal L2 capacity")
    return out


def _dense_bytes(spec):
    rows = spec.shape["b"] * spec.shape["m"]
    n, k = spec.shape["n"], spec.shape["k"]
    width = DTYPE_BYTES[spec.dtype]
    return rows * k * width, k * n * width, rows * n * width


def _finite_gemm_read_time(spec, hardware):
    """Conditional cold A/B completion, excluding output and split publications."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import (
        _finite_dram_read_capacity, _logical_execution_geometry, _operand_cta_count,
        _tma_quiescent_read_capacity,
    )

    launch = spec.launch
    profile = hardware.projected_gemm_read_ramp
    if spec.l2_execution_context.same_program_operand_replays:
        raise NotImplementedError("finite cold reads exclude known operand replay")
    a, w, _ = _dense_bytes(spec)
    _, _, active = _logical_execution_geometry(spec, hardware)
    if profile["model"] == "dram_finite_read_stream_ramp_v3_tma_quiescent":
        if "operand_transport_tma" not in launch.parameters or graph_replayed_launch(spec):
            raise NotImplementedError("quiescent TMA requires an isolated TMA launch")
        rate = _tma_quiescent_read_capacity(spec, profile, active, a + w)
        if rate is None:
            raise NotImplementedError("finite TMA outside measured packet, grid or length domain")
        return (a + w) / rate, "quiescent_tma_cold_inputs_one_aggregate_producer_per_active_unit"
    if profile["model"] not in ("dram_finite_read_stream_ramp_v1", "dram_finite_read_stream_ramp_v2_threaded"):
        raise ValueError("unrecognized finite read transport")
    if "operand_transport_tma" in launch.parameters:
        raise NotImplementedError("finite global loads do not cover TMA transport")
    grid = _operand_cta_count(spec)
    if active != min(grid, hardware.num_compute_units):
        raise NotImplementedError("finite read grid disagrees with active compute units")
    rate = _finite_dram_read_capacity(profile, launch.block_size, grid, a + w)
    if rate is None:
        raise NotImplementedError("finite read outside measured thread, grid or length domain")
    return (a + w) / rate, "cold_operands_at_finite_global_load_capacity_with_average_bytes_per_reading_block"


def _external_bf16_work(spec, hardware):
    """One validated CUDA 12.9 stage with configured FP32 partials."""
    # KernelSpec already checked both the exact published launch and its
    # parent shape. Keep the same 132-SM source scope without a new lookup.
    if not hardware.supports_source_contract("cu129_sm90_bf16_projected_gemm") or hardware.num_compute_units != 132:
        raise ValueError("external BF16 aggregate requires the 132-SM H200 profile")
    main = spec.kind == KernelType.GEMM
    shape = spec.shape if main else spec.attributes["source_gemm_shape"]
    m, n, k = (shape[key] for key in ("m", "n", "k"))
    splits = spec.launch.parameters["modeled_split_k"]
    partials = splits * m * n * spec.launch.parameters["modeled_partial_bytes_per_element"]
    if main:
        a, w, _ = _dense_bytes(spec)
        return hardware.dense_tensor_role_for_dtype(spec.dtype), 2 * m * n * k, a + w + partials, partials
    out = m * n * DTYPE_BYTES[spec.dtype]
    return "compute_fma", (splits - 1) * m * n, partials + out, out


def _dense(spec, hardware, *, resident_inputs=False):
    """Return operations, external bytes, tiled bytes and the tiled write subset."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import (
        BF16_NVJET_SMALL_M_SPLIT_K_SOURCES, _cann_deterministic_split_k_traffic,
        _cann_single_core_split_k_traffic, _cluster_operand_read_bytes,
        _logical_execution_geometry, _operand_cta_count, _tile,
        _uniform_split_k_padding, _uses_exact_gemv_launch,
    )

    if (spec.variant not in ("gemm", "gemv") or spec.dtype not in ("fp16", "bf16")
            or spec.attributes["beta"] != 0 or spec.attributes["output_dtype"] not in (None, spec.dtype)
            or ("has_bias" in spec.attributes and spec.attributes["has_bias"])):
        raise NotImplementedError("projected GEMM requires a homogeneous unbiased product")
    b, m, n, k = (spec.shape[key] for key in ("b", "m", "n", "k"))
    rows = b * m
    width = DTYPE_BYTES[spec.dtype]
    a, w, out = _dense_bytes(spec)
    launch = spec.launch
    units = hardware.num_compute_units
    active = min(units, _operand_cta_count(spec))
    if spec.variant == "gemv" and launch.algorithm == "ascend_cann_matmul":
        # A single ND row can still dispatch a persistent Cube program.
        # Its A1 zero padding is internal. The common CANN path below counts
        # issued Cube rectangles and clips external descriptors separately.
        program = launch.source_program
        if (rows != 1 or not _uses_cann_persistent_l2_inputs(spec)
                or launch.tiling is None or launch.tiling.split_k != 1
                or launch.block != (1, 1, 1) or launch.grid != (program.aic_workers, 1, 1)
                or program.worker_grid_m != 1 or program.single_core_k != k
                or launch.parameters["aiv_mixed"] != 0
                or launch.parameters["split_k_partial_bytes_per_element"] != 0
                or launch.parameters["split_k_partial_dram_bytes_per_element"] != 0):
            raise NotImplementedError("CANN GEMV requires a single-row persistent AIC program with both inputs in L2")
    elif spec.variant == "gemv":
        if launch.algorithm not in ("nvidia_cublas_gemv", "metax_mcblas_gemv"):
            raise NotImplementedError("unbound GEMV program")
        copies = 1
        if launch.algorithm == "metax_mcblas_gemv":
            if (rows != 1 or launch.grid_size > n
                    or not _uses_exact_gemv_launch(spec, hardware)):
                raise NotImplementedError("mcBLAS GEMV requires disjoint output blocks")
            # With vector L1 bypassed, each output block requests the same
            # input vector from L2. Its off-chip footprint is still one row.
            if not hardware.l1_cache_enabled:
                copies = launch.grid_size
        return 2 * rows * n * k * units / active, a + w + out, copies * a + w + out, out
    if launch.tiling is None:
        # A grid-only GEMM can publish partial buffers without identifying
        # the issued M/N/K fragments. Keep its mathematical control separate.
        raise NotImplementedError("fixed GEMM grid does not identify a matrix tile")
    bm, bn, bk, _ = _tile(spec)
    mt, nt = ceil(rows / bm), ceil(n / bn)
    split = launch.tiling.split_k
    if launch.algorithm in ("ascend_cann_matmul", "cann_matmul_v3_deterministic_split_k",
                            "cann_matmul_v3_single_core_split_k"):
        ops = _cann_dense_operations(spec, units, active)
        if launch.algorithm == "ascend_cann_matmul":
            external = (_resident_cann_gemm_external_bytes(spec, hardware, a, w, out)
                        if resident_inputs else a + w + out)
            if _uses_cann_persistent_l2_inputs(spec):
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.cann_gemm_schedule import cann_gemm_persistent_operand_bytes

                read_a, read_b = cann_gemm_persistent_operand_bytes(
                    launch.source_program, rows, n, k, width)
                return ops, external, read_a + read_b + out, out
            return ops, external, nt * a + mt * w + out, out
        work = (_cann_deterministic_split_k_traffic(spec)
                if launch.algorithm == "cann_matmul_v3_deterministic_split_k"
                else _cann_single_core_split_k_traffic(spec, l2_replacement_capacity_bytes=None))
        if work is None:
            raise NotImplementedError("CANN split requires the workspace program")
        # GM workspace is internal to this mixed task. Count one write
        # and one read per distinct partial, excluding atomic rewrites.
        scratch = 2 * work.workspace_l2_read_bytes
        writes = work.workspace_l2_write_bytes + work.output_l2_write_bytes
        return ops, a + w + out + scratch, work.l2_bytes, writes
    observed_tiles = launch.algorithm == "h200_cublaslt129_injected_gemm"
    if observed_tiles:
        # The selector records the block and its tile, but does not bind
        # an NVJet binary, operand transport or cluster sharing policy.
        if (not HWSpec.source_contract_supported("cu129_sm90_bf16_projected_gemm", spec.hardware_id) or spec.dtype != "bf16" or b != 1
                or split != 1 or launch.tiling.pipeline_depth is None
                or launch.parameters["split_k_partial_bytes_per_element"] != 0
                or launch.parameters["split_k_partial_dram_bytes_per_element"] != 0
                or launch.cluster is not None or launch.source_program is not None
                or "operand_transport_tma" in launch.parameters):
            raise NotImplementedError("observed H200 tiles require one ordinary unsplit BF16 product")
    elif launch.algorithm not in ("nvidia_cublaslt_gemm", "metax_mcblas_gemm"):
        raise NotImplementedError("unbound GEMM program")
    if k % bk or not split:
        raise NotImplementedError("unbound K tail or partition count")
    _, rounded_k = _uniform_split_k_padding(spec)
    issued_k = rounded_k * bk if rounded_k else k
    ops = 2 * mt * bm * nt * bn * issued_k
    blocks = mt * nt * split
    # An unsplit output tile still runs on a single SM when the grid is
    # persistent or padded. Counting whole tiles requires no job ordering.
    unsplit_cluster = (
        HWSpec.source_contract_supported("cu129_sm90_bf16_projected_gemm", spec.hardware_id) and launch.algorithm == "nvidia_cublaslt_gemm"
        and split == 1 and bk == 64 and launch.block == (384, 1, 1)
        and "cluster_output_m_tiles" in launch.parameters)
    if (observed_tiles or unsplit_cluster or "bf16_cooperative_tma_output" in launch.parameters
            or not BF16_NVJET_SMALL_M_SPLIT_K_SOURCES.isdisjoint(launch.parameters)):
        # Only bound NVJet programs can add ranks for a shared split
        # guard or the 192x192 output check after HGMMA.
        tasks, _, _ = _logical_execution_geometry(spec, hardware)
        per_task = 2 * bm * bn * (issued_k // split)
        ops = per_task * ceil(tasks / active) * units
    elif _operand_cta_count(spec) == blocks and issued_k % (bk * split) == 0:
        ops = (ops // blocks) * ceil(blocks / units) * units
    else:
        ops *= units / active
    shared = _cluster_operand_read_bytes(spec, (b, m, n, k, width, width, width))
    tiled = shared[1] if shared is not None else nt * a + mt * w
    partial = launch.parameters["split_k_partial_bytes_per_element"]
    if partial:
        # The independent reducer reads this scratch and writes C.
        publication = split * rows * n * partial
        return ops, a + w + publication, tiled + publication, publication
    # In-place split accumulation initializes once, then reads and updates C.
    return ops, a + w + out, tiled + (2 * split - 1) * out, split * out


def _sustained_gemm_rate(spec, hardware, peak):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import (
        _gemm_bf16_mma_occupancy, _gemm_tensor_activity_service, _logical_execution_geometry,
    )

    tasks, _, active = _logical_execution_geometry(spec, hardware)
    model = hardware.projected_gemm_tensor_service
    if "flops_per_ap_cycle_by_occupancy" in model:
        if spec.dtype != model["dtype"] or spec.launch.algorithm != "metax_mcblas_gemm":
            raise NotImplementedError("no sustained GEMM service: requires BF16 mcBLAS")
        key = _gemm_bf16_mma_occupancy(
            spec, hardware, model, grid_size=tasks, active_units=active,
            tensor_units=hardware._projected_tensor_units)
        rates = model["flops_per_ap_cycle_by_occupancy"]
        if key not in rates:
            raise NotImplementedError(f"no sustained GEMM service: unmeasured waves and chains {key}")
        rate = peak * (rates[key] / model["architecture_peak_flops_per_ap_cycle"])
        return rate, "register_only_bf16_mma_at_static_residency_and_nominal_clock"
    service, limits = _gemm_tensor_activity_service(spec, active, model)
    if service is None:
        reason = limits[0] if limits else "requires TMA transport and two-byte matrix operands"
        raise NotImplementedError(f"no sustained GEMM service: {reason}")
    _, per_sm = service
    if per_sm is None or not 0 < per_sm * hardware.num_compute_units <= peak:
        raise ValueError("sustained GEMM service must be within the configured Tensor peak")
    # _dense already scales work to the busiest SM. Applying the active
    # fraction to this full-device rate would count limited parallelism twice.
    return (per_sm * hardware.num_compute_units,
            "shared_operand_fp16_wgmma_sustained_service_applied_to_fp16_and_bf16")


def _normalization(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import _public_normalization_prediction_work

    work = _public_normalization_prediction_work(spec, hardware)
    writes = work["output_bytes"] + work["residual_write_bytes"] + work["rstd_bytes"]
    base = work["initial_read_bytes"] + writes
    params = spec.launch.parameters
    gamma = (work["weight_bytes"] * params["norm_weight_l2_copies"]
             if "norm_weight_l2_copies" in params else work["logical_weight_read_bytes"])
    return base + work["weight_bytes"], base + gamma + work["reread_bytes"], writes


def _memory_times(hardware, traffic, unique, tiled):
    """Hold port requests fixed while varying only off-chip reloads."""
    if not 0 < unique <= tiled:
        raise ValueError("projected calls require positive, ordered byte counts")
    volume = tiled if traffic in ("uncached", "grouped_ingress_uncached") else unique
    rates = hardware.projected_memory_rates
    if rates is None:
        return {"dram": volume / hardware.roofline_dram_peak_bytes_per_s}
    times = {"dram": volume / rates["dram"]}
    if "l2_cache" in rates:
        times["l2_cache"] = tiled / rates["l2_cache"]
    return times


def _cann_rotary(spec, hardware, traffic):
    """Two identical GatherV3 stages followed by the in-place ATB kernel."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_cann_rotary import cann_rotary_stage_traffic
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _has_graph_padding

    cores = hardware.projected_vector_units
    if (cores is None or "source_bound_atb_bf16_rope_dag" not in spec.launch.parameters
            or graph_replayed_launch(spec) or _has_graph_padding(spec)):
        raise NotImplementedError("CANN rotary requires an unpadded standalone ATB program and vector cores")
    gather, main = cann_rotary_stage_traffic(spec, cores)
    scope = ["projected_external_traffic_" + traffic,
             "two_serial_gatherv3_before_atb_with_cold_global_operands_per_stage",
             "one_descriptor_per_stage_reloaded_by_each_worker",
             "atb_three_multiplies_and_one_add_without_cast_mask_copy_or_gather_index_latency"]
    if hardware.projected_launch_domain is None:
        scope.append("no_launch_floor")
    elif not hardware.has_task_duration_floor_for_task("aiv"):
        raise NotImplementedError("projected launch requires task kind: aiv")

    # Equal-width token rows stay on one AIV. The launch's aggregate
    # lowered_vector_operations mixes local bytes and casts with arithmetic.
    rows = spec.shape["seq_len"]
    per_row = spec.shape["element_count"] // rows
    busiest = ceil(rows / main[0]) * per_row
    vector_s = 4 * busiest * cores / device_peak(hardware, "compute_vector")

    def stage(work, contract, compute_s=None):
        workers, payload, descriptor = work
        # The complete entry measurement includes descriptor transfer.
        # Keep that traffic only when pricing the stage from bytes alone.
        if hardware.projected_rotary_tiling:
            descriptor = 0
        times = _memory_times(hardware, traffic, payload + descriptor, payload + workers * descriptor)
        if compute_s is not None:
            times["compute_vector"] = compute_s
        body = max(times.values())
        shell = 0.0
        if hardware.projected_launch_domain is not None:
            shell = hardware.task_duration_floor_for_task("aiv", workers, 1) * 1e-9
            times["task_floor"] = shell
        if not hardware.projected_rotary_tiling:
            return times, max(body, shell)
        times["tiling"] = hardware.task_prologue_duration_ns(contract, workers) * 1e-9
        return times, shell + times["tiling"] + body

    if hardware.projected_rotary_tiling:
        scope.append("serial_empty_task_if_selected_then_one_typed_entry_and_body_without_worker_overlap")
    prefix, gather_s = stage(gather, CANN_AIV_TILING_MATERIALIZATION_192B_PROLOGUE)
    times, main_s = stage(main, CANN_AIV_TILING_MATERIALIZATION_48B_PROLOGUE, vector_s)
    times.update({"gather_" + name: value for name, value in prefix.items()})
    times["public_rope_sequence"] = 2 * gather_s + main_s
    return peak_prediction(times, limitations=tuple(scope))


def _fused_qkv(spec, hardware, times, scope):
    """Price the selected split-QKV program without native instruction times."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _has_graph_padding, fused_qkv_issued_work

    arithmetic, reads, writes = fused_qkv_issued_work(spec)
    launch = spec.launch
    program = launch.source_program
    if hardware.projected_vector_units is None or hardware.projected_ub_bytes is None:
        raise NotImplementedError("fused QKV requires vector-core count and local buffer capacity")
    if launch.grid_size != hardware.projected_vector_units or program.live_buffer_bytes > hardware.projected_ub_bytes:
        raise NotImplementedError("fused QKV requires all vector cores and a fitting local tile")
    if hardware.projected_launch_domain is not None and graph_replayed_launch(spec):
        raise NotImplementedError("fused QKV has no independent graph replay task floor")

    # KernelSpec checks the complete program against the physical extent.
    # Even cores without live rows execute the full Q/K arithmetic loop.
    # Only QKV, positions and output stores mask out invalid rows.
    shape = spec.attributes["model_input_shape"] if _has_graph_padding(spec) else spec.shape
    rows = shape["seq_len"]
    width = DTYPE_BYTES[spec.dtype]
    weights = 2 * width * shape["head_dim"] * (1 + int(spec.attributes["bias"]))
    unique = 2 * writes + weights + rows * (DTYPE_BYTES["int64"] + width * shape["rotary_dim"])
    tiled = reads + writes
    times["compute_vector"] = arithmetic / device_peak(hardware, "compute_vector")
    scope.extend(("fused_qkv_one_position_and_coefficient_row_per_physical_token_with_shared_weights",
                  "full_qk_tiles_at_generic_vector_peak_without_cast_latency_ub_fill_or_reduction_dependencies"))
    return unique, tiled, writes


def _gpu_rotary(spec, hardware, times, scope):
    from astermind.engine.compute.uni3sim.src.kernel.memory_rotary import standalone_gpu_rotary_work
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _has_graph_padding

    launch = spec.launch
    shape = spec.shape
    if spec.dtype != "bf16" or launch.algorithm == MACA_INDUCTOR_LLAMA_ROTARY or _has_graph_padding(spec):
        raise NotImplementedError("GPU rotary requires the unpadded BF16 Q/K loop")
    rows = shape["seq_len"]
    width = shape["head_dim"] if spec.variant == "rotary" else shape["rotary_dim"]
    threads = min(shape["num_query_heads"] * (width // 2), 512)
    if launch.grid != (rows, 1, 1) or launch.block != (threads, 1, 1):
        raise NotImplementedError("GPU rotary requires the BF16 Q/K loop with one block per token")
    # The fixed-call view has no native memory timing model. Use only the
    # logical pair/head program and its actual active tensor extents.
    work = standalone_gpu_rotary_work(spec)
    writes = work["tensor_write_bytes"]
    base = work["tensor_read_bytes"] + writes + work["per_token_position_bytes"]
    unique = base + work["per_token_cache_row_bytes"]
    tiled = base + work["logical_cache_requests_bytes"]
    scope.extend(("one_position_and_one_selected_coefficient_row_per_token_with_per_head_reloads",
                  "full_in_place_qk_stores_without_dirty_residency_or_conversion_latency"))

    # Each token has identical independent Q and K loops. Even with ideal
    # scheduling some unit receives ceil(rows / units) indivisible blocks.
    units = hardware.num_compute_units
    scale = ceil(rows / units) * units / rows
    times["compute_fma"] = 3 * work["active_elements"] * scale / device_peak(hardware, "compute_fma")
    params = launch.parameters
    if SOURCE_METAX_ROPE_VLLM_0_8_5_ABI10_PROGRAM_PARAMETER in params:
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _maca_abi10_rotary_slot2_instructions

        if (not hardware.supports_source_contract("maca_wave64_vector_issue") or hardware.parallel_width != 64
                or spec.variant != "rope" or not spec.attributes["is_neox"] or not spec.attributes["key_present"]):
            raise NotImplementedError("MACA ABI10 rotary issue requires the wave64 NeoX Q/K program")
        # Q and K start independent thread-strided loops, including a
        # possibly partial last wave in each. Slot 2 is shared by all
        # blocks on one AP and is one of five issue slots per cycle.
        q, k = (work[name] * (width // 2) for name in ("query_heads", "key_heads"))
        waves = sum(ceil(min(threads, pairs - start) / hardware.parallel_width)
                    for pairs in (q, k) for start in range(0, pairs, threads))
        issued = _maca_abi10_rotary_slot2_instructions(threads, hardware.parallel_width, k, waves)
        rate = hardware.roofline_sm_resource_peak_per_s("warp_issue", 1) / 5
        times["warp_issue"] = ceil(rows / units) * issued / rate
        scope.append("maca_abi10_rotary_slot2_issue_without_scoreboard_stalls")
    elif "rotary_integer_lane_operations" in params:
        times["compute_alu"] = params["rotary_integer_lane_operations"] * scale / device_peak(hardware, "compute_alu")
        times["warp_issue"] = params["warp_instructions_lower_bound"] * scale / device_peak(hardware, "warp_issue")
        scope.append("compiled_rotary_integer_lane_and_warp_issue_lower_bounds")
    return unique, tiled, writes


def _paged_kv_traffic(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import require_paged_kv_cache_contract
    from astermind.engine.compute.uni3sim.src.kernel.memory_cache_update import slot_read_passes
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _has_graph_padding

    attrs = spec.attributes
    require_paged_kv_cache_contract(attrs)
    rows = spec.shape["seq_len"]
    columns = spec.shape["num_kv_heads"] * spec.shape["head_dim"]
    launch = spec.launch
    if (spec.dtype != "bf16" or attrs["cache_head_layout"] != "nhd" or _has_graph_padding(spec)
            or "distinct_cache_slots" in attrs and attrs["distinct_cache_slots"] != rows):
        raise NotImplementedError("paged KV projection requires full BF16 NHD rows without slot conflicts")
    if hardware.projection_source_memory_model == "gpu_mshr":
        if (launch.grid != (rows, 1, 1) or launch.block != (min(columns, 512), 1, 1)
                or "cann_tiling_key" in launch.parameters):
            raise NotImplementedError("paged GPU KV projection requires one copy block per token")
        slots = rows * DTYPE_BYTES["int64"]
    elif hardware.projection_source_memory_model == "npu_tile":
        if ("cann_tiling_key" not in launch.parameters or launch.block != (1, 1, 1)
                or launch.grid[1:] != (1, 1) or launch.grid_size > rows):
            raise NotImplementedError("paged CANN KV projection requires a fixed ReshapeAndCache program")
        slots = rows * DTYPE_BYTES["int32"]
    else:
        raise NotImplementedError("unbound paged KV slot ABI")
    # The matching-storage path reads and publishes K and V once. The
    # unequal CANN queues each look up the same slot in their own pass.
    writes = 2 * spec.shape["element_count"] * spec.shape["dtype_bytes"]
    return 2 * writes + slots, 2 * writes + slots * slot_read_passes(spec), writes


def _vector_traffic(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import (
        has_scalar_analytical_work, scalar_prediction_work,
    )
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (
        _flash_mla_metadata_bytes, _logical_moe_traffic, fa3_prepare_traffic,
    )

    if spec.variant == "flash_mla_metadata":
        return _flash_mla_metadata_bytes(spec)
    if spec.variant == "fa3_prepare_varlen":
        read, write, _ = fa3_prepare_traffic(spec)
        return read, write

    if has_scalar_analytical_work(spec):
        work = scalar_prediction_work(spec, hardware)
        return work["read_bytes"], work["write_bytes"]
    if spec.variant == "moe_abs":
        # INT32 routing metadata is read and rewritten in place.
        volume = 4 * spec.shape["tokens"] * spec.shape["topk"]
        return volume, volume
    if spec.variant in ("moe_gating_topk", "moe_init_routing_v2", "moe_init_routing_v3",
                        "moe_cast", "moe_token_unpermute", "moe_fill", "moe_mul",
                        "moe_silu", "moe_sum", "moe_reduce", "moe_count_and_sort",
                        "moe_align", "moe_align_small_batch"):
        return _logical_moe_traffic(spec, hardware)
    raise NotImplementedError(f"unbound vector traffic: {spec.variant}")


def _packed_silu_times(spec, hardware, volume):
    """Price the verified cu129 common path without a pipeline or latency service."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (
        _has_graph_padding, _packed_silu_rows, cu129_packed_silu_program,
    )

    if spec.dtype != "bf16" or _has_graph_padding(spec):
        raise NotImplementedError("compiled SiLU projection requires unpadded BF16 rows")
    rows = _packed_silu_rows(spec.variant, spec.shape)
    program, _ = cu129_packed_silu_program(spec.launch, rows, spec.shape["intermediate"])
    if spec.launch.source_program != program or volume != program.logical_bytes:
        raise ValueError("compiled SiLU projection disagrees with the bound row program")
    (_, stages), = program.classes
    # Equal-work rows are indivisible. Every warp instruction uses the
    # shared issue slots, including arithmetic, loads and stores. The
    # corresponding pipe demands compete by max, never by addition.
    units = hardware.num_compute_units
    equivalents = ceil(rows / units) * units
    return {role: sum(work for _, resource, work in stages if resource == role)
            * equivalents / device_peak(hardware, role)
            for role in ("compute_fma", "compute_sfu", "warp_issue")}


def _metax_silu_issue_s(spec, hardware):
    """Bound the MACA 3.7.2 BF16 vec8 program on a single busiest AP."""
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import silu_block_issue_counts

    if spec.attributes["swiglu_limit"] is not None:
        raise NotImplementedError("MetaX SiLU slot counts cover only the unclamped BF16 program")
    rows, width = spec.shape["tok"], spec.shape["intermediate"]
    launch = spec.launch
    params = launch.parameters
    blocks, tail, issue_counts, slot2_counts = silu_block_issue_counts(spec, hardware)
    if (hardware.parallel_width != 64
            or launch.block != (512, 1, 1) or not blocks or width % 8
            or launch.grid != (blocks + bool(tail), rows, 1)
            or params[SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER] != 8):
        raise ValueError("MetaX SiLU issue requires the bound 512-thread BF16 vec8 program")
    units = hardware.num_compute_units

    def busiest(parameter, counts):
        full, last = counts
        total = rows * (blocks * full + (last if tail else 0))
        if total != params[parameter]:
            raise ValueError("MetaX SiLU issue count disagrees with the compiled wave paths")
        # The AP with the most full blocks need not have the most blocks
        # overall. Inactive waves in a tail still issue the return path.
        return max(total / units, ceil(rows * blocks / units) * full,
                   ceil(launch.grid_size / units) * last)

    all_slots = hardware.roofline_sm_resource_peak_per_s("warp_issue", 1)
    total = busiest("warp_instructions_lower_bound", issue_counts)
    slot2 = busiest(SOURCE_BOUND_WARP_SLOT2_INSTRUCTIONS_PARAMETER, slot2_counts)
    # Only one of the five issue slots accepts Vector ALU instructions.
    return max(total, 5 * slot2) / all_slots


def _row_issue_bound(spec):
    """Warp instructions per indivisible, equal-work BF16 row when the program is known."""
    launch = spec.launch
    if spec.variant == "silu" and SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER in launch.parameters:
        rows = spec.shape["tok"]
        per_row = launch.parameters["warp_instructions_lower_bound"] / rows
        source = "source_bound_scalar_silu_warp_issue_lower_bound"
    elif launch.algorithm == "observed_sm90_vllm_bf16_vec8_add_rmsnorm":
        # KernelSpec checks the compiled loop and CUB count against this shape.
        rows = spec.shape["rows"]
        per_row = launch.parameters["warp_instructions_lower_bound"] / rows
        source = "sm90_fused_add_rmsnorm_warp_issue_lower_bound"
    elif (launch.algorithm == "observed_sm90_vllm_bf16_vec8_rmsnorm"
            and "registers_per_thread" in launch.parameters
            and spec.shape["hidden"] == 8 * launch.block_size):
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _sm90_rmsnorm_row_stages

        rows = spec.shape["rows"]
        stages = _sm90_rmsnorm_row_stages(launch.block_size, spec.shape["hidden"], single_native_round=True)
        per_row = sum(work for group in stages for _, role, work in group if role == "warp_issue")
        source = "sm90_rank2_rmsnorm_single_round_normal_variance_issue_lower_bound"
    else:
        return None
    if launch.grid != (rows, 1, 1):
        raise NotImplementedError("row issue requires one block per logical row")
    return rows, per_row, source


def _memory_dependency_floor(spec, hardware):
    """Apply one complete task observation only to a validated standalone program."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _source_bound_memory_dependency_task_floor

    launch = spec.launch
    eligible = ((spec.kind == KernelType.VECTOR
                 and spec.variant in ("rmsnorm", "add_rmsnorm", "silu", "rope", "rotary"))
                or (spec.kind == KernelType.KV_CACHE and spec.variant == "paged_kv_cache"))
    if (not eligible or spec.dtype != "bf16"
            or launch is None or SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER not in launch.parameters
            or spec.paired_graph_lower_nodes is not None or graph_replayed_launch(spec)):
        raise NotImplementedError("memory-dependency floor requires a source-bound standalone BF16 row program")
    contract, limits = _source_bound_memory_dependency_task_floor(spec, hardware)
    if contract is None:
        raise NotImplementedError(f"no matching memory-dependency task floor: {limits}")
    return hardware.memory_dependency_task_duration_ns(
        contract, launch.grid_size, launch.block_size, launch.grid, launch.block, hardware.nominal_sm_freq_hz)


def _launch_floor(spec, hardware):
    launch = spec.launch
    if hardware.projected_launch_domain == "gpu_mshr":
        if spec.paired_graph_lower_nodes is not None:
            duration = hardware.paired_graph_node_duration_ns(launch, spec.paired_graph_lower_nodes)
            if duration is None:
                raise NotImplementedError("no matching paired graph node service")
            return duration
        if graph_replayed_launch(spec):
            raise NotImplementedError("no independent graph task service")
        return hardware.empty_kernel_duration_for_launch(
            launch.grid_size, launch.block_size, launch.grid, launch.block)
    if spec.kind == KernelType.KV_CACHE and spec.variant == "paged_kv_cache":
        task = "aiv"
    elif spec.kind == KernelType.VECTOR:
        if spec.variant in ("moe_init_routing_v2", "moe_init_routing_v3"):
            if launch.parameters["cann_moe_init_routing_mix_aiv_1_0"] != 1:
                raise ValueError("routing launch requires MIX_AIV 1:0")
            task = "mix_aiv"
        else:
            task = "aiv"
    elif spec.kind == KernelType.FUSED_MOE:
        task = "aic"
    elif spec.kind == KernelType.GEMM:
        task = "mixed" if launch.parameters["aiv_mixed"] == 1 else "aic"
    elif spec.kind == KernelType.FLASH_ATTN:
        task = "aiv" if spec.variant == "combine" else "mixed"
    else:
        raise NotImplementedError("unbound NPU task kind")
    if not hardware.has_task_duration_floor_for_task(task):
        raise NotImplementedError(f"projected launch requires task kind: {task}")
    return hardware.task_duration_floor_for_task(task, launch.grid_size, launch.block_size)


def _nvjet_issue_order(spec, hardware, cycles, tensor_s, times):
    """Earliest completion from the first operand command, in seconds."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import (
        BF16_NVJET_SMALL_M_SPLIT_K_SOURCES, _BF16_SPLIT_TMA_ISSUE_GAPS,
        _logical_execution_geometry, _uniform_split_k_padding,
    )

    entry, consumer = cycles
    hz = hardware.nominal_sm_freq_hz
    if not BF16_NVJET_SMALL_M_SPLIT_K_SOURCES.isdisjoint(spec.launch.parameters):
        tasks, _, active = _logical_execution_geometry(spec, hardware)
        if tasks == active == spec.launch.grid_size:
            # A single producer issues both operands for each K64 panel.
            # The last pair must be issued before its consumer can start.
            _, issued = _uniform_split_k_padding(spec)
            panels = issued // spec.launch.tiling.split_k
            pair, advance = _BF16_SPLIT_TMA_ISSUE_GAPS
            tensor_s = max(tensor_s, ((panels - 1) * (pair + advance) + pair) / hz)
    # Only the bare ports and nominal arithmetic start after this prefix.
    # The empty task, finite read and sustained service keep their own clocks.
    ports = times["dram"]
    if "l2_cache" in times:
        ports = max(ports, times["l2_cache"])
    if "l2_read" in times:
        ports = max(ports, times["l2_read"], times["l2_write"])
    return entry / hz + max(ports, consumer / hz + tensor_s)


def _aiv_tiling_time_s(spec, hardware):
    """Time the typed entry phases before the first tensor request."""
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import CANN_AIV_TILING_MATERIALIZATION_80B_PROLOGUE
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (
        _CANN_ADD_RMS_ROW_GROUP_DAG_PARAMETER, _CANN_ADD_RMS_SINGLE_N_DAG_PARAMETER,
        _CANN_SWIGLU_TILING_MATERIALIZATION_PHASES, _TYPED_SWIGLU_PIPELINE_PARAMETERS,
        _cann_swiglu_logical_shape, _has_graph_padding,
    )

    launch = spec.launch
    if (spec.kind != KernelType.VECTOR or spec.dtype != "bf16" or launch is None
            or graph_replayed_launch(spec) or _has_graph_padding(spec)
            or launch.algorithm not in (f"aclnn_{spec.variant}", f"observed_vector:{spec.variant}")):
        raise NotImplementedError("AIV tiling requires an isolated BF16 CANN vector launch")
    workers = launch.grid_size
    if launch.grid != (workers, 1, 1) or launch.block_size != 1:
        raise ValueError("AIV tiling requires a one-dimensional worker grid")
    params = launch.parameters
    if spec.variant == "add_rmsnorm":
        # Split-D (31) competes with the shell instead of following it.
        programs = {30: _CANN_ADD_RMS_ROW_GROUP_DAG_PARAMETER, 33: _CANN_ADD_RMS_SINGLE_N_DAG_PARAMETER}
        if "cann_tiling_key" not in params or params["cann_tiling_key"] not in programs:
            raise NotImplementedError("AIV tiling requires AddRmsNorm key 30 or 33")
        source = programs[params["cann_tiling_key"]]
        if (source not in params or params[source] != 1 or params["cann_tiling_payload_bytes"] != 80
                or ceil(spec.shape["rows"] / params["norm_block_factor"]) != workers):
            raise ValueError("AIV tiling disagrees with the AddRmsNorm source program")
        phases = 1
    elif spec.variant in ("silu", "moe_swiglu", "activation"):
        if (not all(k in params for k in _TYPED_SWIGLU_PIPELINE_PARAMETERS)
                or "swiglu_limit" in spec.attributes and spec.attributes["swiglu_limit"] is not None):
            raise NotImplementedError("AIV tiling requires the unclamped SwiGLU tile program")
        rows, columns, _ = _cann_swiglu_logical_shape(spec)
        br, bc, tiles, depth = (params[k] for k in _TYPED_SWIGLU_PIPELINE_PARAMETERS)
        if (any(v <= 0 or int(v) != v for v in (br, bc, tiles)) or depth not in (1, 2)
                or tiles != ceil(rows / br) * ceil(columns / bc) or workers > tiles):
            raise ValueError("AIV tiling disagrees with the SwiGLU source program")
        phases = _CANN_SWIGLU_TILING_MATERIALIZATION_PHASES
    else:
        raise NotImplementedError("AIV tiling requires a bound 80-byte vector entry")
    return phases * hardware.task_prologue_duration_ns(
        CANN_AIV_TILING_MATERIALIZATION_80B_PROLOGUE, workers) * 1e-9


def _fia_task_span(spec, hardware, unique, tiled, times):
    """One regular FIA device envelope around the source work, in seconds."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import _CANN_KFC_CLEAR_BYTES_PER_CORE

    # The framework clears its message area at entry. Keep that traffic
    # in the complete port bounds, outside the source-only interval.
    groups = spec.launch.grid_size
    if len(spec.launch.source_program.aic_groups) != groups:
        raise ValueError("FIA task groups disagree with the launch")
    if spec.launch.parameters["cann_source_output_init_bytes"] <= 0:
        raise NotImplementedError("FIA task envelope requires output initialization")
    clear = groups * _CANN_KFC_CLEAR_BYTES_PER_CORE
    if unique <= clear or tiled <= clear:
        raise ValueError("FIA source work must include operand traffic")
    body = max(times[hardware.dense_tensor_role_for_dtype(spec.dtype)],
               times["dram"] * ((unique - clear) / unique))
    if "l2_cache" in times:
        body = max(body, times["l2_cache"] * ((tiled - clear) / tiled))
    return body + hardware.fia_mixed_task_outer_envelope_time_ns(2 * groups) * 1e-9


def projected_peak(spec, hardware, traffic):
    if (not isinstance(hardware, HWSpec) or not hardware.is_specification_projection
            or hardware.parameter_source != "static_component_tree"
            or hardware.hardware_id != spec.hardware_id):
        raise ValueError("projected traffic requires matching static hardware")
    if spec.execution_support != "supported" or spec.source_launches is not None:
        raise NotImplementedError("projected traffic requires one fixed physical call")
    if hardware.projected_l2_peaks is not None and traffic != "unique":
        raise ValueError("directional L2 peaks require unique external traffic")
    if hardware.projected_rotary_tiling:
        if spec.kind != KernelType.VECTOR or spec.variant not in ("rotary", "rope"):
            raise NotImplementedError("rotary tiling requires a public ATB rotary call")
        if traffic not in ("unique", "launch_ingress"):
            raise ValueError("rotary tiling replaces descriptor traffic and requires unique external inputs")
    if hardware.projected_aiv_tiling:
        if traffic not in ("unique", "launch_ingress"):
            raise ValueError("AIV tiling requires unique external inputs")
        aiv_entry_s = _aiv_tiling_time_s(spec, hardware)
    if hardware.projected_fia_task_envelope:
        from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import _CANN_STANDARD_GQA_DECODE_ALGORITHMS

        if (spec.kind != KernelType.FLASH_ATTN or spec.variant != "decode" or spec.dtype != "bf16"
                or spec.launch is None or spec.launch.algorithm not in _CANN_STANDARD_GQA_DECODE_ALGORITHMS
                or graph_replayed_launch(spec)):
            raise NotImplementedError("FIA task envelope requires regular BF16 decode")
        if traffic not in ("unique", "launch_ingress"):
            raise ValueError("FIA task envelope requires unique external inputs")
    if hardware.projected_fa3_compiled_order and spec.kind != KernelType.FLASH_ATTN:
        if (spec.kind != KernelType.VECTOR or spec.launch is None
                or spec.launch.algorithm not in ("fa3_semaphore_reset", "vllm_fa3_prepare_varlen_num_blocks")):
            raise NotImplementedError("FA3 compiled order requires GQA or its scheduler auxiliaries")
    matrix_only = (hardware.projected_gemm_tensor_service is not None
                   or hardware.projected_gemm_read_ramp is not None)
    if matrix_only and not (
            (spec.kind == KernelType.GEMM and spec.variant == "gemm")
            or (spec.kind == KernelType.VECTOR and spec.variant == "gemm_reduce")):
        raise NotImplementedError("sustained GEMM projection covers only dense products and their reducers")
    if hardware.projected_gemm_read_ramp is not None and traffic not in ("unique", "launch_ingress"):
        raise ValueError("finite GEMM reads require unique cold operands")
    if traffic == "launch_ingress":
        if (hardware.projected_launch_domain not in ("gpu_mshr", "npu_tile")
                or hardware.projected_memory_rates is None
                or "l2_cache" not in hardware.projected_memory_rates
                or hardware.projected_grouped_cache_bytes is not None):
            raise ValueError("launch ingress requires the two memory ports and task floor without cache replay")
        # Only grouped GPU matrix calls carry the A/B ingress counters.
        # Dispatch before validating the specific program and its fields.
        traffic = ("grouped_ingress" if spec.kind == KernelType.FUSED_MOE
                   and hardware.projected_launch_domain == "gpu_mshr" else "unique")
    counted = traffic in ("grouped_ingress", "grouped_ingress_uncached")
    resident = traffic == "resident_inputs"
    if resident and (spec.kind != KernelType.GEMM or spec.variant != "gemm" or spec.launch is None
                     or spec.launch.algorithm != "ascend_cann_matmul"):
        raise NotImplementedError("resident inputs require an ordinary CANN MatMul launch")
    if not counted and not resident and traffic not in ("unique", "uncached"):
        raise ValueError("unknown projected traffic scenario")
    if counted and (spec.kind != KernelType.FUSED_MOE or spec.launch is None
                    or spec.launch.algorithm != f"triton_grouped_gemm:{spec.variant}"
                    or hardware.projected_memory_rates is None
                    or "l2_cache" not in hardware.projected_memory_rates
                    or hardware.projected_grouped_cache_bytes is not None):
        raise ValueError("grouped ingress requires a Triton projection and independent L2 service")
    times = {}
    scope = ["projected_external_traffic_" + traffic]
    issue_cycles = None
    if (spec.kind == KernelType.GEMM and spec.variant == "gemm" and spec.launch is not None
            and HWSpec.source_contract_supported("cu129_sm90_bf16_projected_gemm", spec.hardware_id) and spec.dtype == "bf16"):
        from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import _bf16_nvjet_issue_cycles

        issue_cycles = _bf16_nvjet_issue_cycles(spec)
    if hardware.projected_memory_dependency_floor:
        # The probe already includes task startup. The empty task, ports
        # and arithmetic constrain the same interval via peak_prediction.
        times["memory_dependency_floor"] = _memory_dependency_floor(spec, hardware) * 1e-9
        scope.append("warm_load_to_store_task_floor_without_pipeline_or_operand_latencies")
    elif issue_cycles is not None:
        scope.append("sm90_nvjet_static_operand_issue_without_dynamic_waits")
    elif (hardware.projected_fa3_compiled_order and spec.kind == KernelType.FLASH_ATTN
          and spec.variant in ("prefill", "decode")):
        scope.append("no_dynamic_warp_scheduling_or_store_response")
    else:
        scope.append("no_pipeline_or_dependency_latency")
    if spec.kind == KernelType.MEMCPY and spec.transfer is not None:
        transfer = spec.transfer
        if (transfer.direction != "d2d" or transfer.link != "dram"
                or transfer.algorithm not in ("dma", "maca_contiguous_bf16_graph_copy",
                                              "native_d2d_flash_attention_copy", "stream_copy")):
            raise NotImplementedError("only a local DRAM copy is supported")
        if transfer.algorithm in ("native_d2d_flash_attention_copy", "stream_copy"):
            # The output slice and the decode transpose share this transfer
            # ABI. Only the materialized bytes survive lowering. Neither the
            # transpose grid nor a contiguous graph-copy floor is implied.
            if transfer.algorithm == "native_d2d_flash_attention_copy" and transfer.bytes % 2:
                raise ValueError("native attention copy requires whole 16- or 32-bit values")
            scope.append("copy_payload_only_without_transaction_rounding_or_command_latency")
        writes = transfer.bytes
        unique = tiled = 2 * writes
    elif spec.launch is None or identify_kernel(spec).implementation is None:
        raise NotImplementedError("unidentified hardware-specific physical launch")
    elif spec.launch.algorithm in (CUDA129_EXTERNAL_BF16.identity, CUDA129_EXTERNAL_BF16_REDUCER.identity):
        if matrix_only or traffic != "unique":
            raise NotImplementedError("external BF16 aggregate has no tile replay or bound GEMM service")
        # The source fixes both submissions, but does not establish a K
        # interval per CTA. Only charge the declared interface at each port.
        role, work, unique, writes = _external_bf16_work(spec, hardware)
        tiled = unique
        units = hardware.num_compute_units
        active = min(units, spec.launch.grid_size)
        times[role] = work * units / (active * device_peak(hardware, role))
        scope.extend(("configured_split_count_assumed_for_fp32_partials",
                      "aggregate_interface_only_without_tile_replay_or_partition_layout"))
    elif spec.kind in (KernelType.FUSED_MOE, KernelType.GEMM, KernelType.FLASH_ATTN):
        if spec.kind == KernelType.FUSED_MOE:
            operations, unique, tiled, writes = _grouped(
                spec, hardware.num_compute_units, hardware.projected_grouped_cache_bytes, counted_ingress=counted)
            if hardware.projected_grouped_cache_bytes is not None:
                if traffic != "unique":
                    raise ValueError("cache replay and uncached traffic are mutually exclusive")
                scope[0] = "grouped_cache_nominal_capacity_one_block_per_unit"
        elif spec.kind == KernelType.GEMM:
            operations, unique, tiled, writes = _dense(spec, hardware, resident_inputs=resident)
            if spec.launch.algorithm == "h200_cublaslt129_injected_gemm":
                scope.append("observed_dense_tiles_assume_full_tile_math_without_cluster_reuse")
            if spec.variant == "gemv" and spec.launch.algorithm == "ascend_cann_matmul":
                scope.append("single_row_cube_padding_without_external_padding_traffic")
            if hardware.projected_gemm_read_ramp is not None:
                times["finite_dram_read"], assumption = _finite_gemm_read_time(spec, hardware)
                scope.append(assumption)
            if resident:
                scope.append("adjacent_operand_replay_assumes_fully_associative_nominal_l2_and_aligned_buffers")
        else:
            from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import projected_attention_work
            operations, unique, tiled = projected_attention_work(spec, hardware, resource_times=times)
            if "smem" in times:
                scope.append("sm80_fa2_ldsm_and_output_staging_excludes_async_copies")
            if "fa3_gqa_consumer" in times:
                if "fa3_gqa_compiled_order" in times:
                    scope.append("fa3_gqa_eager_static_wait_order_and_minimum_issue_cycles")
                else:
                    scope.append("fa3_gqa_longest_consumer_allows_pv_ex2_overlap")
                scope.append("fa3_gqa_output_staging_per_nonempty_task")
            if "fa3_mla_task" in times:
                scope.append("fa3_mla_first_ex2_and_output_staging_per_nonempty_task")
            if "warp_issue" in times:
                scope.append("metax_fa_mma_and_vector_share_one_issue_slot")
        if operations:
            role = ("compute_fma" if spec.variant == "gemv" and hardware.projection_source_memory_model == "gpu_mshr"
                    else hardware.dense_tensor_role_for_dtype(spec.dtype))
            capacity = device_peak(hardware, role)
            if issue_cycles is not None:
                nominal_tensor_s = operations / capacity
            if hardware.projected_gemm_tensor_service is not None:
                capacity, assumption = _sustained_gemm_rate(spec, hardware, capacity)
                scope.append(assumption)
            times[role] = operations / capacity
    elif spec.kind == KernelType.KV_CACHE and spec.variant == "paged_kv_cache":
        unique, tiled, writes = _paged_kv_traffic(spec, hardware)
        scope.append("paged_kv_full_row_writes_assume_distinct_slots_without_address_or_completion_latency")
    elif spec.kind == KernelType.VECTOR:
        norm = spec.variant in ("rmsnorm", "add_rmsnorm")
        if spec.variant == "qkv_rmsnorm_rope":
            unique, tiled, writes = _fused_qkv(spec, hardware, times, scope)
        elif hardware.projection_source_memory_model == "npu_tile" and spec.variant in ("rope", "rotary"):
            return _cann_rotary(spec, hardware, traffic)
        elif hardware.projection_source_memory_model == "gpu_mshr" and spec.variant in ("rope", "rotary"):
            unique, tiled, writes = _gpu_rotary(spec, hardware, times, scope)
        elif spec.launch.algorithm == "observed_cu129_sm90_packed_bf16_silu":
            reads, writes = _vector_traffic(spec, hardware)
            unique = tiled = reads + writes
            times.update(_packed_silu_times(spec, hardware, unique))
            scope.append("cu129_packed_silu_common_division_path_exceptional_branch_unpriced")
        elif (hardware.projection_source_memory_model == "gpu_mshr" and spec.dtype == "bf16"
                and (norm or spec.variant == "silu" and "tok" in spec.shape)):
            from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import has_scalar_analytical_work
            from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _streaming_vector_work

            if norm:
                unique, tiled, writes = _normalization(spec, hardware)
                useful, _ = _streaming_vector_work(spec, hardware)
            else:
                # SiLU has no broadcast or normalization reread. Its
                # validated source views already supply both byte counts.
                if not has_scalar_analytical_work(spec):
                    raise NotImplementedError(f"unbound vector traffic: {spec.variant}")
                useful, (reads, writes) = _streaming_vector_work(spec, hardware)
                unique = tiled = reads + writes

            # Bound useful arithmetic by the units reachable from this
            # grid. A block cannot issue on multiple units, even when it
            # loops over many columns. Keep traffic from the fixed call.
            units = hardware.num_compute_units
            active = min(units, spec.launch.grid_size)
            for role in ("compute_fma", "compute_sfu"):
                times[role] = useful[role] * units / (active * device_peak(hardware, role))
            scope.append("useful_vector_arithmetic_without_conversion_or_reduction_latency")
            if (spec.variant == "silu"
                    and SOURCE_BOUND_WARP_SLOT2_INSTRUCTIONS_PARAMETER in spec.launch.parameters):
                times["warp_issue"] = _metax_silu_issue_s(spec, hardware)
                scope.append("metax_silu_full_and_tail_wave_slot2_issue")
            elif (bound := _row_issue_bound(spec)) is not None:
                rows, per_row, source = bound
                times["warp_issue"] = ceil(rows / units) * per_row / hardware.roofline_sm_resource_peak_per_s(
                    "warp_issue", 1)
                scope.append(source)
        else:
            if norm:
                unique, tiled, writes = _normalization(spec, hardware)
            else:
                reads, writes = _vector_traffic(spec, hardware)
                unique = tiled = reads + writes
            scope.append("vector_interface_traffic_only")
    else:
        raise NotImplementedError(f"unbound projected work: {spec.kind.value}/{spec.variant}")
    times.update(_memory_times(hardware, traffic, unique, tiled))
    if hardware.projected_memory_rates is None:
        scope.append("rated_dram_without_cache_port_cost" if hardware.projected_l2_peaks is None else "rated_dram")
    else:
        scope.append("aggregate_memory_service_shared_by_reads_and_writes")
    if hardware.projected_l2_peaks is not None:
        if spec.kind != KernelType.FLASH_ATTN:
            add_tiled_l2_bounds(times, hardware, tiled, writes)
        elif "l2_read" not in times or "l2_write" not in times:
            raise NotImplementedError("attention requires known L2 read and write requests")
        scope.append("tiled_requests_assumed_to_reach_directional_l2_ports_without_merging")
    if issue_cycles is not None:
        times["gemm_tma_order"] = _nvjet_issue_order(
            spec, hardware, issue_cycles, nominal_tensor_s, times)
    if hardware.projected_fia_task_envelope:
        times["fia_task_span"] = _fia_task_span(spec, hardware, unique, tiled, times)
        scope.append("regular_fia_event_envelope_outside_source_assumes_transfer_to_task_timer")
    if hardware.projected_launch_domain is not None and spec.launch is not None:
        times["task_floor"] = _launch_floor(spec, hardware) * 1e-9
    else:
        scope.append("no_launch_floor")
    if hardware.projected_aiv_tiling:
        # Only source programs with AIV_EMPTY_TASK_SHELL_PLUS_SOURCE_PROGRAM
        # qualify. The tensor byte counts exclude the tiling record. Earlier
        # workers may overlap the entry of later workers in real launches.
        shell = times["task_floor"] if hardware.projected_launch_domain is not None else 0.0
        body = max(times["dram"], times["l2_cache"]) if "l2_cache" in times else times["dram"]
        times["aiv_tiling_span"] = shell + aiv_entry_s + body
        scope.append("aiv_80b_warm_tiling_phases_before_tensor_traffic_without_worker_overlap")
    return peak_prediction(times, limitations=tuple(scope))
