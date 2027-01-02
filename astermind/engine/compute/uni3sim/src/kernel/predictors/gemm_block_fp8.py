"""Hopper FP8 block-scaled dense GEMM template (vLLM 0.24 stack).

Prices the two launches a hardware block-FP8 selector emits (the Hopper
package reproduces the vLLM 0.24 FlashInfer/DeepGEMM heuristics):

``trtllm_fp8_blockscale_swapab_gemm`` (M < 32)
    FlashInfer/TensorRT-LLM ``fp8_gemm_run``: ``scale_1x128_kernel`` over
    ``num_sms * 8`` CTAs, then the persistent ``fp8_gemm_kernel_swapAB``.
``deepgemm_sm90_fp8_gemm_1d2d`` (M >= 32)
    DeepGEMM persistent ``sm90_fp8_gemm_1d2d_impl`` (its separate
    ``per_token_group_quant`` activation quantiser is not part of this call).

Execution structure (source): a grid of ``num_sms`` persistent CTAs, one per
SM; CTA ``i`` owns tiles ``i, i + num_sms, ...``.  Per tile an elected TMA
thread streams ``ceil(K / 128)`` k-blocks of the weight box and the
activation box through a ``stages``-deep full/empty mbarrier ring; the math
warp-groups wait on each stage, issue the FP8 wgmma k-block and release the
stage; the epilogue stores the BF16 tile with TMA.

Timing template:

* one persistent wave (``tiles <= num_sms``, every decode launch): each
  working CTA runs exactly one tile, so the launch lasts one TMA-ring pass:
  a fill (launch shell, ring priming, BF16 tile store) plus ``ceil(K/128)``
  stage intervals.  The interval composes the per-SM ring stage service with
  the chip DRAM stream of the ``ceil(N / tile_n)`` distinct weight boxes per
  stage round; both, the composition exponent and the fill come from the
  hardware's MMA-free TMA-ring probe (``fp8_tma_operand_stream.cu`` under its
  ``microbench/<hardware>/operators/gemm``).
  The k-block tensor time at the public FP8 rate bounds the interval below.
* several waves (prefill): the busiest CTA runs ``ceil(tiles / num_sms)``
  tiles of ``ceil(K/128)`` k-blocks each at the public FP8 tensor rate of one
  SM (never below the per-SM ring stage service), bounded below by the
  compulsory A/B reads at the measured TMA DRAM stream rate plus the BF16
  output writes at the measured full-chip tile-store rate; the measured
  launch shell and the final tile-store drain (one BF16 tile per CTA at the
  tile-store rate) are added.

The TMA-ring service and FP8 tensor rate are also constrained by the
aggregate device ports. Tiles reuse operands in HBM but each independent
TMA load still consumes an L2 read. No production duration is read.

The optional linear-wrapper source program describes conditional vLLM 0.30
tensor objects only. It does not bind that runtime to this earlier launch
template or add traffic for unused, uninitialized placeholder allocations.
"""

import dataclasses

from astermind.engine.compute.uni3sim.src.kernel.formula import PerformanceFormula, small_kernel_span_from_table_s, small_kernel_span_profile
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelCost, KernelSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
    BLOCK_FP8_GEMM_ALGORITHMS,
    DEEPGEMM_1D2D_ALGORITHM,
    DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM,
    MXFP8_MARLIN_ALGORITHM, MXFP8_MARLIN_SOURCE_ALGORITHM,
    TRTLLM_SCALE_1X128_CTAS_PER_SM,
    TRTLLM_SCALE_1X128_THREADS,
    TRTLLM_SCALE_1X128_REGISTERS_PER_THREAD,
    TRTLLM_SWAP_AB_ALGORITHM,
)
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import (
    attach_recurrent_matmul_pipeline,
    build_aggregate_gpu_input,
    build_forward_demand,
    graph_replayed_launch,
    gpu_cache_scope_roofline,
)

_BLOCK_K = 128


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _resident_ctas(hardware, threads, registers_per_thread, smem_bytes):
    warps = _ceil_div(threads, hardware.parallel_width)
    unit = hardware.register_allocation_unit_per_warp
    registers = warps * unit * _ceil_div(registers_per_thread * hardware.parallel_width, unit)
    resident = min(hardware.max_blocks_per_unit, hardware.max_threads_per_unit // threads,
                   hardware.max_warps_per_unit // warps, hardware.max_regs_per_unit // registers)
    if smem_bytes:
        resident = min(resident, hardware.max_smem_per_unit_bytes // smem_bytes)
    if resident < 1:
        raise ValueError("compiled GEMM or scale CTA exceeds the hardware SM capacity")
    return resident


def _scale_worker_rounds(groups, sms, resident):
    # Each warp owns one 128-value group per pass. A fixed grid advances
    # grid-stride on the same CTAs when the group count exceeds one pass.
    chunks = _ceil_div(groups, TRTLLM_SCALE_1X128_THREADS // 32)
    grid = TRTLLM_SCALE_1X128_CTAS_PER_SM * sms
    passes, tail = divmod(chunks, grid)
    active = min(chunks, grid)
    rounds = []
    for sm in range(min(sms, active)):
        active_ctas = _ceil_div(active - sm, sms)
        tail_ctas = _ceil_div(max(0, tail - sm), sms)
        rounds.append(passes * _ceil_div(active_ctas, resident) + _ceil_div(tail_ctas, resident))
    return rounds


def ring_stage_interval_ns(ring, weight_box_bytes, streaming_weight_blocks):
    """Per-stage TMA-ring interval of one CTA (measured service form).

    Each CTA pays the per-SM ring stage service ``stage_floor_ns``; the chip
    streams ``streaming_weight_blocks * weight_box_bytes`` distinct DRAM bytes
    per stage round at ``dram_stream_bytes_per_ns``; the two compose by the
    measured p-norm.
    """

    stream_ns = (streaming_weight_blocks * weight_box_bytes
                 / ring["dram_stream_bytes_per_ns"])
    power = ring["combination_power"]
    return (ring["stage_floor_ns"] ** power
            + stream_ns ** power) ** (1.0 / power)


def _fp8_tensor_flops_per_sm_s(hardware) -> float:
    tensor = hardware.resource_by_role("compute_tensor_fp8")
    return float(tensor.capacity) / int(hardware.num_compute_units)


def _counterfactual_memory_services(kernel, hardware, service):
    """Scale memory components by source traffic and physical port ratios.

    Existing independent TMA-ring services define the measured baseline. The
    hypothetical path changes their bandwidth and dependent-stage components,
    not the final kernel duration. L2/HBM port service overlaps by maximum;
    bytes-weighted hit/miss latency is an explicit coarse stage approximation.
    The configured L2 port is a common read/write envelope (write direction
    is a projection, not an independent write measurement); HBM retains its
    declared directional capacities. Launch/fill shell is unchanged. No
    workload duration chooses a factor.
    """
    if hardware.sensitivity_parameter not in (
            "hbm_bandwidth", "hbm_latency", "l2_capacity", "l2_bandwidth", "l2_latency", "sm_count"):
        return service
    from dataclasses import replace
    baseline = hardware.sensitivity_baseline
    reference_kernel = kernel
    if kernel.launch.grid_size != baseline.num_compute_units:
        reference_kernel = replace(kernel, launch=replace(kernel.launch,
            grid=(baseline.num_compute_units, 1, 1)))
    reference = block_fp8_source_traffic(reference_kernel, baseline)
    current = block_fp8_source_traffic(kernel, hardware)

    def port_time(traffic, hw, direction):
        l2 = traffic["l2_" + direction + "_bytes"] / hw.resource_by_role("l2_cache").capacity
        if direction == "read":
            hbm_bandwidth = hw.dram_read_capacity_per_clk * hw.nominal_dram_freq_hz
        elif direction == "write":
            hbm_bandwidth = hw.dram_write_capacity_per_clk * hw.nominal_dram_freq_hz
        else:
            raise ValueError("unknown FP8 source memory direction")
        hbm = traffic["hbm_" + direction + "_bytes"] / hbm_bandwidth
        return max(l2, hbm)

    read_ratio = port_time(current, hardware, "read") / port_time(reference, baseline, "read")
    store_ratio = port_time(current, hardware, "write") / port_time(reference, baseline, "write")

    def dependent_latency(traffic, hw):
        reads = traffic["l2_read_bytes"]
        if reads <= 0:
            raise ValueError("FP8 memory sensitivity requires nonempty source reads")
        misses = traffic["hbm_read_bytes"]
        if not 0 <= misses <= reads:
            raise ValueError("FP8 source read misses exceed source requests")
        return ((reads-misses)*hw.l2_latency_ns + misses*hw.dram_latency_ns) / reads

    latency_ratio = dependent_latency(current, hardware) / dependent_latency(reference, baseline)
    if min(read_ratio, store_ratio, latency_ratio) <= 0:
        raise ValueError("FP8 counterfactual service ratios must be positive")
    result = dict(service)
    ring = dict(service["ring"])
    ring["dram_stream_bytes_per_ns"] /= read_ratio
    ring["stage_floor_ns"] *= latency_ratio
    result["ring"] = ring
    result["full_chip_tile_store_bytes_per_ns"] /= store_ratio
    return result


def fp8_weight_scale_groups(n, tile_n):
    """Count 128-column scale groups separately in each live output tile."""
    if tile_n == _BLOCK_K:
        return _ceil_div(n, _BLOCK_K)
    return sum(_ceil_div(min(start + tile_n, n), _BLOCK_K) - start // _BLOCK_K
               for start in range(0, n, tile_n))


def _block_fp8_stage_demands(kernel, source, tile_m, tile_n, tiles, kblocks):
    """Count live payloads crossing each port and padded WGMMA instructions."""
    from astermind.engine.compute.uni3sim.src.kernel.cache_state import active_cache, gemm_replay
    launch = kernel.launch
    b, m, n, k = source["geometry"]
    mt, nt = _ceil_div(m, tile_m), _ceil_div(n, tile_n)
    cm = cn = 1
    if launch.cluster is not None and launch.cluster != (1, 1, 1):
        # The selector knows whether the cluster shares A across N or B
        # across M. Physical cluster dimensions alone cannot distinguish it.
        if "cluster_output_m_tiles" not in launch.parameters:
            raise ValueError("clustered block-FP8 requires the selected multicast axis")
        cm, cn = (int(launch.parameters[key]) for key in ("cluster_output_m_tiles", "cluster_output_n_tiles"))
    operands, scales = _block_fp8_matmul_payloads(b, m, n, k)
    # Treat scale loads as CTA-local. A partial edge loads only the live
    # columns and the intersecting 128-column scale groups.
    weight_groups = fp8_weight_scale_groups(n, tile_n)
    a_reads = _ceil_div(nt, cn) * operands["matmul_input"] + nt * scales["activation_scales"]
    b_reads = _ceil_div(mt, cm) * operands["weight_payload"] + mt * 4 * b * weight_groups * kblocks
    a_size = operands["matmul_input"] + scales["activation_scales"]
    b_size = operands["weight_payload"] + scales["weight_scales"]
    if a_size + b_size != source["main_read_bytes"]:
        raise ValueError("block-FP8 operand and scale extents disagree with the source views")
    raw, scratch = source["quantizer_input_bytes"], source["quantizer_output_bytes"]
    sizes = (a_size, b_size)
    reads = ((a_reads, a_size), (b_reads, b_size))
    if raw:
        if scratch != a_size:
            raise ValueError("block-FP8 quantizer must produce the complete matrix input and scales")
        sizes = (raw, *sizes)
        reads = ((raw, raw), *reads)
    # A scale and its payload share a lifetime. Interleave the private
    # conversion with the external reads only for ordinary matrix calls.
    current = active_cache()
    if current is not None and kernel.variant == "gemm":
        reads = gemm_replay(reads, sizes, source["main_write_bytes"])
    (_, a_dram), (_, b_dram) = reads[-2:]
    quantizer = None
    if raw:
        quantizer = {"compute_fma": b * m * k, "dram": reads[0][1] + scratch,
                     "l2_read": raw, "l2_write": scratch}
    # Preserve the independent ring's weight-stream geometry. A resident
    # weight removes its first HBM stream. Disabling reuse streams each copy.
    streams = b * nt if b_dram else 0
    if b_dram > b_size:
        streams *= _ceil_div(mt, cm)
    matrix = {"compute_tensor_fp8": 2 * tiles * tile_m * tile_n * kblocks * _BLOCK_K,
              "dram": a_dram + b_dram + source["main_write_bytes"],
              "l2_read": a_reads + b_reads, "l2_write": source["main_write_bytes"]}
    return quantizer, matrix, streams


def scale_1x128_block_work(scale_groups, grid):
    """Active blocks and busiest block's element count for a warp per group."""
    groups_per_block = TRTLLM_SCALE_1X128_THREADS // 32
    passes, tail = divmod(scale_groups, grid * groups_per_block)
    busiest = passes * groups_per_block + min(tail, groups_per_block)
    return min(_ceil_div(scale_groups, groups_per_block), grid), busiest * _BLOCK_K


def _block_fp8_peak(hardware, quantizer, demand, *, grid, tiles, scale_groups):
    """Serve source stages in order without ring or wave delays."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.common import sum_serial_kernel_costs
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import stage_peak
    stages = []
    if quantizer is not None:
        # One warp per 128-element group on a separate grid-stride launch.
        scale_grid = TRTLLM_SCALE_1X128_CTAS_PER_SM * hardware.num_compute_units
        active, busiest = scale_1x128_block_work(scale_groups, scale_grid)
        stages.append(("trtllm_scale_1x128", stage_peak(hardware, quantizer,
            blocks=active, block_max={"compute_fma": busiest},
            limitations=("block_fp8_scale_branch_and_cast_issue_unbound",))))
    # CTA i executes complete padded WGMMA tiles i, i + grid, ... .
    # The last short stripe follows from this assignment alone.
    tile_ops = demand["compute_tensor_fp8"] // tiles
    stages.append(("fp8_gemm", stage_peak(hardware, demand,
        blocks=min(tiles, grid), block_max={"compute_tensor_fp8": tile_ops * _ceil_div(tiles, grid)},
        limitations=("block_fp8_compulsory_stage_payloads_tile_reloads_at_L2",
                     "block_fp8_clustered_payload_multicast_with_per_CTA_scale_reads",))))
    return sum_serial_kernel_costs(stages)


def block_fp8_gemm_gap(kernel, hardware, compute):
    """Check exactly the ports and services of this selected matrix template."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap

    # Even the logical contraction reports the cache-aware and ordered
    # dispatch bounds, which require both L2 ports on this native path.
    gap = directional_l2_gap(hardware, "block-FP8 GEMM")
    if gap is not None or compute in ("operator_roofline", "impl_aware_roofline"):
        return gap
    if compute != "two_step":
        raise ValueError(f"unknown block-FP8 GEMM method {compute!r}")
    if hardware.block_fp8_gemm_tma_ring_service is None:
        return "block-FP8 GEMM TMA-ring requires scheduling.block_fp8_gemm_tma_ring_service"
    profile, _, name = small_kernel_span_profile(hardware, graph_replayed_launch(kernel))
    if profile is None:
        return f"block-FP8 GEMM requires scheduling.{name}"
    if kernel.launch.algorithm == TRTLLM_SWAP_AB_ALGORITHM and hardware.launch_latency_model is None:
        return "scale_1x128 requires scheduling.launch_latency_model"
    return None


def predict_block_fp8_gemm(kernel: KernelSpec, hardware, *, upper=False) -> KernelCost:
    """Price one block-FP8 dense GEMM call."""

    launch = kernel.launch
    if launch.algorithm not in BLOCK_FP8_GEMM_ALGORITHMS:
        raise ValueError(
            f"not a block-FP8 GEMM launch: {launch.algorithm!r}")
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import block_fp8_prediction_work
    source = block_fp8_prediction_work(kernel, hardware)
    b, m, n, k = source["geometry"]
    if launch.algorithm == DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM:
        # DeepSeek-V4 wo_a einsum: one block-scaled problem per o_group;
        # the fused inverse-RoPE + 1x128 activation quantisation is a
        # separate kernel, so no in-call scale kernel is charged.
        if b < 1:
            raise ValueError("FP8 einsum batch must be positive")
    elif b != 1:
        raise ValueError("block-FP8 GEMM is a single (b=1) GEMM")
    tiling = launch.tiling
    tile_m = int(tiling.tile_shape["m"])
    tile_n = int(tiling.tile_shape["n"])
    if int(tiling.tile_shape["k"]) != _BLOCK_K or tiling.split_k != 1:
        raise ValueError("block-FP8 GEMM uses BLOCK_K=128 without split-K")
    grid = launch.grid_size
    if grid != int(hardware.num_compute_units):
        raise ValueError("block-FP8 GEMM launches one persistent CTA per SM")
    tiles = b * _ceil_div(m, tile_m) * _ceil_div(n, tile_n)
    kblocks = _ceil_div(k, _BLOCK_K)
    quantizer, demand, streams = _block_fp8_stage_demands(
        kernel, source, tile_m, tile_n, tiles, kblocks)
    if upper:
        return _block_fp8_peak(hardware, quantizer, demand,
            grid=grid, tiles=tiles, scale_groups=b * m * kblocks)
    service = _counterfactual_memory_services(kernel, hardware, hardware.block_fp8_gemm_tma_ring_service)
    tensor_kblock_ns = (
        2.0 * tile_m * tile_n * _BLOCK_K
        / _fp8_tensor_flops_per_sm_s(hardware) * 1e9)
    # The ring probe measures a per-CTA weight stream. It cannot supply
    # more data across the chip than the shared HBM and L2 ports deliver.
    # Allow complete overlap with the ring, including its priming interval.
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import device_peak
    groups = {role: demand[role] / device_peak(hardware, role) * 1e9
              for role in ("l2_read", "l2_write", "dram")}
    port_ns = max(groups.values())
    ring = service["ring"]
    if tiles <= grid:
        # One persistent wave: every working CTA streams its tile's weight
        # rows while the ceil(N / tile_n) distinct weight blocks stream from
        # DRAM concurrently (CTAs sharing a weight block hit L2).
        interval_ns = ring_stage_interval_ns(
            ring, tile_n * _BLOCK_K * source["weight_element_bytes"], streams)
        fill_ns = (ring["fill_base_ns"]
                   + ring["fill_per_store_byte_ns"] * source["output_element_bytes"] * tile_m * tile_n)
        groups["tma_ring_fill"] = fill_ns
        groups["tma_ring_stages"] = kblocks * interval_ns
        groups["fp8_tensor"] = kblocks * tensor_kblock_ns
        gemm_ns = max(port_ns, fill_ns + kblocks * max(interval_ns, tensor_kblock_ns))
    else:
        waves = _ceil_div(tiles, grid)
        shell_ns = service["launch_shell_ns"]
        # The last tile of every CTA stores after the mainloop ends.
        store_drain_ns = (grid * source["output_element_bytes"] * tile_m * tile_n
                          / service["full_chip_tile_store_bytes_per_ns"])
        # Compulsory operand/scale reads and BF16 output writes share the
        # HBM interface, so their measured stream times add.
        write_bytes = source["main_write_bytes"]
        read_bytes = demand["dram"] - write_bytes
        groups["fp8_tensor"] = waves * kblocks * max(
            tensor_kblock_ns, ring["stage_floor_ns"])
        groups["dram_stream"] = (
            read_bytes / ring["dram_stream_bytes_per_ns"]
            + write_bytes / service["full_chip_tile_store_bytes_per_ns"])
        groups["launch_shell"] = shell_ns
        groups["tile_store_drain"] = store_drain_ns
        gemm_ns = (shell_ns + max(groups["fp8_tensor"], groups["dram_stream"], port_ns)
                   + store_drain_ns)
    bottleneck = max(groups, key=lambda name: groups[name])
    profile, key, _ = small_kernel_span_profile(hardware, graph_replayed_launch(kernel))
    gemm_floor_ns = small_kernel_span_from_table_s(profile[key], grid, kernel.variant) * 1e9
    groups["launch_span_floor"] = gemm_floor_ns
    if gemm_floor_ns > gemm_ns:
        gemm_ns = gemm_floor_ns
        bottleneck = "launch_span_floor"
    scale_ns = 0.0
    if launch.algorithm == TRTLLM_SWAP_AB_ALGORITHM:
        if TRTLLM_SCALE_1X128_THREADS != 256:
            raise AssertionError("scale_1x128 geometry drifted")
        scale_grid = TRTLLM_SCALE_1X128_CTAS_PER_SM * grid
        # BF16 input read, FP8 output and FP32 1x128 scales written.
        scale_bytes = quantizer["dram"]
        # Even a partial operand launches all eight CTA rounds. The single
        # store reference ends at 264 CTAs; the independent empty-task
        # scheduler also accounts for the idle grid-stride workers.
        scheduler_floor_ns = hardware.empty_kernel_duration_for_launch(
            scale_grid, TRTLLM_SCALE_1X128_THREADS,
            (scale_grid, 1, 1), (TRTLLM_SCALE_1X128_THREADS, 1, 1))
        scale_ns = max(
            scheduler_floor_ns,
            small_kernel_span_from_table_s(profile[key], scale_grid, kernel.variant) * 1e9,
            scale_bytes / ring["dram_stream_bytes_per_ns"],
            *(quantizer[role] / device_peak(hardware, role) * 1e9
              for role in ("l2_read", "l2_write", "compute_fma")))
        groups["trtllm_scale_1x128"] = scale_ns
    total_ns = scale_ns + gemm_ns
    per_group_s = {name: value * 1e-9 for name, value in groups.items()}
    # Read-only CONDITIONAL phase allocation. The persistent source assigns
    # tile i to CTA i%SMs; nonworking persistent CTAs do not run the MMA body.
    # The template assumes uniform tile service, so tail workers release
    # after their tile count instead of allocating every SM to the kernel
    # endpoint. scale_ns includes its launch floor; tma_ring_fill includes
    # shell/priming. These envelopes do not identify pure SM body activity.
    # No production duration or extra rate is introduced.
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics, PipelineDiagnostics, PipelineTaskDiagnostic
    tasks = []
    worker_end = {str(sm):0. for sm in range(grid)}
    if scale_ns:
        resident = _resident_ctas(hardware, TRTLLM_SCALE_1X128_THREADS,
                                  TRTLLM_SCALE_1X128_REGISTERS_PER_THREAD, 0)
        rounds = _scale_worker_rounds(b * m * kblocks, grid, resident)
        longest = max(rounds)
        previous = None
        for sm, count in enumerate(rounds):
            if count != previous:
                duration = scale_ns * 1e-9 * count / longest
                task = PipelineTaskDiagnostic("scale_phase_allocation", sm,
                    {"conditional_phase": 0.}, {"conditional_phase": duration})
                previous = count
            else:
                task = task._on_worker(task.task_name, sm)
            tasks.append(task)
            worker_end[str(sm)] = duration
    if tiles <= grid:
        matrix_phase_ns = max(port_ns, groups['tma_ring_fill'] + max(groups['tma_ring_stages'],groups['fp8_tensor']))
        tile_ns = matrix_phase_ns
    else:
        # Existing source price's per-worker uniform-tile fluid service.
        tile_ns = max(groups['fp8_tensor'],groups['dram_stream'],port_ns)/_ceil_div(tiles,grid)
    # Adjacent SMs with the same tile count have the same start and end
    # within this invocation. Keep each SM's own task and completion slot.
    previous = None
    start = scale_ns * 1e-9
    for sm in range(min(tiles, grid)):
        owned_tiles = _ceil_div(tiles - sm, grid)
        if owned_tiles != previous:
            end = start + owned_tiles * tile_ns * 1e-9
            if end > total_ns * 1e-9 + 1e-12:
                raise ValueError("source persistent work exceeds its unchanged price")
            task = PipelineTaskDiagnostic("persistent_phase_allocation", sm,
                {"conditional_phase": start}, {"conditional_phase": end})
            previous = owned_tiles
        else:
            task = task._on_worker(task.task_name, sm)
        tasks.append(task)
        worker = str(sm)
        worker_end[worker] = max(worker_end[worker], end)
    pipeline = PipelineDiagnostics(total_ns*1e-9,0.,worker_end,{},(),tuple(tasks))
    # Reuse the actual port demands, including any cache replay and fused
    # quantizer. Each stage's DRAM total includes its full L2 stores.
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import DirectionalBytes
    stages = (demand,) if quantizer is None else (quantizer, demand)
    stores = sum(stage["l2_write"] for stage in stages)
    traffic = DirectionalBytes(
        l2_read=sum(stage["l2_read"] for stage in stages), l2_write=stores,
        hbm_read=sum(stage["dram"] for stage in stages) - stores, hbm_write=stores)
    diagnostics = PredictionDiagnostics({},(),(),(),pipeline,(), 'partial',(
        'source_persistent_CTA_to_SM_round_robin_assignment',
        'block_fp8_clustered_payload_multicast_with_per_CTA_scale_reads',
        'uniform_persistent_tile_service_is_the_existing_template_approximation',
        *(('scale_CTA_residency_from_compiled_dense_BF16_E4M3_template',
           'launched_provider_and_register_count_at_runtime_unobserved') if scale_ns else ()),
        'allocated_phase_envelopes_include_unpartitioned_launch_floor_and_TMA_fill_shell',
        'conditional_phase_allocation_not_pure_body_or_complete_SM_activity'),
        directional_bytes=traffic)
    return KernelCost(
        t_total_s=total_ns * 1e-9,
        t_per_group=per_group_s,
        t_launch_s=0.0,
        bottleneck_group=bottleneck,
        t_per_resource=dict(per_group_s),
        diagnostics=diagnostics,
    )


def trtllm_scale_1x128_source_program(rows: int, columns: int):
    """Conditional SDK source expressions and layout, never a provider binding.

    A warp owns each full 128-value group. The source repeats scale arithmetic
    per lane; these counts do not assert compiler instruction counts or rates.
    The amax predicate is value dependent, including for finite inputs.
    """
    if type(rows) is not int or rows < 1 or type(columns) is not int or columns < 1 or columns % 128:
        raise ValueError("scale_1x128 source program requires positive rows and full 128-value groups")
    groups = rows * (columns // 128)
    scale_stride = _ceil_div(rows, 4) * 4
    return {
        "typed_steps": ["bf16_abs_and_local_max", "fp32_warp_max_then_bf16_round_each_step",
                        "broadcast_lane0_bf16_amax", "fp32_conditional_scale",
                        "bf16_to_fp32_value_multiply", "e4m3_cast_store", "fp32_inverse_scale_store"],
        "source_expression_counts": {
            "bf16_abs": 128 * groups, "bf16_local_max": 128 * groups,
            "fp32_warp_max": 160 * groups, "amax_zero_comparisons": 32 * groups,
            "fp32_value_multiply": 128 * groups, "fp32_inverse_scale_divide": groups},
        "forward_scale_divide": {"predicate": "bf16_amax != bf16(0)", "true_expressions_per_group": 32,
                                 "false_expressions_per_group": 0, "true_group_count": None,
                                 "true_expression": "448.f / fp32(amax)", "false_value": "1.f"},
        "scale_layout": {"dtype": "fp32", "logical_shape": [columns // 128, rows],
                         "strides_elements": [scale_stride, 1], "logical_written_elements": groups,
                         "required_address_span_elements": (columns // 128 - 1) * scale_stride + rows,
                         "padded_extent_elements": columns // 128 * scale_stride,
                         "padding_written_by_quantizer": False, "actual_allocation_capacity_bound": False},
        "scope": "full-group SDK source expressions and logical scale addressing; not compiler issue counts or provider dispatch",
    }


def trtllm_workspace_source_program(rows: int, columns: int, output_columns: int):
    """Conditional dense BF16/FP8 SDK workspace, with explicit cached state.

    H is the runner's post-request maximum aligned M, not this call's M.
    The binding requests the maximum of three dtype runners but the dense
    BF16/FP8 callee only touches A and its scales. Empty storage, reserve,
    live payload and address span are deliberately different quantities.
    No allocation request is added to the Roofline traffic account.
    """
    if any(type(value) is not int or value <= 0 for value in (rows, columns, output_columns)) or columns % 128:
        raise ValueError("FP8 workspace source requires positive dimensions and full 128-value groups")
    aligned4 = _ceil_div(rows, 4) * 4
    aligned32 = _ceil_div(rows, 32) * 32
    groups = columns // 128
    scale_reserve = 4 * aligned32 * groups
    unused_weights = output_columns * columns + 4 * _ceil_div(output_columns, 128) * groups
    return {
        "condition": "installed FlashInfer SM90 dense BF16 A / FP8 B source branch; no provider selection",
        "state": {"parameter": "H", "definition": "max(prior_max_shape_m_4_align, ceil(M/4)*4)",
                  "prior_domain": "nonnegative multiple of 4", "current_aligned_rows": aligned4,
                  "H_value": None, "expected_m_used_by_dense_gemm": False},
        "allocation": {"dtype": "uint8", "operation": "torch.empty", "initialized": False,
                       "initialization_write_bytes": 0, "request_bytes": {"H_coefficient": columns,
                           "constant": scale_reserve + unused_weights},
                       "request_rule": "maximum of BF16/BF16, BF16/FP8 and FP8/FP8 requests",
                       "shared_base_for_three_runners": True, "allocator_capacity_bytes": None},
        "runner_request_bytes": {"bf16_bf16": {"H_coefficient": columns, "constant": scale_reserve + unused_weights},
                                 "bf16_fp8": {"H_coefficient": columns, "constant": scale_reserve},
                                 "fp8_fp8": {"H_coefficient": 0, "constant": 0}},
        "activation_view": {"dtype": "fp8", "offset_bytes": 0, "shape": [rows, columns],
                            "strides_elements": [columns, 1], "reserved_bytes": {"H_coefficient": columns, "constant": 0},
                            "quantizer_write_bytes": rows * columns, "matmul_unique_read_bytes": rows * columns,
                            "reserved_padding_written_by_quantizer": False},
        "scale_view": {"dtype": "fp32", "offset_bytes": {"H_coefficient": columns, "constant": 0},
                       "shape": [groups, rows], "strides_elements": [aligned4, 1],
                       "reserved_bytes": scale_reserve, "address_span_bytes": 4 * ((groups - 1) * aligned4 + rows),
                       "quantizer_write_bytes": 4 * groups * rows, "matmul_unique_read_bytes": 4 * groups * rows,
                       "padding_written_by_quantizer": False},
        "unused_reservation_bytes": unused_weights,
        "borrowed_operands": ["FP8 weight", "FP32 weight scales"],
        "source_lifetime": "fresh Python local workspace is passed to cached runner and used by quantizer then matmul",
        "source_substage_order": ["quantize_bf16_and_write_scales", "packed_fp8_matmul"],
        "dense_matrix_storage": {
            "condition": "SM90 normal dense BF16/FP8 SDK source with ENABLE_FP8_BLOCK_SCALE, COMPILE_HOPPER_TMA_GEMMS and without PLACEHOLDER_KERNELS, after in-call activation quantization",
            "ports": [
                {"role": "A", "storage": "workspace", "dtype": "fp8", "offset_bytes": 0,
                 "shape": [rows, columns], "strides_elements": [columns, 1], "access": "read"},
                {"role": "As", "storage": "workspace", "dtype": "fp32",
                 "offset_bytes": {"H_coefficient": columns, "constant": 0},
                 "shape": [groups, rows], "strides_elements": [aligned4, 1], "access": "read"},
                {"role": "B", "storage": "borrowed_weight", "dtype": "fp8", "offset_bytes": 0,
                 "shape": [output_columns, columns], "strides_elements": [columns, 1], "access": "read"},
                {"role": "Bs", "storage": "borrowed_weight_scales", "dtype": "fp32", "offset_bytes": 0,
                 "shape": [_ceil_div(output_columns, 128), groups], "strides_elements": [groups, 1], "access": "read"},
                {"role": "D", "storage": "caller_output", "dtype": "bf16", "offset_bytes": 0,
                 "shape": [rows, output_columns], "strides_elements": [output_columns, 1], "access": "write"}],
            "dispatch_alternatives": [
                {"condition": "getDeepGemmEnabled() == false", "entry": "Fp8Gemm::run"},
                {"condition": "getDeepGemmEnabled() == true and M >= 32", "entry": "deep_gemm::runGemm"},
                {"condition": "getDeepGemmEnabled() == true and M < 32", "entry": "deep_gemm::runGemmSwapAB"}],
            "additional_source_global_tensor_bytes": 0,
            "descriptors": "host values passed to kernel; refer to the five existing tensor ports",
            "grouped_layout_pointer": None,
            "staging_and_barriers": "shared memory, not an additional global tensor",
            "accumulators": "FP32 register fragments, not a global partial-result tensor",
            "H_value_provider_compiler_spills_or_physical_traffic_bound": False},
        "stream_completion_or_allocator_reuse_proven": False, "actual_provider_bound": False,
        "allocation_request_is_traffic": False,
        "scope": "conditional source workspace and normal-dense tensor ports; not compiler spill, runtime allocation or normal capacity"}


def fp8_linear_wrapper_source_program(rows: int, columns: int, output_columns: int):
    """Conditional vLLM wrapper tensor objects, independent of launch timing.

    The unused As argument in the BF16-input path is not the FP32 scale
    buffer produced inside the SDK. Empty allocations carry no initialized
    payload traffic. Runtime class and library scratch are not selected.
    """
    if any(type(value) is not int or value <= 0 for value in (rows, columns, output_columns)) or columns % 128:
        raise ValueError("FP8 wrapper source requires positive dimensions and full 128-value groups")
    return {
        "source_symbol": "Fp8BlockScaledMMLinearKernel.apply_weights",
        "input_view": {"dtype": "bf16", "shape": [rows, columns], "aliases_input": True, "allocates": False},
        "output": {"dtype": "bf16", "shape": [rows, output_columns],
                   "to_dtype_allocates_if_mm_returns_configured_dtype": False, "final_view_allocates": False,
                   "bias": None},
        "program_alternatives": [
            {"condition": "apply_input_quant=True; dynamic full-group FP32-scale source template",
             "q_input": {"dtype": "fp8", "shape": [rows, columns], "aliases_input": False},
             "As": {"role": "quantizer_activation_scales", "dtype": "fp32",
                    "logical_shape": [rows, columns // 128], "read_by_matmul": True},
             "quantizer": "separate producer; FP8 values and FP32 scales are read by matmul"},
            {"condition": "FlashInferFp8BlockScaledMMKernel.apply_input_quant=False",
             "q_input": {"dtype": "bf16", "shape": [rows, columns], "aliases_input": True},
             "As": {"role": "unused_wrapper_argument", "read_by_matmul": False,
                    "when_input_scale_present": "alias existing input_scale; no new allocation",
                    "when_input_scale_absent": {"operation": "input_2d.new_empty(1)", "dtype": "bf16",
                        "shape": [1], "logical_storage_bytes": 2, "initialized": False,
                        "logical_read_bytes": 0, "logical_write_bytes": 0}},
             "quantizer": "inside SDK; its FP32 activation scales are a different object from As"}],
        "actual_wrapper_selected": None, "actual_provider_bound": False,
        "scope": "conditional no-bias vLLM BF16-output wrapper objects; not caller identity, packed-scale runtime, library scratch, peak capacity or extra payload traffic"}


def _block_fp8_matmul_payloads(b, m, n, k, *, group_size=_BLOCK_K, scale_bytes=4):
    kblocks = _ceil_div(k, group_size)
    return ({"matmul_input": b * m * k, "weight_payload": b * n * k,
             "output": 2 * b * m * n},
            {"activation_scales": scale_bytes * b * m * kblocks,
             "weight_scales": scale_bytes * b * _ceil_div(n, group_size) * kblocks})


def block_fp8_linear_logical_work(kernel: KernelSpec):
    """Ideal FP8 A/B, BF16 C and FP32 group-scale payload, without launch.

    vLLM0.30 create_fp8_scale_parameter uses ceil(N/128), including the
    unsharded merged projection's final partial output block. An isolated
    matrix consumes the quantizer's output. A whole BF16-input linear
    consumes the original activations and generates scales internally.
    """
    if (kernel.kind is not KernelType.GEMM or kernel.variant not in ("gemm", "batched_gemm")
            or "mathematical_program" not in kernel.attributes
            or kernel.attributes["mathematical_program"] not in (
                "block_fp8_fp32_scales_v1", "mxfp8_group32_ue8m0_v1")
            or kernel.dtype != "bf16" or kernel.execution_support != "unsupported"
            or kernel.launch is not None):
        raise ValueError("block-FP8 logical work requires its unbound mathematical program")
    b, m, n, k = (kernel.shape[name] for name in ("b", "m", "n", "k"))
    mxfp8 = kernel.attributes["mathematical_program"] == "mxfp8_group32_ue8m0_v1"
    if mxfp8 and (kernel.attributes["weight_group_size"] != 32
            or kernel.attributes["scale_dtype"] != "ue8m0"):
        raise ValueError("MXFP8 logical work requires group32 UE8M0 scales")
    payloads, scales = (_block_fp8_matmul_payloads(b, m, n, k, group_size=32, scale_bytes=1)
        if mxfp8 else _block_fp8_matmul_payloads(b, m, n, k))
    # The V4.1 inverse-RoPE producer already writes FP8 A with FP32
    # scales per 128 elements. Its input conversion belongs to that call.
    if "prepared_input" in kernel.attributes:
        scales["activation_scales"] = 4 * b * m * (k // 128)
    if "input_quantized" in kernel.attributes and not kernel.attributes["input_quantized"]:
        # The activation and its scale cross no graph edge after conversion.
        # Count the common rescaling arithmetic (one multiply per value and
        # one scale per group). Optional exponent rounding is provider-specific.
        elements = b * m * k
        payloads["matmul_input"] = 2 * elements
        scales["activation_scales"] = 0
        return {"mathematical_flops": 2 * b * m * n * k,
            "operand_payload_bytes": payloads, "scale_bytes": scales,
            "quantization_bytes": 0, "quantization_flops": elements + elements // _BLOCK_K,
            "logical_bytes": sum(payloads.values()) + sum(scales.values()),
            "limitations": ("whole_linear_BF16_input_FP8_weight_FP32_block_scales_BF16_output",
                "scale_rounding_comparison_and_cast_instructions_unpriced")}
    quantize = mxfp8 and "prepared_input" not in kernel.attributes
    quantization_bytes = 3 * b * m * k + b * m * _ceil_div(k, 32) if quantize else 0
    return {"mathematical_flops": 2 * b * m * n * k,
        "operand_payload_bytes": payloads, "scale_bytes": scales,
        "quantization_bytes": quantization_bytes,
        "logical_bytes": sum(payloads.values()) + sum(scales.values()) + quantization_bytes,
        "limitations": ("matmul_only_separate_BF16_to_FP8_quantization_producer" if not quantize else
            "whole_call_includes_ideal_BF16_to_MXFP8_activation_quantization_payload",
            "logical_payload_not_HBM_traffic_or_scale_allocation_padding",
            "scale_application_conversion_and_comparison_instruction_services_unpriced",
            "compiler_provider_launch_library_workspace_and_native_unbound")}


def is_mxfp8_marlin_gemm(kernel: KernelSpec):
    return (kernel.kind is KernelType.GEMM and kernel.launch is not None
            and kernel.launch.algorithm in (MXFP8_MARLIN_ALGORITHM, MXFP8_MARLIN_SOURCE_ALGORITHM))


def _mxfp8_marlin_resident_ctas(kernel: KernelSpec, hardware):
    registers = {1: 94, 512: 255}[int(kernel.shape["m"])]
    return _resident_ctas(hardware, kernel.launch.block_size, registers, 233472)


def _mxfp8_marlin_split_dependency_floor_ns(kernel: KernelSpec, hardware):
    m, n, k = (int(kernel.shape[name]) for name in ("m", "n", "k"))
    if (n, k) != (1792, 5120) or m not in (1, 512):
        return None
    tile_m = int(kernel.launch.tiling.tile_shape["m"])
    tile_n = int(kernel.launch.tiling.tile_shape["n"])
    active_ctas = _ceil_div(m, tile_m) * _ceil_div(n, tile_n)
    iterations = _ceil_div(80 * active_ctas, kernel.launch.grid_size)
    warp_instructions = {1: 1389303, 512: 12879582}[m]
    l2_bytes = {1: 14676768, 512: 149646592}[m]
    dram_bytes = {1: 621312, 512: 7244032}[m]
    latency_ns = ((l2_bytes - dram_bytes) * hardware.l2_latency_ns
                  + dram_bytes * hardware.dram_latency_ns) / l2_bytes
    instructions_per_iteration = warp_instructions / active_ctas / iterations
    issue_capacity = (hardware.resource_by_role("warp_issue").capacity
                      / hardware.num_compute_units)
    issue_ns = instructions_per_iteration / issue_capacity * 1e9
    return (kernel.launch.tiling.pipeline_depth * latency_ns
            + iterations * (issue_ns + latency_ns))


def _mxfp8_marlin_preparation(kernel, tile_m, tile_n, tile_k, warp_size):
    """W8A16 group32 register fills and compiled fragment transformations per K panel."""
    threads = kernel.launch.block_size
    inner, remainder = divmod(tile_n * tile_k, threads * 32)
    if remainder or inner != 2 or warp_size != 32 or tile_k not in (64, 128):
        raise ValueError("Marlin group32 register preparation requires the selected two-step SM90 warp template")
    # fetch_to_registers unconditionally issues a collective ldmatrix.x2
    # for M8 or one ldmatrix.x4 for each 16-row fragment, then loads two
    # packed 128-bit B vectors per lane. Group32 spans both inner steps:
    # fetch_scales_to_registers loads an int2 only on the even step, and
    # forwards the fragment on the other step. Four lanes share each scale address.
    a_fragments = max(1, tile_m // 16)
    a_registers = 2 if tile_m == 8 else 4
    register_loads = inner * (a_fragments + 2) + 1
    read_per_warp = (inner * warp_size * (4 * a_fragments * a_registers + 32)
                     + (warp_size // 4) * 8)
    # The retained SM90a fragment disassembly is branchless: each of eight
    # packed weight words needs seven integer plus four packed BF16 issues.
    # Each of the two packed scale words needs four integer issues. Count
    # only the LOP3 subset on the scalar integer port; other integer opcodes
    # can use different units. Every instruction occupies the warp scheduler.
    prep_issues = register_loads + inner * (8 * (7 + 4) + 2 * 4)
    # The complete template keeps all four weight masks and at least the
    # final 0x7f807f80 scale mask; other isolated scale masks can be folded.
    logical_ops = inner * (8 * 4 + 2) * threads
    return prep_issues, read_per_warp * (threads // warp_size), logical_ops


def _mxfp8_marlin_operands(kernel):
    if not is_mxfp8_marlin_gemm(kernel):
        raise ValueError("not an MXFP8 Marlin GEMM")
    b, m, n, k = (int(kernel.shape[name]) for name in ("b", "m", "n", "k"))
    if b != 1 or kernel.dtype != "bf16":
        raise ValueError("MXFP8 Marlin requires one BF16 GEMM")
    if k % 32:
        raise ValueError("MXFP8 Marlin weights require complete UE8M0 groups of 32")
    # A/C are BF16. Each column has one packed W8 weight per K value and
    # one UE8M0 scale per 32 weights. Stream-K partials belong to the launch.
    return m, n, k, 2 * m * k + n * k + n * (k // 32), 2 * m * n


def mxfp8_marlin_resource_input(kernel: KernelSpec, hardware):
    m, n, k, read_bytes, write_bytes = _mxfp8_marlin_operands(kernel)
    if kernel.launch.grid != (int(hardware.num_compute_units), 1, 1):
        raise ValueError("Marlin persistent grid requires one CTA per device SM")
    tiling = kernel.launch.tiling
    tile_m = int(tiling.tile_shape["m"])
    padded_rows = _ceil_div(m, tile_m) * tile_m
    tensor_flops = float(2 * padded_rows * n * k)
    tile_n = int(tiling.tile_shape["n"])
    tile_k = int(tiling.tile_shape["k"])
    m_tiles = _ceil_div(m, tile_m)
    n_tiles = _ceil_div(n, tile_n)
    k_tiles = _ceil_div(k, tile_k)
    source_slices = m_tiles * n_tiles * k_tiles
    observed = kernel.launch.algorithm == MXFP8_MARLIN_ALGORITHM
    # Static host-selected kernels share the tile traffic and bounded ring below.
    # Only the two captured templates own the measured integer census and issue floor.
    integer_instructions = (float(source_slices * kernel.launch.block_size * {1: 89, 512: 168}[m])
        if observed else 0.0)
    requested_read_bytes = float(
        m_tiles * (n * k + n * k // 32) + n_tiles * 2 * m * k)
    total_bytes = read_bytes + write_bytes
    scratch_bytes = lock_bytes = 0
    if not observed:
        # marlin_template.h: whole MN tiles in part1; rasterized Stream-K
        # stripes in part2. Every boundary inside a tile hands that padded
        # FP32 accumulator to the next CTA via C_tmp (one store + one read).
        parts = m_tiles * n_tiles
        grid = kernel.launch.grid_size
        if parts > grid:
            parts %= grid
            if parts * 3 <= grid:
                parts += grid
        stripe = _ceil_div(parts * k_tiles, grid)
        boundaries = _ceil_div(parts * k_tiles, stripe) - 1
        # Each interior stripe boundary creates one inter-CTA predecessor
        # on its MN tile. Aligned boundaries join independent MN tiles.
        tile_handoffs = {}
        for boundary in range(stripe, parts * k_tiles, stripe):
            tile, offset = divmod(boundary, k_tiles)
            if offset:
                if tile not in tile_handoffs:
                    tile_handoffs[tile] = 0
                tile_handoffs[tile] += 1
        split_handoffs = sum(tile_handoffs.values())
        scratch_bytes = split_handoffs * tile_m * tile_n * 4
        # Every slice participating in a split acquires the same 32-bit
        # lock at least once then either increments it (release/reduction)
        # or resets it (last). L2 is the GPU-scope visibility point.
        lock_bytes = (split_handoffs + len(tile_handoffs)) * 4
        prepare_per_warp, shared_reads_per_panel, bitwise_ops_per_panel = _mxfp8_marlin_preparation(
            kernel, tile_m, tile_n, tile_k, hardware.parallel_width)
        integer_instructions = source_slices * bitwise_ops_per_panel
    requested_bytes = requested_read_bytes + write_bytes + 2 * (scratch_bytes + lock_bytes)
    demand = build_forward_demand(requested_bytes, total_bytes, False, {
        "compute_tensor": tensor_flops,
        "compute_vector": 0.0, "compute_reduction": 0.0,
        "compute_fma": scratch_bytes / 4, "compute_sfu": 0.0,
        "compute_alu": integer_instructions,
    })
    if not observed:
        # Replace build_forward_demand's generic two-pass L2 proxy. The A
        # tail predicate limits its cp.async shared writes to live source
        # rows, but the subsequent register matrix loads still use full tiles.
        # FP32 Stream-K partials and device locks never stage in this ring.
        demand["smem"] = requested_read_bytes + source_slices * shared_reads_per_panel
    inp = build_aggregate_gpu_input(kernel, hardware, demand,
        write_l2_bytes=write_bytes + scratch_bytes + lock_bytes, write_dram_bytes=write_bytes,
        limitations=("mxfp8_marlin_static_operand_and_padded_tensor_projection",
            *(("compiled_integer_loop_bound_by_source_sass_census",
               "dequantization_pipeline_and_dependency_services_unbound") if observed else
              ("marlin_FP32_accumulator_handoff_and_global_acquire_release_reset_L2_payload",
               "extra_lock_poll_replays_and_DRAM_spill_unobserved")),
            "production_duration_calibration_not_used"))
    if not observed:
        # SM90 marlin.cu requests the full opt-in shared memory per CTA, grid=SM count.
        # Stream-K partitions contiguous K slices across the persistent grid. Use
        # each busy CTA's longest slice count, with one resident CTA per SM.
        wave_tasks = grid if parts < m_tiles * n_tiles else boundaries + 1
        steps = (m_tiles * n_tiles - parts) // grid * k_tiles + stripe
        # The full shared operand ring overlaps successive loads with MMA.
        # The synchronous warp MMA consumes the prepared register fragments
        # of this inner iteration before that fragment storage is reused.
        inp = attach_recurrent_matmul_pipeline(inp, hardware, task_count=wave_tasks, k_tiles=steps,
            buffer_slots=kernel.launch.tiling.pipeline_depth, read_path_name="global_read",
            write_path_name="global_write", resident_ctas_per_unit=1,
            matrix_preparation_source_work=(prepare_per_warp, 1),
            matrix_preparation_warp_instructions=(
                source_slices * prepare_per_warp * kernel.launch.block_size // hardware.parallel_width),
            matrix_preparation_limitations=(
                "marlin_register_fill_group32_scale_reuse_and_branchless_fragment_issue_from_source",
                "marlin_packed_BF16_and_integer_dependency_latency_and_register_prefetch_overlap_unbound",
                "marlin_cp_async_commit_wait_barrier_and_inactive_warp_issue_unbound"))
        # Ordered CTA handoffs for one output are serial. At each edge the
        # successor acquires the predecessor's release then fetches C_tmp
        # before using the accumulated fragment. Price only the dependent
        # hits on the longest chain; the shared L2 volume above accounts
        # for traffic across independent output tiles concurrently.
        chain = max(tile_handoffs.values()) if tile_handoffs else 0
        return dataclasses.replace(inp, support_level="partial",
            execution_time_floor_ns=2 * chain * hardware.l2_latency_ns if chain else None,
            limitations=inp.limitations + (
                "fixed_source_default_provider_W8A16_four_stage_ring",
                "marlin_SM90a_compiled_fragment_issue_then_warp_MMA",
                "marlin_longest_ordered_split_acquire_then_FP32_partial_load",
                "longest_stream_K_stripe_approximates_worker_tail_and_fragment_issue_overlap")), total_bytes
    resident_ctas = _mxfp8_marlin_resident_ctas(kernel, hardware)
    if (kernel.launch.tiling.pipeline_depth != 4
            or resident_ctas != 1 or k_tiles != 80):
        raise NotImplementedError("MXFP8 Marlin source ring is outside its bound domain")
    inp = attach_recurrent_matmul_pipeline(
        inp, hardware, task_count=m_tiles * n_tiles, k_tiles=k_tiles,
        buffer_slots=kernel.launch.tiling.pipeline_depth,
        read_path_name="global_read", write_path_name="global_write",
        resident_ctas_per_unit=resident_ctas)
    floor_ns = _mxfp8_marlin_split_dependency_floor_ns(kernel, hardware)
    inp = dataclasses.replace(inp, execution_time_floor_ns=floor_ns,
        limitations=inp.limitations + (
        "mxfp8_marlin_four_stage_operand_ring_and_one_resident_cta",
        "mxfp8_marlin_split_iteration_issue_and_read_dependency_from_ncu_non_duration_evidence",
        "mxfp8_marlin_scale_mma_overlap_remains_analytical",))
    return inp, total_bytes


def predict_mxfp8_marlin_gemm(kernel: KernelSpec, hardware):
    inp, _ = mxfp8_marlin_resource_input(kernel, hardware)
    return PerformanceFormula(hardware).predict_kernel(inp)


def _contraction_demand(flops):
    return {"compute_tensor": flops, "compute_vector": 0, "compute_reduction": 0,
            "compute_fma": 0, "compute_alu": 0, "compute_sfu": 0}


def roofline_mxfp8_marlin_gemm(kernel: KernelSpec, hardware):
    # W8A16 Marlin expands the weight fragments before its BF16 warp MMA.
    m, n, k, reads, writes = _mxfp8_marlin_operands(kernel)
    return gpu_cache_scope_roofline(kernel, hardware, _contraction_demand(2 * m * n * k), reads, writes)


def block_fp8_gemm_roofline_work(kernel: KernelSpec):
    """Expose source-stage operand roles and conditional wrapper details.

    This is the existing template's FP32-scale storage account. It does not
    assert that a v0.30 ue8m0 packed-scale provider was selected at runtime.
    The BF16-to-FP8 producer is outside the matmul operand payloads. The
    TRTLLM call contains that producer, so its read/write roles are added
    to the whole-call byte ledger. DeepGEMM/einsum receive a separately
    prepared input and must not charge another producer here.
    """
    if kernel.launch.algorithm not in BLOCK_FP8_GEMM_ALGORITHMS:
        raise ValueError(
            f"not a block-FP8 GEMM launch: {kernel.launch.algorithm!r}")
    b, m, n, k = (int(kernel.shape[name]) for name in ("b", "m", "n", "k"))
    kblocks = _ceil_div(k, _BLOCK_K)
    payloads, scales = _block_fp8_matmul_payloads(b, m, n, k)
    wrapper = (None if (kernel.launch.algorithm == DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM
                       or b != 1 or k % _BLOCK_K or kernel.dtype != "bf16")
               else fp8_linear_wrapper_source_program(m, k, n))
    quantizer = None
    quantizer_bytes = 0
    if kernel.launch.algorithm == TRTLLM_SWAP_AB_ALGORITHM:
        quantizer = {"placement": "inside_trtllm_call", "input_dtype": "bf16",
                     "quantized_dtype": "fp8", "scale_dtype": "fp32", "group_size": _BLOCK_K,
                     "bf16_input_read_bytes": 2 * b * m * k,
                     "fp8_output_write_bytes": b * m * k,
                     "scale_output_write_bytes": 4 * b * m * kblocks,
                     "common_fp_multiply_values": b * m * k,
                     "matmul_reads_quantized_output": True,
                     "source_program": trtllm_scale_1x128_source_program(b * m, k),
                     "arithmetic_and_actual_provider_complete": False}
        quantizer_bytes = (quantizer["bf16_input_read_bytes"] + quantizer["fp8_output_write_bytes"]
                           + quantizer["scale_output_write_bytes"])
    return {"mathematical_flops": 2 * b * m * n * k,
            "operand_payload_bytes": payloads, "scale_bytes": scales,
            "activation_quantizer": quantizer,
            "linear_wrapper_source_program": wrapper,
            "flashinfer_workspace_source_program": (None if wrapper is None
                                                    else trtllm_workspace_source_program(m, k, n)),
            "source_substage_order": (["quantize_bf16_and_write_scales", "packed_fp8_matmul"] if quantizer is not None
                                      else ["packed_fp8_matmul"]),
            "logical_bytes": sum(payloads.values()) + sum(scales.values()) + quantizer_bytes,
            "byte_scope": "matmul FP8 A/B, BF16 C, FP32 template scales and in-call TRTLLM quantizer roles; not measured HBM traffic",
            "mathematical_flops_scope": "matrix product only; quantizer common multiplies separate, scale-branch arithmetic and typed conversion incomplete",
            "vllm_0_30_packed_scale_runtime_bound": False}


def roofline_block_fp8_gemm(kernel: KernelSpec, hardware) -> KernelCost:
    """Bound the external contraction and the ordered, source-selected stages."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import block_fp8_prediction_work
    source = block_fp8_prediction_work(kernel, hardware)
    b, m, n, k = source["geometry"]
    flops = 2 * b * m * n * k
    result = gpu_cache_scope_roofline(kernel, hardware, _contraction_demand(flops),
        source["external_read_bytes"], source["main_write_bytes"], tensor_role="compute_tensor_fp8")

    # A persistent CTA covers one output tile at a time. At most one SM
    # per nonempty output tile can issue the FP8 matrix work concurrently.
    tiling = kernel.launch.tiling
    tiles = b * _ceil_div(m, tiling.tile_shape["m"]) * _ceil_div(n, tiling.tile_shape["n"])
    sms = hardware.num_compute_units
    if kernel.launch.grid_size != sms or tiling.split_k != 1:
        raise ValueError("block-FP8 dispatched bound requires its one-CTA-per-SM nonsplit persistent grid")
    tensor_peak = hardware.roofline_tensor_peak_for_role("compute_tensor_fp8")
    rates = hardware.memory_subsystem
    read_peak = rates["roofline_l2_read_peak_bytes_per_s"]
    write_peak = rates["roofline_l2_write_peak_bytes_per_s"]
    # Global FP8 activations/scales produced by the TRTLLM kernel cross
    # L2 on store/load; the two kernels are ordered. The external bound
    # independently supplies any HBM traffic required by the initial state.
    quantizer_s = max(source["quantizer_input_bytes"] / read_peak,
                      source["quantizer_output_bytes"] / write_peak)
    matrix_s = max(flops / (tensor_peak * min(tiles, sms) / sms),
                   source["main_read_bytes"] / read_peak, source["main_write_bytes"] / write_peak)
    return dataclasses.replace(result, dispatched_roofline_s=max(result.t_total_s, quantizer_s + matrix_s))


def is_block_fp8_gemm(kernel: KernelSpec) -> bool:
    return kernel.launch is not None and kernel.launch.algorithm in BLOCK_FP8_GEMM_ALGORITHMS


def block_fp8_source_traffic(kernel: KernelSpec, hardware):
    """Replay source-selected tile payloads/scales in one shared cold L2.

    This is a tile-object LRU approximation, not observed transactions or
    the logical operand sum. Persistent CTA i takes tiles i, i+SMs,...;
    equal K rounds interleave those resident CTAs. No time is an input.
    Dirty outputs retained at return are separate from in-call writeback.
    """
    from astermind.engine.compute.uni3sim.src.kernel.cache_traffic_sim import simulate_lru_trace_stateful_dual_accounted
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import block_fp8_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import block_fp8_source_demands
    if not is_block_fp8_gemm(kernel):
        raise ValueError("FP8 source traffic requires its selected native family")
    work = block_fp8_gemm_roofline_work(kernel)
    b, m, n, k = block_fp8_source_demands(block_fp8_memory_access_program(kernel, hardware))["geometry"]
    tm, tn, tk = (kernel.launch.tiling.tile_shape[name] for name in ("m", "n", "k"))
    sms = hardware.num_compute_units
    if kernel.launch.grid_size != sms or tk != 128:
        raise ValueError("FP8 source traffic requires the persistent SM grid and K128")
    keys, sizes, kinds = [], [], []
    identities = {}

    def access(identity, size, write=False):
        if size <= 0:
            raise ValueError("source traffic object must be nonempty")
        if identity not in identities:
            identities[identity] = len(identities)
        keys.append(identities[identity])
        sizes.append(size)
        kinds.append(int(write))

    mt, nt, kt = _ceil_div(m, tm), _ceil_div(n, tn), _ceil_div(k, tk)
    if work["activation_quantizer"] is not None:
        for batch in range(b):
            for mi in range(mt):
                rows = min(tm, m-mi*tm)
                for ki in range(kt):
                    width = min(tk, k-ki*tk)
                    access(("input", batch, mi, ki), 2*rows*width)
                    access(("A", batch, mi, ki), rows*width, True)
                    access(("As", batch, mi, ki), 4*rows, True)
    total_tiles = b*mt*nt
    for wave in range(_ceil_div(total_tiles, sms)):
        tiles = []
        for sm in range(sms):
            ordinal = wave*sms+sm
            if ordinal >= total_tiles:
                continue
            batch, local = divmod(ordinal, mt*nt)
            mi, ni = divmod(local, nt)
            tiles.append((batch, mi, ni))
        for ki in range(kt):
            width = min(tk, k-ki*tk)
            for batch, mi, ni in tiles:
                rows, columns = min(tm, m-mi*tm), min(tn, n-ni*tn)
                access(("A", batch, mi, ki), rows*width)
                access(("As", batch, mi, ki), 4*rows)
                access(("B", batch, ni, ki), columns*width)
                for scale_group in range(ni*tn//128, _ceil_div(ni*tn+columns, 128)):
                    access(("Bs", batch, scale_group, ki), 4)
        for batch, mi, ni in tiles:
            access(("C", batch, mi, ni), 2*min(tm, m-mi*tm)*min(tn, n-ni*tn), True)
    reads = [kind == 0 for kind in kinds]
    writes = [kind == 1 for kind in kinds]
    capacity = hardware.resource_by_role("l2_cache").size_bytes
    read_requested, read_missed, write_requested, _, dirty_evicted, dirty_retained, _ = (
        simulate_lru_trace_stateful_dual_accounted(keys, sizes, kinds, reads, writes, int(capacity), 0))
    return {"l2_read_bytes":read_requested, "l2_write_bytes":write_requested,
        "hbm_read_bytes":read_missed, "hbm_write_bytes":dirty_evicted,
        "deferred_dirty_writeback_bytes":dirty_retained,
        "cache_capacity_bytes":capacity, "source_accesses":len(keys),
        "basis":"source-selected persistent CTA tile order, FP8/BF16/FP32 payload/scale ABI and shared tile-object LRU",
        "limitations":("standalone_cold_L2_entry_not_cross_call_cache_state",
            "equal_K_round_interleave_and_raster_order_are_analytical_schedule",
            "payload_byte_granularity_no_sector_overfetch",
            "single_call_conditional_component_not_complete_window_HBM_traffic",
            "deferred_dirty_bytes_not_charged_as_in_call_HBM_writes")}
