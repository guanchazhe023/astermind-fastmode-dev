"""Packed GEMM programs built from static GPU implementation families.

Selection is independent of pricing. Each hardware owner supplies its
thread and memory layout. The same wave/traffic objective ranks them all.
"""
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import islice
from math import gcd, lcm
from operator import itemgetter

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import GpuCtaRasterProgram, gemm_raster_fits
from astermind.engine.compute.uni3sim.src.kernel.launch_config.resource_gemm import (
    packed_tile_bytes, partial_reducer, rank_packed_work, strided_partial_reducer)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    UnboundGemmLaunch, bounded_power_of_two, ceil_div, ogs_input_tile, ogs_stage_budget, ogs_warps,
    require_non_negative_integer, require_shape, select_wave_splits, triton_operand_slots,
    triton_uses_wgmma, warp_registers)
from astermind.engine.compute.uni3sim.src.kernel.model_contract import PERSISTENT_OGS_GEMM


@dataclass(frozen=True)
class GpuMatrixTile:
    m: int
    n: int
    k: int
    stages: int
    warps: int
    registers: int
    shared_bytes: int
    raster: GpuCtaRasterProgram
    # Logical cluster axes in output coordinates. For the transposed
    # column-major problem the physical x axis covers output columns.
    cluster_m: int = 1
    cluster_n: int = 1
    # When TMA stores external FP32 partials the output staging area doubles.
    partial_staging_bytes: int = 0
    # A mixed search may bind a different storage program to each layout.
    algorithm: str | None = None
    # Physical MMA shape and integer work units per multiply-accumulate.
    # Equal service per operation needs no device-specific scaling.
    tensor_instruction: tuple[int, int, int] | None = None
    work_per_mac: int = 1
    # Sum the 16-bit operand elements read from shared memory by all
    # consumers for one K position. Independent of multicast delivery.
    operand_elements_per_k: int | None = None
    # Persistent blocks can dedicate warps to loads or a different tile.
    consumer_warps: int | None = None

    def fits_partial_output(self, capacity):
        return self.shared_bytes + self.partial_staging_bytes <= capacity

    def resident_blocks(self, hardware):
        """Upper bound before grid size, compiler temporaries and scheduling."""
        if self.shared_bytes > hardware.max_smem_per_block_bytes:
            return 0
        return min(hardware.max_blocks_per_unit,
                   hardware.max_warps_per_unit // self.warps,
                   hardware.max_threads_per_unit // (self.warps * hardware.parallel_width),
                   hardware.max_regs_per_unit // self.registers,
                   hardware.max_smem_per_unit_bytes // self.shared_bytes)


def matrix_issue_units(peak, rates):
    """Scale reciprocal issue capacities to integers, including the hardware peak.

    All rates use FLOPs per compute unit per cycle. Preserve exact ties
    without invoking a timing model on candidate launches.
    """
    limit = Fraction(str(peak))
    capacities = {key: min(limit, Fraction(str(rate))) for key, rate in rates.items()}
    if limit <= 0 or not capacities or min(capacities.values()) <= 0:
        raise ValueError("matrix issue ranking requires positive capacities")
    scale = lcm(limit.numerator, *(rate.numerator for rate in capacities.values()))
    return (scale // limit.numerator * limit.denominator,
            {key: scale // rate.numerator * rate.denominator for key, rate in capacities.items()})


def _validate_split_k(output_tiles, panels, workers, plane_capacity):
    if any(type(x) is not int for x in (output_tiles, panels, workers, plane_capacity)):
        raise TypeError("split-K dimensions and plane capacity must be integers")
    if min(output_tiles, panels, workers) <= 0 or plane_capacity < 0:
        raise ValueError("split-K requires positive dimensions and nonnegative plane capacity")


def ordered_split_k_work(output_tiles: int, panels: int, workers: int, splits: int, *,
                         panel_work: int, setup_work: int, first_write: int, update: int) -> int:
    """Critical path in work units for slice-major, in-place split-K.

    The first r slices have q+1 panels, the rest q. Block i follows i-U on
    its worker and can only write after i-J, the previous slice of its tile.
    Thus F[i] = max(F[i-U] + body[i], F[i-J]) + write[i], with zero history.
    Both dependency distances are constant. Compute max(F) without a grid.
    """
    sizes = (output_tiles, panels, workers, splits, panel_work, setup_work, first_write, update)
    if any(type(x) is not int for x in sizes):
        raise TypeError("ordered split-K requires integer dimensions and work counts")
    if min(sizes) < 0 or min(output_tiles, workers, splits) < 1 or panels < splits:
        raise ValueError("ordered split-K requires nonempty slices and nonnegative work")

    jobs, units = output_tiles, workers
    q, r = divmod(panels, splits)
    body = setup_work + q * panel_work
    if jobs >= units:
        # Any path takes at most ceil(J/U) blocks in slice zero. A path
        # taking that many is dominated by worker zero. Otherwise the
        # worker reaching J exactly covers at least as many first writes
        # and starts the subsequent slices as early as possible.
        def workload(offset):
            def prefix(slices):
                return (jobs * slices + units - 1 - offset) // units

            return (prefix(splits) * (body + update) + prefix(r) * panel_work
                    + prefix(1) * (first_write - update))

        return max(workload(0), workload(jobs % units))

    # When J < U, moving a worker edge before a write dependency can
    # only lengthen the path. Start at zero, take a worker edges, then
    # all remaining writes. Within either body interval the path value
    # changes by a constant each period of floor(a*U/J).
    period = jobs // gcd(jobs, units)
    last = (jobs * splits - 1) // units
    longer = (jobs * r + units - 1) // units
    peak = 0
    for lo, hi, work in ((0, longer - 1, body + panel_work), (longer, last, body)):
        if (work + update) * jobs >= update * units:
            lo = max(lo, hi - period + 1)
        else:
            hi = min(hi, lo + period - 1)
        for a in range(lo, hi + 1):
            writes = splits - 1 - a * units // jobs
            loops = (a + 1) * body + min(a + 1, longer) * panel_work
            peak = max(peak, loops + first_write + (a + writes) * update)
    return peak


def balanced_worker_load(output_tiles, panels, workers, splits):
    """Blocks and whole panels on worker zero of a slice-major direct grid."""
    base, extra = divmod(panels, splits)
    blocks = (output_tiles * splits + workers - 1) // workers
    return blocks, base * blocks + (output_tiles * extra + workers - 1) // workers


def balanced_split_k_frontier(output_tiles: int, panels: int, workers: int, plane_capacity: int,
                              *, panel_work=(1,)):
    """Yield (slice count, busiest worker's work) in increasing workspace.

    Each slice issues one block per output tile, in slice-major order.
    With P = q*s + r panels and s slices, all blocks have q panels and
    the first r slices have one extra. Both runs start on worker zero, so
    their round-robin maxima coincide. A later count with no improvement
    in work only increases the size and traffic of the partial planes.
    """
    _validate_split_k(output_tiles, panels, workers, plane_capacity)
    if (not panel_work or any(type(x) is not int or x < 1 for x in panel_work)
            or any(a < b for a, b in zip(panel_work, panel_work[1:]))):
        raise ValueError("panel work must be positive and nonincreasing with resident blocks")

    # One slice writes the output directly. Other slices each need at
    # least two whole panels. The first multiple of the worker count
    # at or beyond saturation attains both lower bounds simultaneously.
    period = workers // gcd(output_tiles, workers)
    saturation = (len(panel_work) - 1) * workers // output_tiles + 1
    limit = min(plane_capacity, panels // 2, ceil_div(saturation, period) * period, 65535)
    lower = ceil_div(output_tiles * panels, workers) * panel_work[-1]
    blocks = ceil_div(output_tiles, workers)
    best = blocks * panels * panel_work[min(blocks, len(panel_work)) - 1]
    yield 1, best
    for splits in range(2, limit + 1):
        if best == lower:
            break
        blocks, peak = balanced_worker_load(output_tiles, panels, workers, splits)
        peak *= panel_work[min(blocks, len(panel_work)) - 1]
        if peak < best:
            best = peak
            yield splits, peak


def uniform_split_k_frontier(output_tiles: int, panels: int, workers: int, plane_capacity: int):
    """Yield nondominated (slices, busiest issued panels) for persistent clusters.

    A job is one output cluster in one slice. Every job issues d = ceil(P/s)
    panels, including any zero fill. For fixed d, increasing s only shrinks
    the valid tail, adds partial planes and cannot lower the job count.
    """
    _validate_split_k(output_tiles, panels, workers, plane_capacity)
    best = ceil_div(output_tiles, workers) * panels
    yield 1, best
    lower = ceil_div(output_tiles * panels, workers)
    limit = min(plane_capacity, panels // 2, 65535)
    splits = 2
    while splits <= limit and best > lower:
        per_slice = (panels + splits - 1) // splits
        if panels - (splits - 1) * per_slice >= 2:
            peak = ((output_tiles * splits + workers - 1) // workers) * per_slice
            if peak < best:
                best = peak
                yield splits, peak
        # The next interval starts when ceil(P/s) reaches d-1 or less.
        splits = 1 + (panels - 1) // (per_slice - 1)


def best_first(choices, *, contenders=None):
    """Use a stable minimum, materializing a deferred full order only on demand.

    An optional bounded search must retain the first minimum on ties.
    Without it, callers supply a list that can be sorted in place.
    """
    key = itemgetter(0)
    first = min(choices if contenders is None else contenders, key=key)
    yield first
    if contenders is not None:
        choices = list(choices)
    choices.sort(key=key)
    if choices[0] != first:
        raise ValueError("bounded search disagrees with the full candidate order")
    yield from islice(choices, 1, None)


def _ranked_partitions(layouts, output_elements, preferred=None, *, deferred=None):
    """Retain one record per layout until a caller asks for alternatives."""
    # Group priority precedes split and work. The proposed tile may
    # be absent, so search only the first nonempty group for the winner.
    priority = min(deferred) if deferred else None
    winner = None
    for index, (_, _, panel_work, traffic, partitions, min_panels) in enumerate(layouts):
        if deferred is not None and deferred[index] != priority:
            continue
        # All splits fetch at least the unsplit bytes. The fewest issued
        # panels may require extra planes, so the product is a lower bound.
        if winner is not None and min_panels * panel_work * traffic > winner[0][0]:
            continue
        for splits, panels in partitions:
            if preferred is not None and splits != preferred[index]:
                continue
            rank = rank_packed_work(panels * panel_work, traffic, output_elements, splits)
            if winner is None or rank < winner[0]:
                winner = rank, index, splits
    if winner is None:
        raise NotImplementedError("no implementation tile fits the GPU geometry and resources")
    yield winner

    # Restore all layouts in source order, including those skipped above.
    # Stable sorting on rank alone gives the same first item on ties.
    choices = [(rank_packed_work(panels * work, traffic, output_elements, splits), index, splits)
               for index, (_, _, work, traffic, partitions, _) in enumerate(layouts)
               for splits, panels in partitions]
    if deferred is not None:
        choices.sort(key=lambda v: (deferred[v[1]], v[2] != preferred[v[1]], v[0]))
    elif preferred is None:
        choices.sort(key=itemgetter(0))
    else:
        choices.sort(key=lambda v: (v[2] != preferred[v[1]], v[0]))
    yield from islice(choices, 1, None)


def _operand_scale(hardware, peak_work_per_mac):
    """Integer ratio of peak work units to one 16-bit shared read.

    Two FLOPs per MAC and two bytes per element cancel. Both capacities
    cover the whole device, so the SM count and operating clock cancel too.
    """
    if type(peak_work_per_mac) is not int or peak_work_per_mac <= 0:
        raise ValueError("peak work per MAC must be a positive integer")
    tensor = Fraction(str(hardware.resource_by_role("compute_tensor").capacity))
    shared = Fraction(str(hardware.resource_by_role("smem").capacity))
    if tensor <= 0 or shared <= 0:
        raise ValueError("operand ranking requires positive Tensor and shared capacities")
    ratio = peak_work_per_mac * tensor / shared
    return ratio.numerator, ratio.denominator


def _panel_work(tile, scale, *, issue=None):
    compute = tile.m * tile.n * (tile.work_per_mac if issue is None else issue)
    if scale is None:
        return tile.k * compute
    reads = tile.operand_elements_per_k
    if type(reads) is not int or reads < tile.m + tile.n:
        raise ValueError("operand ranking requires the shared reads of both operands")
    numerator, denominator = scale
    # Assume overlap. A measured issue limit can include the operand
    # service, so summing the two would double-count that service.
    return tile.k * max(compute * denominator, reads * numerator)


def _merge_panel_work(left, right):
    """For each block count keep the cheaper legal layout of the same launch."""
    if len(left) < len(right):
        left, right = right, left
    return tuple(min(a, b) for a, b in zip(left, right + right[-1:] * (len(left) - len(right))))


def _direct_axes(n_tiles, m_tiles):
    """SM90 Heuristic with unit clusters and no swizzle, on a direct grid.

    A row-major problem advances the shorter tile axis first, N on a tie.
    Retain the other valid launch after it. X advances fastest in both.
    """
    for fast_m in (m_tiles < n_tiles, m_tiles >= n_tiles):
        x, y = (m_tiles, n_tiles) if fast_m else (n_tiles, m_tiles)
        if x < 2**31 and y < 2**16:
            yield x, y, "cutlass_n_group" if fast_m else "none"
        if m_tiles == n_tiles == 1:
            break


def even_swizzled_launches(launches):
    """Group the minor axis without padding either logical tile extent."""
    for calls in launches:
        main = calls[0]
        if main.execution_variant == "gemv" or main.tiling.split_k > 1:
            yield calls
            continue
        raster = main.source_program
        if (len(calls) != 1 or main.cluster is not None or not isinstance(raster, GpuCtaRasterProgram)
                or raster.convention not in ("none", "cutlass_n_group") or raster.log_group):
            raise ValueError("swizzling requires an ungrouped direct matrix grid")
        # A unit cluster in the SM90 scheduler visits the minor-axis
        # offset first, then the major axis, then the next minor band.
        x, y, _ = main.grid
        convention = "cutlass_m_group" if raster.convention == "none" else "cutlass_n_group"
        for log in raster.even_swizzle_logs(x, y):
            group = 1 << log
            if x * group >= 2**31:
                continue
            program = replace(raster, convention=convention, log_group=log)
            yield (replace(main, grid=(x * group, y // group, 1), source_program=program),)
        yield calls


def grouped_row_launches(launches):
    """Change only the tile map of each direct matrix producer, in rank order."""
    for main, *tail in launches:
        if main.execution_variant == "gemv":
            if main.algorithm != "resource_wave_dot" or tail or main.source_program is not None:
                raise ValueError("unexpected vector launch in grouped row search")
            yield (main,)
            continue
        raster = main.source_program
        if (main.execution_variant != "gemm" or main.cluster is not None
                or not isinstance(raster, GpuCtaRasterProgram) or raster.convention != "none"):
            raise ValueError("row grouping requires a direct horizontal grid")
        program = replace(raster, convention="inductor_m_group", log_group=3)
        yield (replace(main, source_program=program), *tail)


def _grid_rows(rows, n):
    """Dense OGS make_default_opt_flags_amd outside CDNA4, without routing."""
    return 128 if rows >= 512 and n >= 2048 else bounded_power_of_two(rows, 32, 64)


def _grid_columns(rows, n, tile_m, units):
    """OGS compute_block_nk for a single device-wide scheduling domain."""
    if n <= 128 and n & (n - 1) == 0:
        return n
    return bounded_power_of_two(ceil_div(rows, tile_m) * n // units, 32, 256)


def _prefer_tile(layouts, output_elements, preferred, shape):
    """Move one exact tile proposal to the front without expanding the search."""
    indices = [i for i, (tile, _, _, _, _, _) in enumerate(layouts) if (tile.m, tile.n, tile.k) == shape]
    original = _ranked_partitions(layouts, output_elements, preferred)
    if not indices:
        yield from original
        return
    rank, pos, split = next(_ranked_partitions(
        [layouts[i] for i in indices], output_elements, [preferred[i] for i in indices]))
    proposal = rank, indices[pos], split
    yield proposal
    for item in original:
        if item != proposal:
            yield item


def _ogs_splits(jobs, workers, panels):
    # opt_flags_nvidia.compute_split_k budgets one full grid per slice
    # and four K panels on average. Uniform slices can have a shorter tail.
    return max(1, min(workers // jobs, panels // 4))


def _whole_grid_splits(jobs, workers, panels, partitions):
    """Project the Triton OGS dense split limit onto a legal frontier."""
    cap = _ogs_splits(jobs, workers, panels)
    return next(s for s, _ in reversed(partitions) if s <= cap)


def _matrix_parameters(splits):
    return dict(compulsory_traffic=0, weight_tile_rows=0, mte2_tile_bytes=0, aiv_mixed=0,
                n_major_traffic=0, split_k_partial_bytes_per_element=4 if splits > 1 else 0,
                split_k_partial_dram_bytes_per_element=0)


def _matches_ogs_consumers(tile, width):
    """Compare the threads sharing a tile with the unscaled OGS warp proposal."""
    if tile.raster.is_cluster_grouped:
        warps = tile.consumer_warps
        if type(warps) is not int or not 1 <= warps <= tile.warps:
            raise ValueError("a clustered tile requires its active consumer warp count")
    else:
        warps = tile.warps
    return warps * width == 32 * ogs_warps(tile.m, tile.n)


def _ogs_algorithm(rows, n, k, tile, splits, *, mma_v3, workers):
    """Return the operand-load specialization, or reject an unmodeled address range."""
    bm, bn, bk = tile
    mt, nt = ceil_div(rows, bm), ceil_div(n, bn)
    # Match the key widths of simulate_gemm_tile_program_window. The
    # unscaled input strides and flat program IDs remain signed int32.
    if (not gemm_raster_fits(mt, nt, ceil_div(k, bk), splits)
            or max(mt * bm * k, nt * bn * k) >= 2**31):
        raise UnboundGemmLaunch("dense OGS exceeds the raster or signed int32 input range")
    if workers is not None:
        if (not mma_v3 or (bn, bk) != (256, 64) or n % 8 or splits != 1
                or not 0 < 2 * workers <= mt * nt or mt * nt + workers >= 2**31):
            raise UnboundGemmLaunch("persistent OGS requires two waves of aligned N256 K64 tiles on Hopper")
        return PERSISTENT_OGS_GEMM
    if not (rows % bm or n % bn):
        if rows * n * splits >= 2**31:
            raise UnboundGemmLaunch("dense OGS requires signed int32 offsets")
        return "triton_dense_ogs"

    # Controlled variant of _matmul_ogs. Drop the modulo operations and
    # predicate the two loads by row and column. As in should_upcast_indices,
    # promote offsets when the last element of Y exceeds INT32_MAX.
    if n % 8 or rows * n * splits >= 2**63:
        raise UnboundGemmLaunch("masked OGS requires aligned output rows and signed int64 offsets")
    warps = ogs_warps(bm, bn)
    # For register-fed MMA, reserve half the 255 registers for inputs,
    # masks and addresses. Above this share only the row predicate is
    # supported. SM80 dual-predicate builds spilled on these large tiles.
    if (not triton_uses_wgmma(bm, bn, bk, warps, mma_v3=mma_v3)
            and 2 * bm * bn > 255 * 32 * warps):
        if n % bn:
            raise UnboundGemmLaunch("row-masked OGS requires whole column tiles")
        return "triton_row_masked_ogs"
    return "triton_masked_ogs"


def _ogs_main(rows, n, k, dtype, tile, splits, slots, *, mma_v3, workers):
    bm, bn, bk = tile
    if k % bk or not 1 <= slots <= 4 or not 1 <= splits <= max(1, k // bk // 4):
        raise ValueError("OGS requires whole K panels, valid operand slots and K slices")
    algorithm = _ogs_algorithm(rows, n, k, tile, splits, mma_v3=mma_v3, workers=workers)
    convention = "ogs_m_group" if workers is None else "ogs_persistent"
    raster = GpuCtaRasterProgram(convention, 3, False, splits, dense_operand_dtype=dtype,
                                 long_first_split_k_tiles=splits > 1)
    parameters = _matrix_parameters(splits)
    if workers is None:
        grid = raster.grid(ceil_div(rows, bm), ceil_div(n, bn))
    else:
        grid = (workers, 1, 1)
        parameters["operand_transport_tma"] = 1
    return LaunchConfig(algorithm, grid, (32 * ogs_warps(bm, bn), 1, 1),
        tiling=TilingSpec(tile_shape=dict(m=bm, n=bn, k=bk), pipeline_depth=slots, split_k=splits),
        parameters=parameters, execution_variant="gemm", source_program=raster)


def validate_ogs_main(launch, shape, dtype, *, mma_v3):
    """Validate storage and raster here. Device limits determine splits and slots at binding."""
    rows, n, k = shape["b"] * shape["m"], shape["n"], shape["k"]
    tile = ogs_input_tile(rows, n, k)
    t = launch.tiling
    workers = launch.grid[0] if launch.algorithm == PERSISTENT_OGS_GEMM else None
    if (t is None or t.split_k is None or t.pipeline_depth is None
            or launch != _ogs_main(rows, n, k, dtype, tile, t.split_k, t.pipeline_depth,
                                   mma_v3=mma_v3, workers=workers)):
        raise ValueError("OGS requires its dense tile, one-dimensional grid and FP32 plane contract")


def ogs_dense_candidates(rows, n, k, dtype, hardware, workspace, *, mma_v3, masked=False,
                         auto=False, constrain_workspace=False):
    """Dense single-expert OGS with optional vLLM 0.30.0 host constraints.

    The unmodified host proposal requires all its scratch. The constrained
    policy sets is_persistent and split_k before allocating any tensors.
    Keep its smaller direct-grid choices lazy, for coverage diagnostics only.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.resource_gemm import _ogs_row_reducer

    require_shape(dict(rows=rows, n=n, k=k), ("rows", "n", "k"))
    require_non_negative_integer(dict(workspace=workspace), "workspace")
    if any(type(flag) is not bool for flag in (masked, mma_v3, auto, constrain_workspace)):
        raise TypeError("OGS load and MMA options must be boolean")
    if constrain_workspace and not auto:
        raise ValueError("OGS workspace constraints require automatic selection")
    if auto and not masked:
        raise ValueError("automatic OGS requires masked tails on direct grids")
    if dtype not in ("bf16", "fp16"):
        raise NotImplementedError("dense OGS requires homogeneous 16-bit operands")
    tile = ogs_input_tile(rows, n, k)
    bm, bn, bk = tile
    if not masked and (rows % bm or n % bn or k % bk):
        raise NotImplementedError("dense OGS requires whole tiles to exclude wrapped reads and masked K")
    if k % bk:
        raise NotImplementedError("masked OGS requires whole K panels")
    jobs = ceil_div(rows, bm) * ceil_div(n, bn)
    # Each 16-bit row is aligned to 16 bytes. Persistent programs use
    # one CTA per SM, with the original grid-stride loop over output jobs.
    units = hardware.num_compute_units
    persistent = auto and mma_v3 and jobs >= 2 * units
    if persistent and workspace < 128 * units:
        if not constrain_workspace:
            raise NotImplementedError("persistent OGS requires output descriptor workspace")
        persistent = False
    workers = units if persistent else None
    splits = 1 if persistent else _ogs_splits(jobs, units, k // bk)
    # init_allocation uses [split_k, 1, rows, n] FP32 scratch for
    # every split producer. A single slice writes the final output.
    plane_capacity = workspace // (4 * rows * n)
    if constrain_workspace:
        splits = min(splits, max(1, plane_capacity))
    elif splits > 1 and splits > plane_capacity:
        raise NotImplementedError("dense OGS requires workspace for every FP32 plane")
    warps = ogs_warps(bm, bn)
    stages, panel_bytes = ogs_stage_budget(bm, bn, bk, hardware, persistent=persistent)
    slots = triton_operand_slots(bm, bn, bk, warps, stages, mma_v3=mma_v3)
    shared = slots * panel_bytes + (2 * bm * bn if persistent else 0)
    if (hardware.parallel_width != 32 or hardware.max_blocks_per_unit < 1
            or stages < 2 or shared > hardware.max_smem_per_unit_bytes
            or warps > hardware.max_warps_per_unit or warps * 32 > hardware.max_threads_per_unit
            or warps * warp_registers(hardware, 32 * 255) > hardware.max_regs_per_unit):
        raise NotImplementedError("dense OGS requires space for a complete CUDA block")
    for count in range(splits, 0, -1) if constrain_workspace else (splits,):
        try:
            main = _ogs_main(rows, n, k, dtype, tile, count, slots, mma_v3=mma_v3, workers=workers)
        except UnboundGemmLaunch as exc:
            raise NotImplementedError(str(exc)) from exc
        if count == 1:
            yield (main,)
        else:
            yield main, _ogs_row_reducer(rows, n, hardware.parallel_width)


def ogs_wave_count(rows):
    """vLLM 0.30.0 make_default_opt_flags_amd on a dense wave64 matrix."""
    return 2 if rows <= 16 else 8


def validate_wave_options(*, balanced_split_k, uniform_split_k, wave_splits, distinct_lengths,
                          panel_budget=False, whole_grid=False, ogs_tile=False, ogs_consumers=False,
                          grid_columns=False, grid_shape=False, ogs_waves=False):
    options = (balanced_split_k, uniform_split_k, wave_splits, distinct_lengths,
               panel_budget, whole_grid, ogs_tile, ogs_consumers, grid_columns, grid_shape, ogs_waves)
    if any(type(v) is not bool for v in options):
        raise TypeError("split-K options must be boolean")
    if balanced_split_k and uniform_split_k:
        raise ValueError("balanced and uniform split-K are mutually exclusive")
    if ogs_tile and not whole_grid:
        raise ValueError("OGS tiles require whole grid selection")
    if ogs_consumers and (not whole_grid or ogs_tile or grid_columns or grid_shape):
        raise ValueError("OGS consumers require whole grid selection without tile overrides")
    if ogs_waves and (not whole_grid or not balanced_split_k or ogs_tile or ogs_consumers
                      or grid_columns or grid_shape):
        raise ValueError("OGS waves require a balanced whole grid without other tile overrides")
    if grid_shape and grid_columns:
        raise ValueError("choose only one grid tile proposal")
    if (grid_columns or grid_shape) and (not whole_grid or ogs_tile):
        raise ValueError("grid columns require whole grid selection without a tile override")
    if whole_grid and wave_splits:
        raise ValueError("whole grid and wave selection are mutually exclusive")
    if panel_budget and not wave_splits:
        raise ValueError("panel budget requires wave selection")
    if not distinct_lengths and not (wave_splits and balanced_split_k):
        raise ValueError("equal longest slices require balanced wave selection")
    if (wave_splits or whole_grid) and not (balanced_split_k or uniform_split_k):
        raise ValueError("split selection requires a whole-panel split frontier")


def complete_cluster_slots(units, cluster_size, units_per_partition):
    """Count whole clusters, keeping a partial final partition separate."""
    if units_per_partition is None:
        return units // cluster_size
    full, remaining = divmod(units, units_per_partition)
    return full * (units_per_partition // cluster_size) + remaining // cluster_size


def ranked_gpu_launches(rows, n, k, hardware, workspace, algorithm, tiles, *,
                        balanced_split_k=False, uniform_split_k=False, units_per_partition=None,
                        strided_reduction=False, input_line=False, operand_peak_unit=None,
                        resident_issue=None, short_axis=False, wave_splits=False,
                        distinct_lengths=True, panel_budget=False, whole_grid=False, ogs_tile=False,
                        multicast_after_wave=False, grid_columns=False, grid_shape=False, ogs_consumers=False,
                        ogs_waves=False):
    """Rank complete launches. The default enumerates equal first-wave slices.

    Optional searches retain only nondominated splits per layout. Direct
    grids balance slice lengths. Persistent clusters use uniform K loops.
    A partition limit packs whole clusters separately in each full
    partition and in the remaining compute units.
    """
    validate_wave_options(balanced_split_k=balanced_split_k, uniform_split_k=uniform_split_k,
                          wave_splits=wave_splits, distinct_lengths=distinct_lengths,
                          panel_budget=panel_budget, whole_grid=whole_grid, ogs_tile=ogs_tile,
                          grid_columns=grid_columns, grid_shape=grid_shape, ogs_consumers=ogs_consumers,
                          ogs_waves=ogs_waves)
    if ogs_waves and hardware.parallel_width != 64:
        raise ValueError("OGS waves require wave64")
    if any(type(v) is not bool for v in (strided_reduction, input_line, short_axis, multicast_after_wave)):
        raise TypeError("split-K options must be boolean")
    if multicast_after_wave and (not uniform_split_k or not whole_grid or ogs_tile or ogs_consumers
                                 or grid_columns or grid_shape):
        raise ValueError("conditional multicast requires whole-grid cluster ranking without a tile override")
    if short_axis and not balanced_split_k:
        raise ValueError("short axis requires a balanced direct grid")
    if input_line and not strided_reduction:
        raise ValueError("input-line reduction needs the row-strided program")
    if resident_issue is not None and (not balanced_split_k or operand_peak_unit is None):
        raise ValueError("resident issue requires balanced splits and operand ranking")
    if units_per_partition is not None:
        if type(units_per_partition) is not int:
            raise TypeError("units per partition must be an integer")
        if units_per_partition <= 0:
            raise ValueError("units per partition must be positive")
    scale = None if operand_peak_unit is None else _operand_scale(hardware, operand_peak_unit)
    capacity = min(hardware.max_smem_per_block_bytes, hardware.max_smem_per_unit_bytes)
    width = hardware.parallel_width
    layouts = []
    raster_excluded = False
    positions = {}
    output_elements = rows * n
    planes = workspace // (4 * output_elements)
    frontiers = {}
    preferred = [] if wave_splits or whole_grid else None
    proposals = {}
    partition = balanced_split_k_frontier if balanced_split_k else uniform_split_k_frontier
    for tile in tiles:
        if type(tile.work_per_mac) is not int or tile.work_per_mac < 1:
            raise ValueError("work per multiply-accumulate must be a positive integer")
        if tile.tensor_instruction is not None:
            if (not isinstance(tile.tensor_instruction, tuple) or len(tile.tensor_instruction) != 3
                    or any(type(x) is not int or x < 1 for x in tile.tensor_instruction)):
                raise ValueError("tensor instruction requires three positive integer dimensions")
        if units_per_partition is not None and not tile.raster.is_cluster_grouped:
            raise ValueError("partitioned capacity requires a cluster raster")
        if uniform_split_k and (not tile.raster.is_cluster_grouped or tile.raster.k_slices != 1):
            raise ValueError("uniform split-K requires an unsplit cluster raster")
        if balanced_split_k and (tile.raster.convention != "none" or tile.raster.k_slices != 1
                                 or (tile.cluster_m, tile.cluster_n) != (1, 1)):
            raise ValueError("balanced split-K requires an unsplit direct grid without clusters")
        if (tile.stages < 2 or tile.shared_bytes > capacity or tile.registers > hardware.max_regs_per_unit
                or hardware.max_blocks_per_unit < 1 or tile.warps > hardware.max_warps_per_unit
                or tile.warps * width > hardware.max_threads_per_unit or k % tile.k):
            continue
        # Different warp layouts can expose the same launch. Keep its
        # original position and storage program. When ranking operand
        # work, compare all admitted decompositions of that program.
        key = (tile.m, tile.n, tile.k, tile.stages, tile.warps,
               tile.cluster_m, tile.cluster_n, tile.raster, tile.tensor_instruction)
        if resident_issue is None:
            panel_work = _panel_work(tile, scale)
        else:
            demand = resident_issue(tile)
            if (not demand or any(type(x) is not int or x < 1 for x in demand)
                    or any(a < b for a, b in zip(demand, demand[1:]))):
                raise ValueError("resident issue requires positive nonincreasing integer work per MAC")
            panel_work = tuple(_panel_work(tile, scale, issue=x) for x in demand)
        if key in positions:
            if scale is not None:
                index = positions[key]
                prior, geometry, work, traffic, jobs, workers = layouts[index]
                if (tile.algorithm == prior.algorithm
                        and tile.fits_partial_output(capacity) == prior.fits_partial_output(capacity)):
                    if resident_issue is not None:
                        panel_work = _merge_panel_work(work, panel_work)
                        layouts[index] = prior, geometry, panel_work, traffic, jobs, workers
                    elif panel_work < work:
                        layouts[index] = tile, geometry, panel_work, traffic, jobs, workers
            continue
        cm, cn = tile.cluster_m, tile.cluster_n
        cluster_size = cm * cn
        workers = complete_cluster_slots(hardware.num_compute_units, cluster_size, units_per_partition)
        if not workers:
            continue
        mt, nt = ceil_div(rows, tile.m * cm), ceil_div(n, tile.n * cn)
        if not gemm_raster_fits(mt, nt, k // tile.k, 1):
            raster_excluded = True
            continue
        jobs = mt * nt
        if tile.raster.is_cluster_grouped:
            # CUTLASS PersistentTileSchedulerSm90, heuristic raster,
            # no extra swizzle. Grid is sized in whole clusters.
            along_m = tile.raster.convention == "cluster_m_group"
            cx, cy = tile.raster.physical_xy(cm, cn)
            along_x = along_m == (tile.raster.cluster_x_axis == "m")
            geometry = cx, cy, along_x, jobs, workers
        elif short_axis:
            geometry = tuple(_direct_axes(nt, mt))
            if not geometry:
                continue
        else:
            x, y, _ = tile.raster.grid(mt, nt)
            if x >= 2**31 or y >= 2**16:
                continue
            geometry = x, y
        traffic = packed_tile_bytes(rows, n, k, mt, nt)
        positions[key] = len(layouts)
        layouts.append((tile, geometry, panel_work, traffic, jobs, workers))

    if not layouts and raster_excluded:
        raise NotImplementedError("no implementation tile fits the GEMM raster key or schedule encoding")
    for index, (tile, geometry, panel_work, traffic, jobs, workers) in enumerate(layouts):
        panels = k // tile.k
        if balanced_split_k or uniform_split_k:
            # Share the split frontier within this request. With variable
            # issue demand, the frontier already contains total work.
            curve = None if resident_issue is None else panel_work
            counts = jobs, panels, workers, curve
            if counts not in frontiers:
                kwargs = {} if curve is None else dict(panel_work=curve)
                frontiers[counts] = tuple(partition(jobs, panels, workers, planes, **kwargs))
                if whole_grid:
                    proposals[counts] = _whole_grid_splits(jobs, workers, panels, frontiers[counts])
                elif wave_splits:
                    # Transfer only the split choice. A slot is a worker
                    # on direct grids and a whole cluster on persistent grids.
                    limit = min(128, workers)
                    proposals[counts] = select_wave_splits(
                        jobs, workers, panels, (s for s, _ in frontiers[counts] if s <= limit),
                        distinct_lengths=distinct_lengths, panel_budget=panel_budget)
            partitions = frontiers[counts]
            if curve is not None:
                panel_work = 1
        else:
            limit = min(ceil_div(workers, jobs), panels // 2, planes)
            partitions = tuple((s, ceil_div(jobs * s, workers) * (panels // s))
                               for s in range(1, max(1, limit) + 1) if panels % s == 0)
        if not tile.fits_partial_output(capacity):
            partitions = partitions[:1]
        if preferred is not None:
            preferred.append(1 if len(partitions) == 1 else proposals[counts])
        # Only the two frontiers guarantee decreasing work in source order.
        min_panels = (partitions[-1][1] if balanced_split_k or uniform_split_k
                      else min(count for _, count in partitions))
        layouts[index] = tile, geometry, panel_work, traffic, partitions, min_panels
    reducer = None
    if multicast_after_wave:
        # DeepGEMM SM90 counts logical output blocks before cluster padding
        # or K splitting. Keep single-wave multicast layouts for inspection.
        deferred = [t.cluster_m * t.cluster_n > 1
                    and ceil_div(rows, t.m) * ceil_div(n, t.n) <= hardware.num_compute_units
                    for t, *_ in layouts]
        ranked = _ranked_partitions(layouts, output_elements, preferred, deferred=deferred)
    elif ogs_waves:
        target = ogs_wave_count(rows)
        deferred = [t.warps != target for t, *_ in layouts]
        ranked = _ranked_partitions(layouts, output_elements, preferred, deferred=deferred)
    elif ogs_consumers:
        deferred = [not _matches_ogs_consumers(t, width) for t, *_ in layouts]
        ranked = _ranked_partitions(layouts, output_elements, preferred, deferred=deferred)
    elif grid_columns or grid_shape:
        # Each tile height has its own width for a single scheduling
        # domain. Only promote the proposed height within width matches.
        units = hardware.num_compute_units
        target = _grid_rows(rows, n) if grid_shape else None
        groups = [2 if t.n != _grid_columns(rows, n, t.m, units)
                  else int(target is not None and t.m != target) for t, *_ in layouts]
        ranked = _ranked_partitions(layouts, output_elements, preferred, deferred=groups)
    elif ogs_tile:
        ranked = _prefer_tile(layouts, output_elements, preferred, ogs_input_tile(rows, n, k))
    else:
        ranked = _ranked_partitions(layouts, output_elements, preferred)
    for _, index, splits in ranked:
        tile, geometry = layouts[index][:2]
        params = _matrix_parameters(splits)
        if tile.tensor_instruction is not None:
            im, inn, ik = tile.tensor_instruction
            params.update(tensor_instruction_m=im, tensor_instruction_n=inn, tensor_instruction_k=ik)
        cluster = None
        if tile.raster.is_cluster_grouped:
            cx, cy, along_x, jobs, workers = geometry
            active = min(jobs * splits, workers)
            grid = (active * cx, cy, 1) if along_x else (cx, active * cy, 1)
            cluster = (cx, cy, 1)
            params.update(operand_transport_tma=1, cluster_output_m_tiles=tile.cluster_m,
                          cluster_output_n_tiles=tile.cluster_n)
        elif short_axis:
            grid = (*geometry[0][:2], splits)
        else:
            grid = (*geometry, splits)
        raster = replace(tile.raster, convention=geometry[0][2] if short_axis else tile.raster.convention,
                         k_slices=splits,
                         long_first_split_k_tiles=balanced_split_k and splits > 1,
                         uniform_split_k_tiles=cluster is not None and splits > 1)
        identity = algorithm if tile.algorithm is None else tile.algorithm
        main = LaunchConfig(identity, grid, (tile.warps * width, 1, 1),
            tiling=TilingSpec(tile_shape=dict(m=tile.m, n=tile.n, k=tile.k),
                              pipeline_depth=tile.stages, split_k=splits),
            cluster=cluster, parameters=params, execution_variant="gemm", source_program=raster)
        if splits > 1 and reducer is None:
            reducer = (strided_partial_reducer(rows, n, hardware, input_line=input_line)
                       if strided_reduction
                       else partial_reducer(rows, n, width))
        tail = (reducer,) if splits > 1 else ()
        yield (main, *tail)
        if short_axis and len(geometry) == 2:
            x, y, convention = geometry[1]
            yield (replace(main, grid=(x, y, splits), source_program=replace(raster, convention=convention)), *tail)
