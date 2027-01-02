"""A resource-constrained reference program for packed 16-bit A @ B.T.

The search space describes constructible schedules, not a vendor algorithm
catalog. Selection uses integer work and byte counts only. No cost model,
profiler fields, or saved launch identities participate.
"""

from math import gcd

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import GpuCtaRasterProgram, gemm_raster_fits
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import ceil_div


def tile_rank(rows, n, k, tm, tn, busiest, splits, cluster_m=1, cluster_n=1):
    """Equal-length slices on the worker with the most output tiles."""
    return rank_issued_k(rows, n, k, tm, tn, busiest * (k // splits), splits, cluster_m, cluster_n)


def rank_issued_k(rows, n, k, tm, tn, busiest_k, splits, cluster_m=1, cluster_n=1):
    """Rank a tile from its dimensions and valid K work."""
    mt, nt = ceil_div(rows, tm * cluster_m), ceil_div(n, tn * cluster_n)
    traffic = packed_tile_bytes(rows, n, k, mt, nt)
    return rank_packed_work(busiest_k * tm * tn, traffic, rows * n, splits)


def packed_tile_bytes(rows, n, k, m_groups, n_groups):
    """Input panels fetched once per multicast group, plus the final output."""
    return 2 * (k * (rows * n_groups + n * m_groups) + rows * n)


def rank_packed_work(work, traffic, output_elements, splits):
    """Minimize the product of padded work and operand traffic inflation.

    For fixed inputs the useful FLOPs, worker count and compulsory bytes
    cancel. Count K iterations on the busiest worker, masked load extents
    on all workers and both passes over any FP32 partials. Cluster peers
    fetch each common input panel once via multicast. Prefer no extra
    launch when the products tie. This ranks utilization and reuse without
    assigning time or predicting cache hits.
    """
    if splits > 1:
        traffic += 2 * 4 * splits * output_elements
    return work * traffic, splits, traffic


def _gpu_tile(rows, n, k, hardware, workspace):
    # Four cooperating warps/waves in a 2 x 2 array. Each owns a rectangle
    # built by doubling a 16 x 16 fragment up to four fragments per axis.
    # Two m16n8k16 instructions on NVIDIA or one 16x16x16 on C500 cover
    # the basic fragment. Accumulate in FP32, stage two 16-bit panels.
    units = hardware.num_compute_units
    granule = hardware.register_allocation_unit_per_warp
    candidates = []
    for tm in (32, 64, 128):
        for tn in (32, 64, 128):
            # FP32 accumulators and one packed K16 operand pair per warp.
            # A necessary bound only: compiled temporary registers are unknown.
            regs = tm * tn // 4 + (tm + tn) * 16 // 4
            if 4 * ceil_div(regs, granule) * granule > hardware.max_regs_per_unit:
                continue
            # Up to four consecutive K16 instructions per rectangular panel.
            tk = gcd(k, 64)
            smem = min(hardware.max_smem_per_block_bytes, hardware.max_smem_per_unit_bytes)
            while tk >= 16 and 2 * 2 * (tm + tn) * tk > smem:
                tk //= 2
            if tk < 16:
                continue
            mt, nt = ceil_div(rows, tm), ceil_div(n, tn)
            if mt >= 2**16 or not gemm_raster_fits(mt, nt, k // tk, 1):
                continue
            jobs = mt * nt
            # Only subdivide a short first wave. Use equal, whole panels
            # and keep two panels per slice for the ping-pong loop.
            limit = min(ceil_div(units, jobs), k // (2 * tk), workspace // (4 * rows * n))
            for splits in range(1, max(1, limit) + 1):
                if k % (splits * tk):
                    continue
                busiest = ceil_div(jobs * splits, units)
                rank = tile_rank(rows, n, k, tm, tn, busiest, splits)
                candidates.append((rank, tm, tn, tk, splits))
    if not candidates:
        raise NotImplementedError("no K16 tile fits the GPU grid, raster key, register and shared memory bounds")
    return min(candidates)[1:]


def gpu_gemm_launches(rows, n, k, dtype, hardware, workspace, *, vector):
    """Return a SIMT row reduction or a tiled GPU program with optional reduction."""
    width = hardware.parallel_width
    warps = 1 if rows == 1 else 4
    if (hardware.max_warps_per_unit < warps or hardware.max_threads_per_unit < warps * width
            or hardware.max_blocks_per_unit < 1 or hardware.max_regs_per_unit < warps * width):
        raise NotImplementedError("GPU cannot admit a complete workgroup")
    params = dict(compulsory_traffic=0, weight_tile_rows=0, mte2_tile_bytes=0,
                  aiv_mixed=0, n_major_traffic=0, split_k_partial_bytes_per_element=0,
                  split_k_partial_dram_bytes_per_element=0)
    if rows == 1:
        if k % width:
            raise NotImplementedError("SIMT dot product requires whole warp strips")
        if n >= 2**31:
            raise NotImplementedError("GEMV output exceeds the grid limit")
        # One warp per contiguous dot product, no inter-block partials.
        return (LaunchConfig(vector, (n, 1, 1), (width, 1, 1),
            tiling=TilingSpec(tile_shape=dict(m=1, n=1, k=width), split_k=1),
            parameters=params, execution_variant="gemv"),)
    tm, tn, tk, splits = _gpu_tile(rows, n, k, hardware, workspace)
    raster = GpuCtaRasterProgram("none", 0, False, splits, dense_operand_dtype=dtype)
    if splits > 1:
        params["split_k_partial_bytes_per_element"] = 4
    main = LaunchConfig("resource_gpu_tiled", raster.grid(ceil_div(rows, tm), ceil_div(n, tn)),
        (warps * width, 1, 1), tiling=TilingSpec(tile_shape=dict(m=tm, n=tn, k=tk),
        pipeline_depth=2, split_k=splits), parameters=params, execution_variant="gemm",
        source_program=raster)
    if splits == 1:
        return (main,)
    # One thread reduces all planes at one output coordinate. The producer
    # and consumer share a logical scratch buffer, with no forced HBM flush.
    return main, partial_reducer(rows, n, width)


def _plane_reducer(algorithm, grid, block, *, plane_bytes=4):
    return LaunchConfig(algorithm, grid, block,
        parameters=dict(split_k_partial_bytes_per_element=plane_bytes,
                        split_k_partial_dram_bytes_per_element=0),
        execution_variant="gemm_reduce")


def partial_reducer(rows, n, width):
    """Four warps, one thread per coordinate across all FP32 planes."""
    return _plane_reducer("resource_fp32_reduce",
                          (ceil_div(rows * n, 4 * width), 1, 1), (4 * width, 1, 1))


def strided_worker_load(rows, columns, warps, grid_y, workers):
    """Busiest worker's live warp rows under round-robin block assignment.

    Blocks revisit their rows every grid_y * warps rows. Complete rounds,
    the last complete row groups and the last partial group form prefixes
    starting at block zero. Each prefix reaches its maximum on worker zero.
    """
    rounds, tail = divmod(rows, grid_y * warps)
    groups, partial = divmod(tail, warps)
    full_blocks = (columns * grid_y + workers - 1) // workers
    short_prefix = (columns * groups + workers - 1) // workers
    long_prefix = (columns * (groups + 1) + workers - 1) // workers
    return rounds * warps * full_blocks + (warps - partial) * short_prefix + partial * long_prefix


def _strided_block_warps(width):
    if width == 32:
        return (1, 2, 4, 8, 16, 32)
    if width == 64:
        return (1, 2, 4, 8)
    raise NotImplementedError("row-strided reduction requires warp32 or wave64")


def _strided_reducer_launch(width, warps, grid_x, grid_y, input_line, *, output_planes=False):
    block = (width, warps, 1) if width == 32 else (width * warps, 1, 1)
    if output_planes:
        # The same 32 columns occupy 64 bytes with FP16 or BF16 partials.
        return _plane_reducer("sm80_strided_output_reduce", (grid_x, grid_y, 1), block, plane_bytes=2)
    algorithm = "input_line_fp32_reduce" if input_line else "strided_fp32_reduce"
    return _plane_reducer(algorithm, (grid_x, grid_y, 1), block)


def _ogs_row_reducer(rows, n, width):
    """Dense _reduce_grouped, one warp or wave walks a row in 512-column steps."""
    # Row and plane strides are uint64. The grid and column loop use signed int32.
    if width not in (32, 64) or rows >= 2**31 or ceil_div(n, 512) * 512 >= 2**31:
        raise ValueError("OGS reduction requires one warp32 or wave64 per row and an int32 column loop")
    return _plane_reducer("ogs_row_fp32_reduce", (rows, 1, 1), (width, 1, 1))


def _strided_block_capacity(hardware, warps):
    return min(hardware.max_blocks_per_unit, hardware.max_warps_per_unit // warps,
               hardware.max_threads_per_unit // (warps * hardware.parallel_width))


def strided_partial_reducer(rows, n, hardware, *, input_line=False):
    """Sum each coordinate across FP32 planes, with one or two rows per wave."""
    width, workers = hardware.parallel_width, hardware.num_compute_units
    if type(input_line) is not bool:
        raise TypeError("input_line must be boolean")
    warp_counts = _strided_block_warps(width)
    if input_line and hardware.cacheline_bytes != 128:
        raise NotImplementedError("input-line reduction requires 128-byte cache lines")
    columns = hardware.cacheline_bytes // 4 if input_line else width
    # A wave with only its first row live still issues a full instruction.
    wave_rows = ceil_div(rows, width // columns)
    grid_x = ceil_div(n, columns)
    if grid_x >= 2**31:
        raise NotImplementedError("row-strided reduction exceeds the X grid limit")
    best = None
    for warps in warp_counts:
        blocks = _strided_block_capacity(hardware, warps)
        if not blocks:
            continue
        groups = ceil_div(wave_rows, warps)
        # At least one complete row of blocks, even for very wide outputs.
        limit = min(groups, 65535, max(1, workers * blocks // grid_x))
        idle = grid_x * width * groups * warps - rows * n
        for grid_y in range(1, limit + 1):
            load = strided_worker_load(wave_rows, grid_x, warps, grid_y, workers)
            loops = (groups + grid_y - 1) // grid_y
            # If a row alone exceeds capacity, grid_y is one. Otherwise
            # every block fits and only the last group can have empty waves.
            live = (min(grid_x, workers * blocks) * min(wave_rows, grid_y * warps)
                    if input_line else blocks * warps)
            rank = (-live, load, loops, idle, grid_x * grid_y, warps)
            if best is None or rank < best[0]:
                best = rank, warps, grid_y
    if best is None:
        raise NotImplementedError("no complete row-strided workgroup fits the device")
    _, warps, grid_y = best
    return _strided_reducer_launch(width, warps, grid_x, grid_y, input_line)


def _minimum_grids(rows, n, hardware, original):
    """CUDA 13 cudaOccMaxPotentialOccupancyBlockSize over the compiled block family."""
    width = hardware.parallel_width
    output_planes = original.parameters["split_k_partial_bytes_per_element"] == 2
    if not output_planes and hardware.cacheline_bytes != 128:
        raise ValueError("minimum grids require a 128-byte FP32 input line")
    grid_x = ceil_div(n, 32)
    choices = []
    # Largest block first. Equal resident thread counts retain the larger block.
    for warps in reversed(_strided_block_warps(width)):
        blocks = _strided_block_capacity(hardware, warps)
        if width == 32:
            # SM80 (both plane widths) and SM90a reducers use 32 registers per thread,
            # no shared memory. Wave64 only has a thread and block upper bound.
            unit = hardware.register_allocation_unit_per_warp
            registers = ceil_div(32 * width, unit) * unit
            blocks = min(blocks, hardware.max_regs_per_unit // (warps * registers))
        if not blocks:
            continue
        # A full row can cross a residency boundary. Cover the target with
        # whole rows, without launching blocks past the end of the output.
        groups = ceil_div(rows, warps * (width // 32))
        grid_y = min(groups, 65535, ceil_div(blocks * hardware.num_compute_units, grid_x))
        launch = _strided_reducer_launch(width, warps, grid_x, grid_y, not output_planes,
                                         output_planes=output_planes)
        choices.append((blocks * warps * width, launch))
    if not choices:
        raise NotImplementedError("no resident plane reduction block")
    first = max(choices, key=lambda pair: pair[0])[1]
    order = [first] if first == original else [first, original]
    for _, launch in choices:
        if launch not in order:
            order.append(launch)
    return order


def minimum_grid_launches(plans, rows, n, hardware, *, ogs_row=False, mixed_planes=False):
    """Reuse the reduction family across split counts of each partial type."""
    if type(ogs_row) is not bool or type(mixed_planes) is not bool:
        raise TypeError("reduction options must be boolean")
    if mixed_planes and (ogs_row or hardware.hardware_id != "nvidia_a800" or hardware.parallel_width != 32):
        raise NotImplementedError("mixed planes require SM80 vector reductions")
    families = {}
    for plan in plans:
        if len(plan) == 1:
            yield plan
            continue
        main, original = plan
        plane_bytes = original.parameters["split_k_partial_bytes_per_element"]
        if mixed_planes:
            if (original.algorithm != "sm80_vector_split_k_reduce" or plane_bytes not in (2, 4)
                    or main.parameters["split_k_partial_bytes_per_element"] != plane_bytes):
                raise ValueError("mixed reduction requires matching SM80 partial planes")
        elif original.algorithm != "input_line_fp32_reduce" or plane_bytes != 4:
            raise ValueError("minimum grids require an FP32 input line")
        if plane_bytes not in families:
            reducers = _minimum_grids(rows, n, hardware, original)
            if ogs_row:
                reducers.insert(0, _ogs_row_reducer(rows, n, hardware.parallel_width))
            families[plane_bytes] = original, reducers
        baseline, reducers = families[plane_bytes]
        if original != baseline:
            raise ValueError("minimum grids require the same reduction across split counts")
        for reducer in reducers:
            yield main, reducer


def validate_strided_partial_reducer(launch, shape, hardware_id, dtype, splits):
    if hardware_id in ("nvidia_a800", "nvidia_h200") and dtype in ("fp16", "bf16"):
        width = 32
        panel = 32 if hardware_id == "nvidia_a800" else 64
        if shape["n"] % 8 or max(shape["b"] * shape["m"], shape["n"], shape["k"]) >= 2**31:
            raise ValueError("row-strided CUDA reduction requires a packed matrix with aligned columns")
    elif hardware_id == "metax_c500" and dtype == "bf16":
        width = 64
        panel = 16
    else:
        raise ValueError("unsupported row-strided reduction hardware or precision")
    rows = shape["b"] * shape["m"]
    if splits > 65535 or shape["k"] % panel or shape["k"] < 2 * panel * splits:
        raise ValueError("split-K reduction requires at least two whole panels per plane on average")
    if launch.algorithm == "ogs_row_fp32_reduce":
        if (rows * shape["n"] * splits * 4 > 2**64
                or launch != _ogs_row_reducer(rows, shape["n"], width)):
            raise ValueError("OGS reduction requires one complete row per block and packed FP32 planes")
        return
    output_planes = launch.algorithm == "sm80_strided_output_reduce"
    if output_planes and hardware_id != "nvidia_a800":
        raise ValueError("output-type strided planes require SM80")
    # The CUDA loop indexes [split, row, column] with signed int64.
    if width == 32 and rows * shape["n"] * splits * (2 if output_planes else 4) > 2**64:
        raise ValueError("row-strided planes exceed the address space")
    input_line = launch.algorithm == "input_line_fp32_reduce"
    columns = 32 if input_line else width
    warps = launch.block_size // width
    grid_y = launch.grid[1]
    if (warps not in _strided_block_warps(width) or grid_y > min(65535, ceil_div(rows, warps * (width // columns)))
            or launch.grid[0] >= 2**31
            or launch != _strided_reducer_launch(width, warps, ceil_div(shape["n"], columns), grid_y,
                                                 input_line, output_planes=output_planes)):
        raise ValueError("row-strided reduction requires matching planes and a valid parent grid")
