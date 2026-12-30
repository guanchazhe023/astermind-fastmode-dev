"""Small, explicit GPU GEMM reference for replacement and ordering experiments.

The caller fixes one launch. A repeat reuses immutable A and B, writing a
distinct output. No profiler counters, target times or addresses are inputs.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, isclose

import numpy as np

from astermind.engine.compute.uni3sim.src.kernel.cache_state import DeviceLRU
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import GpuCtaRasterProgram
from astermind.engine.compute.uni3sim.src.kernel.cache_traffic_sim import GemmTileTraffic, _RASTER_STUDY, simulate_raster_lines
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType
from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import prediction_cache_scope


@dataclass(frozen=True)
class RasterWindow:
    traffic: GemmTileTraffic
    wave_size: int
    dirty_in: int
    writeback: int
    remote_reads: int
    remote_writes: int
    # Response bytes per home -> consumer pair, flattened in row-major order.
    remote_hits: tuple[int, ...]
    remote_misses: tuple[int, ...]


def _jobs(schedule, m, n, tm, tn):
    jobs = [(int(i), int(j)) for i, j, _ in schedule]
    rows, cols = ceil(m / tm), ceil(n / tn)
    if (any(z for _, _, z in schedule) or len(jobs) != rows * cols or len(set(jobs)) != len(jobs)
            or any(not (0 <= i < rows and 0 <= j < cols) for i, j in jobs)):
        raise ValueError("expected a complete unsplit raster")
    return jobs


def _panels(jobs, width, m, n, k, tm, tn, tk, serialized):
    """One shared wave/K/lane order. A and B precede the wave's C stores."""
    for start in range(0, len(jobs), width):
        wave = [(i, j, min(tm, m - i * tm), min(tn, n - j * tn))
                for i, j in jobs[start:start + width]]
        chunk = 1 if serialized else len(wave)
        for first in range(0, len(wave), chunk):
            for panel, offset in enumerate(range(0, k, tk)):
                for lane in range(first, first + chunk):
                    yield lane, *wave[lane], panel, min(tk, k - offset)
        for lane, job in enumerate(wave):
            yield lane, *job, None, 0


@dataclass(frozen=True)
class LineStudy:
    """Independent counterfactuals. Two domains and many slices are disjoint."""
    groups: int = 1
    fifo: bool = False
    scramble: bool = False
    release: str | None = None
    response: str | None = None
    merge: bool = False
    coalesce: bool = False
    replicate: bool = False
    issuer: str = "lane"
    weight_offset_lines: int = 0
    concentrate_4k: bool = False

    @property
    def reachable_groups(self):
        return 32 if self.concentrate_4k else self.groups


COLD_INPUT_STUDIES = ("unique", "input_miss")


LINE_STUDIES = {
    "line_lru": LineStudy(),
    "line_fifo": LineStudy(fifo=True),
    "line_partition": LineStudy(2),
    "line_fill": LineStudy(2, replicate=True),
    "line_fill_serial": LineStudy(2, replicate=True, response="serial"),
    "line_merged": LineStudy(2, merge=True, response="serial"),
    "line_coalesced": LineStudy(2, coalesce=True),
    "line_coalesced_serial": LineStudy(2, coalesce=True, response="serial"),
    "line_row_merged": LineStudy(2, merge=True, issuer="row", response="serial"),
    "line_column_merged": LineStudy(2, merge=True, issuer="column", response="serial"),
    **{f"line_{kind}": LineStudy(2, response=kind)
       for kind in ("startup", "transfer", "serial", "overlap")},
    **{f"slice_{mapping}{count}{suffix}": LineStudy(count, scramble=mapping == "xor", release=release)
       for mapping in ("linear", "xor") for count in (8, 40)
       for suffix, release in (("", None), ("_read", "read"), ("_compute", "compute"))},
    "slice_xor40_whole": LineStudy(40, scramble=True, release="whole"),
    **{f"slice_xor40_4k{suffix}": LineStudy(40, scramble=True, concentrate_4k=True, release=release)
       for suffix, release in (("", None), ("_whole", "whole"), ("_read", "read"), ("_compute", "compute"))},
}


def validate_weight_offset(modes, weight_offset_lines):
    """An address variation is meaningful only for the independent slices."""
    groups = [LINE_STUDIES[name].groups for name in modes if name in LINE_STUDIES]
    if (type(weight_offset_lines) is not int or not 0 <= weight_offset_lines < 2**31
            or (weight_offset_lines and (not groups or min(groups) <= 2))):
        raise ValueError("weight offset must be a nonnegative line count for slice studies only")


def _line_window(study, schedule, m, n, k, tm, tn, tk, width, capacity, line):
    """Aligned BF16 inputs contiguous along K and output contiguous along N.

    Only B may have a nonzero relative start, applied before slice mapping.
    Distinct backing identities keep coincident indexes from aliasing.
    """
    if tk * 2 != line or k % tk or n % tk or tn % tk:
        raise ValueError("expected line-aligned BF16 panels")
    if study.concentrate_4k and (line != 128 or study.groups != 40 or not study.scramble
                                 or capacity % (line * study.groups)):
        raise ValueError("4 KiB placement requires 40 equal XOR slices of 128-byte lines")
    active = study.reachable_groups
    jobs = _jobs(schedule, m, n, tm, tn)
    stride, pitch = k // tk, n // tk
    rectangles = []
    phase = -1
    for lane, i, j, mi, nj, panel, _ in _panels(jobs, width, m, n, k, tm, tn, tk, False):
        client = {"lane": lane, "row": i, "column": j}[study.issuer] % active
        if panel is None:
            rectangles.append((2, i * tm * pitch + j * tn // tk, mi, nj // tk, pitch, client, phase))
        else:
            phase += int(lane == 0)
            rectangles.append((0, i * tm * stride + panel, mi, 1, stride, client, phase))
            rectangles.append((1, j * tn * stride + panel, nj, 1, stride, client, phase))
    # Hypothetical 4 KiB fragments. For logical fragment q choose distinct
    # backing fragments p with p % 32 == q % 32 and (p ^ (p >> 5)) % 5 == 0.
    # Then the low 5 XOR bits are unchanged and the high part is a multiple
    # of 40. Only queues 0..31 are reachable. Leave other slots and ports idle.
    reachable_capacity = capacity if active == study.groups else capacity // study.groups * active
    replay = simulate_raster_lines(rectangles, phase + 1, active, reachable_capacity, line,
                                   (m*k*2, n*k*2, m*n*2), fifo=study.fifo,
                                   scramble=study.scramble, replicate=study.replicate, coalesce=study.coalesce,
                                   weight_offset_lines=study.weight_offset_lines)
    if active == study.groups:
        return replay
    loads = np.pad(replay.stage_bytes, ((0, 0), (0, study.groups - active)))
    loads.flags.writeable = False
    return replace(replay, stage_bytes=loads)


class _RasterStudy:
    def __init__(self, replacement, repeat, serialized, partitions):
        if replacement not in ("miss", "fifo", "lru", "whole"):
            raise ValueError("unknown raster replacement")
        if type(repeat) is not bool or type(serialized) is not bool:
            raise TypeError("repeat and serialized must be boolean")
        if type(partitions) is not int or partitions < 1:
            raise ValueError("invalid partition count")
        if replacement == "whole" and (partitions != 1 or repeat):
            raise ValueError("whole operand reservation requires one cold pool")
        self.replacement = replacement
        self.repeat = repeat
        self.serialized = serialized
        self.partitions = partitions
        self.window = None

    def replay(self, schedule, m, n, k, tm, tn, tk, a, b, c, width, capacity):
        if self.window is not None:
            raise ValueError("cache study supports one raster per prediction")
        jobs = _jobs(schedule, m, n, tm, tn)
        limit, remainder = divmod(capacity, self.partitions)
        if not limit or remainder:
            raise ValueError("partition capacity must divide exactly")
        pools = [OrderedDict() for _ in range(self.partitions)]
        used = [0] * self.partitions
        dirty = 0

        def access(key, size, lane, write=False):
            nonlocal dirty, evicted
            # Counterfactual block striping, not a physical address decoder.
            home = sum(key) % self.partitions
            consumer = lane % self.partitions
            pool = pools[home]
            if consumer != home:
                remote[int(write)] += size
                if not write:
                    matrix = hit_bytes if key in pool else miss_bytes
                    matrix[home * self.partitions + consumer] += size
            if self.replacement == "whole" and not write:
                # Reserve the whole A or B footprint, fill only requested
                # panels. Eviction invalidates every panel in the operand.
                # An oversized allocation bypasses and does not evict peers.
                name = key[0]
                extent = (m * k * a, n * k * b)[name]
                if extent > limit:
                    return size
                if name not in pool:
                    while used[home] + extent > limit:
                        victim_key, (victim, modified) = pool.popitem(last=False)
                        used[home] -= victim
                        if modified:
                            evicted += victim
                            dirty -= victim
                        else:
                            valid[victim_key].clear()
                    pool[name] = extent, False
                    used[home] += extent
                pool.move_to_end(name)
                if key in valid[name]:
                    return 0
                valid[name].add(key)
                return size
            if key in pool:
                if self.replacement == "lru":
                    pool.move_to_end(key)
                return 0
            if self.replacement == "miss":
                if write:
                    evicted += size
                return size
            while pool and used[home] + size > limit:
                victim_key, (victim, modified) = pool.popitem(last=False)
                used[home] -= victim
                if self.replacement == "whole" and not modified:
                    valid[victim_key].clear()
                if modified:
                    evicted += victim
                    dirty -= victim
            if size > limit:
                raise ValueError("a whole panel must fit in its partition")
            pool[key] = size, write
            used[home] += size
            if write:
                dirty += size
            return size

        for epoch in range(1 + self.repeat):
            dirty_in, evicted = dirty, 0
            remote = [0, 0]
            hit_bytes = [0] * self.partitions**2
            miss_bytes = [0] * self.partitions**2
            valid = (set(), set())
            ar = br = am = bm = stores = 0
            for lane, i, j, mi, nj, panel, span in _panels(
                    jobs, width, m, n, k, tm, tn, tk, self.serialized):
                if panel is None:
                    size = mi * nj * c
                    stores += size
                    access((2, epoch, i, j), size, lane, write=True)
                else:
                    sa, sb = mi * span * a, nj * span * b
                    ar += sa
                    br += sb
                    am += access((0, i, panel), sa, lane)
                    bm += access((1, j, panel), sb, lane)
            if (dirty_in + stores != dirty + evicted or stores != m * n * c
                    or ar != m * k * a * ceil(n / tn) or br != n * k * b * ceil(m / tm)
                    or not (0 <= am <= ar and 0 <= bm <= br)):
                raise AssertionError("raster lost or duplicated traffic")
        # Standard service keeps the entire store obligation. A counter
        # window sees evictions only, including victims from the prior run.
        traffic = GemmTileTraffic(ar, am, br, bm, stores, stores, 0, dirty)
        self.window = RasterWindow(traffic, width, dirty_in, evicted, *remote,
                                   tuple(hit_bytes), tuple(miss_bytes))
        return traffic


def predict_cache_scenario(spec, hardware, replacement, *, repeat=False,
                           serialized=False, partitioned=False):
    """Return a full prediction and directional traffic for one controlled window."""
    from astermind.engine.compute.uni3sim.src.kernel.cache_state import active_cache
    from astermind.engine.compute.uni3sim.src.kernel.kernel_base import predict

    if type(partitioned) is not bool:
        raise TypeError("partitioned must be boolean")
    if (spec.kind is not KernelType.GEMM or spec.variant != "gemm"
            or hardware.kernel_memory_model != "gpu_mshr"
            or hardware.gpu_store_completion_scope != "l2"):
        raise NotImplementedError("cache study requires dense GPU GEMM with L2 stores")
    if (active_cache() is not None or _RASTER_STUDY.get() is not None
            or spec.anonymous_l2_dirty_bytes or spec.l2_execution_context.same_program_operand_replays
            or (repeat and spec.l2_execution_context.cache_flushed_before_launch)):
        raise ValueError("conflicting cache histories")
    partitions = hardware.l2_partition_count if partitioned else 1
    if partitioned and partitions == 1:
        raise NotImplementedError("no independent partitions")
    study = _RasterStudy(replacement, repeat, serialized, partitions)
    with prediction_cache_scope():
        token = _RASTER_STUDY.set(study)
        try:
            cost = predict(spec, hardware, "two_step")
        finally:
            _RASTER_STUDY.reset(token)
    if study.window is None:
        raise NotImplementedError("launch has no executable tile raster")
    return cost, study.window


def _slice_service(price, loads, rate, depth, rounds, release):
    """Additional read constraint on a single-ring tiled GEMM.

    Keep the original port clocks. Each slice is a FIFO which can progress
    independently until the worker reuses a buffer slot. Compare to a
    perfectly balanced queue with the same aggregate rate and release rule.
    """
    def excess(balanced, routed):
        reference = max(price.t_total_s - price.t_launch_s, balanced)
        return 0. if isclose(routed, reference, rel_tol=1e-12) else max(0., routed - reference)

    if release == "whole":
        # All reader phases can overlap. Only the busiest slice beyond
        # both the balanced read service and the current cost is exposed.
        if rate <= 0 or loads.ndim != 2 or not loads.size or np.any(loads < 0):
            raise ValueError("expected positive bandwidth and nonnegative slice loads")
        balanced = int(loads.sum()) / rate
        routed = int(loads.sum(axis=0).max()) * loads.shape[1] / rate
        return excess(balanced, routed)
    pipeline = price.diagnostics.pipeline
    if (pipeline is None or depth < 1 or rounds < 3 or len(loads) % rounds
            or release not in ("read", "compute") or rate <= 0):
        raise ValueError("expected a staged tiled GEMM with complete waves")
    first, middle, last = pipeline.tasks[:3]
    waves = len(loads) // rounds
    if (not all(task.task_name.endswith(suffix) for task, suffix in zip(
            (first, middle, last), ("/first_k_tile", "/middle_k_tiles", "/final_k_tile"), strict=True))
            or (first.repeat_count, middle.repeat_count, last.repeat_count)
            != (waves, (rounds - 2) * waves, waves)):
        raise ValueError("slice load phases differ from the priced GEMM pipeline")

    # Middle diagnostics compress multiple iterations. The first and final
    # iterations expose the two single-iteration load times.
    def span(task, name):
        return task.stage_end_s[name] - task.stage_start_s[name]

    initial, steady = span(first, "load"), span(last, "load")
    smem, compute, store = span(first, "operand_smem"), span(first, "compute"), span(last, "store")

    def run(work, on_read):
        ring = [0.] * depth
        read = shared = tensor = output = 0.
        queues = np.zeros(work.shape[1])
        for i, demand in enumerate(work):
            free = ring[i % depth]
            read = max(read, free) + (steady if i % rounds else initial)
            np.maximum(queues, free, out=queues)
            queues += demand
            ready = max(read, float(queues.max()))
            shared = max(ready, shared) + smem
            tensor = max(shared, tensor) + compute
            if (i + 1) % rounds == 0:
                output = max(output, tensor) + store
            ring[i % depth] = ready if on_read else tensor
        return output

    if not isclose(run(np.zeros((len(loads), 1)), False), pipeline.execution_time_s, abs_tol=1e-15):
        raise ValueError("unsupported consumer or pipeline timing for slice replay")
    balanced = run(loads.sum(axis=1, keepdims=True) / rate, release == "read")
    routed = run(loads * (loads.shape[1] / rate), release == "read")
    return excess(balanced, routed)


# These are controlled experiments. Neither hardware routing nor an additional
# fabric service has been identified in the GPU profiles.
class ServingCacheStudy(DeviceLRU):
    """Isolate one replacement or survival decision on a concrete Serving plan.

    Repartition only the within-call raster. Between calls retain the existing
    whole-operand model. Never infer partition membership for a graph pointer.
    """
    MODES = ("kernel", "whole", "tile", "fifo", "serial_k", "partition", "remote_overlap",
             "remote_serial", "step", "partition_operator", "partition_step",
             "partition_persistent", "silu_operator", "silu_step", "silu_persistent",
             "silu_raster_step", *COLD_INPUT_STUDIES, *LINE_STUDIES)

    def __init__(self, capacity, mode, *, projection=None, weight_offset_lines=0):
        if mode not in self.MODES:
            raise ValueError(f"unknown cache experiment {mode}")
        super().__init__(capacity, "B")
        validate_weight_offset((mode,), weight_offset_lines)
        self.lines = (replace(LINE_STUDIES[mode], weight_offset_lines=weight_offset_lines)
                      if mode in LINE_STUDIES else None)
        if self.lines:
            if (not isinstance(projection, tuple) or len(projection) != 2
                    or any(type(x) is not int or x < 1 for x in projection)):
                raise ValueError("line replay requires explicit projection (N, K)")
            self.projection = projection
            self._lines = lru_cache(maxsize=512)(self._cold_lines)
        elif projection is not None:
            raise ValueError("projection applies only to line replay")
        self.study = self
        self.mode = mode
        self.partitioned = mode.startswith(("partition", "remote_"))
        self.stats = Counter()
        self._raster = lru_cache(maxsize=512)(self._cold_window)
        self._origins = {}
        self._new_call = False
        self._producer = None
        self.price_silu = mode.startswith("silu_")

    def start_call(self, spec, hardware):
        self.spec = spec
        self.hw = hardware
        self._new_call = True
        self._remote = 0
        self._loads = None
        self._complete_output = False

    def begin(self, node, *, flush=False):
        if self._new_call:
            self._new_call = False
            if self.mode in ("partition_operator", "silu_operator"):
                flush |= node != self.node
            elif self.mode in ("step", "partition_step", "silu_step", "silu_raster_step"):
                flush |= self.node is None or node[0] is not self.node[0]
            elif self.mode not in ("partition_persistent", "silu_persistent"):
                flush = True
        if flush:
            self._origins.clear()
            self._producer = None
        super().begin(node, flush=flush)

    def touch(self, key, size, *, write=False):
        hit = super().touch(key, size, write=write)
        if self.price_silu and write:
            # Restrict the experiment to the last dense producer. No
            # intervening write, raw address match or shape-only reuse.
            self._producer = ((key, size, self._complete_output)
                              if self.spec.variant in ("gemm", "gemm_reduce") else None)
        if hit and not write:
            previous = self._origins[key]
            if previous[0] is not self.node[0]:
                if not isinstance(key, tuple) or key[0] != "parameter":
                    raise AssertionError("transient L2 identity crossed a step")
                label = "parameter_across_steps"
            else:
                label = "same_operator" if previous == self.node else "cross_operator"
            self.stats[label + "_hit_bytes"] += size
        if key in self.pools[0]:
            self._origins[key] = self.node
        # Discard any retired names, including invocation tokens.
        if len(self._origins) > 2 * len(self.pools[0]):
            self._origins = {k: self._origins[k] for k in self.pools[0]}
        return hit

    def _cold_window(self, raster, m, n, k, tm, tn, tk, a, b, c, units, groups):
        schedule = raster.schedule(ceil(m / tm), ceil(n / tn))
        replacement = self.mode if self.mode in ("whole", "fifo") else "lru"
        scenario = _RasterStudy(replacement, False, self.mode == "serial_k", groups)
        scenario.replay(schedule, m, n, k, tm, tn, tk, a, b, c,
                        min(units, len(schedule)), self.capacity)
        return scenario.window

    def _line_reads(self, reads, sizes, output, raster, m, n, k, tm, tn, tk, units):
        spec, hw, study = self.spec, self.hw, self.lines
        if (n, k) != self.projection:
            self.stats["excluded_read_bytes"] += sum(pair[0] for pair in reads)
            return reads
        if (spec.dtype != "bf16" or spec.shape["b"] != 1 or raster.is_cluster_grouped
                or (sizes[0], sizes[1], output) != (m*k*2, n*k*2, m*n*2)
                or (study.groups == 2 and hw.l2_partition_count != 2)):
            raise ValueError("line study needs a compatible unsplit BF16 projection")
        t = self._lines(raster, m, n, k, tm, tn, tk, units, hw.cacheline_bytes)
        if ((t.issued_a, t.issued_b) != tuple(pair[0] for pair in reads)
                or t.stores != output or self._loads is not None):
            raise ValueError("line replay must preserve one complete client raster")
        self._loads = t.stage_bytes
        self.stats.update(raster_calls=1, raster_read_bytes=t.issued_a + t.issued_b,
                          raster_store_bytes=t.stores, raster_writeback_bytes=t.writeback,
                          raster_dirty_bytes=t.dirty, raster_miss_bytes=t.miss_a + t.miss_b,
                          evicted_bytes=t.miss_a + t.miss_b + t.stores + t.fills - t.resident,
                          busiest_slice_bytes=int(t.stage_bytes.sum(axis=0).max()),
                          phase_peak_bytes=int(t.stage_bytes.max(axis=1).sum()))
        if study.groups == 2:
            if study.coalesce:
                self.stats.update(joined_0_to_1=t.joined_01, joined_1_to_0=t.joined_10,
                                  lookup_bytes=int(t.stage_bytes.sum()))
            self._remote = t.merged_01 + t.merged_10 if study.merge else t.hit_01 + t.hit_10
            self.stats.update(cold_hit_0_to_1=t.hit_01, cold_hit_1_to_0=t.hit_10,
                              cold_miss_0_to_1=t.miss_01, cold_miss_1_to_0=t.miss_10,
                              merged_0_to_1=t.merged_01, merged_1_to_0=t.merged_10,
                              local_fill_bytes=t.fills, copy_hit_bytes=t.copy_hits,
                              copy_evicted_bytes=t.fills - t.resident_copies,
                              copy_resident_bytes=t.resident_copies, remote_stores=t.remote_stores)
        return (t.issued_a, t.miss_a), (t.issued_b, t.miss_b)

    def _cold_lines(self, raster, m, n, k, tm, tn, tk, units, line):
        schedule = raster.schedule(ceil(m / tm), ceil(n / tn))
        return _line_window(self.lines, schedule, m, n, k, tm, tn, tk,
                            min(units, len(schedule)), self.capacity, line)

    def operand_reads(self, reads, sizes, output, *, aliased=False):
        self.stats["dense_calls"] += 1
        spec, hw = self.spec, self.hw
        if aliased and (self.mode in COLD_INPUT_STUDIES or self.lines):
            raise ValueError("independent input extents require distinct operand ports")
        if self.mode in COLD_INPUT_STUDIES:
            # A private conversion has a write/read lifetime of its own.
            # Keep it unchanged and account for the excluded demand.
            if len(sizes) == 3:
                self.stats["excluded_read_bytes"] += sum(pair[0] for pair in reads)
                return reads
            if (len(sizes) != 2 or len(reads) != 2 or any(
                    not 0 < size <= dram <= issued or size != int(size)
                    for size, (issued, dram) in zip(sizes, reads, strict=True))):
                raise ValueError("invalid cold unique input footprint")
            self.stats.update(unique_calls=1, unique_read_bytes=sum(sizes),
                              unique_issued_bytes=sum(pair[0] for pair in reads))
            if self.mode == "input_miss":
                return tuple((issued, issued) for issued, _ in reads)
            return tuple((pair[0], size) for pair, size in zip(reads, sizes, strict=True))
        if (self.price_silu and self.mode != "silu_raster_step") or self.mode in ("kernel", "step"):
            return reads
        raster = spec.launch.source_program
        # Untiled and split-K launches retain exactly the same native count
        # on BOTH arms. Report the residual so coverage can be audited.
        if (spec.variant != "gemm" or not isinstance(raster, GpuCtaRasterProgram)
                or raster.k_slices != 1 or spec.launch.tiling.split_k != 1
                or hw.l2_replacement_residency_profile or len(sizes) != 2):
            self.stats["excluded_read_bytes"] += sum(pair[0] for pair in reads)
            return reads
        m, n, k = (spec.shape[d] for d in ("m", "n", "k"))
        m *= spec.shape["b"]
        tm, tn, tk = (spec.launch.tiling.tile_shape[d] for d in ("m", "n", "k"))
        units = hw.num_compute_units
        if self.lines:
            return self._line_reads(reads, sizes, output, raster, m, n, k, tm, tn, tk, units)
        if raster.is_cluster_grouped:
            cm, cn = (spec.launch.parameters[f"cluster_output_{d}_tiles"] for d in ("m", "n"))
            tm, tn = tm * cm, tn * cn
            units = min(units, spec.launch.grid_size) // (cm * cn)
        widths = []
        for size, extent in zip((*sizes, output), (m*k, n*k, m*n), strict=True):
            width, tail = divmod(size, extent)
            if tail or width <= 0:
                raise ValueError("inconsistent raster operand extent")
            widths.append(int(width))
        groups = hw.l2_partition_count if self.partitioned else 1
        if self.partitioned and groups != 2:
            raise NotImplementedError("partition study requires two declared domains")
        window = self._raster(raster, m, n, k, tm, tn, tk, *widths, units, groups)
        t = window.traffic
        if ((t.a_l2_bytes, t.b_l2_bytes) != tuple(pair[0] for pair in reads)
                or t.output_l2_bytes != output):
            raise ValueError("raster changed issued traffic")
        self.stats.update(raster_calls=1, raster_read_bytes=t.a_l2_bytes + t.b_l2_bytes,
                          raster_store_bytes=output, raster_writeback_bytes=window.writeback,
                          raster_dirty_bytes=t.resident_dirty_bytes)
        if self.mode == "silu_raster_step":
            # Only C is dirty in this cold, unsplit invocation. Retain
            # native operand reads even if its analytical shortcut differs.
            self._complete_output = window.writeback == 0 and t.resident_dirty_bytes == output
            return reads
        if groups == 2:
            if (sum(window.remote_hits) + sum(window.remote_misses) != window.remote_reads
                    or window.remote_reads > t.a_l2_bytes + t.b_l2_bytes):
                raise AssertionError("invalid remote accounting")
            self._remote += sum(window.remote_hits)
            self.stats.update(cold_hit_0_to_1=window.remote_hits[1], cold_hit_1_to_0=window.remote_hits[2],
                              cold_miss_0_to_1=window.remote_misses[1], cold_miss_1_to_0=window.remote_misses[2],
                              remote_stores=window.remote_writes)
        return (t.a_l2_bytes, t.a_dram_bytes), (t.b_l2_bytes, t.b_dram_bytes)

    def packed_input(self, kernel, inp, inputs, outputs):
        """Remove only the DRAM read leg of a resident packed gate/up pair."""
        from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import scalar_prediction_work
        if not self.price_silu or kernel.variant != "silu":
            return inp
        self.stats["silu_calls"] += 1
        if (kernel is not self.spec or kernel.dtype != "bf16"
                or kernel.attributes["swiglu_limit"] is not None or inp.mem_model != "gpu_mshr"):
            self.stats["silu_unsupported_source"] += 1
            return inp
        if (len(inputs) != 1 or len(outputs) != 1 or inputs == outputs
                or inputs[0] not in self.pools[0]):
            self.stats["silu_no_resident_port"] += 1
            return inp
        footprint = self.pools[0][inputs[0]]
        if self._producer is None or (inputs[0], footprint) != self._producer[:2]:
            self.stats["silu_no_dense_producer"] += 1
            return inp
        self.stats["silu_whole_candidate_bytes"] += footprint
        if self.mode == "silu_raster_step" and not self._producer[2]:
            self.stats["silu_unproven_bytes"] += footprint
            return inp
        # Consume the same typed scalar ABI as the launch. The two BF16
        # views must cover disjoint contiguous halves of every packed row.
        source = scalar_prediction_work(kernel, self.hw)
        _, _, shape, read, write, layouts, aliases = source["numeric_projection"]
        _, columns = shape
        if (read != footprint or write * 2 != read
                or aliases != ((True, True, False), (True, True, False), (False, False, True))
                or layouts != tuple((shape, "bf16", 2, ("tensor", offset, (stride, 2)))
                                    for offset, stride in ((0, 4*columns), (2*columns, 4*columns),
                                                           (0, 2*columns)))):
            self.stats["silu_unbound"] += 1
            return inp
        read_path, write_path = inp.memory_paths
        if (read_path.name != "global_read" or read_path.access_kind != "read"
                or read_path.nodes[0].resource_role != "l2_cache" or read_path.nodes[0].bytes != read
                or write_path.name != "global_write" or write_path.access_kind != "write"
                or write_path.nodes[0].resource_role != "l2_cache" or write_path.nodes[0].bytes != write
                or read_path.queues or read_path.access_class_demands):
            raise ValueError("packed SiLU read/write paths do not cover the source")
        self.stats["silu_resident_bytes"] += footprint
        if len(read_path.nodes) == 1:
            return inp
        ingress, backing = read_path.nodes
        if backing.resource_role != "dram" or backing.bytes > footprint:
            raise ValueError("unexpected packed SiLU backing demand")
        demand = inp.demand_per_resource.copy()
        demand["dram"] -= backing.bytes
        self.stats.update(silu_repriced=1, silu_saved_bytes=backing.bytes)
        paths = (replace(read_path, nodes=(ingress,)), write_path)
        ledger = inp.phase_ledger
        if ledger is not None:
            ledger = ledger.rescaled(inp.compute_demands, paths)
        return replace(inp, demand_per_resource=demand, memory_paths=paths, phase_ledger=ledger)

    def finish_call(self, price):
        if self._loads is not None and self.lines.release:
            tiling = self.spec.launch.tiling
            increment = _slice_service(
                price, self._loads, self.hw.resource_by_role("l2_cache").capacity,
                tiling.pipeline_depth, self.spec.shape["k"] // tiling.tile_shape["k"], self.lines.release)
            self.stats.update(queue_calls=1, queue_exposed_calls=int(increment > 0), exposed_s=increment)
            return self._increment(price, "conditional_slice_imbalance", increment, increment, False)
        response = self.lines.response if self.lines else (
            self.mode.removeprefix("remote_") if self.mode.startswith("remote_") else None)
        if not self._remote or not response:
            return price
        # Hypothetical EXTRA shared link carrying only the responses to
        # remote lookups that hit. Use one existing L2 latency per nonempty
        # launch and aggregate L2 read capacity as scale references. Neither
        # is a measurement of fabric. Do not alter DRAM or client L2 bytes.
        startup = self.hw.l2_latency_ns * 1e-9
        service = self._remote / self.hw.resource_by_role("l2_cache").capacity
        if response == "startup":
            service = 0.
        elif response == "transfer":
            startup = 0.
        elif response not in ("serial", "overlap"):
            raise ValueError("unknown response pricing")
        elapsed = startup + service
        increment = elapsed if response != "overlap" else max(
            0., elapsed - (price.t_total_s - price.t_launch_s))
        self.stats.update(remote_calls=1, response_bytes=self._remote,
                          startup_s=startup, transfer_s=service, exposed_s=increment)
        return self._increment(price, "conditional_remote_hit", increment, elapsed, response == "overlap")

    @staticmethod
    def _increment(price, label, increment, elapsed, overlap):
        if not increment:
            return price
        return replace(price, t_total_s=price.t_total_s + increment,
                       t_per_resource={**price.t_per_resource, label: elapsed},
                       t_per_group={**price.t_per_group, label: elapsed},
                       bottleneck_group=label if overlap else price.bottleneck_group)

    def study_stats(self):
        return dict(self.stats)
