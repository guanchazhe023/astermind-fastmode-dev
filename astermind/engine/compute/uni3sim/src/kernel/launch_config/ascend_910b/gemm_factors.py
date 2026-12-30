"""BF16 partition and tile proposals from Ascend C, FFN and BatchMatMulV3.

Use 16-element fragments throughout. This is the general GetBlockDim and
single-buffered L0C branch, independent of the bandwidth table in the other
multi-core scheduler and of the private MatMulV3 incremental tiler.
"""

from math import ceil, sqrt

from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import ceil_div, host_float32


# Ascend C v8.5.0 MatmulApiTilingBase() on 910B, without a platform override.
MULTICORE_L1_RESERVE_BYTES = 256
_FACTOR_L1_BYTES = 512 * 1024 - MULTICORE_L1_RESERVE_BYTES
_FRAGMENT_BYTES = 16 * 16 * 2


def _mapped_extent(n):
    if n < 16:
        return n
    # MathUtil::MapShape uses a strict lower bound starting at 16.
    # At exactly 16 the loop runs to its limit, as it does above 1024.
    return 2048 if n == 16 or n > 1024 else 1 << (n - 1).bit_length()


def _factor_layers(n, start, end):
    """Largest number of divisors of any factor in the closed interval."""
    return max((sum(factor % i == 0 for i in range(1, factor + 1))
                for factor in range(start, min(n, end) + 1) if n % factor == 0), default=0)


def _core_span(n, mapped, workers):
    """Walk toward the mapped extent until the L0 and L1 factor tests pass."""
    width = ceil_div(n, workers)
    limit = ceil_div(mapped, workers)
    while width != limit:
        if width <= 8:
            return width
        small = _factor_layers(width, 1, 64)
        if small > 2 and (width <= 128 or small + _factor_layers(width, 65, 128) > 4):
            return width
        width += 1 if width < limit else -1
    return limit


def _partition_load(m, n, k, wm, wn, rows, columns, *, widened):
    """CalcLoadSize in units of 512-byte BF16 fragments divided by K."""
    # The trial block for L1 traffic differs from the one for loop count.
    capacity = _FACTOR_L1_BYTES // _FRAGMENT_BYTES
    width = min(16, columns)
    height = min(16, rows, 128 // width)
    panel = min(k, 64 // max(height, width))
    if min(rows + columns, rows + 2 * width, columns + 2 * height) * k <= capacity:
        return m * wn + n * wm
    m_groups = ceil_div(m, height)
    n_groups = ceil_div(n, width)
    if 2 * min(height * k + width * panel, width * k + height * panel) > capacity:
        return m * n_groups + n * m_groups
    if 2 * (height + width) * k <= capacity:
        # Full K on both axes. The host estimates a span by rounding
        # up to a trial block. These estimates never allocate L1.
        # Retain the fractional fragment for these byte quotients.
        span = 2 * k * _FRAGMENT_BYTES
        m1 = ceil_div(_FACTOR_L1_BYTES - width * span, height * span) * height
        n1 = ceil_div(_FACTOR_L1_BYTES - height * span, width * span) * width
        return min(m * wn + n * ceil_div(m, m1), n * wm + m * ceil_div(n, n1))

    loads = []
    if min(rows, 2 * height) * k + 2 * width * panel <= capacity:
        loads.append(m * wn + n * m_groups)
        # UpdateBlockDimCalculator replaces the B span with total B reads
        # before the next signed 32-bit byte calculation in the host code.
        columns = n * m_groups
    b_bytes = (columns * k + 2 * height * panel) * _FRAGMENT_BYTES
    if not widened and b_bytes >= 2**31:
        raise NotImplementedError("Ascend C factor search exceeds signed B transfer arithmetic")
    if b_bytes <= _FACTOR_L1_BYTES or 2 * (width * k + height * panel) <= capacity:
        loads.append(n * wm + m * n_groups)
    return min(loads)


def _axis_factors(extent, mapped, units):
    return {i for i in range(1, min(extent, units) + 1)
            if extent % i == 0 or mapped % i == 0 or units % i == 0}


def _loop_count(rows, columns, k):
    """LoopNumFromSingleCoreToL0 revisits M after growing the N block."""
    width = min(16, columns)
    height = min(rows, 128 // width, 64)
    width = min(columns, 128 // height, 64)
    height = min(rows, 128 // width, 64)
    step = min(k, 64 // max(height, width))
    return ceil_div(rows, height) * ceil_div(columns, width) * ceil_div(k, step)


def _core_shape(m, n, k, units, *, widened):
    """Choose a trial worker rectangle before searching its L0 factors."""
    mapped_m, mapped_n = _mapped_extent(m), _mapped_extent(n)
    point = host_float32(sqrt(host_float32(host_float32(m / n) * units)))
    high_m, high_n = ceil(point), ceil(host_float32(units / point))
    axes_m = _axis_factors(m, mapped_m, units)
    axes_n = _axis_factors(n, mapped_n, units)
    axes_m.update((high_m, units // high_n))
    axes_n.update((high_n, units // high_m))
    best = None
    for wn in sorted(axes_n):
        for wm in sorted(axes_m):
            used = wm * wn
            if not 1 <= used <= units:
                continue
            rows, columns = ceil_div(m, wm), ceil_div(n, wn)
            loops = _loop_count(rows, columns, k)
            load = _partition_load(m, n, k, wm, wn, rows, columns, widened=widened)
            # GetBlockDimHelper can replace an equal-core solution by
            # a lower load even when its loop count is larger.
            if (best is None or (loops, -used) < best[:2]
                    or (-used == best[1] and load < best[2])):
                best = loops, -used, load, wm, wn
    wm, wn = best[3:]
    rows = _core_span(m, mapped_m, wm)
    columns = _core_span(n, mapped_n, wn)
    if ceil_div(m, rows) * ceil_div(n, columns) <= units:
        return rows, columns
    return ceil_div(m, wm), ceil_div(n, wn)


def _near_factors(extent, pivot, limit):
    """First divisor above pivot, then fill two slots from below, on both extents."""
    choices = set()
    for size in (extent, 1 << (extent.bit_length() - 1)):
        above = next((i for i in range(pivot + 1, min(limit, size) + 1) if size % i == 0), None)
        if above is not None:
            choices.add(above)
        remaining = 2 if above is None else 1
        for factor in range(min(size, pivot), 0, -1):
            if size % factor == 0:
                choices.add(factor)
                remaining -= 1
                if not remaining:
                    break
    return sorted(choices, reverse=True)


def _l0_shape(m, n, k, *, n_first):
    """GetL0FactorsCand with double-buffered BF16 inputs and one FP32 accumulator."""
    major, minor = (n, m) if n_first else (m, n)
    best = None
    for u in _near_factors(major, 11, 64):
        limit = min(128 // u, 64)
        for v in _near_factors(minor, limit, limit):
            x, y = (v, u) if n_first else (u, v)
            if n >= 16 and y < 16:
                continue
            depth = 64 // max(x, y)
            for z in _near_factors(k, depth, 64):
                if z > depth:
                    continue
                if min(m, n) * k <= 128:
                    reads = m + n
                elif z == k:
                    reads = min(n + ceil_div(n, y) * m, m + ceil_div(m, x) * n)
                else:
                    reads = ceil_div(m, x) * n + ceil_div(n, y) * m
                # GetFinalMkn uses MTE1 service in fragment units for
                # dispatch only. The predictor retains its own hardware rates.
                transfer = max(6, 2 * x * z) + max(6, 4 * y * z)
                work = x * y * z
                priority = (transfer < work, -reads)
                loops = (z if y > 1 else 1) + (x if z > 1 else 1)
                if (best is None or priority > best[0]
                        or priority == best[0] and (
                            work > best[1] and work * x * y >= best[2]
                            or work == best[1] and loops < best[3])):
                    best = priority, work, work * x * y, loops, (x, y, z)
    return None if best is None else best[-1]


def small_cube_factor_tile(rows, n, k, units, *, widened=False):
    """Return a tile in elements. The launch owner supplies the physical grid."""
    if (not 1 <= rows <= 128 or not 256 <= n < 65536 or n % 128
            or not 512 <= k < 27392 or k % 256 or units != 24):
        raise NotImplementedError("Cube factor search requires small M, N128 and K256 on 24 AICs")
    return _factor_proposal(rows, n, k, units, widened=widened)[2:]


def large_cube_factor_proposal(rows, n, k, units):
    """Return core spans and tile, using wide integer B-load arithmetic.

    This mathematical extension keeps the original small-M search strict.
    Limit both M and K to 2048 fragments and N to fewer than 4096.
    """
    if (not 128 < rows <= 32768 or not 256 <= n < 65536 or n % 128
            or not 512 <= k <= 32768 or k % 256 or units != 24):
        raise NotImplementedError("large Cube factors require M129..32768, N128 and K256 on 24 AICs")
    return _factor_proposal(rows, n, k, units, widened=True)


def _factor_proposal(rows, n, k, units, *, widened):
    m, width, depth = ceil_div(rows, 16), n // 16, k // 16
    local_m, local_n = _core_shape(m, width, depth, units, widened=widened)
    # Each axis resets its local incumbent. The second (N-major) pass
    # overwrites the first only if it has a valid result.
    for n_first in (True, False):
        tile = _l0_shape(local_m, local_n, depth, n_first=n_first)
        if tile is not None:
            return tuple(16 * size for size in (local_m, local_n, *tile))
    raise NotImplementedError("no Cube factor tile fits the L0 buffers")


def _core_intensity(m, n, wm, wn, units, tm, tn):
    """CalcComputeIntensity, ND A and transposed B with no alignment penalty."""
    # SetFixSplit overrides the two output axes. BF16 keeps K64.
    # Preserve CalcTotalCycleMemory's FP32 accumulation for all four corners.
    mt, mr = divmod(ceil_div(m, wm), tm)
    nt, nr = divmod(ceil_div(n, wn), tn)
    work = traffic = 0
    for x, y, count in ((tm, tn, mt * nt), (tm, nr, mt),
                        (mr, tn, nt), (mr, nr, 1)):
        if x and y and count:
            # One Cube operation covers 16x16x16. Two BF16 input panels.
            work = host_float32(work + host_float32(x * y * 64 * count / 4096))
            traffic = host_float32(traffic + host_float32((x + y) * 2 * 64 * count))
    band = host_float32(((units - wm) * tm + (units - wn) * tn) / ((tm + tn) * units))
    return work, host_float32(work / traffic), band


def _prefers_partition(left, right):
    # ComputeIntensity::operator< has two tolerance tests. In particular
    # the one-percent threshold is relative to the right-hand operand.
    work, intensity, band = left
    other_work, other_intensity, other_band = right
    if abs(host_float32(intensity - other_intensity)) > host_float32(1e-4):
        return intensity > other_intensity
    if abs(host_float32(work - other_work)) < host_float32(host_float32(.01) * other_work):
        return band > other_band
    return work < other_work


def cube_partitions(units):
    """GetFactorPairs in ascending M order, including both orientations."""
    return tuple((i, units // i) for i in range(1, units + 1) if units % i == 0)


def unique_cube_partition(m, n, units, *, tile=(128, 256)):
    """Retain a SPLIT_MN proposal only if it strictly beats every other pair."""
    # A tolerance comparator need not be transitive. Do not sort with it.
    scores = {pair: _core_intensity(m, n, *pair, units, *tile) for pair in cube_partitions(units)}
    for pair, score in scores.items():
        if all(_prefers_partition(score, other) and not _prefers_partition(other, score)
               for key, other in scores.items() if key != pair):
            return pair
    return None


def ffn_worker_span(m, n, tm, tn, units):
    """Single-expert KernelTiling from ops-transformer ffn/ffn/op_kernel/ffn.h."""
    # The device compares uint32 areas. Bound all padded products, sums
    # and ceiling numerators before doing the search in Python integers.
    if max(m * (n + tn - 1), 2 * (m + n + tm + tn + units + 16)) >= 2**32:
        return None
    max_rows = ceil_div(m, tm)
    columns = min(ceil_div(n, tn), units)
    rows = min(max_rows, units // columns)

    def width(count):
        return ceil_div(ceil_div(n, count), tn) * tn

    def rectangle(count, span_n):
        span_m = min(m, max(tm, ceil_div(ceil_div(m, count), 16) * 16))
        workers = ceil_div(m, span_m) * ceil_div(n, span_n)
        return (span_m * span_n, workers, span_m + span_n), (span_m, span_n)

    span_n = width(columns)
    best, spans = rectangle(rows, span_n)
    # The initial cutoff uses nominal counts. Subsequent iterations
    # recompute the number of nonempty columns before testing the cutoff.
    if columns * rows <= units // 2:
        return spans
    while columns > 1:
        columns = min(columns - 1, ceil_div(n, span_n + tn))
        span_n = width(columns)
        columns = ceil_div(n, span_n)
        rows = min(max_rows, units // columns)
        if columns * rows <= units // 2:
            break
        rank, candidate = rectangle(rows, span_n)
        if rank < best:
            best, spans = rank, candidate
    return spans


def batch_cube_tile(m, n, units):
    """BatchMatMulV3 TuneBaseMN for one merged BF16 A @ B.T, M <= 128."""
    # Both CalcBaseMN divisors cover M in one aligned block. Aligned
    # N and K are at least 256. NextPower2(N) also caps the first width.
    tm = ceil_div(m, 16) * 16
    minimum = max(min(16384 // tm, 256), 32)
    limit = 1 << ((32768 // tm).bit_length() - 1)

    def width(start):
        best = candidate = start
        while candidate >= minimum:
            # An exact division ends the loop *before* updating best.
            if n % candidate == 0:
                break
            if ceil_div(n, candidate) * candidate < ceil_div(n, best) * best:
                best = candidate
            candidate //= 2
        return min(best, limit)

    def utilization(tn):
        jobs = ceil_div(n, tn)
        return jobs / (ceil_div(jobs, units) * units)

    first, second = width(min(512, 1 << (n - 1).bit_length())), width(256)
    use = utilization(first)
    # Source cutoff from TuneBaseMN. With M fixed the copy ratio
    # 1/M + 1/N strictly decreases with the width of the tile.
    tn = second if use < 0.6 and utilization(second) > use else max(first, second)
    return tm, tn, (16384 // max(tm, tn) // 16) * 16


def _nearest_factor(total, limit):
    """GetNearestFactor for a positive panel budget and count."""
    return next(i for i in range(min(total, limit), 0, -1) if total % i == 0)


def static_cube_windows(m, n, k, tm, tn, tk, l1):
    """Project Ascend C GetMatmulApiTiling onto an aligned BF16 worker.

    Both inputs are ND in GM, B transposed. The persistent program needs
    one M/N block per step, two B slots and whole B windows inside A.
    None leaves the original worker in place.
    """
    # The tiny-M,N specialization has its own depth rule. GetAL1Size
    # and GetBL1Size multiply by 16 bits in uint32 before dividing by 8.
    if max(m, n) <= 16 or max(m, n, 2 * tn) * k * 16 >= 2**32:
        return None
    return _inner_product_windows(m, n, k, tm, tn, tk, l1, static=True)


def host_cube_factors(rows, n, k, units):
    """GetBlockDim, GetL0Factors and GetL1Factors for one local M block.

    Keep the pre-GetSingleShape fragment span for the L1 decision. Exclude
    whole B and multiple M blocks, whose host step or order can differ.
    """
    m, width, tm, tn, tk = _factor_proposal(rows, n, k, units, widened=False)
    if m != tm or k % tk or 2 * (width * k + tm * tk) <= _FACTOR_L1_BYTES:
        return None
    windows = _inner_product_windows(m, width, k, tm, tn, tk, _FACTOR_L1_BYTES, static=False)
    if windows is None:
        return None
    return ceil_div(rows, m), ceil_div(n, width), tm, tn, tk, windows


def _inner_product_windows(m, n, k, tm, tn, tk, l1, *, static):
    """Nested panel factors for packed BF16 with transposed B."""
    a_bytes, b_bytes = 2 * tm * tk, 2 * tn * tk
    panels = k // tk
    m0, n0, k0 = tm // 16, tn // 16, tk // 16
    # MIN_MTE1_LOAD in 16x16 fragments, including the one-fragment cases.
    loops = 32 // ((1 if n0 == 1 else k0) + (1 if k0 == 1 else m0))

    def limit(axis):
        return max(loops, ceil_div(32, axis * k0))

    # GetL1Factor tests both full operands, then full A, then full B.
    # Both-full and B-full use a single B slot.
    left = l1 - 2 * m * k
    if left >= b_bytes:
        if left >= 2 * n * k or m != tm or left < 2 * b_bytes:
            return None
        b = _nearest_factor(panels, min(left // (2 * b_bytes), limit(n0)))
        if b == panels and _nearest_factor(ceil_div(n, tn), left // (2 * b_bytes * b)) > 1:
            return None
        return panels, b, 1
    if 2 * n * k + a_bytes <= l1 or (m > tm and n > tn):
        # With both sides streamed the static template selects M first.
        # Its order is equivalent only on a single row or column of tiles.
        return None

    # The wider base axis has first choice (B on ties). GetKL1NeitherFullLoad
    # in the static template divides by kL0 twice more than the host
    # NeitherFullLoadKforND, which budgets whole panels directly.
    def streamed(first, second, axis):
        outer = _nearest_factor(panels, (l1 - 2 * second) // (2 * first))
        room = l1 - 2 * first * outer
        budget = room // (2 * second * (k0 * k0 if static else 1))
        inner = _nearest_factor(panels, max(1, min(limit(axis), budget)))
        return outer, inner

    if tm > tn:
        a, b = streamed(a_bytes, b_bytes, n0)
    else:
        b, a = streamed(b_bytes, a_bytes, m0)
    # Shrink only the larger window until it divides K and contains
    # integral smaller windows. The cost model requires A outermost.
    if a < b:
        if _nearest_factor(panels // a, b // a) > 1:
            return None
        b = a
    else:
        a = b * _nearest_factor(panels // b, a // b)
    return a, b, 2
