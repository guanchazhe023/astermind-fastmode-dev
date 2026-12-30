"""Source-derived CANN GEMM scheduling primitives shared with prediction."""

from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import runtime_lru_cache

from dataclasses import dataclass
import math

from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import CannGemmLaunchProgram


_CANN_REFERENCE_L2_BYTES = 192 * 1024 * 1024
_CANN_L2_REGION_LIMIT_BYTES = 100 * 1024 * 1024
_BF16_BYTES = 2
_CUBE_EDGE = 16
_L2_CACHE_LINE_BYTES = 512


@dataclass(frozen=True)
class CannGemmDescriptorTrace:
    """Physical requests emitted by persistent CANN GEMM workers."""

    access_keys: tuple[int, ...]
    access_sizes: tuple[int, ...]
    accounted_accesses: tuple[bool, ...]
    descriptor_count: int
    bypass_dram_bytes: int

    @property
    def l2_requested_bytes(self) -> int:
        """Return operand read bytes, excluding output replacement events."""

        return sum(
            size for size, accounted in zip(
                self.access_sizes, self.accounted_accesses)
            if accounted)

    @property
    def output_cache_access_bytes(self) -> int:
        """Return cache-line bytes touched by source-ordered output writes."""

        return sum(
            size for size, accounted in zip(
                self.access_sizes, self.accounted_accesses)
            if not accounted)

    @property
    def output_cache_access_count(self) -> int:
        """Return the number of source-ordered output cache accesses."""

        return sum(not accounted for accounted in self.accounted_accesses)

    def operand_accounting_mask(self, operand: str) -> tuple[bool, ...]:
        """Select one operand while retaining every replacement event."""

        tags = {"a": 0, "b": 1}
        if operand not in tags:
            raise ValueError("CANN GEMM trace operand must be 'a' or 'b'")
        tag = tags[operand]
        return tuple(
            accounted and (key >> 61) == tag
            for key, accounted in zip(
                self.access_keys, self.accounted_accesses)
        )


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def cann_gemm_k_panel_loads(
        single_core_k: int, base_k: int, a_k_extent: int, b_k_extent: int,
        shift_inwards_outer_k: bool):
    """Yield (K start, load A, load B) in persistent worker issue order."""
    if shift_inwards_outer_k:
        # The larger A1 panel owns the outer split. Each of its B1 loads
        # uses that same shifted origin. The B L0 zero mask follows the loads.
        for outer in range(0, single_core_k, a_k_extent):
            outer_start = min(outer, single_core_k - a_k_extent)
            for inner in range(0, a_k_extent, b_k_extent):
                yield outer_start + inner, inner == 0, True
        return

    for start in range(0, single_core_k, base_k):
        load_a = start % a_k_extent == 0
        load_b = start % b_k_extent == 0
        if load_a or load_b:
            yield start, load_a, load_b

def cann_gemm_guards_single_m_tile(m, n, k, base_m, single_core_m, worker_grid_m):
    """CANN 8.5.1 BF16 ND linear with one unaligned M tile and aligned N/K."""
    return (0 < m < _CUBE_EDGE and base_m == single_core_m == _CUBE_EDGE
            and worker_grid_m == 1 and n % _CUBE_EDGE == 0 and k % _CUBE_EDGE == 0)


def cann_gemm_worker_row_starts(raw_extent, worker_extent, worker_count, *, guard_tail):
    """Origins in the aligned output grid, with the CANN ND tail policy."""

    aligned_extent = _align_up(raw_extent, _CUBE_EDGE)
    return tuple(
        worker * worker_extent if guard_tail
        else max(0, min(worker * worker_extent, aligned_extent - worker_extent))
        for worker in range(worker_count))


def _persistent_worker_layout(
        program: CannGemmLaunchProgram, m: int, n: int, k: int,
        element_bytes: int) -> tuple[int, bool, tuple[int, ...], tuple[int, ...]]:
    if not isinstance(program, CannGemmLaunchProgram):
        raise TypeError("CANN GEMM descriptor trace requires a launch program")
    values = {"m": m, "n": n, "k": k, "element_bytes": element_bytes}
    invalid_types = {
        name: value for name, value in values.items()
        if isinstance(value, bool) or not isinstance(value, int)
    }
    if invalid_types:
        raise TypeError(
            f"CANN GEMM descriptor trace inputs must be integers: "
            f"{invalid_types}")
    invalid_values = {
        name: value for name, value in values.items() if value <= 0
    }
    if invalid_values:
        raise ValueError(
            f"CANN GEMM descriptor trace inputs must be positive: "
            f"{invalid_values}")
    if program.shift_inwards_outer_k and (
            program.single_core_k != k or element_bytes != _BF16_BYTES
            or m % _CUBE_EDGE or n % _CUBE_EDGE or k % _CUBE_EDGE):
        raise ValueError("CANN shifted K tail requires aligned dense BF16 operands")
    if program.traversal_order != "persistent_n_then_m":
        raise ValueError(
            "CANN persistent descriptor trace requires worker-local N/M order")
    for extent, base, name in (
            (program.single_core_m, program.base_m, "M"),
            (program.single_core_n, program.base_n, "N")):
        if extent % base:
            raise ValueError(
                f"CANN GEMM worker {name} extent is not base-tile aligned")
    if (program.single_core_k % program.base_k
            or program.a_l1_k_tiles * program.base_k
                > program.single_core_k
            or program.b_l1_k_tiles * program.base_k
                > program.single_core_k):
        raise ValueError("CANN GEMM worker K program is not base-tile aligned")

    aligned_m = _align_up(m, _CUBE_EDGE)
    aligned_n = _align_up(n, _CUBE_EDGE)
    aligned_k = _align_up(k, _CUBE_EDGE)
    for extent, grid, dimension, name in (
            (program.single_core_m, program.worker_grid_m, aligned_m, "M"),
            (program.single_core_n, program.worker_grid_n, aligned_n, "N"),
            (program.single_core_k, program.worker_grid_k, aligned_k, "K")):
        if extent * grid < dimension:
            raise ValueError(
                f"CANN GEMM worker {name} extent does not cover its dimension")

    # The aligned program may keep all AICs active when the last rectangles
    # map to the same shifted-in tail.  That deliberate overlap is represented by
    # the min(..., dimension - extent) starts below; it is not an empty worker
    # and must remain in the physical descriptor stream.

    guarded = cann_gemm_guards_single_m_tile(
        m, n, k, program.base_m, program.single_core_m, program.worker_grid_m)
    m_starts = cann_gemm_worker_row_starts(
        m, program.single_core_m, program.worker_grid_m, guard_tail=False)
    n_starts = cann_gemm_worker_row_starts(
        n, program.single_core_n, program.worker_grid_n, guard_tail=guarded)
    return aligned_k, guarded, m_starts, n_starts


def cann_gemm_persistent_operand_bytes(
        program: CannGemmLaunchProgram, m: int, n: int, k: int,
        element_bytes: int) -> tuple[int, int]:
    """Sum single-partition A1/B1 requests without expanding the cache trace."""
    _, _, m_starts, n_starts = _persistent_worker_layout(
        program, m, n, k, element_bytes)
    if program.split_k != 1:
        raise ValueError("persistent operand totals require one K partition")

    # Each descriptor covers a whole step of base tiles. Only the physical
    # ND boundary clips that step, even when the last worker overlaps a peer.
    a_span = _align_up(program.single_core_m, program.base_m * program.step_m)
    b_span = _align_up(program.single_core_n, program.base_n * program.step_n)
    a_rows = sum(min(a_span, max(0, m - start)) for start in m_starts)
    b_rows = sum(min(b_span, max(0, n - start)) for start in n_starts)

    # A full K panel survives the local N loop. B is loaded per local M
    # tile. Both operands repeat the same K tail for nested shifted panels.
    full_a = program.a_l1_k_tiles * program.base_k == program.single_core_k
    a_repeats = 1 if full_a else program.single_core_n // program.base_n
    b_repeats = program.single_core_m // program.base_m
    row_bytes = (program.issued_k_extent if program.shift_inwards_outer_k else k) * element_bytes
    return (a_rows * program.worker_grid_n * a_repeats * row_bytes,
            b_rows * program.worker_grid_m * b_repeats * row_bytes)


def cann_gemm_persistent_descriptor_trace(
        program: CannGemmLaunchProgram, m: int, n: int, k: int,
        element_bytes: int) -> CannGemmDescriptorTrace:
    """Expand a V2 persistent-worker program into physical A/B L1 requests.

    The CANN schedule assigns each AIC one M/N rectangle.  Non-factorial tails
    normally shift inward. The unaligned single-M-tile ND schedule guards
    the B and output tails. Its A1 copies retain their outer loop, including
    at an empty N tile, and fetch only the allocated A rows. Local A1
    padding and the M=1 pre-clear consume no external operand bytes.
    """

    aligned_k, guarded, m_starts, n_starts = _persistent_worker_layout(
        program, m, n, k, element_bytes)
    worker_outputs: list[tuple[tuple[int, int, int, int], ...]] = []
    worker_k_starts: list[int] = []
    mn_workers = program.worker_grid_m * program.worker_grid_n
    for worker in range(program.aic_workers):
        k_worker, mn_worker = divmod(worker, mn_workers)
        n_worker, m_worker = divmod(mn_worker, program.worker_grid_m)
        m_start = m_starts[m_worker]
        n_start = n_starts[n_worker]
        outputs = tuple(
            (m_start + local_m, n_start + local_n, local_m, local_n)
            for local_n in range(0, program.single_core_n, program.base_n)
            for local_m in range(0, program.single_core_m, program.base_m)
        )
        worker_outputs.append(outputs)
        worker_k_starts.append(max(0, min(
            k_worker * program.single_core_k,
            aligned_k - program.single_core_k)))

    access_keys: list[int] = []
    access_sizes: list[int] = []
    accounted_accesses: list[bool] = []
    descriptor_count = 0
    bypass_dram_bytes = 0

    def append_descriptor(
            operand: str, outer_start: int, outer_extent: int,
            k_start: int, k_extent: int) -> None:
        nonlocal descriptor_count, bypass_dram_bytes
        if operand == "a":
            physical_outer = m
            operand_tag = 0
        elif operand == "b":
            physical_outer = n
            operand_tag = 1 << 61
        else:
            raise ValueError(f"unsupported GEMM operand: {operand!r}")
        # Cube aligns its L1/L0 tile, but ND sources in GM contain only the
        # logical rows and columns encoded separately in the tiling payload.
        outer_extent = max(0, min(outer_extent, physical_outer - outer_start))
        k_extent = max(0, min(k_extent, k - k_start))
        if not outer_extent or not k_extent:
            return
        descriptor_count += 1
        descriptor_bytes = outer_extent * k_extent * element_bytes
        if not program.operand_uses_l2(operand):
            bypass_dram_bytes += descriptor_bytes
            return
        for outer in range(
                outer_start, outer_start + outer_extent, _CUBE_EDGE):
            for inner_k in range(
                    k_start, k_start + k_extent, program.base_k):
                current_k = min(program.base_k, k_start + k_extent - inner_k)
                key = operand_tag | (outer // _CUBE_EDGE << 32) | (
                    inner_k // program.base_k)
                access_keys.append(key)
                current_outer = min(_CUBE_EDGE, outer_start + outer_extent - outer)
                access_sizes.append(current_outer * current_k * element_bytes)
                accounted_accesses.append(True)

    def append_output_tile(m_start: int, n_start: int) -> None:
        """Insert the cache lines allocated by one completed FixPipe tile."""

        current_m = min(program.base_m, m - m_start)
        current_n = min(program.base_n, n - n_start)
        if current_m <= 0 or current_n <= 0:
            return
        output_tag = 2 << 61
        for row in range(m_start, m_start + current_m):
            byte_start = (row * n + n_start) * element_bytes
            byte_end = byte_start + current_n * element_bytes
            first_line = byte_start // _L2_CACHE_LINE_BYTES
            final_line = (byte_end - 1) // _L2_CACHE_LINE_BYTES
            for line in range(first_line, final_line + 1):
                access_keys.append(output_tag | line)
                access_sizes.append(_L2_CACHE_LINE_BYTES)
                accounted_accesses.append(False)

    maximum_outputs = max(len(outputs) for outputs in worker_outputs)
    a_k_extent = program.a_l1_k_tiles * program.base_k
    b_k_extent = program.b_l1_k_tiles * program.base_k
    full_a_resident = a_k_extent == program.single_core_k
    panel_loads = tuple(cann_gemm_k_panel_loads(
        program.single_core_k, program.base_k, a_k_extent, b_k_extent,
        program.shift_inwards_outer_k))
    for output_index in range(maximum_outputs):
        for relative_k, load_a, load_b in panel_loads:
            for worker, outputs in enumerate(worker_outputs):
                if output_index >= len(outputs):
                    continue
                m_start, n_start, local_m, local_n = outputs[output_index]
                k_start = worker_k_starts[worker] + relative_k
                if ((not full_a_resident or local_n == 0)
                        and local_m
                            % (program.base_m * program.step_m) == 0
                        and load_a):
                    append_descriptor(
                        "a", m_start, program.base_m * program.step_m,
                        k_start, min(a_k_extent, aligned_k - k_start))
                if ((not guarded or n_start < n)
                        and local_n % (program.base_n * program.step_n) == 0
                        and load_b):
                    append_descriptor(
                        "b", n_start, program.base_n * program.step_n,
                        k_start, min(b_k_extent, aligned_k - k_start))
        if program.split_k == 1:
            for outputs in worker_outputs:
                if output_index >= len(outputs):
                    continue
                m_start, n_start, _, _ = outputs[output_index]
                append_output_tile(m_start, n_start)

    return CannGemmDescriptorTrace(
        access_keys=tuple(access_keys),
        access_sizes=tuple(access_sizes),
        accounted_accesses=tuple(accounted_accesses),
        descriptor_count=descriptor_count,
        bypass_dram_bytes=bypass_dram_bytes,
    )


@runtime_lru_cache(maxsize=8)
def cann_gemm_source_tile_assignments(
        m_tiles: int, n_tiles: int, m_l2_regions: int, n_l2_regions: int,
        m_l2_block: int, n_l2_block: int,
        traversal_order: str,
        aic_workers: int) -> tuple[tuple[int, int, int], ...]:
    """Expand CANN's region schedule into ``(worker, M, N)`` assignments."""

    for name, value in (
            ("m_tiles", m_tiles), ("n_tiles", n_tiles),
            ("m_l2_regions", m_l2_regions),
            ("n_l2_regions", n_l2_regions),
            ("m_l2_block", m_l2_block), ("n_l2_block", n_l2_block),
            ("aic_workers", aic_workers)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"CANN GEMM source order {name} must be an integer")
        if value <= 0:
            raise ValueError(f"CANN GEMM source order {name} must be positive")
    if traversal_order not in ("m_then_n_snake", "n_then_m_snake"):
        raise ValueError("CANN GEMM source order traversal is unsupported")

    result = []
    block_start = 0
    for region in range(m_l2_regions * n_l2_regions):
        if traversal_order == "m_then_n_snake":
            m_region, n_position = divmod(region, n_l2_regions)
            n_region = n_l2_regions - n_position - 1 if m_region % 2 else n_position
        else:
            n_region, m_position = divmod(region, m_l2_regions)
            m_region = m_l2_regions - m_position - 1 if n_region % 2 else m_position
        m_base = m_region * m_l2_block
        n_base = n_region * n_l2_block
        # UpdateBlockCnt clips the final rectangle before InitBlockIndex
        # distributes its tiles. BlockIdxEnd carries its remainder forward.
        m_count = min(m_l2_block, m_tiles - m_base)
        n_count = min(n_l2_block, n_tiles - n_base)
        if m_count <= 0 or n_count <= 0:
            continue
        tiles_per_region = m_count * n_count
        rounds = math.ceil(tiles_per_region / aic_workers)
        skew_period = math.lcm(m_count, n_count)
        for round_index in range(rounds):
            for worker in range(aic_workers):
                local = (worker - block_start) % aic_workers + round_index * aic_workers
                if local >= tiles_per_region:
                    continue
                skew = local // skew_period
                if traversal_order == "m_then_n_snake":
                    local_m = local % m_count
                    local_n = (local + skew) % n_count
                else:
                    local_m = (local + skew) % m_count
                    local_n = local % n_count
                result.append((worker, m_base + local_m, n_base + local_n))
        block_start = (block_start + tiles_per_region) % aic_workers
    expected = {
        (m_index, n_index)
        for m_index in range(m_tiles)
        for n_index in range(n_tiles)
    }
    actual = {(m_index, n_index) for _, m_index, n_index in result}
    if len(result) != len(expected) or actual != expected:
        raise ValueError("CANN GEMM L2 regions do not cover output tiles once")
    return tuple(result)


def cann_gemm_source_tile_order(
        m_tiles: int, n_tiles: int, m_l2_regions: int, n_l2_regions: int,
        m_l2_block: int, n_l2_block: int,
        traversal_order: str, aic_workers: int) -> tuple[tuple[int, int], ...]:
    """Expand CANN's region/round/worker mapping into output-tile order."""

    return tuple(
        (m_index, n_index)
        for _, m_index, n_index in cann_gemm_source_tile_assignments(
            m_tiles, n_tiles, m_l2_regions, n_l2_regions,
            m_l2_block, n_l2_block, traversal_order, aic_workers)
    )


def derive_cann_matmul_v3_l2_region_schedule(
        m: int, n: int, k: int, tile_m: int, tile_n: int,
        compute_units: int, l2_size_bytes: int,
        element_bytes: int = _BF16_BYTES) -> tuple[int, int, int, int]:
    """Reproduce CANN 8.5.1's non-transposed MatMulV3 L2 regions."""

    result = find_cann_matmul_v3_l2_region_schedule(
        m, n, k, tile_m, tile_n, compute_units, l2_size_bytes, element_bytes)
    if result is None:
        raise ValueError("CANN MatMulV3 cannot derive a legal L2 region")
    return result


def find_cann_matmul_v3_l2_region_schedule(
        m: int, n: int, k: int, tile_m: int, tile_n: int,
        compute_units: int, l2_size_bytes: int,
        element_bytes: int = _BF16_BYTES, *,
        transpose_b: bool = False) -> tuple[int, int, int, int] | None:
    """Return None only when no source region meets the capacity and tail constraints."""

    if type(transpose_b) is not bool:
        raise TypeError("CANN MatMulV3 transpose_b must be boolean")
    for name, value in (
            ("m", m), ("n", n), ("k", k), ("tile_m", tile_m),
            ("tile_n", tile_n), ("compute_units", compute_units),
            ("l2_size_bytes", l2_size_bytes),
            ("element_bytes", element_bytes)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"CANN MatMulV3 L2 {name} must be an integer")
        if value <= 0:
            raise ValueError(f"CANN MatMulV3 L2 {name} must be positive")
    if compute_units != 24:
        raise ValueError(
            "CANN MatMulV3 L2 schedule is source-backed for 24 AICs")

    m_tiles = math.ceil(m / tile_m)
    n_tiles = math.ceil(n / tile_n)
    region_limit_bytes = (
        l2_size_bytes * _CANN_L2_REGION_LIMIT_BYTES
        // _CANN_REFERENCE_L2_BYTES)
    total_bytes = (m * k + k * n + m * n) * element_bytes
    if total_bytes <= region_limit_bytes:
        return 1, 1, m_tiles, n_tiles

    if tile_n >= tile_m:
        outer_value, inner_value = n, m
        outer_tile, inner_tile = tile_n, tile_m
        outer_is_n = True
        inner_bad = False
    else:
        outer_value, inner_value = m, n
        outer_tile, inner_tile = tile_m, tile_n
        outer_is_n = False
        # DoL2CacheTiling passes !isBTrans when N is the inner dimension.
        inner_bad = not transpose_b
    maximum_conflict = min(compute_units, 6)
    minimum_conflict = min(compute_units, 3)
    inner_maximum_conflict = (
        minimum_conflict if inner_bad else maximum_conflict)
    outer_minimum_units = compute_units // maximum_conflict
    inner_minimum_units = compute_units // inner_maximum_conflict
    selected = None
    outer_conflict = 0
    inner_conflict = 0
    for outer_units in range(
            compute_units, outer_minimum_units - 1, -1):
        for inner_units in range(
                compute_units, inner_minimum_units - 1, -1):
            outer_regions = max(
                outer_value // (outer_tile * outer_units), 1)
            inner_regions = max(
                inner_value // (inner_tile * inner_units), 1)
            outer_extent = _align_up(
                math.ceil(outer_value / outer_regions), outer_tile)
            inner_extent = _align_up(
                math.ceil(inner_value / inner_regions), inner_tile)
            region_bytes = (
                outer_extent * k + k * inner_extent
                + outer_extent * inner_extent) * element_bytes
            if region_bytes > region_limit_bytes:
                continue
            outer_tail = math.ceil(
                (((outer_value + outer_extent - 1) % outer_extent) + 1)
                / outer_tile)
            inner_tail = math.ceil(
                (((inner_value + inner_extent - 1) % inner_extent) + 1)
                / inner_tile)
            if (outer_tail * maximum_conflict < compute_units
                    or inner_tail * inner_maximum_conflict < compute_units):
                continue
            candidate_outer_conflict = math.ceil(
                compute_units / outer_tail)
            candidate_inner_conflict = math.ceil(
                compute_units / inner_tail)
            if (selected is None
                    or (outer_conflict >= candidate_outer_conflict
                        and inner_conflict >= candidate_inner_conflict)):
                selected = (
                    outer_regions, inner_regions,
                    outer_extent // outer_tile,
                    inner_extent // inner_tile)
                outer_conflict = candidate_outer_conflict
                inner_conflict = candidate_inner_conflict
    if selected is None:
        return None
    _, _, outer_block, inner_block = selected
    # The source search uses provisional region counts only to choose the
    # physical block extents.  Once those extents are fixed, the serialized
    # launch program records the exact number of blocks needed to cover each
    # tile dimension.  Retaining the provisional divisor can manufacture
    # empty tail regions (for example 36 regions for 256 M tiles with an
    # eight-tile block), which changes source order and LRU residency.
    outer_regions = math.ceil(
        (n_tiles if outer_is_n else m_tiles) / outer_block)
    inner_regions = math.ceil(
        (m_tiles if outer_is_n else n_tiles) / inner_block)
    if outer_is_n:
        return inner_regions, outer_regions, inner_block, outer_block
    return outer_regions, inner_regions, outer_block, inner_block
