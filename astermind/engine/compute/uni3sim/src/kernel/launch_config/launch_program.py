"""Typed source programs retained by production launch selection."""

import re
from dataclasses import dataclass, field
from typing import Optional, Tuple


class LaunchProgram:
    """Marker base for immutable, source-derived launch programs."""


def can_shift_cann_k_group(k: int, base_k: int, a_tiles: int, b_tiles: int) -> bool:
    """Check positive panel extents for a partial, nested outer A group."""
    outer = a_tiles * base_k
    return (a_tiles > b_tiles and a_tiles % b_tiles == 0 and k % base_k == 0
            and outer < k and k % outer != 0)


@dataclass(frozen=True)
class CannGemmLaunchProgram(LaunchProgram):
    """Normalized CANN GEMM worker and tile traversal program.

    MatMulV2 and MatMulV3 have different tiling payload ABIs, but both lower
    to this execution contract before they reach the predictor.  Every extent
    is expressed in matrix elements; the predictor therefore has no reason to
    inspect a kernel symbol or tiling key.
    """

    program_kind: str
    aic_workers: int
    worker_grid_m: int
    worker_grid_n: int
    worker_grid_k: int
    single_core_m: int
    single_core_n: int
    single_core_k: int
    base_m: int
    base_n: int
    base_k: int
    depth_a1: int
    depth_b1: int
    a_l1_k_tiles: int
    b_l1_k_tiles: int
    step_m: int
    step_n: int
    m_l2_regions: int
    n_l2_regions: int
    m_l2_block: int
    n_l2_block: int
    traversal_order: str
    a_uses_l2: bool
    b_uses_l2: bool
    split_k: int
    shift_inwards_outer_k: bool = False
    # A and B have packed rank-two BF16 ND source views, ordinary A @ B.T,
    # and zero byte offsets. Older launch records carry no view evidence.
    packed_nd_source_stride_elements: int | None = field(default=None, kw_only=True)
    # Optional source identity retained when a launch is backed by a specific
    # host/device program family. Generic normalized programs may omit it.
    source_identity: str | None = field(default=None, kw_only=True)
    source_provenance: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if (self.source_identity is None) != (self.source_provenance is None):
            raise ValueError(
                "CANN GEMM source identity and provenance must be supplied together")
        if self.source_identity is not None:
            if (not isinstance(self.source_identity, str)
                    or not self.source_identity.strip()
                    or self.source_identity != self.source_identity.strip()):
                raise ValueError(
                    "CANN GEMM source_identity must be a non-empty trimmed string")
            if (not isinstance(self.source_provenance, str)
                    or not self.source_provenance.strip()
                    or self.source_provenance != self.source_provenance.strip()
                    or re.fullmatch(
                        r"[^@\s]+@sha256:[0-9a-f]{64}",
                        self.source_provenance) is None):
                raise ValueError(
                    "CANN GEMM source_provenance must be path@sha256:<64 hex>")
            source_path = self.source_provenance.split("@sha256:", 1)[0]
            if (source_path.startswith(("/", "\\"))
                    or "\\" in source_path
                    or any(part in ("", ".", "..")
                           for part in source_path.split("/"))):
                raise ValueError(
                    "CANN GEMM source_provenance path must be relative and normalized")
        if self.packed_nd_source_stride_elements is not None:
            _require_non_negative_int(
                "CannGemmLaunchProgram.packed_nd_source_stride_elements",
                self.packed_nd_source_stride_elements, positive=True)
        if self.program_kind != "cann_gemm_launch_v1":
            raise ValueError("CannGemmLaunchProgram has an unknown kind")
        for name in (
                "aic_workers", "worker_grid_m", "worker_grid_n",
                "worker_grid_k", "single_core_m", "single_core_n",
                "single_core_k", "base_m", "base_n", "base_k",
                "depth_a1", "depth_b1", "a_l1_k_tiles", "b_l1_k_tiles",
                "step_m", "step_n",
                "m_l2_regions", "n_l2_regions", "m_l2_block",
                "n_l2_block", "split_k"):
            _require_non_negative_int(
                f"CannGemmLaunchProgram.{name}", getattr(self, name),
                positive=True)
        for name in ("a_uses_l2", "b_uses_l2", "shift_inwards_outer_k"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(
                    f"CannGemmLaunchProgram.{name} must be boolean")
        if self.traversal_order not in (
                "persistent_n_then_m", "m_then_n_snake",
                "n_then_m_snake"):
            raise ValueError("CANN GEMM traversal order is unsupported")
        if (self.worker_grid_m * self.worker_grid_n * self.worker_grid_k
                != self.aic_workers):
            raise ValueError("CANN GEMM worker grid does not match AIC count")
        if self.worker_grid_k != self.split_k:
            raise ValueError("CANN GEMM worker K grid differs from split_k")
        if self.shift_inwards_outer_k and (
                self.traversal_order != "persistent_n_then_m" or self.split_k != 1
                or not can_shift_cann_k_group(
                    self.single_core_k, self.base_k, self.a_l1_k_tiles, self.b_l1_k_tiles)):
            raise ValueError("CANN shifted K tail requires nested non-full A/B panels")

    @property
    def issued_k_extent(self) -> int:
        """K elements executed per output tile, including any overlapping final group."""
        if self.shift_inwards_outer_k:
            outer_k = self.base_k * self.a_l1_k_tiles
            return ((self.single_core_k + outer_k - 1) // outer_k) * outer_k
        return self.single_core_k

    def operand_uses_l2(self, operand: str) -> bool:
        """Return the source-selected L2 policy for one matrix operand."""

        cache_fields = {"a": self.a_uses_l2, "b": self.b_uses_l2}
        if operand not in cache_fields:
            raise ValueError("CANN GEMM L2 operand is unsupported")
        return cache_fields[operand]


def _require_non_negative_int(owner: str, value: int, *, positive=False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{owner} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{owner} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{owner} cannot be negative")
    return value


@dataclass(frozen=True)
class StripedCopyProgram(LaunchProgram):
    """Scalar or packed lanes of a block copy, before predicating the final tile.

    Input stride and load size differ for a low-word copy. Each active element
    may require one integer ALU instruction between its load and its store.
    """
    read_bytes: int
    read_stride: int
    write_bytes: int
    values_per_lane: int
    packed_values: int
    integer_conversion: bool

    def __post_init__(self):
        for field in ("read_bytes", "read_stride", "write_bytes", "values_per_lane", "packed_values"):
            _require_non_negative_int(field, getattr(self, field), positive=True)
        if self.read_stride < self.read_bytes or self.values_per_lane % self.packed_values:
            raise ValueError("copy operand stride or lane packing is inconsistent")
        if type(self.integer_conversion) is not bool:
            raise TypeError("copy conversion must declare whether it uses the integer ALU")


@dataclass(frozen=True)
class IndexedRowsProgram(LaunchProgram):
    """One grid stripe per feature slice, visiting one row or looping over IDs."""
    loops_over_rows: bool
    payload_bytes_per_lane: int

    def __post_init__(self):
        if type(self.loops_over_rows) is not bool:
            raise TypeError("indexed-row traversal must be explicit")
        _require_non_negative_int("payload_bytes_per_lane", self.payload_bytes_per_lane, positive=True)


@dataclass(frozen=True)
class BlockStageProgram(LaunchProgram):
    """Ordered source stages for consecutive classes of thread blocks.

    Memory stages use bytes, compute stages use the operations of the named
    service. Repeated blocks share the same program, not a measured duration.
    """
    classes: tuple
    logical_bytes: int
    limitations: tuple

    disjoint_single_pass: bool = False

    def __post_init__(self):
        if type(self.disjoint_single_pass) is not bool:
            raise TypeError("disjoint single-pass memory contract must be boolean")
        _require_non_negative_int("logical_bytes", self.logical_bytes, positive=True)
        if not isinstance(self.classes, tuple) or not self.classes:
            raise ValueError("block stages require nonempty immutable classes")
        if not isinstance(self.limitations, tuple) or not self.limitations or any(
                not isinstance(limit, str) or not limit for limit in self.limitations):
            raise ValueError("block stages require explicit scope")
        transferred = 0
        for group in self.classes:
            if not isinstance(group, tuple) or len(group) != 2:
                raise ValueError("a block class requires an immutable (count, stages) pair")
            count, stages = group
            _require_non_negative_int("block count", count, positive=True)
            if not isinstance(stages, tuple) or not stages:
                raise ValueError("block classes require nonempty immutable stages")
            names = set()
            for stage in stages:
                if not isinstance(stage, tuple) or len(stage) != 3:
                    raise ValueError("each block stage requires an immutable (name, role, demand) tuple")
                name, role, amount = stage
                if not isinstance(name, str) or not name or name in names:
                    raise ValueError("block stage names must be nonempty and unique within a block")
                names.add(name)
                if role not in ("read", "write", "compute_fma", "compute_sfu", "compute_reduction", "compute_alu", "warp_issue", "smem"):
                    raise ValueError("unsupported block stage resource")
                _require_non_negative_int("stage demand", amount, positive=True)
                if role in ("read", "write"):
                    transferred += count * amount
        if self.disjoint_single_pass and transferred != self.logical_bytes:
            raise ValueError("disjoint single-pass stages must conserve unique logical bytes")
        if transferred < self.logical_bytes:
            raise ValueError("block stages do not transfer all declared logical operand bytes")


@dataclass(frozen=True)
class VectorCoreStageProgram(LaunchProgram):
    """Independent vector cores running repeated, ordered local-buffer stages.

    Each class contains (core count, iterations per core, one iteration).
    Memory stages carry bytes and vector stages carry element operations.
    A fixed UB capacity identifies programs whose tiler derives address offsets from the arena size.
    """
    classes: tuple
    live_buffer_bytes: int
    limitations: tuple
    buffered_tile_stages: int = 0
    inactive_cores: int = 0
    requires_all_cores: bool = False
    grid_barriers: tuple = ()
    required_ub_bytes: int | None = None

    def __post_init__(self):
        _require_non_negative_int("live buffer bytes", self.live_buffer_bytes, positive=True)
        if self.required_ub_bytes is not None:
            _require_non_negative_int("required UB capacity", self.required_ub_bytes, positive=True)
            if self.live_buffer_bytes > self.required_ub_bytes:
                raise ValueError("live vector buffers exceed the required UB capacity")
        if not isinstance(self.classes, tuple) or not self.classes:
            raise ValueError("vector core stage classes must be a nonempty tuple")
        _require_non_negative_int("inactive vector cores", self.inactive_cores)
        if type(self.requires_all_cores) is not bool:
            raise TypeError("requires_all_cores must be a boolean")
        if type(self.buffered_tile_stages) is not int or self.buffered_tile_stages not in (0, 2, 3):
            raise ValueError("double-buffered vector tiles require ordered load/store or index/load/store")
        if not isinstance(self.limitations, tuple) or any(
                not isinstance(value, str) or not value for value in self.limitations):
            raise ValueError("vector core program limitations must be immutable text")
        if not isinstance(self.grid_barriers, tuple) or len(set(self.grid_barriers)) != len(self.grid_barriers):
            raise ValueError("vector grid barrier names must be an ordered tuple of unique stage names")
        grid_size = sum(count for count, _, _ in self.classes)
        barrier_specs = tuple(stage for stage in self.classes[0][2] if stage[1].startswith("collective:"))
        if self.grid_barriers and (self.inactive_cores or self.buffered_tile_stages or not self.requires_all_cores):
            raise ValueError("grid barriers require complete, unbuffered participation")
        for count, iterations, stages in self.classes:
            _require_non_negative_int("core count", count, positive=True)
            _require_non_negative_int("iterations per core", iterations, positive=True)
            if not isinstance(stages, tuple) or not stages:
                raise ValueError("each vector core iteration requires ordered stages")
            if self.buffered_tile_stages:
                roles = ("read",) * (self.buffered_tile_stages - 1) + ("write",)
                if iterations != 1 or len(stages) % len(roles) or any(
                        stage[1] != roles[i % len(roles)] for i, stage in enumerate(stages)):
                    raise ValueError("vector double buffering requires complete source DMA tiles")
            markers = tuple(stage for stage in stages if stage[1].startswith("collective:"))
            if (tuple(stage[0] for stage in markers) != self.grid_barriers or markers != barrier_specs
                    or markers and iterations != 1):
                raise ValueError("all vector workers must enter the same barriers once and in order")
            names = set()
            for name, role, amount in stages:
                if not isinstance(name, str) or not name or name in names:
                    raise ValueError("each vector stage must have a distinct name")
                names.add(name)
                if role not in ("read", "write", "vector", "scalar"):
                    from astermind.engine.compute.uni3sim.src.kernel.model_contract import COMPUTE_EXACT_REQUEST_SERVICES_BY_ROLE, TYPED_COMPUTE_SERVICES_BY_ROLE
                    from astermind.engine.compute.uni3sim.src.kernel.component_tree import is_collective_request_service
                    family, sep, service = role.partition(":")
                    if (not sep or not (family in ("collective", "exact") and service in COMPUTE_EXACT_REQUEST_SERVICES_BY_ROLE["compute_vector"]
                                        or family == "serialized" and service in TYPED_COMPUTE_SERVICES_BY_ROLE["compute_vector"])):
                        raise ValueError("vector core stage has an unknown service")
                    if (family == "collective") != is_collective_request_service(service):
                        raise ValueError("collective service requires a grid rendezvous")
                    if family == "collective" and amount != grid_size:
                        raise ValueError("collective request extent must match its entire participating grid")
                _require_non_negative_int("vector core stage demand", amount, positive=True)

    def demand(self, role):
        if role.startswith("collective:"):
            # Every worker enters the same physical rendezvous.
            return sum(amount for _, stage_role, amount in self.classes[0][2] if stage_role == role)
        return sum(count * iterations * amount for count, iterations, stages in self.classes
                   for _, stage_role, amount in stages if stage_role == role)


@dataclass(frozen=True)
class CannGemmTilePipelineProgram(LaunchProgram):
    """Compact CANN GEMM tile program shared by AIC and AIV domains.

    The program retains source-selected scheduling geometry, not a kernel
    identity or an observed duration.  A predictor can therefore execute the
    same analytical tile-pipeline semantics for ordinary and split-K GEMMs
    while accounting for the latter's FP32 workspace handoff.
    """

    program_kind: str
    aic_workers: int
    aiv_workers: int
    single_core_m: int
    single_core_n: int
    single_core_k: int
    base_m: int
    base_n: int
    base_k: int
    depth_a1: int
    depth_b1: int
    step_m: int
    step_n: int
    workspace_buffer_count: int
    partial_element_bytes: int
    scheduler_policy: str
    traversal_order: str
    a1_buffer_slots: int
    b1_buffer_slots: int
    l0a_buffer_slots: int
    l0b_buffer_slots: int
    # Optional content-addressed identity for an exact source-backed
    # MatMulV3 host/device program. Generic tile pipelines may omit it.
    source_identity: str | None = field(default=None, kw_only=True)
    source_provenance: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.program_kind not in {
                "cann_gemm_deterministic_split_k_v1",
                "cann_gemm_single_core_split_k_v1",
        }:
            raise ValueError(
                "CannGemmTilePipelineProgram has an unknown program kind")
        if (self.source_identity is None) != (self.source_provenance is None):
            raise ValueError(
                "CANN GEMM tile source identity and provenance must be supplied together")
        if self.source_identity is not None:
            if (not isinstance(self.source_identity, str)
                    or not self.source_identity.strip()
                    or self.source_identity != self.source_identity.strip()):
                raise ValueError(
                    "CANN GEMM tile source_identity must be a non-empty trimmed string")
            if (not isinstance(self.source_provenance, str)
                    or not self.source_provenance.strip()
                    or self.source_provenance != self.source_provenance.strip()
                    or re.fullmatch(
                        r"[^@\s]+@sha256:[0-9a-f]{64}",
                        self.source_provenance) is None):
                raise ValueError(
                    "CANN GEMM tile source_provenance must be path@sha256:<64 hex>")
            source_path = self.source_provenance.split("@sha256:", 1)[0]
            if (source_path.startswith(("/", "\\"))
                    or "\\" in source_path
                    or any(part in ("", ".", "..")
                           for part in source_path.split("/"))):
                raise ValueError(
                    "CANN GEMM tile source_provenance path must be relative and normalized")
        for name in (
                "aic_workers", "aiv_workers", "single_core_m",
                "single_core_n", "single_core_k", "base_m", "base_n",
                "base_k", "depth_a1", "depth_b1", "step_m", "step_n",
                "workspace_buffer_count", "partial_element_bytes"):
            _require_non_negative_int(
                f"CannGemmTilePipelineProgram.{name}", getattr(self, name),
                positive=True)
        if self.aiv_workers != 2 * self.aic_workers:
            raise ValueError(
                "CANN deterministic split-K requires the source 1:2 "
                "AIC/AIV mapping")
        if self.single_core_m % self.base_m:
            raise ValueError("CANN GEMM single_core_m must be tiled by base_m")
        if self.single_core_n % self.base_n:
            raise ValueError("CANN GEMM single_core_n must be tiled by base_n")
        if self.single_core_k % self.base_k:
            raise ValueError("CANN GEMM single_core_k must be tiled by base_k")
        if self.program_kind == "cann_gemm_deterministic_split_k_v1":
            expected_workspace_buffers = 2
        elif self.program_kind == "cann_gemm_single_core_split_k_v1":
            expected_workspace_buffers = 1
        else:
            raise AssertionError("validated CANN GEMM program kind disappeared")
        if self.workspace_buffer_count != expected_workspace_buffers:
            raise ValueError(
                "CANN GEMM source program has an invalid workspace buffer "
                "count")
        if self.partial_element_bytes != 4:
            raise ValueError(
                "CANN deterministic split-K partials must be FP32")
        if self.scheduler_policy not in {
                "l2_split_matmul", "n_buffer_33",
                "single_core_split_k", "source_policy_unmodeled"}:
            raise ValueError("CANN GEMM scheduler policy is unsupported")
        if self.traversal_order not in {"n_then_m", "unmodeled"}:
            raise ValueError("CANN GEMM tile traversal order is unsupported")
        for name in (
                "a1_buffer_slots", "b1_buffer_slots", "l0a_buffer_slots",
                "l0b_buffer_slots"):
            _require_non_negative_int(
                f"CannGemmTilePipelineProgram.{name}", getattr(self, name))
        if self.scheduler_policy == "n_buffer_33":
            if self.program_kind != "cann_gemm_deterministic_split_k_v1":
                raise ValueError(
                    "NBuffer33 requires CANN deterministic split-K")
            if self.traversal_order != "n_then_m":
                raise ValueError("NBuffer33 traversal must be N then M")
            if (self.a1_buffer_slots, self.b1_buffer_slots,
                    self.l0a_buffer_slots, self.l0b_buffer_slots) != (
                        3, 2, 2, 2):
                raise ValueError(
                    "NBuffer33 requires source-defined 3A1/2B1/2L0 slots")
        elif self.scheduler_policy == "l2_split_matmul":
            if self.program_kind != "cann_gemm_deterministic_split_k_v1":
                raise ValueError(
                    "L2-split Matmul requires CANN deterministic split-K")
            if self.traversal_order != "n_then_m":
                raise ValueError(
                    "L2-split Matmul traversal must be N then M")
            if (self.a1_buffer_slots, self.b1_buffer_slots,
                    self.l0a_buffer_slots, self.l0b_buffer_slots) != (
                        1, 2, 2, 2):
                raise ValueError(
                    "L2-split Matmul requires source-defined "
                    "1A1/2B1/2L0 slots")
        elif self.scheduler_policy == "single_core_split_k":
            if self.program_kind != "cann_gemm_single_core_split_k_v1":
                raise ValueError(
                    "single-core split-K policy requires its CANN program")
            if self.traversal_order != "n_then_m":
                raise ValueError(
                    "single-core split-K traversal must be N then M")
            expected_a1_slots = 3 if self.step_m == 3 else 2
            if (self.a1_buffer_slots, self.b1_buffer_slots,
                    self.l0a_buffer_slots, self.l0b_buffer_slots) != (
                        expected_a1_slots, 2, 2, 2):
                raise ValueError(
                    "single-core split-K requires its source-defined "
                    "A1/B1/L0 slots")
        elif (self.traversal_order != "unmodeled"
              or any((self.a1_buffer_slots, self.b1_buffer_slots,
                      self.l0a_buffer_slots, self.l0b_buffer_slots))):
            raise ValueError(
                "unmodeled CANN scheduler cannot claim buffer ownership")


@dataclass(frozen=True)
class FiaCrossDomainTask(LaunchProgram):
    """One source-ordered FIA MM1/Vec1/MM2/Vec2 main task."""

    b_n2: int
    g_s1: int
    s2: int
    actual_m: int
    actual_s2: int
    is_head_first: bool
    is_head_last: bool
    is_s2_split_core: bool

    def __post_init__(self) -> None:
        for name in ("b_n2", "g_s1", "s2"):
            _require_non_negative_int(
                f"FiaCrossDomainTask.{name}", getattr(self, name))
        for name in ("actual_m", "actual_s2"):
            _require_non_negative_int(
                f"FiaCrossDomainTask.{name}", getattr(self, name),
                positive=True)
        for name in (
                "is_head_first", "is_head_last", "is_s2_split_core"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"FiaCrossDomainTask.{name} must be boolean")


@dataclass(frozen=True)
class FiaCrossDomainAicGroupProgram(LaunchProgram):
    """Ordered FIA tasks owned by one AIC and its two physical AIVs."""

    aic_group: int
    aiv_workers: Tuple[int, int]
    tasks: Tuple[FiaCrossDomainTask, ...]

    def __post_init__(self) -> None:
        _require_non_negative_int(
            "FiaCrossDomainAicGroupProgram.aic_group", self.aic_group)
        if (not isinstance(self.aiv_workers, tuple)
                or len(self.aiv_workers) != 2):
            raise TypeError(
                "FiaCrossDomainAicGroupProgram.aiv_workers must be a pair")
        if any(
                isinstance(value, bool) or not isinstance(value, int)
                or value < 0 for value in self.aiv_workers):
            raise ValueError(
                "FiaCrossDomainAicGroupProgram AIV workers must be "
                "non-negative integers")
        if self.aiv_workers != (
                2 * self.aic_group, 2 * self.aic_group + 1):
            raise ValueError(
                "FiaCrossDomainAicGroupProgram must use the source 1:2 "
                "AIC/AIV mapping")
        if not isinstance(self.tasks, tuple) or not self.tasks:
            raise TypeError(
                "FiaCrossDomainAicGroupProgram.tasks must be a non-empty "
                "tuple")
        if any(not isinstance(value, FiaCrossDomainTask)
               for value in self.tasks):
            raise TypeError(
                "FiaCrossDomainAicGroupProgram.tasks must contain "
                "FiaCrossDomainTask")


@dataclass(frozen=True)
class FiaCrossDomainLaunchProgram(LaunchProgram):
    """Complete CANN FIA 1:2 three-handoff source program."""

    program_kind: str
    aic_groups: Tuple[FiaCrossDomainAicGroupProgram, ...]

    def __post_init__(self) -> None:
        if self.program_kind != "cann_fia_1_2_three_handoff_v1":
            raise ValueError(
                "FiaCrossDomainLaunchProgram has an unknown program kind")
        if not isinstance(self.aic_groups, tuple) or not self.aic_groups:
            raise TypeError(
                "FiaCrossDomainLaunchProgram.aic_groups must be a non-empty "
                "tuple")
        if any(not isinstance(value, FiaCrossDomainAicGroupProgram)
               for value in self.aic_groups):
            raise TypeError(
                "FiaCrossDomainLaunchProgram.aic_groups must contain "
                "FiaCrossDomainAicGroupProgram")
        actual_groups = tuple(group.aic_group for group in self.aic_groups)
        expected_groups = tuple(range(len(self.aic_groups)))
        if actual_groups != expected_groups:
            raise ValueError(
                "FiaCrossDomainLaunchProgram AIC groups must be consecutive")


def gemm_raster_fits(m_tiles, n_tiles, k_steps, splits, *, entries=None):
    """Bounds of simulate_gemm_tile_program_window, before allocating a traversal.

    A/B keys reserve 24 bits for the panel. C keys reserve 22 bits per
    output coordinate and 18 bits for the slice. The native traversal
    indexes triples with signed int32 offsets. Partial replays pass their
    actual length. A standalone traversal has no K extent yet.
    """
    count = m_tiles * n_tiles * splits if entries is None else entries
    return (0 < m_tiles <= 2**22 and 0 < n_tiles <= 2**22
            and 0 < splits <= 2**18 and (k_steps is None or splits <= k_steps <= 2**24)
            and 0 < 3 * count <= 2**31)


def gemm_raster_shape(rows, n, k, tm, tn, tk, splits, *, entries=None):
    """Validate the native extents and integer K ceiling before replay."""
    mt, nt = -(-rows // tm), -(-n // tn)
    if (max(rows, n, tm, tn, k + tk) >= 2**31
            or not gemm_raster_fits(mt, nt, -(-k // tk), splits, entries=entries)):
        raise ValueError("GEMM raster exceeds the key or schedule encoding or has too many K slices")
    return mt, nt


@dataclass(frozen=True)
class GpuCtaRasterProgram(LaunchProgram):
    """Vendor CTA-to-tile raster map retained by a GPU GEMM launch.

    A GPU GEMM launch names one output tile and K slice per CTA, but the CTA
    index is not that tile: each library applies its own reversible map first.
    ``convention`` names the map, ``log_group`` the log2 width of its grouped
    axis, and ``serpentine`` whether alternate groups walk the ungrouped axis
    backwards.  Every field is a discrete launch fact; nothing here depends on
    a measured duration or traffic.

    ``cublaslt_m_group`` keeps one CTA per
    output tile and bands ``blockIdx.y``; the two ``cutlass_*_group`` maps
    instead widen one grid axis by the group and fold the other, so the grid
    shape states the group itself and a launch that exposes such a grid
    decodes its own map.  ``none`` is the direct grid raster. The explicit
    ``inductor_m_group`` reference reorders the same grid in eight-row
    bands. A short final band can start at a nonzero row within the band.
    ``ogs_m_group`` uses those bands on a flat grid, with the K slice
    varying fastest. Slice s reads panels s, s + k_slices, ... . For
    complete panels, a bijective renaming of the cache objects puts the
    longer slices first without changing any equality or reuse distance.
    ``ogs_persistent`` uses that logical order with a single slice. Each
    worker takes every grid.x-th tile, starting at its own physical ID.

    ``cluster_m_group`` and ``cluster_n_group`` enumerate persistent output
    cluster jobs. Their observed ``group_size`` is an integer, including
    non-power-of-two widths, and the final band keeps its complete remainder.
    The predictor supplies cluster tile counts rather than CTA tile counts;
    the physical worker grid remains on LaunchConfig. For a uniform split,
    each slice covers ceil(K tiles / slices) consecutive tiles. Global reads
    stop at the logical K extent and TMA zero-fills the remaining cells.
    A direct grid can assign the remainder to its first K slices. Otherwise
    the default raster replay uses floor(s * panels / slices) boundaries.
    """

    convention: str
    log_group: int
    serpentine: bool
    k_slices: int
    group_size: Optional[int] = None
    # A raster alone does not identify packed weights, scale tensors or an
    # epilogue. Plain producers may bind a single dtype for all three operands.
    dense_operand_dtype: Optional[str] = None
    uniform_split_k_tiles: bool = False
    long_first_split_k_tiles: bool = False
    # Physical X of an explicitly oriented matrix program. A captured
    # cluster size alone does not establish an output-axis mapping.
    cluster_x_axis: Optional[str] = None

    def __post_init__(self) -> None:
        if self.dense_operand_dtype not in (None, "bf16", "fp16", "fp32"):
            raise ValueError("unsupported dense matrix operand dtype")
        if self.convention not in (
                "none", "inductor_m_group", "ogs_m_group", "ogs_persistent", "cublaslt_m_group", "cutlass_n_group",
                "cutlass_m_group", "cluster_m_group", "cluster_n_group"):
            raise ValueError("GPU CTA raster convention is unsupported")
        _require_non_negative_int(
            "GpuCtaRasterProgram.k_slices", self.k_slices, positive=True)
        _require_non_negative_int(
            "GpuCtaRasterProgram.log_group", self.log_group)
        if not isinstance(self.uniform_split_k_tiles, bool):
            raise TypeError("GPU raster uniform_split_k_tiles must be boolean")
        if self.uniform_split_k_tiles and (
                not self.is_cluster_grouped or self.k_slices == 1):
            raise ValueError("uniform raster K tiles require a split cluster program")
        if not isinstance(self.long_first_split_k_tiles, bool):
            raise TypeError("GPU raster long_first_split_k_tiles must be boolean")
        if self.cluster_x_axis is not None and (
                not self.is_cluster_grouped or self.cluster_x_axis not in ("m", "n")):
            raise ValueError("physical X must name the m or n axis of a cluster raster")
        if self.long_first_split_k_tiles and (not self.is_direct_grid or self.k_slices == 1):
            raise ValueError("long-first raster K tiles require a split direct grid")
        if self.log_group > 15:
            raise ValueError("GPU CTA raster group exceeds the launch domain")
        if not isinstance(self.serpentine, bool):
            raise TypeError("GpuCtaRasterProgram.serpentine must be boolean")
        if self.is_cluster_grouped:
            if self.group_size is None:
                raise ValueError("cluster raster requires observed group_size")
            _require_non_negative_int(
                "GpuCtaRasterProgram.group_size", self.group_size, positive=True)
            if self.log_group != 0:
                raise ValueError("cluster raster uses group_size, not log_group")
        elif self.group_size is not None:
            raise ValueError("CTA raster does not accept cluster group_size")
        if self.convention == "none" and (
                self.log_group or self.serpentine):
            raise ValueError(
                "a direct CTA raster declares no group or serpentine")
        if self.convention in ("inductor_m_group", "ogs_m_group", "ogs_persistent") and (
                self.log_group != 3 or self.serpentine):
            raise ValueError("row bands require eight rows without reversal")
        if self.convention == "ogs_persistent" and self.k_slices != 1:
            raise ValueError("persistent OGS requires a single K slice")
        if self.convention in ("ogs_m_group", "ogs_persistent") and (
                self.dense_operand_dtype not in ("fp16", "bf16")
                or self.long_first_split_k_tiles != (self.k_slices > 1)):
            raise ValueError("OGS requires dense 16-bit operands and interleaved K panels")
        if self.convention.startswith("cutlass_") and self.serpentine:
            raise ValueError(
                "a grouped grid CTA raster has no serpentine reversal")

    @property
    def is_direct_grid(self) -> bool:
        # One physical CTA per output tile, without padding between K planes.
        return self.convention in ("none", "inductor_m_group", "ogs_m_group") or (
            self.convention == "cutlass_n_group" and self.log_group == 0)

    @staticmethod
    def even_swizzle_logs(m_tiles: int, n_tiles: int):
        """SM90 swizzle widths, largest first, that need no padding on either axis."""
        for log in (3, 2, 1):
            group = 1 << log
            if m_tiles % group == n_tiles % group == 0:
                yield log

    def is_even_swizzle(self, m_tiles: int, n_tiles: int) -> bool:
        return (self.convention in ("cutlass_m_group", "cutlass_n_group")
                and self.k_slices == 1 and self.log_group in self.even_swizzle_logs(m_tiles, n_tiles))

    @property
    def is_cluster_grouped(self) -> bool:
        return self.convention in ("cluster_m_group", "cluster_n_group")

    def physical_xy(self, m: int, n: int) -> Tuple[int, int]:
        """Map a logical rectangle onto a declared matrix orientation."""
        if self.cluster_x_axis is None:
            raise ValueError("cluster raster has no physical X axis")
        return (m, n) if self.cluster_x_axis == "m" else (n, m)

    def grid(self, m_tiles: int, n_tiles: int) -> Tuple[int, int, int]:
        """Return the logical raster grid; persistent workers are separate."""

        for name, value in (
                ("M tiles", m_tiles), ("N tiles", n_tiles)):
            _require_non_negative_int(
                f"GPU CTA raster {name}", value, positive=True)
        group = 1 << self.log_group
        if self.convention in ("ogs_m_group", "ogs_persistent"):
            return (m_tiles * n_tiles * self.k_slices, 1, 1)
        if self.convention == "cutlass_n_group":
            return (m_tiles * group, -(-n_tiles // group), self.k_slices)
        if self.convention == "cutlass_m_group":
            return (n_tiles * group, -(-m_tiles // group), self.k_slices)
        return (n_tiles, m_tiles, self.k_slices)

    def schedule(self, m_tiles: int,
                 n_tiles: int) -> Tuple[Tuple[int, int, int], ...]:
        """Return the (M tile, N tile, K slice) traversal for this program.

        The grouped cluster maps enumerate logical job IDs within each K
        slice, independently of the physical worker that claims them. The
        other maps project the grid with blockIdx.x advancing fastest.
        """

        grid_x, grid_y, grid_z = self.grid(m_tiles, n_tiles)
        if not gemm_raster_fits(m_tiles, n_tiles, None, self.k_slices):
            raise ValueError("GEMM raster exceeds the key or schedule encoding")
        group = 1 << self.log_group
        schedule = []
        if self.convention in ("ogs_m_group", "ogs_persistent"):
            for row in range(m_tiles):
                for column in range(n_tiles):
                    i, j = self._tile(column, row, n_tiles, m_tiles, group)
                    for slice_index in range(self.k_slices):
                        schedule.append((i, j, slice_index))
            return tuple(schedule)
        if self.is_cluster_grouped:
            group = self.group_size
            along_m = self.convention == "cluster_m_group"
            extent = m_tiles if along_m else n_tiles
            other_extent = n_tiles if along_m else m_tiles
            for slice_index in range(grid_z):
                for band, start in enumerate(range(0, extent, group)):
                    width = min(group, extent - start)
                    other_order = (
                        range(other_extent - 1, -1, -1)
                        if self.serpentine and band % 2 else range(other_extent))
                    for other in other_order:
                        for local in range(width):
                            m_index, n_index = (
                                (start + local, other) if along_m
                                else (other, start + local))
                            schedule.append((m_index, n_index, slice_index))
            return tuple(schedule)
        for slice_index in range(grid_z):
            for grid_row in range(grid_y):
                for grid_column in range(grid_x):
                    tile = self._tile(
                        grid_column, grid_row, grid_x, grid_y, group)
                    if tile is None:
                        continue
                    m_index, n_index = tile
                    if m_index < m_tiles and n_index < n_tiles:
                        schedule.append((m_index, n_index, slice_index))
        expected = m_tiles * n_tiles * self.k_slices
        if len(schedule) != expected:
            raise ValueError(
                "GPU CTA raster does not cover its output tiles exactly: "
                f"{len(schedule)} of {expected}")
        return tuple(schedule)

    def _tile(self, grid_column: int, grid_row: int, grid_x: int,
              grid_y: int, group: int):
        if self.convention == "none":
            return grid_row, grid_column
        if self.convention in ("inductor_m_group", "ogs_m_group", "ogs_persistent"):
            # Torch 2.8 _inductor/kernel/mm.py and GemmConfig.group_m.
            # Only the column uses a band-local ID. Row modulo uses the
            # full plane ID, including the offset of all preceding bands.
            start = grid_row // group * group
            width = min(group, grid_y - start)
            linear = grid_row * grid_x + grid_column
            return start + linear % width, (linear - start * grid_x) // width
        if self.convention == "cutlass_n_group":
            return grid_column >> self.log_group, (
                (grid_row << self.log_group) + (grid_column & (group - 1)))
        if self.convention == "cutlass_m_group":
            return (
                (grid_row << self.log_group) + (grid_column & (group - 1)),
                grid_column >> self.log_group)
        # cuBLASLt bands blockIdx.y into groups of ``group`` rows and walks
        # each band M-fastest.  A band that would run past the grid halves
        # until it fits, and an exact three-row remainder keeps a base-three
        # band instead of collapsing to a single row.
        width = group
        residual_three = False
        while width > 1:
            mask = width - 1
            if (grid_row | mask) < grid_y:
                break
            if mask == 3 and (grid_row | mask) == grid_y:
                residual_three = True
                break
            width >>= 1
        mask = width - 1
        linear = (grid_row & mask) * grid_x + grid_column
        if residual_three:
            n_index = linear // 3
            m_index = (grid_row & ~mask) + linear % 3
        else:
            n_index = linear >> (width.bit_length() - 1)
            m_index = (grid_row & ~mask) + (linear & mask)
        if self.serpentine and (grid_row & group) == group:
            n_index = grid_x - 1 - n_index
        return m_index, n_index
