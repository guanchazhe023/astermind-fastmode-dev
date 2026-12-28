"""Simulation entry configuration and cross-configuration constraints."""
import json
from pathlib import Path
from typing import Annotated, Literal
from pydantic import Field, PrivateAttr, model_validator
from astermind.common.contracts import Contract, ComputeModeConfig, Identifier
from .deployment import Positive, ServingCell
from .requests import Request, Migration
from .communication import CommPolicy
from astermind.common.hardware_capabilities import FAST_MODE_HARDWARE, PORTABLE_BATCH_HARDWARE

class CellLinkAddition(Contract):
    source: Identifier
    target: Identifier


class RoutingConfig(Contract):
    """Policy selection only; the engine owns routing refresh boundaries."""
    policy: str = Field(default="min_hops", pattern=r"^[a-z][a-z0-9_-]{0,127}$")


CellMetric = Literal["load", "distance", "arrival"]
FastCellSelection = Literal["nearest_per_turn", "least_loaded_per_turn", "session_fixed"]


class CellPriority(Contract):
    """Rank reachable Cells by the user's ordered criteria, then by Cell ID."""
    primary: CellMetric
    secondary: CellMetric | None = None

    @model_validator(mode="after")
    def distinct_criteria(self):
        if self.primary == self.secondary:
            raise ValueError("Cell 选择的首选和次选条件必须不同")
        return self


class CellPower(Contract):
    """Optional aggregate Cell power in watts during a batch and between batches."""
    active_w: float = Field(ge=0, allow_inf_nan=False)
    idle_w: float = Field(ge=0, allow_inf_nan=False)


class GatewayWeights(Contract):
    distance: float = Field(default=.25, ge=0, le=1)
    load: float = Field(default=.25, ge=0, le=1)
    energy: float = Field(default=.25, ge=0, le=1)
    kv: float = Field(default=.25, ge=0, le=1)

    @model_validator(mode="after")
    def check_sum(self):
        if abs(sum(self.model_dump().values()) - 1) > 1e-9:
            raise ValueError("gateway weights must sum to 1")
        return self


class SatelliteBattery(CellPower):
    capacity_j: float = Field(gt=0, allow_inf_nan=False)
    initial_soc: float = Field(ge=0, le=1)


class GatewaySync(Contract):
    interval_s: float = Field(default=5, ge=1e-9, allow_inf_nan=False)
    weights: GatewayWeights = Field(default_factory=GatewayWeights)
    gateways: tuple[Identifier, ...] = ()
    # Optional common battery for homogeneous fleets. Named entries override it.
    battery: SatelliteBattery | None = None
    batteries: dict[Identifier, SatelliteBattery] = Field(default_factory=dict)
    # Legacy report sizes are accepted for old scenarios. No bytes are transmitted.
    satellite_bytes: Positive = 64
    session_bytes: Positive = 32


class SimulationConfig(ComputeModeConfig):
    schema_version: Literal[1, "orbitserve.native_cells.v1"] = 1
    # Ground resources are explicit in the outer model. The current network
    # adapter uses an owner container with no orbit; it never propagates it.
    physical: dict
    ground_owners: tuple[Identifier, ...] = ()
    satellite_roles: dict[Identifier, Literal["compute", "communication", "mixed"]] = (
        Field(default_factory=dict)
    )
    cells: tuple[ServingCell, ...]
    cell_power: dict[Identifier, CellPower] = Field(default_factory=dict)
    requests: tuple[Request, ...]
    migrations: tuple[Migration, ...] = ()
    communication: CommPolicy = Field(default_factory=CommPolicy)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    cell_selection: Literal['scored', 'least_loaded', 'nearest', 'estimated_arrival'] | FastCellSelection | CellPriority = 'least_loaded'
    gateway_sync: GatewaySync | None = None

    output_delivery: Literal["by_batch", "first_then_rest", "on_completion"] = "by_batch"
    # Explicit trace replay semantics. A declared parent is a candidate for
    # a local prefix, not a hard dependency on another turn's completion.
    fast_cell_local_history: bool = False
    # Permit private Fast workers to overlap safe local work with other Cells.
    fast_cell_lookahead: bool = True
    # Opt in to projecting slot-resident synchronous table steps. Every
    # output is still applied by vLLM. Unsupported steps schedule normally.
    fast_stable_decode: bool = Field(default=False, strict=True)
    # Within fast_stable_decode only. Keep False for a one-step reference.
    fast_decode_burst: bool = Field(default=True, strict=True)
    # Opt-in CPU SDK execution in the Engine's own Python process.
    cell_execution: Literal["in_process"] = "in_process"
    # Legacy flags retain offline graph and network scheduling options only.
    # Neither flag enables approximate operator timing or decode folding.
    fast_approximate_decode: bool = False
    # Opt-in, per-Cell approximate timing. A window includes its measured step.
    fast_decode_reuse_window: int = Field(default=0, strict=True, ge=0, le=128)
    # None upgrades an existing enabled Decode window to the range table.
    # Explicit False retains the old bounded window for comparisons.
    fast_decode_table: bool | None = None
    fast_decode_kv_bucket: int = Field(default=512, strict=True, ge=1)
    fast_decode_batch_bucket: int = Field(default=4, strict=True, ge=1)
    fast_prefill_reuse: bool = False
    # Widen the enabled tables only. Validate against Detail for the deployment.
    fast_wide_batch_reuse: bool = False
    # Relative to each measured batch, never to the preceding snapshot.
    # Zero retains strict network identity, including link-budget diagnostics.
    fast_isl_latency_tolerance: float = Field(default=0.01, ge=0, le=0.01, allow_inf_nan=False)
    # Fast inference has one bandwidth ledger per Cell. The global option
    # is retained for paired experiments with the original shared network.
    fast_isl_scope: Literal["cell", "global"] = "cell"
    fast_approximate_prefill: bool = False
    # Cell workers predict compute. Routing and event publication stay in Engine.
    compute_placement: Literal["auto", "cell", "engine"] = "auto"
    # Detail retains streaming delivery even on a request timeline.
    timeline_granularity: Literal["auto", "request", "batch"] = "auto"
    # Physical edge ID -> declared rigid separation. Empty means measured
    # positions everywhere, including arbitrarily small sample differences.
    fast_formation_distances_km: dict[str, Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(default_factory=dict)
    fast_orbital_route_frames: str | None = None
    fast_device_route_frames: str | None = None
    horizon_ns: Positive | None = 1_000_000_000
    physical_dataset: str | None = None
    physical_network: dict | str | None = None
    physical_link_bindings: dict[str, str] = Field(default_factory=dict)
    additional_cell_links: tuple[CellLinkAddition, ...] = ()
    disabled_physical_links: tuple[Identifier, ...] = ()
    runtime_network: dict = Field(default_factory=dict)
    _context_index: tuple[tuple[Request, ...], dict[tuple[str | None, str], str]] | None = (
        PrivateAttr(default=None)
    )

    @model_validator(mode="before")
    @classmethod
    def default_scoring(cls, data):
        if not isinstance(data, dict):
            return data
        if "workload_bundle" in data:
            from astermind.builder.bundle_replay import bundle_requests
            data = data.copy()
            spec = data.pop("workload_bundle")
            if data.get("requests"):
                raise ValueError("provide workload_bundle or requests, not both")
            # Current experiments always use gateway ingress, even for legacy
            # bundles whose rows name a user terminal. Keep the adapter reusable.
            if spec.get("access_mode", "gateway_sgl") != "gateway_sgl":
                raise ValueError("workload_bundle currently supports gateway_sgl only")
            data["requests"] = bundle_requests(**{**spec, "access_mode": "gateway_sgl"})
        if data.get("gateway_sync") is not None and "cell_selection" not in data:
            return {**data, "cell_selection": "scored"}
        if data.get("cell_selection") == "scored" and data.get("gateway_sync") is None:
            return {**data, "gateway_sync": {}}
        return data

    @property
    def backend(self):
        """Read-only label for the unchanged historical report renderer."""
        return 'runtime_comm'

    @property
    def timeline_mode(self):
        """Read-only clock label; neither label is a configurable old mode."""
        return 'orbitserve'

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        from .scenario_input import SCHEMA, lower_scenario

        if "workload_bundle" in data:
            spec = data["workload_bundle"]
            spec["bundle"] = str((path.parent / spec["bundle"]).resolve())
        if data.get("schema_version") == SCHEMA:
            from astermind.engine.policies.routing import get_routing_policy

            config = cls.model_validate(lower_scenario(data, path.parent))
            get_routing_policy(config.routing.policy)
            return config
        for key in ("physical_dataset", "physical_network"):
            value = data.get(key)
            if isinstance(value, str) and not Path(value).is_absolute():
                data[key] = str((path.parent / value).resolve())
        return cls.model_validate(data)

    def topology(self):
        from astermind.builder.resources import compile_topology

        return compile_topology(self)

    def predecessor(self, request):
        if request.parent_context_id is None:
            return None
        snapshot = self._context_index
        # A model copy can replace the immutable request tuple.
        if snapshot is None or snapshot[0] is not self.requests:
            by_context = {}
            for parent in self.requests:
                by_context.setdefault((parent.session_id, parent.context_id or parent.id), parent.id)
            snapshot = (self.requests, by_context)
            self._context_index = snapshot
        parent_id = snapshot[1].get((request.session_id, request.parent_context_id))
        if parent_id is None:
            raise ValueError("prerequisite requires an explicit parent request in the workload")
        return parent_id

    @model_validator(mode="after")
    def validate_ids(self):
        if self.gateway_sync is not None and self.cell_selection != "scored":
            raise ValueError("gateway_sync requires cell_selection='scored'")
        if (self.fast_decode_reuse_window or self.fast_decode_table or self.fast_prefill_reuse) and (
                self.compute_mode != "fast_mode" or self.timeline_granularity == "batch"
                or self.compute_placement == "engine" or self.fast_isl_scope != "cell"):
            raise ValueError("batch timing reuse requires Fast request workers with Cell-local ISL")
        if self.fast_approximate_prefill and (self.compute_mode != "fast_mode"
                or self.timeline_granularity == "batch" or self.compute_placement == "engine"):
            raise ValueError("approximate prefill requires Fast request workers")
        if self.fast_approximate_decode and (self.compute_mode != "fast_mode"
                or self.timeline_granularity == "batch" or self.compute_placement == "engine"):
            raise ValueError("approximate decode requires Fast request workers")
        if self.fast_formation_distances_km and (
                not self.fast_orbital_route_frames or self.fast_device_route_frames is not None
                or not set(self.fast_formation_distances_km) <= set(self.physical_link_bindings.values())):
            raise ValueError("formation distances require bound Fast orbital links and live device routing")
        if self.fast_cell_local_history and (
                self.compute_mode != "fast_mode" or self.cell_selection not in (
                    "nearest_per_turn", "least_loaded_per_turn", "session_fixed", "scored")
                or any(r.prefix_hit_tokens for r in self.requests)):
            raise ValueError("local trace histories require Fast per-request selection and native prefix discovery")
        if self.fast_device_route_frames is not None and self.fast_orbital_route_frames is None:
            raise ValueError("Fast device route frames require Fast orbital routing")
        if self.fast_orbital_route_frames is not None and (
                self.compute_mode != "fast_mode" or not self.physical_dataset):
            raise ValueError("Fast orbital frames require an offline Fast scenario")
        if self.communication.link_bandwidth_factors and (
                self.compute_mode != "fast_mode" or not (self.physical_dataset or self.physical_network)):
            raise ValueError("Static link bandwidth factors require a Fast Mode physical topology")
        if self.fast_orbital_route_frames is not None and any(cell.fast_link_contention for cell in self.cells):
            raise ValueError("Fast orbital routing uses static bandwidth factors")
        if self.output_delivery == "first_then_rest" and self.compute_mode != "fast_mode":
            raise ValueError("First-token delivery with a combined decode response requires Fast Mode")
        if self.output_delivery == "on_completion" and self.timeline_granularity == "batch":
            raise ValueError("on_completion delivery requires the request timeline")
        if self.cell_selection in ("nearest_per_turn", "least_loaded_per_turn", "session_fixed"):
            if self.compute_mode != "fast_mode":
                raise ValueError("Case Study Cell policies require Fast Mode")
        from astermind.engine import RUNTIME_NETWORK_FIELDS

        if set(self.runtime_network) - (set(RUNTIME_NETWORK_FIELDS) - {'transport_model','failure_policy','max_transfer_retries'}):
            raise ValueError(
                "runtime_network accepts faults only; use communication for execution/retry policy"
            )
        if self.physical.get("link_policy") is not None:
            raise ValueError(
                "use the canonical physical_network allocator for acquisition and terminal policy"
            )
        if self.physical_dataset is not None and self.physical_network is not None:
            raise ValueError("supply physical_dataset or physical_network, not both")
        if self.horizon_ns is None and (self.physical_dataset is not None or self.physical_network is not None):
            raise ValueError("physical scenarios require a finite simulation horizon")
        for entries in (self.cells, self.requests):
            ids = [entry.id for entry in entries]
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate Cell/request ID")
        if not self.cells:
            raise ValueError("at least one serving Cell required")
        for cell in self.cells:
            if cell.kernel_table_file is None:
                if cell.isolated_isl_table_file:
                    raise ValueError("isolated_isl_table_file requires kernel_table_file")
                if cell.kernel_table_policy != "strict":
                    raise ValueError("kernel_table_policy requires kernel_table_file")
                continue
            if self.compute_mode != "fast_mode":
                raise ValueError("kernel_table_file requires fast_mode")
            if cell.isolated_isl_table_file and (cell.fast_link_contention or cell.kernel_table_policy != "strict"):
                raise ValueError("isolated ISL requires strict tables and independent operators")
            if (cell.fast_roofline or cell.fast_glm_dsa_score or cell.fast_kv_pool_blocks
                    or self.fast_approximate_prefill or self.fast_approximate_decode
                    or self.fast_decode_reuse_window or self.fast_decode_table or self.fast_prefill_reuse):
                raise ValueError("offline kernel tables cannot be combined with other timing shortcuts")
        if self.compute_mode == "fast_mode":
            if self.migrations and self.fast_isl_scope != "cell":
                raise ValueError("Fast KV migration requires separate inference bandwidth domains")
            portable_scene = any(cell.hardware_id in PORTABLE_BATCH_HARDWARE for cell in self.cells)
            for cell in self.cells:
                if cell.detail_prediction_method is not None:
                    raise ValueError("per-Cell detail prediction requires Detail Mode")
                if cell.hardware_id not in FAST_MODE_HARDWARE:
                    raise ValueError(f"fast_mode has no hardware profile for {cell.hardware_id}")
                if cell.deployment != "colocated" or cell.parallel.sp != 1:
                    raise ValueError(f"fast_mode requires colocated SP1 in Cell {cell.id}")
                override = self.communication.cell_policies.get(cell.id)
                if cell.parallel.dp > 1 and self.communication.ep_strategy != "direct":
                    raise ValueError(f"fast_mode requires direct EP in Cell {cell.id}")
                if cell.scheduler_adapter not in ("auto", "vllm_0_30"):
                    raise ValueError(f"Fast Mode requires scheduler_adapter vllm_0_30 or auto in Cell {cell.id}")
                if portable_scene:
                    comm_hardware = (override and override.hardware_id) or self.communication.default_hardware_id
                    for placement in cell.placements:
                        actual = self.communication.gpu_hardware.get(placement.device, comm_hardware)
                        if actual != cell.hardware_id:
                            raise ValueError(f"Cell {cell.id} GPU {placement.device} uses {actual} for Comm, expected {cell.hardware_id}")
        known = {c.id for c in self.cells}
        if set(self.cell_power) - known:
            raise ValueError("cell_power refers to an unknown Cell")
        if set(self.communication.cell_policies) - known:
            raise ValueError("communication policy refers to an unknown Cell")
        # Communication 9c08c9c SimulationConfig.validate_ids, adapted to the
        # retained flat config and explicit receiving Cell (no default_cell).
        dependencies = {r.id: [] for r in self.requests}
        contexts = [(r.session_id, r.context_id or r.id) for r in self.requests if r.session_id]
        if len(contexts) != len(set(contexts)):
            raise ValueError("duplicate session context")
        for request in self.requests:
            if request.replay and request.replay.after_request:
                previous = request.replay.after_request
                if previous not in dependencies:
                    raise ValueError("unknown workload predecessor")
                dependencies[request.id].append(previous)
            parent = self.predecessor(request)
            if parent is not None:
                dependencies[request.id].append(parent)
        for migration in self.migrations:
            if migration.before_request in dependencies:
                dependencies[migration.before_request].append(migration.after_request)

        def visit(node, active, done):
            if node in active:
                raise ValueError("cyclic KV prerequisites")
            if node in done:
                return
            for parent in dependencies.get(node, ()):
                visit(parent, active | {node}, done)
            done.add(node)

        done = set()
        for node in dependencies:
            visit(node, set(), done)
        requests = {r.id: r for r in self.requests}
        for migration in self.migrations:
            if migration.before_request is not None:
                if (migration.before_request not in requests
                        or migration.before_request == migration.after_request):
                    raise ValueError("KV prerequisite requires a distinct known receiving request")
                request = requests[migration.before_request]
                if request.cell != migration.target_cell:
                    raise ValueError("KV destination must match explicit receiving request Cell")
                if (request.session_id != migration.session_id
                        or request.parent_context_id != migration.context_id):
                    raise ValueError("KV history must match receiving request parent context")
        if any(r.cell is not None and r.cell not in known for r in self.requests):
            raise ValueError("request selects an unknown Cell")
        if self.horizon_ns is not None and any(r.arrival_ns > self.horizon_ns and not (r.replay and r.replay.after_request) for r in self.requests):
            raise ValueError("request arrival exceeds simulation horizon")
        if len({m.id for m in self.migrations}) != len(self.migrations):
            raise ValueError("duplicate migration ID")
        for migration in self.migrations:
            if migration.after_request not in {r.id for r in self.requests}:
                raise ValueError("unknown migration trigger request")
            if (
                migration.source_cell not in known
                or migration.target_cell not in known
                or migration.source_cell == migration.target_cell
            ):
                raise ValueError("migration needs two distinct known Cells")
        return self


# Preserve public serialization identities across the file-only move.
CellLinkAddition.__module__ = 'astermind.builder.config'
SimulationConfig.__module__ = 'astermind.builder.config'
