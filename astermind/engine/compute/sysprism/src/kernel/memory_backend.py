"""External memory capability and event protocol, with fail-closed validation.

An event session exchanges requests with an external adapter. A completed-memory
context lets predict replace external-memory service statistics before the
native overlap calculation. Storage replay has its own monotonic clock.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import Enum
from functools import wraps
from math import isfinite
from typing import Protocol

from astermind.engine.compute.sysprism.src.kernel import memory_path_solver
from astermind.engine.compute.sysprism.src.kernel.memory_access import (
    AddressLevel, EventKind, EventRef, Granularity, MemoryAccess, MemoryAccessProgram,
    Operation, Region, Semantics, Span, Strided, Typed, check_type, requested_bytes,
    unique_by,
)


class Resource(str, Enum):
    LOGICAL_STORAGE = "logical_storage"
    L1 = "l1"
    L2 = "l2"
    DRAM = "dram"
    COALESCING = "coalescing"
    SOURCE_QUEUE = "source_queue"


class InitialState(str, Enum):
    COLD = "cold"
    UNKNOWN = "unknown"
    CHECKPOINT = "checkpoint"


@dataclass(frozen=True)
class ResourceOwner(Typed):
    resource: Resource
    owner: str


@dataclass(frozen=True)
class BackendCapabilities(Typed):
    backend_id: str
    hardware_ids: tuple[str, ...]
    granularities: tuple[Granularity, ...]
    semantics: tuple[Semantics, ...]
    address_levels: tuple[AddressLevel, ...]
    region_kinds: tuple[str, ...]
    entries: tuple[str | None, ...]
    policies: tuple[str | None, ...]
    request_shape_refs: tuple[str | None, ...]
    events: tuple[EventKind, ...]
    resources: tuple[Resource, ...]
    stateful: bool
    synthetic: bool

    def __post_init__(self):
        super().__post_init__()
        from astermind.engine.compute.sysprism.src.kernel.hardware_ids import is_configured_hardware_id
        if any(not is_configured_hardware_id(hw) for hw in self.hardware_ids):
            raise ValueError("unknown hardware capability")
        if any(kind not in ("span", "strided") for kind in self.region_kinds):
            raise ValueError("unsupported region capability")
        for values in (self.hardware_ids, self.granularities, self.semantics, self.address_levels,
                       self.region_kinds, self.entries, self.policies, self.request_shape_refs,
                       self.events, self.resources):
            if len(set(values)) != len(values):
                raise ValueError("duplicate capability")
        if self.backend_id == "two_step":
            raise ValueError("external backend identity cannot shadow Midlayer")


@dataclass(frozen=True)
class ClockContract(Typed):
    tick_seconds_numerator: int
    tick_seconds_denominator: int
    rounding: str
    arbitration: str

    def __post_init__(self):
        super().__post_init__()
        if min(self.tick_seconds_numerator, self.tick_seconds_denominator) == 0:
            raise ValueError("tick scale must be positive")
        if self.rounding != "ceil" or self.arbitration != "stable_submission_order":
            raise NotImplementedError("unsupported clock or same-tick arbitration")


@dataclass(frozen=True)
class SessionConfig(Typed):
    session_id: str
    backend_id: str
    backend_config_id: str
    hardware_id: str
    device_id: str
    memory_domain: str
    clock: ClockContract
    initial_state: InitialState
    checkpoint_ref: str | None
    ownership: tuple[ResourceOwner, ...]

    def __post_init__(self):
        super().__post_init__()
        if (self.initial_state is InitialState.CHECKPOINT) != (self.checkpoint_ref is not None):
            raise ValueError("checkpoint state requires an explicit reference")
        resources = unique_by(self.ownership, "resource")
        if not resources:
            raise ValueError("resource ownership must be explicit")
        if any(owner.owner not in ("two_step", self.backend_id) for owner in self.ownership):
            raise ValueError("unknown resource owner")


@dataclass(frozen=True)
class RequestIdentity(Typed):
    session_id: str
    backend_config_id: str
    program_id: str
    binding_id: str
    call_id: str
    access_id: str
    occurrence: int


@dataclass(frozen=True)
class MemoryRequest(Typed):
    identity: RequestIdentity
    access: MemoryAccess


@dataclass(frozen=True)
class Submission(Typed):
    identity: RequestIdentity
    kind: EventKind
    tick: int
    next_wakeup: int | None

    def __post_init__(self):
        super().__post_init__()
        if self.kind is EventKind.ACCEPTED:
            if self.next_wakeup is not None:
                raise ValueError("accepted request cannot report blocked wakeup")
        elif self.kind is EventKind.BLOCKED:
            if self.next_wakeup is None or self.next_wakeup <= self.tick:
                raise ValueError("blocked submission requires a future wakeup")
        else:
            raise ValueError("invalid submission status")


@dataclass(frozen=True)
class MemoryEvent(Typed):
    identity: RequestIdentity
    kind: EventKind
    tick: int
    allocation_id: str
    region: Region
    visibility_domain: str


class ClosePolicy(str, Enum):
    REQUIRE_DRAINED = "require_drained"
    PRESERVE = "preserve"


@dataclass(frozen=True)
class CloseResult(Typed):
    session_id: str
    pending: tuple[RequestIdentity, ...]
    state_ref: str | None


class BackendSession(Protocol):
    def bind_program(self, program: MemoryAccessProgram) -> None: ...
    def try_submit(self, request: MemoryRequest, submit_tick: int) -> Submission: ...
    def advance(self, until_tick: int) -> tuple[MemoryEvent, ...]: ...
    def next_event_tick(self) -> int | None: ...
    def close(self, policy: ClosePolicy) -> CloseResult: ...


class MemoryBackend(Protocol):
    def capabilities(self) -> BackendCapabilities: ...
    def open_session(self, config: SessionConfig) -> BackendSession: ...


def negotiate(program, capabilities, config):
    if not isinstance(program, MemoryAccessProgram) or not isinstance(capabilities, BackendCapabilities):
        raise TypeError("typed program and backend capabilities required")
    if not isinstance(config, SessionConfig):
        raise TypeError("typed session config required")
    program.__post_init__()
    capabilities.__post_init__()
    config.__post_init__()
    if capabilities.backend_id != config.backend_id or program.hardware_id != config.hardware_id:
        raise ValueError("backend/hardware identity mismatch")
    if not program.coverage.executable:
        raise ValueError("summary representations cannot be submitted")
    if program.tile_programs:
        raise NotImplementedError('backend requires explicitly bounded tile expansion; compressed logical loops are not an empty executable program')
    if (program.hardware_id not in capabilities.hardware_ids
            or program.coverage.granularity not in capabilities.granularities
            or program.coverage.semantics not in capabilities.semantics):
        raise NotImplementedError("backend rejects program coverage")
    external = {owner.resource for owner in config.ownership if owner.owner == config.backend_id}
    if not external or not external <= set(capabilities.resources):
        raise NotImplementedError("backend cannot own requested resources")
    # Logical programs cannot transfer ownership of physical cache/DRAM timing.
    if program.coverage.semantics is Semantics.LOGICAL and external != {Resource.LOGICAL_STORAGE}:
        raise NotImplementedError("logical accesses do not define physical resource takeover")
    if program.coverage.semantics is Semantics.ISSUED and Resource.DRAM in external and Resource.L2 not in external:
        raise NotImplementedError("DRAM-only takeover requires transaction requests")
    for allocation in program.allocations:
        if (allocation.device_id != config.device_id or allocation.memory_domain != config.memory_domain
                or allocation.address_level not in capabilities.address_levels):
            raise NotImplementedError("backend rejects allocation domain/address level")
        if program.coverage.semantics is Semantics.TRANSACTION and allocation.address_level is not AddressLevel.PHYSICAL:
            raise NotImplementedError("transaction execution requires physical mapping")
    required = {EventKind.ACCEPTED, EventKind.BLOCKED, EventKind.RETIRED, EventKind.WAKEUP}
    required.update(a.completion for a in program.accesses)
    required.update(d.kind for a in program.accesses for d in a.dependencies
                    if d.kind in (EventKind.READ_READY, EventKind.WRITE_VISIBLE))
    if not required <= set(capabilities.events):
        raise NotImplementedError("backend lacks required event semantics")
    for access in program.accesses:
        kind = "span" if isinstance(access.region, Span) else "strided" if isinstance(access.region, Strided) else None
        if (kind not in capabilities.region_kinds or access.entry not in capabilities.entries
                or access.policy not in capabilities.policies
                or access.request_shape_ref not in capabilities.request_shape_refs):
            raise NotImplementedError("backend rejects region/entry/policy/request geometry")


def adapter_boundary(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        self._adapter_touched = False
        try:
            return method(self, *args, **kwargs)
        except Exception:
            if self._adapter_touched:
                self._failed = True
            raise
    return guarded


class ValidatedMemorySession:
    """Adapter boundary guard. Ticks are absolute in one negotiated time domain.

    All same-tick submissions use the explicit stable caller order. Compressed
    reads expand to distinct request occurrences; dependency events release only
    after all occurrences have reached that event. No duration result is exposed.
    """
    def __init__(self, backend: MemoryBackend, config: SessionConfig):
        if backend is None:
            raise ValueError("external mode requires a backend")
        self.capabilities = backend.capabilities()
        if not isinstance(self.capabilities, BackendCapabilities):
            raise TypeError("typed capabilities required")
        if not isinstance(config, SessionConfig):
            raise TypeError("typed session config required")
        config.__post_init__()
        if self.capabilities.backend_id != config.backend_id:
            raise ValueError("backend identity mismatch")
        self.capabilities.__post_init__()
        external = {o.resource for o in config.ownership if o.owner == config.backend_id}
        if config.hardware_id not in self.capabilities.hardware_ids or not external or not external <= set(self.capabilities.resources):
            raise NotImplementedError("session capability/ownership mismatch")
        self.config = config
        self._raw = backend.open_session(config)
        self._programs = {}
        self._allocations = {}
        self._lifecycle = {}
        self._shared_signals = {}
        self._requests = {}
        self._blocked = {}
        self._signals = {}
        self._event_ticks = {}
        self._wakeups = set()
        self._closed = False
        self._failed = False
        self._adapter_touched = False
        self.now = 0
        self.accepted_requested_bytes = 0

    def _open(self):
        if self._closed or self._failed:
            raise RuntimeError("session is closed or failed")

    @adapter_boundary
    def bind_program(self, program: MemoryAccessProgram):
        self._open()
        negotiate(program, self.capabilities, self.config)
        if program.program_id in self._programs:
            raise ValueError("program identity already bound")
        if self._programs and not self.capabilities.stateful:
            raise NotImplementedError("backend does not support multiple programs per session")
        # Reuse requires exact caller-declared storage/lifetime identity, never
        # shape equivalence. Lifecycle declarations persist at session scope.
        for allocation in program.allocations:
            if allocation.allocation_id in self._allocations:
                if allocation != self._allocations[allocation.allocation_id]:
                    raise ValueError("shared allocation binding/lifetime changed")
        for event in program.events:
            if event.allocation_id is not None and event.event_id in self._lifecycle:
                if event != self._lifecycle[event.event_id]:
                    raise ValueError("shared lifecycle event definition changed")
        self._adapter_touched = True
        self._raw.bind_program(program)
        self._programs[program.program_id] = program
        for allocation in program.allocations:
            self._allocations[allocation.allocation_id] = allocation
        for event in program.events:
            if event.allocation_id is not None:
                self._lifecycle[event.event_id] = event

    def _program(self, program_id):
        if program_id not in self._programs:
            raise ValueError("unbound program")
        return self._programs[program_id]

    def _identity(self, program, access, occurrence):
        check_type(occurrence, int)
        if occurrence >= access.repeat:
            raise ValueError("repeat occurrence out of range")
        scope = unique_by(program.scopes, "scope_id")[access.scope_id]
        return RequestIdentity(self.config.session_id, self.config.backend_config_id,
            program.program_id, program.binding_id, scope.call_id, access.access_id, occurrence)

    def _dependency_tick(self, program, dep):
        shared_key = (dep.node_id, dep.kind)
        if dep.node_id in self._lifecycle and shared_key in self._shared_signals:
            return self._shared_signals[shared_key]
        key = (program.program_id, dep.node_id, dep.kind)
        if key in self._signals:
            return self._signals[key]
        accesses = unique_by(program.accesses, "access_id")
        if dep.node_id not in accesses:
            raise ValueError("dependency has not been signaled")
        access = accesses[dep.node_id]
        ticks = []
        for occurrence in range(access.repeat):
            identity = self._identity(program, access, occurrence)
            event_key = (identity, dep.kind)
            if event_key not in self._event_ticks:
                raise ValueError("memory dependency has not completed")
            ticks.append(self._event_ticks[event_key])
        return max(ticks)

    def signal(self, program_id: str, event_id: str, tick: int):
        """Publish a declared caller lifecycle/compute event, never a memory result."""
        self._open()
        check_type(tick, int)
        if tick != self.now:
            raise ValueError("signals must occur at the current session tick")
        program = self._program(program_id)
        events = unique_by(program.events, "event_id")
        if event_id not in events:
            raise ValueError("only declared caller events can be signaled")
        event = events[event_id]
        key = (program_id, event_id, event.kind)
        if key in self._signals or (event.allocation_id is not None and (event_id, event.kind) in self._shared_signals):
            raise ValueError("duplicate caller event")
        if event.kind is EventKind.FREED:
            if any(request.access.allocation_id == event.allocation_id
                   and (identity, EventKind.RETIRED) not in self._event_ticks
                   for identity, request in self._requests.items()):
                raise ValueError("free must await all session requests")
            if any(unique_by(self._program(identity.program_id).accesses, "access_id")[identity.access_id].allocation_id == event.allocation_id for identity in self._blocked):
                raise ValueError("free must await blocked session work")
        if any(self._dependency_tick(program, dep) > tick for dep in event.dependencies):
            raise ValueError("signal precedes dependency")
        self._signals[key] = tick
        if event.allocation_id is not None:
            self._shared_signals[(event_id, event.kind)] = tick

    @adapter_boundary
    def try_submit(self, program_id: str, access_id: str, occurrence: int, submit_tick: int):
        self._open()
        check_type(submit_tick, int)
        if submit_tick != self.now:
            raise ValueError("submit must use current tick; advance explicitly")
        program = self._program(program_id)
        accesses = unique_by(program.accesses, "access_id")
        if access_id not in accesses:
            raise ValueError("unknown access")
        access = accesses[access_id]
        allocation = self._allocations[access.allocation_id]
        if allocation.freed_event is not None and (allocation.freed_event, EventKind.FREED) in self._shared_signals:
            raise ValueError("access references freed session storage")
        identity = self._identity(program, access, occurrence)
        if identity in self._requests:
            raise ValueError("request already accepted; cannot resubmit")
        if identity in self._blocked:
            wakeup_tick = self._blocked[identity]
            if submit_tick < wakeup_tick or (identity, wakeup_tick) not in self._wakeups:
                raise ValueError("retry before a validated wakeup")
        if any(self._dependency_tick(program, dep) > submit_tick for dep in access.dependencies):
            raise ValueError("submission precedes dependency")
        self._adapter_touched = True
        response = self._raw.try_submit(MemoryRequest(identity, access), submit_tick)
        if not isinstance(response, Submission):
            raise TypeError("typed submission response required")
        if response.identity != identity or response.tick != submit_tick:
            raise ValueError("submission identity/time mismatch")
        if response.kind is EventKind.ACCEPTED:
            self._requests[identity] = MemoryRequest(identity, access)
            self._event_ticks[(identity, EventKind.ACCEPTED)] = submit_tick
            self.accepted_requested_bytes += requested_bytes(access.region)
            if identity in self._blocked:
                del self._blocked[identity]
        elif response.kind is EventKind.BLOCKED:
            self._blocked[identity] = response.next_wakeup
        else:
            raise ValueError("invalid submission event")
        return response

    @adapter_boundary
    def next_event_tick(self):
        self._open()
        self._adapter_touched = True
        tick = self._raw.next_event_tick()
        if tick is not None:
            check_type(tick, int)
            if tick < self.now:
                raise ValueError("backend next event is in the past")
        return tick

    @adapter_boundary
    def advance(self, until_tick: int):
        self._open()
        check_type(until_tick, int)
        if until_tick < self.now:
            raise ValueError("clock cannot move backwards")
        self._adapter_touched = True
        events = self._raw.advance(until_tick)
        check_type(events, tuple[MemoryEvent, ...])
        previous = self.now
        for event in events:
            if not previous <= event.tick <= until_tick:
                raise ValueError("backend event order/time mismatch")
            previous = event.tick
            identity = event.identity
            if event.kind is EventKind.WAKEUP:
                if identity not in self._blocked or event.tick != self._blocked[identity]:
                    raise ValueError("wakeup identity/time mismatch")
                program = self._program(identity.program_id)
                access = unique_by(program.accesses, "access_id")[identity.access_id]
                if identity != self._identity(program, access, identity.occurrence):
                    raise ValueError("wakeup binding identity mismatch")
            else:
                if identity not in self._requests:
                    raise ValueError("event for an unaccepted or foreign request")
                access = self._requests[identity].access
                accepted_tick = self._event_ticks[(identity, EventKind.ACCEPTED)]
                if event.tick < accepted_tick:
                    raise ValueError("event precedes acceptance")
                if event.kind not in (access.completion, EventKind.RETIRED):
                    raise ValueError("event completion kind mismatch")
                if event.kind is EventKind.RETIRED:
                    ready_key = (identity, access.completion)
                    if ready_key not in self._event_ticks or event.tick < self._event_ticks[ready_key]:
                        raise ValueError("retirement precedes completion")
            if (event.allocation_id != access.allocation_id or event.region != access.region
                    or event.visibility_domain != access.visibility_domain):
                raise ValueError("event allocation/region/visibility mismatch")
            if event.kind is EventKind.WAKEUP:
                wakeup_key = (identity, event.tick)
                if wakeup_key in self._wakeups:
                    raise ValueError("duplicate backend wakeup")
                self._wakeups.add(wakeup_key)
            else:
                key = (identity, event.kind)
                if key in self._event_ticks:
                    raise ValueError("duplicate backend event")
                self._event_ticks[key] = event.tick
        self.now = until_tick
        return events

    @adapter_boundary
    def close(self, policy: ClosePolicy):
        self._open()
        check_type(policy, ClosePolicy)
        pending = tuple(identity for identity in self._requests
                        if (identity, EventKind.RETIRED) not in self._event_ticks)
        if policy is ClosePolicy.REQUIRE_DRAINED and (pending or self._blocked):
            raise ValueError("session is not drained")
        if self._blocked:
            raise ValueError("blocked work must be resolved before closing")
        if policy is ClosePolicy.PRESERVE and not self.capabilities.stateful:
            raise NotImplementedError("backend cannot preserve state")
        self._adapter_touched = True
        result = self._raw.close(policy)
        if not isinstance(result, CloseResult) or result.session_id != self.config.session_id or set(result.pending) != set(pending) or len(result.pending) != len(set(result.pending)):
            raise ValueError("close result identity/pending mismatch")
        if policy is ClosePolicy.PRESERVE and result.state_ref is None:
            raise ValueError("preserve requires state reference")
        self._closed = True
        return result


@dataclass(frozen=True)
class MemoryExecutionContext(Typed):
    session: ValidatedMemorySession | None
    program_id: str
    binding_id: str
    call_id: str
    program: MemoryAccessProgram | None = None
    completion: object | None = None
    compute: str = "two_step"
    memory_backend: object | None = None
    source_memory: object | None = None
    rank_id: int | None = None
    kernel: object | None = None
    hardware: object | None = None
    access_bindings: object | None = None

    def validate(self, kernel, hardware, method):
        if self.program is not None and self.session is None:
            program = self.program
            if self.memory_backend is None:
                raise ValueError("external memory prediction requires a live memory backend")
            if not isinstance(program, MemoryAccessProgram):
                raise TypeError("external memory prediction requires a typed access program")
            if self.completion is not None:
                times = (self.completion.resource_time_s, self.completion.first_response_s)
                if any(not isfinite(value) or value < 0 for value in times):
                    raise ValueError("external memory service and response times must be finite and nonnegative")
                measured = self.completion.program
                if (measured.binding_id != program.binding_id
                        or measured.hardware_id != program.hardware_id
                        or measured.program_id not in (program.program_id, program.program_id + ".dram")
                        or any(scope.call_id != self.call_id or scope.rank != self.rank_id
                            for scope in measured.scopes)):
                    raise ValueError("post-Cache memory completion identity mismatch")
                if (self.completion.memory_task is not None
                        and self.completion.memory_task.rank_id != self.rank_id):
                    raise ValueError("memory completion rank mismatch")
            scopes = (*program.scopes, *(family.scope for family in program.tile_programs))
            if (program.program_id != self.program_id or program.binding_id != self.binding_id
                    or any(scope.call_id != self.call_id for scope in scopes)
                    or program.hardware_id != hardware.hardware_id
                    or kernel.hardware_id != hardware.hardware_id):
                raise ValueError("analytical memory context identity mismatch")
            if method not in ("two_step", "operator_roofline") or method != self.compute:
                raise NotImplementedError("external completion requires its matching Forward/Roofline coordinator")
            if hardware.kernel_memory_model != "gpu_mshr":
                raise NotImplementedError("external completion composition requires GPU memory paths")
            if (self.completion is not None and self.completion.memory_task is not None
                    and not self.completion.results):
                raise ValueError("completed memory context requires its MemoryResult")
            if (self.completion is not None and self.completion.memory_task is not None
                    and self.completion.results[-1].task_uid != self.completion.memory_task.task_uid):
                raise ValueError("memory completion belongs to another task")
            return
        if not isinstance(self.session, ValidatedMemorySession):
            raise TypeError("validated memory session required")
        self.session._open()
        program = self.session._program(self.program_id)
        if (program.binding_id != self.binding_id or any(s.call_id != self.call_id for s in program.scopes)
                or program.hardware_id != hardware.hardware_id or kernel.hardware_id != program.hardware_id):
            raise ValueError("memory context call/program/binding/hardware mismatch")
        if method != "two_step":
            raise NotImplementedError("external memory context is only defined for Forward")
        raise NotImplementedError(
            "external prediction requires a compute/memory coordinator; "
            "this release supports untimed export and validated event sessions only")


_PREDICTION_MEMORY_CONTEXT = ContextVar("prediction_memory_context", default=None)


@dataclass(frozen=True)
class ExternalMemoryNodeService:
    """Measured service for one external component and access direction."""

    resource_role: str
    tier: str
    component_uid: str
    access_kind: str
    transferred_bytes: int
    service_time_s: float
    response_latency_s: float


def complete_cost_memory(pipeline_plan=None):
    """Execute external memory once, after native access geometry is available."""
    context = _PREDICTION_MEMORY_CONTEXT.get()
    if context is None or context.memory_backend is None or context.completion is not None:
        return context
    completion = context.memory_backend.measure_kernel(
        context.kernel, context.hardware, context.program,
        rank_id=context.rank_id, source_memory=context.source_memory,
        bindings=context.access_bindings, pipeline_plan=pipeline_plan)
    if completion is None:
        raise ValueError("external memory backend returned no completion for this call")
    context = replace(context, completion=completion)
    context.validate(context.kernel, context.hardware, context.compute)
    _PREDICTION_MEMORY_CONTEXT.set(context)
    return context


def require_cost_memory_service():
    """A closed-form predictor must explicitly replace its native DRAM budget."""
    context = _PREDICTION_MEMORY_CONTEXT.get()
    if context is None or context.completion is None:
        raise NotImplementedError("selected prediction does not expose its DRAM service for external replacement")
    return context


def bind_cost_memory_paths(paths, pipeline_plan=None):
    """Project completed storage statistics onto the native path work budget."""
    context = complete_cost_memory(pipeline_plan)
    if context is not None and context.memory_backend is not None:
        completion = context.memory_backend.bind_memory_paths(
            context.completion, tuple((path.name, path.access_kind, path.nodes[0].bytes)
                for path in paths if any(node.resource_role == "dram" for node in path.nodes)))
        _PREDICTION_MEMORY_CONTEXT.set(replace(context, completion=completion))


def resolve_copy_payload_time(native_time_s):
    """Replace a single D2D payload service before its separate DMA startup is added."""
    context = complete_cost_memory()
    if context is None:
        return native_time_s
    return max(context.completion.resource_time_s, context.completion.first_response_s)


@contextmanager
def prediction_memory_context(context):
    """Explicit predict-call scope; restored on success and failure."""
    token = _PREDICTION_MEMORY_CONTEXT.set(context)
    try:
        yield
    finally:
        _PREDICTION_MEMORY_CONTEXT.reset(token)


def solve_cost_memory_path(demand, hierarchy):
    """Keep native Cache solving and replace its external-memory service."""
    context = _PREDICTION_MEMORY_CONTEXT.get()
    if context is None:
        return memory_path_solver.solve_memory_path(demand, hierarchy)
    dram_nodes = tuple(n for n in demand.nodes if n.resource_role == "dram")
    if not dram_nodes:
        return memory_path_solver.solve_memory_path(demand, hierarchy)
    from astermind.engine.compute.sysprism.src.kernel.model_contract import MemoryDiagnostics, MemoryNodeDiagnostic
    if demand.queues:
        raise NotImplementedError("completed memory work does not own named queue lifetimes")
    node, = dram_nodes
    cache_nodes = tuple(n for n in demand.nodes if n.resource_role != "dram")
    cache = None
    if cache_nodes:
        cache = memory_path_solver.solve_memory_path(
            replace(demand, nodes=cache_nodes, access_class_demands=()),
            replace(hierarchy, services=tuple(s for s in hierarchy.services if s.resource_role != "dram")))
    duration = 0.0 if cache is None else cache.steady_time_s
    service = next(s for s in hierarchy.services if s.resource_role == "dram")
    first = None
    if demand.rate_unit == "transactions":
        first = 0.0 if cache is None else cache.first_request_latency_s
    external_time, external_latency = 0.0, 0.0
    if context.completion is not None:
        for name, service_time, latency in context.completion.path_services:
            if name == demand.name:
                external_time, external_latency = service_time, latency
                break
        else:
            if context.completion.memory_task is not None:
                raise ValueError(f"completed external memory path has no service: {demand.name}")
    duration = max(duration, external_time)
    if first is not None:
        first += external_latency
    measured_node = None
    if context.completion is not None and hasattr(context.completion, "path_node_services"):
        for path_name, measured in context.completion.path_node_services:
            if (path_name, measured.resource_role, measured.access_kind) == (
                    demand.name, node.resource_role, demand.access_kind):
                measured_node = measured
                break
    dram = MemoryNodeDiagnostic("dram", node.transactions, node.bytes, service.byte_capacity_per_s,
        None, 0.0, 0.0, 0.0, None, node.bytes / service.byte_capacity_per_s, False, 0.0)
    bottleneck = "external_memory_service"
    if measured_node is not None:
        # Preserve the nominal fields used by arbitration. The burst solver
        # consumes the measured service through its effective transaction rate.
        work = node.bytes if node.transactions is None else node.transactions
        dram = replace(dram, service_capacity_per_s=work / measured_node.service_time_s,
            unloaded_latency_s=measured_node.response_latency_s)
        bottleneck = "external_memory_node_service"
    ingress = demand.nodes[0].bytes if demand.initial_transactions is None else demand.initial_transactions
    capacity = None if cache is None else cache.lambda_capacity_per_s
    if external_time:
        external_capacity = ingress / external_time
        capacity = external_capacity if capacity is None else min(capacity, external_capacity)
    if capacity is None:
        capacity = 0.0
    return MemoryDiagnostics(
        demand.name, demand.access_kind, demand.rate_unit, demand.initial_transactions,
        ingress / duration if duration else 0.0, capacity,
        None if cache is None else cache.workload_slots_per_unit,
        None if cache is None else cache.hardware_source_slots_per_unit,
        None if cache is None else cache.source_slots_per_unit,
        0.0 if cache is None else cache.source_lifetime_s,
        None if cache is None else cache.source_rate_capacity_per_s,
        None if cache is None else cache.frontend_rate_capacity_per_s,
        duration, first, bottleneck, False,
        (() if cache is None else cache.nodes) + (dram,), ())


def resolve_cost_memory_arbitration(diagnostic):
    """Replace the native DRAM budget; retain the existing resource join."""
    context = _PREDICTION_MEMORY_CONTEXT.get()
    if context is None:
        return diagnostic
    duration = 0.0 if context.completion is None else context.completion.resource_time_s
    return replace(diagnostic, effective_time_s=duration, overridden=True)


def resolve_prediction_dram_time(native_time_s):
    """Replace native DRAM pricing, including aggregate-only kernel inputs."""
    context = complete_cost_memory()
    if context is None:
        return native_time_s
    # Aggregate helpers can be invoked repeatedly inside one predictor. Join
    # their whole-kernel memory budget once at the public prediction boundary.
    if (context.completion is None or context.compute == "operator_roofline"
            or not context.completion.path_services):
        return 0.0
    return context.completion.resource_time_s


def resolve_prediction_execution_time(execution_time_s):
    """Aggregate-only kernels must still wait for an obligatory read response."""
    context = _PREDICTION_MEMORY_CONTEXT.get()
    if context is None or context.completion is None or context.completion.path_services:
        return execution_time_s
    return max(execution_time_s, context.completion.first_response_s)
