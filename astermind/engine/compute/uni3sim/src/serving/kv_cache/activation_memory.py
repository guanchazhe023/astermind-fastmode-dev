"""Source-derived live activation storage, independent of startup observations."""

from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_workload import has_fa3_mla_model_source
from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import runtime_lru_cache, RuntimeCache

from collections.abc import Mapping
from collections import OrderedDict
from dataclasses import replace
import hashlib
from itertools import accumulate
import json
from multiprocessing.util import ForkAwareThreadLock
from types import MappingProxyType
from astermind.engine.compute.uni3sim.src.kernel.memory_access import MemoryAllocation
from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import ModelConfig
from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import ForwardActivationGroup, ForwardCollectiveGroup, ForwardKVCacheGroup, ForwardPipelineGroup, ForwardTrace
from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _capture_allocation_ports, _CaptureActivations
from astermind.engine.compute.uni3sim.src.serving.workload.step_operator_graph import StepOperatorGraph, OperatorType, OperatorNode


_peak_identity_cache = RuntimeCache()
_capture_identity_cache = RuntimeCache()
_source_sweeps = RuntimeCache()
_storage_identity_lock = ForkAwareThreadLock()


def _storage_identity_lookup(cache, identity, allocations, events):
    with _storage_identity_lock:
        if identity not in cache:
            return None
        retained_allocations, retained_events, result = cache[identity]
        if retained_allocations is not allocations or retained_events is not events:
            raise RuntimeError("storage input identity collision")
        cache.move_to_end(identity)
        return result


def _storage_identity_remember(cache, identity, allocations, events, result):
    with _storage_identity_lock:
        cache[identity] = (allocations, events, result)
        if len(cache) > 128:
            cache.popitem(last=False)


def peak_live_activation_bytes(
    allocations: tuple[MemoryAllocation, ...], event_order: tuple[str, ...],
    *, start_event: str | None = None, end_event: str | None = None,
) -> tuple[int, tuple[str, ...]]:
    """Sweep exact lifetimes, reusing only complete immutable storage inputs."""
    peak, slots = _activation_peak_slots(allocations, event_order, start_event, end_event)
    return peak, tuple(allocations[index].allocation_id for index in slots)


def _activation_peak_slots(allocations, event_order, start_event, end_event, *, source_frame=None):
    """Keep input positions so reports use this frame's actual allocations."""
    projected = type(allocations) is _CaptureActivations
    if projected and (source_frame is None or start_event is not None or end_event is not None
            or _capture_allocation_ports(source_frame, allocations, event_order) is None):
        allocations = tuple(allocations)
        projected = False
    if _BYPASS_REUSE.get():
        return _peak_live_activation_bytes(allocations, _activation_event_indices(event_order),
            start_event=start_event, end_event=end_event)
    native_scope = ((start_event is None or type(start_event) is str)
        and (end_event is None or type(end_event) is str))
    identity = (id(allocations), id(event_order), start_event, end_event) if native_scope else None
    if identity is not None:
        cached = _storage_identity_lookup(_peak_identity_cache, identity, allocations, event_order)
        if cached is not None:
            return cached
    if projected:
        result = _peak_live_activation_bytes(allocations, _activation_event_indices(event_order))
        _storage_identity_remember(_peak_identity_cache, identity, allocations, event_order, result)
        return result
    if (native_scope and type(allocations) is tuple and type(event_order) is tuple
            and all(type(allocation) is MemoryAllocation for allocation in allocations)):
        binding = None if source_frame is None else _capture_allocation_ports(source_frame, allocations, event_order)
        if start_event is None and end_event is None and binding is not None:
            result = _bound_source_peak(allocations, event_order, None, *binding)
        elif source_frame is not None:
            result = _peak_live_activation_bytes(allocations, _activation_event_indices(event_order),
                start_event=start_event, end_event=end_event)
        else:
            # Validate before hashing. A foreign string equal to a cached ID
            # cannot select an already validated order.
            _validate_activation_events(event_order)
            result = _cached_peak_live_activation_bytes(allocations, event_order, start_event, end_event)
        _storage_identity_remember(_peak_identity_cache, identity, allocations, event_order, result)
        return result
    return _peak_live_activation_bytes(allocations, _activation_event_indices(event_order),
        start_event=start_event, end_event=end_event)


def _transient_event_order(trace):
    # ForwardTrace.event_order copies its live event list on every read.
    # Only a sealed tuple can reappear in an identity lookup. External
    # providers keep the ordinary complete-input checks.
    return type(trace) is ForwardTrace and type(trace._events) is list


def source_capture_activation_peak(trace, capture):
    """Reuse this exact capture's strict allocation window, never global peak."""
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _eager_activation_source, _source_activation_allocations
    bypass = _BYPASS_REUSE.get()
    begin_event, end_event = capture["begin_event"], capture["end_event"]
    if (type(trace) is ForwardTrace and "_capture_storage" not in vars(trace)
            and type(begin_event) is str and begin_event.endswith(":capture.begin")
            and type(end_event) is str and end_event.endswith(":capture.end")):
        # Step naming preserves both capture markers and the event order.
        # Sweep the bound rank, then qualify only the live storage IDs.
        eager = _eager_activation_source(trace)
        if eager is not None:
            bound, names = eager
            peak, live = source_capture_activation_peak(bound, capture)
            return peak, tuple(map(names.__getitem__, live))
    allocations = trace.activation_allocations if bypass else _source_activation_allocations(trace)
    events = trace.event_order
    transient = not bypass and _transient_event_order(trace)
    projected = type(allocations) is _CaptureActivations
    if projected and _capture_allocation_ports(trace, allocations, events) is None:
        allocations = tuple(allocations)
        projected = False
    cacheable = (not transient and not bypass and type(allocations) in (tuple, _CaptureActivations) and type(events) is tuple
        and type(begin_event) is str and type(end_event) is str)
    identity = (id(allocations), id(events), begin_event, end_event) if cacheable else None
    if identity is not None:
        cached = _storage_identity_lookup(_capture_identity_cache, identity, allocations, events)
        if cached is not None:
            return cached
        binding = None if projected else _capture_allocation_ports(trace, allocations, events)
        if binding is not None and all(type(item) is MemoryAllocation for item in allocations):
            peak, slots = _bound_source_peak(allocations, events, (begin_event, end_event), *binding)
            result = peak, tuple(allocations[i].allocation_id for i in slots)
            _storage_identity_remember(_capture_identity_cache, identity, allocations, events, result)
            return result
    indices = _activation_event_indices(events)
    begin, end = indices[begin_event], indices[end_event]
    if projected:
        window = tuple(allocations[i] for i, site in enumerate(allocations.sites)
            if begin < indices[site.allocated_event] < end)
    else:
        window = tuple(allocation for allocation in allocations if begin < indices[allocation.allocated_event] < end)
    if projected or transient or (cacheable and all(type(value) is MemoryAllocation for value in allocations)):
        # The window owns an independent sweep. Consume the index just used
        # to select it, without hashing and retaining a second allocation tuple.
        peak, slots = _peak_live_activation_bytes(window, indices, start_event=None, end_event=None)
        result = peak, tuple(window[slot].allocation_id for slot in slots)
        if identity is not None:
            _storage_identity_remember(_capture_identity_cache, identity, allocations, events, result)
        return result
    return peak_live_activation_bytes(window, events)


def _index_activation_events(events):
    indices = {event: index for index, event in enumerate(events)}
    if len(indices) != len(events):
        raise ValueError("activation liveness requires unique ordered event IDs")
    return MappingProxyType(indices)


_cached_event_indices = runtime_lru_cache(maxsize=16)(_index_activation_events)


def _validate_activation_events(events):
    if not isinstance(events, tuple) or not events:
        raise ValueError("activation liveness requires unique ordered event IDs")
    for event in events:
        if type(event) is not str or not event:
            raise ValueError("activation liveness requires unique ordered event IDs")


def _activation_event_indices(events):
    _validate_activation_events(events)
    if type(events) is tuple and not _BYPASS_REUSE.get():
        return _cached_event_indices(events)
    return _index_activation_events(events)


@runtime_lru_cache(maxsize=128)
def _cached_peak_live_activation_bytes(allocations, event_order, start_event, end_event):
    # Frozen canonical allocations contain every geometry and lifetime field;
    # equal IDs alone are insufficient. Eviction simply repeats the same sweep.
    return _peak_live_activation_bytes(allocations, _cached_event_indices(event_order),
        start_event=start_event, end_event=end_event)


def _peak_live_activation_bytes(
    allocations: tuple[MemoryAllocation, ...], indices: Mapping[str, int],
    *, start_event: str | None = None, end_event: str | None = None,
) -> tuple[int, tuple[int, ...]]:
    return _activation_sweep(allocations, indices, start_event=start_event, end_event=end_event)[:2]


def _activation_sweep(allocations, indices, *, start_event, end_event):
    """Maximum unique live allocation bytes on an explicit total event order.

    Lifetimes are half-open [allocated_event, freed_event); None lasts to
    the end. Views do not create MemoryAllocations. The caller must encode
    asynchronous overlap in the event order, rather than freeing at enqueue.
    Activation callers exclude weights, persistent state and KV. Profiling
    can also sweep every source object, then subtract its final live state;
    an optional event scope excludes unrelated setup/teardown peaks.
    Scope sampling includes both named boundary events; storage lifetimes
    themselves remain half-open.
    """
    # A port may supply several independent allocations. Events and IDs
    # belong to the sites, while sizes and devices come from the current inputs.
    lifetimes = allocations
    if type(allocations) is _CaptureActivations:
        lifetimes, allocations = allocations.sites, allocations.values
    if not isinstance(allocations, tuple) or any(not isinstance(a, MemoryAllocation) for a in allocations):
        raise TypeError("activation liveness requires canonical MemoryAllocation objects")
    if len(lifetimes) != len(allocations) or len({a.allocation_id for a in lifetimes}) != len(allocations):
        raise ValueError("activation allocations must have unique storage IDs; aliases are views")
    if len({a.device_id for a in allocations}) > 1:
        raise ValueError("activation liveness must be computed per physical rank")
    if (start_event is None) != (end_event is None):
        raise ValueError("a storage measurement scope needs both start and end events")
    if start_event is not None:
        if start_event not in indices or end_event not in indices or indices[start_event] >= indices[end_event]:
            raise ValueError("storage measurement scope must reference ordered known events")
        scope_start, scope_end = indices[start_event], indices[end_event] + 1
    intervals = []
    event_count = len(indices)
    deltas = [0] * (event_count + 1)
    for slot, allocation in enumerate(lifetimes):
        try:
            start = indices[allocation.allocated_event]
            end = event_count if allocation.freed_event is None else indices[allocation.freed_event]
        except KeyError as error:
            raise ValueError("activation lifetime references an unknown event") from error
        if start >= end:
            raise ValueError("activation allocation must be freed after allocation")
        if start_event is not None:
            start, end = max(start, scope_start), min(end, scope_end)
            if start >= end:
                continue
        intervals.append((slot, start, end))
        size = allocation.size_bytes if lifetimes is allocations else allocations[slot].size_bytes
        deltas[start] += size
        deltas[end] -= size
    # Apply all changes at each event together. The sentinel releases only
    # the remaining storage, so it cannot establish a new peak.
    sizes = list(accumulate(deltas, initial=0))
    peak = max(sizes)
    # list.index retains the first witness on ties. The initial zero
    # precedes event 0 and handles an empty measurement window.
    peak_index = max(0, sizes.index(peak) - 1)
    witnesses = tuple(slot for slot, start, end in intervals if start <= peak_index < end)
    return peak, witnesses, intervals


def _bound_source_peak(allocations, events, window, ports, inputs):
    """Evaluate the full model and each strict capture window independently."""
    identity = id(ports), id(events), window
    candidates = _storage_identity_lookup(_source_sweeps, identity, ports, events)
    # Every transient allocation is issued by the same declaration as the
    # original sweep. Check this frame's actual sizes and device membership.
    uniform = all(type(item.size_bytes) is int and item.size_bytes > 0
        and type(item.device_id) is str and item.device_id == inputs[0].device_id for item in inputs)
    if candidates and uniform:
        return _evaluate_live_sets(allocations, candidates)

    indices = _activation_event_indices(events)
    if window is None:
        rows = range(len(allocations))
        selected = allocations
    else:
        begin, end = (indices[event] for event in window)
        # The capture includes only allocations created strictly between
        # its markers, with each selected lifetime still swept in full.
        rows = tuple(i for i, item in enumerate(allocations) if begin < indices[item.allocated_event] < end)
        selected = tuple(map(allocations.__getitem__, rows))
    peak, witnesses, intervals = _activation_sweep(selected, indices, start_event=None, end_event=None)
    if candidates is None and uniform:
        candidates = _compile_live_sets(allocations, ports, inputs, rows, intervals, len(events))
        _storage_identity_remember(_source_sweeps, identity, ports, events, candidates)
    return peak, tuple(rows[i] for i in witnesses)


def _compile_live_sets(allocations, ports, inputs, rows, intervals, count):
    """Keep the earliest witness of each distinct sum of storage inputs."""
    # The same input port can size several independent live objects. Never
    # group separate inputs simply because their current byte counts agree.
    sources = [None] * len(allocations)
    for source, positions in enumerate(ports):
        value = inputs[source]
        for position in positions:
            item = allocations[position]
            if item.device_id != value.device_id or item.size_bytes != value.size_bytes:
                return ()
            sources[position] = source
    if None in sources:
        return ()
    updates = [[] for _ in range(count + 1)]
    for slot, start, end in intervals:
        index = rows[slot]
        updates[start].append((index, True))
        updates[end].append((index, False))
    live, seen, retained = set(), {}, 0
    for changes in updates:
        if not changes:
            continue
        added = False
        for index, birth in changes:
            if birth:
                live.add(index)
                added = True
            else:
                live.remove(index)
        # Releases alone cannot raise the peak. Include multiplicity but
        # keep the actual live allocation positions in original input order.
        if added:
            terms = tuple(sorted(map(sources.__getitem__, live)))
            if terms not in seen:
                retained += len(live)
                if retained > count + len(allocations):
                    # Bound retained work linearly for heavily overlapping lifetimes.
                    return ()
                seen[terms] = tuple(sorted(live))
    return tuple(seen.values())


def _evaluate_live_sets(allocations, candidates):
    peak, witnesses = 0, ()
    for positions in candidates:
        current = sum(allocations[i].size_bytes for i in positions)
        if current > peak:
            peak, witnesses = current, positions
    return peak, witnesses


def source_profile_storage_headroom(trace, *, start_event, end_event):
    """Separate peak source storage from state retained after profiling.

    vLLM0.30 memory_profiling subtracts after-profile allocated memory from
    the allocation peak for transient_peak_headroom. Cached buffers created
    late in the run therefore cannot simply be excluded from every event.
    This accounts only for the source objects represented by this trace.
    """
    parameters = trace.parameter_allocation_ids
    return _profile_storage_measurements(tuple(a for a in trace.allocations if a.allocation_id not in parameters), trace.event_order,
        start_event=start_event, end_event=end_event)


def _profile_storage_measurements(allocations, events, *, start_event, end_event):
    peak, live = peak_live_activation_bytes(allocations, events,
        start_event=start_event, end_event=end_event)
    indices = {event: index for index, event in enumerate(events)}

    def snapshot(event):
        index = indices[event]
        objects = tuple(a for a in allocations if indices[a.allocated_event] <= index
            and (a.freed_event is None or index < indices[a.freed_event]))
        return sum(a.size_bytes for a in objects), tuple(a.allocation_id for a in objects)

    before, before_ids = snapshot(start_event)
    after, after_ids = snapshot(end_event)
    if peak < after:
        raise AssertionError("profile storage peak cannot be below its final live state")
    retained = set(after_ids)
    nonretained = tuple(a for a in allocations if a.allocation_id not in retained)
    temporary_peak, temporary_ids = peak_live_activation_bytes(nonretained, events,
        start_event=start_event, end_event=end_event)
    # A capacity ledger can charge the complete final retained set once,
    # plus the maximum simultaneous storage outside that set. This also
    # covers old arenas/aliases during growth. It is a source budget bound,
    # not the profile metric (peak - after), or an observed point estimate.
    if after + temporary_peak < peak:
        raise AssertionError("retained and nonretained source partition does not cover its peak")
    return {"peak_source_storage_bytes": peak, "peak_live_allocation_ids": live,
        "before_profile_source_bytes": before, "before_profile_allocation_ids": before_ids,
        "after_profile_source_bytes": after, "after_profile_allocation_ids": after_ids,
        "retained_source_growth_bytes": after - before,
        "transient_source_headroom_bytes": peak - after,
        "nonretained_source_peak_bytes": temporary_peak,
        "nonretained_peak_live_allocation_ids": temporary_ids,
        "retained_plus_nonretained_source_budget_bytes": after + temporary_peak,
        "scope": "traced source objects only; runtime/library/allocator state not implied"}


def _validated_dependency_liveness(trace, escaped_allocation_ids, start_event, end_event):
    if not isinstance(trace, ForwardTrace):
        raise TypeError("dependency liveness requires one actual rank-local ForwardTrace")
    if (not isinstance(escaped_allocation_ids, tuple)
            or any(type(name) is not str or not name for name in escaped_allocation_ids)
            or len(set(escaped_allocation_ids)) != len(escaped_allocation_ids)):
        raise ValueError("escaped storage must be unique explicit allocation IDs")
    allocations, views, events, graph = trace.allocations, trace.views, trace.event_order, trace.graph
    by_id = {allocation.allocation_id: allocation for allocation in allocations}
    view_ids = {view.view_id: view.allocation_id for view in views}
    if any(name not in by_id for name in escaped_allocation_ids):
        raise ValueError("escaped storage is outside the source allocation contract")
    # Reuse the canonical interval validator before deriving shorter lives.
    source_peak, source_live = peak_live_activation_bytes(trace.activation_allocations, events,
        start_event=start_event, end_event=end_event)
    indices = {event: index for index, event in enumerate(events)}
    returns = {}
    for index, event in enumerate(events):
        parts = event.split(":", 2)
        if len(parts) == 3 and parts[1] == "return":
            payload = parts[2]
            if payload in returns:
                raise ValueError("dependency liveness requires one return per source operation")
            returns[payload] = index
    if tuple(returns) != tuple(node.node_id for node in graph.nodes):
        raise ValueError("dependency liveness requires the complete synchronous source operation order")
    if any(returns[edge.source] >= returns[edge.destination] for edge in graph.edges):
        raise ValueError("source execution order violates the declared dependency graph")
    last_use, final_writes = {}, set()
    for node in graph.nodes:
        if node.rank != trace.rank or any(field not in node.attributes
                for field in ("symbolic_tensor_inputs", "symbolic_tensor_outputs")):
            raise ValueError("dependency liveness requires complete typed rank-local ports")
        ports = [node.attributes["symbolic_tensor_inputs"], node.attributes["symbolic_tensor_outputs"]]
        if "symbolic_tensor_controls" in node.attributes:
            ports.append(node.attributes["symbolic_tensor_controls"])
        if any(not isinstance(port, tuple) or any(name not in view_ids for name in port) for port in ports):
            raise ValueError("dependency liveness encountered undeclared tensor views")
        touched = {view_ids[name] for port in ports for name in port}
        writes = {view_ids[name] for name in ports[1]}
        for name in touched:
            allocation = by_id[name]
            position = returns[node.node_id]
            end = len(events) if allocation.freed_event is None else indices[allocation.freed_event]
            if not indices[allocation.allocated_event] <= position < end:
                raise ValueError("typed operation uses storage outside its source lifetime")
            last_use[name] = position
            final_writes.discard(name)
        final_writes.update(writes)
    activation_ids = {allocation.allocation_id for allocation in trace.activation_allocations}
    protected = (set(by_id) - activation_ids) | set(escaped_allocation_ids) | final_writes
    protected.update(name for name, allocation in by_id.items()
        if allocation.freed_event is None or name not in last_use)
    return (allocations, events, graph, by_id, view_ids, source_peak, source_live, indices, returns, last_use, activation_ids, protected)


def dependency_last_use_storage_report(trace, *, escaped_allocation_ids, start_event=None, end_event=None):
    """Analyze one synchronous typed graph without rewriting its eager trace.

    All aliases share their allocation's last input/output/control use. An
    eligible object retires at the first source event after that operation
    returns, while retaining its original birth and thus producer overlap.
    Persistent objects, explicit escapes, still-live objects, final writes
    without consumers, and objects without typed graph ports retain their
    source intervals. This is a defined analytical retirement policy, not a
    compiler allocation plan or a prediction of arbitrary asynchronous use.
    """
    (allocations, events, graph, by_id, view_ids, source_peak, source_live,
        indices, returns, last_use, activation_ids, protected) = _validated_dependency_liveness(
            trace, escaped_allocation_ids, start_event, end_event)
    projected, retired = [], []
    for allocation in allocations:
        name = allocation.allocation_id
        if name not in protected and last_use[name] + 1 < indices[allocation.freed_event]:
            retired.append(name)
            allocation = replace(allocation, freed_event=events[last_use[name] + 1])
        projected.append(allocation)
    projected = tuple(projected)
    analytical = tuple(allocation for allocation in projected if allocation.allocation_id in activation_ids)
    peak, live = peak_live_activation_bytes(analytical, events, start_event=start_event, end_event=end_event)
    if peak > source_peak:
        raise AssertionError("last-use retirement cannot increase the same source-order peak")
    return {"analytical_activation_peak_bytes": peak, "analytical_peak_live_allocation_ids": live,
        "eager_source_activation_peak_bytes": source_peak, "eager_source_peak_live_allocation_ids": source_live,
        "retired_after_dependency_last_use": tuple(retired), "protected_source_lifetimes": tuple(sorted(protected)),
        "escaped_allocation_ids": escaped_allocation_ids,
        "source_graph_nodes": len(graph.nodes), "physical_rank": trace.rank,
        "retirement_policy": "first_source_event_after_final_typed_operation_return",
        "scope": "synchronous_complete_typed_graph_policy_with_conservative_escape_and_opaque_storage_retention",
        "actual_compiler_plan_bound": False, "complete_worker_memory_accepted": False,
        "limitations": ("undeclared_external_consumers_are_outside_this_closed_typed_graph_scenario",
            "no_cross_stream_retirement_or_library_workspace_inferred", "source_intervals_and_graph_are_unchanged")}


def segment_reference_storage_report(trace, *, split_node_ids, escaped_allocation_ids,
        start_event, end_event, segment_start_event, segment_end_event):
    """Source partition policy; caller retains segment inputs until return.

    Split nodes and model scope are explicit source contracts, never inferred
    from shape or an observation. Original graph/intervals remain unchanged.
    """
    (allocations, events, graph, by_id, view_ids, source_peak, source_live,
        indices, returns, last_use, activation_ids, protected) = _validated_dependency_liveness(
            trace, escaped_allocation_ids, start_event, end_event)
    if (not isinstance(split_node_ids, tuple) or not split_node_ids
            or any(not isinstance(name, str) or not name for name in split_node_ids)
            or len(set(split_node_ids)) != len(split_node_ids)):
        raise ValueError("segment policy requires unique explicit split-node IDs")
    if segment_start_event not in indices or segment_end_event not in indices:
        raise ValueError("segment scope contains unknown source events")
    begin, end = indices[segment_start_event], indices[segment_end_event]
    if begin < indices[start_event] or end > indices[end_event]:
        raise ValueError("segment scope must be inside the measured source profile")
    if begin >= end:
        raise ValueError("segment policy requires an ordered explicit source scope")
    nodes = tuple(node for node in graph.nodes if begin <= returns[node.node_id] < end)
    node_ids = tuple(node.node_id for node in nodes)
    if not set(split_node_ids) <= set(node_ids) or tuple(
            name for name in node_ids if name in split_node_ids) != split_node_ids:
        raise ValueError("split nodes must follow the declared model scope order")
    groups, current = [], []
    for node in nodes:
        if node.node_id in split_node_ids:
            if current:
                groups.append(tuple(current))
                current = []
            groups.append((node,))
        else:
            current.append(node)
    if current:
        groups.append(tuple(current))
    # Preserve all storage participating in operations outside the selected
    # compiled model scope; this never reinterprets the eager worker/head.
    for node in graph.nodes:
        if node.node_id not in node_ids:
            for field in ("symbolic_tensor_inputs", "symbolic_tensor_outputs", "symbolic_tensor_controls"):
                if field in node.attributes:
                    protected.update(view_ids[view] for view in node.attributes[field])
    produced, incoming_groups = {}, []
    for group_index, group in enumerate(groups):
        incoming = set()
        for node in group:
            inputs = node.attributes["symbolic_tensor_inputs"]
            outputs = node.attributes["symbolic_tensor_outputs"]
            controls = () if "symbolic_tensor_controls" not in node.attributes else node.attributes["symbolic_tensor_controls"]
            for view in (*inputs, *controls):
                storage = view_ids[view]
                if storage not in produced or produced[storage] < group_index:
                    incoming.add(storage)
            for view in outputs:
                if view_ids[view] not in produced:
                    produced[view_ids[view]] = group_index
        group_return = returns[group[-1].node_id]
        for storage in incoming:
            last_use[storage] = max(last_use[storage], group_return)
        incoming_groups.append(tuple(sorted(incoming)))
    projected = tuple(replace(allocation, freed_event=events[last_use[allocation.allocation_id] + 1])
        if allocation.allocation_id not in protected else allocation for allocation in allocations)
    analytical = tuple(a for a in projected if a.allocation_id in activation_ids)
    peak, live = peak_live_activation_bytes(analytical, events)
    parameters = trace.parameter_allocation_ids
    measurements = _profile_storage_measurements(tuple(a for a in projected if a.allocation_id not in parameters), events, start_event=start_event, end_event=end_event)
    return {"peak_bytes": peak, "peak_live_allocation_ids": live,
        "peak_live_allocations": tuple({"allocation_id": name, "bytes": by_id[name].size_bytes} for name in live),
        "allocation_count": len(projected), "source_workspace_capacity_bytes": trace.workspace_capacity_bytes,
        "persistent_source_objects": tuple({"allocation_id": a.allocation_id, "bytes": a.size_bytes}
            for a in allocations if a.allocation_id not in activation_ids and a.allocation_id not in parameters),
        "profile_storage_measurements": measurements,
        "segments": tuple({"nodes": tuple(n.node_id for n in group), "incoming_storage_ids": incoming}
            for group, incoming in zip(groups, incoming_groups)),
        "escaped_allocation_ids": escaped_allocation_ids, "protected_source_lifetimes": tuple(sorted(protected)),
        "retirement_policy": "typed_last_use_with_segment_caller_input_retention",
        "actual_compiler_plan_bound": False, "complete_worker_memory_accepted": False,
        "normal_capacity_accepted": False}


def _native_observer_report(source, graph, source_profile, traces, compute):
    # An already bound frame can outlive the experiment cache scope. An
    # independent observation must neither read nor prime its source owner.
    if (_BYPASS_REUSE.get() or source_profile != "cuda_eager_inplace"
            or type(source) is not ForwardCollectiveGroup or len(traces) != 2
            or "_native_source_frame" not in graph.__dict__):
        return None
    from copy import deepcopy
    from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.memory_bindings import _memory_fields
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import (
        ForwardCollectiveSourceProgram, ForwardSourceProgram, _NativeSourceFrame, _NativeStorageOverlay)

    frame = graph.__dict__["_native_source_frame"]
    if type(frame) is not _NativeSourceFrame:
        return None
    # Fixed geometry cannot use this observer. Let the ordinary projection
    # check its owner once. Any eligible cache read or write still requires
    # the complete live recipe and source check.
    owner = frame.program_reference()
    if (type(owner) is not ForwardCollectiveSourceProgram or source._recorded_graph is not graph
            or type(owner.rank_programs) is not tuple
            or any(type(rank) is not ForwardSourceProgram or not rank.geometry_rebind
                   for rank in owner.rank_programs)
            or frame.owner() is not owner):
        return None
    snapshots = tuple(rank.__dict__["_native_storage_template"] if "_native_storage_template" in rank.__dict__ else None
        for rank in owner.rank_programs)
    if any(snapshot is None for snapshot in snapshots):
        return None
    rank_keys = []
    for trace, snapshot in zip(traces, snapshots, strict=True):
        owned = trace.__dict__["_owned_memory_storage"] if "_owned_memory_storage" in trace.__dict__ else None
        if (type(owned) is not tuple or len(owned) != 6
                or type(owned[2]) is not _NativeStorageOverlay or type(owned[3]) is not _NativeStorageOverlay
                or trace._allocations is not owned[0] or trace._views is not owned[1]
                or trace._persistent_ids is not owned[4] or trace._events is not owned[5]
                or trace._persistent_ids is not snapshot[2] or trace._events is not snapshot[6]):
            return None
        captures = []
        for capture in trace.source_captures:
            inputs = tuple((name, port["shape"], port["dtype"], port["bytes"], port["storage_id"])
                for name, port in capture["inputs"].items())
            output = capture["output"]
            captures.append((capture["logical_tokens"], capture["model_input_tokens"],
                capture["key"], capture["runtime_mode"], capture["source_stage"],
                capture["begin_event"], capture["end_event"], inputs,
                (output["shape"], output["dtype"], output["bytes"], output["storage_id"])))
        rank_keys.append((trace.rank, len(trace._views),
            tuple(sorted(trace.workspace_capacity_bytes.items())), tuple(captures)))
    key = id(frame.template), source_profile, tuple(rank_keys)
    if "_native_observer_reports" not in owner.__dict__:
        owner.__dict__["_native_observer_reports"] = OrderedDict()
    cache = owner.__dict__["_native_observer_reports"]
    if key in cache:
        cached_snapshots, expected, report = cache[key]
        if all(current is previous for current, previous in zip(snapshots, cached_snapshots, strict=True)):
            current = tuple(tuple((type(allocation), _memory_fields(allocation))
                for allocation in trace.activation_allocations) for trace in traces)
            if current == expected:
                cache.move_to_end(key)
                return deepcopy(report)
    report = compute()
    expected = tuple(tuple((type(allocation), _memory_fields(allocation))
        for allocation in trace.activation_allocations) for trace in traces)
    cache[key] = snapshots, expected, deepcopy(report)
    cache.move_to_end(key)
    if len(cache) > 64:
        cache.popitem(last=False)
    return report


def symbolic_forward_storage_report(source, graph, *, source_profile):
    if isinstance(source, ForwardTrace):
        traces = (source,)
    elif isinstance(source, (ForwardActivationGroup, ForwardCollectiveGroup, ForwardKVCacheGroup, ForwardPipelineGroup)):
        traces = source.traces
    else:
        raise TypeError("source memory requires the actual symbolic forward trace")
    if not isinstance(graph, StepOperatorGraph) or not isinstance(source_profile, str) or not source_profile:
        raise TypeError("source memory requires its workload graph and declared source profile")
    cached = _native_observer_report(source, graph, source_profile, traces,
        lambda: _compute_symbolic_forward_storage_report(source, graph, source_profile=source_profile))
    if cached is not None:
        return cached
    return _compute_symbolic_forward_storage_report(source, graph, source_profile=source_profile)


def kimi_k3_source_cache_storage_report(source, *, native_workers, physical_ranks):
    """Reconcile logical K3 source pools with validated native page metadata.

    Logical per-layer tensors retain dense coordinates for dependency/traffic
    analysis. They are projections into the native arena, not extra allocations
    to add to that arena. This check does not bind GPU tensors or change their
    source storage identities, allocator policy or acceptance status.
    """
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES

    if isinstance(source, ForwardTrace):
        traces = (source,)
    elif isinstance(source, (ForwardActivationGroup, ForwardCollectiveGroup, ForwardKVCacheGroup, ForwardPipelineGroup)):
        traces = source.traces
    else:
        raise TypeError("K3 cache reconciliation requires the actual symbolic source")
    if (not isinstance(native_workers, tuple) or not isinstance(physical_ranks, tuple)
            or len(traces) != len(native_workers) or len(traces) != len(physical_ranks)
            or len(set(physical_ranks)) != len(physical_ranks)
            or tuple(trace.rank for trace in traces) != physical_ranks):
        raise ValueError("K3 cache reconciliation requires matching physical rank order")
    dtype_names = {"bfloat16": "bf16", "float32": "fp32", "uint8": "uint8"}
    ranks = {}
    for trace, native in zip(traces, native_workers, strict=True):
        rows, logical_bytes = [], 0
        blocks, arena = native["num_blocks"], native["shared_arena_bytes"]
        if type(blocks) is not int or blocks <= 0 or type(arena) is not int or arena <= 0:
            raise ValueError("K3 cache reconciliation requires positive native capacities")
        owners = set()
        for layer in native["layers"]:
            owner = layer["owner"]
            parts = owner.split(".")
            index = parts[5:] == ["dsa_indexer", "k_cache"]
            if (len(parts) != (7 if index else 5) or parts[:3] != ["language_model", "model", "layers"]
                    or parts[4] != "self_attn" or not parts[3].isdigit() or owner in owners
                    or index and layer["spec_type"] != "MLAAttentionSpec"):
                raise ValueError("K3 cache reconciliation requires unique source attention owners")
            owners.add(owner)
            prefix = f"layer-{int(parts[3])}:attention"
            if layer["spec_type"] == "MambaSpec":
                if len(layer["states"]) != 2:
                    raise ValueError("K3 cache reconciliation requires conv and recurrent native states")
                first_state, second_state = layer["states"]
                if (first_state["offset_within_page_bytes"] != 0
                        or second_state["offset_within_page_bytes"] != first_state["state_content_bytes"]
                        or sum(state["state_content_bytes"] for state in layer["states"]) != layer["state_content_size_bytes"]
                        or layer["state_content_size_bytes"] > layer["page_size_bytes"]):
                    raise ValueError("K3 cache reconciliation has inconsistent packed native states")
                projections = []
                for suffix, state in zip(("conv-state", "recurrent-state"), layer["states"], strict=True):
                    shape, dtype = tuple(state["shape"]), dtype_names[state["dtype"]]
                    element_bytes = DTYPE_BYTES[dtype]
                    strides, stride = [], element_bytes
                    for dimension in reversed(shape):
                        strides.append(stride)
                        stride *= dimension
                    strides = tuple(reversed(strides))
                    transform = "identity"
                    if suffix == "conv-state":
                        if len(shape) != 2 or layer["conv_state_layout"] not in ("SD", "DS"):
                            raise ValueError("K3 cache reconciliation requires source-defined conv state orientation")
                        if layer["conv_state_layout"] == "SD":
                            # K3 forward transposes SD storage to the DS
                            # kernel view before all prefill/decode branches.
                            shape, strides = tuple(reversed(shape)), tuple(reversed(strides))
                            transform = "transpose_last_two_view_no_copy"
                    projections.append((suffix, (blocks, *shape), dtype,
                        blocks * state["state_content_bytes"], state["offset_within_page_bytes"], strides, transform))
            elif layer["spec_type"] == "MLAAttentionSpec":
                if (layer["num_kv_heads"] != 1 or layer["dtype"] != ("uint8" if index else "bfloat16")
                        or layer["page_size_bytes"] != layer["block_tokens"] * layer["head_size"]
                        * DTYPE_BYTES[dtype_names[layer["dtype"]]]):
                    raise ValueError("K3 cache reconciliation requires one typed MLA or index row")
                projections = (("index-cache" if index else "cache", (blocks * layer["block_tokens"], layer["head_size"]),
                    dtype_names[layer["dtype"]], blocks * layer["page_size_bytes"], 0,
                    (layer["head_size"] * DTYPE_BYTES[dtype_names[layer["dtype"]]], DTYPE_BYTES[dtype_names[layer["dtype"]]]),
                    "slot_to_block_and_token_in_page"),)
            else:
                raise NotImplementedError("K3 cache reconciliation requires native Mamba/MLA leaves")
            if (type(layer["block_stride_bytes"]) is not int or layer["block_stride_bytes"] <= 0
                    or layer["last_page_end_bytes"] != layer["block0_offset_bytes"]
                        + (blocks - 1) * layer["block_stride_bytes"] + layer["page_size_bytes"]
                    or not 0 <= layer["block0_offset_bytes"] < layer["last_page_end_bytes"] <= arena):
                raise ValueError("K3 cache reconciliation native page exceeds arena")
            for suffix, shape, dtype, size, state_offset, strides, transform in projections:
                key = trace.qualify(prefix + ":" + suffix)
                if key not in trace._views or key not in trace._allocations:
                    raise ValueError(f"K3 source is missing native cache owner {key}")
                view, allocation = trace._views[key], trace._allocations[key]
                if (key not in trace._persistent_ids or view.allocation_id != key
                        or view.shape != shape or view.dtype != dtype or allocation.size_bytes != size):
                    raise ValueError(f"K3 source logical cache differs from native state geometry: {key}; "
                        f"source={(view.shape, view.dtype, allocation.size_bytes)}, native={(shape, dtype, size)}")
                logical_bytes += size
                rows.append({"allocation_id": key, "owner": owner, "logical_projection_bytes": size,
                    "group_index": layer["group_index"], "block0_offset_bytes": layer["block0_offset_bytes"] + state_offset,
                    "block_stride_bytes": layer["block_stride_bytes"],
                    "native_intra_page_strides_bytes": strides, "logical_to_native_transform": transform})
        source_pools = {key for key in trace._persistent_ids
            if key.endswith((":attention:conv-state", ":attention:recurrent-state", ":attention:cache",
                             ":attention:index-cache"))}
        if not rows or {row["allocation_id"] for row in rows} != source_pools:
            raise ValueError("K3 cache reconciliation requires all stage-local source pools")
        ranks[str(trace.rank)] = {"native_shared_arena_bytes": arena,
            "logical_source_projection_bytes": logical_bytes, "additional_cache_charge_bytes": 0,
            "projections": tuple(rows)}
    return {"ranks": ranks, "normal_capacity_accepted": False, "gpu_cache_binding_executed": False,
        "scope": "source_logical_shapes_match_native_pages; physical_capacity_charges_native_arena_once"}


def _activation_peak_witnesses(allocations, trace, *, events=None, bind=None):
    if events is None:
        events = trace.event_order
    if bind is None and _transient_event_order(trace) and not _BYPASS_REUSE.get():
        peak, slots = _peak_live_activation_bytes(allocations, _activation_event_indices(events))
    else:
        peak, slots = _activation_peak_slots(allocations, events, None, None, source_frame=trace)
    live = map(allocations.__getitem__, slots)
    if bind is not None:
        live = map(bind, live)
    objects = tuple({"allocation_id": a.allocation_id, "size_bytes": a.size_bytes,
                     "allocated_event": a.allocated_event, "freed_event": a.freed_event}
                    for a in live)
    if sum(a["size_bytes"] for a in objects) != peak:
        raise AssertionError("source activation peak disagrees with its unique live storage")
    return peak, objects


def _compute_symbolic_forward_storage_report(source, graph, *, source_profile):
    """Summarize the same virtual forward, without replaying model code.

    Canonical allocation lifetimes remain the authority. Only peak witnesses
    are retained; tensor handles/events for the full forward can be released.
    Unrepresented workspace/runtime state prevents complete capacity claims.
    """
    if isinstance(source, ForwardTrace):
        traces = (source,)
    elif isinstance(source, (ForwardActivationGroup, ForwardCollectiveGroup, ForwardKVCacheGroup, ForwardPipelineGroup)):
        traces = source.traces
    else:
        raise TypeError("source memory requires the actual symbolic forward trace")
    if not isinstance(graph, StepOperatorGraph) or not isinstance(source_profile, str) or not source_profile:
        raise TypeError("source memory requires its workload graph and declared source profile")
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _rank_activation_inputs, _source_bound_storage_projection
    projection = None if _BYPASS_REUSE.get() else _source_bound_storage_projection(source, graph)
    if projection is None:
        ranks = {}
        for trace in traces:
            allocations, events, bind = _rank_activation_inputs(trace)
            if not events and "_idle_dense_ranks" in vars(source) and trace.rank in source._idle_dense_ranks:
                if (trace._nodes or trace._views or allocations or trace.source_captures
                        or any(trace.workspace_capacity_bytes.values())):
                    raise ValueError("idle dense stage has storage without lifetime events")
                peak, objects = 0, ()
            elif not events and "_expert_binding" in vars(graph):
                program, routes = graph._expert_binding
                if (program.ranks[trace.rank].coordinates.data in routes or trace._nodes or trace._views
                        or allocations or trace.source_captures):
                    raise ValueError("only a dormant expert queue can have an empty storage trace")
                # No activation lifetimes on this worker in this step. Its
                # weights, KV capacity and prior peaks are accounted separately.
                peak, objects = 0, ()
            else:
                peak, objects = _activation_peak_witnesses(allocations, trace, events=events, bind=bind)
            ranks[str(trace.rank)] = {"known_activation_peak_bytes": peak, "peak_live_storage": objects,
                "activation_allocation_count": len(allocations), "view_count": len(trace._views),
                "source_workspace_capacity_bytes": trace.workspace_capacity_bytes}
        graph_nodes, graph_edges = graph.node_count, graph.edge_count
    else:
        if type(projection) is not tuple or len(projection) != 3:
            raise TypeError("compiled source storage projection requires graph counts and rank rows")
        graph_nodes, graph_edges, rows = projection
        if (type(graph_nodes) is not int or graph_nodes <= 0
                or type(graph_edges) is not int or graph_edges < 0 or type(rows) is not tuple):
            raise TypeError("compiled source storage projection has invalid counts or rank rows")
        traces_by_rank = {trace.rank: trace for trace in traces}
        ranks = {}
        for row in rows:
            if type(row) is not tuple or len(row) != 4:
                raise TypeError("compiled source storage rank rows require all existing storage fields")
            rank, allocations, view_count, workspaces = row
            if (type(rank) is not int or rank not in traces_by_rank or str(rank) in ranks
                    or type(allocations) not in (tuple, _CaptureActivations) or type(view_count) is not int or view_count < 0
                    or not isinstance(workspaces, Mapping)):
                raise TypeError("compiled source storage rank row disagrees with its current source")
            peak, objects = _activation_peak_witnesses(allocations, traces_by_rank[rank])
            ranks[str(rank)] = {"known_activation_peak_bytes": peak, "peak_live_storage": objects,
                "activation_allocation_count": len(allocations), "view_count": view_count,
                "source_workspace_capacity_bytes": dict(workspaces)}
        if set(ranks) != {str(rank) for rank in traces_by_rank}:
            raise ValueError("compiled source storage projection must cover every actual rank")
    limitations = ("unrepresented_workspace_compiler_and_runtime_lifetimes",
        "logical_cache_is_not_native_physical_KV_capacity", "persistent_state_and_weights_are_separate")
    if isinstance(source, ForwardKVCacheGroup):
        limitations += ("host_kv_pages_and_retirement_owned_by_tier_manager_not_activation_storage_or_DMA_workspace",)
    return {"source_profile": source_profile, "graph_nodes": graph_nodes, "graph_edges": graph_edges,
        "ranks": ranks, "complete": False, "normal_capacity_accepted": False,
        "scope": "same_forward_known_source_storage_only_not_complete_worker_peak_or_bound",
        "limitations": limitations}


def source_forward_state_summary(source, graph):
    """Bind every source allocation's identity, location, capacity and lifetime."""
    if isinstance(source, ForwardTrace):
        traces = (source,)
    elif isinstance(source, (ForwardActivationGroup, ForwardCollectiveGroup, ForwardKVCacheGroup, ForwardPipelineGroup)):
        traces = source.traces
    else:
        raise TypeError("source state audit requires the actual symbolic forward trace")
    if not isinstance(graph, StepOperatorGraph):
        raise TypeError("source state audit requires its actual workload graph")
    ranks = {}
    for trace in traces:
        records = []
        domains = {}
        freed_count = freed_bytes = live_count = live_bytes = 0
        for allocation in trace.allocations:
            record = {
                "allocation_id": allocation.allocation_id,
                "device_id": allocation.device_id,
                "memory_domain": allocation.memory_domain,
                "size_bytes": allocation.size_bytes,
                "address_level": allocation.address_level.value,
                "base_address_bytes": allocation.base_address_bytes,
                "mapping_ref": allocation.mapping_ref,
                "allocated_event": allocation.allocated_event,
                "freed_event": allocation.freed_event,
            }
            records.append(record)
            domain_key = (allocation.memory_domain
                if allocation.memory_domain is not None else "not_declared")
            domain = domains[domain_key] if domain_key in domains else {
                "allocation_count": 0, "allocation_bytes": 0}
            domain["allocation_count"] += 1
            domain["allocation_bytes"] += allocation.size_bytes
            domains[domain_key] = domain
            if allocation.freed_event is None:
                live_count += 1
                live_bytes += allocation.size_bytes
            else:
                freed_count += 1
                freed_bytes += allocation.size_bytes
        records.sort(key=lambda record: record["allocation_id"])
        encoded = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ranks[str(trace.rank)] = {
            "allocation_count": len(records),
            "allocation_bytes": sum(record["size_bytes"] for record in records),
            "freed_allocation_count": freed_count,
            "freed_allocation_bytes": freed_bytes,
            "live_allocation_count": live_count,
            "live_allocation_bytes": live_bytes,
            "memory_domains": domains,
            "allocation_state_sha256": hashlib.sha256(encoded).hexdigest(),
        }
    return {"ranks": ranks,
        "scope": "source_forward_allocation_lifecycle_not_complete_runtime_state"}


class SourceActivationMemoryAccumulator:
    """Retain scalar per-step peaks and one witness per pool/physical rank.

    Full trace objects are never retained. Missing source reports are not
    observed zeros. Maxima of independent rank/forward snapshots do not prove
    a global asynchronous worker peak or a complete runtime capacity budget.
    """

    def __init__(self, *, rank_pools=None):
        if rank_pools is not None and (not isinstance(rank_pools, Mapping) or not rank_pools
                or any(not isinstance(rank, str) or not rank.isascii() or not rank.isdecimal()
                    or not isinstance(pool, str) or not pool for rank, pool in rank_pools.items())):
            raise ValueError("source memory placement needs explicit physical rank to pool ownership")
        self._rank_pools = None if rank_pools is None else dict(rank_pools)
        self._steps = set()
        self._series = []
        self._pools = {}

    def consume_step(self, schedule, pool, report):
        """Only independent expert backbones can leave entire DP queues idle."""
        if schedule.pool_name != pool.name:
            raise ValueError("source memory step belongs to a different pool")
        cfg = pool.parallel_plan.config
        active = None
        if cfg.independent_expert_axis and cfg.enable_expert_parallel and cfg.data_parallel_size > 1:
            replicas = {request.data_parallel_rank for request in schedule.requests}
            active = {str(rank) for dp in replicas for rank in pool.request_ranks(dp)}
        self._consume(pool.name, schedule.step_id, report, active)

    def consume(self, pool_name, step_id, report):
        self._consume(pool_name, step_id, report, None)

    def _consume(self, pool_name, step_id, report, active):
        if not isinstance(pool_name, str) or not pool_name or not isinstance(step_id, str) or not step_id:
            raise ValueError("source memory needs explicit pool and step identities")
        if step_id in self._steps:
            raise ValueError("duplicate source memory step")
        required = {
                "source_profile", "graph_nodes", "graph_edges", "ranks", "complete",
                "normal_capacity_accepted", "scope", "limitations"}
        if (not isinstance(report, Mapping) or not required <= set(report)
                or set(report) - required - {"host_capture_timing"}):
            raise ValueError("source memory requires its complete declared report contract")
        if "host_capture_timing" in report:
            timing = report["host_capture_timing"]
            if (not isinstance(timing, Mapping) or set(timing) != {
                    "source_runtime_mode", "step_host_coverage_mode", "scope"}
                    or timing["source_runtime_mode"] not in ("FULL", "PIECEWISE")
                    or timing["step_host_coverage_mode"] not in ("FULL", "PIECEWISE")
                    or not isinstance(timing["scope"], str) or not timing["scope"]):
                raise ValueError("source memory Host capture annotation must declare valid source and step coverage")
        if (not isinstance(report["source_profile"], str) or not report["source_profile"]
                or not isinstance(report["ranks"], Mapping) or not report["ranks"]):
            raise ValueError("source memory requires a source identity and physical ranks")
        if any(type(report[name]) is not int or report[name] < minimum
               for name, minimum in (("graph_nodes", 1), ("graph_edges", 0))):
            raise ValueError("source memory graph counts are invalid")
        if report["complete"] is not False or report["normal_capacity_accepted"] is not False:
            raise ValueError("source memory snapshots cannot assert complete runtime capacity")
        for rank, record in report["ranks"].items():
            if not isinstance(rank, str) or not rank.isascii() or not rank.isdecimal():
                raise ValueError("source memory requires explicit nonnegative physical rank identities")
            peak = record["known_activation_peak_bytes"]
            objects = record["peak_live_storage"]
            if (type(peak) is not int or peak < 0
                    or len({a["allocation_id"] for a in objects}) != len(objects)
                    or sum(a["size_bytes"] for a in objects) != peak):
                raise ValueError("source memory peak disagrees with its unique live allocation witness")
        if self._rank_pools is not None and (pool_name not in self._rank_pools.values()
                or set(report["ranks"]) - set(self._rank_pools)):
            raise ValueError("source memory rank coverage is outside its configured pool placement")
        if active is not None and (self._rank_pools is None or set(report["ranks"]) != active
                or any(self._rank_pools[rank] != pool_name for rank in active)):
            raise ValueError(f"{pool_name}: source memory must cover exactly the scheduled DP replicas")
        partitions, rank_pools, peaks = {}, {}, {}
        for rank, record in report["ranks"].items():
            owner = pool_name if self._rank_pools is None else self._rank_pools[rank]
            rank_pools[rank] = owner
            if owner not in partitions:
                partitions[owner] = {}
            partitions[owner][rank] = record
            peaks[rank] = record["known_activation_peak_bytes"]
        for owner, records in partitions.items():
            if active is None and self._rank_pools is not None and set(records) != {
                    rank for rank, pool in self._rank_pools.items() if pool == owner}:
                raise ValueError("source memory report must cover every physical rank of its pool")
            if owner in self._pools:
                if active is None and set(self._pools[owner]["ranks"]) != set(records):
                    raise ValueError("source memory pool changed its physical rank coverage")
                if self._pools[owner]["source_profile"] != report["source_profile"]:
                    raise ValueError("one source memory pool cannot change forward source profiles")
        for owner, records in partitions.items():
            if owner not in self._pools:
                self._pools[owner] = {"source_profile": report["source_profile"], "ranks": {}}
            pool = self._pools[owner]
            for rank, record in records.items():
                peak = record["known_activation_peak_bytes"]
                if rank not in pool["ranks"] or peak > pool["ranks"][rank]["known_activation_peak_bytes"]:
                    pool["ranks"][rank] = {**record, "step_id": step_id,
                        "peak_live_storage": tuple(dict(a) for a in record["peak_live_storage"])}
            if active is not None:
                pool["inactive_physical_ranks"] = tuple(int(rank) for rank, name in self._rank_pools.items()
                    if name == owner and rank not in pool["ranks"])
        if not peaks:
            raise ValueError("source memory needs at least one physical rank")
        self._series.append({"step_id": step_id, "pool_name": pool_name,
            "known_activation_peak_bytes_by_rank": peaks,
            **({"rank_pool_names": rank_pools} if len(partitions) > 1 else {})})
        self._steps.add(step_id)

    def manifest(self, *, total_steps):
        if type(total_steps) is not int or total_steps < len(self._series):
            raise ValueError("source memory coverage exceeds total simulation steps")
        if not self._series:
            return None
        return {"reported_steps": len(self._series), "total_simulation_steps": total_steps,
            "all_steps_reported": len(self._series) == total_steps, "pools": self._pools,
            "series": tuple(self._series), "complete": False, "normal_capacity_accepted": False,
            "scope": "per_forward_known_storage_maxima_not_complete_worker_peak_or_bound",
            "retention": "scalar_step_peaks_and_one_live_storage_witness_per_pool_rank"}


def dense_decoder_mlp_forward_trace(
    model: ModelConfig, parallelism: ParallelConfig, *, tokens: int,
) -> ForwardTrace:
    """Dense CUDA eager SwiGLU MLP peak including retained caller tensors.

    vLLM Qwen3 imports Qwen2MLP. Qwen2Model.forward holds its incoming
    hidden_states across DecoderLayer.forward; the layer holds the MLP input
    and residual. Qwen2MLP.forward retains gate_up until return, replaces x
    after activation, then allocates down_proj output before replacing x.
    CUDA SiluAndMul.forward_cuda allocates one output; its views do not copy.
    Thus the down-projection return boundary retains four hidden tensors and
    gate/up + activation (three local intermediate widths). LlamaMLP instead
    overwrites x after activation, releasing gate/up before down_proj; its
    activation return boundary and down return are checked separately.
    Layers execute serially and reuse
    activation storage; number of layers must not multiply the live peak.

    This is the MLP caller tensor peak, not a claim of complete worker peak:
    attention, sampler, compiler lifetime changes, library workspace and
    persistent/driver/allocator state require their own source programs.
    No observation, measured reserve or error-selected coefficient is read.
    """
    if not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("activation projection requires ModelConfig and ParallelConfig")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("activation token capacity must be a positive integer")
    if (model.model_type not in ("qwen3", "llama") or model.compute_dtype not in ("bf16", "fp16")
            or model.weight_dtype != model.compute_dtype or model.num_hidden_layers < 2):
        raise NotImplementedError("dense activation source requires an unquantized multi-layer Qwen3/Llama")
    if (not parallelism.is_rank_local or parallelism.pipeline_parallel_size != 1
            or parallelism.enable_expert_parallel or parallelism.tensor_parallel_size != 1):
        raise NotImplementedError("initial dense activation source requires TP1/PP1/EP-off")
    trace = ForwardTrace()
    h, i = model.hidden_size, model.intermediate_size
    dtype = model.compute_dtype

    def linear(name, x, n, k):
        return trace.call(OperatorNode(name, OperatorType.LINEAR, "default",
            {"b": 1, "m": tokens, "n": n, "k": k}, dtype=dtype,
            variant="gemm", rank=0),
            (x,), shape=(tokens, n), dtype=dtype)

    def activation(x):
        return trace.call(OperatorNode("mlp.activation", OperatorType.ACTIVATION,
            "default", {"elements": tokens * i, "tok": tokens, "intermediate": i},
            dtype=dtype, variant="silu", rank=0), (x,), shape=(tokens, i), dtype=dtype)

    def mlp(x):
        if model.model_type == "qwen3":
            gate_up = linear("mlp.gate_up", x, 2 * i, h)
            x = activation(gate_up)
        else:
            x = linear("mlp.gate_up", x, 2 * i, h)
            x = activation(x)
        x = linear("mlp.down_output", x, h, i)
        return x

    def layer():
        # Attention is outside this component. These are its distinct source
        # caller tensors, retained by the layer/model frames across MLP calls.
        caller_hidden = trace.tensor("model.caller_hidden", (tokens, h), dtype)
        residual = trace.tensor("layer.residual", (tokens, h), dtype)
        mlp_input = trace.tensor("layer.mlp_input", (tokens, h), dtype)
        return mlp(mlp_input)

    output = layer()
    # No graph record retains output (or any other symbolic tensor). Frame
    # return automatically records its free, just like all intermediate locals.
    return trace


def dense_decoder_mlp_activation_peak(
    model: ModelConfig, parallelism: ParallelConfig, *, tokens: int,
) -> dict[str, object]:
    """Evaluate the automatically traced source MLP's unique live storage."""
    trace = dense_decoder_mlp_forward_trace(model, parallelism, tokens=tokens)
    peak, live_ids = peak_live_activation_bytes(trace.allocations, trace.event_order)
    return {"peak_bytes": peak, "peak_live_allocation_ids": live_ids,
        "source_program": "cuda_eager_dense_swiglu_caller_lifetimes",
        "lifetime_derivation": "symbolic_forward_cpython_references",
        "graph_node_ids": trace.graph.topological_order(),
        "graph_edge_count": len(trace.graph.edges),
        "scope": "MLP caller tensor peak; not complete worker activation or normal memory capacity",
        "uncovered": ("attention", "sampler", "library_workspace", "compiler_lifetimes", "runtime_persistent_state")}


def symbolic_model_activation_peak(model: ModelConfig, parallelism: ParallelConfig, *, tokens: int):
    """Use the same complete symbolic model graph for its caller-storage peak.

    The dense program's storage is shape-dependent; IDs are explicit synthetic
    metadata, not model-generated tokens. This runs the ordinary greedy model
    call, not the worker's separate random-sampler warmup/profile program.
    """
    from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import trace_qwen3_forward
    if not isinstance(parallelism, ParallelConfig) or (not parallelism.is_rank_local
            or parallelism.tensor_parallel_size != 1 or parallelism.pipeline_parallel_size != 1
            or parallelism.enable_expert_parallel):
        raise NotImplementedError("initial symbolic activation source requires TP1/PP1/EP-off")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("symbolic activation profile needs a positive token capacity")
    step = ScheduleStep("activation-profile", "main", (ScheduledRequest("profile", "prefill", tokens, 0),))
    trace = trace_qwen3_forward(model, step, input_ids=(0,) * tokens,
        positions=tuple(range(tokens)), slot_mapping=tuple(range(tokens)),
        cache_capacity_tokens=tokens, source_profile="cuda_eager_inplace")
    peak, live = peak_live_activation_bytes(trace.activation_allocations, trace.event_order)
    return {"peak_bytes": peak, "peak_live_allocation_ids": live,
        "source_program": "symbolic_complete_dense_greedy_forward",
        "lifetime_derivation": "symbolic_forward_cpython_references",
        "graph_nodes": len(trace.graph.nodes),
        "scope": "complete ordinary greedy caller-storage program; not whole startup worker profile",
        "uncovered": ("startup_random_sampler_profile", "library_workspace", "compiler_lifetimes", "runtime_persistent_state"),
        "complete_worker_memory_accepted": False}


def _startup_storage_record(trace):
    """One rank, one source scope; no model-specific peak formula."""
    activations = trace.activation_allocations
    peak, live = peak_live_activation_bytes(activations, trace.event_order)
    activation_ids = {a.allocation_id for a in activations}
    parameters = trace.parameter_allocation_ids
    persistent = tuple(a for a in trace.allocations if a.allocation_id not in activation_ids and a.allocation_id not in parameters)
    measurements = source_profile_storage_headroom(trace,
        start_event=trace.checkpoints["worker.profile.begin"], end_event=trace.checkpoints["worker.profile.end"])
    return {"peak_bytes": peak, "peak_live_allocation_ids": live,
        "peak_live_allocations": tuple({"allocation_id": a.allocation_id, "bytes": a.size_bytes}
            for a in activations if a.allocation_id in live),
        "allocation_count": len(trace.allocations),
        "source_workspace_capacity_bytes": trace.workspace_capacity_bytes,
        "persistent_source_objects": tuple({"allocation_id": a.allocation_id, "bytes": a.size_bytes}
            for a in persistent),
        "profile_storage_measurements": measurements}


def _startup_rank_record(trace, peers):
    """Sweep one untouched TP lifetime sequence per parameter set and scope."""
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _rank_activation_table

    table = _rank_activation_table(trace)
    if table is None or table.bound:
        return _startup_storage_record(trace)
    # The rank projection retains all original allocations and the complete
    # event order. Parameter ports and measurement boundaries are public
    # inputs, so check them independently even on an unobserved rank.
    parameters = trace.parameter_allocation_ids
    checkpoints = trace.checkpoints
    begin, end = checkpoints["worker.profile.begin"], checkpoints["worker.profile.end"]
    if (type(begin) is not str or type(end) is not str or begin not in table.order or end not in table.order
            or any(type(name) is not str or name not in table.templates for name in parameters)
            or _rank_activation_table(trace) is not table or table.bound):
        return _startup_storage_record(trace)
    inputs = table.inputs
    key = (id(inputs), table.order.index(begin), table.order.index(end),
           frozenset(table.templates[name].allocation_id for name in parameters))
    if key not in peers:
        record = _startup_storage_record(trace)
        peers[key] = inputs, table.templates, record
        return record
    _, originals, record = peers[key]

    def local(name):
        return table.names[originals[name].allocation_id]

    def objects(rows):
        return tuple({"allocation_id": local(row["allocation_id"]), "bytes": row["bytes"]} for row in rows)

    measurements = record["profile_storage_measurements"].copy()
    for field in ("peak_live_allocation_ids", "before_profile_allocation_ids", "after_profile_allocation_ids",
                  "nonretained_peak_live_allocation_ids"):
        measurements[field] = tuple(map(local, measurements[field]))
    return {**record, "peak_live_allocation_ids": tuple(map(local, record["peak_live_allocation_ids"])),
        "peak_live_allocations": objects(record["peak_live_allocations"]),
        "source_workspace_capacity_bytes": trace.workspace_capacity_bytes,
        "persistent_source_objects": objects(record["persistent_source_objects"]),
        "profile_storage_measurements": measurements}


def symbolic_startup_storage_report(source, *, source_profile):
    """Use the same source storage sweep for single-rank or TP startup graphs.

    Report each physical rank separately. Top-level storage fields witness
    the rank with the largest represented activation peak, never a sum of
    independent rank maxima or an implied complete-worker capacity budget.
    """
    if isinstance(source, ForwardTrace):
        traces = (source,)
    elif isinstance(source, (ForwardCollectiveGroup, ForwardPipelineGroup)):
        traces = source.traces
    else:
        raise TypeError("startup storage requires the actual virtual source trace")
    if not isinstance(source_profile, str) or not source_profile:
        raise ValueError("startup storage requires its explicit source profile")
    peers = {}
    records = {str(trace.rank): _startup_rank_record(trace, peers) for trace in traces}
    witness = max(records, key=lambda rank: records[rank]["peak_bytes"])
    return {**records[witness], "ranks": records, "peak_activation_rank": int(witness),
        "source_program": source_profile, "graph_nodes": len(source.graph.nodes),
        "lifetime_derivation": "symbolic_forward_cpython_references",
        "execution": "pure_python_tensor_metadata_only",
        "scope": "conditional eager startup caller-storage program; not complete worker headroom or normal capacity",
        "uncovered": ("library_workspace", "compiler_lifetimes", "runtime_persistent_state", "allocator_reservation"),
        "graph_has_complete_timing_contract": False, "actual_provider_bound": False,
        "complete_worker_memory_accepted": False}


def compiled_forward_storage(program, pool, runtime, *, tokens, max_requests, max_model_len, hardware,
                             prefill_lengths, context_lengths=None, step_inputs=None,
                             persistent_pipeline_receive=True, exclude_transient=None, fa3_mla_pages=False,
                             v41_prompt_starts=None, v41_decode_start=None):
    """Sweep the deployed eager source at the per-queue scheduling limits.

    These are profile rows, never requests issued to the Scheduler. Each DP
    queue supplies the caller's declared batch geometry. Expert replicas and
    pipeline stages receive their rows from the same compiled placement as a
    real step. The bound is conditional on this routing and source path.
    Check executed peaks again.
    """
    from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import source_devices, source_placement_scope, storage_profile_scope

    cfg = pool.parallel_plan.config
    if exclude_transient is not None and not callable(exclude_transient):
        raise TypeError("source storage exclusion requires an allocation predicate")
    if step_inputs is not None and not callable(step_inputs):
        raise TypeError("source storage step inputs require a callable provider")
    if type(persistent_pipeline_receive) is not bool:
        raise TypeError("source storage pipeline receive policy must be boolean")
    if (not isinstance(prefill_lengths, tuple) or not prefill_lengths
            or len(prefill_lengths) > max_requests
            or any(type(length) is not int or not 0 < length <= max_model_len for length in prefill_lengths)
            or sum(prefill_lengths) > tokens):
        raise ValueError("source storage prefill geometry exceeds its Scheduler limits")
    slots = len(prefill_lengths)
    if context_lengths is None:
        context_lengths = (0,) * slots
    elif (not isinstance(context_lengths, tuple) or len(context_lengths) != slots
            or any(type(k) is not int or not 0 <= k <= max_model_len - q
                   for k, q in zip(context_lengths, prefill_lengths, strict=True))):
        raise ValueError("source storage context geometry exceeds its Scheduler limits")
    storage, arenas, peak_sources = {}, {}, {}
    context_vector_peaks = {}
    batch = tuple(ScheduledRequest(str(dp * slots + i), "prefill", n, 0,
                  computed_tokens=context_lengths[i], data_parallel_rank=dp)
                  for dp in range(cfg.data_parallel_size) for i, n in enumerate(prefill_lengths))
    if type(fa3_mla_pages) is not bool:
        raise TypeError("FA3 MLA profile page selection must be boolean")
    if fa3_mla_pages:
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _FA3_MLA_DECODE_THRESHOLD

        if (runtime.symbolic_forward_source != "vllm_0_30_k2_6_int4_sync_explicit_allreduce"
                or not has_fa3_mla_model_source(hardware[pool.hardware_id], runtime.model_execution_version)
                or cfg.data_parallel_size != 1 or cfg.context_parallel_size != 1
                or cfg.decode_context_parallel_size != 1 or not all(context_lengths)
                or max(prefill_lengths) > _FA3_MLA_DECODE_THRESHOLD):
            raise ValueError("FA3 MLA startup requires short queries with history on a native CP1 caller")
        # Respect an explicit HBM tier. Before capacity is bound, use the
        # vLLM 0.30 CUDA CacheConfig default from derive_source_pool_policy.
        # These disjoint profile pages (zero is null) select the paged caller.
        # Its KV backing is persistent and outside this activation sweep.
        if pool.kv_cache is None:
            page = 16
        else:
            page, = (tier.block_size_tokens for tier in pool.kv_cache.tiers if tier.name.lower() == "hbm")
        sizes = tuple(-(-(q + k) // page) for q, k in zip(prefill_lengths, context_lengths, strict=True))
        count = 1 + sum(sizes)
        rows, start = [], 1
        for row, size in zip(batch, sizes, strict=True):
            rows.append(replace(row, kv_block_ids=(tuple(range(start, start + size)),),
                kv_block_size_tokens=page, kv_block_count=count))
            start += size
        batch = tuple(rows)
    if v41_prompt_starts is None:
        if v41_decode_start is not None:
            raise ValueError("V4.1 mixed profiling requires declared prompt slices")
    else:
        if any(context_lengths) or fa3_mla_pages:
            raise ValueError("V4.1 prompt slices must be the only source of profile history")
        prompts = runtime.v4_source_prompt_lengths_by_request
        histories = runtime.v41_token_ids_by_request
        if (program.model.v41_semantics is None or cfg.data_parallel_size != 1
                or histories is None or prompts is None or len(v41_prompt_starts) != slots):
            raise ValueError("V4.1 continuation profiling requires one queue with declared prompts and token IDs")
        batch = tuple(ScheduledRequest(key, "prefill", n, 0, computed_tokens=start)
                      for (key, start), n in zip(v41_prompt_starts, prefill_lengths, strict=True))
        prompt_ids = {}
        if v41_decode_start is not None:
            key, start = v41_decode_start
            # The final output never enters another forward. Require the
            # declared token being read and a subsequent output for this row.
            if (slots >= max_requests or sum(prefill_lengths) >= tokens
                    or key not in prompts or key not in histories or type(start) is not int
                    or not prompts[key] <= start < min(max_model_len, len(histories[key])) - 1):
                raise ValueError("V4.1 mixed profile exceeds the declared decode history or scheduler limits")
            prompt_ids[key] = histories[key][:start + 1]
        for request in batch:
            key = request.request_id
            end = request.computed_tokens + request.scheduled_tokens
            if (key in prompt_ids or key not in prompts or key not in histories
                    or end > min(max_model_len, prompts[key], len(histories[key]))):
                raise ValueError("V4.1 continuation profile exceeds the declared prompt history")
            prompt_ids[key] = histories[key][:end]
        if v41_decode_start is not None:
            key, start = v41_decode_start
            batch = (ScheduledRequest(key, "decode", 0, 1, computed_tokens=start), *batch)
    idle_profile = None

    def observe(source, graph):
        nonlocal idle_profile
        if cfg.enable_expert_parallel:
            # A trace with a different expert partition can have valid
            # lifetimes but cannot price this deployment. Use the same
            # physical shard and fan-in checks as ordinary lowering.
            from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.lower_operator_graph import _validate_ep_fused_moe_graph
            _validate_ep_fused_moe_graph(graph, program.deployment)
        # Use the same lifetime projection and aliases as the real step.
        report = symbolic_forward_storage_report(source, graph, source_profile=runtime.symbolic_forward_source)
        traces = (source,) if isinstance(source, ForwardTrace) else source.traces
        for trace in traces:
            if trace.rank in frame or trace.rank not in program.pools[pool.name].ranks:
                raise ValueError(f"{pool.name}: duplicate or foreign profile rank {trace.rank}")
            row = report["ranks"][str(trace.rank)]
            peak = row["known_activation_peak_bytes"]
            has_history = any(context_lengths) and program.model.attention_layout != "dsv4_sparse_mla"
            if exclude_transient is not None:
                allocations = tuple(allocation for allocation in trace.activation_allocations
                                    if not exclude_transient(allocation.allocation_id))
                peak, live = peak_live_activation_bytes(allocations, trace.event_order)
                if has_history:
                    # Removing a PP workspace can move the caller peak.
                    live_ids = set(live)
                    context_vector_peaks[trace.rank] = 2 * sum(a.size_bytes for a in allocations
                        if a.allocation_id.endswith(":cu_key") and a.allocation_id in live_ids)
            elif has_history:
                # The causal suffix aliases its two length arrays. Each
                # noncausal chunk owns a distinct pair of equal extent.
                context_vector_peaks[trace.rank] = 2 * sum(item["size_bytes"]
                    for item in row["peak_live_storage"] if item["allocation_id"].endswith(":cu_key"))
            # ForwardWorkspace arenas are transient trace tensors. Their
            # growth and overlapping views are already in the live sweep.
            layout = program.pools[pool.name].ranks[trace.rank]
            retained = 0
            if layout.coordinates.pipeline and persistent_pipeline_receive:
                # GPUModelRunner allocates these two persistent receive
                # buffers at max_num_tokens. GQA exposes only active views.
                names = {trace.qualify("worker.intermediate:" + role) for role in ("hidden_states", "residual")}
                backing = {a.allocation_id: a.size_bytes for a in trace.allocations if a.allocation_id in names}
                size = tokens * program.model.hidden_size * program.model.dtype_bytes
                if backing.keys() != names or any(n > size for n in backing.values()):
                    raise ValueError(f"{pool.name} rank {trace.rank}: missing or oversized PP receive storage")
                retained = len(backing) * size
            frame[trace.rank] = retained, peak, row["source_workspace_capacity_bytes"]
        # Only the exact source can establish that a DP permutation leaves
        # lifetimes unchanged. User providers may depend on the physical rank.
        if (idle == 0 and step_inputs is None and exclude_transient is None and not _BYPASS_REUSE.get()
                and "_idle_storage_permutation" in vars(source)):
            idle_profile = source._idle_storage_permutation, frame

    def bind_profile(step, idle):
        if idle_profile is not None:
            permutation, first_idle = idle_profile
            with source_placement_scope(program, program.bind_logical(step)):
                ranks = permutation(step, idle)
            if set(ranks.values()) != set(pool.ranks):
                raise ValueError(f"{pool.name}: incomplete idle storage permutation")
            frame.update((rank, first_idle[peer]) for rank, peer in ranks.items())
            return
        inputs = dict(embedding_token_ids=(0,) * step.token_count)
        if step_inputs is not None:
            extra = step_inputs(step, batch, idle)
            if not isinstance(extra, Mapping):
                raise TypeError("source storage step input provider must return a mapping")
            inputs.update(extra)
        if runtime.symbolic_forward_source == "vllm_0_30_k2_6_int4_sync_explicit_allreduce":
            # Profile IDs are independent of any real request prompt map.
            inputs.update(symbolic_source_prompt_lengths_by_request=None,
                symbolic_source_prompt_lengths=tuple(r.computed_tokens + r.scheduled_tokens for r in step.requests))
        elif program.model.attention_layout == "dsa_mla":
            inputs.update(symbolic_source_prompt_lengths_by_request=None,
                symbolic_source_prompt_lengths=tuple(r.scheduled_tokens for r in step.requests),
                symbolic_workspace_initial_capacity_bytes=(0,) * len(pool.ranks))
        elif program.model.attention_layout == "dsv4_sparse_mla":
            # Ordinary cold rows have synthetic IDs. A continuation uses only
            # declared history, including the lookback preceding each slice.
            inputs.update(v4_source_prompt_lengths_by_request=None, v4_initial_cache_capacity_tokens=None,
                          v41_token_ids_by_request=None)
            if v41_prompt_starts is not None:
                inputs.update(v41_token_ids_by_request=prompt_ids,
                    embedding_token_ids=tuple(token for r in step.requests
                        for token in prompt_ids[r.request_id][r.computed_tokens:]))
            elif any(context_lengths) and program.model.v41_semantics is not None:
                lengths = tuple(r.computed_tokens + r.scheduled_tokens for r in step.requests)
                inputs.update(v4_source_prompt_lengths=lengths, v41_token_ids_by_request={
                    r.request_id: (0,) * n for r, n in zip(step.requests, lengths, strict=True)})
        receipts = []
        program.source.bind_step(step, runtime_inputs=replace(runtime, **inputs).source,
            devices=source_devices(hardware), kv_cache_events=(), source_program_cache=None,
            hbm_kv_slots=None, trace_observer=lambda source, graph: receipts.append((source, graph)))
        receipt, = receipts
        observe(*receipt)

    def record_peak(step):
        if set(frame) != set(pool.ranks):
            raise ValueError(f"{pool.name}: source storage does not cover the deployed physical ranks")
        for rank, (retained, peak, workspace) in frame.items():
            if rank in storage and retained != storage[rank][0]:
                raise ValueError(f"{pool.name} rank {rank}: inconsistent worker receive capacity")
            if rank not in storage or peak > storage[rank][1]:
                storage[rank] = retained, peak
                arenas[rank] = dict(workspace)
                peak_sources[rank] = step.step_id

    # A shared dispatch still runs an idle worker's no-metadata backbone.
    # Its workspace can exceed a full prefill. Sweep each owner in that
    # state while every other queue supplies its real per-queue limit.
    # Independent backbones emit no rows at all for an idle DP queue.
    # V4.1 rejects idle/dummy forwards at execution. Its supported
    # domain contains only steps with an active batch on every replica.
    replicas = cfg.data_parallel_size
    profile_idle = replicas > 1 and not cfg.independent_expert_axis and program.model.v41_semantics is None
    idle_queues = tuple(range(replicas)) if profile_idle else ()
    for idle in (None, *idle_queues):
        frame = {}
        step = ScheduleStep("capacity" if idle is None else f"capacity-idle-{idle}", pool.name,
            tuple(request for request in batch if request.data_parallel_rank != idle))
        with storage_profile_scope(step):
            bind_profile(step, idle)
        record_peak(step)
    profile = dict(physical_ranks=pool.ranks, prefill_lengths_per_replica=prefill_lengths,
        data_parallel_size=replicas, idle_queues_profiled=idle_queues,
        peak_profile_by_rank=tuple(peak_sources[r] for r in pool.ranks),
        workspace_capacity_by_rank=tuple(arenas[r] for r in pool.ranks),
        workspace_charge="transient allocation lifetimes included in the source peak",
        excluded_transient_allocations=(None if exclude_transient is None else exclude_transient.__name__))
    if any(context_lengths):
        profile["context_lengths_per_replica"] = context_lengths
    if fa3_mla_pages:
        profile["fa3_mla_profile_page_tokens"] = page
    if context_vector_peaks:
        profile["fa3_context_length_peak_bytes_by_rank"] = tuple(context_vector_peaks[r] for r in pool.ranks)
    if v41_decode_start is not None:
        profile["decode_computed_tokens"] = v41_decode_start[1]
    return tuple(storage[r] for r in pool.ranks), profile, (
        "other_worker_buffers", "startup_sampler", "routing_variation", "library_workspace",
        "compiler_lifetimes", "runtime_persistent_state", "allocator_reservation")


def symbolic_startup_activation_peak(model: ModelConfig, parallelism: ParallelConfig, *,
                                     tokens: int, max_requests: int, source_profile: str, num_compute_units=None,
                                     collective_configs=(), model_execution_version="vllm_0_30_0",
                                     source_lifetime_policy=None, source_compilation_options=None):
    """Trace the startup model/sampler scopes together, not a sum of peaks.

    The Qwen3/Llama source modules share the worker/sampler lifecycle sweep.
    No startup observation is an input. The explicit conditional CUDA source
    profile must be chosen from execution facts rather than numerical error.
    Unknown workspace and runtime state remain uncovered, never assumed zero.
    """
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import trace_qwen3_startup_profile, ascend018_segment_source_scope
    if not isinstance(model, ModelConfig):
        raise TypeError("symbolic startup activation requires ModelConfig")
    if (not isinstance(parallelism, ParallelConfig) or not parallelism.is_rank_local
            or parallelism.pipeline_parallel_size != 1
            or parallelism.enable_expert_parallel):
        raise NotImplementedError("symbolic dense startup source requires ordinary TP, PP1 EP-off")
    trace = trace_qwen3_startup_profile(model, tokens=tokens, max_requests=max_requests,
        source_profile=source_profile, num_compute_units=num_compute_units,
        tensor_parallel_size=parallelism.tensor_parallel_size, collective_configs=collective_configs,
        model_execution_version=model_execution_version, record_model_scope=source_lifetime_policy is not None)
    report = symbolic_startup_storage_report(trace, source_profile=source_profile)
    if source_lifetime_policy is None:
        if source_compilation_options is not None:
            raise ValueError("compilation options require an explicit source lifetime policy")
    else:
        scope = ascend018_segment_source_scope(trace, model=model, source_profile=source_profile,
            model_execution_version=model_execution_version, tensor_parallel_size=parallelism.tensor_parallel_size,
            source_lifetime_policy=source_lifetime_policy, source_compilation_options=source_compilation_options)
        record = segment_reference_storage_report(trace, **scope)
        report = {**report, **record, "ranks": {str(trace.rank): record},
            "lifetime_derivation": source_lifetime_policy,
            "scope": "explicit source segment-reference storage policy; incomplete worker/runtime ledger"}
    return {**report, "num_compute_units": num_compute_units, "model_execution_version": model_execution_version,
        "tensor_parallel_size": parallelism.tensor_parallel_size,
        "uncovered": report["uncovered"] + (() if parallelism.tensor_parallel_size == 1 else ("collective_workspace",)),
        "collective_storage_source": None if parallelism.tensor_parallel_size == 1 else
            "ordinary CUDA fresh-output collectives; selected provider and collective scratch unbound"}


def symbolic_v4_startup_activation_peak(model: ModelConfig, parallelism: ParallelConfig, *, hardware,
        pool_name: str, tokens: int, max_requests: int, source_max_model_len: int, source_profile: str,
        source_use_deep_gemm: bool, workspace_initial_capacity_bytes: tuple[int, ...], indexer_max_logits_mb: int,
        expert_routing):
    """One production source program shared by reports and capacity projection.

    The normalized deployment describes synchronous collective output
    storage only; it supplies no library workspace or actual provider claim.
    Dynamic routing, workspace history and source limits stay explicit.
    """
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import CollectiveConfig, DeploymentConfig, WorkerPoolConfig
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import build_deployment_plan
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import trace_deepseek_v4_startup_profile
    if (not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig)
            or not isinstance(hardware, HWSpec)):
        raise TypeError("V4 startup storage requires normalized model, parallelism and hardware")
    collectives = tuple(CollectiveConfig(operation, "ring", "nvlink", "ring", "declared-source-fabric", "communication_roofline")
        for operation in ("all_reduce", "all_gather"))
    deployment = build_deployment_plan(DeploymentConfig("colocated", (WorkerPoolConfig(pool_name, "colocated",
        hardware.hardware_id, parallelism, collectives=collectives),)), num_layers=model.num_hidden_layers)
    source = trace_deepseek_v4_startup_profile(model, deployment.worker_pools[pool_name], hardware, expert_routing,
        tokens=tokens, max_requests=max_requests, source_max_model_len=source_max_model_len,
        source_use_deep_gemm=source_use_deep_gemm, workspace_initial_capacity_bytes=workspace_initial_capacity_bytes,
        indexer_max_logits_mb=indexer_max_logits_mb, source_profile=source_profile)
    prediction = symbolic_startup_storage_report(source, source_profile=source_profile)
    prediction["source_inputs"] = {"tensor_parallel_size": parallelism.tensor_parallel_size,
        "max_model_len": source_max_model_len, "use_deep_gemm": source_use_deep_gemm,
        "workspace_initial_capacity_bytes": workspace_initial_capacity_bytes, "indexer_max_logits_mb": indexer_max_logits_mb,
        "expert_routing": {"source_kind": expert_routing.source_kind, "source_id": expert_routing.source_id,
            "root_seed": expert_routing.root_seed}}
    return prediction


def glm_replay_worker_storage(model, *, max_model_len, max_batched_tokens, max_requests, indexer_max_logits_mb):
    """Known eager worker buffers and a simultaneous indexer allocation.

    Every stage begins with a full indexer. Its no-metadata branch executes
    before the first routed expert, independent of expert ownership. This is
    a lower bound for explicit replay, never a complete startup projection.
    """
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import ForwardWorkspace
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_glm_mtp import _reserve_glm_no_metadata_indexer
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_sampling import VLLM030WorkerStorage

    trace = ForwardTrace(rank=0, namespace="glm-indexer")
    worker = VLLM030WorkerStorage(trace, tokens=max_batched_tokens, max_requests=max_requests,
        inputs_embeds_size=model.hidden_size, dtype=model.compute_dtype)
    workspace = ForwardWorkspace(trace, "worker.workspace", alignment_bytes=256, initial_capacity_bytes=0, locked=False)
    trace.checkpoint("worker.profile.begin")
    _reserve_glm_no_metadata_indexer(trace, model, "indexer", workspace, max_model_len, indexer_max_logits_mb)
    trace.checkpoint("worker.profile.end")
    record = _startup_storage_record(trace)
    held = sum(item["bytes"] for item in record["persistent_source_objects"])
    return held, record["peak_bytes"]


def glm_startup_placement(model, parallelism, hardware, pool_name, pipeline_layer_partition, sharding):
    """Use the same rank-local layout for both constructor probe sizes."""
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import DeploymentConfig
    from astermind.engine.compute.uni3sim.src.serving.deployment.resources import build_worker_pool
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import build_deployment_plan
    worker = build_worker_pool(pool_name, "colocated", hardware.hardware_id, parallelism,
        model=model, backend="communication_roofline", pipeline_layer_partition=pipeline_layer_partition,
        sharding=sharding)
    deployment = build_deployment_plan(DeploymentConfig("colocated", (worker,)),
        num_layers=model.num_hidden_layers, num_experts=model.num_experts).source
    pool = deployment.worker_pools[pool_name]
    if not sharding and not (parallelism.independent_expert_axis and parallelism.enable_expert_parallel):
        return pool, None
    from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.operator_program import compile_operator_program
    return pool, compile_operator_program(model, deployment)


def symbolic_glm_startup_activation_peak(model: ModelConfig, parallelism: ParallelConfig, *, hardware,
        pool_name: str, tokens: int, max_requests: int, source_max_model_len: int,
        source_profile: str, workspace_initial_capacity_bytes: tuple[int, ...], indexer_max_logits_mb: int,
        expert_routing, include_mtp: bool, num_speculative_tokens: int, pipeline_layer_partition=None,
        placement=None, decoders=None):
    """Trace constructor-sized GLM target/drafter/sampler scopes together.

    This closes the source startup program, not a full runtime memory ledger.
    Dynamic routed storage remains conditional on the explicitly supplied
    routing input; the maximum token/request constructor is not a proof of
    maximum workspace across every possible routing or compiler/provider.
    """
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import source_placement_scope
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_glm_mtp import trace_glm_startup_profile
    if (not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig)
            or not isinstance(hardware, HWSpec)):
        raise TypeError("GLM startup requires normalized model, parallelism and hardware")
    pool, compiled = placement if placement is not None else glm_startup_placement(
        model, parallelism, hardware, pool_name, pipeline_layer_partition, ())
    if (pool.name != pool_name or pool.hardware_id != hardware.hardware_id or pool.parallel_plan.config != parallelism
            or compiled is not None and (compiled.model is not model or compiled.pools[pool_name].pool is not pool)):
        raise ValueError("startup placement does not match its model and physical pool")
    with source_placement_scope(compiled, decoders=decoders, model=model):
        source = trace_glm_startup_profile(model, pool, expert_routing, tokens=tokens,
            max_requests=max_requests, source_max_model_len=source_max_model_len,
            workspace_initial_capacity_bytes=workspace_initial_capacity_bytes, indexer_max_logits_mb=indexer_max_logits_mb,
            source_profile=source_profile, include_mtp=include_mtp, num_speculative_tokens=num_speculative_tokens)
    program = "vllm_0_30_glm_no_metadata_target_" + (
        f"mtp{num_speculative_tokens}_" if include_mtp else "") + "pytorch_sort_fp32_noise"
    prediction = symbolic_startup_storage_report(source, source_profile=program)
    prediction["source_inputs"] = {"tensor_parallel_size": parallelism.tensor_parallel_size,
        "expert_parallel_size": parallelism.expert_parallel_size,
        "pipeline_parallel_size": parallelism.pipeline_parallel_size,
        "pipeline_layer_partition": pipeline_layer_partition,
        "data_parallel_size": parallelism.data_parallel_size,
        **({"context_parallel_size": parallelism.context_parallel_size} if parallelism.context_parallel_size > 1 else {}),
        "sequence_parallel_size": parallelism.sequence_parallel_size,
        "max_batched_tokens": tokens, "max_requests": max_requests, "max_model_len": source_max_model_len,
        "include_mtp": include_mtp, "num_speculative_tokens": num_speculative_tokens,
        "workspace_initial_capacity_bytes": workspace_initial_capacity_bytes, "indexer_max_logits_mb": indexer_max_logits_mb,
        "linear_source_profile": source_profile,
        "expert_routing": {"source_kind": expert_routing.source_kind, "source_id": expert_routing.source_id,
            "root_seed": expert_routing.root_seed}}
    prediction["uncovered"] += ("routing_conditioned_not_all_routing_maximum", "sparse_index_group_metadata_state",
        "complete_speculative_worker_state", "collective_workspace")
    return prediction
