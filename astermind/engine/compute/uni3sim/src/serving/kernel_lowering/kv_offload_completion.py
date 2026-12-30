"""Join one KV transfer intent to its canonical predicted timeline interval."""

from dataclasses import dataclass
import math
from operator import attrgetter, is_, itemgetter
from typing import Mapping

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelCost
from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_events import KVCacheAction, KVCacheEvent
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_tier_manager import (
    KVCachePhysicalTransferCompletion,
    KVCacheTransferCompletion,
)
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_trace import normalize_transfer_bandwidth_segments
from astermind.engine.compute.uni3sim.src.serving.workload.step_operator_graph import StepOperatorGraph, OperatorType

from .execution_timeline import ExecutionTimeline, _DeviceIntervals, call_reserved_resource_ids
from .physical_kernel_plan import PhysicalKernelPlan


def build_kv_cache_transfer_completion(
    event: KVCacheEvent,
    workload: StepOperatorGraph,
    plan: PhysicalKernelPlan,
    predictions: Mapping[str, KernelCost],
    timeline: ExecutionTimeline,
    *,
    expected_pool_name: str,
    expected_ranks: tuple[int, ...],
) -> KVCacheTransferCompletion:
    """Preserve the single-intent boundary using a fresh step-local index."""
    return build_kv_cache_transfer_completions(
        (event,), workload, plan, predictions, timeline,
        expected_pool_name=expected_pool_name, expected_ranks=expected_ranks)[0]


@dataclass(frozen=True)
class _KVCompletionIndex:
    calls_by_id: Mapping
    intervals_by_id: Mapping
    nodes_by_event: Mapping
    predecessors_by_node: Mapping
    successors_by_node: Mapping
    transfer_only: bool
    # For unexpanded device bookings, intervals_by_id holds slot offsets.
    device: _DeviceIntervals | None


def _full_completion_indexes(plan, predictions, timeline):
    calls = plan.calls
    calls_by_id = {call.call_id: call for call in calls}
    if len(calls_by_id) != len(calls):
        raise ValueError("KV transfer workload node must match one call and one interval")
    prediction_ids = predictions.keys() if type(predictions) is dict else set(predictions)
    if prediction_ids != calls_by_id.keys():
        raise ValueError("KV transfer completion predictions must cover the plan exactly")
    # Reading an external mapping may have published timeline.intervals.
    pending = timeline._device_intervals if type(timeline) is ExecutionTimeline and not _BYPASS_REUSE.get() else None
    if pending is None:
        intervals = tuple(timeline.intervals)
        intervals_by_id = {interval.call_id: interval for interval in intervals}
        interval_ids, count = intervals_by_id.keys(), len(intervals)
    else:
        intervals_by_id = None
        interval_ids, count = set(map(itemgetter(0), pending.counts)), len(pending.counts)
    if len(interval_ids) != count or interval_ids != calls_by_id.keys():
        raise ValueError("KV transfer completion timeline must cover the plan exactly")
    return calls_by_id, intervals_by_id, pending


def _issued_completion_order(plan, predictions, pending):
    # The prediction dictionary is public. Even an unchanged length cannot
    # prove coverage after replacing a key. Check each current ID before
    # reading the workload and keep both immutable orders for the lookup.
    if type(predictions) is not dict:
        return None
    names = pending.issued_order(plan)
    if names is None or len(names) != len(predictions) or not all(map(is_, names, predictions)):
        return None
    ordered = plan._topological_calls
    if len(ordered) != len(names) or not all(map(is_, names, map(attrgetter("call_id"), ordered))):
        return None
    return names, ordered


def _prepare_completion_index(workload, plan, predictions, timeline):
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import ForwardKVCacheGroup

    # Hold the same snapshot through the lookup. Another reader can publish
    # timeline.intervals and release the timeline's reference at any point.
    pending = (timeline._device_intervals if type(predictions) is dict and type(timeline) is ExecutionTimeline
               and not _BYPASS_REUSE.get() else None)
    issued = (_issued_completion_order(plan, predictions, pending)
              if pending is not None and pending.counts is timeline.call_occurrence_counts else None)
    if issued is None:
        calls_by_id, intervals_by_id, pending = _full_completion_indexes(plan, predictions, timeline)
    boundary = ForwardKVCacheGroup.completion_boundary(workload)
    if boundary is None:
        nodes, edges = workload.nodes, workload.edges
        nodes_by_id = {node.node_id: node for node in nodes} if edges else None
    else:
        # append_sinks proved these are the only links to the transfers.
        # Resolve the actual model predecessors without expanding the DAG.
        nodes, edges, nodes_by_id = boundary
    nodes_by_event = {}
    predecessors = {}
    for node in nodes:
        if node.kind is not OperatorType.KV_OFFLOAD:
            continue
        ready_event = node.attributes["ready_event"]
        if ready_event not in nodes_by_event:
            nodes_by_event[ready_event] = []
        nodes_by_event[ready_event].append(node)
        predecessors[node.node_id] = [] if edges else ()
    device = None
    if pending is not None:
        # Coverage above includes every model call. Only transfer nodes
        # consume intervals here. Prove the suffix by its current names.
        size = len(predecessors)
        if 0 < size < len(pending.counts) and {name for name, _ in pending.counts[-size:]} == predecessors.keys():
            if issued is not None:
                names, ordered = issued
                calls_by_id = dict(zip(names[-size:], ordered[-size:], strict=True))
                if type(pending.times) is tuple and type(pending.segments) is dict:
                    # Look up the current slot by name. The graph groups
                    # pages by rank, while submission follows the DAG.
                    device = pending
                    intervals_by_id = dict(zip(calls_by_id, range(len(names) - size, len(names)), strict=True))
            if device is None:
                intervals = pending.suffix(size)
        else:
            intervals = timeline.intervals
            if issued is not None:
                calls_by_id = dict(zip(*issued, strict=True))
        if device is None:
            intervals_by_id = {interval.call_id: interval for interval in intervals}
    if not edges:
        # Independent transfers have no incoming or outgoing edges.
        successors = predecessors
    elif boundary is not None:
        # All links in this sealed suffix point from the model to a sink.
        # Resolve each current source once, retaining edge order and multiplicity.
        successors = dict.fromkeys(predecessors, ())
        producers = {}
        for edge in edges:
            if edge.source not in producers:
                producers[edge.source] = nodes_by_id[edge.source]
            predecessors[edge.destination].append(producers[edge.source])
    else:
        successors = {name: [] for name in predecessors}
        for edge in edges:
            if edge.destination in predecessors:
                predecessors[edge.destination].append(nodes_by_id[edge.source])
            if edge.source in successors:
                successors[edge.source].append(nodes_by_id[edge.destination])
    return _KVCompletionIndex(calls_by_id, intervals_by_id, nodes_by_event,
        predecessors, successors, len(predecessors) == workload.node_count, device)


def build_kv_cache_transfer_completions(
    events: tuple[KVCacheEvent, ...],
    workload: StepOperatorGraph,
    plan: PhysicalKernelPlan,
    predictions: Mapping[str, KernelCost],
    timeline: ExecutionTimeline,
    *,
    expected_pool_name: str,
    expected_ranks: tuple[int, ...],
    native_strides: Mapping[int, int] | None = None,
) -> tuple[KVCacheTransferCompletion, ...]:
    """Validate shared step metadata once, preserving every intent's checks.

    This index lives only for this call, never across steps or mutable plans.
    Empty steps preserve the caller's previous no-completion-work behavior.
    """
    if not isinstance(events, (tuple, list)):
        raise TypeError("KV transfer completion intents must be a tuple or list")
    if not events:
        return ()
    for event in events:
        if not isinstance(event, KVCacheEvent):
            raise TypeError("KV transfer completion requires a KVCacheEvent")
        if event.action not in (KVCacheAction.LOAD, KVCacheAction.EVICT,
                                KVCacheAction.STORE):
            raise ValueError("KV transfer completion requires load, evict or store intent")
    if len({event.ready_event for event in events}) != len(events):
        raise ValueError("KV transfer completion requires unique ready events")
    if not isinstance(workload, StepOperatorGraph):
        raise TypeError("KV transfer completion requires a StepOperatorGraph")
    if not isinstance(plan, PhysicalKernelPlan):
        raise TypeError("KV transfer completion requires a PhysicalKernelPlan")
    if not isinstance(predictions, Mapping):
        raise TypeError("KV transfer completion predictions must be a mapping")
    if not isinstance(timeline, ExecutionTimeline):
        raise TypeError("KV transfer completion requires an ExecutionTimeline")
    if not isinstance(expected_pool_name, str) or not expected_pool_name:
        raise ValueError(
            "KV transfer completion expected_pool_name must be non-empty")
    if not isinstance(expected_ranks, (list, tuple)):
        raise TypeError(
            "KV transfer completion expected_ranks must be a list or tuple")
    expected_ranks = tuple(expected_ranks)
    if (not expected_ranks
            or any(
                isinstance(rank, bool) or not isinstance(rank, int)
                or rank < 0
                for rank in expected_ranks)):
        raise ValueError(
            "KV transfer completion expected_ranks must be non-negative "
            "integers")
    if (expected_ranks != tuple(sorted(expected_ranks))
            or len(expected_ranks) != len(set(expected_ranks))):
        raise ValueError(
            "KV transfer completion expected_ranks must be unique and "
            "ascending")
    if native_strides is not None and (set(native_strides) != set(expected_ranks)
            or any(type(width) is not int or width <= 0 for width in native_strides.values())):
        raise ValueError("KV completion requires the native stride of each owner rank")
    index = _prepare_completion_index(workload, plan, predictions, timeline)
    return tuple(_build_indexed_completion(event, index, predictions, timeline,
        expected_pool_name, expected_ranks, native_strides) for event in events)


def _has_compute_predecessor(predecessors, pool_name, rank):
    for parent in predecessors:
        if parent.kind is OperatorType.KV_OFFLOAD or parent.pool_name != pool_name:
            continue
        if parent.rank == rank:
            return True
        if parent.kind is OperatorType.COLLECTIVE and rank in parent.attributes["participants"]:
            return True
    return False


def _build_indexed_completion(event, index, predictions, timeline,
                              expected_pool_name, expected_ranks, native_strides):
    if event.ready_event not in index.nodes_by_event:
        raise ValueError("KV transfer intent must match exactly one workload node per expected rank")
    nodes = index.nodes_by_event[event.ready_event]
    if len(nodes) != len(expected_ranks):
        raise ValueError(
            "KV transfer intent must match exactly one workload node per "
            "expected rank")
    # The graph normally emits transfers in rank order. Check that order
    # against this event's owners before allocating a sorted copy.
    ordered = same_pool = True
    for position, node in enumerate(nodes):
        if node.rank is None:
            raise ValueError(
                "KV transfer workload nodes require explicit physical ranks")
        if node.rank != expected_ranks[position]:
            ordered = False
        if node.pool_name != expected_pool_name:
            same_pool = False
    if not ordered:
        nodes = sorted(nodes, key=lambda item: item.rank)
        ordered = tuple(node.rank for node in nodes) == expected_ranks
    if not ordered or not same_pool:
        raise ValueError(
            "KV transfer workload pool/ranks disagree with its owner")
    for node in nodes:
        predecessors = index.predecessors_by_node[node.node_id]
        successors = index.successors_by_node[node.node_id]
        if event.action is KVCacheAction.LOAD:
            if index.transfer_only or "async_receiver" in node.attributes:
                if (predecessors or successors
                        or "async_receiver" in node.attributes and node.attributes["async_receiver"] is not True
                        or event.hbm_physical_page_ids is None and event.source_request_id is None):
                    raise ValueError("asynchronous loads require independent DMA and a known receiver")
            elif predecessors or not any(
                    successor.kind is not OperatorType.KV_OFFLOAD
                    and successor.pool_name == expected_pool_name
                    and successor.rank == node.rank
                    for successor in successors):
                raise ValueError(
                    "KV load workload must be the dependency predecessor of "
                    "compute on every owner rank")
        elif event.action in (KVCacheAction.EVICT, KVCacheAction.STORE):
            independent = event.action is KVCacheAction.STORE and index.transfer_only and not predecessors
            if successors or (not independent and not _has_compute_predecessor(
                    predecessors, expected_pool_name, node.rank)):
                raise ValueError(
                    "KV evict workload must be the dependency successor of "
                    "compute on every owner rank")
        else:
            raise RuntimeError(
                f"unknown KV transfer action: {event.action.value!r}")

    direction = event.action.value
    expected_physical_direction = "evict" if event.action is KVCacheAction.STORE else direction
    physical_completions = []
    calls, intervals = index.calls_by_id, index.intervals_by_id
    if native_strides is not None:
        if event.group_index is None:
            units = event.token_end - event.token_start
        else:
            if not event.hbm_physical_page_ids:
                raise ValueError("mixed KV completion requires physical page identities")
            units = len(event.hbm_physical_page_ids)
    for node in nodes:
        if node.node_id not in calls or node.node_id not in intervals:
            raise ValueError("KV transfer workload node must match one call and one interval")
        call = calls[node.node_id]
        if index.device is not None:
            device = index.device
            pos = intervals[node.node_id]
            pool, rank, resource, reserved = device.ports[pos]
            start, end = device.times[2 * pos], device.times[2 * pos + 1]
            spans = device.segments[pos] if pos in device.segments else ()
        else:
            interval = intervals[node.node_id]
            pool, rank, resource = interval.pool_name, interval.rank, interval.resource
            start, end = interval.start_time_s, interval.end_time_s
            spans, reserved = interval.bandwidth_segments, interval.reserved_resource_ids
        prediction = predictions[call.call_id]
        if call.kernel_spec.kind is not KernelType.KV_OFFLOAD:
            raise ValueError("KV transfer call must use KernelType.KV_OFFLOAD")
        physical = call.kernel_spec.transfer
        if physical is None:
            raise ValueError("KV transfer call lacks PhysicalTransferConfig")
        worker_bytes = event.bytes if native_strides is None else native_strides[node.rank] * units
        attrs = node.attributes
        if (attrs["request_id"] != event.request_id
                or attrs["token_start"] != event.token_start
                or attrs["token_end"] != event.token_end
                or attrs["bytes"] != worker_bytes
                or attrs["direction"] != direction
                or attrs["source_tier"] != event.source_tier
                or attrs["destination_tier"] != event.destination_tier
                or attrs["tier"] != event.tier):
            raise ValueError(
                "KV transfer workload provenance disagrees with its intent")
        if event.source_request_id is None:
            if "source_request_id" in attrs:
                raise ValueError("request-private KV transfer has a shared source")
        elif ("source_request_id" not in attrs or attrs["source_request_id"] != event.source_request_id):
            raise ValueError("shared KV transfer source identity disagrees")
        if (call.call_id != node.node_id
                or call.source_node_ids != (node.node_id,)
                or call.pool_name != expected_pool_name
                or call.rank != node.rank
                or pool != expected_pool_name
                or rank != node.rank):
            raise ValueError(
                "KV transfer node/call/interval ownership disagrees")
        if (physical.bytes != worker_bytes
                or physical.direction != expected_physical_direction
                or physical.tier != event.tier
                or physical.link != attrs["link"]
                or call.resource != physical.link
                or resource != physical.link):
            raise ValueError(
                "KV transfer physical provenance disagrees with its intent")
        duration_s = end - start
        # Scheduling forms absolute start/end timestamps, then subtracts
        # origin to expose relative intervals. Their difference can lose
        # precision at a large calendar time. Bound those floating-point
        # operations in ULPs; canonical predictions and timestamps stay intact.
        start_time_s = timeline.origin_time_s + start
        end_time_s = timeline.origin_time_s + end
        clock_roundoff_s = sum(map(math.ulp, (
            start_time_s, end_time_s, start, end, duration_s)))
        tolerance = max(1e-15, clock_roundoff_s)
        if physical.io_resources:
            # The prediction is the isolated service time. Contention can
            # stretch it or suspend progress between constant-rate segments.
            segments = normalize_transfer_bandwidth_segments(spans, start, end, worker_bytes)
            services = prediction.t_per_resource
            valid = (segments and reserved == call_reserved_resource_ids(call)
                and set(services) == {"io_stream", *dict(physical.io_resources)}
                and math.isclose(max(services.values()), prediction.t_total_s, rel_tol=1e-12)
                and all((b - a) + tolerance >= (count / worker_bytes) * prediction.t_total_s * (1 - 1e-12)
                        for a, b, count in segments))
        else:
            valid = not spans and math.isclose(
                duration_s, prediction.t_total_s, rel_tol=1e-12, abs_tol=tolerance)
        if not valid or duration_s <= 0 or prediction.t_total_s <= clock_roundoff_s:
            raise ValueError(
                "KV transfer interval disagrees with its canonical prediction: "
                f"origin_s={timeline.origin_time_s!r}, "
                f"start_s={start!r}, end_s={end!r}, "
                f"duration_s={duration_s!r}, canonical_s={prediction.t_total_s!r}, "
                f"clock_roundoff_s={clock_roundoff_s!r}")
        physical_completions.append(KVCachePhysicalTransferCompletion(
            node.node_id, call.call_id, call.pool_name, call.rank,
            physical.bytes, physical.link, start_time_s, end_time_s))
    return KVCacheTransferCompletion(
        ready_event=event.ready_event,
        action=event.action,
        bytes=event.bytes,
        source_tier=event.source_tier,
        destination_tier=event.destination_tier,
        link=physical_completions[0].link,
        physical_transfers=tuple(physical_completions),
    )
