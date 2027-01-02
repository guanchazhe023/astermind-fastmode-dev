"""Resource-constrained critical-path schedule for a PhysicalKernelPlan."""

from bisect import bisect_left, bisect_right
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from heapq import heappop, heappush
import hashlib
from itertools import accumulate, compress, repeat
import math
from multiprocessing.util import ForkAwareThreadLock, register_after_fork
import re
from numbers import Real
from operator import attrgetter, is_, itemgetter
import struct
import threading
from types import MappingProxyType
from typing import Mapping, NamedTuple, Tuple

from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE, check_serving_options, timeline_decision
from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelCost, KernelSpec, PhysicalTransferConfig
from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import (
    BILATERAL_BANDWIDTH_ROLES, NODE_BANDWIDTH_ROLES,
)

from .physical_kernel_plan import (
    KernelBlockRepeat, KernelCall, PhysicalKernelPlan, _bound_kernel_spec_projection, is_host_engram_gather,
)
from astermind.engine.compute.uni3sim.src.serving.host_timing import (
    HostLaunchProfile,
    HostRuntimePrepareProfile,
    RuntimePrepareEvent,
    RuntimeGraphSegmentDescriptor,
)
from astermind.engine.compute.uni3sim.src.serving.workload.step_operator_graph import StepOperatorGraph, OperatorType


_BANDWIDTH_SERVICE_ROLES = frozenset((*BILATERAL_BANDWIDTH_ROLES, *NODE_BANDWIDTH_ROLES, "io_stream"))


@dataclass(frozen=True)
class ExecutionInterval:
    call_id: str
    pool_name: str
    rank: int
    resource: str
    start_time_s: float
    end_time_s: float
    reserved_resource_ids: Tuple[str, ...] = ()
    # Relative times and analytical payload bytes in each constant-rate span.
    # Empty retains the legacy fixed-duration/non-bandwidth contract.
    bandwidth_segments: Tuple[Tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "reserved_resource_ids", self._resources(self.reserved_resource_ids))

    @staticmethod
    def _resources(values):
        if not isinstance(values, (list, tuple)):
            raise TypeError(
                "execution interval reserved resources must be a list or tuple")
        resources = tuple(values)
        if (not resources
                or any(not isinstance(resource_id, str) or not resource_id
                       for resource_id in resources)):
            raise ValueError(
                "execution interval requires non-empty reserved resource IDs")
        if len(resources) != len(set(resources)):
            raise ValueError(
                "execution interval reserved resource IDs must be unique")
        return resources


@dataclass(frozen=True)
class HostExecutionInterval:
    """One predicted Host event on a concrete worker lane."""

    event_id: str
    event_kind: str
    pool_name: str
    rank: int
    call_id: str
    call_occurrence_index: int
    covered_call_occurrences: Tuple[Tuple[str, int], ...]
    device_predecessor_occurrences: Tuple[Tuple[str, int], ...]
    host_predecessor_event_id: str | None
    runtime_graph_mode: str
    graph_segment_id: str | None
    start_time_s: float
    end_time_s: float
    exposed_time_s: float
    overlapped_time_s: float
    mechanism: str | None = None
    event_count: int = 1

    def __post_init__(self) -> None:
        if self.event_kind not in (
                "eager_submit", "graph_replay", "runtime_prepare"):
            raise ValueError(f"unknown Host event kind: {self.event_kind!r}")
        for name in ("event_id", "pool_name", "call_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Host event {name} must be non-empty")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 0:
            raise ValueError("Host event rank must be a non-negative integer")
        if (isinstance(self.call_occurrence_index, bool)
                or not isinstance(self.call_occurrence_index, int)
                or self.call_occurrence_index < -1):
            raise ValueError(
                "Host event call occurrence index must be an integer >= -1")
        covered = tuple(
            tuple(occurrence) for occurrence in self.covered_call_occurrences)
        if not covered:
            raise ValueError("Host event must cover at least one call occurrence")
        for call_id, occurrence_index in covered:
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("Host event covered call ID must be non-empty")
            if (isinstance(occurrence_index, bool)
                    or not isinstance(occurrence_index, int)
                    or occurrence_index < -1):
                raise ValueError("Host event covered occurrence index must be >= -1")
        if len(covered) != len(set(covered)):
            raise ValueError("Host event covered occurrences must be unique")
        if (self.call_id, self.call_occurrence_index) not in covered:
            raise ValueError("Host event trigger call must be covered")
        if self.event_kind in ("eager_submit", "runtime_prepare") and covered != ((
                self.call_id, self.call_occurrence_index),):
            raise ValueError(
                "single-call Host event must cover exactly its trigger call")
        object.__setattr__(self, "covered_call_occurrences", covered)
        predecessors = tuple(
            tuple(predecessor)
            for predecessor in self.device_predecessor_occurrences
        )
        for predecessor in predecessors:
            if len(predecessor) != 2:
                raise ValueError(
                    "Host event Device predecessor must be a call/index pair")
            call_id, occurrence_index = predecessor
            if not isinstance(call_id, str) or not call_id:
                raise ValueError(
                    "Host event Device predecessor call ID must be non-empty")
            if (isinstance(occurrence_index, bool)
                    or not isinstance(occurrence_index, int)
                    or occurrence_index < -1):
                raise ValueError(
                    "Host event Device predecessor index must be >= -1")
        if len(predecessors) != len(set(predecessors)):
            raise ValueError("Host event Device predecessors must be unique")
        object.__setattr__(
            self, "device_predecessor_occurrences", predecessors)
        if (self.host_predecessor_event_id is not None
                and (not isinstance(self.host_predecessor_event_id, str)
                     or not self.host_predecessor_event_id)):
            raise ValueError(
                "Host predecessor event ID must be non-empty or null")
        if self.runtime_graph_mode not in ("NONE", "FULL", "PIECEWISE"):
            raise ValueError("Host event runtime Graph mode is invalid")
        if (self.event_kind == "eager_submit"
                and self.runtime_graph_mode == "FULL"):
            raise ValueError(
                "eager Host event is invalid in FULL runtime Graph mode")
        if (self.event_kind == "graph_replay"
                and self.runtime_graph_mode == "NONE"):
            raise ValueError(
                "Graph replay Host event requires a Graph runtime mode")
        if self.event_kind == "runtime_prepare":
            if not isinstance(self.mechanism, str) or not self.mechanism:
                raise ValueError(
                    "runtime prepare Host event requires a mechanism")
        elif self.mechanism is not None:
            raise ValueError(
                "only runtime prepare Host events may carry a mechanism")
        if (isinstance(self.event_count, bool)
                or not isinstance(self.event_count, int)
                or self.event_count < 1):
            raise ValueError("Host event count must be positive")
        if self.event_kind != "runtime_prepare" and self.event_count != 1:
            raise ValueError(
                "only runtime prepare Host events may have multiplicity")
        if (self.event_kind != "graph_replay") != (
                self.graph_segment_id is None):
            raise ValueError("Host event Graph segment identity is inconsistent")
        if (self.graph_segment_id is not None
                and (not isinstance(self.graph_segment_id, str)
                     or not self.graph_segment_id)):
            raise ValueError("Host event Graph segment ID must be non-empty or null")
        for name in (
                "start_time_s", "end_time_s", "exposed_time_s",
                "overlapped_time_s"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"Host event {name} must be finite and non-negative")
        if self.end_time_s < self.start_time_s:
            raise ValueError("Host event ends before it starts")
        if not math.isclose(
                self.exposed_time_s + self.overlapped_time_s,
                self.end_time_s - self.start_time_s,
                rel_tol=1e-12,
                abs_tol=1e-15):
            raise ValueError("Host event exposed/overlapped split does not conserve time")


def _interval_fields(pool, rank, resource, ids):
    return {"call_id": None, "pool_name": pool, "rank": rank, "resource": resource,
            "reserved_resource_ids": ids, "bandwidth_segments": ()}


class _DeviceClocks(NamedTuple):
    """This execution's absolute timestamps before subtracting the origin."""

    starts: tuple[float, ...]
    ends: tuple[float, ...]
    origin: float


class _DeviceIntervals(NamedTuple):
    """All actual endpoints, indexed by immutable resource and current name."""

    counts: tuple
    ports: tuple
    # The native loop returns interleaved relative endpoints.
    times: tuple[float, ...] | _DeviceClocks
    # Only streaming submissions have progress beyond the two endpoints.
    segments: dict | None = None

    def issued_order(self, plan):
        """Match this interval order to the plan's complete, unique call IDs."""
        if type(plan) is not PhysicalKernelPlan or type(self.counts) is not tuple:
            return None
        names = plan._issued_call_ids(plan._topological_calls)
        if (names is not None and len(names) == len(self.counts) == len(plan.calls)
                and all(map(is_, map(type, self.counts), repeat(tuple)))
                and all(map(is_, names, map(itemgetter(0), self.counts)))):
            return names
        return None

    def prefix_end(self, size):
        """The same maximum for absolute clocks and relative native pairs."""
        times = self.times
        if type(times) is _DeviceClocks:
            # Only built-in float clocks permit moving the common origin
            # outside max. Preserve the original numeric protocol otherwise.
            if (len(times.ends) == len(self.counts) and type(times.origin) is float
                    and all(map(is_, map(type, times.ends), repeat(float)))):
                return max(times.ends[:size]) - times.origin
        elif type(times) is tuple and len(times) == 2 * len(self.counts):
            return max(times[1:2 * size:2])
        return None

    def end_offsets(self):
        times = self.times
        if type(times) is _DeviceClocks:
            _, ends, origin = times
            return (end - origin for end in ends)
        return times[1::2]

    def at(self, index):
        row = _interval_fields(*self.ports[index])
        if index < 0:
            index += len(self.counts)
        row["call_id"] = self.counts[index][0]
        times = self.times
        if type(times) is _DeviceClocks:
            row["start_time_s"] = times.starts[index] - times.origin
            row["end_time_s"] = times.ends[index] - times.origin
        else:
            row["start_time_s"] = times[2 * index]
            row["end_time_s"] = times[2 * index + 1]
        if self.segments and index in self.segments:
            row["bandwidth_segments"] = self.segments[index]
        interval = object.__new__(ExecutionInterval)
        object.__setattr__(interval, "__dict__", row)
        return interval

    def suffix(self, size):
        """Read the actual final occurrences without constructing their producers."""
        start = len(self.counts) - size
        if self.segments or type(self.times) is _DeviceClocks:
            return tuple(self.at(i) for i in range(start, len(self.counts)))
        return _DeviceIntervals(self.counts[start:], self.ports[start:], self.times[2 * start:]).expand()

    def expand(self):
        from .timeline_native import interval_helper
        native = interval_helper()
        if native is None or type(self.times) is _DeviceClocks:
            # A serialized timeline can be read without an installed helper.
            return tuple(map(self.at, range(len(self.counts))))
        # A fresh scratch dictionary belongs only to this expansion.
        result = native.bind(_interval_fields(*self.ports[0]), self.ports, self.counts,
                             self.times, object.__new__, ExecutionInterval)
        if self.segments:
            for index, spans in self.segments.items():
                object.__setattr__(result[index], "bandwidth_segments", spans)
        return result


_INTERVAL_PUBLICATION = ForkAwareThreadLock()


@dataclass(frozen=True)
class ExecutionTimeline:
    intervals: Tuple[ExecutionInterval, ...]
    duration_s: float
    block_repeats: Tuple["ExecutionBlockRepeat", ...] = ()
    pool_activity: Tuple["ExecutionActivity", ...] = ()
    reserved_resource_activity: Tuple["ExecutionActivity", ...] = ()
    call_occurrence_counts: Tuple[Tuple[str, int], ...] = ()
    critical_path_contributions: Tuple[Tuple[str, float], ...] = ()
    critical_call_count: int = 0
    critical_path_unique: bool = True
    predicted_device_time_s: float = 0.0
    launch_cpu_time_s: float = 0.0
    launch_critical_path_s: float = 0.0
    host_device_overlap_s: float = 0.0
    eager_dispatch_count: int = 0
    graph_replay_count: int = 0
    launch_kinds: Tuple[str, ...] = ()
    host_intervals: Tuple[HostExecutionInterval, ...] = ()
    runtime_graph_mode: str | None = None
    # Elapsed until the worker has submitted all Host calls, including
    # source-declared pre-replay Device synchronization when present.
    worker_host_wall_s: float = 0.0
    # Intervals are relative to this absolute resource-calendar origin.
    # Preserve it so consumers can bound timestamp subtraction roundoff.
    origin_time_s: float = field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        if (isinstance(self.origin_time_s, bool)
                or not isinstance(self.origin_time_s, Real)
                or not math.isfinite(self.origin_time_s)
                or self.origin_time_s < 0):
            raise ValueError("execution timeline origin must be finite and non-negative")
        if type(self.intervals) is _DeviceIntervals:
            object.__setattr__(self, "_device_intervals", self.intervals)
            object.__delattr__(self, "intervals")

    _device_intervals = None

    def __getattr__(self, name):
        if name == "intervals":
            pending = self._device_intervals
            if pending is None:
                # A concurrent reader may have published it after our miss.
                if "intervals" in vars(self):
                    return vars(self)["intervals"]
            else:
                intervals = pending.expand()
                with _INTERVAL_PUBLICATION:
                    if self._device_intervals is pending:
                        object.__setattr__(self, "intervals", intervals)
                        object.__delattr__(self, "_device_intervals")
                    return vars(self)["intervals"]
        raise AttributeError(name)

    def _interval_at(self, index):
        pending = self._device_intervals
        return pending.at(index) if pending is not None else self.intervals[index]

    def _host_dma_reservations(self, positions):
        """Read names and resource tuples at the proven host DMA positions."""
        pending = self._device_intervals
        if pending is not None:
            for i in positions:
                yield pending.counts[i][0], pending.ports[i][3]
        else:
            for i in positions:
                interval = self._interval_at(i)
                if interval.resource in ("pcie", "nvlink_c2c"):
                    yield interval.call_id, interval.reserved_resource_ids

    @property
    def host_exposed_critical_path_s(self) -> float:
        """Net step extension caused by Host dispatch on the critical path."""

        return max(
            0.0,
            self.launch_critical_path_s - self.host_device_overlap_s,
        )


@dataclass(frozen=True)
class ExecutionBlockRepeat:
    block_id: str
    repeat_count: int
    first_iteration_start_time_s: float
    last_iteration_end_time_s: float
    call_intervals: Tuple[
        Tuple[str, Tuple[Tuple[float, float], ...]], ...
    ] = ()
    call_interval_sha256: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id:
            raise ValueError("execution block repeat ID must be non-empty")
        if (isinstance(self.repeat_count, bool)
                or not isinstance(self.repeat_count, int)
                or self.repeat_count < 2):
            raise ValueError(
                "execution block repeat count must be an integer >= 2")
        for name, value in (
                ("first iteration start", self.first_iteration_start_time_s),
                ("last iteration end", self.last_iteration_end_time_s)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(
                    f"execution block {name} must be finite and non-negative")
        if self.last_iteration_end_time_s < self.first_iteration_start_time_s:
            raise ValueError(
                "execution block repeat cannot end before it starts")
        if not isinstance(self.call_intervals, (list, tuple)):
            raise TypeError(
                "execution block repeat call intervals must be a sequence")
        normalized_call_intervals = []
        call_ids = []
        for call_id, raw_intervals in self.call_intervals:
            if not isinstance(call_id, str) or not call_id:
                raise ValueError(
                    "execution block repeat call ID must be non-empty")
            if not isinstance(raw_intervals, (list, tuple)):
                raise TypeError(
                    "execution block repeat intervals must be a sequence")
            call_intervals = tuple(tuple(interval) for interval in raw_intervals)
            if len(call_intervals) != self.repeat_count:
                raise ValueError(
                    "execution block repeat call interval count disagrees "
                    "with repeat count")
            for start_time_s, end_time_s in call_intervals:
                if (isinstance(start_time_s, bool)
                        or not isinstance(start_time_s, Real)
                        or not math.isfinite(start_time_s)
                        or start_time_s < 0
                        or isinstance(end_time_s, bool)
                        or not isinstance(end_time_s, Real)
                        or not math.isfinite(end_time_s)
                        or end_time_s < start_time_s):
                    raise ValueError(
                        "execution block repeat call intervals must be "
                        "finite, non-negative, and ordered")
            call_ids.append(call_id)
            normalized_call_intervals.append((call_id, call_intervals))
        if len(call_ids) != len(set(call_ids)):
            raise ValueError(
                "execution block repeat call interval IDs must be unique")
        if not isinstance(self.call_interval_sha256, (list, tuple)):
            raise TypeError(
                "execution block repeat interval hashes must be a sequence")
        normalized_hashes = tuple(
            tuple(item) for item in self.call_interval_sha256)
        hash_call_ids = []
        for call_id, digest in normalized_hashes:
            if not isinstance(call_id, str) or not call_id:
                raise ValueError(
                    "execution block repeat hashed call ID must be non-empty")
            if (not isinstance(digest, str) or len(digest) != 64
                    or re.fullmatch("[0-9a-f]{64}", digest) is None):
                raise ValueError(
                    "execution block repeat interval digest must be SHA256")
            hash_call_ids.append(call_id)
        if len(hash_call_ids) != len(set(hash_call_ids)):
            raise ValueError(
                "execution block repeat hashed call IDs must be unique")
        if bool(call_ids) == bool(hash_call_ids):
            raise ValueError(
                "execution block repeat requires exactly one interval "
                "representation")
        object.__setattr__(
            self, "call_intervals", tuple(normalized_call_intervals))
        object.__setattr__(
            self, "call_interval_sha256", normalized_hashes)


@dataclass(frozen=True)
class ExecutionActivity:
    activity_id: str
    interval_count: int
    intervals: Tuple[Tuple[float, float], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.activity_id, str) or not self.activity_id:
            raise ValueError("execution activity ID must be non-empty")
        if (isinstance(self.interval_count, bool)
                or not isinstance(self.interval_count, int)
                or self.interval_count < 0):
            raise ValueError(
                "execution activity interval count must be non-negative")
        if not isinstance(self.intervals, (list, tuple)):
            raise TypeError("execution activity intervals must be a sequence")
        intervals = tuple(map(tuple, self.intervals))
        previous_end = None
        for interval in intervals:
            if len(interval) != 2:
                raise ValueError(
                    "execution activity interval requires start and end")
            start_time_s, end_time_s = interval
            if not (type(start_time_s) is float and type(end_time_s) is float
                    and 0.0 <= start_time_s <= end_time_s < math.inf):
                if not all(not isinstance(value, bool) and isinstance(value, Real)
                           and math.isfinite(value) and value >= 0 for value in interval):
                    raise ValueError(
                        "execution activity times must be finite and non-negative")
                if end_time_s < start_time_s:
                    raise ValueError(
                        "execution activity interval cannot end before it starts")
            if previous_end is not None and start_time_s < previous_end:
                raise ValueError(
                    "execution activity intervals must be sorted and disjoint")
            previous_end = end_time_s
        object.__setattr__(self, "intervals", intervals)


@dataclass(frozen=True)
class ResourceReservation:
    resource_id: str
    start_time_s: float
    end_time_s: float
    capacity_fraction: float = 1.0


class _ReservationLane:
    """Time-ordered intervals stored once per lane, with exact capacity."""

    __slots__ = ("starts", "ends", "fractions", "_max_ends", "has_empty_interval", "shared_ids")

    def __init__(self, shared_ids=()):
        self.starts = []
        self.ends = []
        self.fractions = []
        self._max_ends = None
        self.has_empty_interval = False
        self.shared_ids = shared_ids

    def separate(self, lanes):
        # The first owner keeps the original lists. The others get the
        # same bookings and rebuild their optional search index on demand.
        for name in self.shared_ids[1:]:
            lane = _ReservationLane()
            lane.starts = self.starts.copy()
            lane.ends = self.ends.copy()
            lane.fractions = self.fractions.copy()
            lane.has_empty_interval = self.has_empty_interval
            lanes[name] = lane
        self.shared_ids = ()

    def first_unfinished(self, now):
        # Starts are sorted, ends can nest. Only lanes queried for shared
        # capacity need an index of the largest end through each position.
        if _BYPASS_REUSE.get():
            return 0
        if self._max_ends is None:
            self._max_ends = list(accumulate(self.ends, max))
        return bisect_right(self._max_ends, now)

    def insert(self, start, end, fraction):
        if start == end:
            # A later booking may have the same start and a larger end.
            # Do not use grouped tail checks on a lane with such ties.
            self.has_empty_interval = True
        peaks = self._max_ends
        if not self.starts or self.starts[-1] < start:
            if peaks is not None:
                peaks.append(max(peaks[-1], end) if peaks else end)
            self.starts.append(start)
            self.ends.append(end)
            self.fractions.append(fraction)
        else:
            index = bisect_left(self.starts, start)
            if peaks is not None:
                peak = max(peaks[index - 1], end) if index else end
                peaks.insert(index, peak)
                for i in range(index + 1, len(peaks)):
                    if peaks[i] >= peak:
                        break
                    peaks[i] = peak
            self.starts.insert(index, start)
            self.ends.insert(index, end)
            self.fractions.insert(index, fraction)


def _bandwidth_full(used):
    # A reciprocal rate multiplied by its service can round just below
    # one. A span can be skipped exactly when the sweep gives it zero rate.
    return math.isclose(used, 1.0, rel_tol=1e-12)


def _extend_full_span(spans, resource, start, end):
    if resource in spans and spans[resource][1] == start:
        start = spans[resource][0]
    spans[resource] = start, end


class ExecutionResourceCalendar:
    """Reserve exclusive intervals or fractional streaming bandwidth services.

    Bandwidth calls consume residual capacity without changing prior bookings.
    This deterministic insertion-order policy is not a max-min fair network
    simulation. Every resource remains bounded by its own physical capacity.
    """

    def __init__(self) -> None:
        self._reservations_by_resource: dict[str, _ReservationLane] = {}
        self._fractional_resources: set[str] = set()
        self._exclusive_group = None
        self._saturated: dict[str, tuple[float, float]] = {}
        self._device_batch = None
        self._device_batch_ready: dict[tuple[str, int], float] = {}

    @contextmanager
    def ordered_device_batch(self, pool_name: str, ranks: tuple[int, ...]):
        """Bind queue order per worker, while different PP stages can overlap."""
        if self._device_batch is not None:
            raise RuntimeError("device batches must be submitted in order")
        if not pool_name or not ranks or len(set(ranks)) != len(ranks):
            raise ValueError("ordered device batch requires distinct pool ranks")
        completed = {}
        self._device_batch = (pool_name, frozenset(ranks), completed)
        try:
            yield
            self._device_batch_ready.update(completed)
        finally:
            self._device_batch = None

    @property
    def device_batch_ordered(self) -> bool:
        return self._device_batch is not None

    def _ordered_release(self, call, earliest_start_s):
        if self._device_batch is None:
            raise RuntimeError("ordered call requires an active device batch")
        pool_name, pool_ranks, completed = self._device_batch
        transfer = call.kernel_spec.transfer
        ranks = ((call.rank,) if transfer is None or not transfer.participants
                 else transfer.participants)
        if call.pool_name != pool_name or any(rank not in pool_ranks for rank in ranks):
            raise ValueError("ordered device call is outside its pipeline pool")
        workers = tuple((pool_name, rank) for rank in ranks)
        for worker in workers:
            if worker in self._device_batch_ready:
                earliest_start_s = max(earliest_start_s, self._device_batch_ready[worker])
        return workers, completed, earliest_start_s

    def reserve_ordered_device_call(self, call, resources, earliest_start_s, duration_s):
        workers, completed, earliest_start_s = self._ordered_release(call, earliest_start_s)
        if call.kernel_spec.transfer is None:
            start_s, end_s = earliest_start_s, earliest_start_s + duration_s
        else:
            start_s, end_s = self.reserve_many(resources, earliest_start_s, duration_s)
        for worker in workers:
            completed[worker] = max(completed[worker], end_s) if worker in completed else end_s
        return start_s, end_s

    @property
    def reservations(self) -> Tuple[ResourceReservation, ...]:
        # bisect_left puts equal starts in reverse insertion order. Undo
        # that tie order before the public stable sort on start/resource/end.
        records = (ResourceReservation(resource, start, end, fraction)
            for resource, lane in self._reservations_by_resource.items()
            for start, end, fraction in zip(reversed(lane.starts), reversed(lane.ends),
                                            reversed(lane.fractions), strict=True))
        return tuple(sorted(
            records,
            key=lambda reservation: (
                reservation.start_time_s,
                reservation.resource_id,
                reservation.end_time_s,
            ),
        ))

    def reserve(
        self,
        resource_id: str,
        earliest_start_time_s: float,
        duration_s: float,
    ) -> Tuple[float, float]:
        return self.reserve_many(
            (resource_id,), earliest_start_time_s, duration_s)

    def reserve_many(
        self,
        resource_ids: Tuple[str, ...],
        earliest_start_time_s: float,
        duration_s: float,
    ) -> Tuple[float, float]:
        # The last exact tuple of names can identify the same live lanes.
        # Their tails, the release time and the demand change on every call.
        group = self._exclusive_group
        if (group is not None and resource_ids is group[0] and not _BYPASS_REUSE.get()
                and type(earliest_start_time_s) is float and 0. <= earliest_start_time_s < math.inf
                and type(duration_s) is float and 0. < duration_s < math.inf):
            lanes = group[1]
            for lane in lanes:
                if lane.has_empty_interval or lane.ends[-1] > earliest_start_time_s:
                    break
            else:
                return self._append_exclusive(lanes, earliest_start_time_s, duration_s)

        if not isinstance(resource_ids, (list, tuple)):
            raise TypeError("resource calendar IDs must be a list or tuple")
        resources = tuple(resource_ids)
        if not resources:
            raise ValueError("resource calendar IDs must be non-empty strings")
        for resource_id in resources:
            if not isinstance(resource_id, str) or not resource_id:
                raise ValueError("resource calendar IDs must be non-empty strings")
        if len(resources) != len(set(resources)):
            raise ValueError("resource calendar IDs must be unique")
        for name, value in (
                ("earliest start", earliest_start_time_s),
                ("duration", duration_s)):
            if ((type(value) is not float and (isinstance(value, bool) or not isinstance(value, Real)))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(
                    f"resource calendar {name} must be finite and non-negative")
        start_time_s = float(earliest_start_time_s)
        duration_s = float(duration_s)

        # An exclusive lane's tail bounds all its reservations. Check the
        # entire group before appending any of them.
        if not _BYPASS_REUSE.get():
            # Endpoints first booked together can share one interval history
            # until a booking uses a different set or requires a gap search.
            if (len(resources) > 1 and type(resource_ids) is tuple and type(self) is ExecutionResourceCalendar
                    and all(type(name) is str for name in resources)):
                history = self._reservations_by_resource
                if resources[0] in history:
                    lane = history[resources[0]]
                elif all(name not in history for name in resources[1:]):
                    lane = _ReservationLane(resources)
                    for name in resources:
                        history[name] = lane
                else:
                    lane = None
                if (lane is not None and lane.shared_ids == resources
                        and (not lane.ends or lane.ends[-1] <= start_time_s)):
                    lanes = (lane,)
                    self._exclusive_group = (resources, lanes)
                    return self._append_exclusive(lanes, start_time_s, duration_s)
            lanes = []
            for resource_id in resources:
                if (resource_id not in self._reservations_by_resource
                        or resource_id in self._fractional_resources):
                    break
                lane = self._reservations_by_resource[resource_id]
                if lane.shared_ids or lane.ends[-1] > start_time_s:
                    break
                lanes.append(lane)
            else:
                if type(resource_ids) is tuple and all(type(name) is str for name in resources):
                    self._exclusive_group = (resources, lanes)
                return self._append_exclusive(lanes, start_time_s, duration_s)

        while True:
            next_start_time_s = start_time_s
            for resource_id in resources:
                available = self._first_available_start(resource_id, start_time_s, duration_s)
                if available > next_start_time_s:
                    next_start_time_s = available
            if next_start_time_s == start_time_s:
                break
            start_time_s = next_start_time_s

        end_time_s = start_time_s + duration_s
        for resource_id in resources:
            self._insert_reservation(resource_id, start_time_s, end_time_s, 1.0)
        return start_time_s, end_time_s

    @staticmethod
    def _append_exclusive(lanes, start, duration):
        end = start + duration
        for lane in lanes:
            lane.insert(start, end, 1.0)
        return start, end

    def _first_available_start(
        self,
        resource_id: str,
        start_time_s: float,
        duration_s: float,
    ) -> float:
        if resource_id not in self._reservations_by_resource:
            return start_time_s
        lane = self._reservations_by_resource[resource_id]
        if resource_id not in self._fractional_resources:
            if lane.ends[-1] <= start_time_s:
                return start_time_s
            index = bisect_left(lane.starts, start_time_s)
            if index and start_time_s < lane.ends[index - 1]:
                start_time_s = lane.ends[index - 1]
        else:
            index = lane.first_unfinished(start_time_s)
        # Fractional reservations can overlap and nest. An exclusive caller
        # needs a gap in their union, including earlier long-lived spans.
        for i in range(index, len(lane.starts)):
            if start_time_s + duration_s <= lane.starts[i]:
                break
            if start_time_s < lane.ends[i]:
                start_time_s = lane.ends[i]
        return start_time_s

    def _bandwidth_snapshot(self, resources, earliest_start_s):
        """Start the step's no-Host clock with the same external reservations."""
        snapshot = ExecutionResourceCalendar()
        for resource in resources:
            if resource not in self._reservations_by_resource:
                continue
            lane = self._reservations_by_resource[resource]
            for start, end, fraction in zip(lane.starts, lane.ends, lane.fractions, strict=True):
                if end > earliest_start_s:
                    snapshot._insert_reservation(resource, start, end, fraction)
                    snapshot._fractional_resources.add(resource)
        return snapshot

    def _reserve_free_bandwidth(self, services, now):
        """Book one current stream if no port changes during its service."""
        for resource, service in services.items():
            if (type(resource) is not str or not resource or type(service) is not float
                    or not 0.0 < service < math.inf):
                return None
            if resource in self._saturated:
                start, end = self._saturated[resource]
                if start <= now < end:
                    if type(end) is not float:
                        return None
                    now = end
        # The minimum reciprocal is the reciprocal of the largest demand.
        # Keep both divisions: adding service directly can round differently.
        rate = 1.0 / max(services.values())
        finish = now + 1.0 / rate
        if not now < finish < math.inf:
            return None
        lanes = self._reservations_by_resource
        for resource in services:
            if resource in lanes:
                lane = lanes[resource]
                i = lane.first_unfinished(now)
                if i < len(lane.starts) and lane.starts[i] < finish:
                    return None
        # All checks precede insertion. Other streams can still share the
        # residual capacity on every non-limiting port, including this gap.
        self._exclusive_group = None
        for resource, service in services.items():
            share = rate * service
            self._fractional_resources.add(resource)
            self._insert_reservation(resource, now, finish, share)
            if _bandwidth_full(share):
                _extend_full_span(self._saturated, resource, now, finish)
        return now, finish, ((now, finish, 1.0),)

    def reserve_bandwidth(
        self, service_seconds: Mapping[str, float], earliest_start_time_s: float,
    ) -> Tuple[float, float, Tuple[Tuple[float, float, float], ...]]:
        """Book one byte stream against normalized per-resource services.

        A service is bytes / capacity, in seconds at full capacity. Streaming
        stages overlap, so progress is limited by the minimum residual rate
        across endpoints and fabric, never by their summed service times.
        Committed bookings are immutable; later streams may use leftover
        bandwidth, wait, or change rate at an existing reservation boundary.
        """
        if (type(self) is ExecutionResourceCalendar and type(service_seconds) is dict and service_seconds
                and type(earliest_start_time_s) is float and 0.0 <= earliest_start_time_s < math.inf
                and not _BYPASS_REUSE.get()):
            booking = self._reserve_free_bandwidth(service_seconds, earliest_start_time_s)
            if booking is not None:
                return booking
        if (not isinstance(service_seconds, Mapping) or not service_seconds
                or any(type(key) is not str or not key for key in service_seconds)):
            raise ValueError("bandwidth services require non-empty resource IDs")
        if any(isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value <= 0 for value in service_seconds.values()):
            raise ValueError("bandwidth services must be finite positive seconds")
        if (isinstance(earliest_start_time_s, bool) or not isinstance(earliest_start_time_s, Real)
                or not math.isfinite(earliest_start_time_s) or earliest_start_time_s < 0):
            raise ValueError("bandwidth release must be finite and non-negative")
        remaining, now, first = 1.0, float(earliest_start_time_s), None
        pending, segments, saturated = [], [], {}
        # A single fully occupied stage prevents all progress. Only skip
        # contiguous spans proven full when their bookings were committed.
        if not _BYPASS_REUSE.get():
            for resource in service_seconds:
                if resource in self._saturated:
                    start, end = self._saturated[resource]
                    if start <= now < end:
                        now = end
        # Sweep each future change once. Re-scanning every booking at
        # every boundary is cubic in the number of simultaneous PD lanes.
        changes = []
        active = {key: {} for key in service_seconds}
        for resource in service_seconds:
            if resource not in self._reservations_by_resource:
                continue
            lane = self._reservations_by_resource[resource]
            for index in range(lane.first_unfinished(now), len(lane.starts)):
                start, end, fraction = lane.starts[index], lane.ends[index], lane.fractions[index]
                if end <= now or end <= start:
                    continue
                changes.append((start, resource, index, fraction))
                changes.append((end, resource, index, None))
        changes.sort(reverse=True)
        while remaining > 0:
            while changes and changes[-1][0] <= now:
                _, resource, index, fraction = changes.pop()
                if fraction is None:
                    del active[resource][index]
                else:
                    active[resource][index] = fraction
            next_boundary = changes[-1][0] if changes else math.inf
            residuals = {}
            for resource, occupied in active.items():
                used = math.fsum(occupied.values())
                full = _bandwidth_full(used)
                if used > 1 and not full:
                    raise RuntimeError("resource bookings exceed bandwidth capacity")
                residuals[resource] = 0.0 if full else max(0.0, 1.0 - used)
            progress_per_s = min(residuals[key] / service_seconds[key] for key in service_seconds)
            if progress_per_s == 0:
                if not math.isfinite(next_boundary):
                    raise RuntimeError("occupied bandwidth has no release boundary")
                # A stream can arrive before already booked transfers,
                # including in a snapshot without the original span index.
                # Remember only the lanes that actually had zero capacity.
                for resource, spare in residuals.items():
                    if spare == 0:
                        _extend_full_span(saturated, resource, now, next_boundary)
                now = next_boundary
                continue
            finish = now + remaining / progress_per_s
            end = min(finish, next_boundary)
            if end <= now:
                raise ArithmeticError("bandwidth interval is below clock resolution")
            if first is None:
                first = now
            fraction = remaining if finish <= next_boundary else (end - now) * progress_per_s
            segments.append((now, end, fraction))
            for resource, service in service_seconds.items():
                share = progress_per_s * service
                pending.append(ResourceReservation(resource, now, end, share))
                if _bandwidth_full(math.fsum((*active[resource].values(), share))) and math.isfinite(end):
                    _extend_full_span(saturated, resource, now, end)
            remaining = 0.0 if finish <= next_boundary else remaining - fraction
            now = end
        # Validation and planning precede mutation: malformed demands never
        # leave half a stream in the shared deployment calendar.
        # Overlapping fractional bookings invalidate the exclusive tail proof.
        self._exclusive_group = None
        for booking in pending:
            self._fractional_resources.add(booking.resource_id)
            self._insert_reservation(booking.resource_id, booking.start_time_s,
                                     booking.end_time_s, booking.capacity_fraction)
        for resource, (start, end) in saturated.items():
            _extend_full_span(self._saturated, resource, start, end)
        return first, now, tuple(segments)

    def _insert_reservation(self, resource_id, start, end, fraction):
        lanes = self._reservations_by_resource
        if resource_id not in lanes:
            lanes[resource_id] = _ReservationLane()
        elif lanes[resource_id].shared_ids:
            self._exclusive_group = None
            lanes[resource_id].separate(lanes)
        lanes[resource_id].insert(start, end, fraction)


def call_reserved_resource_ids(call) -> Tuple[str, ...]:
    """Return resource identities; bandwidth occupancy may be fractional."""

    transfer = call.kernel_spec.transfer
    if transfer is not None and transfer.io_resources:
        # The surrogate gives the per-stream protocol time. The remaining
        # ports may be shared by concurrent streams, including other pools.
        if transfer.collective_node_ids or transfer.scale_up is not None and transfer.operation != "send_recv":
            # Disjoint groups in one pool can use distinct ports concurrently.
            group = ",".join(map(str, transfer.participants))
            stream = f"collective:{transfer.resource_id}:ranks:{group}"
        elif transfer.operation == "send_recv":
            stream = f"network:{transfer.source_rank}:{transfer.destination_rank}"
        else:
            read = transfer.direction in ("load", "h2d", "host_to_device")
            stream = f"host:{call.rank}:" + ("h2d" if read else "d2h")
        return (f"io:stream:{stream}", *dict(transfer.io_resources))
    if (HWSpec.source_contract_supported("programmed_mxfp4_fp8_expert_service", call.kernel_spec.hardware_id)
            and call.kernel_spec.kind in (KernelType.GEMM, KernelType.VECTOR)):
        return (f"pool:{call.pool_name}:rank:{call.rank}:compute",
            f"pool:{call.pool_name}:rank:{call.rank}:hbm")
    if call.kernel_spec.kind is KernelType.MEMCPY and transfer.algorithm == "fpga_engram_hbm_read":
        return (f"pool:{call.pool_name}:rank:{call.rank}:hbm",)
    if call.kernel_spec.kind is KernelType.MEMCPY and transfer.algorithm == "fpga_staging":
        resources = (f"pool:{call.pool_name}:rank:{call.rank}:ddr",)
        if transfer.direction == "hbm_to_ddr":
            resources += (f"pool:{call.pool_name}:rank:{call.rank}:hbm",)
        return resources
    if (call.kernel_spec.kind is KernelType.COMMUNICATION
            and transfer is not None):
        if transfer.link in ("hsl", "hysw2"):
            from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import collective_endpoint_bytes
            return tuple(f"io:peer:{rank}:{lane}" for (rank, lane), amount in
                         collective_endpoint_bytes(transfer, remote=False).items() if amount)
        if transfer.traffic_matrix_bytes:
            from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import direct_switch_collective_logical_work
            work = direct_switch_collective_logical_work(call.kernel_spec)
            return tuple(f"communication:{transfer.link}:nic:{nic}:{direction}"
                for direction, values in (("tx", work["nic_tx_bytes"]), ("rx", work["nic_rx_bytes"]))
                for nic, amount in sorted(values.items()) if amount > 0)
        if transfer.link == "roce" or transfer.port_bandwidth_bytes_s is not None:
            # The declared nonblocking switch is not one serialized global
            # fabric lane. Physical NIC IDs share capacity across ranks and
            # pools; TX/RX lanes are independent on a full-duplex port.
            nic_by_rank = dict(zip(transfer.participants, transfer.participant_nic_ids))
            if transfer.operation == "send_recv":
                endpoints = ((nic_by_rank[transfer.source_rank], "tx"),
                    (nic_by_rank[transfer.destination_rank], "rx"))
            else:
                endpoints = tuple((nic, direction)
                    for nic in sorted(set(transfer.participant_nic_ids))
                    for direction in ("tx", "rx"))
            return tuple(f"communication:{transfer.link}:nic:{nic}:{direction}"
                for nic, direction in endpoints)
        if transfer.destination_hardware_id is not None:
            endpoint_resources = (
                f"communication:endpoint:{call.kernel_spec.hardware_id}:{transfer.source_rank}:{transfer.link}",
                f"communication:endpoint:{transfer.destination_hardware_id}:{transfer.destination_rank}:{transfer.link}",
            )
        else:
            endpoint_resources = tuple(
            f"communication:endpoint:{call.kernel_spec.hardware_id}:"
            f"{rank}:{transfer.link}"
            for rank in transfer.participants
            )
        if transfer.link == "infiniband" and transfer.participant_nic_ids:
            nodes = dict(zip(transfer.participants, transfer.participant_nic_ids, strict=True))
            return endpoint_resources + (
                f"communication:infiniband:node:{nodes[transfer.source_rank]}:tx",
                f"communication:infiniband:node:{nodes[transfer.destination_rank]}:rx")
        return endpoint_resources + (
            f"communication:fabric:{transfer.resource_id}",)
    lane = f"pool:{call.pool_name}:rank:{call.rank}:{call.resource}"
    if call.kernel_spec.kind is KernelType.KV_OFFLOAD and transfer.link == "pcie":
        # SimpleCPU uses two streams. The hardware specification gives a
        # unidirectional PCIe rate per rank. Distinct requests share a stream.
        direction = {"load": "h2d", "store": "d2h", "evict": "d2h"}[transfer.direction]
        return (f"{lane}:{direction}",)
    if call.pool_name == "decode_gpu" and call.resource == "compute" and is_host_engram_gather(call.kernel_spec):
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_flash_decode_scenario import PCIE_GPUS, PCIE_GPU_PORTS, PCIE_UPLINKS
        if call.kernel_spec.hardware_id in PCIE_GPUS:
            # Host responses travel toward the GPU. The existing gather price
            # already includes PCIe service, so reserve both RX ports during
            # that same interval, sharing them with cross-switch collectives.
            if call.rank >= len(PCIE_GPU_PORTS):
                raise ValueError("Flash host lookup requires an eight-GPU PCIe switch deployment")
            uplink = PCIE_UPLINKS[call.rank // 4]
            return (lane, f"communication:pcie:nic:{PCIE_GPU_PORTS[call.rank]}:rx",
                    f"communication:pcie:nic:{uplink}:rx")
    return (lane,)


def _bandwidth_candidates(plan, calls, predictions):
    """Find every current submission whose price names a bandwidth role."""
    if _BYPASS_REUSE.get() or type(predictions) is not dict:
        return calls
    from .timeline_native import interval_helper
    native = interval_helper()
    if native is None and type(plan) is PhysicalKernelPlan:
        issued = plan._issued_prediction_groups(calls, predictions)
        if issued is not None:
            groups, names, first = issued
            active = set()
            for index, _ in groups:
                name = names[index]
                price = predictions[name]
                if type(price) is not KernelCost:
                    return calls
                if not _BANDWIDTH_SERVICE_ROLES.isdisjoint(price.t_per_resource):
                    active.add(name)
            # Equal roles still require a reservation for each submission.
            return tuple(compress(calls, map(active.__contains__, first))) if active else ()
    distinct = (native.distinct_predictions(predictions) if native is not None else
                dict(zip(map(id, predictions.values()), predictions.values(), strict=True)).values())
    active = set()
    for price in distinct:
        if type(price) is not KernelCost:
            return calls
        if not _BANDWIDTH_SERVICE_ROLES.isdisjoint(price.t_per_resource):
            active.add(id(price))
    if not active:
        return ()
    if len(active) == len(distinct) or type(plan) is not PhysicalKernelPlan:
        return calls
    # Coverage alone permits a differently ordered dictionary. Only a
    # matching issuance can pair every value with its exact submission.
    names = plan._issued_call_ids(calls)
    if names is None or len(names) != len(predictions) or not all(map(is_, names, predictions)):
        return calls
    return tuple(compress(calls, map(active.__contains__, map(id, predictions.values()))))


def _call_bandwidth_services(call, prediction):
    values = prediction.t_per_resource
    if _BANDWIDTH_SERVICE_ROLES.isdisjoint(values):
        return None
    transfer = call.kernel_spec.transfer
    if "io_stream" in values:
        if transfer is None or not transfer.io_resources:
            raise ValueError("stream service requires a bound physical path")
        stream, *ports = call_reserved_resource_ids(call)
        if (set(values) != {"io_stream", *ports}
                or not math.isclose(max(values.values()), prediction.t_total_s, rel_tol=1e-12)):
            raise ValueError("port service and prediction disagree")
        return {stream: values["io_stream"], **{key: values[key] for key in ports}}
    if (call.kernel_spec.kind is not KernelType.COMMUNICATION
            or transfer is None or transfer.operation != "send_recv"
            or transfer.destination_hardware_id is None
            or transfer.backend != "communication_roofline" or transfer.link != "infiniband"):
        raise ValueError("bandwidth service prediction does not bind a bilateral transfer")
    roles = NODE_BANDWIDTH_ROLES if transfer.participant_nic_ids else BILATERAL_BANDWIDTH_ROLES
    if set(values) != set(roles):
        raise ValueError("bandwidth service roles disagree with port placement")
    if transfer.bytes == 0:
        if prediction.t_total_s != 0 or any(values.values()):
            raise ValueError("empty bandwidth call has nonzero service")
        return None
    if not math.isclose(max(values.values()), prediction.t_total_s, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("bandwidth service bottleneck disagrees with isolated prediction")
    return dict(zip(call_reserved_resource_ids(call),
        (values[role] for role in roles), strict=True))


def with_earliest_ready_resource_order(plan, predictions):
    """Declare a non-delay device resource order using already priced calls.

    This opt-in preparation preserves every source dependency and kernel.
    It supports expanded device-only plans at time zero, without Host
    launch/runtime events, shared calendars or block recurrence. It does not
    change a duration or select a hardware rate. The caller must retain that
    same scope when building the resulting execution timeline.

    Ready calls sharing a resource tuple share one queue head, avoiding a
    rekey of every pending call whenever that resource advances. Within a
    tuple, calls whose dependencies have finished compete by original call
    position; the global queue compares earliest start then that position.
    """
    return _earliest_ready_order(plan, predictions, None)


def _earliest_ready_order(plan, predictions, propagation_s):
    if not isinstance(plan, PhysicalKernelPlan):
        raise TypeError("earliest-ready resource order requires a PhysicalKernelPlan")
    if plan.block_repeats:
        raise NotImplementedError("earliest-ready resource order requires expanded calls without block repeats")
    if not isinstance(predictions, Mapping) or set(predictions) != {call.call_id for call in plan.calls}:
        raise ValueError("predictions must cover every PhysicalKernelPlan call exactly once")
    for prediction in predictions.values():
        if not isinstance(prediction, KernelCost):
            raise TypeError("earliest-ready resource order requires KernelCost values")
        if (not math.isfinite(prediction.t_total_s) or prediction.t_total_s <= 0):
            raise ValueError("earliest-ready resource order requires positive finite call durations")

    calls = plan.calls
    if any(_call_bandwidth_services(call, predictions[call.call_id]) is not None for call in calls):
        raise NotImplementedError("bandwidth calls use the shared capacity calendar, not exclusive resource ordering")
    resource_index = _plan_resource_index(plan)
    resources = tuple(resource_index[call.call_id] for call in calls)
    from .timeline_native import native_resource_predecessors
    preceding = native_resource_predecessors(calls, resources, predictions, propagation_s)
    ordered = []
    for call, parents in zip(calls, preceding, strict=True):
        original = set(call.dependencies)
        extra = tuple(calls[position].call_id for position in parents if calls[position].call_id not in original)
        ordered.append(call.with_dependencies(call.dependencies + extra))
    return PhysicalKernelPlan(ordered)


def _propagation_edges(plan, propagation_s):
    if not isinstance(plan, PhysicalKernelPlan):
        raise TypeError("propagation requires a PhysicalKernelPlan")
    if not isinstance(propagation_s, Mapping):
        raise TypeError("propagation_s must map (transfer, consumer) edges to seconds")
    calls = {call.call_id: call for call in plan.calls}
    edges = {}
    for pair, delay in propagation_s.items():
        if (not isinstance(pair, tuple) or len(pair) != 2 or pair[0] not in calls
                or pair[1] not in calls or pair[0] not in calls[pair[1]].dependencies):
            raise ValueError("propagation requires an existing direct dependency")
        if type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0:
            raise ValueError("propagation seconds must be finite and nonnegative")
        spec = calls[pair[0]].kernel_spec
        transfer = spec.transfer
        if (spec.kind is not KernelType.COMMUNICATION or transfer is None
                or transfer.operation != "send_recv" or transfer.backend != "communication_roofline"
                or transfer.port_bandwidth_bytes_s is None and transfer.scale_up is None
                or transfer.port_latency_ns or transfer.scale_up is not None and transfer.scale_up.latency_ns):
            raise ValueError("propagation requires an explicit bandwidth-only send_recv")
        if delay:
            edges[pair] = float(delay)
    return edges


@check_serving_options
def build_earliest_ready_timeline(plan, predictions, *, propagation_s=None,
                                  origin_time_s=0.0, shared_resource_calendar=None):
    """Order an expanded device DAG, then book it on the shared timeline.

    Propagation is the delay in seconds from the end of a bandwidth-only
    send to each named direct consumer. Resource edges release immediately.
    Determine the within-step issue order before applying existing calendar
    reservations. A later booking can stall this order, never preempt it.
    """
    edges = {} if propagation_s is None else _propagation_edges(plan, propagation_s)
    if shared_resource_calendar is not None and shared_resource_calendar.device_batch_ordered:
        raise NotImplementedError("earliest-ready ordering cannot also order pipeline batches")
    ordered = _earliest_ready_order(plan, predictions, edges)
    if not edges:
        return build_execution_timeline(ordered, predictions, origin_time_s=origin_time_s,
                                        shared_resource_calendar=shared_resource_calendar)
    if (isinstance(origin_time_s, bool) or not isinstance(origin_time_s, Real)
            or not math.isfinite(origin_time_s) or origin_time_s < 0):
        raise ValueError("execution timeline origin must be finite and non-negative")
    calls = ordered.topological_order()
    positions = {call.call_id: slot for slot, call in enumerate(calls)}
    delays = defaultdict(dict)
    for (parent, child), delay in edges.items():
        delays[positions[child]][positions[parent]] = delay
    return _expanded_device_timeline(_device_layout(ordered, calls), predictions,
        float(origin_time_s), 0., shared_resource_calendar, delays=delays)


def _internal_argmax_cast(spec):
    return (spec.variant == "vllm_plain_greedy_sample"
            and "stage" in spec.attributes and spec.attributes["stage"] == "aclnn_argmax_index_int64"
            and HWSpec.source_contract_supported("vllm_0_18_symbolic_plain_greedy", spec.hardware_id))


def call_host_lanes(call) -> Tuple[Tuple[str, int], ...]:
    """Return every worker lane that must submit this logical call."""

    if _internal_argmax_cast(call.kernel_spec):
        # The preceding reduction submitted this Cast on the same stream.
        return ()
    transfer = call.kernel_spec.transfer
    if (call.kernel_spec.kind is KernelType.COMMUNICATION
            and transfer is not None):
        return tuple(
            (call.pool_name, rank) for rank in transfer.participants)
    return ((call.pool_name, call.rank),)


def _transfer_structure_key(transfer):
    if transfer is None:
        return None
    return (
        tuple(transfer.participants),
        transfer.link,
        transfer.resource_id,
        transfer.operation,
        transfer.participant_nic_ids,
        transfer.port_bandwidth_bytes_s, transfer.port_latency_ns, transfer.scale_up,
        transfer.io_resources,
        transfer.collective_node_ids,
        transfer.direction,
        transfer.source_rank,
        transfer.destination_rank,
    )


def _common_id_prefix(plan):
    """Longest common string prefix over every call and block identifier.

    Workload node IDs embed the schedule-step ID (``<step_id>:<suffix>``),
    so per-step plans are structurally identical except for this prefix.
    Stripping it yields a step-independent structure space; identifiers
    without the prefix (request-scoped nodes) simply shrink it.
    """

    if type(plan) is PhysicalKernelPlan and "_timeline_common_id_prefix" in plan.__dict__:
        return plan.__dict__["_timeline_common_id_prefix"]
    ids = [call.call_id for call in plan.calls]
    ids.extend(repeat.block_id for repeat in plan.block_repeats)
    prefix = ids[0]
    for value in ids[1:]:
        while not value.startswith(prefix):
            prefix = prefix[:-1]
    # PhysicalKernelPlan is frozen. bind_kernel_specs copies its structural fields
    # unchanged, including every call/block identifier, so bound plans can
    # retain this scalar without rewalking the complete model each step.
    # Subclasses and callback-bearing string IDs keep their ordinary reads.
    if (type(plan) is PhysicalKernelPlan and all(type(value) is str for value in ids)
            and all(type(call) is KernelCall for call in plan.calls)
            and all(type(repeat) is KernelBlockRepeat for repeat in plan.block_repeats)):
        object.__setattr__(plan, "_timeline_common_id_prefix", prefix)
    return prefix


def _normalize_id(value, prefix):
    if not prefix:
        return value
    if type(value) is str and type(prefix) is str:
        return value.removeprefix(prefix)
    if value.startswith(prefix):
        return value[len(prefix):]
    return value


def _plan_structure_key(calls, block_repeats, prefix, resource_index=None):
    """Hashable fingerprint of every plan attribute the cached schedule
    structure depends on, in prefix-normalized identifier space.

    KernelSpec identity varies across memo-missed lowerings, so specs
    contribute only the fields that drive Host lanes, reserved resources,
    and the runtime prepare occurrence builder. Include resolved lanes so
    changes such as PCIe direction, node placement or switch traffic
    invalidate the schedule without duplicating resource selection."""

    return (
        tuple(
            (
                _normalize_id(call.call_id, prefix),
                call.pool_name,
                call.rank,
                call.resource,
                call.kernel_spec.kind,
                call.kernel_spec.variant,
                call.kernel_spec.hardware_id,
                _transfer_structure_key(call.kernel_spec.transfer),
                is_host_engram_gather(call.kernel_spec),
                _internal_argmax_cast(call.kernel_spec),
                tuple(
                    _normalize_id(dependency, prefix)
                    for dependency in call.dependencies),
            )
            for call in calls
        ),
        tuple(
            (
                _normalize_id(repeat.block_id, prefix),
                tuple(
                    _normalize_id(call_id, prefix)
                    for call_id in repeat.call_ids),
                repeat.repeat_count,
                tuple(
                    (
                        _normalize_id(destination, prefix),
                        tuple(
                            _normalize_id(source, prefix)
                            for source in sources),
                    )
                    for destination, sources in repeat.feedback_dependencies),
            )
            for repeat in block_repeats
        ),
        tuple(call_reserved_resource_ids(call) if resource_index is None
              else resource_index[call.call_id] for call in calls),
    )


class _PlanStructureKey(tuple):
    """Exact immutable structure tuple with its Python hash computed once."""

    def __new__(cls, values):
        result = tuple.__new__(cls, values)
        object.__setattr__(result, "_cached_hash", tuple.__hash__(result))
        return result

    def __hash__(self):
        return self._cached_hash

    def __setattr__(self, name, value):
        raise TypeError("plan structure keys are immutable")

    def __reduce_ex__(self, protocol):
        # A spawned interpreter may use a different salted string hash.
        return type(self), (tuple(self),)


_STRUCTURE_SCALARS = (str, int, bool, type(None), KernelType)


def _native_structure_fields(values):
    # Large plans contain many tiny dependency tuples. Descend only into
    # containers, without a generator frame or recursive closure per tuple.
    for item in values:
        kind = type(item)
        if kind is tuple:
            if not _native_structure_fields(item):
                return False
        elif kind not in _STRUCTURE_SCALARS:
            return False
    return True


def _retain_plan_structure_key(value):
    # Foreign hash/equality implementations must keep the ordinary path.
    # Equality still compares the complete tuple, including on hash collision.
    if type(value) is tuple and _native_structure_fields(value):
        return _PlanStructureKey(value)
    return value


class _LogicalCall(NamedTuple):
    call_id: str
    dependencies: Tuple[str, ...]


class _PlanScheduleContext(NamedTuple):
    """Structure-only per-plan schedule artifacts in normalized ID space.

    Every entry is derived from the plan structure fingerprinted by
    ``_plan_structure_key`` and contains no float state, so reuse across
    steps is bit-exact: per-step durations still flow through the live
    recurrence in ``build_execution_timeline``.  Identifiers are
    prefix-normalized; callers translate at the boundary.
    """

    logical_schedule: tuple
    occurrence_indices_by_call: Mapping[str, frozenset]
    lane_occurrence_keys: frozenset
    lanes_by_call_id: Mapping[str, tuple]


_DEFAULT_CACHE_SCOPE = object()
_CACHE_SCOPE = ContextVar("serving_execution_cache_scope", default=_DEFAULT_CACHE_SCOPE)


class _ExperimentCache(OrderedDict):
    def __init__(self):
        super().__init__()
        self._reset_lock()
        # A replacement pool worker may fork while an unrelated simulation
        # holds this lock. Only the forking thread survives in the child.
        register_after_fork(self, _ExperimentCache._reset_lock)

    def _reset_lock(self):
        self._lock = threading.RLock()

    @staticmethod
    def _scoped(key):
        return _CACHE_SCOPE.get(), key

    def __contains__(self, key):
        with self._lock:
            return super().__contains__(self._scoped(key))

    def __getitem__(self, key):
        with self._lock:
            return super().__getitem__(self._scoped(key))

    def __setitem__(self, key, value):
        with self._lock:
            super().__setitem__(self._scoped(key), value)

    def move_to_end(self, key):
        with self._lock:
            super().move_to_end(self._scoped(key))

    def __iter__(self):
        with self._lock:
            return iter(tuple(super().__iter__()))

    def put(self, key, value, limit):
        with self._lock:
            self[key] = value
            self.move_to_end(key)
            while len(self) > limit:
                self.popitem(last=False)

    def popitem(self, last=True):
        with self._lock:
            scope = _CACHE_SCOPE.get()
            keys = super().__reversed__() if last else super().__iter__()
            for key in keys:
                if key[0] is scope:
                    value = super().__getitem__(key)
                    super().__delitem__(key)
                    return key, value
            raise KeyError("dictionary is empty")

    def __len__(self):
        scope = _CACHE_SCOPE.get()
        with self._lock:
            # Counting does not need LRU order. OrderedDict iteration rehashes
            # each key on CPython; routing keys contain long numeric tuples.
            return sum(key[0] is scope for key in dict.__iter__(self))

    def __bool__(self):
        return len(self) > 0

    def clear_scope(self, scope):
        with self._lock:
            for key in tuple(self):
                if key[0] is scope:
                    super().__delitem__(key)


def experiment_cache_scope():
    # Resolve cleanup owners before model work starts. A first import in
    # finally can mask the original error or discard an already computed
    # result if the source checkout becomes unavailable during a long run.
    # Keep modules, not cache snapshots: routing may initialize its cache
    # after entry, and that current experiment's entries still need cleanup.
    from . import timeline_native as native_timeline
    from astermind.engine.compute.uni3sim.src.serving.workload import runtime_inputs as workload_runtime_inputs
    scope = object()
    token = _CACHE_SCOPE.set(scope)
    try:
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _source_layout_cache_scope
        from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import prediction_cache_scope
        with _source_layout_cache_scope(), prediction_cache_scope():
            yield scope
    finally:
        _CACHE_SCOPE.reset(token)
        for name in ("_PLAN_CONTEXTS", "_PLAN_STRUCTURE_KEYS", "_PLAN_RESOURCES",
                "_GRAPH_SEGMENT_MAPPINGS", "_RUNTIME_PREPARE_MAPPINGS",
                "_RUNTIME_GRAPH_SEGMENTS", "_NORMALIZED_GRAPH_SEGMENTS", "_HOST_LANE_PROGRAMS",
                "_SUMMARY_SCHEDULE_PLANS", "_STATIC_HOST_TIMELINES", "_LAUNCH_GAPS", "_SUMMARY_PREPARATIONS"):
            cache = globals()[name]
            if type(cache) is _ExperimentCache:
                cache.clear_scope(scope)
        for cache in (native_timeline._HOST_CACHE, native_timeline._PLAN_CACHE, native_timeline._ARRAY_CACHE):
            cache.clear_scope(scope)
        if workload_runtime_inputs._PROFILED_EXPERT_COUNTS is not None:
            workload_runtime_inputs._PROFILED_EXPERT_COUNTS.clear_scope(scope)


experiment_cache_scope = contextmanager(experiment_cache_scope)


_PLAN_CONTEXT_CACHE_LIMIT = 16
_PLAN_CONTEXTS: OrderedDict = _ExperimentCache()
_PLAN_STRUCTURE_KEYS: OrderedDict = _ExperimentCache()
_PLAN_RESOURCES: OrderedDict = _ExperimentCache()
_GRAPH_SEGMENT_MAPPING_CACHE_LIMIT = 16
_GRAPH_SEGMENT_MAPPINGS: OrderedDict = _ExperimentCache()
_RUNTIME_PREPARE_MAPPING_CACHE_LIMIT = 16
_RUNTIME_PREPARE_MAPPINGS: OrderedDict = _ExperimentCache()
_RUNTIME_GRAPH_SEGMENTS_CACHE_LIMIT = 16
_RUNTIME_GRAPH_SEGMENTS: OrderedDict = _ExperimentCache()
_NORMALIZED_GRAPH_SEGMENTS_CACHE_LIMIT = 16
_NORMALIZED_GRAPH_SEGMENTS: OrderedDict = _ExperimentCache()
_INTERVAL_PAIR = struct.Struct("!dd")
_HOST_LANE_PROGRAM_CACHE_LIMIT = 16
_HOST_LANE_PROGRAMS: OrderedDict = _ExperimentCache()


def _cache_put(cache: OrderedDict, limit: int, key, value) -> None:
    if isinstance(cache, _ExperimentCache):
        cache.put(key, value, limit)
        return
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def _cached_plan_structure_key(plan, calls, prefix):
    """Read the exact fingerprint without compiling an unused schedule."""
    token = _device_structure_token(plan)
    token_key = (token, prefix)
    if token is not None and token_key in _PLAN_STRUCTURE_KEYS:
        structure_key, sampler_slots = _PLAN_STRUCTURE_KEYS[token_key]
        # Rebinding preserves the variant but the selected sampler stage
        # can change whether a call needs its own Host submission.
        if all(_internal_argmax_cast(calls[slot].kernel_spec) == internal
               for slot, internal in sampler_slots):
            _PLAN_STRUCTURE_KEYS.move_to_end(token_key)
            return structure_key
    structure_key = _plan_structure_key(calls, plan.block_repeats, prefix, _plan_resource_index(plan))
    if token is not None:
        structure_key = _retain_plan_structure_key(structure_key)
        sampler_slots = tuple((slot, _internal_argmax_cast(call.kernel_spec))
                              for slot, call in enumerate(calls)
                              if call.kernel_spec.variant == "vllm_plain_greedy_sample")
        _cache_put(_PLAN_STRUCTURE_KEYS, _PLAN_CONTEXT_CACHE_LIMIT, token_key, (structure_key, sampler_slots))
    return structure_key


def _plan_schedule_context(plan, calls, prefix):
    """Return the cached structure-only schedule context for one plan."""

    structure_key = _cached_plan_structure_key(plan, calls, prefix)
    cached = (
        _PLAN_CONTEXTS[structure_key]
        if structure_key in _PLAN_CONTEXTS else None)
    if cached is not None:
        _PLAN_CONTEXTS.move_to_end(structure_key)
        return structure_key, cached
    norm_calls = tuple(
        _LogicalCall(
            _normalize_id(call.call_id, prefix),
            tuple(
                _normalize_id(dependency, prefix)
                for dependency in call.dependencies),
        )
        for call in calls
    )
    norm_calls_by_id = {call.call_id: call for call in norm_calls}
    norm_repeat_by_call = {}
    norm_repeat_call_ids_by_block = {}
    norm_feedback_by_destination_by_block = {}
    norm_block_repeats = []
    for repeat in plan.block_repeats:
        norm_block_id = _normalize_id(repeat.block_id, prefix)
        norm_call_ids = tuple(
            _normalize_id(call_id, prefix) for call_id in repeat.call_ids)
        norm_feedback = tuple(
            (
                _normalize_id(destination, prefix),
                tuple(
                    _normalize_id(source, prefix) for source in sources),
            )
            for destination, sources in repeat.feedback_dependencies)
        norm_repeat = KernelBlockRepeat(
            norm_block_id,
            norm_call_ids,
            repeat.repeat_count,
            norm_feedback,
        )
        norm_block_repeats.append(norm_repeat)
        norm_repeat_call_ids_by_block[norm_block_id] = set(norm_call_ids)
        norm_feedback_by_destination_by_block[norm_block_id] = dict(
            norm_feedback)
        ordered_call_ids = tuple(
            call.call_id for call in norm_calls
            if call.call_id in norm_repeat_call_ids_by_block[norm_block_id])
        if ordered_call_ids != norm_call_ids:
            raise ValueError(
                "kernel block repeat calls must follow topological order")
        for call_id in norm_call_ids:
            norm_repeat_by_call[call_id] = norm_repeat
    logical_schedule = tuple(_logical_schedule(
        plan,
        norm_calls,
        norm_calls_by_id,
        norm_repeat_by_call,
        norm_repeat_call_ids_by_block,
        norm_feedback_by_destination_by_block,
        block_repeats=tuple(norm_block_repeats),
    ))
    occurrence_indices_by_call, lane_occurrence_keys, lanes_by_call_id = (
        _occurrence_context_data(
            plan,
            {
                call.call_id: norm_repeat_by_call[
                    _normalize_id(call.call_id, prefix)]
                for call in plan.calls
                if _normalize_id(call.call_id, prefix) in norm_repeat_by_call
            },
            normalize=lambda call_id: _normalize_id(call_id, prefix),
        ))
    context = _PlanScheduleContext(
        logical_schedule,
        occurrence_indices_by_call,
        lane_occurrence_keys,
        lanes_by_call_id,
    )
    _cache_put(
        _PLAN_CONTEXTS, _PLAN_CONTEXT_CACHE_LIMIT, structure_key, context)
    return structure_key, context


def _occurrence_context_data(plan, repeat_by_call, normalize=None):
    """Resolve submitting lanes once per physical call, including repeats.

    ``repeat_by_call`` is keyed by raw call ID; ``normalize`` maps the IDs
    emitted into the returned structures."""

    occurrence_indices_by_call = {}
    lane_occurrence_keys = set()
    lanes_by_call_id = {}
    for call in plan.calls:
        indices = (
            frozenset(range(repeat_by_call[call.call_id].repeat_count))
            if call.call_id in repeat_by_call else frozenset((-1,))
        )
        call_id = call.call_id if normalize is None else normalize(
            call.call_id)
        occurrence_indices_by_call[call_id] = indices
        lanes = lanes_by_call_id[call_id] = call_host_lanes(call)
        for occurrence_index in indices:
            for pool_name, rank in lanes:
                lane_occurrence_keys.add((
                    pool_name, rank, call_id, occurrence_index))
    return occurrence_indices_by_call, frozenset(lane_occurrence_keys), lanes_by_call_id


def _plan_schedule_inputs(plan):
    """Validate and return the compact inputs used by logical expansion."""

    if not isinstance(plan, PhysicalKernelPlan):
        raise TypeError("execution schedule requires a PhysicalKernelPlan")
    calls = plan.topological_order()
    calls_by_id = {call.call_id: call for call in calls}
    repeat_by_call = {}
    repeat_call_ids_by_block = {}
    feedback_by_destination_by_block = {}
    for repeat in plan.block_repeats:
        repeat_call_ids = set(repeat.call_ids)
        repeat_call_ids_by_block[repeat.block_id] = repeat_call_ids
        feedback_by_destination_by_block[repeat.block_id] = dict(
            repeat.feedback_dependencies)
        ordered_call_ids = tuple(
            call.call_id for call in calls if call.call_id in repeat_call_ids
        )
        if ordered_call_ids != repeat.call_ids:
            raise ValueError(
                "kernel block repeat calls must follow topological order")
        for call_id in repeat.call_ids:
            repeat_by_call[call_id] = repeat
    return (
        calls,
        calls_by_id,
        repeat_by_call,
        repeat_call_ids_by_block,
        feedback_by_destination_by_block,
    )


def _runtime_graph_segment_mapping(
    context,
    calls_by_id,
    runtime_graph_mode,
    runtime_graph_segments,
):
    """Validate explicit Graph coverage and index it by call occurrence/lane."""

    if runtime_graph_mode not in ("NONE", "FULL", "PIECEWISE"):
        raise ValueError(
            f"unknown runtime Graph mode: {runtime_graph_mode!r}")
    if runtime_graph_segments is None:
        segments = ()
    elif not isinstance(runtime_graph_segments, (list, tuple)):
        raise TypeError("runtime Graph segments must be a sequence")
    else:
        segments = tuple(runtime_graph_segments)
    if any(
            not isinstance(segment, RuntimeGraphSegmentDescriptor)
            for segment in segments):
        raise TypeError(
            "runtime Graph segments require RuntimeGraphSegmentDescriptor")
    if runtime_graph_mode == "NONE":
        if segments:
            raise ValueError("runtime Graph mode NONE cannot carry segments")
        return {}, ()
    if not segments:
        raise NotImplementedError(
            f"{runtime_graph_mode} Host timing requires an explicit runtime "
            "Graph segment descriptor")

    valid_occurrence_indices = context.occurrence_indices_by_call
    expected_lane_occurrences = context.lane_occurrence_keys

    segment_identity = set()
    segment_by_lane_occurrence = {}
    for segment in segments:
        identity = (segment.pool_name, segment.rank, segment.segment_id)
        if identity in segment_identity:
            raise ValueError(
                "runtime Graph segment identity must be unique per Host lane")
        segment_identity.add(identity)
        segment_hardware_ids = set()
        for call_id, occurrence_index in segment.call_occurrences:
            if call_id not in calls_by_id:
                raise ValueError(
                    f"runtime Graph segment references unknown call {call_id!r}")
            if occurrence_index not in valid_occurrence_indices[call_id]:
                raise ValueError(
                    "runtime Graph segment references an invalid call "
                    f"occurrence: {(call_id, occurrence_index)!r}")
            call = calls_by_id[call_id]
            segment_hardware_ids.add(call.kernel_spec.hardware_id)
            lane = (segment.pool_name, segment.rank)
            if lane not in context.lanes_by_call_id[call_id]:
                raise ValueError(
                    "runtime Graph segment lane does not submit call "
                    f"occurrence: {identity!r}, {(call_id, occurrence_index)!r}")
            key = (
                segment.pool_name,
                segment.rank,
                call_id,
                occurrence_index,
            )
            if key in segment_by_lane_occurrence:
                raise ValueError(
                    "runtime Graph segments overlap on one call occurrence/lane")
            segment_by_lane_occurrence[key] = segment
        if len(segment_hardware_ids) != 1:
            raise ValueError(
                "runtime Graph segment cannot span hardware profiles")

    covered = set(segment_by_lane_occurrence)
    if runtime_graph_mode == "FULL" and covered != expected_lane_occurrences:
        missing = expected_lane_occurrences - covered
        extra = covered - expected_lane_occurrences
        raise ValueError(
            "FULL runtime Graph segments must cover every call occurrence/lane: "
            f"missing={len(missing)}, extra={len(extra)}")
    if runtime_graph_mode == "PIECEWISE" and covered == expected_lane_occurrences:
        raise ValueError(
            "PIECEWISE runtime Graph descriptor must retain eager occurrences")
    return segment_by_lane_occurrence, segments


def _prepare_events_for_lane(mechanisms, profile, pool_name, rank, in_graph, graph_replay):
    """Validate every declared mechanism before selecting the events this lane executes."""
    normalized_mechanisms = tuple(mechanisms)
    if any(not isinstance(mechanism, RuntimePrepareEvent)
           for mechanism in normalized_mechanisms):
        raise ValueError(
            "runtime prepare events must be RuntimePrepareEvent objects")
    names = tuple(mechanism.mechanism for mechanism in normalized_mechanisms)
    if len(set(names)) != len(names):
        raise ValueError("runtime prepare mechanisms cannot repeat")
    if sum(event.replaces_eager_enqueue for event in normalized_mechanisms) > 1:
        raise ValueError("one Host occurrence cannot have multiple complete-submit owners")
    for mechanism in normalized_mechanisms:
        profile.service_time_s(
            mechanism.mechanism,
            pool_name=pool_name,
            rank=rank,
        )
    if not in_graph:
        normalized_mechanisms = tuple(event for event in normalized_mechanisms
            if not event.graph_task_update)
    elif graph_replay:
        normalized_mechanisms = tuple(event for event in normalized_mechanisms
            if not event.graph_capturable)
    return normalized_mechanisms, any(event.graph_task_update for event in normalized_mechanisms)


def _runtime_prepare_mapping(
    context,
    plan,
    calls_by_id,
    runtime_graph_mode,
    graph_segment_by_lane_occurrence,
    host_runtime_prepare_profiles,
    runtime_prepare_events,
):
    """Validate source-authored eager prepare events for each call occurrence.

    Occurrence rules are authored against the eager source program and are
    therefore runtime-mode agnostic.  A call occurrence captured inside a
    runtime Graph segment replays without Host preparation, so its declared
    prepare events are discarded here; only occurrences submitted eagerly
    (every occurrence in NONE mode, the uncovered remainder in PIECEWISE
    mode) execute and are charged for them.
    """

    if host_runtime_prepare_profiles is None:
        if runtime_prepare_events:
            raise ValueError(
                "runtime prepare events require runtime prepare profiles")
        return {}
    if (not isinstance(host_runtime_prepare_profiles, Mapping)
            or not host_runtime_prepare_profiles):
        raise TypeError(
            "runtime prepare profiles must be a non-empty mapping")
    hardware_ids = {call.kernel_spec.hardware_id for call in plan.calls}
    if set(host_runtime_prepare_profiles) != hardware_ids:
        raise ValueError(
            "runtime prepare profiles must cover PhysicalKernelPlan hardware exactly")
    for hardware_id, profile in host_runtime_prepare_profiles.items():
        if not isinstance(profile, HostRuntimePrepareProfile):
            raise TypeError(
                "runtime prepare profile mapping contains a non-profile")
        if profile.hardware_id != hardware_id:
            raise ValueError(
                "runtime prepare profile key disagrees with hardware_id")
    if runtime_prepare_events is None:
        return {}
    if not isinstance(runtime_prepare_events, Mapping):
        raise TypeError("runtime prepare events must be a mapping")
    valid_keys = context.lane_occurrence_keys
    normalized = {}
    validated = {}
    graph_replay = runtime_graph_mode not in (None, "NONE")
    for key, mechanisms in runtime_prepare_events.items():
        if not isinstance(key, tuple) or len(key) != 4:
            raise ValueError(
                "runtime prepare event key must be lane/call/occurrence")
        if key not in valid_keys:
            raise ValueError(
                f"runtime prepare event references unknown occurrence: {key!r}")
        if not isinstance(mechanisms, (list, tuple)) or not mechanisms:
            raise ValueError(
                "runtime prepare event must contain at least one mechanism")
        in_graph = key in graph_segment_by_lane_occurrence
        # Repeated layer occurrences may share the exact tuple of frozen events.
        # A call fixes the hardware profile; its lane and graph coverage fix the
        # remaining inputs. Keep this reuse local to the current mapping.
        lane_call = (key[0], key[1], key[2], in_graph)
        reusable = (type(mechanisms) is tuple and type(key[0]) is str
            and type(key[1]) is int and type(key[3]) is int and key[3] >= 0)
        if reusable and lane_call in validated and validated[lane_call][0] is mechanisms:
            _, active_events, has_task_update = validated[lane_call]
        else:
            call = calls_by_id[key[2]]
            profile = host_runtime_prepare_profiles[call.kernel_spec.hardware_id]
            active_events, has_task_update = _prepare_events_for_lane(
                mechanisms, profile, key[0], key[1], in_graph, graph_replay)
            if reusable:
                validated[lane_call] = mechanisms, active_events, has_task_update
        if has_task_update:
            segment = graph_segment_by_lane_occurrence[key]
            if segment.call_occurrences[0] == (key[2], key[3]):
                raise ValueError("graph task update requires a prior replay anchor")
        if active_events:
            normalized[key] = active_events
    return normalized


def _translate_segment_ids(segments, translate):
    """Map every call identifier in validated segment descriptors.

    The translation is a bijection on already-validated identifiers
    (prefix strip or prefix prepend), so every invariant checked by
    ``RuntimeGraphSegmentDescriptor.__post_init__`` is preserved and the
    clones are built directly.
    """

    translated = []
    for segment in segments:
        clone = object.__new__(RuntimeGraphSegmentDescriptor)
        object.__setattr__(clone, "segment_id", segment.segment_id)
        object.__setattr__(clone, "pool_name", segment.pool_name)
        object.__setattr__(clone, "rank", segment.rank)
        object.__setattr__(clone, "sync_before_replay", segment.sync_before_replay)
        object.__setattr__(clone, "call_occurrences", tuple(
            (translate(call_id), occurrence_index)
            for call_id, occurrence_index in segment.call_occurrences))
        translated.append(clone)
    return tuple(translated)


def _segments_match_normalized(segments, raw_segments, prefix):
    """True when raw_segments normalize exactly to the cached segments.

    Pure comparison against the prefix-normalized canonical tuple; avoids
    re-translating (and re-hashing) descriptor clones every step."""

    if len(segments) != len(raw_segments):
        return False
    for segment, raw_segment in zip(segments, raw_segments):
        if (segment.segment_id != raw_segment.segment_id
                or segment.pool_name != raw_segment.pool_name
                or segment.rank != raw_segment.rank
                or segment.sync_before_replay != raw_segment.sync_before_replay):
            return False
        occurrences = segment.call_occurrences
        raw_occurrences = raw_segment.call_occurrences
        if len(occurrences) != len(raw_occurrences):
            return False
        for (call_id, occurrence_index), (raw_call_id, raw_index) in zip(
                occurrences, raw_occurrences):
            if occurrence_index != raw_index:
                return False
            if _normalize_id(raw_call_id, prefix) != call_id:
                return False
    return True


def _cached_graph_segment_mapping(
    structure_key,
    context,
    calls_by_id,
    runtime_graph_mode,
    runtime_graph_segments,
):
    """Reuse the structure-only Graph coverage mapping for identical inputs.

    ``runtime_graph_segments`` must already be in the same normalized
    identifier space as ``structure_key``; the descriptors are frozen
    dataclasses, so the cache key hashes them by value.
    """

    cache_key = (structure_key, runtime_graph_mode, runtime_graph_segments)
    cached = (
        _GRAPH_SEGMENT_MAPPINGS[cache_key]
        if cache_key in _GRAPH_SEGMENT_MAPPINGS else None)
    if cached is not None:
        _GRAPH_SEGMENT_MAPPINGS.move_to_end(cache_key)
        return cached
    result = _runtime_graph_segment_mapping(
        context,
        calls_by_id,
        runtime_graph_mode,
        runtime_graph_segments,
    )
    _cache_put(
        _GRAPH_SEGMENT_MAPPINGS,
        _GRAPH_SEGMENT_MAPPING_CACHE_LIMIT,
        cache_key,
        result,
    )
    return result


@dataclass(frozen=True)
class _HostPrepareServices:
    times_s: tuple[tuple[float, int], ...]
    replaces_eager_enqueue: bool
    graph_task_update: bool = False
    entry_offset_s: float = 0.0

    def service_entries(self, eager_service_s):
        for prepare_s, extra_enqueues in self.times_s:
            yield prepare_s, 0
            for _ in range(extra_enqueues):
                yield eager_service_s, 1


def _profile_snapshot(profiles):
    # Retain both the mapping and its frozen entries. Public dictionaries
    # can replace a profile without changing their own identity.
    return profiles, () if profiles is None else tuple(profiles.items())


def _same_profiles(snapshot, profiles):
    original, entries = snapshot
    return original is profiles and (profiles is None or (
        len(entries) == len(profiles)
        and all(name in profiles and profiles[name] is profile for name, profile in entries)))


def _cached_runtime_prepare_mapping(
    structure_key,
    context,
    plan,
    calls_by_id,
    runtime_graph_mode,
    graph_segment_by_lane_occurrence,
    host_runtime_prepare_profiles,
    runtime_prepare_events,
    events_token,
):
    """Reuse the structure-only prepare-event mapping for identical inputs.

    ``runtime_prepare_events`` must already be in the same normalized
    identifier space as ``structure_key``; ``events_token`` is a caller-
    retained object whose identity attests that the events are the same
    structure-determined content seen before.  The cached value also
    carries the per-event Host service times: they are pure functions of
    the (cached) events and the constant prepare profiles, so recomputing
    them once keeps every downstream float bit-identical."""

    cache_key = (
        structure_key,
        id(events_token),
        id(graph_segment_by_lane_occurrence),
        runtime_graph_mode,
        id(host_runtime_prepare_profiles),
    )
    cached = (
        _RUNTIME_PREPARE_MAPPINGS[cache_key]
        if cache_key in _RUNTIME_PREPARE_MAPPINGS else None)
    if (
            cached is not None
            and cached[0] is events_token
            and cached[1] is graph_segment_by_lane_occurrence
            and _same_profiles(cached[2], host_runtime_prepare_profiles)):
        _RUNTIME_PREPARE_MAPPINGS.move_to_end(cache_key)
        return cached[3], cached[4]
    result = _runtime_prepare_mapping(
        context,
        plan,
        calls_by_id,
        runtime_graph_mode,
        graph_segment_by_lane_occurrence,
        host_runtime_prepare_profiles,
        runtime_prepare_events,
    )
    services = {}
    if host_runtime_prepare_profiles is not None:
        for lane_occurrence, mechanisms in result.items():
            call = calls_by_id[lane_occurrence[2]]
            profile = host_runtime_prepare_profiles[
                call.kernel_spec.hardware_id]
            services[lane_occurrence] = _HostPrepareServices(tuple(
                (profile.service_time_s(
                    event.mechanism,
                    pool_name=lane_occurrence[0],
                    rank=lane_occurrence[1],
                ) * event.count, event.additional_eager_enqueue_count)
                for event in mechanisms
            ), any(event.replaces_eager_enqueue for event in mechanisms),
                any(event.graph_task_update for event in mechanisms),
                max((profile.entry_offset_s(event.mechanism, lane_occurrence[1]) for event in mechanisms), default=0.0))
    _cache_put(
        _RUNTIME_PREPARE_MAPPINGS,
        _RUNTIME_PREPARE_MAPPING_CACHE_LIMIT,
        cache_key,
        (
            events_token,
            graph_segment_by_lane_occurrence,
            _profile_snapshot(host_runtime_prepare_profiles),
            result,
            services,
        ),
    )
    return result, services


def _host_lane_program(
    context,
    graph_segment_by_lane_occurrence,
    prepare_services_by_lane_occurrence,
    normalized_graph_segments,
):
    """Resolve each occurrence's Host lanes, segment, and prepare services.

    Which lanes one occurrence dispatches on, whether a runtime Graph segment
    covers it, and how long its runtime-prepare events take are all functions
    of the plan structure and the structure-only mappings above -- no float
    state from the live recurrence reaches them.  Resolving them once per
    structure therefore hands the per-step recurrence the same lane program it
    would have rebuilt, without re-forming a lane/occurrence key and hashing
    it twice for every lane of every occurrence of every step.  The segment
    traversal is a fail-closed check over that same static order, so it runs
    here, once, for the same reason.
    """

    traversal = _GraphSegmentTraversal(normalized_graph_segments)
    lanes_by_call_id = context.lanes_by_call_id
    program = {}
    for logical_key, _dependency_keys, _position, _successors in (
            context.logical_schedule):
        entries = []
        for lane in lanes_by_call_id[logical_key[0]]:
            occurrence_lane = (*lane, *logical_key)
            segment = (
                graph_segment_by_lane_occurrence[occurrence_lane]
                if occurrence_lane in graph_segment_by_lane_occurrence
                else None)
            traversal.observe(lane, logical_key, segment)
            service_times = (
                prepare_services_by_lane_occurrence[occurrence_lane]
                if occurrence_lane in prepare_services_by_lane_occurrence
                else None)
            entries.append((lane, segment, service_times))
        program[logical_key] = tuple(entries)
    traversal.finish()
    return program


class _DeviceLaunchGapTracker:
    """Resolve each occurrence's device-side idle before it starts.

    Occurrences are observed in schedule order with the ``(lane, segment)``
    pairs they launch on.  A launch pays the measured gap of the boundary it
    crosses from the previous launch on the same lane (next Graph node, Graph
    entry, Graph exit or eager-to-eager); the first launch on a lane is bound
    by its own Host submission and pays none.  The gap is a structure-only
    function of launch order and Graph membership, never of duration.
    """

    def __init__(self, host_launch_profiles):
        self._profiles = host_launch_profiles
        self._previous_by_lane = {}

    def observe(self, hardware_id, lanes):
        profile = self._profiles[hardware_id]
        gap_s = 0.0
        for lane, segment in lanes:
            current = (
                None if segment is None
                else (segment.pool_name, segment.rank, segment.segment_id))
            if lane in self._previous_by_lane:
                previous = self._previous_by_lane[lane]
                if current is None:
                    gap_class = "eager" if previous is None else "graph_exit"
                elif previous == current:
                    gap_class = "graph_node"
                else:
                    gap_class = "graph_entry"
                gap_s = max(gap_s, profile.device_launch_gap_s(gap_class))
            self._previous_by_lane[lane] = current
        return gap_s


def _cached_host_lane_program(
    structure_key,
    context,
    graph_segment_by_lane_occurrence,
    prepare_services_by_lane_occurrence,
    normalized_graph_segments,
):
    """Reuse the structure-only Host lane program for identical inputs."""

    cache_key = (
        structure_key,
        id(graph_segment_by_lane_occurrence),
        id(prepare_services_by_lane_occurrence),
        id(normalized_graph_segments),
    )
    cached = (
        _HOST_LANE_PROGRAMS[cache_key]
        if cache_key in _HOST_LANE_PROGRAMS else None)
    if (cached is not None
            and cached[0] is graph_segment_by_lane_occurrence
            and cached[1] is prepare_services_by_lane_occurrence
            and cached[2] is normalized_graph_segments):
        _HOST_LANE_PROGRAMS.move_to_end(cache_key)
        return cached[3]
    program = _host_lane_program(
        context,
        graph_segment_by_lane_occurrence,
        prepare_services_by_lane_occurrence,
        normalized_graph_segments,
    )
    _cache_put(
        _HOST_LANE_PROGRAMS,
        _HOST_LANE_PROGRAM_CACHE_LIMIT,
        cache_key,
        (
            graph_segment_by_lane_occurrence,
            prepare_services_by_lane_occurrence,
            normalized_graph_segments,
            program,
        ),
    )
    return program


class _GraphSegmentTraversal:
    """Fail closed when declared segment members are not lane-contiguous."""

    def __init__(self, segments):
        self._segment_by_identity = {
            (segment.pool_name, segment.rank, segment.segment_id): segment
            for segment in segments
        }
        self._next_index_by_identity = {
            identity: 0 for identity in self._segment_by_identity
        }
        self._active_identity_by_lane = {}

    def observe(self, lane, logical_key, segment):
        active_identity = (
            self._active_identity_by_lane[lane]
            if lane in self._active_identity_by_lane else None)
        if segment is None:
            if active_identity is not None:
                raise ValueError(
                    "runtime Graph segment members must be contiguous on "
                    f"Host lane {lane!r}")
            return
        identity = (lane[0], lane[1], segment.segment_id)
        if active_identity is None:
            self._active_identity_by_lane[lane] = identity
        elif active_identity != identity:
            raise ValueError(
                "runtime Graph segments overlap or interleave on Host lane "
                f"{lane!r}")
        next_index = self._next_index_by_identity[identity]
        if segment.call_occurrences[next_index] != logical_key:
            raise ValueError(
                "runtime Graph segment call occurrences disagree with "
                f"execution order for {identity!r}")
        next_index += 1
        self._next_index_by_identity[identity] = next_index
        if next_index == len(segment.call_occurrences):
            del self._active_identity_by_lane[lane]

    def finish(self):
        incomplete = tuple(
            identity for identity, next_index in self._next_index_by_identity.items()
            if next_index != len(
                self._segment_by_identity[identity].call_occurrences)
        )
        if self._active_identity_by_lane or incomplete:
            raise ValueError(
                "runtime Graph segment traversal did not consume every member")


def _logical_schedule(
    plan,
    calls,
    calls_by_id,
    repeat_by_call,
    repeat_call_ids_by_block,
    feedback_by_destination_by_block,
    block_repeats=None,
):
    """Yield the expanded Kahn order from compact dependency templates.

    ``block_repeats`` defaults to ``plan.block_repeats``; normalized
    callers pass the repeats matching their translated identifier space.
    """

    if block_repeats is None:
        block_repeats = plan.block_repeats
    nonrepeated_position_by_call = {}
    repeat_layout_by_call = {}
    inserted_repeat_ids = set()
    next_position = 0
    for call in calls:
        if call.call_id not in repeat_by_call:
            nonrepeated_position_by_call[call.call_id] = next_position
            next_position += 1
            continue
        repeat = repeat_by_call[call.call_id]
        if repeat.block_id in inserted_repeat_ids:
            continue
        for call_index, call_id in enumerate(repeat.call_ids):
            repeat_layout_by_call[call_id] = (
                next_position,
                call_index,
                len(repeat.call_ids),
            )
        next_position += repeat.repeat_count * len(repeat.call_ids)
        inserted_repeat_ids.add(repeat.block_id)
    if len(inserted_repeat_ids) != len(block_repeats):
        raise RuntimeError("kernel block repeat was not placed in logical plan")

    def initial_ready():
        # An external dependency gates only the first occurrence. All later
        # occurrences have the same internal and feedback dependency layout.
        inserted = set()
        for call in calls:
            if call.call_id not in repeat_by_call:
                if not call.dependencies:
                    yield (call.call_id, -1), ()
                continue
            repeat = repeat_by_call[call.call_id]
            if repeat.block_id in inserted:
                continue
            for call_id in repeat.call_ids:
                if not calls_by_id[call_id].dependencies:
                    yield (call_id, 0), ()
            roots = tuple(call_id for call_id in repeat.call_ids
                          if not dependencies_for((call_id, 1)))
            if roots:
                for occurrence_index in range(1, repeat.repeat_count):
                    for call_id in roots:
                        yield (call_id, occurrence_index), ()
            inserted.add(repeat.block_id)

    def logical_position(logical_key):
        call_id, occurrence_index = logical_key
        if occurrence_index < 0:
            return nonrepeated_position_by_call[call_id]
        base_position, call_index, block_width = repeat_layout_by_call[call_id]
        return base_position + occurrence_index * block_width + call_index

    def dependency_key(dependency_call_id):
        if dependency_call_id not in repeat_by_call:
            return dependency_call_id, -1
        dependency_repeat = repeat_by_call[dependency_call_id]
        return dependency_call_id, dependency_repeat.repeat_count - 1

    def dependencies_for(logical_key):
        call_id, occurrence_index = logical_key
        call = calls_by_id[call_id]
        if occurrence_index < 0:
            dependencies = tuple(
                dependency_key(dependency)
                for dependency in call.dependencies
            )
        else:
            repeat = repeat_by_call[call_id]
            block_call_ids = repeat_call_ids_by_block[repeat.block_id]
            dependencies = []
            inserted_feedback = False
            for dependency in call.dependencies:
                if dependency in block_call_ids:
                    dependencies.append((dependency, occurrence_index))
                elif occurrence_index == 0:
                    dependencies.append(dependency_key(dependency))
                elif not inserted_feedback:
                    # As in PhysicalKernelPlan.logical_calls, the previous iteration
                    # replaces the external inputs at their first port.
                    feedback = feedback_by_destination_by_block[repeat.block_id]
                    for source in feedback[call_id]:
                        dependencies.append((source, occurrence_index - 1))
                    inserted_feedback = True
        return tuple(dict.fromkeys(dependencies))

    successors_by_call = {call.call_id: [] for call in calls}
    for call in calls:
        for dependency in dict.fromkeys(call.dependencies):
            successors_by_call[dependency].append(call.call_id)
    feedback_successors_by_block = {
        repeat.block_id: {call_id: [] for call_id in repeat.call_ids}
        for repeat in block_repeats
    }
    for repeat in block_repeats:
        feedback_successors = feedback_successors_by_block[repeat.block_id]
        for destination, sources in repeat.feedback_dependencies:
            for source in sources:
                feedback_successors[source].append(destination)

    def first_occurrence_key(call_id):
        return (
            (call_id, 0)
            if call_id in repeat_by_call else (call_id, -1)
        )

    def successors_for(logical_key):
        call_id, occurrence_index = logical_key
        if occurrence_index < 0:
            return tuple(
                first_occurrence_key(successor)
                for successor in successors_by_call[call_id]
            )
        repeat = repeat_by_call[call_id]
        block_call_ids = repeat_call_ids_by_block[repeat.block_id]
        internal_successors = tuple(
            (successor, occurrence_index)
            for successor in successors_by_call[call_id]
            if successor in block_call_ids
        )
        feedback_successors = (
            tuple(
                (successor, occurrence_index + 1)
                for successor in feedback_successors_by_block[
                    repeat.block_id][call_id]
            )
            if occurrence_index + 1 < repeat.repeat_count else ()
        )
        external_successors = (
            tuple(
                first_occurrence_key(successor)
                for successor in successors_by_call[call_id]
                if successor not in block_call_ids
            )
            if occurrence_index == repeat.repeat_count - 1 else ()
        )
        return tuple(dict.fromkeys(
            internal_successors
            + feedback_successors
            + external_successors
        ))

    ready = initial_ready()
    # A successor's first incoming edge resolves its ordered dependencies.
    # Carry that same tuple through the frontier until it is scheduled.
    pending = {}
    scheduled_count = 0
    while True:
        next_ready = []
        found_ready = False
        for logical_key, dependencies in ready:
            found_ready = True
            successors = successors_for(logical_key)
            yield (
                logical_key,
                dependencies,
                logical_position(logical_key),
                len(successors),
            )
            scheduled_count += 1
            for successor in successors:
                if successor in pending:
                    remaining, parents = pending[successor]
                else:
                    parents = dependencies_for(successor)
                    remaining = len(parents)
                remaining -= 1
                if remaining == 0:
                    if successor in pending:
                        del pending[successor]
                    next_ready.append((successor, parents))
                else:
                    pending[successor] = remaining, parents
        if not found_ready:
            break
        next_ready.sort(key=lambda item: logical_position(item[0]))
        ready = next_ready
    if scheduled_count != plan.logical_call_count:
        raise ValueError("logical PhysicalKernelPlan dependencies must be acyclic")


def iter_call_occurrences(plan):
    """Yield template-call occurrence keys in actual dependency execution order.

    This shares the timeline scheduler without materializing expanded calls or
    rebinding their memory, so source-boundary adapters can retain compaction.
    """
    for key, _dependencies, _position, _successors in _logical_schedule(
        plan, *_plan_schedule_inputs(plan)
    ):
        yield key


def build_runtime_graph_segments(
    workload: StepOperatorGraph,
    plan: PhysicalKernelPlan,
    runtime_graph_mode: str,
    piecewise_eager_operator_types: Tuple[str, ...],
    *,
    sync_before_replay: bool = False,
) -> Tuple[RuntimeGraphSegmentDescriptor, ...]:
    """Derive exact per-lane Graph replay segments in this plan's ID space."""

    segments, prefix = build_plan_structure_runtime_graph_segments(
        workload,
        plan,
        runtime_graph_mode,
        piecewise_eager_operator_types,
        sync_before_replay=sync_before_replay,
    )
    if prefix is None:
        return segments
    return _translate_segment_ids(
        segments,
        lambda call_id: prefix + call_id if prefix else call_id)


def build_plan_structure_runtime_graph_segments(
    workload: StepOperatorGraph,
    plan: PhysicalKernelPlan,
    runtime_graph_mode: str,
    piecewise_eager_operator_types: Tuple[str, ...],
    *,
    sync_before_replay: bool = False,
):
    """Derive exact per-lane Graph replay segments and name their ID space.

    FULL captures every logical call occurrence in one replay per Host lane.
    PIECEWISE leaves calls lowered from configured split-op workload kinds eager
    and captures each lane-contiguous run between those eager boundaries.

    Returns ``(segments, prefix)``.  ``prefix`` is the common plan identifier
    prefix the segments were normalized against, so a caller that works in the
    same plan-structure space consumes them without translating; it is
    ``None`` when normalized workload node IDs collided and the segments
    therefore stayed in the plan's own identifier space.
    """

    if not isinstance(workload, StepOperatorGraph):
        raise TypeError("runtime Graph segment production requires StepOperatorGraph")
    if runtime_graph_mode not in ("NONE", "FULL", "PIECEWISE"):
        raise ValueError(
            f"unknown runtime Graph mode: {runtime_graph_mode!r}")
    if not isinstance(piecewise_eager_operator_types, (list, tuple)):
        raise TypeError("piecewise eager workload kinds must be a sequence")
    if not isinstance(sync_before_replay, bool):
        raise TypeError("sync_before_replay must be a bool")
    try:
        eager_kinds = tuple(
            OperatorType(kind) for kind in piecewise_eager_operator_types)
    except ValueError as error:
        raise ValueError(
            "piecewise eager workload kind is unsupported") from error
    if len(eager_kinds) != len(set(eager_kinds)):
        raise ValueError("piecewise eager workload kinds must be unique")
    if runtime_graph_mode == "PIECEWISE":
        if not eager_kinds:
            raise ValueError(
                "PIECEWISE runtime Graph requires eager workload kinds")
    if runtime_graph_mode == "NONE":
        # No segment carries an identifier, so there is nothing to normalize.
        return (), None

    calls = plan.topological_order()
    hardware_ids = {call.kernel_spec.hardware_id for call in calls}
    if len(hardware_ids) != 1:
        raise ValueError(
            "runtime Graph segment production requires one hardware")
    # Some runtime bindings synchronize the current stream immediately before
    # every replay on the ordinary main-model path.  This is a barrier, not an
    # additive duration: the timeline accounts for the wait against the
    # already-scheduled device predecessor, while the independent runtime
    # microbenchmark only supplies the small API-call service baseline.  The
    # binding capability is supplied by the hardware/runtime owner rather than
    # inferred from a canonical hardware ID in this generic lowering layer.
    prefix = _common_id_prefix(plan)
    node_kind_by_id = {}
    collision = False
    for node in workload.nodes:
        normalized_id = _normalize_id(node.node_id, prefix)
        if (normalized_id in node_kind_by_id
                and node_kind_by_id[normalized_id] is not node.kind):
            collision = True
            break
        node_kind_by_id[normalized_id] = node.kind
    eager_call_ids = set()
    if not collision:
        for call in calls:
            normalized_source_ids = tuple(
                _normalize_id(node_id, prefix)
                for node_id in call.source_node_ids)
            unknown_source_ids = tuple(
                node_id for node_id in normalized_source_ids
                if node_id not in node_kind_by_id
            )
            if unknown_source_ids:
                raise ValueError(
                    "PhysicalKernelPlan call references workload nodes absent from the "
                    f"source graph: {call.call_id!r}, {unknown_source_ids!r}")
            if any(
                    node_kind_by_id[node_id] in eager_kinds
                    for node_id in normalized_source_ids):
                eager_call_ids.add(call.call_id)

    if collision:
        # Normalized workload node IDs collide; schedule in raw ID space and
        # skip the structure cache rather than risk a wrong eager boundary.
        raw_node_kind_by_id = {
            node.node_id: node.kind for node in workload.nodes}
        for call in calls:
            unknown_source_ids = tuple(
                node_id for node_id in call.source_node_ids
                if node_id not in raw_node_kind_by_id)
            if unknown_source_ids:
                raise ValueError(
                    "PhysicalKernelPlan call references workload nodes absent from the "
                    f"source graph: {call.call_id!r}, {unknown_source_ids!r}")
            if any(
                    raw_node_kind_by_id[node_id] in eager_kinds
                    for node_id in call.source_node_ids):
                eager_call_ids.add(call.call_id)
        (
            raw_calls,
            raw_calls_by_id,
            repeat_by_call,
            repeat_call_ids_by_block,
            feedback_by_destination_by_block,
        ) = _plan_schedule_inputs(plan)
        return _runtime_graph_segments_from_schedule(
            raw_calls_by_id,
            _logical_schedule(
                plan,
                raw_calls,
                raw_calls_by_id,
                repeat_by_call,
                repeat_call_ids_by_block,
                feedback_by_destination_by_block,
            ),
            runtime_graph_mode,
            frozenset(eager_call_ids),
            sync_before_replay=sync_before_replay,
        ), None

    structure_key, context = _plan_schedule_context(plan, calls, prefix)
    normalized_eager_call_ids = frozenset(
        _normalize_id(call_id, prefix) for call_id in eager_call_ids)
    segments_key = (
        structure_key,
        runtime_graph_mode,
        tuple(eager_kinds),
        normalized_eager_call_ids,
        sync_before_replay,
    )
    normalized_segments = (
        _RUNTIME_GRAPH_SEGMENTS[segments_key]
        if segments_key in _RUNTIME_GRAPH_SEGMENTS else None)
    if normalized_segments is None:
        normalized_segments = _runtime_graph_segments_from_schedule(
            {
                _normalize_id(call.call_id, prefix): call for call in calls
            },
            context.logical_schedule,
            runtime_graph_mode,
            normalized_eager_call_ids,
            sync_before_replay=sync_before_replay,
            normalize=lambda call_id: _normalize_id(call_id, prefix),
        )
        _cache_put(
            _RUNTIME_GRAPH_SEGMENTS,
            _RUNTIME_GRAPH_SEGMENTS_CACHE_LIMIT,
            segments_key,
            normalized_segments,
        )
    else:
        _RUNTIME_GRAPH_SEGMENTS.move_to_end(segments_key)
    return normalized_segments, prefix


def _runtime_graph_segments_from_schedule(
    calls_by_id,
    logical_schedule,
    runtime_graph_mode,
    eager_call_ids,
    *,
    sync_before_replay=False,
    normalize=lambda call_id: call_id,
):
    segment_members_by_lane = {}
    segment_counts_by_lane = {}
    segments = []

    def flush_lane(lane):
        members = (
            segment_members_by_lane.pop(lane)
            if lane in segment_members_by_lane else ())
        if not members:
            return
        segment_index = (
            segment_counts_by_lane[lane]
            if lane in segment_counts_by_lane else 0)
        segment_counts_by_lane[lane] = segment_index + 1
        segments.append(RuntimeGraphSegmentDescriptor(
            f"graph-segment-{segment_index}",
            lane[0],
            lane[1],
            tuple(members),
            sync_before_replay,
        ))

    for logical_key, _, _, _ in logical_schedule:
        call = calls_by_id[logical_key[0]]
        for lane in call_host_lanes(call):
            if runtime_graph_mode == "PIECEWISE" and (
                    normalize(call.call_id) in eager_call_ids):
                flush_lane(lane)
            else:
                if lane not in segment_members_by_lane:
                    segment_members_by_lane[lane] = []
                segment_members_by_lane[lane].append(logical_key)
    for lane in sorted(segment_members_by_lane):
        flush_lane(lane)
    return tuple(sorted(
        segments,
        key=lambda segment: (
            segment.pool_name,
            segment.rank,
            int(segment.segment_id.rsplit("-", 1)[1]),
        ),
    ))


class _SummarySchedulePlan(NamedTuple):
    """Integer-indexed static form of one plan structure's summary schedule.

    The summary recurrence visits the same occurrences, in the same order,
    reserving the same resources and reading the same predecessors on every
    step; only the durations change.  Everything that does not change is
    resolved here once per structure into dense indices, so the per-step
    recurrence indexes lists instead of re-hashing an identifier string or an
    occurrence tuple several times per occurrence.
    """

    occurrence_count: int
    call_index: tuple
    dependency_slots: tuple
    resource_slots: tuple
    resource_ids_by_call: tuple
    resource_count: int
    is_transfer: tuple
    occurrence_counts: tuple
    repeat_slot: tuple
    repeat_first: tuple
    repeat_last: tuple
    digest_slot: tuple
    digest_groups: tuple
    digest_count: int
    logical_keys: tuple


_SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT = 16
_SUMMARY_SCHEDULE_PLANS: OrderedDict = _ExperimentCache()
_SUMMARY_PREPARATIONS: OrderedDict = _ExperimentCache()
_STATIC_HOST_TIMELINE_CACHE_LIMIT = 16
_STATIC_HOST_TIMELINES: OrderedDict = _ExperimentCache()


_DEVICE_RESOURCES = (call_reserved_resource_ids, call_reserved_resource_ids.__code__,
                     HWSpec.source_contract_supported, HWSpec.source_contract_supported.__code__,
                     is_host_engram_gather, is_host_engram_gather.__code__)


def _original_resource_resolver():
    return (call_reserved_resource_ids is _DEVICE_RESOURCES[0]
            and call_reserved_resource_ids.__code__ is _DEVICE_RESOURCES[1]
            and HWSpec.source_contract_supported is _DEVICE_RESOURCES[2]
            and HWSpec.source_contract_supported.__code__ is _DEVICE_RESOURCES[3]
            and is_host_engram_gather is _DEVICE_RESOURCES[4]
            and is_host_engram_gather.__code__ is _DEVICE_RESOURCES[5])


def _device_structure_token(plan):
    if (type(plan) is not PhysicalKernelPlan or "_schedule_structure_token" not in plan.__dict__
            or _BYPASS_REUSE.get() or not _original_resource_resolver()
            or "_bound_spec_projection" in plan.__dict__ and _bound_kernel_spec_projection(plan) is None):
        return None
    return plan._schedule_structure_token


def _plan_resource_index(plan):
    """Resolve the same physical lanes for schedules and record validation.

    A bound plan preserves call IDs, placement and the transfer topology.
    Keep only the immutable names in this experiment, never calls or queues.
    Unbound plans may share an identical native spec within this traversal.
    """
    token = _device_structure_token(plan)
    if token is not None and token in _PLAN_RESOURCES:
        _PLAN_RESOURCES.move_to_end(token)
        return _PLAN_RESOURCES[token]
    rows = {}
    by_spec = {}
    native = type(plan) is PhysicalKernelPlan and _original_resource_resolver() and not _BYPASS_REUSE.get()
    for call in plan.calls:
        if (native and type(call) is KernelCall and type(call.kernel_spec) is KernelSpec
                and (call.kernel_spec.transfer is None or (
                    call.kernel_spec.kind is KernelType.KV_OFFLOAD
                    and type(call.kernel_spec.transfer) is PhysicalTransferConfig))
                and type(call.pool_name) is str and type(call.rank) is int and type(call.resource) is str):
            # The plan keeps the spec alive. Different devices and all
            # variants of the same operation therefore cannot alias. KV
            # copies share a lane only for this exact direction and link.
            key = (id(call.kernel_spec), call.pool_name, call.rank, call.resource)
            if key not in by_spec:
                by_spec[key] = call_reserved_resource_ids(call)
            rows[call.call_id] = by_spec[key]
        else:
            rows[call.call_id] = call_reserved_resource_ids(call)
    result = MappingProxyType(rows)
    if token is not None:
        _cache_put(_PLAN_RESOURCES, _PLAN_CONTEXT_CACHE_LIMIT, token, result)
    return result


def _resource_slots(rows, prefix=None):
    """Index and validate each distinct lane tuple once per schedule."""
    resources, by_row, slots, groups = {}, {}, [], []
    if prefix is not None:
        # A lane keeps the number assigned on its first use in the body.
        schedule = prefix.schedule
        for name, indices in prefix.resources:
            i = indices[0]
            position = schedule.resource_ids_by_call[i].index(name)
            resources[name] = schedule.resource_slots[i][position]
    share = _original_resource_resolver() and not _BYPASS_REUSE.get()
    for row in rows:
        if row not in by_row:
            for name in ExecutionInterval._resources(row):
                if name not in resources:
                    resources[name] = len(resources)
            by_row[row] = tuple(resources[name] for name in row), row
        positions, names = by_row[row]
        slots.append(positions)
        groups.append(names if share else row)
    return tuple(slots), len(resources), tuple(groups)


def _renamed_device_token(plan, calls):
    if (type(plan) is PhysicalKernelPlan and "_renamed_schedule" in plan.__dict__
            and not _BYPASS_REUSE.get() and _original_resource_resolver()):
        original, rows, ordered = plan._renamed_schedule
        if rows is plan.calls and ordered is calls is plan.topological_order():
            return original
    return None


def _expanded_device_schedule(plan, calls):
    """Compile the current expanded DAG directly to the common recurrence ABI.

    Without Host events or repeats there is one occurrence per current call.
    Dynamic routing must compile its real edges/resources, and does not need
    the normalized Host/source-occurrence indexes or a whole-graph cache key.
    """
    token = _device_structure_token(plan)
    # A step-local source namespace changes the public IDs. Reuse only
    # the schedule slots, always binding the current names and prices.
    original = _renamed_device_token(plan, calls)
    renamed_key = None
    if original is not None:
        renamed_key = ("renamed_device", original)
        for key in (("expanded_device", original), renamed_key):
            if key in _SUMMARY_SCHEDULE_PLANS:
                timeline_decision(True, "renamed_schedule")
                names = plan._issued_call_ids(calls)
                if names is None:
                    names = map(attrgetter("call_id"), calls)
                return _SUMMARY_SCHEDULE_PLANS[key]._replace(
                    logical_keys=tuple(zip(names, repeat(-1))))
    key = ("expanded_device", token)
    if token is not None and key in _SUMMARY_SCHEDULE_PLANS:
        timeline_decision(True, "expanded_schedule")
        return _SUMMARY_SCHEDULE_PLANS[key]
    timeline_decision(False, "unbound_dag" if token is None else "new_device_schedule")
    resource_index = _plan_resource_index(plan)
    names = tuple(map(attrgetter("call_id"), calls))
    compiled = _compile_device_order(calls, names, map(resource_index.__getitem__, names))
    if renamed_key is not None:
        _cache_put(_SUMMARY_SCHEDULE_PLANS, _SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT, renamed_key, compiled)
    elif token is not None:
        _cache_put(_SUMMARY_SCHEDULE_PLANS, _SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT, key, compiled)
    return compiled


def _compile_device_order(calls, names, resources, *, body=None):
    """Bind either a full order or a new final wave to the current call IDs."""
    size = len(names)
    start = 0 if body is None else len(body.counts)
    # Independent terminal copies can refer only to the body. Its slots
    # are stable, but the actual producer IDs belong to this issuance.
    producers = names if body is None else names[:start]
    positions = dict(zip(producers, range(len(producers)), strict=True))
    resource_rows, resource_count, resource_ids = _resource_slots(resources, body)
    dependency_rows = []
    for index, call in enumerate(calls, start):
        parents = []
        for name in call.dependencies:
            parent = positions[name]
            if parent >= index:
                raise ValueError("expanded device schedule requires topologically preceding dependencies")
            parents.append(parent)
        dependency_rows.append(tuple(parents))
    dependencies = tuple(dependency_rows)
    transfers = tuple(call.kernel_spec.transfer is not None for call in calls)
    if body is not None:
        prefix = body.schedule
        dependencies = prefix.dependency_slots + dependencies
        resource_rows = prefix.resource_slots + resource_rows
        resource_ids = prefix.resource_ids_by_call + resource_ids
        transfers = prefix.is_transfer + transfers
    return _SummarySchedulePlan(size, tuple(range(size)), dependencies, resource_rows,
        resource_ids, resource_count, transfers, (1,) * size, (-1,) * size, (False,) * size,
        (False,) * size, (-1,) * size, (), 0, tuple(zip(names, repeat(-1))))


class _DeviceLayout(NamedTuple):
    """Ordered dependencies and exclusive lanes of an expanded device plan."""

    schedule: _SummarySchedulePlan
    predecessors: tuple
    pools: tuple
    resources: tuple
    counts: tuple
    templates: tuple
    rank_activity: tuple | None
    ports: tuple | None = None
    fixed_activity: bool = False
    renamed: bool = False

    @property
    def interval_fields(self):
        """Bind a private dictionary per occurrence when only the names changed."""
        if not self.renamed:
            return self.templates
        return tuple(dict(row, call_id=name) for row, (name, _) in
                     zip(self.templates, self.counts, strict=True))

    def bind_copy_wave(self, calls, tail, *, same_body=False, names=None):
        """Recheck all current sinks against positions in the compiled body."""
        if len(calls) != len(self.templates):
            return None
        lanes = {}
        for i, call in enumerate(tail, len(calls) - len(tail)):
            row = self.templates[i]
            if (call.pool_name != row["pool_name"] or call.rank != row["rank"]
                    or call.resource != row["resource"]):
                return None
            key = id(call.kernel_spec), call.pool_name, call.rank, call.resource
            if key not in lanes:
                lanes[key] = call_reserved_resource_ids(call)
            if lanes[key] != row["reserved_resource_ids"]:
                return None
            parents = self.schedule.dependency_slots[i]
            dependencies = call.dependencies
            if len(dependencies) != len(parents):
                return None
            if len(parents) == 1:
                if type(dependencies[0]) is not str or calls[parents[0]].call_id != dependencies[0]:
                    return None
            else:
                for parent, name in zip(parents, dependencies, strict=True):
                    if type(name) is not str or calls[parent].call_id != name:
                        return None
        if same_body:
            size = len(calls) - len(tail)
            keys = self.schedule.logical_keys[:size] + tuple((c.call_id, -1) for c in tail)
            counts = self.counts[:size] + tuple((c.call_id, 1) for c in tail)
            return self._replace(schedule=self.schedule._replace(logical_keys=keys), counts=counts, renamed=True)
        if names is None:
            names = tuple(map(attrgetter("call_id"), calls))
        schedule = self.schedule._replace(logical_keys=tuple(zip(names, repeat(-1))))
        return self._replace(schedule=schedule, counts=tuple(zip(names, repeat(1))), renamed=True)


def _rank_activity_slots(fields, resources):
    """Prove a lane covers exactly the compute calls of one rank."""
    compute, host_dma = defaultdict(list), []
    for slot, row in enumerate(fields):
        if row["resource"] == "compute":
            compute[row["rank"]].append(slot)
        elif row["resource"] in ("pcie", "nvlink_c2c"):
            host_dma.append(slot)
    indices = {slots: index for index, (_, slots) in enumerate(resources)}
    lanes = []
    for rank, positions in compute.items():
        slots = tuple(positions)
        if slots not in indices:
            return None
        lanes.append((rank, indices[slots]))
    return tuple(lanes), tuple(host_dma)


def _interval_ports(fields):
    """Keep each occurrence's fixed fields independent of the layout dictionaries."""
    return tuple(map(itemgetter("pool_name", "rank", "resource", "reserved_resource_ids"), fields))


def _kv_copy_wave(tail):
    return all(type(c.call_id) is str and type(c.pool_name) is str
               and type(c.rank) is int and type(c.resource) is str
               and type(c.kernel_spec) is KernelSpec and c.kernel_spec.kind is KernelType.KV_OFFLOAD
               and type(c.kernel_spec.transfer) is PhysicalTransferConfig for c in tail)


def _bound_namespace(plan):
    """Trace a checked spec binding back to the exact renamed call order."""
    if (type(plan) is not PhysicalKernelPlan or "_renamed_schedule" not in vars(plan)
            or "_bound_spec_projection" not in vars(plan) or plan.block_repeats
            or plan.memory_context is not None):
        return None
    binding = _bound_kernel_spec_projection(plan)
    if binding is None:
        return None
    template, _ = binding
    token = _device_structure_token(template)
    # Binding preserves lanes, order and transfer topology. A changed variant
    # gets a new structure token and must pass through the normal compiler.
    if (token is None or "_schedule_structure_token" not in vars(plan)
            or token is not plan._schedule_structure_token
            or plan.topological_order() is not plan._topological_calls):
        return None
    original = _renamed_device_token(template, template.topological_order())
    return None if original is None else (original, token)


def _deployed_copy_body(plan, paths, tail):
    """Match every installed path before extending an existing device layout."""
    origin, _, positions, rows, _, suffix_size = plan._deployment_order
    key = ("deployed_device", origin, 0)
    if key not in _SUMMARY_SCHEDULE_PLANS or plan._transfer_positions() != positions:
        return None
    prior, _, body = _SUMMARY_SCHEDULE_PLANS[key]
    size = len(body.counts)
    if (size + suffix_size != len(rows) or len(paths) != len(prior) + suffix_size
            or paths[:-suffix_size] != prior):
        return None
    # No incoming exclusive lane cursor is needed for shared reservations.
    # Also require the same suffix in insertion and topological order.
    for i, (call, path) in enumerate(zip(tail, paths[-suffix_size:], strict=True), size):
        if rows[i] is not call or path[0] != i or not path[-1]:
            return None
    return body


def _deployed_device_layout(plan, calls, bandwidth_services):
    """Share only ordered lanes whose deployed endpoints still agree."""
    origin, current, positions, rows, ordered, suffix_size = plan._deployment_order
    if (rows is not plan.calls or ordered is not calls or calls is not plan.topological_order()
            or plan.block_repeats or plan.memory_context is not None
            or _BYPASS_REUSE.get() or not _original_resource_resolver()):
        return None
    tail = calls[-suffix_size:] if suffix_size else ()
    if tail and not _kv_copy_wave(tail):
        return None
    # A different placement can split a collective or install new uplinks.
    # Even on identical ports a new price may switch an exclusive reservation
    # to shared service. Never retain the demand, payload or calendar state.
    paths = tuple((i, c.pool_name, c.rank, c.resource, call_reserved_resource_ids(c),
                   c.call_id in bandwidth_services) for i in positions for c in (rows[i],))
    if bandwidth_services and sum(row[-1] for row in paths) != len(bandwidth_services):
        return None
    key = ("deployed_device", origin, 1 if tail else 0)
    if current is None and not tail:
        # A repeated public issuance can preserve the exact ordered IDs.
        # Only the checked name tuple survives. Paths still match below.
        current = plan._issued_call_ids(calls)
    if key in _SUMMARY_SCHEDULE_PLANS:
        prior, previous, layout = _SUMMARY_SCHEDULE_PLANS[key]
        if tail and len(layout.counts) != len(calls):
            # Alternating writes should keep both orders without retaining
            # a full copy of the body for every distinct suffix length.
            other = ("deployed_device", origin, 2)
            saved = (prior, previous, layout)
            if other in _SUMMARY_SCHEDULE_PLANS:
                prior, previous, layout = _SUMMARY_SCHEDULE_PLANS[other]
            _cache_put(_SUMMARY_SCHEDULE_PLANS, _SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT, other, saved)
        if prior == paths:
            if not tail and current is not None and current is previous:
                timeline_decision(True, "device_layout")
                return layout
            # Equal path counts cannot prove equal model dependencies.
            # Recheck every sink against the ordered producers of this step.
            layout = layout.bind_copy_wave(calls, tail, names=plan._issued_call_ids(calls))
            if layout is not None:
                timeline_decision(True, "kv_wave" if tail else "renamed_layout")
                _cache_put(_SUMMARY_SCHEDULE_PLANS, _SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT,
                           key, (paths, current, layout))
                return layout
    body = _deployed_copy_body(plan, paths, tail) if tail else None
    if body is None:
        schedule = _expanded_device_schedule(plan, calls)
    else:
        names = plan._issued_call_ids(calls)
        if names is None:
            names = tuple(map(attrgetter("call_id"), calls))
        schedule = _compile_device_order(tail, names, (row[4] for row in paths[-suffix_size:]), body=body)
        timeline_decision(True, "deployed_body")
    layout = _compile_device_layout(calls, schedule, bandwidth_services, body=body)
    layout = _index_device_layout(layout, bandwidth_services, body=body)
    _cache_put(_SUMMARY_SCHEDULE_PLANS, _SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT, key, (paths, current, layout))
    return layout


def _extend_activity_index(layout, body):
    """Relocate unchanged compute lanes after inserting shared transfer ports."""
    if (not body.fixed_activity or body.ports is None or body.rank_activity is None
            or not body.rank_activity[0]):
        return None
    compute, pcie = body.rank_activity
    start = len(body.ports)
    suffix = layout.templates[start:]
    if any(row["resource"] == "compute" for row in suffix):
        return None
    # The sorted resource numbers can move. Merging the suffix retains
    # the original slot tuple only for lanes untouched by every new copy.
    positions = {id(slots): i for i, (_, slots) in enumerate(layout.resources)}
    lanes = []
    for rank, index in compute:
        slots = body.resources[index][1]
        if id(slots) not in positions:
            return None
        lanes.append((rank, positions[id(slots)]))
    pcie += tuple(i for i, row in enumerate(suffix, start) if row["resource"] in ("pcie", "nvlink_c2c"))
    return (tuple(lanes), pcie), body.ports + _interval_ports(suffix)


def _index_device_layout(layout, bandwidth_services=(), *, body=None):
    # A single pool can use the resource union. KV completion can read
    # its suffix from the same ordered endpoints as the report.
    if len(layout.pools) != 1:
        return layout
    # _deployed_copy_body proved the same service roles on every existing
    # transfer and a wholly shared suffix. Retain each compute-name lookup
    # when hashing or comparing the current names could execute user code.
    extension = None
    if (body is not None and type(bandwidth_services) is dict
            and all(map(is_, map(type, bandwidth_services), repeat(str)))
            and all(map(is_, map(type, map(itemgetter(0), layout.counts)), repeat(str)))):
        extension = _extend_activity_index(layout, body)
    activity = layout.rank_activity
    if extension is not None:
        activity, ports = extension
    elif bandwidth_services:
        # Only a deployed layout can defer shared transfers. Require an
        # exclusive lane for every rank before using its compute summary.
        activity = _rank_activity_slots(layout.templates, layout.resources)
        if (activity is None or not activity[0] or any(row["resource"] == "compute"
                and name in bandwidth_services for row, (name, _) in zip(layout.templates, layout.counts, strict=True))):
            return layout
    if activity is None:
        return layout
    if extension is None:
        ports = _interval_ports(layout.templates)
        fixed = all(type(rank) is int and type(resource) is str for _, rank, resource, _ in ports)
    else:
        # _kv_copy_wave already checked the appended ranks and resources.
        fixed = True
    return layout._replace(rank_activity=activity, ports=ports, fixed_activity=fixed)


def _device_layout(plan, calls, bandwidth_services=None):
    if type(plan) is PhysicalKernelPlan and "_deployment_order" in vars(plan):
        deployed = _deployed_device_layout(plan, calls, bandwidth_services or ())
        if deployed is not None:
            return deployed
    if bandwidth_services:
        # Port demand belongs to this prediction. A transfer sharing capacity
        # must neither wait on nor replace an exclusive predecessor. Only
        # the underlying physical order can be shared with another binding.
        return _compile_device_layout(calls, _expanded_device_schedule(plan, calls), bandwidth_services)
    extension = plan.terminal_extension(calls) if type(plan) is PhysicalKernelPlan else None
    body, tail = (plan, ()) if extension is None else extension
    terminal_key = rebound_key = None
    # Spec binding retains a renamed body's positions. Length only picks
    # a candidate. Recheck every physical KV link and ordered dependency.
    namespace = _bound_namespace(body)
    if namespace is not None and (_kv_copy_wave(tail) if tail else calls is body._topological_calls):
        original, current = namespace
        rebound_key = ("bound_device", original, len(tail))
        if rebound_key in _SUMMARY_SCHEDULE_PLANS:
            previous, layout = _SUMMARY_SCHEDULE_PLANS[rebound_key]
            if not tail and previous is current:
                timeline_decision(True, "device_layout")
                return layout
            bound = layout.bind_copy_wave(calls, tail, same_body=previous is current)
            if bound is not None:
                if previous is not current:
                    _cache_put(_SUMMARY_SCHEDULE_PLANS, _SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT,
                               rebound_key, (current, bound))
                    timeline_decision(True, "kv_wave" if tail else "renamed_layout")
                else:
                    timeline_decision(True, "terminal_layout")
                return bound
    elif extension is not None:
        token = _device_structure_token(body)
        if token is not None:
            # Terminal edges only refer to the bound body. Payload, release
            # and external event IDs vary even when all these slots match.
            terminal_key = ("terminal_device", token, tuple((
                c.dependencies, c.pool_name, c.rank, c.resource,
                c.kernel_spec.transfer is not None, call_reserved_resource_ids(c)) for c in tail))
            if terminal_key in _SUMMARY_SCHEDULE_PLANS:
                layout = _SUMMARY_SCHEDULE_PLANS[terminal_key]
                size = len(body.calls)
                fields = tuple(dict(layout.interval_fields[i], call_id=c.call_id)
                               for i, c in enumerate(tail, size))
                schedule = layout.schedule._replace(logical_keys=(
                    layout.schedule.logical_keys[:size] + tuple((c.call_id, -1) for c in tail)))
                timeline_decision(True, "terminal_layout")
                return layout._replace(schedule=schedule, templates=layout.interval_fields[:size] + fields,
                    counts=layout.counts[:size] + tuple((c.call_id, 1) for c in tail))
    elif type(plan) is PhysicalKernelPlan and "_terminal_device_wave" in vars(plan):
        token, rows, order, tail = plan._terminal_device_wave
        if (rows is plan.calls and order is calls is plan.topological_order()
                and not plan.block_repeats and plan.memory_context is None
                and not _BYPASS_REUSE.get() and _original_resource_resolver()
                and _kv_copy_wave(tail)):
            # One candidate per body. The source proves the prefix order,
            # never the new lanes, dependencies, names or prices.
            terminal_key = ("kv_wave", token)
            if terminal_key in _SUMMARY_SCHEDULE_PLANS:
                bound = _SUMMARY_SCHEDULE_PLANS[terminal_key].bind_copy_wave(
                    calls, tail, names=plan._issued_call_ids(calls))
                if bound is not None:
                    timeline_decision(True, "kv_wave")
                    return bound
    schedule = _expanded_device_schedule(plan, calls)
    # Renaming creates a fresh schedule but preserves its ordered physical
    # lanes and dependency slots. Never retain a previous interval's time.
    token = _renamed_device_token(plan, calls)
    key = ("renamed_layout", token) if token is not None else ("device_layout", id(schedule))
    if key in _SUMMARY_SCHEDULE_PLANS:
        stored = _SUMMARY_SCHEDULE_PLANS[key]
        if stored.schedule is schedule:
            timeline_decision(True, "device_layout")
            return stored
        if token is not None:
            timeline_decision(True, "renamed_layout")
            if schedule.logical_keys == stored.schedule.logical_keys:
                return stored
            # Defer copying the static fields until the current time endpoints
            # are available. The occurrence counts already carry each live ID.
            counts = tuple(zip(map(itemgetter(0), schedule.logical_keys), repeat(1)))
            return stored._replace(schedule=schedule, counts=counts, renamed=True)
    layout = _compile_device_layout(calls, schedule)
    if (terminal_key is not None or rebound_key is not None or token is not None
            or _device_structure_token(plan) is not None):
        layout = _index_device_layout(layout)
        if terminal_key is not None:
            key, value = terminal_key, layout
        elif rebound_key is not None:
            key, value = rebound_key, (current, layout)
        else:
            value = layout
        _cache_put(_SUMMARY_SCHEDULE_PLANS, _SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT, key, value)
    return layout


def _compile_device_layout(calls, schedule, bandwidth_services=(), *, body=None):
    # Only entirely shared suffixes can start without the exclusive lane cursors.
    start = 0 if body is None else len(body.counts)
    last = [-1] * schedule.resource_count
    pools, resources = defaultdict(list), defaultdict(list)
    predecessors, fields, counts = [], [], []
    rows = zip(calls[start:], schedule.resource_ids_by_call[start:], strict=True)
    for slot, (call, ids) in enumerate(rows, start):
        counts.append((call.call_id, 1))
        fields.append({"call_id": call.call_id, "pool_name": call.pool_name, "rank": call.rank,
                       "resource": call.resource, "reserved_resource_ids": ids, "bandwidth_segments": ()})
        pools[call.pool_name].append(slot)
        lanes = () if call.call_id in bandwidth_services else schedule.resource_slots[slot]
        for name in ids:
            resources[name].append(slot)
        # The detailed scheduler gives data dependencies priority, then the
        # earliest topological position. A cause shared by two lanes or by a
        # dependency and a lane is still one predecessor.
        dependencies = schedule.dependency_slots[slot]
        if len(lanes) == 1:
            lane = lanes[0]
            prior = last[lane]
            last[lane] = slot
            if len(dependencies) > 1:
                dependencies = tuple(sorted(set(dependencies)))
            predecessors.append(dependencies if prior < 0 or prior in dependencies
                                else dependencies + (prior,))
        else:
            parents = set(dependencies)
            previous = {last[lane] for lane in lanes if last[lane] >= 0}
            predecessors.append(tuple(sorted(parents) + sorted(previous - parents)))
            for lane in lanes:
                last[lane] = slot
    def ordered(mapping, prefix=()):
        merged = dict(prefix)
        for name, values in mapping.items():
            merged[name] = (merged[name] if name in merged else ()) + tuple(values)
        return tuple(sorted(merged.items()))
    if body is not None:
        return _DeviceLayout(schedule, body.predecessors + tuple(predecessors), ordered(pools, body.pools),
            ordered(resources, body.resources), tuple(zip(map(itemgetter(0), schedule.logical_keys), repeat(1))),
            body.templates + tuple(fields), None, renamed=True)
    resources = ordered(resources)
    # Standalone streaming plans need the real progress of each copy.
    activity = None if bandwidth_services else _rank_activity_slots(fields, resources)
    return _DeviceLayout(schedule, tuple(predecessors), ordered(pools), resources,
                         tuple(counts), tuple(fields), activity)


def _device_activity(groups, intervals, *, resource_activity=None, shared=(), distinct=None):
    times = intervals.times if type(intervals) is _DeviceIntervals else None
    absolute = type(times) is _DeviceClocks
    if times is not None and resource_activity is None:
        if absolute:
            starts, finishes, origin = times
        else:
            starts, finishes = times[::2], times[1::2]
    for name, slots in groups:
        if distinct is not None:
            # Preserve the current activity order and validate each lane.
            # Shared lanes sort the same endpoints differently.
            key = slots, name in shared
            if key in distinct:
                yield ExecutionActivity(name, len(slots), distinct[key].intervals)
                continue
        merged = []
        if resource_activity is None and name not in shared and times is not None:
            start, end = starts[slots[0]], finishes[slots[0]]
            for slot in slots:
                left = starts[slot]
                # A gap can disappear when subtracting the origin.
                if left > end and (not absolute or left - origin > end - origin):
                    merged.append((start - origin, end - origin) if absolute else (start, end))
                    start = left
                end = finishes[slot]
            if absolute:
                start, end = start - origin, end - origin
        elif resource_activity is None and name not in shared:
            first = intervals[slots[0]]
            start, end = first.start_time_s, first.end_time_s
            for slot in slots:
                item = intervals[slot]
                if item.start_time_s > end:
                    merged.append((start, end))
                    start = item.start_time_s
                end = item.end_time_s
        else:
            # On a shared port later submissions can finish earlier. Merge
            # those spans in time order. Each call still occupies at least
            # one resource, so their union covers a single pool exactly.
            if resource_activity is not None and len(groups) == 1:
                spans = sorted(span for lane in resource_activity for span in lane.intervals)
            elif absolute:
                spans = sorted((times.starts[i] - times.origin, times.ends[i] - times.origin) for i in slots)
            elif times is not None:
                spans = sorted((times[2 * i], times[2 * i + 1]) for i in slots)
            else:
                spans = sorted((intervals[i].start_time_s, intervals[i].end_time_s) for i in slots)
            start, end = spans[0]
            for left, right in spans:
                if left > end:
                    merged.append((start, end))
                    start, end = left, right
                elif right > end:
                    end = right
        merged.append((start, end))
        activity = ExecutionActivity(name, len(slots), tuple(merged))
        if distinct is not None:
            distinct[key] = activity
        yield activity


def _device_resource_activity(layout, intervals, shared):
    """In one pool coincident lanes contribute the same span to the union."""
    distinct = None
    if (type(intervals) is _DeviceIntervals and type(intervals.times) is _DeviceClocks
            and len(layout.pools) == 1 and not _BYPASS_REUSE.get()
            and all(type(name) is str for name in shared)
            and all(type(name) is str and type(slots) is tuple for name, slots in layout.resources)):
        distinct = {}
    resources = tuple(_device_activity(layout.resources, intervals, shared=shared, distinct=distinct))
    return resources, resources if distinct is None else distinct.values()


def _stream_reservations(layout, calendar, bandwidth, origin, progress_by_slot):
    """The native loop calls reserve once per transfer in expanded slot order."""
    schedule = layout.schedule
    slots = compress(schedule.call_index, schedule.is_transfer)

    def reserve(resources, ready, duration):
        slot = next(slots)
        name = layout.counts[slot][0]
        if name not in bandwidth:
            return calendar.reserve_many(resources, ready, duration)
        services, volume = bandwidth[name]
        start, end, progress = calendar.reserve_bandwidth(services, ready)
        progress_by_slot[slot] = tuple((a - origin, b - origin, fraction * volume)
                                       for a, b, fraction in progress)
        return start, end

    return reserve


def _device_intervals(layout, predictions, origin, floor, calendar, bandwidth=None, delays=None):
    """Keep the same ordered bookings in the Python and native loops."""
    from .timeline_native import interval_helper
    schedule = layout.schedule
    native = interval_helper()
    deferred = bool(layout.ports) and not _BYPASS_REUSE.get()
    if (not delays and native is not None and type(predictions) is dict
            and (calendar is None or type(calendar) is ExecutionResourceCalendar)
            and (not bandwidth or (deferred and calendar is not None))):
        progress_by_slot = None
        lanes = layout.resources
        if bandwidth:
            # Only exclusive lanes have monotonically increasing finish times.
            # The native loop still visits every call and traces all parents.
            shared = {name for services, _ in bandwidth.values() for name in services}
            lanes = tuple(row for row in layout.resources if row[0] not in shared)
            progress_by_slot = {}
            reserve = _stream_reservations(layout, calendar, bandwidth, origin, progress_by_slot)
        else:
            reserve = None if calendar is None else calendar.reserve_many
        intervals, ends, waits, summary = native(
            layout.predecessors, layout.templates, schedule.is_transfer, lanes,
            predictions, None if deferred else object.__new__, ExecutionInterval,
            reserve, origin, floor, layout.counts if layout.renamed else None)
        if deferred:
            intervals = _DeviceIntervals(layout.counts, layout.ports, intervals, progress_by_slot)
            if summary is None and not bandwidth:
                intervals = intervals.expand()
        if bandwidth and summary is not None:
            elapsed, chain, unique, spans = summary
            by_name = {name: row for (name, _), row in zip(lanes, spans, strict=True)}
            streams = tuple(row for row in layout.resources if row[0] in shared)
            for activity in _device_activity(streams, intervals, shared=shared):
                by_name[activity.activity_id] = activity.intervals
            summary = elapsed, chain, unique, tuple(by_name[name] for name, _ in layout.resources)
        return intervals, ends, waits, summary
    ends = []
    intervals = []
    finish, emit = ends.append, intervals.append
    absolute = type(origin) is float
    progress_by_slot = {} if deferred and bandwidth else None
    waits = {}
    # With a float floor and float endpoints so far, each predecessor
    # maximum is already a float. A non-float end closes this path once.
    direct = deferred and absolute and type(floor) is float
    # A normal issuance inserts prices in call order. Check each identity
    # as it arrives, since coverage alone allows a permuted price table.
    prices = (predictions.items() if type(predictions) is dict and len(predictions) == len(layout.counts)
              else repeat((None, None), len(layout.counts)))
    for parents, (name, _), transfer, (price_name, price) in zip(
            layout.predecessors, layout.counts, schedule.is_transfer, prices, strict=True):
        ready = floor
        incoming = delays[len(ends)] if delays and len(ends) in delays else None
        for parent in parents:
            end = ends[parent]
            if incoming and parent in incoming:
                end += incoming[parent]
            if end > ready:
                ready = end
        duration = (price if price_name is name else predictions[name]).t_total_s
        if transfer and calendar is not None:
            segments = ()
            i = len(ends)
            if bandwidth and name in bandwidth:
                services, volume = bandwidth[name]
                start, end, progress = calendar.reserve_bandwidth(services, ready)
                segments = tuple((a - origin, b - origin, fraction * volume)
                                 for a, b, fraction in progress)
                if deferred:
                    progress_by_slot[i] = segments
            else:
                start, end = calendar.reserve_many(layout.templates[i]["reserved_resource_ids"], ready, duration)
            if start - ready > 1e-15:
                waits[i] = start - ready
        else:
            end = ready + duration
            if direct and type(end) is float:
                finish(end)
                emit(ready)
                continue
            start, segments = ready, ()
        finish(end)
        if deferred:
            if absolute:
                if type(start) is float and type(end) is float:
                    emit(start)
                    continue
                # Preserve eager subtraction for non-builtin numbers without
                # replaying any reservation. Only prior calls have starts.
                intervals = [value - origin for pair in zip(intervals, ends[:-1], strict=True) for value in pair]
                emit = intervals.append
                absolute = direct = False
            emit(start - origin)
            emit(end - origin)
            continue
        # Every resource tuple passed the same interval validation when
        # this immutable layout was compiled. Bind the two actual endpoints.
        interval = object.__new__(ExecutionInterval)
        fields = layout.templates[len(intervals)].copy()
        if layout.renamed:
            fields["call_id"] = name
        fields["start_time_s"] = start - origin
        fields["end_time_s"] = end - origin
        fields["bandwidth_segments"] = segments
        object.__setattr__(interval, "__dict__", fields)
        intervals.append(interval)
    if deferred:
        if absolute:
            # Keep the very same endpoints for tracing and later reads.
            ends = tuple(ends)
            times = _DeviceClocks(tuple(intervals), ends, origin)
        else:
            times = tuple(intervals)
        intervals = _DeviceIntervals(layout.counts, layout.ports, times, progress_by_slot)
    return intervals, ends, waits, None


def _device_chain(layout, ends, origin, shared=(), delays=None):
    # Only exclusive lanes guarantee nondecreasing endpoints. A shared
    # stream can finish before a prior submission using the same fabric.
    elapsed = (max(ends) if shared else max(ends[slots[-1]] for _, slots in layout.resources)) - origin
    terminals = set()
    for name, slots in layout.resources:
        for i in reversed(slots):
            if not math.isclose(ends[i] - origin, elapsed, rel_tol=1e-12, abs_tol=1e-15):
                if name in shared:
                    continue
                break
            terminals.add(i)
    slot = min(terminals)
    unique = len(terminals) == 1
    chain = []
    while True:
        chain.append(slot)
        candidates = layout.predecessors[slot]
        if not candidates:
            break
        arrivals = ends
        if delays and slot in delays:
            incoming = delays[slot]
            arrivals = {i: ends[i] + incoming[i] if i in incoming else ends[i] for i in candidates}
        # Most calls wait on one edge or on a data edge and a lane.
        # For two clocks the earlier one ties the maximum exactly when
        # they are close. Keep the first cause even if it is slightly earlier.
        first = candidates[0]
        left = arrivals[first]
        if type(left) is float and math.isfinite(left):
            if len(candidates) == 1:
                slot = first
                continue
            if len(candidates) == 2:
                second = candidates[1]
                right = arrivals[second]
                if type(right) is float and math.isfinite(right):
                    tied = math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-15)
                    unique &= not tied
                    slot = first if tied or left > right else second
                    continue
        # Determine the exact maximum first. Closeness is not transitive.
        # Only the first matching cause and whether a second exists matter.
        ready = max(map(arrivals.__getitem__, candidates))
        slot = None
        for i in candidates:
            if math.isclose(arrivals[i], ready, rel_tol=1e-12, abs_tol=1e-15):
                if slot is not None:
                    unique = False
                    break
                slot = i
                if not unique:
                    break
        if slot is None:
            raise IndexError("critical path has no matching predecessor")
    return elapsed, chain, unique


def _expanded_device_timeline(layout, predictions, origin, device_floor, calendar, bandwidth=None, delays=None):
    """Evaluate the expanded DAG once, then trace back only the critical chain."""
    intervals, ends, waits, summary = _device_intervals(
        layout, predictions, origin, max(origin, device_floor), calendar, bandwidth, delays)
    if summary is None:
        shared = {name for services, _ in bandwidth.values() for name in services} if bandwidth else ()
        elapsed, chain, unique = _device_chain(layout, ends, origin, shared, delays)
        resources, pool_lanes = _device_resource_activity(layout, intervals, shared)
    else:
        elapsed, chain, unique, spans = summary
        resources = tuple(ExecutionActivity(name, len(slots), row)
                          for (name, slots), row in zip(layout.resources, spans, strict=True))
        pool_lanes = resources
    indexed = type(intervals) is _DeviceIntervals
    if indexed:
        counts, times = intervals.counts, intervals.times
        absolute = type(times) is _DeviceClocks
        if absolute:
            starts, finishes, _ = times
    # Keep the path order and the exact endpoint subtraction. Format the
    # fixed prefix once per group after accumulating its contributions.
    by_group = defaultdict(float)
    wait = None
    for i in reversed(chain):
        if i in waits:
            wait = (0. if wait is None else wait) + waits[i]
        if indexed:
            call_id = counts[i][0]
        else:
            interval = intervals[i]
            call_id = interval.call_id
        group = predictions[call_id].bottleneck_group
        if type(group) is not str:
            group = str.__str__(f"{group}")
        if indexed and absolute:
            length = (finishes[i] - origin) - (starts[i] - origin)
        elif indexed:
            pos = 2 * i
            length = times[pos + 1] - times[pos]
        else:
            length = interval.end_time_s - interval.start_time_s
        by_group[group] = by_group[group] + length
    contributions = {f"kernel:{group}": value for group, value in by_group.items()}
    if delays:
        contributions["propagation"] = sum(delays[child][parent] for child, parent in zip(chain, chain[1:])
                                            if child in delays and parent in delays[child])
    if wait is not None:
        contributions["shared_transfer_resource_wait"] = wait
    timeline = ExecutionTimeline(intervals if indexed else tuple(intervals), elapsed,
        pool_activity=tuple(_device_activity(layout.pools, intervals, resource_activity=pool_lanes)),
        reserved_resource_activity=resources,
        call_occurrence_counts=layout.counts, critical_path_contributions=tuple(sorted(contributions.items())),
        critical_call_count=len(chain), critical_path_unique=unique, predicted_device_time_s=elapsed,
        origin_time_s=origin)
    # The compact PCIe report only consumes endpoints. If a stream pauses
    # the report must instead read each progress segment of this execution.
    complete = not bandwidth or (indexed and intervals.segments is not None
                                  and len(intervals.segments) == len(bandwidth)
                                  and all(len(spans) == 1 for spans in intervals.segments.values()))
    if layout.rank_activity is not None and complete and not _BYPASS_REUSE.get():
        # Only the slot mapping is static. Read this execution's intervals
        # and merged lane activity, including any renamed terminal copies.
        object.__setattr__(timeline, "_rank_activity_slots", layout.rank_activity)
    return timeline


def _summary_schedule_plan(
    context,
    norm_call_ids,
    resource_ids_by_call,
    transfer_by_norm_call,
    norm_repeats,
):
    """Resolve the structure-only summary schedule into dense indices."""

    call_index_by_id = {
        call_id: index for index, call_id in enumerate(norm_call_ids)}
    resource_slots_by_call, resource_count, resource_ids_by_call = _resource_slots(resource_ids_by_call)

    repeat_position_by_call = {}
    repeat_count_by_call = {}
    digest_index_by_call = {}
    digest_groups = []
    digest_count = 0
    for position, (repeat_call_ids, repeat_count) in enumerate(norm_repeats):
        group = []
        for call_id in repeat_call_ids:
            repeat_position_by_call[call_id] = position
            repeat_count_by_call[call_id] = repeat_count
            digest_index_by_call[call_id] = digest_count
            group.append(digest_count)
            digest_count += 1
        digest_groups.append(tuple(group))

    slot_by_logical_key = {}
    call_index = []
    dependency_slots = []
    resource_slots = []
    is_transfer = []
    repeat_slot = []
    repeat_first = []
    repeat_last = []
    digest_slot = []
    logical_keys = []
    occurrence_counts = [0] * len(norm_call_ids)
    for slot, entry in enumerate(context.logical_schedule):
        logical_key, dependency_keys, _position, _successors = entry
        call_id, occurrence_index = logical_key
        index = call_index_by_id[call_id]
        slots = []
        for dependency_key in dependency_keys:
            if dependency_key not in slot_by_logical_key:
                raise ValueError(
                    "logical kernel occurrence has unscheduled dependencies: "
                    f"{(dependency_key,)!r}")
            slots.append(slot_by_logical_key[dependency_key])
        slot_by_logical_key[logical_key] = slot
        call_index.append(index)
        dependency_slots.append(tuple(slots))
        resource_slots.append(resource_slots_by_call[index])
        is_transfer.append(transfer_by_norm_call[call_id])
        logical_keys.append(logical_key)
        occurrence_counts[index] += 1
        if occurrence_index < 0:
            repeat_slot.append(-1)
            repeat_first.append(False)
            repeat_last.append(False)
            digest_slot.append(-1)
            continue
        repeat_slot.append(repeat_position_by_call[call_id])
        repeat_first.append(occurrence_index == 0)
        repeat_last.append(
            occurrence_index == repeat_count_by_call[call_id] - 1)
        digest_slot.append(digest_index_by_call[call_id])
    return _SummarySchedulePlan(
        occurrence_count=len(call_index),
        call_index=tuple(call_index),
        dependency_slots=tuple(dependency_slots),
        resource_slots=tuple(resource_slots),
        resource_ids_by_call=resource_ids_by_call,
        resource_count=resource_count,
        is_transfer=tuple(is_transfer),
        occurrence_counts=tuple(occurrence_counts),
        repeat_slot=tuple(repeat_slot),
        repeat_first=tuple(repeat_first),
        repeat_last=tuple(repeat_last),
        digest_slot=tuple(digest_slot),
        digest_groups=tuple(digest_groups),
        digest_count=digest_count,
        logical_keys=tuple(logical_keys),
    )


def _cached_summary_schedule_plan(
    structure_key,
    context,
    norm_call_ids,
    resource_ids_by_call,
    transfer_by_norm_call,
    norm_repeats,
):
    """Reuse the dense summary schedule for one plan structure."""

    cached = (
        _SUMMARY_SCHEDULE_PLANS[structure_key]
        if structure_key in _SUMMARY_SCHEDULE_PLANS else None)
    if cached is not None:
        _SUMMARY_SCHEDULE_PLANS.move_to_end(structure_key)
        return cached
    schedule_plan = _summary_schedule_plan(
        context,
        norm_call_ids,
        resource_ids_by_call,
        transfer_by_norm_call,
        norm_repeats,
    )
    _cache_put(
        _SUMMARY_SCHEDULE_PLANS,
        _SUMMARY_SCHEDULE_PLAN_CACHE_LIMIT,
        structure_key,
        schedule_plan,
    )
    return schedule_plan


class _StaticHostTimeline(NamedTuple):
    """Host launch timeline of a plan structure that no device state gates."""

    ready_time_s: tuple
    launch_cpu_time_s: float
    launch_critical_path_s: float
    eager_dispatch_count: int
    graph_replay_count: int
    launch_kinds: tuple


def _static_host_timeline(
    schedule_plan,
    host_lane_program,
    hardware_by_call_index,
    eager_service_s_by_hardware,
    graph_replay_service_s_by_hardware,
):
    """Resolve the Host launch timeline when no replay waits on the device.

    Every Host service time is a constant of the launch profile or of the
    structure-only prepare mapping, and each lane simply queues them in
    schedule order.  The Host timeline of such a structure is therefore the
    same on every step, and only its per-occurrence completion enters the
    device recurrence.  ``None`` means a segment synchronizes on the device
    before replay, which couples the two and keeps the per-step walk.
    """

    host_ready_by_lane = {}
    host_service_by_lane = {}
    graph_ready_by_identity = {}
    launch_cpu_time_s = 0.0
    eager_dispatch_count = 0
    graph_replay_count = 0
    launch_kinds = set()
    ready_time_s = []
    for slot, logical_key in enumerate(schedule_plan.logical_keys):
        hardware_id = hardware_by_call_index[schedule_plan.call_index[slot]]
        host_ends = []
        for lane, segment, service_times in host_lane_program[logical_key]:
            if service_times is not None:
                if service_times.entry_offset_s:
                    if lane in host_ready_by_lane:
                        raise ValueError("TP8 worker arrival must precede the first host service on its lane")
                    # The late worker has not yet started. Its idle interval
                    # gates this lane but consumes no worker CPU service.
                    host_ready_by_lane[lane] = host_service_by_lane[lane] = service_times.entry_offset_s
                for service_s, extra_enqueues in service_times.service_entries(eager_service_s_by_hardware[hardware_id]):
                    if extra_enqueues:
                        eager_dispatch_count += extra_enqueues
                        launch_kinds.add("eager")
                    host_start_s = (
                        host_ready_by_lane[lane]
                        if lane in host_ready_by_lane else 0.0)
                    host_end_s = host_start_s + service_s
                    host_ready_by_lane[lane] = host_end_s
                    host_service_by_lane[lane] = (
                        host_service_by_lane[lane] + service_s
                        if lane in host_service_by_lane else service_s)
                    launch_cpu_time_s += service_s
                launch_kinds.add("runtime_prepare")
                if service_times.graph_task_update:
                    host_ends.append(host_ready_by_lane[lane])
            if segment is None:
                service_s = (0.0 if service_times is not None and service_times.replaces_eager_enqueue
                             else eager_service_s_by_hardware[hardware_id])
                host_start_s = (
                    host_ready_by_lane[lane]
                    if lane in host_ready_by_lane else 0.0)
                host_end_s = host_start_s + service_s
                host_ready_by_lane[lane] = host_end_s
                host_service_by_lane[lane] = (
                    host_service_by_lane[lane] + service_s
                    if lane in host_service_by_lane else service_s)
                launch_cpu_time_s += service_s
                eager_dispatch_count += 1
                host_ends.append(host_end_s)
                launch_kinds.add("eager")
                continue
            if segment.sync_before_replay:
                return None
            identity = (lane[0], lane[1], segment.segment_id)
            if identity in graph_ready_by_identity:
                graph_end_s = graph_ready_by_identity[identity]
            else:
                service_s = graph_replay_service_s_by_hardware[hardware_id]
                host_start_s = (
                    host_ready_by_lane[lane]
                    if lane in host_ready_by_lane else 0.0)
                host_end_s = host_start_s + service_s
                host_ready_by_lane[lane] = host_end_s
                host_service_by_lane[lane] = (
                    host_service_by_lane[lane] + service_s
                    if lane in host_service_by_lane else service_s)
                graph_ready_by_identity[identity] = host_end_s
                launch_cpu_time_s += service_s
                graph_replay_count += 1
                launch_kinds.add("graph_replay")
                graph_end_s = host_end_s
            host_ends.append(graph_end_s)
        # An internal device task has no independent Host readiness constraint.
        ready_time_s.append(max(host_ends) if host_ends else 0.0)
    return _StaticHostTimeline(
        ready_time_s=tuple(ready_time_s),
        launch_cpu_time_s=launch_cpu_time_s,
        launch_critical_path_s=max(host_service_by_lane.values()),
        eager_dispatch_count=eager_dispatch_count,
        graph_replay_count=graph_replay_count,
        launch_kinds=tuple(sorted(launch_kinds)),
    )


def _cached_static_host_timeline(
    structure_key,
    schedule_plan,
    host_lane_program,
    hardware_by_call_index,
    host_launch_profiles,
    eager_service_s_by_hardware,
    graph_replay_service_s_by_hardware,
):
    """Reuse the structure-only Host launch timeline for identical inputs."""

    cache_key = (
        structure_key,
        id(host_lane_program),
        id(host_launch_profiles),
    )
    cached = (
        _STATIC_HOST_TIMELINES[cache_key]
        if cache_key in _STATIC_HOST_TIMELINES else None)
    if (cached is not None
            and cached[0] is host_lane_program
            and _same_profiles(cached[1], host_launch_profiles)):
        _STATIC_HOST_TIMELINES.move_to_end(cache_key)
        return cached[2]
    timeline = _static_host_timeline(
        schedule_plan,
        host_lane_program,
        hardware_by_call_index,
        eager_service_s_by_hardware,
        graph_replay_service_s_by_hardware,
    )
    _cache_put(
        _STATIC_HOST_TIMELINES,
        _STATIC_HOST_TIMELINE_CACHE_LIMIT,
        cache_key,
        (host_lane_program, _profile_snapshot(host_launch_profiles), timeline),
    )
    return timeline


_LAUNCH_GAP_CACHE_LIMIT = 16
_LAUNCH_GAPS: OrderedDict = _ExperimentCache()


def _cached_launch_gap_by_slot(
    structure_key,
    schedule_plan,
    graph_segment_by_lane_occurrence,
    host_lane_program,
    hardware_by_call_index,
    host_launch_profiles,
):
    """Prepare counts can change without changing any device launch boundary.

    The normalized schedule fixes lane order. Only its segment membership
    and the launch profile affect the gap tracker, independently of each
    lane's current prepare services.
    """

    cache_key = (
        structure_key,
        id(graph_segment_by_lane_occurrence),
        id(host_launch_profiles),
    )
    cached = (
        _LAUNCH_GAPS[cache_key] if cache_key in _LAUNCH_GAPS else None)
    if (cached is not None
            and cached[0] is graph_segment_by_lane_occurrence
            and _same_profiles(cached[1], host_launch_profiles)):
        _LAUNCH_GAPS.move_to_end(cache_key)
        return cached[2]
    tracker = _DeviceLaunchGapTracker(host_launch_profiles)
    by_slot = tuple(
        tracker.observe(
            hardware_by_call_index[schedule_plan.call_index[slot]],
            tuple(
                (lane, segment)
                for lane, segment, _ in host_lane_program[logical_key]),
        )
        for slot, logical_key in enumerate(schedule_plan.logical_keys)
    )
    _cache_put(
        _LAUNCH_GAPS,
        _LAUNCH_GAP_CACHE_LIMIT,
        cache_key,
        (graph_segment_by_lane_occurrence, _profile_snapshot(host_launch_profiles), by_slot),
    )
    return by_slot


def _build_summary_execution_timeline(
    plan,
    predictions,
    calls,
    origin_time_s,
    host_launch_profiles,
    runtime_graph_mode,
    host_lane_program,
    schedule_plan,
    static_host_timeline,
    hardware_by_call_index,
    eager_service_s_by_hardware,
    graph_replay_service_s_by_hardware,
    shared_resource_calendar,
    launch_gap_by_slot,
    device_floor_s,
):
    from .timeline_native import native_summary_recurrence
    result = native_summary_recurrence(
        plan, predictions, calls, origin_time_s, device_floor_s,
        host_launch_profiles, static_host_timeline, launch_gap_by_slot,
        shared_resource_calendar, schedule_plan, host_lane_program,
        hardware_by_call_index, eager_service_s_by_hardware,
        graph_replay_service_s_by_hardware)
    if result is None:
        return _build_summary_execution_timeline_python(
            plan, predictions, calls, origin_time_s,
            host_launch_profiles, runtime_graph_mode, host_lane_program,
            schedule_plan, static_host_timeline, hardware_by_call_index,
            eager_service_s_by_hardware, graph_replay_service_s_by_hardware,
            shared_resource_calendar, launch_gap_by_slot, device_floor_s)
    (duration_s, predicted_device_time_s, repeat_bounds, interval_records,
        launch_cpu_time_s, launch_critical_path_s, eager_dispatch_count,
        graph_replay_count, launch_kinds, host_wall_s) = result
    block_repeats = tuple(ExecutionBlockRepeat(
        repeat.block_id, repeat.repeat_count, repeat_bounds[position][0],
        repeat_bounds[position][1], (),
        tuple((call_id, hashlib.sha256(interval_records[digest_index]).hexdigest())
            for call_id, digest_index in zip(repeat.call_ids,
                schedule_plan.digest_groups[position])))
        for position, repeat in enumerate(plan.block_repeats))
    host_timing = host_launch_profiles is not None
    if host_timing:
        launch_kinds = set(launch_kinds)
        host_device_overlap_s = max(0.0,
            predicted_device_time_s + launch_critical_path_s - duration_s)
    else:
        launch_cpu_time_s = 0.0
        launch_critical_path_s = 0.0
        host_device_overlap_s = 0.0
        eager_dispatch_count = 0
        graph_replay_count = 0
        launch_kinds = set()
    return ExecutionTimeline(
        (), duration_s, block_repeats, (), (),
        tuple((call.call_id, count)
            for call, count in zip(calls, schedule_plan.occurrence_counts)),
        (), 0, False, predicted_device_time_s, launch_cpu_time_s,
        launch_critical_path_s, host_device_overlap_s, eager_dispatch_count,
        graph_replay_count, tuple(sorted(launch_kinds)), (), runtime_graph_mode,
        host_wall_s, origin_time_s=origin_time_s)


def _build_summary_execution_timeline_python(
    plan,
    predictions,
    calls,
    origin_time_s,
    host_launch_profiles,
    runtime_graph_mode,
    host_lane_program,
    schedule_plan,
    static_host_timeline,
    hardware_by_call_index,
    eager_service_s_by_hardware,
    graph_replay_service_s_by_hardware,
    shared_resource_calendar,
    launch_gap_by_slot,
    device_floor_s,
):
    """Schedule exactly while retaining only report-visible timing state."""

    occurrence_count = schedule_plan.occurrence_count
    call_index = schedule_plan.call_index
    dependency_slots = schedule_plan.dependency_slots
    resource_slots = schedule_plan.resource_slots
    is_transfer = schedule_plan.is_transfer
    repeat_slot = schedule_plan.repeat_slot
    repeat_first = schedule_plan.repeat_first
    repeat_last = schedule_plan.repeat_last
    digest_slot = schedule_plan.digest_slot
    logical_keys = schedule_plan.logical_keys
    durations = [
        predictions[call.call_id].t_total_s for call in calls]
    resource_end_time_s = [max(origin_time_s, device_floor_s)] * schedule_plan.resource_count
    end_by_slot = [0.0] * occurrence_count
    host_timing = host_launch_profiles is not None
    if host_timing:
        device_resource_end_time_s = (
            [max(origin_time_s, device_floor_s)] * schedule_plan.resource_count)
        device_end_by_slot = [0.0] * occurrence_count
    maximum_end_time_s = origin_time_s
    maximum_device_end_time_s = max(origin_time_s, device_floor_s)
    prior_device_end_by_lane = {}
    repeat_bounds = [[None, None] for _ in plan.block_repeats]
    # One occurrence contributes 16 bytes to its call's interval digest.  The
    # digest is a stream, so collecting a step's contributions and feeding
    # them in one update is the same hash as feeding each occurrence alone.
    interval_records = [[] for _ in range(schedule_plan.digest_count)]
    pack_interval = _INTERVAL_PAIR.pack
    host_ready_by_lane = {}
    host_service_by_lane = {}
    # Native summaries use accumulated service when there are no waits.
    # Python-only inputs (including integer prices) have always used
    # elapsed time. At nonzero origins these differ by a few ulps.
    absolute_host_clock = (device_floor_s != 0.0 or shared_resource_calendar is not None
                           or host_timing and any(type(t) is not float for t in durations))
    launch_cpu_time_s = 0.0
    eager_dispatch_count = 0
    graph_replay_count = 0
    launch_kinds = set()
    graph_ready_by_identity = {}
    static_host_ready_time_s = (
        None if static_host_timeline is None
        else static_host_timeline.ready_time_s)

    ordered_device_batch = (shared_resource_calendar is not None
                            and shared_resource_calendar.device_batch_ordered)
    for slot in range(occurrence_count):
        index = call_index[slot]
        duration_s = durations[index]
        resources = resource_slots[slot]
        dependencies = dependency_slots[slot]
        ready_time_s = resource_end_time_s[resources[0]]
        for resource_id in resources[1:]:
            end_s = resource_end_time_s[resource_id]
            if end_s > ready_time_s:
                ready_time_s = end_s
        for dependency_slot in dependencies:
            end_s = end_by_slot[dependency_slot]
            if end_s > ready_time_s:
                ready_time_s = end_s
        if host_timing:
            launch_gap_s = launch_gap_by_slot[slot]
            ready_time_s += launch_gap_s
            device_ready_time_s = device_resource_end_time_s[resources[0]]
            for resource_id in resources[1:]:
                end_s = device_resource_end_time_s[resource_id]
                if end_s > device_ready_time_s:
                    device_ready_time_s = end_s
            for dependency_slot in dependencies:
                end_s = device_end_by_slot[dependency_slot]
                if end_s > device_ready_time_s:
                    device_ready_time_s = end_s
            device_ready_time_s += launch_gap_s
            device_end_time_s = device_ready_time_s + duration_s
            device_end_by_slot[slot] = device_end_time_s
            if device_end_time_s > maximum_device_end_time_s:
                maximum_device_end_time_s = device_end_time_s
            for resource_id in resources:
                device_resource_end_time_s[resource_id] = device_end_time_s
            if static_host_ready_time_s is not None:
                host_end_s = static_host_ready_time_s[slot]
                if host_end_s > ready_time_s:
                    ready_time_s = host_end_s
            else:
                hardware_id = hardware_by_call_index[index]
                for lane, segment, service_times in host_lane_program[
                        logical_keys[slot]]:
                    if (type(lane[0]) is not str or type(lane[1]) is not int
                            or segment is not None and type(segment) is not RuntimeGraphSegmentDescriptor):
                        absolute_host_clock = True
                    if service_times is not None:
                        if service_times.entry_offset_s:
                            absolute_host_clock = True
                            if lane in host_ready_by_lane:
                                raise ValueError("TP8 worker arrival must precede the first host service on its lane")
                            host_ready_by_lane[lane] = origin_time_s + service_times.entry_offset_s
                            host_service_by_lane[lane] = service_times.entry_offset_s
                        for service_s, extra_enqueues in service_times.service_entries(eager_service_s_by_hardware[hardware_id]):
                            if extra_enqueues:
                                eager_dispatch_count += extra_enqueues
                                launch_kinds.add("eager")
                            host_start_s = (
                                host_ready_by_lane[lane]
                                if lane in host_ready_by_lane
                                else origin_time_s)
                            host_end_s = host_start_s + service_s
                            host_ready_by_lane[lane] = host_end_s
                            host_service_by_lane[lane] = (
                                host_service_by_lane[lane] + service_s
                                if lane in host_service_by_lane else service_s)
                            launch_cpu_time_s += service_s
                        launch_kinds.add("runtime_prepare")
                        if service_times.graph_task_update:
                            absolute_host_clock = True
                            if host_end_s > ready_time_s:
                                ready_time_s = host_end_s
                    if segment is None:
                        service_s = (0.0 if service_times is not None and service_times.replaces_eager_enqueue
                                     else eager_service_s_by_hardware[hardware_id])
                        host_start_s = (
                            host_ready_by_lane[lane]
                            if lane in host_ready_by_lane else origin_time_s)
                        host_end_s = host_start_s + service_s
                        host_ready_by_lane[lane] = host_end_s
                        host_service_by_lane[lane] = (
                            host_service_by_lane[lane] + service_s
                            if lane in host_service_by_lane else service_s)
                        launch_cpu_time_s += service_s
                        eager_dispatch_count += 1
                        launch_kinds.add("eager")
                        if host_end_s > ready_time_s:
                            ready_time_s = host_end_s
                        continue
                    identity = (lane[0], lane[1], segment.segment_id)
                    if identity in graph_ready_by_identity:
                        graph_end_s = graph_ready_by_identity[identity]
                    else:
                        service_s = graph_replay_service_s_by_hardware[
                            hardware_id]
                        host_start_s = (
                            host_ready_by_lane[lane]
                            if lane in host_ready_by_lane else origin_time_s)
                        if segment.sync_before_replay:
                            absolute_host_clock = True
                            # ACLGraphWrapper calls
                            # current_stream().synchronize() before replay.
                            # This is a dependency barrier, not a serving-
                            # duration correction: wait until the device
                            # predecessor is complete, then pay only the
                            # measured replay enqueue service below. Use
                            # actual Host-constrained completion for earlier
                            # calls on this stream; the parallel device-only
                            # recurrence omits their enqueue delay.
                            host_start_s = max(
                                host_start_s, device_ready_time_s,
                                prior_device_end_by_lane[lane]
                                if lane in prior_device_end_by_lane else
                                max(origin_time_s, device_floor_s))
                        host_end_s = host_start_s + service_s
                        host_ready_by_lane[lane] = host_end_s
                        host_service_by_lane[lane] = (
                            host_service_by_lane[lane] + service_s
                            if lane in host_service_by_lane else service_s)
                        graph_ready_by_identity[identity] = host_end_s
                        launch_cpu_time_s += service_s
                        graph_replay_count += 1
                        launch_kinds.add("graph_replay")
                        graph_end_s = host_end_s
                    if graph_end_s > ready_time_s:
                        ready_time_s = graph_end_s
        if ordered_device_batch:
            start_time_s, end_time_s = shared_resource_calendar.reserve_ordered_device_call(
                calls[index], schedule_plan.resource_ids_by_call[index], ready_time_s, duration_s)
        elif shared_resource_calendar is not None and is_transfer[slot]:
            start_time_s, end_time_s = shared_resource_calendar.reserve_many(
                schedule_plan.resource_ids_by_call[index],
                ready_time_s,
                duration_s,
            )
        else:
            start_time_s = ready_time_s
            end_time_s = start_time_s + duration_s
        end_by_slot[slot] = end_time_s
        if end_time_s > maximum_end_time_s:
            maximum_end_time_s = end_time_s
        for resource_id in resources:
            resource_end_time_s[resource_id] = end_time_s
        if host_timing:
            for lane, _, _ in host_lane_program[logical_keys[slot]]:
                prior_device_end_by_lane[lane] = max(
                    prior_device_end_by_lane[lane]
                    if lane in prior_device_end_by_lane else 0.0,
                    end_time_s)
        digest_index = digest_slot[slot]
        if digest_index < 0:
            continue
        bounds = repeat_bounds[repeat_slot[slot]]
        start_interval = start_time_s - origin_time_s
        end_interval = end_time_s - origin_time_s
        if repeat_first[slot]:
            bounds[0] = (
                start_interval if bounds[0] is None
                else min(bounds[0], start_interval))
        if repeat_last[slot]:
            bounds[1] = (
                end_interval if bounds[1] is None
                else max(bounds[1], end_interval))
        interval_records[digest_index].append(
            pack_interval(start_interval, end_interval))

    block_repeats = []
    for position, repeat in enumerate(plan.block_repeats):
        first_start_time_s, last_end_time_s = repeat_bounds[position]
        if first_start_time_s is None or last_end_time_s is None:
            raise RuntimeError("kernel block repeat did not establish bounds")
        block_repeats.append(ExecutionBlockRepeat(
            repeat.block_id,
            repeat.repeat_count,
            first_start_time_s,
            last_end_time_s,
            (),
            tuple(
                (
                    call_id,
                    hashlib.sha256(
                        b"".join(interval_records[digest_index])).hexdigest(),
                )
                for call_id, digest_index in zip(
                    repeat.call_ids, schedule_plan.digest_groups[position])
            ),
        ))
    duration_s = maximum_end_time_s - origin_time_s
    if not host_timing:
        predicted_device_time_s = duration_s
        launch_critical_path_s = 0.0
        host_device_overlap_s = 0.0
    else:
        predicted_device_time_s = (
            maximum_device_end_time_s - max(origin_time_s, device_floor_s))
        if static_host_timeline is None:
            launch_critical_path_s = max(host_service_by_lane.values())
        else:
            launch_cpu_time_s = static_host_timeline.launch_cpu_time_s
            launch_critical_path_s = (
                static_host_timeline.launch_critical_path_s)
            eager_dispatch_count = static_host_timeline.eager_dispatch_count
            graph_replay_count = static_host_timeline.graph_replay_count
            launch_kinds = set(static_host_timeline.launch_kinds)
        host_device_overlap_s = max(
            0.0,
            predicted_device_time_s + launch_critical_path_s - duration_s,
        )
    return ExecutionTimeline(
        (),
        duration_s,
        tuple(block_repeats),
        (),
        (),
        tuple(
            (call.call_id, count)
            for call, count in zip(calls, schedule_plan.occurrence_counts)
        ),
        (),
        0,
        False,
        predicted_device_time_s,
        launch_cpu_time_s,
        launch_critical_path_s,
        host_device_overlap_s,
        eager_dispatch_count,
        graph_replay_count,
        tuple(sorted(launch_kinds)),
        (),
        runtime_graph_mode,
        (max(host_ready_by_lane.values(), default=origin_time_s) - origin_time_s
         if static_host_timeline is None and absolute_host_clock else launch_critical_path_s),
        origin_time_s=origin_time_s,
    )


def _summary_preparation_functions():
    return (_plan_schedule_context, _cached_graph_segment_mapping,
        _cached_runtime_prepare_mapping, _cached_summary_schedule_plan,
        _cached_host_lane_program, _cached_launch_gap_by_slot,
        _cached_static_host_timeline, HostLaunchProfile.service_time_s,
        HostRuntimePrepareProfile.service_time_s)


_SUMMARY_PREPARATION_SOURCE = tuple((function, function.__code__)
    for function in _summary_preparation_functions())


def _summary_preparation_identity(plan, calls, launch, prepare, events, token, segments,
        mode, origin, floor):
    """Reuse only the existing source-owned immutable summary inputs."""
    if (type(plan) is not PhysicalKernelPlan or plan.memory_context is not None
            or type(launch) is not dict or type(prepare) is not dict
            or events is None or token is None
            or type(segments) is not tuple or len(segments) != 2
            or type(segments[0]) is not tuple or type(segments[1]) is not str
            or any(type(segment) is not RuntimeGraphSegmentDescriptor for segment in segments[0])
            or any(type(name) is not str or type(profile) is not HostLaunchProfile
                for name, profile in launch.items())
            or any(type(name) is not str or type(profile) is not HostRuntimePrepareProfile
                for name, profile in prepare.items())):
        return None
    prefix = _common_id_prefix(plan)
    if segments[1] != prefix:
        return None
    structure = _cached_plan_structure_key(plan, calls, prefix)
    if type(structure) is not _PlanStructureKey:
        return None
    functions = _summary_preparation_functions()
    from types import FunctionType
    if (len(functions) != len(_SUMMARY_PREPARATION_SOURCE)
            or any(type(function) is not FunctionType or function is not original
                or function.__code__ is not code for function, (original, code)
                in zip(functions, _SUMMARY_PREPARATION_SOURCE, strict=True))):
        return None
    key = (structure, prefix, mode, origin == 0.0 and floor == 0.0,
        id(launch), tuple((name, id(profile)) for name, profile in launch.items()),
        id(prepare), tuple((name, id(profile)) for name, profile in prepare.items()),
        id(events), id(token), id(segments[0]),
        _SUMMARY_PREPARATION_SOURCE)
    # As in _cached_runtime_prepare_mapping, the retained owner token
    # attests unchanged normalized events. No float prediction or clock is
    # stored; retain every identity-bearing object to prevent ID recycling.
    return key, (launch, tuple(launch.values()), prepare, tuple(prepare.values()),
        events, token, segments[0])


def _isolate_bypassed_timeline(build):
    """Also isolate direct timeline calls on a previously compiled plan."""
    @wraps(build)
    def isolated(*args, **kwargs):
        if _BYPASS_REUSE.get():
            with experiment_cache_scope():
                return build(*args, **kwargs)
        return build(*args, **kwargs)
    return isolated


@check_serving_options
@_isolate_bypassed_timeline
def build_execution_timeline(
    plan: PhysicalKernelPlan,
    predictions: Mapping[str, KernelCost],
    *,
    origin_time_s: float = 0.0,
    device_floor_s: float = 0.0,
    shared_resource_calendar: ExecutionResourceCalendar | None = None,
    host_launch_profiles: Mapping[str, HostLaunchProfile] | None = None,
    host_runtime_prepare_profiles: Mapping[
        str, HostRuntimePrepareProfile] | None = None,
    runtime_prepare_events: Mapping[
        tuple[str, int, str, int], tuple[RuntimePrepareEvent, ...]] | None = None,
    runtime_graph_mode: str | None = None,
    runtime_graph_segments: Tuple[RuntimeGraphSegmentDescriptor, ...] | None = None,
    materialize_timeline_details: bool = True,
    normalized_runtime_prepare_events: Mapping[
        tuple[str, int, str, int], tuple[RuntimePrepareEvent, ...]] | None = None,
    runtime_prepare_events_token: object | None = None,
    plan_structure_runtime_graph_segments: object | None = None,
) -> ExecutionTimeline:
    if (isinstance(device_floor_s, bool) or not isinstance(device_floor_s, Real)
            or not math.isfinite(device_floor_s) or device_floor_s < 0):
        raise ValueError("cross-step device floor must be finite and non-negative")
    if not isinstance(materialize_timeline_details, bool):
        raise TypeError("timeline detail materialization flag must be boolean")
    if plan_structure_runtime_graph_segments is not None:
        if runtime_graph_segments is not None:
            raise ValueError(
                "plan-structure runtime Graph segments conflict with "
                "plan-space runtime Graph segments")
        if materialize_timeline_details:
            raise ValueError(
                "plan-structure runtime Graph segments require the summary "
                "execution timeline")
        if (not isinstance(plan_structure_runtime_graph_segments, tuple)
                or len(plan_structure_runtime_graph_segments) != 2):
            raise TypeError(
                "plan-structure runtime Graph segments must be a "
                "(segments, prefix) pair")
    if (normalized_runtime_prepare_events is None) != (
            runtime_prepare_events_token is None):
        raise ValueError(
            "normalized runtime prepare events require their cache token")
    if normalized_runtime_prepare_events is not None:
        if runtime_prepare_events is not None:
            raise ValueError(
                "explicit runtime prepare events conflict with normalized "
                "runtime prepare events")
        if materialize_timeline_details:
            raise ValueError(
                "normalized runtime prepare events require the summary "
                "execution timeline")
    if not plan.covers_call_ids(predictions):
        raise ValueError("predictions must cover every PhysicalKernelPlan call exactly once")
    if (isinstance(origin_time_s, bool) or not isinstance(origin_time_s, Real)
            or not math.isfinite(origin_time_s) or origin_time_s < 0):
        raise ValueError("execution timeline origin must be finite and non-negative")
    origin_time_s = float(origin_time_s)
    if host_launch_profiles is None:
        if runtime_graph_mode is not None:
            raise ValueError(
                "runtime_graph_mode requires Host launch profiles")
        if runtime_graph_segments is not None:
            raise ValueError(
                "runtime_graph_segments require Host launch profiles")
        if plan_structure_runtime_graph_segments is not None:
            raise ValueError(
                "runtime_graph_segments require Host launch profiles")
    else:
        if not isinstance(host_launch_profiles, Mapping) or not host_launch_profiles:
            raise TypeError("Host launch profiles must be a non-empty mapping")
        if runtime_graph_mode is None:
            raise ValueError(
                "Host launch timing requires an explicit runtime Graph mode")
        hardware_ids = {call.kernel_spec.hardware_id for call in plan.calls}
        if set(host_launch_profiles) != hardware_ids:
            raise ValueError(
                "Host launch profiles must cover PhysicalKernelPlan hardware exactly: "
                f"required={sorted(hardware_ids)}, "
                f"supplied={sorted(host_launch_profiles)}")
        for hardware_id, profile in host_launch_profiles.items():
            if not isinstance(profile, HostLaunchProfile):
                raise TypeError("Host launch profile mapping contains a non-profile")
            if profile.hardware_id != hardware_id:
                raise ValueError("Host launch profile key disagrees with hardware_id")
    if host_launch_profiles is None and (
            host_runtime_prepare_profiles is not None
            or runtime_prepare_events is not None
            or normalized_runtime_prepare_events is not None):
        raise ValueError(
            "runtime prepare timing requires Host launch profiles")
    calls = plan.topological_order()
    # Look for service roles on each distinct current prediction before
    # binding them to individual transfers. A single such role still requires
    # all per-call lane checks, including on non-communication calls.
    candidates = _bandwidth_candidates(plan, calls, predictions)
    bandwidth_services = {call.call_id: services for call in candidates
        if (services := _call_bandwidth_services(call, predictions[call.call_id])) is not None}
    if (shared_resource_calendar is not None and shared_resource_calendar.device_batch_ordered
            and host_launch_profiles is not None):
        raise NotImplementedError("ordered pipeline batches require device-only resources")
    if bandwidth_services and shared_resource_calendar is None:
        shared_resource_calendar = ExecutionResourceCalendar()
    device_bandwidth = None
    if bandwidth_services:
        legacy_ports = any("io_stream" not in predictions[key].t_per_resource for key in bandwidth_services)
        if legacy_ports and host_launch_profiles is not None:
            raise NotImplementedError("bilateral bandwidth contention requires device-only timing")
        if legacy_ports and plan.block_repeats:
            raise NotImplementedError("bilateral bandwidth calls require expanded transfer occurrences")
        if host_launch_profiles is not None:
            if normalized_runtime_prepare_events is not None or plan_structure_runtime_graph_segments is not None:
                raise ValueError("streaming Host timing requires plan-space events and Graph segments")
            device_bandwidth = shared_resource_calendar._bandwidth_snapshot(
                {key for service in bandwidth_services.values() for key in service},
                max(origin_time_s, device_floor_s))
    if (not _BYPASS_REUSE.get() and (materialize_timeline_details or bandwidth_services)
            and host_launch_profiles is None and not plan.block_repeats and calls
            and (shared_resource_calendar is None or not shared_resource_calendar.device_batch_ordered)):
        bandwidth = {c.call_id: (bandwidth_services[c.call_id], c.kernel_spec.transfer.bytes)
                     for c in candidates if c.call_id in bandwidth_services} if bandwidth_services else None
        return _expanded_device_timeline(_device_layout(plan, calls, bandwidth_services), predictions,
            origin_time_s, device_floor_s, shared_resource_calendar, bandwidth)
    preparation = None
    if not materialize_timeline_details and shared_resource_calendar is None and not bandwidth_services:
        preparation = _summary_preparation_identity(plan, calls, host_launch_profiles,
            host_runtime_prepare_profiles, normalized_runtime_prepare_events,
            runtime_prepare_events_token, plan_structure_runtime_graph_segments,
            runtime_graph_mode, origin_time_s, device_floor_s)
        if preparation is not None and preparation[0] in _SUMMARY_PREPARATIONS:
            _SUMMARY_PREPARATIONS.move_to_end(preparation[0])
            _owners, prepared = _SUMMARY_PREPARATIONS[preparation[0]]
            timeline_decision(True, "prepared_summary")
            (schedule_plan, host_lane_program, hardware_by_call_index,
                eager_service_s_by_hardware, graph_replay_service_s_by_hardware,
                static_host_timeline, launch_gap_by_slot) = prepared
            return _build_summary_execution_timeline(
                plan, predictions, calls, origin_time_s,
                host_launch_profiles, runtime_graph_mode, host_lane_program,
                schedule_plan, static_host_timeline, hardware_by_call_index,
                eager_service_s_by_hardware, graph_replay_service_s_by_hardware,
                shared_resource_calendar, launch_gap_by_slot, device_floor_s)
    if (not materialize_timeline_details and host_launch_profiles is None and not plan.block_repeats
            and not bandwidth_services and not _BYPASS_REUSE.get()):
        # The same one-slot-per-call plan works with a live device floor or
        # shared calendar. The Python recurrence makes every reservation
        # when a calendar is present. A bandwidth job needs real intervals.
        schedule_plan = _expanded_device_schedule(plan, calls)
        return _build_summary_execution_timeline(plan, predictions, calls, origin_time_s,
            None, None, None, schedule_plan, None, (), None, None,
            shared_resource_calendar, None, device_floor_s)
    if not materialize_timeline_details and not bandwidth_services:
        # Per-step plans are structurally identical except for the embedded
        # schedule-step ID prefix, so all structure-only artifacts are
        # computed once per distinct normalized structure.  The float
        # recurrence itself still runs per step inside the summary builder.
        prefix = _common_id_prefix(plan)
        prefix_length = len(prefix)
        structure_key, schedule_context = _plan_schedule_context(
            plan, calls, prefix)
        norm_calls_by_id = {
            call.call_id[prefix_length:]: call for call in calls}
        norm_repeat_by_call = {}
        for repeat in plan.block_repeats:
            for call_id in repeat.call_ids:
                norm_repeat_by_call[call_id[prefix_length:]] = repeat
        if host_launch_profiles is not None:
            if plan_structure_runtime_graph_segments is not None:
                # The producer already emitted this plan's segments in the
                # normalized identifier space this builder works in, against
                # the same common prefix.  Translating them into plan space
                # only to strip the prefix again would rebuild every
                # descriptor once per step for an identical result.
                (
                    plan_structure_segments, plan_structure_prefix,
                ) = plan_structure_runtime_graph_segments
                if plan_structure_prefix != prefix:
                    raise ValueError(
                        "plan-structure runtime Graph segments were "
                        "normalized against a different plan prefix")
                if not isinstance(plan_structure_segments, tuple):
                    raise TypeError(
                        "runtime Graph segments must be a sequence")
                normalized_graph_segments = plan_structure_segments
            elif runtime_graph_segments is None:
                normalized_graph_segments = ()
            elif not isinstance(runtime_graph_segments, (list, tuple)):
                raise TypeError("runtime Graph segments must be a sequence")
            else:
                # The normalized descriptor tuple is canonical per plan
                # structure; reusing the cached object keeps the downstream
                # mapping-cache lookup hash-free once validated.
                segments_cache_key = (structure_key, runtime_graph_mode)
                cached_segments = (
                    _NORMALIZED_GRAPH_SEGMENTS[segments_cache_key]
                    if segments_cache_key in _NORMALIZED_GRAPH_SEGMENTS
                    else None)
                if cached_segments is not None and _segments_match_normalized(
                        cached_segments, runtime_graph_segments, prefix):
                    _NORMALIZED_GRAPH_SEGMENTS.move_to_end(segments_cache_key)
                    normalized_graph_segments = cached_segments
                else:
                    normalized_graph_segments = _translate_segment_ids(
                        tuple(runtime_graph_segments),
                        lambda call_id: _normalize_id(call_id, prefix))
                    if cached_segments is None:
                        _cache_put(
                            _NORMALIZED_GRAPH_SEGMENTS,
                            _NORMALIZED_GRAPH_SEGMENTS_CACHE_LIMIT,
                            segments_cache_key,
                            normalized_graph_segments,
                        )
            graph_segment_by_lane_occurrence, normalized_graph_segments = (
                _cached_graph_segment_mapping(
                    structure_key,
                    schedule_context,
                    norm_calls_by_id,
                    runtime_graph_mode,
                    normalized_graph_segments,
                )
            )
        else:
            graph_segment_by_lane_occurrence = {}
            normalized_graph_segments = ()
        if normalized_runtime_prepare_events is not None:
            norm_prepare_events = normalized_runtime_prepare_events
            prepare_events_token = runtime_prepare_events_token
        else:
            norm_prepare_events = (
                None
                if runtime_prepare_events is None
                else {
                    (pool_name, rank, _normalize_id(call_id, prefix),
                     occurrence): mechanisms
                    for (pool_name, rank, call_id, occurrence), mechanisms
                    in runtime_prepare_events.items()
                }
            )
            # The public input mapping may be updated in place between
            # calls. Cache against this immutable-in-use normalized snapshot,
            # not the caller's dictionary identity. The private owner token
            # above is retained for already-frozen source events.
            prepare_events_token = norm_prepare_events
        if host_launch_profiles is not None:
            runtime_prepare_by_lane_occurrence, prepare_services = (
                _cached_runtime_prepare_mapping(
                    structure_key,
                    schedule_context,
                    plan,
                    norm_calls_by_id,
                    runtime_graph_mode,
                    graph_segment_by_lane_occurrence,
                    host_runtime_prepare_profiles,
                    norm_prepare_events,
                    prepare_events_token,
                )
            )
        norm_call_ids = tuple(
            call.call_id[prefix_length:] for call in calls)
        if structure_key in _SUMMARY_SCHEDULE_PLANS:
            schedule_plan = _SUMMARY_SCHEDULE_PLANS[structure_key]
            _SUMMARY_SCHEDULE_PLANS.move_to_end(structure_key)
            timeline_decision(True, "summary_schedule")
        else:
            timeline_decision(False, "new_summary_schedule")
            _, _, resource_ids_by_call = structure_key
            schedule_plan = _cached_summary_schedule_plan(
                structure_key,
                schedule_context,
                norm_call_ids,
                resource_ids_by_call,
                {
                    call.call_id[prefix_length:]:
                        call.kernel_spec.transfer is not None
                    for call in calls
                },
                tuple(
                    (
                        tuple(
                            call_id[prefix_length:]
                            for call_id in repeat.call_ids),
                        repeat.repeat_count,
                    )
                    for repeat in plan.block_repeats
                ),
            )
        hardware_by_call_index = tuple(
            call.kernel_spec.hardware_id for call in calls)
        # A device-only summary never reads a Host program. Constructing it
        # anyway retained another whole graph for every decode structure.
        host_lane_program = None
        eager_service_s_by_hardware = None
        graph_replay_service_s_by_hardware = None
        static_host_timeline = None
        launch_gap_by_slot = None
        if host_launch_profiles is not None:
            host_lane_program = _cached_host_lane_program(
                structure_key,
                schedule_context,
                graph_segment_by_lane_occurrence,
                prepare_services,
                normalized_graph_segments,
            )
            launch_gap_by_slot = _cached_launch_gap_by_slot(
                structure_key,
                schedule_plan,
                graph_segment_by_lane_occurrence,
                host_lane_program,
                hardware_by_call_index,
                host_launch_profiles,
            )
            eager_service_s_by_hardware = {
                hardware_id: profile.service_time_s("eager")
                for hardware_id, profile in host_launch_profiles.items()
            }
            graph_replay_service_s_by_hardware = {
                hardware_id: profile.service_time_s("graph_replay")
                for hardware_id, profile in host_launch_profiles.items()
            }
            if origin_time_s == 0.0 and device_floor_s == 0.0:
                # The Host timeline is measured from the step origin, so it
                # only detaches from the device recurrence when that origin is
                # the zero the structure-only walk resolves it against.
                static_host_timeline = _cached_static_host_timeline(
                    structure_key,
                    schedule_plan,
                    host_lane_program,
                    hardware_by_call_index,
                    host_launch_profiles,
                    eager_service_s_by_hardware,
                    graph_replay_service_s_by_hardware,
                )
        if preparation is not None:
            _cache_put(_SUMMARY_PREPARATIONS, _PLAN_CONTEXT_CACHE_LIMIT, preparation[0],
                (preparation[1], (schedule_plan, host_lane_program, hardware_by_call_index,
                    eager_service_s_by_hardware, graph_replay_service_s_by_hardware,
                    static_host_timeline, launch_gap_by_slot)))
        return _build_summary_execution_timeline(
            plan,
            predictions,
            calls,
            origin_time_s,
            host_launch_profiles,
            runtime_graph_mode,
            host_lane_program,
            schedule_plan,
            static_host_timeline,
            hardware_by_call_index,
            eager_service_s_by_hardware,
            graph_replay_service_s_by_hardware,
            shared_resource_calendar,
            launch_gap_by_slot,
            device_floor_s,
        )
    (
        calls,
        calls_by_id,
        repeat_by_call,
        repeat_call_ids_by_block,
        feedback_by_destination_by_block,
    ) = _plan_schedule_inputs(plan)
    raw_occurrence_indices, raw_lane_occurrence_keys, raw_lanes = (
        _occurrence_context_data(plan, repeat_by_call))
    raw_context = _PlanScheduleContext(
        (),
        raw_occurrence_indices,
        raw_lane_occurrence_keys,
        raw_lanes,
    )
    graph_segment_by_lane_occurrence, normalized_graph_segments = (
        _runtime_graph_segment_mapping(
            raw_context,
            calls_by_id,
            runtime_graph_mode,
            runtime_graph_segments,
        )
        if host_launch_profiles is not None else ({}, ())
    )
    runtime_prepare_by_lane_occurrence = _runtime_prepare_mapping(
        raw_context,
        plan,
        calls_by_id,
        runtime_graph_mode,
        graph_segment_by_lane_occurrence,
        host_runtime_prepare_profiles,
        runtime_prepare_events,
    )
    logical_schedule = _logical_schedule(
        plan,
        calls,
        calls_by_id,
        repeat_by_call,
        repeat_call_ids_by_block,
        feedback_by_destination_by_block,
    )
    launch_gap_tracker = (
        _DeviceLaunchGapTracker(host_launch_profiles)
        if host_launch_profiles is not None else None)
    reserved_resources_by_call = _plan_resource_index(plan)
    resource_predecessor = {
        resource_id: None
        for resources in reserved_resources_by_call.values()
        for resource_id in resources
    }
    device_resource_predecessor = {
        resource_id: None
        for resources in reserved_resources_by_call.values()
        for resource_id in resources
    }
    interval_times_by_nonrepeated_call = {}
    bandwidth_segments_by_call = {}
    repeated_interval_times = (
        {
            repeat.block_id: {
                call_id: [] for call_id in repeat.call_ids
            }
            for repeat in plan.block_repeats
        }
        if materialize_timeline_details else None
    )
    repeated_interval_digests = (
        None if materialize_timeline_details else {
            repeat.block_id: {
                call_id: hashlib.sha256()
                for call_id in repeat.call_ids
            }
            for repeat in plan.block_repeats
        }
    )
    latest_repeated_interval_times = {
        repeat.block_id: {} for repeat in plan.block_repeats
    }
    repeat_bounds = {
        repeat.block_id: [None, None] for repeat in plan.block_repeats
    }
    pool_activity_records = {}
    reserved_resource_activity_records = {}
    call_occurrence_counts = {
        call.call_id: 0 for call in calls
    }
    state_by_key = {}
    device_end_by_key = {}
    remaining_dependency_uses = {}
    terminal_candidates = []
    maximum_end_time_s = origin_time_s
    maximum_device_end_time_s = max(origin_time_s, device_floor_s)
    prior_device_end_by_lane = {}
    host_ready_by_lane = {}
    host_service_by_lane = {}
    eager_dispatch_count = 0
    graph_replay_count = 0
    launch_cpu_time_s = 0.0
    launch_kinds = set()
    host_intervals = []
    last_host_event_by_lane = {}
    graph_ready_by_identity = {}
    graph_segment_by_identity = {
        (segment.pool_name, segment.rank, segment.segment_id): segment
        for segment in normalized_graph_segments
    }
    graph_segment_traversal = _GraphSegmentTraversal(
        normalized_graph_segments)

    def record_activity(records, activity_id, start_time_s, end_time_s):
        if activity_id not in records:
            records[activity_id] = {
                "interval_count": 0,
                "intervals": [],
            }
        record = records[activity_id]
        record["interval_count"] += 1
        record["intervals"].append((start_time_s, end_time_s))

    def merged_activity_intervals(raw_intervals):
        intervals = sorted(raw_intervals)
        if not intervals:
            return ()
        merged = [intervals[0]]
        for start_time_s, end_time_s in intervals[1:]:
            previous_start, previous_end = merged[-1]
            if previous_end < start_time_s:
                merged.append((start_time_s, end_time_s))
            else:
                merged[-1] = (
                    previous_start,
                    max(previous_end, end_time_s),
                )
        return tuple(merged)

    def schedule_call(
        call,
        logical_key,
        position,
        dependency_states,
        device_dependency_ends,
    ):
        nonlocal eager_dispatch_count, graph_replay_count, launch_cpu_time_s
        nonlocal maximum_end_time_s
        nonlocal maximum_device_end_time_s
        reserved_resource_ids = reserved_resources_by_call[call.call_id]
        # These identities share capacity through the calendar. Turning
        # them into whole-call predecessor edges would serialize the fabric
        # again, even when different endpoints can overlap safely.
        exclusive_resource_ids = () if call.call_id in bandwidth_services else reserved_resource_ids
        duration_s = predictions[call.call_id].t_total_s
        if host_launch_profiles is not None:
            launch_gap_s = launch_gap_tracker.observe(
                call.kernel_spec.hardware_id,
                tuple(
                    (
                        lane,
                        graph_segment_by_lane_occurrence[
                            (*lane, *logical_key)]
                        if (*lane, *logical_key)
                        in graph_segment_by_lane_occurrence else None,
                    )
                    for lane in call_host_lanes(call)
                ),
            )
            device_predecessor_ends = list(device_dependency_ends)
            device_predecessor_ends.extend(
                predecessor_end
                for resource_id in exclusive_resource_ids
                if (predecessor_end := device_resource_predecessor[
                    resource_id]) is not None
            )
            device_ready_time_s = max(device_floor_s, (
                max(device_predecessor_ends)
                if device_predecessor_ends else origin_time_s
            )) + launch_gap_s
            if call.call_id in bandwidth_services:
                _, device_end_time_s, _ = device_bandwidth.reserve_bandwidth(
                    bandwidth_services[call.call_id], device_ready_time_s)
            else:
                device_end_time_s = device_ready_time_s + duration_s
            device_end_by_key[logical_key] = device_end_time_s
            maximum_device_end_time_s = max(
                maximum_device_end_time_s, device_end_time_s)
            for resource_id in exclusive_resource_ids:
                device_resource_predecessor[resource_id] = device_end_time_s
        predecessor_causes = {}
        predecessor_states = {}
        for dependency_state in dependency_states:
            dependency_key = dependency_state["logical_key"]
            predecessor_causes[dependency_key] = "dependency"
            predecessor_states[dependency_key] = dependency_state
        for resource_id in exclusive_resource_ids:
            predecessor = resource_predecessor[resource_id]
            if predecessor is None:
                continue
            predecessor_key = predecessor["logical_key"]
            predecessor_states[predecessor_key] = predecessor
            if predecessor_key in predecessor_causes:
                predecessor_causes[predecessor_key] = "dependency_and_resource"
            else:
                predecessor_causes[predecessor_key] = "resource"
        if predecessor_causes:
            ready_time_s = max(
                predecessor_states[predecessor]["end_time_s"]
                for predecessor in predecessor_causes
            )
        else:
            ready_time_s = max(origin_time_s, device_floor_s)
        ready_time_s = max(ready_time_s, device_floor_s)
        if host_launch_profiles is None:
            launch_gap_s = 0.0
        else:
            ready_time_s += launch_gap_s
            profile = host_launch_profiles[call.kernel_spec.hardware_id]
            host_ends = []
            ordered_device_predecessors = tuple(
                predecessor_states[predecessor]["logical_key"]
                for predecessor in sorted(
                    predecessor_states,
                    key=lambda value: predecessor_states[value]["position"],
                )
            )
            for lane in call_host_lanes(call):
                occurrence_lane = (*lane, *logical_key)
                segment = (
                    graph_segment_by_lane_occurrence[occurrence_lane]
                    if occurrence_lane in graph_segment_by_lane_occurrence
                    else None
                )
                graph_segment_traversal.observe(lane, logical_key, segment)
                prepare_mechanisms = (
                    runtime_prepare_by_lane_occurrence[occurrence_lane]
                    if occurrence_lane in runtime_prepare_by_lane_occurrence
                    else ())
                prepare_profile = (
                    host_runtime_prepare_profiles[call.kernel_spec.hardware_id]
                    if prepare_mechanisms else None)
                for prepare_event in prepare_mechanisms:
                    offset = prepare_profile.entry_offset_s(prepare_event.mechanism, lane[1])
                    if offset:
                        if lane in host_ready_by_lane:
                            raise ValueError("TP8 worker arrival must precede the first host service on its lane")
                        host_ready_by_lane[lane] = origin_time_s + offset
                        host_service_by_lane[lane] = offset
                    service_s = (
                        prepare_profile.service_time_s(
                            prepare_event.mechanism,
                            pool_name=lane[0],
                            rank=lane[1])
                        * prepare_event.count
                    )
                    host_start_s = (
                        host_ready_by_lane[lane]
                        if lane in host_ready_by_lane else origin_time_s)
                    host_end_s = host_start_s + service_s
                    host_ready_by_lane[lane] = host_end_s
                    host_service_by_lane[lane] = (
                        host_service_by_lane[lane] + service_s
                        if lane in host_service_by_lane else service_s)
                    launch_cpu_time_s += service_s
                    relative_host_start_s = host_start_s - origin_time_s
                    relative_host_end_s = host_end_s - origin_time_s
                    represented_service_s = max(
                        0.0,
                        relative_host_end_s - relative_host_start_s,
                    )
                    exposed_s = min(
                        represented_service_s,
                        max(
                            0.0,
                            host_end_s - max(host_start_s, ready_time_s),
                        ),
                    )
                    occurrence_label = (
                        "single" if logical_key[1] < 0
                        else str(logical_key[1]))
                    event_id = (
                        f"runtime-prepare:{prepare_event.mechanism}:"
                        f"x{prepare_event.count}:{call.call_id}:"
                        f"{occurrence_label}:rank-{lane[1]}")
                    host_intervals.append(HostExecutionInterval(
                        event_id=event_id,
                        event_kind="runtime_prepare",
                        pool_name=lane[0],
                        rank=lane[1],
                        call_id=call.call_id,
                        call_occurrence_index=logical_key[1],
                        covered_call_occurrences=(logical_key,),
                        device_predecessor_occurrences=(
                            ordered_device_predecessors),
                        host_predecessor_event_id=(
                            last_host_event_by_lane[lane]
                            if lane in last_host_event_by_lane else None),
                        runtime_graph_mode=runtime_graph_mode,
                        graph_segment_id=None,
                        start_time_s=relative_host_start_s,
                        end_time_s=relative_host_end_s,
                        exposed_time_s=exposed_s,
                        overlapped_time_s=represented_service_s - exposed_s,
                        mechanism=prepare_event.mechanism,
                        event_count=prepare_event.count,
                    ))
                    last_host_event_by_lane[lane] = event_id
                    launch_kinds.add("runtime_prepare")
                    if prepare_event.graph_task_update:
                        host_ends.append(host_end_s)
                    for enqueue_index in range(prepare_event.additional_eager_enqueue_count):
                        service_s = profile.service_time_s("eager")
                        host_start_s = host_ready_by_lane[lane]
                        host_end_s = host_start_s + service_s
                        host_ready_by_lane[lane] = host_end_s
                        host_service_by_lane[lane] += service_s
                        launch_cpu_time_s += service_s
                        eager_dispatch_count += 1
                        relative_host_start_s = host_start_s - origin_time_s
                        relative_host_end_s = host_end_s - origin_time_s
                        represented_service_s = max(0.0, relative_host_end_s - relative_host_start_s)
                        exposed_s = min(represented_service_s,
                            max(0.0, host_end_s - max(host_start_s, ready_time_s)))
                        event_id = (f"source-only-eager-submit:{prepare_event.mechanism}:"
                            f"{enqueue_index}:{call.call_id}:{occurrence_label}:rank-{lane[1]}")
                        host_intervals.append(HostExecutionInterval(
                            event_id=event_id, event_kind="eager_submit",
                            pool_name=lane[0], rank=lane[1], call_id=call.call_id,
                            call_occurrence_index=logical_key[1],
                            covered_call_occurrences=(logical_key,),
                            device_predecessor_occurrences=ordered_device_predecessors,
                            host_predecessor_event_id=last_host_event_by_lane[lane],
                            runtime_graph_mode=runtime_graph_mode, graph_segment_id=None,
                            start_time_s=relative_host_start_s, end_time_s=relative_host_end_s,
                            exposed_time_s=exposed_s,
                            overlapped_time_s=represented_service_s - exposed_s))
                        last_host_event_by_lane[lane] = event_id
                        launch_kinds.add("eager")
                if segment is None:
                    launch_kind = "eager"
                    service_s = (0.0 if any(event.replaces_eager_enqueue for event in prepare_mechanisms)
                                 else profile.service_time_s(launch_kind))
                    host_start_s = (
                        host_ready_by_lane[lane]
                        if lane in host_ready_by_lane else origin_time_s)
                    host_end_s = host_start_s + service_s
                    host_ready_by_lane[lane] = host_end_s
                    host_service_by_lane[lane] = (
                        host_service_by_lane[lane] + service_s
                        if lane in host_service_by_lane else service_s)
                    launch_cpu_time_s += service_s
                    eager_dispatch_count += 1
                    host_ends.append(host_end_s)
                    relative_host_start_s = host_start_s - origin_time_s
                    relative_host_end_s = host_end_s - origin_time_s
                    represented_service_s = max(
                        0.0,
                        relative_host_end_s - relative_host_start_s,
                    )
                    exposed_s = min(
                        represented_service_s,
                        max(
                            0.0,
                            host_end_s - max(host_start_s, ready_time_s),
                        ),
                    )
                    occurrence_label = (
                        "single" if logical_key[1] < 0
                        else str(logical_key[1]))
                    event_id = (
                        f"eager-submit:{call.call_id}:"
                        f"{occurrence_label}:rank-{lane[1]}")
                    host_intervals.append(HostExecutionInterval(
                        event_id=event_id,
                        event_kind="eager_submit",
                        pool_name=lane[0],
                        rank=lane[1],
                        call_id=call.call_id,
                        call_occurrence_index=logical_key[1],
                        covered_call_occurrences=(logical_key,),
                        device_predecessor_occurrences=(
                            ordered_device_predecessors),
                        host_predecessor_event_id=(
                            last_host_event_by_lane[lane]
                            if lane in last_host_event_by_lane else None),
                        runtime_graph_mode=runtime_graph_mode,
                        graph_segment_id=None,
                        start_time_s=relative_host_start_s,
                        end_time_s=relative_host_end_s,
                        exposed_time_s=exposed_s,
                        overlapped_time_s=represented_service_s - exposed_s,
                    ))
                    last_host_event_by_lane[lane] = event_id
                    launch_kinds.add(launch_kind)
                    continue
                launch_kind = "graph_replay"
                identity = (lane[0], lane[1], segment.segment_id)
                if identity not in graph_ready_by_identity:
                    service_s = profile.service_time_s(launch_kind)
                    host_start_s = (
                        host_ready_by_lane[lane]
                        if lane in host_ready_by_lane else origin_time_s)
                    if segment.sync_before_replay:
                        # See the summary scheduler above: the source-level
                        # current-stream synchronize is modeled as a barrier
                        # on actual prior stream work, including Host enqueue.
                        host_start_s = max(
                            host_start_s, device_ready_time_s,
                            prior_device_end_by_lane[lane]
                            if lane in prior_device_end_by_lane else
                            max(origin_time_s, device_floor_s))
                    host_end_s = host_start_s + service_s
                    host_ready_by_lane[lane] = host_end_s
                    host_service_by_lane[lane] = (
                        host_service_by_lane[lane] + service_s
                        if lane in host_service_by_lane else service_s)
                    graph_ready_by_identity[identity] = host_end_s
                    launch_cpu_time_s += service_s
                    graph_replay_count += 1
                    host_ends.append(host_end_s)
                    relative_host_start_s = host_start_s - origin_time_s
                    relative_host_end_s = host_end_s - origin_time_s
                    represented_service_s = max(
                        0.0,
                        relative_host_end_s - relative_host_start_s,
                    )
                    exposed_s = min(
                        represented_service_s,
                        max(
                            0.0,
                            host_end_s - max(host_start_s, ready_time_s),
                        ),
                    )
                    event_id = (
                        f"graph-replay:{segment.segment_id}:"
                        f"{lane[0]}:rank-{lane[1]}")
                    host_intervals.append(HostExecutionInterval(
                        event_id=event_id,
                        event_kind="graph_replay",
                        pool_name=lane[0],
                        rank=lane[1],
                        call_id=call.call_id,
                        call_occurrence_index=logical_key[1],
                        covered_call_occurrences=segment.call_occurrences,
                        device_predecessor_occurrences=(
                            ordered_device_predecessors),
                        host_predecessor_event_id=(
                            last_host_event_by_lane[lane]
                            if lane in last_host_event_by_lane else None),
                        runtime_graph_mode=runtime_graph_mode,
                        graph_segment_id=segment.segment_id,
                        start_time_s=relative_host_start_s,
                        end_time_s=relative_host_end_s,
                        exposed_time_s=exposed_s,
                        overlapped_time_s=represented_service_s - exposed_s,
                    ))
                    last_host_event_by_lane[lane] = event_id
                    launch_kinds.add(launch_kind)
                else:
                    host_ends.append(graph_ready_by_identity[identity])
                    if graph_segment_by_identity[identity] != segment:
                        raise RuntimeError(
                            "runtime Graph segment identity became ambiguous")
            if host_ends:
                ready_time_s = max(ready_time_s, *host_ends)
        def predecessor_sort_key(predecessor):
            cause = predecessor_causes[predecessor]
            if cause in ("dependency", "dependency_and_resource"):
                cause_priority = 0
            elif cause == "resource":
                cause_priority = 1
            else:
                raise ValueError(
                    f"unknown logical predecessor cause: {cause!r}")
            return cause_priority, predecessor_states[predecessor]["position"]

        ready_predecessors = sorted(
            (
                predecessor
                for predecessor in predecessor_causes
                if math.isclose(
                    predecessor_states[predecessor]["end_time_s"]
                    + launch_gap_s,
                    ready_time_s,
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
            ),
            key=predecessor_sort_key,
        )
        predecessor = (
            ready_predecessors[0] if ready_predecessors else None)
        host_launch_critical_s = 0.0
        launch_gap_critical_s = 0.0
        if host_launch_profiles is not None:
            critical_prefix_end_s = (
                origin_time_s
                if predecessor is None
                else predecessor_states[predecessor]["end_time_s"]
            )
            if predecessor is not None:
                launch_gap_critical_s = launch_gap_s
            host_launch_critical_s = (
                ready_time_s - critical_prefix_end_s - launch_gap_critical_s)
        earliest_start = ready_time_s
        if call.call_id in bandwidth_services:
            if shared_resource_calendar.device_batch_ordered:
                workers, completed, earliest_start = shared_resource_calendar._ordered_release(call, earliest_start)
            start, end, progress = shared_resource_calendar.reserve_bandwidth(
                bandwidth_services[call.call_id], earliest_start)
            if shared_resource_calendar.device_batch_ordered:
                for worker in workers:
                    completed[worker] = max(completed[worker], end) if worker in completed else end
            bandwidth_segments_by_call[call.call_id] = tuple(
                (a - origin_time_s, b - origin_time_s, fraction * call.kernel_spec.transfer.bytes)
                for a, b, fraction in progress)
        elif shared_resource_calendar is not None and shared_resource_calendar.device_batch_ordered:
            start, end = shared_resource_calendar.reserve_ordered_device_call(
                call, reserved_resource_ids, earliest_start, duration_s)
        elif shared_resource_calendar is not None and call.kernel_spec.transfer is not None:
            start, end = shared_resource_calendar.reserve_many(
                reserved_resource_ids, earliest_start, duration_s)
        else:
            start = earliest_start
            end = start + duration_s
        interval_start_time_s = start - origin_time_s
        interval_end_time_s = end - origin_time_s
        if predecessor is None:
            contributions = {}
            critical_call_count = 0
            critical_unique = True
        else:
            contributions = dict(
                predecessor_states[predecessor]["contributions"])
            critical_call_count = predecessor_states[predecessor][
                "critical_call_count"]
            critical_unique = predecessor_states[predecessor][
                "critical_unique"]
        if len(ready_predecessors) > 1:
            critical_unique = False
        if host_launch_critical_s > 0.0:
            contributions["host:launch"] = (
                contributions["host:launch"] + host_launch_critical_s
                if "host:launch" in contributions
                else host_launch_critical_s)
        if launch_gap_critical_s > 0.0:
            contributions["device:launch_gap"] = (
                contributions["device:launch_gap"] + launch_gap_critical_s
                if "device:launch_gap" in contributions
                else launch_gap_critical_s)
        wait_s = start - ready_time_s
        if wait_s > 1e-15:
            wait_category = ("ordered_device_resource_wait"
                if shared_resource_calendar.device_batch_ordered else "shared_transfer_resource_wait")
            if wait_category in contributions:
                contributions[wait_category] += wait_s
            else:
                contributions[wait_category] = wait_s
        category = f"kernel:{predictions[call.call_id].bottleneck_group}"
        interval_duration_s = interval_end_time_s - interval_start_time_s
        if category in contributions:
            contributions[category] += interval_duration_s
        else:
            contributions[category] = interval_duration_s
        state = {
            "logical_key": logical_key,
            "position": position,
            "end_time_s": end,
            "contributions": contributions,
            "critical_call_count": critical_call_count + 1,
            "critical_unique": critical_unique,
        }
        for resource_id in exclusive_resource_ids:
            resource_predecessor[resource_id] = state
        if host_launch_profiles is not None:
            for lane in call_host_lanes(call):
                prior_device_end_by_lane[lane] = max(
                    prior_device_end_by_lane[lane]
                    if lane in prior_device_end_by_lane else 0.0,
                    end)
        if not terminal_candidates:
            maximum_end_time_s = end
            terminal_candidates.append(state)
        elif end > maximum_end_time_s:
            maximum_end_time_s = end
            terminal_candidates[:] = [
                candidate for candidate in terminal_candidates
                if math.isclose(
                    candidate["end_time_s"] - origin_time_s,
                    end - origin_time_s,
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
            ]
            terminal_candidates.append(state)
        elif math.isclose(
                end - origin_time_s,
                maximum_end_time_s - origin_time_s,
                rel_tol=1e-12,
                abs_tol=1e-15):
            terminal_candidates.append(state)
        call_occurrence_counts[call.call_id] += 1
        record_activity(
            pool_activity_records,
            call.pool_name,
            interval_start_time_s,
            interval_end_time_s,
        )
        for resource_id in reserved_resource_ids:
            record_activity(
                reserved_resource_activity_records,
                resource_id,
                interval_start_time_s,
                interval_end_time_s,
            )
        return state, (interval_start_time_s, interval_end_time_s)

    def require_states(states, logical_keys, label):
        missing = tuple(
            logical_key for logical_key in logical_keys
            if logical_key not in states)
        if missing:
            raise ValueError(
                f"logical kernel occurrence has unscheduled {label}: "
                f"{missing!r}")
        return tuple(states[logical_key] for logical_key in logical_keys)

    for (
        logical_key,
        dependency_keys,
        position,
        successor_count,
    ) in logical_schedule:
        call_id, occurrence_index = logical_key
        call = calls_by_id[call_id]
        dependency_states = require_states(
            state_by_key, dependency_keys, "dependencies")
        device_dependency_ends = (
            tuple(device_end_by_key[key] for key in dependency_keys)
            if host_launch_profiles is not None else ()
        )
        state, interval_times = schedule_call(
            call,
            logical_key,
            position,
            dependency_states,
            device_dependency_ends,
        )
        if successor_count:
            state_by_key[logical_key] = state
            remaining_dependency_uses[logical_key] = successor_count
        elif host_launch_profiles is not None:
            del device_end_by_key[logical_key]
        for dependency_key_value in dependency_keys:
            remaining_uses = (
                remaining_dependency_uses[dependency_key_value] - 1)
            if remaining_uses:
                remaining_dependency_uses[
                    dependency_key_value] = remaining_uses
            else:
                del remaining_dependency_uses[dependency_key_value]
                del state_by_key[dependency_key_value]
                if host_launch_profiles is not None:
                    del device_end_by_key[dependency_key_value]
        if occurrence_index < 0:
            interval_times_by_nonrepeated_call[call.call_id] = interval_times
            continue
        repeat = repeat_by_call[call_id]
        latest_repeated_interval_times[
            repeat.block_id][call_id] = interval_times
        bounds = repeat_bounds[repeat.block_id]
        if occurrence_index == 0:
            start_time_s = interval_times[0]
            bounds[0] = (
                start_time_s if bounds[0] is None
                else min(bounds[0], start_time_s)
            )
        if occurrence_index == repeat.repeat_count - 1:
            end_time_s = interval_times[1]
            bounds[1] = (
                end_time_s if bounds[1] is None
                else max(bounds[1], end_time_s)
            )
        if materialize_timeline_details:
            repeated_interval_times[repeat.block_id][call_id].append(interval_times)
        else:
            repeated_interval_digests[repeat.block_id][call_id].update(_INTERVAL_PAIR.pack(*interval_times))

    graph_segment_traversal.finish()

    intervals = []
    for call in calls:
        if call.call_id not in repeat_by_call:
            start_time_s, end_time_s = (
                interval_times_by_nonrepeated_call[call.call_id])
        else:
            repeat = repeat_by_call[call.call_id]
            start_time_s, end_time_s = latest_repeated_interval_times[
                repeat.block_id][call.call_id]
        intervals.append(ExecutionInterval(
            call.call_id,
            call.pool_name,
            call.rank,
            call.resource,
            start_time_s,
            end_time_s,
            reserved_resources_by_call[call.call_id],
            bandwidth_segments_by_call[call.call_id] if call.call_id in bandwidth_segments_by_call else (),
        ))
    block_repeat_timelines = []
    for repeat in plan.block_repeats:
        interval_groups = (
            repeated_interval_times[repeat.block_id]
            if materialize_timeline_details else None
        )
        if (materialize_timeline_details and any(
                len(interval_groups[call_id]) != repeat.repeat_count
                for call_id in repeat.call_ids)):
            raise RuntimeError(
                "kernel block repeat did not schedule every occurrence")
        first_iteration_start_time_s, last_iteration_end_time_s = (
            repeat_bounds[repeat.block_id])
        if (first_iteration_start_time_s is None
                or last_iteration_end_time_s is None):
            raise RuntimeError("kernel block repeat did not establish bounds")
        block_repeat_timelines.append(ExecutionBlockRepeat(
            repeat.block_id,
            repeat.repeat_count,
            first_iteration_start_time_s,
            last_iteration_end_time_s,
            (
                tuple(
                    (
                        call_id,
                        tuple(interval_groups[call_id]),
                    )
                    for call_id in repeat.call_ids
                )
                if materialize_timeline_details else ()
            ),
            (
                () if materialize_timeline_details else tuple(
                    (
                        call_id,
                        repeated_interval_digests[
                            repeat.block_id][call_id].hexdigest(),
                    )
                    for call_id in repeat.call_ids
                )
            ),
        ))
    duration = maximum_end_time_s - origin_time_s
    terminal_candidates = tuple(
        candidate for candidate in terminal_candidates
        if math.isclose(
            candidate["end_time_s"] - origin_time_s,
            duration,
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
    )
    if not terminal_candidates:
        raise RuntimeError("execution timeline has no terminal call")
    terminal_state = min(
        terminal_candidates, key=lambda state: state["position"])
    critical_path_unique = (
        len(terminal_candidates) == 1
        and terminal_state["critical_unique"]
    )
    pool_activity = tuple(
        ExecutionActivity(
            pool_name,
            pool_activity_records[pool_name]["interval_count"],
            merged_activity_intervals(
                pool_activity_records[pool_name]["intervals"]),
        )
        for pool_name in sorted(pool_activity_records)
    )
    reserved_resource_activity = tuple(
        ExecutionActivity(
            resource_id,
            reserved_resource_activity_records[resource_id][
                "interval_count"],
            merged_activity_intervals(
                reserved_resource_activity_records[resource_id][
                    "intervals"]),
        )
        for resource_id in sorted(reserved_resource_activity_records)
    )
    if host_launch_profiles is None:
        predicted_device_time_s = duration
        launch_critical_path_s = 0.0
        host_device_overlap_s = 0.0
    else:
        predicted_device_time_s = (
            maximum_device_end_time_s - max(origin_time_s, device_floor_s)
        )
        launch_critical_path_s = max(host_service_by_lane.values())
        host_device_overlap_s = max(
            0.0,
            predicted_device_time_s + launch_critical_path_s - duration,
        )
    return ExecutionTimeline(
        tuple(intervals),
        duration,
        tuple(block_repeat_timelines),
        pool_activity,
        reserved_resource_activity,
        tuple(
            (call.call_id, call_occurrence_counts[call.call_id])
            for call in calls
        ),
        tuple(sorted(
            terminal_state["contributions"].items()
        )),
        terminal_state["critical_call_count"],
        critical_path_unique,
        predicted_device_time_s,
        launch_cpu_time_s,
        launch_critical_path_s,
        host_device_overlap_s,
        eager_dispatch_count,
        graph_replay_count,
        tuple(sorted(launch_kinds)),
        tuple(host_intervals),
        runtime_graph_mode,
        max(host_ready_by_lane.values(), default=origin_time_s) - origin_time_s,
        origin_time_s=origin_time_s,
    )
