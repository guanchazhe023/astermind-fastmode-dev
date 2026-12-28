"""One simulation clock shared by OrbitServe, AsterMind and communication.

The timeline is deliberately small at its public interface: every subsystem
registers an absolute-time event and the timeline executes events in
``(time, priority, sequence)`` order. In request mode, private Cell queues
advance only inside Engine grants on this same integer clock.
"""

from __future__ import annotations

import heapq
import itertools
import math
from functools import partial
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from typing import Any, Protocol
from astermind.engine.clock import CLOCK, Time, ClockLog
from astermind.engine.record_store import ClockRecords

EventCallback = Callable[[], None]


def nanoseconds(seconds):
    """Map host seconds to the next native tick without float multiplication."""
    if isinstance(seconds, Time):
        return (seconds.ticks + 10**9 - 1) // 10**9
    return int(
        (Decimal(str(seconds)) * 1_000_000_000).to_integral_value(
            rounding=ROUND_CEILING
        )
    )


@dataclass(frozen=True)
class TimelineEvent:
    time_s: float
    priority: int
    sequence: int
    kind: str
    owner_id: str | None = None
    metadata: dict[str, Any] | None = None


class GlobalTimeline:
    """The single timing authority for one simulation run."""

    def __init__(self, *, start_s: float = 0.0, host=None):
        if not math.isfinite(start_s) or start_s < 0:
            raise ValueError("timeline start must be finite and nonnegative")
        self._now_s = Time(start_s)
        self._host = host
        self._pending = 0
        self._sequence = itertools.count()
        self._queue: list[tuple[float, int, int, TimelineEvent, EventCallback]] = []
        self.events: list[dict[str, Any]] = ClockLog()
        self._stopped = False
        self._current_event = None

    @property
    def current_event(self) -> TimelineEvent | None:
        event = self._current_event
        if type(event) is tuple:
            # A private, indexed kernel callback stores the public record
            # in clock format. Only explicit observers need the wrapper.
            event = self._current_event = TimelineEvent(self._host.now, *event[1:])
        return event

    @current_event.setter
    def current_event(self, value):
        self._current_event = value

    def kernel_queue(self):
        """Bind the indexed executor to this exact offline event heap.

        It issues the same two event kinds in dependency order. A public
        observer or custom scheduler always gets the ordinary interface.
        Neither public schedule() nor its return value changes.
        """
        host = self._host
        if (type(self) is not GlobalTimeline or type(self.events) is not ClockRecords
                or not getattr(host, "_integer_keys", False) or host.controller
                or type(host.log) is not ClockRecords or "schedule" in vars(self)
                or "push" in vars(host)):
            return None
        from .events import _EventEngine
        if type(host).push is not _EventEngine.push:
            return None
        return self._enqueue_kernel

    def _enqueue_kernel(self, at, begin, callback, index):
        host = self._host
        if at < host.now.ticks:
            raise ValueError("cannot schedule a past kernel event")
        priority, kind = (3, "kernel:start") if begin else (1, "kernel:complete")
        stamp = (at, priority, next(self._sequence), kind, None, None)
        self._pending += 1
        host.sequence += 1
        heapq.heappush(host.heap, (at, 30 + priority, host.sequence, "external_callback",
                                  None, partial(self._dispatch_kernel, stamp, callback, index)))

    def _dispatch_kernel(self, stamp, callback, index):
        self._pending -= 1
        self.events._append_stamped(stamp)
        self._current_event = stamp
        try:
            callback(index)
        finally:
            self._current_event = None

    @property
    def now_s(self) -> float:
        return self._now_s if self._host is None else self._host.now

    @property
    def now_ns(self) -> float:
        return self.now_s * 1e9

    @property
    def pending_count(self) -> int:
        return len(self._queue) if self._host is None else self._pending

    def reserve_observer_ids(self, count):
        """Keep request timeline sequence numbers stable in Fast summaries."""
        if self._host is None or self._host.controller is not None:
            raise RuntimeError("only an offline host may omit hop observations")
        for _ in range(count):
            next(self._sequence)
        self._host.sequence += count

    def enqueue_offline_arrivals(self, requests, priority, arrive):
        """Merge a known input stream into the existing heap one event at a time.

        Reserve *all* original IDs up front, including for unsorted input.
        The next arrival is enqueued before calling arrive(), so coincident
        callbacks see the original pending count, tick and tie order.
        """
        host = self._host
        if (host is None or host.controller is not None or not host._integer_keys
                or host.now or not getattr(self.events, "count_only", False)):
            raise RuntimeError("lazy arrivals require a fresh offline summary")
        count = len(requests)
        if not count:
            return
        base = next(self._sequence)
        self._sequence = itertools.count(base + count)
        serial = host.sequence + 1
        host.sequence += count
        self._pending += count
        order = iter(sorted(range(count), key=lambda i: requests[i].arrival_ns))

        def enqueue():
            i = next(order, None)
            if i is None:
                return
            request = requests[i]
            def dispatch():
                self._pending -= 1
                self.events.count += 1
                self.current_event = TimelineEvent(host.now, priority, base + i, f"arrival:{request.id}")
                try:
                    enqueue()
                    arrive(request)
                finally:
                    self.current_event = None
            heapq.heappush(host.heap, (request.arrival_ns * 10**9, 30 + priority,
                                      serial + i, "external_callback", None, dispatch))
        enqueue()

    def schedule(
        self,
        at_s: float,
        priority: int,
        kind: str,
        callback: EventCallback,
        *,
        owner_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TimelineEvent:
        at_s = at_s if isinstance(at_s, Time) else Time(at_s)
        now = self.now_s
        if (at_s.ticks < now.ticks if type(at_s) is type(now) is Time else at_s < now):
            raise ValueError("cannot schedule a past or nonfinite event")
        if type(priority) is not int:
            raise TypeError("event priority must be an integer")
        if not isinstance(kind, str) or not kind:
            raise ValueError("event kind must be nonempty")
        if not callable(callback):
            raise TypeError("event callback must be callable")
        sequence = next(self._sequence)
        event = TimelineEvent(at_s, priority, sequence, kind, owner_id, metadata)
        if self._host is not None:
            self._pending += 1

            def dispatch():
                self._pending -= 1
                if (type(self.events) is ClockRecords and not isinstance(event.owner_id, Time)
                        and not isinstance(event.metadata, Time)):
                    self.events.dispatch(self._host.now, event)
                else:
                    self.events.append(
                        {
                            "time_s": self._host.now,
                            "priority": event.priority,
                            "sequence": event.sequence,
                            "event": event.kind,
                            "owner_id": event.owner_id,
                            "metadata": event.metadata,
                        }
                    )
                self.current_event = event
                try:
                    callback()
                finally:
                    self.current_event = None

            # Physical updates and hop completions precede native Cell work.
            self._host.push(at_s, 30 + priority, "external_callback", payload=dispatch)
            return event
        heapq.heappush(
            self._queue,
            (event.time_s, event.priority, event.sequence, event, callback),
        )
        return event

    def schedule_after(
        self,
        delay_s: float,
        priority: int,
        kind: str,
        callback: EventCallback,
        **event_fields: Any,
    ) -> TimelineEvent:
        if not math.isfinite(delay_s) or delay_s < 0:
            raise ValueError("event delay must be finite and nonnegative")
        return self.schedule(
            self.now_s + delay_s,
            priority,
            kind,
            callback,
            **event_fields,
        )

    def stop(self) -> None:
        if self._host is not None:
            raise RuntimeError("the host owns the Runtime event loop")
        self._stopped = True

    def run(
        self,
        *,
        until_s: float | None = None,
        max_events: int = 1_000_000,
    ) -> dict[str, Any]:
        if self._host is not None:
            raise RuntimeError("advance the host Runtime, not a second Cell event loop")
        if until_s is not None and (not math.isfinite(until_s) or until_s < self.now_s):
            raise ValueError("invalid event horizon")
        if type(max_events) is not int or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        handled = 0
        self._stopped = False
        while self._queue and not self._stopped:
            if until_s is not None and self._queue[0][0] > until_s:
                break
            if handled >= max_events:
                raise RuntimeError("event limit reached; simulation did not drain")
            _, _, _, event, callback = heapq.heappop(self._queue)
            self._now_s = event.time_s
            self.events.append(
                {
                    "time_s": event.time_s,
                    "priority": event.priority,
                    "sequence": event.sequence,
                    "event": event.kind,
                    "owner_id": event.owner_id,
                    "metadata": event.metadata,
                }
            )
            self.current_event = event
            try:
                callback()
            finally:
                self.current_event = None
            handled += 1
        if until_s is not None and not self._stopped:
            self._now_s = Time(until_s)
        return self.report()

    def report(self) -> dict[str, Any]:
        return {
            'clock': CLOCK,
            'time_ticks': str(self.now_s.ticks),
            "time_s": self.now_s,
            "handled_events": len(self.events),
            "pending_events": self.pending_count,
            "stopped": self._stopped,
        }


class CellRuntimeProtocol(Protocol):
    cell_id: str

    def submit_ready_request(self, request: Any) -> None: ...

    def snapshot(self) -> dict[str, Any]: ...


class CellManager:
    """Own Cell registrations and dispatch onto the shared timeline."""

    def __init__(self, timeline: GlobalTimeline):
        self.timeline = timeline
        self._cells: dict[str, CellRuntimeProtocol] = {}

    @property
    def cell_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._cells))

    def register(self, cell: CellRuntimeProtocol) -> None:
        cell_id = getattr(cell, "cell_id", None)
        if not isinstance(cell_id, str) or not cell_id:
            raise ValueError("Cell runtime requires a nonempty cell_id")
        if cell_id in self._cells:
            raise ValueError(f"duplicate Cell runtime: {cell_id}")
        self._cells[cell_id] = cell

    def get(self, cell_id: str) -> CellRuntimeProtocol:
        try:
            return self._cells[cell_id]
        except KeyError as exc:
            raise KeyError(f"unknown Compute Cell: {cell_id}") from exc

    def submit(self, cell_id: str, request: Any, *, at_s: float) -> TimelineEvent:
        cell = self.get(cell_id)
        return self.timeline.schedule(
            at_s,
            0,
            "request_dispatched_to_cell",
            lambda: cell.submit_ready_request(request),
            owner_id=cell_id,
            metadata={"request_id": getattr(request, "request_id", None)},
        )

    def snapshots(self) -> dict[str, dict[str, Any]]:
        return {cell_id: self._cells[cell_id].snapshot() for cell_id in self.cell_ids}


class SchedulingPolicy(Protocol):
    def select_cell(
        self,
        request: Any,
        cell_snapshots: dict[str, dict[str, Any]],
    ) -> str: ...


class GlobalScheduling:
    """Select a Cell from one consistent global-state snapshot."""

    def __init__(self, cells: CellManager, policy: SchedulingPolicy):
        if not hasattr(policy, "select_cell"):
            raise TypeError("global scheduling policy must provide select_cell()")
        self.cells = cells
        self.policy = policy

    def dispatch(self, request: Any, *, at_s: float | None = None) -> str:
        selected = self.policy.select_cell(request, self.cells.snapshots())
        ready_at = self.cells.timeline.now_s if at_s is None else Time(at_s)
        self.cells.submit(selected, request, at_s=ready_at)
        return selected


class FixedCellScheduling:
    """Standalone AsterMind policy: always use its only configured Cell."""

    def __init__(self, cell_id: str):
        if not cell_id:
            raise ValueError("fixed Cell ID must be nonempty")
        self.cell_id = cell_id

    def select_cell(
        self,
        request: Any,
        cell_snapshots: dict[str, dict[str, Any]],
    ) -> str:
        if self.cell_id not in cell_snapshots:
            raise KeyError(f"fixed Compute Cell is unavailable: {self.cell_id}")
        return self.cell_id


__all__ = [
    "CellManager",
    "FixedCellScheduling",
    "GlobalScheduling",
    "GlobalTimeline",
    "SchedulingPolicy",
    "TimelineEvent",
]
