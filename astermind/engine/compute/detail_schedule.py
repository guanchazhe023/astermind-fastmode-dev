"""Exact request-mode execution of SysPrism plans without per-kernel trace rows."""
from heapq import heappop, heappush
from itertools import count

from astermind.engine.clock import Time, ticks
from .cell_compute import TimedCall, TimedPlan


class RequestPlan(TimedPlan):
    """Private DP1 result. Only live ISL calls need a public transfer object."""
    __slots__ = ()


class _Layout:
    """Immutable logical occurrences in the same order as the tracing executor."""

    def __init__(self, plan, resources, token):
        from .sysprism.src.serving.kernel_lowering.execution_timeline import (
            _logical_schedule, _plan_schedule_inputs,
        )
        self.token = token
        last, slots = {}, {}
        self.keys, self.counts, self.successors, self.roots = [], [], [], []
        for key, deps, _, _ in _logical_schedule(plan, *_plan_schedule_inputs(plan)):
            parents = {slots[dep] for dep in deps}
            slot = len(slots)
            for resource in resources[key[0]]:
                if resource in last:
                    parents.add(last[resource])
                last[resource] = slot
            if not parents:
                self.roots.append(slot)
            for parent in parents:
                self.successors[parent].append(slot)
            self.counts.append(len(parents))
            self.successors.append([])
            self.keys.append(key)
            slots[key] = slot
        if not slots or len(slots) != plan.logical_call_count:
            raise RuntimeError("incomplete SysPrism request schedule")


def request_plan(result, owners, bridge, transfer):
    """Use only SysPrism's verified schedule identity. Always read the new prices and wire payloads."""
    from src.kernel.kernel_spec import KernelKind
    from .sysprism.src.serving.kernel_lowering.execution_timeline import (
        _device_structure_token, _plan_resource_index,
    )
    plan = result.physical_kernel_plan
    calls = {}
    resources = None
    if len(set(owners.values())) > 1:
        positions = plan._transfer_positions()
        candidates = plan.calls if positions is None else (plan.calls[i] for i in positions)
        for call in candidates:
            spec = call.kernel_spec
            if spec.kind.name != "COMMUNICATION":
                continue
            src = spec.transfer
            ranks = ((src.source_rank, src.destination_rank)
                     if src.operation == "send_recv" else src.participants)
            if len({owners[call.pool_name, rank] for rank in ranks}) <= 1:
                continue
            if resources is None:
                resources = _plan_resource_index(plan)
            calls[call.call_id] = TimedCall(call.call_id, call.pool_name, call.rank,
                KernelKind.COMMUNICATION, resources[call.call_id], None, spec.hardware_id, transfer(src))
    if not calls:
        # SysPrism already evaluated all dependencies and local resource overlap.
        return RequestPlan({}, (), None, {"duration": result.execution_timeline.duration_s})

    token = _device_structure_token(plan)
    layout = bridge.request_layout
    if token is None or layout is None or layout.token is not token:
        layout = _Layout(plan, resources, token)
        if token is not None:
            bridge.request_layout = layout

    # Deduplicate exact clock conversions within this batch only.
    prices, converted = [], {}
    for name, _ in layout.keys:
        if name in calls:
            prices.append(None)
            continue
        value = result.predictions[name].t_total_s
        if type(value) is not float:
            prices.append(ticks(value))
        else:
            if value not in converted:
                converted[value] = ticks(value)
            prices.append(converted[value])
    return RequestPlan(calls, _Run(layout, prices), None, {})


class DetailQueue:
    """Same Cell event order as LocalQueue, with integer slots for private kernels.

    Kernel events share one heap with callbacks. Only callbacks and external
    transfers need a Time object, never the internal dependency counters.
    """
    def __init__(self):
        self._now = 0
        self.events = []
        self.serial = count()

    @property
    def now_s(self):
        # A multi-Cell lookahead checkpoint can observe any kernel boundary.
        return Time.from_ticks(self._now)

    @now_s.setter
    def now_s(self, value):
        self._now = value.ticks

    @property
    def next_at(self):
        return Time.from_ticks(self.events[0][0]) if self.events else None

    def schedule(self, at, priority, kind, callback, **fields):
        if at < self.now_s:
            raise RuntimeError("Cell callback scheduled in the past")
        heappush(self.events, (at.ticks, priority, next(self.serial), callback, None))

    def run_before(self, limit, pause):
        events = self.events
        boundary = limit.ticks if limit is not None else None
        now = self._now
        while events:
            at = events[0][0]
            if (boundary is not None and at >= boundary) or (at > now and pause()):
                break
            now, priority, _, task, slot = heappop(events)
            self._now = now
            if slot is None:
                task()
            elif task.state["alive"]:
                if priority == 1:
                    task.release(slot, now)
                elif task.prices[slot] is None:
                    task.submit(slot)
                else:
                    heappush(events, (now + task.prices[slot], 1, next(self.serial), task, slot))


class _Run:
    """All propagation uses fresh prices. Only real ISL completions release remote nodes."""

    def __init__(self, layout, prices):
        self.layout = layout
        self.prices = prices

    def start(self, executor, step_id, pool_name, execution, calls, state, publish):
        self.executor, self.state, self.publish = executor, state, publish
        self.loop = executor.loop
        self.pending = self.layout.counts.copy()
        self.remaining = len(self.pending)
        self.prefix = f"{executor.cell_id}/{pool_name}/{step_id}/"
        self.operators = {name: executor._operator(call, execution, step_id)
                          for name, call in calls.items()}
        for slot in self.layout.roots:
            self.arm(slot, self.loop.now_s.ticks)

    def arm(self, slot, now):
        heappush(self.loop.events, (now, 3, next(self.loop.serial), self, slot))

    def submit(self, slot):
        name, occurrence = self.layout.keys[slot]
        self.executor._submit_batch_task(self.state, self.operators[name],
            lambda estimate: self.release(slot, self.loop.now_s.ticks),
            f"{self.prefix}{name}/{occurrence}")

    def release(self, slot, now):
        if not self.state["alive"]:
            return
        for child in self.layout.successors[slot]:
            self.pending[child] -= 1
            if not self.pending[child]:
                self.arm(child, now)
        self.remaining -= 1
        if not self.remaining:
            self.loop.schedule(Time.from_ticks(now), 1, "batch:complete", self.publish,
                               owner_id=self.executor.cell_id)
