"""Cell-owned unpriced kernel topologies. Keep no step IDs, operands or times."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .kernel_plan import KernelPlan


active_slot = ContextVar("current_kernelplan_slot", default=None)


def _bind(calls, order, context=None):
    # Only used for validated, non-recurrent native calls. Like bind_kernel_specs,
    # retain an immutable view of this invocation without re-sorting the graph.
    plan = object.__new__(KernelPlan)
    object.__setattr__(plan, "calls", calls)
    object.__setattr__(plan, "block_repeats", ())
    object.__setattr__(plan, "memory_context", context)
    object.__setattr__(plan, "wide_ep_source_nodes", None)
    object.__setattr__(plan, "_topological_calls", tuple(calls[i] for i in order))
    object.__setattr__(plan, "_template_order", order)
    return plan


@dataclass(frozen=True, slots=True)
class Topology:
    parents: tuple
    levels: tuple
    order: tuple

    @classmethod
    def compile(cls, plan):
        index = {c.call_id: i for i, c in enumerate(plan.calls)}
        parents = tuple(tuple(index[name] for name in c.dependencies) for c in plan.calls)
        order = tuple(index[c.call_id] for c in plan.topological_order())
        levels = [0] * len(order)
        for i in order:
            if parents[i]:
                levels[i] = 1 + max(levels[j] for j in parents[i])
        return cls(parents, tuple(levels), order)

    def bind(self, calls, stats, phase):
        # Lowering emits producers before consumers. Match the prefix in slot
        # coordinates, even if every call ID and tensor changed with the step.
        ids = tuple(c.call_id for c in calls)
        if len(set(ids)) != len(ids):
            raise ValueError("kernel call IDs must be unique")
        prefix = 0
        for call, parents in zip(calls, self.parents):
            if len(call.dependencies) != len(parents):
                break
            for name, pos in zip(call.dependencies, parents):
                if pos >= prefix or ids[pos] != name:
                    break
            else:
                prefix += 1
                continue
            break
        stats["reused_slots"] += prefix
        stats["total_slots"] += len(calls)
        if prefix == len(calls) == len(self.parents):
            stats[phase + "_hits"] += 1
            return _bind(calls, self.order)
        if not prefix:
            return None

        # Dynamic tail (e.g. a different logits selection). Kahn's native
        # ordering emits one ready wave at a time, breaking ties by position.
        # Only compute new levels after the divergence. Keep the template fixed.
        levels = dict(zip(ids, self.levels[:prefix]))
        waves = {}
        for i, call in enumerate(calls):
            if i < prefix:
                level = self.levels[i]
            else:
                if any(name not in levels for name in call.dependencies):
                    return None  # delegate invalid or non-forward edges to native validation
                level = 1 + max((levels[name] for name in call.dependencies), default=-1)
                levels[call.call_id] = level
            waves.setdefault(level, []).append(i)
        order = tuple(i for level in sorted(waves) for i in waves[level])
        stats[phase + "_partial_hits"] += 1
        return _bind(calls, order)


class PlanSlot:
    def __init__(self, phase, stats):
        self.name = phase
        self.stats = stats
        self.topology = None

    def lower(self, calls):
        calls = tuple(calls)
        if self.topology is None:
            plan = KernelPlan(calls)
            self.topology = Topology.compile(plan)
            self.stats[self.name + "_builds"] += 1
            object.__setattr__(plan, "_template_order", self.topology.order)
            return plan
        result = self.topology.bind(calls, self.stats, self.name)
        if result is None:
            self.stats[self.name + "_fallbacks"] += 1
            return KernelPlan(calls)
        return result

    @staticmethod
    def bind_memory(plan, context):
        calls = tuple(context.bind_call(call) for call in plan.calls)
        # Memory binding replaces operands, never call locations or predecessors.
        if any(a.call_id != b.call_id or a.dependencies != b.dependencies
               for a, b in zip(plan.calls, calls)):
            raise ValueError("memory binding changed kernel topology")
        return _bind(calls, plan._template_order, context)


class PlanTemplates:
    def __init__(self):
        self.stats = Counter()
        self.slots = {key: PlanSlot(key, self.stats) for key in ("prefill", "decode", "mixed")}

    @contextmanager
    def phase(self, schedule):
        kinds = {r.phase for r in schedule.requests}
        name = "mixed" if kinds == {"prefill", "decode"} else next(iter(kinds), None)
        token = active_slot.set(self.slots.get(name))
        try:
            yield
        finally:
            active_slot.reset(token)
