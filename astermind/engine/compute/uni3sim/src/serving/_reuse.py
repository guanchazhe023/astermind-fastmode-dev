"""Accounting for structures actually consumed by a scheduled Serving step."""

from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps


_REMOVED_OPTIONS = frozenset({
    "execution_mode", "serving_execution_mode", "fresh_kernel_predictions",
    "compile_device_schedule", "group_source_calls",
    "glm_mtp_structural_reuse", "glm_ordinary_structural_reuse",
})


_REMOVED_OPTIONS = _REMOVED_OPTIONS.union(name.replace("_", "-") for name in _REMOVED_OPTIONS)


def reject_removed_serving_options(options):
    """Fail before constructing model state, including for an explicit None."""
    removed = _REMOVED_OPTIONS.intersection(options)
    if removed:
        raise TypeError(
            f"Remove retired Serving option(s) {', '.join(sorted(removed))}. "
            "Choose compute and step_retention. Use trace_memory_accesses "
            "for detailed memory bindings. Reuse and per-step prediction are automatic.")


def check_serving_options(function, *, retired_mode_position=None):
    """Keep retired keywords out of public signatures while explaining migration."""
    @wraps(function)
    def checked(*args, **kwargs):
        reject_removed_serving_options(kwargs)
        if retired_mode_position is not None and len(args) > retired_mode_position:
            reject_removed_serving_options(("execution_mode",))
        return function(*args, **kwargs)
    return checked


# Scoped by AsterMind Detail for each reference step and reset on every exit.
_BYPASS_REUSE = ContextVar("serving_test_bypass_reuse", default=False)
_FAST_GLM_PP = ContextVar("astermind_fast_glm_pp", default=False)
_CURRENT_STEP = ContextVar("serving_step_reuse", default=None)
_STAGES = ("step_operator_graph", "physical_kernel_plan", "timeline")


@dataclass
class _Step:
    step_operator_graph: tuple = (False, "unrecorded_source")
    physical_kernel_plan: tuple = (False, "ordinary_lowering")
    timeline: tuple = (False, "explicit_intervals")


def source_lookup(*, found, populated):
    """A lookup alone never proves that the current frame could be bound."""
    step = _CURRENT_STEP.get()
    if step is not None and step.step_operator_graph != (False, "binding_declined"):
        # Preserve a declined program across secondary key misses. Only a
        # successful bind can supersede the reason for rebuilding this step.
        reason = "binding_declined" if found else "source_key_miss" if populated else "cold_source"
        step.step_operator_graph = False, reason


def bound_source(source):
    """Called only when returning a successfully rebound, previously stored body."""
    step = _CURRENT_STEP.get()
    if step is not None and source is not None:
        step.step_operator_graph = True, "source_bound"
    return source


def plan_decision(reused, reason):
    step = _CURRENT_STEP.get()
    if step is not None:
        step.physical_kernel_plan = reused, reason


def timeline_decision(reused, reason):
    step = _CURRENT_STEP.get()
    if step is not None:
        step.timeline = reused, reason


class StepReuse:
    """One decision per stage per completed execute_step, including DMA steps."""

    def __init__(self):
        self.counts = Counter()
        self.last = None

    def record(self, step):
        self.last = step
        self.counts.update((name, *getattr(step, name)) for name in _STAGES)

    def snapshot(self):
        result = {}
        for stage in _STAGES:
            hits, misses = {}, {}
            for (name, reused, reason), count in self.counts.items():
                if stage == name:
                    (hits if reused else misses)[reason] = count
            result[stage] = dict(reuses=sum(hits.values()), rebuilds=sum(misses.values()),
                                 reuse_reasons=hits, rebuild_reasons=misses)
        result["steps"] = result["step_operator_graph"]["reuses"] + result["step_operator_graph"]["rebuilds"]
        return result


def observe_step(execute):
    """Publish receipts only after the entire step, including state updates."""
    @wraps(execute)
    def observed(context, schedule, *args, **kwargs):
        step = _Step()
        if _BYPASS_REUSE.get():
            step.step_operator_graph = step.physical_kernel_plan = step.timeline = (False, "test_bypass")
        token = _CURRENT_STEP.set(step)
        try:
            if _BYPASS_REUSE.get():
                from .kernel_lowering.execution_timeline import experiment_cache_scope
                # Isolate ephemeral compiler/Host layout records. Scheduler,
                # workspace, KV, capture and proposer histories stay live.
                with experiment_cache_scope():
                    result = execute(context, schedule, *args, **kwargs)
            else:
                result = execute(context, schedule, *args, **kwargs)
            if schedule.is_transfer_only and not _BYPASS_REUSE.get():
                step.step_operator_graph = False, "transfer_only"
            context._step_reuse.record(step)
            return result
        finally:
            _CURRENT_STEP.reset(token)
    return observed
