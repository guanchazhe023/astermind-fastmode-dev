"""Optional probes and jiateng's scoped allocation policy, limited to the parent."""

import cProfile
import gc
from collections import Counter
from contextlib import ExitStack, contextmanager
from time import perf_counter

from astermind.engine.simulation import _table_event_allocations


@contextmanager
def observe(profile, boost):
    metrics = {"before": gc.get_threshold(), "collections": Counter(), "seconds": Counter()}
    started = {}

    def audit(when, info):
        now = perf_counter()
        generation = info["generation"]
        if when == "start":
            started[generation] = now
        elif generation in started:
            metrics["seconds"][generation] += now - started.pop(generation)
            metrics["collections"][generation] += 1

    with ExitStack() as stack:
        stack.enter_context(_table_event_allocations(boost))
        metrics["active"] = gc.get_threshold()
        gc.callbacks.append(audit)
        stack.callback(gc.callbacks.remove, audit)
        if profile:
            run = cProfile.Profile()
            run.enable()
            stack.callback(run.disable)
        yield metrics
    if profile:
        run.dump_stats(str(profile))
    metrics["after"] = gc.get_threshold()
