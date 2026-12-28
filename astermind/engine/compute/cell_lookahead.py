"""One bounded, private prefix of the next native Cell grant.

Only a running batch may start a prefix. Before its first completion (or
failure) internal kernel/ISL ticks cannot change admission, residency or
request state. Record those ticks to answer earlier Engine cuts exactly.
The final tick, including all its zero-delay callbacks, is kept private
until the Engine grants it. There is no replay of native scheduler actions.
"""
from bisect import bisect_left
from collections import Counter

MAX_TICKS = 8192


def communication_counts(private):
    if private is not None:
        return private.operators, private.reuses, private.runtime.stats["rate_allocations"]


def add_communication(counts, before, after):
    counts["cell_isl_operators"] += after[0] - before[0]
    counts["cell_isl_logical_operators"] += after[0] - before[0]
    counts["cell_isl_reuses"] += after[1] - before[1]
    counts["cell_isl_allocations"] += after[2] - before[2]


class PrivatePrefix:
    def __init__(self, previous, private):
        self.visible = {k: previous[k] for k in (
            "active_ticks", "active_since", "kv", "blocked", "worker_stats")}
        self.before = communication_counts(private)
        self.times = []
        self.counters = []
        self.index = 0

    def run(self, worker, until, private, pending):
        loop = worker.loop
        initial = worker._inflight

        def checkpoint():
            self.times.append(loop.now_s)
            if private is not None:
                self.counters.append(communication_counts(private))

        def pause():
            # A timestamp is indivisible. Include next dispatch at the same tick.
            if loop.next_at <= loop.now_s:
                return False
            checkpoint()
            return (worker._inflight is not initial or worker._pause()
                    or len(self.times) >= MAX_TICKS
                    or (len(self.times) % 64 == 0 and pending()))

        loop.run_before(until, pause)
        if not self.times or self.times[-1] != loop.now_s:
            checkpoint()

    def take(self, now, limit, arrivals, replies):
        if now != self.times[self.index] or arrivals or replies:
            raise RuntimeError("private Cell prefix crossed an input or topology boundary")
        if limit is None or self.times[-1] < limit:
            return None
        cut = bisect_left(self.times, limit, self.index)
        if cut <= self.index:
            raise RuntimeError("invalid exclusive Cell grant")
        self.index = cut
        counts = Counter()
        if self.before is not None:
            after = self.counters[cut-1]
            add_communication(counts, self.before, after)
            self.before = after
        return dict(self.visible, at=self.times[cut-1], next_at=self.times[cut],
                    sessions=(), starts=[], completed=[], failures=[], outputs=[],
                    releases=[], receipts=(), relay=None, peak=self.visible["kv"],
                    counts=counts, tokens=Counter(), hits=Counter(), content=Counter())
