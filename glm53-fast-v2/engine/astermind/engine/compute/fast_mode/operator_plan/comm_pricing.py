"""Price a TP8 Ring and two symmetric PP waves on the fixed two-satellite layout."""

import time
from dataclasses import replace
from functools import lru_cache

from astermind.engine.comm.flow_replay import Cross

from ..quote import BatchCommunication
from .predictor import T, ps

Wire = T * 4


class FlowNet(Cross):
    def bind(self, ex):
        # Only physical layout stays bound. The old compute programs and table are not read.
        self.pr = ex.pricing
        self.q = BatchCommunication(ex.comm)
        ex.fixed._initialize(self.q)
        self.lanes = []
        for j in range(8):
            lane, cross = ex.fixed.lanes(
                self.q, self.pr.devices[j], self.pr.devices[8 + j]
            )
            assert cross and lane.fixed_ticks == 10**12
            self.lanes.append(lane)
        assert len(set(self.lanes)) == 1
        self.inter = self.lanes[0]
        self.local_s = self.cross_s = 0.0
        self.repeat = False
        self.bound = True
        if self.bound:
            # Bind hardware/policy only. No payload or batch cost retained.
            from types import SimpleNamespace

            self.rules = {}
            for second, ranks in enumerate((tuple(range(8)), tuple(range(8, 16)))):
                for name in ("all_reduce", "all_gather"):
                    self.rules[name, bool(second)] = ex.fixed._operation(
                        self.q, SimpleNamespace(operation=name, ranks=ranks)
                    )

    @lru_cache(0)
    def ring(self, op, n, second):
        if self.bound:
            ticks = self.rules[op, second](n, {})
            if ticks is not None:
                return (ticks + ps - 1) // ps
        ranks = tuple(range(8, 16)) if second else tuple(range(8))
        item = replace(self.pr._operator(op, ranks, n), algorithm="ring")
        # Bypass BatchCommunication's per-operator prices entirely.
        return (self.q._price(item).ticks + ps - 1) // ps

    @lru_cache(0)
    def plan(self, n, logits):
        t = time.perf_counter()
        ar = self.ring("all_reduce", 12288 * n, False)
        ag = self.ring("all_gather", 1536 * n, True)
        cols = self.ring("all_gather", 38720 * logits, True) if logits else 0
        if self.repeat:
            for i in range(156):
                assert self.ring("all_reduce", 12288 * n, i >= 75) == ar
            assert self.ring("all_gather", 1536 * n, True) == ag
        t1 = time.perf_counter()

        # Eight distinct flows on one directed link. Join all lanes at the barrier.
        def wave():
            fixed = self.inter.fixed_ticks
            demands = (
                [self.inter.ticks(1536 * n, {}) - fixed] * 8
                if self.bound
                else [lane.ticks(1536 * n, {}) - fixed for lane in self.lanes]
            )
            return (fixed + self.wave(demands, 1) + ps - 1) // ps

        pp = wave()
        if self.repeat:
            assert wave() == pp
        t2 = time.perf_counter()
        self.local_s += t1 - t
        self.cross_s += t2 - t1
        self.wire_s += t2 - t
        return Wire(ar, pp, ag, cols)
