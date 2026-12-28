"""Price a TP8 Ring and two symmetric PP waves on the fixed two-satellite layout."""

from copy import copy
from dataclasses import replace

from astermind.engine.comm.flow_replay import Cross

from ..comm_reuse import BoundCommunicationPlan
from ..quote import BatchCommunication
from .predictor import T, ps

Wire = T * 4


class FlowNet(Cross):
    def bind(self, ex, internal):
        # Only physical layout stays bound. The old compute programs and table are not read.
        # Local TP rings have no background traffic. The PP waves use solve_isl,
        # while actual request transfers stay on the live W41 allocator.
        assert ex.comm.shared_bandwidth and internal.network is ex.comm.network
        self.pr = copy(ex.pricing)
        self.pr.runtime = internal
        self.q = BatchCommunication(internal)
        fixed = BoundCommunicationPlan(self.pr)
        fixed._initialize(self.q)
        self.lanes = []
        for j in range(8):
            lane, cross = fixed.lanes(
                self.q, self.pr.devices[j], self.pr.devices[8 + j]
            )
            assert cross and lane.fixed_ticks == 10**12
            self.lanes.append(lane)
        assert len(set(self.lanes)) == 1
        self.inter = self.lanes[0]
        from types import SimpleNamespace

        self.rules = {}
        for second, ranks in enumerate((tuple(range(8)), tuple(range(8, 16)))):
            for name in ("all_reduce", "all_gather"):
                self.rules[name, bool(second)] = fixed._operation(
                    self.q, SimpleNamespace(operation=name, ranks=ranks)
                )

    def ring(self, op, n, second):
        ticks = self.rules[op, second](n, {})
        if ticks is not None:
            return (ticks + ps - 1) // ps
        ranks = tuple(range(8, 16)) if second else tuple(range(8))
        item = replace(self.pr._operator(op, ranks, n), algorithm="ring")
        # Bypass BatchCommunication's per-operator prices entirely.
        return (self.q._price(item).ticks + ps - 1) // ps

    def plan(self, n, logits):
        ar = self.ring("all_reduce", 12288 * n, False)
        ag = self.ring("all_gather", 1536 * n, True)
        cols = self.ring("all_gather", 38720 * logits, True) if logits else 0

        fixed = self.inter.fixed_ticks
        demands = [lane.ticks(1536 * n, {}) - fixed for lane in self.lanes]
        pp = (fixed + self.wave(demands, 1) + ps - 1) // ps
        return Wire(ar, pp, ag, cols)
