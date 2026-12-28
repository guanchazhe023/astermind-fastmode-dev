"""W41 executor adapter. Only the communication quote can span logical steps."""

import json
from functools import lru_cache
from pathlib import Path

from astermind.engine.clock import Time

from ..predictor import BatchEstimate, Row
from .comm_pricing import FlowNet
from .comm_reuse import DecodeCommunication
from .predictor import (
    Input,
    Result,
    duration,
)
from .predictor import rows as rows_for_policy


class Batch:
    dp = 1

    def __init__(self, ex, model, internal):
        assert ex._small_batch_cache is None and not ex.link_contention
        assert (
            ex.predictor.dp == 1
            and ex.pricing.program.tp == 8
            and len(ex.pricing.devices) == 16
        )
        self.profile = model
        self.schedule = lru_cache(maxsize=256)(self.schedule)
        self.cpu = json.loads(
            Path(__file__).with_name("nvidia_h200_vllm030_native_cpu.json").read_bytes()
        )
        self.pending = None
        self.steps = self.wire_hits = 0
        self.out = Result()
        self.net = FlowNet()
        self.net.bind(ex, internal)
        self.communication = DecodeCommunication(self.net)
        ex.predictor.estimate = self.estimate
        ex._price = self.price
        ex.compute_timing_reference = "tp8_pp2_rep_rank_op_w41"

    def price(self, components):
        item, delta = self.pending
        assert item is components
        self.pending = None
        return delta, None, "tp_dag_ring_isl"

    def schedule(self, p, d):
        plan = update = 0.0
        for n, prefill in ((p, True), (d, False)):
            if not n:
                continue
            phase = self.cpu["service_time_s"]
            if prefill:
                phase = phase["prefill"]
            plan = max(
                plan, phase["plan"]["intercept"] + n * phase["plan"]["per_request"]
            )
            update = max(
                update,
                phase["update"]["intercept"] + n * phase["update"]["per_request"],
            )
        return round((plan + update) * 1e12)

    def chain(self, sizes, refs, limit, tick, fence, cid):
        for i in range(limit):
            values = tuple(Row("decode", 1, h + i, j) for _, _, _, h, j in refs)
            v = self.estimate(values)
            wire, _, _ = self.price(v)
            tick += Time(sum(v.stage_compute_s) + wire).ticks
            if not fence.permits(cid, Time.from_ticks(tick)):
                break
        return i + 1, tick

    def estimate(self, rows, *, runtime_detail=False):
        assert not runtime_detail and self.pending is None
        inp = Input()
        for r in rows:
            assert r.replica == 0
            d = int(r.phase == "decode")
            inp[d] += r.query
            inp[2 + d] += r.history if d else r.query * (2 * r.history + r.query)
            inp[4] += r.logits
        n = inp[0] + inp[1]
        l = inp[4]
        sched = self.schedule(0, len(rows)) if inp[1] else self.schedule(len(rows), 0)
        typ = "M" if inp[0] and inp[1] else "P" if inp[0] else "D"
        w, hit = self.communication.quote(typ, n, l)
        rows_for_policy(self.profile, rows)
        assert self.profile.price(inp, 1, None, sched, 0, self.out, None) == 1
        local = self.out[1]
        ar, pp, ag, lg = w
        wire = 157 * ar + 2 * ag + lg + 2 * pp
        self.wire_hits += int(hit)
        # Only overall completion is visible, no pipeline overlap in this benchmark.
        costs = duration(local + sched), duration(0)
        out = BatchEstimate(
            (n,), (l,), tuple((v, 0.0, 0.0, 0.0) for v in costs), costs, rows
        )
        self.pending = out, duration(wire)
        self.steps += 1
        return out
