"""Evaluate a confirmed single-row Decode locally. Only TP, no sharded experts."""

from math import fsum
from time import perf_counter


def export(engine):
    from length_prices import Lengths

    r = engine.by_width[1]
    if (
        r.width != 1
        or r.mode != "kernel"
        or r.draws
        or not isinstance(r.program, Lengths)
        or not engine.device.project
        or (engine.layout.dp, engine.layout.ep) != (1, 1)
    ):
        raise ValueError("single-row local execution requires the verified TP attention table")
    return dict(
        static=r.static,
        expert=r.single_price,
        attention=r.program.prices,
        count=len(r.attn) + len(r.moe),
        block_size=engine.layout.block_size,
        blocks=engine.layout.block_count,
    )


class Single:
    def __init__(self, static, expert, attention, count, block_size, blocks):
        self.static = static
        self.expert = expert
        self.prices = attention
        self.count = count
        self.last = min(262144, len(attention) + 1, block_size * (blocks - 1))

    def accepts(self, h):
        return type(h) is int and 1 <= h < self.last

    def one(self, rows, seq):
        if len(rows) != 1:
            return None
        p, q, h, rank, logits = rows[0]
        if (
            p != "decode"
            or type(q) is not int
            or type(rank) is not int
            or type(logits) is not int
            or q != 1
            or rank != 0
            or logits != 1
            or not self.accepts(h)
        ):
            return None
        return self.price(h, seq)

    def price(self, h, seq):
        start = perf_counter()
        # KV after this step is h+1. Table index zero is the attention for KV=2.
        ps = round(fsum((self.static, self.prices[h - 1], self.expert)) * 1e12)
        t = perf_counter() - start
        return dict(
            seq=seq,
            device_ps=ps,
            kind="update",
            inside=t,
            execute=t,
            phases={},
            count=self.count,
            local_single=True,
        )

    def vector(self, h, seq, k, budget, wire, forward):
        if len(h) != 1 or not self.accepts(h[0]) or not self.accepts(h[0] + k - 1):
            return None
        out = []
        for i in range(k):
            m = self.price(h[0] + i, seq + i)
            if budget is not None:
                budget -= m["device_ps"] + wire
                if budget < 0:
                    if forward:
                        out.append(dict(m, over_budget=True))
                    break
            out.append(m)
        return out
