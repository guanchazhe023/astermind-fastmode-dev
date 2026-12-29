"""Three GLM templates for homogeneous TP with arbitrary legal pipeline cuts.

Compile on a miniature two-stage donor to observe the PP receive kernels.
The real layout supplies the KV geometry, first-indexer boundaries and the
expert groups. The device portion never prices communication.
"""

from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

from layout import Layout, Native
from ordered import OrderedSum
from packed_step import Packed, key
from update import Recipe


class Projection:
    def __init__(self, layout, *, batch_experts=False):
        if (layout.dp, layout.ep) != (1, 1):
            raise ValueError("use the distributed projector for sharded experts")
        self.layout = layout
        # Run the real deployment checks, including FP8 and physical memory.
        target = Native(layout)
        donor = Layout(layout.tp, 2, block_count=layout.block_count, block_size=layout.block_size)
        d = self.device = Native(donor, (("full", "shared", "full"), 1, [2, 1]))
        d.batch_experts = batch_experts
        d.project = d.compact = True
        d.original = target.original
        d.pp = layout.pp
        d.routed = [(1 if j == 0 else 2, max(0, b - max(i, 3))) for j, (i, b) in enumerate(layout.cuts)]
        d.weights = (3, 57, 18)
        self.mode = "kernel"
        self.packed = {}
        self.by_width = {}

    def __call__(self, rows, seq):
        self.layout.check_rows(rows)
        width = len(rows)
        pure = all(x[0] == "decode" for x in rows)
        packed = key(rows)
        if pure and width in self.by_width:
            return self.by_width[width].update(rows, seq)
        if packed and packed in self.packed:
            return self.packed[packed].quote(rows, seq)
        start = perf_counter()
        d = self.device
        z, report = d.run(rows, seq)
        path = OrderedSum(d, z)
        if packed:
            r = Packed(d, 8192, "state")
            r.ordered = True
            r.path = path
            r.query = tuple(x[1] for x in rows)
            r.phases = tuple(x[0] for x in rows)
            r.initial = tuple(x[1] + x[2] for x in rows)
            r.fit(z, 0)
        else:
            r = Recipe(d, sum(x[1] for x in rows), self.mode if pure else "state")
            r.train(z, 0)
        # train(0) subtracted the donor prices. Replace every routed call
        # under the selected routing assumption. Preserve each real TP rank
        # and its own launch/cost rules even when the load vector is shared.
        experts = []
        shared = r.histogram(seq, 0) if d.batch_experts else None
        for j, (call, mult, flag) in enumerate(r.moe):
            rank = j * d.tp
            h = shared if shared is not None else r.histogram(seq, rank)
            donor_matches = rank == call.rank and (not d.batch_experts or rank == 0)
            s = call.kernel_spec
            old = z.predictions[call.call_id].t_total_s
            if donor_matches and tuple(s.attributes["tokens_per_expert"]) != h:
                raise ValueError("donor and target routing identities differ")
            attrs = dict(s.attributes, tokens_per_expert=h, local_tokens_per_expert=h)
            c = SimpleNamespace(
                rank=rank, kernel_spec=replace(s, attributes=attrs), source_launches=call.source_launches
            )
            price = r.expert(c, flag, h)
            if donor_matches and abs(old - price) > 1e-14:
                raise ValueError("unsupported routed expert price")
            r.moe[j] = c, mult, flag
            experts.append(price)
            r.static += mult * (old - price)
        total = path.evaluate(path.indexer, path.sparse, path.ordinary, experts)
        r.static += total
        ps = round(total * 1e12)
        if pure or packed:
            probe = r.quote(rows, seq) if packed else r.update(rows, seq, check=True)
            if abs(probe["device_ps"] - ps) > (0 if packed else 1):
                raise ValueError(f"dynamic binding mismatch: {probe['device_ps']} vs {ps}")
            if pure:
                import hot

                r.draws = hot.create(r)
            (self.packed if packed else self.by_width)[width] = r
        report.update(
            device_ps=ps, kind="build", depth=3, seq=seq, chunk=bool(packed), inside=perf_counter() - start
        )
        return report
