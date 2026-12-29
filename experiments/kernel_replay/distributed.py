"""Expert-parallel GLM. Keep native rank DAGs, including uneven DP shards.

A full indexer + its three consumers form a closed repeat unit. Keep the
initial six layers, two interior witnesses and a separate terminal unit.
Only repeat a unit if the critical operators and service times agree.
"""

from time import perf_counter

from device import _LAYER
from ep_decode import signature, EPGraph
from layout import Native
from ordered import critical, source_types


def segments(z):
    groups = [[] for _ in range(18)]
    edges = [[], []]
    last = -1
    for name, price in critical(z):
        m = _LAYER.search(name)
        if not m:
            if last not in (-1, 17):
                raise ValueError("critical edge within a motif")
            edges[last == 17].append(price)
            continue
        i = int(m[1])
        if i not in (last, last + 1):
            raise ValueError("nonserial critical chain")
        last = i
        groups[i].append((name[m.end() :], price))
    if last != 17 or groups[6:10] != groups[10:14]:
        raise ValueError("critical motif did not stabilize")
    return (
        edges[0] + [t for layer in groups[:6] + groups[6:10] * 17 + groups[14:] for _, t in layer] + edges[1]
    )


class Distributed:
    def __init__(self, layout):
        if layout.ep != layout.tp * layout.dp or layout.pp != 1:
            raise ValueError("requires shared EP over all DP x TP ranks, PP1")
        self.graph = None
        self.layout = layout
        self.full = Native(layout)
        kinds = source_types()
        if kinds[6:] != ("full", "shared", "shared", "shared") * 18:
            raise ValueError("unexpected GLM indexer order")
        self.device = Native(layout, (kinds[:18], 3, [18]))

        # Source remains a subgraph of a 78-layer EP deployment. Lower against
        # the actual rank plan with its complete GLM placement/FP8 contract.
        self.device.ctx.execute_workload = self.full.ctx.execute_workload

    def __call__(self, rows, seq):
        self.layout.check_rows(rows)
        start = perf_counter()
        shards = signature(self.layout, rows)
        g = self.graph
        repeat = shards and g and g.widths == tuple(map(len, shards))
        if repeat:
            z, m = g.evaluate(shards, seq)
        else:
            z, m = self.device.run(rows, seq)
        try:
            prices = segments(z)
            if getattr(self, "network", False):
                from traffic import ep_waves

                m["waves"] = ep_waves(z, 18)
        except ValueError as error:
            del z
            z, m = self.full.run(rows, seq)
            duration = z.execution_timeline.duration_s
            m.update(depth=78, kind="fallback", reason=str(error))
            if getattr(self, "network", False):
                from traffic import ep_waves

                m["waves"] = ep_waves(z, 78)
        else:
            duration = 0.0
            for cost in prices:
                duration += cost
            m.update(depth=18, kind="ep_update" if repeat else "motif")
            if shards and not repeat:
                self.graph = None
                try:
                    self.graph = EPGraph(self.device, z, shards, seq)
                except ValueError as error:
                    m["cache_declined"] = str(error)
        m.update(device_ps=round(duration * 1e12), seq=seq, inside=perf_counter() - start)
        return m
