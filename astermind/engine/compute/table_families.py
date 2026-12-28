"""Pre-index physical execution graphs by the five request compositions.

The opt-in family policy also binds intermediate query lengths between two
compatible probes. Only integer sizes are parameterized, never batch times.
"""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache


def family(key):
    phase, _, rows, _ = key
    if phase == "decode":
        return phase
    cached = any(row[4] for row in rows if row[0] == "prefill")
    return phase + ("_kv" if cached else "_fresh")


def _selector(key):
    """One variable prompt, exact rank, row order, KV, outputs and write guards."""
    _, layout, rows, boundaries = key
    index = None
    for i, row in enumerate(rows):
        if row[0] == "decode":
            if row != ("decode", 0, 1, 1, 0):
                return None
        else:
            if index is not None or row[6:] != (0, 0, 0):
                return None
            index = i
    if index is None:
        return None
    _, q, out, raw, history, full, *_ = rows[index]
    if q < 1 or out or full < history + q or raw != int(full == history + q):
        return None
    # The remainder of a nonterminal chunk has not been scheduled yet.
    return (layout, len(rows), index, history, raw, boundaries), q


def _scale(x, y, lo, hi, decode):
    if x == y:
        return 0
    # A physical dimension must be proportional to either the query alone
    # or the total scheduled tokens, with an integer factor.
    for n in (0, decode):
        factor, rem = divmod(x, lo + n)
        if not rem and factor > 0 and y == factor * (hi + n):
            return factor
    return None


@dataclass(frozen=True, slots=True)
class _Range:
    base: object
    scales: tuple
    transfers: tuple
    remote: tuple

    @classmethod
    def between(cls, left, right, lo, hi, decode):
        if (hi <= lo + 1 or left.edges != right.edges or left.workspace != right.workspace
                or left.input_limits is not None or right.input_limits is not None
                or left.local_plan is not None or right.local_plan is not None
                or len(left.operands) != len(right.operands)
                or len(left.kernels) != len(right.kernels)
                or (left.routing is None) != (right.routing is None)):
            return None
        if left.routing is not None:
            for routing, size in ((left.routing, lo), (right.routing, hi)):
                if (routing.replica_tokens or routing.transfers or
                        any(layout is not None or n != size + decode
                            for _, n, layout in routing.groups)):
                    return None
            if tuple(g[0] for g in left.routing.groups) != tuple(g[0] for g in right.routing.groups):
                return None
        scales = []
        for a, b in zip(left.operands, right.operands):
            curve, x, y, axis, _ = a
            if curve is not b[0] or a[3:] != b[3:]:
                return None
            if axis is not None and axis[0] != "history":
                # Both physical coordinates are overwritten by the live draw.
                scales.append(0)
                continue
            scale = _scale(x, b[1], lo, hi, decode)
            if scale is None or y != b[2]:
                return None
            scales.append(scale)
        changes, remote = [], []
        for i, (a, b) in enumerate(zip(left.kernels, right.kernels)):
            if a is b or a == b:
                continue
            t, u = a[-2], b[-2]
            if (t is None or u is None or a[:5] != b[:5] or a[-1] != b[-1]
                    or replace(t, bytes=u.bytes) != u):
                return None
            scale = _scale(t.bytes, u.bytes, lo, hi, decode)
            if scale is None:
                return None
            changes.append((i, scale))
        if left.private_dag is not None:
            remote = [i for i, *_ in left.edges if left.kernels[i][-1] is None]
        return cls(left, tuple(scales), tuple(changes), tuple(remote))

    def bind(self, delta):
        base = self.base
        operands = tuple((curve, x + delta * slope, y, axis, n)
                         for (curve, x, y, axis, n), slope in zip(base.operands, self.scales))
        routing = base.routing
        if routing is not None:
            routing = replace(routing, groups=tuple((r, n + delta, layout)
                                                    for r, n, layout in routing.groups))
        kernels = list(base.kernels)
        updates = {}
        for i, scale in self.transfers:
            t, slot = kernels[i][-2:]
            if t not in updates:
                updates[t] = replace(t, bytes=t.bytes + scale * delta)
            kernels[i] = (*kernels[i][:5], updates[t], slot)
        dag = base.private_dag
        if dag is not None:
            # The tape and dependency arrays are immutable. A fresh wrapper
            # prevents a Cell from reading prices for another payload size.
            dag = replace(dag, graph=replace(dag.graph),
                          transfers=tuple(kernels[i] for i in self.remote))
        return replace(base, operands=operands, kernels=tuple(kernels),
                       routing=routing, private_dag=dag)


class FamilyIndex:
    """Built once per compatible deployment before the first scheduling grant."""

    def __init__(self, programs):
        self.exact = defaultdict(dict)
        pending = defaultdict(lambda: defaultdict(list))
        for key, graph in programs:
            kind = family(key)
            self.exact[kind].setdefault(key, []).append(graph)
            selector = _selector(key)
            if selector is not None:
                group, q = selector
                pending[kind, group][q].append(graph)
        self.groups = {}
        self.ranges = 0
        for ident, points in pending.items():
            sizes = sorted(points)
            decode = ident[1][1] - 1
            spans = {}
            for lo, hi in zip(sizes, sizes[1:]):
                # Ambiguous physical variants need their exact native choice.
                if len(points[lo]) == len(points[hi]) == 1:
                    pair = _Range.between(points[lo][0], points[hi][0], lo, hi, decode)
                    if pair is not None:
                        spans[lo] = pair
            self.groups[ident] = sizes, points, spans
            self.ranges += len(spans)
        # Scope retention to this Simulation. No measured time or route is cached.
        self._get = lru_cache(maxsize=384)(self._get)

    def _get(self, ident, q):
        found = self.groups.get(ident)
        if found is None:
            return ()
        sizes, points, spans = found
        if q in points:
            return points[q]
        i = bisect_left(sizes, q)
        if not 0 < i < len(sizes):
            return ()
        lo = sizes[i - 1]
        pair = spans.get(lo)
        if pair is None:
            return ()
        graph = pair.bind(q - lo)
        return (graph,) if graph.fixed is not None else ()

    def candidates(self, key):
        kind = family(key)
        exact = self.exact.get(kind, {}).get(key)
        if exact:
            return kind, exact, False
        selector = _selector(key)
        if selector is None:
            return kind, (), False
        group, q = selector
        return kind, self._get((kind, group), q), True
