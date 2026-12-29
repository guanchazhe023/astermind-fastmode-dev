"""Operator traffic for a serial compute/network projection, with concurrent lanes."""

from collections import Counter, defaultdict
from device import _LAYER


def wire_item(t):
    return (
        t.operation,
        tuple(t.participants),
        t.bytes,
        t.bytes_semantics,
        t.reduction,
        tuple(t.partition_bytes),
    )


def observed(z):
    counts = Counter()
    for c in z.physical_kernel_plan.calls:
        t = c.kernel_spec.transfer
        if t and t.operation:
            if z.predictions[c.call_id].t_total_s != 0:
                raise ValueError("network service charged twice")
            counts[wire_item(t)] += 1
    return counts


def tp_waves(layout, rows):
    """GLM-5.3 bf16 activation and sharded logits contract. Checked vs physical calls."""
    if layout.dp != 1 or layout.ep != 1:
        raise ValueError("expert parallelism requires observed traffic")
    n = sum(r[1] for r in rows)
    width = layout.tp
    payload = 12288 * n
    lane = payload // width
    waves = []
    for stage, (lo, hi) in enumerate(layout.cuts):
        ranks = tuple(range(stage * width, (stage + 1) * width))
        if stage:
            wave = tuple(("send_recv", (r - width, r), lane, "payload", None, ()) for r in ranks)
            waves += [wave] * 2
            if width > 1:
                waves += [(("all_gather", ranks, lane, "per_rank_input", None, ()),)] * 2
        if width > 1:
            wave = (("all_reduce", ranks, payload, "per_rank_input", "sum", ()),)
            waves += [wave] * (2 * (hi - lo) + int(hi == 78))
    if width > 1:
        waves.append((("all_gather", ranks, len(rows) * 309760 // width, "per_rank_input", None, ()),))
    return waves


def ep_waves(z, depth):
    # Keep the actual DP preflight, SP traffic, dispatch + combine partitions and head.
    # The device critical path already includes every local copy. Only transfers
    # between ranks are taken out. Within each wave disjoint groups may compete.
    calls = {
        c.call_id: c
        for c in z.physical_kernel_plan.calls
        if c.kernel_spec.transfer and c.kernel_spec.transfer.operation
    }
    groups = defaultdict(list)
    for iv in z.execution_timeline.intervals:
        c = calls.get(iv.call_id)
        if c is None:
            continue
        if z.predictions[c.call_id].t_total_s:
            raise ValueError("duplicate network service")
        m = _LAYER.search(c.call_id)
        item = wire_item(c.kernel_spec.transfer)
        groups[int(m[1]) if m else -1].append((iv.start_time_s, item))
    if sum(map(len, groups.values())) != len(calls):
        raise ValueError("missing transfer occurrence")
    if depth not in (18, 78):
        raise ValueError("unexpected EP depth")
    if depth == 18:
        for i in range(6, 14):
            if Counter(t for _, t in groups[i]) != Counter(t for _, t in groups[i + 4]):
                raise ValueError("nonstationary EP traffic")
    layers = (
        list(range(78)) if depth == 78 else list(range(6)) + list(range(6, 10)) * 17 + list(range(14, 18))
    )
    intervals = [t for i in layers for t, _ in groups[i]]
    first = min(intervals, default=float("inf"))
    last = max(intervals, default=-1)
    # A slow replica may still be finishing embedding while a different
    # replica starts layer zero. Validate boundaries on participating ranks.
    earliest, latest = {}, {}
    for index in range(depth):
        for ts, op in groups[index]:
            for rank in op[1]:
                earliest[rank] = min(earliest.get(rank, ts), ts)
                latest[rank] = max(latest.get(rank, ts), ts)
    head, tail = [], []
    for time, item in groups[-1]:
        if all(time <= earliest.get(r, first) for r in item[1]):
            head.append((time, item))
        elif all(time >= latest.get(r, last) for r in item[1]):
            tail.append((time, item))
        else:
            raise ValueError("unclassified transfer between layers")
    waves = []
    for group in [head, *(groups[i] for i in layers), tail]:
        current = []
        used = set()
        for _, item in sorted(group, key=lambda x: x[0]):
            if current and (item[0] != current[0][0] or used.intersection(item[1])):
                waves.append(tuple(current))
                current, used = [], set()
            used.update(item[1])
            current.append(item)
        if current:
            waves.append(tuple(current))
    return waves


def compact(waves):
    # Deduplicate only structural descriptions. Live contention is priced at launch.
    ids, order = {}, []
    for wave in waves:
        order.append(ids.setdefault(wave, len(ids)))
    return list(ids), order
