"""Compare physical transfers by rank, including ordering and every partition."""

from collections import defaultdict
from traffic import wire_item


def rank_streams(items):
    streams = defaultdict(list)
    for x in items:
        for rank in x[1]:
            streams[rank].append(x)
    return streams


def audit(z, waves):
    items = {
        c.call_id: wire_item(c.kernel_spec.transfer)
        for c in z.physical_kernel_plan.calls
        if c.kernel_spec.transfer and c.kernel_spec.transfer.operation
    }
    ref = rank_streams(
        items[i.call_id]
        for i in sorted(z.execution_timeline.intervals, key=lambda i: i.start_time_s)
        if i.call_id in items
    )
    trial = rank_streams(t for w in waves for t in w)
    if ref != trial:
        for rank in sorted(set(ref) | set(trial)):
            if ref[rank] != trial[rank]:
                for i, (left, right) in enumerate(zip(ref[rank], trial[rank])):
                    if left != right:
                        raise ValueError(f"rank {rank}, transfer {i}: {left!r} vs {right!r}")
                raise ValueError(f"rank {rank} transfer count changed")
