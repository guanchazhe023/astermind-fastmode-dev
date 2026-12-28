"""Independent uplink and downlink channels plus the dedicated intra-Cell ISL."""

import ctypes as C
import hashlib
import time
from pathlib import Path

import numpy as np

T = C.c_int64
root = Path(__file__).resolve().parent
dll = C.CDLL(str(root / "link.so"))
ptr = C.POINTER(T)
dll.solve_external.argtypes = [ptr, T, ptr, ptr, C.c_double]
dll.solve_external.restype = C.c_int
dll.solve_isl.argtypes = [ptr, C.c_int, C.c_int, ptr]
dll.solve_isl.restype = T
CAP = 125e6  # B/s per directional ground path and trunk
PS = 10**12


def flow(geo, ordered):
    assert (
        ordered.dtype == np.int64
        and ordered.flags.c_contiguous
        and ordered.shape[1] == 4
        and np.all(np.diff(ordered[:, 0]) >= 0)
    )
    out = np.empty(len(ordered), dtype=np.int64)
    stats = (T * 9)()
    t = time.perf_counter()
    rc = dll.solve_external(
        ordered.ctypes.data_as(ptr), len(ordered), out.ctypes.data_as(ptr), stats, CAP
    )
    time_s = time.perf_counter() - t
    assert rc == 0, (rc, list(stats))
    assert stats[1] == stats[7] == int(np.sum(ordered[:, 1])) and stats[0] == len(
        ordered
    )
    queue = out - ordered[:, 0] - ordered[:, 1] * 8000
    assert queue.min() >= -1
    info = dict(
        zip(
            "flows accepted peak solves contended_intervals contended_ps limited_flow_ps sent busy_ps".split(),
            stats,
        )
    )
    info.update(
        solver_s=time_s,
        slower_than_isolated=int(np.sum(queue > 1)),
        extra_ms=float(queue.sum() / 1e9),
        max_extra_ms=float(queue.max() / 1e9),
    )
    for s in range(0, len(ordered), 200000):
        out[s : s + 200000] += geo.delay(ordered[s : s + 200000])
    return out, info


def quant(a):
    return dict(
        mean=float(np.mean(a)),
        **{f"p{k}": float(np.percentile(a, k)) for k in [50, 95, 99]},
        max=float(np.max(a)),
    )


def deliver(geo, ledger, events, dest):
    # events array has [time of first emission, time of last emission] in ps.
    mask = ledger[:, 4] > 1
    n = len(ledger)
    assert (events[:, 0] >= ledger[:, 5]).all() and (events[:, 1] >= events[:, 0]).all()
    down = np.empty((n + int(mask.sum()), 4), dtype=np.int64)
    down[:n, 0] = events[:, 0]
    down[:n, 1] = 4
    down[:n, 2:] = ledger[:, 2:4]
    down[n:, 0] = events[mask, 1]
    down[n:, 1] = (ledger[mask, 4] - 1) * 4
    down[n:, 2:] = ledger[mask, 2:4]
    assert down[:, 1].sum() == ledger[:, 4].sum() * 4
    order = np.argsort(down[:, 0], kind="stable")
    res, stats = flow(geo, down[order])
    res[order] = res.copy()
    first = res[:n]
    end = first.copy()
    end[mask] = np.maximum(res[n:], first[mask])
    times = np.column_stack([ledger[:, 0], ledger[:, 5], events, first, end])
    np.save(dest / "times.npy", times)
    ttft = (first - ledger[:, 0]) / 1e9
    total = (end - ledger[:, 0]) / 1e9
    tpot = (end[mask] - first[mask]) / 1e9 / (ledger[mask, 4] - 1)
    assert (ttft >= 0).all() and (total >= ttft).all() and (tpot >= 0).all()
    return dict(
        downlink=stats,
        completed=n,
        last_s=float(end.max() / PS),
        ttft_ms=quant(ttft),
        tpot_ms=quant(tpot) if len(tpot) else {},
        e2e_ms=quant(total),
        time_sha=hashlib.sha256(times.tobytes()).hexdigest(),
        reordered=int((res[n:] < first[mask]).sum()),
    )


class Cross:
    def __init__(self):
        self.wire_stats = (T * 3)()
        self.wire_s = 0.0

    def wave(self, times, m=8):
        r = dll.solve_isl((T * len(times))(*times), len(times), m, self.wire_stats)
        if r < 0:
            raise RuntimeError(("ISL solver", r))
        return r
