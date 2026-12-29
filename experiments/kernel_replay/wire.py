"""Serial intra-Cell communication on a fixed PP chain.

PP is two waves. Every wave starts one flow per TP rank concurrently on
the projected paths. The shared external network stays in the parent engine.
"""

import json
from math import ceil
from time import perf_counter


def makespan(allocator, capacities, budgets, size, audit=None):
    """Max-min rates are recomputed at every release or completion, in bytes/ns."""
    releases = {i: b["startup"] for i, b in enumerate(budgets)}
    left = dict.fromkeys(releases, size)
    finish = 0.0
    now = min(releases.values())
    while left:
        active = {i: budgets[i]["demand"] for i in left if releases[i] <= now}
        if not active:
            now = min(releases[i] for i in left)
            continue
        rates = allocator.rates(active, capacities)
        if audit is not None:
            audit.append([now, len(active), min(rates.values()), max(rates.values()), sum(rates.values())])
        if min(rates.values()) <= 0:
            raise RuntimeError("non-positive ISL rate")
        dt = min(left[i] / rate for i, rate in rates.items())
        dt = min(dt, min((releases[i] - now for i in left if i not in active), default=dt))
        now += dt
        for i, rate in rates.items():
            left[i] -= rate * dt
            if left[i] <= max(1e-9, size * 1e-12):
                finish = max(finish, now + budgets[i]["tail"])
                del left[i]
    return round(finish * 1000)


class Wire:
    def __init__(self, worker, cfg):
        self.frame = getattr(worker.transport, "private", None)
        places = sorted(worker.backend.compute.network.placements, key=lambda x: x.rank)
        self.devices = tuple(x.gpu_device_id for x in places)
        owners = [x.satellite_id for x in places]
        self.pp = pp = cfg["pp"]
        self.tp = tp = cfg["tp"]
        if (
            len(set(self.devices)) != tp * pp
            or len(set(owners)) != pp
            or [x.rank for x in places] != list(range(pp * tp))
            or any(len(set(owners[j : j + tp])) != 1 for j in range(0, len(owners), tp))
        ):
            raise ValueError("one contiguous TP group per satellite required")
        self.ports = [
            tuple(zip(self.devices[i : i + tp], self.devices[i + tp : i + 2 * tp]))
            for i in range(0, len(owners) - tp, tp)
        ]
        self.cache = {}
        self.version = None
        self.out = open(cfg["prefix"] + ".wire", "w", buffering=1)  # noqa: SIM115 - closed by Replay.close
        self.across = cfg["across"]
        self.local = cfg["local_gbps"]
        self.repeat = cfg.get("repeat", False)

    def quote(self, n, logits):
        p = self.frame
        version = None
        if self.pp > 1:
            c = p.runtime
            if c.tasks or c.active or c.flows or c.isl.usage or c.closed:
                raise RuntimeError("active background traffic in reserved Cell domain")
            version = p.state_version()
        if self.version != version:
            self.cache.clear()
            self.version = version
        # Routes, capacities and rank placement are immutable for this frame.
        key = n, logits
        if self.across and key in self.cache:
            local, remote = self.cache[key]
            return local, remote, True, 0.0, 0.0
        t = perf_counter()

        def ring(chunk, rounds):
            return ceil(chunk * rounds * 8000 / self.local)

        # BF16 hidden vector and padded logits. Device.measured checks
        # every collective payload and both PP sends against the actual plan.
        size = (12288 // self.tp) * n
        rounds = self.tp - 1
        ar = ring(size, 2 * rounds)
        ag = ring(size, rounds)
        local = ar * 157 + ag * 2 * (self.pp - 1) + ring((309760 // self.tp) * logits, rounds)
        s = perf_counter()

        def wave(stage, ports):
            budgets = [
                c.isl.budget(p.router, p.router.route(src, dst, size), size, c.policy, c.capacities)
                for src, dst in ports
            ]
            # Each lane must traverse the common physical bottleneck.
            if not set.intersection(*(set(x["demand"]) for x in budgets)):
                raise RuntimeError("PP placement lost shared link")
            audit = []
            time = makespan(c.allocator, c.capacities, budgets, size, audit)
            print(
                json.dumps(
                    {
                        "n": n,
                        "slots": logits,
                        "bytes_per_lane": size,
                        "ps": time,
                        "version": version,
                        "allocations": audit,
                        "stage": stage,
                        "lanes": len(ports),
                    }
                ),
                file=self.out,
            )
            return time

        remote = 0
        for stage, ports in enumerate(self.ports):
            first = wave(stage, ports)
            remote += first + (wave(stage, ports) if self.repeat else first)
        if self.across:
            self.cache[key] = local, remote
        return local, remote, False, s - t, perf_counter() - s
