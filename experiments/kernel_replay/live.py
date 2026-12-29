"""Bridge dev prices and rank traffic to Jiateng's actual batch event executor."""

from collections import Counter
from math import ceil
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from astermind.engine.clock import ticks
from astermind.engine.compute.cell_compute import TimedPlan, TimedCall
from astermind.engine.compute.table_schedule import IndexedDAG, IndexedSchedule
from src.kernel.kernel_spec import PhysicalTransferConfig, KernelKind
from .worker import Client


class ParallelClient(Client):
    def __init__(self, cfg):
        here = Path(__file__).resolve().parent
        if not os.getenv("SYSPRISM_SRC"):
            raise ValueError("fast_mode requires SYSPRISM_SRC pointing to the pinned SysPrism 8f3e0dc export")
        env = dict(os.environ, PYTHONPATH="." + os.pathsep + str(here))
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(here / "parallel_service.py"), json.dumps(cfg)],
            cwd=os.environ["SYSPRISM_SRC"],
            env=env,
            text=True,
            bufsize=1,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            self.info = self.receive()
        except BaseException:
            self.close()
            raise


def transfer(item, ranks):
    op, _, size, meaning, reduction, parts = item
    pair = op == "send_recv"
    return PhysicalTransferConfig(
        "send_recv" if pair else "pairwise" if parts else "ring",
        size,
        "point_to_point" if pair else "collective",
        "nvlink",
        participants=ranks,
        operation=op,
        topology="point_to_point" if pair else "fully_connected" if parts else "ring",
        backend="analytical_roofline_v1",
        resource_id="parallel-fabric",
        bytes_semantics=meaning,
        reduction=reduction,
        partition_bytes=tuple(parts),
        ring_order=() if pair or parts else ranks,
        source_rank=ranks[0] if pair else None,
        destination_rank=ranks[1] if pair else None,
    )


def local_ps(item, gbps):
    """Dedicated full-duplex per-rank links. Star-local analytical network."""
    op, ranks, size, _, _, parts = item
    k = len(ranks)
    if op == "all_reduce":
        return ceil(size * 2 * (k - 1) * 8000 / (gbps * k))
    if op == "all_gather":
        size *= k - 1
    elif op in ("all_gatherv", "reduce_scatterv"):
        if sum(parts) != size or len(parts) != k:
            raise ValueError("invalid partition transfer")
        size = max((k - 1) * max(parts), size - min(parts))
    elif op != "send_recv":
        raise ValueError(op)
    return ceil(size * 8000 / gbps)


def timed(pool, meta, owners, gbps):
    """One device span followed by communication waves. Never cache a busy link."""
    name = pool.name
    ranks = pool.ranks
    calls = {}
    logical = []
    key = "device", 0
    calls["device"] = TimedCall(
        "device", name, ranks[0], KernelKind.VECTOR, (), meta["device_ps"] / 1e12, pool.hardware_id, None
    )
    logical.append((key, (), 0, None))
    prev = (key,)
    waves, order = meta.pop("traffic")
    local = {}
    total = pending = 0
    meta.update(transfers=sum(len(waves[x]) for x in order), local_waves=0, live_operators=0)

    def flush(duration):
        nonlocal prev
        if duration:
            tag = f"local-fabric-{len(logical)}"
            calls[tag] = TimedCall(
                tag, name, ranks[0], KernelKind.VECTOR, (), duration / 1e12, pool.hardware_id, None
            )
            logical.append(((tag, 0), prev, len(logical), None))
            prev = ((tag, 0),)

    for i, number in enumerate(order):
        if number not in local:
            wave = waves[number]
            local[number] = (
                max(local_ps(item, gbps) for item in wave)
                if all(len({owners[ranks[r]] for r in item[1]}) == 1 for item in wave)
                else None
            )
        duration = local[number]
        if duration is not None:
            total += duration
            pending += duration
            meta["local_waves"] += 1
            continue
        flush(pending)
        pending = 0
        group = []
        for lane, item in enumerate(waves[number]):
            peers = tuple(ranks[r] for r in item[1])
            tag = f"wave-{i}-{lane}"
            spec = transfer(item, peers)
            calls[tag] = TimedCall(
                tag, name, peers[0], KernelKind.COMMUNICATION, (), None, pool.hardware_id, spec
            )
            group.append((tag, 0))
            logical.append(((tag, 0), prev, len(logical), None))
        prev = tuple(group)
        meta["live_operators"] += len(group)
    flush(pending)
    meta.update(local_ps=total, unique_waves=len(waves))
    return TimedPlan(calls, tuple(logical), {}, {})


class WavePlans:
    """One immutable description per pool. No event state, task IDs or ISL prices."""

    def __init__(self):
        self.previous = None
        self.hits = self.builds = 0

    def bind(self, pool, meta, owners, gbps):
        # The service sends JSON. Freeze every variable-sized field before
        # comparing, including EP byte partitions and the order of waves.
        waves, order = meta["traffic"]
        traffic = tuple(tuple((op, tuple(r), size, meaning, reduction, tuple(parts))
                              for op, r, size, meaning, reduction, parts in wave)
                        for wave in waves)
        key = (pool.name, pool.hardware_id, tuple(pool.ranks),
               tuple(owners[r] for r in pool.ranks), gbps, traffic, tuple(order))
        if self.previous is None or self.previous[0] != key:
            # Materialize the wave barriers and physical transfer descriptions
            # once. Rank-local fabric spans have already been reduced by timed.
            facts = {"traffic": (traffic, order), "device_ps": 0}
            plan = timed(pool, facts, owners, gbps)
            facts.pop("device_ps")
            keys = tuple(row[0] for row in plan.logical)
            ids = {name: i for i, name in enumerate(keys)}
            edges = [(i, tuple(ids[p] for p in deps), pos, count)
                     for i, (_, deps, pos, count) in enumerate(plan.logical)]
            dag = IndexedDAG.compile([(name, i) for i, name in enumerate(keys)], edges)
            durations = tuple(ticks(plan.calls[name].duration or 0) for name, _ in keys[1:])
            self.previous = key, facts, plan.calls, keys, dag, durations
            self.builds += 1
        else:
            self.hits += 1
        _, facts, template, keys, dag, durations = self.previous
        meta.pop("traffic")
        meta.update(facts)
        # Only the current device price varies on a hit. The executor creates
        # a fresh countdown and submits all external lanes to live ISLsim.
        duration = meta["device_ps"] / 1e12
        calls = template.copy()
        calls["device"] = template["device"]._replace(duration=duration)
        schedule = IndexedSchedule(dag, keys, (ticks(duration), *durations))
        return TimedPlan(calls, schedule, {}, {})


class ParallelExecution:
    host_launch_profiles = host_runtime_prepare_profiles = None
    prediction_method = "SysPrism two_step"

    def __init__(self, config, model, deployment, hardware, backends):
        self.model, self.deployment = model, deployment
        self.hardware_by_id = {config.hardware_id: hardware}
        geoms = {(b.config.kv_block_size_tokens, b.config.num_kv_blocks) for b in backends.values()}
        if len(geoms) != 1:
            raise ValueError("P and D require matching replica KV geometry")
        block, count = geoms.pop()
        tp, dp = config.tensor_parallel_size, config.data_parallel_size
        layout = dict(
            tp=tp,
            pp=config.pipeline_parallel_size,
            dp=dp,
            ep=tp * dp if config.enable_expert_parallel else 1,
            block_size=block,
            block_count=count,
        )
        supports_batch = not config.decode_reference and dp == layout["ep"] == 1
        scope = config.decode_expert_scope or ("batch" if supports_batch else "stage")
        if scope not in ("batch", "stage") or (scope == "batch" and not supports_batch):
            raise ValueError("batch-shared expert loads require projected TP without sharded experts")
        self.runtime_inputs = dict(
            layout=layout,
            expert_scope=scope,
            full=config.decode_reference,
            catalog=None if config.decode_reference else os.getenv("SYSPRISM_CATALOG"),
        )
        self.local_gbps = int(os.getenv("SYSPRISM_LOCAL_GBPS", "900"))
        if self.local_gbps <= 0:
            raise ValueError("positive per-rank bandwidth required")
        self.runtime_inputs.update(local_gbps=self.local_gbps, overlap=False)
        self.client = ParallelClient(self.runtime_inputs)
        self.runtime_inputs["source"] = self.client.info["source"]
        self.count = Counter()
        self.receipts = []
        self.wave_plans = {name: WavePlans() for name in backends}
        self.live = set(backends)

    def prepare_parallel(self, step, placements):
        pool = step.schedule.pool_name
        rows = [
            [
                r.phase,
                r.scheduled_tokens,
                r.computed_tokens,
                r.data_parallel_rank,
                step.generated_tokens.get(r.request_id, 0),
            ]
            for r in step.schedule.requests
        ]
        seq = len(self.receipts)
        self.count[pool] += 1
        t = perf_counter()
        m = self.client.quote(rows, (pool, seq))
        rpc = perf_counter() - t
        owners = {v.rank: v.satellite_id for v in placements if v.pool_name == pool}
        spec = self.deployment.worker_pools[pool]
        if self.runtime_inputs["full"]:
            plan = timed(spec, m, owners, self.local_gbps)
        else:
            plan = self.wave_plans[pool].bind(spec, m, owners, self.local_gbps)
        self.receipts.append(dict(m, seq=seq, pool=pool, rows=rows, rpc_s=rpc, plan_nodes=len(plan.logical)))
        return plan

    def performance_stats(self):
        return dict(init=self.client.info, records=self.receipts,
                    wave_plans={p: dict(hits=w.hits, builds=w.builds) for p, w in self.wave_plans.items()})

    def release_pool(self, name):
        self.live.discard(name)
        if not self.live:
            self.client.close()
