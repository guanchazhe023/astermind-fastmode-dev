"""Single-process V1 / V2 paired replay. No full-batch estimate reuse."""

import argparse
import collections
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from astermind.engine.clock import Time
from astermind.engine.comm import flow_replay as network
from astermind.engine.compute.fast_mode.continuation import AdmissionFence
from astermind.engine.compute.fast_mode.operator_plan import token_bytes
from astermind.engine.compute.fast_mode.operator_plan.continuation import install
from astermind.engine.compute.fast_mode.operator_plan.executor import Batch
from astermind.engine.compute.fast_mode.operator_plan.predictor import Surface, ps
from astermind.engine.compute.fast_mode.operator_plan.summary import state_digest
from astermind.engine.compute.fast_mode.predictor import Row
from astermind.engine.compute.fast_mode.summary import FastSummary
from astermind.engine.simulation import Simulation
from identity import audit_startup
from settings import config


class Fixed:
    def delay(self, f):
        # Controlled path, one ms propagation each direction
        return np.full(len(f), 10**9, dtype=np.int64)


def requests(seconds):
    data = json.loads(Path(__file__).with_name("requests.json").read_bytes())
    work = []
    for rid, sid, parent, ns, size, p, o in data:
        if ns >= seconds * 10**9:
            break
        for j in (0, 1):
            name = f"c{j}q{rid}"
            work.append(
                dict(
                    id=name,
                    user_device="gateway",
                    session_id=f"c{j}s{sid}",
                    context_id=name,
                    parent_context_id=None if parent < 0 else f"c{j}q{parent}",
                    cell=f"cell-{j:03d}",
                    arrival_ns=ns,
                    input_bytes=size,
                    input_tokens=p,
                    output_tokens=o,
                    output_bytes_per_token=4,
                )
            )
    assert len(work) == (6 if seconds == 120 else 238)
    return work


def run(mode, folder, seconds, watch=False):
    model = Surface()
    folder.mkdir()
    work = requests(seconds)
    n = len(work)
    geo = Fixed()
    index = {r["id"]: i for i, r in enumerate(work)}
    ledger = np.array(
        [
            [
                r["arrival_ns"] * 1000,
                r["input_bytes"],
                0,
                int(r["cell"][-3:]),
                r["output_tokens"],
                0,
            ]
            for i, r in enumerate(work)
        ],
        dtype=np.int64,
    )
    send = np.zeros((n, 2), dtype=np.int64)
    settings = config("tp_pp", 2, seconds, work)
    start = clock()
    with audit_startup(True) as manifest:
        sim = Simulation(settings, cell_init_workers=1)
    with sim:
        sm = FastSummary(
            sim, compact_history=True, pair_steps=True, overlap_cells=False
        )
        sim._admission_fence = AdmissionFence(sim.config.requests, sim.host.end)
        sim.loop.events.count_only = True
        sim._stream_arrivals = True
        logs = collections.defaultdict(list)

        def spy(obj, name):
            old = getattr(obj, name)

            def call(*a, **k):
                ts = clock()
                z = old(*a, **k)
                logs[name].append(clock() - ts)
                return z

            setattr(obj, name, call)

        def onflow(source, target, size, operation, request_id, callback):
            j = index[request_id]
            now = sim.loop.now_s.ticks
            if operation == "request_input":
                assert now == int(ledger[j, 0]) * ps and size == work[j]["input_bytes"]
                sim.loop.schedule(
                    Time.from_ticks(int(ledger[j, 5]) * ps),
                    0,
                    "shared:upload",
                    callback,
                )
            else:
                assert operation == "request_output"
                dest = int(send[j, 0] > 0)
                assert not send[j, dest] and size == (
                    4 if not dest else (work[j]["output_tokens"] - 1) * 4
                )
                send[j, dest] = (now + ps - 1) // ps
                callback()

        sim._submit = onflow
        stages = []
        trace = []
        counts = Counter()
        configs = []
        for cid, ex in sim.executors.items():
            b = Batch(ex, model, mode, cid, trace)
            ctl = sim.cells[cid].backend._control_plane._connection.control
            sc = ctl.scheduler
            cfg = sc.scheduler_config
            configs.append(
                dict(
                    controller=type(ctl).__name__,
                    scheduler=type(sc).__module__ + "." + type(sc).__name__,
                    policy=str(sc.policy),
                    block=sc.block_size,
                    limit=sc.max_num_scheduled_tokens,
                    prefix=sc.cache_config.enable_prefix_caching,
                    **{
                        k: getattr(cfg, k, None)
                        for k in [
                            "max_num_seqs",
                            "max_num_batched_tokens",
                            "max_model_len",
                            "enable_chunked_prefill",
                            "async_scheduling",
                            "long_prefill_token_threshold",
                        ]
                    },
                )
            )
            stages.append(b)
            if watch:
                ctl = sim.cells[cid].backend._control_plane._connection.control
                for name in ["schedule", "update_from_output", "add_request"]:
                    spy(ctl.scheduler, name)
                for name in ["allocate_slots", "get_computed_blocks", "free"]:
                    spy(ctl.scheduler.kv_cache_manager, name)
                for name in ["plan_step", "complete_step"]:
                    spy(ctl, name)

            def priced(step, lengths, b=b):
                rows = []
                for v in step.schedule.requests:
                    q = v.scheduled_tokens
                    flag = step.generated_tokens[v.request_id]
                    ph = (
                        "decode"
                        if v.phase == "decode" and q == 1 and flag
                        else "prefill"
                    )
                    rows.append(
                        Row(ph, q, v.computed_tokens, v.data_parallel_rank, flag)
                    )
                return b.estimate(tuple(rows))

            ex.prepare_batch = priced
            if b.quick:
                install(sim, sm, cid, b, counts, mode in ("span", "span3"))
        t = clock()
        ledger[:, 5], up = network.flow(geo, ledger[:, :4].copy())
        t1 = clock()
        sim.run()
        t2 = clock()
        # Egress is a sink, on the separate reverse channel.
        down = network.deliver(geo, ledger, send, folder)
        t3 = clock()
        assert (
            len(stages) == 2 and (send > 0).all() and sim._admission_fence.selected == n
        )
        for req in work:
            state = sim.state[req["id"]]
            assert (
                state["status"] == "completed"
                and state["received_tokens"] == req["output_tokens"]
            )
        assert sm.counts["batches"] == len(trace) == sum(s.steps for s in stages)
        assert all(s.steps == s.quotes for s in stages)
        assert up["contended_intervals"] and down["downlink"]["contended_intervals"]
        trace.sort(key=lambda x: x[:2])
        rowsha = hashlib.sha256(repr([z[:4] for z in trace]).encode()).hexdigest()
        fullsha = hashlib.sha256(repr([z[:7] for z in trace]).encode()).hexdigest()
        state = state_digest(sim)
        hits = sum((b.seen for b in stages), Counter())
        summary = np.array(
            [
                [r[4], r[5], r[6], int(r[7] * 1e9), int(r[8] * 1e9), int(r[9] * 1e9)]
                for r in trace
            ],
            dtype=np.int64,
        )
        np.save(folder / "quotes.npy", summary)
        info = dict(
            configs=configs,
            hits=hits,
            fast=counts,
            rows=rowsha,
            full=fullsha,
            state=state,
            mode=mode,
            init_s=t - start,
            up_s=t1 - t,
            loop_s=t2 - t1,
            down_s=t3 - t2,
            wall_s=t3 - t,
            batch_s=sum(z[7] for z in trace),
            outside_s=t3 - t - sum(z[7] for z in trace),
            watch=watch,
            manifest=manifest,
            inputs=work,
            flow_up=up,
            output=down,
            isl=[list(s.net.wire_stats) for s in stages],
            n=len(trace),
            phases=Counter(z[2] for z in trace),
            ring_s=sum(z[8] for z in trace),
            cross_s=sum(z[9] for z in trace),
            methods={k: [len(v), sum(v)] for k, v in logs.items()},
        )
        assert sum(s[2] for s in info["isl"]) == (len(trace) - hits["wire_hits"]) * 8
        json.dump(info, open(folder / "run.json", "w"), indent=1)
        print(
            folder.name,
            len(trace),
            info["hits"],
            round(info["batch_s"] * 1e3 / len(trace), 5),
            round(info["outside_s"] * 1e3 / len(trace), 5),
            up["peak"],
            down["downlink"]["peak"],
            flush=True,
        )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--seconds", type=int, choices=[120, 1800], default=120)
    parser.add_argument(
        "--all", action="store_true", help="Include the four intermediate ablations"
    )
    args = parser.parse_args()
    args.dest.mkdir()
    token_bytes.enable()
    for mode in (
        ["base", "wire", "fast", "fastwire", "span3", "span"]
        if args.all
        else ["base", "span"]
    ):
        run(mode, args.dest / mode, args.seconds, watch=True)
