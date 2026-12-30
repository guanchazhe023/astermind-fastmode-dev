"""Run a short, auditable TP8 replay with the pinned SysPrism dev service."""

import time

start = time.perf_counter()
import argparse
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation

HERE = Path(__file__).resolve().parent


def stage_chain(cfg, tp, pp):
    """One colocated TP group per satellite, serial PP hops as in rack.json."""
    if not 1 <= pp <= 78:
        raise ValueError("invalid GLM-5.3 stage count")
    if tp == 8 and pp in (2, 4):
        return
    physical = cfg["physical"]
    satellites = [f"sat{i}" for i in range(pp)]
    physical["cells"][0]["satellites"] = satellites
    physical["satellites"] = [{"id": name} for name in [*satellites, "ground"]]
    devices = [x for x in physical["devices"] if x["id"] in ("gateway", "exit")]
    links = [physical["links"][0]]
    def connect(src, dst, gbps, latency=0):
        links.append(dict(id=f"{src}-{dst}", source=src, target=dst, bandwidth_gbps=gbps, latency_ns=latency))
    for stage, sat in enumerate(satellites):
        port = f"isl{stage}"
        if pp > 1:
            devices.append(dict(id=port, satellite=sat, kind="terminal", external_access=True, max_external_links=2))
            if stage:
                connect(f"isl{stage-1}", port, 400, 1000)
            else:
                connect(port, "exit", 1800)
        for rank in range(stage * tp, (stage + 1) * tp):
            gpu = f"g{rank}"
            devices.append(dict(id=gpu, satellite=sat, kind="gpu"))
            if pp > 1:
                connect(gpu, port, 1800)
            if not stage:
                connect(gpu, "exit", 900)
            for peer in range(stage * tp, rank):
                connect(f"g{peer}", gpu, 900)
    physical.update(devices=devices, links=links)
    cell = cfg["cells"][0]
    cell["parallel"].update(tp=tp, pp=pp)
    cell["placements"] = [dict(rank=r, device=f"g{r}") for r in range(tp * pp)]
    cell["output_device"] = f"g{(pp-1)*tp}"


def scene(args):
    cfg = json.loads((HERE / ("base.json" if args.pp == 2 else "rack.json")).read_text())
    if (args.tp != 8 or args.pp not in (2, 4)) and args.cells != 1:
        raise ValueError("custom TP/PP requires the single-Cell path")
    stage_chain(cfg, args.tp, args.pp)
    cfg["horizon_ns"] = args.horizon_seconds * 10**9
    c = cfg["cells"][0]
    c.update(
        model="configs/model/glm-5.3.json",
        max_model_len=262144,
        max_batched_tokens=8192,
        max_requests=64,
        scheduler_adapter="vllm_0_30",
        kv_block_size_tokens=64,
        expert_routing_seed=20261225,
        prefix_caching=args.prefix_caching,
    )
    cfg.update(compute_mode="fast_mode", output_delivery=args.delivery, timeline_granularity="request")
    for link in cfg["physical"]["links"]:
        if link["source"].startswith("isl") and link["target"].startswith("isl"):
            link.update(bandwidth_gbps=args.isl, latency_ns=1000)
    cfg["physical"]["links"][0].update(bandwidth_gbps=1, latency_ns=1000000)
    cfg["communication"]["inter_parameters"] = {"hop_processing_us": 0.0}
    if args.cells > 1:
        from .fleet import expand

        if not args.workload or not args.prefix_caching:
            raise ValueError("multi-Cell replay requires --prefix-caching and a geo trace")
        return expand(cfg, args.workload, args.cells)
    n = args.steps
    inputs = [(0, 8, n), (0, 66, n - 2)]
    if args.workload:
        inputs = json.loads(Path(args.workload).read_text())
    if inputs and isinstance(inputs[0], dict):
        cfg["requests"] = inputs
        return cfg
    cfg["requests"] = [
        {
            "id": f"q{i}",
            "user_device": "gateway",
            "cell": "cell",
            "arrival_ns": ns,
            "input_tokens": q,
            "input_bytes": 4 * q,
            "output_tokens": o,
            "output_bytes_per_token": 4,
        }
        for i, (ns, q, o) in enumerate(inputs)
    ]
    return cfg


def resolve_expert_scope(mode, scope=None, *, independent_moe=False):
    """Use one new sample per batch in ordered replay. Keep the full reference stage-local."""
    if scope is None:
        scope = "batch" if mode == "ordered" else "stage"
    if mode == "full" and scope != "stage":
        raise ValueError("full is the unmodified dev reference. Use ordered for batch scope.")
    if independent_moe and scope != "batch":
        raise ValueError("--independent-moe is a batch-scope validation control")
    return scope


def run(args):
    args.expert_scope = resolve_expert_scope(args.mode, args.expert_scope, independent_moe=args.independent_moe)
    if args.cells < 1 or args.max_span < 1 or args.steps < 3 or args.isl <= 0:
        raise ValueError("need a positive link, steps >=3, and max-span >=1")
    if any(os.getenv(k) for k in ("SYSPRISM_INTERVAL_LRU", "SYSPRISM_EXPERT_DRAWS", "SYSPRISM_LRU_CHECK")):
        raise ValueError("Remove previous custom LRU and sampler environment variables")
    if args.catalog:
        if args.mode != "ordered":
            raise ValueError("catalog requires ordered")
        args.catalog = str(Path(args.catalog).resolve(strict=True))
    if args.count_outputs and (
        args.delivery != "first_then_rest" or not args.summary or args.scheduler != "burst"
    ):
        raise ValueError("count-outputs needs --summary --delivery first_then_rest --scheduler burst")
    if args.fresh_wire and args.scheduler == "burst":
        raise ValueError("burst requires an invariant Wire quote. Use incremental for fresh-wire controls")
    if args.pp == 4 and args.mode in ("three", "seven"):
        raise ValueError("use layers for the 13 PP4 representatives")
    prefix = Path(args.output).resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if any(Path(str(prefix) + "." + ext).exists() for ext in ("json", "rows", "cfg", "wire", "failed")):
        raise FileExistsError(prefix)

    def save(ext, x):
        Path(str(prefix) + "." + ext).write_text(json.dumps(x, default=str, indent=1))

    cfg = scene(args)
    if args.count_outputs and (args.cells != 1 or len(cfg["requests"]) != 1 or args.prefix_caching):
        raise ValueError(
            "grouping middle outputs is only certified for one isolated request without storage"
        )
    if args.prefix_caching and args.scheduler in ("pages", "incremental"):
        raise ValueError("prefix-cached requests support native or burst scheduling")
    if args.no_trace and os.environ.get("SYSPRISM_LRU_CHECK") == "1":
        raise ValueError("retain batch rows while comparing LRU implementations")
    if not cfg["requests"]:
        raise ValueError("empty workload")
    if any(x.get("session_id") for x in cfg["requests"]) and not args.prefix_caching:
        raise ValueError("session replay requires --prefix-caching")
    options = dict(
        vars(args),
        prefix=str(prefix),
        local_gbps=900,
        across=not args.fresh_wire,
        reuse_probe=args.mode == "ordered" and args.scheduler == "burst",
        requests=len(cfg["requests"]),
        route_backend=os.getenv("SYSPRISM_EXPERT_DRAWS"),
        interval_lru=os.getenv("SYSPRISM_INTERVAL_LRU"),
        checked_lru=os.getenv("SYSPRISM_LRU_CHECK") == "1",
        shares=Counter(x["cell"] for x in cfg["requests"]),
    )
    save("cfg", cfg)
    save("options", options)

    spec = SimulationConfig.model_validate(cfg)
    stamps = {}
    now = time.perf_counter

    def timed(cls, key):
        func = getattr(cls, key)

        def wrapped(*a, **kw):
            stamps[key + "0"] = now()
            try:
                return func(*a, **kw)
            finally:
                stamps[key + "1"] = now()

        stack.enter_context(patch.object(cls, key, wrapped))

    with ExitStack() as stack:
        from functools import partial
        from .worker import install, shared_service

        stack.enter_context(shared_service(shared=args.cells > 1))
        sim = stack.enter_context(Simulation(spec, glm_replay=partial(install, cfg=options)))
        summary = None
        if args.summary:
            from astermind.engine.compute.offline.summary import FastSummary

            summary = FastSummary.for_offline(sim, count_communication_events=True)
        timed(type(sim), "_bind_cell_compute")
        timed(type(sim.host), "run")
        t = now()
        print("engine init", t - start, flush=True)
        from .host import observe

        cpu = Path(str(prefix) + ".prof") if args.host_profile else None
        with observe(cpu, args.gc_burst) as collections:
            result = sim.run()
        z = now()
        d = {
            "init": t - start,
            "wall": z - t,
            "gc": collections,
            "begin": t,
            "end": z,
            "stamps": stamps,
            "state": sim.state,
            "result": result,
        }
        worker_files = [
            Path(str(prefix) + ("." + key if args.cells > 1 else "") + ".worker")
            for key in options["shares"]
        ]
        if not all(f.exists() for f in worker_files):
            save("failed", d)
            raise RuntimeError("worker absent: " + str(d["state"])[:560])
        if len(result["requests"]) != len(cfg["requests"]) or any(
            x["status"] != "completed" for x in result["requests"].values()
        ):
            save("failed", d)
            raise RuntimeError("incomplete replay; see .failed for the raw receipt")
        if summary is not None:
            d["summary"] = summary.report()
        save("json", d)
        print("done", z - t, result["measurement"]["request_execution"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=["full", "ordered"],
    )
    p.add_argument("output")
    p.add_argument("--horizon-seconds", type=int, default=900)
    p.add_argument("--cells", type=int, default=1)
    p.add_argument("--tp", type=int, choices=[1, 2, 4, 8], default=8)
    p.add_argument("--pp", type=int, default=2)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--workload")
    p.add_argument("--catalog")
    p.add_argument("--expert-scope", choices=("stage", "batch"),
                   help="ordered shares one draw per batch by default. full always samples per stage.")
    p.add_argument("--independent-moe", action="store_true",
                   help="reprice each physical stage with identical batch-level expert loads")
    p.add_argument("--dev", default=os.environ.get("SYSPRISM_SRC"))
    p.add_argument("--delivery", choices=["by_batch", "first_then_rest"], default="by_batch")
    p.add_argument("--residency", choices=("native", "frontier", "check"), default="native")
    p.add_argument("--prefix-caching", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--host-profile", action="store_true")
    p.add_argument("--gc-burst", action="store_true")
    p.add_argument("--count-outputs", action="store_true")
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--scheduler", choices=["native", "pages", "incremental", "burst"], default="native")
    p.add_argument("--max-span", type=int, default=32)
    p.add_argument("--isl", type=float, default=400.0)
    p.add_argument("--fresh-wire", action="store_true")
    p.add_argument("--repeat", action="store_true")
    run(p.parse_args())
