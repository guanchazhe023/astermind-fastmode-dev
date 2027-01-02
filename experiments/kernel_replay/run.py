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


def placement(pp):
    """Use only the first TP group of the two-satellite fixture for PP1."""
    cfg = json.loads((HERE / ("rack.json" if pp == 4 else "base.json")).read_text())
    if pp == 1:
        physical = cfg["physical"]
        cell = cfg["cells"][0]
        group = next(g for g in physical["cells"] if g["id"] == cell["id"])
        other = group["satellites"].pop()
        physical["satellites"] = [s for s in physical["satellites"] if s["id"] != other]
        physical["devices"] = [d for d in physical["devices"] if d["satellite"] != other]
        devices = {d["id"] for d in physical["devices"]}
        physical["links"] = [e for e in physical["links"] if {e["source"], e["target"]} <= devices]
        cell["placements"] = [p for p in cell["placements"] if p["device"] in devices]
        cell["parallel"]["pp"] = 1
        cell["output_device"] = cell["ingress_device"]
    return cfg


def scene(args):
    if args.config:
        if args.workload or args.pp != 1 or args.mode != "project":
            raise ValueError("--config requires --pp 1 and a complete Fast scene without --workload")
        data = json.loads(Path(args.config).read_bytes())
        spec = SimulationConfig.model_validate(data)
        if spec.compute_mode != "fast_mode" or spec.timeline_granularity == "batch":
            raise ValueError("expected a request-level Fast scene")
        from .integrated import validate_layout
        validate_layout(spec, 1, args.prefix_caching)
        data["timeline_granularity"] = "request"
        args.cells = len(spec.cells)
        data["output_delivery"] = args.delivery
        return data
    cfg = placement(args.pp)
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
    cfg.update(compute_mode="fast_mode", energy={"enabled": False}, output_delivery=args.delivery, timeline_granularity="request")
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


def pool_blocks(cfg):
    """Measure one homogeneous replica using the same native allocator as replay."""
    from astermind.common.bootstrap import activate
    root = activate()
    from astermind.engine.compute.runtime import MidlayerCellConfig, create_midlayer_runtime

    def settings(c):
        return MidlayerCellConfig(
            root, model_file=c.model, hardware_file=c.hardware, hardware_id=c.hardware_id,
            tensor_parallel_size=c.parallel.tp, pipeline_parallel_size=c.parallel.pp,
            compute_mode="fast_mode", scheduler_adapter=c.scheduler_adapter,
            enable_prefix_caching=c.prefix_caching, expert_routing_seed=c.expert_routing_seed,
            enable_chunked_prefill=c.enable_chunked_prefill,
            long_prefill_token_threshold=c.long_prefill_token_threshold,
            max_model_len=c.max_model_len, max_batched_tokens=c.max_batched_tokens,
            max_requests=c.max_requests, num_kv_blocks=c.num_kv_blocks,
            kv_block_size_tokens=c.kv_block_size_tokens, fast_kv_pool_blocks=c.fast_kv_pool_blocks,
        )

    layouts = {settings(c) for c in SimulationConfig.model_validate(cfg).cells}
    if len(layouts) != 1:
        raise ValueError("one catalog requires homogeneous replica settings")
    backends, _, _ = create_midlayer_runtime(layouts.pop())
    try:
        backend, = backends.values()
        if backend.config.kv_block_size_tokens != 16:
            raise ValueError("TP8 catalogs require native 16-token pages")
        return backend.config.num_kv_blocks
    finally:
        for backend in backends.values():
            backend.close()


def run(args):
    if args.probe_pool:
        if not args.config:
            raise ValueError("--probe-pool requires --config")
        blocks = pool_blocks(scene(args))
        with Path(args.output).open("x") as stream:
            print(blocks, file=stream)
        return
    if args.cells < 1 or args.max_span < 1 or args.steps < 3 or args.isl <= 0:
        raise ValueError("need a positive link, steps >=3, and max-span >=1")
    if args.mode == "full" and args.pp == 1:
        raise ValueError("PP1 full-graph comparisons use run.sh check_shared 1")
    if args.catalog:
        if args.mode != "project":
            raise ValueError("the validation reference cannot use a Decode catalog")
        args.catalog = str(Path(args.catalog).resolve(strict=True))
    if args.count_outputs and (
        args.delivery != "first_then_rest" or not args.summary or args.scheduler != "burst"
    ):
        raise ValueError("count-outputs needs --summary --delivery first_then_rest --scheduler burst")
    if args.expert_scope is None:
        args.expert_scope = "stage" if args.mode == "full" else "batch"
    if args.expert_scope == "batch" and args.mode != "project":
        raise ValueError("batch-shared expert loads require project (TP8, DP1, EP1)")
    if args.interior_step and not (
        args.scheduler == "burst" and args.mode == "project" and args.prefix_caching and args.summary
        and os.getenv("SYSPRISM_LRU_CHECK") != "1"
    ):
        raise ValueError("interior-step requires project, burst, prefix caching and summary without LRU checks")
    if args.local_single and (
        args.mode != "project"
        or not args.catalog
        or not os.getenv("SYSPRISM_LENGTH_PRICES")
        or os.getenv("SYSPRISM_LRU_CHECK") == "1"
    ):
        raise ValueError("local-single requires project + catalog + verified attention prices")
    if args.fresh_wire and args.scheduler == "burst":
        raise ValueError("burst requires an invariant Wire quote. Use incremental for fresh-wire controls")
    prefix = Path(args.output).resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if any(Path(str(prefix) + "." + ext).exists() for ext in ("json", "rows", "cfg", "wire", "failed")):
        raise FileExistsError(prefix)

    def save(ext, x):
        Path(str(prefix) + "." + ext).write_text(json.dumps(x, default=str, indent=1))

    cfg = scene(args)
    if args.count_outputs and (args.cells != 1 or len(cfg["requests"]) != 1 or args.prefix_caching):
        raise ValueError("grouping middle outputs is only certified for one isolated request without storage")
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
        requests=len(cfg["requests"]),
        route_backend=os.getenv("SYSPRISM_EXPERT_DRAWS"),
        interval_lru=os.getenv("SYSPRISM_INTERVAL_LRU"),
        checked_lru=os.getenv("SYSPRISM_LRU_CHECK") == "1",
        shares=None if args.config else Counter(x["cell"] for x in cfg["requests"]),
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
        class RecordedReplay(Simulation):
            _decode_options = str(prefix) + ".options"

        from .worker import shared_service

        stack.enter_context(shared_service(shared=args.cells > 1))
        def progress(event):
            print("startup", event, flush=True)

        sim = stack.enter_context(RecordedReplay(
            spec, share_cpu_imports=False, startup_progress=progress if args.config else None
        ))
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
            result = sim.run(drain=True) if args.config else sim.run()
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
        active = {s["cell"] for s in sim.state.values() if s.get("cell")} if args.config else options["shares"]
        worker_files = [
            Path(str(prefix) + ("." + key if args.cells > 1 else "") + ".worker") for key in active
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
    p.add_argument("--reference", dest="mode", action="store_const", const="full", default="project",
                   help="validation only: recompute the full device graph")
    p.add_argument("output")
    p.add_argument("--horizon-seconds", type=int, default=900)
    p.add_argument("--cells", type=int, default=1)
    p.add_argument("--pp", type=int, choices=[1, 2, 4], default=2)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--workload")
    p.add_argument("--probe-pool", action="store_true", help="measure native KV pages without replay")
    p.add_argument("--config", help="complete TP8 Fast SimulationConfig, including network and requests")
    p.add_argument("--catalog")
    p.add_argument("--expert-scope", choices=("stage", "batch"), help="default batch, reference requires stage")
    p.add_argument("--dev", default=os.environ.get("SYSPRISM_SRC", "/root/uni3dev_5a4509d/new"))
    p.add_argument("--delivery", choices=["by_batch", "first_then_rest"], default="first_then_rest")
    p.add_argument("--residency", choices=("native", "frontier", "check"), default="native")
    p.add_argument("--prefix-caching", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--host-profile", action="store_true")
    p.add_argument("--gc-burst", action="store_true")
    p.add_argument(
        "--local-single",
        action="store_true",
        help="evaluate width-one TP Decode at the scheduler using validated kernel components",
    )
    p.add_argument(
        "--interior-step",
        action="store_true",
        help="also commit one proven stable step strictly before the grant boundary",
    )
    p.add_argument("--count-outputs", action="store_true")
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--scheduler", choices=["native", "pages", "incremental", "burst"], default="native")
    p.add_argument("--max-span", type=int, default=64)
    p.add_argument("--isl", type=float, default=400.0)
    p.add_argument("--fresh-wire", action="store_true")
    p.add_argument("--repeat", action="store_true")
    run(p.parse_args())
