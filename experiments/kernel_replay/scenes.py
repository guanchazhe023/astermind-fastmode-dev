"""GLM-5.3 configurations for the standard Simulation entry point."""
import json
from pathlib import Path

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
