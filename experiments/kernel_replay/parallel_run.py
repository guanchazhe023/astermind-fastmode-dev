"""Run rank-aware short windows on Jiateng. No changes to the simulation clock."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from contextlib import ExitStack

from examples.native.compute_comm_matrix import scene
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation


def fixture(tp, pp, dp, pd, fault, output=2):
    if output < 2:
        raise ValueError("fixture needs two or more output tokens")
    if fault and not pd:
        raise ValueError("KV faults require PD")
    cfg = scene("DS08-kv-failure" if fault == "link" else "DS08")
    if not fault:
        cfg["horizon_ns"] = 600_000_000_000
    c = cfg["cells"][0]
    n = tp * dp * pp
    if n < 2 or n % 2:
        raise ValueError("two-star fixture requires an even number of workers")
    local = n if pd else n // 2
    c.update(
        expert_routing_seed=20261225,
        model="configs/model/glm-5.3.json",
        scheduler_adapter="vllm_0_30",
        parallel=dict(tp=tp, dp=dp, pp=pp, ep=tp * dp if dp > 1 else 1),
        wide_ep_enabled=dp > 1,
        kv_block_size_tokens=64,
        max_model_len=256,
        deployment="pd_disagg" if pd else "colocated",
        max_batched_tokens=256,
        placements=[],
        output_device="satB-gpu-0",
    )
    for j, s in enumerate(("satA", "satB")):
        for i in range(local):
            dev = f"{s}-gpu-{i}"
            if i >= 8:
                cfg["physical"]["devices"].append(dict(id=dev, satellite=s, kind="gpu"))
                cfg["physical"]["links"].append(
                    dict(
                        id=dev + "-local",
                        source=dev,
                        target=s + "-switch-0",
                        bandwidth_gbps=1000,
                        latency_ns=100,
                    )
                )
            c["placements"].append(
                dict(rank=j * local + i, device=dev, pool=("prefill", "decode")[j] if pd else "main")
            )
    if not pd:
        c["output_device"] = c["placements"][tp * dp * (pp - 1)]["device"]
    cfg["requests"] = [
        dict(cfg["requests"][0], id=f"r{i}", output_tokens=1 if i == 1 else output, input_tokens=9 + i)
        for i in range(dp + 1)
    ]
    return cfg


def run(cfg, mode, fault, expert_scope=None):
    if mode not in ("full", "project"):
        raise ValueError("expected project or validation reference")
    cfg = dict(cfg, compute_mode="fast_mode", fast_backend="unsure")
    cfg.setdefault("energy", {"enabled": False})
    cfg.setdefault("fast_isl_scope", "global")
    start = perf_counter()
    with ExitStack() as stack:
        class ScopedSimulation(Simulation):
            _decode_reference = mode == "full"
            _decode_expert_scope = expert_scope

        # Reference is the validation oracle only. Production and measured
        # replay use exactly the public fast_mode dispatch.
        driver = ScopedSimulation if mode == "full" or expert_scope is not None else Simulation
        sim = stack.enter_context(driver(SimulationConfig.model_validate(cfg)))
        if fault == "capacity":
            # Force one genuine retry without shrinking the hardware profile.
            cell = sim.cells["cellA"]
            fn = cell.decode.backend.try_reserve_pd_destination
            attempts = []

            def reserve(spec):
                attempts.append(spec.request_id)
                return None if len(attempts) == 2 else fn(spec)

            stack.enter_context(patch.object(cell.decode.backend, "try_reserve_pd_destination", reserve))
        ready = perf_counter()
        result = sim.run()
        done = perf_counter()
        receipts = {}
        for name, cell in sim.cells.items():
            pd = hasattr(cell, "decode")
            pools = (cell.prefill, cell.decode) if pd else (cell,)
            receipts[name] = dict(
                kv={s.backend.config.pool_name: s._kv_bytes for s in pools},
                steps=[(s.backend.config.pool_name, s.steps) for s in pools],
                shared_isl=[getattr(s.batch_executor.comm, "shared_bandwidth", None) for s in pools],
                shared_fabric=[s.batch_executor.comm is sim.network.communication_policy for s in pools],
                reserved=[len(owner._pd_reserved_requests) for owner in getattr(cell, "destinations", ())],
                prices=cell.execution.receipts,
                wave_plans=cell.execution.performance_stats()["wave_plans"],
                setup=cell.execution.client.info,
                runtime=cell.execution.runtime_inputs,
                handoffs=cell.handoffs if pd else {},
                pending=len(cell.pending) + len(cell.transferring) + len(cell.held) if pd else 0,
            )
        stats = dict(
            config=cfg,
            status=result["status"],
            cold_s=ready - start,
            run_s=done - ready,
            cells=receipts,
            requests=result["requests"],
            outputs=result["produced_outputs"],
            completions=result["compute_completions"],
            transfers=result["transfers"],
            communication=result["communication_runtime_stats"],
            batches=[
                {
                    k: b.get(k)
                    for k in (
                        "step_id",
                        "pool_name",
                        "start_time_ticks",
                        "end_time_ticks",
                        "status",
                        "native_communication_duration_charged_s",
                    )
                }
                for b in result["batches"]
            ],
        )
        if fault == "capacity":
            stats["attempts"] = attempts
            if len(attempts) < 3:
                raise AssertionError("missing retry")
        return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--reference", dest="mode", action="store_const", const="full", default="project",
                   help="validation only: recompute the full device graph")
    p.add_argument("--expert-scope", choices=("stage", "batch"), help="default batch for homogeneous TP, stage for EP and reference")
    p.add_argument("--config", type=Path)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--dp", type=int, default=2)
    p.add_argument("--pd", action="store_true")
    p.add_argument("--decode-tokens", type=int, default=2, help="total output tokens including the seed")
    p.add_argument("--stagger", action="store_true", help="queue a multi-page prompt during active execution")
    p.add_argument("--fault", choices=("capacity", "link"))
    args = p.parse_args()
    cfg = (
        json.loads(args.config.read_bytes())
        if args.config
        else fixture(args.tp, args.pp, args.dp, args.pd, args.fault, args.decode_tokens)
    )
    if args.stagger:
        if args.config or args.fault:
            p.error("--stagger is for normal generated fixtures only")
        cfg["requests"].append(
            dict(cfg["requests"][0], id="late", input_tokens=49, input_bytes=196, arrival_ns=24_500_000)
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run(cfg, args.mode, args.fault, args.expert_scope)
    with args.output.open("x") as f:
        json.dump(result, f, default=str, indent=1)
    print(args.output, result["status"], result["run_s"])
    for c in result["cells"].values():
        if not all(c["shared_isl"]):
            raise AssertionError("flow-level sharing inactive")
        if c["pending"] or any(c["kv"].values()) or any(c["reserved"]):
            raise AssertionError("incomplete handoff or KV release")


if __name__ == "__main__":
    main()
