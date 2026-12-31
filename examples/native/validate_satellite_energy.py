"""Run three small, CPU-only paired energy simulations on the DS03 topology."""
import csv
from math import isclose
from pathlib import Path
import sys

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from examples.native.compute_comm_matrix import scene


def run(model, card, mode, enabled=True):
    raw = scene("DS03", compute_mode=mode)
    hardware = "nvidia_" + card
    raw["communication"]["default_hardware_id"] = hardware
    raw.update(energy=dict(enabled=enabled, record_batches=True), horizon_ns=None,
               fast_isl_scope="global", requests=raw["requests"][:1])
    raw["requests"][0].update(input_tokens=16, output_tokens=6)
    cell = raw["cells"][0]
    cell.update(model=f"configs/model/{model}.json", hardware=f"configs/hardware/{hardware}.yaml",
                hardware_id=hardware, max_model_len=512, max_batched_tokens=512,
                kv_block_size_tokens=256, num_kv_blocks=256, scheduler_adapter="vllm_0_30")
    if model == "glm-5.3":
        for sat in ("satA", "satB"):
            for i in (2, 3):
                gpu = f"{sat}-gpu-{i}"
                raw["physical"]["devices"].append(dict(id=gpu, satellite=sat, kind="gpu"))
                raw["physical"]["links"].append(dict(id=gpu+"-local", source=gpu,
                    target=sat+"-switch-0", bandwidth_gbps=1000, latency_ns=100))
        cell.update(expert_routing_seed=42, parallel=dict(tp=2, pp=4),
                    placements=[dict(rank=i, device=f"sat{'AB'[i//4]}-gpu-{i%4}") for i in range(8)],
                    output_device="satB-gpu-2")
    sim = Simulation(SimulationConfig.model_validate(raw))
    try:
        report = sim.run()
        assert report["status"] == "completed"
        return {k: report.get(k) for k in ("measurement", "cell_energy", "energy_batches", "satellite_energy")}
    finally:
        sim.close()


def check(model, card):
    detail = run(model, card, "detail_mode")
    fast = run(model, card, "fast_mode")
    disabled = run(model, card, "fast_mode", enabled=False)
    times = {r["measurement"]["simulated_time_ns"] for r in (detail, fast, disabled)}
    assert len(times) == 1
    for report in (detail, fast):
        cell = report["cell_energy"]["cellA"]
        sats = report["satellite_energy"]
        assert cell["complete"] and len(report["energy_batches"]) == 6
        assert isclose(sum(s["gpu_j"] for s in sats.values()), cell["energy_j"], abs_tol=1e-9)
        assert isclose(sum(b["dynamic_j"] for b in report["energy_batches"]), cell["dynamic_j"], abs_tol=1e-9)
    for sat, a in detail["satellite_energy"].items():
        b = fast["satellite_energy"][sat]
        for key in ("bus_j", "battery_j", "gpu_j", "isl_j", "gsl_j"):
            assert isclose(a[key], b[key], rel_tol=1e-11, abs_tol=1e-9), (sat, key, a[key], b[key])
    for d, f in zip(detail["energy_batches"], fast["energy_batches"], strict=True):
        assert d["step"] == f["step"] and d["calls"] == f["calls"]
        assert isclose(d["dynamic_j"], f["dynamic_j"], rel_tol=1e-11, abs_tol=1e-10)
        yield (model, card, d["step"], d["calls"], d["energy_j"], f["energy_j"],
               d["dynamic_j"], f["dynamic_j"], d.get("logical_compute_j", 0) + d.get("logical_memory_j", 0),
               d.get("proxy_j", 0), d.get("partial_calls", 0), d["start_s"], d["end_s"])


def main(output):
    with Path(output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "card", "step", "calls", "detail_gpu_j", "fast_gpu_j",
                         "detail_dynamic_j", "fast_dynamic_j", "detail_logical_j",
                         "detail_fallback_j", "detail_partial_calls", "detail_start_s", "detail_end_s"))
        for model, card in (("glm-5.3", "h200"), ("qwen3-4b", "a800"), ("qwen3-4b", "h200")):
            writer.writerows(check(model, card))
            print(model, card, "passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "satellite_energy.csv")
