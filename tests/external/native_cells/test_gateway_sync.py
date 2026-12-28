"""Gateway placement through the live communication allocator and native vLLM."""
import json
from pathlib import Path
from unittest import TestCase

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation


def scene(name, timeline, mode="fast_mode"):
    data = json.loads(Path(f"examples/native/{name}.json").read_bytes())
    data.update(horizon_ns=6_000_000_000, compute_mode=mode, timeline_granularity=timeline,
                gateway_sync=dict(battery=dict(active_w=75, idle_w=2,
                                               initial_soc=.9, capacity_j=20_000)))
    for cell in data["cells"]:
        cell.update(scheduler_adapter="vllm_0_30", hardware_id="nvidia_h200",
                    hardware="configs/hardware/nvidia_h200.yaml", enable_chunked_prefill=True)
    return data


class GatewaySyncTests(TestCase):
    def test_example_uses_energy_to_break_the_tie(self):
        cfg = SimulationConfig.load("examples/native/scored_gateway.json")
        with Simulation(cfg) as engine:
            result = engine.run()
        self.assertEqual(result["status"], "completed")
        decisions = result["decisions"]
        self.assertEqual([d["report_round"] for d in decisions], [0, 0, 1])
        self.assertEqual(decisions[0]["cell"], "cellB")
        self.assertEqual(decisions[0]["soc"], .9)
        self.assertEqual(result["requests"]["r0"]["metrics"]["e2e_ns"],
                         result["requests"]["r0"]["completed_ns"])

    def test_independent_publication_and_cold_wait(self):
        data = scene("two_cells", "batch")
        physical = data["physical"]
        for device in physical["devices"]:
            if device["id"].startswith("exit"):
                device["max_external_links"] = 2
        physical["devices"].append(dict(physical["devices"][0], id="slow"))
        for link in list(physical["links"]):
            if link["source"] == "user":
                physical["links"].append(dict(link, id=link["id"]+"b", source="slow",
                                              latency_ns=3_000_000))
        requests = data["requests"]
        requests[1]["arrival_ns"] = 5_000_000_001
        requests[2]["arrival_ns"] = 5_000_100_000
        requests.append(dict(requests[2], id="r3", user_device="slow"))
        with Simulation(SimulationConfig.model_validate(data)) as engine:
            result = engine.run()
        self.assertEqual(result["status"], "completed")
        decisions = {d["request"]: d for d in result["decisions"]}
        self.assertEqual([decisions[r["id"]]["report_round"] for r in requests], [0, 0, 1, 0])
        self.assertEqual(decisions["r0"]["time_ns"], decisions["r0"]["received_ns"])
        self.assertEqual(decisions["r0"]["time_ns"], 10_000)
        self.assertLess(decisions["r2"]["soc"], .9)
        self.assertEqual(result["gateway_sync"]["publication_events"], 4)
        self.assertEqual(result["gateway_sync"]["latest"]["slow"]["delay_ns"], 3_000_000)
        self.assertEqual(result["gateway_sync"]["delay_frames"], 1)

    def test_move_changes_next_round(self):
        for mode in ("fast_mode", "detail_mode"):
            with self.subTest(mode=mode):
                data = scene("session_migration_tp2", "request", mode)
                data["migrations"][0]["mode"] = "move"
                follow = data["requests"][1]
                follow.pop("cell")
                follow.pop("prefix_hit_tokens")
                follow["arrival_ns"] = 5_000_100_000
                with Simulation(SimulationConfig.model_validate(data)) as engine:
                    result = engine.run()
                self.assertEqual(result["status"], "completed")
                decision = result["decisions"][-1]
                self.assertEqual(decision["cell"], "cellB")
                self.assertEqual(decision["kv_tokens"], 32)
                self.assertEqual(decision["report_round"], 1)
                self.assertEqual(result["gateway_sync"]["publication_events"], 2)
                self.assertEqual(decision["received_ns"] - decision["sample_ns"], 10_000)
