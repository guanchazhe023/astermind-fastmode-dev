"""Compare FastSummary with and without conservative private work in native vLLM."""
from unittest import TestCase
from unittest.mock import patch

from astermind.builder.config import SimulationConfig
from astermind.engine.compute.offline.summary import FastSummary
from astermind.engine.simulation import Simulation
from examples.native.compute_comm_matrix import scene


class NativeLookaheadTests(TestCase):
    def run_case(self, raw, enabled):
        cfg = SimulationConfig.model_validate(dict(raw, fast_cell_lookahead=enabled))
        with Simulation(cfg, cell_init_workers=1) as sim:
            summary = FastSummary.for_offline(sim)
            result = sim.run()
            self.assertFalse(sim.kv.pending)
            if enabled:
                self.assertFalse(+sim.request_driver.pending_inputs)
            stats = result["measurement"]["request_execution"]
            fields = ("status", "requests", "migrations", "decisions", "cell_energy",
                      "request_state_events", "session_kv", "compute_completions")
            return {**{key: result[key] for key in fields},
                    "batches": stats["batches"], "hits": dict(summary.hit_tokens)}

    def test_racing_upload_and_eviction(self):
        from astermind.engine.compute import factory
        original = factory.vllm030_byte_budget

        def small_pool(config, model, hardware):
            sizes, *args = original(config, model, hardware)
            block = config.kv_block_size_tokens * model.kv_bytes_per_token_for_layer_range(
                config.tensor_parallel_size, 0, model.num_hidden_layers)
            return (tuple(6 * block for _ in sizes), *args)

        for pressure in (False, True):
            with self.subTest(pressure=pressure):
                raw = scene("DS06-copy", compute_mode="fast_mode")
                raw.update(timeline_granularity="request", output_delivery="first_then_rest",
                           cell_power={"cellA": dict(active_w=100, idle_w=1)})
                for cell in raw["cells"]:
                    cell.update(scheduler_adapter="vllm_0_30", enable_chunked_prefill=True,
                                max_model_len=80)
                raw["requests"][1].pop("prefix_hit_tokens")
                if pressure:
                    raw["requests"].append(dict(
                        id="pressure", user_device="user", cell="cellA", arrival_ns=6000000,
                        session_id="other", context_id="z1", input_tokens=64,
                        output_tokens=2, input_bytes=256))
                    for link in raw["physical"]["links"]:
                        if link["id"] == "isl":
                            link["bandwidth_gbps"] = 0.1
                with patch.object(factory, "vllm030_byte_budget", small_pool):
                    old = self.run_case(raw, False)
                    new = self.run_case(raw, True)
                self.assertEqual(old, new)
                child = new["requests"]["context1"]
                if pressure:
                    self.assertEqual(child["status"], "failed")
                    self.assertNotIn("prefill_start_ticks", child)
                    self.assertEqual(new["migrations"]["copy0"]["reason"], "target_commit_failed")
                    self.assertEqual(new["requests"]["pressure"]["status"], "completed")
                else:
                    self.assertEqual(new["hits"]["context1"], 32)
                    self.assertLess(int(child["input_ready_ticks"]), int(child["kv_ready_ticks"]))
                    self.assertGreaterEqual(int(child["prefill_start_ticks"]), int(child["kv_ready_ticks"]))
