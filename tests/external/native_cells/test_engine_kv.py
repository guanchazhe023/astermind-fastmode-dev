"""Native vLLM 0.30. Migration is a main Engine event, never a worker RPC."""
from unittest import TestCase

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from examples.native.compute_comm_matrix import scene


class EngineKVTests(TestCase):
    def test_transfer_and_admission(self):
        for mode, operation, timeline in (("fast_mode", "move", "request"),
                                          ("detail_mode", "copy", "request"),
                                          ("fast_mode", "copy", "batch")):
            with self.subTest(mode=mode, operation=operation, timeline=timeline):
                raw = scene("DS06-" + operation, compute_mode=mode)
                raw.update(timeline_granularity=timeline, cell_power={"cellA": dict(active_w=100, idle_w=2)})
                if mode == "fast_mode" and timeline == "request":
                    raw.update(fast_cell_local_history=True, cell_selection="least_loaded_per_turn",
                               fast_decode_table=True)
                for cell in raw["cells"]:
                    cell.update(scheduler_adapter="vllm_0_30", enable_chunked_prefill=True)
                # Neither request carries a manual hit hint.
                raw["requests"][1].pop("prefix_hit_tokens")
                with Simulation(SimulationConfig.model_validate(raw), cell_init_workers=1) as engine:
                    summary = None
                    if mode == "fast_mode":
                        from astermind.engine.compute.offline.summary import FastSummary
                        summary = FastSummary.for_offline(engine)
                    result = engine.run()
                    view = engine.global_state()
                    self.assertIsNotNone(view["links"])
                    self.assertTrue(view["topology"]["links"])
                    self.assertEqual(view["kv"], result["session_kv"])
                    self.assertGreater(view["energy"]["cellA"]["energy_j"], 0)
                    self.assertIsNone(view["energy"]["cellB"]["energy_j"])
                    self.assertFalse(engine.kv.pending)
                    self.assertEqual(sum(engine.kv.reserved.values()), 0)
                    self.assertEqual(sum(engine.kv.ready.values()), 0)
                    if summary:
                        self.assertEqual(summary.hit_tokens["context1"], 32)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["measurement"]["timeline_granularity"], timeline)
                record = result["migrations"]["copy0"]
                self.assertEqual(record["owner"], "engine")
                self.assertEqual(record["state"], "completed")
                self.assertEqual(record["bytes"], record["bytes_per_rank"] * 2)
                self.assertEqual(view["kv"]["cellA"]["session"]["resident_prefix_tokens"],
                                 32 if operation == "copy" else 0)
                self.assertEqual(view["kv"]["cellB"]["session"]["resident_prefix_tokens"], 48)
