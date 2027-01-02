"""Public mode selection with real vLLM scheduling and inter-satellite PP."""
from unittest import TestCase

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from examples.native.compute_comm_matrix import scene


class ModeDispatchTests(TestCase):
    def test_native_reference_and_fast_dev(self):
        for mode in ("detail_mode", "fast_mode"):
            raw = scene("DS03", compute_mode=mode)
            raw.update(timeline_granularity="request", fast_isl_scope="global")
            raw["requests"] = raw["requests"][:1]
            raw["requests"][0].update(input_tokens=14, output_tokens=3)
            cell = raw["cells"][0]
            cell.update(max_model_len=4096, max_batched_tokens=512, enable_chunked_prefill=True,
                        num_kv_blocks=256)
            if mode == "fast_mode":
                cell["scheduler_adapter"] = "auto"
            with self.subTest(mode=mode), Simulation(SimulationConfig.model_validate(raw)) as sim:
                result = sim.run()
                self.assertEqual(result["status"], "completed")
                report = result["measurement"]
                self.assertEqual(report["compute_mode"], mode)
                self.assertEqual(report["timeline_granularity"], "request")
                counts = report["request_execution"]
                self.assertEqual(counts["batches"], 3)
                self.assertGreater(counts["isl_operations"], 0)
                if mode == "fast_mode":
                    self.assertNotIn("detail_backends", report)
                    stats = report["fast_backends"]["cellA"]
                    self.assertEqual(stats["commit"], "5a4509d4a615e45bf2a30e1884607a5614ed8cd3")
                    self.assertEqual(stats["sysprism_batches"], 3)
                    self.assertEqual(stats["legacy_batches"], 0)
                    self.assertEqual(counts["fast"], 3)
                else:
                    self.assertFalse(hasattr(sim.cells["cellA"].execution, "sysprism_detail"))
                    self.assertNotIn("fast_backends", report)
                    stats = report["detail_backends"]["cellA"]
                    self.assertEqual(stats["commit"], "5a4509d4a615e45bf2a30e1884607a5614ed8cd3")
                    self.assertEqual(stats["legacy_batches"], 0, stats)
                    self.assertEqual(stats["sysprism_batches"], 3)
                    bridge = sim.cells["cellA"].execution.dev_reference
                    self.assertIsNone(bridge.request_layout)
                    reuse = bridge.context.cache_stats()["step_reuse"]
                    for stage in ("step_operator_graph", "physical_kernel_plan", "timeline"):
                        self.assertNotIn("test_bypass", reuse[stage]["rebuild_reasons"])
                        self.assertEqual(reuse[stage]["reuses"] + reuse[stage]["rebuilds"], 3)
                    self.assertEqual(counts["detail"], 3)
