"""Exercise the Fast entry, the Two-step reference and live PP transfers."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from astermind.common.bootstrap import activate

ROOT = activate()
from astermind.engine.compute import glm_decode
from astermind.engine.compute.runtime import MidlayerCellConfig, create_midlayer_runtime
from src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest


def make(tp, pp, reference=False):
    cfg = MidlayerCellConfig(
        ROOT, model_file="configs/model/glm-5.3.json", hardware_id="nvidia_h200",
        hardware_file="configs/hardware/nvidia_h200.yaml", tensor_parallel_size=tp,
        pipeline_parallel_size=pp, expert_routing_seed=42, scheduler_adapter="vllm_0_30",
        sysprism_detail=not reference, dev_reference=reference, max_model_len=4096,
        max_batched_tokens=512, max_requests=4, num_kv_blocks=256, kv_block_size_tokens=256)
    execution = create_midlayer_runtime(cfg, with_scheduler=False)[1]
    bridge = execution.dev_reference if reference else execution.sysprism_detail
    owners = {("main", r): r // tp for r in range(tp * pp)}

    def quote(index, width=1):
        rows = tuple(ScheduledRequest(f"r{i}", "decode", 0, 1, computed_tokens=2046 + index + i,
                                      raw_model_output_tokens=1) for i in range(width))
        schedule = ScheduleStep(f"main:vllm:{index}", "main", rows,
                                attention_kv_layout=execution.runtime_inputs.attention_kv_layout)
        step = SimpleNamespace(schedule=schedule, embedding_token_ids=(42,) * width,
                               kv_cache_events=(), model_source_inputs=None)
        return bridge.predict(execution, step, (64,) * width, owners, request_only=True)

    return bridge, quote


class TestAutoDecode(TestCase):
    def test_tp8_matches_reference_across_topk_and_width_changes(self):
        fast, quote = make(8, 1)
        detail, baseline = make(8, 1, reference=True)
        for index, width in enumerate((1, 1, 1, 2, 2)):
            actual = quote(index, width)
            expected = baseline(index, width)
            self.assertAlmostEqual(actual.native["duration"], expected.native["duration"], delta=1e-14)
        self.assertNotIn("glm_decode", detail.stats)
        stats = fast.stats["glm_decode"]
        self.assertEqual((stats["builds"], stats["hits"], stats["fallbacks"]), (2, 3, 0), stats)

    def test_pp_keeps_live_transfers_and_python_fallback(self):
        bridge, quote = make(2, 4)
        with patch.object(glm_decode, "uniform_counts", return_value=None):
            first = quote(0)
            second = quote(1)
        stats = bridge.stats["glm_decode"]
        self.assertEqual((stats["hits"], stats["python_routes"]), (1, 2), stats)
        self.assertTrue(second.calls)
        self.assertTrue(all(c.duration is None for c in second.calls.values()))
        self.assertIsNot(first.logical, second.logical)
        self.assertIsNot(first.logical.prices, second.logical.prices)

    def test_failed_prediction_reverts_to_native_plan(self):
        bridge, quote = make(8, 1)
        quote(0)
        with patch.object(glm_decode.DecodePlan, "predict", side_effect=ValueError("changed layout")):
            self.assertGreater(quote(1).native["duration"], 0)
        self.assertIsNone(bridge.decode_plan)
        self.assertEqual(bridge.stats["glm_decode"]["fallbacks"], 1)
        self.assertEqual(bridge.stats["legacy_batches"], 0)
