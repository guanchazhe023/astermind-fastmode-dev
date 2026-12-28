"""Pinned standalone SysPrism 8f3e0dc vs AsterMind's Detail boundary."""
from types import SimpleNamespace
from unittest import TestCase

from astermind.common.bootstrap import activate

ROOT = activate()
from astermind.engine.compute.cell_compute import TimedPlan
from astermind.engine.compute.runtime import (
    MidlayerCellConfig, create_midlayer_runtime, prepare_scheduled_step,
)
from src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest


def runtime(tp=1, pp=1, ep=False, **overrides):
    cfg = MidlayerCellConfig(
        ROOT, model_file="configs/model/" + ("qwen3-30b-a3b" if ep else "qwen3-4b") + ".json",
        hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
        tensor_parallel_size=tp, pipeline_parallel_size=pp, enable_expert_parallel=ep,
        expert_routing_seed=42 if ep else None, scheduler_adapter="vllm_0_30",
        sysprism_detail=True, **overrides)
    return create_midlayer_runtime(cfg, with_scheduler=False)[1]


def batch(index):
    row = ScheduledRequest("r0", "decode" if index else "prefill", 0 if index else 14,
                           index, computed_tokens=index * 14, raw_model_output_tokens=1)
    schedule = ScheduleStep(f"main:vllm:{index}", "main", (row,))
    return SimpleNamespace(schedule=schedule, embedding_token_ids=(42,) * schedule.token_count,
                           kv_cache_events=(), model_source_inputs=None)


class SysPrismDetailTests(TestCase):
    def test_hardware_evidence_is_packaged(self):
        import hashlib
        import json
        from pathlib import Path
        from astermind.engine.compute.sysprism.src.kernel.hardware_spec import HWSpec
        directory = Path(ROOT).parent / "sysprism/configs/hardware"
        for device in ("nvidia_h200", "nvidia_a800", "metax_c500", "ascend_910b"):
            with self.subTest(device=device):
                self.assertEqual(HWSpec(directory / (device + ".yaml")).hardware_id, device)
                data = directory.parents[1] / "launch_data" / device
                manifest = json.loads((data / "gemm_launch_selection.manifest.json").read_bytes())
                raw = (data / "gemm_launch_selection.csv.zst").read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["csv_compressed_sha256"])

    def test_wide_ep_uses_current_routing_for_remote_traffic(self):
        cfg = MidlayerCellConfig(
            ROOT, model_file="configs/model/deepseek-v3.json", hardware_id="nvidia_h200",
            hardware_file="configs/hardware/nvidia_h200.yaml", compute_mode="roofline",
            scheduler_adapter="vllm_0_30", data_parallel_size=2, enable_expert_parallel=True,
            expert_routing_seed=42, max_model_len=256, max_batched_tokens=16,
            kv_block_size_tokens=256, sysprism_detail=True)
        execution = create_midlayer_runtime(cfg, with_scheduler=False)[1]
        step = batch(0)
        step.schedule = ScheduleStep("main:vllm:0", "main", step.schedule.requests,
                                     attention_kv_layout="mla")
        plan = prepare_scheduled_step(execution, step, (14,), owners={("main", 0): 0, ("main", 1): 1})
        self.assertIsInstance(plan, TimedPlan, execution.sysprism_detail.stats)
        self.assertTrue(plan.routed)
        for key, matrix in plan.routed.items():
            if plan.calls[key].transfer.operation == "all_gatherv":
                self.assertFalse(any(matrix[1]))

    def test_standalone_two_step_durations(self):
        # Independent dev execute_step, eager BF16, H200, 14-token prompt.
        for tp, pp, ep, count, seconds in (
            (1, 1, False, 478, (0.003947781442989424, 0.0038341587261426203)),
            (2, 2, False, 1040, (0.00249709501060339, 0.0024081732652709905)),
            (2, 1, True, 2036, (0.008269512376274645, 0.0036385911992083673)),
        ):
            execution = runtime(tp, pp, ep)
            owners = {("main", rank): "A" for rank in range(tp * pp)}
            for i, expected in enumerate(seconds):
                with self.subTest(tp=tp, pp=pp, ep=ep, step=i):
                    plan = prepare_scheduled_step(execution, batch(i), (14,), owners=owners)
                    self.assertIsInstance(plan, TimedPlan, execution.sysprism_detail.stats)
                    self.assertEqual(len(plan.native["offsets"]), count)
                    self.assertAlmostEqual(plan.native["duration"], expected, delta=1e-15)
            self.assertEqual(execution.sysprism_detail.stats["sysprism_batches"], 2)

    def test_only_cross_satellite_pipeline_is_deferred(self):
        execution = runtime(2, 2)
        owners = {("main", r): r // 2 for r in range(4)}
        plan = prepare_scheduled_step(execution, batch(0), (14,), owners=owners)
        self.assertFalse(plan.native)
        sends = {k for k, call in plan.calls.items()
                 if call.transfer and call.transfer.operation == "send_recv"}
        self.assertTrue(sends)
        self.assertEqual(sends, {k for k, call in plan.calls.items() if call.duration is None})

    def test_fast_and_legacy_remain_available(self):
        self.assertFalse(hasattr(runtime(compute_mode="fast_mode"), "sysprism_detail"))
        execution = runtime()
        execution.sysprism_detail.disabled = "custom profile"
        plan = prepare_scheduled_step(execution, batch(0), (14,), owners={("main", 0): "A"})
        self.assertNotIsInstance(plan, TimedPlan)
        self.assertTrue(plan.calls)
        self.assertEqual(execution.sysprism_detail.stats["reasons"], {"custom profile": 1})
