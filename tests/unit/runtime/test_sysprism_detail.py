"""Pinned standalone Uni3Sim 5a4509d4 vs AsterMind's SysPrism Fast adapter."""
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
    def test_public_mode_selection(self):
        from astermind.builder.config import SimulationConfig
        from astermind.engine.simulation import _sysprism_fast
        from examples.native.compute_comm_matrix import scene

        for mode in ("detail_mode", "midlayer", "fast_mode"):
            config = SimulationConfig.model_validate(scene("DS03", compute_mode=mode))
            self.assertEqual(_sysprism_fast(config, config.cells[0]), mode == "fast_mode")
        for key in ("fast_decode_table", "fast_decode_reuse_window", "fast_prefill_reuse",
                    "fast_approximate_decode", "fast_approximate_prefill", "fast_stable_decode"):
            raw = scene("DS03", compute_mode="fast_mode")
            raw[key] = True
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                SimulationConfig.model_validate(raw)
        for key in ("kernel_table_file", "fast_roofline", "isolated_isl_table_file"):
            raw = scene("DS03", compute_mode="fast_mode")
            raw["cells"][0][key] = "obsolete"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                SimulationConfig.model_validate(raw)

    def test_hardware_evidence_is_packaged(self):
        import hashlib
        import json
        from pathlib import Path
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
        directory = Path(ROOT).parent / "uni3sim/configs/hardware"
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

    def test_wide_ep_lane_dispatch_on_v4_pro(self):
        # TP8 stays on one satellite. Each DP collective uses one rank from
        # each satellite in the current pipeline stage, including idle ranks.
        for dp, prompts in ((2, (14,)), (4, (14, 13, 12, 11))):
            cfg = MidlayerCellConfig(
                ROOT, model_file="configs/model/deepseek-v4-pro.json",
                hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
                tensor_parallel_size=8, pipeline_parallel_size=4, data_parallel_size=dp,
                enable_expert_parallel=True, expert_routing_seed=42, scheduler_adapter="vllm_0_30",
                sysprism_detail=True, kv_block_size_tokens=256, max_model_len=4096,
                max_batched_tokens=512, max_requests=4, num_kv_blocks=64)
            execution = create_midlayer_runtime(cfg, with_scheduler=False)[1]
            owners = {("main", rank): rank // 8 for rank in range(dp * 32)}
            for i in (0, 1):
                with self.subTest(dp=dp, step=i):
                    rows = tuple(ScheduledRequest(
                        f"r{rank}", "decode" if i else "prefill", 0 if i else length, i,
                        computed_tokens=length * i, raw_model_output_tokens=1, data_parallel_rank=rank)
                        for rank, length in enumerate(prompts))
                    schedule = ScheduleStep(f"main:vllm:{i}", "main", rows, attention_kv_layout="mla")
                    step = SimpleNamespace(schedule=schedule, embedding_token_ids=(42,) * schedule.token_count,
                                           kv_cache_events=(), model_source_inputs=None)
                    plan = prepare_scheduled_step(execution, step, prompts, owners=owners)
                    stats = execution.sysprism_detail.stats
                    self.assertEqual(stats["legacy_batches"], 0, stats)
                    self.assertEqual(stats["sysprism_batches"], i + 1)
                    self.assertIsInstance(plan, TimedPlan)
                    self.assertEqual(len(plan.routed), execution.model.num_hidden_layers * 8 * 4)
                    for name, matrix in plan.routed.items():
                        self.assertIsNone(plan.calls[name].duration)
                        self.assertEqual(len(matrix), dp)
                        self.assertTrue(all(len(row) == dp and row[k] == 0 for k, row in enumerate(matrix)))
                        if name.endswith("dispatch-hidden"):
                            self.assertEqual(tuple(zip(*matrix)), plan.routed[name.replace("dispatch-hidden", "combine")])
                            if dp == 2:
                                self.assertFalse(any(matrix[1]))
                    self.assertTrue(any(any(row) for matrix in plan.routed.values() for row in matrix))
                    del plan

    def test_standalone_two_step_durations(self):
        # Independent dev execute_step, eager BF16, H200, 14-token prompt.
        for tp, pp, ep, count, seconds in (
            (1, 1, False, 478, (0.003947781442989424, 0.0038341587261426203)),
            (2, 2, False, 1040, (0.00249709501060339, 0.0024081732652709905)),
            (2, 1, True, 2036, (0.008358768559654953, 0.003717374447769355)),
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

    def test_fast_prefill_uses_detail_only_for_unbound_gather(self):
        from astermind.engine.compute.uni3sim.src.kernel.kernel_base import (
            Unsupported, predict, unbound_gather_cost,
        )
        from unittest.mock import patch
        from src.kernel.predictors.vector import VectorPredictor

        cfg = MidlayerCellConfig(
            ROOT, model_file="configs/model/glm-5.3.json",
            hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
            tensor_parallel_size=2, pipeline_parallel_size=4, expert_routing_seed=42,
            scheduler_adapter="vllm_0_30", sysprism_detail=True, kv_block_size_tokens=256,
            max_model_len=4096, max_batched_tokens=512, max_requests=4, num_kv_blocks=256)
        execution = create_midlayer_runtime(cfg, with_scheduler=False)[1]
        bridge = execution.sysprism_detail
        owners = {("main", rank): rank // 2 for rank in range(8)}
        step = batch(0)
        with patch.object(bridge, "_detail_gather", wraps=bridge._detail_gather) as gather:
            plan = bridge.predict(execution, step, (14,), owners)
        self.assertIsInstance(plan, TimedPlan, bridge.stats)
        self.assertEqual(bridge.stats["legacy_batches"], 0)
        self.assertGreater(bridge.stats["detail_gather_predictions"], 0)
        self.assertIsNone(unbound_gather_cost.get())

        spec = gather.call_args_list[0].args[0]
        self.assertEqual(spec.variant, "gather")
        self.assertIsNone(spec.launch)
        expected = VectorPredictor().analytical_without_launch(spec, execution.hardware_by_id[cfg.hardware_id])
        copies = [call for key, call in plan.calls.items() if key.endswith(":attention:key-nope-copy")]
        self.assertTrue(copies)
        self.assertTrue(all(call.duration == expected.t_total_s for call in copies))
        with self.assertRaises(Unsupported):
            predict(spec, bridge.context.hardware_by_id[cfg.hardware_id], "two_step")

    def test_glm_pipeline_rebinds_decode_and_keeps_live_sends(self):
        from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE, _FAST_GLM_PP

        for tp, pp, ep, width in ((2, 4, False, 1), (2, 2, True, 3), (8, 1, False, 1)):
            cfg = MidlayerCellConfig(
                ROOT, model_file="configs/model/glm-5.3.json",
                hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
                tensor_parallel_size=tp, pipeline_parallel_size=pp, enable_expert_parallel=ep,
                expert_routing_seed=42, scheduler_adapter="vllm_0_30",
                sysprism_detail=pp > 1, dev_reference=pp == 1,
                max_model_len=40960, max_batched_tokens=4096, max_requests=32,
                num_kv_blocks=4096, kv_block_size_tokens=256, enable_chunked_prefill=True,
                compute_mode="midlayer")
            execution = create_midlayer_runtime(cfg, with_scheduler=False)[1]
            owners = {("main", rank): rank // tp for rank in range(pp * tp)}
            bridge = execution.sysprism_detail if pp > 1 else execution.dev_reference

            def predict(i, size):
                rows = tuple(ScheduledRequest(f"r{j}", "decode", 0, 1,
                    computed_tokens=2045 + i + j, raw_model_output_tokens=1) for j in range(size))
                schedule = ScheduleStep(f"main:vllm:{i}", "main", rows,
                                        attention_kv_layout=execution.runtime_inputs.attention_kv_layout)
                step = SimpleNamespace(schedule=schedule, embedding_token_ids=(42+i,) * size,
                                       kv_cache_events=(), model_source_inputs=None)
                plan = bridge.predict(execution, step, (64,) * size, owners)
                self.assertIsInstance(plan, TimedPlan, bridge.stats)
                return plan

            with self.subTest(tp=tp, pp=pp, ep=ep):
                for i in range(4):
                    bound = predict(i, width)
                self.assertFalse(_FAST_GLM_PP.get())
                stats = bridge.context.cache_stats()["step_reuse"]
                for part in ("step_operator_graph", "physical_kernel_plan", "timeline"):
                    self.assertGreater(stats[part]["reuses"], 0)
                sends = [c for c in bound.calls.values() if c.transfer and c.transfer.operation == "send_recv"]
                self.assertEqual(bool(sends), pp > 1)
                self.assertTrue(all(c.duration is None for c in sends))
                # Fresh source at identical live KV and routing inputs. The
                # retained recording may use a different step namespace.
                execution = create_midlayer_runtime(cfg, with_scheduler=False)[1]
                bridge = execution.sysprism_detail if pp > 1 else execution.dev_reference
                token = _BYPASS_REUSE.set(True)
                try:
                    for i in range(4):
                        fresh = predict(i, width)
                finally:
                    _BYPASS_REUSE.reset(token)
                def signature(plan):
                    calls = [(c.rank, c.kind, c.resources, c.duration, c.transfer) for c in plan.calls.values()]
                    ids = {key: i for i, key in enumerate(plan.calls)}
                    dag = [((ids[name], idx), tuple((ids[k], n) for k, n in deps), rest)
                           for (name, idx), deps, *rest in plan.logical]
                    return calls, dag
                self.assertEqual(signature(bound), signature(fresh))

    def test_reference_handles_gather_prefill_and_resets_scopes(self):
        from astermind.engine.compute.uni3sim.src.kernel.kernel_base import unbound_gather_cost
        from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
        from astermind.engine.compute.detail_schedule import RequestPlan

        cfg = MidlayerCellConfig(
            ROOT, model_file="configs/model/glm-5.3.json",
            hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
            tensor_parallel_size=2, pipeline_parallel_size=4, expert_routing_seed=42,
            scheduler_adapter="vllm_0_30", dev_reference=True, kv_block_size_tokens=256,
            max_model_len=4096, max_batched_tokens=512, max_requests=4, num_kv_blocks=256)
        execution = create_midlayer_runtime(cfg, with_scheduler=False)[1]
        owners = {("main", rank): rank // 2 for rank in range(8)}
        plan = prepare_scheduled_step(execution, batch(0), (14,), owners=owners, request_only=True)
        bridge = execution.dev_reference
        self.assertIsInstance(plan, TimedPlan, bridge.stats)
        self.assertNotIsInstance(plan, RequestPlan)
        self.assertGreater(bridge.stats["detail_gather_predictions"], 0)
        self.assertEqual(bridge.stats["legacy_batches"], 0)
        self.assertTrue(any(c.duration is None and c.transfer.operation == "send_recv"
                            for c in plan.calls.values()))
        self.assertIsNone(unbound_gather_cost.get())
        self.assertFalse(_BYPASS_REUSE.get())
        self.assertFalse(hasattr(execution, "sysprism_detail"))

    def test_old_plan_compiler_and_unisim_fallback_remain_available(self):
        self.assertFalse(hasattr(runtime(compute_mode="fast_mode"), "sysprism_detail"))
        execution = runtime()
        execution.sysprism_detail.disabled = "custom profile"
        plan = prepare_scheduled_step(execution, batch(0), (14,), owners={("main", 0): "A"})
        self.assertNotIsInstance(plan, TimedPlan)
        self.assertTrue(plan.calls)
        self.assertEqual(execution.sysprism_detail.stats["reasons"], {"custom profile": 1})
