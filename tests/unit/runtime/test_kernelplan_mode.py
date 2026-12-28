"""KernelPlan-only execution reuses dependency positions, never Batch prices."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from tests.unit.runtime.test_fast_programs import batch, configuration
from astermind.common.contracts import ComputeModeConfig
from astermind.engine.compute.runtime import create_midlayer_runtime, prepare_scheduled_step
from astermind.engine.compute.kernelplan import prebuild
from src.serving.kernel_lowering.kernel_plan import KernelPlan
from src.serving.kernel_lowering.plan_templates import PlanTemplates, active_slot


class KernelPlanModeTests(TestCase):
    def test_selection_and_scope(self):
        for spelling in ("kernelplan_mode", "kernalplanmode"):
            cfg = ComputeModeConfig(compute_mode=spelling)
            self.assertEqual(cfg.compute_mode, "kernelplan_mode")
            self.assertEqual(cfg.executor_compute_mode, "midlayer")
        bank, other = PlanTemplates(), PlanTemplates()
        self.assertIsNot(bank.slots["mixed"], other.slots["mixed"])
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with bank.phase(batch(0, [(0, 8), (16, 0)]).schedule):
                self.assertIs(active_slot.get(), bank.slots["mixed"])
                raise RuntimeError("abort")
        self.assertIsNone(active_slot.get())

    def test_match_and_changed_tail_keep_native_order(self):
        cfg = configuration()
        _, execution, _ = create_midlayer_runtime(cfg, with_scheduler=False)
        source = prepare_scheduled_step(execution, batch(0, [(16, 0)]), (16,)).calls[0]
        def calls(edges):
            return tuple(replace(source, call_id=str(i), dependencies=tuple(map(str, parents)))
                         for i, parents in enumerate(edges))
        slot = PlanTemplates().slots["decode"]
        slot.lower(calls([(), (0,), (0,), (1, 2)]))
        for edges in ([(), (0,), (0,), (1, 2)], [(), (0,), (), (0, 2), (1,)], [(), (0,)]):
            current = calls(edges)
            expected = KernelPlan(current)
            with patch.object(KernelPlan, "_compute_topological_order", side_effect=AssertionError):
                bound = slot.lower(current)
            self.assertEqual(expected.topological_order(), bound.topological_order())
            self.assertIs(bound.calls[-1], current[-1])
        for edges in ([(), (8,)], [(), (2,), (1,)]):
            with self.assertRaises(ValueError):
                slot.lower(calls(edges))

    def test_templates_and_detail_use_identical_live_calls(self):
        for model, seed in (("qwen3-8b", None), ("qwen3-30b-a3b", 42)):
            cfg = replace(configuration(model), expert_routing_seed=seed)
            _, ref, _ = create_midlayer_runtime(cfg, with_scheduler=False)
            cfg = replace(cfg, kernelplan_templates=True)
            _, cur, _ = create_midlayer_runtime(cfg, with_scheduler=False)
            self.assertFalse(hasattr(ref, "kernelplan_templates"))
            self.assertFalse(hasattr(cur, "fast_plans"))
            prebuild(cfg, cur)
            bank = cur.kernelplan_templates
            self.assertEqual(bank.stats["prebuilt"], 3)
            original = tuple(s.topology for s in bank.slots.values())
            for j, rows in enumerate(([(17, 0)], [(0, 19)], [(0, 512), (0, 9)],
                                      [(0, 300), (37, 0)], [(64, 128)], [(0, 200), (31, 128)])):
                step = batch(j, rows)
                lengths = tuple(q + k if q else min(k, 8) for q, k in rows)
                a = prepare_scheduled_step(ref, step, lengths)
                b = prepare_scheduled_step(cur, step, lengths)
                self.assertEqual(a.logical_call_count, b.logical_call_count)
                self.assertEqual(tuple(c.call_id for c in a.topological_order()),
                                 tuple(c.call_id for c in b.topological_order()))
                for x, y in zip(a.calls, b.calls, strict=True):
                    self.assertEqual((x.dependencies, x.rank, x.resource, x.kernel_spec),
                                     (y.dependencies, y.rank, y.resource, y.kernel_spec))
            self.assertTrue(all(x is s.topology for x, s in zip(original, bank.slots.values())))
            self.assertEqual(sum(v for k,v in bank.stats.items() if k.endswith("_builds")), 3)
            self.assertEqual(sum(v for k,v in bank.stats.items() if k.endswith("_hits")), 6)
