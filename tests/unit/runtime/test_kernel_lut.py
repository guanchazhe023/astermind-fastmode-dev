"""Checks for the opt-in Cell-local kernel lookup path."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from astermind.common.contracts import ComputeModeConfig
from tests.unit.runtime.test_fast_programs import batch, configuration, runtime
from astermind.engine.compute.runtime import prepare_scheduled_step
from astermind.engine.compute.kernel_lut import Curve, KernelLUT, coordinate
from src.kernel.kernel_spec import KernelKind, KernelPrediction


def point(t, group="compute"):
    return KernelPrediction(t, {group: t}, 1., group, {"sm": t})


class KernelLUTTests(TestCase):
    def test_brackets_and_boundaries(self):
        c = Curve()
        c.add(576, point(8.))
        c.add(512, point(4.))
        self.assertEqual(c.lookup(544), (point(6.), "linear"))
        self.assertEqual(c.lookup(512), (point(4.), "exact"))
        self.assertEqual(c.lookup(576), (point(8.), "exact"))
        self.assertEqual(c.xs, [512, 576])
        for x in (0, 511, 577):
            self.assertIsNone(c.lookup(x)[0])
        c.add(1024, point(10.))
        self.assertIsNone(c.lookup(700)[0])
        c.add(1088, point(12., "memory"))
        self.assertIsNone(c.lookup(1040)[0])
        for x in range(2000, 2100):
            c.add(x, point(x))
        self.assertEqual(len(c.xs), 16)

    def test_shape_and_communication_isolation(self):
        def spec(kind=KernelKind.GEMM, n=128, dtype="bf16"):
            return SimpleNamespace(kind=kind, shape={"m": 512, "n": n},
                                   hardware_id="gpu", launch=None, variant="x", dtype=dtype,
                                   attributes={}, transfer=None, execution_support="supported")

        ctx = ((512,), (0,))
        for kind in (KernelKind.COMMUNICATION, KernelKind.FUSED_MOE, KernelKind.KV_OFFLOAD):
            self.assertIsNone(coordinate(spec(kind), ctx))
        self.assertNotEqual(coordinate(spec(), ctx), coordinate(spec(n=256), ctx))
        self.assertNotEqual(coordinate(spec(), ctx), coordinate(spec(dtype="fp8"), ctx))
        att = spec(KernelKind.FLASH_ATTN)
        att.shape = {"kv_len": 512, "q_len": 1}
        self.assertNotEqual(coordinate(att, ((0, 0), (511, 300))),
                            coordinate(att, ((0, 0), (511, 250))))

    def test_real_plans_and_cell_scope(self):
        self.assertEqual(ComputeModeConfig(compute_mode="kernel_lut_mode").executor_compute_mode,
                         "midlayer")
        config = replace(configuration(), kernelplan_templates=True, kernel_lut=True)
        e = runtime(config, False)
        other = runtime(config, False)
        self.assertIsNot(e.kernel_lut, other.kernel_lut)
        for i, n in enumerate((512, 576, 544, 544)):
            plan = prepare_scheduled_step(e, batch(i, [(n, 0)]), (n,))
            preds = e.predict_plan(plan)
            self.assertEqual(set(preds), {c.call_id for c in plan.calls})
        self.assertGreater(e.kernel_lut.stats["lut_linear"], 0)
        self.assertGreater(e.kernel_lut.stats["lut_exact"], 0)
        self.assertGreater(e.kernel_lut.stats["lut_bypass"], 0)
        self.assertEqual(other.kernel_lut.points, 0)
        other.kernel_lut = KernelLUT(capacity=4)
        plan = prepare_scheduled_step(other, batch(0, [(512, 0)]), (512,))
        other.predict_plan(plan)
        self.assertEqual(other.kernel_lut.points, 4)
        self.assertGreater(other.kernel_lut.stats["lut_evictions"], 0)
