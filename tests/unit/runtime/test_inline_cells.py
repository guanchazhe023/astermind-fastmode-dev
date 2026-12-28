"""Process topology must not change simulation semantics."""
import os
from types import SimpleNamespace as NS
from unittest import TestCase

from astermind.common.bootstrap import activate
activate()
from astermind.builder.config import SimulationConfig
from astermind.engine.compute.inline_cells import InlineRuntime, _setenv
from examples.native.compute_comm_matrix import scene
from src.serving.backend import vllm_scheduler_process as sdk


class InlineCellTests(TestCase):
    def test_default_and_explicit_contract(self):
        raw = scene("DS06-copy", compute_mode="fast_mode")
        for cell in raw["cells"]:
            cell.update(scheduler_adapter="vllm_0_30", enable_chunked_prefill=True)
        for change in ({}, dict(compute_mode="detail_mode"), dict(timeline_granularity="batch"),
                       dict(compute_placement="engine"), dict(fast_isl_scope="global", migrations=[])):
            with self.subTest(change=change):
                self.assertEqual(SimulationConfig.model_validate(dict(raw, **change)).cell_execution, "in_process")
        with self.assertRaisesRegex(ValueError, "migration requires separate"):
            SimulationConfig.model_validate(dict(raw, fast_isl_scope="global"))
        with self.assertRaisesRegex(ValueError, "in_process"):
            SimulationConfig.model_validate(dict(raw, cell_execution="multiprocess"))

    def test_failure_releases_context_and_environment(self):
        key = "VLLM_PP_LAYER_PARTITION"
        before = os.environ.get(key)
        runtime = InlineRuntime()
        self.addCleanup(runtime.close)
        def create(_):
            self.assertIs(sdk.inline_runtime.get(), runtime)
            _setenv(runtime.stack, key, "3,4")
            raise ValueError("fixture")
        with self.assertRaisesRegex(ValueError, "fixture"):
            runtime.create(create, None)
        self.assertIsNone(sdk.inline_runtime.get())
        with self.assertRaisesRegex(RuntimeError, "one in-process"):
            InlineRuntime()
        runtime.close()
        self.assertEqual(os.environ.get(key), before)
        InlineRuntime().close()

    def test_independent_pending_steps(self):
        from unittest.mock import patch
        finished = []
        def scheduler(cell):
            def complete(step, at, **flags):
                finished.append((step.owner, at))
            control = NS(plan_step=lambda now: NS(schedule=NS(step_id=1), owner=cell),
                         complete_step=complete)
            return sdk._scheduler_dispatch(control, frozenset())
        with patch.object(sdk, "_verify_no_cuda_context"):
            a, b = scheduler("a"), scheduler("b")
            a(("plan_step", 0))
            b(("plan_step", 0))
            b(("complete_step", 1, 2, False, False, False))
            a(("complete_step", 1, 3, False, False, False))
        self.assertEqual(finished, [("b", 2), ("a", 3)])
