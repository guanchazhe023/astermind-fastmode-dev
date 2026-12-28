"""Check the prebound table path against a fresh physical plan."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime.test_fast_programs import batch, configuration, runtime
from astermind.engine.compute.cell_compute import predict_device_plan
from astermind.engine.compute.kernel_samples import capture, create_collector, deployment_key
from astermind.engine.compute.kernel_table import OfflineKernelTable, compile_table
from astermind.engine.compute.kernelplan import prebuild
from astermind.engine.compute.runtime import prepare_scheduled_step
from astermind.engine.compute.table_graph import TableGraphs, _shape
from src.serving.kv_cache.kv_cache_events import KVCacheAction


def scheduled(index, rows):
    step = batch(index, rows)
    step.schedule = replace(step.schedule, requests=tuple(
        replace(r, raw_model_output_tokens=1) for r in step.schedule.requests))
    return step


class TableGraphTests(TestCase):
    def test_shape_boundaries(self):
        def key(k):
            return _shape(scheduled(1, [(0, k)]), (128,), ((4, 512), (128, 128)), 512)
        self.assertEqual(key(544), key(546))
        self.assertNotEqual(key(546), key(547))  # compressed state write
        self.assertNotEqual(key(547), key(639))  # extra compression boundary
        self.assertNotEqual(key(2047), key(2051))  # scored top-k
        self.assertNotEqual(key(16384), key(16512))  # metadata width
        step = scheduled(1, [(0, 512)])
        step.kv_cache_events = (SimpleNamespace(action=KVCacheAction.LOAD),)
        self.assertIsNone(_shape(step, (128,), (), None))

    def test_native_local_and_live(self):
        for tp in (1, 2):
            with self.subTest(tp=tp):
                cfg = replace(configuration(tp=tp), kernelplan_templates=True)
                execution = runtime(cfg, False)
                ref = create_collector(cfg)
                cases = [[(128, 0)], [(0, 128)], [(0, 512)], [(0, 128), (128, 0)]]
                samples = [capture(ref, [(q, k, 0) for q, k in rows], i, list(range(tp)))
                           for i, rows in enumerate(cases)]
                deployment = deployment_key(cfg)
                execution.kernel_lut = OfflineKernelTable(
                    compile_table(deployment, samples), deployment, Counter())
                owners = {("main", i): i for i in range(tp)}
                bank = TableGraphs(execution, owners)
                prebuild(cfg, execution, bank)
                self.assertEqual(len(bank.startup), 3)
                for j, rows in enumerate(cases):
                    step = scheduled(10 + j, rows)
                    lengths = tuple(q or 128 for q, k in rows)
                    plan = prepare_scheduled_step(execution, step, lengths)
                    estimates, external, native = predict_device_plan(plan, execution, owners)
                    bound = bank.lookup(step, lengths)
                    if rows == [(0, 512)]:
                        # The native FA3 implementation switches to split + combine.
                        self.assertIsNone(bound)
                        bank.remember(step, lengths, plan)
                        bound = bank.lookup(scheduled(30, rows), lengths)
                        self.assertIsNotNone(bound)
                        self.assertTrue(all(k.startswith("main:vllm:30:") for k in bound.calls))
                        bound = bank.lookup(step, lengths)
                    self.assertIsNotNone(bound, rows)
                    self.assertEqual(bound.native, native)
                    self.assertEqual(len(bound.logical), len(plan.calls))
                    self.assertEqual(set(bound.calls), set(estimates))
                    for c in plan.calls:
                        got = bound.calls[c.call_id]
                        if c.call_id in external:
                            self.assertIsNone(got.duration)
                            self.assertEqual(got.transfer, c.kernel_spec.transfer)
                        else:
                            self.assertEqual(got.duration, estimates[c.call_id].t_total_s)
                self.assertEqual(bank.stats["startup_graph_hits"], len(cases) - 1)
                self.assertEqual(len(bank.recent), 1)
                scratch_graph = next(iter(bank.startup.values()))
                execution._source_workspace_capacity_by_pool["main"] = (100,) * tp
                cold = replace(scratch_graph, workspace=(200,) * tp)
                warm = replace(scratch_graph, workspace=(10,) * tp)
                for graph in (cold, warm):
                    graph.bind(execution, scheduled(25, cases[0]).schedule)
                    self.assertEqual(execution._source_workspace_capacity_by_pool["main"], (200,) * tp)
                self.assertIsNone(bank.lookup(scheduled(20, [(0, 128), (0, 128)]), (128, 128)))
                self.assertIsNone(bank.lookup(scheduled(21, [(0, 4096)]), (128,)))
                self.assertIsNone(bank.lookup(scheduled(22, [(128, 0)]), (256,)))
