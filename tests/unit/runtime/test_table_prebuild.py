"""Structural reuse remains independent of a Cell's live pricing and queue."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tests.unit.runtime.test_table_graph import scheduled
from tests.unit.runtime.test_fast_programs import configuration, runtime
from astermind.engine.clock import Time
from astermind.engine.comm.operator import CommunicationOperator
from astermind.engine.compute.fast_mode.cell_isl import OrderedServices
from astermind.engine.compute.fast_mode.live import LiveGraph
from astermind.engine.compute.fast_mode.relay import transfer_fields
from astermind.engine.compute.kernel_samples import capture, create_collector, deployment_key
from astermind.engine.compute.kernel_table import compile_table, write_table
from astermind.engine.compute.kernelplan import prebuild
from astermind.engine.compute.request_worker import LocalQueue
from astermind.engine.compute.table_archive import attach
from astermind.engine.compute.table_graph import TableGraphs, _shape
from astermind.engine.compute.table_schedule import IndexedDAG, IndexedSchedule, TableSchedule


class PrebuildTests(TestCase):
    def test_local_cells_share_only_matching_immutable_table_inputs(self):
        from astermind.engine.compute.inline_cells import InlineRuntime
        from astermind.engine.compute.kernel_table import OfflineKernelTable
        from src.serving.backend.vllm_scheduler_process import inline_runtime
        cfg = configuration()
        source = create_collector(cfg)
        samples = [capture(source, [(128, 0, 0)], 0, [0, 1])]
        doc = compile_table(deployment_key(cfg), samples)
        owner = InlineRuntime()
        self.addCleanup(owner.close)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "prices.gz"
            cfg = replace(cfg, kernel_table_file=str(path))
            write_table(path, doc)
            token = inline_runtime.set(owner)
            try:
                first = OfflineKernelTable.load(cfg, {})
                second = OfflineKernelTable.load(cfg, {})
                self.assertIs(first.curves, second.curves)
                self.assertIsNot(first.stats, second.stats)
                self.assertIsNot(first, second)
                with self.assertRaisesRegex(ValueError, "deployment"):
                    OfflineKernelTable.load(replace(cfg, tensor_parallel_size=1), {})
                write_table(path, dict(doc, deployment={}))
                with self.assertRaisesRegex(ValueError, "deployment"):
                    OfflineKernelTable.load(cfg, {})
            finally:
                inline_runtime.reset(token)
        owner.finish_startup()
        self.assertFalse(owner.tables)

    def test_local_preload_shares_programs_without_aliasing_live_banks(self):
        from astermind.engine.compute.inline_cells import InlineRuntime
        from src.serving.backend.vllm_scheduler_process import inline_runtime
        owner = InlineRuntime()
        self.addCleanup(owner.close)
        with TemporaryDirectory() as temp:
            cfg = configuration()
            path = Path(temp) / "prices.gz"
            source = create_collector(cfg)
            samples = [capture(source, [(128, 0, 0)], 0, [0, 1]),
                       capture(source, [(0, 128, 0)], 1, [0, 1])]
            write_table(path, compile_table(deployment_key(cfg), samples))
            cfg = replace(cfg, kernel_table_file=str(path), kernelplan_templates=True,
                          graph_prompt_hints=(128,))
            def create():
                token = inline_runtime.set(owner)
                try:
                    return runtime(cfg, False)
                finally:
                    inline_runtime.reset(token)
            a, b, c = create(), create(), create()
            owner.finish_startup()
            def bind(ex, x, y):
                table = TableGraphs(ex, {("main", 0): x, ("main", 1): y}, "paged_varlen")
                prebuild(cfg, ex, table)
                return table
            first = bind(a, "A", "B")
            with patch("astermind.engine.compute.kernelplan.prepare_scheduled_step",
                       side_effect=AssertionError("identical deployment rebuilt a graph")):
                second = bind(b, "C", "D")
            self.assertTrue(first.startup)
            self.assertEqual(second.stats["shared_graph_loads"], len(tuple(first.startup_programs())))
            self.assertIsNot(first.startup, second.startup)
            self.assertIsNot(first.stats, second.stats)
            self.assertIsNot(first.recent, second.recent)
            self.assertIs(next(first.startup_programs())[1], next(second.startup_programs())[1])
            different = bind(c, "E", "E")
            self.assertFalse(different.stats["shared_graph_loads"])

    def test_static_links_and_collective_matrix_invalidation(self):
        from astermind.builder.config import SimulationConfig
        from astermind.engine.network_host import DeviceRuntimeHost, DeviceCommunicationRuntime
        from examples.native.compute_comm_matrix import scene

        data = scene("DS03", compute_mode="fast_mode")
        data["requests"] = []
        cfg = SimulationConfig.model_validate(data)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        self.addCleanup(host.close)
        comm = DeviceCommunicationRuntime(host, topology).communication_policy
        self.addCleanup(comm.close)
        comm.prepare_fast_frames(public_events=True)
        before = comm._refresh()
        host.net.prepare_static_devices()
        host.net.revision += 1
        first = comm._refresh(force=True)
        self.assertEqual(before.edges, first.edges)
        cached = host.net._path_route_cache
        self.assertTrue(cached.fixed_rows)
        frame = comm.fast_frame
        def expand(key, matrix):
            op = CommunicationOperator("all_to_all", None, ("satA-gpu-0", "satB-gpu-0"),
                    100, "aggregate_input", traffic_matrix_bytes=matrix, cell_id="c", task_id=key)
            return frame.plan(comm.network, comm.policy, op, host.now, comm._refresh())
        a = expand("a", ((0, 40), (60, 0)))
        b = expand("b", ((0, 40), (60, 0)))
        c = expand("c", ((0, 60), (40, 0)))
        self.assertIs(a.waves, b.waves)
        self.assertEqual(b.selection["task_id"], "b")
        self.assertNotEqual(b.waves, c.waves)
        link = next(i for i in cached.fixed_rows
                    if host.net.metadata(host.net.edge_by_id[i]).get("device_link_id"))
        host.net.failed_device_links.add(host.net.metadata(host.net.edge_by_id[link])["device_link_id"])
        host.net.revision += 1
        comm._refresh(force=True)
        self.assertEqual(cached.link_states[link]["state"], "DOWN")
        host.net.failed_device_links.clear()
        host.net.revision += 1
        self.assertEqual(comm._refresh(force=True).edges, before.edges)

    def test_clock_records_preserve_ticks_order_and_mutable_tail(self):
        from astermind.engine.record_store import ClockRecords, CompressedRecords
        from astermind.engine.timeline import TimelineEvent
        packed, reference = ClockRecords(chunk_size=3), CompressedRecords(chunk_size=3)
        for n in range(11):
            time = Time.from_ticks(10**24 + n)
            event = TimelineEvent(time, 3, n, "kernel:start", "c", {"n": n})
            if n % 3 == 0:
                packed.callback(time)
                reference.append(dict(time_s=time, kind="external_callback", request_id=None))
            elif n % 3 == 1:
                packed.dispatch(time, event)
                reference.append(dict(time_s=time, priority=3, sequence=n, event=event.kind,
                                      owner_id="c", metadata={"n": n}))
            else:
                for records in (packed, reference):
                    records.append(dict(time_s=time, kind="link_state", request_id=None))
        for records in (packed, reference):
            records[-1]["observed"] = True
        self.assertEqual(list(packed[::-1]), list(reference[::-1]))
        self.assertEqual(list(packed), list(reference))
        self.assertEqual([r["time_s"].ticks for r in packed], list(range(10**24, 10**24+11)))
        self.assertEqual(packed[-2]["time_ticks"], str(10**24+9))

    def test_offline_gc_is_scoped(self):
        import gc
        from astermind.engine.simulation import _table_event_allocations
        saved = gc.get_threshold()
        try:
            gc.set_threshold(700, 10, 10)
            with self.assertRaises(ZeroDivisionError):
                with _table_event_allocations(True):
                    raise ZeroDivisionError
            self.assertEqual(gc.get_threshold(), (700, 10, 10))
            gc.set_threshold(2500, 11, 9)
            with _table_event_allocations(True):
                self.assertEqual(gc.get_threshold(), (2500, 11, 9))
        finally:
            gc.set_threshold(*saved)

    def test_grouped_kv_validation_matches_reference(self):
        from src.serving.backend.vllm import _NativeVLLMControlPlane
        raw = [[0, 0, 2], [4, 5, 0]]
        manager = SimpleNamespace(get_blocks=lambda rid: SimpleNamespace(get_block_ids=lambda: raw),
                                  block_pool=SimpleNamespace(null_block=SimpleNamespace(block_id=0)))
        adapter = SimpleNamespace(_kv_group_geometry=(1, 1),
                                  scheduler=SimpleNamespace(kv_cache_manager=manager))
        def read(fast):
            adapter._table_block_checks = fast
            try:
                return _NativeVLLMControlPlane._block_ids(adapter, "session")
            except (RuntimeError, TypeError) as exc:
                return type(exc), str(exc)
        self.assertEqual(read(True), ((0, 0, 2), (4, 5, 0)))
        for new in ([5, 7, 0], [5, 7, 7], [0, 0, 0], [True, 2], ["text"]):
            raw[1] = new
            self.assertEqual(read(True), read(False))
        raw.append([])
        self.assertEqual(read(True), read(False))

    def test_uniform_routes_match_every_expert(self):
        from src.serving.workload.runtime_inputs import (
            _UNIFORM_ROUTING_DISTRIBUTION, seeded_expert_token_counts,
        )
        from astermind.engine.compute.table_routing import _counts
        for n, experts, topk in [(0, 16, 1), (1, 256, 8), (3, 17, 17), (65, 133, 6), (203, 512, 12)]:
            for seed in (0, 3, 100002):
                kw = dict(source_id="native-测试", root_seed=seed, moe_invocation_id=f"step-{seed}",
                          distribution=_UNIFORM_ROUTING_DISTRIBUTION,
                          hot_expert_count=None, hot_expert_weight=None)
                got = _counts(n, experts, topk, **kw)
                self.assertEqual(got, seeded_expert_token_counts(n, experts, topk, **kw))
                self.assertEqual(sum(got), n * topk)

    def test_single_token_folds_only_unobservable_expert_ids(self):
        from astermind.engine.compute.table_routing import RoutingProgram
        from src.serving.workload.runtime_inputs import seeded_expert_token_counts

        group = RoutingProgram((((0,), 1, None), ((4,), 1, None)), (), ())
        for n, k in ((32, 1), (128, 6), (256, 8), (9, 9)):
            ops = [(None, k, k, (i, ()), 1) for i in range(2)]
            ops.append((None, 1, 524, ("history", 0), 1))
            self.assertEqual(group.invariant_topk(ops), k)
            for seed in range(5):
                counts = seeded_expert_token_counts(1, n, k, source_id="test", root_seed=seed,
                                                     moe_invocation_id="main:1")
                self.assertEqual((n - counts.count(0), sum(counts)), (k, k))
            self.assertIsNone(group.invariant_topk(ops[:1]))
            self.assertIsNone(group.invariant_topk([*ops, (None, k, k, (0, (0,)), 1)]))
            self.assertIsNone(group.invariant_topk([*ops, (None, k, k+1, (0, ()), 1)]))
            for dynamic in (replace(group, transfers=(("send", 0, True, 16),)),
                            replace(group, replica_tokens=(1, 0)),
                            replace(group, groups=(((0,), 2, None), group.groups[1])),
                            replace(group, groups=(((0, 1), 1, None), group.groups[1])),
                            replace(group, groups=(((0,), 1, (1,)), group.groups[1]))):
                self.assertIsNone(dynamic.invariant_topk(ops))

    def test_total_only_matches_full_interpolation(self):
        from astermind.engine.compute.kernel_table import _Surface
        surface = _Surface([[x, y, [z, 0.1, "g", {"g": z}, {}], 1, z, z]
                            for x, y, z in [(0, 0, 1.001), (0, 7, 1.337),
                                            (9, 2, 0.909), (9, 13, 2.201)]])
        for x in range(-1, 11):
            for y in range(-1, 15):
                full, mode = surface.lookup(x, y)
                value, observed = surface.lookup(x, y, total_only=True)
                self.assertEqual((value, observed), (full.t_total_s if full is not None else None, mode))

    def test_rank_local_compression_boundaries(self):
        def key(a, b):
            step = scheduled(0, [(0, a), (0, b)])
            left, right = step.schedule.requests
            step.schedule = replace(step.schedule, requests=(left, replace(right, data_parallel_rank=1)))
            return _shape(step, (16, 16), ((4, None),), 128)
        self.assertEqual(key(544, 547), key(545, 547))
        self.assertNotEqual(key(544, 547), key(547, 544))

    def test_offline_graph_roundtrip(self):
        with TemporaryDirectory() as temp:
            original, target = (Path(temp) / f for f in ("raw.gz", "graph.gz"))
            cfg = configuration()
            reference = create_collector(cfg)
            cases = [[(128, 0)], [(0, 128)], [(0, 128), (128, 0)]]
            samples = [capture(reference, [(q, k, 0) for q, k in rows], i, [0, 1])
                       for i, rows in enumerate(cases)]
            write_table(original, compile_table(deployment_key(cfg), samples))
            raw = original.read_bytes()
            summary = attach(cfg, [0, 1], original, target, [128, 128], layout="paged_varlen")
            self.assertEqual(summary["phases"], ["decode", "mixed", "prefill"])
            self.assertEqual(raw, original.read_bytes())
            cfg = replace(cfg, kernel_table_file=str(target), kernelplan_templates=True,
                          graph_prompt_hints=(128, 128))
            owners = {("main", 0): "left", ("main", 1): "right"}
            execution = runtime(cfg, False)
            bank = TableGraphs(execution, owners, "paged_varlen")
            with patch("astermind.engine.compute.kernelplan.prepare_scheduled_step",
                       side_effect=AssertionError("do not repeat unpriced probes")):
                prebuild(cfg, execution, bank)
            self.assertEqual(bank.stats["graphs_restored"], summary["programs"])
            self.assertEqual(bank.stats["archive_warmups_reused"], 1)
            # A new prompt histogram needs its own probes even when the
            # archived deployment and the previously known prices match.
            other_cfg = replace(cfg, graph_prompt_hints=(129,))
            other = runtime(other_cfg, False)
            changed = TableGraphs(other, owners, "paged_varlen")
            prebuild(other_cfg, other, changed)
            self.assertEqual(changed.stats["archive_warmups_reused"], 0)
            self.assertEqual(changed.stats["graphs_restored"], summary["programs"])
            for i, rows in enumerate(cases):
                step = scheduled(i+5, rows)
                step.schedule = replace(step.schedule, attention_kv_layout="paged_varlen")
                plan = bank.lookup(step, (128,) * len(rows))
                self.assertIsNotNone(plan)
                self.assertTrue(all(c.startswith(step.schedule.step_id + ":") for c in plan.calls))
                self.assertEqual(len(plan.logical), len(plan.calls))
            self.assertFalse(bank.recent)
            # Moving both ranks onto the same satellite invalidates the archive.
            execution = runtime(cfg, False)
            local = TableGraphs(execution, dict.fromkeys(owners, "local"), "paged_varlen")
            prebuild(cfg, execution, local)
            self.assertEqual(local.stats["archive_mismatches"], 1)
            self.assertEqual(local.stats["graphs_restored"], 0)

    def test_prebuilt_chunks_and_attention_domains(self):
        from astermind.engine.compute.build_kernel_table import validate_rows
        from astermind.engine.compute.cell_compute import predict_device_plan
        from astermind.engine.compute.kernel_samples import sample_requests
        from astermind.engine.compute.runtime import prepare_scheduled_step

        with TemporaryDirectory() as temp:
            original, target = (Path(temp) / f for f in ("raw.gz", "graph.gz"))
            cfg = replace(configuration(), max_batched_tokens=256)
            ref = create_collector(cfg)
            grid = [[(128, 0, 0)], [(0, 128, 0)], [(0, 512, 0)],
                    [(256, 0, 0, 600)], [(256, 256, 0, 600)], [(88, 512, 0, 600)]]
            for values in grid:
                validate_rows(values, cfg)
            for bad in ([(32, 0, 0, 30)], [(0, 2, 0, 4)], [(10, 0, 0, 0)], [(32, 0)]):
                with self.assertRaises(ValueError):
                    validate_rows(bad, cfg)
            doc = compile_table(deployment_key(cfg),
                                (capture(ref, v, i, [0, 1]) for i, v in enumerate(grid)))
            write_table(original, doc)
            attach(cfg, [0, 1], original, target, [128, 600], grid=grid, layout="paged_varlen")
            from astermind.engine.compute.table_archive import verify
            image = target.read_bytes()
            with patch("astermind.engine.compute.kernelplan.prepare_scheduled_step",
                       side_effect=AssertionError("coverage must not build a plan")):
                check = verify(cfg, [0, 1], target, grid + [[(11, 0, 0)]],
                               first_step=10, layout="paged_varlen")
            self.assertEqual(check["hits"], len(grid))
            self.assertEqual(check["misses"], [dict(index=6, step_id="main:vllm:16",
                                                    reason="graph_shape_misses", rows=[(11, 0, 0)])])
            self.assertEqual(image, target.read_bytes())
            family_cfg = replace(cfg, kernel_table_policy="family")
            with patch("astermind.engine.compute.kernelplan.prepare_scheduled_step",
                       side_effect=AssertionError("family verification rebuilt a plan")):
                report = verify(family_cfg, [0, 1], target, [[(256, 256, 0, 700)]],
                                first_step=30, layout="paged_varlen")
            self.assertEqual(report["hits"], 1)
            self.assertEqual(report["parameter_hits"], 1)
            self.assertEqual(report["family_hits"]["prefill_kv"], 1)
            self.assertEqual(image, target.read_bytes())
            from astermind.engine.compute.table_coverage import complete_graphs
            expanded = Path(temp) / "expanded.gz"
            inputs = [[(11, 0, 0)], [(128, 0, 0)]]
            with self.assertRaisesRegex(ValueError, "separate"):
                complete_graphs(family_cfg, [0, 1], target, target, inputs)
            completion = complete_graphs(family_cfg, [0, 1], target, expanded,
                                         inputs, layout="paged_varlen")
            self.assertEqual(completion["initial_misses"], 1)
            self.assertEqual(completion["programs_added"], 1)
            self.assertEqual(completion["hits"], 2)
            self.assertEqual(image, target.read_bytes())
            copy = Path(temp) / "copy.gz"
            with patch("astermind.engine.compute.table_coverage.create_collector",
                       side_effect=AssertionError("covered grid should need no new sampling")):
                again = complete_graphs(family_cfg, [0, 1], expanded, copy, inputs, layout="paged_varlen")
            self.assertEqual(again["programs_added"], 0)
            self.assertEqual(copy.read_bytes(), expanded.read_bytes())
            with self.assertRaisesRegex(ValueError, "no graph archive"):
                verify(cfg, [0, 1], original, grid, layout="paged_varlen")
            with self.assertRaisesRegex(ValueError, "placement"):
                verify(cfg, [0, 1], target, grid, layout="mla")
            with self.assertRaisesRegex(ValueError, "graph_grid"):
                verify(cfg, [0, 1], target, [])
            cfg = replace(cfg, kernel_table_file=str(target), kernelplan_templates=True,
                          graph_prompt_hints=(128, 600))
            owners = {("main", 0): "a", ("main", 1): "b"}
            ex = runtime(cfg, False)
            bank = TableGraphs(ex, owners, "paged_varlen")
            prebuild(cfg, ex, bank)
            self.assertTrue(bank.alternatives)
            self.assertEqual(bank.stats["graphs_restored"], bank.stats["graphs_prebuilt"])
            for i, rows in enumerate(grid):
                step = scheduled(50+i, [(q, k) for q, k, *_ in rows])
                requests, lengths = sample_requests(rows)
                step.schedule = replace(step.schedule, requests=requests, attention_kv_layout="paged_varlen")
                step.generated_tokens = {r.request_id: r.raw_model_output_tokens for r in requests}
                self.assertEqual(requests[0].raw_model_output_tokens, int(i not in (3, 4)))
                bound = bank.lookup(step, lengths)
                self.assertIsNotNone(bound, rows)
                plan = prepare_scheduled_step(ex, step, lengths)
                prices, remote, _ = predict_device_plan(plan, ex, owners)
                self.assertEqual(set(bound.calls), set(prices))
                for key, value in prices.items():
                    if key in remote:
                        self.assertEqual(bound.calls[key].transfer, value)
                    else:
                        self.assertEqual(bound.calls[key].duration, value.t_total_s)
            self.assertEqual(bank.stats["startup_graph_hits"], len(grid))
            self.assertFalse(bank.recent)
            for q, k in ((0, 4096), (111, 0), (0, 0)):
                step = scheduled(71, [(q, k or 1)])
                step.schedule = replace(step.schedule, attention_kv_layout="paged_varlen")
                self.assertIsNone(bank.lookup(step, (128,)))
            self.assertEqual(bank.stats["graph_fallbacks"], 3)
            for key in ("graph_shape_misses", "graph_bind_misses", "graph_ineligible"):
                self.assertEqual(bank.stats[key], 1)

    def test_indexed_dependencies_preserve_tie_order(self):
        graph = IndexedDAG.compile([("z",), ("a",), ("join",)],
                                   [(1, (), 0, 1), (0, (), 1, 1), (2, (0, 1), 2, 1)])
        keys = (("step:z", -1), ("step:a", -1), ("step:join", -1))
        self.assertEqual(graph.roots, (1, 0))
        self.assertEqual(graph.successors, ((2,), (2,), ()))
        self.assertEqual(list(IndexedSchedule(graph, keys))[2][1], [keys[1], keys[0]])

    def test_parallel_transfers_never_use_chain(self):
        graph = LiveGraph(((0, -1, True), (1, -1, True)), ((), ()), (0, 0), (0, 1))
        with patch("astermind.engine.compute.fast_mode.cell_isl.compile_ticks") as native:
            self.assertIsNone(OrderedServices.compile_tape(graph))
            native.assert_not_called()

    def test_only_crossing_transfer_uses_live_allocator(self):
        clock = LocalQueue()
        at = Time.from_ticks
        graph = LiveGraph(((1, -1, True), (0, -1, False), (2, -1, True), (3, -1, True)),
                          ((1,), (2,), (3,), ()), (0, 1, 1, 1), (0,))
        schedule = TableSchedule(graph, (3, None, None, None), {1: "a", 2: "b", 3: "c"}, None)
        ops = {k: CommunicationOperator("send_recv", None, ("s", "t"), n, "payload")
               for n, k in enumerate("abc", 1)}
        samples = {transfer_fields(op): SimpleNamespace(elapsed=4) for op in ops.values()}
        private = SimpleNamespace(until=at(10), end=at(50), operators=0, samples=samples,
                                  _measure_fields=lambda fields: True,
                                  runtime=SimpleNamespace(tasks={}, active={}, flows={},
                                                          isl=SimpleNamespace(usage={})))
        live, results = [], []

        def submit(state, op, done, identity):
            live.append((clock.now_s.ticks, op.bytes))
            clock.schedule(at(14), 1, "wire", lambda: done(None))

        runner = SimpleNamespace(loop=clock, comm=SimpleNamespace(private=private),
                                 cell_id="one", _operator=lambda c, *_: c, _submit_batch_task=submit)
        schedule._chain(runner, "step", "main", None, ops, {"alive": True},
                        lambda: results.append(clock.now_s.ticks))
        clock.run_before(at(10), lambda: False)
        self.assertEqual(live, [(7, 2)])
        self.assertFalse(results)
        private.until = at(50)
        samples[transfer_fields(ops["c"])].elapsed = 9
        clock.run_before(None, lambda: False)
        self.assertEqual(results, [23])
        self.assertEqual(private.operators, 2)
