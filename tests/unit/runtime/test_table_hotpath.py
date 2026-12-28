"""Equivalence checks for the private Fast table executor."""
import random
from types import SimpleNamespace as NS
from collections import Counter
from unittest import TestCase

from astermind.common.bootstrap import activate

activate()
from astermind.engine.clock import ticks, Time
from astermind.engine.compute.table_retire import run_ready
from astermind.engine.compute.fast_mode.native import uniform_active, uniform_counts
from astermind.engine.compute.table_paths import compute_columns, paths, PathProgram
from astermind.engine.compute.kernel_table import _Surface
from astermind.engine.compute.table_decode import PageWindow, DecodeRows
from src.serving.kv_cache.kv_cache_events import KVCacheAction


def surface():
    return _Surface([(1, k, [s, 0, "compute", [], []], 1, s, s) for k, s in
                     [(3, 0.0000212345678901), (37, 0.000047), (73, 0.000038),
                      (84, 0.000007), (229, 0.002313)]])


class IndexedEventTest(TestCase):
    def _run(self, compact):
        from astermind.engine.timeline import GlobalTimeline, TimelineEvent
        from astermind.engine.events import _EventEngine
        from astermind.engine.record_store import ClockRecords
        host = _EventEngine(NS(time_horizon_s=None), NS(time={"end_s": None}, network=None))
        host.use_integer_keys()
        loop = GlobalTimeline(host=host)
        self.assertIsNone(loop.kernel_queue())
        host.log, loop.events = ClockRecords(chunk_size=2), ClockRecords(chunk_size=2)
        enqueue = loop.kernel_queue()
        self.assertIsNotNone(enqueue)
        observations = []

        def submit(tick, start, key):
            if compact:
                enqueue(tick, start, visit, key)
            else:
                loop.schedule(Time.from_ticks(tick), 3 if start else 1,
                              "kernel:start" if start else "kernel:complete", lambda: visit(key))

        def visit(key):
            event = loop.current_event
            self.assertIsInstance(event, TimelineEvent)
            self.assertIs(loop.current_event, event)
            observations.append((key, event, loop._pending, host.sequence))
            if key == "start1":
                submit(host.now.ticks, False, "end1")
            if key == "start2":
                submit(host.now.ticks + 2, False, "end2")

        tick = 2**66 + 3
        submit(tick, True, "start1")
        loop.schedule(Time.from_ticks(tick), 3, "peer", lambda: visit("peer"), owner_id="a")
        submit(tick, True, "start2")
        submit(tick, False, "prior")
        host.run()
        self.assertEqual(loop._pending, 0)
        self.assertIsNone(loop.current_event)
        with self.assertRaises(ValueError):
            submit(tick-1, True, "late")
        self.assertEqual([v[0] for v in observations], ["prior", "start1", "end1", "peer", "start2", "end2"])
        return observations, list(host.log), list(loop.events)

    def test_full_public_clock_and_fifo_match_including_simultaneous_callbacks(self):
        self.assertEqual(self._run(False), self._run(True))


class PageIdentityTest(TestCase):
    def test_only_immutable_identifiers_are_interned(self):
        from astermind.engine.compute.inline_cells import InlineRuntime
        first = [NS(block_id=i, ref_cnt=0) for i in range(600)]
        second = [NS(block_id=i, ref_cnt=1) for i in range(650)]
        second[456].block_id = 2701
        runtime = InlineRuntime(share_page_numbers=True)
        self.addCleanup(runtime.close)
        runtime._share_page_numbers(first)
        runtime._share_page_numbers(second)
        self.assertIs(first[509].block_id, second[509].block_id)
        self.assertEqual(second[456].block_id, 2701)
        self.assertEqual(len(runtime.page_numbers), 650)
        self.assertIsNot(first[509], second[509])
        self.assertEqual(first[509].ref_cnt, 0)
        self.assertEqual(second[509].ref_cnt, 1)


class RoutingGridTest(TestCase):
    def test_offline_support_never_changes_existing_interpolation(self):
        from astermind.engine.compute.kernel_table import OfflineKernelTable, SCHEMA
        def anchor(x, y, t):
            return [x, y, [t, 0, "compute", [], []], 1, t, t]
        key = (("FUSED_MOE",), (), ("active", "local_rows"))
        grid = [[key, [anchor(8, 8, 1.), anchor(8, 24, 3.)]]]
        support = [[key, [anchor(8, 8, 10.), anchor(8, 32, 40.)]]]
        doc = dict(schema=SCHEMA, curves=grid, deployment={}, routing_support=support)
        c = OfflineKernelTable(doc, {}, Counter()).curves[key]
        self.assertEqual(c.lookup(8, 8, total_only=True), (1., "point"))
        self.assertEqual(c.lookup(8, 16, total_only=True), (2., "linear"))
        self.assertEqual(c.lookup(8, 28, total_only=True), (35., "support_linear"))
        self.assertEqual(c.lookup(8, 32)[0].t_total_s, 40.)
        self.assertEqual(c.lookup(8, 33), (None, "miss"))
        self.assertEqual(c.lookup(7, 24), (None, "miss"))
        for extra in (support*2, [[(("OTHER",), (), ("active", "local_rows")), grid[0][1]]]):
            with self.assertRaises(ValueError):
                OfflineKernelTable(dict(doc, routing_support=extra), {}, Counter())

    def test_histories_cannot_interpolate_across_selector_changes(self):
        from astermind.engine.compute.table_coverage import missing_history
        def graph(low, high):
            curve = _Surface([(1, k, [1., 0, "compute", [], []], 1, 1., 1.)
                              for k in (low, high)])
            return NS(variable=((0, curve, 1, 0, ("history", 0), 1),))
        left, right = graph(2, 6), graph(9, 14)
        graphs = NS(unit_candidates=lambda h: [left] if h < 8 else [right])
        self.assertEqual(missing_history(graphs, 17), [(1, 1), (7, 8), (15, 16)])
        graphs.unit_candidates = lambda h: [left, right] if h < 9 else []
        with self.assertRaisesRegex(ValueError, "history 9"):
            missing_history(graphs, 17)

    def test_calibration_respects_expert_ownership_and_topk(self):
        from astermind.engine.compute.table_coverage import histograms
        for experts, topk, local in ((64, 6, 64), (64, 8, 16), (8, 7, 4), (32, 8, 1)):
            owned = tuple(range(experts-local, experts))
            for q in (1, 3, 15, 300):
                vectors = list(histograms(q, topk, experts, owned))
                self.assertTrue(vectors)
                for counts, projected in vectors:
                    self.assertEqual(sum(counts), q * topk)
                    self.assertLessEqual(max(counts), q)
                    self.assertEqual(projected, tuple(n if i in owned else 0
                                                     for i, n in enumerate(counts)))
                loads = [sum(local_counts) for _, local_counts in vectors]
                self.assertEqual(min(loads), max(0, topk+local-experts)*q)
                self.assertEqual(max(loads), min(local, topk)*q)


class PathTest(TestCase):
    def test_integer_clock_looks_up_original_interpolation(self):
        c = surface()
        first, prices = c.clock_column(1)
        self.assertEqual(first, 3)
        self.assertTrue(prices.readonly)
        for j, price in enumerate(prices, first):
            self.assertEqual(price, ticks(c.lookup(1, j, total_only=True)[0]))
        self.assertIsNone(c.clock_column(17))

    def test_current_expert_count_and_link_price_can_change_the_critical_branch(self):
        from astermind.engine.compute.table_paths import routed_duration
        from astermind.engine.compute.table_graph import TableGraph
        graph = NS(nodes=((0, -1, False), (1, -1, False), (2, -1, True)),
                   successors=((2,), (2,), ()))
        terms = paths(graph, (None, None, None))
        self.assertEqual(routed_duration(terms, [6, 3], {2: 5}), 11)
        self.assertEqual(routed_duration(terms, [3, 11], {2: 5}), 16)
        self.assertEqual(routed_duration(terms, [3, 11], {2: 1}), 12)
        self.assertIsNone(routed_duration(terms, [None, 11], {2: 1}))
        frame = NS(runtime=NS(tasks={}, active={}, flows={}, isl=NS(usage={})),
                   ordered_table=lambda *_: NS(count=1, remote={2: 5}),
                   _finish=lambda dt, n: dt if dt < 16 else None)
        test = NS(private_dag=None, routed_paths=terms, ordered_recipe=lambda f: f.ordered_table(None, 2))
        quote = TableGraph._routed_duration
        self.assertEqual(quote(test, frame, [6, 3]), (11, 1))
        self.assertIsNone(quote(test, frame, [3, 11]))
        frame.runtime.active[0] = "traffic"
        self.assertIsNone(quote(test, frame, [6, 3]))

    def test_large_join_rebinds_rank_prices_on_ordered_tape(self):
        from astermind.engine.compute.fast_mode.cell_isl import OrderedServices
        from astermind.engine.compute.table_graph import TableGraph
        calls = []
        def solve(prices):
            calls.append(tuple(prices))
            return max(prices[0], prices[1]) + prices[2]
        recipe = OrderedServices()
        recipe.remote = {2: 11}
        recipe.count = 1
        recipe.compiled = NS(solve=solve)
        dag = NS(tape=object(), transfers=("link",))
        graph = NS(routed_paths=None, private_dag=dag, path_program=None, input_limits=None,
                   ordered_recipe=lambda f: f.service)
        frame = NS(runtime=NS(tasks={}, active={}, flows={}, isl=NS(usage={})),
                   service=recipe, _finish=lambda duration, n: duration if duration < 40 else None)
        price = TableGraph._routed_duration
        self.assertEqual(price(graph, frame, [23, 4], 2), (34, 1))
        self.assertEqual(price(graph, frame, [3, 19], 2), (30, 1))
        self.assertIsNone(price(graph, frame, [29, 3], 2))
        self.assertEqual(calls, [(23, 4, 11), (3, 19, 11), (29, 3, 11)])
        frame.runtime.flows[0] = "live"
        self.assertIsNone(price(graph, frame, [7, 18], 2))
        frame.runtime.flows.clear()
        dag.tape = None
        self.assertIsNone(price(graph, frame, [7, 18], 2))
        self.assertEqual(len(calls), 3)

    def test_branch_switch_frame_and_bounds(self):
        # Two branches meet at an ISL. Their criticality changes with KV.
        graph = NS(nodes=((0, -1, False), (1, -1, False), (2, -1, True)),
                   successors=((2,), (2,), ()))
        c, fixed = surface(), ticks(0.000033)
        dag = NS(graph=graph, tape=True, transfers=("wire",))
        p = PathProgram.compile(dag, (fixed, None), ((1, c, 1, 2, ("history", 0), 8),))
        for d in (10**9, 10**16, 2**65):
            recipe = NS(remote={2: d})
            for k in range(1, 228):
                value, mode = c.lookup(1, k+2, total_only=True)
                self.assertEqual(p.evaluate(recipe, k),
                                 (max(fixed, ticks(value))+d, 8 if mode=="point" else 0,
                                  8 if mode=="linear" else 0))
            self.assertIsNone(p.evaluate(recipe, 0))
            self.assertIsNone(p.evaluate(recipe, 228))
        dag.tape = None
        self.assertIsNone(PathProgram.compile(dag, (fixed, None), ((1, c, 1, 2, ("history", 0), 8),)))

    def test_rank_sizes_bind_costs_before_history_and_frame(self):
        curve = surface()
        # Two branches share one local history but can switch the longest path.
        paths = ((10, ((0, 1), (2, 3), (3, 1))), (20, ((1, 1), (2, 2), (4, 2))))
        variables = ((0, curve, 1, 1, (0, ()), 3), (1, curve, 1, 1, (1, ()), 5),
                     (2, curve, 1, 2, ("history", 0), 2))
        for a, b in ((3, 84), (229, 111), (23, 73)):
            program, counts = PathProgram.with_routes(paths, 3, variables, ((1, a), (1, b)))
            self.assertEqual(sum(counts.values()), 8)
            for remote in ({3: 1, 4: 9}, {3: 0, 4: 2**63}, {3: 10**17, 4: 3}):
                recipe = NS(remote=remote)
                for n in (1, 26, 71, 189):
                    h, x, y = (ticks(curve.lookup(1, v, total_only=True)[0]) for v in (n+2, a, b))
                    self.assertEqual(program.evaluate(recipe, n)[0],
                        max(10 + x + 3*h + remote[3], 20 + y + 2*h + 2*remote[4]))
                self.assertIsNone(program.evaluate(recipe, 999))
        self.assertIsNone(PathProgram.with_routes(paths, 3, variables, ((1, 3), (1, 234))))
        for axis in ((0, (1,)), ("history", 1)):
            excluded = ((0, curve, 1, 1, axis, 1),) + variables[1:]
            self.assertIsNone(PathProgram.with_routes(paths, 3, excluded, ((1, 3), (1, 84))))

    def test_separated_communication_keeps_exact_join_and_reprices(self):
        curve = surface()
        start, column = curve.clock_column(1)
        operands = ((column, -start, curve.grid[1], 0, 5),)
        program = PathProgram(((12, ((0, 2), (1, 3))), (120, ((0, 1), (1, 3)))),
                              operands, 1, (0,))
        g = NS(path_program=program)
        values = compute_columns(lambda n: g if n != 29 else None, 300)
        self.assertEqual(len(values), 300)
        for j, row in enumerate(values):
            if j < 3 or j > 229 or j == 29:
                self.assertIsNone(row)
                continue
            _, graph, wire, base, points, linear = row
            self.assertIs(graph, g)
            for latency in (1, 77, 10**17):
                recipe = NS(remote={1:latency})
                self.assertEqual(program.evaluate(recipe, j),
                                 (base + sum(recipe.remote[i]*k for i,k in wire), points, linear))
        fork = PathProgram(((0, ((0, 1),)), (1, ((1, 1),))), operands, 1, (0,))
        self.assertIsNone(fork.split())
        self.assertFalse(compute_columns(lambda n: NS(path_program=fork), 94))

    def test_random_dags_against_integer_schedule(self):
        gen = random.Random(903)
        for _ in range(120):
            n = gen.randrange(2, 45)
            nodes = [(gen.randrange(6), -1, False) for i in range(n)]
            successors = [tuple(j for j in range(i+1, n) if gen.random() < .2) for i in range(n)]
            init = [None, 0, None, 73, 2**30, None]
            forms = paths(NS(nodes=nodes, successors=successors), init)
            if forms is None:
                continue  # bounded expansion falls back to the general DAG
            for _ in range(8):
                values = [gen.randrange(2**34) if v is None else v for v in init]
                ready = [0]*n
                for i, (slot, _, _) in enumerate(nodes):
                    ready[i] += values[slot]
                    for j in successors[i]:
                        ready[j] = max(ready[j], ready[i])
                self.assertEqual(max(ready), max(c + sum(values[k]*m for k,m in terms)
                                                  for c, terms in forms))

    def test_unbounded_symbolic_expansion_declined(self):
        self.assertIsNone(paths(NS(nodes=(), successors=()), (None,)*49))
        self.assertIsNone(paths(NS(nodes=((0,0,False),), successors=((0,),)), (None,)))


class ArchiveTest(TestCase):
    def test_dictionary_roundtrip_includes_exact_indices_and_typed_fields(self):
        import gzip, json
        from astermind.engine.compute.table_archive import load_document
        from astermind.engine.compute.table_layouts import pack_layouts, expand_layouts
        base = dict(calls=[["a", 0], ["b", 1]], edges=[[0, [], 0, 1], [1, [0], 1, 1]],
                    specs=["compute", 1024], operands=[1])
        programs = [base, dict(base, specs=["compute", 2048], operands=[2]),
                    dict(base, calls=[["a", 1], ["b", 0]]),
                    dict(base, edges=[[0, [], 0, 1], [1, [], 1, 1]]),
                    dict(base, calls=[["a", False], ["b", 1]])]
        doc = dict(graph_archive=dict(programs=programs), curves=[[1.0]])
        packed = pack_layouts(doc)
        self.assertEqual(len(packed["graph_archive"]["layouts"]), 4)
        self.assertEqual(expand_layouts(packed), doc)
        load = lambda data: load_document(gzip.compress(json.dumps(data).encode()))
        result = load(packed)
        self.assertEqual(result, load(doc))
        first, second = result["graph_archive"]["programs"][:2]
        self.assertIs(first["calls"], second["calls"])
        self.assertIs(first["edges"], second["edges"])
        self.assertNotEqual(first["specs"], second["specs"])
        row = packed["graph_archive"]["programs"][0]
        for bad in (False, -1, 4, None, "0", 0.0):
            row["layout_id"] = bad
            with self.assertRaisesRegex(ValueError, "layout reference"):
                load(packed)
        row.update(layout_id=0, edges=base["edges"])
        with self.assertRaisesRegex(ValueError, "layout reference"):
            load(packed)

    def test_shared_layout_still_checks_spec_range_and_changed_dependencies(self):
        from astermind.engine.compute.table_archive import _validated_layout
        cache = {}
        doc = dict(calls=(("a", 0), ("b", 1)), edges=((0, (), 0, 1), (1, (0,), 1, 1)))
        _validated_layout(doc, 2, cache)
        _validated_layout(doc, 2, cache)
        self.assertEqual(len(cache["layouts"]), 1)
        with self.assertRaisesRegex(ValueError, "kernel reference"):
            _validated_layout(doc, 1, cache)
        with self.assertRaisesRegex(ValueError, "graph dependency"):
            _validated_layout(dict(doc, edges=((0, (1,), 0, 1), (1, (), 1, 1))), 2, cache)

    def test_reuse_code_without_aliasing_wire_size_or_live_routes(self):
        import gzip, json
        from astermind.engine.compute.table_archive import load_document
        from astermind.engine.compute.table_schedule import PrivateDAG
        doc = dict(calls=[["a", 0], ["b", 1]], edges=[[0, [], 0, 1], [1, [0], 1, 1]],
                   operands=[], specs=[])
        other = dict(doc, calls=[["a", False], ["b", 1]])
        payload = gzip.compress(json.dumps([doc, doc, other]).encode())
        x,y,z = load_document(payload)
        self.assertIs(x["edges"], y["edges"])
        self.assertIs(x["calls"], y["calls"])
        self.assertIsNot(x["calls"], z["calls"])
        structures = {}
        make = lambda size: PrivateDAG.compile((("a", 0), ("b", size, None)), x["edges"], 1,
                                               structures=structures)
        first, second = make(128), make(8192)
        self.assertIs(first.tape, second.tape)
        self.assertIsNot(first.graph, second.graph)
        self.assertIs(first.graph.nodes, second.graph.nodes)
        self.assertEqual((first.transfers[0][1], second.transfers[0][1]), (128, 8192))
        changed = PrivateDAG.compile((("a", 1), ("b", 1, None)), x["edges"], 2,
                                     structures=structures)
        self.assertNotEqual(first.graph.nodes, changed.graph.nodes)


class OrderedTransferTest(TestCase):
    def test_new_graph_may_rebind_only_identical_transfers_on_the_same_frame(self):
        from astermind.engine.compute.fast_mode.cell_isl import CellISL, OrderedServices

        def graph(nlocal, size):
            g = NS(nodes=object(), successors=object())
            tape = NS(nodes=g.nodes, successors=g.successors, slots={nlocal, nlocal+1},
                      count=2, compiled=object())
            return NS(graph=g, tape=tape, transfers=(("lane-0", size), ("lane-1", 16)))
        frame = object.__new__(CellISL)
        first, second, other = graph(2, 128), graph(4, 128), graph(4, 129)
        recipe = OrderedServices()
        recipe.graph, recipe.remote = first.graph, {2: 17, 3: 80}
        frame.ordered = {id(first.graph): recipe}
        frame.transfer_prices = {}
        self.assertIs(frame.ordered_table(first, 2), recipe)
        self.assertIsNone(frame.ordered_table(other, 4))
        self.assertIsNone(frame.ordered_table(second, 2))
        new = frame.ordered_table(second, 4)
        self.assertIs(new.graph, second.graph)
        self.assertIs(new.compiled, second.tape.compiled)
        self.assertEqual(new.remote, {4: 17, 5: 80})
        self.assertEqual(recipe.remote, {2: 17, 3: 80})
        frame.ordered.clear()
        second.tape = None
        self.assertIsNone(frame.ordered_table(second, 4))
        frame.transfer_prices.clear()
        self.assertIsNone(frame.ordered_table(first, 2))


class PrivateGroupTest(TestCase):
    def test_merged_group_keeps_route_steps_and_one_pending_boundary(self):
        from astermind.engine.compute.table_retire import run_group
        # The first step obtains reservations, then two private steps fit.
        # The fourth ends at the arrival and must be issued exactly once.
        w, rows, h, issued, prices, feedback = self.fixture(limit=852)
        c = rows.control
        c._requests["b"].output_tokens = 7
        issue = rows.issue
        def reserve(computed, pages, deadlines):
            deadlines.update(dict.fromkeys(rows.seed, (220, 0, 0)))
            return issue(computed, pages)
        rows.issue = reserve
        def commit(rows, count):
            feedback.append(("combined", count))
            c._step_index += count
            for r in c.scheduler.running:
                r.num_tokens += count
                r.num_computed_tokens += count
                r.output_token_ids.extend([1] * count)
                c._computed_high_watermark[r.request_id] += count
        def project(ids):
            issued.append(tuple(r.num_computed_tokens for r in c.scheduler.running))
            for req in c.scheduler.running:
                req.num_computed_tokens += 1
            return NS(num_scheduled_tokens=dict.fromkeys(ids, 1))
        rows.stable = NS(prepare=lambda ids:ids, can_burst=lambda rows:True,
                         issue=project, commit=commit)
        self.assertEqual(run_group(w, rows, h), "retained")
        self.assertEqual(feedback, ["raw", ("combined", 2)])
        self.assertEqual(issued, [{"a":17, "b":193}, (20,196)])
        self.assertEqual(prices, [(f"main:vllm:{34+i}",(17+i,193+i)) for i in range(4)])
        self.assertEqual((w.loop.now_s.ticks, w.steps.count, w.tokens["decode"]), (636,3,6))
        self.assertEqual(rows.boundary_plan.native["duration"].ticks, 216)
        self.assertEqual(w.backend.compute.table_graphs.stats["merged_decode_steps"], 2)

    @staticmethod
    def fixture(limit=None, change=None):
        requests = {rid: NS(request_id=rid, num_computed_tokens=h, output_token_ids=[1],
                       num_tokens=h+1, num_output_placeholders=0, spec_token_ids=[], status=NS(name="RUNNING"))
                    for rid, h in [("a", 17), ("b", 193)]}
        computed = {rid:r.num_computed_tokens for rid,r in requests.items()}
        ids = tuple(requests)
        scheduler = NS(requests=requests, running=list(requests.values()), waiting=[])
        c = NS(scheduler=scheduler, _step_index=34, _computed_high_watermark=computed.copy(),
               _pending=[], _deferred_requests=[], _prefix_replay_active=dict.fromkeys(ids,False),
               _requests={"a": NS(output_tokens=6), "b": NS(output_tokens=4)},
               scheduler_config=NS(max_model_len=250))
        # Two unobservable steps, then a terminal decision for b.
        issued, prices, feedback = [], [], []
        def issue(hist, pages, deadlines=None):
            issued.append(hist.copy())
            if len(issued)==change:
                return "changed", None, None
            for r in requests.values():
                r.num_computed_tokens += 1
            return "raw", ids, {}
        def update(native):
            feedback.append(native)
            for r in requests.values():
                r.num_tokens += 1
                r.output_token_ids.append(1)
        def quote(hist, identifier):
            prices.append((identifier, tuple(hist.values())))
            return NS(kernels=(1,2,3)), NS(count=1), sum(hist.values()), 0, 1, {}
        frame = NS(runtime=NS(active={}, tasks={}, flows={}, isl=NS(usage={})), clear_finished=lambda:None,
                   _finish=lambda duration,count:duration)
        graphs = NS(layout="h", local_frame=frame, multi_decode=True, stats=Counter(),
                    execution=NS(_phase_wall_time_s=Counter()), group_quote=quote,
                    record_path=lambda *a,**kw:None)
        rows = NS(layout="h", seed=ids, control=c, prefix="main:vllm:", pages={}, pool="main",
                  issue=issue, feedback=update, materialize=lambda *a:"retained",
                  _fallback=lambda native,*a:native, boundary_plan=None)
        worker = NS(backend=NS(compute=NS(table_graphs=graphs)), _pause=lambda:False,
            loop=NS(now_s=Time(),next_at=None), _progress={k:dict(generated_tokens=1,decode_active_s=Time())
              for k in ids}, _kv_bytes=8,_kv_capacity=16,peak=8,active_ticks=0,steps=NS(count=0),
            counts=Counter(),tokens=Counter(),_grant_limit=Time.from_ticks(limit) if limit else None,
            on_native_step=None,audit_device=lambda:None)
        return worker,rows,computed,issued,prices,feedback

    def test_every_decision_uses_its_own_step_and_exact_history(self):
        from astermind.engine.compute.table_retire import run_group
        w,r,h,issued,prices,feedback=self.fixture()
        self.assertIs(run_group(w,r,h), NotImplemented)
        self.assertEqual(prices, [("main:vllm:34",(17,193)), ("main:vllm:35",(18,194))])
        self.assertEqual([len(issued),len(feedback),w.steps.count,w.tokens["decode"]],[2,2,2,4])
        self.assertEqual(w.loop.now_s.ticks,422)
        self.assertEqual(w.active_ticks,422)
        self.assertEqual(w._progress["b"]["generated_tokens"],3)
        self.assertEqual(r.control._computed_high_watermark,{"a":19,"b":195})

    def test_group_accounting_separates_priced_and_completed_boundaries(self):
        from astermind.engine.compute.table_retire import run_group
        for barrier in (None, 422):
            w, r, h, issued, prices, feedback = self.fixture(limit=barrier)
            shared = NS(kernels=(1, 2)), NS(count=1), {"offline_point": 12}
            g = w.backend.compute.table_graphs
            g.group_quote = lambda p, _: (*shared[:2], sum(p.values()), 3, 5, shared[2])
            recorded = []
            g.record_path = lambda *a, **kw: recorded.append((a[2:5], kw.get("routed")))
            run_group(w, r, h)
            self.assertEqual(recorded, [((2, 6, 10), shared[2])])
            self.assertEqual(g.stats["routed_column_steps"], 2)
            n = 2 if barrier is None else 1
            self.assertEqual(g.stats["direct_table_steps"], n)
            self.assertEqual(w.steps.count, n)
            self.assertEqual(w.tokens["decode"], 2*n)
            self.assertEqual(w._progress["a"]["decode_active_s"], w.loop.now_s)

    def test_group_stops_before_tie_or_yields_preemption_without_rescheduling(self):
        from astermind.engine.compute.table_retire import run_group
        for change in (None,2):
            w,r,h,issued,prices,feedback=self.fixture(limit=422,change=change)
            self.assertEqual(run_group(w,r,h), "changed" if change else "retained")
            self.assertEqual((len(issued),len(feedback),len(prices)),(2,1,1 if change else 2))
            self.assertEqual(w.loop.now_s.ticks,210)
            self.assertEqual(w._progress["a"]["generated_tokens"],2)
            if change:
                self.assertIsNone(r.boundary_plan)
            else:
                self.assertEqual(r.boundary_plan.native["duration"].ticks,212)


class OrderedInputTest(TestCase):
    def test_repeated_wire_keeps_all_calls_and_validates_each_frame(self):
        from astermind.engine.compute.table_paths import transfer_aliases, matches_transfers, routed_duration
        calls = tuple((str(i), "pool", "rank", "kind", "hardware", (8 if i % 3 else 16,), None)
                      for i in range(60))
        dag = NS(tape=object(), transfers=calls)
        graph = NS(nodes=tuple((i + 1, None, True) for i in range(60)) + ((0, None, False),),
                   successors=tuple((i + 1,) for i in range(60)) + ((),))
        fixed = (23,) + (None,) * 60
        self.assertIsNone(paths(graph, fixed))
        aliases = transfer_aliases(dag, 1)
        self.assertEqual(len(aliases), 58)
        terms = paths(graph, fixed, aliases)
        self.assertEqual(terms, ((23, ((1, 20), (2, 40))),))
        recipe = NS(remote={i+1: 11 if i % 3 else 17 for i in range(60)})
        self.assertTrue(matches_transfers(recipe, aliases))
        self.assertEqual(routed_duration(terms, (23,), recipe.remote), 23 + 17*20 + 11*40)
        self.assertFalse(matches_transfers(NS(remote={**recipe.remote, 58: 6}), aliases))
        self.assertFalse(matches_transfers(NS(remote={1: 17}), aliases))
        self.assertFalse(transfer_aliases(NS(tape=None, transfers=calls), 1))

    def test_input_is_exclusive_to_one_frame_one_payload_and_empty_queue(self):
        from astermind.engine.compute.fast_mode.cell_isl import CellISL, finish_ordered
        from astermind.engine.comm.operator import CommunicationOperator
        from astermind.engine.comm.flow_allocator import FlowAllocator
        f = object.__new__(CellISL)
        f.input_prices, f.input_devices, f.input_cell = {}, ("g1", "g2"), "c"
        f.operators = f.reuses = 0
        f.until, f.end = Time.from_ticks(100), None
        f.loop = NS(now_s=Time.from_ticks(30), next_at=None)
        f.runtime = c = NS(tasks={}, active={}, flows={}, isl=NS(usage={}), closed=False,
                           allocator=object.__new__(FlowAllocator), serial=3, generation=6,
                           stats={"rate_allocations": 2})
        op = CommunicationOperator("broadcast", None, f.input_devices, 16, "payload", cell_id="c")
        self.assertIsNone(f.capture_input(1, op))
        learn = f.capture_input(2, op)
        c.serial += 4
        c.generation += 5
        c.stats["rate_allocations"] += 6
        f.loop.now_s = Time.from_ticks(40)
        learn()
        self.assertIsNone(f.capture_input(2, op))
        self.assertIsNone(finish_ordered(f, 5, 3, 1))
        self.assertIsNone(finish_ordered(f, 50, 3, 2))
        c.active[0] = True
        self.assertIsNone(finish_ordered(f, 5, 3, 2))
        c.active.clear()
        f.loop.next_at = Time.from_ticks(41)
        self.assertIsNone(finish_ordered(f, 5, 3, 2))
        self.assertEqual((f.operators, f.reuses, f.input_hits), (0, 0, 0))
        f.loop.next_at = None
        self.assertEqual(finish_ordered(f, 5, 3, 2), 15)
        self.assertEqual((f.operators, f.reuses, f.input_hits), (4, 1, 1))
        self.assertEqual((c.serial, c.generation, c.stats["rate_allocations"]), (11, 16, 14))
        f.input_prices = {}
        stale = f.capture_input(2, op)
        f.input_prices = {}
        f.loop.now_s = Time.from_ticks(51)
        stale()
        self.assertFalse(f.input_prices)
        self.assertIsNone(finish_ordered(f, 1, 1, 2))


class OrderedBoundaryTest(TestCase):
    def example(self, n):
        from collections import deque
        from astermind.engine.compute.request_worker import LocalQueue, RequestWorker
        from astermind.engine.compute.cell_compute import TimedPlan
        w = object.__new__(RequestWorker)
        w.cell_id = "cell"
        w.loop = LocalQueue()
        w.loop.now_s = Time.from_ticks(19)
        w._progress = {i: dict(generated_tokens=1, decode_active_s=Time()) for i in range(n)}
        step = NS(schedule=NS(pool_name="main", requests=tuple(
            NS(request_id=i, phase="decode", input_tokens=0, output_tokens=1,
               scheduler_prefix_hit_tokens=0, content_prefix_hit_tokens=0) for i in range(n)),
            preempted_request_ids=()), finished_request_ids=(),
            kv_cache_events=(NS(action=KVCacheAction.ALLOCATE, bytes=13, request_id=0),))
        order = []
        rows = NS(pool="main", current=step, stats=Counter(),
                  complete=lambda s: order.append(("update", s, w.loop.now_s.ticks)))
        w.backend = NS(decode_rows=rows, batch_reuse=None, commit_private=w._commit_private)
        w.batch_executor = NS(_on_batch_complete=w._batch, _on_batch_boundary=None,
                              table_summary=True, _active=set(), records=deque(maxlen=0))
        w._waiting = set()
        w._pool_failure = w._migration_pause = w._on_output = w.on_native_step = None
        w._dispatch_pending = w._closed = w.storage_enabled = False
        w._kv_bytes = w.peak = w.active_ticks = 0
        w._kv_capacity = 20
        w.starts, w.failures, w.completed = [], [], []
        w.steps = NS(native_step=w._step, count=0)
        w.audit_device = lambda: None
        w.counts, w.tokens, w.hits, w.content = (Counter() for _ in range(4))
        w.transport = NS(releases=[], relay=None)
        w._continue_batch = lambda: order.append(("continue", w.loop.now_s.ticks))
        plan = TimedPlan({}, (), None, dict(ordered_path=True, duration=Time.from_ticks(7)))
        return w, step, plan, order

    def test_publish_kv_at_dispatch_and_output_only_on_exact_completion(self):
        for n in (1, 3):
            w, step, plan, order = self.example(n)
            w._start_planned_step(step, plan)
            self.assertEqual((w._kv_bytes, w.peak), (13, 13))
            w.loop.run_before(Time.from_ticks(26), w._pause)
            self.assertFalse(order)
            self.assertIs(w._inflight[0], step)
            self.assertEqual(w.batch_executor._active, {"main"})
            w.loop.schedule(Time.from_ticks(26), 1, "same", lambda: order.append("same"))
            w.loop.run_before(Time.from_ticks(27), w._pause)
            self.assertEqual(order, [("update", step, 26), ("continue", 26), "same"])
            self.assertFalse(w.batch_executor._active)
            self.assertIsNone(w._inflight)
            self.assertEqual(w.active_ticks, 7)
            self.assertEqual(w.tokens["decode"], n)
            self.assertEqual((w.counts["batches"], w.counts["load_samples"]), (1, 2))
            for r in w._progress.values():
                self.assertEqual((r["last_token_s"].ticks, r["decode_active_s"].ticks,
                                  r["generated_tokens"]), (26, 7, 2))

    def test_arrival_during_inflight_resumes_ordinary_completion_once(self):
        w, step, plan, order = self.example(1)
        w._start_planned_step(step, plan)
        w._waiting.add("incoming")
        w._complete_step = lambda end: order.append(("normal", end.ticks))
        w.loop.run_before(None, w._pause)
        self.assertEqual(order, [("normal", 26), ("continue", 26)])
        self.assertFalse(w.batch_executor._active)
        self.assertEqual(w.counts["batches"], 1)

    def test_listener_uses_ordinary_executor(self):
        from unittest.mock import patch
        from astermind.engine.compute.serving import ServingScheduler
        w, step, plan, order = self.example(1)
        w.on_native_step = order.append
        with patch.object(ServingScheduler, "_start_planned_step") as call:
            w._start_planned_step(step, plan)
            call.assert_called_once_with(step, plan)
        self.assertIsNone(w.loop.next_at)
        self.assertEqual(w._kv_bytes, 0)


class PrivateGrantTest(TestCase):
    def test_stable_span_keeps_individual_prices_and_stops_before_ties(self):
        # Each token costs the current KV length (5, 6, 7, 8). Ending
        # exactly at the grant or frame deadline belongs to the public path.
        for boundary, steps, ticks in (("arrival", 2, 11), ("frame", 2, 11),
                                       ("pages", 2, 11), ("terminal", 4, 26)):
            with self.subTest(boundary=boundary):
                w, rows, req, frame = self.example()
                if boundary == "arrival":
                    w._grant_limit = Time.from_ticks(18)
                if boundary == "frame":
                    frame.until = Time.from_ticks(18)
                if boundary == "pages":
                    # At 7 the scheduler gets control and reports a preemption.
                    rows.control.scheduler.preempt = 7
                rows.reserved = NS(subsets=0, due=0,
                    end=lambda rid, windows, stop: 7 if boundary == "pages" else stop)
                spans = []
                def commit(rows, count):
                    spans.append(count)
                    rows.control._step_index += count
                    rows.control._computed_high_watermark["a"] += count
                    req.num_tokens += count
                    req.output_token_ids.extend([2] * count)
                    req.num_computed_tokens += count
                rows.stable = NS(prepare=lambda ids:ids, can_burst=lambda rows:True,
                                 commit=commit, issue=lambda ids:rows.control.scheduler.schedule())
                outcome = run_ready(w, rows, "a", req)
                self.assertEqual(spans, [steps])
                self.assertEqual((w.steps.count, w.loop.now_s.ticks), (steps, ticks))
                self.assertEqual((req.num_computed_tokens, rows.control._step_index), (5+steps, 1+steps))
                self.assertEqual(rows.control._computed_high_watermark, {"a":5+steps})
                self.assertEqual(w._progress["a"]["generated_tokens"], 1+steps)
                self.assertEqual((frame.operators, frame.reuses), (steps, steps))
                self.assertEqual(w.backend.compute.table_graphs.stats["merged_decode_steps"], steps)
                if boundary == "pages":
                    self.assertEqual(outcome[1], 7)
                else:
                    self.assertIsNone(outcome)

    @staticmethod
    def example():
        req = NS(request_id="a", num_computed_tokens=5, num_tokens=6, status=NS(name="RUNNING"),
                 spec_token_ids=[], num_output_placeholders=0, output_token_ids=[2])
        cached = NS(req_ids=["a"], resumed_req_ids=[])
        decision = NS(preempted_req_ids=[], scheduled_new_reqs=[], scheduled_cached_reqs=cached,
                      scheduled_spec_decode_tokens=[], scheduled_encoder_inputs=[],
                      num_scheduled_tokens={"a":1}, total_num_scheduled_tokens=1)
        def schedule():
            if req.num_computed_tokens == scheduler.preempt:
                return NS(scheduled_cached_reqs=cached, preempted_req_ids=["a"])
            req.num_computed_tokens += 1
            return decision
        def update(native, feedback):
            assert native is decision
            req.num_tokens += 1
            req.output_token_ids.append(2)
            output = NS(request_id="a", finish_reason=None, new_token_ids=[2])
            return {0:NS(outputs=[output])}
        scheduler = NS(requests={"a":req}, schedule=schedule, update_from_output=update, preempt=None)
        control = NS(scheduler=scheduler, _requests={"a":NS(input_tokens=5, output_tokens=6)},
                     _computed_high_watermark={"a":5}, _step_index=1, _prefix_replay_active={"a":False},
                     scheduler_config=NS(max_model_len=100))
        rows = NS(control=control, layout="layout", pages={"a":()}, block_maps=(),
                  runner=NS, pool="main", dummy=2)
        frame = NS(runtime=NS(tasks={}, flows={}, active={}, isl=NS(usage={})), until=None, end=None,
                   operators=0, reuses=0, clear_finished=lambda:None)
        graph = NS(kernels=[1,2,3])
        recipe = NS(remote={2:2}, count=1)
        table = NS(local_frame=frame, layout=rows.layout, stats=Counter(),
                   local_prices=[(id(graph),graph,((2,1),),n-2,1,0) for n in range(11)],
                   ordered_source=lambda g:recipe, record_path=lambda *args:None,
                   execution=NS(_phase_wall_time_s=Counter()))
        worker = NS(backend=NS(compute=NS(table_graphs=table)), active_ticks=0,
                    steps=NS(count=0), counts=Counter(), tokens=Counter(),
                    loop=NS(now_s=Time(),next_at=None), _grant_limit=None,
                    _progress={"a":{"decode_active_s":Time(), "generated_tokens":1}},
                    _pause=lambda:False, on_native_step=None, audit_device=lambda:None)
        return worker, rows, req, frame

    def test_tie_with_arrival_or_supply_is_never_retired_early(self):
        for fence in ("_grant_limit", "until", "end"):
            worker, rows, req, frame = self.example()
            setattr(worker if fence == "_grant_limit" else frame, fence, Time.from_ticks(11))
            self.assertIsNone(run_ready(worker, rows, "a", req))
            self.assertEqual(worker.steps.count, 1)
            self.assertEqual(worker.loop.now_s.ticks, 5)
            self.assertEqual(req.num_computed_tokens, 6)
            self.assertEqual(worker.tokens["decode"], 1)

    def test_arrival_boundary_issues_once_and_queues_output(self):
        for frame_end in (11, 12):
            worker, rows, req, frame = self.example()
            worker._grant_limit = Time.from_ticks(11)
            frame.until = Time.from_ticks(frame_end)
            frame._finish = lambda duration, count: duration
            rows.make_step = lambda native, scheduled, events: scheduled[0]
            rows.control._pending = []
            rows.boundary_plan = None
            self.assertIsNone(run_ready(worker, rows, "a", req, prepare_boundary=True))
            self.assertEqual(worker.loop.now_s.ticks, 5)
            self.assertEqual(worker.steps.count, 1)
            self.assertEqual(worker._progress["a"]["generated_tokens"], 2)
            self.assertEqual(len(req.output_token_ids), 2)
            if frame_end == 11:
                self.assertIsNone(rows.boundary_plan)
                self.assertEqual(rows.control._pending, [])
                self.assertEqual(req.num_computed_tokens, 6)
            else:
                self.assertEqual(rows.boundary_plan.native["duration"].ticks, 6)
                self.assertEqual(len(rows.control._pending), 1)
                self.assertIs(rows.control._pending[0][0], rows.current)
                self.assertEqual(req.num_computed_tokens, 7)
                self.assertEqual(rows.current.computed_tokens, 6)

    def test_retains_issued_interruption_and_final_step(self):
        worker, rows, req, frame = self.example()
        rows.control.scheduler.preempt = 7
        native,n = run_ready(worker, rows, "a", req)
        self.assertEqual(native.preempted_req_ids, ["a"])
        self.assertEqual(n, 7)
        self.assertEqual(worker.active_ticks, 11)
        self.assertEqual(frame.operators, 2)
        rows.control.scheduler.preempt = None
        self.assertIsNone(run_ready(worker, rows, "a", req))
        self.assertEqual(req.num_computed_tokens, 9)
        self.assertEqual(worker._progress["a"]["generated_tokens"], 5)
        self.assertEqual(rows.control._step_index, 5)
        self.assertEqual(worker.loop.now_s.ticks, 26)


class MultiRowSelectorTest(TestCase):
    def test_multi_index_matches_full_binding_for_compressed_writes_and_topk(self):
        from astermind.engine.compute.table_graph import TableGraphs, _shape
        from astermind.engine.compute.native_cell_storage import _single_decode
        import random
        rand = random.Random(571)
        table = object.__new__(TableGraphs)
        table.layout, table.topk = "same", 16
        for table.ratios in ((), ((4, 16), (128, 0)), ((8, 13),)):
            table.multi_decode = {}
            for n in (2, 3, 8, 32):
                for _ in range(12):
                    h = [rand.choice([62, 63, 64, 127, 128, 129, rand.randint(1, 8192)]) for _ in range(n)]
                    requests = tuple(_single_decode(str(i), t) for i, t in enumerate(h))
                    sched = NS(pool_name="main", requests=requests, preempted_request_ids=(),
                               attention_kv_layout=table.layout)
                    step = NS(schedule=sched, model_source_inputs=None, kv_cache_events=(), embedding_token_ids=None)
                    key = _shape(step, [1]*n, table.ratios, table.topk)
                    table.multi_decode[n, key[3]] = key
                    self.assertEqual(table._multi_candidates(requests), key)


class ReservedSlotTest(TestCase):
    def test_empty_bookkeeping_never_hides_pending_native_changes(self):
        from astermind.engine.compute.table_pages import ReservedSlots, _bind_empty_drains

        class Group:
            def __init__(self):
                self.new_block_ids = []
                self._pending_cow_copies = []
                self._pending_boundary_state_offloads = []

            def new_step_starts(self):
                pass

            def take_new_block_ids(self):
                pass

            def take_pending_cow_copies(self):
                pass

            def take_pending_boundary_state_offloads(self):
                pass

        groups = [Group(), Group()]

        class Manager:
            coordinator = NS(single_type_managers=groups)
            empty_kv_cache_blocks = ()

            def new_step_starts(self):
                for group in groups:
                    group.new_step_starts()

            def take_new_block_ids(self):
                fired.append("zero")
                return [9, 11]

            def take_kv_cache_block_copies(self):
                fired.append("cow")
                return [(1, 2)], [1, 2]

            def take_boundary_state_offloads(self):
                fired.append("kv")
                return {"x": [(1, 2, 3)]}

        fired = []
        view = ReservedSlots(Manager(), ())
        _bind_empty_drains(view, Group)
        view.new_step_starts()
        self.assertEqual(view.take_new_block_ids(), [])
        self.assertIsNot(view.take_new_block_ids(), view.take_new_block_ids())
        self.assertEqual(view.take_kv_cache_block_copies(), ([], []))
        self.assertEqual(view.take_boundary_state_offloads(), {})
        self.assertFalse(fired)
        groups[0].new_block_ids.append(9)
        groups[1].new_block_ids = [11]
        groups[1]._pending_cow_copies.append((1, 2))
        groups[0]._pending_boundary_state_offloads.append((1, 2, 3))
        self.assertEqual(view.take_new_block_ids(), [9, 11])
        self.assertEqual(view.take_kv_cache_block_copies(), ([(1, 2)], [1, 2]))
        self.assertEqual(view.take_boundary_state_offloads(), {"x": [(1, 2, 3)]})
        self.assertEqual(fired, ["zero", "cow", "kv"])
        groups[0].new_block_ids.clear()
        groups[1].new_block_ids.clear()
        groups[1].take_new_block_ids = lambda: [11]
        groups[0].new_step_starts = lambda: fired.append("start")
        fallback = ReservedSlots(Manager(), ())
        _bind_empty_drains(fallback, Group)
        self.assertEqual(fallback.take_new_block_ids(), [9, 11])
        fallback.new_step_starts()
        self.assertEqual(fired[-2:], ["zero", "start"])

    def test_first_possible_allocation_or_release_is_excluded(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        import random
        rand = random.Random(714)
        for _ in range(70):
            # Groups are physically heterogeneous, independent of the model.
            widths = (4, 8, 16)
            geometry = tuple((w, rand.choice([None, 8, 63, 80]), {}) for w in widths)
            budget = ReservedSlots(NS(empty_kv_cache_blocks=()), geometry)
            slots = [NS(live=[object()] * rand.randint(3, 35), first=rand.randint(0, 2))
                     for _ in geometry]
            windows = [(w, {"r": w.live}) for w in slots]
            limit = budget.end("r", windows, 400)
            for h in range(400):
                unchanged = all((h + 1 + w - 1) // w <= len(page.live)
                    and (keep is None or max(0, h - keep) // w <= page.first)
                    for (w, keep, _), page in zip(geometry, slots, strict=True))
                self.assertEqual(h < limit, unchanged)
            geometry[-1][2]["r"] = True
            self.assertEqual(budget.end("r", windows, 400), -1)
            geometry[-1][2].clear()
            windows[0][1]["r"] = []
            self.assertEqual(budget.end("r", windows, 400), -1)

    def test_incremental_deadlines_match_rescans_through_releases_and_ties(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        import random
        rand = random.Random(0x7A)
        for _ in range(30):
            geometry = tuple((rand.choice([2, 4, 6, 8, 16, 32]),
                              rand.choice([None, 11, 32, 63, 128]), {})
                             for _ in range(rand.randint(2, 7)))
            native = NS(empty_kv_cache_blocks=())
            view, full = ReservedSlots(native, geometry), ReservedSlots(native, geometry)
            pages = [NS(first=0, live=[object()]) for group in geometry]
            windows = [(p, {"r": p.live}) for p in pages]
            view.end("r", windows, 512)
            while view.deadline < 512:
                n = view.deadline
                self.assertGreater(n, 0)
                view.changed = tuple(i for i in range(len(pages)) if view.due & (1 << i))
                for i in view.changed:
                    width, keep, _ = geometry[i]
                    p = pages[i]
                    if len(p.live) * width == n:
                        p.live.append(object())
                    if keep is not None and (p.first + 1) * width + keep == n:
                        p.first += 1
                expected = full.end("r", windows, 512)
                self.assertEqual(view.renew("r", windows, 512), expected)
                self.assertEqual(view.due, full.due)
                self.assertGreater(view.deadline, n)

    def test_subset_preserves_rank_order_and_omitted_empty_groups(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        class Blocks:
            def __init__(self, blocks):
                self.blocks = blocks
        visited = []
        class Group:
            def remove_skipped_blocks(self, rid, history, prompt):
                visited.append(("release", self))
            def get_num_blocks_to_allocate(self, rid, end, empty, history, local, total):
                visited.append(("demand", self))
                return 1
            def allocate_new_blocks(self, rid, end, total):
                visited.append(("allocate", self))
                return [self]
        groups = tuple(Group() for _ in range(4))
        manager = NS(empty_kv_cache_blocks=Blocks(((),) * 4),
                     max_model_len=1024, create_kv_cache_blocks=Blocks,
                     block_pool=NS(get_num_free_blocks=lambda: 2),
                     coordinator=NS(single_type_managers=groups))
        view = ReservedSlots(manager, tuple((w, None, {}) for w in (16, 4, 8, 4)))
        slots = [NS(live=[object()], first=0) for _ in groups]
        self.assertEqual(view.end("r", [(w, {"r": w.live}) for w in slots], 128), 4)
        req = NS(request_id='r', num_prompt_tokens=3, num_computed_tokens=4,
                 num_in_flight_tokens=0, status=NS(name="RUNNING"))
        scheduler = NS(kv_cache_manager=manager)
        result = view.issue(scheduler,
            lambda: scheduler.kv_cache_manager.allocate_slots(req, 1, num_lookahead_tokens=0), req, 4)
        expected = [(op, groups[i]) for op in ("release", "demand", "allocate") for i in (1, 3)]
        self.assertEqual(visited, expected)
        self.assertEqual(result.blocks, ([], [groups[1]], [], [groups[3]]))
        self.assertIs(manager.coordinator.single_type_managers, groups)
        self.assertFalse(view.used)
        self.assertEqual(view.subsets, 1)
        self.assertEqual(view.changed, (1, 3))
        manager.block_pool.get_num_free_blocks = lambda: 1
        visited.clear()
        blocked = view.issue(scheduler,
            lambda: scheduler.kv_cache_manager.allocate_slots(req, 1, num_lookahead_tokens=0), req, 4)
        self.assertIsNone(blocked)
        self.assertIsNone(view.changed)
        self.assertEqual(visited, expected[:-2])
        for index in (1, 3):
            groups[index].get_num_blocks_to_allocate = lambda *args: 0
        visited.clear()
        empty = view.issue(scheduler,
            lambda: scheduler.kv_cache_manager.allocate_slots(req, 1, num_lookahead_tokens=0), req, 4)
        self.assertIs(empty, view.empty)
        self.assertEqual(view.changed, (1, 3))
        self.assertEqual(visited, expected[:2])

    def test_tied_window_releases_fund_the_other_groups_before_any_write(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        # At h=8 the first two groups both release. The first and third
        # groups append and the second only releases. The pool starts empty.
        def trial(fast, gap):
            events, free = [], [0]
            def pool():
                events.append(("available", free[0]))
                return free[0]
            def group(i, width, retained, count):
                ids = list(range(count))
                def release(rid, h, prompt):
                    if retained is not None:
                        ids[0] = None
                        free[0] += 1
                        events.append(("drop", i))
                def demand(rid, total, *_):
                    return (total + width - 1) // width - len(ids)
                def append(rid, total, *_):
                    if not demand(rid, total):
                        return []
                    free[0] -= 1
                    events.append(("add", i))
                    return [i]
                return NS(req_to_blocks={"x":ids}, remove_skipped_blocks=release,
                          get_num_blocks_to_allocate=demand, allocate_new_blocks=append)
            shape = ((4, 4, 2), (5, 3, 2), (8, None, 1), (64, None, 1))
            groups = [group(i, *spec) for i, spec in enumerate(shape)]
            mgr = NS(empty_kv_cache_blocks=NS(blocks=((),) * 4), max_model_len=64,
                     create_kv_cache_blocks=lambda b: b,
                     block_pool=NS(get_num_free_blocks=pool),
                     coordinator=NS(single_type_managers=groups))
            view = ReservedSlots(mgr, tuple((width, cap, {}) for width, cap, _ in shape))
            view.due = 7
            view.expected = 8
            view.single_deadline = fast
            if gap:
                view.geometry[2][2]["x"] = True
            blocks = view._allocate_due(NS(request_id="x", num_prompt_tokens=3), 1, {})
            return events, blocks
        expected = ([("drop", 0), ("drop", 1), ("available", 2), ("add", 0), ("add", 2)],
                    ([0], [], [2], []))
        self.assertEqual(trial(False, False), expected)
        self.assertEqual(trial(True, False), expected)
        self.assertEqual(trial(True, True), expected)

    def test_single_due_group_matches_full_window_at_every_boundary(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        # Exercise release-only, append-only and simultaneous changes. A
        # simultaneous release must be available to the native allocation.
        def simulate(width, retained, enabled):
            free = [32]
            live = [1]
            visits = []
            class Group:
                req_to_blocks = {"r": live}

                def remove_skipped_blocks(self, rid, h, prompt):
                    if retained is None:
                        return
                    for i in range(max(0, h - retained) // width):
                        if live[i] is not None:
                            visits.append(("release", i))
                            live[i] = None
                            free[0] += 1

                def get_num_blocks_to_allocate(self, rid, end, *_):
                    return (end + width - 1) // width - len(live)

                def allocate_new_blocks(self, rid, end, total):
                    self.assert_no_overflow()
                    visits.append(("allocate", len(live)))
                    free[0] -= 1
                    live.append(end)
                    return [end]

                def assert_no_overflow(self):
                    if free[0] <= 0:
                        raise AssertionError("premature block allocation")

            group = Group()
            native = NS(empty_kv_cache_blocks=NS(blocks=((), ())), max_model_len=1024,
                        create_kv_cache_blocks=lambda blocks: NS(blocks=blocks),
                        block_pool=NS(get_num_free_blocks=lambda: free[0]),
                        coordinator=NS(single_type_managers=(group, None)))
            view = ReservedSlots(native, ((width, retained, {}), (1024, None, {})))
            view.single_deadline = enabled
            scheduler = NS(kv_cache_manager=native)
            keep = [2]
            result = []
            for h in range(1, 180):
                req = NS(request_id="r", num_prompt_tokens=1, num_computed_tokens=h,
                         num_in_flight_tokens=0, status=NS(name="RUNNING"))
                windows = [(NS(live=live, first=live.count(None)), group.req_to_blocks),
                           (NS(live=keep, first=0), {"r": keep})]
                view.end("r", windows, 180)
                blocks = view.issue(scheduler,
                    lambda: scheduler.kv_cache_manager.allocate_slots(req, 1), req, h)
                result.append((h, tuple(live), free[0], bool(blocks and any(blocks.blocks))))
                if blocks is None:
                    break
            return visits, result
        for width in (2, 3, 8, 16):
            for retained in (None, 0, 1, width, width+1, 2*width-1):
                with self.subTest(width=width, retained=retained):
                    self.assertEqual(simulate(width, retained, True),
                                     simulate(width, retained, False))

    def test_each_row_keeps_its_reservation_for_one_attempt_only(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        delegated = []
        native = NS(empty_kv_cache_blocks=object(),
                    allocate_slots=lambda r, n: delegated.append(r.request_id))
        view = ReservedSlots(native, ((4, None, {}),))
        ids = ("a", "b", "c")
        mapping = {rid: [object()] for rid in ids}
        windows = {rid: (NS(live=mapping[rid], first=0),) for rid in ids}
        positions = dict(a=2, b=4, c=2)
        reqs = {rid: NS(request_id=rid, num_computed_tokens=h,
                        num_in_flight_tokens=0, status=NS(name="RUNNING"))
                for rid, h in positions.items()}
        scheduler = NS(kv_cache_manager=native, requests=reqs)
        def schedule():
            alloc = scheduler.kv_cache_manager.allocate_slots
            self.assertIsNone(alloc(reqs["b"], 1))
            self.assertIs(alloc(reqs["a"], 1), view.empty)
            self.assertIsNone(alloc(reqs["a"], 1))  # retry
            reqs["c"].status.name = "PREEMPTED"
            self.assertIsNone(alloc(reqs["c"], 1))
            return "preemption"
        scheduler.schedule = schedule
        self.assertEqual(view.issue_batch(scheduler, positions, windows, (mapping,)), "preemption")
        self.assertIs(scheduler.kv_cache_manager, native)
        self.assertEqual(delegated, ["b", "a", "c"])
        self.assertFalse(view.resident)
        self.assertIsNone(view.batch)

    def test_group_deadlines_expire_independently_and_are_grant_local(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        delegated = []
        native = NS(max_model_len=128, empty_kv_cache_blocks=object(),
                    allocate_slots=lambda r, n: delegated.append((r.request_id, r.num_computed_tokens)))
        view = ReservedSlots(native, ((4, None, {}),))
        mapping = {"a": [object()], "b": [object(), object()]}
        pages = {rid: (NS(live=blocks, first=0),) for rid, blocks in mapping.items()}
        requests = {rid: NS(request_id=rid, num_in_flight_tokens=0, status=NS(name="RUNNING"))
                    for rid in pages}
        scheduler = NS(kv_cache_manager=native, requests=requests)
        def schedule():
            for request in requests.values():
                scheduler.kv_cache_manager.allocate_slots(request, 1)
        scheduler.schedule = schedule
        limits = {}
        def tick(i):
            for req in requests.values():
                req.num_computed_tokens = i
            view.issue_batch(scheduler, dict.fromkeys(requests, i), pages, (mapping,), limits)
        tick(2)
        self.assertEqual(limits, {"a": (4, 1, 128), "b": (8, 1, 128)})
        tick(3)
        self.assertEqual(view.resident, {"a", "b"})
        tick(4)
        self.assertEqual(delegated, [("a", 4)])
        self.assertEqual(limits, {"b": (8, 1, 128)})
        mapping["a"].append(object())
        requests["b"].num_in_flight_tokens = 1
        tick(5)
        self.assertEqual(limits, {"a": (8, 1, 128)})
        self.assertEqual(delegated[-1], ("b", 5))
        # A new grant may not inherit a deadline for a replaced list.
        limits = {}
        mapping["a"] = [object()]
        tick(6)
        self.assertFalse(limits)
        self.assertIs(scheduler.kv_cache_manager, native)

    def test_batch_renews_only_the_changed_group_until_the_next_tie(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        from unittest.mock import patch
        # Both requests have independent widths and histories. At h=8 a
        # four-page and a one-page lane must be visited on the same call.
        widths = (2, 8, 32)
        offsets = {"a": 2, "b": 3}
        class Manager:
            def __init__(self, width):
                self.width = width
                self.live = {k: [object()] * ((n + width - 1) // width)
                             for k, n in offsets.items()}
            def remove_skipped_blocks(self, rid, history, prompt):
                pass
            def get_num_blocks_to_allocate(self, rid, total, *_):
                return int(total > len(self.live[rid]) * self.width)
            def allocate_new_blocks(self, rid, total, _):
                self.live[rid].append(object())
                return [self.live[rid][-1]]
        groups = tuple(Manager(w) for w in widths)
        native = NS(max_model_len=128, empty_kv_cache_blocks=NS(blocks=((),) * len(widths)),
                    create_kv_cache_blocks=lambda blocks: NS(blocks=blocks),
                    block_pool=NS(get_num_free_blocks=lambda: 128),
                    coordinator=NS(single_type_managers=groups))
        view = ReservedSlots(native, tuple((w, None, {}) for w in widths))
        maps = tuple(g.live for g in groups)
        pages = {k: tuple(NS(live=m[k], first=0) for m in maps) for k in offsets}
        req = {k: NS(request_id=k, status=NS(name="RUNNING"), num_in_flight_tokens=0,
                     num_prompt_tokens=1) for k in offsets}
        scheduler = NS(kv_cache_manager=native, requests=req)
        def schedule():
            for r in req.values():
                result = scheduler.kv_cache_manager.allocate_slots(r, 1)
                changed = tuple(i for i, x in enumerate(result.blocks) if x)
                self.assertEqual(changed, tuple(i for i, width in enumerate(widths)
                                                if not r.num_computed_tokens % width))
        scheduler.schedule = schedule
        limits = {}
        with patch.object(view, "end", wraps=view.end) as scanned:
            for j in range(18):
                computed = {k: n + j for k, n in offsets.items()}
                for k, now in computed.items():
                    req[k].num_computed_tokens = now
                view.issue_batch(scheduler, computed, pages, maps, limits)
                for k, n in computed.items():
                    self.assertEqual(tuple(len(m[k]) for m in maps),
                                     tuple(n // width + 1 for width in widths))
            self.assertLess(scanned.call_count, 18)

    def test_native_schedule_always_runs_and_manager_is_restored(self):
        from astermind.engine.compute.table_pages import ReservedSlots
        native = NS(empty_kv_cache_blocks=object(),
                    allocate_slots=lambda r, n, **kw: (n, kw))
        scheduler = NS(kv_cache_manager=native)
        req = NS(num_computed_tokens=6, num_in_flight_tokens=0, status=NS(name="RUNNING"))
        view = ReservedSlots(native, ())
        def call(**opts):
            return scheduler.kv_cache_manager.allocate_slots(req, 1, **opts)
        self.assertIs(view.issue(scheduler, call, req, 6), native.empty_kv_cache_blocks)
        self.assertTrue(view.used)
        self.assertIs(scheduler.kv_cache_manager, native)
        self.assertEqual(view.issue(scheduler, call, req, 7), (1, {}))
        self.assertFalse(view.used)
        for opts in (dict(num_lookahead_tokens=1), dict(reserved_blocks=2),
                     dict(new_computed_blocks=[])):
            self.assertEqual(view.issue(scheduler, lambda: call(**opts), req, 6), (1, opts))
        req.num_in_flight_tokens = 1
        self.assertEqual(view.issue(scheduler, call, req, 6), (1, {}))
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            def fail():
                raise RuntimeError("native failure")
            view.issue(scheduler, fail, req, 6)
        self.assertIs(scheduler.kv_cache_manager, native)
        self.assertIsNone(view.request)


class StableScheduleTest(TestCase):
    def test_burst_eligibility_has_no_intermediate_stop_or_pending_free(self):
        stable, ids = self.fixtures()
        s = stable.native
        s.processed_step_seq, s.deferred_frees = s.sched_step_seq, []
        s.perf_metrics = s.finished_req_ids_dict = None
        s.return_sampling_mask = False
        specs = {rid:NS(output_tokens=10) for rid in ids}
        rows = NS(dummy=2, control=NS(_requests=specs))
        for r in s.running:
            r.sampling_params = NS(repetition_detection=None, eos_token_id=9, stop_token_ids=[])
            r.resumable = False
            r.max_tokens = 10
        self.assertFalse(stable.can_burst(rows))
        stable.burst = True
        self.assertTrue(stable.can_burst(rows))
        r = s.running[1]
        for obj, name, changed in (
                (s, "processed_step_seq", 3), (s, "deferred_frees", [1]),
                (s, "return_sampling_mask", True), (s, "finished_req_ids_dict", {1:{"a"}}),
                (r, "resumable", True), (r, "max_tokens", 9),
                (r.sampling_params, "eos_token_id", 2), (r.sampling_params, "stop_token_ids", [2]),
                (r.sampling_params, "repetition_detection", object())):
            with self.subTest(field=name):
                old = getattr(obj, name)
                setattr(obj, name, changed)
                self.assertFalse(stable.can_burst(rows))
                setattr(obj, name, old)

    def test_combined_feedback_preserves_pp_inputs_and_completion_fences(self):
        stable, ids = self.fixtures()
        s = stable.native
        s.use_pp = True
        s.processed_step_seq, s.deferred_frees = s.sched_step_seq, []
        c = NS(_step_index=20, _computed_high_watermark={"first":15, "second":6})
        for r in s.running:
            r.all_token_ids = list(range(32))
        def apply(out):
            for rid, increment in out.num_scheduled_tokens.items():
                r = s.requests[rid]
                r.num_computed_tokens += increment
                r.num_in_flight_tokens += increment
                r.last_sched_seq = s.sched_step_seq
        s._update_after_schedule = apply
        def feedback(out, *, count):
            self.assertEqual((count, out.total_num_scheduled_tokens), (3, 6))
            self.assertEqual(out.scheduled_cached_reqs.new_token_ids, [[15,2,2], [6,2,2]])
            s.processed_step_seq += 1
            for r in s.running:
                r.num_in_flight_tokens -= count
                r.num_tokens += count
        stable.commit(NS(seed=ids, dummy=2, control=c, feedback=feedback), 3)
        self.assertEqual((s.current_step, c._step_index), (10,23))
        self.assertEqual((s.processed_step_seq, s.sched_step_seq), (7,7))
        self.assertEqual([r.last_sched_seq for r in s.running], [7,7])
        self.assertEqual(c._computed_high_watermark, {"first":18, "second":9})

    def fixtures(self):
        from astermind.engine.compute.table_stable import StableSchedule
        rows = [NS(request_id=rid, status=NS(name="RUNNING"), is_prefill_chunk=False,
                   num_in_flight_tokens=0, num_stale_output_tokens=0,
                   num_output_placeholders=0, spec_token_ids=[], has_encoder_inputs=False,
                   use_structured_output=False, pooling_params=None,
                   next_decode_eligible_step=0, num_output_tokens=1,
                   num_tokens=last+1, num_computed_tokens=last)
                for rid, last in (("first", 15), ("second", 6))]
        group = NS(_pending_cow_copies=[], _pending_boundary_state_offloads=[], new_block_ids=[])
        mgr = NS(coordinator=NS(single_type_managers=[group]),
                 get_num_common_prefix_blocks=lambda rid: [0])
        ids = tuple(r.request_id for r in rows)
        sched = NS(running=rows, requests=dict(zip(ids, rows)), kv_cache_manager=mgr,
                   waiting=[], skipped_waiting=[], _inflight_prefills=set(),
                   _pause_state=NS(name="UNPAUSED"), grammar_compile_error_reqs=set(),
                   finished_req_ids=set(), reset_preempted_req_ids=set(), _skip_zero_block_ids=set(),
                   use_v2_model_runner=False, prev_step_scheduled_req_ids=set(ids),
                   encoder_cache_manager=NS(freed=[]), max_num_scheduled_tokens=2,
                   max_num_running_reqs=2, scheduler_config=NS(max_num_batched_tokens=2),
                   current_step=7, max_model_len=128, defer_block_free=True, sched_step_seq=4, use_pp=False)
        return StableSchedule(sched, NS(native=mgr, empty=object()), NS, NS), ids

    def test_no_assumptions_across_grants_or_waiting_state(self):
        stable, ids = self.fixtures()
        s = stable.native
        for obj, name, changed in (
                (s, "waiting", [1]), (s, "skipped_waiting", [1]),
                (s, "_pause_state", NS(name="PAUSED_ALL")),
                (s, "prev_step_scheduled_req_ids", {ids[0]}),
                (s, "running", list(reversed(s.running))), (s, "finished_req_ids", {"other"}),
                (s, "max_num_scheduled_tokens", 1), (s.scheduler_config, "max_num_batched_tokens", 1),
                (s, "max_model_len", 16), (s, "reset_preempted_req_ids", {"other"}),
                (s.running[0], "num_in_flight_tokens", 1),
                (s.running[1], "next_decode_eligible_step", 9),
                (s.running[1], "spec_token_ids", [1]), (s.running[0], "is_prefill_chunk", True),
                (s.kv_cache_manager.coordinator.single_type_managers[0], "new_block_ids", [1])):
            with self.subTest(name=name):
                prior = getattr(obj, name)
                setattr(obj, name, changed)
                self.assertIsNone(stable.prepare(ids))
                self.assertEqual(s.current_step, 7)
                setattr(obj, name, prior)
                self.assertEqual(tuple(stable.prepare(ids)), ids)

    def test_projection_rebuilds_output_each_step_and_runs_native_transition(self):
        stable, ids = self.fixtures()
        s = stable.native
        def apply(out):
            for rid in out.num_scheduled_tokens:
                s.requests[rid].num_computed_tokens += 1
        s._update_after_schedule = apply
        s.use_pp = True
        for r in s.running:
            r.all_token_ids = list(range(50))
        offered = stable.prepare(ids)
        a = stable.issue(offered)
        b = stable.issue(offered)
        self.assertEqual(s.current_step, 9)
        self.assertEqual(s.sched_step_seq, 6)
        self.assertEqual(a.num_scheduled_tokens, dict.fromkeys(ids, 1))
        self.assertIsNot(a.num_scheduled_tokens, b.num_scheduled_tokens)
        self.assertEqual(a.scheduled_cached_reqs.req_ids, ["first", "second"])
        self.assertEqual(a.scheduled_cached_reqs.num_computed_tokens, [15, 6])
        self.assertEqual(b.scheduled_cached_reqs.num_computed_tokens, [16, 7])
        self.assertEqual(a.scheduled_cached_reqs.new_token_ids, [[15], [6]])
        self.assertEqual(b.scheduled_cached_reqs.new_token_ids, [[16], [7]])
        self.assertEqual(b.scheduled_cached_reqs.new_block_ids, [None, None])


class StaticChargeTest(TestCase):
    def test_grouped_window_rates_keep_fractional_bytes_until_final_round(self):
        from fractions import Fraction
        from math import ceil
        from astermind.engine.compute.table_pages import compile_cache_charge
        rng = random.Random(210)
        for caps in ((None,), (1, 7, 8, 7, None, 128, 128, 4096), (128, 3, 256)):
            rates = [(Fraction(rng.randrange(1, 507), rng.randrange(1, 47)), cap)
                     for cap in caps]
            charge = compile_cache_charge(iter(rates))
            bounds = {0, 1, 8192}
            for cap in caps:
                if cap is not None:
                    bounds.update((cap - 1, cap, cap + 1))
            for start in bounds:
                for end in bounds:
                    if end >= start:
                        expected = sum(rate * (end - start if cap is None else
                                               min(cap, end) - min(cap, start))
                                       for rate, cap in rates)
                        self.assertEqual(charge(start, end), ceil(expected))
        self.assertIsNone(compile_cache_charge([(0.1, 3)]))

    def test_recorded_hit_and_miss_bytes_still_match_layer_by_layer(self):
        from src.serving.workload.model_config import ModelConfig
        from src.serving.backend.vllm import _NativeVLLMControlPlane as Control
        from astermind.engine.compute.table_pages import compile_cache_charge
        # Exercise a real immutable inventory with repeated, distinct
        # retention windows and a compressed stream.
        model = object.__new__(ModelConfig)
        for key, val in dict(compress_ratios=(0, 4, 128, 4), num_hidden_layers=4,
                             window_size=128, head_dim=512, index_head_dim=128,
                             attention_layout="dsv4_sparse_mla", dspark_block_size=None).items():
            object.__setattr__(model, key, val)
        ref = NS(_dsv4_model=model)
        test = NS(_dsv4_model=model)
        Control._bind_table_charges(test, compile_cache_charge)
        self.assertTrue(callable(test._table_charge))
        for action in (KVCacheAction.HIT, KVCacheAction.MISS):
            for lo, hi in ((0, 1), (0, 7), (1, 9), (8, 128), (8, 129),
                           (127, 511), (512, 4096), (4096, 9530)):
                self.assertEqual(Control._cache_event(test, "req", action, lo, hi),
                                 Control._cache_event(ref, "req", action, lo, hi))
            with self.assertRaises(ValueError):
                Control._cache_event(test, "req", action, 3, 1)

    def test_token_input_validation_keeps_type_and_placeholder_contract(self):
        from src.serving.backend.vllm import _scheduled_ordinary_token_ids as scheduled
        common = dict(computed_tokens=1, num_tokens=4, allow_pending_outputs=True,
                      pending_outputs=1, table_checks=True)
        self.assertEqual(scheduled([4, 7, 8, 2], rows=3, **common), (7, 8, 2))
        self.assertIsNone(scheduled((4, 7, 8, 2), rows=4, **common))
        for invalid in (True, 2.0, "3"):
            with self.assertRaises(TypeError):
                scheduled([4, 7, invalid, 2], rows=3, **common)


class IncrementalPagesTest(TestCase):
    def test_roll_one_page_without_observer_including_recycled_id(self):
        live = [NS(block_id=i) for i in (1, 2, 3)]
        a, b = (PageWindow(live, (1, 2, 3), 0, (8, 1024), True) for _ in range(2))
        for new, retire in ((4, False), (None, True), (2, True), (6, True), (5, False)):
            if retire:
                live[a.first] = NS(block_id=0)
            if new is not None:
                live.append(NS(block_id=new))
            self.assertEqual(a.update("r", live, None, None), b.update("r", live, [], []))
            self.assertEqual((a.first, a.ids, a.members), (b.first, b.ids, b.members))
        live.append(NS(block_id=5))
        with self.assertRaises(RuntimeError):
            a.update("r", live, None, None)

    def test_verified_snapshot_spans_match_physical_set_difference(self):
        from astermind.engine.compute.table_pages import changed_runs
        rng = random.Random(413)
        def pages():
            return tuple(0 if rng.randrange(3) == 0 else i
                         for i in rng.sample(range(1, 500), rng.randrange(65)))
        for _ in range(500):
            before, after = pages(), pages()
            for old, new in ((before, after), (before, ()), ((), before),
                             (before, before), (before[:5], before), (after, after[:4])):
                keep = set(old)
                physical = [i for i, x in enumerate(new) if x and x not in keep]
                runs = changed_runs(new, old, 0)
                self.assertEqual([i for start, end in runs for i in range(start, end)], physical)
                self.assertTrue(all(x[1] < y[0] for x, y in zip(runs, runs[1:])))
        self.assertEqual(changed_runs((0,) * 20000 + (9, 4), (), 0), ((20000, 20002),))

    def test_holes_and_recycle(self):
        live = [NS(block_id=i) for i in (0, 1, 2, 3, 4, 5)]
        page = PageWindow(live, (0, 1, 2, 3, 4, 5), 0, (4, 400), True)
        summary = PageWindow(live, tuple(page.ids), 0, (4, 400), True)
        drops, added = [], []
        for i in (1, 2, 3):
            live[i] = NS(block_id=0)
        live.extend([NS(block_id=2), NS(block_id=9)])
        delta = page.update("a", live, drops, added)
        self.assertEqual(delta, -400)
        self.assertEqual(summary.update("a", live, None, None), delta)
        self.assertEqual(summary.update("a", live, None, None), 0)
        self.assertEqual(page.ids, summary.ids)
        self.assertEqual(page.members, summary.members)
        self.assertEqual([(e.token_start, e.token_end, e.bytes) for e in drops],
                         [(4,8,400),(12,16,400)])
        self.assertEqual([(e.token_start, e.token_end, e.bytes) for e in added], [(28,32,400)])
        self.assertTrue(all(e.action is KVCacheAction.RELEASE for e in drops))
        self.assertIs(added[0].action, KVCacheAction.ALLOCATE)
        self.assertEqual(page.ids, [0,0,0,0,4,5,2,9])
        page.update("a", live, drops, added)
        self.assertEqual(len(drops)+len(added), 3)
        live.append(NS(block_id=5))
        with self.assertRaises(RuntimeError):
            page.update("a", live, [], [])

    def test_native_preemption_consumes_one_decision(self):
        native = NS(preempted_req_ids={"a"}, scheduled_cached_reqs=NS())
        invoked = []
        def schedule():
            invoked.append(1)
            return native
        s = NS(waiting=[], running=[NS(num_computed_tokens=5, num_tokens=6, request_id="a",
               status=NS(name="RUNNING"), num_output_placeholders=0, spec_token_ids=[],
               output_token_ids=[8])], requests={"a":1}, schedule=schedule)
        adapter = object.__new__(DecodeRows)
        adapter.control = NS(scheduler=s, _pending=[], _deferred_requests=[],
                _service_measurement_samples=None, _unpublished_empty_preemptions=[],
                _computed_high_watermark={"a":5}, _requests={"a":NS(input_tokens=5,output_tokens=6)},
                _prefix_replay_active={"a":False}, scheduler_config=NS(max_model_len=19),
                _normalize_decision=lambda *args: args)
        adapter.continuation = None
        adapter.seed = ("a",)
        adapter.pages = {"a": (NS(ids=[3, 7]),)}
        adapter.block_maps = (1,)
        adapter.stats = {"decode_decision_fallbacks":0}
        result = adapter.plan()
        self.assertEqual(invoked, [1])
        self.assertIs(result[0], native)
        self.assertEqual(result[4], {"a":((3,7),)})
        self.assertIsNone(adapter.seed)
        self.assertIsNone(adapter.pages)
        self.assertIs(adapter.plan(), NotImplemented)
        adapter.seed = ("a",)
        adapter.pages = {"a": (NS(ids=[3, 7]),)}
        adapter.control._normalize_decision = lambda *args: None
        adapter.continuation = lambda *args: (native, 5)
        self.assertIsNone(adapter.plan())
        self.assertEqual(invoked, [1])

    def test_shared_label_matches_one_shot_for_entire_expert_vector(self):
        from astermind.engine.compute.fast_mode import native
        from unittest.mock import patch
        if not native._routing_backend():
            self.skipTest("EVP library missing")
        for label in (b"x", b"x" * 64, b"z" * 311, b"x" * 1024, b"a\0b"):
            for n, k, tokens in ((8, 8, 2), (13, 2, 31), (257, 5, 130), (256, 8, 513)):
                with patch.object(native, "_routing_backend", return_value=None):
                    reference = uniform_counts(label, tokens, n, k)
                self.assertIsNotNone(reference)
                with patch.object(native, "_uniform_router", return_value=None), \
                        patch.object(native, "_active_router", return_value=None):
                    self.assertEqual(uniform_counts(label, tokens, n, k), reference)
                    self.assertEqual(uniform_active(label, tokens, n, k), n-reference.count(0))

    def test_prepared_group_sizes_follow_native_step_ids(self):
        from astermind.engine.compute.table_routing import (RoutingProgram, _size_binding,
            _UNIFORM_ROUTING_DISTRIBUTION)
        from unittest.mock import patch
        from astermind.engine.compute import table_routing as tr
        routing = NS(source_kind="explicit_assumption", source_id="route/example",
                     root_seed=510, distribution=_UNIFORM_ROUTING_DISTRIBUTION,
                     hot_expert_count=None, hot_expert_weight=None)
        groups = (((0,), 2, None), ((2,), 2, None), ((5,), 30, None))
        program = RoutingProgram(groups, (), ())
        parallel = NS(tensor_parallel_size=2, expert_parallel_size=1)
        execution = NS(model=NS(num_experts=131, num_experts_per_tok=4),
                       runtime_inputs=NS(expert_routing=routing),
                       deployment=NS(worker_pools={"main": NS(parallel_plan=NS(config=parallel))}))
        cache = {}
        for i in (0, 9, 10, 432, 1048576, 128719874062):
            step = NS(pool_name="main", step_id=f"main:vllm:{i}")
            full = program.bind(execution, step, model_identity="model-a", sizes_only=True)
            self.assertEqual(full, program.bind(execution, step, model_identity="model-a",
                                                sizes_only=True, bindings=cache))
            draw = next(iter(cache.values()))
            self.assertEqual(draw(step.step_id, dimensions=True),
                             tuple((r.active, r.rows) for r in full[0]))
        self.assertEqual(len(cache), 1)
        self.assertTrue(callable(next(iter(cache.values()))))
        # Neither an unrecognized canonical form nor a missing fast library
        # may change the routes used by the full table binder.
        with patch.object(tr, "_shared_routing_group_id", return_value="new_format"):
            self.assertIsNone(_size_binding(groups, execution.model, routing, parallel, "model-a", step))
        with patch.object(tr, "uniform_active", return_value=None):
            self.assertEqual(program.bind(execution, step, model_identity="model-a"),
                             program.bind(execution, step, model_identity="model-a",
                                          sizes_only=True, bindings=cache))

    def test_group_sampling_preserves_each_ranks_label_and_workload(self):
        from astermind.engine.compute.fast_mode.native import group_sampler
        labels = (b"div1", b"div2", b"div1", b"g\0#z")
        tokens = (4, 2, 35, 7)
        self.assertIsNone(group_sampler(4, [2**31, 7], 33, 7))
        self.assertIsNone(group_sampler(4, [2, False], 33, 7))
        for n, k in ((33, 5), (256, 6), (513, 8), (8, 8)):
            sampler = group_sampler(4, tokens, n, k)
            if sampler is None:
                self.skipTest("group sampler not available")
            self.assertIsNone(sampler(b"wrong"))
            for group in (labels, labels[::-1]):
                expected = [n - uniform_counts(prefix, size, n, k).count(0)
                            for prefix, size in zip(group, tokens)]
                self.assertEqual(sampler(b"".join(group)), expected)

    def test_uniform_coverage_matches_full_histograms(self):
        if uniform_active(b"prefix",1,16,1) is None:
            self.skipTest("native CPU extension unavailable")
        for prefix in (b"a",b"b/seed",b"1703"):
            for n,k in [(8,8),(31,1),(64,4),(256,8)]:
                for size in (1, 9, 63, 128, 2048):
                    counts = uniform_counts(prefix, size, n, k)
                    self.assertEqual(sum(counts), size*k)
                    self.assertEqual(uniform_active(prefix,size,n,k), n-counts.count(0))
