"""Offline tables must not learn, silently extrapolate, or time external links."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tests.unit.runtime.test_fast_programs import batch, configuration, runtime
from astermind.engine.compute.runtime import prepare_scheduled_step
from astermind.engine.compute.build_kernel_table import build, validate_rows
from astermind.engine.compute.kernel_samples import capture, create_collector, deployment_key, describe
from astermind.engine.compute.kernel_table import OfflineKernelTable, compile_table, write_table
from src.kernel.kernel_spec import KernelKind


def spec(kind=KernelKind.GEMM, *, size=48):
    return SimpleNamespace(kind=kind, shape={"m": size, "n": 128, "k": 64}, hardware_id="gpu",
                           launch=None, variant="example", dtype="bf16", attributes={}, transfer=None)


def sample(kernel, duration):
    identity, shape = describe(kernel)
    return (identity, shape, (duration, 1., "compute", {"compute": duration}, {"sm": duration}), 1)


def make_plan(*specs):
    return SimpleNamespace(calls=[SimpleNamespace(call_id=str(i), kernel_spec=s)
                                  for i, s in enumerate(specs)])


class OfflineTableTests(TestCase):
    def test_runner_distinguishes_cells_with_and_without_offline_tables(self):
        from astermind.builder.config import SimulationConfig
        from scripts.run_fast_offline import describe_run
        from tests.unit.runtime.test_comm_port import scenario
        data = scenario()
        data["compute_mode"] = "fast_mode"
        for cell in data["cells"]:
            cell.update(scheduler_adapter="vllm_0_30", hardware_id="nvidia_h200")
        config = SimulationConfig.model_validate(data)
        self.assertEqual(describe_run(config)["fast_operator_model"], "midlayer_calibrated_operator_graph")
        first = data["cells"][0]
        first.update(kernel_table_file="table.json.gz", kernel_table_policy="family")
        settings = describe_run(SimulationConfig.model_validate(data))
        self.assertEqual(settings["fast_operator_model"], "mixed")
        self.assertEqual(settings["kernel_table_policies"], {first["id"]: "family"})
        for cell in data["cells"][1:]:
            cell.update(kernel_table_file="other.json.gz")
        settings = describe_run(SimulationConfig.model_validate(data))
        self.assertEqual(settings["fast_operator_model"], "offline_kernel_table")
        self.assertEqual(len(settings["kernel_table_policies"]), len(data["cells"]))

    def test_opt_in_and_network_fingerprint(self):
        from astermind.builder.config import SimulationConfig
        from astermind.engine.comm.isolated_table import network_contract
        from tests.unit.runtime.test_comm_port import scenario
        data = scenario()
        data["compute_mode"] = "fast_mode"
        for cell in data["cells"]:
            cell.update(scheduler_adapter="vllm_0_30", hardware_id="nvidia_h200")
        first = data["cells"][0]
        first["isolated_isl_table_file"] = "isl.json.gz"
        with self.assertRaisesRegex(ValueError, "requires kernel_table_file"):
            SimulationConfig.model_validate(data)
        first["kernel_table_file"] = "local.json.gz"
        with self.assertRaisesRegex(ValueError, "requires fast_mode"):
            SimulationConfig.model_validate(dict(data, compute_mode="detail_mode"))
        with self.assertRaisesRegex(ValueError, "timing shortcuts"):
            SimulationConfig.model_validate(dict(data, fast_decode_reuse_window=2))
        config = SimulationConfig.model_validate(data)
        self.assertIsNone(config.cells[1].kernel_table_file)
        base = network_contract(config, config.cells[0])
        first["kernel_table_file"] = "another_location.json.gz"
        copy = SimulationConfig.model_validate(data)
        self.assertEqual(network_contract(copy, copy.cells[0]), base)
        data["physical"]["links"][-1]["bandwidth_gbps"] *= 2
        changed = SimulationConfig.model_validate(data)
        self.assertNotEqual(network_contract(changed, changed.cells[0]), base)

    def test_isl_shape_grid_and_explicit_isolation(self):
        from astermind.engine.clock import Time
        from astermind.engine.comm.isolated_table import SCHEMA, IsolatedISLTable, observation
        from astermind.engine.comm.operator import CommunicationOperator, OperatorEstimate
        op = CommunicationOperator("send_recv", None, ("a", "b"), 512, "payload",
                                   cell_id="cell", task_id="one")
        estimate = OperatorEstimate(2, 1, 1, 1, 512)
        external = spec(KernelKind.COMMUNICATION)
        external.transfer = op
        identity, shape = describe(external)
        data = compile_table({}, [dict(observations=[sample(spec(), 1.), (identity, shape, None, 7)])])
        self.assertEqual(data["transfer_shapes"], [[identity, shape, 7]])
        self.assertEqual(data["summary"]["points"], 1)
        ticks = 1000000003
        obs = observation(op, ticks, estimate)
        frame = dict(start_ticks=10, end_ticks=ticks+80, observations=[obs])
        doc = dict(schema=SCHEMA, network_sha256="network", frames=[frame])
        stats = Counter()
        table = IsolatedISLTable(doc, "network", stats)
        for at in (10, 79):
            delta, value = table.quote(replace(op, task_id="new"), Time.from_ticks(at))
            self.assertEqual((delta.ticks, value), (ticks, estimate))
        for at in (9, 80, 81):
            with self.assertRaises(LookupError):
                table.quote(op, Time.from_ticks(at))
        for other in (replace(op, bytes=513), replace(op, participants=("b", "a")),
                      replace(op, traffic_matrix_bytes=((0, 512), (0, 0)))):
            with self.assertRaises(LookupError):
                table.quote(other, Time.from_ticks(11))
        self.assertEqual(stats, {"isolated_isl_hits": 2, "isolated_isl_misses": 6})
        with self.assertRaisesRegex(ValueError, "network"):
            IsolatedISLTable(doc, "other", stats)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            IsolatedISLTable(dict(doc, frames=[frame, frame]), "network", stats)

    def test_closed_interval_and_live_communication(self):
        data = compile_table({}, [dict(observations=[sample(spec(size=32), 2.),
                                                       sample(spec(size=64), 4.)])])
        stats = Counter()
        table = OfflineKernelTable(data, {}, stats)
        external = spec(KernelKind.COMMUNICATION)
        external.transfer = object()
        plan = make_plan(spec(size=32), spec(), spec(size=64), external)
        with patch("astermind.engine.compute.kernel_table.predict_kernel_plan", side_effect=AssertionError):
            for n in (1, 2):
                result = table.predict(plan, {}, "midlayer", None,
                                       communication=lambda cid, s: n, external_ids={"3"})
                self.assertEqual([result[str(i)].t_total_s for i in range(3)], [2., 3., 4.])
                self.assertEqual(result["1"].t_per_resource["sm"], 3.)
                self.assertEqual(result["3"], n)
            for m in (31, 65):
                with self.assertRaises(LookupError):
                    table.predict(make_plan(spec(size=m)), {}, "midlayer", None)
        self.assertEqual((stats["offline_point"], stats["offline_linear"], stats["offline_isl"],
                          stats["offline_miss"]), (4, 2, 2, 2))
        self.assertEqual(data["summary"]["points"], 2)
        with self.assertRaises(ValueError):
            OfflineKernelTable(data, {"dp": 2}, Counter())

    def test_query_and_context_are_independent(self):
        def attention(q, k):
            s = spec(KernelKind.FLASH_ATTN)
            s.shape = {"batch": 1, "q_len": q, "kv_len": k + q, "head_dim": 64}
            return s
        data = compile_table({}, [dict(observations=[sample(attention(q, k), q + 2*k)
                for q in (8, 16) for k in (128, 256)])])
        table = OfflineKernelTable(data, {}, Counter())
        self.assertEqual(table.predict(make_plan(attention(12, 192)), {}, "midlayer", None)
                         ["0"].t_total_s, 396.)
        for q, k in ((12, 127), (17, 192)):
            with self.assertRaises(LookupError):
                table.predict(make_plan(attention(q, k)), {}, "midlayer", None)

    def test_irregular_grid_inside_and_outside_measured_envelope(self):
        from astermind.engine.compute.kernel_table import _Surface
        points = [(13, 14), (13, 19), (14, 16), (16, 17), (16, 27)]
        surface = _Surface([(x, y, [x+y, 0, "sm", {}, {}], 1, x+y, x+y) for x, y in points])
        self.assertAlmostEqual(surface.lookup(14, 15)[0].t_total_s, 29.)
        self.assertIsNone(surface.lookup(14, 14)[0])
        self.assertIsNone(surface.lookup(16, 28)[0])

    def test_detail_fallback_prefills_only_covered_calls(self):
        data = compile_table({}, [dict(observations=[sample(spec(), 5.)])])
        table = OfflineKernelTable(data, {}, Counter(), "detail")
        plan = make_plan(spec(), spec(size=55))
        with patch("astermind.engine.compute.kernel_table.predict_kernel_plan") as detail:
            table.predict(plan, {}, "midlayer", None)
        self.assertEqual(set(detail.call_args.kwargs["prefilled"]), {"0"})
        self.assertEqual(table.stats["offline_miss"], 1)
        self.assertEqual(data["summary"]["points"], 1)

    def test_real_detail_and_strict_tables(self):
        # A dense model and a routed model, with distinct TP and EP.
        for model, tp, ep in (("qwen3-8b", 1, False), ("qwen3-30b-a3b", 2, True)):
            cfg = configuration(model, tp=tp, ep=ep)
            with self.subTest(model=model), TemporaryDirectory() as tmp:
                ref = create_collector(cfg)
                rows = [(0, 512, 0)]
                sample_data = capture(ref, rows, 0, [0] * tp)
                doc = compile_table(deployment_key(cfg), [sample_data])
                f = Path(tmp) / "table.json.gz"
                write_table(f, doc)
                e = runtime(replace(cfg, kernel_table_file=str(f)), False)
                self.assertFalse(hasattr(e, "fast_plans"))
                plan = prepare_scheduled_step(e, batch(0, [(0, 512)]), (128,))
                with patch("astermind.engine.compute.kernel_table.predict_kernel_plan",
                           side_effect=AssertionError):
                    got = e.predict_plan(plan)
                self.assertEqual(len(got), len(plan.calls))
                self.assertEqual(e.kernelplan_templates.stats["offline_point"], len(plan.calls))
                with self.assertRaisesRegex(ValueError, "deployment"):
                    runtime(replace(cfg, kernel_table_file=str(f), max_model_len=40959), False)

    def test_builder_validation_and_reload(self):
        cfg = configuration(tp=1)
        for rows in ([], [(0, 0, 0)], [(1, 0, 1)], [(0, 40960, 0)], [(4097, 0, 0)]):
            with self.assertRaises(ValueError):
                validate_rows(rows, cfg)
        with TemporaryDirectory() as tmp:
            recipe = {"config": {k: v for k, v in vars(cfg).items() if k != "root"},
                      "owners": [0], "grid": [[[0, 512, 0]], [[0, 576, 0]]]}
            f = Path(tmp) / "table.json.gz"
            self.assertEqual(build(recipe, f)["schedules"], 2)
            with self.assertRaisesRegex(ValueError, "owners"):
                build({**recipe, "owners": []}, f)
            table = OfflineKernelTable.load(replace(cfg, kernel_table_file=str(f)), Counter())
            self.assertTrue(table.curves)
