"""CPU regressions for satellite integration and accelerated GPU accounting."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from astermind.builder.config.energy import EnergyConfig, SatellitePower, Terminal
from astermind.engine.energy import Ledger, SECOND, active, integrate, solar_w
from astermind.engine.compute.energy import meter
from astermind.engine.compute.energy.work import logical_proxy
from astermind.engine.compute.uni3sim.src.kernel.model_contract import DirectionalBytes


class PredictionTraffic(TestCase):
    def setUp(self):
        self.spec = NS(variant="gemm", shape=dict(m=1, n=16, k=8),
                       hardware_id="nvidia_h200", attributes=dict(weight_dtype="fp8"),
                       launch=None, dtype="bf16")
        self.rates = meter.pricing._rates(self.spec.hardware_id)

    def test_zero_writeback_and_no_double_count(self):
        direct = DirectionalBytes(120, 16, 20, 0)
        price = NS(diagnostics=NS(directional_bytes=direct, memory=(NS(),)))
        result = logical_proxy(self.spec, price)
        self.assertNotIn("logical_memory_j", result)
        self.assertEqual(result["diagnostic_hbm_write_bytes"], 0)
        self.assertEqual(result["logical_compute_j"], 256 * self.rates["mma_bf16"])
        expected = 120*self.rates["cg_read_8"] + 16*self.rates["cg_write_8"] + 20*self.rates["hbm_read_delta"]
        self.assertAlmostEqual(result["memory_j"], expected, delta=1e-20)

    def test_serial_diagnostics_and_incomplete_paths(self):
        def path(direction, l2, dram):
            return NS(access_kind=direction, nodes=(NS(resource_role="l2_cache", bytes=l2),
                                                    NS(resource_role="dram", bytes=dram)))
        paths = (path("read", 12, 10), path("read", 6, 3), path("write", 7, 2))
        price = NS(diagnostics=NS(memory=paths))
        result = logical_proxy(self.spec, price)
        self.assertEqual(result["diagnostic_l2_read_bytes"], 18)
        self.assertEqual(result["diagnostic_hbm_read_bytes"], 13)
        self.assertEqual(result["diagnostic_hbm_write_bytes"], 2)
        price.diagnostics.memory = paths[:2]
        fallback = logical_proxy(self.spec, price)
        self.assertEqual(fallback, logical_proxy(self.spec))
        self.assertNotIn("memory_j", fallback)
        self.assertEqual(fallback["logical_compute_j"], result["logical_compute_j"])

    def test_invalid_traffic_rejected(self):
        with self.assertRaises(ValueError):
            DirectionalBytes(120, 16, -1, 0)


class SatelliteEnergy(TestCase):
    def test_ordered_eclipse_and_limits(self):
        off = Terminal(enabled=False, idle_w=10, busy_w=20)
        cfg = SatellitePower(efficiency=1, area_m2=200/1361, rack_w=100,
            platform_w=0, eps_efficiency=1, isl=off, gsl=off, capacity_j=1000,
            initial_soc=.5, charge_efficiency=.9, discharge_efficiency=.8)
        result = integrate(cfg, 2*SECOND, 500, [(SECOND, "sun", 0)])
        self.assertAlmostEqual(result["battery_j"], 465)
        self.assertAlmostEqual(result["bus_j"], 200)
        self.assertEqual(result["host_j"], 0)
        self.assertAlmostEqual(result["solar_j"], 200)
        result = integrate(cfg, 20*SECOND, 0, [(10*SECOND, "sun", 0)])
        self.assertAlmostEqual(result["curtailed_j"], 1000-500/.9)
        self.assertAlmostEqual(result["unserved_j"], 200)
        self.assertEqual(result["min_soc"], 0)
        self.assertEqual(solar_w(SatellitePower(incidence_cosine=-.1)), 0)

    def test_overlapping_flows_and_ground(self):
        ledger = Ledger(NS(config=NS(energy=EnergyConfig(), cells=[]),
            host=NS(net=NS(ground_owners=["station"])), physical=None,
            topology=NS(satellites=["a","b","station"], devices={})))
        ledger.service(["a","b"], 0, 2*SECOND)
        ledger.service(["b","a"], SECOND, 3*SECOND)
        ledger.service(["a","station"], SECOND, 2*SECOND)
        report = ledger.report(4*SECOND)["satellite_energy"]
        self.assertEqual(set(report), {"a","b"})
        self.assertEqual(report["a"]["isl_j"], 320)
        self.assertEqual(report["a"]["gsl_j"], 80)
        self.assertEqual(report["b"]["gsl_j"], 40)

    def test_replay_reuses_service_offsets_only(self):
        from astermind.engine.compute.fast_mode.idle_windows import IsolatedOperator
        from unittest.mock import Mock
        ledger = Mock()
        token = active.set(ledger)
        self.addCleanup(active.reset, token)
        op = IsolatedOperator(100, 0, 99, 80, 2, 2, ("a", "b"), (), (),
                              ((("a", "b"), 10, 80),))
        op.replay_energy(1000)
        ledger.service.assert_called_once_with(("a", "b"), 1010, 1080)

    def test_plan_counts_and_cache(self):
        p = object()
        call = NS(call_id="x", kernel_spec=NS(kind=NS(value="GEMM"), m=1), rank=0, pool_name="main")
        plan = NS(calls=[call], logical_call_count=6, block_repeats=[NS(call_ids=["x"], repeat_count=6)])
        result = NS(physical_kernel_plan=plan, execution_timeline=None, predictions={"x":p})
        calc = meter.PlanMeter(None, EnergyConfig(), {})
        with patch.object(meter, "_project", side_effect=[{"compute_j":2}, {"compute_j":3}]) as calc_j:
            for expected in (12,12,18):
                if expected == 18:
                    call.kernel_spec = NS(kind=NS(value="GEMM"), m=2)
                self.assertEqual(calc.measure(result, {("main",0):"s"})["s"]["compute_j"], expected)
            self.assertEqual(calc_j.call_count, 2)

    def test_tp8_decode_uses_both_native_sources(self):
        from tests.unit.runtime.test_glm_auto_decode import make
        token = active.set(NS(cards={"a": "nvidia_h200"}, config=EnergyConfig()))
        self.addCleanup(active.reset, token)
        project = meter._project
        sources = set()

        def check(spec, hw, prediction, settings):
            terms = project(spec, hw, prediction, settings)
            if terms.get("diagnostic_memory_calls"):
                source = "ports" if prediction.diagnostics.directional_bytes else "paths"
                sources.add((spec.variant, source))
                self.assertNotIn("logical_memory_j", terms)
            return terms

        bridge, quote = make(8, 1)
        with patch.object(meter, "_project", check):
            first = quote(0)
            self.assertTrue({("gemm", "ports"), ("dsa_indexer_decode", "ports"),
                             ("dsa_sparse_decode", "paths"), ("routed_experts", "paths")}
                            <= sources, sources)
            second = quote(1)
        self.assertEqual(bridge.stats["energy"]["fixed_replays"], 1)
        self.assertEqual(first.energy[0]["calls"], second.energy[0]["calls"])
        self.assertNotEqual(first.energy[0]["diagnostic_l2_read_bytes"],
                            second.energy[0]["diagnostic_l2_read_bytes"])

    def test_glm_rebinds_all_pipeline_stages(self):
        from tests.unit.runtime.test_glm_auto_decode import make
        token = active.set(NS(cards={"a":"nvidia_h200"}, config=EnergyConfig()))
        self.addCleanup(active.reset, token)
        fast, quote = make(2, 4)
        _, baseline = make(2, 4, reference=True)
        for i, width in enumerate((1, 1, 1, 2, 2)):
            x, y = quote(i, width), baseline(i, width)
            self.assertEqual(set(x.energy), set(range(4)))
            # Multi-stage plans retain live inter-stage messages.
            self.assertTrue(x.calls and y.calls)
            for sat, terms in x.energy.items():
                self.assertGreater(terms["calls"], 0)
                self.assertGreater(terms["diagnostic_memory_calls"], 0)
                self.assertGreater(terms["diagnostic_l2_read_bytes"], 0)
                self.assertGreater(terms["diagnostic_hbm_read_bytes"], 0)
                self.assertEqual(set(terms), set(y.energy[sat]))
                for key, value in terms.items():
                    self.assertAlmostEqual(value, y.energy[sat][key], delta=1e-10,
                                           msg=str((i, sat, key)))
        self.assertEqual(fast.stats["glm_decode"]["hits"], 3)
        self.assertEqual(fast.stats["energy"]["fixed_replays"], 3)
