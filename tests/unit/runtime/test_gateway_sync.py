"""Gateway control-plane sampling through the live topology without data flows."""
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from astermind.builder.config import SimulationConfig
from astermind.engine.clock import Time
from astermind.engine.network_host import DeviceRuntimeHost, DeviceCommunicationRuntime
from astermind.engine.policies.gateway import GatewayReports
from astermind.engine.state.session_kv import SessionKV


class ReportTests(TestCase):
    def setUp(self):
        self.raw = json.loads(Path("examples/native/two_cells.json").read_bytes())
        self.raw.update(horizon_ns=60_000_000_000, gateway_sync=dict(
            battery=dict(capacity_j=1000, initial_soc=.5, active_w=10, idle_w=1)))
        self.raw["requests"][-1]["arrival_ns"] = 30_000_000_000
        self.setup_network()

    def setup_network(self):
        self.cfg = SimulationConfig.model_validate(self.raw)
        self.events = {}
        self.arrived = []
        self.failures = []

        def schedule(at, priority, kind, callback, **kwargs):
            key = kwargs["metadata"]["round"] if kind == "gateway:publish" else kind
            self.events[key] = (at, callback)

        self.xyz = {"user": (0, 0, 0), "gpu0": (1000, 0, 0), "gpu1": (1000, 0, 0)}
        topology = self.cfg.topology()
        host = DeviceRuntimeHost(topology, self.cfg)
        network = DeviceCommunicationRuntime(host, topology)
        network.communication_policy.submit_transfer = Mock(side_effect=AssertionError("unexpected flow"))
        host.net.position = lambda node, at: self.xyz[topology.node_device[node]]
        cells = {c.id: c for c in self.cfg.cells}
        self.request = self.cfg.requests[0].model_copy(
            update=dict(session_id="s", parent_context_id="p"))
        self.sim = NS(
            config=self.cfg, host=host, topology=topology, network=network,
            cells=cells, _cell_configs=cells, _failed_cells=set(), _remaining_requests=1,
            state={self.request.id: {}}, _case_study_load=Counter(), _input_load=Counter(),
            kv=SessionKV(cells), cell_active_ticks=lambda cell: 0,
            loop=NS(now_s=Time(0), schedule=schedule), _arrive=self.arrived.append,
            _request_failed=lambda *args: self.failures.append(args))
        self.reports = GatewayReports(self.sim)
        self.reports.start()

    def fire(self, key="gateway:sample"):
        self.sim.loop.now_s, action = self.events.pop(key)
        action()

    def choose(self):
        return self.reports.select(self.request).id

    def test_only_whole_rounds_can_replace_a_snapshot(self):
        self.assertTrue(self.reports.wait_for_first(self.request))
        self.fire()
        self.assertFalse(self.arrived)
        self.fire(0)
        self.assertEqual(self.arrived, [self.request])
        self.assertEqual(self.choose(), "cellA")
        self.sim.kv.observe("cellB", [("s", "p", 16, 16, 128)], Time(1))
        self.fire()
        self.assertEqual(self.choose(), "cellA")
        self.sim.kv.observe("cellB", [("s", "p", 16, 0, 0)], Time(5))
        self.fire(1)
        self.assertEqual(self.choose(), "cellB")
        self.fire()
        self.fire(2)
        self.assertEqual(self.choose(), "cellA")
        self.assertEqual(self.reports.stats["publication_events"], 3)
        self.assertEqual(self.reports.delays.builds, 1)
        self.sim.network.communication_policy.submit_transfer.assert_not_called()

    def test_late_older_round(self):
        self.reports.delays.at = lambda at: {"user": (Time(7 if at == 0 else 1), {})}
        self.fire()
        self.fire()
        self.fire(1)
        self.fire(0)
        self.assertEqual(self.reports.current["user"].number, 1)
        self.assertEqual(self.reports.stats["obsolete"], 1)
        self.assertEqual(self.reports.pending, 0)

    def test_one_unreachable_satellite_prevents_replacement(self):
        self.fire()
        self.fire(0)
        net = self.sim.host.net
        net.disabled_device_links.update(["isl", "ground1"])
        net.revision += 1
        self.fire()
        self.assertNotIn(1, self.events)
        self.assertEqual(self.reports.stats["unreachable_rounds"], 1)
        self.assertEqual(self.reports.current["user"].number, 0)
        net.disabled_device_links.clear()
        net.revision += 1
        self.fire()
        self.fire(2)
        self.assertEqual(self.reports.current["user"].number, 2)

    def test_maximum_directed_path_includes_processing_only(self):
        self.raw["communication"]["ground_processing_ns"] = 500
        self.raw["gateway_sync"].update(satellite_bytes=1_000_000, session_bytes=1_000_000)
        for link in self.raw["physical"]["links"]:
            if link["id"] == "ground1":
                link["latency_ns"] = 11_000
                link["bandwidth_gbps"] = .01
        for policy in ("min_hops", "min_propagation"):
            with self.subTest(policy=policy):
                self.raw["routing"] = {"policy": policy}
                self.setup_network()
                self.fire()
                self.assertEqual(self.events[0][0], Time.from_ns(11_500))
                self.assertEqual(self.sim.network.communication_policy.used_ids, set())

    def test_distances_queue_and_soc_are_frozen_at_sampling(self):
        self.assertEqual(self.cfg.cell_selection, "scored")
        self.assertEqual(list(self.cfg.gateway_sync.weights.model_dump().values()), [.25] * 4)
        self.xyz["gpu0"] = (2000, 0, 0)
        self.fire()
        self.xyz["gpu0"] = (1000, 0, 0)
        self.fire(0)
        self.assertEqual(self.choose(), "cellB")
        self.sim._case_study_load.update(cellA=1, cellB=3)
        self.sim._input_load["cellB"] = 3
        self.fire()
        self.fire(1)
        self.assertEqual(self.choose(), "cellB")
        self.sim._case_study_load.clear()
        self.sim._input_load.clear()
        self.sim.cell_active_ticks = lambda cell: Time(10 if cell.id == "cellA" else 0).ticks
        self.fire()
        self.fire(2)
        self.assertEqual(self.choose(), "cellB")
        detail = self.sim.state[self.request.id]["placement"]
        self.assertAlmostEqual(detail["soc"], .49)
        self.assertAlmostEqual(detail["score"], .25 * (.5 + 1 + .49))

    def test_no_successful_round_before_horizon(self):
        self.reports.wait_for_first(self.request)
        self.sim.host.net.disabled_device_links.update(["ground0", "ground1"])
        self.sim.host.net.revision += 1
        self.fire()
        self.fire("gateway:close")
        self.assertEqual(self.failures[0][2], "gateway_state_unavailable")
        self.assertFalse(self.arrived)

    def test_invalid_weights(self):
        self.raw["gateway_sync"]["weights"] = {"energy": 1}
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            SimulationConfig.model_validate(self.raw)
