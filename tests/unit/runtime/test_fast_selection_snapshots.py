"""Differential admission checks on the real directed device network."""
from collections import Counter
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from astermind.builder.config import SimulationConfig
from astermind.engine.clock import Time
from astermind.engine.network_host import DeviceCommunicationRuntime, DeviceRuntimeHost
from astermind.engine.policies.scheduling import select_cell, NoReachableCell
from astermind.engine.policies.selection_snapshot import SelectionSnapshots
from tests.unit.runtime.test_comm_port import scenario


def request(at=0, source="ag", tokens=1, cell=None):
    return NS(id="q", session_id=None, arrival_ns=at, user_device=source,
              input_tokens=tokens, output_tokens=1, cell=cell)


class SelectionSnapshotTests(TestCase):
    def make(self, indexed=True, *, nearest=False):
        raw = scenario(capacity_schedule_ns=((500, .5),))
        cfg = SimulationConfig.model_validate(raw)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        network = DeviceCommunicationRuntime(host, topology)
        self.addCleanup(host.close)
        self.addCleanup(network.close)
        cells = [NS(id="a", ingress_device="ag", max_model_len=4),
                 NS(id="b", ingress_device="bg", max_model_len=8)]
        config = NS(cells=cells, requests=[request(), request(499), request(500)],
                    cell_selection="nearest_per_turn" if nearest else "least_loaded_per_turn")
        sim = NS(host=host, network=network, config=config, loop=host.timeline,
                 _cell_configs={c.id: c for c in cells}, _session_cells={})
        if not nearest:
            sim._case_study_load = Counter()
        if indexed:
            sim.selection_snapshots = SelectionSnapshots(sim)
        return sim

    def test_live_load_lengths_and_explicit_assignment(self):
        sim = self.make()
        stats = sim.selection_snapshots.stats
        self.assertEqual(stats["offline_rows"], 2)
        self.assertEqual(sim.host.net.path_route_cache_info()["entries"], 0)
        with patch.object(sim.network, "route", side_effect=AssertionError), \
                patch.object(sim.host.net, "position", side_effect=AssertionError):
            self.assertEqual(select_cell(sim, request()).id, "a")
            sim._case_study_load["a"] += 1
            self.assertEqual(select_cell(sim, request()).id, "b")
            sim._case_study_load.clear()
            self.assertEqual(select_cell(sim, request(tokens=4)).id, "b")
        self.assertEqual(stats["candidates"], 5)
        self.assertEqual(select_cell(sim, request(cell="b")).id, "b")
        with self.assertRaises(NoReachableCell):
            select_cell(sim, request(tokens=8))

    def test_same_tick_failure_negative_hit_and_recovery(self):
        sim = self.make()
        net = sim.host.net
        req = request(tokens=5)
        self.assertEqual(select_cell(sim, req).id, "b")
        net.failed_device_links.add("isl")
        net.revision += 1
        for _ in range(2):
            with self.assertRaises(NoReachableCell):
                select_cell(sim, req)
        self.assertEqual(net.path_route_cache_info()["negative_hits"], 1)
        net.failed_device_links.clear()
        net.revision += 1
        self.assertEqual(select_cell(sim, req).id, "b")
        self.assertEqual(sim.selection_snapshots.stats["live_rows"], 2)

    def test_lru_order_and_selected_hops_match_general_selector(self):
        fast, reference = self.make(), self.make(False)
        for sim in (fast, reference):
            sim.host.net.path_route_snapshot(sim.host.now).max_entries = 2
        for tick, src in ((0, "ag"), (499, "bg"), (500, "ag"), (501, "bg")):
            outputs = []
            for sim in (fast, reference):
                sim.host.now = Time.from_ns(tick)
                cell = select_cell(sim, request(tick, src))
                path = sim.network.route(src, cell.ingress_device, 128)
                outputs.append((cell.id, path, list(sim.host.net._path_route_cache.entries.items())))
            self.assertEqual(*outputs)
        self.assertEqual(fast.selection_snapshots.stats["live_rows"], 2)

    def test_ordinary_selector_uses_path_lengths_and_exact_active_load(self):
        for name in ("least_loaded", "nearest"):
            indexed, plain = self.make(False), self.make(False)
            for sim in (indexed, plain):
                sim.config.cell_selection = name
                sim.topology = sim.network.topology
                sim.state = {"busy": dict(status="input",cell="a")}
                sim.host.net.path_route_snapshot(sim.host.now).max_entries = 2
            indexed._assigned_load = Counter(a=1)
            indexed.selection_snapshots = SelectionSnapshots(indexed)
            for t, src in ((0, "ag"), (499, "bg"), (500, "ag"), (501, "bg")):
                outcome = []
                for sim in (indexed, plain):
                    sim.host.now = Time.from_ns(t)
                    selected = select_cell(sim, request(t, src))
                    route = sim.network.route(src, selected.ingress_device, 128)
                    outcome.append((selected.id, route, list(sim.host.net._path_route_cache.entries.items())))
                self.assertEqual(*outcome)
            self.assertEqual(indexed.selection_snapshots.stats["requests"], 4)
            for sim in (indexed, plain):
                sim._session_cells["pinned"] = "a"
                req = request(t, "bg")
                req.session_id = "pinned"
                self.assertEqual(select_cell(sim, req).id, "a")
            self.assertEqual(indexed.selection_snapshots.stats["requests"], 4)

    def test_nearest_and_bounded_live_fallback(self):
        with patch.object(SelectionSnapshots, "MAX_RECORDS", 0):
            sim = self.make(nearest=True)
        self.assertEqual(select_cell(sim, request()).id, "a")
        self.assertEqual(select_cell(sim, request(source="bg")).id, "b")
        self.assertEqual(sim.selection_snapshots.stats["offline_rows"], 0)
        self.assertEqual(sim.selection_snapshots.stats["live_rows"], 2)

    def test_geometry_uses_current_window_and_stable_ties(self):
        sim = self.make(indexed=False, nearest=True)
        net = sim.host.net
        a, _ = sim.network.resolve_pair("at", "ag")
        def position(node, at):
            if node == a:
                return (0, 0, 0)
            if net.owner[node] == "a":
                return (2, 0, 0)
            return (1 if at < Time.from_ns(500) else 2, 0, 0)

        sim.config.requests = [request(t, "at") for t in (0, 500)]
        with patch.object(net, "position", side_effect=position):
            index = SelectionSnapshots(sim)
            for t, expected in ((0, "b"), (499, "b"), (500, "a")):
                sim.host.now = Time.from_ns(t)
                for mode in (index, None):
                    sim.selection_snapshots = mode
                    self.assertEqual(select_cell(sim, request(t, "at")).id, expected)

    def test_private_cell_row_matches_queries_and_keeps_lru_and_failed_routes(self):
        import random
        from astermind.engine.policies.routing import RoutingEdge, satellite_hop_row, select_route
        from astermind.engine.state.device_network import DeviceNetworkState
        from astermind.engine.state.network import NetworkUnavailable
        from astermind.engine.state.route_cache import PathRouteCache

        rng = random.Random(313)
        ids = tuple("abcdefghi")
        for n in range(90):
            nodes = ids + ("ground",)
            net = NS(nodes=nodes, owner={x:x for x in nodes}, ground_owners={"ground"}, start_s=0, end_s=4)
            net.route_node_allowed = DeviceNetworkState.route_node_allowed.__get__(net)
            plain = PathRouteCache(max_entries=rng.choice((2, 6, 12)))
            plain.adjacency = {
                a: tuple(RoutingEdge(f"{a}{b}-{j}", a, b, rng.random() + j)
                         for b in nodes if b != a and rng.random() < 0.3
                         for j in range(1 + int(rng.random() < 0.2))) for a in nodes}
            net.path_route_snapshot = lambda t: plain
            goals = [rng.choice(ids) for _ in range(10)]
            def query(target):
                try:
                    return select_route(net, "a", target, 1, "min_hops")
                except NetworkUnavailable:
                    return None
            query(goals[0])
            fast = plain.fork()
            plain.hits = plain.negative_hits = plain.searches = 0
            row = list(satellite_hop_row(net, fast, "a", goals))
            self.assertEqual(row, [query(target) for target in goals])
            self.assertEqual(list(fast.entries.items()), list(plain.entries.items()))
            for key in ("hits","negative_hits","searches"):
                self.assertEqual(getattr(fast,key), getattr(plain,key))

    def test_fast_cell_projection_has_same_links_at_capacity_change(self):
        from astermind.engine.compute.fast_mode.cell_isl import project
        from astermind.engine.policies import routing

        raw = scenario(capacity_schedule_ns=((500, .5),))
        raw["physical"]["devices"].append(dict(id="ag2",satellite="a",kind="gpu"))
        raw["physical"]["links"].append(dict(id="extra",source="ag2",target="at",bandwidth_gbps=100))
        cfg = SimulationConfig.model_validate(raw)
        topology = cfg.topology()
        host = DeviceRuntimeHost(topology, cfg)
        network = DeviceCommunicationRuntime(host, topology)
        self.addCleanup(host.close)
        self.addCleanup(network.close)
        devices = ("ag", "ag2", "bg")
        for ns in (0, 500):
            host.now = Time.from_ns(ns)
            routes = network.communication_policy._refresh()
            cache = host.net.path_route_snapshot(host.now)
            cache.entries.clear()
            with patch.object(routing, "satellite_hop_row", wraps=routing.satellite_hop_row) as probe:
                actual = project(routes, devices)
                self.assertEqual(probe.call_count, len(devices))
            order = list(cache.entries.items())
            cache.entries.clear()
            with patch.object(routes, "route", wraps=routes.route):
                expected = project(routes, devices)
            self.assertEqual(order, list(cache.entries.items()))
            self.assertEqual(actual[1:], expected[1:])
            self.assertEqual(actual[0].shared_capacity_pools_bps, expected[0].shared_capacity_pools_bps)

    def test_ground_transit_is_forbidden_and_equal_hop_ties_are_stable(self):
        from astermind.engine.policies.routing import (
            RoutingEdge, route_from_tree, satellite_hop_tree,
        )
        from astermind.engine.state.device_network import DeviceNetworkState

        net = NS(owner={n: n for n in "sgabt"}, ground_owners={"s", "g"})
        net.route_node_allowed = DeviceNetworkState.route_node_allowed.__get__(net)
        edges = [RoutingEdge(str(i), src, dst, 0.1 * i)
                 for i, (src, dst) in enumerate(("sg", "sa", "sb", "gt", "at", "bt"))]
        graph = NS(adjacency={n: [e for e in edges if e.source == n] for n in net.owner})
        tree = satellite_hop_tree(net, graph, "s")
        self.assertIsNone(route_from_tree(tree, "g"))
        path = route_from_tree(tree, "t")
        self.assertEqual(path.nodes, ("s", "a", "t"))
        self.assertEqual(path.hops, (edges[1].key, edges[4].key))
