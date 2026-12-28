from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime.test_decode_reuse import batch, prompt
from astermind.engine.clock import Time
from astermind.engine.compute.fast_mode.batch_reuse import BatchReuse


class TableTests(TestCase):
    def setUp(self):
        self.stats = Counter()
        self.cache = BatchReuse(0, None, self.stats, table=True)

    def run_step(self, step, ticks):
        hit = self.cache.lookup(step, Time())
        if hit is not None:
            ticks = hit.native["duration"].ticks
        elif self.cache.private is not None:
            self.cache.private.reuses += 1
        self.cache.completed(step, Time.from_ticks(ticks))
        return ticks

    def test_cold_first_value_is_measured_and_survives_prompt(self):
        # batch(k) has computed_tokens = k + ord(request_id).
        for first, second in ((batch(-96), batch(412, "abcd")), (batch(412, "abcd"), batch(-96))):
            self.setUp()
            self.assertEqual(self.run_step(first, 7839), 7839)
            self.run_step(prompt("prompt"), 52400)
            for _ in range(140):
                self.assertEqual(self.run_step(second, 3), 7839)
            self.assertEqual(self.stats["decode_reuse_hits"], 140)
            self.assertEqual(self.run_step(batch(416), 11), 11)
            self.assertEqual(self.run_step(batch(0, "abcde"), 12), 12)
            self.assertEqual(self.run_step(batch(414, "abcd"), 13), 13)

    def test_no_publish_before_commit_and_no_cross_worker_sharing(self):
        self.cache.lookup(batch(10), Time())
        self.assertEqual(self.run_step(batch(11), 111), 111)
        self.assertEqual(self.run_step(batch(100), 200), 111)
        self.cache = BatchReuse(0, None, Counter(), table=True)
        self.assertEqual(self.run_step(batch(12), 222), 222)

    def test_routed_wide_endpoints_and_explicit_caps(self):
        # Request 'a' starts at k+97, and 'b' at k+98.
        for first, last in ((batch(-96), batch(414, "ab")), (batch(414, "ab"), batch(-96))):
            self.cache = BatchReuse(0, None, self.stats, table=True, routed=True, wide=True)
            self.assertEqual(self.run_step(first, 100), 100)
            self.assertEqual(self.run_step(last, 200), 100)
            self.assertEqual(self.run_step(batch(415, "ab"), 300), 300)  # two different bins
            self.assertEqual(self.run_step(batch(0, "abc"), 400), 400)
            self.assertEqual(self.run_step(batch(416), 500), 500)
        for options in ({}, dict(wide=True, batch_width=1, kv_width=256)):
            self.cache = BatchReuse(0, None, self.stats, table=True, routed=True, **options)
            self.run_step(batch(-96), 100)
            self.assertEqual(self.run_step(batch(-96, "ab"), 200), 200)
            self.assertEqual(self.run_step(batch(160), 300), 300)

    def test_wide_keeps_exact_long_concurrency_and_high_fanout(self):
        self.cache = BatchReuse(0, None, self.stats, table=True, routed=True, wide=True)
        for start in (1025, 4097):
            self.run_step(batch(start - 97), 100)
            self.assertEqual(self.run_step(batch(start + 511 - 97), 200), 100)
            self.assertEqual(self.run_step(batch(start - 97, "ab"), 300), 300)
        self.run_step(batch(-96, "abcdefghi"), 400)
        self.assertEqual(self.run_step(batch(160, "abcdefghi"), 500), 500)

    def test_wide_prompt_preserves_alignment_context_and_emission(self):
        self.cache = BatchReuse(0, None, self.stats, prefill=True, wide=True)
        for k in ((), (100,)):
            self.run_step(prompt("a", q=1921, decode=k), 100)
            self.assertEqual(self.run_step(prompt("b", q=1951, decode=k), 200), 100)
            for q, kv, emit in [(1920, 0, 0), (1952, 0, 0), (1922, 1, 0), (1922, 0, 1)]:
                self.assertEqual(self.run_step(prompt("c", q=q, kv=kv, emit=emit, decode=k), 300), 300)

    def test_idle_service_equivalence_fence_and_bandwidth_change(self):
        net = SimpleNamespace(runtime=SimpleNamespace(tasks={}, active={}), reuses=0,
                              operators=0, until=None, end=None, version=1, reuse_version=1)
        self.cache = BatchReuse(0, net, self.stats, table=True)
        self.run_step(batch(0), 123)
        net.version += 1
        self.assertEqual(self.run_step(batch(1), 222), 123)
        net.reuse_version += 1
        self.assertEqual(self.run_step(batch(2), 222), 222)
        net.runtime.tasks["busy"] = True
        self.assertEqual(self.run_step(batch(3), 333), 333)
        net.runtime.tasks.clear()
        net.until = Time.from_ticks(222)
        self.assertIsNone(self.cache.lookup(batch(4), Time()))
        self.assertEqual(self.stats["decode_reuse_fences"], 1)

    def test_snapshot_id_is_irrelevant_but_supply_is_not(self):
        from unittest.mock import patch
        from astermind.engine.compute.fast_mode.cell_isl import CellISL
        net = CellISL.__new__(CellISL)
        net.loop = SimpleNamespace(now_s=Time())
        net.version = net.reuse_version = 0
        net.latency_tolerance = 0.01
        net._supply = None
        net.transfer_prices = {}
        net.runtime = SimpleNamespace(network_changed=lambda: None)

        def refresh(revision, rate=10, delay=1, path=("a", "b")):
            frame = SimpleNamespace(revision=revision, valid_until_s=Time(revision),
                                    node_states={}, intra_by_owner={}, shared_capacity_pools_bps={})
            routes = {("a", "b"): {"path": path, "resources": ("ab",)}}
            edges = {"ab": dict(index=revision, bandwidth_gbps=rate, latency_ns=delay)}
            net.refresh((frame, "min_hops", routes, edges))
            return net.reuse_version

        with patch("astermind.engine.compute.fast_mode.cell_isl.CellRoutes",
                   side_effect=lambda packet: SimpleNamespace(frame=packet[0])):
            self.assertEqual(refresh(1), refresh(2))
            self.assertEqual(refresh(3, rate=5), 2)
            self.assertEqual(refresh(4, rate=5, delay=2), 3)
            self.assertEqual(refresh(5, rate=5, delay=2, path=("a", "c", "b")), 4)

    def private_network(self, tolerance=0.01):
        from unittest.mock import patch
        from astermind.engine.compute.fast_mode.cell_isl import CellISL
        net = CellISL.__new__(CellISL)
        net.loop = SimpleNamespace(now_s=Time())
        net.version = net.reuse_version = net.operators = net.reuses = 0
        net._supply = net.delay_profile = net.end = None
        net.transfer_prices = {}
        net.latency_tolerance = tolerance
        net.runtime = SimpleNamespace(network_changed=lambda: None, tasks={}, active={})
        self.cache = BatchReuse(128, net, self.stats, table=True, prefill=True, batch_width=1)

        def refresh(delay, *, reverse=200, rate=10, pool=30, path=("a", "b"),
                    local=4, power=5, feasible=True, extra=None):
            frame = SimpleNamespace(valid_until_s=None, node_states={}, intra_by_owner={},
                                    shared_capacity_pools_bps={"pool": pool})
            paths = {("a", "b"): dict(path=path, resources=("ab",))}
            edges = {
                "ab": dict(source_owner="A", target_owner="B", bandwidth_gbps=rate,
                           latency_ns=delay, attributes=dict(capacity_model="islsim",
                           received_power_w=power, link_feasible=feasible, extra=extra)),
                "ba": dict(source_owner="B", target_owner="A", latency_ns=reverse),
                "local": dict(source_owner="A", target_owner="A", latency_ns=local),
            }
            with patch("astermind.engine.compute.fast_mode.cell_isl.CellRoutes",
                       return_value=SimpleNamespace(frame=frame)):
                net.refresh((frame, "min_hops", paths, edges))
            self.assertEqual(edges["ab"]["latency_ns"], delay)
            self.assertEqual(edges["ab"]["attributes"]["received_power_w"], power)
        return refresh

    def test_link_tolerance_is_per_measurement_not_per_snapshot(self):
        refresh = self.private_network()
        refresh(100)
        self.run_step(batch(0), 1000)
        refresh(100.6, power=4)
        self.assertEqual(self.run_step(batch(1), 5), 1000)
        self.run_step(batch(1, "ab"), 2000)
        refresh(101, reverse=198)
        self.assertEqual(self.run_step(batch(2), 6), 1000)
        refresh(101.2)
        self.assertEqual(self.run_step(batch(3), 7), 7)
        self.assertEqual(self.run_step(batch(3, "ab"), 8), 2000)
        self.assertEqual(self.stats["decode_reuse_latency_hits"], 3)
        refresh(101.2, reverse=197.99)
        self.assertEqual(self.run_step(batch(4, "ab"), 9), 9)

    def test_hard_network_changes_and_strict_opt_out(self):
        for change in [dict(rate=9.999), dict(pool=29), dict(path=("a", "c", "b")),
                       dict(local=4.001), dict(feasible=False), dict(extra="new")]:
            with self.subTest(change=change):
                refresh = self.private_network()
                refresh(100)
                self.run_step(batch(0), 123)
                refresh(100.1, **change)
                self.assertEqual(self.run_step(batch(1), 456), 456)
        refresh = self.private_network(0)
        refresh(100)
        self.run_step(batch(0), 123)
        refresh(100, power=4)
        self.assertEqual(self.run_step(batch(1), 456), 456)
        refresh(100.001, power=4)
        self.assertEqual(self.run_step(batch(2), 789), 789)

    def test_prompt_and_mixed_use_the_same_network_guard(self):
        refresh = self.private_network()
        refresh(100)
        self.run_step(prompt("a"), 400)
        self.run_step(prompt("b", decode=(100,)), 500)
        refresh(99)
        self.assertEqual(self.run_step(prompt("c"), 1), 400)
        self.assertEqual(self.run_step(prompt("d", decode=(110,)), 1), 500)
        refresh(98.999)
        self.assertEqual(self.run_step(prompt("e"), 2), 2)
        self.assertEqual(self.run_step(prompt("f", decode=(110,)), 3), 3)

    def test_no_tolerant_publication_across_refresh_or_busy_link(self):
        refresh = self.private_network()
        net = self.cache.private
        refresh(100)
        step = batch(0)
        self.assertIsNone(self.cache.lookup(step, Time()))
        refresh(100.1)
        net.reuses += 1
        self.cache.completed(step, Time.from_ticks(555))
        self.assertEqual(self.run_step(batch(1), 1000), 1000)
        refresh(100.2)
        net.runtime.active[1] = True
        self.assertIsNone(self.cache.lookup(batch(2), Time()))
        net.runtime.active.clear()
        net.until = Time.from_ticks(1005)
        self.assertIsNone(self.cache.lookup(batch(3), Time()))
        self.assertEqual(self.stats["decode_reuse_fences"], 1)
