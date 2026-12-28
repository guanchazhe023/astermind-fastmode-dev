"""Conservative Cell runs must preserve the exact sequence of public packets."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

from tests.unit.runtime import test_fast_request_driver as native
from astermind.engine.clock import Time
from astermind.engine.request_driver import RequestDriver

ns = Time.from_ns


def make_worker():
    fixture = native.RequestWorkerTests()
    fixture.setUp()
    return fixture.worker, fixture.control


class LookaheadTests(TestCase):
    def test_cross_cell_cuts_and_dispatch_keep_packet_order(self):
        def run(ahead):
            worker, scheduler = make_worker()
            first = worker.advance(Time(), ns(3), [native.arrival("a", 0, 3)], [])
            for t in (5, 6, 9):
                worker.loop.schedule(ns(t), 1, "kernel", lambda: None)
            first["next_at"] = ns(5)
            if ahead:
                worker.prepare_next(first, ns(25), lambda: False)
                self.assertIsNotNone(worker._prefix)
                self.assertEqual(worker.loop.now_s, ns(10))
                self.assertEqual(first["counts"]["batches"], 0)
            packets = [first]
            for at, end in ((5, 6), (6, 10), (10, 20), (20, None)):
                packet = worker.advance(ns(at), ns(end) if end is not None else None, [], [])
                if at == 10 and ahead:
                    self.assertEqual(packet["counts"].pop("lookahead_batches"), 1)
                    self.assertEqual(packet["counts"].pop("lookahead_prefixes"), 1)
                packets.append(packet)
            return packets, scheduler.plans
        self.assertEqual(run(True), run(False))

    def test_input_on_completion_tick_joins_next_batch(self):
        worker, scheduler = make_worker()
        first = worker.advance(Time(), ns(3), [native.arrival("a", 0, 3)], [])
        worker.prepare_next(first, ns(10), lambda: False)
        self.assertIsNone(worker._prefix)
        worker.prepare_next(first, ns(11), lambda: True)
        self.assertIsNone(worker._prefix)
        packet = worker.advance(ns(10), None, [native.arrival("b", 10, 1)], [])
        self.assertEqual(scheduler.plans[-1], (ns(10), ("a", "b")))
        self.assertEqual(packet["completed"][0].request_id, "b")

    def test_snapshot_and_deadline_are_exclusive(self):
        worker, _ = make_worker()
        first = worker.advance(Time(), ns(3), [native.arrival("a", 0, 2)], [])
        for until, end in ((ns(10), None), (None, ns(10))):
            worker.transport.private = SimpleNamespace(until=until, end=end)
            worker.prepare_next(first, ns(20), lambda: False)
            self.assertIsNone(worker._prefix)

    def test_outstanding_parent_or_kv_waiter_blocks_only_target(self):
        driver = SimpleNamespace(lookahead=True, pending_inputs=Counter(a=1),
                                 host=SimpleNamespace(end=ns(40), _integer_keys=True),
                                 cell_frames=object(), transfers={}, heap=[(ns(30).ticks,)])
        limit = RequestDriver._private_limit
        self.assertIsNone(limit(driver, "a", ns(10)))
        self.assertEqual(limit(driver, "b", ns(10)), ns(30))
        driver.pending_inputs["a"] -= 1
        self.assertEqual(limit(driver, "a", ns(10)), ns(30))
        self.assertIsNone(limit(driver, "a", ns(30)))
        driver.heap.clear()
        self.assertEqual(limit(driver, "a", ns(10)), ns(40))
        driver.transfers["b"] = object()
        self.assertIsNone(limit(driver, "a", ns(10)))
