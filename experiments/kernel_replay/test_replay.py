"""Fast tests for the boundaries that make state reuse legal."""

import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from astermind.engine.clock import Time
from astermind.engine.comm.flow_allocator import FlowAllocator

from .burst import Probe, advance
from .fleet import expand
from .residency import Frontier
from .wire import Wire, makespan


class ExpertScopeTests(unittest.TestCase):
    def test_default_scope_and_explicit_stage_control(self):
        from .run import resolve_expert_scope

        self.assertEqual(resolve_expert_scope("ordered"), "batch")
        self.assertEqual(resolve_expert_scope("ordered", "stage"), "stage")
        self.assertEqual(resolve_expert_scope("ordered", independent_moe=True), "batch")
        self.assertEqual(resolve_expert_scope("full"), "stage")
        with self.assertRaises(ValueError):
            resolve_expert_scope("full", "batch")
        with self.assertRaises(ValueError):
            resolve_expert_scope("ordered", "stage", independent_moe=True)


def lane(start=0, link="shared", tail=0):
    return {"startup": start, "tail": tail, "demand": {link: 1}}


class Network(unittest.TestCase):
    def test_eight_way_contention(self):
        a = FlowAllocator()
        audit = []
        self.assertEqual(makespan(a, {"shared": 80}, [lane()] * 8, 400, audit), 40000)
        self.assertEqual(audit, [[0, 8, 10, 10, 80]])
        self.assertEqual(makespan(a, {"shared": 80}, [lane()], 400), 5000)

    def test_release_and_completion_refresh(self):
        audit = []
        self.assertEqual(
            makespan(FlowAllocator(), {"shared": 10}, [lane(), lane(5, tail=2)], 100, audit), 22000
        )
        self.assertEqual([x[1] for x in audit], [1, 2, 1])
        self.assertEqual(
            makespan(FlowAllocator(), {"a": 10, "b": 10}, [lane(link="a"), lane(link="b")], 100), 10000
        )

    def wire(self):
        w = Wire.__new__(Wire)
        rt = SimpleNamespace(
            allocator=FlowAllocator(),
            capacities={"shared": 50},
            isl=SimpleNamespace(usage={}, budget=lambda *args: lane()),
            policy=None,
            tasks={},
            active={},
            flows={},
            closed=False,
        )
        w.frame = SimpleNamespace(runtime=rt, router=SimpleNamespace(route=lambda *a: a))
        w.frame.state_version = Mock(return_value=1)
        w.out = io.StringIO()
        w.local = 900
        w.tp = 8
        w.pp = 2
        w.ports = [tuple((i, i + 8) for i in range(8))]
        w.across = True
        w.cache = {}
        w.repeat = False
        w.version = None
        return w

    def test_scope_hits_and_invalidations(self):
        w = self.wire()
        a = w.quote(4, 2)
        self.assertFalse(a[2])
        self.assertTrue(w.quote(4, 2)[2])
        self.assertFalse(w.quote(5, 2)[2])
        self.assertFalse(w.quote(4, 3)[2])
        w.frame.state_version.return_value = 2
        w.frame.runtime.capacities["shared"] = 25
        b = w.quote(4, 2)
        self.assertFalse(b[2])
        self.assertEqual(a[0], b[0])
        self.assertEqual(b[1], a[1] * 2)
        w.frame.runtime.isl.usage[1] = 90
        with self.assertRaises(RuntimeError):
            w.quote(4, 2)

    def test_tp_changes_lane_count_and_payload(self):
        for tp in (1, 2, 4, 8):
            w = self.wire()
            w.tp = tp
            w.ports = [tuple((i, i + tp) for i in range(tp))]
            local, remote, *_ = w.quote(5, 2)
            receipt = json.loads(w.out.getvalue())
            self.assertEqual(receipt["lanes"], tp)
            self.assertEqual(receipt["bytes_per_lane"] * tp, 12288 * 5)
            self.assertEqual(remote, 2 * round(12288 * 5 * 1000 / 50))
            self.assertEqual(local == 0, tp == 1)

    def test_single_stage_no_external_service(self):
        w = self.wire()
        w.frame, w.ports, w.pp = None, [], 1
        local, remote, *_ = w.quote(5, 2)
        self.assertGreater(local, 0)
        self.assertEqual(remote, 0)
        self.assertEqual(w.out.getvalue(), "")

    def test_identical_waves(self):
        w = self.wire()
        a = w.quote(5, 2)
        w.repeat = True
        w.across = False
        b = w.quote(5, 2)
        self.assertEqual(a[:2], b[:2])
        self.assertEqual(len(w.out.getvalue().splitlines()), 3)


class Grant(unittest.TestCase):
    def fixture(self, deadline):
        zero = Time.from_ticks(0)
        x = SimpleNamespace(ids=("r",))
        x.scheduler = SimpleNamespace(span=lambda: (x.ids, {"r": 8}, 4), commit=Mock(), prefix="s")
        x.limit = Time.from_ticks(deadline)
        x.i = 7
        x.wire = SimpleNamespace(
            quote=lambda *args: (1, 2, True, 0, 0), frame=SimpleNamespace(clear_finished=lambda: None)
        )
        x.worker = SimpleNamespace(
            loop=SimpleNamespace(now_s=zero),
            audit_device=lambda: None,
            _progress={"r": {"generated_tokens": 4, "decode_active_s": zero}},
            cell_id="c",
            _on_output=None,
            active_ticks=0,
            steps=SimpleNamespace(count=0),
            counts=Counter(),
            tokens=Counter(),
            _kv_bytes=10,
        )
        x.records = []
        x.record = x.records.append

        def quote(h, seq, cap, budget, wire):
            x.budget = budget
            prices = [7, 9, 10, 6]
            chosen = []
            for p in prices[:cap]:
                budget -= p + wire
                if budget < 0:
                    break
                chosen.append({"device_ps": p, "inside": 0.0})
            return chosen

        x.client = SimpleNamespace(vector=quote)
        return x

    def test_forwarded_exact_step(self):
        for changed in (0, 1, 2, 3, None):
            p = Probe(7, ("r",), [8], 2, 22, {"device_ps": 25})
            q = [9, ("r",), [["decode", 1, 10, 0, 1]], 22]
            if changed is not None:
                q[changed] = [10, ("s",), [["decode", 1, 11, 0, 1]], 23][changed]
                self.assertIsNone(p.take(*q))
            else:
                self.assertEqual(p.take(*q)["device_ps"], 25)
            self.assertIsNone(p.take(9, ("r",), [["decode", 1, 10, 0, 1]], 22))

    def test_forward_tie_is_only_a_price(self):
        x = self.fixture(22 * 10**6)
        x.reuse_probe = True
        x.client.vector = lambda *a: [
            dict(device_ps=7, inside=0.0),
            dict(device_ps=9, inside=0.0, over_budget=True),
        ]
        self.assertEqual(advance(x, Time.from_ticks(0)).ticks, 0)
        x.scheduler.commit.assert_not_called()
        self.assertEqual(x.probe.take(7, ("r",), [["decode", 1, 8, 0, 1]], 0)["device_ps"], 7)

    def test_single_interior_stops_before_tie(self):
        x = self.fixture(22 * 10**6)
        x.reuse_probe = x.interior_step = True
        x.counts = Counter()
        x.client.vector = lambda *a: [
            dict(device_ps=7, inside=0.0),
            dict(device_ps=9, inside=0.0, over_budget=True),
        ]
        self.assertEqual(advance(x, Time.from_ticks(0)).ticks, 10 * 10**6)
        x.scheduler.commit.assert_called_once_with(1, Time.from_ticks(10 * 10**6))
        self.assertEqual(x.counts["interior_step"], 1)
        self.assertEqual(x.probe.take(8, ("r",), [["decode", 1, 9, 0, 1]], 10 * 10**6)["device_ps"], 9)
        y = self.fixture(10 * 10**6)
        y.reuse_probe = y.interior_step = True
        y.client.vector = lambda *a: [dict(device_ps=7, inside=0.0, over_budget=True)]
        self.assertEqual(advance(y, Time.from_ticks(0)).ticks, 0)
        y.scheduler.commit.assert_not_called()

    def test_forward_after_grant(self):
        x = self.fixture(35 * 10**6)
        x.reuse_probe = True
        x.client.vector = lambda *a: [
            dict(device_ps=7, inside=0.0),
            dict(device_ps=9, inside=0.0),
            dict(device_ps=10, inside=0.0, over_budget=True),
        ]
        self.assertEqual(advance(x, Time.from_ticks(0)).ticks, 22 * 10**6)
        self.assertEqual(x.i, 9)
        self.assertEqual(x.probe.take(9, ("r",), [["decode", 1, 10, 0, 1]], 22 * 10**6)["device_ps"], 10)

    def test_strict_tie_no_commit_for_one(self):
        x = self.fixture(22 * 10**6)
        now = Time.from_ticks(0)
        self.assertEqual(advance(x, now), now)
        self.assertEqual(x.budget, 21)
        x.scheduler.commit.assert_not_called()
        self.assertEqual(x.i, 7)
        self.assertEqual(x.worker._progress["r"]["generated_tokens"], 4)

    def test_frame_change_is_also_an_exclusive_boundary(self):
        x = self.fixture(200 * 10**6)
        x.wire.frame.until = Time.from_ticks(22 * 10**6)
        now = Time.from_ticks(0)
        self.assertEqual(advance(x, now), now)
        x.scheduler.commit.assert_not_called()

    def test_middle_output_reserves_all_counts(self):
        x = self.fixture(35 * 10**6)
        x.count_outputs = True
        w = x.worker
        w.group_outputs = True
        w.outputs = []
        w._on_output = w._token_output = Mock()
        end = advance(x, Time.from_ticks(0))
        [event] = w.outputs
        self.assertEqual(event.repetitions, 2)
        self.assertEqual(event.produced_time_s, end)
        self.assertEqual(event.count_request_ids, ["r"])
        w._token_output.assert_not_called()

    def test_only_interior_steps_committed(self):
        x = self.fixture(35 * 10**6)
        end = advance(x, Time.from_ticks(0))
        self.assertEqual(end.ticks, 22 * 10**6)
        x.scheduler.commit.assert_called_once_with(2, end)
        self.assertEqual(x.i, 9)
        self.assertEqual([r["duration"] for r in x.records], [10 * 10**6, 12 * 10**6])
        self.assertEqual([r["rows"][0][2] for r in x.records], [8, 9])
        self.assertEqual(x.worker._progress["r"]["generated_tokens"], 6)

    def test_corrupt_vector_before_commit(self):
        x = self.fixture(20 * 10**6)
        x.client.vector = lambda *a: [{"device_ps": 7}] * 2
        with self.assertRaises(RuntimeError):
            advance(x, Time.from_ticks(0))
        x.scheduler.commit.assert_not_called()

    def test_empty_or_busy_window(self):
        x = self.fixture(50 * 10**6)
        x.scheduler.span = lambda: None
        x.client.vector = Mock()
        advance(x, Time.from_ticks(0))
        x.client.vector.assert_not_called()
        x.scheduler.commit.assert_not_called()


class Sessions(unittest.TestCase):
    def test_distinct_roots_keep_original_placement(self):
        items = [
            ["a", "s", 0, 1, "gw", 4, 1, 3, 0, None],
            ["b", "s", 1, 2, "gw", 4, 1, 3, 0, None],
            ["c", "s", 2, 3, "gw", 32, 8, 3, 4, "b"],
        ]
        base = json.loads(Path(__file__).with_name("base.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.json"
            p.write_text(json.dumps({"trace": items, "anchor": 1, "warm": 0}))
            a, b, c = expand(base, p, 2)["requests"]
        self.assertEqual(a["cell"], b["cell"])
        self.assertNotEqual(a["session_id"], b["session_id"])
        self.assertEqual(c["session_id"], b["session_id"])
        self.assertEqual(c["parent_context_id"], "b")
        self.assertEqual(c["arrival_ns"], 2000000000)


class Residency(unittest.TestCase):
    def setUp(self):
        self.links = {i: SimpleNamespace(block_id=i) for i in range(12)}

        def scan(hashes, n):
            ids = []
            for h in hashes[: n // 16]:
                if h not in self.links:
                    break
                ids.append(self.links[h].block_id)
            return len(ids) * 16, ids

        control = SimpleNamespace(
            pool=SimpleNamespace(enable_caching=True),
            residency=None,
            config=SimpleNamespace(kv_block_size_tokens=16),
            bytes_per_page=512,
            _ready_block=self.links.get,
            resident_pages=scan,
        )
        self.front = Frontier(control, check=True)
        self.hashes = [1, 2, 3]

    def scan(self, token, context="a", done=False):
        self.front.rows["s"] = context, token, self.hashes, done
        self.front.dirty.add("s")
        return self.front.drain()[0]

    def test_append_and_fractional_page(self):
        self.assertEqual(self.scan(40)[3:], (32, 1024))
        self.assertEqual(self.scan(47)[3:], (32, 1024))
        self.assertEqual(self.scan(48)[3:], (48, 1536))
        self.assertEqual(self.front.stats["examined"], 3)
        self.assertEqual(self.front.stats["prefix_pages_skipped"], 4)

    def test_reclaim_and_broken_prefix(self):
        self.scan(48)
        self.front.on_block_evicted(self.links.pop(2))
        self.assertEqual(self.front.drain()[0][3], 16)
        self.assertNotIn(3, self.front.owners)
        self.links[2] = SimpleNamespace(block_id=10)
        self.assertEqual(self.scan(48)[3], 48)
        self.assertEqual(self.front.pages["s"], [1, 10, 3])

    def test_retry_when_tail_not_yet_published(self):
        tail = self.links.pop(3)
        self.assertEqual(self.scan(48)[3], 32)
        self.links[3] = tail
        self.assertEqual(self.scan(48)[3], 48)
        self.assertEqual(self.front.stats["examined"], 4)

    def test_retraction_switch_and_reset(self):
        self.scan(48)
        self.assertEqual(self.scan(16)[3], 16)
        self.hashes = [4, 5]
        self.scan(32, "b")
        self.assertEqual(self.front.pages["s"], [4, 5])
        self.front.reset()
        self.links.clear()
        self.assertEqual(self.front.drain()[0][3], 0)
        self.assertFalse(self.front.owners)
        self.scan(32, "b", True)
        self.assertNotIn("s", self.front.rows)


if __name__ == "__main__":
    unittest.main()
