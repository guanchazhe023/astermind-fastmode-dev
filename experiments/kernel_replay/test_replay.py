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

from .burst import advance
from .fleet import expand
from .residency import Frontier
from .wire import Wire, makespan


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
        w.pp = 2
        w.ports = [tuple((i, i + 8) for i in range(8))]
        w.across = True
        w.cache = {}
        w.pp_budgets = {}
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

    def test_pp_budget_excludes_logits_and_expires_with_frame(self):
        w = self.wire()
        lookup = w.frame.router.route = Mock(side_effect=w.frame.router.route)
        a = w.quote(4, 1)
        b = w.quote(4, 3)
        self.assertEqual(lookup.call_count, 8)
        self.assertEqual(a[1], b[1])
        self.assertNotEqual(a[0], b[0])
        w.quote(5, 1)
        self.assertEqual(lookup.call_count, 16)
        w.frame.state_version.return_value = 2
        w.frame.runtime.capacities["shared"] /= 2
        self.assertEqual(w.quote(4, 1)[1], 2 * a[1])
        self.assertEqual(lookup.call_count, 24)
        w.across = False
        w.quote(4, 1)
        self.assertEqual(lookup.call_count, 32)

    def test_identical_waves(self):
        w = self.wire()
        a = w.quote(5, 2)
        w.repeat = True
        w.across = False
        b = w.quote(5, 2)
        self.assertEqual(a[:2], b[:2])
        self.assertEqual(len(w.out.getvalue().splitlines()), 3)


class FastEntry(unittest.TestCase):
    def test_public_fast_and_legacy_options(self):
        from .parallel_run import fixture, SimulationConfig

        for tp, pp, dp, pd in ((2, 4, 1, False), (1, 1, 8, False), (4, 1, 2, True)):
            cfg = fixture(tp, pp, dp, pd, None)
            cfg.update(compute_mode="fast_mode", fast_backend="unsure", energy={"enabled": False})
            if pd:
                with self.assertRaisesRegex(ValueError, "colocated SP1"):
                    SimulationConfig.model_validate(dict(cfg, fast_backend="explainable"))
            self.assertEqual(SimulationConfig.model_validate(cfg).compute_mode, "fast_mode")
            with self.assertRaisesRegex(ValueError, "fast_approximate_decode"):
                SimulationConfig.model_validate(dict(cfg, fast_approximate_decode=True))


class IntegratedEntry(unittest.TestCase):
    def test_energy_and_layout_guards(self):
        from unittest.mock import patch
        from .integrated import prepare
        from .scenes import scene
        from .parallel_run import SimulationConfig

        cfg = scene(SimpleNamespace(tp=8, pp=1, cells=1, steps=5, workload=None,
            prefix_caching=True, horizon_seconds=20, isl=100, delivery="first_then_rest"))
        self.assertEqual(SimulationConfig.model_validate(cfg).fast_backend, "explainable")
        with tempfile.TemporaryDirectory() as path, patch.dict("os.environ", SYSPRISM_SRC=path):
            for energy in (True, False):
                cfg.update(energy={"enabled": energy}, fast_backend="unsure")
                options = prepare(SimulationConfig.model_validate(cfg), Path(path))
                self.assertEqual(json.loads(Path(options).read_text())["scheduler"],
                                 "native" if energy else "burst")
            cfg["cells"][0]["expert_routing_seed"] = 1
            with self.assertRaisesRegex(ValueError, "unsupported TP8"):
                prepare(SimulationConfig.model_validate(cfg), Path(path))


class WaveReuse(unittest.TestCase):
    def setUp(self):
        from .live import WavePlans
        self.cache = WavePlans()
        self.pool = SimpleNamespace(name="main", ranks=(0, 1, 2, 3), hardware_id="nvidia_h200")
        self.owners = {0: "A", 1: "A", 2: "B", 3: "B"}

    def bind(self, ps, size=48, gbps=900, order=(0, 1, 0), parts=(32, 16)):
        from .live import timed
        traffic = [
            [["all_gather", [0, 1], size, "per_rank_input", None, []]],
            [["send_recv", [0, 2], size, "payload", None, []],
             ["send_recv", [1, 3], size, "payload", None, []]],
            [["all_gatherv", [0, 2], 48, "partitioned", None, list(parts)]],
        ]
        meta = dict(device_ps=ps, traffic=[traffic, list(order)])
        baseline = meta.copy()
        ref = timed(self.pool, baseline, self.owners, gbps)
        plan = self.cache.bind(self.pool, meta, self.owners, gbps)
        self.assertEqual(meta, baseline)
        for tag, call in ref.calls.items():
            current = plan.calls[tag]
            self.assertEqual(current.duration, call.duration)
            self.assertEqual(current.rank, call.rank)
            if call.transfer:
                self.assertEqual(call.transfer.bytes, current.transfer.bytes)
                self.assertEqual(tuple(call.transfer.partition_bytes), tuple(current.transfer.partition_bytes))
        self.assertEqual([(key, list(sorted(deps)), i) for key, deps, i, _ in ref.logical],
                         [(key, deps, i) for key, deps, i, _ in plan.logical])
        return plan

    def test_device_price_is_dynamic_and_barriers_are_shared(self):
        a, b = self.bind(5), self.bind(17)
        self.assertIs(a.logical.indexed, b.logical.indexed)
        self.assertIs(a.calls["wave-1-0"], b.calls["wave-1-0"])
        self.assertEqual(a.logical.service_ticks[0], 5 * 10**6)
        self.assertEqual(b.logical.service_ticks[0], 17 * 10**6)
        self.assertEqual(b.logical.indexed.counts, (0, 1, 1, 1, 2))
        self.assertEqual((self.cache.builds, self.cache.hits), (1, 1))

    def test_transfer_signature_and_placement(self):
        self.bind(7)
        self.bind(7, size=49)
        self.bind(7, size=49, gbps=450)
        self.bind(7, order=(2,))
        self.bind(7, order=(2,), parts=(16, 32))
        self.owners[2] = "A"
        local = self.bind(7, order=(2,), parts=(16, 32))
        self.assertFalse(any(c.transfer for c in local.calls.values()))
        self.assertEqual((self.cache.builds, self.cache.hits), (6, 0))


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

    def test_single_interior_stops_before_tie(self):
        x = self.fixture(22 * 10**6)
        x.interior_step = True
        x.counts = Counter()
        self.assertEqual(advance(x, Time.from_ticks(0)).ticks, 10 * 10**6)
        x.scheduler.commit.assert_called_once_with(1, Time.from_ticks(10 * 10**6))
        self.assertEqual(x.counts["interior_step"], 1)
        self.assertEqual(len(x.records), 1)
        y = self.fixture(10 * 10**6)
        y.interior_step = True
        self.assertEqual(advance(y, Time.from_ticks(0)).ticks, 0)
        y.scheduler.commit.assert_not_called()

    def test_changed_global_grant_discards_all_proposals(self):
        x = self.fixture(100 * 10**6)
        quote = x.client.vector

        def shrink(*args):
            result = quote(*args)
            x.limit = Time.from_ticks(10 * 10**6)
            return result

        x.client.vector = shrink
        now = Time.from_ticks(0)
        self.assertEqual(advance(x, now), now)
        x.scheduler.commit.assert_not_called()
        self.assertEqual((x.i, x.records), (7, []))

    def test_changed_scheduler_does_not_publish_tokens(self):
        x = self.fixture(100 * 10**6)
        x.scheduler.commit.return_value = False
        now = Time.from_ticks(0)
        self.assertEqual(advance(x, now), now)
        self.assertEqual((x.i, x.records), (7, []))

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
