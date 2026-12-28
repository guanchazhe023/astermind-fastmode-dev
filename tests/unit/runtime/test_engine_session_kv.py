from types import SimpleNamespace
from unittest import TestCase

from astermind.engine.clock import Time
from astermind.engine.state.session_kv import SessionKV
from astermind.engine.cell_migration import NetworkKVMigration
from astermind.engine.timeline import GlobalTimeline


class DirectoryTests(TestCase):
    def setUp(self):
        self.loop = GlobalTimeline()
        self.sends = []
        self.directory = SessionKV(["A", "B"])
        self.directory.observe("A", [("s", "v", 28, 16, 128), ("s2", "u", 128, 128, 1024)], Time())
        self.source, self.target = [SimpleNamespace(
            cell_id=k, storage_signature=("layout",), _kv_bytes=0,
            backend=SimpleNamespace(config=SimpleNamespace(num_kv_blocks=12, kv_block_size_tokens=16,
                                                           kv_bytes_per_token=8)),
            migration_memory_time=lambda *a: 0) for k in ("A", "B")]
        self.spec = SimpleNamespace(source_cell="A", target_cell="B", context_id="v",
                                    session_id="s", id="migration", mode="move")
        self.executor = SimpleNamespace(network=SimpleNamespace(candidate_path=lambda *a: None),
                                        submit_transport=lambda *a: self.sends.append(a))
        self.manager = NetworkKVMigration(self.loop, self.executor, {"A": "a", "B": "b"}, self.directory)

    def start(self):
        record = self.manager.start(self.spec, self.source, self.target, None, on_failure=lambda x: None)
        self.loop.run()
        return record

    def test_no_worker_or_storage_rpc_and_atomic_publication(self):
        record = self.start()
        self.assertEqual(self.directory.view()["B"]["s"]["state"], "receiving")
        self.assertEqual(self.directory.view()["B"]["s"]["resident_prefix_tokens"], 0)
        self.assertEqual(self.sends[0][3], 128)
        self.sends[0][-2]()
        self.assertEqual(record["state"], "writing")
        self.loop.run()
        self.assertEqual(record["state"], "completed")
        result = self.directory.view()
        self.assertEqual(result["A"]["s"]["resident_prefix_tokens"], 0)
        self.assertEqual(result["A"]["s2"]["resident_prefix_tokens"], 128)
        self.assertEqual(result["B"]["s"]["resident_prefix_tokens"], 16)
        req = SimpleNamespace(session_id="s", parent_context_id="v")
        self.assertEqual(self.directory.admission("B", req, {})["ready_prefix_tokens"], 16)
        self.assertEqual(self.directory.admission("A", req, {})["cache_epoch"], 1)
        self.assertFalse(self.directory.pending)

    def test_network_failure_leaves_no_target(self):
        record = self.start()
        self.sends[0][-1](SimpleNamespace(model_dump=lambda: {"reason": "lost"}))
        self.assertEqual(record["state"], "failed")
        self.assertFalse(self.directory.pending)
        self.assertEqual(self.directory.reserved["B"], 0)
        self.assertEqual(self.directory.view()["A"]["s"]["resident_prefix_tokens"], 16)
        self.assertNotIn("s", self.directory.view()["B"])

    def test_capacity_and_eviction_are_checked_again_at_commit(self):
        record = self.start()
        self.directory.observe("A", [("s", "v", 28, 0, 0)], Time(1))
        self.sends[0][-2]()
        self.loop.run()
        self.assertEqual(record["state"], "failed")
        self.assertFalse(self.directory.pending)
        self.assertNotIn("s", self.directory.view()["B"])

    def test_only_missing_prefix_is_sent(self):
        self.directory.observe("B", [("s", "v", 16, 16, 128)], Time())
        self.spec.mode = "copy"
        record = self.start()
        self.assertEqual(record["state"], "completed")
        self.assertEqual(record["bytes"], 0)
        self.assertFalse(self.sends)

    def test_no_space(self):
        self.target._kv_bytes = 11 * 128
        self.assertEqual(self.start()["state"], "capacity_blocked")
        self.assertFalse(self.directory.pending)
        self.assertFalse(self.sends)

    def test_evicted_pages_update_only_the_affected_session(self):
        from astermind.engine.compute.session_residency import SessionResidency
        pages = {"a": [1, 2], "b": [3, 4]}
        def lookup(sid, computed):
            return len(pages[sid])*16, list(pages[sid])
        control = SimpleNamespace(pool=SimpleNamespace(), resident_pages=lookup, bytes_per_page=128,
                                  histories={}, scheduler=SimpleNamespace(requests={}))
        observer = SessionResidency(control)
        for sid in pages:
            control.histories[sid] = {"session_id": sid, "context_id": "v"}
            control.scheduler.requests[sid] = SimpleNamespace(num_computed_tokens=32, block_hashes=sid)
        observer.completed(SimpleNamespace(generated_tokens=pages, finished_request_ids=pages))
        self.assertEqual(len(observer.drain()), 2)
        pages["a"].pop()
        control.pool.metrics_collector.on_block_evicted(SimpleNamespace(block_id=2))
        self.assertEqual(observer.drain(), [("a", "v", 32, 16, 128)])
        self.assertFalse(observer.drain())
