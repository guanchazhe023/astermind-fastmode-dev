"""SysPrism Fast requests must preserve the observable schedule and the full trace API."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from tests.unit.runtime.test_sysprism_detail import batch, runtime
from astermind.engine.clock import Time
from astermind.engine.comm.operator import OperatorEstimate
from astermind.engine.compute import detail_bridge
from astermind.engine.compute.batch_executor import RuntimeBatchExecutor
from astermind.engine.compute.detail_schedule import DetailQueue, RequestPlan
from astermind.engine.compute.request_worker import LocalQueue


def replay(execution, owners, plan, *, fail=False):
    loop = DetailQueue() if isinstance(plan, RequestPlan) else LocalQueue()
    placements = [NS(cell_id="c", gpu_device_id=str(rank), satellite_id=sat,
                     pool_name=pool, rank=rank) for (pool, rank), sat in owners.items()]
    history = []

    def submit(op, done, failed, *, task_id):
        history.append(("send", loop.now_s.ticks, task_id, op.bytes, op.participants))
        def reply():
            if fail:
                failed(RuntimeError("test outage"))
            else:
                done(OperatorEstimate(13, 1, 1, 1, op.bytes))
        loop.schedule(loop.now_s + Time.from_ns(13), 1, "reply", reply)

    executor = RuntimeBatchExecutor("c", loop, NS(submit=submit), placements)
    executor.start_batch("c", "step", plan, execution, lambda at: history.append(("end", at.ticks)),
                         token_count=1, replica_tokens=(1,),
                         on_failure=lambda event: history.append(("failed", loop.now_s.ticks)))
    loop.run_before(Time.from_ticks(1), lambda: False)
    loop.run_before(None, lambda: False)
    return history


class DetailScheduleTests(TestCase):
    def test_public_plan_and_request_plan_match(self):
        execution = runtime(tp=2, pp=2, compute_mode="midlayer")
        bridge = execution.sysprism_detail
        original = detail_bridge._timed_plan
        for layout in ((0, 0, 1, 1), (0, 1, 0, 1), (0, 0, 0, 0)):
            owners = {("main", rank): sat for rank, sat in enumerate(layout)}
            traces = []
            def capture(result, owners, schedule, ctx, request_bridge):
                traces.append(original(result, owners, schedule, ctx))
                return original(result, owners, schedule, ctx, request_bridge)
            with self.subTest(layout=layout), patch.object(detail_bridge, "_timed_plan", capture):
                compact = bridge.predict(execution, batch(1), (14,), owners, request_only=True)
                self.assertIsInstance(compact, RequestPlan, bridge.stats)
                full, = traces
                self.assertTrue(full.calls)
                self.assertEqual(compact.calls, {k:v for k,v in full.calls.items() if v.duration is None})
                for fail in ((False, True) if compact.calls else (False,)):
                    expected = replay(execution, owners, full, fail=fail)
                    self.assertEqual(expected[-1][0], "failed" if fail else "end")
                    self.assertEqual(replay(execution, owners, compact, fail=fail), expected)

    def test_lookahead_observes_internal_kernel_ticks(self):
        from heapq import heappush
        queue = DetailQueue()
        kernel = NS(state={"alive": True}, prices=[7], release=lambda *_: None)
        heappush(queue.events, (3, 3, next(queue.serial), kernel, 0))
        seen = []
        queue.run_before(None, lambda: seen.append(queue.now_s.ticks))
        self.assertEqual(seen, [0, 3])
        self.assertEqual(queue.now_s.ticks, 10)

    def test_queue_grant_and_equal_tick_order(self):
        for queue in (DetailQueue(), LocalQueue()):
            observed = []
            at = Time.from_ticks(10**20 + 1)
            for priority, label in ((3, "a"), (1, "b"), (3, "c")):
                queue.schedule(at, priority, "event", lambda v=label: observed.append(v))
            queue.run_before(at, lambda: False)
            self.assertEqual(observed, [])
            self.assertEqual(queue.next_at, at)
            queue.run_before(None, lambda: bool(observed))
            self.assertEqual(observed, ["b", "a", "c"])
            self.assertIsNone(queue.next_at)
