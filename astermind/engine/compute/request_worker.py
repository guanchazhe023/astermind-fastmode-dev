"""Private execution of a native Cell up to its next external dependency."""
from collections import Counter, deque
from dataclasses import replace
import heapq
from itertools import count
from types import SimpleNamespace

from astermind.engine.clock import Time
from src.serving.request_gen.request_stream import RequestSpec

from .batch_executor import RuntimeBatchExecutor
from .cell_compute import TimedPlan
from .cell_lookahead import PrivatePrefix, add_communication, communication_counts
from .offline.summary import count_step
from .serving import ServingScheduler


class LocalQueue:
    """Same integer clock and tie order as Engine, with no event log or IPC."""
    def __init__(self):
        self.now_s = Time()
        self.events = []
        self.serial = count()
        self._at = self._callback = None

    @property
    def next_at(self):
        return self.events[0][0] if self.events else self._at

    def schedule(self, at, priority, kind, callback, **fields):
        if at < self.now_s:
            raise RuntimeError("Cell callback scheduled in the past")
        # A depth-one Cell normally has one pending completion. Materialize
        # the heap only when events overlap, in original insertion order.
        if not self.events:
            if self._at is None:
                self._at, self._priority, self._callback = at, priority, callback
                return
            self.events.append((self._at, self._priority, next(self.serial), self._callback))
            self._at = self._callback = None
        heapq.heappush(self.events, (at, priority, next(self.serial), callback))

    def run_before(self, limit, pause):
        while self._at is not None or self.events:
            at = self._at if self._at is not None else self.events[0][0]
            if (limit is not None and at >= limit) or (pause() and at > self.now_s):
                break
            if self._at is not None:
                callback = self._callback
                self._at = self._callback = None
            else:
                _, _, _, callback = heapq.heappop(self.events)
            self.now_s = at
            callback()


class LocalCommunication:
    """Private GPU transfers retain latency. Only ISLs require Engine service."""
    def __init__(self, net, loop):
        self.net, self.loop = net, loop
        self.network, self.policy = net.network, net.policy
        self.tasks = {}
        self.releases = []

    def submit(self, op, done, failed, *, task_id):
        if not self.net.external(op):
            raise ValueError("same-satellite communication belongs to the Uni3Sim timeline")
        if hasattr(self, "private"):
            return self.private.submit(op, done, failed, task_id)
        self.tasks[task_id] = done, failed
        self.releases.append((self.loop.now_s, task_id, op))

    def cancel(self, identity):
        if hasattr(self, "private"):
            if identity in self.private.runtime.tasks:
                self.private.runtime.cancel(identity)
            return
        self.tasks.pop(identity, None)

    def resume(self, identity, result, error):
        pair = self.tasks.pop(identity, None)
        if pair is not None:
            done, failed = pair
            if error is None:
                done(result)
            else:
                failed(error)


class LocalBackend:
    """In-process equivalent of the DP1 scheduler commands."""
    config = SimpleNamespace(pool_name="main", scheduler_pipeline_depth=1,
                             is_prefill_only=False, is_decode_only=False)

    def __init__(self, control, compute):
        self.control, self.compute = control, compute
        self.plan = getattr(control, "plan_local_step", control.plan_step)
        self.read_kv_bytes = getattr(control, "local_kv_bytes", None)
        self.batch_reuse = None
        self.decode_rows = None
        self.project_decode = None
        self.commit_private = None
        graphs = getattr(compute, "table_graphs", None)
        if graphs is not None:
            from .table_decode import DecodeRows
            self.decode_rows = DecodeRows.create(control, graphs)
            if self.decode_rows is not None:
                control._decode_rows = self.decode_rows
                self.project_decode = graphs.project_decode

    def plan_cell_batch(self, now):
        while True:
            step = self.plan(now)
            if self.decode_rows is None:
                break
            if self.decode_rows.boundary_plan is not None:
                bound, self.decode_rows.boundary_plan = self.decode_rows.boundary_plan, None
                return step, bound
            if self.decode_rows.pages is None:
                self.decode_rows.observe(step)
                break
            if step is None:
                break
            if (self.commit_private is not None and self.batch_reuse is None
                    and self.decode_rows.current is step and len(step.schedule.requests) > 1):
                # Prices still come from this decision's exact routing draws.
                # If the path is not ordered, hand the issued plan directly
                # to the ordinary executor without a second prediction.
                bound = self.project_decode(step.schedule, multiple=True)
                if bound is None:
                    break
                if not isinstance(bound, TimedPlan) or not bound.native.get("ordered_path"):
                    return step, bound
            else:
                bound = self.project_decode(step.schedule)
            if bound is None:
                break
            if self.commit_private is None:
                return step, bound
            now = self.commit_private(step, bound)
            if now is False:
                return step, bound
        if self.batch_reuse is not None:
            cached = self.batch_reuse.lookup(step, now)
            if cached is not None:
                return step, cached
        return (step, self.compute.predict(step)) if step is not None else (None, None)

    def complete_step(self, step, end):
        if self.decode_rows is not None and self.decode_rows.current is step:
            self.decode_rows.complete(step)
            return
        self.control.complete_step(step, end, execute_model=False,
                                   execute_transfers=False, sample_tokens=False)
        if self.batch_reuse is not None:
            self.batch_reuse.completed(step, end)

    def has_work(self):
        return self.control.has_work()

    def close(self):
        # The enclosing command server owns the native process lifetime.
        pass


class RequestWorker(ServingScheduler):
    """Run the existing scheduler, KV accounting and executors inside vLLM."""
    def __init__(self, control, compute, options, audit_device):
        self.audit_device = audit_device
        if getattr(compute, "table_graphs", None) is not None:
            # This is the simulator's request adapter, not the vLLM scheduler.
            from src.serving.backend.vllm import _NativeVLLMControlPlane
            if isinstance(control, _NativeVLLMControlPlane):
                from .table_pages import changed_runs, compile_cache_charge
                control._bind_table_charges(compile_cache_charge)
                control._table_block_checks = True
                control._table_changed_runs = changed_runs
        net = compute.network
        net.request_mode = True
        self.sysprism = getattr(compute.execution, "sysprism_detail", None) is not None
        if self.sysprism and compute.config.compute_mode == "midlayer":
            from .detail_schedule import DetailQueue
            loop = DetailQueue()
        else:
            loop = LocalQueue()
        self.transport = LocalCommunication(net, loop)
        self.transport.relay = None
        executor = RuntimeBatchExecutor(net.cell_id, loop, self.transport, net.placements,
                                        on_batch_complete=self._batch)
        self.fast_plans = getattr(compute.execution, "fast_plans", None)
        self.group_outputs = self.fast_plans is not None and options.get("group_outputs", False)
        executor.fast_summary = self.fast_plans is not None
        self.reported_stats = Counter()
        self.defer_performance_stats = executor.fast_summary or executor.table_summary
        # This private worker has exactly one DP replica and immutable placement.
        executor.local_programs = (executor.fast_summary
                                   and len({p.satellite_id for p in net.placements}) == 1)
        if options.get("private_isl"):
            from .fast_mode.cell_isl import CellISL
            self.transport.private = CellISL(
                loop, net.policy, options.get("cell_horizon"),
                latency_tolerance=options.get("isl_latency_tolerance", 0.01))
            self.transport.network = self.transport.private
            graphs = getattr(compute, "table_graphs", None)
            if graphs is not None and graphs.execution.kernel_lut.isolated_isl is None:
                graphs.compact = True
                graphs.attach_frame(self.transport.private, executor)
                executor.table_summary = True
        elif executor.fast_summary and not executor.local_programs:
            from .fast_mode.relay import CellTransfers
            from .fast_mode.grants import CellGrants
            self.transport.transfers = CellTransfers()
            self.transport.grants = CellGrants()
        executor.records = deque(maxlen=0)
        executor.input_distributions = deque(maxlen=0)
        backend = LocalBackend(control, compute)
        if options.get("stable_decode", False) and backend.decode_rows is not None:
            from .table_stable import StableSchedule
            backend.decode_rows.stable = StableSchedule.create(
                backend.decode_rows, burst=options.get("decode_burst", False))
        window = options.get("decode_reuse_window", 0)
        prefill = options.get("prefill_reuse", False)
        private = getattr(self.transport, "private", None)
        table = options.get("decode_table", False)
        if ((window > 1 or table or prefill) and self.fast_plans is not None
                and (executor.local_programs or private is not None)
                and compute.config.data_parallel_size == 1 and not compute.config.enable_expert_parallel
                and self.fast_plans.programs.enabled):
            from .fast_mode.batch_reuse import BatchReuse
            routed = bool(getattr(compute.execution.model, "num_experts", 0))
            backend.batch_reuse = BatchReuse(
                window, private, self.fast_plans.stats, prefill=prefill, table=table,
                batch_width=options.get("batch_width", 4), kv_width=options.get("kv_width", 512),
                wide=options.get("wide_batch_reuse", False), routed=routed)
        super().__init__(net.cell_id, loop, backend, compute.execution,
                         self._finish_request, max_model_len=options["max_model_len"],
                         on_output=self._token_output if options.get("stream_outputs", False) else None,
                         storage_enabled=options["storage"], compact_session_storage=True,
                         hybrid_kv_capacity=options["capacity"], batch_executor=executor,
                         on_failure=self._failure)
        self.cell_worker = backend
        self.detail_config = compute.config
        self._native_fast_plan = True
        self.steps = SimpleNamespace(count=0, native_step=self._step)
        self.on_native_step = None
        self.on_first_execution = self._started
        if self.group_outputs:
            enter = getattr(control, "begin_fast_prediction", None)
            if enter is not None:
                enter()

        import os
        replay = os.getenv("ASTERMIND_SYSPRISM_REPLAY")
        if replay:
            from experiments.kernel_replay.worker import install
            install(self, replay)

    def storage_rpc(self, name, *args):
        return getattr(self.backend.control, name)(*args)

    def _record_load(self):
        if self.storage_enabled and not self._closed:
            if self.backend.read_kv_bytes is not None:
                # The private worker reports only bytes and peak. ServingScheduler
                # already tracks arrivals, scheduled rows, preemptions and exits.
                # Explicit storage queries still read the full native queue.
                self._kv_bytes = self.backend.read_kv_bytes()
            else:
                state = self.storage_rpc("storage_snapshot", True)
                self._kv_bytes = state["referenced_bytes"]
                self._sync_waiting(state["waiting_request_ids"])
        self.peak = max(self.peak, self._kv_bytes)
        self.counts["load_samples"] += 1

    def _batch(self, record):
        if record.get("status") != "failed":
            self.counts["batches"] += 1
            fast = self.batch_executor.fast_summary or self.sysprism
            self.counts["fast" if fast else "detail"] += 1

    def _step(self, step):
        self.audit_device()
        if hasattr(self.transport, "private"):
            self.transport.private.clear_finished()
        count_step(step, self.tokens, self.hits, self.content, self.counts)
        if self.on_native_step is not None:
            self.on_native_step(step)

    def _started(self, rid, start):
        self.starts.append((rid, start))

    def _finish_request(self, completion):
        self.completed.append(completion)

    def _token_output(self, output):
        # Buffer the exact production tick across private steps. The Engine
        # replays network submissions in order before advancing its clock.
        if self.group_outputs and output.token_start:
            # first_then_rest sends no middle token over the network. Keep
            # request IDs so the Engine can still reject stale attempts.
            last = self.outputs[-1] if self.outputs else None
            if (getattr(last, "count_request_ids", None) is not None
                    and last.produced_time_s == output.produced_time_s):
                last.count_request_ids.append(output.request_id)
            else:
                self.outputs.append(SimpleNamespace(produced_time_s=output.produced_time_s,
                                                    token_start=output.token_start,
                                                    count_request_ids=[output.request_id]))
            return
        self.outputs.append(output)

    def _failure(self, failure):
        self.failures.append(failure)

    def _start_planned_step(self, step, plan):
        """Keep a priced Decode crossing a grant in the same local queue.

        A stable nonterminal decision has no distribution, submission or
        completion listener to notify. Its KV changes belong to dispatch,
        while feedback and counters belong to the event at priority one.
        Keep the real step visible to progress queries and new admissions.
        """
        backend = self.backend
        executor = self.batch_executor
        if (backend.commit_private is None or backend.batch_reuse is not None
                or backend.decode_rows is None or backend.decode_rows.current is not step
                or self._waiting or not executor.table_summary or executor.records.maxlen != 0
                or self._migration_pause is not None or self._pool_failure
                or self.on_native_step is not None or self.steps.native_step != self._step
                or executor._on_batch_complete != self._batch or executor._active
                or executor._on_batch_boundary is not None or self._on_output is not None
                or self.loop.next_at is not None or self._pause()
                or not isinstance(plan, TimedPlan) or not plan.native
                or not plan.native.get("ordered_path")):
            return super()._start_planned_step(step, plan)
        # DecodeRows.current exists only for synchronous, nonterminal,
        # one-token rows with no preemption or prefix hit.
        for row in step.schedule.requests:
            if not self._progress[row.request_id]["generated_tokens"]:
                return super()._start_planned_step(step, plan)
        now = self.loop.now_s
        self._inflight = step, now
        if step.kv_cache_events:
            self._apply_kv(step, releasing=False)
        self._record_load()
        executor._active.add(step.schedule.pool_name)
        self.loop.schedule(now + plan.native["duration"], 1, "batch:complete",
                           self._finish_ordered_step, owner_id=self.cell_id)

    def _finish_ordered_step(self):
        # No clock change or priority change at the grant. The ordinary
        # path still owns interruptions including newly queued requests.
        executor = self.batch_executor
        executor._active.remove(self.backend.decode_rows.pool)
        end = self.loop.now_s
        if (self._pool_failure or self._closed or self._waiting or self._migration_pause is not None
                or self._dispatch_pending or self.on_native_step is not None
                or self.backend.commit_private is None):
            self._complete_step(end)
        else:
            step, start = self._inflight
            self._finish_decode(step, end - start, end)
            self._inflight = None
            self._record_load()
            self.backend.decode_rows.stats["ordered_boundary_steps"] += 1
        self.counts["batches"] += 1
        self.counts["detail"] += 1
        self._continue_batch()

    def _finish_decode(self, step, duration, end):
        self.active_ticks += duration.ticks
        for row in step.schedule.requests:
            self._progress[row.request_id]["decode_active_s"] += duration
        self.backend.decode_rows.complete(step)
        self.steps.count += 1
        self.steps.native_step(step)
        for row in step.schedule.requests:
            progress = self._progress[row.request_id]
            progress["generated_tokens"] += 1
            progress["last_token_s"] = end

    def _commit_private(self, step, plan):
        """Retire one real, ordered decode within an exclusive time grant.

        The native scheduler has already issued this step, and the same
        output update runs here as on callback completion. No event can
        observe an intermediate state. Any tie keeps the ordinary callback.
        """
        loop = self.loop
        if (self.backend.decode_rows.current is not step or loop.next_at is not None
                or self._inflight is not None or self._pause() or self._dispatch_pending
                or self._migration_pause is not None or self._closed or self._pool_failure
                or not plan.native.get("ordered_path")):
            return False
        duration = plan.native["duration"]
        end_ticks = loop.now_s.ticks + duration.ticks
        if self._grant_limit is not None and end_ticks >= self._grant_limit.ticks:
            return False
        rows = step.schedule.requests
        for row in rows:
            if row.request_id in self._waiting or not self._progress[row.request_id]["generated_tokens"]:
                return False
        if step.kv_cache_events:
            self._apply_kv(step, releasing=False)
        self.peak = max(self.peak, self._kv_bytes)
        self.counts["load_samples"] += 2
        loop.now_s = Time.from_ticks(end_ticks)
        self.counts["batches"] += 1
        self.counts["detail"] += 1
        self._finish_decode(step, duration, loop.now_s)
        self.backend.decode_rows.stats["direct_table_steps"] += 1
        if (self.backend.batch_reuse is None and not self._waiting
                and self._kv_capacity is not None and self.steps.native_step == self._step):
            self.backend.decode_rows.continuation = (self._run_ready if len(rows) == 1
                                                     else self._run_group)
        return loop.now_s

    def _run_ready(self, rows, rid, request):
        from .table_retire import run_ready
        return run_ready(self, rows, rid, request, prepare_boundary=True)

    def _run_group(self, rows, computed):
        from .table_retire import run_group
        return run_group(self, rows, computed)

    def _continue_batch(self):
        # Leave the next plan open to admissions at the same completion tick.
        if not self.completed and not self.failures:
            # A grant often starts by retiring a batch issued in the previous
            # grant. The new one need not reconstruct a warm-up step when the
            # same native queue and page mirrors survived that boundary.
            rows = self.backend.decode_rows
            if (rows is not None and rows.pages and self.backend.commit_private is not None
                    and self.backend.batch_reuse is None and not self._waiting
                    and self._kv_capacity is not None and self.steps.native_step == self._step
                    and not self._dispatch_pending and self._inflight is None
                    and self._migration_pause is None and not self._closed
                    and not self._pool_failure and self.loop.next_at is None):
                rows.continuation = self._run_ready if len(rows.seed) == 1 else self._run_group
            super()._continue_batch()

    def _pause(self):
        return self.completed or self.failures or self.transport.releases or self.transport.relay

    def _admit(self, request, history):
        rid = request.request_id
        native = RequestSpec(request.cell_ready_time_s, rid, request.input_tokens,
                             request.output_tokens, request.prefix_hit_tokens)
        control = self.backend.control
        if history is not None:
            control.prepare_history(rid, history)
        control.add_request(native)
        # The Engine owns the cross-Cell session tip. Native KV sees the full history.
        if (request.session_id is not None or request.context_id is not None
                or request.parent_context_id is not None):
            request = replace(request, session_id=None, context_id=None, parent_context_id=None)
        self._register_request(request)
        self._record_load()

    _prefix = None

    def _begin_grant(self, now):
        self.starts, self.completed, self.failures = [], [], []
        self.outputs = []
        self.transport.releases = []
        self.transport.relay = None
        self.counts, self.tokens, self.hits, self.content = (Counter() for _ in range(4))
        self.peak = self._kv_bytes
        self.loop.now_s = now

    def prepare_next(self, previous, until, pending):
        """Overlap another Cell's work without publishing a future result."""
        if hasattr(self, "kernel_replay"):
            # The experimental grant path owns its own strict lookahead.
            return
        wake = self.loop.next_at
        if (self._prefix is not None or self._inflight is None or self._closed
                or wake is None or wake >= until or previous["next_at"] != wake
                or self._pause() or hasattr(self.transport, "grants")):
            return
        private = getattr(self.transport, "private", None)
        if private is not None:
            for deadline in (private.until, private.end):
                if deadline is not None and deadline < until:
                    until = deadline
        if wake >= until or pending():
            return
        self._prefix = PrivatePrefix(previous, private)
        self._begin_grant(wake)
        self._prefix.run(self, until, private, pending)

    def advance(self, now, limit, arrivals, replies):
        loop = self.loop
        private = getattr(self.transport, "private", None)
        prefix = self._prefix
        if prefix is not None:
            packet = prefix.take(now, limit, arrivals, replies)
            if packet is not None:
                return packet
            self._prefix = None
            self.counts["lookahead_prefixes"] += 1
            self.counts["lookahead_batches"] += self.counts["batches"]
        else:
            next_at = loop.next_at
            if now < loop.now_s or (next_at is not None and next_at < now):
                raise RuntimeError("Cell advanced past an external dependency")
            self._begin_grant(now)
        if private is not None:
            if hasattr(replies, "frame"):
                private.refresh(replies.frame)
                replies = replies.replies
                self.counts["cell_isl_frames"] += 1
            if private.until is not None and (limit is None or private.until < limit):
                limit = private.until
            before = prefix.before if prefix is not None else communication_counts(private)
        for request, history in arrivals:
            try:
                self._admit(request, history)
            except (ValueError, RuntimeError) as error:
                self._failure(dict(cell_id=self.cell_id, request_id=request.request_id,
                                   time_s=now, reason=str(error)))
        grants = getattr(self.transport, "grants", None)
        if grants is not None:
            replies = grants.begin(self, replies)
        for reply in replies:
            self.transport.resume(*reply)
        if prefix is None and self._inflight is None and not self._closed and self.backend.has_work():
            self._request_dispatch()
        if (self.backend.decode_rows is not None and self.batch_executor.table_summary
                and not self.storage_enabled and self._on_output is None
                and self.batch_executor._on_batch_boundary is None and not self.fast_plans):
            self._grant_limit = limit
            self.backend.commit_private = self._commit_private
        if hasattr(self, "kernel_replay"):
            self.kernel_replay.limit = limit
        try:
            loop.run_before(limit, self._pause)
        finally:
            self.backend.commit_private = None
            if self.backend.decode_rows is not None:
                self.backend.decode_rows.continuation = None
        wake = loop.next_at
        if private is not None:
            if private.runtime.tasks:
                for deadline in (private.until, private.end):
                    if deadline is not None and (wake is None or deadline < wake):
                        wake = deadline
                if private.end is not None and now >= private.end:
                    for task in tuple(private.runtime.tasks):
                        if task in private.runtime.tasks:
                            private.runtime.cancel(task, "communication deadline exceeded")
                    wake = loop.next_at
            add_communication(self.counts, before, communication_counts(private))
            if getattr(private, "input_hits", 0):
                self.counts["cell_isl_input_reuses"] += private.input_hits
                private.input_hits = 0
        if self.fast_plans is not None:
            # Only this RPC boundary exposes counters to the Engine.
            stats = self.fast_plans.stats
            for key, value in stats.items():
                delta = value - self.reported_stats[key]
                if delta:
                    self.counts["fast_" + key] = delta
                    if key in ("decode_reuse_isl_operators", "prefill_reuse_isl_operators",
                               "mixed_reuse_isl_operators"):
                        self.counts["cell_isl_logical_operators"] += delta
                    self.reported_stats[key] = value
            # The execution profile is cumulative. Intermediate ISL
            # handshakes need current load and deltas, not a profile copy.
            if self.completed or self.failures or not self.transport.relay:
                self.worker_stats = self.execution.performance_stats()
            else:
                self.worker_stats = None
        if self.batch_executor.table_summary and self.worker_stats is None:
            self.worker_stats = self.execution.performance_stats()
        templates = getattr(self.execution, "kernelplan_templates", None)
        if templates is not None:
            for key, value in templates.stats.items():
                delta = value - self.reported_stats[key]
                if delta:
                    self.counts["kernelplan_" + key] = delta
                    self.reported_stats[key] = value
        observer = getattr(self.backend.control, "residency", None)
        return dict(at=loop.now_s, active_ticks=self.active_ticks,
                    active_since=self._inflight[1].ticks if self._inflight is not None else None,
                    sessions=observer.drain() if observer else (),
                    starts=self.starts, completed=self.completed, failures=self.failures,
                    outputs=self.outputs, worker_stats=self.worker_stats,
                    receipts=grants.receipts if grants is not None else (),
                    releases=self.transport.releases, relay=self.transport.relay, next_at=wake,
                    counts=self.counts, tokens=self.tokens, hits=self.hits, content=self.content,
                    peak=self.peak, kv=self._kv_bytes, blocked=self._blocked)

