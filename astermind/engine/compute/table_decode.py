"""Length-only single-depth adapter for the native vLLM scheduler.

The Scheduler still makes every decision. A stable running set lets us
project that decision directly to a step. The general adapter consumes the
*same* decision on preemption or any other non-ordinary output.
"""
from src.serving.schedule.schedule_step import BackendStep, ScheduleStep
from src.serving.kv_cache.kv_cache_events import KVCacheAction, KVCacheEvent
from .native_cell_storage import _single_decode


class PageWindow:
    """Mirror only the mutable ends of one pinned, synchronous page list.

    No prefix sharing or copy-on-write is eligible here. FullAttention
    appends. SlidingWindow can additionally null the oldest live prefix.
    In either case the actual manager lists, not a predicted block size,
    determine which slots changed. A preemption consumes the saved old IDs.
    """
    __slots__ = ("live", "ids", "members", "null", "first", "width", "size", "sliding")

    def __init__(self, live, ids, null, geometry, sliding):
        self.live = live
        self.ids = list(ids)
        self.members = set(ids)
        self.members.discard(null)
        self.null = null
        self.first = len(ids) - len(self.members)
        self.width, self.size = geometry
        self.sliding = sliding
        if (len(live) != len(ids) or any(v != null for v in ids[:self.first])
                or tuple(p.block_id for p in live) != ids):
            raise RuntimeError("incompatible KV manager snapshot")

    def update(self, rid, live, releases, allocations):
        """Return the net bytes, optionally recording the complete page events."""
        if self.live is not live:
            raise RuntimeError("native KV list replaced without a preemption")
        start, end = self.first, len(self.ids)
        if len(live) < end:
            raise RuntimeError("native KV slots removed without a preemption")
        stop = start
        if self.sliding:
            while stop < end and live[stop].block_id == self.null:
                stop += 1
        if stop == start and len(live) == end:
            return 0
        if releases is None and stop <= start + 1 and len(live) <= end + 1:
            # Ordinary Decode can retire and reuse the same page in one
            # native operation. Only the new tail and old head can differ.
            delta = 0
            if stop > start:
                self.members.remove(self.ids[start])
                self.ids[start] = self.null
                self.first = stop
                delta = -self.size
            if len(live) > end:
                block = live[end].block_id
                if type(block) is not int or block == self.null or block in self.members:
                    raise RuntimeError("invalid native KV allocation")
                self.ids.append(block)
                self.members.add(block)
                delta += self.size
            return delta
        # Some compressed managers evict an entire run in one step.
        # Slots recycled at the tail are retained in the original physical
        # set difference, even if their logical positions have changed.
        delta = (len(live) - end - (stop - start)) * self.size
        removed = ()
        if stop > start:
            removed = self.ids[start:stop]
            self.first = stop
            self.ids[start:stop] = [self.null] * (stop - start)
            self.members.difference_update(removed)
        for j in range(end, len(live)):
            new = live[j].block_id
            if type(new) is not int or new == self.null or new in self.members:
                raise RuntimeError("invalid native KV allocation")
            self.ids.append(new)
            self.members.add(new)
        if releases is None:
            # Account for reused blocks by cancellation. Both sides have
            # the same physical page size within this manager.
            return delta
        added = self.ids[end:]
        if removed:
            self._events(rid, releases, KVCacheAction.RELEASE, start, removed, added)
        if added:
            self._events(rid, allocations, KVCacheAction.ALLOCATE, end, added, removed)
        return delta

    def _events(self, rid, target, action, first, ids, retained):
        run = None
        for j, block in enumerate(ids, first):
            if block not in retained:
                if run is None:
                    run = j
            elif run is not None:
                target.append(KVCacheEvent(rid, action, "hbm", run*self.width,
                                           j*self.width, (j-run)*self.size))
                run = None
        if run is not None:
            end = first+len(ids)
            target.append(KVCacheEvent(rid, action, "hbm", run*self.width,
                                       end*self.width, (end-run)*self.size))


class DecodeRows:
    def __init__(self, control, stats):
        self.control = control
        self.stats = stats
        self.pages = None
        self.seed = None
        self.current = None
        self.template = None
        self.continuation = None
        self.boundary_plan = None
        from vllm.v1.outputs import ModelRunnerOutput
        self.runner = ModelRunnerOutput
        self.pool = control.config.pool_name
        self.prefix = self.pool + ":vllm:"
        self.layout = control.attention_kv_layout
        self.sliding = control._sliding_cache_groups
        self.host_state = control.scheduler_config.pipeline_parallel_size == 1
        self.dummy = control.scheduler_config.dummy_token_id
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
        manager = control.scheduler.kv_cache_manager
        groups = manager.coordinator.single_type_managers
        self.reserved = None
        self.block_maps = None
        if (len(groups) == len(self.sliding) == len(control._kv_group_geometry)
                and all(type(g) is (SlidingWindowManager if slide else FullAttentionManager)
                        for g, slide in zip(groups, self.sliding))):
            self.block_maps = tuple(g.req_to_blocks for g in groups)
            self.null_id = manager.block_pool.null_block.block_id
            from .table_pages import ReservedSlots
            self.reserved = ReservedSlots.create(control.scheduler, self.sliding)

    @classmethod
    def create(cls, control, graphs):
        from src.serving.backend.vllm import _NativeVLLMControlPlane
        if type(control) is not _NativeVLLMControlPlane:
            return None
        from .runtime import VLLMSchedulerConfig
        cfg = control.scheduler_config
        if cfg.max_model_len is None or cfg.dummy_token_id != VLLMSchedulerConfig.dummy_token_id:
            return None
        if (cfg.scheduler_version != "0.30.0" or cfg.async_scheduling
                or cfg.mtp_num_speculative_tokens or cfg.enable_prefix_caching
                or cfg.prefix_cache_mode != "trace" or cfg.simple_cpu_offload_bytes_per_rank is not None
                or cfg.async_terminal_guard_source is not None or cfg.emit_glm_mtp_source_inputs
                or cfg.dspark_source_inputs_by_step is not None or cfg.mtp_acceptance_replay is not None
                or control.scheduler_host_profile or control.engine_core_host_round_profile
                or control.config.pool_name != "main"):
            return None
        return cls(control, graphs.stats)

    def observe(self, step):
        # The first decision of each running set supplies the actual native
        # embedding contract. Explicit transcripts and model-specific source
        # inputs must go through the full builder on every step.
        self.template = self.pages = self.seed = None
        if (step is None or step.finished_request_ids or step.schedule.preempted_request_ids
                or step.model_source_inputs is not None or not step.schedule.requests
                or step.embedding_token_source not in (None, "vllm_length_only_simulation")):
            return
        c = self.control
        ids = tuple(row.request_id for row in step.schedule.requests)
        for rid in ids:
            spec = c._requests[rid]
            if (spec.prompt_token_ids is not None or spec.output_token_ids is not None
                    or spec.prefix_hit_tokens or not step.generated_tokens.get(rid)):
                return
        self.embedding = (self.dummy,) * len(ids) if step.embedding_token_ids is not None else None
        self.seed = ids
        self.index = {rid: i for i, rid in enumerate(ids)}

    def _fallback(self, native, computed, before):
        # Consume this exact decision once, including empty preemptions.
        ids = self.seed
        self.stats["decode_decision_fallbacks"] += 1
        self.seed = self.pages = None
        if self.block_maps:
            before = {rid: tuple(tuple(w.ids) for w in group) for rid, group in before.items()}
        return self.control._normalize_decision(
            native, ids, dict.fromkeys(ids, "RUNNING"), computed, before,
            dict.fromkeys(ids, ()), dict.fromkeys(ids, 0), [], ())

    def plan(self):
        """NotImplemented means unissued. An issued empty step returns None."""
        c = self.control
        resume, self.continuation = self.continuation, None
        sched = c.scheduler
        ids = self.seed
        if (not ids or c._pending or sched.waiting or c._deferred_requests
                or len(sched.running) != len(ids) or len(sched.requests) != len(ids)
                or c._service_measurement_samples is not None or c._unpublished_empty_preemptions):
            return NotImplemented
        if resume is not None and self.block_maps and self.pages and len(ids) == 1:
            interrupted = resume(self, ids[0], sched.running[0])
            if interrupted is not None:
                native, history = interrupted
                return self._fallback(native, {ids[0]: history}, self.pages)
            if self.boundary_plan is not None:
                return self.current
        computed = {}
        for rid, r in zip(ids, sched.running):
            n = r.num_computed_tokens
            if (r.request_id != rid or type(n) is not int or r.status.name != "RUNNING"
                    or n != c._computed_high_watermark[rid] or n < c._requests[rid].input_tokens
                    or r.num_tokens != n + 1 or r.num_output_placeholders or r.spec_token_ids
                    or len(r.output_token_ids) + 1 >= c._requests[rid].output_tokens
                    or c._prefix_replay_active[rid] or n+1 >= c.scheduler_config.max_model_len):
                return NotImplemented
            computed[rid] = n
        before = self.pages
        if before is None:
            before = {rid: c._block_ids(rid) for rid in ids}
            if self.block_maps:
                before = {rid: tuple(PageWindow(m[rid], blocks, self.null_id, size, slide)
                              for m, blocks, size, slide in zip(self.block_maps, group,
                                  c._kv_group_geometry, self.sliding, strict=True))
                          for rid, group in before.items()}
        if (resume is not None and len(ids) > 1 and self.block_maps and self.pages
                and self.current is None):
            return resume(self, computed)
        return self.issue_step(computed, before)

    def issue_step(self, computed, before):
        native, resident, changes = self.issue(computed, before)
        if resident is None:
            return self._fallback(native, computed, before)
        return self.materialize(native, computed, before, resident, changes)

    def issue(self, computed, before, deadlines=None):
        """Issue exactly once. A divergent decision keeps the old page mirrors."""
        ids = self.seed
        sched = self.control.scheduler
        resident = ()
        changes = None
        if len(ids) > 1 and self.reserved is not None:
            view = self.reserved
            subsets = view.subsets
            native = view.issue_batch(sched, computed, before, self.block_maps, deadlines)
            resident = view.resident
            changes = view.changes
            if resident:
                self.stats["resident_slot_steps"] += len(resident)
            if subsets != view.subsets:
                self.stats["projected_slot_steps"] += view.subsets - subsets
        else:
            native = sched.schedule()
        # No calls to schedule() are allowed below this line.
        cached = native.scheduled_cached_reqs
        if (native.preempted_req_ids or native.scheduled_new_reqs or native.scheduled_spec_decode_tokens
                or native.scheduled_encoder_inputs or tuple(native.num_scheduled_tokens) != ids
                or tuple(cached.req_ids) != ids or cached.resumed_req_ids
                or native.total_num_scheduled_tokens != len(ids)
                or any(type(n) is not int or n != 1 for n in native.num_scheduled_tokens.values())
                or any(sched.requests[rid].num_computed_tokens != n + 1
                       or sched.requests[rid].status.name != "RUNNING" for rid, n in computed.items())):
            return native, None, None
        return native, resident, changes

    def update_pages(self, rid, previous, changes, events, additions):
        delta = 0
        if changes and rid in changes:
            for i in changes[rid]:
                delta += previous[i].update(rid, self.block_maps[i][rid], events, additions)
        else:
            for window, block_map in zip(previous, self.block_maps):
                delta += window.update(rid, block_map[rid], events, additions)
        return delta

    def materialize(self, native, computed, before, resident, changes):
        c = self.control
        rows = []
        events = []
        after = before if self.block_maps else {}
        additions = []
        for rid, n in computed.items():
            previous = before[rid]
            if self.block_maps:
                if rid not in resident:
                    self.update_pages(rid, previous, changes, events, additions)
                if additions:
                    events.extend(additions)
                    additions.clear()
                current = previous
            else:
                current = after[rid] = c._block_ids(rid)
            if not self.block_maps and current != previous:
                released = False
                for old, new, sliding in zip(previous, current, self.sliding, strict=True):
                    if old != new and new[:len(old)] != old:
                        if not sliding:
                            raise RuntimeError("vLLM replaced retained KV blocks without preemption")
                        released = True
                if released:
                    events.extend(c._capacity_events(rid, KVCacheAction.RELEASE, previous, current))
                events.extend(c._capacity_events(rid, KVCacheAction.ALLOCATE, previous, current))
            rows.append(_single_decode(rid, n))
            c._computed_high_watermark[rid] = n + 1
        self.pages = after
        step = self.make_step(native, rows, events)
        self.current = step
        c._pending.append((step, native))
        c._step_index += 1
        self.stats["compact_decode_rows"] += len(rows)
        return step

    def make_step(self, native, rows, events):
        c, ids = self.control, self.seed
        state = None
        if self.host_state:
            from src.serving.host_timing import WorkerRequestState
            state = WorkerRequestState("vllm_0_30_0", c.config.max_requests,
                c.scheduler_config.max_model_len, len(ids), len(native.finished_req_ids),
                0, 0, c.config.kv_block_size_tokens)
        step_id = self.prefix + str(c._step_index)
        if self.template is None:
            schedule = ScheduleStep(step_id, self.pool, tuple(rows), attention_kv_layout=self.layout)
            step = BackendStep(schedule, tuple(events), dict.fromkeys(ids, 1),
                               embedding_token_ids=self.embedding,
                               embedding_token_source="vllm_length_only_simulation" if self.embedding else None,
                               worker_request_state=state)
            # All rows passed the one-token checks, with the same IDs and order.
            # Never retain or overwrite an emitted step or its mutable mappings.
            self.template = vars(schedule).copy(), vars(step).copy()
        else:
            plan, data = self.template
            schedule = object.__new__(ScheduleStep)
            object.__setattr__(schedule, "__dict__", dict(plan, step_id=step_id, requests=tuple(rows)))
            step = object.__new__(BackendStep)
            object.__setattr__(step, "__dict__", dict(data, schedule=schedule,
                               generated_tokens=dict.fromkeys(ids, 1), kv_cache_events=tuple(events),
                               worker_request_state=state))
        return step

    def complete(self, step):
        """Apply fresh token feedback with the pinned native scheduler.

        Only issued nonterminal rows can use this path. Finish, transcript,
        offload, speculative, host and preemption cases use complete_step.
        """
        c, ids = self.control, self.seed
        if not c._pending or c._pending[0][0] is not step or self.current is not step:
            raise RuntimeError("completion does not match the pending native step")
        self.feedback(c._pending[0][1], step)
        c._pending.popleft()
        self.current = None

    def feedback(self, native, step=None, *, count=1):
        c, ids = self.control, self.seed
        runner = self.runner(req_ids=list(ids), req_id_to_index=self.index.copy(),
                             sampled_token_ids=[[self.dummy] * count for _ in ids],
                             logprobs=None, prompt_logprobs_dict={}, pooler_output=[])
        results = c.scheduler.update_from_output(native, runner)
        emitted = set()
        for client in results.values():
            for output in client.outputs:
                rid = output.request_id
                if (output.finish_reason is not None or rid in emitted
                        or len(output.new_token_ids) != count or rid not in self.index
                        or rid not in c.scheduler.requests or (step is not None and step.generated_tokens[rid] != count)
                        or c.scheduler.requests[rid].num_computed_tokens != c._computed_high_watermark[rid]):
                    raise RuntimeError("unexpected native output in a nonterminal decode")
                emitted.add(rid)
        if len(emitted) != len(ids):
            raise RuntimeError("native scheduler did not emit all scheduled tokens")
