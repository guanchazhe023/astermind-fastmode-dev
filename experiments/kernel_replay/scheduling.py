"""Use jiateng's page window, stable-slot guards and vLLM 0.30 feedback.

None of the table pricing, decode graph lookups or whole-batch caches is used.
"""

import os
from collections import Counter
from types import SimpleNamespace

from astermind.engine.compute.table_decode import DecodeRows
from astermind.engine.compute.table_pages import changed_runs, compile_cache_charge
from astermind.engine.compute.table_stable import StableSchedule


class Scheduling:
    def __init__(self, replay, mode):
        self.replay = replay
        self.mode = mode
        self.stats = Counter()
        self.worker = worker = replay.worker
        backend = worker.backend
        self.control = c = backend.control
        self.stable = None
        self.decision = "native"
        if mode == "native":
            return
        c._bind_table_charges(compile_cache_charge)
        c._table_block_checks = True
        c._table_changed_runs = changed_runs
        rows = self.rows = DecodeRows.create(c, SimpleNamespace(stats=self.stats))
        if rows is None:
            raise ValueError("compact Decode is not supported by this scheduler")
        backend.decode_rows = c._decode_rows = rows
        backend.project_decode = lambda *a, **kwargs: None
        self.raw = rows.issue_step
        if mode in ("incremental", "burst"):
            self.stable = StableSchedule.create(rows, burst=mode == "burst")
            if self.stable is None:
                raise ValueError("stable schedule unavailable for requested scheduler")
        rows.issue_step = self.issue_step

    def capacity(self, before, computed):
        rows = self.rows
        if self.stable is None or not rows.block_maps or not before or self.stable.prepare(rows.seed) is None:
            return 0
        return min(
            rows.reserved.end(
                rid, zip(before[rid], rows.block_maps, strict=True), self.control.scheduler.max_model_len
            )
            - n
            for rid, n in computed.items()
        )

    def issue_step(self, computed, before):
        rows = self.rows
        if self.capacity(before, computed) > 0:
            native = self.stable.issue(rows.seed)
            self.decision = "stable"
            self.stats["stable_decisions"] += 1
            return rows.materialize(native, computed, before, rows.seed, None)
        self.decision = "compact_native"
        return self.raw(computed, before)

    def span(self):
        """Upper bound in logical batches before ANY external price is applied."""
        if self.mode != "burst":
            return None
        w, c, rows = self.worker, self.control, self.rows
        s = c.scheduler
        ids = rows.seed
        if (
            not ids
            or not rows.pages
            or rows.current is not None
            or rows.continuation is not None
            or w._waiting
            or w.storage_enabled
            or w.loop.next_at is not None
            or w._pause()
            or w._inflight is not None
            or w._dispatch_pending
            or w._migration_pause is not None
            or w._closed
            or w._pool_failure
            or w.on_native_step is not None
            or w.steps.native_step != w._step
            or w.batch_executor._on_batch_boundary is not None
            or w._on_output not in (None, w._token_output)
            or c._pending
            or c._deferred_requests
            or c._unpublished_empty_preemptions
            or c._service_measurement_samples is not None
            or c._step_index != self.replay.i
            or len(s.running) != len(ids)
        ):
            return None
        computed = {r.request_id: r.num_computed_tokens for r in s.running}
        if tuple(computed) != ids:
            return None
        k = min(self.replay.cfg["max_span"], self.capacity(rows.pages, computed))
        if k < 2 or not self.stable.can_burst(rows):
            return None
        for rid, r in zip(ids, s.running, strict=True):
            h = computed[rid]
            req = c._requests[rid]
            if (
                c._computed_high_watermark[rid] != h
                or h < req.input_tokens
                or c._prefix_replay_active[rid]
                or not w._progress[rid]["generated_tokens"]
                or w._progress[rid]["generated_tokens"] != len(r.output_token_ids)
            ):
                return None
            k = min(k, req.output_tokens - len(r.output_token_ids) - 1, s.max_model_len - h - 1)
        if k < 2:
            return None
        return ids, computed, k

    def commit(self, count, end):
        self.stable.commit(self.rows, count)

    @property
    def prefix(self):
        return self.rows.prefix


class StorageScheduling:
    """Length-only storage mode. Treat page allocation AND publication as fences.

    No attempt is made to project a prefix hit. The native control plane
    still owns page changes and terminal steps. For a strictly interior
    grant, update the real token lists and the session frontier once.
    """

    def __init__(self, replay, mode):
        from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        from astermind.engine.compute.native_cell_storage import StorageControlPlane

        self.stats = Counter()
        self.replay = replay
        self.worker = w = replay.worker
        self.control = c = w.backend.control
        self.decision = "native"
        self.mode = "native"
        if mode != "burst":
            return
        s = c.scheduler
        mgr = s.kv_cache_manager
        groups = mgr.coordinator.single_type_managers
        if (
            type(c) is not StorageControlPlane
            or type(s) is not Scheduler
            or len(groups) != 1
            or type(groups[0]) is not FullAttentionManager
            or not s.cache_config.enable_prefix_caching
            or c.config.kv_block_size_tokens != s.hash_block_size
            or groups[0].block_size != s.hash_block_size
            or s.num_lookahead_tokens
            or s.num_prefill_lookahead
            or s.num_spec_tokens
            or s.defer_block_free
            or s.enable_return_routed_experts
            or s.ec_connector is not None
            or s.connector is not None
            or s.num_sampled_tokens_per_step != 1
            or s.dynamic_sd_lookup is not None
            or s.is_encoder_decoder
            or s.is_mm_encoder_only
            or s.need_mamba_block_aligned_split
            or s.scheduler_config.async_scheduling
            or s.vllm_config.speculative_config is not None
            or s.requires_kv_delivery
            or s.lora_config
            or s.num_waiting_for_streaming_input
            or s.log_stats
            or "schedule" in vars(s)
        ):
            self.stats["unsupported_storage_control"] += 1
            return
        self.bulk = os.getenv("SYSPRISM_DISABLE_BULK") != "1"
        self.group = groups[0]
        self.prefix = c.config.pool_name + ":"
        self.width = self.group.block_size
        self.stable = StableSchedule(
            s, SimpleNamespace(native=mgr), SchedulerOutput, CachedRequestData, burst=True
        )
        self.check = SimpleNamespace(dummy=0, control=SimpleNamespace(_requests=c.specs))
        self.mode = "burst"

    def span(self):
        w = self.worker
        c = self.control
        s = c.scheduler
        if (
            w._waiting
            or w.loop.next_at is not None
            or w._pause()
            or w._inflight is not None
            or w._dispatch_pending
            or w._migration_pause is not None
            or w._closed
            or w._pool_failure
            or w.on_native_step is not None
            or w.steps.native_step != w._step
            or w.batch_executor._on_batch_boundary is not None
            or w._on_output not in (None, w._token_output)
            or c.pending is not None
            or c.index != self.replay.i
            or not s.running
            or c._parked
            or not getattr(c, "_omit_record_history", False)
        ):
            self.stats["storage_event"] += 1
            return None
        ids = tuple(r.request_id for r in s.running)
        if (
            self.stable.prepare(ids) is None
            or not self.stable.can_burst(self.check)
            or self.replay.last_decode != ids
        ):
            self.stats["storage_queue"] += 1
            return None
        width = self.width
        g = self.group
        history = {}
        n = self.replay.cfg["max_span"]
        for r in s.running:
            rid = r.request_id
            req = c.specs[rid]
            h = r.num_computed_tokens
            page, offset = divmod(h, width)
            blocks = g.req_to_blocks[rid]
            if (
                not offset
                or offset >= width - 1
                or h < req.input_tokens
                or c.highwater[rid] != h
                or len(blocks) != page + 1
                or blocks[-1].ref_cnt != 1
                or blocks[-1].is_null
                or blocks[-1].block_hash is not None
                or g.num_cached_block.get(rid, 0) != page
                or c._published.get(rid, 0) != page
                or w._progress[rid]["generated_tokens"] != r.num_output_tokens
                or not r.num_output_tokens
            ):
                self.stats["storage_page"] += 1
                return None
            history[rid] = h
            n = min(
                n, width - 1 - offset, req.output_tokens - r.num_output_tokens - 1, s.max_model_len - h - 2
            )
        if n < (1 if self.replay.interior_step else 2):
            self.stats["storage_near_boundary"] += 1
            return None
        self.refs = (ids, history, self.replay.i, c.version, s.current_step)
        return ids, history, n

    def commit(self, count, end):
        previous = self.refs
        valid = self.span()
        if valid is None or previous != self.refs or not 0 < count <= valid[2]:
            self.stats["storage_invalidated"] += 1
            return False
        ids, history = valid[:2]
        c = self.control
        s = c.scheduler
        if self.bulk:
            # No allocation, publication, stop, in-flight step or feedback hook
            # is permitted in this interval. An appended token can close a
            # hash block, so use Request's own mutator, never bare counters.
            tokens = [0] * count
            for r in s.running:
                r.num_computed_tokens += count
                r.append_output_token_ids(tokens)
                c.highwater[r.request_id] = r.num_computed_tokens
            s.current_step += count
            s.prefill_capacity_bound = False
            c.index += count
            c.version += 2 * count
            if c.residency is not None:
                c.residency.completed(SimpleNamespace(generated_tokens=ids, finished_request_ids=()))
            self.stats["storage_bulk"] += count
            self.stats["storage_committed"] += count
            return True
        native = self.stable.issue(ids, count=count, dummy=0)
        step = SimpleNamespace(generated_tokens=dict.fromkeys(ids, count), finished_request_ids=())
        c.pending = (step, native)
        for rid, h in history.items():
            c.highwater[rid] = h + count
        c.index += count
        c.version += 2 * count - 1
        c.complete_step(step, end)
        for rid, h in history.items():
            r = s.requests[rid]
            if r.num_computed_tokens != h + count or r.num_tokens != h + count + 1 or r.num_in_flight_tokens:
                raise RuntimeError("storage scheduler lost a token")
        self.stats["storage_committed"] += count
