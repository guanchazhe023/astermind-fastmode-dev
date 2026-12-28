"""Optional projection for synchronous, slot-resident Decode decisions.

Only for the native 0.30 interface already gated by DecodeRows. All running
requests must be selected for one token and fit entirely in verified live
pages. A nonempty waiting queue, allocation, release, pause or any unsupported
feature leaves the decision to Scheduler.schedule. An unobserved sequence
can share a native feedback call only inside one reservation. No token
timing is inferred here.
"""


class StableSchedule:
    def __init__(self, scheduler, reserved, output_type, cached_type, *, burst=False):
        self.native = scheduler
        self.reserved = reserved
        self.output_type = output_type
        self.cached_type = cached_type
        self.burst = burst

    @classmethod
    def create(cls, rows, *, burst=False):
        if rows is None or rows.reserved is None:
            return None
        s = rows.control.scheduler
        from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

        # The live no-prefix manager owns memory. No custom hooks, Mamba,
        # prefill throttling or speculative steps can use this projection.
        if (type(s) is not Scheduler or "schedule" in vars(s)
                or not rows.reserved.single_deadline or not rows.reserved.plain_hooks
                or s.kv_cache_manager is not rows.reserved.native
                or s.connector is not None or s.ec_connector is not None
                or type(s.encoder_cache_manager) is not EncoderCacheManager
                or s.scheduler_config.async_scheduling or s.vllm_config.speculative_config is not None
                or s.num_lookahead_tokens or s.num_prefill_lookahead or s.num_spec_tokens
                or s.num_sampled_tokens_per_step != 1 or s.dynamic_sd_lookup is not None
                or s.is_encoder_decoder or s.is_mm_encoder_only or s.need_mamba_block_aligned_split
                or s.enable_return_routed_experts or s.log_stats or s.requires_kv_delivery
                or s.lora_config or s.num_waiting_for_streaming_input):
            return None
        return cls(s, rows.reserved, SchedulerOutput, CachedRequestData, burst=burst)

    def prepare(self, ids):
        """Verify one uninterrupted grant. Individual KV deadlines are separate."""
        s = self.native
        count = len(ids)
        if (not count or s.kv_cache_manager is not self.reserved.native
                or s.waiting or s.skipped_waiting or s._inflight_prefills
                or len(s.requests) != count or len(s.running) != count
                or s._pause_state.name != "UNPAUSED" or s.grammar_compile_error_reqs
                or s.finished_req_ids or s.reset_preempted_req_ids or s._skip_zero_block_ids
                or (not s.use_v2_model_runner and len(s.prev_step_scheduled_req_ids) != count)
                or s.encoder_cache_manager.freed or s.max_num_scheduled_tokens < count
                or s.max_num_running_reqs < count or s.scheduler_config.max_num_batched_tokens < count):
            return None
        for i, rid in enumerate(ids):
            r = s.running[i]
            if (r.request_id != rid or s.requests.get(rid) is not r or r.status.name != "RUNNING"
                    or r.is_prefill_chunk or r.num_stale_output_tokens or r.num_in_flight_tokens
                    or r.num_output_placeholders or r.has_encoder_inputs or r.spec_token_ids
                    or r.use_structured_output or r.pooling_params is not None
                    or r.next_decode_eligible_step > s.current_step + 1
                    or not r.num_output_tokens or r.num_tokens != r.num_computed_tokens + 1
                    or r.num_computed_tokens + 1 >= s.max_model_len
                    or (not s.use_v2_model_runner and rid not in s.prev_step_scheduled_req_ids)):
                return None
        for group in s.kv_cache_manager.coordinator.single_type_managers:
            if (group._pending_cow_copies or group._pending_boundary_state_offloads
                    or group.new_block_ids):
                return None
        return ids

    def can_burst(self, rows):
        """After prepare(), prove that only the length cap could stop a row.

        The caller limits the span to strictly nonterminal steps in live KV
        pages. No callbacks, deferred releases or intermediate client outputs
        may be hidden by the combined native feedback.
        """
        s = self.native
        if (not self.burst or s.finished_req_ids_dict or s.return_sampling_mask
                or (s.perf_metrics and s.perf_metrics.is_enabled())
                or (s.defer_block_free and (s.deferred_frees or s.processed_step_seq != s.sched_step_seq))
                or {"update_from_output", "_update_after_schedule", "_update_request_with_output"} & vars(s).keys()):
            return False
        for r in s.running:
            p = r.sampling_params
            if (p is None or p.repetition_detection is not None or r.resumable
                    or rows.dummy == p.eos_token_id or rows.dummy in (p.stop_token_ids or ())
                    or r.max_tokens != rows.control._requests[r.request_id].output_tokens
                    or r.num_tokens + 1 >= s.max_model_len):
                return False
        return True

    def commit(self, rows, count):
        """Commit an already priced sequence via vLLM's normal token checks."""
        s = self.native
        c = rows.control
        # The live queue must still be empty even after a page-change step.
        if s.defer_block_free and (s.deferred_frees or s.processed_step_seq != s.sched_step_seq):
            raise RuntimeError("unexpected deferred KV release in stable Decode")
        native = self.issue(rows.seed, count=count, dummy=rows.dummy)
        if s.defer_block_free:
            # update_from_output consumes one completion fence itself. The
            # other fences refer to resident pages with no deferred frees.
            s.processed_step_seq += count - 1
        c._step_index += count
        for r in s.running:
            c._computed_high_watermark[r.request_id] += count
        rows.feedback(native, count=count)
        for r in s.running:
            if r.num_tokens != r.num_computed_tokens + 1 or r.num_in_flight_tokens:
                raise RuntimeError("unbalanced stable Decode feedback")

    def issue(self, ids, *, count=1, dummy=None):
        """Construct just the native rows certified by this live reservation."""
        s = self.native
        tokens = dict.fromkeys(ids, count)
        # All IDs were also scheduled last step. Each gets one resolved
        # input and no appended block IDs. PP needs the actual input token.
        # Never retain a mutable list across scheduler outputs.
        pp = s.use_pp
        if len(ids) == 1:
            request = s.running[0]
            n = request.num_computed_tokens
            history, outputs = [n], [request.num_output_tokens]
            inputs = [request.all_token_ids[n:n + 1]] if pp else []
        else:
            history, outputs, inputs = [], [], []
            for request in s.running:
                n = request.num_computed_tokens
                history.append(n)
                outputs.append(request.num_output_tokens)
                if pp:
                    inputs.append(request.all_token_ids[n:n + 1])
        if pp and count > 1:
            # The first input is the actual pending token. Each successive
            # input is the previous synthetic output in this length replay.
            for row in inputs:
                row.extend([dummy] * (count - 1))
        cached = self.cached_type(
            req_ids=list(ids), resumed_req_ids=set(), new_token_ids=inputs,
            all_token_ids={}, new_block_ids=[None] * len(ids),
            num_computed_tokens=history, num_output_tokens=outputs)
        out = self.output_type(
            scheduled_new_reqs=[], scheduled_cached_reqs=cached,
            num_scheduled_tokens=tokens, total_num_scheduled_tokens=len(tokens) * count,
            scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
            num_common_prefix_blocks=s.kv_cache_manager.get_num_common_prefix_blocks(
                s.running[0].request_id),
            preempted_req_ids=s.reset_preempted_req_ids,
            finished_req_ids=s.finished_req_ids, free_encoder_mm_hashes=[])
        s.current_step += count
        s.prefill_capacity_bound = False
        if s.defer_block_free:
            s.sched_step_seq += count
        s._update_after_schedule(out)
        return out
