"""Connect the native scheduler and the HBFrame storage event clock."""

from dataclasses import replace
from inspect import getfile
from math import ceil
from pathlib import Path

from astermind.engine.compute.sysprism.src.kernel.kernel_spec import KernelType
from astermind.engine.compute.sysprism.src.serving.backend.sglang import SGLangBackend
from astermind.engine.compute.sysprism.src.serving.kernel_lowering.physical_kernel_plan import PhysicalKernelPlan
from astermind.engine.compute.sysprism.src.serving.schedule.backend_protocol import BackendConfig


PS_PER_SECOND = 10**12


def bind_hbframe_issue_order(plan):
    """Record the single device lane used while replaying HBFrame's timed accesses."""
    calls, previous = [], None
    for call in plan.topological_order():
        if previous is not None and previous not in call.dependencies:
            call = call.with_dependencies((*call.dependencies, previous))
        calls.append(call)
        previous = call.call_id
    return PhysicalKernelPlan(calls, memory_context=plan.memory_context)


def hbframe_kv_options(memory):
    policy = memory.config.resolved_topology_policy.policies["kv"]["options"]
    reclaim = policy["l1e_reclaim_target_mb"]
    return {"policy": policy["l1e_policy"],
        "reclaim_target_bytes": int((1024 if reclaim is None else reclaim) * 1024**2)}


def make_hbframe_sglang_backend(args, model, adapter, pool_name, role, tp_size, requests):
    memory = adapter.memory_system
    logical = memory.logical_config()
    block_size = args.kv_block_size_tokens
    token_bytes = max(rank.kv_cache_bytes_for_sequence(1) for rank in memory.data_layout.ranks)
    block_bytes = block_size * token_bytes
    index_bytes = logical.l1_kv_capacity_bytes
    tiers = None
    if adapter.tiered:
        options = hbframe_kv_options(memory)
        if not logical.l1e_direct_supported or (options["policy"] == "promote"
                and not logical.l1e_promote_supported):
            raise ValueError("HBFrame topology does not support the selected L1E policy")
        index_bytes += max(logical.l1e_capacity_bytes, logical.l2_kv_capacity_bytes // tp_size)
        tiers = {**options, "block_size": block_size, "block_bytes": block_bytes,
            "cache_layout": (), "l1_limit": logical.l1_kv_capacity_bytes, "tp_size": tp_size,
            "l2_scope": logical.l2_scope, "retains_backing": logical.l2_retains_l1,
            "offload_reserve_per_rank": 0}
    occupied = sum(ceil(r.input_tokens / block_size) + ceil(r.output_tokens / block_size)
        for r in requests.requests)
    blocks = min(index_bytes // block_bytes + 1, occupied + 2)
    if blocks < 2:
        raise ValueError("SGLang requires a usable KV block and a null slot")
    config = BackendConfig(pool_name, role, args.max_batched_tokens, args.max_requests,
        blocks, kv_block_size_tokens=block_size, kv_bytes_per_token=token_bytes,
        scheduler_pipeline_depth=args.scheduler_pipeline_depth)
    source_root = Path(getfile(type(memory))).resolve().parents[1]
    worker = {"source": args.sglang_source_root, "num_blocks": blocks, "block_size": block_size,
        "max_seqs": args.max_requests, "max_batched_tokens": args.max_batched_tokens,
        "chunked_prefill": args.enable_chunked_prefill, "prefix_caching": args.enable_prefix_caching,
        "tp_size": tp_size, "model": {"max_seq_len": args.max_model_len,
            "vocab_size": model.vocab_size, "cache_layout": ()}, "tiers": tiers}
    return SGLangBackend.from_hbframe(config, worker_python=args.sglang_sdk_python,
        worker_path=source_root / "system/serving/adapters/sglang_worker.py", worker_config=worker)


def attach_hbframe_events(adapter, backend, model, requests, *, prefix_caching, managed_kv):
    from model.config import LLMModelConfig
    from system.compute.interface import DataType
    from system.step.lowering.config import StepPlannerConfig
    from system.step.planner import StepPlanner

    memory = adapter.memory_system
    source_model = LLMModelConfig(model_name=model.model_id, num_layers=model.num_hidden_layers,
        hidden_dim=model.hidden_size, num_attention_heads=model.num_attention_heads,
        attention_head_dim=model.head_dim, kv_group_size=model.num_attention_heads // model.num_key_value_heads,
        intermediate_dim=model.intermediate_size, vocab_size=model.vocab_size,
        kv_dtype=DataType(model.compute_dtype), weight_dtype=DataType(model.weight_dtype))
    planner = StepPlanner(source_model, memory.config.architecture,
        StepPlannerConfig(architecture_uid=memory.config.architecture.uid,
            tensor_parallel_size=len(memory.data_layout.ranks), representative_rank_only=False),
        memory_config=memory.logical_config(),
        memory_data=memory.data_layout)
    adapter.serving_events = HBFrameScheduleEvents(adapter, backend, planner, requests,
        backend.config.kv_block_size_tokens, model_name=model.model_id,
        prefix_caching=prefix_caching, managed_kv=managed_kv)


class HBFrameScheduleEvents:
    """Drive one native rank group and its background transfers."""

    def __init__(self, adapter, backend, transfer_planner, requests, block_size_tokens, *,
                 model_name, prefix_caching, managed_kv):
        from system.step.executor import StepExecutionEngine

        self.adapter = adapter
        self.memory = adapter.memory_system
        self.backend = backend
        self.transfer_planner = transfer_planner
        self.runtime = StepExecutionEngine(memory_system=self.memory)
        self.requests = {request.request_id: request for request in requests.requests}
        self.block_size_tokens = block_size_tokens
        self.model_name = model_name
        self.prefix_caching = prefix_caching
        self.managed_kv = managed_kv
        self.ranks = self.memory.data_layout.rank_ids
        self.version = 0
        self.revision = None
        self.completions = []
        self.results = {}
        self.time_ps = 0
        self.step = None
        self.request_ids = {}
        self.kernel_tasks = {}
        self.execution_floor_ps = 0
        self.kernel_start_ps = 0
        self.active_call_id = None

    @property
    def next_event_time_s(self):
        time_ps = self.memory.next_event_time_ps
        return None if time_ps is None else time_ps / PS_PER_SECOND

    def advance(self, time_s):
        self.advance_to(round(time_s * PS_PER_SECOND))

    def advance_to(self, time_ps):
        if time_ps < self.time_ps:
            return
        while (next_ps := self.memory.next_event_time_ps) is not None and next_ps <= time_ps:
            for result in self.memory.advance(next_ps):
                if not self.runtime.accept_background_result(result):
                    self.results[result.task_uid] = result
        for result in self.runtime.take_completed_background():
            self.completions.append((result.plan.attrs["step_uid"], max(result.complete_times_ps)))
        self.time_ps = time_ps

    def wait_for_task(self, task):
        """Wait for a dependent read or write while advancing all memory work."""
        self.memory.submit(task)
        while task.task_uid not in self.results:
            time_ps = self.memory.next_event_time_ps
            if time_ps is None:
                raise RuntimeError(f"HBFrame task {task.task_uid!r} has no future event")
            self.advance_to(time_ps)
        return self.results.pop(task.task_uid)

    def before_plan(self, time_s):
        self.advance(time_s)
        if self.step is not None:
            raise RuntimeError("HBFrame cannot publish state during a foreground step")
        self.version += 1
        state = self.memory.system_state(version=self.version, now_ps=self.time_ps,
            completions=tuple(dict(step_uid=uid, kind="memory_transfer", completion_time_ps=time_ps)
                for uid, time_ps in self.completions),
            rank_ids=self.ranks, since_revision=self.revision, reuse_unchanged=True)
        for uid, _ in self.completions:
            self.backend.hbframe_complete_transfer(uid)
        self.completions.clear()
        delta = state.kv_delta
        self.backend.hbframe_update_state(
            dict(pools=state.pools, delta=False, kv_objects=state.kv_objects, removed_objects=())
            if delta is None else dict(pools=state.pools, delta=True,
                kv_objects=delta["kv_objects"], removed_objects=delta["removed_objects"]))
        self.revision = state.kv_revision

    def after_plan(self, step, time_s):
        from system.serving.transfers import background_transfer_steps, split_tier_transfers

        observed = self.backend.take_hbframe_schedule()
        if observed is None:
            return time_s
        self.request_ids.update(observed["request_id_map"])
        if (freed := observed["freed_block_ids"]) and self.managed_kv:
            self.memory.release_frontend_blocks(freed, rank_ids=self.ranks)
        preempted = set(observed["preempted_request_ids"]) - set(observed["retained_preempted_request_ids"])
        if preempted:
            self.memory.preempt_requests(preempted, retain_prefix=self.prefix_caching)
        if "waiting_transfers" in observed:
            self.runtime.protected_request_ids = tuple(observed["waiting_transfers"])
        elif "memory" in observed and "memory_waiting_request_ids" in observed["memory"]:
            self.runtime.protected_request_ids = tuple(observed["memory"]["memory_waiting_request_ids"])
        decision = self._serving_step(observed, step, time_s)
        background = tuple(background_transfer_steps(decision, observed["background_transfers"]))
        if background:
            decision = replace(decision, background_transfers=background)
            prepare, decision = split_tier_transfers(decision)
            if prepare is not None:
                result = self.runtime.execute(self.transfer_planner.build(prepare))
                self.time_ps = max(self.time_ps, *result.complete_times_ps)
            for transfer in background:
                self.runtime.submit_background(self.transfer_planner.build(
                    replace(transfer, release_time_ps=self.time_ps)))
        if decision.memory_ops:
            transfer = replace(decision, step_uid=f"{decision.step_uid}.transfer",
                requests=(), background_transfers=(), release_time_ps=self.time_ps,
                attrs={**decision.attrs, "transfer_only": True})
            result = self.runtime.execute(self.transfer_planner.build(transfer))
            self.time_ps = max(self.time_ps, *result.complete_times_ps)
        if step is not None:
            self.step = decision
        return max(time_s, self.time_ps / PS_PER_SECOND)

    def finish_step(self, step, time_s):
        self.advance(time_s)
        finished = tuple(self.request_ids[rid] for rid in step.finished_request_ids)
        if finished and self.managed_kv:
            if self.prefix_caching:
                self.memory.retain_completed_requests(finished)
            else:
                self.memory.release_completed_requests(finished)
        if hasattr(self.backend, "take_hbframe_completion"):
            native_completion = self.backend.take_hbframe_completion()
        else:
            native_completion = self.backend.take_hbframe_schedule()
        if native_completion is not None and native_completion["freed_block_ids"] and self.managed_kv:
            self.memory.release_frontend_blocks(native_completion["freed_block_ids"], rank_ids=self.ranks)
        self.step = None

    def start_execution(self, time_s):
        self.execution_floor_ps = max(self.time_ps, ceil(time_s * PS_PER_SECOND))
        self.kernel_tasks.clear()

    def prepare_kernels(self, calls):
        from memory_hierarchy.ir import MemoryOperation
        from memory_hierarchy.task import MemoryTask

        if self.step is None:
            raise RuntimeError("HBFrame kernel work requires a native compute decision")
        if not self.managed_kv:
            return
        rows = tuple(row for row in self.step.requests if row.scheduled_tokens)
        for call in calls:
            kind = call.kernel_spec.kind
            if kind not in (KernelType.KV_CACHE, KernelType.FLASH_ATTN):
                continue
            variant = call.kernel_spec.variant
            if kind is KernelType.FLASH_ATTN and variant == "combine":
                # The split-KV reducer reads partial outputs and LSE, both
                # already covered by its source memory bindings.
                continue
            if ((kind is KernelType.KV_CACHE and variant != "paged_kv_cache")
                    or (kind is KernelType.FLASH_ATTN and variant not in ("prefill", "decode"))):
                raise NotImplementedError(f"HBFrame needs an explicit managed KV range for {variant}")
            _, layer_path = call.memory_source.node_id.split(":layer-", 1)
            layer_id = int(layer_path.split(":", 1)[0])
            ops = []
            for row in rows:
                before = row.num_computed_tokens
                start = before if kind is KernelType.KV_CACHE else 0
                end = before + row.scheduled_tokens
                ops.append(MemoryOperation(
                    op_type="kv_append" if kind is KernelType.KV_CACHE else "kv_fetch",
                    request_id=row.request_id, layer_id=layer_id, token_start=start, token_count=end - start,
                    reason="midlayer_kernel", attrs={
                        "logical_access_pool": row.attrs["execution_pool"],
                        "kv_consumer_uid": call.call_id}))
            if ops:
                kernel_step = replace(self.step, requests=rows, freed_block_ids=(),
                    memory_ops=tuple(ops), logical_pool_transfers=(), background_transfers=(),
                    attrs={"tp_rank": call.rank, "kv_consumer_uid": call.call_id})
                self.kernel_tasks[call.call_id] = MemoryTask.from_serving_step(
                    kernel_step, task_uid=f"{call.call_id}.kv", kernel_uid=call.call_id)

    def enter_kernel(self, call):
        self.active_call_id = call.call_id
        self.kernel_start_ps = max(self.execution_floor_ps, self.time_ps)
        self.advance_to(self.kernel_start_ps)
        self.adapter.time_ps = self.kernel_start_ps

    def finish_kernel(self, prediction):
        end = max(self.time_ps, self.kernel_start_ps + ceil(prediction.t_total_s * PS_PER_SECOND))
        self.advance_to(end)
        self.adapter.time_ps = end
        self.active_call_id = None
        return replace(prediction, t_total_s=(end - self.kernel_start_ps) / PS_PER_SECOND)

    def _serving_step(self, observed, step, time_s):
        from memory_hierarchy.ir import MemoryOperation
        from memory_hierarchy.task import LogicalPoolTransfer
        from system.serving.ir import ServingRequestIR, ServingStepIR

        host_ids = {numeric: rid for rid, numeric in self.request_ids.items()}
        rows = []
        tables = {}
        for row in observed["requests"]:
            rid = row["id"]
            request = self.requests[host_ids[rid]]
            tables[rid] = tuple(row["block_ids"])
            rows.append(ServingRequestIR(rid, ceil(request.arrival_time_s * PS_PER_SECOND),
                request.input_tokens, request.output_tokens, row["scheduled_tokens"],
                row["num_computed_tokens"], row["is_prefill"], row["prefix_cache_hit"],
                {"execution_pool": row["execution_pool"]}))
        transfers = tuple(LogicalPoolTransfer.from_value(value) for value in observed["tier_transfers"])
        ops = tuple(MemoryOperation(op_type="kv_evict" if transfer.source_pool == "L1"
                or transfer.target_pool == "L2" else "kv_load",
            request_id=transfer.request_id, size_bytes=transfer.size_bytes,
            token_start=transfer.token_start, token_count=transfer.token_count,
            reason=transfer.reason, attrs={"logical_transfer_index": index,
                "source_pool": transfer.source_pool, "target_pool": transfer.target_pool,
                "kv_block_ids": transfer.block_ids, "block_addressed": True, "size_scope": transfer.size_scope})
            for index, transfer in enumerate(transfers))
        uid = f"midlayer.tier.{self.version}" if step is None else step.schedule.step_id
        return ServingStepIR(uid, self.version, max(self.time_ps, round(time_s * PS_PER_SECOND)),
            self.model_name, 0, 0, sum(row.scheduled_tokens for row in rows),
            sum(row.num_computed_tokens for row in rows), 0, 0, based_on_state_version=self.version,
            block_size_tokens=self.block_size_tokens,
            kv_block_ids=tables, requests=tuple(rows), memory_ops=ops,
            explicit_kv_transfers=True, logical_pool_transfers=transfers)
