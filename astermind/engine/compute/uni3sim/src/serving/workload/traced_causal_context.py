"""PCP for attention backbones with cross-row cache or recurrent updates."""

from dataclasses import replace
from types import MappingProxyType

from astermind.engine.compute.uni3sim.src.serving.parallelism.ep import dispatch_dimension
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import build_parallel_plan
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import ScheduledRequest
from .expert_execution import expert_frame, source_trace
from .runtime_inputs import (K3DataParallelSourceInputs, K3SourceInputs, k3_latent_tail_for_rows,
                             vllm_0_30_source_model_inputs)
from .traced_forward import ForwardCollectiveGroup
from .traced_glm_pcp import pcp_model_rows
from .traced_token_layout import CausalTokenLayout


# Preserve only the state coordinates already validated by the model source.
# All PCP copies in a group must update the same requests, layers and history.
_KDA_PREFILL_FIELDS = ("stage", "state_indices", "state_pool_slots", "query_start_loc", "has_initial_state")
_STATE_FIELDS = {
    "mla_kv_cache": ("symbolic_slot_mapping", "model_execution_version", "model_source_profile",
                     "source_ordered_context"),
    "kimi_k3_kda_prefill": _KDA_PREFILL_FIELDS,
    "kimi_k3_kda_context_prefill": _KDA_PREFILL_FIELDS,
    "kimi_k3_kda_mixed": _KDA_PREFILL_FIELDS,
    "kimi_k3_kda_decode": ("stage", "state_indices", "state_pool_slots"),
    "dsv4_qnorm_rope_kv_insert": ("symbolic_slot_mapping", "cache_write_valid_rows"),
    "dsv4_compressor_state_cache": ("symbolic_slot_mapping", "cache_write_valid_rows"),
    "dsv4_compressed_state_cache": ("state_old_lens", "state_new_lens"),
    "dsv41_save_compress_norm": ("state_old_lens", "state_new_lens", "symbolic_slot_mapping", "cache_write_valid_rows"),
}


def bind_context_rows(graph, traces, model):
    """Keep the physical row contracts without retaining the trace or its tensors."""
    bindings, histories = {}, {}
    for trace in traces:
        layout = trace.token_layout
        if not isinstance(layout, CausalTokenLayout):
            continue
        states = {}
        if layout.context is not None:
            for node in trace._nodes.values():
                if node.variant == "mla_kv_cache" and model.attention_layout != "mla":
                    continue
                if node.variant in _STATE_FIELDS:
                    fields = tuple((key, node.attributes[key]) for key in _STATE_FIELDS[node.variant])
                    states[node.node_id] = node.variant, fields
            if model.attention_layout == "mla":
                first, stop = layout.rank.layer_range
                expected = {f"{trace.namespace}:layer-{layer}:attention:kv-update" for layer in range(first, stop)}
                if set(states) != expected or any(graph.node(name).shape["seq_len"] != len(layout.context.hidden_restore_indices)
                                                  for name in expected):
                    raise ValueError("ordered MLA requires one complete cache update per owned layer")
            members = layout.rank.groups["context"]
            history = tuple(states.values())
            if members in histories and history != histories[members]:
                raise ValueError("context workers disagree on causal state ownership or history")
            histories[members] = history
        bindings[trace.rank] = (layout.rows, MappingProxyType(layout.row_bindings), MappingProxyType(states))
        # The joined calls now own all dependency edges. Drop references
        # from the step-local layout back to traces and collective groups.
        trace.token_layout = None
    if bindings:
        object.__setattr__(graph, "_causal_rows", MappingProxyType(bindings))


def ordinary_mla_source(model, runtime):
    """The ordered gather is analytical. Preserve the exact attention caller."""
    return model.attention_layout == "mla" and (
        model.model_type, runtime.model_execution_version, runtime.symbolic_forward_source) in (
            ("kimi_k2", "vllm_0_30_0", "vllm_0_30_k2_6_int4_sync_explicit_allreduce"),
            ("deepseek_v3", "vllm_0_27_1", "vllm_0_27_1_deepseek_v3_sync_fp8"))


def _replica_inputs(step, runtime, dp, cp, model, hbm_kv_slots):
    from .traced_models import _scheduled_source_prompts, _scheduled_v4_prompts

    hybrid = model.kimi_k3_semantics is not None
    state = runtime.model_source_inputs
    if hybrid:
        if dp == 1 and isinstance(state, K3SourceInputs):
            states = (state,)
        elif isinstance(state, K3DataParallelSourceInputs) and len(state.source_inputs_by_replica) == dp:
            states = state.source_inputs_by_replica
        else:
            raise ValueError("causal attention requires the scheduled hybrid state for each DP queue")
    elif state is not None:
        raise ValueError("ordinary compressed attention cannot bind a foreign source state")
    ordinary = ordinary_mla_source(model, runtime)
    kimi = ordinary and model.model_type == "kimi_k2"
    prompts = None if hybrid or ordinary else _scheduled_v4_prompts(runtime, step)
    if kimi:
        prompts = _scheduled_source_prompts(runtime, step)
        if prompts is not None and len(prompts) != len(step.requests):
            raise ValueError("Kimi prompt lengths must match the scheduled requests")
    ids = runtime.embedding_token_ids
    if ids is None or len(ids) != step.token_count:
        raise ValueError("causal attention requires one token ID per scheduled row")
    requests = [[] for _ in range(dp)]
    offset = 0
    for i, request in enumerate(step.requests):
        owner = request.data_parallel_rank
        if not 0 <= owner < dp:
            raise ValueError("causal attention request outside its DP queue")
        stop = offset + request.scheduled_tokens
        requests[owner].append((i, request, ids[offset:stop]))
        offset = stop
    for owner, batch in enumerate(requests):
        if not batch:
            # Reuse the provider's idle submission. No request is admitted,
            # no real KV slot is written and index zero is the null KDA block.
            if hybrid:
                if states[owner] is not None or state.cache_capacity_tokens_by_replica is None:
                    raise ValueError("idle KDA replicas require their retained cache and state pool extents")
                options = dict(slot_mapping=(-1,), cache_capacity_tokens=state.cache_capacity_tokens_by_replica[owner],
                    state_indices_by_layer=tuple((0,) if kind == "kda" else ()
                        for kind in model.kimi_k3_semantics.layer_attention_types),
                    state_pool_slots=state.state_pool_slots_by_replica[owner])
                local = step
            elif ordinary:
                options = dict(slot_mapping=(-1,), cache_capacity_tokens=None, source_prompt_lengths=None)
                dummy = ScheduledRequest("_dummy_req_0", "decode", 0, 1, computed_tokens=1, data_parallel_rank=owner)
                local = replace(step, requests=(dummy,), finished_request_ids=(), preempted_request_ids=())
            else:
                options = dict(slot_mapping=(-1,), cache_capacity_tokens=128 if hbm_kv_slots is None else hbm_kv_slots[1],
                    source_prompt_lengths=None)
                dummy = ScheduledRequest("_dummy_req_0", "decode", 0, 1, data_parallel_rank=owner)
                local = replace(step, requests=(dummy,), finished_request_ids=(), preempted_request_ids=())
            yield local, (0,), (0,), None, options
            continue
        local = replace(step, requests=tuple(r for _, r, _ in batch), finished_request_ids=(),
                        preempted_request_ids=())
        tokens = tuple(token for _, _, values in batch for token in values)
        positions = tuple(j for _, r, _ in batch for j in range(r.computed_tokens, r.computed_tokens + r.scheduled_tokens))
        if hybrid:
            receipt = states[owner]
            if not isinstance(receipt, K3SourceInputs) or receipt.request_ids != tuple(r.request_id for r in local.requests):
                raise ValueError("KDA state indices must belong to this DP queue in request order")
            options = dict(slot_mapping=receipt.slot_mapping, cache_capacity_tokens=receipt.cache_capacity_tokens,
                state_indices_by_layer=receipt.state_indices_by_layer, state_pool_slots=receipt.state_pool_slots,
                prefill_output_source=receipt.prefill_output_source,
                native_mla=receipt if receipt.mla_block_stride_bytes is not None else None,
                verification=receipt if receipt.spec_state_indices else None)
            context = pcp_model_rows(local, tokens, cp, hybrid_verification=bool(receipt.spec_state_indices))
        else:
            lengths = None if prompts is None else tuple(prompts[i] for i, _, _ in batch)
            if ordinary and not kimi:
                # V3 requires its caller's decode-prefix order.
                packed, packed_ids = local, tokens
            else:
                packed, packed_ids, _ = vllm_0_30_source_model_inputs(local, embedding_token_ids=tokens,
                    prompt_lengths=lengths, decode_threshold=128 if kimi else None, require_uniform=kimi)
            context = pcp_model_rows(packed, packed_ids, cp)
            slots, capacity = [], 0
            retained = set()
            for i, r, _ in batch:
                end = r.computed_tokens + r.scheduled_tokens
                if hbm_kv_slots is None:
                    slots.extend(range(capacity + r.computed_tokens, capacity + end))
                    capacity += end
                else:
                    history, capacity = hbm_kv_slots
                    if len(history) != len(step.requests) or len(history[i]) != end:
                        raise ValueError("causal attention requires complete physical slot histories")
                    if ordinary:
                        if (type(capacity) is not int or len(set(history[i])) != end
                                or any(type(s) is not int or not 0 <= s < capacity for s in history[i])):
                            raise ValueError("MLA requires distinct in-range physical slots within each request")
                        retained.update(history[i][:r.computed_tokens])
                    slots.extend(history[i][r.computed_tokens:])
            if retained.intersection(slots):
                raise ValueError("MLA updates must not overwrite retained request history")
            options = dict(slot_mapping=tuple(slots), cache_capacity_tokens=capacity, source_prompt_lengths=lengths)
        yield local, tokens, positions, context, options


def trace_causal_context(model, step, pool, program, runtime, hardware, hbm_kv_slots):
    """Project the existing TP/PP sources onto actual (data, context, expert) lanes.

    Each lane runs its original attention source on the ordered rows of one
    queue. Only routed MoE dispatch spans the shared data/context axis.
    """
    from .traced_models import (_K3ReplicaContext, _V4ReplicaContext, _mla_caller_hardware,
                                _source_expert_resolutions, trace_deepseek_v4_forward, trace_kimi_k3_forward,
                                trace_kimi_k2_forward)

    config = pool.parallel_plan.config
    tp, pp = config.tensor_parallel_size, config.pipeline_parallel_size
    dp, cp = config.data_parallel_size, config.context_parallel_size
    hybrid = model.kimi_k3_semantics is not None
    ordinary = ordinary_mla_source(model, runtime)
    frame = expert_frame()
    shared = not program.pool.parallel_plan.config.independent_expert_axis
    inputs = tuple(_replica_inputs(step, runtime, dp, cp, model, hbm_kv_slots))
    rows = tuple(1 if ctx is None else ctx.physical_rows for _, _, _, ctx, _ in inputs for _ in range(cp))
    valid = tuple(n for _, _, _, ctx, _ in inputs for n in ((0,) * cp if ctx is None else ctx.real_rows_by_rank))
    traces = {rank: source_trace(rank=rank, namespace=f"{step.step_id}:rank-{rank}") for rank in pool.ranks}
    groups = {}

    def group(rank, axis):
        members = program.ranks[rank].groups[axis]
        if members not in groups:
            if frame is not None and members in frame.groups:
                groups[members] = frame.groups[members]
            else:
                groups[members] = ForwardCollectiveGroup(tuple(traces[r] for r in members),
                    namespace=f"{step.step_id}:{axis}-{members[0]}",
                    price_declared_tp_ring=axis == "tensor" and model.v41_semantics is not None
                        and hardware.hardware_id == "nvidia_h200")
        return groups[members]

    dispatch = dispatch_dimension(program.pool.parallel_plan.config, model=model)
    lanes = {}
    for logical, rank in enumerate(pool.ranks):
        coord = program.ranks[rank].coordinates
        # An independent expert frame already contains just one DP queue.
        data = 0 if frame is not None else coord.data
        key = data, coord.context
        if key not in lanes:
            lanes[key] = []
        lanes[key].append(logical)
        for axis in ("tensor", "sequence", "context", "decode_context"):
            if len(program.ranks[rank].groups[axis]) > 1:
                group(rank, axis)
        traces[rank].token_layout = CausalTokenLayout(program, traces[rank], groups, inputs[data][3], dispatch,
            model_execution_version=runtime.model_execution_version)
        if traces[rank].token_layout.shards_decode:
            traces[rank].mla_decode_layout = traces[rank].token_layout
    invocations = tuple(f"{step.step_id}:layer-{i}:moe" for i in range(model.num_hidden_layers))
    split = dispatch == "expert" and tp > 1
    physical = sum(-(-n // tp) * tp for n in rows) if split else sum(rows)
    if shared:
        hash_rows = sum(valid) if not hybrid and model.num_hash_layers else None
        resolutions = _source_expert_resolutions(model, step, pool, runtime.expert_routing, invocations, physical,
                                                 hash_rows=hash_rows)
    partition = tuple(pool.parallel_plan.layer_to_pipeline_stage.count(i) for i in range(pp))
    local_plan = build_parallel_plan(replace(config, data_parallel_size=1, context_parallel_size=1,
        decode_context_parallel_size=1,  # DCP spans lanes and belongs to CausalTokenLayout above.
        enable_expert_parallel=False, expert_parallel_degree=None), num_layers=model.num_hidden_layers,
        num_experts=model.num_experts, pipeline_layer_partition=partition)
    capacities = runtime.symbolic_workspace_initial_capacity_bytes
    if capacities is not None and len(capacities) != len(pool.ranks):
        raise ValueError("causal context needs a workspace receipt for each physical rank")
    mla_caller = (_mla_caller_hardware(pool, runtime, {pool.hardware_id: hardware})
                  if ordinary or hybrid else None)
    for (d, c), indices in lanes.items():
        local, tokens, positions, ctx, options = inputs[d]
        ranks = tuple(pool.ranks[i] for i in indices)
        workers = tuple(traces[r] for r in ranks)
        heads = ranks[::tp]
        tensor = tuple(group(r, "tensor") for r in heads) if tp > 1 else ()
        data = (tuple(tuple(group(r, "data_context") for r in ranks[s:s + tp])
                      for s in range(0, len(ranks), tp)) if shared and not split else ())
        experts = tuple(group(r, "expert") for r in heads) if split else ()
        local_pool = replace(pool, ranks=ranks, parallel_plan=local_plan,
            node_ids=tuple(pool.node_ids[i] for i in indices) if pool.node_ids else ())
        if not shared:
            resolutions = _source_expert_resolutions(model, step, pool, runtime.expert_routing,
                invocations, ctx.physical_rows, context=c)
        routing = (rows if shared else (ctx.physical_rows,), d * cp + c if shared else 0,
                   resolutions, invocations, config.expert_parallel_size, split)
        args = (workers, tensor, data, *routing, experts)
        if ordinary:
            common = dict(input_ids=tokens, positions=positions, slot_mapping=options["slot_mapping"],
                cache_capacity_tokens=options["cache_capacity_tokens"], source_profile=runtime.symbolic_forward_source,
                source_max_model_len=runtime.symbolic_source_max_model_len,
                max_batched_tokens=runtime.symbolic_source_max_batched_tokens,
                target_sampling_source=runtime.target_sampling_source, _dummy_run=ctx is None,
                fa3_hardware=mla_caller)
            from .traced_token_layout import MLAReplicaContext
            replica = MLAReplicaContext(workers, tensor, groups, program.ranks, *routing)
            if model.model_type == "kimi_k2":
                trace_kimi_k2_forward(model, local, local_pool, runtime.expert_routing, **common,
                    _replica_context=replica, include_lm_head=True,
                    source_prompt_lengths=options["source_prompt_lengths"],
                    source_block_size=None if pool.kv_cache is None else next(
                        tier.block_size_tokens for tier in pool.kv_cache.tiers if tier.name.lower() == "hbm"))
            else:
                from .traced_deepseek_v3 import trace_deepseek_v3_decode
                trace_deepseek_v3_decode(model, local, local_pool, runtime.expert_routing,
                    _replica_context=replica, **common)
        elif hybrid:
            replica = _K3ReplicaContext(*args, valid if shared else ())
            trace_kimi_k3_forward(model, local, local_pool, runtime.expert_routing, input_ids=tokens,
                positions=positions, **options, source_max_model_len=runtime.symbolic_source_max_model_len,
                max_batched_tokens=runtime.symbolic_source_max_batched_tokens,
                latent_tail_tier=k3_latent_tail_for_rows(runtime.k3_latent_tail_tier, max(rows)),
                kda_decode_backend=runtime.k3_kda_decode_backend, fa3_hardware=mla_caller, _replica_context=replica,
                _dummy_run=ctx is None)
        else:
            replica = _V4ReplicaContext(*args, valid if shared else ())
            alignment = max(model.compress_ratios)
            capacity = options["cache_capacity_tokens"]
            if hbm_kv_slots is None:
                capacity = max(128, -(-capacity // alignment) * alignment)
            trace_deepseek_v4_forward(model, local, local_pool, hardware, runtime.expert_routing,
                input_ids=tokens, positions=positions, slot_mapping=options["slot_mapping"],
                cache_capacity_tokens=capacity, source_prompt_lengths=options["source_prompt_lengths"],
                source_max_model_len=runtime.v4_source_max_model_len, max_batched_tokens=runtime.v4_source_max_batched_tokens,
                source_use_deep_gemm=runtime.v4_source_use_deep_gemm,
                linear_source_profile=("vllm_0_30_mxfp8_group32_ue8m0" if model.v41_semantics is not None
                                       else "vllm_0_30_row_major_group128_fp32"),
                v41_token_ids_by_request=None if ctx is None else runtime.v41_token_ids_by_request,
                v41_source_max_requests=runtime.v41_source_max_requests, _dummy_run=ctx is None,
                indexer_selection_source=runtime.v4_indexer_selection_source,
                sample_logits=ctx is not None and runtime.target_sampling_source == "vllm_0_30_plain_greedy_bf16",
                cast_logits=ctx is not None and runtime.target_sampling_source == "vllm_0_30_plain_sampler_bf16",
                workspace_initial_capacity_bytes=None if capacities is None else tuple(capacities[i] for i in indices),
                _replica_context=replica)
    if ordinary:
        source = dict(source_ordered_context=True, source_projection_only=True,
            model_execution_version=runtime.model_execution_version, model_source_profile=runtime.symbolic_forward_source)
        if model.model_type == "deepseek_v3" and shared:
            from .traced_deepseek_v3 import _v3_dispatch_declaration
            scheduled = tuple(0 if ctx is None else ctx.physical_rows for _, _, _, ctx, _ in inputs for _ in range(cp))
            declaration = _v3_dispatch_declaration(model, scheduled, split)
            for trace in traces.values():
                if trace.token_layout.rank.coordinates.pipeline == 0:
                    key = f"{trace.namespace}:layer-0:input-norm"
                    node = trace._nodes[key]
                    trace._nodes[key] = node.with_attributes({**node.attributes, **declaration})
        for collective in groups.values():
            for key, node in collective._contracts.items():
                collective._contracts[key] = node.with_attributes({**node.attributes, **source})
    return ForwardCollectiveGroup(tuple(traces.values()), namespace=f"{step.step_id}:causal",
                                  subgroups=tuple(groups.values()))
