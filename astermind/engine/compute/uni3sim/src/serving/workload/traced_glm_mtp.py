"""V32 eager startup and legacy padded MTP on shared virtual forwards.

Adapt v0.30 gpu_model_runner, llm_base_proposer and deepseek_v32/nvidia/mtp.
Input IDs and acceptance are explicit scenarios. Logical page coordinates,
source metadata math and complete useful operator work do not establish a
native allocator, provider, launch or observed runtime execution.
"""

from dataclasses import dataclass, replace
from itertools import islice
from math import prod
from operator import is_
from types import MappingProxyType

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import glm_packed_remap_supported
from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE, bound_source
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import schedule_step_sha256

from .expert_execution import expert_frame
from .runtime_inputs import ExpertRoutingInput, V32PaddedMTPInputs, vllm_0_30_source_model_inputs
from .traced_forward import (ForwardCollectiveGroup, ForwardPipelineGroup, ForwardTrace, ForwardWorkspace,
    _RankDeclarations, _SourceAxis, _SequencePorts)
from .traced_models import (DeepseekV32Model, DeepseekV32MTPPredictorLayer, _GLMDecodeSourceProgram, _glm_source_weight_dtype,
    _DenseMetadataSourceGuard, _glm_packed_index_capacity, _trace_replicated_tensor_source,
    _source_expert_resolutions, _run_vllm030_pipeline_stages, _v32_head)
from .traced_operators import (SymbolicGreedy, SymbolicLinear, SymbolicTPLogitsProcessor, _dsa_flattened_decode_metadata,
    _DSASequence, _UNBOUND_ROUTE, _sparse_remap)
from .traced_sampling import (
    MTPSourceOps, _mtp_retained_last_rows, _mtp_sample_rows, prepare_padded_drafter, stage_padded_inputs, stage_next_draft,
    prepare_rejection, sample_padded_raw_logits,
)
from .step_operator_graph import StepOperatorGraph, OperatorType
from .model_config import (is_glm_mtp_tensor_model_scope, is_glm_mtp_data_parallel_model_scope,
    is_glm53_fp8_dp_mtp_model_scope)


def glm_fp8_rank_local_expert_source_metadata():
    """Declared0.30 NoDPEP prepare with deferred Cutlass block128 experts."""
    from .traced_glm_pcp import glm_fp8_deferred_expert_source_metadata
    return {**glm_fp8_deferred_expert_source_metadata(),
        "source_fp8_prepare_implementation": "vllm_0_30_no_dp_ep_modular",
        "source_fp8_dispatch_scope": "replicated_tp_rows_without_cross_rank_dispatch",
        "source_fp8_output_reduction": "decoder_late_tp_sum_or_partial_pp_hidden_frontier"}


@dataclass(frozen=True)
class _GLMMTPReplicaContext:
    """One real DP replica's traces and globally coordinated expert rows."""
    traces: tuple
    target_contexts: tuple
    draft_contexts: tuple
    target_resolutions: tuple
    draft_resolutions: tuple
    expert_parallel_size: int


@dataclass(frozen=True)
class _GLMMTPLegacyState:
    pool: object
    model_sha256: str
    num_drafts: int
    share_indices: bool
    skip_topk: tuple
    step_ids: frozenset


def _mtp_dp_rows(step, token_ids, *, block_size, num_drafts, draft_pass):
    from .traced_glm_pcp import PCPModelRows, PCPQueryChunk
    chunks, positions, slots = [], [], []
    base = offset = 0
    for request in step.requests:
        first = request.computed_tokens
        count = request.scheduled_tokens
        if draft_pass is not None and draft_pass > 0:
            first += count - 1 + draft_pass
            count = 1
        end = first + count
        chunks.append(PCPQueryChunk(request.request_id, request.phase if draft_pass in (None, 0) else "decode",
            0, count, offset, offset, first, base, end))
        positions.extend(range(first, end))
        slots.extend(range(base + first, base + end))
        offset += count
        extent = request.computed_tokens + request.scheduled_tokens + num_drafts - 1
        base += -(-extent // block_size) * block_size
    if len(token_ids) != offset:
        raise ValueError("MTP DP rows require every actual target/draft input ID")
    return PCPModelRows((tuple(chunks),), (token_ids,), (tuple(positions),), (tuple(slots),),
        ((False,) * offset,), tuple(range(offset)), offset, base)


def _mtp_source_node(node, metadata, norm_source_batch_invariant):
    """Bind the same vLLM wrapper to declared and freshly traced rank bodies."""
    node = node.with_attributes({**node.attributes, **metadata})
    if norm_source_batch_invariant is False:
        return StepOperatorGraph._cuda_norm_node(node, metadata["model_execution_version"])
    return node


def _trace_glm_mtp_data_parallel_forward(model, step, pool, expert_routing, *, input_ids, source_profile,
        source_max_model_len, max_batched_tokens, max_requests, workspace_initial_capacity_bytes,
        selection_source, prefill_attention_source, source_inputs, indexer_max_logits_mb,
        legacy_skip_topk_by_data_rank, source_program_cache, cache_dtype, norm_source_batch_invariant):
    """TP/DP experts share routed shards for target and each draft pass."""
    from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import build_parallel_plan
    from .traced_glm_pcp import GLMPCPContext
    from .traced_forward import SourceProgramCache
    config = pool.parallel_plan.config
    dp, pp, tp = config.data_parallel_size, config.pipeline_parallel_size, config.tensor_parallel_size
    ep = config.expert_parallel_size
    moe_sp = config.enable_expert_parallel and tp > 1
    model_sp = moe_sp and pp == 1
    if (pool.hardware_id != "nvidia_h200" or not is_glm_mtp_data_parallel_model_scope(model, config)
            or model.weight_dtype != _glm_source_weight_dtype(source_profile)
            or len(pool.ranks) != config.worker_count):
        raise NotImplementedError("V32 source requires SP/CP/DP1 or explicit BF16 whole-shard TP CP1 MTP DP; FP8 DP binds whole128 expert shards or uniform EP with deferred Cutlass input quantization")
    if (not isinstance(source_inputs, V32PaddedMTPInputs) or source_inputs.request_ids != tuple(r.request_id for r in step.requests)
            or not isinstance(expert_routing, ExpertRoutingInput) or step.pool_name != pool.name):
        raise ValueError("MTP DP requires the complete original schedule and independent typed draft inputs")
    num_drafts = len(source_inputs.draft_input_token_ids)
    packed_glm53_mtp = (num_drafts == 5 and cache_dtype == "fp8_ds_mla"
        and is_glm53_fp8_dp_mtp_model_scope(model, config))
    if any(source_inputs.discarded_rows) and not packed_glm53_mtp:
        raise NotImplementedError("MTP DP discarded replay/backup rows are outside its source support")
    discarded_by_id = dict(zip(source_inputs.request_ids, source_inputs.discarded_rows, strict=True))
    if (not isinstance(workspace_initial_capacity_bytes, tuple) or len(workspace_initial_capacity_bytes) != len(pool.ranks)
            or any(type(value) is not int or value < 0 for value in workspace_initial_capacity_bytes)):
        raise ValueError("MTP DP requires actual per-rank workspace entry history")
    if (source_program_cache is not None and type(source_program_cache) is not SourceProgramCache
            or type(indexer_max_logits_mb) is not int or indexer_max_logits_mb <= 0):
        raise ValueError("GLM MTP requires its typed run history and positive indexer reserve")
    share = model.index_share_for_mtp_iteration
    prior = None
    if source_program_cache is not None and id(pool) in source_program_cache.glm_mtp_legacy_states:
        prior = source_program_cache.glm_mtp_legacy_states[id(pool)]
        if (type(prior) is not _GLMMTPLegacyState or prior.pool is not pool or prior.model_sha256 != model.config_sha256
                or prior.num_drafts != num_drafts or prior.share_indices != share or len(prior.skip_topk) != dp
                or step.step_id in prior.step_ids):
            raise ValueError("GLM MTP dummy requires its own unreplayed model/pool/proposer history")
    previous_skip = prior.skip_topk if prior is not None else ((False,) * dp if source_program_cache is not None or not share else None)
    if legacy_skip_topk_by_data_rank is not None:
        if (type(legacy_skip_topk_by_data_rank) is not tuple or len(legacy_skip_topk_by_data_rank) != dp
                or any(type(value) is not bool for value in legacy_skip_topk_by_data_rank)
                or previous_skip is not None and previous_skip != legacy_skip_topk_by_data_rank
                or not share and any(legacy_skip_topk_by_data_rank)):
            raise ValueError("GLM MTP declared skip-topk history conflicts with actual run-owned state")
        previous_skip = legacy_skip_topk_by_data_rank
    packed, _, packed_order = vllm_0_30_source_model_inputs(step, embedding_token_ids=input_ids,
        prompt_lengths=source_inputs.prompt_lengths,
        num_speculative_tokens=num_drafts)
    if (tuple(len(ids) for ids in source_inputs.draft_input_token_ids)
            != (step.token_count, *((len(step.requests),) * (num_drafts - 1)))):
        raise ValueError("MTP DP scenario must retain every physical target row and every recurrent request")
    row_indices, request_indices = {}, {}
    prompt_lengths_by_id = (
        None if source_inputs.prompt_lengths is None else dict(zip(
            source_inputs.request_ids,
            source_inputs.prompt_lengths,
            strict=True)))
    ids_by_request = {}
    raw_cursor = 0
    for row in step.requests:
        end = raw_cursor + row.scheduled_tokens
        ids_by_request[row.request_id] = input_ids[raw_cursor:end]
        raw_cursor = end
    offset = 0
    for index, request in enumerate(packed.requests):
        row_indices[request.request_id] = tuple(range(offset, offset + request.scheduled_tokens))
        request_indices[request.request_id] = index
        offset += request.scheduled_tokens
    if any(request.data_parallel_rank >= dp for request in step.requests):
        raise ValueError("MTP DP request owner is outside the physical deployment")
    local_steps, local_ids, local_inputs, layouts = [], [], [], []
    for replica in range(dp):
        requests = tuple(request for request in step.requests if request.data_parallel_rank == replica)
        if not requests:
            local_steps.append(None)
            local_ids.append(())
            local_inputs.append(None)
            layouts.append((None,) * (num_drafts + 1))
            continue
        local = replace(step, requests=requests, finished_request_ids=(), preempted_request_ids=())
        ids = tuple(token for request in requests for token in ids_by_request[request.request_id])
        prompts = (None if prompt_lengths_by_id is None else
            tuple(prompt_lengths_by_id[request.request_id] for request in requests))
        local_packed, ordered_ids, _ = vllm_0_30_source_model_inputs(local, embedding_token_ids=ids,
            prompt_lengths=prompts, num_speculative_tokens=num_drafts)
        indices = tuple(index for request in local_packed.requests for index in row_indices[request.request_id])
        drafts = (tuple(source_inputs.draft_input_token_ids[0][index] for index in indices),
            *(tuple(values[request_indices[request.request_id]] for request in local_packed.requests)
                for values in source_inputs.draft_input_token_ids[1:]))
        scenario = replace(source_inputs, request_ids=tuple(request.request_id for request in requests),
            discarded_rows=tuple(discarded_by_id[request.request_id] for request in requests),
            prompt_lengths=prompts, draft_input_token_ids=drafts)
        local_steps.append(local)
        local_ids.append(ids)
        local_inputs.append(scenario)
        layouts.append((_mtp_dp_rows(local_packed, ordered_ids, block_size=scenario.block_size_tokens,
            num_drafts=num_drafts, draft_pass=None), *(_mtp_dp_rows(local_packed, values,
                block_size=scenario.block_size_tokens, num_drafts=num_drafts, draft_pass=index)
                for index, values in enumerate(drafts))))
    request_counts = tuple(tuple(0 if layout[index] is None else layout[index].physical_rows for layout in layouts)
        for index in range(num_drafts + 1))
    if any(local is None for local in local_steps) and previous_skip is None:
        raise NotImplementedError("GLM MTP warm dummy requires explicit retained skip-topk history or its run-owned source cache")
    dummy_rows = num_drafts + 1
    counts = tuple(tuple(dummy_rows if count == 0 else count for count in phase) for phase in request_counts)
    if max(max(phase) for phase in counts) > max_batched_tokens:
        raise ValueError("GLM MTP source batch capacity must contain the full N+1 legacy dummy batch")
    traces = tuple(ForwardTrace(rank=rank, namespace=f"{step.step_id}:rank-{rank}") for rank in pool.ranks)
    tensor = {(replica, stage): ForwardCollectiveGroup(tuple(traces[replica * pp * tp + stage * tp + lane]
        for lane in range(tp)), namespace=f"{step.step_id}:dp{replica}:stage{stage}:tp")
        for replica in range(dp) for stage in range(pp)} if tp > 1 else {}
    data = {(stage, lane): ForwardCollectiveGroup(tuple(traces[replica * pp * tp + stage * tp + lane]
        for replica in range(dp)), namespace=(f"{step.step_id}:stage{stage}:dp" if tp == 1 else
            f"{step.step_id}:stage{stage}:lane{lane}:dp")) for stage in range(pp) for lane in range(tp)}
    expert = {stage: ForwardCollectiveGroup(tuple(traces[replica * pp * tp + stage * tp + lane]
        for replica in range(dp) for lane in range(tp)), namespace=f"{step.step_id}:stage{stage}:ep")
        for stage in range(pp)} if config.enable_expert_parallel else {}
    root = ForwardCollectiveGroup(traces, namespace=f"{step.step_id}:joined", subgroups=(*tensor.values(), *data.values(), *expert.values()))
    dispatch, combine = (pool.collective_for(operation) for operation in ("all_gatherv", "reduce_scatterv"))
    reduce = pool.collective_for("all_reduce") if tp > 1 else None
    gather = pool.collective_for("all_gather") if tp > 1 else None
    def context(replica, stage, lane, phase):
        return GLMPCPContext(layouts[replica][phase], 0, None, gather, dispatch=dispatch, combine=combine,
            tensor_group=tensor[(replica, stage)] if tp > 1 else None, tensor_collective=reduce,
            data_group=data[(stage, lane)], data_parallel_rank=replica, physical_rows_by_data_rank=counts[phase],
            expert_group=expert[stage] if config.enable_expert_parallel else None,
            sequence_parallel=model_sp, moe_sequence_parallel=moe_sp, dummy_run=local_steps[replica] is None,
            request_rows_by_data_rank=request_counts[phase])
    invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    expert_counts = tuple(sum(-(-count // tp) * tp if moe_sp else count for count in phase) for phase in counts)
    resolutions = _source_expert_resolutions(model, step, pool, expert_routing, invocations, expert_counts[0])
    drafts = tuple(expert_routing.resolve(step_id=step.step_id, layer_index=None,
        moe_invocation_id=f"{step.step_id}:mtp-pass-{index}:moe", schedule_step_sha256=schedule_step_sha256(step),
        tokens=expert_counts[index + 1], num_experts=model.num_experts, topk=model.num_experts_per_tok,
        model_config_sha256=model.config_sha256, pool_name=pool.name, tensor_parallel_size=tp, expert_parallel_size=ep,
        expert_rank_group=(pool.physical_ranks_for_pipeline_stage(pp - 1) if config.enable_expert_parallel
            else (pool.physical_ranks_for_pipeline_stage(pp - 1)[0],)), expert_placement_strategy="linear",
        moe_layer_ordinal=sum(model.layer_uses_moe(layer) for layer in range(model.num_hidden_layers)),
        assumption_model_semantics_sha256=(model.expert_routing_assumption_semantics_sha256
            if expert_routing.source_kind == "explicit_assumption" else None)) for index in range(num_drafts))
    assignments = pool.parallel_plan.layer_to_pipeline_stage
    partition = tuple(assignments.count(stage) for stage in range(pp))
    local_plan = build_parallel_plan(replace(config, data_parallel_size=1, sequence_parallel_size=1,
        enable_expert_parallel=config.enable_expert_parallel and tp > 1), num_layers=model.num_hidden_layers,
        num_experts=model.num_experts, pipeline_layer_partition=partition)
    for replica, local in enumerate(local_steps):
        start, end = replica * pp * tp, (replica + 1) * pp * tp
        target_contexts = tuple(context(replica, stage, lane, 0) for stage in range(pp) for lane in range(tp))
        draft_contexts = tuple(tuple(context(replica, pp - 1, lane, index + 1) for lane in range(tp)) for index in range(num_drafts))
        local_traces = traces[start:end]
        if local is None:
            _trace_glm_mtp_legacy_dummy(model, step, pool, local_traces,
                tuple(tensor[(replica,stage)] for stage in range(pp)) if tp>1 else (),
                target_contexts, draft_contexts, resolutions, drafts, invocations, partition,
                source_profile=source_profile, source_max_model_len=source_max_model_len,
                max_batched_tokens=max_batched_tokens, workspace_initial_capacity_bytes=workspace_initial_capacity_bytes,
                indexer_max_logits_mb=indexer_max_logits_mb, skip_topk=previous_skip[replica],
                reduce=reduce, gather=gather)
            continue
        view = replace(pool, ranks=pool.ranks[start:end], node_ids=pool.node_ids[start:end], parallel_plan=local_plan)
        trace_glm_dsa_mtp_forward(model, local, view, expert_routing, input_ids=local_ids[replica],
            source_profile=source_profile, source_max_model_len=source_max_model_len,
            max_batched_tokens=max_batched_tokens, max_requests=max_requests,
            workspace_initial_capacity_bytes=workspace_initial_capacity_bytes[start:end],
            selection_source=selection_source, prefill_attention_source=prefill_attention_source,
            source_inputs=local_inputs[replica], indexer_max_logits_mb=indexer_max_logits_mb,
            _replica_context=_GLMMTPReplicaContext(local_traces,
                target_contexts, draft_contexts, resolutions, drafts, ep), cache_dtype=cache_dtype)
    def metadata(node):
        logical = pool.logical_rank_for_physical_rank(node.rank)
        return {"glm_parallel_source": True, "source_projection_only": True,
            "model_execution_version": "vllm_0_30_0", "model_source_profile": source_profile,
            "source_pipeline_stage": logical // tp % pp, "pipeline_layer_partition": partition,
            "source_data_parallel_rank": logical // (pp * tp), "source_glm_model_sequence_parallel": model_sp,
            "source_glm_moe_sequence_parallel": moe_sp,
            **({"source_glm53_fp8_dp_mtp": True} if packed_glm53_mtp else {}),
            **({"source_dummy_run":True,"source_actual_request_count":0} if local_steps[logical//(pp*tp)] is None
                and node.kind not in (OperatorType.COLLECTIVE,OperatorType.P2P) else {}),
            **({"source_glm_context_parallel_size": 1, "source_pcp_sequence_parallel": model_sp}
                if node.kind is not OperatorType.P2P else {})}
    # Bind the wrapper after joining active replicas and idle runner traces.
    for trace in traces:
        trace._nodes = {name: _mtp_source_node(node, metadata(node), norm_source_batch_invariant)
            for name, node in trace._nodes.items()}
    for group in (*tensor.values(), *data.values(), *expert.values()):
        group._contracts = {name: node.with_attributes({**node.attributes, **metadata(node)})
            for name, node in group._contracts.items()}
    root.source_scope = {"model_execution_version": "vllm_0_30_0", "source_projection_only": True,
        "pipeline_layer_partition": partition, "MTP_data_parallel_target_rows": request_counts[0],
        "MTP_data_parallel_draft_rows": request_counts[1:], "global_model_input_order": packed_order,
        "MTP_physical_target_rows_including_dummy": counts[0], "MTP_physical_draft_rows_including_dummy": counts[1:],
        "MTP_legacy_dummy_skip_topk": previous_skip, "indexer_max_logits_mb": indexer_max_logits_mb,
        "idle_source_scope": "full N+1-row target plus N independent proposer-buffer forwards on last PP; no logits, cache writes or PP transfer",
        "dummy_draft_PP_provider_equivalence": pp == 1,
        "legacy_runtime_scope": "eager/noCG/noDBO/compilerSPoff; model/MoE SP padding represented separately",
        "target_draft_topk_backing": "shared last-stage target TopK; proposer load_model rebinds every draft module",
        "model_sequence_parallel": model_sp, "moe_sequence_parallel": moe_sp,
        "normal_capacity_accepted": False, "actual_provider_bound": False}
    if source_program_cache is not None:
        root.graph
        source_program_cache.glm_mtp_legacy_states[id(pool)] = _GLMMTPLegacyState(pool,model.config_sha256,
            num_drafts,share,tuple(share if local is not None else previous_skip[replica]
                for replica,local in enumerate(local_steps)),
            frozenset((step.step_id,)) if prior is None else prior.step_ids | {step.step_id})
    return root


def _trace_glm_mtp_legacy_dummy(model, step, pool, traces, groups, target_contexts, draft_contexts,
        resolutions, draft_resolutions, invocations, partition, *, source_profile, source_max_model_len,
        max_batched_tokens, workspace_initial_capacity_bytes, indexer_max_logits_mb, skip_topk, reduce, gather):
    """Eager idle target and proposer read independent retained runner inputs."""
    from .traced_operators import SymbolicGather
    from .step_operator_graph import OperatorEdge
    tp = pool.parallel_plan.config.tensor_parallel_size
    pp, num_drafts = len(partition), len(draft_resolutions)
    rows = num_drafts + 1
    factory = GLMLegacyDummyAttentionFactory(tokens=rows,source_max_model_len=source_max_model_len,
        max_batched_tokens=max_batched_tokens,indexer_max_logits_mb=indexer_max_logits_mb)
    def run_stage(trace,stage,incoming):
        lane = traces.index(trace) % tp
        group = groups[stage] if groups else None
        start = sum(partition[:stage])
        network = DeepseekV32Model(trace,model,pool.name,group,reduce,token_ids=None,
            hardware_id=pool.hardware_id,
            q_lens=(rows,),kv_lens=(rows,),request_phases=("decode",),slot_mapping=None,cache_capacity_tokens=None,
            source_max_model_len=source_max_model_len,max_batched_tokens=max_batched_tokens,resolutions=resolutions,
            invocation_ids=invocations,workspace_initial_capacity_bytes=workspace_initial_capacity_bytes[pool.ranks.index(trace.rank)],
            selection_source=None,source_profile=source_profile,prefill_attention_source=None,
            model_input_order=None,
            num_speculative_tokens=num_drafts,
            expert_parallel_size=pool.parallel_plan.config.expert_parallel_size,layer_range=(start,start+partition[stage]),
            pcp_context=target_contexts[stage*tp+lane],startup_attention_factory=factory)
        positions = trace.tensor("positions",(rows,),"int64")
        ids = trace.tensor("input_ids",(rows,),"int32") if stage==0 else None
        output = network(ids,positions,intermediate_tensors=incoming)
        if stage != pp-1:
            return output
        # The target result remains live through proposer.dummy_run. Its
        # selected-hidden gather follows all draft calls in the runner.
        completion = trace._writers[output.view.allocation_id]
        def order_call(before):
            added = set(trace._nodes)-before
            roots = added-{edge.destination for edge in trace._edges if edge.source in added and edge.destination in added}
            trace._edges.extend(OperatorEdge(completion,root,"barrier") for root in sorted(roots))
        draft_ids = trace.tensor("mtp.input_ids",(max_batched_tokens,),"int32",persistent=True).narrow(0,0,rows)
        draft_positions = trace.tensor("mtp.positions",(max_batched_tokens,),"int64",persistent=True).narrow(0,0,rows)
        previous = trace.tensor("mtp.hidden_states",(max_batched_tokens,model.hidden_size),"bf16",persistent=True).narrow(0,0,rows)
        # load_model rebinds every draft module to the target's top-k arena.
        topk = network.topk_buffer
        input_norm = None
        for index in range(num_drafts):
            draft = DeepseekV32MTPPredictorLayer(trace,model,pool.name,f"mtp-pass-{index}",group=group,
                collective=reduce,gather=gather,input_token_ids=None,q_lens=(rows,),kv_lens=(rows,),request_phases=("decode",),
                slots=None,cache_capacity_tokens=None,resolution=draft_resolutions[index],
                invocation_id=f"{step.step_id}:mtp-pass-{index}:moe",source_profile=source_profile,
                source_max_model_len=source_max_model_len,max_batched_tokens=max_batched_tokens,workspace=network.workspace,
                topk_buffer=topk,cache=None,index_cache=None,rotary_cache=network.rotary_cache,
                index_rotary_cache=network.index_rotary_cache,slot_tensor=None,input_norm=input_norm,
                indexer_type="shared" if skip_topk else "full",prefill_attention_source=None,selection_source=None,
                startup_attention_factory=factory,expert_parallel_size=pool.parallel_plan.config.expert_parallel_size,
                pcp_context=draft_contexts[index][lane])
            before = set(trace._nodes)
            result = draft(draft_ids,draft_positions,previous,position_values=None)
            order_call(before)
            completion = trace._writers[result[0].view.allocation_id]
            del result
            input_norm = draft.input_norm
        before = set(trace._nodes)
        SymbolicGather(trace,"dummy:selected-hidden",pool.name)(output,1,indices=(rows-1,))
        order_call(before)
        return None
    if pp==1:
        for trace in traces:run_stage(trace,0,None)
    else:
        pipeline = ForwardPipelineGroup(traces,namespace=f"{step.step_id}:dummy-dp{target_contexts[0].data_parallel_rank}",
            collective_groups=groups)
        _run_vllm030_pipeline_stages(pipeline,pool,rows=rows,hidden_size=model.hidden_size,
            max_batched_tokens=max_batched_tokens,run_stage=run_stage,mark_source_projection=False,
            dummy_run=True,declare_external_dummy_inputs=True)


def _reserve_glm_no_metadata_indexer(trace, model, prefix, workspace, max_model_len, logits_mb):
    """Pinned sparse_attn_indexer's metadata=None allocation-only branch."""
    capacity = 40 * max_model_len
    workspace.get_simultaneous(((capacity, model.index_head_dim), "fp8"),
        ((capacity, 4), "uint8"), ((1024 * 1024,), "uint8"))
    dummy_logits = trace.tensor(trace.unique_name(prefix + ":profile-logits"),
        (logits_mb * 1024 * 1024,), "uint8")


class GLMLegacyDummyAttentionFactory:
    """Actual eager idle work, with full configured constructor capacities."""

    def __init__(self, *, tokens, source_max_model_len, max_batched_tokens, indexer_max_logits_mb, torch213_fill=False):
        if (any(type(value) is not int or value <= 0 for value in
                (tokens, source_max_model_len, max_batched_tokens, indexer_max_logits_mb)) or tokens > max_batched_tokens):
            raise ValueError("GLM dummy requires positive source limits containing every physical row")
        self.tokens, self.max_model_len = tokens, source_max_model_len
        self.max_batched_tokens, self.logits_mb = max_batched_tokens, indexer_max_logits_mb
        self.torch213_fill = torch213_fill

    def validate(self, *, rows, max_batched_tokens, source_max_model_len,
                 cache_capacity_tokens, slot_mapping, selection_source, prefill_attention_source):
        if (rows != self.tokens or max_batched_tokens != self.max_batched_tokens or source_max_model_len != self.max_model_len
                or any(value is not None for value in (cache_capacity_tokens, slot_mapping, selection_source, prefill_attention_source))):
            raise ValueError("GLM dummy requires its complete source capacities and no request/cache metadata")

    def attention(self, trace, model, pool, prefix, *, layer_index, tp_size,
                  workspace, rotary_cache, topk_buffer, dummy_index_q, dummy_index_weights,
                  mtp_indexer_type=None):
        return _GLMLegacyDummyAttention(trace, model, pool, prefix, layer_index=layer_index, tp_size=tp_size,
            workspace=workspace, rotary_cache=rotary_cache, topk_buffer=topk_buffer,
            dummy_index_q=dummy_index_q, dummy_index_weights=dummy_index_weights, factory=self,
            mtp_indexer_type=mtp_indexer_type)


class _GLMLegacyDummyAttention:
    def __init__(self, trace, model, pool, prefix, *, layer_index, tp_size, workspace,
                 rotary_cache, topk_buffer, dummy_index_q, dummy_index_weights, factory, mtp_indexer_type):
        from .traced_models import DeepseekV32AttentionInput
        self.trace, self.model, self.pool, self.prefix = trace, model, pool, prefix
        self.workspace, self.factory = workspace, factory
        self.inputs = DeepseekV32AttentionInput(trace, model, pool, prefix, layer_index=layer_index,
            tp_size=tp_size, cache=None, index_cache=None, topk_buffer=topk_buffer,
            rotary_cache=rotary_cache, index_rotary_cache=rotary_cache, slot_mapping=None,
            dummy_index_q=dummy_index_q, dummy_index_weights=dummy_index_weights, no_metadata=True,
            mtp_indexer_type=mtp_indexer_type)
        self.o_proj = self.inputs.projections.o_proj

    def __call__(self, positions, hidden_states):
        from .traced_operators import SymbolicFillZero
        if hidden_states.shape[0] != self.factory.tokens:
            raise ValueError("GLM dummy hidden rows differ from its actual legacy dummy batch")
        with self.inputs(positions, hidden_states) as prefix:
            q_c,q_nope,q_pe,ql_nope,index_q,weights,mqa_q,kv_out,rope_out,output = prefix
            # The metadata=None return still runs inside V32's decorated
            # _sparse_indexer_and_attn, between fused_q and the O projection.
            first = len(self.trace._nodes)
            if self.inputs.has_indexer:
                _reserve_glm_no_metadata_indexer(self.trace, self.model, self.prefix, self.workspace,
                    self.factory.max_model_len, self.factory.logits_mb)
            SymbolicFillZero(self.trace, self.prefix + ":dummy-output-zero", self.pool)(
                output, torch213_fill=self.factory.torch213_fill, controls=(q_c,ql_nope,index_q,weights,mqa_q))
            if self.trace._capture is not None and self.trace._capture["runtime_mode"] == "PIECEWISE":
                self.trace.mark_eager_attention(first)
            return self.o_proj(output)[0]


class GLMStartupAttentionFactory:
    """Explicit eager/no-metadata storage program, never request attention."""

    def __init__(self, *, tokens, source_max_model_len, indexer_max_logits_mb, use_pcp=False):
        if type(use_pcp) is not bool:
            raise TypeError("PCP startup flag must be boolean")
        self.use_pcp = use_pcp
        if any(type(value) is not int or value <= 0 for value in
                (tokens, source_max_model_len, indexer_max_logits_mb)):
            raise ValueError("GLM startup requires explicit positive constructor limits and indexer logits MiB")
        self.tokens, self.max_model_len, self.logits_mb = tokens, source_max_model_len, indexer_max_logits_mb

    def validate(self, *, rows, max_batched_tokens, source_max_model_len,
                 cache_capacity_tokens, slot_mapping, selection_source, prefill_attention_source):
        if (rows != self.tokens or max_batched_tokens != self.tokens
                or source_max_model_len != self.max_model_len
                or any(value is not None for value in (cache_capacity_tokens, slot_mapping,
                    selection_source, prefill_attention_source))):
            raise ValueError("GLM startup factory requires the full constructor batch and no request KV/slot/attention metadata")

    def attention(self, trace, model, pool, prefix, *, layer_index, tp_size,
                  workspace, rotary_cache, topk_buffer):
        return _GLMStartupAttention(trace, model, pool, prefix, layer_index=layer_index,
            tp_size=tp_size, workspace=workspace, rotary_cache=rotary_cache,
            topk_buffer=topk_buffer, factory=self)


class _GLMStartupAttention:
    """attention.forward prefix plus sparse indexer profile reservation.

    Same source linear operators and Q absorption as requests. The no-metadata
    branch passes no cache or slots to fused_norm_rope, reserves the indexer
    workspace, zeroes its existing output, and returns through o_proj.
    These storage-only nodes carry no timing/provider claim.
    """

    def __init__(self, trace, model, pool, prefix, *, layer_index, tp_size,
                 workspace, rotary_cache, topk_buffer, factory):
        from .traced_models import _source_linear, _v32_output_projection
        from .traced_operators import SymbolicBatchedLinear, SymbolicDSAQuery
        from .traced_sampling import StorageOnlyOps
        self.trace, self.model, self.pool, self.prefix = trace, model, pool, prefix
        self.layer_index = layer_index
        self.heads, self.factory, self.workspace = model.num_attention_heads // tp_size, factory, workspace
        self.topk_buffer, self.rope = topk_buffer, rotary_cache
        self.has_indexer = layer_index == model.num_hidden_layers or model.indexer_types[layer_index] == "full"
        self.ops = StorageOnlyOps(trace, prefix + ":startup", pool)
        path = f"model.layers.{layer_index}.self_attn"
        self.qkv = _source_linear(trace, model, pool, prefix + ":qkv-a", model.hidden_size,
            model.q_lora_rank + model.kv_lora_rank + model.qk_rope_head_dim, path + ".fused_qkv_a_proj")
        self.q_b = _source_linear(trace, model, pool, prefix + ":q-b", model.q_lora_rank,
            self.heads * (model.qk_nope_head_dim + model.qk_rope_head_dim), path + ".q_b_proj")
        self.q_absorb = SymbolicBatchedLinear(trace, prefix + ":q-absorb", pool,
            self.heads, model.qk_nope_head_dim, model.kv_lora_rank)
        self.o_proj = _v32_output_projection(trace, model, pool, prefix, layer_index, self.heads)
        self.wk, self.index_q = None, None
        if self.has_indexer:
            self.wk = _source_linear(trace, model, pool, prefix + ":wk-weights", model.hidden_size,
                model.index_head_dim + model.index_n_heads, path + ".indexer.wk_weights_proj")
            self.index_q = _source_linear(trace, model, pool, prefix + ":index-q", model.q_lora_rank,
                model.index_n_heads * model.index_head_dim, path + ".indexer.wq_b")
        dummy_q = trace.tensor(trace.unique_name("startup.dummy-index-q"), (1, 1, 1), "bf16", persistent=True)
        dummy_weights = trace.tensor(trace.unique_name("startup.dummy-index-weights"), (1, 1), "fp32", persistent=True)
        self.fused_q = SymbolicDSAQuery(trace, prefix + ":fused-q", pool, model,
            has_indexer=self.has_indexer, rotary_cache=rotary_cache, index_rotary_cache=rotary_cache,
            dummy_index_q=dummy_q, dummy_index_weights=dummy_weights)

    def _reserve_indexer(self):
        # indexer.get_max_prefill_buffer_size returns 40*runtime max len.
        # No divisor for GLM's uncompressed indexer. UINT8 dummy logits are
        # local to sparse_attn_indexer, while the workspace manager retains
        # its arena after the temporary views have been discarded.
        _reserve_glm_no_metadata_indexer(self.trace, self.model, self.prefix, self.workspace,
            self.factory.max_model_len, self.factory.logits_mb)

    def __call__(self, positions, hidden_states):
        trace, model, rows = self.trace, self.model, self.factory.tokens
        if hidden_states.shape != (rows, model.hidden_size) or positions.shape != (rows,):
            raise ValueError("GLM no-metadata startup attention requires its full constructor batch")
        qkv = self.qkv(hidden_states)[0]
        q_c, kv_c, k_pe = qkv.split((model.q_lora_rank, model.kv_lora_rank, model.qk_rope_head_dim))
        kw, index_k, index_weights = None, None, None
        if self.has_indexer:
            kw = self.wk(hidden_states)[0]
            index_k, index_weights = kw.split((model.index_head_dim, model.index_n_heads))
        output = trace.tensor(trace.unique_name(self.prefix + ":output"), (rows, self.heads * model.v_head_dim), "bf16")
        kv_out = trace.tensor(trace.unique_name(self.prefix + ":kv-out"), kv_c.shape, "bf16")
        rope_out = trace.tensor(trace.unique_name(self.prefix + ":rope-out"), k_pe.shape, "bf16")
        inputs = (positions, q_c, kv_c, k_pe, self.rope)
        if index_k is not None:
            inputs += (index_k,)
        writes = (kv_out, rope_out)
        if self.has_indexer:
            writes += (self.topk_buffer,)
            # V32 attention.py creates empty_like(index_k) under PCP even
            # when the startup probe has no attention metadata or cache.
            if self.factory.use_pcp:
                index_out = trace.tensor(trace.unique_name(self.prefix + ":index-k-out"), index_k.shape, "bf16")
                writes += (index_out,)
        q_c = self.ops.operation("no_metadata_fused_norm_rope", inputs, shape=q_c.shape,
            dtype="bf16", writes=writes)
        del writes
        q = self.q_b(q_c)[0].view_as_shape(rows, self.heads, model.qk_nope_head_dim + model.qk_rope_head_dim)
        q_nope, q_pe = q.split((model.qk_nope_head_dim, model.qk_rope_head_dim))
        ql_nope = self.q_absorb(q_nope.transpose(0, 1)).transpose(0, 1)
        index_q = None if self.index_q is None else self.index_q(q_c)[0].view_as_shape(
            rows, model.index_n_heads, model.index_head_dim)
        index_fp8, weights_out, mqa_q = self.fused_q(positions, q_pe, ql_nope, index_q, index_weights)
        if self.has_indexer:
            self._reserve_indexer()
        self.ops.operation("no_metadata_attention_zero_output", (), shape=output.shape, dtype=output.dtype, out=output)
        return self.o_proj(output)[0]


def _flashinfer_cutlass_scratch_bytes(rows, hidden, intermediate, topk, local_experts):
    """One FlashInfer 0.6.18.post1 SM90 block-FP8 MoE invocation.

    flashinfer_cutlass_fused_moe_binding.cu:getWorkspaceInfo allocates an
    independent arena when vLLM passes no workspace_buffer. Its BF16 × FP8
    specialization uses no TMA warp-specialized scratch or fused finalize.
    Buffers follow cutlass_fused_moe_kernels.cuh:getWorkspaceDeviceBufferSizes
    and common/workspace.h. Sizes use all M*topk assignments before filtering.
    """
    def aligned(size):
        return -(-size // 128) * 128

    # computeNumTokensPerBlock and the prefix-sum buffers.
    block = 32
    while block < 1024 and -(-rows // block) * local_experts > block:
        block *= 2
    counts = local_experts * -(-rows // block)
    routed = rows * topk
    maps = (3 * aligned(routed * 4)  # two permutation arrays and the binding's src_to_dest_map
        + 2 * aligned(counts * 4) + aligned(local_experts * rows * 4)
        + aligned((local_experts + 1) * 8) + 2 * aligned(local_experts * 8))
    # BF16 permuted inputs, post-gate and FC2 results alias. FC1 produces
    # both gate and up projections into a separate BF16 buffer.
    width = max(hidden, intermediate)
    inputs = aligned(routed * width * 2)
    outputs = aligned(routed * 2 * intermediate * 2)
    # fp8_blockscale_gemm.cu:getWorkspaceSizeBase quantizes only A. The
    # two GEMMs share the larger allocation. deep_gemm/scheduler.cuh pads
    # FP32 scale rows with compute_padded_offset.
    scale_rows = (routed + 31 * local_experts) // 32 * 32
    fp8 = -(-routed // 4) * 4 * width + scale_rows * -(-width // 128) * 4
    return maps + inputs + outputs + aligned(fp8)


class GLMCutlassStartupExperts:
    """Bind the FlashInfer scratch and modular output storage to one worker."""

    def __init__(self, experts, workspace, *, dispatched=False):
        if (not isinstance(workspace, ForwardWorkspace) or workspace.trace is not experts.trace
                or type(dispatched) is not bool or experts.weight_dtype != "fp8"
                or experts.expert_parallel_size * experts.expert_tp_size != experts.tp_size
                or experts.model.moe_intermediate_size % (128 * experts.expert_tp_size)):
            raise ValueError("GLM startup CUTLASS requires whole 128-wide blocks and a rank-local workspace")
        self.experts, self.workspace = experts, workspace
        self.dispatched = dispatched

    def __call__(self, hidden, weights, ids):
        # ModularKernel._allocate_buffers aliases fused_out with workspace13.
        # With dispatch the caller has already allocated the local result
        # before prepare. Only that result survives the sum-scatter and copy.
        fused_out, = self.workspace.get_simultaneous((hidden.shape, hidden.dtype))
        op = self.experts
        size = _flashinfer_cutlass_scratch_bytes(*hidden.shape, op.model.moe_intermediate_size // op.expert_tp_size,
            op.model.num_experts_per_tok, len(op.owned_experts))
        scratch = op.trace.tensor(op.trace.unique_name(op.name + ":flashinfer-scratch"), (size,), "uint8")
        output = op(hidden, weights, ids, out=fused_out if self.dispatched else None)
        del scratch
        return output


def trace_glm_startup_profile(model, pool, expert_routing, *, tokens, max_requests,
        source_max_model_len, workspace_initial_capacity_bytes, indexer_max_logits_mb,
        source_profile, include_mtp, num_speculative_tokens):
    """Full target, optional sequential NextN dummy forwards, then sampler.

    v0.30 eager startup on the actual layer owners. Draft forwards consume the
    constructor's full token buffers; they neither compact to request count
    nor sample/reject tokens, and do not recycle the previous pass's result.
    Routing remains an explicit conditional input, not a proven global bound.
    """
    from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import ScheduleStep, ScheduledRequest
    from .traced_sampling import VLLM030WorkerStorage, worker_profile_storage_forward
    config = pool.parallel_plan.config
    weight_dtype = _glm_source_weight_dtype(source_profile)
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
    ranges = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
    tp, pp = config.tensor_parallel_size, config.pipeline_parallel_size
    storage_supported = (HWSpec.source_contract_supported("vllm_0_30_sm90_block_fp8_storage", pool.hardware_id)
                         if weight_dtype == "fp8" else pool.hardware_id == "nvidia_h200")
    if (model.model_type != "glm_moe_dsa" or model.compute_dtype != "bf16"
            or model.weight_dtype != weight_dtype or not storage_supported
            or len(pool.ranks) != config.worker_count):
        raise NotImplementedError("GLM startup needs a supported BF16-compute source and matching physical workers")
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import mla_local_shape
    from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates
    dp = config.data_parallel_size
    # Independent replicas with a complete TP expert set have no DP expert exchange.
    from astermind.engine.compute.uni3sim.src.serving.parallelism.ep import dispatch_dimension, profile_expert_rows
    cp = config.context_parallel_size
    use_pcp = cp > 1
    # The no-metadata prefill probe never issues a decode or its KV exchange.
    # Actual decode workspaces and collectives are bound on the active ranks.
    if use_pcp and include_mtp:
        raise NotImplementedError("GLM PCP startup requires a target-only model")
    exchange = dispatch_dimension(config) is not None
    shape = mla_local_shape(model, pool.parallel_plan, 0)
    moe_sp = shape["moe_sequence_parallel"]
    dispatched_rows = profile_expert_rows(model, config, tokens)
    if (type(include_mtp) is not bool or type(num_speculative_tokens) is not int
            or (include_mtp and num_speculative_tokens < 1) or (not include_mtp and num_speculative_tokens != 0)):
        raise NotImplementedError("GLM startup requires target-only depth0 or a positive sequential eager MTP depth")
    factory = GLMStartupAttentionFactory(tokens=tokens, source_max_model_len=source_max_model_len,
        indexer_max_logits_mb=indexer_max_logits_mb, use_pcp=use_pcp)
    if (type(max_requests) is not int or max_requests <= 0 or source_max_model_len > model.max_position_embeddings
            or not isinstance(expert_routing, ExpertRoutingInput)
            or not isinstance(workspace_initial_capacity_bytes, tuple)
            or len(workspace_initial_capacity_bytes) != len(pool.ranks)
            or any(type(size) is not int or size < 0 for size in workspace_initial_capacity_bytes)):
        raise ValueError("GLM startup requires explicit request/context limits, routing and per-rank workspace history")
    batch = min(tokens, max_requests)
    lengths = (tokens // batch,) * (batch - 1) + (tokens // batch + tokens % batch,)
    if max(lengths) > source_max_model_len:
        raise ValueError("GLM startup context must cover every dummy query")
    step = ScheduleStep("glm-startup-profile", pool.name, tuple(ScheduledRequest(str(i), "prefill", q, 0)
        for i, q in enumerate(lengths)))
    invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    resolutions = _source_expert_resolutions(model, step, pool, expert_routing, invocations, dispatched_rows)
    draft_resolution = None
    if include_mtp:
        draft_resolution = expert_routing.resolve(step_id=step.step_id, layer_index=None,
            moe_invocation_id=f"{step.step_id}:mtp-pass-0:moe", schedule_step_sha256=schedule_step_sha256(step),
            tokens=dispatched_rows, num_experts=model.num_experts, topk=model.num_experts_per_tok,
            model_config_sha256=model.config_sha256, pool_name=pool.name, tensor_parallel_size=tp,
            expert_parallel_size=config.expert_parallel_size,
            expert_rank_group=(pool.parallel_plan.rank_groups.for_rank(
                "expert", pool.physical_ranks_for_pipeline_stage(pp - 1)[0])
                if config.independent_expert_axis and config.enable_expert_parallel else
                pool.physical_ranks_for_pipeline_stage(pp - 1) if config.enable_expert_parallel
                else (pool.physical_ranks_for_pipeline_stage(pp - 1)[0],)),
            expert_placement_strategy="linear",
            moe_layer_ordinal=sum(model.layer_uses_moe(layer) for layer in range(model.num_hidden_layers)),
            assumption_model_semantics_sha256=(model.expert_routing_assumption_semantics_sha256
                if expert_routing.source_kind == "explicit_assumption" else None))
    traces = tuple(ForwardTrace(rank=rank, namespace=f"glm-startup:rank-{rank}") for rank in pool.ranks)
    ranks = pool.parallel_plan.rank_groups
    collective = None if tp == 1 else pool.collective_for("all_reduce")
    gather = None if tp == 1 else pool.collective_for("all_gather")

    def groups(kind, partitions):
        return {members: ForwardCollectiveGroup(tuple(traces[r] for r in members),
            namespace=(step.step_id if cp == dp == pp == 1 and not config.independent_expert_axis
                else f"{step.step_id}:{kind}{i}"))
            for i, members in enumerate(partitions) if len(members) > 1}

    tensor = groups("tp", ranks.tensor)
    contexts = groups("cp", ranks.context) if exchange else {}
    data = groups("dp", ranks.data) if exchange else {}
    expert = groups("ep", ranks.expert) if data and config.enable_expert_parallel else {}
    subgroups = (*tensor.values(), *contexts.values(), *data.values(), *expert.values())

    independent = config.independent_expert_axis and config.enable_expert_parallel

    def rank_profile(trace, stage, incoming):
        rank = pool.ranks.index(trace.rank)
        capacity = workspace_initial_capacity_bytes[rank]
        expert_rank = rank_coordinates(config, rank).expert if independent else None
        expert_tp = config.expert_tensor_parallel_size if independent else None
        group = tensor[ranks.for_rank("tensor", rank)] if tp > 1 else None
        context = None
        if exchange:
            from .traced_glm_pcp import GLMPCPContext
            coords = rank_coordinates(config, rank)
            context = GLMPCPContext(None, coords.context,
                contexts[ranks.for_rank("context", rank)] if contexts else None,
                pool.collective_for("all_gather") if contexts else gather,
                dispatch=pool.collective_for("all_gatherv"), combine=pool.collective_for("reduce_scatterv"),
                tensor_group=group, tensor_collective=collective,
                data_group=data[ranks.for_rank("data", rank)] if data else None,
                data_parallel_rank=coords.data, physical_rows_by_data_rank=(tokens,) * dp,
                request_rows_by_data_rank=(0,) * dp, sequence_parallel=shape["model_sequence_parallel"],
                moe_sequence_parallel=moe_sp, dummy_run=True,
                expert_group=expert[ranks.for_rank("expert", rank)] if expert else None)
        network = DeepseekV32Model(trace, model, pool.name, group, collective, token_ids=(0,) * tokens,
            hardware_id=pool.hardware_id,
            q_lens=lengths, kv_lens=lengths, request_phases=("prefill",) * batch, slot_mapping=None,
            cache_capacity_tokens=None, source_max_model_len=source_max_model_len, max_batched_tokens=tokens,
            resolutions=resolutions, invocation_ids=invocations, workspace_initial_capacity_bytes=capacity,
            selection_source=None, source_profile=source_profile, prefill_attention_source=None,
            model_input_order=None, startup_attention_factory=factory, layer_range=ranges[stage],
            expert_parallel_size=config.expert_parallel_size,
            expert_rank=expert_rank, expert_tp_size=expert_tp, pcp_context=context)
        worker = VLLM030WorkerStorage(trace, tokens=tokens, max_requests=max_requests,
            inputs_embeds_size=model.hidden_size, dtype=model.compute_dtype)
        def target(input_ids, positions):
            return network(input_ids, positions, intermediate_tensors=incoming)

        if not network.last_stage:
            # GPUModelRunner._dummy_run returns IntermediateTensors on
            # non-final stages. Only the device index vector is constructed.
            # IntermediateTensors.__getitem__ has no tensor-index gather.
            trace.checkpoint("worker.profile.begin")
            outputs = target(worker.input_ids, worker.positions)
            indices = trace.tensor("profile.logit_indices", (batch,), "int64")
            del indices, outputs
            trace.checkpoint("worker.profile.end")
            return
        head = (SymbolicLinear(trace, "profile.lm-head", pool.name, model.hidden_size, model.vocab_size,
            kind=OperatorType.LM_HEAD) if group is None else SymbolicTPLogitsProcessor(trace, "profile.lm-head", pool.name,
                hidden_size=model.hidden_size, vocab_size=model.vocab_size, group=group, config=gather))
        draft_forward = None
        if include_mtp:
            draft_ids = trace.tensor("profile.mtp.input_ids", (tokens,), "int32", persistent=True)
            draft_pos = trace.tensor("profile.mtp.positions", (tokens,), "int64", persistent=True)
            draft_hidden = trace.tensor("profile.mtp.hidden_states", (tokens, model.hidden_size), "bf16", persistent=True)
            draft_embeds = trace.tensor("profile.mtp.inputs_embeds", (tokens, model.hidden_size), "bf16", persistent=True)
            draft_arange = trace.tensor("profile.mtp.arange", (max(max_requests + 1, tokens),), "int32", persistent=True)
            draft_backup = trace.tensor("profile.mtp.backup_next_token_ids", (max_requests,), "int32", persistent=True)
            draft_slots = trace.tensor("profile.mtp.slot_mapping", (tokens,), "int64", persistent=True)
            draft_topk = trace.tensor("profile.mtp.topk", (tokens, model.index_topk), "int32", persistent=True)
            predictor = DeepseekV32MTPPredictorLayer(trace, model, pool.name, "profile.mtp", group=group,
                collective=collective, gather=gather, input_token_ids=(0,) * tokens, q_lens=lengths, kv_lens=lengths,
                request_phases=("prefill",) * batch, slots=None, cache_capacity_tokens=None,
                resolution=draft_resolution, invocation_id=f"{step.step_id}:mtp-pass-0:moe", source_profile=source_profile,
                source_max_model_len=source_max_model_len, max_batched_tokens=tokens, workspace=network.workspace,
                topk_buffer=draft_topk, cache=None, index_cache=None, rotary_cache=network.rotary_cache,
                index_rotary_cache=network.index_rotary_cache, slot_tensor=None, indexer_type="full",
                prefill_attention_source=None, selection_source=None, startup_attention_factory=factory,
                expert_parallel_size=config.expert_parallel_size,
                expert_rank=expert_rank, expert_tp_size=expert_tp, pcp_context=context)

            def draft_forward():
                trace.checkpoint("worker.drafter.begin")
                for index in range(num_speculative_tokens):
                    trace.checkpoint(f"worker.drafter.pass-{index}.begin")
                    # The return value is discarded before the next call.
                    predictor(draft_ids, draft_pos, draft_hidden, position_values=(0,) * tokens)
                    trace.checkpoint(f"worker.drafter.pass-{index}.end")
                trace.checkpoint("worker.drafter.end")

        compute_logits = (lambda x: head(x)[0]) if group is None else head
        trace.checkpoint("worker.profile.begin")
        worker_profile_storage_forward(trace, target, compute_logits, input_ids=worker.input_ids,
            positions=worker.positions, query_lengths=lengths,
            sampler_profile="vllm_0_30_pytorch_sort_mixed_no_logprobs_fp32_noise",
            pool_name=pool.name, drafter_dummy_run=draft_forward)
        trace.checkpoint("worker.profile.end")

    if pp == 1:
        if tp == 1:
            for trace in traces:
                rank_profile(trace, 0, None)
        else:
            for members in ranks.tensor:
                local = tensor[members].traces
                _trace_replicated_tensor_source(model, local, tensor[members],
                    tuple(workspace_initial_capacity_bytes[rank] for rank in members),
                    config.expert_parallel_size, lambda trace, _: rank_profile(trace, 0, None),
                    shared_expert_rank=rank_coordinates(config, members[0]).expert if independent else None,
                    replicated=not exchange and config.sequence_parallel_size == 1)
        if dp == 1:
            if use_pcp or config.independent_expert_axis and config.enable_expert_parallel:
                return ForwardCollectiveGroup(traces, namespace=f"{step.step_id}:joined",
                    subgroups=subgroups)
            return traces[0] if tp == 1 else tensor[ranks.tensor[0]]
    else:
        for replica in range(dp):
            stages = tuple(sorted((members for members in ranks.tensor
                if rank_coordinates(config, members[0]).data == replica),
                key=lambda members: rank_coordinates(config, members[0]).pipeline))
            if use_pcp or independent:
                stage_groups = []
                for stage in range(pp):
                    owners = tuple(members for members in stages
                        if rank_coordinates(config, members[0]).pipeline == stage)
                    stage_groups.append(ForwardCollectiveGroup(
                        tuple(traces[r] for members in owners for r in members),
                        namespace=f"{step.step_id}:dp{replica}:pp{stage}",
                        subgroups=tuple(tensor[members] for members in owners if len(members) > 1)))
                pipeline = ForwardPipelineGroup(
                    tuple(trace for group in stage_groups for trace in group.traces),
                    namespace=f"{step.step_id}:dp{replica}", collective_groups=tuple(stage_groups))
            else:
                pipeline = ForwardPipelineGroup(tuple(traces[r] for members in stages for r in members),
                    namespace=f"{step.step_id}:dp{replica}",
                    collective_groups=tuple(tensor[members] for members in stages) if tp > 1 else ())
            _run_vllm030_pipeline_stages(pipeline, pool, rows=tokens, hidden_size=model.hidden_size,
                max_batched_tokens=tokens, run_stage=rank_profile, dummy_run=True, declare_external_dummy_inputs=True)
        if dp == 1 and not contexts:
            return pipeline
    return ForwardCollectiveGroup(traces, namespace=f"{step.step_id}:joined", subgroups=subgroups)


class _GLMMTPSourceProgram(_GLMDecodeSourceProgram):
    """Private fixed-branch issuer, built from one complete source recording.

    Record all target layers and proposer passes once. If their cache
    allocations have no aliases, derive the dynamic slots directly from
    that recording. Otherwise keep the existing prefix-based view checks.
    Every layer's actual routing is resolved independently.
    """

    def source_unchanged(self):
        return self.guard.unchanged()

    def supports_vector_update(self, node):
        return (node.kind is OperatorType.VECTOR and node.variant == 'vllm_mtp_eager'
            and node.attributes['source_component'] == 'vllm_0_30_symbolic_mtp_eager'
            and node.attributes['model_execution_version'] == 'vllm_0_30_0'
            and ('source_geometry_program' not in node.attributes
                or node.attributes['source_geometry_program'] == 'vllm_0_30_torch_2_13_cuda_source'))

    @staticmethod
    def create(source, model, pool, *, num_drafts, build_prefix):
        from . import traced_sampling
        program = _GLMMTPSourceProgram(source, model, pool)
        program.num_drafts = num_drafts
        program.guard = _DenseMetadataSourceGuard((__name__, traced_sampling.__name__))
        parameters = program._parameter_slots()
        if parameters is not None:
            program.mtp_parameters, program.mtp_storage = parameters
            program.mtp_prefix = program.source
            return program

        prefix = build_prefix()
        program.mtp_prefix = prefix
        def layout(view):
            return (view.allocation_id,view.offset_bytes,view.shape,view.strides_bytes,view.dtype,view.element_bytes)
        bindings=[]
        for full,current in zip(source.traces,prefix.traces,strict=True):
            by_layout={}
            for name,view in full._views.items():
                key=layout(view)
                if key not in by_layout:
                    by_layout[key]=[]
                by_layout[key].append(name)
            origins={}
            for name,view in current._views.items():
                key=layout(view)
                if key in by_layout:
                    if key not in origins:
                        origins[key]=[]
                    origins[key].append(name)
            # Record alias groups rather than their Cartesian product. All
            # current aliases must still agree before any target is rebound.
            bindings.append(tuple((key,tuple(names),tuple(by_layout[key]))
                for key,names in origins.items()))
        program.mtp_view_bindings=tuple(bindings)
        return program

    def _parameter_slots(self):
        model = self.model
        parameters, caches = {}, []
        draft_passes = {f'mtp-pass-{i}': i for i in range(self.num_drafts)}
        for slot, (trace, local) in enumerate(zip(self.source.traces, self.local_graphs, strict=True)):
            nodes = []
            views = trace._views
            for name, node in local.nodes_by_id.items():
                attrs=node.attributes
                if 'embedding_token_ids' in attrs:
                    role=name[len(trace.namespace)+1:]
                    if role=='embedding':
                        nodes.append((name,'embedding',-1))
                    elif role.endswith(':embedding') and role[:-len(':embedding')] in draft_passes:
                        nodes.append((name,'embedding',draft_passes[role[:-len(':embedding')]]))
                    else:
                        return None
                if 'kv_lens' in attrs:
                    role=name[len(trace.namespace)+1:]
                    if (node.kind is not OperatorType.EAGER_ATTN
                            or not role.endswith((':attention:indexer',':attention:sparse'))
                            or not role.startswith(('layer-','mtp-pass-'))):
                        return None
                    # Pass zero has the same query shape as the target,
                    # but skipped writes can shorten its valid history.
                    stage = draft_passes[role.split(':')[0]] if role.startswith('mtp-pass-') else -1
                    nodes.append((name, 'attention', stage))
                if 'operation' in attrs:
                    operation=attrs['operation']
                    if operation in ('rejection','prepare_next_padded'):
                        nodes.append((name,operation,0))
                    if operation in ('gather','scatter'):
                        view_id = attrs['symbolic_tensor_inputs'][1]
                        index = views[view_id]
                        if index.view_id != view_id:
                            return None
                        if index.allocation_id.endswith(':token_indices_to_sample'):
                            nodes.append((name,'retained',0))
            matrices = tuple(name for name in trace._allocations
                if name.endswith((':cache', ':index-cache', ':mtp.kv-cache', ':mtp.index-cache')))
            if (sum(role == 'embedding' for _, role, _ in nodes) != self.num_drafts + 1
                    or len(matrices) != model.num_hidden_layers + model.indexer_types.count('full') + 2):
                return None
            caches.append(matrices)
            for name, role, stage in nodes:
                node = local.node(name)
                # Share parameter *writes* only across identical original
                # dimensions and metadata programs. Physical layer/rank ports
                # and the compiler's actual node contracts stay independent.
                key = name
                if role == 'attention':
                    fields = ('kv_lens', 'topk_capacity', 'selected_kv_lens', 'reused_selection_kv_lens',
                        'source_decode_metadata_program', 'source_logical_q_lens', 'source_logical_kv_lens',
                        'source_logical_request_phases', 'source_metadata_scope')
                    key = (role, stage, tuple(node.shape.items()),
                           tuple((k, node.attributes[k]) for k in fields if k in node.attributes))
                if key not in parameters:
                    parameters[key] = (node, role, stage, [])
                parameters[key][3].append((slot, name))
        storage = self.source.persistent_row_binding(self.local_graphs, caches)
        if storage is None:
            return None
        slots = tuple((node, role, stage, tuple(targets))
                      for node, role, stage, targets in parameters.values())
        return slots, storage

    def parameter_prefix(self, *, input_ids, drafts, ordering, kv_lens, draft_lens,
                         selected, retained, arena_size, verified, accepted):
        """Rebind the guarded decode parameters of the complete source.

        This is metadata, not a partial predicted model. The full recorded
        target and all drafts still bind and lower below, including fresh
        routing for every MoE invocation. Workspace capacity is in the key.
        """
        if 'mtp_parameters' not in self.__dict__:
            return None
        updates = []
        for node, role, stage, targets in self.mtp_parameters:
            if role=='embedding':
                attrs={'embedding_token_ids':input_ids if stage==-1 else drafts[stage]}
                if 'symbolic_model_input_order' in node.attributes:
                    attrs['symbolic_model_input_order']=ordering
                shape={}
            elif role=='attention':
                lengths = (kv_lens if stage == -1 else draft_lens if stage == 0
                           else tuple(length + stage for length in selected))
                flattened = {}
                if ('source_decode_metadata_program' in node.attributes and node.attributes['source_decode_metadata_program']
                        == 'vllm_0_30_sm90_k5_prepared_q1_decode'):
                    _, lengths, _, flattened = _dsa_flattened_decode_metadata(self.model,
                        node.attributes['source_logical_q_lens'], lengths,
                        node.attributes['source_logical_request_phases'], self.num_drafts, prepared_indexer=True)
                shape={'kv_len':max(lengths)}
                attrs={'kv_lens':lengths, **flattened}
                if 'selected_kv_lens' in node.attributes:
                    chosen=tuple(min(self.model.index_topk,length) for length in (
                        selected if 'reused_selection_kv_lens' in node.attributes else lengths))
                    shape['topk']=max(chosen)
                    attrs['selected_kv_lens']=chosen
                else:
                    # Indexer has no selected_kv_lens. Its source top-k
                    # grows while the local draft history is still short.
                    shape['topk'] = min(node.attributes['topk_capacity'], max(lengths))
                if 'reused_selection_kv_lens' in node.attributes:
                    attrs['reused_selection_kv_lens']=selected
            elif role=='rejection':
                shape,attrs={},dict(verified_tokens=verified,accepted_tokens=accepted)
            elif role=='prepare_next_padded':
                shape,attrs={},dict(valid_sampled_counts=tuple(count+1 for count in accepted))
            elif role=='retained':
                shape,attrs={},dict(selected_indices=retained)
            else:
                raise RuntimeError('unknown compiled MTP parameter role')
            shape = {k: v for k, v in shape.items() if node.shape[k] != v}
            attrs = {k: v for k, v in attrs.items() if node.attributes[k] != v}
            if shape or attrs:
                updates.append((targets, shape, attrs))
        return updates, arena_size

    @staticmethod
    def bind_views(current, prior, view_bindings):
        from astermind.engine.compute.uni3sim.src.kernel.memory_access import TensorView
        updates={}
        for old_layout,origins,targets in view_bindings:
            view=current._views[origins[0]]
            layout=(view.allocation_id,view.offset_bytes,view.shape,
                view.strides_bytes,view.dtype,view.element_bytes)
            for origin in origins:
                alias=current._views[origin]
                if (type(alias) is not TensorView or "_region" not in alias.__dict__
                        or alias.allocation_id != prior._views[origin].allocation_id
                        or (alias.allocation_id,alias.offset_bytes,alias.shape,
                            alias.strides_bytes,alias.dtype,alias.element_bytes) != layout):
                    return None
            if layout != old_layout:
                for target in targets:
                    updates[target]=view.with_identity(target,view.allocation_id)
        return updates

    @staticmethod
    def bind(program, prefix, resolutions, invocations, draft_resolutions, step, *, parameters=None):
        from copy import copy
        import weakref
        from .traced_models import _GLMDecodeSourceBinding
        if not program.source_unchanged():
            return None
        routes = {f'layer-{i}:mlp:routed': (resolutions[i], invocations[i])
            for i in range(program.model.num_hidden_layers) if program.model.layer_uses_moe(i)}
        routes.update({f'mtp-pass-{i}:decoder:mlp:routed':
            (draft_resolutions[i], f'{step.step_id}:mtp-pass-{i}:moe') for i in range(program.num_drafts)})
        experts, reductions = program.route_parameters(routes)
        if parameters is not None:
            updates, arena_size = parameters
            updates.extend(experts)
            result = program.mtp_storage.bind(updates, arena_size, reductions=reductions)
            graph = result.graph
            object.__setattr__(graph, '_glm_decode_binding', _GLMDecodeSourceBinding(
                weakref.ref(program), weakref.ref(graph), graph.node_binding, ()))
            return result
        result, traces, changed = copy(program.source), [], {}
        # Tensor ports/graph edges are the recorded full program. The short
        # metadata prefix has a different final target producer; never copy it.
        ports = {'symbolic_tensor_inputs','symbolic_tensor_outputs','symbolic_parameter_inputs'}
        for template, current, prior, view_bindings in zip(
                program.source.traces, prefix.traces, program.mtp_prefix.traces,
                program.mtp_view_bindings, strict=True):
            if (set(current._nodes) != set(prior._nodes) or set(current._allocations) != set(prior._allocations)
                    or set(current._views) != set(prior._views)):
                return None
            trace = copy(template)
            trace._nodes,trace._allocations,trace._views = dict(template._nodes),dict(template._allocations),dict(template._views)
            for name,node in current._nodes.items():
                old = prior._nodes[name]
                if ((node.kind,node.pool_name,node.rank,node.dtype,node.variant,set(node.shape),set(node.attributes))
                        != (old.kind,old.pool_name,old.rank,old.dtype,old.variant,set(old.shape),set(old.attributes))
                        or any(node.attributes[k] != old.attributes[k] for k in ports if k in node.attributes)):
                    return None
                shape = {k:v for k,v in node.shape.items() if v != old.shape[k]}
                attrs = {k:v for k,v in node.attributes.items() if k not in ports and v != old.attributes[k]}
                if node.kind is OperatorType.FUSED_MOE:
                    attrs = {}
                if shape or attrs:
                    trace._nodes[name] = template._nodes[name].with_updates(shape,attrs)
                    changed[name] = trace._nodes[name]
            for layer in range(program.model.num_hidden_layers):
                base = trace.qualify(f'layer-{layer}')
                for role in (('attention:sparse','attention:indexer') if program.model.indexer_types[layer]=='full' else ('attention:sparse',)):
                    origin = current._nodes[current.qualify('layer-0:'+role)]
                    prior_node = prior._nodes[prior.qualify('layer-0:'+role)]
                    shape = {k:v for k,v in origin.shape.items() if v != prior_node.shape[k]}
                    attrs = {k:v for k,v in origin.attributes.items() if k not in ports and v != prior_node.attributes[k]}
                    name = base+':'+role
                    if shape or attrs:
                        trace._nodes[name] = template._nodes[name].with_updates(shape,attrs)
                        changed[name] = trace._nodes[name]
            for name,current_allocation in current._allocations.items():
                if name not in template._allocations:
                    return None
                old = template._allocations[name]
                trace._allocations[name] = current_allocation.with_lifetime(name,old.allocated_event,old.freed_event)
            view_updates=program.bind_views(current,prior,view_bindings)
            if view_updates is None:
                return None
            trace._views.update(view_updates)
            traces.append(trace)
        result.traces = tuple(traces)
        program.bind_routes(result, changed, experts, reductions)
        result._recorded_graph = program.graph.with_node_updates(changed)
        graph = result._recorded_graph
        object.__setattr__(graph,'_glm_decode_binding',_GLMDecodeSourceBinding(
            weakref.ref(program),weakref.ref(graph),graph.nodes,tuple(changed.values())))
        return result


def _mtp_sequence_values(values, model, stage, q, kv, phases, depth, capacity, prior):
    from .traced_operators import _dsa_source_phase, _indexer_prefill_chunks
    phase = _dsa_source_phase(q, kv, phases, "force_sparse_mqa", depth, flattened_decode=True)
    iq, ik, ip, flattened = _dsa_flattened_decode_metadata(model, q, kv, phases, depth, prepared_indexer=True)
    selected = tuple(min(model.index_topk, length) for length in (kv if prior is None else prior))
    fields = dict(q=q, kv=kv, query=max(q), history=max(kv), topk=min(model.index_topk, max(kv)),
        selected=selected, selected_topk=max(selected), index_q=iq, index_kv=ik,
        index_phases=ip, index_batch=len(iq), index_query=max(iq), **flattened)
    if phase != "decode":
        fields["chunks"] = _indexer_prefill_chunks(iq, ik, ip)
    for role in ("full", "shared"):
        fields["remap:" + role] = _sparse_remap(q, capacity, model.num_attention_heads // len(values["participants"]),
            role, prior is not None)
    values.update((f"{stage}:{key}", value) for key, value in fields.items())


def _mtp_resolver(read):
    def resolve(value):
        if type(value) is _SourceAxis:
            assigned = read(value.name) if type(value.name) is str else prod(map(read, value.name))
            return assigned if value.scale == 1 else value.scale * assigned
        if type(value) is tuple:
            return tuple(map(resolve, value))
        return value

    return resolve


def _mtp_immutable(value):
    if type(value) is tuple:
        return all(map(_mtp_immutable, value))
    if type(value) is _SourceAxis:
        return (type(value.scale) is int and type(value.bias) is int
            and (type(value.name) is str or type(value.name) is tuple
                and all(type(key) is str for key in value.name)))
    # Do not conflate, for example, an integer width and a float.
    return value is None or type(value) is str or type(value) is int


def _mtp_layout_slots(layouts):
    """Group immutable collective declarations, never their resolved dimensions."""
    if type(layouts) is not dict:
        return None
    ordered = tuple(layouts.values())
    if not all(map(_mtp_immutable, ordered)):
        return None
    slots = {}
    for shape in ordered:
        if shape not in slots:
            slots[shape] = len(slots)
    if len(slots) == len(ordered):
        return None
    return ordered, tuple(slots), tuple(map(slots.__getitem__, ordered))


def _mtp_layouts(layouts, slots, resolve):
    if slots is not None and type(layouts) is dict and not _BYPASS_REUSE.get():
        ordered, shapes, positions = slots
        # Check every port. The current dict supplies the names and their order.
        if len(layouts) == len(ordered) and all(map(is_, layouts.values(), ordered)):
            current = tuple(map(resolve, shapes))
            return dict(zip(layouts, map(current.__getitem__, positions), strict=True))
    return {name: resolve(shape) for name, shape in layouts.items()}


def _mtp_packet_overrides(ports):
    """Identify writes that must be issued separately on each worker."""
    first = ports[0][1]
    # Keep all partition-specific routes local, including histogram checks.
    shared = tuple((recipe[2] is None or recipe[2][1] is None) and _mtp_immutable(recipe)
        for recipe in first)
    overrides = {}
    for _, instructions in ports[1:]:
        if instructions is first or id(instructions) in overrides or len(instructions) != len(first):
            continue
        changed = tuple(i for i, recipe in enumerate(instructions)
            if not shared[i] or not _mtp_immutable(recipe) or recipe != first[i])
        if len(changed) < len(first):
            overrides[id(instructions)] = instructions, first, changed
    return MappingProxyType(overrides)


def _mtp_rank_packets(instructions, entered, packet, overrides, packets):
    """Bind a whole rank from immutable writes made in this frame only."""
    if _BYPASS_REUSE.get() or type(entered) is not int:
        return tuple(map(packet, instructions))
    key = id(instructions), entered
    if key in packets:
        return packets[key][1]
    values = None
    if id(instructions) in overrides:
        original, first, changed = overrides[id(instructions)]
        source = id(first), entered
        if instructions is original and source in packets:
            values = list(packets[source][1])
            for i in changed:
                values[i] = packet(instructions[i])
    # Keep the source alive for as long as its identity is a key.
    result = tuple(map(packet, instructions)) if values is None else tuple(values)
    packets[key] = instructions, result
    return result


def _bind_mtp_source(branch, model, step, namespace, *, storage_cache, storage_namespace,
                     q, kv, phases, ids, ordering, drafts, verified, accepted,
                     discarded, retained, positions, selected, draft_lens, arena, resolutions,
                     invocations, draft_resolutions, capacity, workspace):
    """Bind real query rows, accepted prefixes, latent histories, samples and route certificates."""
    from copy import copy
    from .traced_forward import (_SourceFrameNodes, _SourceParameterSlots, _bind_eager_namespace,
        _bind_native_storage, _issue_source_frame, _source_rank_frame)
    from .traced_operators import SymbolicRoutedExperts
    depth, rows, batch = len(drafts), sum(q), len(q)
    selected_rows, targets, bonuses = _mtp_sample_rows(q, verified)
    values = dict(T=rows, B=batch, B_plus_one=batch + 1, shifted_rows=rows - 1, ids=ids, arena=arena,
        ordering=ordering, previous_rows=tuple(index + 1 for index in targets), selected_rows=selected_rows,
        targets=targets, bonus=bonuses, sample_rows=len(selected_rows), target_rows=sum(verified), rejection_width=max(verified) + 1,
        verified=verified, accepted=accepted, discarded=discarded, retained=retained,
        valid_counts=tuple(0 if skip else n + 1 for skip, n in zip(discarded, accepted, strict=True)),
        prior_selection=selected, participants=branch.source.participants)
    _mtp_sequence_values(values, model, -1, q, kv, phases, depth, capacity, None)
    routes = {f"{branch.source.namespace}:layer-{i}:moe": (resolutions[i], invocations[i], rows)
        for i in range(model.num_hidden_layers) if model.layer_uses_moe(i)}
    for i, (tokens, resolution) in enumerate(zip(drafts if draft_resolutions else (), draft_resolutions, strict=True)):
        values[f"ids:{i}"] = tokens
        values[f"masked:positions:{i}"] = positions.count(0) if i == 0 else 0
        sequence = (q, draft_lens, phases) if i == 0 else (
            (1,) * batch, tuple(n + i for n in selected), ("decode",) * batch)
        prior = selected if i and model.index_share_for_mtp_iteration else None
        _mtp_sequence_values(values, model, i, *sequence, depth, capacity, prior)
        routes[f"{branch.source.namespace}:mtp-pass-{i}:moe"] = (
            resolution, f"{step.step_id}:mtp-pass-{i}:moe", len(tokens))

    resolve = _mtp_resolver(values.__getitem__)
    projections = None if _BYPASS_REUSE.get() else {}

    def packet(recipe):
        dims, attrs, route = recipe
        fields = {k: resolve(v) for k, v in attrs}
        if route is not None:
            invocation, owned = route
            resolution, current, count = routes[invocation]
            if owned is None:
                fields["moe_invocation_id"] = current
            else:
                fields.update(SymbolicRoutedExperts._bound_routing_fields(
                    model, count, resolution, current, owned, projections))
        # Both maps are private to this write. Seal them before another
        # worker can use them, without copying them at the slot boundary.
        return MappingProxyType({k: resolve(v) for k, v in dims}), MappingProxyType(fields)

    # Ranks with exactly the same operands can share immutable parameter
    # packets for this frame. Their node identities and storage stay local.
    packets = {}

    def worker(rank, recipe, storage, entered):
        layout, instructions = recipe
        memory, origins = storage
        source = memory.source
        current = copy(source)
        # A resident lane can serve several reachable high-watermarks.
        # Bind its real allocation size and final capacity together.
        if "_mtp_resident_workspace" in vars(source):
            if entered <= 0:
                raise ValueError("resident workspace needs the current rank's positive capacity")
            values["workspace_bytes"] = entered
            current._workspace_capacities = {"worker.workspace": entered}
        writes = _mtp_rank_packets(instructions, entered, packet, branch._mtp_packet_overrides, packets)
        updates = _SourceParameterSlots._from_immutable_packets(layout, writes)
        current._nodes = _source_rank_frame(rank, updates)
        allocations, views = _mtp_storage_inputs(memory, origins, values)
        if not _bind_native_storage(memory, current, allocations, views, private_inputs=True):
            raise ValueError("MTP source lost rank-local storage or its live view extents")
        current._recorded_graph = current._nodes, None
        return current

    source = branch.source
    result = copy(source)
    storage_ports = branch._mtp_storage[workspace]
    result.traces = tuple(worker(rank, recipe, storage, entered) for rank, recipe, storage, entered in zip(
        branch.rank_programs, branch._mtp_ports, storage_ports, workspace, strict=True))
    layout, instructions = branch._eager_axes
    updates = _SourceParameterSlots._from_immutable_packets(layout, tuple(map(packet, instructions)))
    result._layouts = _mtp_layouts(source._layouts, branch._mtp_layout_slots, resolve)
    result._contracts = _SourceFrameNodes(source._contracts, updates)
    joined = _SourceFrameNodes(branch._mtp_collectives, updates)
    result._recorded_graph = _issue_source_frame(branch, result, joined)
    # A branch can have multiple workspace layouts. Bind the actual rank
    # snapshots before qualifying events and public ports for this step.
    storage_cache.bind_capture_group(branch, result, storage_namespace,
        storage_programs=tuple(memory for memory, _ in storage_ports))
    return _bind_eager_namespace(result, namespace)


def _mtp_storage_dependencies(roots, sites, origins, keys):
    """Record which input dimensions drive each view and its backing."""
    from .traced_forward import _AllocationSite, _ViewSite

    if type(origins) is not tuple or any(type(key) is not str for key in keys):
        return None
    bits = {key: 1 << i for i, key in enumerate(keys)}
    axes = {}
    entries = []
    for name in origins:
        view = sites[name]
        if (type(view) is not _ViewSite or type(view.shape) is not tuple
                or type(view.strides_bytes) is not tuple or type(view.allocation_id) is not str
                or type(view.view_id) is not str or type(name) is not str
                or type(view.dtype) is not str or type(view.element_bytes) is not int):
            return None
        backing = None
        size = None
        if view.allocation_id == name:
            root = roots[name]
            if (type(root) is not _AllocationSite or type(root.device_id) is not str
                    or type(root.memory_domain) is not str or type(root.allocation_id) is not str
                    or type(root.allocated_event) is not str
                    or root.freed_event is not None and type(root.freed_event) is not str):
                return None
            size = root.size_bytes
            backing = root, size, root.device_id, root.memory_domain
        mask = 0
        for field in (*view.shape, *view.strides_bytes, view.offset_bytes, size):
            if field is None or type(field) is int:
                continue
            if type(field) is not _SourceAxis or not _mtp_immutable(field):
                return None
            axes[id(field)] = field, field.name, field.scale, field.bias
            for key in ((field.name,) if type(field.name) is str else field.name):
                mask |= bits[key]
        layout = view.shape, view.strides_bytes, view.offset_bytes, view.dtype, view.element_bytes
        entries.append((mask, name, view, layout, backing))
    return tuple(axes.values()), tuple(entries)


def _mtp_resize_storage(dependencies, values, previous, current, allocations, views):
    """Rebind all affected records, in the source's original order."""
    axes, entries = dependencies
    for axis, name, scale, bias in axes:
        if axis.name is not name or axis.scale is not scale or axis.bias is not bias:
            return None
    changed = 0
    for i, (old, new) in enumerate(zip(previous, current, strict=True)):
        if old != new:
            changed |= 1 << i

    live, bound = allocations.copy(), views.copy()
    resolve = _mtp_resolver(values.__getitem__)
    for mask, name, view, layout, backing in entries:
        shape, strides, offset, dtype, width = layout
        actual = bound[name]
        if (view.shape is not shape or view.strides_bytes is not strides or view.offset_bytes is not offset
                or view.view_id is not actual.view_id or view.allocation_id is not actual.allocation_id
                or view.dtype is not dtype or view.element_bytes is not width):
            return None
        if backing is not None:
            root, size, device, domain = backing
            base = live[name]
            # The template may own an equal device string. Compare the
            # declaration to its own source, and the events to this rank.
            if (root.size_bytes is not size or root.device_id is not device or root.memory_domain is not domain
                    or root.allocation_id is not base.allocation_id or root.allocated_event is not base.allocated_event
                    or root.freed_event is not base.freed_event):
                return None
        if mask & changed:
            bound[name] = view.bind(resolve(shape), resolve(strides), offset=resolve(offset))
            if backing is not None:
                live[name] = root.bind(resolve(size))
    return live, bound


def _mtp_storage_inputs(memory, origins, values):
    """Bind one rank's view geometry to the current source dimensions."""
    from .traced_forward import _RecordedSourceTable

    trace = memory.source
    roots, sites = trace._allocations, trace._views
    owned = (not _BYPASS_REUSE.get() and type(roots) is type(sites) is _RecordedSourceTable
        and type(roots.records) is type(sites.records) is MappingProxyType)
    if owned and "_mtp_storage_inputs" in vars(memory):
        old_roots, old_sites, names, axes, previous, allocations, views, dependencies = memory._mtp_storage_inputs
        if old_roots is roots.records and old_sites is sites.records and names is origins:
            current = tuple(map(values.__getitem__, axes))
            if all(type(n) is int for n in current):
                if current == previous:
                    return allocations.copy(), views.copy()
                if dependencies is not None and type(values) is dict:
                    result = _mtp_resize_storage(dependencies, values, previous, current, allocations, views)
                    if result is not None:
                        memory._mtp_storage_inputs = (old_roots, old_sites, names, axes, current,
                            MappingProxyType(result[0].copy()), MappingProxyType(result[1].copy()), dependencies)
                        return result

    # Observe the actual reads, including products, byte offsets and strides.
    # A new history length can affect pricing without changing this layout.
    fields = {}

    def read(name):
        fields[name] = values[name]
        return fields[name]

    resolve = _mtp_resolver(read)
    allocations, views = {}, {}
    for name in origins:
        view = sites[name]
        views[name] = view.bind(resolve(view.shape), resolve(view.strides_bytes), offset=resolve(view.offset_bytes))
        if view.allocation_id == name:
            backing = roots[name]
            allocations[name] = backing.bind(resolve(backing.size_bytes))
    if owned and all(type(n) is int for n in fields.values()):
        # Public frame lookups create independent IDs and lifetimes.
        # The native binder still checks current backing limits and events.
        axes = tuple(fields)
        memory._mtp_storage_inputs = (roots.records, sites.records, origins, axes,
            tuple(fields.values()), MappingProxyType(allocations.copy()), MappingProxyType(views.copy()),
            _mtp_storage_dependencies(roots.records, sites.records, origins, axes))
    return allocations, views


def _mtp_open(value):
    return type(value) is _SourceAxis or type(value) is tuple and any(map(_mtp_open, value))


def _mtp_instructions(nodes, cache):
    """Group identical writes without coalescing the operators or their physical IDs."""
    layout, packets = {}, {}
    for name, node in nodes.items():
        identity = id(node)
        if identity in cache and cache[identity][0] is node:
            recipe = cache[identity][1]
        else:
            dims = tuple((key, value) for key, value in node.shape.items() if _mtp_open(value))
            attrs = tuple((key, value) for key, value in node.attributes.items() if _mtp_open(value))
            if node.kind is OperatorType.COLLECTIVE:
                attrs = tuple((key, node.attributes[key]) for key in ("bytes", "symbolic_collective_input_shape"))
            route = None
            if "moe_invocation_id" in node.attributes:
                route = (node.attributes["moe_invocation_id"],
                    node.attributes["owned_experts"] if node.kind is OperatorType.FUSED_MOE else None)
            recipe = dims, attrs, route
            cache[identity] = node, recipe
        if recipe != ((), (), None):
            layout[name] = packets.setdefault(recipe, len(packets))
    return MappingProxyType(layout), tuple(packets)


def _mtp_storage_ports(trace):
    from .traced_forward import _ViewSite
    views, allocations, transient = [], [], []
    origins = {}
    for name, view in trace._views.items():
        if type(view) is not _ViewSite:
            continue
        role = ("view" if view.allocation_id != name else
            "persistent" if name in trace._persistent_ids else "temporary")
        key = role, view.shape, view.strides_bytes, view.offset_bytes, view.dtype
        origin = origins.setdefault(key, name)
        target = views if role == "view" else allocations if role == "persistent" else transient
        target.append((name, origin))
    return allocations, transient, views, tuple(origins.values())


def _mtp_group_storage_ports(traces, projections):
    """Group the ordered views once per independently declared workspace."""
    originals = {}
    for trace in traces:
        if trace not in projections:
            ports = originals[trace] = _mtp_storage_ports(trace)
            yield ports
            continue
        # Tensor projection preserves the geometry, backing and persistent
        # role of every view in order. A resident workspace, if present, was
        # declared on all these ranks before grouping. Only names differ.
        source, names = projections[trace]
        allocations, transient, views, origins = originals[source]

        def translate(rows):
            return [(names[name], names[origin]) for name, origin in rows]

        yield translate(allocations), translate(transient), translate(views), tuple(map(names.__getitem__, origins))


def _same_mtp_instructions(group, original):
    """Compare the inputs of the collective join before expanding a second DAG.

    The storage allocator may pick a different backing with the same hazard
    edges. Keep every allocation, alias and event of that entry separately.
    """
    if (group.namespace != original.namespace or group.participants != original.participants
            or group.subgroups or original.subgroups or group._contracts != original._contracts
            or tuple(group._contracts) != tuple(original._contracts) or group._layouts != original._layouts
            or group._submissions != original._submissions or group._sequences != original._sequences
            or group._sequence_ids != original._sequence_ids or group.ring_order != original.ring_order
            or group.participant_nic_ids != original.participant_nic_ids):
        return False
    for new, old in zip(group.traces, original.traces, strict=True):
        if (new._sequence_ports != old._sequence_ports or new._collective_ids != old._collective_ids
                or new._captures or old._captures or tuple(new._edges) != old._edges
                or tuple(new._nodes) != tuple(old._nodes) or new._nodes != old._nodes.records):
            return False
    return True


def _mtp_alternate_storage(branch, traces, storage):
    from .traced_forward import ForwardSourceProgram, _own_source_tables
    variants = []
    for trace, rank, ports in zip(traces, branch.rank_programs, storage, strict=True):
        allocations, transient, views, origins = ports
        trace._edges = rank.source._edges
        trace._nodes = rank.source._nodes
        memory = ForwardSourceProgram(trace, trace, node_bindings=(), activation_graph=branch.graph,
            allocation_bindings=allocations, transient_allocation_bindings=transient, view_bindings=views,
            geometry_rebind=True)
        variants.append((_own_source_tables(memory), origins))
    return tuple(variants)


def _link_mtp_source(program, pool, cache, source, control, entry, block, depth, capacity, runtime, hardware,
                     linked, instruction_cache, storage):
    import pickle
    from .traced_forward import ForwardCollectiveSourceProgram, _own_source_tables
    from .traced_models import _link_source_program, _mtp_execution_context
    one = source.traces[0]._sequence_ports.batch == 1
    key = ("mtp", pool.name, control, entry, block, depth, capacity, one)
    # The scheduler enters the same operation sequence with several real
    # workspace high-watermarks. Share instructions only after comparing
    # all the local submissions, their participants and ordered dependencies.
    family = control, one
    if family not in linked:
        linked[family] = []
    for branch in linked[family]:
        if not _same_mtp_instructions(source, branch.source):
            continue
        branch._mtp_storage[entry] = _mtp_alternate_storage(branch, source.traces, storage)
        cache.store_structure(key, branch)
        return branch

    bindings, allocations, transient, views, ranks, origins = [], [], [], [], [], []
    programs = {}
    for trace, ports in zip(source.traces, storage, strict=True):
        layout, instructions = _mtp_instructions(trace._nodes, instruction_cache)
        # Match the complete ordered recipe including expert ownership and
        # scalar types once at compilation, never a previous step's values.
        encoded = pickle.dumps(instructions, protocol=5)
        if encoded not in programs:
            programs[encoded] = instructions
        instructions = programs[encoded]
        for name, index in layout.items():
            if name in trace._collective_ids:
                continue
            dims, attrs, route = instructions[index]
            fields = tuple(k for k, _ in attrs)
            if route is not None:
                fields += ("moe_invocation_id",)
                if route[1] is not None:
                    fields += ("tokens_per_expert", "local_tokens_per_expert", "routing_provenance")
            bindings.append((name, name, tuple(k for k, _ in dims), fields))
        local, temps, aliases, names = ports
        allocations.extend(local)
        transient.extend(temps)
        views.extend(aliases)
        origins.append(names)
        ranks.append((layout, instructions))
    branch = ForwardCollectiveSourceProgram(source, source, node_bindings=bindings,
        allocation_bindings=allocations, transient_allocation_bindings=transient, view_bindings=views,
        geometry_rebind=True, collective_geometry_bindings=tuple((name, name) for name in source._contracts))
    branch._eager_axes = _mtp_instructions(source._contracts, instruction_cache)
    branch._mtp_layout_slots = _mtp_layout_slots(source._layouts)
    branch._mtp_collectives = {name: branch.graph.node(name) for name in source._contracts}
    branch._mtp_ports = tuple(ranks)
    branch._mtp_packet_overrides = _mtp_packet_overrides(branch._mtp_ports)
    branch.graph.bind_model_execution_version(runtime.model_execution_version)
    branch._retained_full_execution_context = _mtp_execution_context(hardware, runtime)
    branch._eager_pool = pool
    for rank in branch.rank_programs:
        rank.source._edges = tuple(rank.source._edges)
    _own_source_tables(branch)
    branch._mtp_storage = {entry: tuple(zip(branch.rank_programs, origins, strict=True))}
    peers = (peer for family_peers in linked.values() for peer in family_peers)
    # Link the complete dependency order here. The selected provider
    # owns the physical operands and any repeated layers.
    _link_source_program(branch, program.deployment, peers, defer_fold=True)
    linked[family].append(branch)
    cache.store_structure(key, branch)
    return branch


def _declare_resident_workspace(trace):
    """Leave the initial UINT8 backing open only when no growth occurred."""
    from .traced_forward import _AllocationSite
    name = trace.qualify("worker.workspace")
    backing = trace._allocations[name]
    view = trace._views[name]
    if (view.allocation_id != name or view.shape != (backing.size_bytes,)
            or view.dtype != "uint8" or view.strides_bytes != (1,) or view.offset_bytes != 0
            or trace.workspace_capacity_bytes != {"worker.workspace": backing.size_bytes}):
        raise ValueError("resident MTP workspace disagrees with its physical backing")
    size = _SourceAxis("workspace_bytes")
    # Projected rank tables can be shared with another declaration.
    trace._views = {**trace._views, name: trace._dense_view(name, (size,), "uint8")}
    trace._allocations = {**trace._allocations, name: _AllocationSite(name, backing.device_id,
        backing.memory_domain, size, backing.allocated_event, backing.freed_event)}
    trace._mtp_resident_workspace = True


def _mtp_move_workspace_allocation(source, site, labels, size, capacity, final, *, primary):
    """Move just the first backing and renumber the crossed allocation events."""
    start, allocation_slot, view_slot, _ = site
    name = "worker.workspace"
    key = source.qualify(name)
    if (labels[-1] != key or start + len(labels) > len(source._events)
            or source._workspace_capacities != {name: final}
            or source._views[key] != source._dense_view(key, (size,), "uint8")
            or source._allocations[key].size_bytes != size or key in source._persistent_ids):
        return None
    for i, label in enumerate(labels, start):
        item = source._allocations[label]
        if (item.allocation_id != label or item.allocated_event != f"{i}:allocate:{label}"
                or source._events[i] != item.allocated_event):
            return None

    current = ForwardTrace(rank=source.rank, namespace=source.namespace)
    current._sequence_ports = source._sequence_ports
    current._workspace_capacities = {name: max(final, capacity)}
    current._next_event_ordinal = source._next_event_ordinal
    current._events = source._events.copy()
    current._persistent_ids = source._persistent_ids.copy()
    current._collective_ids = source._collective_ids.copy()
    current._checkpoints = source._checkpoints.copy()
    # Allocation, view and local state iteration order is observable.
    fields = ("_allocations", "_views")
    if primary:
        fields += ("_references", "_view_references", "_writers", "_readers")
    for field in fields:
        table = vars(source)[field]
        slot = view_slot if field in ("_views", "_view_references") else allocation_slot
        if tuple(islice(table, slot, slot + len(labels))) != labels:
            return None
        moved = dict(islice(table.items(), slot))
        moved[key] = table[key]
        moved.update(table.copy())
        vars(current)[field] = moved
    for i, label in enumerate((key, *labels[:-1]), start):
        event = current._events[i] = f"{i}:allocate:{label}"
        item = current._allocations[label]
        current._allocations[label] = item.with_lifetime(label, event, item.freed_event)
    if capacity != size:
        current._allocations[key] = replace(current._allocations[key], size_bytes=capacity)
        current._views[key] = current._dense_view(key, (capacity,), "uint8")
    return current


def _mtp_preallocated_traces(sources, projections, entry):
    """Declare the same control with its first workspace already allocated.

    Moving the first backing to the constructor cannot change a hazard if
    it crosses only independent allocations. Subsequent growth must still
    happen at the original requests. With no growth any larger entry fits.
    """
    from .traced_forward import _TensorRankState, _tensor_rank_state
    from .traced_models import _DENSE_METADATA_SOURCE_CONTRACT
    first = sources[0]
    if (type(first._sequence_ports) is not _SequencePorts
            or len(sources) != len(entry) or len(projections) != len(sources) - 1
            or any(type(n) is not int or n <= 0 or n != entry[0] for n in entry)
            or "_empty_workspace_site" not in vars(first) or _BYPASS_REUSE.get()
            or not _MTP_RANK_SOURCE.unchanged() or not _DENSE_METADATA_SOURCE_CONTRACT.unchanged()):
        return None
    name = "worker.workspace"
    root = first.qualify(name)
    if root not in first._allocations:
        return None
    site = first._empty_workspace_site
    start, allocation_slot, _, counter = site
    backing = first._allocations[root]
    size, capacity = backing.size_bytes, entry[0]
    final = first._workspace_capacities[name]
    if (capacity < size or capacity != size and final != size
            or tuple(islice(first._names, counter, counter + 1)) != (root,)):
        return None
    stop = int(backing.allocated_event.split(":", 1)[0]) + 1
    if not start < stop <= len(first._events):
        return None
    order = tuple(islice(first._allocations, allocation_slot, allocation_slot + stop - start))
    if len(order) != stop - start or order[-1] != root:
        return None

    traces, projected = [], {}
    for source in sources:
        if source is first:
            labels = order
        else:
            if source not in projections or projections[source][0] is not first:
                return None
            names = projections[source][1]
            labels = tuple(map(names.__getitem__, order))
        if source._sequence_ports is not first._sequence_ports:
            return None
        current = _mtp_move_workspace_allocation(source, site, labels, size, capacity, final,
            primary=source is first)
        if current is None:
            return None
        if source is first:
            current._readers = {k: readers.copy() for k, readers in current._readers.items()}
            current._names = source._names.copy()
            current._return_event_positions = source._return_event_positions.copy()
            state = _tensor_rank_state(current)
        else:
            for field, records in state.items():
                old = vars(source)[field]
                if type(old) is not _TensorRankState or old.bound is not None or old.names is not names:
                    return None
                vars(current)[field] = _TensorRankState(field, records, names)
            projected[current] = traces[0], names
        traces.append(current)
    return tuple(traces), projected, capacity >= final


def _mtp_packed_capacity(model, cache_dtype, depth, block_size, parallel, tokens, requests):
    if (model.weight_dtype == "fp8" and cache_dtype == "fp8_ds_mla"
            and depth == 5 and block_size == 64 and not parallel):
        return _glm_packed_index_capacity(tokens, requests, depth)
    return None


def _workspace_entry(deployment, name, capacities):
    """Project a global workspace vector in physical deployment order."""
    pools = deployment.worker_pools
    if len(pools) > 1 and len(capacities) == sum(len(p.ranks) for p in pools.values()):
        start = 0
        for pool in pools.values():
            if pool.name == name:
                return capacities[start:start + len(pool.ranks)]
            start += len(pool.ranks)
        raise ValueError("workspace entry names an unknown worker pool")
    return capacities


def _mtp_controls(tokens, requests, depth, *, draft_fits=False, bounded_role=None, full_prompt=False):
    # The attention metadata builder puts short queries in the decode
    # prefix, independently of whether the sampler has proposals to reject.
    for one in (True, False):
        minimum = 1 if one else 2
        if minimum > min(tokens, requests):
            continue
        batch = 1 if one else _SourceAxis("B")
        for phase in ("prefill", "decode", "mixed"):
            # An aligned P query exceeds K+1. An untruncated seeded D
            # query has exactly K+1 rows, including the first padded row.
            if bounded_role in ("prefill", "decode") and phase != bounded_role:
                continue
            if phase == "mixed" and one:
                continue
            for flattened in (False, True):
                if flattened and phase == "prefill":
                    continue
                # Only even chunks reach this colocated stream. Whole-page
                # prompts, verification windows and the remaining budgets
                # stay even. A short prompt tail can still lack proposals.
                if bounded_role == "colocated" and phase != "prefill" and not flattened:
                    continue
                # A prefill needs one query beyond the decoding threshold.
                if tokens < minimum + (depth + 1 if phase != "decode" else 0) + int(flattened):
                    continue
                for rejection in (False, True) if flattened else (False,):
                    if bounded_role == "decode" and not rejection:
                        continue
                    # An unfinished prompt consumes the remaining budget.
                    # With no preemption there can be only one such tail.
                    # A new prompt has at least one page left after hits,
                    # so two short queries must include a verification.
                    if (full_prompt and bounded_role == "colocated" and phase == "decode"
                            and not one and not rejection):
                        continue
                    # A batch at the proposer length limit may still have
                    # pending candidates. The target and rejection run to
                    # completion, with no draft tensors or draft collectives.
                    singleton = one and phase == "decode" and not flattened
                    yield batch, (phase, flattened, rejection, singleton, True)
                    # Verification selects at least B+1 rows for the head.
                    # Without a recurrent draft there is no B-row GEMV/GEMM
                    # decision or shifted copy. Keep B open, including B=1.
                    if not draft_fits and rejection and (one or phase == "mixed"):
                        yield _SourceAxis("B"), (phase, flattened, rejection, False, False)


def compile_mtp_programs(program, runtimes, cache, devices, *, step_request_bound=None,
                         draft_fits_pools=frozenset(), bounded_query_pools=frozenset(),
                         single_ingress_pools=frozenset(), full_prompt_pools=frozenset()):
    """Declare sparse target/proposer branches with no request or sampled values."""
    if not _MTP_RANK_SOURCE.unchanged():
        return
    model = program.model
    for name in cache.decoders:
        pool = program.pools[name].pool
        config, runtime = pool.parallel_plan.config, runtimes[name]
        if (not runtime.glm_pool_has_draft(pool.role) or runtime.graph_execution.enabled
                or runtime.glm_prefill_attention_source != "force_sparse_mqa"
                or runtime.mtp_draft_sampling_source != "vllm_0_30_legacy_full_logits_greedy"
                or config.pipeline_parallel_size != 1 or config.tensor_parallel_size <= 1
                or pool.kv_cache is None):
            continue
        block = next(tier.block_size_tokens for tier in pool.kv_cache.tiers if tier.name.lower() == "hbm")
        depth = runtime.glm_target_num_speculative_tokens
        tokens, requests = runtime.symbolic_source_max_batched_tokens, runtime.symbolic_source_max_requests
        capacity = _mtp_packed_capacity(model, runtime.attention_cache_dtype, depth, block,
            False, tokens, requests)
        # The fixed source declares a single flattened sparse invocation.
        # With 32 or 64 local heads vLLM splits native decode and BF16
        # prefill from concrete request lengths and available workspace.
        # Trace those groups in _mtp_source once the schedule is known.
        if capacity is None or not glm_packed_remap_supported(
                "sm90_fp8_flattened", model.num_attention_heads // config.tensor_parallel_size):
            continue
        cache.mtp_programs[name] = (pool, model, runtime.symbolic_forward_source,
            runtime.symbolic_source_max_model_len, tokens, requests, runtime.glm_indexer_selection_source,
            runtime.glm_prefill_attention_source, runtime.attention_cache_dtype, block, depth,
            runtime.norm_source_batch_invariant)
        namespace = "source:" + name
        declarations, linked, instruction_cache = _RankDeclarations(), {}, {}
        bounds, resident, empty = {}, {}, {}
        entries = [_workspace_entry(program.deployment, name, runtime.symbolic_workspace_initial_capacity_bytes)]
        # WorkspaceManager only retains or grows the lane. Its reachable
        # high watermarks come from the declared layout requests themselves.
        # Only the reachable controls depend on stream cardinality. Keep
        # the runner limits for all allocation, indexing and dispatch ABIs.
        reachable = requests if step_request_bound is None else min(requests, step_request_bound)
        if name in single_ingress_pools:
            reachable = 1
        role = pool.role if name in bounded_query_pools else None
        full_prompt = name in full_prompt_pools
        for entry in entries:
            controls = _mtp_controls(tokens, reachable, depth, draft_fits=name in draft_fits_pools,
                                     bounded_role=role, full_prompt=full_prompt)
            # Before the first sample, a colocated pool with aligned
            # prompts can issue only full pages. A cold, budget-filling
            # prompt runs alone. If it leaves the workspace empty, the
            # same entry can recur with more than one request.
            first_prompt = role == "colocated" and not any(entry)
            single_prompt = full_prompt and not any(entry)
            if first_prompt:
                controls = sorted(controls, key=lambda row: row[1][0] != "prefill")
            for batch, control in controls:
                phase, speculative, rejection, singleton, propose = control
                if first_prompt and phase != "prefill":
                    break
                if single_prompt and batch != 1 and (role == "prefill" or phase == "prefill"):
                    continue
                family = control, batch == 1
                key = ("mtp", name, control, entry, block, depth, capacity, batch == 1)
                # For this control flow every workspace request is fixed.
                # Every observed final capacity bounds all aligned requests
                # from above. A positive entry covering that bound cannot
                # grow, and so has the same aliases and event order as any
                # other resident entry. Empty or growing lanes stay distinct.
                if (family in resident and all(size > 0 and size >= bound
                        for size, bound in zip(entry, bounds[family], strict=True))):
                    branch, storage = resident[family]
                    branch._mtp_storage[entry] = storage
                    cache.store_structure(key, branch)
                    continue
                if family in empty:
                    branch, projections = empty[family]
                    variant = _mtp_preallocated_traces(branch.source.traces, projections, entry)
                    if variant is not None:
                        traces, projected, no_growth = variant
                        if no_growth:
                            for trace in traces:
                                _declare_resident_workspace(trace)
                        ports = _mtp_group_storage_ports(traces, projected)
                        storage = _mtp_alternate_storage(branch, traces, ports)
                        branch._mtp_storage[entry] = storage
                        if no_growth:
                            resident[family] = branch, storage
                        # The exit is either this entry or the already queued
                        # final capacity of the original empty declaration.
                        cache.store_structure(key, branch)
                        continue
                rows = 1 if singleton else _SourceAxis("T")
                ports = _SequencePorts(rows, batch, _SourceAxis("rejection_width"), _SourceAxis("history"),
                    _SourceAxis("arena"), _SourceAxis("slots"), _SourceAxis("retained"))
                traces = tuple(ForwardTrace(rank=rank, namespace=f"{namespace}:rank-{rank}") for rank in pool.ranks)
                for trace in traces:
                    trace._sequence_ports = ports
                group = ForwardCollectiveGroup(traces, namespace=namespace)
                target = _DSASequence(phase, rows, batch, speculative, rejection=rejection)
                source = _mtp_source(step_id=namespace, replicated=True, model=model, pool=pool, stages=(traces,), groups=(group,),
                    ranges=((0, model.num_hidden_layers),), rows=rows, batch=batch,
                    source_profile=runtime.symbolic_forward_source,
                    source_max_model_len=runtime.symbolic_source_max_model_len, max_batched_tokens=tokens,
                    max_requests=requests, workspace_initial_capacity_bytes=entry,
                    selection_source=runtime.glm_indexer_selection_source,
                    prefill_attention_source=runtime.glm_prefill_attention_source,
                    cache_dtype=runtime.attention_cache_dtype, packed_index_capacity=capacity,
                    expert_size=config.expert_parallel_size, block_size=block, input_ids=_SourceAxis("ids"),
                    q_lens=target, kv_lens=ports.kv, phases=_SourceAxis("phases"), slots=ports.slots,
                    arena_size=ports.capacity, ordering=_SourceAxis("ordering"),
                    invocations=tuple(f"{namespace}:layer-{i}:moe" for i in range(model.num_hidden_layers)),
                    resolutions=(_UNBOUND_ROUTE,) * model.num_hidden_layers, num_drafts=depth, drafter_executes=propose,
                    drafts=tuple(_SourceAxis(f"ids:{i}") for i in range(depth)),
                    draft_lens=_SourceAxis("draft_lens"), draft_starts=None,
                    draft_resolutions=(_UNBOUND_ROUTE,) * depth, verified=_SourceAxis("verified"),
                    accepted=_SourceAxis("accepted"), discarded_rows=_SourceAxis("discarded"),
                    retained=ports.indices, positions=_SourceAxis("positions:0"),
                    old_selected_contexts=_SourceAxis("prior_selection"), bases=None, starts=None,
                    _replica_context=None, prefix_only=False, declarations=declarations,
                    norm_source_batch_invariant=runtime.norm_source_batch_invariant)
                following = tuple(trace.workspace_capacity_bytes["worker.workspace"] for trace in traces)
                if following == entry:
                    first_prompt = single_prompt = False
                if family not in bounds:
                    bounds[family] = following
                else:
                    bounds[family] = tuple(map(min, bounds[family], following))
                no_growth = all(entry) and entry == following
                if no_growth:
                    for trace in traces:
                        _declare_resident_workspace(trace)
                storage = _mtp_group_storage_ports(source.traces, declarations.rank_projections)
                branch = _link_mtp_source(program, pool, cache, source, control, entry, block, depth, capacity,
                    runtime, devices[pool.hardware_id], linked, instruction_cache, storage)
                if not any(entry) and branch.source is source:
                    empty[family] = branch, declarations.rank_projections.copy()
                declarations.rank_projections.clear()
                if no_growth:
                    resident[family] = branch, branch._mtp_storage[entry]
                if following not in entries:
                    entries.append(following)


def _mtp_source(*, step_id, replicated, model, pool, stages, groups, ranges, rows, batch, source_profile, source_max_model_len,
        max_batched_tokens, max_requests, workspace_initial_capacity_bytes, selection_source,
        prefill_attention_source, cache_dtype, packed_index_capacity, expert_size, block_size,
        input_ids, q_lens, kv_lens, phases, slots, arena_size, ordering, invocations, resolutions,
        num_drafts, drafter_executes, drafts, draft_lens, draft_starts, draft_resolutions, verified,
        accepted, discarded_rows, retained, positions, old_selected_contexts, bases, starts,
        _replica_context, prefix_only, norm_source_batch_invariant, declarations=None):
    """One physical source for declaring and executing a target and its proposer."""
    config = pool.parallel_plan.config
    pp = config.pipeline_parallel_size
    namespace = step_id
    declaring = isinstance(q_lens, _DSASequence)
    collective = None if config.tensor_parallel_size == 1 else pool.collective_for("all_reduce")
    gather = None if config.tensor_parallel_size == 1 else pool.collective_for("all_gather")

    # A declaration records the scope of each source invocation. Keep the
    # decoder sites, but release the target and successive proposer handles
    # in the same scopes as the original model. In particular, replacing a
    # recurrent proposer releases the previous pass before the next call.
    proposer = DeepseekV32MTPPredictorLayer if declaring else DeepseekV32MTPPredictorLayer.for_step

    def target_network(trace, capacity, stage):
        target = (DeepseekV32Model.for_step if not declaring and pp == 1 and _replica_context is None else DeepseekV32Model)
        return target(trace, model, pool.name, groups[stage], collective, token_ids=input_ids,
            hardware_id=pool.hardware_id,
            q_lens=q_lens, kv_lens=kv_lens, request_phases=phases, slot_mapping=slots,
            cache_capacity_tokens=arena_size, source_max_model_len=source_max_model_len,
            max_batched_tokens=max_batched_tokens, resolutions=resolutions, invocation_ids=invocations,
            workspace_initial_capacity_bytes=capacity, selection_source=selection_source,
            source_profile=source_profile, prefill_attention_source=prefill_attention_source,
            model_input_order=ordering, num_speculative_tokens=num_drafts, expert_parallel_size=expert_size,
            layer_range=None if pp == 1 else ranges[stage],
            pcp_context=None if _replica_context is None else _replica_context.target_contexts[pool.ranks.index(trace.rank)],
            cache_dtype=cache_dtype, packed_index_capacity=packed_index_capacity)

    def rank_forward(trace, capacity, stage, incoming):
        group = groups[stage]
        if stage != pp - 1:
            network = target_network(trace, capacity, stage)
            ids = trace.tensor("input_ids", (rows,), "int32") if network.first_stage else None
            pos = trace.tensor("positions", (rows,), "int64")
            return network(ids, pos, intermediate_tensors=incoming)
        ops = MTPSourceOps(trace, "mtp-source", pool.name, model_execution_version="vllm_0_30_0",
            source_geometry_program="vllm_0_30_torch_2_13_cuda_source")
        ids = trace.tensor("input_ids", (rows,), "int32")
        pos = trace.tensor("positions", (rows,), "int64")
        if declaring:
            selected_rows = _SourceAxis("selected_rows")
            target_values, bonus_values = _SourceAxis("targets"), _SourceAxis("bonus")
            selected_count = _SourceAxis("sample_rows") if q_lens.rejection else batch
            target_count = _SourceAxis("target_rows")
            rejection = q_lens.rejection
            previous_rows = _SourceAxis("previous_rows")
        else:
            selected_rows, target_values, bonus_values = _mtp_sample_rows(q_lens, verified)
            selected_count, target_count = len(selected_rows), sum(verified)
            rejection = any(verified)
            previous_rows = tuple(index + 1 for index in target_values)
        indices = ops.h2d(trace.tensor("target.logits-indices", (selected_count,), "int32"))
        prefix = None
        if rejection:
            prefix, previous_draft, target_indices, bonus_indices = prepare_rejection(
                ops, ids, indices, batch=batch, target_count=target_count,
                selected_rows=selected_rows, previous_rows=previous_rows)
        # _calc_spec_decode_metadata has already copied raw draft IDs.
        # Speculative _preprocess clamps the entire target input prefix.
        ops.unary(ids, inplace=True, expression="clamp_min", scalar=0)
        network = target_network(trace, capacity, stage)
        hidden = network(ids if network.first_stage else None, pos, intermediate_tensors=incoming,
            prefix_layers=4 if prefix_only else None)
        selected_hidden = ops.gather(hidden, indices, selected_indices=selected_rows)
        head = network.head if network.frames is not None else _v32_head(trace, model, pool.name, "lm-head", group, gather)
        logits = head(selected_hidden)[0] if group is None else head(selected_hidden)
        if prefix is None:
            sampled = SymbolicGreedy(trace, "target-sampler", pool.name)(logits)
        else:
            sampled = sample_padded_raw_logits(ops, logits, prefix=prefix, previous_draft=previous_draft,
                target_indices=target_indices, bonus_indices=bonus_indices, verified=verified, accepted=accepted,
                target_values=target_values, bonus_values=bonus_values)
        if not drafter_executes:
            # GPUModelRunner checks max scheduled sequence + K before
            # propose_draft_token_ids; target/rejection still ran in full.
            return
        backup = ops.h2d(trace.tensor("mtp.backup-next-token", (max_requests,), "int32", persistent=True).narrow(0, 0, batch))
        discard = trace.tensor("parent.discard-mask", (max_requests,), "bool", persistent=True).narrow(0, 0, batch)
        query_start = trace.tensor("parent.query-start", (max_requests + 1,), "int32", persistent=True).narrow(0, 0, (_SourceAxis("B_plus_one") if type(batch) is _SourceAxis else batch + 1))
        next_ids, sample_indices, rejected = prepare_padded_drafter(ops, sampled, discard, backup, query_start,
            vocab_size=model.vocab_size, valid_sampled_counts=_SourceAxis("valid_counts") if declaring else tuple(0 if discarded else count + 1
                for count, discarded in zip(accepted, discarded_rows, strict=True)),
            discarded_rows=discarded_rows, prefix=prefix)
        draft_ids = trace.tensor("mtp.input-ids", (max_batched_tokens,), "int32", persistent=True)
        draft_pos = trace.tensor("mtp.positions", (max_batched_tokens,), "int64", persistent=True)
        draft_hidden = trace.tensor("mtp.hidden-states", (max_batched_tokens, model.hidden_size), "bf16", persistent=True)
        unused_embeds = trace.tensor("mtp.inputs-embeds", (max_batched_tokens, model.hidden_size), "bf16", persistent=True)
        arange = trace.tensor("mtp.arange", (max(max_requests + 1, max_batched_tokens),), "int32", persistent=True)
        first_ids, first_pos, first_hidden = stage_padded_inputs(ops, ids, pos, hidden,
            next_ids, sample_indices, retained, draft_ids, draft_pos, draft_hidden)
        mtp_cache = trace.tensor("mtp.kv-cache", (arena_size, 656 if cache_dtype == "fp8_ds_mla" else model.kv_lora_rank + model.qk_rope_head_dim),
            "uint8" if cache_dtype == "fp8_ds_mla" else "bf16", persistent=True)
        mtp_index_cache = trace.tensor("mtp.index-cache", (arena_size, 132), "uint8", persistent=True)
        topk = network.topk_buffer
        arenas = dict(cache_capacity_tokens=arena_size, source_profile=source_profile,
            source_max_model_len=source_max_model_len, max_batched_tokens=max_batched_tokens,
            workspace=network.workspace, topk_buffer=topk, cache=mtp_cache, index_cache=mtp_index_cache,
            rotary_cache=network.rotary_cache, index_rotary_cache=network.index_rotary_cache,
            selection_source=selection_source, num_speculative_tokens=num_drafts,
            group=group, collective=collective, gather=gather, expert_parallel_size=expert_size,
            packed_index_capacity=packed_index_capacity, context_starts=draft_starts)
        predictor = proposer(trace, model, pool.name, "mtp-pass-0",
            input_token_ids=drafts[0], q_lens=q_lens.draft(0) if declaring else q_lens, kv_lens=draft_lens, request_phases=phases,
            slots=slots, slot_tensor=network.slot_mapping, indexer_type="full",
            resolution=draft_resolutions[0], invocation_id=f"{step_id}:mtp-pass-0:moe",
            prefill_attention_source=prefill_attention_source,
            pcp_context=None if _replica_context is None else _replica_context.draft_contexts[0][stages[stage].index(trace)], **arenas)
        post_norm, recycle = predictor(first_ids, first_pos, first_hidden, position_values=positions)
        # llm_base_proposer only toggles skip_topk and compacts the first
        # pass's selection when the draft checkpoint enables index sharing.
        if model.index_share_for_mtp_iteration:
            compacted = ops.gather(topk, sample_indices, selected_indices=retained)
            ops.copy(compacted, topk.narrow(0, 0, batch))
        sample_hidden = ops.gather(post_norm, sample_indices, selected_indices=retained)
        if num_drafts == 1:
            # llm_base_proposer.py returns before position/hidden gathers,
            # seq-len rollback, metadata updates, casts or stack allocation.
            first_draft = ops.unary(predictor.compute_logits(sample_hidden), "argmax")
            output = first_draft.view_as_shape(batch, 1)
            return
        selected_positions = ops.gather(first_pos, sample_indices, selected_indices=retained)
        recurrent_hidden = ops.gather(recycle, sample_indices, selected_indices=retained)
        first_draft = ops.unary(predictor.compute_logits(sample_hidden), "argmax")
        seq_lens = trace.tensor("parent.seq-lens", (max_requests,), "int32", persistent=True).narrow(0, 0, batch)
        if rejected is not None:
            ops.binary(seq_lens, rejected, "subtract", inplace=True)
        blocks = trace.tensor("parent.block-table", (max_requests, -(-source_max_model_len // block_size)),
            "int32", persistent=True).narrow(0, 0, batch)
        slots_buffer = trace.tensor("mtp.slot-mapping-buffer", (max_batched_tokens,), "int64", persistent=True)
        out_pos, out_slots = draft_pos.narrow(0, 0, batch), slots_buffer.narrow(0, 0, batch)
        draft_outputs = [first_draft]
        for draft_index in range(1, num_drafts):
            stage_next_draft(ops, draft_outputs[-1], recurrent_hidden, selected_positions,
                blocks, seq_lens, out_pos, out_slots, draft_ids, draft_hidden, block_size, source_max_model_len)
            current_positions = _SourceAxis(f"positions:{draft_index}") if declaring else tuple(positions[index] + draft_index for index in retained)
            current_slots = _SourceAxis(f"slots:{draft_index}") if declaring else tuple(base + position for base, position in zip(bases, current_positions, strict=True))
            recurrent = proposer(trace, model, pool.name, f"mtp-pass-{draft_index}",
                input_token_ids=drafts[draft_index], q_lens=q_lens.draft(draft_index) if declaring else (1,) * batch,
                kv_lens=_SourceAxis(f"history:{draft_index}") if declaring else tuple(position + 1 - start
                              for position, start in zip(current_positions, starts, strict=True)),
                request_phases=_SourceAxis("decode_phases") if declaring else ("decode",) * batch, slots=current_slots, slot_tensor=out_slots,
                indexer_type="shared" if model.index_share_for_mtp_iteration else "full",
                resolution=draft_resolutions[draft_index], invocation_id=f"{step_id}:mtp-pass-{draft_index}:moe",
                prefill_attention_source=None, input_norm=predictor.input_norm,
                reused_selection_kv_lens=old_selected_contexts if model.index_share_for_mtp_iteration else None,
                pcp_context=None if _replica_context is None else _replica_context.draft_contexts[draft_index][stages[stage].index(trace)], **arenas)
            final_hidden, recurrent_hidden = recurrent(draft_ids.narrow(0, 0, batch), out_pos,
                draft_hidden.narrow(0, 0, batch), position_values=current_positions)
            draft_outputs.append(ops.unary(recurrent.compute_logits(final_hidden), "argmax"))
            selected_positions = out_pos
        output = ops.stack(tuple(draft_outputs))

    if pp == 1:
        source = stages[0][0] if groups[0] is None else groups[0]
    else:
        namespace = (step_id if _replica_context is None else
            f"{step_id}:dp{_replica_context.target_contexts[0].data_parallel_rank}:pipeline")
        source = ForwardPipelineGroup(tuple(trace for traces in stages for trace in traces), namespace=namespace,
            collective_groups=tuple(group for group in groups if group is not None))
        source.source_scope = {"model_execution_version": "vllm_0_30_0", "source_projection_only": True,
            "pipeline_layer_partition": tuple(end - first for first, end in ranges),
            "normal_capacity_accepted": False, "actual_provider_bound": False}
        _run_vllm030_pipeline_stages(source, pool, rows=rows, hidden_size=model.hidden_size,
            max_batched_tokens=max_batched_tokens, run_stage=lambda trace, stage, incoming:
                rank_forward(trace, workspace_initial_capacity_bytes[pool.ranks.index(trace.rank)], stage, incoming))
    for stage, traces in enumerate(stages):
        attrs = {"glm_parallel_source": True, "source_projection_only": True,
            "model_execution_version": "vllm_0_30_0", "model_source_profile": source_profile}
        if pp > 1:
            attrs |= {"source_pipeline_stage": stage, "pipeline_layer_partition": tuple(end - first for first, end in ranges)}
        rank_local_fp8_ep = model.weight_dtype == "fp8" and config.enable_expert_parallel and _replica_context is None
        if rank_local_fp8_ep:
            attrs |= {"source_glm_rank_local_fp8_mtp_ep": True}
            expert_attrs = {**attrs, **glm_fp8_rank_local_expert_source_metadata()}
        def annotate(trace):
            trace._nodes = {name: _mtp_source_node(node,
                expert_attrs if rank_local_fp8_ep and node.kind is OperatorType.FUSED_MOE else attrs,
                norm_source_batch_invariant)
                for name, node in trace._nodes.items()}

        if pp == 1:
            def annotated_forward(trace, capacity):
                rank_forward(trace, capacity, 0, None)
                annotate(trace)

            _trace_replicated_tensor_source(model, traces, groups[stage], workspace_initial_capacity_bytes,
                expert_size, annotated_forward, replicated=replicated, declarations=declarations)
        else:
            for trace in traces:
                annotate(trace)
        if groups[stage] is not None:
            groups[stage]._contracts = {name: node.with_attributes({**node.attributes, **attrs})
                for name, node in groups[stage]._contracts.items()}
    if model.weight_dtype == "fp8" and config.enable_expert_parallel and _replica_context is None:
        source.source_scope = {"source_projection_only": True, "model_execution_version": "vllm_0_30_0",
            "model_source_profile": source_profile, "source_glm_rank_local_fp8_mtp_ep": True,
            "pipeline_layer_partition": tuple(end - first for first, end in ranges),
            "normal_capacity_accepted": False, "actual_provider_bound": False}
    return source


def _glm_mtp_draft_resolutions(model, step, pool, expert_routing, source_inputs, *, rows, batch, replica=0):
    """Resolve every actual padded pass on its declared physical expert group."""
    from .traced_models import _pool_placement

    num_drafts = len(source_inputs.draft_input_token_ids)
    consumers = tuple(request for request in step.requests if request.mtp_proposer_mode == "padded")
    proposer_depths = {request.mtp_proposer_tokens for request in consumers}
    if proposer_depths not in ({num_drafts}, {0}):
        raise NotImplementedError("V32 source requires declared passes matching its step-global drafter execution decision")
    if proposer_depths == {0}:
        return ()
    draft_schedule_sha = schedule_step_sha256(step)
    draft_assumption_sha = (model.expert_routing_assumption_semantics_sha256
        if expert_routing.source_kind == "explicit_assumption" else None)
    placement = _pool_placement(model, pool)
    if placement.pool.parallel_plan.config.independent_expert_axis and not placement.draft_expert_shards:
        raise NotImplementedError(f"{pool.name}: independent EP lacks draft expert placement")
    invocations = tuple(f"{step.step_id}:mtp-pass-{index}:moe" for index in range(num_drafts))
    if placement.draft_expert_shards:
        routing_pool = placement.pool
        layers = placement.draft_expert_inputs(invocations, replica=replica)
    else:
        routing_pool = pool
        config = pool.parallel_plan.config
        ordinal = sum(model.layer_uses_moe(layer) for layer in range(model.num_hidden_layers))
        stage_ranks = pool.physical_ranks_for_pipeline_stage(config.pipeline_parallel_size - 1)
        ranks = stage_ranks if config.enable_expert_parallel else stage_ranks[:1]
        layers = tuple((None, invocation, ordinal, ranks) for invocation in invocations)
    config = routing_pool.parallel_plan.config

    def draft_routes(first, stop, tokens):
        # Only the routing owner decides whether these invocations can
        # share a draw. Replay still resolves each actual pass in order.
        return expert_routing.resolve_layers(layers[first:stop],
            step_id=step.step_id, schedule_step_sha256=draft_schedule_sha,
            tokens=tokens, num_experts=model.num_experts, topk=model.num_experts_per_tok,
            model_config_sha256=model.config_sha256, pool_name=routing_pool.name,
            tensor_parallel_size=config.tensor_parallel_size,
            expert_parallel_size=config.expert_parallel_size, expert_placement_strategy="linear",
            assumption_model_semantics_sha256=draft_assumption_sha)

    first_stop = num_drafts if rows == batch else 1
    resolutions = draft_routes(0, first_stop, rows)
    if first_stop < num_drafts:
        resolutions += draft_routes(first_stop, num_drafts, batch)
    return resolutions


def trace_glm_dsa_mtp_forward(model, step, pool, expert_routing, *, input_ids, source_profile,
                            source_max_model_len, max_batched_tokens, max_requests,
                            workspace_initial_capacity_bytes, selection_source,
                            prefill_attention_source, source_inputs, _replica_context=None,
                            indexer_max_logits_mb=512, legacy_skip_topk_by_data_rank=None, source_program_cache=None,
                            _reuse_prefix=False, cache_dtype="bf16", norm_source_batch_invariant=None):
    """Full target → greedy rejection → declared sequential padded drafts.

    Both target and drafter retain speculative_config and its decode threshold.
    Draft IDs explicitly declare the pass count, including the source's
    one-draft early return. No numerical draft or acceptance is generated.
    A mixed step may have fresh or preemption-replay requests whose proposals
    are not consumed. The source still forwards their complete first-pass
    rows, then one row per incoming request on each remaining pass. It does
    not compact the physical drafter batch to the proposal consumers.
    The target uses its actual PP ranges and tensor transport; rejection and
    the complete sequential drafter execute only on the last PP stage.
    """
    if norm_source_batch_invariant is not None and norm_source_batch_invariant is not False:
        raise ValueError("V32 padded MTP supports only the non-batch-invariant CUDA Norm declaration")
    config = pool.parallel_plan.config
    if (isinstance(source_inputs, V32PaddedMTPInputs) and source_inputs.draft_context_starts is not None
            and (pool.role not in ("colocated", "decode", "prefill") or config.data_parallel_size != 1)):
        raise ValueError("local draft suffix requires a whole GLM target and its last-stage drafter")
    if config.data_parallel_size > 1:
        if _replica_context is not None:
            raise ValueError("MTP DP cannot nest replica projections")
        return _trace_glm_mtp_data_parallel_forward(model, step, pool, expert_routing,
            input_ids=input_ids, source_profile=source_profile, source_max_model_len=source_max_model_len,
            max_batched_tokens=max_batched_tokens, max_requests=max_requests,
            workspace_initial_capacity_bytes=workspace_initial_capacity_bytes, selection_source=selection_source,
            prefill_attention_source=prefill_attention_source, source_inputs=source_inputs,
            indexer_max_logits_mb=indexer_max_logits_mb, legacy_skip_topk_by_data_rank=legacy_skip_topk_by_data_rank,
            source_program_cache=source_program_cache, cache_dtype=cache_dtype,
            norm_source_batch_invariant=norm_source_batch_invariant)
    if _replica_context is not None and (type(_replica_context) is not _GLMMTPReplicaContext
            or (_replica_context.target_contexts[0].expert_group is not None) != (_replica_context.expert_parallel_size > 1)
            or tuple(trace.rank for trace in _replica_context.traces) != pool.ranks):
        raise ValueError("MTP replica projection requires its actual whole-shard TP and global expert physical traces")
    expert_size = config.expert_parallel_size if _replica_context is None else _replica_context.expert_parallel_size
    if (model.model_type != "glm_moe_dsa" or model.mtp_architecture != "glm_moe_dsa_mtp"
            or model.num_hidden_layers != 78 or model.num_mtp_layers != 1
            or model.compute_dtype != "bf16" or model.weight_dtype != _glm_source_weight_dtype(source_profile)
            or pool.hardware_id != "nvidia_h200" or not is_glm_mtp_tensor_model_scope(model, config.tensor_parallel_size,
                expert_parallel=config.enable_expert_parallel and _replica_context is None)
            or len(pool.ranks) != config.worker_count or config.pipeline_parallel_size > model.num_hidden_layers
            or any(value != 1 for value in (config.sequence_parallel_size,
                config.context_parallel_size, config.data_parallel_size))):
        raise NotImplementedError("V32 padded source requires its H200 BF16-compute whole-shard TP/nonempty PP SP/CP/DP1 checkpoint, with EP-off or BF16 stage-local EP")
    if not isinstance(source_inputs, V32PaddedMTPInputs) or not isinstance(expert_routing, ExpertRoutingInput):
        raise TypeError("V32 padded source requires typed independent draft and routing scenarios")
    if source_inputs.request_ids != tuple(request.request_id for request in step.requests) or step.pool_name != pool.name:
        raise ValueError("V32 padded scenario must identify the complete incoming request order")
    if (any(type(value) is not int or value < 1 for value in (source_max_model_len, max_batched_tokens, max_requests))
            or source_max_model_len > model.max_position_embeddings or len(step.requests) > max_requests
            or sum(request.scheduled_tokens for request in step.requests) > max_batched_tokens):
        raise ValueError("V32 padded source requires explicit constructor limits covering all rows and requests")
    if (not isinstance(workspace_initial_capacity_bytes, tuple)
            or len(workspace_initial_capacity_bytes) != len(pool.ranks)
            or any(type(size) is not int or size < 0 for size in workspace_initial_capacity_bytes)):
        raise ValueError("V32 padded source requires explicit per-rank workspace entry history")
    drafts = source_inputs.draft_input_token_ids
    num_drafts = len(drafts)
    consumers = tuple(request for request in step.requests if request.mtp_proposer_mode == "padded")
    proposer_depths = {request.mtp_proposer_tokens for request in consumers}
    if proposer_depths not in ({num_drafts}, {0}):
        raise NotImplementedError("V32 source requires declared passes matching its step-global drafter execution decision")
    drafter_executes = proposer_depths != {0}
    # _input_fits_in_drafter is batch-wide. A target-only row can share
    # this step with another row that still has candidates to verify.
    guarded_batch = (not drafter_executes
        and max(r.computed_tokens + r.scheduled_tokens for r in step.requests) + num_drafts > source_max_model_len)
    disabled = tuple(request for request in step.requests if request.mtp_proposer_mode == "disabled")
    # gpu_model_runner.propose_draft_token_ids keeps the complete input
    # batch in prepare_inputs_padded; llm_base_proposer.set_inputs_first_pass
    # globally shifts all target rows and replaces one retained row per
    # request. K=1 returns only after that full forward and full-batch sample;
    # K>1 keeps the same batch size for rollback and every one-row recurrence.
    # Disabled rows are therefore an output-consumer distinction, not
    # permission to drop their physical work. A non-discarded sampled
    # candidate is distinct from a consumed output/proposal: raw output 0
    # stays 0 and no candidate IDs are exported as consumed for that request.
    # The independent typed scenario supplies IDs, never a generated value.
    if any(not (guarded_batch or (request.phase == "prefill" and request.computed_tokens == 0)
                or (request.phase == "decode" and request.resumed_from_preemption
                    and request.recomputed_tokens == request.scheduled_tokens))
            or request.raw_model_output_tokens not in (0, 1)
            or any((request.mtp_proposed_tokens, request.mtp_verified_tokens, request.mtp_accepted_tokens,
                request.mtp_proposer_tokens, request.mtp_next_proposed_tokens))
            for request in disabled):
        raise NotImplementedError("V32 mixed disabled requests require fresh or explicit full preemption-replay rows")
    guard = "V32 source requires complete padded draft rows matching its declared passes, valid anchors and target IDs"
    if not isinstance(input_ids, tuple) or any(type(token) is not int or not 0 <= token < model.vocab_size for token in input_ids):
        raise NotImplementedError(guard + ": target IDs must be an in-vocabulary integer tuple")
    if (not consumers or len(consumers) + len(disabled) != len(step.requests)
            or any(request.mtp_proposer_tokens not in (0, num_drafts) for request in consumers)):
        raise NotImplementedError(guard + ": incomplete padded/disabled request partition or proposer depth")
    discarded_by_id = dict(zip(source_inputs.request_ids, source_inputs.discarded_rows, strict=True))
    # GPUModelRunner discards a sample while optimistic seq_len is still
    # behind Request.num_tokens. Ordinary unfinished prefill (including
    # prefix-hit context chunks) and complete preemption replay have no
    # consumed target sample, but the step-global padded drafter still runs.
    # llm_base_proposer.prepare_next_token_ids_padded takes its explicit
    # backup ID and publishes valid_count=0; no acceptance draw is added.
    for request in step.requests:
        if discarded_by_id[request.request_id]:
            if request.raw_model_output_tokens or any((request.mtp_verified_tokens,
                    request.mtp_padding_tokens, request.mtp_accepted_tokens)):
                raise ValueError("discarded GLM replay requires zero consumed sample and no verified/padding suffix")
            ordinary_prefill = (request.phase == "prefill"
                and request.recomputed_tokens == 0 and not request.resumed_from_preemption)
            complete_replay = request.recomputed_tokens == request.scheduled_tokens
            if (not (ordinary_prefill or complete_replay)
                    or not guarded_batch and (request.mtp_proposer_mode != "padded"
                                              or request.mtp_proposer_tokens != num_drafts)):
                raise NotImplementedError("discarded GLM source supports ordinary prefill or complete physical replay chunks with the full padded drafter")
    invalid_raw = tuple(request.request_id for request in consumers
        if not discarded_by_id[request.request_id]
        and request.raw_model_output_tokens != request.mtp_accepted_tokens + 1)
    if invalid_raw:
        raise NotImplementedError(guard + f": raw output differs from accepted draft prefix plus target for {invalid_raw!r}")
    invalid_anchors = tuple(request.request_id for request in step.requests
        if request.scheduled_tokens < request.mtp_verified_tokens + 1)
    if invalid_anchors:
        raise NotImplementedError(guard + f": scheduled rows lack a target anchor after verified drafts for {invalid_anchors!r}")
    # This synchronous source has one pending sampled token before the
    # scheduled draft suffix (scheduler.py:656-660,813-823). Extra target
    # rows need an explicit recomputation domain; they are not additional
    # speculative slots with no declared draft token.
    if any(request.phase == "decode" and request.recomputed_tokens == 0
            and request.scheduled_tokens != request.mtp_verified_tokens + 1 for request in consumers):
        raise ValueError("MTP target verification must schedule one terminal token after the verified draft tokens")
    block_size = source_inputs.block_size_tokens
    if pool.kv_cache is not None:
        actual_block_size = next(tier.block_size_tokens for tier in pool.kv_cache.tiers if tier.name.lower() == "hbm")
        if block_size != actual_block_size:
            raise ValueError("V32 logical source block size disagrees with its pool cache")
    step, input_ids, ordering = vllm_0_30_source_model_inputs(step, embedding_token_ids=input_ids,
        prompt_lengths=source_inputs.prompt_lengths,
        num_speculative_tokens=num_drafts)
    requests = step.requests
    discarded_rows = tuple(discarded_by_id[request.request_id] for request in requests)
    q_lens = tuple(request.scheduled_tokens for request in requests)
    kv_lens = tuple(request.computed_tokens + request.scheduled_tokens for request in requests)
    # The target uses absolute positions and all prompt KV. The drafter can
    # attend only to its valid suffix. Preserve physical slot coordinates,
    # RoPE positions and padded rows for all passes.
    draft_starts = None
    if source_inputs.draft_context_starts is not None:
        offsets = dict(zip(source_inputs.request_ids, source_inputs.draft_context_starts, strict=True))
        draft_starts = tuple(offsets[r.request_id] for r in requests)
        if any(start > r.computed_tokens for start, r in zip(draft_starts, requests, strict=True)):
            raise ValueError("draft suffix cannot start beyond the incoming query")
    starts = (0,) * len(requests) if draft_starts is None else draft_starts
    draft_lens = tuple(k - start for k, start in zip(kv_lens, starts, strict=True))
    phases = tuple(ordering["model_attention_phases"])
    rows, batch = sum(q_lens), len(q_lens)
    verified = tuple(request.mtp_verified_tokens for request in requests)
    accepted = tuple(request.mtp_accepted_tokens for request in requests)
    retained = _mtp_retained_last_rows(requests)
    positions = tuple(position for request in requests for position in range(request.computed_tokens,
        request.computed_tokens + request.scheduled_tokens))
    last_positions = tuple(positions[index] + num_drafts - 1 for index in retained)
    if max((*kv_lens, *(position + 1 for position in last_positions if drafter_executes))) > source_max_model_len:
        raise NotImplementedError("V32 cap-exceeded padded positions are outside the complete source domain")
    if (tuple(len(ids) for ids in drafts) != (rows, *((batch,) * (num_drafts - 1)))
            or any(token >= model.vocab_size for ids in drafts for token in ids)):
        raise ValueError("V32 scenario must supply independent in-vocabulary IDs for every row of every draft pass")
    if drafter_executes and any(drafts[0][index] != input_ids[index + 1] for index in range(rows - 1) if index not in retained):
        raise ValueError("V32 first-pass draft IDs disagree with the source global shift at non-sampled rows")
    # Disjoint logical per-request page arenas; no native block IDs or
    # KVAllocation are invented. A final recurrent write may extend a page.
    bases, arena_size = [], 0
    for length in kv_lens:
        bases.append(arena_size)
        arena_size += -(-(length + num_drafts - 1) // block_size) * block_size
    slots = tuple(bases[index] + request.computed_tokens + offset for index, request in enumerate(requests)
        for offset in range(request.scheduled_tokens))
    old_selected_contexts = tuple(positions[index] + 1 - start
                                  for index, start in zip(retained, starts, strict=True))
    assignments = pool.parallel_plan.layer_to_pipeline_stage
    pp = config.pipeline_parallel_size
    if (len(assignments) != model.num_hidden_layers or assignments != tuple(sorted(assignments))
            or set(assignments) != set(range(pp))):
        raise ValueError("V32 padded pipeline requires complete ordered nonempty target layer stages")
    ranges = tuple((assignments.index(stage), assignments.index(stage) + assignments.count(stage)) for stage in range(pp))
    packed_index_capacity = _mtp_packed_capacity(model, cache_dtype, num_drafts, block_size,
        source_inputs.parallel_drafting, max_batched_tokens, max_requests)
    from .traced_models import _DENSE_METADATA_SOURCE_CONTRACT
    reusable = (not _reuse_prefix and source_program_cache is not None
        and _replica_context is None
        # A complete collective group owns both target and proposer. PP,
        # replica projections and the single-trace issuer have different ports.
        and config.tensor_parallel_size > 1 and pp == 1 and drafter_executes
        and all(r.phase == 'decode' and r.scheduled_tokens == 1 + num_drafts
            and r.mtp_verified_tokens == num_drafts
            # The current physical proposer depth selects the branch. A
            # terminal row can discard all proposals, and a padded
            # anchor still executes all target rows with zero accepted.
            # ScheduleStep validates padding. Bind actual IDs, rejection
            # rows, current histories and the full per-layer routing below.
            and r.mtp_proposer_tokens == num_drafts and r.mtp_next_proposed_tokens in (0, num_drafts)
            # Rejected drafts leave overlap with the native high watermark;
            # an ordinary verification round still executes the same source branch.
            # Preemption and full-row replay retain the complete-source path.
            and not r.resumed_from_preemption and r.recomputed_tokens <= r.mtp_verified_tokens
            and not r.prefix_replay_tokens for r in requests)
        # The packed indexer owns fixed-width panels even for short rows.
        # The useful top-k, individual context lengths and each draft's
        # retained suffix are rebound below and reselected during lowering.
        and (glm_packed_remap_supported("sm90_fp8_flattened", model.num_attention_heads // config.tensor_parallel_size)
            if packed_index_capacity is not None else min(kv_lens) > model.index_topk + num_drafts)
        and _DENSE_METADATA_SOURCE_CONTRACT.unchanged())
    key = ('glm-mtp-fixed-source-v1',model,id(pool),num_drafts,q_lens,source_profile,source_max_model_len,
        max_batched_tokens,max_requests,workspace_initial_capacity_bytes,selection_source,
        prefill_attention_source,indexer_max_logits_mb,source_inputs.parallel_drafting,
        source_inputs.use_local_argmax_reduction,source_inputs.probabilistic,
        source_inputs.block_size_tokens,source_inputs.discarded_rows,cache_dtype,
        draft_starts is not None, norm_source_batch_invariant) if reusable else None
    invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    resolutions = (_source_expert_resolutions(model, step, pool, expert_routing, invocations, rows)
        if _replica_context is None else _replica_context.target_resolutions)
    frame = expert_frame()
    if frame is not None:
        draft_resolutions = frame.draft_resolutions
        if drafter_executes and len(draft_resolutions) != num_drafts:
            raise ValueError("independent EP draft pass count disagrees with its routing records")
    elif _replica_context is not None:
        draft_resolutions = _replica_context.draft_resolutions
    else:
        draft_resolutions = _glm_mtp_draft_resolutions(model, step, pool, expert_routing, source_inputs,
            rows=rows, batch=batch)

    if (source_program_cache is not None and pool.name in source_program_cache.mtp_programs
            and _replica_context is None and not _reuse_prefix and not _BYPASS_REUSE.get()
            and _DENSE_METADATA_SOURCE_CONTRACT.unchanged() and _MTP_RANK_SOURCE.unchanged()):
        from .traced_operators import _dsa_source_phase
        owner, checkpoint, *declaration = source_program_cache.mtp_programs[pool.name]
        if (owner is not pool or checkpoint is not model or packed_index_capacity is None
                or declaration != [source_profile, source_max_model_len, max_batched_tokens, max_requests,
                    selection_source, prefill_attention_source, cache_dtype, block_size, num_drafts,
                    norm_source_batch_invariant]):
            raise ValueError("MTP source disagrees with its physical pool, checkpoint or execution limits")
        phase = _dsa_source_phase(q_lens, kv_lens, phases, prefill_attention_source, num_drafts, flattened_decode=True)
        # Rejection, indexer flattening and the T-1 shift are separate source decisions.
        speculative = any(n > 1 and p == "decode" for n, p in zip(q_lens, phases, strict=True))
        control = (phase, speculative, any(verified), rows == 1, drafter_executes)
        branch_key = ("mtp", pool.name, control, workspace_initial_capacity_bytes, block_size, num_drafts,
            packed_index_capacity, drafter_executes and batch == 1)
        branch = source_program_cache.lookup(branch_key)
        if branch is None or branch._eager_pool is not pool:
            raise ValueError("MTP control flow or workspace entry is absent from the declared program")
        # Historically a repeated full verification kept its first public
        # call namespace. Keep only that name. All physical ports and
        # routing invocation IDs belong to this step.
        labels = source_program_cache.glm_verification_names
        namespace = labels[key] if reusable and key in labels else step.step_id
        # Prefill and partial verification keep local lifetimes only. Their
        # public names change each step and must not populate the capture cache.
        bound = _bind_mtp_source(branch, model, step, namespace,
            storage_cache=source_program_cache, storage_namespace=namespace if reusable else branch.source.namespace,
            q=q_lens, kv=kv_lens, phases=phases,
            ids=input_ids, ordering=ordering, drafts=drafts, verified=verified, accepted=accepted,
            discarded=discarded_rows, retained=retained, positions=positions, selected=old_selected_contexts,
            draft_lens=draft_lens, arena=arena_size, resolutions=resolutions, invocations=invocations,
            draft_resolutions=draft_resolutions, capacity=packed_index_capacity,
            workspace=workspace_initial_capacity_bytes)
        if reusable:
            labels[key] = namespace
        return bound_source(bound)

    program = source_program_cache.lookup(key) if reusable else None
    if program is not None and not program.source_unchanged():
        program = None
        reusable = False
    namespace = step.step_id if program is None else program.source.namespace
    prefix_only = _reuse_prefix or program is not None
    tp = config.tensor_parallel_size
    if frame is not None:
        stages = tuple(tuple(frame.traces[rank] for rank in pool.physical_ranks_for_pipeline_stage(stage))
                       for stage in range(pp))
        groups = tuple(frame.groups[frame.program.ranks[traces[0].rank].groups["tensor"]]
                       if len(traces) > 1 else None for traces in stages)
    elif _replica_context is not None:
        stages = tuple(_replica_context.traces[stage * tp:(stage + 1) * tp] for stage in range(pp))
        groups = tuple(_replica_context.target_contexts[stage * tp].tensor_group for stage in range(pp))
    else:
        stages = tuple(tuple(ForwardTrace(rank=rank, namespace=f"{namespace}:rank-{rank}")
            for rank in pool.physical_ranks_for_pipeline_stage(stage)) for stage in range(pp))
        groups = tuple(None if len(traces) == 1 else ForwardCollectiveGroup(traces,
            namespace=namespace if pp == 1 else f"{namespace}:stage-{stage}")
            for stage, traces in enumerate(stages))
    if program is not None:
        parameters=program.parameter_prefix(input_ids=input_ids,drafts=drafts,ordering=ordering,
            kv_lens=kv_lens,draft_lens=draft_lens,selected=old_selected_contexts,
            retained=retained,arena_size=arena_size,
            verified=verified,accepted=accepted)
        if parameters is not None:
            bound = _GLMMTPSourceProgram.bind(program, program.mtp_prefix, resolutions, invocations,
                                               draft_resolutions, step, parameters=parameters)
            if bound is not None:
                return bound_source(bound)

    source = _mtp_source(step_id=namespace,
        replicated=source_program_cache is not None and _replica_context is None and _MTP_RANK_SOURCE.unchanged(),
        model=model, pool=pool, stages=stages, groups=groups, ranges=ranges, rows=rows, batch=batch,
        source_profile=source_profile, source_max_model_len=source_max_model_len,
        max_batched_tokens=max_batched_tokens, max_requests=max_requests,
        workspace_initial_capacity_bytes=workspace_initial_capacity_bytes, selection_source=selection_source,
        prefill_attention_source=prefill_attention_source, cache_dtype=cache_dtype,
        packed_index_capacity=packed_index_capacity, expert_size=expert_size, block_size=block_size,
        input_ids=input_ids, q_lens=q_lens, kv_lens=kv_lens, phases=phases, slots=slots, arena_size=arena_size,
        ordering=ordering, invocations=invocations, resolutions=resolutions, num_drafts=num_drafts,
        drafter_executes=drafter_executes, drafts=drafts, draft_lens=draft_lens, draft_starts=draft_starts,
        draft_resolutions=draft_resolutions, verified=verified, accepted=accepted, discarded_rows=discarded_rows,
        retained=retained, positions=positions, old_selected_contexts=old_selected_contexts, bases=bases,
        starts=starts, _replica_context=_replica_context, prefix_only=prefix_only,
        norm_source_batch_invariant=norm_source_batch_invariant)
    arguments = dict(input_ids=input_ids,source_profile=source_profile,source_max_model_len=source_max_model_len,
        max_batched_tokens=max_batched_tokens,max_requests=max_requests,
        workspace_initial_capacity_bytes=workspace_initial_capacity_bytes,selection_source=selection_source,
        prefill_attention_source=prefill_attention_source,source_inputs=source_inputs,
        indexer_max_logits_mb=indexer_max_logits_mb,legacy_skip_topk_by_data_rank=legacy_skip_topk_by_data_rank,
        cache_dtype=cache_dtype, norm_source_batch_invariant=norm_source_batch_invariant)
    if program is not None:
        bound = _GLMMTPSourceProgram.bind(program,source,resolutions,invocations,draft_resolutions,step)
        if bound is not None:
            return bound_source(bound)
        return trace_glm_dsa_mtp_forward(model,step,pool,expert_routing,**arguments)
    if reusable:
        def build_prefix():
            return trace_glm_dsa_mtp_forward(model, step, pool, expert_routing, _reuse_prefix=True, **arguments)
        program = _GLMMTPSourceProgram.create(source, model, pool, num_drafts=num_drafts, build_prefix=build_prefix)
        source_program_cache.store_structure(key, program)
        return program.snapshot()
    return source


# The replicated call includes rejection and every proposer pass. A wrapped
# sampling primitive must still execute independently on every rank.
_MTP_RANK_SOURCE = _DenseMetadataSourceGuard((__name__, MTPSourceOps.__module__))
_MTP_RANK_SOURCE.seal()
