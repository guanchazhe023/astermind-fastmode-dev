"""Bind one scheduled row domain to its physical expert and backbone groups."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import MappingProxyType

from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE

from .runtime_inputs import K3DataParallelSourceInputs, K3SourceInputs, V32PaddedMTPInputs
from .traced_forward import (
    ForwardCollectiveGroup, ForwardPipelineGroup, ForwardTrace, ForwardWorkspace,
    _source_bound_node_sequence, _source_local_expert_fields,
)


@dataclass(frozen=True, slots=True)
class ExpertFrame:
    program: object
    traces: dict
    groups: dict
    resolutions: tuple | None
    namespace: str
    draft_resolutions: tuple = ()

    def for_context(self, lane):
        if self.resolutions is None:
            raise ValueError("an open expert program has no step routing records")
        if self.program.pool.parallel_plan.config.context_parallel_size == 1:
            if lane:
                raise ValueError("unexpected context lane in local expert routing")
            return self.resolutions
        return self.resolutions[lane]

    def shard(self, trace, resolution):
        layer = resolution.routing_provenance["layer_index"]
        if self.traces[trace.rank] is not trace:
            raise ValueError("expert source changed physical trace or routing record")
        if layer is None:
            if not any(resolution is record for record in self.draft_resolutions):
                raise ValueError("draft expert source changed its routing record")
            return self.program.draft_expert_shards[trace.rank]
        lane = self.program.ranks[trace.rank].coordinates.context
        if self.for_context(lane)[layer] is not resolution:
            raise ValueError("expert source changed physical trace or routing record")
        return self.program.expert_shards[trace.rank, layer]

    def reduce(self, routed, resolution, shared=None):
        """Only routed partials span both axes. Shared MLPs are TP-only."""
        shard = self.shard(routed.trace, resolution)
        invocation = resolution.routing_provenance["moe_invocation_id"]
        return self.reduce_shard(routed, shard, invocation, shared)

    def reduce_shard(self, routed, shard, invocation, shared):
        pool = self.program.pool
        for dimension, members in shard.reductions:
            group = self.groups[members]
            config = pool.collective_for("all_reduce")
            routed = group.call(invocation + ":" + dimension + "-sum", routed,
                pool_name=pool.name, config=config, inplace=False,
                group_dimension=dimension, moe_invocation_id=invocation)
            if dimension == "tensor" and shared is not None:
                shared = group.call(invocation + ":shared-sum", shared,
                    pool_name=pool.name, config=config, inplace=False)
        return routed, shared


# Each scope is a single synchronous model forward. No state survives the step.
_active = ContextVar("expert_frame", default=None)


def expert_frame():
    return _active.get()


def source_trace(*, rank, namespace):
    frame = expert_frame()
    if frame is None:
        return ForwardTrace(rank=rank, namespace=namespace)
    return frame.traces[rank]


def bind_expert_replicas(model, step, deployment, program, runtime, devices, hbm_kv_slots,
                         source_program_cache=None):
    """Run each backbone on its own ranks. Resolve routing once per DP input."""
    from .traced_models import _source_expert_resolutions, _build_source

    pool = program.pool
    config = pool.parallel_plan.config
    cp = config.context_parallel_size
    from .traced_causal_context import ordinary_mla_source
    from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import is_glm_fp8_distributed_source_scope, is_glm_pcp_source_scope
    glm_pcp = (cp > 1 and not runtime.graph_execution.enabled and (
        is_glm_pcp_source_scope(pool, model) or is_glm_fp8_distributed_source_scope(pool, model)))
    causal = (cp > 1 and not runtime.graph_execution.enabled
              and runtime.vllm_model_runner is None and (ordinary_mla_source(model, runtime)
                  or runtime.model_execution_version == "vllm_0_30_0"
                  and model.attention_layout in ("hybrid_kda_mla", "dsv4_sparse_mla")))
    if not causal and (cp > 1 or runtime.graph_execution.enabled
            or config.decode_context_parallel_size > 1 and model.attention_layout == "standard_gqa") and (
            model.attention_layout != "standard_gqa" and not glm_pcp or runtime.model_execution_version != "vllm_0_30_0"
            or runtime.vllm_model_runner is not None or config.pipeline_parallel_size != 1
            and not (glm_pcp and model.weight_dtype == "bf16")):
        raise NotImplementedError(f"{pool.name}: context and graph expert inputs require a supported single V1 attention stage")
    if runtime.glm_mnnvl_fused_allreduce:
        raise NotImplementedError(f"{pool.name}: independent EP lacks the requested fused reduction binding")
    # K3 routes the verified queries on the target. Neither its dense
    # EAGLE3 MLP nor CPU ngram adds a draft expert dispatch.
    eagle = isinstance(runtime.model_source_inputs, K3SourceInputs) and runtime.model_source_inputs.eagle3
    if eagle or any(r.mtp_proposer_mode == "ngram" for r in step.requests):
        if (model.kimi_k3_semantics is None or not isinstance(runtime.model_source_inputs, K3SourceInputs)
                or not runtime.model_source_inputs.spec_state_indices):
            raise ValueError("K3 speculation requires private K3 verification state")
        runtime.model_source_inputs.validate_queries(step.requests)
    has_moe_drafts = not eagle and any(request.mtp_proposer_mode == "padded" for request in step.requests)
    if has_moe_drafts and not isinstance(runtime.model_source_inputs, V32PaddedMTPInputs):
        raise NotImplementedError(f"{pool.name}: independent EP requires typed padded draft routing inputs")
    ids = runtime.embedding_token_ids
    if ids is not None and len(ids) != step.token_count:
        raise ValueError("expert replica input IDs do not cover the scheduled rows")
    requests = [[] for _ in range(config.data_parallel_size)]
    indices = [[] for _ in requests]
    rows = [[] for _ in requests]
    offset = 0
    for index, request in enumerate(step.requests):
        dp = request.data_parallel_rank
        if not 0 <= dp < len(requests):
            raise ValueError(f"{pool.name}: request outside deployed DP queues")
        requests[dp].append(replace(request, data_parallel_rank=0))
        indices[dp].append(index)
        rows[dp].extend(range(offset, offset + request.scheduled_tokens))
        offset += request.scheduled_tokens
    state = runtime.model_source_inputs
    if isinstance(state, K3DataParallelSourceInputs):
        if (len(state.source_inputs_by_replica) != len(requests)
                or any((source is None) != (not selected) or source is not None
                    and source.request_ids != tuple(r.request_id for r in selected)
                    for source, selected in zip(state.source_inputs_by_replica, requests, strict=True))):
            raise ValueError(f"{pool.name}: hybrid cache receipts disagree with scheduled DP requests")
    for lengths in (runtime.symbolic_source_prompt_lengths, runtime.v4_source_prompt_lengths):
        if lengths is not None and len(lengths) != len(step.requests):
            raise ValueError(f"{pool.name}: prompt lengths must cover every scheduled request")
    invocations = tuple(f"{step.step_id}:layer-{i}:moe" for i in range(model.num_hidden_layers))
    # Each independent DP queue dispatches its own backbone. EP copies of
    # one query shard share a single current-step routing record.
    active, draft_active, local_steps, local_inputs = {}, {}, {}, {}
    for dp, selected in enumerate(requests):
        if not selected:
            continue
        local_step = replace(step, requests=tuple(selected), preempted_request_ids=(),
            finished_request_ids=tuple(r.request_id for r in selected if r.request_id in step.finished_request_ids))
        local_steps[dp] = local_step
        local_runtime = replace(runtime, worker_input_history=None,
            embedding_token_ids=None if ids is None else tuple(ids[i] for i in rows[dp]))
        if runtime.worker_input_history is not None:
            from .graph_padding import bind_vllm030_worker_buffer
            if len(runtime.worker_input_history) != len(requests) or cp != 1:
                raise ValueError("independent EP requires one input history per unpartitioned DP queue")
            local_runtime, _ = bind_vllm030_worker_buffer(local_step, local_runtime, runtime.worker_input_history[dp])
        local_inputs[dp] = local_runtime
        shape = runtime.graph_execution.resolve_step(local_step, context_parallel_size=cp)
        records = tuple(_source_expert_resolutions(model, step, pool, runtime.expert_routing,
            invocations, shape.model_input_tokens, replica=dp, context=lane) for lane in range(cp))
        active[dp] = records[0] if cp == 1 else records
        if has_moe_drafts:
            from .traced_glm_mtp import _glm_mtp_draft_resolutions
            draft_active[dp] = _glm_mtp_draft_resolutions(model, step, pool, runtime.expert_routing, state,
                rows=sum(request.scheduled_tokens for request in selected), batch=len(selected), replica=dp)
        else:
            draft_active[dp] = ()
    capacities = runtime.symbolic_workspace_initial_capacity_bytes
    if capacities is not None and len(capacities) != len(pool.ranks):
        raise ValueError(f"{pool.name}: expected one workspace capacity per physical worker")
    if hbm_kv_slots is not None and len(hbm_kv_slots[0]) != len(step.requests):
        raise ValueError(f"{pool.name}: physical KV slots must cover each scheduled request")
    # Both DP1 programs contain every backbone. V3 needs a fresh prefill,
    # while V4 binds the actual context of each packed request.
    if (not _BYPASS_REUSE.get() and source_program_cache is not None
            and (pool.name in source_program_cache.v4_programs
                or pool.name in source_program_cache.v3_programs
                and not any(r.scheduled_tokens > 1 and r.computed_tokens for r in step.requests))):
        if config.data_parallel_size != 1 or cp != 1 or set(active) != {0}:
            raise ValueError("compiled expert replicas require a single active input domain")
        source = _build_source(local_steps[0], model, deployment,
            runtime_inputs=local_inputs[0], devices=devices, hbm_kv_slots=hbm_kv_slots,
            source_program_cache=source_program_cache, expert_routes=(invocations, active[0]))
        return source, MappingProxyType(active), MappingProxyType(draft_active)

    def forward(dp, local_id, local):
        local_step = replace(local_steps[dp], step_id=local_id)
        inputs = {}
        for key in ("symbolic_source_prompt_lengths", "v4_source_prompt_lengths"):
            lengths = getattr(runtime, key)
            if lengths is not None:
                inputs[key] = tuple(lengths[i] for i in indices[dp])
        if isinstance(state, K3DataParallelSourceInputs):
            inputs["model_source_inputs"] = state.source_inputs_by_replica[dp]
        if capacities is not None:
            inputs["symbolic_workspace_initial_capacity_bytes"] = tuple(
                capacities[pool.logical_rank_for_physical_rank(rank)] for rank in local.ranks)
        local_slots = None
        if hbm_kv_slots is not None:
            slots, capacity = hbm_kv_slots
            local_slots = tuple(slots[i] for i in indices[dp]), capacity
        return _build_source(local_step, model, deployment,
            runtime_inputs=replace(local_inputs[dp], **inputs), devices=devices, tensor_source=local,
            hbm_kv_slots=local_slots)

    collective_profile = (runtime.symbolic_forward_source
        if glm_pcp and model.weight_dtype == "bf16" and len(set(pool.node_ids)) > 1 else None)
    joined = trace_expert_replicas(program, step.step_id, active, capacities, forward, draft_active,
                                   collective_profile=collective_profile)
    if runtime.graph_execution.enabled:
        from .traced_models import _remap_collective_capture_nodes
        _remap_collective_capture_nodes(joined)
    return joined, MappingProxyType(active), MappingProxyType(draft_active)


def trace_expert_replicas(program, namespace, active, capacities, forward, draft_active=None, *,
                          collective_profile=None, startup_routes=None):
    """Join the deployed backbones and their ordered reductions, open or concrete."""
    pool = program.pool
    compiling = active is None
    if startup_routes is not None and (not compiling or pool.parallel_plan.config.data_parallel_size != 1
            or pool.parallel_plan.config.context_parallel_size != 1):
        raise ValueError("startup expert routes require one unpartitioned input domain")
    if compiling:
        active = {dp: startup_routes for dp, _, _ in program.tensor_sources}
    traces = {rank: ForwardTrace(rank=rank, namespace=f"{namespace}:rank-{rank}")
              for rank in pool.ranks}
    # A dormant DP replica retains its workspace, with no operators or KV writes.
    if capacities is not None:
        for rank, capacity in zip(pool.ranks, capacities, strict=True):
            if program.ranks[rank].coordinates.data not in active:
                ForwardWorkspace(traces[rank], "worker.workspace", alignment_bytes=256,
                    initial_capacity_bytes=capacity, locked=True)
    groups = {}
    for rank in traces:
        if program.ranks[rank].coordinates.data not in active:
            continue
        for axis in ("tensor", "expert", "sequence", "decode_context"):
            members = program.ranks[rank].groups[axis]
            if len(members) > 1 and members not in groups:
                groups[members] = ForwardCollectiveGroup(tuple(traces[r] for r in members),
                    namespace=f"{namespace}:moe-{axis}-group-{rank}")
    subgroups = list(groups.values())
    for dp, owner, local in program.tensor_sources:
        if dp not in active:
            continue
        frame = ExpertFrame(program, traces, groups, active[dp], namespace,
            () if compiling else draft_active[dp])
        token = _active.set(frame)
        try:
            source = forward(dp, f"{namespace}:dp-{dp}:ep-{owner}", local)
        finally:
            _active.reset(token)
        if isinstance(source, ForwardTrace):
            actual = (source,)
        elif isinstance(source, ForwardPipelineGroup):
            actual = source.traces
            subgroups.extend(source.collective_groups)
        elif isinstance(source, ForwardCollectiveGroup):
            actual = source.traces
            subgroups.extend(source.subgroups)
            if source._submissions:
                source.subgroups = ()
                subgroups.append(source)
        else:
            raise TypeError(f"{pool.name}: unrecognized expert backbone source {type(source).__name__}")
        if tuple(traces[r] for r in local.ranks) != actual:
            raise ValueError(f"{pool.name}: backbone source did not execute assigned expert ranks")
    if collective_profile is not None:
        # These reductions are joined outside each local PCP backbone.
        for group in groups.values():
            for key, node in tuple(group._contracts.items()):
                group._contracts[key] = node.with_attributes({**node.attributes,
                    "model_source_profile": collective_profile})
    subgroups = tuple({id(group): group for group in subgroups}.values())
    return ForwardCollectiveGroup(tuple(traces.values()), namespace=namespace if compiling else namespace + ":joined",
        subgroups=subgroups)


def _routed_source_rows(graph, node, sources, physical):
    """Count only live assignments, keeping the wire and compute domains distinct."""
    from .step_operator_graph import OperatorType

    attrs = node.attributes
    # The integer dispatch carries the top-k IDs. Each router which masks
    # a tail declares its own valid prefix, including zero for idle ranks.
    inputs = (graph.node(edge.source) for edge in graph.incoming_edges(node.node_id) if edge.kind == "data")
    dispatches = [parent for parent in inputs if parent.kind is OperatorType.COLLECTIVE
                  and parent.dtype == "int32" and parent.attributes["operation"] == "all_gatherv"]
    if len(dispatches) != 1 or dispatches[0].attributes["participants"] != sources:
        raise ValueError(f"{node.node_id}: masked routes require their source ID dispatch")
    dispatch = dispatches[0]
    if dispatch.attributes["symbolic_variable_rows"] != physical:
        raise ValueError(f"{node.node_id}: expert ID and combine partitions disagree")
    valid = {}
    for edge in graph.incoming_edges(dispatch.node_id):
        if edge.kind != "data":
            continue
        producer = graph.node(edge.source)
        if producer.rank in valid or producer.rank not in sources:
            raise ValueError(f"{node.node_id}: ambiguous expert ID producer")
        data = producer.attributes
        valid[producer.rank] = (data["symbolic_padding_valid_prefix"] if "symbolic_padding_valid_prefix" in data
                                else producer.shape["rows"])
    if len(valid) != len(sources):
        raise ValueError(f"{node.node_id}: missing expert ID producer")
    rows = tuple(valid[rank] for rank in sources)
    if (any(type(n) is not int or not 0 <= n <= size for n, size in zip(rows, physical, strict=True))
            or sum(rows) != attrs["source_valid_tokens"]):
        raise ValueError(f"{node.node_id}: routed rows disagree with source padding masks")
    return rows


def bind_shared_expert_work(graph, program, model, routing):
    """Reconcile dispatch partitions with the W2 source and owner sets.

    Store evidence alongside the graph. It never enters a physical call key.
    """
    from astermind.engine.compute.uni3sim.src.serving.parallelism.distributed_model_graph import RoutedWork
    from astermind.engine.compute.uni3sim.src.serving.parallelism.ep import local_expert_counts
    from .runtime_inputs import dispatch_histograms, _PROFILE_LAYER_ROUTING_DISTRIBUTION
    from .step_operator_graph import OperatorType

    if not program.expert_shards:
        return
    # The physical source can fuse the shared branch into a late TP sum.
    # Retain its compiled participants and model scaling for graph validation.
    object.__setattr__(graph, "_shared_experts", (program, model.routed_scaling_factor))
    ordinals = {layer: ordinal for layer, ordinal, _ in program.expert_layers}
    splits = {}
    dispatch = any(shard.dispatch for shard in program.expert_shards.values())
    body = graph
    if not dispatch and "_sink_projection" in vars(graph):
        from .traced_forward import ForwardKVCacheGroup
        if ForwardKVCacheGroup.completion_boundary(graph) is not None:
            # The terminal writes have no expert weights or dispatch rows.
            body = graph._sink_projection[0]
    fields = None if dispatch else _source_local_expert_fields(body)
    nodes = (_source_bound_node_sequence(body, expert_binding=True, local_ports=not dispatch)
             if fields is None else ())
    for node in nodes:
        data = node.attributes
        if (node.pool_name == program.pool.name and node.kind is OperatorType.COLLECTIVE
                and data["operation"] == "reduce_scatterv" and "moe_invocation_id" in data):
            key = data["moe_invocation_id"], data["participants"]
            if key in splits:
                raise ValueError(f"{node.node_id}: duplicate expert combine")
            splits[key] = data["symbolic_variable_rows"]
    work, groups, masked_rows = {}, {}, {}
    if fields is None:
        fields = ((node, node.shape, node.attributes, node.attributes)
                  for node in nodes if node.kind is OperatorType.FUSED_MOE)
    for node, shape, attrs, route in fields:
        if node.pool_name != program.pool.name:
            continue
        provenance = route["routing_provenance"]
        layer = provenance["layer_index"]
        if layer not in ordinals:  # A draft or loop pass has its own invocation and graph contract.
            continue
        shard = program.expert_shards[node.rank, layer]
        owned = shard.layout.expert_ids
        logical = (attrs["source_logical_intermediate"] if "source_logical_intermediate" in attrs
                   else shape["intermediate"])
        if (attrs["owned_experts"] != owned or attrs["expert_rank"] != shard.owner
                or logical != shard.intermediate):
            raise ValueError(f"{node.node_id}: expert weights disagree with the distributed program")
        # Only an actual variable all-gather has multiple source row domains.
        if not shard.dispatch:
            continue
        # An internal MoE sequence split has its own physical row order.
        # Otherwise TP copies may gather only over their data/context peers.
        sources = shard.participants if "source_pcp_expert_rows" in attrs else shard.dispatch
        key = attrs["moe_invocation_id"], sources
        if key not in splits:
            raise ValueError(f"{node.node_id}: missing expert scatter to the compiled source ranks")
        rows = splits[key]
        if sum(rows) != node.shape["tokens"] or len(rows) != len(sources):
            raise ValueError(f"{node.node_id}: dispatch row count disagrees with expert input")
        if "source_valid_tokens" in attrs and attrs["source_valid_tokens"] != node.shape["tokens"]:
            if key not in masked_rows:
                masked_rows[key] = _routed_source_rows(graph, node, sources, rows)
            rows = masked_rows[key]
            if sum(rows) != attrs["source_valid_tokens"]:
                raise ValueError(f"{node.node_id}: ranks disagree on the number of live expert rows")
        ordinal = ordinals[layer]
        domain = (shard.participants, sources, rows, provenance["step_id"],
                  ordinal if routing.distribution == _PROFILE_LAYER_ROUTING_DISTRIBUTION else None)
        if domain not in groups:
            counts = dispatch_histograms(routing, model, program.pool, provenance, shard.participants, rows, ordinal)
            if counts is None:  # The canonical replay record is aggregate-only.
                groups[domain] = None
            else:
                total = tuple(map(sum, zip(*counts, strict=True)))
                groups[domain] = total, MappingProxyType(dict(zip(sources, counts, strict=True))), {}
        if groups[domain] is None:
            continue
        total, counts, partitions = groups[domain]
        if attrs["tokens_per_expert"] != total:
            raise ValueError(f"{node.node_id}: per-source routes disagree with the current global histogram")
        if node.rank not in partitions:
            partitions[node.rank] = RoutedWork(node.rank, owned, sources,
                                               local_expert_counts(total, owned), counts)
        work[node.node_id] = partitions[node.rank]
    if work:
        object.__setattr__(graph, "_expert_work", MappingProxyType(work))
