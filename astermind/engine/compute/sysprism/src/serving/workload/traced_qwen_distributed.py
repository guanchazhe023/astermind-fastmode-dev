"""Source declarations and per-step operands for distributed GQA MoE."""

from math import gcd
from types import MappingProxyType
from typing import NamedTuple

from astermind.engine.compute.sysprism.src.serving._reuse import _BYPASS_REUSE, bound_source
from astermind.engine.compute.sysprism.src.serving.deployment.validated_scope import gqa_embedding_source, is_qwen3_moe_dp_sp_source_scope

from .traced_forward import (
    ForwardCollectiveGroup, ForwardPipelineGroup, _SequencePorts, _SourceAxis,
    _bind_eager_namespace, _native_recipe_matches, _native_recipe_signature,
)


class _RankBinding(NamedTuple):
    arguments: dict
    q_lens: tuple
    kv_lens: tuple
    axes: dict
    metadata: dict


def _embedding_ids(pool, version):
    """Declare the IDs consumed by a fused shard or by the unsharded table."""
    from .traced_models import _torch213_full_embedding

    tp = pool.parallel_plan.config.tensor_parallel_size
    if (gqa_embedding_source(pool.hardware_id, version, tp) == "vocab_embedding"
            or tp == 1 and version == "vllm_0_30_0" and _torch213_full_embedding(pool.hardware_id)):
        return _SourceAxis("input_ids")
    return None


def _lane_degree(config):
    return config.tensor_parallel_size if config.enable_expert_parallel else config.sequence_parallel_size


def _dp_branches(config, graph):
    # An aligned sequence has no partial shard. A single row uses the
    # concrete empty-lane decisions of TokenLayout. Captures additionally
    # distinguish an active prefix from a full backing.
    degree = _lane_degree(config)
    if not graph.enabled:
        yield ("NONE", None, False, "single"), 1, 1
        if config.decode_context_parallel_size > 1:
            yield ("NONE", None, False, "dcp"), 1, 1
    rows = _SourceAxis("lane", degree) if degree > 1 else _SourceAxis("T")
    yield ("NONE", None, False, "prefill"), rows, rows
    # More than one sampled row needs a materialized TP logits reorder.
    # The attention variant depends on whether every query has length one.
    if not graph.enabled:
        yield ("NONE", None, False, "batch"), rows, rows
        if config.decode_context_parallel_size == 1:
            yield ("NONE", None, False, "decode_batch"), rows, rows
    previous = 0
    for physical in graph.capture_sizes:
        yield ("PIECEWISE", physical, False, "single" if physical == 1 else "prefill"), physical, physical
        if physical == 1 and config.decode_context_parallel_size > 1:
            yield ("PIECEWISE", physical, False, "dcp"), 1, 1
        if physical > 1 and previous == 0:
            yield ("PIECEWISE", physical, True, "single"), 1, physical
        if physical > max(previous + 1, 2):
            yield ("PIECEWISE", physical, True, "prefill"), _SourceAxis("valid"), physical
        previous = physical


def _fa3(hardware):
    return hardware.supports_source_contract("vllm_0_30_fa3_gqa_fresh_prefill")


def _compile_branch(program, pool, runtime, hardware, source, rows, batch, peers):
    from .traced_models import (
        _annotate_dense_source_program, _bind_ordinary_fa3_gqa_source, _compile_eager_axes, _DISTRIBUTED_SOURCE_CONTRACT,
        _bind_context_pack_views, _link_source_program,
    )

    if _fa3(hardware):
        _bind_ordinary_fa3_gqa_source(source, pool, hardware, runtime.model_execution_version,
            graph_execution=runtime.graph_execution, vllm_model_runner=runtime.vllm_model_runner)
    config = pool.parallel_plan.config
    bind_packs = ((config.context_parallel_size > 1 or config.decode_context_parallel_size > 1)
        and hardware.supports_source_contract("h200_partial_source_programs"))
    for trace in source.traces:
        if bind_packs:
            _bind_context_pack_views(trace)
        _annotate_dense_source_program(trace, runtime, bind_norm=False, stamp=False)
    if type(source) is ForwardPipelineGroup:
        # Preserve the stage order of the PP graph, including the cross-stage
        # sends. The source frame owns each actual subgroup exactly once.
        pipeline = source
        graph = pipeline.graph
        members = []
        for stage in pipeline.collective_groups:
            members.extend((stage, *stage.subgroups))
            stage.subgroups = ()
        source = ForwardCollectiveGroup(pipeline.traces, namespace=pipeline.namespace, subgroups=tuple(members))
        source._recorded_graph = graph
    extra = {name: _SourceAxis(name) for name in ("lane", "dispatch", "chunk")}
    branch = _compile_eager_axes(source, rows, batch, extra_axes=extra)
    if hardware.supports_source_contract("vllm_source_vector_launch_binding"):
        branch.graph.bind_model_execution_version(runtime.model_execution_version)
    branch._retained_full_execution_context = (hardware, runtime.graph_execution,
        runtime.norm_source_batch_invariant)
    for trace in source.traces:
        trace.token_layout = None
    branch._operator_order_by_rank = source._joined_parts(order_only=True)
    branch._dense_eager_metadata_guard = _DISTRIBUTED_SOURCE_CONTRACT
    branch._eager_pool = pool
    branch._distributed_ranks = program.pools[pool.name].ranks
    branch._distributed_contract = (program.model, hardware, runtime.graph_execution,
        runtime.symbolic_forward_source, runtime.target_sampling_source)
    branch._distributed_ports = (branch._eager_axes, tuple(rank._eager_axes for rank in branch.rank_programs),
        branch._eager_collectives, _native_recipe_signature(branch), program.pools[pool.name].expert_shards)
    _link_source_program(branch, program.deployment, peers)
    return branch


def compile_distributed_programs(program, pool, runtime, hardware):
    """Link declared branches without a request, a route, or a cache history."""
    from .traced_models import _CaptureAxes, _QwenWorkerInput, _trace_qwen_dp_workers, _UNBOUND_ROUTE

    model, config = program.model, pool.parallel_plan.config
    if (model.model_type != "qwen3_moe" or runtime.model_execution_version != "vllm_0_30_0"
            or config.independent_expert_axis
            or runtime.target_sampling_source != "vllm_0_30_plain_greedy_bf16"
            or runtime.graph_execution.configured_mode not in ("NONE", "PIECEWISE")):
        return None
    if config.context_parallel_size > 1 and config.data_parallel_size == 1:
        return _compile_context_programs(program, pool, runtime, hardware)
    if not is_qwen3_moe_dp_sp_source_scope(pool, model):
        return None
    if config.context_parallel_size > 1:
        return _compile_joint_programs(program, pool, runtime, hardware)
    dp, tp = config.data_parallel_size, config.tensor_parallel_size
    namespace = f"source:{pool.name}:dp"
    invocations = tuple(f"{namespace}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    ids = _embedding_ids(pool, runtime.model_execution_version)
    branches = {}
    for key, real, work in _dp_branches(config, runtime.graph_execution):
        mode, physical, padded, control = key
        capture = None if physical is None else _CaptureAxes(work, real, runtime.vllm_model_runner, padded, mode)
        batch = _SourceAxis("B") if control in ("batch", "decode_batch") else 1
        query = 1 if control in ("single", "dcp", "decode_batch") else _SourceAxis("max_query")
        ports = _SequencePorts(real, batch, query, _SourceAxis("kv"),
            _SourceAxis("capacity"), _SourceAxis("slots"), _SourceAxis("indices"))
        worker = _QwenWorkerInput(None, ids, None, capture, None, None, ports, ports.kv, ports.capacity, ports.slots)
        lane_rows = (work,) * dp
        if config.enable_expert_parallel and tp > 1:
            lane_rows = ((-(-work // tp) if type(work) is int else work // tp),) * (dp * tp)
        decode_context = None
        if control == "dcp":
            from .traced_token_layout import ContextPorts
            decode_context = ContextPorts(1, False, (1,), ids)
        source = _trace_qwen_dp_workers(model, pool, namespace, (worker,) * dp, (real,) * dp,
            (work,) * dp, lane_rows, invocations, (_UNBOUND_ROUTE,) * model.num_hidden_layers,
            runtime.symbolic_forward_source, runtime.graph_execution, True, None, request_rows=(real,) * dp, decode_context=decode_context)
        branches[key] = _compile_branch(program, pool, runtime, hardware, source, real, batch, branches.values())
    return MappingProxyType(branches)


def _validate_branch(branch, pool, model, hardware, runtime):
    from .traced_models import _DISTRIBUTED_SOURCE_CONTRACT

    expected = branch._distributed_contract
    layout, ranks, collectives, signature, shards = branch._distributed_ports
    if (branch._dense_eager_metadata_guard is not _DISTRIBUTED_SOURCE_CONTRACT
            or not _DISTRIBUTED_SOURCE_CONTRACT.unchanged()
            or branch._eager_pool is not pool or expected[0] is not model or expected[1] != hardware
            or expected[2:] != (runtime.graph_execution, runtime.symbolic_forward_source, runtime.target_sampling_source)
            or not _native_recipe_matches(branch, signature) or collectives is not branch._eager_collectives
            or layout is not branch._eager_axes or any(rank._eager_axes is not declared
                for rank, declared in zip(branch.rank_programs, ranks, strict=True))):
        raise ValueError("distributed GQA source, rank or collective ports changed after initialization")
    return shards


def _bind_branch(model, pool, step, cache, execution_context, key, bindings, routes):
    from .traced_models import _bind_eager_axes

    hardware, runtime = execution_context
    branch = cache.distributed_programs[pool.name][key]
    shards = _validate_branch(branch, pool, model, hardware, runtime)
    if set(bindings) != set(pool.ranks):
        raise ValueError("distributed GQA source is missing an active rank")
    first = bindings[pool.ranks[0]]
    result = _bind_eager_axes(branch, model, first.arguments, first.q_lens, first.kv_lens, routes=routes,
        axis_values=first.axes, metadata_values=first.metadata, rank_bindings=bindings, expert_shards=shards)
    return bound_source(_bind_eager_namespace(result, step.step_id))


def bind_distributed_program(model, pool, step, cache, execution_context,
        mode, inputs, logical_rows, work_rows, lane_rows, invocations, resolutions, request_rows, current_ids):
    from .traced_models import _aot_source_facts, _dense_source_metadata

    if _BYPASS_REUSE.get():
        return None
    config = pool.parallel_plan.config
    if pool.name not in cache.distributed_programs:
        if config.context_parallel_size > 1:
            raise ValueError("missing compiled DP and context stages")
        return None
    hardware, runtime = execution_context
    if config.context_parallel_size > 1:
        return _bind_joint(model, pool, step, cache, execution_context, mode, inputs, logical_rows, work_rows,
            lane_rows, invocations, resolutions, request_rows, current_ids)
    if any(not worker.q_lens for worker in inputs):
        return None
    dcp = config.decode_context_parallel_size
    decode = dcp > 1 and any(request.phase == "decode" for request in step.requests)
    if decode and (any(request.phase != "decode" for request in step.requests)
            or any(work != 1 for work in work_rows)
            or any(worker.read_slots is not None or worker.kv_lens[0] < dcp for worker in inputs)):
        return None
    real, work = logical_rows[0], work_rows[0]
    degree = _lane_degree(config)
    if mode == "NONE":
        if work_rows != logical_rows or any((n == 1) != (real == 1) or n > 1 and n % degree for n in work_rows):
            return None
    elif any(n != work or (r == n) != (real == work) or (r == 1) != (real == 1)
            for r, n in zip(logical_rows, work_rows, strict=True)):
        return None
    if all(len(worker.q_lens) == 1 for worker in inputs):
        control = "dcp" if decode else "single" if real == 1 else "prefill"
    elif not runtime.graph_execution.enabled and all(len(worker.q_lens) > 1 for worker in inputs):
        uniform = tuple(max(worker.q_lens) == 1 for worker in inputs)
        if len(set(uniform)) != 1 or uniform[0] and dcp > 1:
            return None
        control = "decode_batch" if uniform[0] else "batch"
    else:
        return None
    key = mode, None if mode == "NONE" else work, real != work, control
    metadata = {"source_dp_logical_rows": work_rows, "source_dp_request_rows": logical_rows,
        "source_dp_lane_rows": lane_rows}
    bindings = {}
    for index, group in enumerate(pool.parallel_plan.rank_groups.tensor):
        replica = index // config.pipeline_parallel_size
        worker = inputs[replica]
        real, work = logical_rows[replica], work_rows[replica]
        if index % config.pipeline_parallel_size == 0:
            _dense_source_metadata(model, worker.step, input_ids=worker.ids, positions=worker.positions,
                slot_mapping=worker.slots, cache_capacity_tokens=worker.capacity,
                source_profile=runtime.symbolic_forward_source, hardware_id=pool.hardware_id,
                allow_unknown_input_ids=True)
        local = metadata
        if _fa3(hardware) and runtime.graph_execution.enabled:
            facts = _aot_source_facts(hardware, pool, runtime, real)
            local = dict(metadata, fa3_gqa_num_splits=facts["fa3_gqa_num_splits"], fa3_gqa_query_tokens=real)
        ids = worker.ids if worker.tail is None else worker.ids + worker.tail
        arguments = dict(input_ids=ids, slot_mapping=worker.slots, cache_capacity_tokens=worker.capacity,
            graph_token_shape=worker.shape, source_profile=runtime.symbolic_forward_source)
        axes = {"T": work, "B": len(worker.q_lens), "valid": real, "constant": 1,
            "lane": -(-work // degree), "dispatch": sum(lane_rows), "capacity": worker.capacity}
        for offset in group:
            rank = pool.ranks[offset]
            if decode:
                request, = worker.step.requests
                lo, hi = cache.distributed_programs[pool.name][key]._distributed_ranks[rank].decode_interval(
                    worker.kv_lens[0])
                local = dict(metadata, context_positions=worker.positions,
                    context_chunks={"context_kv": _context_chunk(request.request_id, request.computed_tokens, 1, lo, hi)})
            bindings[rank] = _RankBinding(arguments, worker.q_lens, worker.kv_lens, axes, local)
    return _bind_branch(model, pool, step, cache, execution_context, key, bindings, (invocations, resolutions))


def _compile_context_programs(program, pool, runtime, hardware):
    from .traced_models import (
        _context_moe_factories, _dense_pipeline_contract, _trace_dense_stages, _trace_moe_ranks,
        _UNBOUND_ROUTE, _validate_moe_router, _validate_qwen3_moe_source, source_trace,
        validate_gqa_source_layout, vllm_rope_program,
    )
    from .traced_token_layout import ContextPorts, token_group

    model, config = program.model, pool.parallel_plan.config
    cp = config.context_parallel_size
    if (config.data_parallel_size != 1
            or config.decode_context_parallel_size != 1
            or runtime.graph_execution.enabled):
        return None
    version = runtime.model_execution_version
    if config.pipeline_parallel_size > 1:
        _, embedding, network = _dense_pipeline_contract(model, pool, version, remote_ffn=False,
            source_profile=runtime.symbolic_forward_source, expert_routing=runtime.expert_routing)
    else:
        _validate_qwen3_moe_source(model, config, token_layout=True)
        validate_gqa_source_layout(pool, model)
        _validate_moe_router(model, version, runtime.expert_routing)
        embedding = gqa_embedding_source(pool.hardware_id, version, config.tensor_parallel_size)
    namespace = f"source:{pool.name}:context"
    invocations = tuple(f"{namespace}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    factories = _context_moe_factories(pool, invocations, (_UNBOUND_ROUTE,) * model.num_hidden_layers, version)
    branches = {}
    sp = config.sequence_parallel_size
    for prefill, chunk in ((False, 1), (True, 1), (True, _SourceAxis("chunk", sp // gcd(sp, 2)))):
        local = chunk * 2 if prefill else chunk
        rows = local * cp if prefill else local
        ports = _SequencePorts(rows, 1, rows, _SourceAxis("kv"), _SourceAxis("capacity"),
            _SourceAxis("slots"), _SourceAxis("indices"))
        context = ContextPorts(chunk, prefill, (local,) * cp,
            _embedding_ids(pool, version))
        if config.pipeline_parallel_size > 1:
            source = _trace_dense_stages(model, pool, namespace, ports, ports.kv, rows, local, ports.capacity,
                ports.slots, version, embedding, None, None, factories, context_ports=context, model_type=network)
        else:
            traces = tuple(source_trace(rank=rank, namespace=f"{namespace}:rank-{rank}") for rank in pool.ranks)
            for trace in traces:
                trace._sequence_ports = ports
            group = token_group(traces, namespace, program.pools[pool.name], None, None, None,
                source_rows=local, context_ports=context)
            options = dict(hardware_id=pool.hardware_id, fused_embedding=embedding == "vocab_embedding",
                rope_program=vllm_rope_program(pool.hardware_id, model.rope_scaling_type),
                model_execution_version=version, graph_token_shape=None)
            source = _trace_moe_ranks(model, pool, group, None, None, None, ports.slots, ports.capacity,
                runtime.symbolic_forward_source, True, False, options, factories)
        branches[prefill, chunk == 1] = _compile_branch(program, pool, runtime, hardware, source,
            local, 1, branches.values())
    return MappingProxyType(branches)


def _context_chunk(request_id, start, rows, lo, hi):
    return ({"q_len": rows, "kv_len": hi - lo}, {
        "q_lens": (rows,), "kv_lens": (hi - lo,), "source_output_rows": rows,
        "context_request_ids": (request_id,), "context_query_starts": (start,),
        "context_key_intervals": ((lo, hi),), "context_cache_ranges": ((lo, hi),)})


def bind_context_program(model, pool, step, cache, hardware, runtime, positions, slots, capacity, hbm_kv_slots):
    from .traced_glm_pcp import context_model_rows
    from .traced_models import _dense_source_metadata, _source_expert_resolutions

    if (_BYPASS_REUSE.get() or pool.name not in cache.distributed_programs
            or len(step.requests) != 1 or hbm_kv_slots is not None):
        return None
    config = pool.parallel_plan.config
    cp = config.context_parallel_size
    request, = step.requests
    prefill = request.phase == "prefill"
    if prefill and request.scheduled_tokens % (2 * cp):
        return None
    ids = runtime.embedding_token_ids
    q_lens, kv_lens, rows = _dense_source_metadata(model, step, input_ids=ids, positions=positions,
        slot_mapping=slots, cache_capacity_tokens=capacity, source_profile=runtime.symbolic_forward_source,
        hardware_id=pool.hardware_id, allow_unknown_input_ids=True)
    context = context_model_rows(step, ids, cp)
    local = context.physical_rows
    width = local // 2 if prefill else 1
    sp = config.sequence_parallel_size
    if width > 1 and local % sp:
        return None
    work = (local,) * cp
    invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    resolutions = _source_expert_resolutions(model, step, pool, runtime.expert_routing, invocations, sum(work))
    bindings = {}
    if slots != tuple(range(request.computed_tokens, capacity)):
        raise ValueError("context cache interval disagrees with its declared source")
    axes = {"T": local, "B": 1, "constant": 1,
        "chunk": width // (sp // gcd(sp, 2)) if width > 1 else width, "dispatch": sum(work)}
    ports = ("context_kv", "mirrored_kv") if prefill else ("context_kv",)
    for lane, chunks in enumerate(context.chunks_by_rank):
        if any(chunk.rows != width for chunk in chunks):
            raise ValueError("context chunk disagrees with its declared source")
        packets = {port: _context_chunk(chunk.request_id, chunk.absolute_start, chunk.rows,
            0, chunk.absolute_start + chunk.rows) for port, chunk in zip(ports, chunks, strict=True)}
        metadata = {"source_dp_logical_rows": work, "source_dp_request_rows": context.real_rows_by_rank,
            "source_dp_lane_rows": work, "context_chunks": packets,
            "context_positions": context.positions_by_rank[lane],
            "symbolic_source_rows": rows, "symbolic_row_indices": context.hidden_restore_indices}
        arguments = dict(input_ids=context.input_ids_by_rank[lane], slot_mapping=slots,
            cache_capacity_tokens=capacity, graph_token_shape=None)
        for group in pool.parallel_plan.rank_groups.context:
            bindings[pool.ranks[group[lane]]] = _RankBinding(arguments, q_lens, kv_lens, axes, metadata)
    return _bind_branch(model, pool, step, cache, (hardware, runtime), (prefill, width == 1),
        bindings, (invocations, resolutions))


class _Dispatch(NamedTuple):
    group: object
    distribution: object
    work: tuple
    real: tuple
    lanes: tuple
    invocations: tuple
    resolutions: tuple


class _StageInvocation:
    """Bind just the operator sequence owned by this physical pipeline stage."""

    def __init__(self, trace, template, instructions, token_ids=None):
        self.trace = trace
        self.first_stage, self.last_stage = template.first_stage, template.last_stage
        self.layers, self.head = template.layers, template.head
        self._torch213_embedding = template._torch213_embedding
        self.embedding_token_ids = token_ids if self._torch213_embedding else None
        self.embed_tokens, self.norm = template.embed_tokens, template.norm
        self.instructions = instructions

    def __call__(self, input_ids, positions, intermediate_tensors=None):
        from .traced_models import Qwen3Model

        return Qwen3Model._issue_stage(self, input_ids, positions, intermediate_tensors, None, self.instructions)


class _JointStages:
    """One set of rank-local weights, projections and communication ports.

    A replicated Q1 has a closed instruction order. Other inputs may change
    that order within each rank (including in the same DP step). They bind
    the same decoder frames and issue the actual token-layout operations.
    Neither a capture bucket nor a request pattern owns a model.
    """

    def __init__(self, placement, num_layers):
        from astermind.engine.compute.sysprism.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan

        self.placement = placement
        self.by_rank = {}
        self.ranges = pipeline_layer_ranges_for_plan(placement.pool.parallel_plan, num_layers=num_layers)
        # Transfers retain the same logical payload. Only its row interval
        # and current backing depend on the scheduled tokens.
        self.transfer_shards = MappingProxyType({
            (rank, id(edge)): edge.payload.for_rank(placement.ranks[rank])
            for (rank, _, _), operations in placement.operations.items() for op in operations
            for edge in (*op.incoming, *op.outgoing)
            if edge.dimension == "sequence" or edge.operation == "send_recv"})

    def dispatch(self, trace, group, distribution, work, real, lanes, invocations, resolutions):
        rank = self.placement.ranks[trace.rank]
        config = self.placement.pool.parallel_plan.config
        members = rank.groups["expert" if config.enable_expert_parallel else "data_context"]
        cp = config.context_parallel_size
        if (group.participants != rank.groups["tensor"] or distribution.participants != members
                or len(lanes) != len(members) or len(work) != config.data_parallel_size
                or len(real) != len(work) * cp
                or any(not 0 <= n <= work[i // cp] for i, n in enumerate(real))):
            raise ValueError("distributed stage requires its declared groups and current queue rows")
        return _Dispatch(group, distribution, work, real, lanes, invocations, resolutions)

    def stage(self, trace, model, pool, q, kv, capacity, slots, *, group, token_ids, mlp_factories,
              profile_no_metadata=False, legacy_dummy_run=False, layer_range=None, **options):
        from .traced_models import Qwen3Model, _DecoderBindings, _DecoderFrame, _target_head, gqa_cache_shape

        rank = self.placement.ranks[trace.rank]
        if pool != self.placement.pool.name or rank.layer_range != (layer_range or (0, model.num_hidden_layers)):
            raise ValueError("distributed stage changed its declared layer range")
        if trace._sequence_ports is not None:
            network = Qwen3Model(trace, model, pool, q, kv, capacity, slots, group=group,
                token_ids=token_ids, mlp_factories=mlp_factories, layer_range=layer_range, **options)
            # The emitter owns all tensor lifetimes, including the capture
            # loop's last layer. Keep only the module fields between steps.
            gather = self.placement.pool.collective_for("all_gather") if group is not None else None
            network.head = (_target_head(trace, model, pool, group, gather, network.model_execution_version)
                if network.last_stage else None)
            frames = tuple(_DecoderFrame(layer, trace, group, distributed=True,
                embedding=network.embed_tokens if layer is network.layers[0] else None,
                norm=network.norm if layer is network.layers[-1] else None,
                head=network.head if layer is network.layers[-1] else None) for layer in network.layers)
            instructions = []
            sequence_output = False
            for layer in network.layers:
                ports = layer._token_ports(trace.token_layout, sequence_output)
                sequence_output = ports.sequence_output
                instructions.append((layer._issue, ports))
            template = _StageInvocation(None, network, tuple(instructions))
            self.by_rank[trace.rank] = template, frames
            network._bound_decoders = _DecoderBindings(list(frames))
            return network

        dispatch = mlp_factories
        dummy = profile_no_metadata
        if (type(dispatch) is not _Dispatch or dummy != legacy_dummy_run or dummy != (capacity is None)
                or dummy != (trace.token_layout.context is None)
                or len(dispatch.resolutions) != model.num_hidden_layers
                or len(dispatch.invocations) != model.num_hidden_layers):
            raise ValueError("distributed stage requires the current active or idle worker ports")
        template, frames = self.by_rank[trace.rank]
        network = _StageInvocation(trace, template, template.instructions, token_ids)
        if template.embed_tokens is not None and group is not None:
            embedding = network.embed_tokens
            if token_ids is not None and (not isinstance(token_ids, tuple) or not token_ids
                    or any(type(token) is not int or not 0 <= token < embedding.vocab for token in token_ids)):
                raise ValueError("TP embedding requires valid scheduled or retained token IDs")
            embedding.token_ids = token_ids
            embedding.input_values_source = ("legacy_dummy_retained_buffer"
                if dummy and embedding.fused and token_ids is None else None)
        rope = network.rope_cache = trace.tensor("model.rope-cache",
            (model.max_position_embeddings, model.head_dim if model.rotary_dim is None else model.rotary_dim),
            model.compute_dtype, persistent=True)
        network._bound_decoders = _DecoderBindings()
        lane = dispatch.distribution.participants.index(trace.rank)
        for index, frame in enumerate(frames, rank.layer_range[0]):
            network._bound_decoders.frames.append(frame)
            attn = frame.layer.self_attn.attn
            cache = None if dummy else trace.tensor(frame.layer._source_prefix + ":kv-cache",
                gqa_cache_shape(capacity, attn.kv_heads, model.head_dim), model.compute_dtype, persistent=True)
            layer = frame.bind_gqa(trace, group, None, rope, cache, q, kv, slots, None)
            attn.context_layout = trace.token_layout.attention(index)
            attn.legacy_dummy_run = attn.profile_no_metadata = dummy
            mlp = layer.mlp
            mlp.group, mlp.expert_group = dispatch.group, dispatch.distribution
            mlp.logical_rows_by_replica, mlp.request_rows_by_replica = dispatch.work, dispatch.real
            mlp.local_rows = dispatch.work[rank.coordinates.data]
            mlp.rows_by_expert_rank, mlp.chunk_rows = dispatch.lanes, dispatch.lanes[lane]
            mlp.invocation_id = dispatch.invocations[index]
            mlp.experts.bind_route(dispatch.resolutions[index], mlp.invocation_id, None)
        return network


def _compile_joint_programs(program, pool, runtime, hardware):
    from .traced_models import _CaptureAxes, _QwenWorkerInput, _trace_qwen_dp_workers, _UNBOUND_ROUTE
    from .traced_token_layout import ContextPorts

    model, config = program.model, pool.parallel_plan.config
    cp, tp, dp = config.context_parallel_size, config.tensor_parallel_size, config.data_parallel_size
    namespace = f"source:{pool.name}:dp"
    invocations = tuple(f"{namespace}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    ids = _embedding_ids(pool, runtime.model_execution_version)
    ports = _SequencePorts(1, 1, 1, _SourceAxis("kv"), _SourceAxis("capacity"),
        _SourceAxis("slots"), _SourceAxis("indices"))
    shape = (_CaptureAxes(1, 1, runtime.vllm_model_runner, False, "PIECEWISE")
        if 1 in runtime.graph_execution.capture_sizes else None)
    worker = _QwenWorkerInput(None, ids, None, shape, None, None, ports, ports.kv, ports.capacity, ports.slots)
    context = ContextPorts(1, False, (1,) * cp, ids)
    stages = _JointStages(program.pools[pool.name], model.num_hidden_layers)
    lanes = (1,) * (dp * cp * (tp if config.enable_expert_parallel else 1))
    source = _trace_qwen_dp_workers(model, pool, namespace, (worker,) * dp, (1,) * dp,
        (1,) * dp, lanes, invocations, (_UNBOUND_ROUTE,) * model.num_hidden_layers,
        runtime.symbolic_forward_source, runtime.graph_execution, True, None, request_rows=(1,) * (cp * dp),
        decode_context=context, stage_program=stages)
    branch = _compile_branch(program, pool, runtime, hardware, source, 1, 1, ())
    if set(stages.by_rank) != set(pool.ranks):
        raise ValueError("distributed declaration did not cover every rank")
    stages.by_rank = MappingProxyType(stages.by_rank)
    branch._stages = stages
    from .step_operator_graph import OperatorType

    slots = branch._source_slots
    branch._stage_sites = MappingProxyType({site.node: (site, branch.graph.node(name).kind)
        for name, site in zip(slots.names, slots.slots, strict=True)})
    branch._required_sites = frozenset(name for name, (_, kind) in branch._stage_sites.items()
        if kind in (OperatorType.LINEAR, OperatorType.ROUTER, OperatorType.FUSED_MOE,
                    OperatorType.NORM, OperatorType.ROTARY))
    branch._stage_ports = stages, stages.by_rank, stages.transfer_shards, slots, branch._stage_sites, branch._required_sites
    return MappingProxyType({"stages": branch})


def _bind_joint(model, pool, step, cache, execution_context, mode, inputs, logical_rows, work_rows, lane_rows,
        invocations, resolutions, request_rows, current_ids):
    from .traced_glm_pcp import context_model_rows
    from .traced_models import _dense_source_metadata, _trace_qwen_dp_workers

    hardware, runtime = execution_context
    branch = cache.distributed_programs[pool.name]["stages"]
    stages, frames, transfers, slots, sites, required = branch._stage_ports
    if (stages is not branch._stages or frames is not stages.by_rank or transfers is not stages.transfer_shards
            or slots is not branch._source_slots or sites is not branch._stage_sites
            or required is not branch._required_sites or stages.placement.ranks is not branch._distributed_ranks):
        raise ValueError("distributed stage ports changed after initialization")
    config = pool.parallel_plan.config
    # Empty key shards issue fill/LSE instead of a local attention call.
    # A packed cache, partial bucket or idle worker also changes the DAG.
    keys = len(branch._distributed_ranks[pool.ranks[0]].groups["decode_context"])
    closed = (mode == ("PIECEWISE" if 1 in runtime.graph_execution.capture_sizes else "NONE")
        and all(worker.q_lens == (1,) and worker.step.requests[0].phase == "decode"
            and worker.read_slots is None and worker.kv_lens[0] >= keys for worker in inputs)
        and all(work == 1 for work in work_rows))
    if not closed:
        _validate_branch(branch, pool, model, hardware, runtime)
        source = _trace_qwen_dp_workers(model, pool, step.step_id, inputs, logical_rows, work_rows,
            lane_rows, invocations, resolutions, runtime.symbolic_forward_source, runtime.graph_execution,
            True, current_ids, request_rows=request_rows, stage_program=branch._stages)
        source._distributed_stage = branch, step.step_id
        return bound_source(source)
    bindings = {}
    for replica, worker in enumerate(inputs):
        q, kv, rows = _dense_source_metadata(model, worker.step, input_ids=worker.ids, positions=worker.positions,
            slot_mapping=worker.slots, cache_capacity_tokens=worker.capacity,
            source_profile=runtime.symbolic_forward_source, hardware_id=pool.hardware_id, allow_unknown_input_ids=True)
        request, = worker.step.requests
        context = context_model_rows(worker.step, worker.ids, config.context_parallel_size, graph_shape=worker.shape)
        if (context.physical_rows != rows or worker.slots != worker.positions
                or context.cache_capacity_tokens != worker.capacity):
            raise ValueError("replicated decode disagrees with the worker cache or layout")
        arguments = dict(input_ids=worker.ids, slot_mapping=worker.slots, cache_capacity_tokens=worker.capacity,
            graph_token_shape=worker.shape, source_profile=runtime.symbolic_forward_source)
        axes = {"T": rows, "B": 1, "constant": 1, "dispatch": sum(lane_rows), "capacity": worker.capacity}
        for rank, placement in branch._distributed_ranks.items():
            if placement.coordinates.data != replica:
                continue
            lo, hi = (placement.decode_interval(kv[0]) if config.decode_context_parallel_size > 1 else (0, kv[0]))
            metadata = {"source_dp_logical_rows": work_rows, "source_dp_request_rows": request_rows,
                "source_dp_lane_rows": lane_rows, "context_positions": worker.positions,
                "context_chunks": {"context_kv": _context_chunk(request.request_id, request.computed_tokens, 1, lo, hi)}}
            bindings[rank] = _RankBinding(arguments, q, kv, axes, metadata)
    return _bind_branch(model, pool, step, cache, execution_context, "stages", bindings, (invocations, resolutions))
