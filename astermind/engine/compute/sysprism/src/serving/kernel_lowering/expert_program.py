"""Compile expert operands and ordered communication from the distributed program."""

from dataclasses import dataclass
from types import MappingProxyType

from astermind.engine.compute.sysprism.src.serving.parallelism.ep import dispatch_dimension, independent_reductions
from astermind.engine.compute.sysprism.src.serving.parallelism.tensor_layout import RankLayout


@dataclass(frozen=True, slots=True)
class ExpertShard:
    layout: RankLayout
    owner: int
    intermediate: int
    dispatch: tuple[int, ...]
    reductions: tuple[tuple[str, tuple[int, ...]], ...]
    sequence_residual: bool

    @property
    def participants(self):
        return self.layout.groups["expert"]


def compile_expert_shards(model, pool, layouts, operations):
    """A replica of the input never adds another source to a dispatch."""
    config = pool.parallel_plan.config
    dispatch = dispatch_dimension(config, model=model)
    result = {}
    for rank, layout in layouts.items():
        if not layout.expert_layers:
            continue
        peers = layout.groups["expert"]
        if peers != pool.physical_rank_group("expert", pool.logical_rank_for_physical_rank(rank)):
            raise ValueError(f"{pool.name}/{rank}: expert group differs from physical placement")
        owner = peers.index(rank)
        if (len(peers) != config.expert_parallel_size
                or layout.expert_ids != tuple(i for i, lane in enumerate(pool.parallel_plan.expert_to_shard)
                                              if lane == owner)):
            raise ValueError(f"{pool.name}/{rank}: expert ownership disagrees with deployment")
        width = model.moe_intermediate_size // layout.expert_tensor_degree
        for layer in layout.expert_layers:
            key = rank, layer, "experts"
            if key not in operations or len(operations[key]) != 1:
                raise ValueError(f"{pool.name}/{rank}/{layer}: missing unique routed expert operation")
            local, = operations[key]
            name = local.placement.op.name
            up, down = local.weights
            if model.model_type == "glm_moe_dsa" and model.weight_dtype == "fp8":
                from astermind.engine.compute.sysprism.src.serving.workload.model_config import glm_fp8_expert_block
                block = glm_fp8_expert_block(model, layout.expert_tensor_degree)
                if block is None or any((w.shard.layout.refined_block or w.value.group_size) != block
                                        for w in (up, down)):
                    raise ValueError(f"{name}/{rank}: routed FP8 scales disagree with loaded expert shard")
            count = len(layout.expert_ids)
            start = layout.expert_tensor_lane * width
            window = start, start + width
            offset = model.moe_intermediate_size
            if (up.axis != 1 or down.axis != 2
                    or up.intervals != (window, (offset + start, offset + start + width))
                    or down.intervals != (window,)
                    or up.shape != (count, 2 * width, down.shape[1]) or down.shape != (count, up.shape[2], width)
                    or any(w.shard.expert_ids != layout.expert_ids or w.shard.lane != layout.expert_tensor_lane
                           for w in (up, down))):
                raise ValueError(f"{name}/{rank}: expert weights disagree with owner or intermediate shard")
            gathers = tuple((e.payload, e.dimension, group, e.timing, e.phase, e.reduction)
                            for e, group in local.transfers(None, rank, sending=False)
                            if e.operation == "all_gatherv")
            sources = () if dispatch is None else layout.groups[dispatch]
            required = tuple((item, dispatch, sources, "before", "all", None)
                             for item in local.placement.inputs if dispatch and item.value.shape[0] == "T")
            if gathers != required:
                raise ValueError(f"{name}/{rank}: expert dispatch operands or members disagree")
            reductions = []
            output, = local.placement.outputs
            for edge, group in local.transfers(None, rank, sending=True):
                if edge.operation not in ("all_reduce", "reduce_scatterv"):
                    continue
                primitive = "reduce_scatterv" if edge.dimension == dispatch else "all_reduce"
                if (edge.operation != primitive or edge.reduction != "sum" or edge.payload != output
                        or edge.timing != "after" or edge.phase != "all"):
                    raise ValueError(f"{name}/{rank}: incorrect expert reductions for {edge.dimension}")
                reductions.append((edge.dimension, group))
            axes = independent_reductions() if config.independent_expert_axis else ("tensor",)
            expected = ((dispatch, sources),) if dispatch else ()
            if dispatch != "expert":
                expected += tuple((axis, layout.groups[axis]) for axis in axes if len(layout.groups[axis]) > 1)
            if tuple(reductions) != expected:
                raise ValueError(f"{name}/{rank}: missing or reordered expert reductions")
            # A shared add or latent up-projection consumes the full reduction
            # first. Only a direct residual consumes the sequence slice.
            sequence_residual = (len(layout.groups["sequence"]) > 1
                and (rank, layer, "routed_expert_up_proj") not in operations
                and not any(op.placement.op.variant == "add" for op in operations[rank, layer, "combine"]))
            result[rank, layer] = ExpertShard(layout, owner, down.shape[-1], sources, tuple(reductions),
                                              sequence_residual)
    return MappingProxyType(result)


def compile_draft_expert_shards(model, pool, shards):
    """Reuse a final-stage expert layout only for an identical logical draft operator."""
    drafts = tuple((draft, layer, op) for draft in model.symbolic_model_graph.drafts
                   for layer in draft.moe_layers for op in draft.operations(layer, "experts"))
    if not drafts:
        return MappingProxyType({})
    if len(drafts) != 1 or drafts[0][1] != model.num_hidden_layers:
        return MappingProxyType({})

    def signature(graph, layer, op):
        def values(items):
            return tuple((value.kind, value.shape, value.dtype, value.axes, value.group_size)
                         for value in items)
        return op.variant, values(graph.value(name) for name in op.inputs), values(op.outputs)

    draft, layer, op = drafts[0]
    expected = signature(draft, layer, op)
    stage = pool.parallel_plan.config.pipeline_parallel_size - 1
    candidates = [layer for layer in model.symbolic_model_graph.moe_layers
                  if pool.parallel_plan.layer_to_pipeline_stage[layer] == stage
                  and signature(model.symbolic_model_graph, layer, model.symbolic_model_graph.operations(layer, "experts")[0]) == expected]
    if not candidates:
        return MappingProxyType({})
    template = candidates[-1]
    return MappingProxyType({rank: shard for (rank, layer), shard in shards.items() if layer == template})


def tensor_sources(pool, layouts):
    """Project the non-expert backbone onto its actual TP/PP participants once."""
    from dataclasses import replace
    from astermind.engine.compute.sysprism.src.serving.parallelism.parallel_plan import build_parallel_plan

    plan = pool.parallel_plan
    config = plan.config
    if not layouts:
        return ()
    partition = tuple(plan.layer_to_pipeline_stage.count(i) for i in range(config.pipeline_parallel_size))
    # One backbone spans only one owner. Retain the orthogonal axis so
    # context lanes never become additional expert tensor shards.
    local = build_parallel_plan(replace(config, data_parallel_size=1, enable_expert_parallel=False,
        expert_parallel_degree=1 if config.independent_expert_axis and config.context_parallel_size > 1 else None),
        num_layers=plan.num_layers, num_experts=plan.num_experts,
        pipeline_layer_partition=partition)
    groups = {}
    for rank, layout in layouts.items():
        c = layout.coordinates
        key = c.data, c.expert
        if key not in groups:
            groups[key] = []
        groups[key].append(rank)
    return tuple((replica, owner, replace(pool, ranks=tuple(members), parallel_plan=local,
        node_ids=tuple(pool.node_id_for_physical_rank(r) for r in members) if pool.node_ids else ()))
        for (replica, owner), members in groups.items())


def validate_expert_execution(graph, pool, nodes, validate_router):
    """Reconcile the current step's routed work and every fan-in with its plan."""
    from astermind.engine.compute.sysprism.src.serving.parallelism.ep import local_expert_counts
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType

    if "_expert_binding" not in vars(graph):
        raise ValueError(f"{pool.name}: missing compiled expert binding")
    program, routes = graph._expert_binding
    draft_routes = graph._expert_draft_binding if "_expert_draft_binding" in vars(graph) else {}
    if not pool.matches_source(program.pool):
        raise ValueError("expert binding belongs to a different deployment")
    successors, predecessors = graph.data_adjacency()
    seen, sums = set(), set()
    zero_shards = set()
    if pool.parallel_plan.config.sequence_parallel_size > 1:
        for fill in graph.nodes:
            attrs = fill.attributes
            if (fill.kind is OperatorType.ELEMENTWISE and attrs["operation"] == "fill"
                    and "symbolic_tensor_controls" in attrs and attrs["source_constant"] == 0):
                for edge in graph.incoming_edges(fill.node_id):
                    if edge.kind == "barrier":
                        zero_shards.add((fill.rank, edge.source, attrs["symbolic_tensor_controls"], fill.shape["elements"]))
    for node in nodes:
        attrs = node.attributes
        layer = attrs["routing_provenance"]["layer_index"]
        invocation = attrs["moe_invocation_id"]
        key = node.rank, invocation
        if key in seen:
            raise ValueError(f"{key}: duplicate expert computation")
        if layer is not None and (node.rank, layer) not in program.expert_shards:
            raise ValueError(f"{key}: misplaced expert computation")
        if layer is None and node.rank not in program.draft_expert_shards:
            raise ValueError(f"{key}: misplaced draft expert computation")
        shard = (program.expert_shards[node.rank, layer] if layer is not None
                 else program.draft_expert_shards[node.rank])
        layout = shard.layout
        replica = layout.coordinates.data
        if replica not in routes:
            raise ValueError(f"{key}: inactive expert replica")
        if layer is None:
            if replica not in draft_routes:
                raise ValueError(f"{key}: missing draft routing records")
            matches = tuple(record for record in draft_routes[replica]
                            if record.routing_provenance["moe_invocation_id"] == invocation)
            if len(matches) != 1:
                raise ValueError(f"{key}: duplicate or unknown draft routing record")
            record = matches[0]
        else:
            records = routes[replica]
            if pool.parallel_plan.config.context_parallel_size > 1:
                records = records[layout.coordinates.context]
            record = records[layer]
        seen.add(key)
        counts = record.tokens_per_expert
        if invocation != record.routing_provenance["moe_invocation_id"]:
            raise ValueError(f"{key}: routing invocation disagrees with its record")
        component = attrs["source_component"]
        compact = component in ("vllm_0_30_symbolic_v4_marlin", "symbolic_dsv3_routed_experts")
        expected = (tuple(counts[i] for i in layout.expert_ids) if compact
                    else local_expert_counts(counts, layout.expert_ids))
        logical_width = (attrs["source_logical_intermediate"] if component == "vllm_0_30_symbolic_v4_marlin"
                         else node.shape["intermediate"])
        if (attrs["moe_invocation_id"] != invocation or attrs["routing_provenance"] != record.routing_provenance
                or attrs["tokens_per_expert"] != counts or attrs["expert_rank"] != shard.owner
                or attrs["expert_placement_strategy"] != "linear"
                or attrs["owned_experts"] != layout.expert_ids
                or attrs["local_tokens_per_expert"] != expected
                or logical_width != shard.intermediate
                or node.shape["tokens"] * node.shape["topk"] != sum(counts)):
            raise ValueError(f"{invocation}/{node.rank}: incorrect expert shard, routing provenance or load")
        if component in ("symbolic_unquantized_experts", "symbolic_grouped_routed_experts"):
            validate_router(graph, node)
        else:
            validate_routing_ports(graph, node, predecessors, component)
        producer = node
        port = attrs["symbolic_tensor_outputs"][0]
        for dimension, group in shard.reductions:
            matches = tuple(graph.node(name) for name in successors[producer.node_id]
                if graph.node(name).kind is OperatorType.COLLECTIVE
                and port in graph.node(name).attributes["symbolic_tensor_inputs"])
            if len(matches) != 1:
                raise ValueError(f"{invocation}/{node.rank}: missing unique {dimension} sum")
            reduction, = matches
            data = reduction.attributes
            lane = group.index(node.rank)
            if (data["operation"] != "all_reduce" or data["reduction"] != "sum"
                    or data["participants"] != group or data["moe_invocation_id"] != invocation
                    or len(data["symbolic_collective_input_producers"]) != len(group)
                    or len(data["symbolic_tensor_inputs"]) != len(group)
                    or data["symbolic_collective_input_producers"][lane] != producer.node_id
                    or data["symbolic_tensor_inputs"][lane] != port
                    or len(data["symbolic_tensor_outputs"]) != len(group)
                    or len(set(data["symbolic_tensor_outputs"])) != len(group)
                    or data["bytes"] != node.shape["tokens"] * node.shape["hidden"] * 2
                    or set(data["symbolic_collective_input_producers"]) != set(predecessors[reduction.node_id])):
                raise ValueError(f"{invocation}/{node.rank}: inconsistent {dimension} sum")
            sums.add(reduction.node_id)
            producer = reduction
            port = data["symbolic_tensor_outputs"][lane]
        if shard.sequence_residual:
            _check_sequence_consumer(graph, program, node, producer, port, successors, zero_shards)
        elif not any(graph.node(name).rank == node.rank and (
                port in graph.node(name).attributes["symbolic_tensor_inputs"]
                or graph.node(name).kind is OperatorType.P2P
                and "symbolic_pipeline_views" in graph.node(name).attributes
                and any(view["view_id"] == port for view in
                        graph.node(name).attributes["symbolic_pipeline_views"]["source_producer_views"]))
                for name in successors[producer.node_id]):
            raise ValueError(f"{invocation}/{node.rank}: unconsumed expert result")
    expected = set()
    for (rank, layer), shard in program.expert_shards.items():
        replica = shard.layout.coordinates.data
        if replica not in routes:
            continue
        records = routes[replica]
        if pool.parallel_plan.config.context_parallel_size > 1:
            records = records[shard.layout.coordinates.context]
        expected.add((rank, records[layer].routing_provenance["moe_invocation_id"]))
    for replica, records in draft_routes.items():
        for rank, shard in program.draft_expert_shards.items():
            if shard.layout.coordinates.data == replica:
                expected.update((rank, record.routing_provenance["moe_invocation_id"]) for record in records)
    if not routes or seen != expected:
        raise ValueError(f"{pool.name}: incomplete expert computation")
    if sums != {node.node_id for node in graph.nodes if node.kind is OperatorType.COLLECTIVE
                and node.pool_name == pool.name and "moe_invocation_id" in node.attributes}:
        raise ValueError(f"{pool.name}: extra expert communication")


def _check_sequence_consumer(graph, program, node, producer, port, successors, zero_shards):
    """The post-reduction residual consumes an alias or a padded last slice."""
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType

    rank = node.rank
    layer = node.attributes["routing_provenance"]["layer_index"]
    row_shard = next(op.outputs[0].shard for op in program.operations[rank, layer, "norm"]
                     if op.outputs[0].shard.layout.layout == "sequence")
    rows, hidden = node.shape["tokens"], node.shape["hidden"]
    start, stop = row_shard.sequence_interval(rows)
    width = -(-rows // row_shard.layout.degree)
    views = graph._expert_views[rank]
    full = views[port]
    if full.shape != (rows, hidden) or full.dtype != node.dtype:
        raise ValueError(f"{rank}/{layer}: invalid full expert reduction view")
    if start != stop:
        for name in successors[producer.node_id]:
            target = graph.node(name)
            if target.rank != rank or target.kind not in (OperatorType.NORM, OperatorType.GATHER):
                continue
            inputs = target.attributes["symbolic_tensor_inputs"]
            if not inputs or inputs[0] not in views:
                raise ValueError("expert sequence slice lost its bound consumer view")
            local = views[inputs[0]]
            if (local.allocation_id == full.allocation_id and local.dtype == full.dtype
                    and local.strides_bytes == full.strides_bytes and local.shape == (stop - start, hidden)
                    and local.offset_bytes == full.offset_bytes + start * full.strides_bytes[0]):
                return
    elif (rank, producer.node_id, (port,), width * hidden) in zero_shards:
        return
    raise ValueError(f"{rank}/{layer}: unconsumed expert sequence slice")


def validate_routing_ports(graph, node, predecessors, component):
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType

    variants = {"symbolic_dsv3_routed_experts": "moe_topk",
                "vllm_0_30_symbolic_v4_marlin": "dsv4_moe_route",
                "vllm_0_30_kimi_k3_marlin_experts": "kimi_k3_moe_route"}
    if component not in variants:
        raise ValueError(f"{node.node_id}: missing expert route contract for {component}")
    ports = node.attributes["symbolic_tensor_inputs"]
    routes = [graph.node(name) for name in predecessors[node.node_id]
              if graph.node(name).variant == variants[component]]
    if len(routes) != 1 or len(ports) != 3:
        raise ValueError(f"{node.node_id}: missing unique expert router or typed inputs")
    route, = routes
    gates = [graph.node(name) for name in predecessors[route.node_id]
             if graph.node(name).kind is OperatorType.ROUTER]
    if (route.kind is not OperatorType.VECTOR or route.rank != node.rank or route.pool_name != node.pool_name
            or route.shape["topk"] != node.shape["topk"] or route.shape["experts"] != node.shape["experts"]
            or route.attributes["symbolic_tensor_outputs"] != ports[1:] or len(gates) != 1
            or gates[0].rank != node.rank or gates[0].shape["m"] != node.shape["tokens"]
            or gates[0].attributes["symbolic_tensor_outputs"] != route.attributes["symbolic_tensor_inputs"][:1]):
        raise ValueError(f"{node.node_id}: incorrect routing logits, weights or expert IDs")
    if component == "vllm_0_30_kimi_k3_marlin_experts":
        # Without a dispatch the first Marlin input comes straight from
        # the rank's BF16 down projection of the same rows as GateLinear.
        projections = [graph.node(name) for name in predecessors[node.node_id]
                       if graph.node(name).kind is OperatorType.LINEAR]
        if len(projections) != 1:
            raise ValueError(f"{node.node_id}: missing unique K3 Marlin latent projection")
        latent, = projections
        if (latent.rank != node.rank or latent.pool_name != node.pool_name or latent.dtype != "bf16"
                or "output_dtype" in latent.attributes and latent.attributes["output_dtype"] != "bf16"
                or latent.shape["m"] != node.shape["tokens"] or latent.shape["n"] != node.shape["hidden"]
                or latent.shape["k"] != gates[0].shape["k"]
                or latent.attributes["symbolic_tensor_inputs"][0] != gates[0].attributes["symbolic_tensor_inputs"][0]
                or latent.attributes["symbolic_tensor_outputs"] != ports[:1]):
            raise ValueError(f"{node.node_id}: incorrect K3 Marlin latent projection or row source")


def validate_latent_dispatch(graph, node, shard, predecessors):
    """The source gathers latent, weights and IDs from the same ordered inputs."""
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType

    members = shard.dispatch
    lane = members.index(node.rank)
    ports = node.attributes["symbolic_tensor_inputs"]
    inputs = tuple(graph.node(name) for name in predecessors[node.node_id])
    if len(ports) != 3 or len(inputs) != 3:
        raise ValueError(f"{node.node_id}: incomplete latent expert dispatch")
    rows = None
    router = None
    projection = None
    for index, (port, dtype) in enumerate(zip(ports, ("bf16", "fp32", "int32"), strict=True)):
        bound = [n for n in inputs if n.kind is OperatorType.COLLECTIVE
                 and len(n.attributes["symbolic_tensor_outputs"]) == len(members)
                 and n.attributes["symbolic_tensor_outputs"][lane] == port]
        if len(bound) != 1:
            raise ValueError(f"{node.node_id}: missing latent expert gather for port {index}")
        gather, = bound
        data = gather.attributes
        if rows is None:
            rows = data["symbolic_variable_rows"]
        names = data["symbolic_collective_input_producers"]
        if (data["operation"] != "all_gatherv" or data["participants"] != members
                or data["symbolic_variable_rows"] != rows or sum(rows) != node.shape["tokens"]
                or gather.dtype != dtype or data["symbolic_variable_row_shape"] != (
                    node.shape["hidden" if index == 0 else "topk"],)
                or len(rows) != len(members) or len(data["symbolic_tensor_inputs"]) != len(members)
                or len(names) != len(members) or not set(names) <= set(predecessors[gather.node_id])):
            raise ValueError(f"{node.node_id}: inconsistent latent expert row partitions")
        producer = graph.node(names[lane])
        if (producer.rank != node.rank or producer.pool_name != node.pool_name
                or len(producer.attributes["symbolic_tensor_outputs"]) != (1 if index == 0 else 2)
                or producer.attributes["symbolic_tensor_outputs"][1 if index == 2 else 0]
                    != data["symbolic_tensor_inputs"][lane]):
            raise ValueError(f"{node.node_id}: incorrect latent dispatch producer")
        if index == 0:
            if (producer.kind is not OperatorType.LINEAR or producer.shape["m"] != rows[lane]
                    or producer.shape["n"] != node.shape["hidden"]):
                raise ValueError(f"{node.node_id}: invalid latent projection")
            projection = producer
        elif index == 1:
            router = producer
            gates = [graph.node(name) for name in predecessors[router.node_id]
                     if graph.node(name).kind is OperatorType.ROUTER]
            if (router.variant != "kimi_k3_moe_route" or router.shape["topk"] != node.shape["topk"]
                    or router.shape["experts"] != node.shape["experts"] or len(gates) != 1
                    or gates[0].rank != node.rank or gates[0].shape["m"] != rows[lane]
                    or gates[0].shape["n"] != node.shape["experts"] or gates[0].shape["k"] != projection.shape["k"]
                    or gates[0].attributes["symbolic_tensor_inputs"][0] != projection.attributes["symbolic_tensor_inputs"][0]
                    or predecessors[gates[0].node_id] != predecessors[projection.node_id]
                    or gates[0].attributes["symbolic_tensor_outputs"] != router.attributes["symbolic_tensor_inputs"][:1]):
                raise ValueError(f"{node.node_id}: invalid latent routing source")
        elif producer.node_id != router.node_id:
            raise ValueError(f"{node.node_id}: gathered weights and IDs came from different routers")
    return rows


def validate_latent_reductions(graph, program, layer, nodes, partitions, predecessors, successors, token_domain):
    """Follow each gather group back to its own rows, then sum TP partials."""
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType

    by_rank = {node.rank: node for node in nodes}
    outputs = {}
    for rank, node in by_rank.items():
        shard = program.expert_shards[rank, layer]
        members = shard.dispatch
        if members in outputs:
            continue
        if not set(members) <= by_rank.keys() or any(
                program.expert_shards[r, layer].dispatch != members for r in members):
            raise ValueError("latent dispatch includes a rank outside its expert group")
        consumers = {name for r in members for name in successors[by_rank[r].node_id]}
        if len(consumers) != 1:
            raise ValueError("latent expert outputs require a unique group scatter")
        combine = graph.node(next(iter(consumers)))
        data = combine.attributes
        expected = tuple(by_rank[r].attributes["symbolic_tensor_outputs"][0] for r in members)
        if (combine.kind is not OperatorType.COLLECTIVE or combine.pool_name != node.pool_name
                or data["operation"] != "reduce_scatterv" or data["reduction"] != "sum"
                or data["bytes_semantics"] != "per_rank_input" or token_domain(combine) != token_domain(node)
                or len(data["symbolic_tensor_outputs"]) != len(members)
                or data["participants"] != members or data["symbolic_variable_rows"] != partitions
                or data["symbolic_variable_row_shape"] != (node.shape["hidden"],)
                or data["bytes"] != node.shape["tokens"] * node.shape["hidden"] * 2
                or data["moe_invocation_id"] != node.attributes["moe_invocation_id"]
                or data["symbolic_tensor_inputs"] != expected
                or set(predecessors[combine.node_id]) != {by_rank[r].node_id for r in members}):
            raise ValueError(f"{node.node_id}: latent scatter disagrees with its expert gather")
        outputs[members] = combine

    tensor_sums = {}
    for rank, node in by_rank.items():
        shard = program.expert_shards[rank, layer]
        gather = shard.dispatch
        lane = gather.index(rank)
        scatter = outputs[gather]
        port = scatter.attributes["symbolic_tensor_outputs"][lane]
        copies = tuple(graph.node(i) for i in successors[scatter.node_id]
                       if graph.node(i).rank == rank and graph.node(i).kind is OperatorType.GATHER)
        if (len(copies) != 1 or copies[0].attributes["symbolic_tensor_inputs"] != (port,)
                or copies[0].pool_name != node.pool_name or copies[0].dtype != node.dtype
                or copies[0].shape["rows"] != partitions[lane] or copies[0].shape["hidden"] != node.shape["hidden"]
                or scatter.node_id not in predecessors[copies[0].node_id]):
            raise ValueError(f"{node.node_id}: missing rank-local latent finalize copy")
        copy, = copies
        sums = tuple(graph.node(i) for i in successors[copy.node_id]
                     if graph.node(i).kind is OperatorType.COLLECTIVE)
        if (len(shard.layout.groups["sequence"]) > 1
                and program.operation(rank, layer, "down_proj").weights[0].axis is not None):
            if "_expert_views" not in vars(graph) or rank not in graph._expert_views:
                raise ValueError("sharded hybrid MLP requires each sequence rank's actual views")
            _validate_latent_shared_branch(graph, program, node, layer, copy, sums, partitions[lane],
                                           predecessors, successors)
        if len(shard.reductions) == 1:
            if sums:
                raise ValueError(f"{node.node_id}: complete latent sum cannot be reduced again")
            continue
        (_, first), (dimension, tensors) = shard.reductions
        if dimension != "tensor" or first != gather:
            raise ValueError("latent expert reduction order disagrees with the compiled program")
        if len(sums) != 1:
            raise ValueError(f"{node.node_id}: latent partial requires one tensor-group sum")
        data = sums[0].attributes
        if (sums[0].pool_name != node.pool_name or data["operation"] != "all_reduce"
                or data["reduction"] != "sum" or data["bytes_semantics"] != "per_rank_input"
                or data["participants"] != tensors or len(data["symbolic_tensor_inputs"]) != len(tensors)
                or data["bytes"] != partitions[lane] * node.shape["hidden"] * 2
                or data["symbolic_tensor_inputs"][tensors.index(rank)] != copy.attributes["symbolic_tensor_outputs"][0]):
            raise ValueError(f"{node.node_id}: incorrect latent tensor-group sum")
        if tensors not in tensor_sums:
            tensor_sums[tensors] = sums[0], set()
        total, producers = tensor_sums[tensors]
        if sums[0] is not total:
            raise ValueError("latent partials must converge on one tensor-group sum")
        producers.add(copy.node_id)
    for tensors, (total, producers) in tensor_sums.items():
        if len(producers) != len(tensors) or set(predecessors[total.node_id]) != producers:
            raise ValueError("latent tensor-group sum must wait for every lane")


def _validate_latent_shared_branch(graph, program, expert, layer, copy, sums, rows, parents, children):
    """Verify the two row domains at the shared MLP and the final local add."""
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType as Kind

    rank = expert.rank
    views = graph._expert_views[rank]
    groups = program.ranks[rank].groups
    tensor, sequence = groups["tensor"], groups["sequence"]
    lane = tensor.index(rank)
    router = program.operation(rank, layer, "router").inputs[0].shard
    split = router.layout.layout == "sequence"
    hidden, intermediate = program.operation(rank, layer, "down_proj").weights[0].shape
    latent = expert.shape["hidden"]

    def unique(names, kind):
        matches = [n for n in map(graph.node, names) if n.kind is kind and
                   (rank in n.attributes["participants"] if kind is Kind.COLLECTIVE else n.rank == rank)]
        if len(matches) != 1:
            raise ValueError(f"{expert.node_id}: missing unique {kind.value} in the hybrid MLP")
        return matches[0]

    def view(port):
        if port not in views:
            raise ValueError(f"{expert.node_id}: missing rank-local hybrid MLP view")
        return views[port]

    def slice_of(port, base, first, count):
        local = view(port)
        return (local.allocation_id == base.allocation_id and local.dtype == base.dtype == "bf16"
                and local.strides_bytes == base.strides_bytes and local.shape == (count, hidden)
                and local.offset_bytes == base.offset_bytes + first * base.strides_bytes[0])

    # A complete expert scatter feeds the norm directly. A lane-local
    # scatter first needs the whole TP group to finish summing its latent.
    if len(sums) != int(not split):
        raise ValueError(f"{expert.node_id}: latent reduction disagrees with the router row layout")
    total = copy if split else sums[0]
    norm = unique(children[total.node_id], Kind.NORM)
    up = unique(children[norm.node_id], Kind.LINEAR)
    add = unique(children[up.node_id], Kind.ELEMENTWISE)
    ports = add.attributes["symbolic_tensor_inputs"]
    if (norm.attributes["symbolic_tensor_inputs"][0] != total.attributes["symbolic_tensor_outputs"][0 if split else lane]
            or (norm.shape["rows"], norm.shape["hidden"]) != (rows, latent)
            or up.attributes["symbolic_tensor_inputs"][:1] != norm.attributes["symbolic_tensor_outputs"]
            or (up.shape["m"], up.shape["n"], up.shape["k"]) != (rows, hidden, latent)
            or add.variant != "add" or add.shape["elements"] != rows * hidden
            or ports[1:] != up.attributes["symbolic_tensor_outputs"]):
        raise ValueError(f"{expert.node_id}: invalid latent norm, up projection or add consumer")

    shared = unique((e.source for e in graph.incoming_edges(norm.node_id) if e.kind == "barrier"), Kind.COLLECTIVE)
    data = shared.attributes
    if (data["operation"] != "all_reduce" or data["participants"] != tensor or data["reduction"] != "sum"
            or data["moe_invocation_id"] != expert.attributes["moe_invocation_id"]):
        raise ValueError(f"{expert.node_id}: shared projection requires its own tensor sum before latent norm")
    down = unique(parents[shared.node_id], Kind.LINEAR)
    activation = unique(parents[down.node_id], Kind.ACTIVATION)
    gate = unique(parents[activation.node_id], Kind.LINEAR)
    gather = unique(parents[gate.node_id], Kind.COLLECTIVE)
    full = down.shape["m"]
    width = -(-full // len(sequence))
    restore = gather.attributes
    if (restore["operation"] != "all_gather" or restore["participants"] != sequence
            or restore["collective_group"] != "sequence"
            or restore["symbolic_collective_input_shape"] != (width, hidden)):
        raise ValueError(f"{expert.node_id}: shared MLP requires one gather of the local sequence group")
    index = sequence.index(rank)
    restored = view(restore["symbolic_tensor_outputs"][index])
    # The latent and router projections share their input. In a proper
    # subgroup this is the restored view, otherwise it is the gather input.
    dispatch, = (n for n in map(graph.node, parents[expert.node_id]) if n.dtype == "bf16")
    projection = unique(parents[dispatch.node_id], Kind.LINEAR)
    source = projection.attributes["symbolic_tensor_inputs"][0]
    if ((source != restore["symbolic_tensor_inputs"][index] if split else
            not slice_of(source, restored, 0, full)) or projection.shape["k"] != hidden
            or not slice_of(gate.attributes["symbolic_tensor_inputs"][0], restored, 0, full)
            or (gate.shape["m"], gate.shape["n"], gate.shape["k"]) != (full, 2 * intermediate, hidden)
            or activation.attributes["symbolic_tensor_inputs"] != gate.attributes["symbolic_tensor_outputs"]
            or down.attributes["symbolic_tensor_inputs"][:1] != activation.attributes["symbolic_tensor_outputs"]
            or (down.shape["n"], down.shape["k"]) != (hidden, intermediate)
            or data["symbolic_tensor_inputs"][lane] != down.attributes["symbolic_tensor_outputs"][0]
            or data["symbolic_collective_input_shape"] != (full, hidden)
            or rows != (width if split else full)):
        raise ValueError(f"{expert.node_id}: shared MLP must restore complete rows and use its compiled TP weights")

    output = view(data["symbolic_tensor_outputs"][lane])
    start, stop = router.sequence_interval(full) if split else (0, full)
    live = stop - start
    if live == rows:
        if shared.node_id not in parents[add.node_id] or not slice_of(ports[0], output, start, live):
            raise ValueError(f"{expert.node_id}: add must consume its own shared output rows")
        return
    fill = unique(parents[add.node_id], Kind.ELEMENTWISE)
    padded = view(ports[0])
    if (fill.attributes["operation"] != "fill" or fill.attributes["source_constant"] != 0
            or fill.attributes["symbolic_tensor_controls"] != (output.view_id,)
            or fill.shape["elements"] != (rows - live) * hidden
            or padded.allocation_id == output.allocation_id or padded.shape != (rows, hidden)
            or not slice_of(fill.attributes["symbolic_tensor_outputs"][0], padded, live, rows - live)
            or not any(e.source == shared.node_id and e.kind == "barrier" for e in graph.incoming_edges(fill.node_id))):
        raise ValueError(f"{expert.node_id}: short shared output requires its ordered zero tail")
    if live:
        prefix = unique(parents[fill.node_id], Kind.GATHER)
        if (shared.node_id not in parents[prefix.node_id]
                or not slice_of(prefix.attributes["symbolic_tensor_inputs"][0], output, start, live)
                or not slice_of(prefix.attributes["symbolic_tensor_outputs"][0], padded, 0, live)):
            raise ValueError(f"{expert.node_id}: short shared output requires its own live prefix")


def mla_dispatch_layout(graph, pool):
    """Resolve the source row domain before checking actual variable collectives."""
    from astermind.engine.compute.sysprism.src.serving.parallelism.rank_groups import rank_coordinates
    config = pool.parallel_plan.config
    coordinates = {r: rank_coordinates(config, pool.logical_rank_for_physical_rank(r)) for r in pool.ranks}
    ordered = config.context_parallel_size > 1
    if ordered and ("_causal_rows" not in vars(graph) or set(graph._causal_rows) != set(pool.ranks)):
        raise ValueError("MLA dispatch requires the ordered rows of each context worker")
    dimension = "data_context" if ordered else "data"
    if config.enable_expert_parallel:
        if ordered or "_shared_experts" in vars(graph):
            program, _ = graph._shared_experts
            axes = {shard.reductions[0][0] for shard in program.expert_shards.values()}
            if not pool.matches_source(program.pool) or len(axes) != 1 or not axes <= {"expert", "data_context"}:
                raise ValueError("MLA dispatch requires one compiled source group per expert")
            # CP1 uses the source's data collective when each TP lane
            # carries the same rows, including singleton TP.
            if ordered or axes == {"expert"} and config.tensor_parallel_size > 1:
                dimension, = axes
        elif (config.tensor_parallel_size > 1
                and config.sequence_parallel_size in (1, config.tensor_parallel_size)):
            # A standalone, unbound source graph still has the physical plan.
            dimension = "expert"
    return coordinates, dimension, dimension == "expert" and config.tensor_parallel_size > 1


def validate_fp8_dispatch(graph, pool, nodes, validate_routing):
    """Reconcile per-replica input declarations with modular FP8 expert traffic.

    Check each dispatch group once. A TP replica supplies all rows when experts
    are tensor sharded, or one padded slice per lane when experts are distributed.
    Pipeline placement only changes which physical ranks own the current layer.
    """
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType

    plan = pool.parallel_plan
    config = plan.config
    tp, cp = config.tensor_parallel_size, config.context_parallel_size
    dp = config.data_parallel_size * cp
    coordinates, dimension, split_expected = mla_dispatch_layout(graph, pool)
    inputs = tuple(n for n in nodes if n.kind is OperatorType.NORM and n.node_id.endswith(":layer-0:input-norm"))
    if len(inputs) != tp * dp or {n.rank for n in inputs} != set(pool.physical_ranks_for_pipeline_stage(0)):
        raise ValueError("distributed experts require each replica's original input rows")
    declarations = {(n.attributes["source_data_parallel_rows"], n.attributes["source_moe_sequence_parallel"],
                     n.attributes["source_dense_layers"], n.attributes["source_hidden_size"],
                     n.attributes["source_moe_intermediate_size"], n.attributes["source_topk"],
                     n.attributes["source_moe_groups"], n.attributes["source_routed_scale"],
                     n.attributes["source_vocab_size"]) for n in inputs}
    if len(declarations) != 1:
        raise ValueError("distributed experts require a consistent model and scheduler declaration")
    rows, split, first, hidden, width, topk, groups, scale, vocab = declarations.pop()
    if (len(rows) != dp or not any(rows) or any(type(n) is not int or n < 0 for n in rows)
            or split is not split_expected
            or not 0 <= first < plan.num_layers or width <= 0 or hidden <= 0 or not 0 < topk <= plan.num_experts):
        raise ValueError("invalid distributed expert input geometry")
    active_rows = {r: rows[c.data * cp + c.context] for r, c in coordinates.items()}
    for n in inputs:
        count = active_rows[n.rank]
        dummy = "source_dummy_run" in n.attributes and n.attributes["source_dummy_run"] is True
        sp = config.sequence_parallel_size if cp > 1 or not split else 1
        if (n.shape["rows"] != -(-max(1, count) // sp) or n.shape["hidden"] != hidden or n.dtype != "bf16"
                or cp > 1 and graph._causal_rows[n.rank][0] != max(1, count)
                or dummy != (count == 0) or dummy and n.attributes["source_actual_request_count"] != 0):
            raise ValueError("idle replicas must have only the declared one-row dummy backbone")
    chunks = {r: -(-max(1, count) // tp) if split else max(1, count) for r, count in active_rows.items()}
    members = {r: pool.physical_rank_group(dimension, pool.logical_rank_for_physical_rank(r)) for r in pool.ranks}
    tensors = {r: pool.physical_rank_group("tensor", pool.logical_rank_for_physical_rank(r)) for r in pool.ranks}
    degree = config.expert_tensor_parallel_size
    if width % degree or (width // degree) % 128:
        raise ValueError("dispatched expert weights require complete block-FP8 columns")
    ownership = tuple(tuple(i for i, v in enumerate(plan.expert_to_shard) if v == owner)
                      for owner in range(config.expert_parallel_size))
    by_layer = {layer: {} for layer in range(first, plan.num_layers)}
    children = {}
    heads = {}
    for n in nodes:
        if n.kind is OperatorType.FUSED_MOE:
            layer = n.attributes["routing_provenance"]["layer_index"]
            if layer not in by_layer or n.rank in by_layer[layer]:
                raise ValueError("duplicate or misplaced distributed expert call")
            by_layer[layer][n.rank] = n
        if n.kind is OperatorType.LM_HEAD:
            if n.rank in heads or n.shape["k"] != hidden or n.shape["n"] * tp != vocab:
                raise ValueError("distributed vocabulary shards must cover the declared vocabulary")
            heads[n.rank] = n
        if n.rank in active_rows and not active_rows[n.rank] and (
                n.kind in (OperatorType.KV_UPDATE, OperatorType.LM_HEAD, OperatorType.P2P)
                or n.node_id.endswith(":target-sampler")):
            raise ValueError("idle replicas cannot invent cache, pipeline or sampling work")
        for edge in graph.incoming_edges(n.node_id):
            if edge.kind == "data":
                if edge.source not in children:
                    children[edge.source] = []
                children[edge.source].append(n)
    if set(heads) != {r for r, c in coordinates.items() if c.pipeline == config.pipeline_parallel_size - 1 and rows[c.data * cp + c.context]}:
        raise ValueError("distributed logits require all active final-stage tensor lanes")

    for layer, experts in by_layer.items():
        stage = plan.layer_to_pipeline_stage[layer]
        if set(experts) != set(pool.physical_ranks_for_pipeline_stage(stage)):
            raise ValueError("each routed layer requires every expert in its actual pipeline stage")
        invocations = {(n.attributes["moe_invocation_id"], n.attributes["tokens_per_expert"]) for n in experts.values()}
        if len(invocations) != 1:
            raise ValueError("routing and dispatch must agree across all expert participants")
        invocation, counts = invocations.pop()
        for participants in dict.fromkeys(members[r] for r in experts):
            shards = tuple(chunks[r] for r in participants)
            total = sum(shards)
            if len(counts) != plan.num_experts or sum(counts) != total * topk:
                raise ValueError("expert routing histogram does not conserve physical rows")
            for rank in participants:
                node = experts[rank]
                attrs = node.attributes
                owner = pool.physical_rank_group("expert", pool.logical_rank_for_physical_rank(rank)).index(rank)
                owned = ownership[owner]
                if (node.shape != {"tokens": total, "experts": plan.num_experts, "topk": topk,
                        "hidden": hidden, "intermediate": width // degree}
                        or attrs["expert_parallel_size"] != config.expert_parallel_size
                        or attrs["expert_rank"] != owner or attrs["owned_experts"] != owned
                        or attrs["local_tokens_per_expert"] != tuple(counts[i] for i in owned)
                        or attrs["source_expert_tensor_parallel_size"] != degree
                        or attrs["source_dispatched_input_dtype"] != "fp8"
                        or attrs["source_input_quantization"] != "pre_dispatch_group128_fp32_scales"):
                    raise ValueError("expert weights, rows or ownership disagree with model and deployment")
                validate_routing(node)
            _validate_fp8_group(graph, children, experts, participants, shards, dimension, invocation,
                hidden, topk, width if split else width // tp, groups, scale,
                tensors, split and cp == 1 and config.pipeline_parallel_size == 1,
                ordered_sequence=(cp > 1 or not split) and config.sequence_parallel_size > 1)


def validate_glm_refined_dispatch(graph, pool, nodes, block, validate_routing):
    """Validate each source DP group once, including the idle backbone's physical rows."""
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType
    plan = pool.parallel_plan
    tp = plan.config.tensor_parallel_size
    by_layer, children = {}, {}
    for n in nodes:
        if n.kind is OperatorType.FUSED_MOE:
            validate_routing(n)
            layer = n.attributes["routing_provenance"]["layer_index"]
            if layer not in by_layer:
                by_layer[layer] = {}
            if n.rank in by_layer[layer]:
                raise ValueError("duplicate refined FP8 expert on the same layer and rank")
            by_layer[layer][n.rank] = n
        for edge in graph.incoming_edges(n.node_id):
            if edge.kind == "data":
                if edge.source not in children:
                    children[edge.source] = []
                children[edge.source].append(n)
    if not by_layer:
        raise ValueError("GLM FP8 dispatch has no routed experts")
    members = {r: pool.physical_rank_group("data", pool.logical_rank_for_physical_rank(r)) for r in pool.ranks}
    tensors = {r: pool.physical_rank_group("tensor", pool.logical_rank_for_physical_rank(r)) for r in pool.ranks}
    for layer, experts in by_layer.items():
        stage = plan.layer_to_pipeline_stage[layer]
        if set(experts) != set(pool.physical_ranks_for_pipeline_stage(stage)):
            raise ValueError("refined GLM experts require every DP and TP participant")
        first = next(iter(experts.values())).attributes
        rows, invocation = first["source_pcp_data_rows"], first["moe_invocation_id"]
        requested = first["source_pcp_request_rows"]
        if (len(rows) != plan.config.data_parallel_size or len(requested) != len(rows)
                or any(type(x) is not int or type(y) is not int or not 0 <= y <= x or x < 1
                       for x, y in zip(rows, requested, strict=True))
                or any(n.attributes["source_pcp_data_rows"] != rows or n.shape["tokens"] != sum(rows)
                    or n.attributes["source_pcp_request_rows"] != requested
                    or n.shape["intermediate"] * plan.config.expert_tensor_parallel_size != 2048
                    or n.attributes["source_pcp_routing_payload"] != "hidden_weights_ids_scales"
                    or n.attributes["moe_invocation_id"] != invocation
                    or n.attributes["tokens_per_expert"] != first["tokens_per_expert"]
                    or n.attributes["source_fp8_activation_group_size"] != block for n in experts.values())):
            raise ValueError("GLM FP8 grid, dispatch rows or routing disagree across shards")
        boundary = layer + 1 < plan.num_layers and plan.layer_to_pipeline_stage[layer + 1] != stage
        for participants in dict.fromkeys(members[r] for r in experts):
            _validate_fp8_group(graph, children, experts, participants, rows, "data", invocation,
                6144, 8, 2048 // tp, None, None, tensors, False, refined_block=block, pipeline_boundary=boundary)


def validate_mla_sequence_output(add, children, tensor, rows, hidden):
    """The next input norm consumes the same shard, except at a PP send."""
    outputs = children[add.node_id] if add.node_id in children else ()
    if len(outputs) != 1:
        raise ValueError("ordered MLA requires one consumer of the local shared sum")
    output, = outputs
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType
    port, = add.attributes["symbolic_tensor_outputs"]
    if output.kind is OperatorType.COLLECTIVE:
        attrs = output.attributes
        if (attrs["operation"] != "all_gather" or attrs["collective_group"] != "sequence"
                or attrs["participants"] != tensor or attrs["bytes"] != rows * hidden * 2
                or attrs["symbolic_tensor_inputs"][tensor.index(add.rank)] != port):
            raise ValueError("ordered MLA PP must gather its own sequence outputs")
    elif (output.kind is not OperatorType.NORM or output.rank != add.rank or output.shape["rows"] != rows
            or output.attributes["symbolic_tensor_inputs"][0] != port):
        raise ValueError("ordered MLA must retain the same local rows through the next norm")


def _validate_fp8_group(graph, children, experts, participants, shards, dimension, invocation,
                         hidden, topk, shared_width, groups, scale, tensors, persistent_slices, *,
                         refined_block=None, pipeline_boundary=False, ordered_sequence=False):
    from astermind.engine.compute.sysprism.src.kernel.kernel_spec import DTYPE_BYTES
    from astermind.engine.compute.sysprism.src.serving.workload.step_operator_graph import OperatorType

    def parents(node):
        return tuple(graph.node(e.source) for e in graph.incoming_edges(node.node_id) if e.kind == "data")

    def only(matches, label):
        values = tuple(matches)
        if len(values) != 1:
            raise ValueError(f"expert dispatch requires one {label}")
        return values[0]

    def transfer(node, operation, dtype, width):
        a = node.attributes
        parts = tuple(n * width * DTYPE_BYTES[dtype] for n in shards)
        if (node.kind is not OperatorType.COLLECTIVE or node.dtype != dtype or a["operation"] != operation
                or a["collective_group"] != dimension or a["participants"] != participants
                or a["reduction"] != ("sum" if operation == "reduce_scatterv" else None)
                or a["symbolic_variable_rows"] != shards or a["symbolic_variable_row_shape"] != (width,)
                or a["partition_bytes"] != parts or a["bytes"] != sum(parts)
                or len(a["symbolic_tensor_outputs"]) != len(participants)):
            raise ValueError("expert dispatch must bind exact rows, bytes and participant ports")

    # Resolve ports through typed edges. A matching byte count alone does
    # not prove that an expert consumes this layer's actual FP8 scales.
    calls = tuple(experts[r] for r in participants)
    inputs = tuple(parents(n) for n in calls)
    producers = {}
    quantizer = "fp8_group_quant" if refined_block else "dsv3_expert_input_quant"
    router_variant = "dsv32_moe_route" if refined_block else "moe_topk"
    prefix = ":dp-dispatch-" if refined_block else ":dispatch-"
    for index, (role, width, dtype, variant, slot) in enumerate((
            ("hidden" if refined_block else "input", hidden, "fp8", quantizer, 0),
            ("weights", topk, "fp32", router_variant, 0),
            ("ids", topk, "int32", router_variant, 1),
            ("scales", hidden // (refined_block or 128), "fp32", quantizer, 1))):
        dispatch = only((n for n in inputs[0] if n.node_id.endswith(prefix + role)), role)
        transfer(dispatch, "all_gatherv", dtype, width)
        for lane, n in enumerate(calls):
            ports = n.attributes["symbolic_tensor_inputs"]
            if (len(ports) != 4 or dispatch not in inputs[lane]
                    or ports[index] != dispatch.attributes["symbolic_tensor_outputs"][lane]):
                raise ValueError("expert inputs must bind all four dispatch outputs for this lane")
        owners = parents(dispatch)
        sources = {n.rank: n for n in owners if n.variant == variant}
        if len(owners) != len(participants) or set(sources) != set(participants):
            raise ValueError("dispatch requires exactly one producer on each participant")
        if variant in producers and sources != producers[variant]:
            raise ValueError("paired dispatch tensors require the same producer")
        producers[variant] = sources
        if dispatch.attributes["symbolic_tensor_inputs"] != tuple(
                sources[r].attributes["symbolic_tensor_outputs"][slot] for r in participants):
            raise ValueError("dispatch inputs must match the ordered producer outputs")
    suffix = ":dp-combine" if refined_block else ":combine"
    combine = only((n for n in children[calls[0].node_id] if n.node_id.endswith(suffix)), "combine")
    transfer(combine, "reduce_scatterv", "bf16", hidden)
    if (combine.attributes["moe_invocation_id"] != invocation
            or {n.node_id for n in parents(combine)} != {n.node_id for n in calls}
            or combine.attributes["symbolic_tensor_inputs"] != tuple(n.attributes["symbolic_tensor_outputs"][0] for n in calls)):
        raise ValueError("expert combine must retain every local contribution exactly once")
    for lane, (rank, count) in enumerate(zip(participants, shards, strict=True)):
        quant = producers[quantizer][rank]
        route = producers[router_variant][rank]
        router = only((n for n in parents(route) if n.kind is OperatorType.ROUTER), "router")
        origin = only(parents(quant), "local activation slice")
        local_origin = (rank in origin.attributes["participants"] if ordered_sequence and origin.kind is OperatorType.COLLECTIVE
                        and origin.attributes["collective_group"] == "sequence" else origin.rank == rank)
        if (not local_origin or parents(router) != (origin,)
                or quant.shape["rows"] != count or quant.shape["hidden"] != hidden or route.shape["rows" if refined_block else "tokens"] != count
                or route.shape["topk"] != topk or router.shape["m"] != count or router.shape["k"] != hidden
                or router.rank != rank or router.attributes["symbolic_tensor_inputs"][0] != quant.attributes["symbolic_tensor_inputs"][0]
                or (quant.attributes["group_size"] != refined_block if refined_block else
                    (route.attributes["expert_group_count"], route.attributes["topk_group_count"]) != groups)):
            raise ValueError("input quantization and routing must share the local activation slice")
        finalize = ":ep-combine-copy" if refined_block else ":finalize-copy"
        copy = only((n for n in children[combine.node_id] if n.rank == rank and n.node_id.endswith(finalize)), "finalize copy")
        # GLM scales the top-k weights in its router. V3 scales the reduced result.
        scaled = copy if refined_block else only(
            (n for n in children[copy.node_id] if n.node_id.endswith(":output-scale")), "output scale")
        add = only((n for n in children[scaled.node_id] if n.node_id.endswith(":shared-add")), "shared add")
        down = only((n for n in parents(add) if n.node_id.endswith(":shared:down")), "shared down projection")
        if (copy.attributes["symbolic_tensor_inputs"] != (combine.attributes["symbolic_tensor_outputs"][lane],)
                or refined_block and (copy.kind is not OperatorType.GATHER or copy.dtype != "bf16"
                    or copy.attributes["gather_factor"] != 1 or copy.attributes["index_count"] != 0
                    or copy.shape["elements"] != count * hidden or parents(copy) != (combine,))
                or copy.shape["rows"] != count or copy.shape["hidden"] != hidden
                or scaled.rank != rank or not refined_block and (scaled.attributes["scalar_value"] != scale
                    or scaled.attributes["symbolic_tensor_inputs"] != copy.attributes["symbolic_tensor_outputs"])
                or down.rank != rank or down.shape["m"] != count or down.shape["k"] != shared_width
                or down.shape["n"] != hidden or add.rank != rank or add.variant != "add"
                or add.attributes["symbolic_tensor_inputs"] != (
                    down.attributes["symbolic_tensor_outputs"][0], scaled.attributes["symbolic_tensor_outputs"][0])):
            raise ValueError("routed output must be scaled once and added to its own shared expert")
        tensor = tensors[rank]
        if pipeline_boundary:
            # Only active GLM stages forward the partial to the next stage.
            # Legacy dummy stages run on local views and discard this output.
            outgoing = children[add.node_id] if add.node_id in children else ()
            member = calls[lane].attributes
            if member["source_pcp_request_rows"][lane] == 0:
                captured = ("source_cuda_v1_graph_mode" in member
                    and member["source_cuda_v1_graph_mode"] in ("FULL", "PIECEWISE"))
                expected = member["source_pcp_data_rows"][lane] if captured else 1
                if ("source_dummy_run" not in member or member["source_dummy_run"] is not True
                        or member["source_actual_request_count"] != 0 or count != expected or outgoing):
                    raise ValueError("GLM idle pipeline stage must discard its dispatched dummy result")
            elif (len(outgoing) != 1 or outgoing[0].kind is not OperatorType.P2P
                    or outgoing[0].rank != rank or outgoing[0].attributes["payload_tensor"]["name"] != "hidden_states"):
                raise ValueError("GLM stage boundary requires its actual partial hidden-state send")
            continue
        if len(tensor) == 1:
            continue
        if ordered_sequence and dimension == "expert":
            validate_mla_sequence_output(add, children, tensor, count, hidden)
        elif persistent_slices:
            # Full-model SP consumes one unique reduce-scatter output locally.
            scatter = only((n for n in parents(origin) if n.kind is OperatorType.COLLECTIVE),
                           "attention output reduction")
            a = scatter.attributes
            if (a["operation"] != "reduce_scatterv" or a["participants"] != tensor
                    or a["symbolic_variable_rows"] != (count,) * len(tensor)
                    or a["symbolic_tensor_outputs"][tensor.index(rank)] != origin.attributes["symbolic_tensor_inputs"][0]):
                raise ValueError("sharded attention output must feed its own tensor lane")
        else:
            # An internal SP shard is gathered. Replicated rows instead sum
            # the partial intermediate columns across their tensor group.
            merge = only((n for n in (children[add.node_id] if add.node_id in children else ()) if n.kind is OperatorType.COLLECTIVE),
                         "tensor output collective")
            operation = "all_gather" if dimension == "expert" else "all_reduce"
            a = merge.attributes
            # DeepseekV2MoE reshapes the shared add before the next
            # layer's late all-reduce. Match the recorded storage writer.
            lane = tensor.index(rank)
            if (a["operation"] != operation or a["participants"] != tensor or a["bytes"] != count * hidden * 2
                    or (a["symbolic_collective_input_producers"][lane] != add.node_id if refined_block else
                        a["symbolic_tensor_inputs"][lane] != add.attributes["symbolic_tensor_outputs"][0])):
                raise ValueError("tensor output collective must bind each rank's own expert contribution")
