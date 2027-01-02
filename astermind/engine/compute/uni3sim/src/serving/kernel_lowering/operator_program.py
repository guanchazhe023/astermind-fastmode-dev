"""Run-independent physical placement and conditional Serving submissions."""

from dataclasses import dataclass, replace
from functools import cached_property
from itertools import accumulate
from math import prod
from types import MappingProxyType
from typing import Mapping

from .expert_program import compile_draft_expert_shards, compile_expert_shards, tensor_sources
from astermind.engine.compute.uni3sim.src.serving.parallelism.distributed_model_graph import DistributedModelGraph, Placement, Transfer, deployment_policies, distribute_model_graph
from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_lane
from astermind.engine.compute.uni3sim.src.serving.parallelism.tensor_layout import TensorShard
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import worker_role_operator_group
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import SourceDeployment, DeploymentPlan, WorkerPool
from astermind.engine.compute.uni3sim.src.serving.workload.symbolic_model_graph import LogicalValue
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import ModelConfig, validate_named_target_identity
from astermind.engine.compute.uni3sim.src.serving.workload.step_operator_graph import StepOperatorGraph, OperatorType, OperatorNode
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_events import KVCacheAction, host_kv_transfer_batch


@dataclass(frozen=True, slots=True)
class LocalOperand:
    """Ordered slices of the original logical value, including fused matrices."""

    value: LogicalValue
    axis: int | None
    intervals: tuple[tuple[int, int], ...]
    shape: tuple[int | str, ...]
    shard: TensorShard

    def dimensions(self, binding):
        if all(type(n) is int for n in self.shape):
            return self.shape
        return self.shard.bind(binding.shape(self.value))


def _operand(value, layout, shard):
    if layout.value is not value:
        raise ValueError(f"{value.name}: placement changed a logical operand")
    axis = layout.axis
    intervals = tuple(shard.intervals)
    shape = list(value.shape)
    if shard.expert_ids is not None:
        shape[layout.expert_axis] = len(shard.expert_ids)
    if type(layout.degree) is not int or layout.degree <= 0 or (axis is None and intervals):
        raise ValueError(f"{value.name}: invalid shard degree or intervals")
    if axis is not None:
        if type(axis) is not int or not 0 <= axis < len(shape):
            raise ValueError(f"{value.name}: invalid local axis")
        size = shape[axis]
        end = 0
        for start, stop in intervals:
            if (type(start) is not int or type(stop) is not int or start < end or start >= stop
                    or (type(size) is int and stop > size)):
                raise ValueError(f"{value.name}: invalid local interval")
            end = stop
        if layout.padded_projection:
            shape[axis] = shard.local_width
        elif intervals:
            shape[axis] = sum(stop - start for start, stop in intervals)
        elif type(size) is int and layout.degree > 1:
            raise ValueError(f"{value.name}: missing static shard intervals")
    return LocalOperand(value, axis, intervals, tuple(shape), shard)


@dataclass(frozen=True, slots=True)
class LocalOperation:
    placement: Placement
    inputs: tuple[LocalOperand, ...]
    outputs: tuple[LocalOperand, ...]
    incoming: tuple[Transfer, ...]
    outgoing: tuple[Transfer, ...]
    decode_inputs: tuple[LocalOperand, ...]
    decode_outputs: tuple[LocalOperand, ...]

    @property
    def weights(self):
        return tuple(item for item in self.inputs
            if item.value.kind == "parameter" and len(item.shape) >= 2)

    def matrix_shape(self, binding):
        """Fused projections concatenate output axes, never input axes."""
        weights = self.weights
        if (not weights or any(len(w.shape) != 2 or any(type(n) is not int for n in w.shape)
                or w.shape[-1] != weights[0].shape[-1] for w in weights)):
            raise ValueError(f"{self.placement.op.name}: expected compatible matrix shards")
        width = weights[0].shape[-1]
        if binding is not None:
            names = binding.inputs(self.placement.op)
            if any(w.value.name not in names for w in weights):
                raise ValueError(f"{self.placement.op.name}: missing active projection weight")
        activations = tuple(item for item in self.inputs if item.value.kind == "activation")
        if len(activations) == 1 and not self.incoming and weights[0].axis != 1:
            # Check feature widths during construction, before T/B/S exist.
            # The provider can narrow a row shard or gather an input first.
            features = activations[0].shape[1:]
            if not all(type(size) is int for size in features):
                if binding is None:
                    raise ValueError(f"{self.placement.op.name}: matrix feature axes must be static")
                features = activations[0].dimensions(binding)[1:]
            if prod(features) != width:
                raise ValueError(f"{self.placement.op.name}: input does not cover the matrix shard")
        return width, sum(item.shape[0] for item in weights)

    @property
    def layout_key(self):
        def transfers(edges):
            return tuple((edge.operation, edge.dimension, edge.groups, edge.reduction, edge.phase, edge.timing)
                for edge in edges)
        def operands(values):
            return tuple((item.value.kind, item.value.dtype, item.shape, item.axis, item.intervals)
                for item in values)
        return (operands(self.inputs), operands(self.outputs), transfers(self.incoming), transfers(self.outgoing))

    def transfers(self, binding, rank, *, sending):
        for edge in self.outgoing if sending else self.incoming:
            if binding is not None and not binding.enabled(self.placement.op):
                continue
            if not sending and binding is not None and edge.value.name not in binding.inputs(self.placement.op):
                continue
            if binding is not None and edge.payload.layout == "flat":
                # An unbound program retains both possible PP operations.
                # A bound operand needs the restore only after a split send.
                _, count, gather = pipeline_lane(prod(binding.shape(edge.value)), edge.payload.degree, 0)
                if not count or edge.operation == "all_gather" and not gather:
                    continue
            for group in edge.groups:
                if (rank == group[0 if sending else 1] if edge.operation == "send_recv" else rank in group):
                    yield edge, group


def _merged_intervals(intervals):
    merged = []
    for lo, hi in intervals:
        if merged and merged[-1][1] == lo:
            merged[-1] = merged[-1][0], hi
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _check_fused_weights(local, layout, model):
    """Validate the physical pairing before packed projection widths lose their offsets."""
    role = local.placement.op.role
    # A local row projection consumes exactly the channels selected in its
    # K dimension. The activation may expose heads and width separately.
    # A full input can instead be sliced after any input all-gather.
    for weight in local.weights:
        if len(weight.shape) != 2 or weight.axis != 1 or not weight.intervals:
            continue
        for operand in local.inputs:
            axis = operand.axis
            if (operand.value.kind != "activation" or not operand.intervals or axis == 0
                    or any(e.value is operand.value and e.operation == "all_gather"
                        and e.dimension not in ("sequence", "sp") for e in local.incoming)):
                continue
            features = operand.value.shape[1:]
            if not all(type(n) is int for n in features) or prod(features) != weight.value.shape[1]:
                continue  # e.g. an additional, non-matrix input to a fused op
            inner = prod(operand.value.shape[axis + 1:])
            outer = prod(operand.value.shape[1:axis])
            extent = operand.value.shape[axis]
            columns = tuple(((index * extent + lo) * inner, (index * extent + hi) * inner)
                for index in range(outer) for lo, hi in operand.intervals)
            if _merged_intervals(columns) != _merged_intervals(weight.intervals):
                raise ValueError(f"{weight.value.name}: activation and weight cover different input channels")
    if role in ("convolution", "recurrence"):
        # Equal local widths can still read another lane's state or weights.
        heads = local.inputs[0].intervals
        for item in (*local.inputs, *local.outputs):
            if item.value.kind == "input":
                continue  # request lengths and phases
            if (not heads or item.intervals != heads or item.axis is None
                    or item.value.axes[item.axis] not in ("heads", "kda_heads")):
                raise ValueError(f"{item.value.name}: KDA operands cover different heads")
    elif role == "attention":
        for item, decode in zip(local.inputs, local.decode_inputs, strict=True):
            if item.value.kind == "parameter" and item.value.axes == ("heads",):
                if (item.intervals != (layout.query_head_range,) or item != decode
                        or item.intervals != local.inputs[0].intervals):
                    raise ValueError(f"{item.value.name}: sink and local query cover different heads")
    elif role == "qkv_proj" and len(local.weights) == 3:
        q, k, v = local.weights
        start, stop = layout.kv_head_range
        head = model.head_dim
        expected = ((start * head, stop * head),)
        for weight in (k, v):
            slices = weight.intervals if weight.axis == 0 else ((0, weight.shape[0]),)
            if slices != expected:
                raise ValueError(f"{weight.value.name}: KV projection and page allocation cover different heads")
        if q.axis == 0 and any(first % head or end % head for first, end in q.intervals):
            raise ValueError(f"{q.value.name}: query projection cuts a head")
    elif role == "gate_up_proj" and len(local.weights) == 1:
        weight, = local.weights
        if weight.axis != 0 or not weight.intervals or len(weight.shape) != 2:
            return
        n, remainder = divmod(weight.value.shape[0], 2)
        gate = tuple((a, min(b, n)) for a, b in weight.intervals if a < n)
        up = tuple((max(a, n) - n, b - n) for a, b in weight.intervals if b > n)
        if remainder or gate != up:
            raise ValueError(f"{weight.value.name}: packed gate and up must own the same intermediate channels")


def _compile_placements(distributed, deployment, model):
    logical = distributed.logical
    if distributed.deployment is not deployment:
        raise ValueError("distribution must use the original logical graph and deployment")
    placements, inputs, outputs = {}, {}, {}
    layouts = {name: {rank: distributed.rank_layout(name, rank) for rank in pool.ranks}
               for name, pool in deployment.worker_pools.items()}
    distributed.validate_causal_context()
    original = {op.name: op for op in logical.ops}
    for placement in distributed.placements:
        pool = deployment.worker_pools[placement.pool_name]
        key = pool.name, placement.op.name
        if (key in placements or distributed.placement(*key) is not placement
                or placement.op.name not in original or original[placement.op.name] is not placement.op
                or not placement.ranks or len(set(placement.ranks)) != len(placement.ranks)
                or not set(placement.ranks) <= set(pool.ranks)):
            raise ValueError(f"{key}: inconsistent operation placement")
        placements[key] = placement
        inputs[key], outputs[key] = [], []
    missing = set(original).difference(name for _, name in placements)
    if missing:
        raise ValueError(f"unplaced logical operators: {sorted(missing)}")
    received = {}
    fabrics = set()
    lanes, receipts, values = {}, {}, {}
    for edge in distributed.transfers:
        src = edge.source_pool, edge.producer
        dst = edge.destination_pool, edge.consumer
        if src not in placements or dst not in placements or not edge.groups:
            raise ValueError(f"{src} to {dst}: unplaced transfer endpoint or missing participants")
        if not edge.phase or not edge.dimension or len(set(edge.groups)) != len(edge.groups):
            raise ValueError(f"{src}: invalid transfer ordering or repeated groups")
        if src != dst and edge.reduction != "logsumexp" and edge.value.name not in placements[dst].op.inputs:
            raise ValueError(f"{dst}: transfer value is not an input of its consumer")
        key = edge.source_pool, edge.value.name
        sources = set(placements[src].ranks)
        delivered = received[key] if key in received else set()
        # PP relays have no logical projection on the receiving stage.
        # Their source is a prior AF receive of this exact logical value.
        receipt = dst, edge.value.name
        if src == dst and receipt in receipts:
            activation = receipts[receipt]
            if activation.value is not edge.value:
                raise ValueError(f"{src}: AF relay changed the activation value")
            pool = deployment.worker_pools[edge.source_pool]
            stage = placements[dst].stage
            tp = pool.parallel_plan.config.tensor_parallel_size
            if activation.dimension == "activation":
                senders = tuple(rank for _, rank in activation.groups)
                if (stage == 0 or senders != pool.physical_ranks_for_pipeline_stage(stage - 1)
                        or edge.dimension != "pipeline" or edge.operation != "send_recv"
                        or edge.groups != tuple(zip(senders, placements[dst].ranks, strict=True))
                        or edge.payload.layout != ("flat" if tp > 1 else "replicated")
                        or edge.payload.degree != tp):
                    raise ValueError(f"{src}: invalid AF pipeline relay")
                if tp > 1:
                    receipts[receipt] = edge
                    continue
            elif (edge.operation != "all_gather" or edge.dimension != "tensor"
                    or edge.payload != activation.payload or edge.groups != (placements[dst].ranks,)):
                raise ValueError(f"{src}: invalid AF pipeline gather")
            del receipts[receipt]
            continue
        if edge.reduction == "logsumexp":
            if (placements[src].op.role != "attention" or edge.dimension != "decode_context"
                    or edge.value.dtype != "fp32" or edge.value.name != edge.producer + ".local_lse"):
                raise ValueError(f"{src}: invalid local softmax state for decode attention")
        else:
            if logical.value(edge.value.name) is not edge.value:
                raise ValueError(f"{src}: transfer changed the logical operand")
            producer = logical.producer(edge.value.name)
            if producer is not placements[src].op:
                # A receiving stage may relay a value it never computed, and
                # an input port may gather its own shard before the operation.
                if src != dst or edge.value.name not in placements[src].op.inputs:
                    raise ValueError(f"{src}: transfer does not refer to its actual producer")
                if producer is not None:
                    sources.clear()
        sources.update(delivered)
        if edge.dimension == "activation":
            # A returned pair lands on the current Attention stage, even
            # when the next logical consumer follows a pipeline handoff.
            source = deployment.worker_pools[edge.source_pool]
            layer = placements[src if worker_role_operator_group(source.role) == "ffn" else dst].op.layer
            if (edge.operation != "send_recv" or layer is None or edge.payload.layout != "replicated"
                    or edge.value.name not in placements[dst].op.inputs
                    or any(rank not in placements[src].ranks for rank, _ in edge.groups)
                    or edge.groups != distributed.rank_pairs(edge.source_pool, edge.destination_pool, layer=layer)):
                raise ValueError(f"{src} to {dst}: invalid full activation placement")
            key = edge.source_pool, edge.destination_pool, layer
            if key in lanes and lanes[key] != edge.groups:
                raise ValueError(f"{key}: incompatible activation lanes for the same boundary")
            lanes[key] = edge.groups
            if key not in values:
                values[key] = set()
            if edge.value.name in values[key]:
                raise ValueError(f"{key}: duplicate activation value")
            values[key].add(edge.value.name)
            if tuple(rank for _, rank in edge.groups) != placements[dst].ranks:
                receipts[receipt] = edge
        for group in (() if edge.dimension == "activation" else edge.groups):
            if edge.operation == "send_recv":
                if len(group) != 2 or group[0] not in sources:
                    raise ValueError(f"{src}: no producer or completed relay for {edge.value.name} on {group}")
                receiver = distributed.rank_layout(edge.destination_pool, group[1])
                if edge.dimension == "pipeline":
                    sender = distributed.rank_layout(edge.source_pool, group[0])
                    if (receiver.coordinates.pipeline != sender.coordinates.pipeline + 1
                            or group[1] not in sender.groups["pipeline"]):
                        raise ValueError(f"{src}: pipeline relay must advance one stage in the same lane")
                elif edge.dimension != "activation":
                    raise ValueError(f"{src}: unknown send_recv dimension {edge.dimension}")
                dest = edge.destination_pool, edge.value.name
                if dest not in received:
                    received[dest] = set()
                received[dest].add(group[1])
            elif not group or len(set(group)) != len(group) or not set(group) <= sources:
                raise ValueError(f"{src}: collective participants disagree with the owners of {edge.value.name}")
            fabric = edge.source_pool, edge.destination_pool, edge.operation, edge.dimension, group
            if fabric not in fabrics:
                distributed.transfer_config(edge, group)
                fabrics.add(fabric)
        if edge.operation == "send_recv":
            outputs[src].append(edge)
            inputs[dst].append(edge)
        elif edge.timing == "before":
            inputs[dst].append(edge)
        elif edge.timing == "after":
            outputs[src].append(edge)
        else:
            raise ValueError(f"{src}: unknown collective timing {edge.timing!r}")

    if receipts:
        raise ValueError(f"missing AF pipeline relay or gather for {tuple(receipts)}")
    # PP sends and their conditional restores are a single ordered protocol.
    # Check against the partition's def-use index even if both were dropped.
    for key, placement in placements.items():
        if deployment.worker_pools[key[0]].parallel_plan.config.pipeline_parallel_size == 1:
            continue
        required = tuple(edge for edge in distributed.transfers_for(*key)
            if edge.consumer == placement.op.name and edge.producer != edge.consumer
            and (edge.dimension == "pipeline" or edge.payload.layout == "flat"))
        actual = tuple(edge for edge in inputs[key] if edge.producer != edge.consumer
            and (edge.dimension == "pipeline" or edge.payload.layout == "flat"))
        if actual != required:
            raise ValueError(f"{key}: missing or changed pipeline send or conditional restore")
    for route in deployment.routes:
        if route.payload == "activation":
            for layer in range(deployment.worker_pools[route.source_pool].parallel_plan.num_layers):
                key = route.source_pool, route.destination_pool, layer
                if key not in values or len(values[key]) != 2:
                    raise ValueError(f"{key}: AF requires both hidden and residual values")
    operations = {name: {} for name in deployment.worker_pools}
    for key, placement in placements.items():
        op = placement.op
        operands = tuple(logical.value(name) for name in op.inputs)
        for rank in placement.ranks:
            shard = distributed.rank_shard(*key, rank)
            layout = layouts[placement.pool_name][rank]
            first, stop = layout.layer_range
            if (shard.placement != placement or shard.rank != layout
                    or op.layer is not None and not first <= op.layer < stop):
                raise ValueError(f"{key}: rank shard disagrees with its owner or pipeline stage")
            args = tuple(_operand(*row) for row in zip(operands, placement.inputs, shard.inputs, strict=True))
            results = tuple(_operand(*row) for row in zip(op.outputs, placement.outputs, shard.outputs, strict=True))
            decode_args = args if placement.decode_inputs is placement.inputs else tuple(
                _operand(*row) for row in zip(operands, placement.decode_inputs, shard.decode_inputs, strict=True))
            decode_results = results if placement.decode_outputs is placement.outputs else tuple(
                _operand(*row) for row in zip(op.outputs, placement.decode_outputs, shard.decode_outputs, strict=True))
            local = LocalOperation(placement, args, results, tuple(inputs[key]), tuple(outputs[key]),
                decode_args, decode_results)
            _check_fused_weights(local, layout, model)
            table = operations[placement.pool_name]
            index = rank, op.layer, op.role
            table[index] = (*table[index], local) if index in table else (local,)
    return operations, layouts, lanes


@dataclass(frozen=True, slots=True)
class PoolProgram:
    pool: WorkerPool
    # Absolute layer, expert ordinal and the original physical contributors.
    expert_layers: tuple[tuple[int, int, tuple[int, ...]], ...]
    layer_prefixes: tuple[str, ...]
    operations: Mapping
    ranks: Mapping
    expert_shards: Mapping
    draft_expert_shards: Mapping
    route_groups: Mapping
    tensor_sources: tuple

    def operation(self, rank, layer, role, *, name=None):
        matches = self.operations[rank, layer, role]
        if name is not None:
            matches = tuple(item for item in matches if item.placement.op.name == name)
        if len(matches) != 1:
            raise ValueError(f"{self.pool.name}/{rank}/{layer}/{role}: expected one named operation")
        return matches[0]

    def draft_expert_inputs(self, invocation_ids, *, replica=0):
        if not self.draft_expert_shards:
            raise NotImplementedError(f"{self.pool.name}: independent EP lacks draft expert placement")
        candidates = tuple(shard for shard in self.draft_expert_shards.values()
                           if shard.layout.coordinates.data == replica
                           and shard.layout.coordinates.context == 0
                           and not shard.owner and not shard.layout.expert_tensor_lane)
        if len(candidates) != 1:
            raise ValueError(f"{self.pool.name}: ambiguous draft expert routing owner")
        ranks = candidates[0].participants
        ordinal = len(self.expert_layers)
        return tuple((None, invocation, ordinal, ranks) for invocation in invocation_ids)

    def expert_inputs(self, invocation_ids, loop, *, replica=0, context=0):
        if self.route_groups:
            if loop is not None:
                raise NotImplementedError("independent EP needs loop-specific route identities")
            if type(context) is not int or not 0 <= context < self.pool.parallel_plan.config.context_parallel_size:
                raise ValueError("expert routing context outside deployed ranks")
            return tuple((layer, invocation_ids[layer], ordinal,
                          self.route_groups[replica, layer] if context == 0 else self.route_groups[replica, context, layer])
                for layer, ordinal, _ in self.expert_layers)
        if loop is None:
            return tuple((layer, invocation_ids[layer], ordinal, ranks)
                for layer, ordinal, ranks in self.expert_layers)
        offset = len(self.expert_layers)
        return tuple((len(self.layer_prefixes) + layer - loop.first_layer, invocation_ids[layer],
            offset + ordinal, ranks) for ordinal, (layer, _, ranks) in enumerate(
                row for row in self.expert_layers if loop.first_layer <= row[0] < loop.end_layer))


def compile_pool_program(model, pool, *, operations=None, layouts=None):
    plan = pool.parallel_plan
    ranks = {}
    experts = []
    prefixes = tuple(f"layer-{layer}" for layer in range(model.num_hidden_layers))
    if model.num_experts:
        for layer in model.symbolic_model_graph.moe_layers:
            stage = plan.layer_to_pipeline_stage[layer]
            if stage not in ranks:
                participants = pool.physical_ranks_for_pipeline_stage(stage)
                ranks[stage] = participants if plan.config.enable_expert_parallel else participants[:1]
            experts.append((layer, len(experts), ranks[stage]))
    layouts = {} if layouts is None else layouts
    if layouts:
        for rank, layout in layouts.items():
            start, stop = layout.layer_range
            if not 0 <= start <= stop <= model.num_hidden_layers:
                raise ValueError(f"{pool.name}: invalid pipeline stage for rank {rank}")
    # Independent groups route each data/context input locally, even when
    # the entire expert set fits on one owner. Only shared groups dispatch.
    shards = (compile_expert_shards(model, pool, layouts, operations)
              if layouts and model.num_experts and (plan.config.enable_expert_parallel
                  or plan.config.independent_expert_axis and (
                      plan.config.data_parallel_size > 1 or plan.config.context_parallel_size > 1))
              else MappingProxyType({}))
    draft_shards = (compile_draft_expert_shards(model, pool, shards)
                    if shards and plan.config.independent_expert_axis else MappingProxyType({}))
    routes = {}
    if plan.config.independent_expert_axis:
        for (_, layer), shard in shards.items():
            if not shard.owner and not shard.layout.expert_tensor_lane:
                coordinates = shard.layout.coordinates
                key = ((coordinates.data, layer) if coordinates.context == 0 else
                       (coordinates.data, coordinates.context, layer))
                routes[key] = shard.participants
    # Hybrid attention and recurrent cache operate on the local DP requests.
    # With EP sharing just the data axis, only latent MoE inputs cross replicas.
    config = plan.config
    local_sources = config.independent_expert_axis or (model.kimi_k3_semantics is not None
        and config.enable_expert_parallel and config.expert_parallel_size == config.data_parallel_size)
    return PoolProgram(pool, tuple(experts), prefixes,
        MappingProxyType({} if operations is None else operations), MappingProxyType(layouts),
        shards, draft_shards, MappingProxyType(routes), tensor_sources(pool, layouts) if shards and local_sources else ())


@dataclass(frozen=True)
class CompiledOperatorProgram:
    """Frozen for one model and deployment. All mutable state lives with the caller."""

    model: ModelConfig
    deployment: DeploymentPlan | SourceDeployment
    pools: Mapping[str, PoolProgram]
    distributed: DistributedModelGraph
    activation_lanes: Mapping
    projection_inputs: tuple

    @property
    def logical(self):
        return self.distributed.logical

    @cached_property
    def source(self):
        """Reuse compiled rank layouts without retaining the physical deployment."""
        if isinstance(self.deployment, SourceDeployment):
            return self
        deployment = self.deployment.source
        pools = {name: replace(local, pool=deployment.worker_pools[name], tensor_sources=tuple(
            (dp, ep, pool.source) for dp, ep, pool in local.tensor_sources))
            for name, local in self.pools.items()}
        return replace(self, deployment=deployment, pools=MappingProxyType(pools),
                       distributed=replace(self.distributed, deployment=deployment))

    def expert_weight_checks(self):
        """Yield independent checks for the physical grouped weights, once per local shape."""
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import bf16_expert_weight_validator

        if (self.model.attention_layout != "standard_gqa" or not self.model.num_experts
                or self.model.compute_dtype != "bf16" or self.model.weight_dtype != "bf16"):
            return
        for name, program in self.pools.items():
            device = program.pool.hardware_id
            if (not HWSpec.source_contract_supported("symbolic_unquantized_experts", device)
                    or HWSpec.source_contract_supported("aggregate_gpu_source_roofline", device)):
                continue
            check = bf16_expert_weight_validator(device)
            if check is None:
                continue
            owners = {}
            for rank, layout in program.ranks.items():
                if not layout.expert_ids:
                    continue
                for layer in layout.expert_layers:
                    _, down = program.operation(rank, layer, "experts").weights
                    if down.shape not in owners:
                        owners[down.shape] = set()
                    owners[down.shape].add(rank)
            for shape, ranks in owners.items():
                yield f"{name}.experts[{device}, ranks={sorted(ranks)}]", check, shape

    def _check_network_endpoints(self, pool, hardware):
        """Only cross-node DMA needs PCIe. Link-only PP sends do not."""
        if "pcie_bw_bytes_s" in hardware.interconnect and hardware.interconnect["pcie_bw_bytes_s"] is not None:
            return
        for edge in self.distributed.transfers:
            if edge.source_pool == pool.name and edge.operation != "send_recv":
                for group in edge.groups:
                    if pool.network_binding(group):
                        raise ValueError(f"{pool.hardware_id}: cross-node {edge.operation} on {group} "
                                         "requires PCIe endpoint bandwidth or deployment.host_pcie")
        for route in self.deployment.routes:
            if pool.name not in (route.source_pool, route.destination_pool):
                continue
            source = self.deployment.worker_pools[route.source_pool]
            destination = self.deployment.worker_pools[route.destination_pool]
            if route.payload == "kv":
                pairs = (pair for src in range(source.parallel_plan.config.data_parallel_size)
                         for dst in range(destination.parallel_plan.config.data_parallel_size)
                         for pair in self.distributed.rank_pairs(source.name, destination.name,
                             source_data_parallel_rank=src, destination_data_parallel_rank=dst))
            else:
                pairs = (pair for edge in self.distributed.transfers
                         if (edge.source_pool, edge.destination_pool) == (source.name, destination.name)
                         for pair in edge.groups)
            if any(source.network_binding(pair, destination=destination) for pair in pairs):
                raise ValueError(f"{pool.hardware_id}: cross-node {route.payload} transfer "
                                 "requires PCIe endpoint bandwidth or deployment.host_pcie")

    def device_binding_checks(self, hardware_by_id, method, *, model_execution_version):
        """Resolve static arithmetic, source and DMA requirements before admission."""
        from functools import partial
        from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import identify_kernel, require_binding
        from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import (
            gqa_eager_source, is_qwen3_moe_dp_sp_source_scope, require_k3_checkpoint_support,
        )
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import uses_vllm030_device_dp_metadata, vllm030_dp_metadata_upload
        from .lower_operator_graph import _transfer_spec

        for name, program in self.pools.items():
            pool = program.pool
            hardware = hardware_by_id[pool.hardware_id]
            if self.model.kimi_k3_semantics is not None:
                yield f"{name}.checkpoint", partial(require_k3_checkpoint_support, hardware, self.model)
            if pool.scale_out is not None:
                yield f"{name}.scale_out", partial(self._check_network_endpoints, pool, hardware)
            if self.deployment.scale_up is not None or hardware.reference_scale_up is not None or (
                    "direct_peer_mesh" in hardware.interconnect):
                yield f"{name}.scale_up", partial(self.deployment.local_network, pool, hardware)
            if hardware.is_specification_projection and hardware.kernel_memory_model == "roofline":
                if self.model.attention_layout == "standard_gqa":
                    yield f"{name}.arithmetic", partial(hardware.dense_tensor_role_for_dtype, self.model.compute_dtype)
                # Softmax requires scalar arithmetic, exponentials and reciprocals
                # even at one query row. It is independent of the host and matrix rates.
                if method == "operator_roofline" and any(role == "attention" for _, _, role in program.operations):
                    yield f"{name}.attention.softmax", partial(
                        hardware.require_roofline_services, "compute_fma", "compute_sfu")
            # Block-scaled linear projections quantize activations before the
            # product. KV and embedding storage do not require FP8 arithmetic.
            projection = next((item.value for group in program.operations.values()
                for local in group for item in local.inputs
                if item.value.kind == "parameter" and item.value.dtype == "fp8"
                and item.value.axes == ("output", "input")), None)
            if projection is not None:
                yield f"{name}.{projection.name}", partial(hardware.dense_tensor_role_for_dtype, "fp8")
            if (model_execution_version == "vllm_0_27_1" and pool.parallel_plan.config.tensor_parallel_size == 1
                    and any(role == "embedding" for _, _, role in program.operations)):
                yield f"{name}.embedding", partial(hardware.require_source_contract, "vllm_0_27_1_symbolic_embedding")
            if (is_qwen3_moe_dp_sp_source_scope(pool, self.model)
                    and uses_vllm030_device_dp_metadata(gqa_eager_source(pool.hardware_id))):
                # The upload and blocking reads use the same per-device DMA
                # service. Its binding depends on the method, not token counts.
                _, upload = vllm030_dp_metadata_upload(pool, pool.ranks[0])
                selected = identify_kernel(_transfer_spec(upload, pool.hardware_id), hardware)
                owner = f"{name}:{upload.node_id}"
                yield owner, partial(require_binding, selected, hardware, method, location=owner)

    def decoder_source_checks(self, hardware_by_id, *, launch_strategy, profiles=None):
        """Bind unconditional decoder operations after compiling the source workspace."""
        from functools import partial
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_launch_selection import require_gemm_launch_source
        from .lower_operator_graph import k3_expert_source_contract, require_glm_bf16_prefix, supports_grouped_bf16_math

        for name, program in self.pools.items():
            pool = program.pool
            hardware = hardware_by_id[pool.hardware_id]
            if (launch_strategy == "observed" and self.model.kimi_k3_semantics is not None
                    and any(role == "in_proj_qkvgfab" for _, _, role in program.operations)):
                # Both methods need the packed projection's observed launch.
                # Its actual row count and shard key belong to step lowering.
                yield f"{name}.in_proj_qkvgfab", partial(require_gemm_launch_source, pool.hardware_id)
            if (self.model.kimi_k3_semantics is not None and hardware.projects_kimi_k3
                    and launch_strategy == "heuristic"):
                # No native provider is selected for a whole-device projection.
                # The live logical calls still require Roofline model bindings.
                yield f"{name}.arithmetic", partial(hardware.dense_tensor_role_for_dtype, self.model.compute_dtype)
                if not hardware.is_aggregate_gpu_projection:
                    yield f"{name}.KDA", partial(hardware.require_roofline_services,
                        "compute_fma", "compute_sfu", "compute_alu")
                    if self.model.is_kimi_k31_pro:
                        yield f"{name}.indexer", partial(hardware.dense_tensor_role_for_dtype, "fp8")
                continue
            if (self.model.kimi_k3_semantics is not None and profiles is not None and name in profiles
                    and "kda" in self.model.kimi_k3_semantics.layer_attention_types):
                # The startup profile has actual per-replica row boundaries.
                # A later batch may take a different branch at step binding.
                from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import KimiK3KDAPrefill
                lengths = profiles[name]["prefill_lengths_per_replica"]
                phase = KimiK3KDAPrefill.source_phase(len(lengths), initial_flags=False)
                yield f"{name}.capacity.KDA[{sum(lengths)} query rows]", partial(
                    hardware.require_source_contract, "vllm_0_30_kimi_k3_triton_" + phase)
            if self.model.kimi_k3_semantics is not None and program.expert_layers:
                yield f"{name}.shared.SiTU", partial(
                    hardware.require_source_contract, "vllm_0_30_kimi_k3_ordinary_mlp")
                yield f"{name}.router", partial(
                    hardware.require_source_contract, "vllm_0_30_kimi_k3_native_marlin_moe")
                yield f"{name}.experts.MXFP4", partial(
                    hardware.require_source_contract, k3_expert_source_contract(
                        pool.parallel_plan.config.expert_parallel_size, launch_strategy))
            if self.model.model_type == "glm_moe_dsa" and self.model.weight_dtype == "bf16":
                if worker_role_operator_group(pool.role) != "ffn":
                    yield f"{name}.attention", partial(require_glm_bf16_prefix, hardware, launch_strategy)
                if (pool.parallel_plan.config.enable_expert_parallel and program.tensor_sources
                        and not supports_grouped_bf16_math(hardware, launch_strategy)):
                    yield f"{name}.experts.BF16", partial(
                        hardware.require_source_contract, "symbolic_grouped_routed_experts")

    def validate_device_bindings(self, hardware_by_id, method, runtime, *, launch_strategy):
        if method in ("two_step", "impl_aware_roofline", "operator_roofline"):
            version = runtime.model_execution_version if runtime is not None else None
            for _, check in self.device_binding_checks(hardware_by_id, method, model_execution_version=version):
                check()
            for _, check in self.decoder_source_checks(hardware_by_id, launch_strategy=launch_strategy):
                check()

    def validate_runtime(self, runtime):
        """Check source-specific inputs separately from rank geometry."""
        from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import (
            DSparkFirstProposalInputs, KIMI_HYBRID_FORWARD_SOURCES, RuntimeInputs, V32PaddedMTPInputs,
        )
        from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import kimi_k3_runtime_source_gap

        if not isinstance(runtime, RuntimeInputs):
            raise TypeError("emission source requires RuntimeInputs")
        for _, check, args in self.expert_weight_checks():
            check(*args)
        for name, program in self.pools.items():
            local = runtime.for_pool(name)
            source = local.symbolic_forward_source
            config = program.pool.parallel_plan.config
            inputs = local.model_source_inputs
            if (source is None and local.serving_framework == "vllm"
                    and local.target_sampling_source is not None and self.model.attention_layout == "standard_gqa"):
                raise ValueError(f"{name}: GQA sampling requires a bound symbolic_forward_source")
            if isinstance(inputs, DSparkFirstProposalInputs):
                inputs.draft_model.symbolic_model_graph.target_bindings(self.logical)
            if source in KIMI_HYBRID_FORWARD_SOURCES:
                gap = kimi_k3_runtime_source_gap(program.pool, self.model, local)
                if gap is not None:
                    raise NotImplementedError(f"{name}: K3 standard source: {gap}")
            if source != "vllm_0_30_v32_fp8_sync_explicit_allreduce":
                continue
            if config.context_parallel_size > 1 and not config.independent_expert_axis:
                from astermind.engine.compute.uni3sim.src.serving.workload.model_config import glm_fp8_dp_expert_limitation
                limitation = glm_fp8_dp_expert_limitation(self.model, config.tensor_parallel_size,
                    config.data_parallel_size * config.context_parallel_size, config.expert_parallel_size)
                if limitation:
                    raise NotImplementedError(f"{name}: {limitation}")
            if (isinstance(inputs, V32PaddedMTPInputs) or local.mtp_draft_sampling_source is not None):
                if (local.target_sampling_source != "vllm_0_30_rejection_raw_logits_bf16"
                        or local.mtp_draft_sampling_source != "vllm_0_30_legacy_full_logits_greedy"
                        or not isinstance(inputs, V32PaddedMTPInputs)
                            and local.glm_target_num_speculative_tokens == 0):
                    raise ValueError(f"{name}: FP8 MTP needs draft proposals, sampling and rejection inputs")
            elif (config.enable_expert_parallel and config.is_rank_local
                    and not local.glm_rank_local_cutlass_experts):
                raise NotImplementedError(f"{name}: rank-local EP requires a declared FP8 expert program")

    def with_native_pools(self, pools):
        """Attach Scheduler receipts without changing any rank, rule or instruction."""
        original = self.deployment.worker_pools
        if pools.keys() != original.keys():
            raise ValueError("native pool set differs from the compiled program")
        if all(pool is original[name] for name, pool in pools.items()):
            return self
        for name, pool in pools.items():
            if pool != replace(original[name], kv_cache=pool.kv_cache, kv_transfer_layout=pool.kv_transfer_layout):
                raise ValueError(f"{name}: native cache receipt changed physical placement")
        deployment = replace(self.deployment, worker_pools=pools)
        programs = {name: replace(self.pools[name], pool=pool, tensor_sources=tuple(
            (dp, ep, replace(local, kv_cache=pool.kv_cache, kv_transfer_layout=pool.kv_transfer_layout))
            for dp, ep, local in self.pools[name].tensor_sources)) for name, pool in pools.items()}
        return replace(self, deployment=deployment, pools=MappingProxyType(programs),
                       distributed=replace(self.distributed, deployment=deployment))

    def bind_logical(self, schedule):
        if schedule.is_transfer_only:
            return None
        q = tuple(r.scheduled_tokens for r in schedule.requests)
        kv = tuple(r.computed_tokens + r.scheduled_tokens for r in schedule.requests)
        phases = tuple(r.phase for r in schedule.requests)
        if self.model.num_experts:
            # The route provider needs the actual invocation and schedule digest.
            return self.logical.sequences(q, kv, phases)
        binding = self.logical.bind(q_lens=q, kv_lens=kv, phases=phases,
            sample_rows=tuple(end - 1 for end in accumulate(q)),
            write_rows=tuple(range(sum(q))), routes={})
        # These physical source calls consume the sampled row on each request.
        # Check their conditions on hits as well as on the first invocation.
        for op in self.projection_inputs:
            if op.condition != "always" and not binding.enabled(op):
                raise ValueError(f"{op.name}: disabled projection in the active source branch")
            if binding.inputs(op) != op.inputs:
                raise ValueError(f"{op.name}: bound operands differ from the compiled projection")
        return binding

    def bind_step(self, schedule, *, runtime_inputs, kv_cache_events, devices,
                  source_program_cache, trace_observer, hbm_kv_slots):
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import SourceProgramCache
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _check_source_inputs, build_step_operator_graph, source_placement_scope

        if schedule.is_transfer_only:
            return self.bind_transfers(schedule, runtime_inputs, kv_cache_events)
        _check_source_inputs(self.deployment, runtime_inputs, devices)
        program = self.pools[schedule.pool_name]
        if source_program_cache is not None:
            if not isinstance(source_program_cache, SourceProgramCache):
                raise TypeError("source program cache must belong to the current run")
            if source_program_cache.hbm_slot_input != (hbm_kv_slots is not None):
                raise ValueError("HBM slots disagree with the declared source inputs")
        decoders = None if source_program_cache is None else source_program_cache.decoders
        with source_placement_scope(self, self.bind_logical(schedule), decoders):
            return build_step_operator_graph(schedule, self.model, self.deployment,
                kv_cache_events=kv_cache_events,
                runtime_inputs=runtime_inputs, devices=devices, trace_observer=trace_observer,
                hbm_kv_slots=hbm_kv_slots, source_program_cache=source_program_cache,
                pool_program=program)

    def bind_transfers(self, schedule, runtime, events):
        """DMA-only steps have no model frame, sampling, or activation allocations."""
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _check_source_inputs
        _check_source_inputs(self.deployment, runtime, None)
        if not schedule.is_transfer_only:
            raise ValueError("a compute step requires its model inputs")
        pool = self.pools[schedule.pool_name].pool
        intents = tuple(event for event in events
                        if event.action in (KVCacheAction.LOAD, KVCacheAction.STORE))
        if (not intents or any(event.action not in (
                KVCacheAction.ALLOCATE, KVCacheAction.LOAD,
                KVCacheAction.STORE, KVCacheAction.RELEASE) for event in events)):
            raise ValueError("transfer-only step requires native load/store and capacity events")
        attributes = host_kv_transfer_batch(intents, pool=pool, model=self.model,
            cache_dtype=runtime.attention_cache_dtype,
            include_draft=runtime.glm_pool_has_draft(pool.role), scheduled_request_ids=set())
        return StepOperatorGraph(OperatorNode(
            (f"{schedule.step_id}:kv-offload:{entry['ready_event']}"
             + (f":tp-rank-{rank}" if len(pool.ranks) > 1 else "")),
            OperatorType.KV_OFFLOAD, pool.name, {}, rank=rank, attributes=entry)
            for rank in pool.ranks for entry in attributes[rank])


def compile_operator_program(model, deployment, *, distributed=None):
    """Compile placement without a warmup batch, request history or predictor."""
    validate_named_target_identity(model)
    if not isinstance(deployment, (DeploymentPlan, SourceDeployment)):
        raise TypeError("kernel program requires a DeploymentPlan")
    if model.model_id is None and model.config_sha256 != model.source_config_sha256:
        raise ValueError("model configuration digest disagrees with its source identity")
    for pool in deployment.worker_pools.values():
        if pool.role.endswith("ffn") and pool.kv_cache is not None:
            raise ValueError(f"{pool.name}: FFN ranks cannot own an Attention KV cache")
    if distributed is None:
        distributed = distribute_model_graph(model.symbolic_model_graph, deployment, model=model,
                                      policies=deployment_policies(deployment))
    elif not isinstance(distributed, DistributedModelGraph) or distributed.logical is not model.symbolic_model_graph:
        raise ValueError("distribution must use the model's original logical graph")
    operations, layouts, lanes = _compile_placements(distributed, deployment, model)
    pools = {name: compile_pool_program(model, pool, layouts=layouts[name], operations=operations[name])
             for name, pool in deployment.worker_pools.items()}
    projections = () if model.num_experts else tuple(op for op in distributed.logical.ops
        if op.role in ("embedding", "qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head"))
    return CompiledOperatorProgram(model, deployment, MappingProxyType(pools), distributed, MappingProxyType(lanes), projections)
