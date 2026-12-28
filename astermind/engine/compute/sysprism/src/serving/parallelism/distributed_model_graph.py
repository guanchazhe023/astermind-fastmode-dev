"""Partition a versioned logical forward once, independently of step shapes."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import prod
from types import MappingProxyType
from typing import Mapping

from astermind.engine.compute.sysprism.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.sysprism.src.kernel.kernel_spec import DTYPE_BYTES
from astermind.engine.compute.sysprism.src.serving.deployment.af_disagg import activation_rank_pairs, reciprocal_activation_routes
from astermind.engine.compute.sysprism.src.serving.deployment.deployment_config import worker_role_operator_group, worker_role_phase
from astermind.engine.compute.sysprism.src.serving.deployment.deployment_plan import (
    SourceDeployment, DeploymentPlan, deployment_plan_manifest, pd_kv_transfer_rank_pairs,
)
from astermind.engine.compute.sysprism.src.serving.workload.symbolic_model_graph import SymbolicModelGraph, LogicalOp, LogicalValue
from .pp import v41_shared_pipeline_role
from .ep import dispatch_dimension, independent_reductions, local_expert_counts
from .sharding import ShardingRule, ffn_ops, parse_sharding, rules_for_role
from .tp import (mlp_tensor_degrees, separate_sequence_backbone, source_model_sequence_parallel,
                 source_moe_sequence_parallel)
from .tensor_layout import RankLayout, TensorShard, ValueLayout, rank_layouts, tensor_view


__all__ = ["DistributedModelGraph", "Placement", "Transfer", "RankShard", "ShardingRule",
           "parse_sharding", "rules_for_role", "deployment_policies", "distribute_model_graph"]


def deployment_policies(deployment):
    return MappingProxyType({name: pool.sharding for name, pool in deployment.worker_pools.items()})


@dataclass(frozen=True, slots=True)
class Placement:
    pool_name: str
    op: LogicalOp
    stage: int
    ranks: tuple[int, ...]
    split: str
    inputs: tuple[ValueLayout, ...]
    outputs: tuple[ValueLayout, ...]
    output_layout: str
    rule_indices: tuple[int, ...]
    # Decode attention consumes gathered heads over each local key interval.
    decode_inputs: tuple[ValueLayout, ...]
    decode_outputs: tuple[ValueLayout, ...]
    # The activation restored once for this complete, ordered PCP region.
    # Head/weight shards are orthogonal to the query row domain.
    context_input: LogicalValue | None = None


@dataclass(frozen=True, slots=True)
class RankShard:
    placement: Placement
    rank: RankLayout
    inputs: tuple[TensorShard, ...]
    outputs: tuple[TensorShard, ...]

    @property
    def decode_inputs(self):
        return tuple(v.for_rank(self.rank) for v in self.placement.decode_inputs)

    @property
    def decode_outputs(self):
        return tuple(v.for_rank(self.rank) for v in self.placement.decode_outputs)


@dataclass(frozen=True, slots=True)
class Transfer:
    source_pool: str
    destination_pool: str
    producer: str
    consumer: str
    operation: str
    dimension: str
    groups: tuple[tuple[int, ...], ...]
    payload: ValueLayout
    timing: str
    reduction: str | None = None
    phase: str = "all"
    skip_single_row_restore: bool = False

    @property
    def value(self):
        return self.payload.value

    def payload_bytes(self, rank: RankLayout, shape):
        """Rank input bytes (P2P send bytes), before topology expansion.

        For a variable collective pass this participant's bound shape, including
        actual execution padding. Reduce-scatter input contains the gathered rows.
        A flat PP receive all-gather is conditional and has zero bytes when
        the corresponding send carries the complete tensor.
        """
        if rank.pool_name != self.source_pool or not any(
                rank.physical_rank in (members[:1] if self.operation == "send_recv" else members)
                for members in self.groups):
            raise ValueError("payload requires a participating source rank")
        if self.value.dtype not in DTYPE_BYTES:
            raise ValueError(f"{self.value.name}: no physical payload size for {self.value.dtype}")
        shard = self.payload.for_rank(rank)
        if self.payload.layout == "flat":
            _, length, gather = shard.pipeline_slice(shape)
            if self.operation == "all_gather" and not gather:
                return 0
        else:
            length = prod(shard.bind(shape))
            if self.skip_single_row_restore and shape[0] == 1:
                # The source compares the unpadded positions with the shard
                # length. One live row does not invoke the TP restore.
                return 0
        return length * DTYPE_BYTES[self.value.dtype]


@dataclass(frozen=True, slots=True)
class RoutedWork:
    """One physical participant, retaining each source's actual expert counts."""
    rank: int
    owned_experts: tuple[int, ...]
    sources: tuple[int, ...]
    tokens_per_expert: tuple[int, ...]
    _counts: Mapping[int, tuple[int, ...]] = field(repr=False)

    @property
    def by_source(self):
        # A dense [destination, source, expert] array is cubic when EP=E.
        # Keep one source matrix and materialize only an inspected rank.
        return tuple((src, local_expert_counts(self._counts[src], self.owned_experts))
                     for src in self.sources)


@dataclass(frozen=True, slots=True)
class DistributedModelGraph:
    logical: SymbolicModelGraph
    deployment: DeploymentPlan | SourceDeployment
    placements: tuple[Placement, ...]
    transfers: tuple[Transfer, ...]
    _model: object = field(repr=False)
    _ranks: Mapping = field(repr=False)
    _by_name: Mapping = field(repr=False)
    _by_role: Mapping = field(repr=False)
    _edges: Mapping = field(repr=False)

    def placement(self, pool_name, op_name):
        return self._by_name[pool_name, op_name]

    def placements_for(self, pool_name, layer, role):
        if pool_name not in self.deployment.worker_pools:
            raise KeyError(pool_name)
        key = pool_name, layer, role
        return self._by_role[key] if key in self._by_role else ()

    def rank_layout(self, pool_name, physical_rank):
        if type(physical_rank) is not int or (pool_name, physical_rank) not in self._ranks:
            raise ValueError(f"{pool_name}: unknown physical rank {physical_rank!r}")
        return self._ranks[pool_name, physical_rank]

    def rank_shard(self, pool_name, op_name, physical_rank):
        placement = self.placement(pool_name, op_name)
        rank = self.rank_layout(pool_name, physical_rank)
        if rank.coordinates.pipeline != placement.stage:
            raise ValueError(f"{pool_name}: rank {physical_rank} does not own {op_name}")
        return RankShard(placement, rank, tuple(v.for_rank(rank) for v in placement.inputs),
                         tuple(v.for_rank(rank) for v in placement.outputs))

    def transfers_for(self, pool_name, op_name):
        self.placement(pool_name, op_name)
        key = pool_name, op_name
        return self._edges[key] if key in self._edges else ()

    def transfer_config(self, transfer, group):
        """Communication profile for one ordered physical group at compile time."""
        if group not in transfer.groups:
            raise ValueError("transfer group does not match the physical plan")
        pool = self.deployment.worker_pools[transfer.source_pool]
        if transfer.dimension == "activation":
            route = self._route(pool.name, transfer.destination_pool, "activation")
            return self.deployment.route_for_pair(route, *group)
        if transfer.dimension == "pipeline":
            src, dst = group
            src_rank = self.rank_layout(pool.name, src)
            dst_rank = self.rank_layout(pool.name, dst)
            if dst not in src_rank.groups["pipeline"]:
                raise ValueError("pipeline ranks must share a lane")
            return pool.pipeline_p2p_for(src_rank.coordinates.pipeline, dst_rank.coordinates.pipeline,
                                         source_rank=src)
        return pool.collective_for(transfer.operation, participants=group)

    def validate_causal_context(self):
        """Check the complete ordered-row region, including all physical lanes."""
        if not _ordered_context(self._model, self.logical):
            return
        for name, pool in self.deployment.worker_pools.items():
            if pool.parallel_plan.config.context_parallel_size == 1:
                continue
            groups = _group_index(pool)
            expected = []
            ordered = None
            for place in self.placements:
                if place.pool_name != name:
                    continue
                op = place.op
                entry = op.role in _CONTEXT_ENTRIES
                if entry:
                    ordered = self.logical.value(op.inputs[0])
                if place.context_input is not ordered:
                    raise ValueError(f"{op.name}: inconsistent ordered context input")
                if (entry or op.role == "select") and worker_role_phase(pool.role) in ("colocated", "prefill"):
                    payload = place.inputs[0]
                    producer = self.logical.producer(payload.value.name)
                    if producer is None or payload.layout != "replicated":
                        raise ValueError(f"{op.name}: missing context activation producer")
                    expected.append(Transfer(name, name, producer.name, op.name, "all_gather", "context",
                        groups[place.stage, "context"], payload, "before", phase="prefill"))
                if op.role in ("o_proj", "engram"):
                    ordered = None
            actual = [edge for edge in self.transfers if edge.source_pool == name and edge.dimension == "context"]
            if actual != expected:
                raise ValueError(f"{name}: missing or changed causal context exchange")

    def validate_transfers(self, actual):
        """Check complete communication, including order and all empty lanes."""
        actual = tuple(actual)
        for index, required in enumerate(self.transfers):
            if index >= len(actual) or actual[index] != required:
                raise ValueError(f"missing or changed {required.operation} for {required.value.name} "
                                 f"{required.producer}→{required.consumer} at transfer {index}")
        if len(actual) != len(self.transfers):
            raise ValueError("unexpected extra communication")

    def _route(self, source_pool, destination_pool, payload):
        routes = tuple(r for r in self.deployment.routes if r.source_pool == source_pool
                       and r.destination_pool == destination_pool and r.payload == payload)
        if len(routes) != 1:
            raise ValueError(f"expected one {payload} route {source_pool}→{destination_pool}")
        return routes[0]

    def kv_rank_pairs(self, source_pool, destination_pool, *,
                      source_data_parallel_rank=None, destination_data_parallel_rank=None):
        route = self._route(source_pool, destination_pool, "kv")
        pools = self.deployment.worker_pools
        return pd_kv_transfer_rank_pairs(pools[source_pool], pools[destination_pool],
            self._model.num_key_value_heads, attention_layout=self._model.attention_layout,
            source_data_parallel_rank=source_data_parallel_rank,
            destination_data_parallel_rank=destination_data_parallel_rank,
            kv_transport_scope=route.kv_transport_scope)

    def rank_pairs(self, source_pool, destination_pool, *, layer=None,
                   source_data_parallel_rank=None, destination_data_parallel_rank=None):
        if layer is None:
            return tuple((p.source_rank, p.destination_rank) for p in self.kv_rank_pairs(
                source_pool, destination_pool, source_data_parallel_rank=source_data_parallel_rank,
                destination_data_parallel_rank=destination_data_parallel_rank))
        self._route(source_pool, destination_pool, "activation")
        pools = self.deployment.worker_pools
        src, dst = pools[source_pool], pools[destination_pool]
        pairs = activation_rank_pairs(src, dst, layer)
        if source_data_parallel_rank is None and destination_data_parallel_rank is None:
            return pairs
        if (source_data_parallel_rank != destination_data_parallel_rank
                or type(destination_data_parallel_rank) is not int):
            raise ValueError("AF requires the same explicit DP replica on both endpoints")
        ranks = set(src.request_ranks(source_data_parallel_rank))
        return tuple((a, b) for a, b in pairs if a in ranks)

    def routed_work(self, pool_name, layer, rows_by_source):
        """Bind physical dispatch rows, including empty contributors and padded work.

        A source is a rank before dispatch. Replicated inputs must agree. Each
        tuple of top-k indices is one row, not an averaged expert load.
        """
        pool = self.deployment.worker_pools[pool_name]
        if not self._model.layer_uses_moe(layer) or worker_role_operator_group(pool.role) == "attention":
            raise ValueError(f"{pool_name}: no routed experts in layer {layer}")
        stage = pool.parallel_plan.layer_to_pipeline_stage[layer]
        ranks = pool.physical_ranks_for_pipeline_stage(stage)
        if (not isinstance(rows_by_source, Mapping) or set(rows_by_source) != set(ranks)
                or any(type(r) is not int for r in rows_by_source)):
            raise ValueError("routing requires every physical source in this stage")
        totals = {}
        for r in ranks:
            counts = [0] * self._model.num_experts
            for row in rows_by_source[r]:
                if (len(row) != self._model.num_experts_per_tok or len(set(row)) != len(row)
                        or any(type(i) is not int or not 0 <= i < len(counts) for i in row)):
                    raise ValueError(f"invalid top-k route at source {r}")
                for i in row:
                    counts[i] += 1
            totals[r] = tuple(counts)
        dim = dispatch_dimension(pool.parallel_plan.config, model=self._model)
        counts_by_rank = MappingProxyType(totals)
        group_totals = {}
        work = []
        for r in ranks:
            rank = self.rank_layout(pool_name, r)
            sources = rank.groups[dim] if dim else (r,)
            if dim != "expert":
                axes = independent_reductions() if pool.parallel_plan.config.independent_expert_axis else ("tensor",)
                for axis in axes:
                    if any(rows_by_source[peer] != rows_by_source[r] for peer in rank.groups[axis]):
                        raise ValueError("replicated expert sources disagree on routing")
            if sources not in group_totals:
                group_totals[sources] = (totals[r] if len(sources) == 1 else
                    tuple(map(sum, zip(*(totals[src] for src in sources), strict=True))))
            work.append(RoutedWork(r, rank.expert_ids, sources,
                        local_expert_counts(group_totals[sources], rank.expert_ids), counts_by_rank))
        return tuple(work)

    def manifest(self):
        """A receipt derived from immutable views. No dynamic state or times."""
        if not isinstance(self.deployment, DeploymentPlan):
            raise TypeError("a physical fabric manifest requires the deployed communication protocols")
        def view(v):
            return dict(value=v.value.name, dtype=v.value.dtype, shape=list(v.value.shape), axes=list(v.value.axes),
                        layout=v.layout, axis=v.axis, degree=v.degree, dimension=v.dimension,
                        components=list(map(list, v.components)), expert_axis=v.expert_axis,
                        padded_extent=v.padded_extent, alias_of=v.value.alias_of,
                        kind=v.value.kind, group_size=v.value.group_size,
                        **({"refined_block": v.refined_block} if v.refined_block is not None else {}))

        # Preserve the actual lane-specific fabric for mixed-node stages.
        fabrics = {}
        for t in self.transfers:
            for group in t.groups:
                key = t.source_pool, t.destination_pool, t.dimension, t.operation, group
                if key not in fabrics:
                    config = self.transfer_config(t, group)
                    fabrics[key] = dict(source_pool=t.source_pool, destination_pool=t.destination_pool,
                        dimension=t.dimension, operation=t.operation, group=list(group), link=config.link,
                        resource_id=config.resource_id, backend=config.backend, algorithm=config.algorithm,
                        topology=config.topology, backend_config_sha256=config.backend_config_sha256,
                        **(dict(infiniband_endpoint_path=config.infiniband_endpoint_path)
                           if t.dimension == "pipeline" else {}))
        def rule_sources(p):
            rules = self.deployment.worker_pools[p.pool_name].sharding
            return {field: [i for i in p.rule_indices if getattr(rules[i], field) is not None]
                    for field in ("split", "output")}

        return dict(deployment=deployment_plan_manifest(self.deployment), fabrics=list(fabrics.values()),
            ranks=[dict(pool=r.pool_name, rank=r.physical_rank, coordinates=r.coordinates._asdict(),
                layer_range=list(r.layer_range), groups={k: list(v) for k, v in r.groups.items()},
                expert_ids=list(r.expert_ids), expert_layers=list(r.expert_layers), shared_experts=r.shared_experts,
                expert_tensor_lane=r.expert_tensor_lane, expert_tensor_degree=r.expert_tensor_degree,
                kv_head_range=None if r.kv_head_range is None else list(r.kv_head_range),
                query_head_range=None if r.query_head_range is None else list(r.query_head_range))
                for r in self._ranks.values()],
            placements=[dict(pool=p.pool_name, op=p.op.name, layer=p.op.layer, role=p.op.role,
                stage=p.stage, ranks=list(p.ranks), split=p.split, inputs=list(map(view, p.inputs)),
                outputs=list(map(view, p.outputs)), output_layout=p.output_layout, rules=list(p.rule_indices),
                explicit_rules=rule_sources(p),
                **({"context_input": p.context_input.name} if p.context_input is not None else {}),
                condition=p.op.condition, variant=p.op.variant, ratio=p.op.ratio,
                **(dict(decode_inputs=list(map(view, p.decode_inputs)), decode_outputs=list(map(view, p.decode_outputs)))
                   if p.inputs != p.decode_inputs or p.outputs != p.decode_outputs else {}))
                for p in self.placements],
            transfers=[dict(source_pool=t.source_pool, destination_pool=t.destination_pool,
                producer=t.producer, consumer=t.consumer, dimension=t.dimension, operation=t.operation,
                groups=list(map(list, t.groups)), payload=view(t.payload), phase=t.phase,
                timing=t.timing, reduction=t.reduction,
                **({"skip_single_row_restore": True} if t.skip_single_row_restore else {}))
                for t in self.transfers])


_COLUMN = frozenset(("qkv_proj", "q_b_proj", "kv_b_proj", "gate_up_proj", "lm_head", "o_a_proj",
                     "in_proj_qkvgfab", "f_b_proj", "g_proj"))
_ROW = frozenset(("o_proj", "down_proj"))
_LINEAR = _COLUMN | _ROW | frozenset(("q_a_proj", "kv_a_proj_with_mqa", "indexer_wq_b", "indexer_wk",
    "indexer_weights_proj", "router", "eh_proj", "e_proj", "h_proj", "main_proj", "markov", "confidence",
    "routed_expert_down_proj", "routed_expert_up_proj"))
_HEAD_LOCAL = frozenset(("attention", "rope", "recurrence", "convolution", "gate", "activation"))


def _rule_values(pool, op, rules, matched, *, sequence_mlp):
    explicit = {}
    indices = []
    for i, rule in enumerate(rules):
        if not rule.matches(op):
            continue
        indices.append(i)
        matched.add(i)
        for key, value in (("split", rule.split), ("output", rule.output)):
            if value is None:
                continue
            if key in explicit and explicit[key][0] != value:
                raise ValueError(f"{pool.name}: conflicting sharding[{explicit[key][1]}] and sharding[{i}] "
                                 f"for {op.role} layer {op.layer} {key}")
            explicit[key] = (value, i)
    if "split" in explicit and op.role not in _LINEAR:
        raise ValueError(f"{pool.name}: sharding[{explicit['split'][1]}] {op.role} layer {op.layer} "
                         "has no linear input/output split")
    split = ("input" if op.role in _ROW else "output" if op.role in _COLUMN else
             "experts" if op.role == "experts" else "replicated")
    if sequence_mlp:
        split = "replicated"
    if "split" in explicit:
        split = explicit["split"][0]
    if op.role == "o_a_proj" and split == "input":
        raise ValueError(f"{pool.name}: {op.name} grouped projection requires whole input groups")
    if "output" in explicit and len(op.outputs) != 1:
        raise ValueError(f"{pool.name}: sharding.output is ambiguous on {op.name} with multiple results")
    output = explicit["output"][0] if "output" in explicit else None
    if output == "sequence" and pool.parallel_plan.config.sequence_parallel_size == 1:
        raise ValueError(f"{pool.name}: {op.name} sequence output requires SP > 1")
    return split, output, tuple(indices)


def _sequence(value, config):
    if not value.shape or value.shape[0] != "T":
        raise ValueError(f"{value.name}: SP requires a token axis")
    return ValueLayout(value, "sequence", 0, config.sequence_parallel_size, "sequence")


def _dispatch_rows(value, config):
    """The internal split covers the entire TP group even with a smaller SP subgroup."""
    if config.sequence_parallel_size == config.tensor_parallel_size:
        return _sequence(value, config)
    return ValueLayout(value, "sequence", 0, config.tensor_parallel_size, "tensor")


def _feature_axis(value):
    if not value.shape:
        raise ValueError(f"{value.name}: tensor split requires an axis")
    for index, axis in enumerate(value.axes):
        if axis in ("heads", "query_heads", "kv_heads", "group", "groups", "streams_heads", "kda_heads"):
            return index
    return len(value.shape) - 1


def _latent_sequence_backbone(config, model):
    # A DP replica can own an explicit sequence layout even
    # when the source's internal model SP is disabled (e.g. under PP).
    if model.attention_layout == "standard_gqa" or config.sequence_parallel_size == 1:
        return False
    if model.attention_layout == "dsa_mla" and (model.weight_dtype == "bf16"
            or model.weight_dtype == "fp8" and (config.context_parallel_size > 1
                or config.data_parallel_size > 1 and not config.enable_expert_parallel)):
        return separate_sequence_backbone(config)
    hybrid = model.attention_layout == "hybrid_kda_mla"
    return (config.single_tensor_group_per_stage or config.context_parallel_size > 1 and (
                hybrid or model.attention_layout in ("mla", "dsv4_sparse_mla"))
            or (config.independent_expert_axis or (hybrid or model.attention_layout in ("mla", "dsv4_sparse_mla"))
                and not source_moe_sequence_parallel(model, config))
            and config.context_parallel_size == 1)


def _shared_sequence_backbone(config, model):
    """The source can split hidden rows over TP even without explicit SP."""
    return (config.data_parallel_size > 1
            and (config.context_parallel_size == 1 or model.attention_layout == "dsa_mla")
            and source_model_sequence_parallel(config,
                moe_sequence_parallel=source_moe_sequence_parallel(model, config)))


def _place(pool, model, op, inputs, stage, stage_ranks, rules, matched, previous, consumers):
    config = pool.parallel_plan.config
    tp, sp = config.tensor_parallel_size, config.sequence_parallel_size
    role = op.role
    # A proper SP subgroup repeats the same rows across TP. Restore those
    # rows before splitting them into distinct chunks for the expert group.
    dispatch_tp = dispatch_dimension(config, model=model) == "expert" and tp > 1
    dispatch_sp = dispatch_tp and sp == tp
    sequence_mlp = False
    if role in ("gate_up_proj", "down_proj") and op.layer is not None:
        internal_sp = dispatch_sp or source_moe_sequence_parallel(model, config)
        dense, shared = mlp_tensor_degrees(model, config, moe_sequence_parallel=internal_sp)
        sequence_mlp = (shared if model.layer_uses_moe(op.layer) else dense) == 1
    split, output, indices = _rule_values(pool, op, rules, matched, sequence_mlp=sequence_mlp)
    if role == "experts" and (op.layer is None or not model.layer_uses_moe(op.layer)):
        raise ValueError(f"{op.name}: routed experts require a MoE layer")
    # A dispatched GQA expert shares the backbone's SP rows. A local
    # fused expert consumes the restored tensor at the router instead.
    routed_sequence = dispatch_sp or model.attention_layout != "standard_gqa"
    sequence = (sp > 1 and split == "replicated" and (
        sequence_mlp or role == "residual"
        # Latent Q/KV normalization follows the replicated input projection.
        # Splitting its rows here loses keys before the PCP gather.
        or role == "norm" and (model.attention_layout == "standard_gqa"
                               or op.outputs[0].axes == ("query", "hidden"))
        or routed_sequence and role in ("router", "topk", "combine")))

    # A TP expert consumes the same ordered rows as its gate and shared
    # branch. Restore the normalized input once before their fan-out, just
    # as for a fused Q/KV projection. Head and latent norms stay with the
    # attention program. DP/EP providers own their internal row split.
    if _latent_sequence_backbone(config, model):
        sequence = (role in ("norm", "residual", "attention_residual", "hc_pre", "hc_post", "hc_head", "capture")
                    and (role != "norm" or op.outputs[0].axes == ("query", "hidden")))
        # Routing owns disjoint rows across TP. Replicated dense/shared
        # weights consume those same rows. A TP-sharded MLP still needs
        # its own full input, independently of the router.
        if dispatch_sp and model.attention_layout in ("mla", "hybrid_kda_mla", "dsv4_sparse_mla"):
            sequence |= sequence_mlp or role in (
                "router", "topk", "combine", "routed_expert_down_proj", "routed_expert_up_proj")
            if role in ("norm", "activation") and inputs[0].name in previous:
                sequence |= previous[inputs[0].name].layout == "sequence"

    # Shared DP experts can carry row shards between layers. Ordinary
    # MLA starts that split at the first MoE attention output. Its dense
    # prefix and the input of that first attention still have all rows.
    internal_rows = _shared_sequence_backbone(config, model)
    if internal_rows:
        if role == "o_proj" and split == "input" and output is None and (
                model.attention_layout != "mla" or op.layer is not None and model.layer_uses_moe(op.layer)):
            output = "sequence"
        # With the source's full TP split, activations, residual paths and
        # shared weights consume the same rows as the local router. Engram
        # gathers the lookup heads internally, keeping its hidden rows local.
        upstream_rows = bool(inputs and inputs[0].name in previous and previous[inputs[0].name].layout == "sequence")
        sequence = ((sequence_mlp and split == "replicated")
                    or role in ("residual", "attention_residual", "hc_pre", "hc_post", "capture", "engram",
                                "router", "topk", "combine", "routed_expert_down_proj", "routed_expert_up_proj")
                    or role == "activation" and upstream_rows
                    or role == "norm" and (upstream_rows or op.outputs[0].axes == ("query", "hidden")))
        if model.attention_layout == "mla" and role in ("residual", "norm"):
            # The runner packs the two restores for the last residual
            # addition into one transfer before the final normalization.
            final_add = role == "residual" and any(c.role == "norm" and c.layer is None for c in consumers)
            sequence = upstream_rows and not final_add
        elif model.attention_layout == "hybrid_kda_mla" and role == "norm" and op.layer is None:
            # Attention residuals are combined on local rows, then gathered.
            sequence = False
        elif model.attention_layout == "dsv4_sparse_mla" and op.layer is None and role in ("hc_head", "norm"):
            # A learned head consumes all streams. Delayed mHC without
            # speculative retention gathers the normalized result instead.
            sequence = model.v41_semantics is not None
    elif (dispatch_sp and config.data_parallel_size > 1 and source_moe_sequence_parallel(model, config)
            and (config.context_parallel_size == 1 or model.attention_layout == "dsa_mla")
            and role in ("norm", "residual")):
        sequence = False

    # A partial SP group duplicates rows across TP. Restore that subgroup
    # before the local narrowing used by the dispatcher. The router, its
    # selected IDs and the weighted reduction use the same TP row interval.
    local_dispatch = (dispatch_tp and not dispatch_sp and split in ("replicated", "experts") and (
        role in ("router", "topk", "experts")
        or role == "combine" and op.variant != "add"
        or source_moe_sequence_parallel(model, config) and op.layer is not None
            and model.layer_uses_moe(op.layer)
            and role in ("gate_up_proj", "down_proj", "combine")))

    def view(value, axis, *, projection=role, weight=False, expert=False):
        shared = (role in ("gate_up_proj", "activation", "down_proj") and op.layer is not None
                  and model.layer_uses_moe(op.layer) and (
                      role == "gate_up_proj" and split == "output" or role == "activation"
                      or role == "down_proj" and split == "input"))
        layout = tensor_view(value, config, model, role=projection, axis=axis, parameter=weight,
                             expert=expert, shared=shared)
        if layout.refined_block is not None and not HWSpec.source_contract_supported(
                "vllm_0_30_glm_refined_fp8_experts", pool.hardware_id):
            raise NotImplementedError("refined FP8 routed experts require the H200 Triton source")
        return layout

    def operand(value, index):
        if role in ("convolution", "recurrence") and (
                value.kind in ("parameter", "state") or "heads" in value.axes or "kda_heads" in value.axes):
            # KDA keeps Q/K/V distinct. Each uses the same contiguous
            # head interval as the recurrent matrix, bias and decay.
            axis = _feature_axis(value)
            if (value.axes[axis] not in ("heads", "kda_heads")
                    or value.shape[axis] != inputs[0].shape[_feature_axis(inputs[0])]):
                raise ValueError(f"{value.name}: expected the KDA head axis")
            return view(value, axis, weight=value.kind == "parameter")
        if value.kind == "parameter":
            if role == "experts" and len(value.shape) >= 3:
                if value.shape[0] != model.num_experts:
                    raise ValueError(f"{value.name}: routed expert axis disagrees with model")
                # LogicalOp orders hidden, IDs, gate/up, down. Shape tests alone
                # confuse the two axes when hidden == 2 * intermediate.
                down = index == 3
                intermediate = model.moe_intermediate_size
                hidden = (model.kimi_k3_semantics.routed_expert_hidden_size
                          if model.kimi_k3_semantics is not None else model.hidden_size)
                expected = (hidden, intermediate) if down else (2 * intermediate, hidden)
                if index not in (2, 3) or value.shape[-2:] != expected:
                    raise ValueError(f"{value.name}: invalid routed expert weight axes")
                return view(value, len(value.shape) - (1 if down else 2),
                            projection="down_proj" if down else "gate_up_proj", weight=True, expert=True)
            if role == "embedding" or role == "o_a_proj" and len(value.shape) == 3 and split == "output":
                return view(value, 0, weight=True)
            if role == "attention" and value.axes == ("heads",):
                # Only live query heads come from the checkpoint. FlashMLA
                # padding belongs to the rank-local allocation.
                if value.shape != (model.num_attention_heads,):
                    raise ValueError(f"{value.name}: attention sink must match query heads")
                return view(value, 0, weight=True)
            if role == "gate" and "kda_heads" in value.axes:
                return view(value, value.axes.index("kda_heads"), weight=True)
            if split in ("input", "output") and len(value.shape) >= 2:
                return view(value, len(value.shape) - (1 if split == "input" else 2),
                            projection=role if split == "output" else "", weight=True)
            return ValueLayout(value)
        if (role in ("kv_update", "attention") and "kv_heads" in value.axes
                and model.attention_layout == "standard_gqa"):
            return view(value, value.axes.index("kv_heads"), projection="qkv_proj")
        if role == "o_a_proj" and index == 0 and split == "output":
            return view(value, _feature_axis(value))
        if role == "attention" and index == 0:
            return view(value, _feature_axis(value), projection="")
        if value.name in previous:
            upstream = previous[value.name]
            if (role in _HEAD_LOCAL or role == "kv_update" or role == "norm"
                    and upstream.layout == "sharded" and len(value.shape) >= 3):
                return upstream
        if value.shape and value.shape[0] == "T":
            if internal_rows and role == "engram" and index != 0:
                # Hashes are computed over all input IDs before the SP split.
                return ValueLayout(value)
            if local_dispatch:
                return _dispatch_rows(value, config)
            if sequence or role == "experts" and dispatch_sp:
                return _dispatch_rows(value, config) if internal_rows else _sequence(value, config)
            if index == 0 and (split == "input" or role == "activation"):
                return view(value, _feature_axis(value), projection="")
        if index == 0 and split == "input":
            return view(value, _feature_axis(value), projection="")
        return ValueLayout(value)

    local_inputs = tuple(operand(v, i) for i, v in enumerate(inputs))

    def result(value):
        if role in ("convolution", "recurrence") and value.kind == "state":
            # The logical graph checks identity, axes and dtype of the alias.
            return replace(local_inputs[op.inputs.index(value.alias_of)], value=value)
        if split == "input" or role == "embedding":
            return ValueLayout(value, "partial" if tp > 1 else "replicated")
        if role == "experts":
            return ValueLayout(value, "partial" if config.expert_parallel_size > 1
                               or config.expert_tensor_parallel_size > 1 else "replicated")
        if local_dispatch and value.shape and value.shape[0] == "T":
            return _dispatch_rows(value, config)
        if role == "kv_update" and model.attention_layout == "standard_gqa":
            for axis, label in enumerate(value.axes):
                if label in ("heads", "kv_heads"):
                    return view(value, axis, projection="qkv_proj")
        if split == "output" or role in _HEAD_LOCAL:
            if role == "activation" and local_inputs and local_inputs[0].layout in ("replicated", "sequence"):
                return replace(local_inputs[0], value=value)
            if role in ("rope", "gate") and local_inputs:
                source = local_inputs[0]
                if value.shape == source.value.shape:
                    return replace(source, value=value)
            return view(value, _feature_axis(value))
        if role == "norm" and local_inputs and local_inputs[0].layout == "sharded" and len(value.shape) >= 3:
            return replace(local_inputs[0], value=value)
        if sequence and value.shape and value.shape[0] == "T":
            return _dispatch_rows(value, config) if internal_rows else _sequence(value, config)
        return ValueLayout(value)

    results = tuple(map(result, op.outputs))
    if output is None:
        output = results[0].layout
        if role == "experts" and dispatch_tp and consumers and all(c.role == "combine" for c in consumers):
            output = "sequence"
        elif output == "partial" or role in ("lm_head", "o_proj") or (
                role in ("down_proj", "router") and split == "output"):
            output = "replicated"
    decode_inputs, decode_outputs = local_inputs, results
    if role == "attention" and config.decode_context_parallel_size > 1:
        decode_inputs = tuple(_decode_view(v, config) for v in local_inputs)
        decode_outputs = (_decode_view(results[0], config), *results[1:])
    return Placement(pool.name, op, stage, stage_ranks, split, local_inputs, results, output, indices,
                     decode_inputs, decode_outputs)


def _decode_view(view, config):
    """Co-locate all query and KV heads evaluated over this DCP key interval."""
    # A resident sink stays with its TP owner. Counting it on every
    # partial softmax would duplicate the sink in the merged denominator.
    if (view.value.kind == "parameter" or view.layout != "sharded" or view.dimension != "tensor"
            or config.decode_context_parallel_size == config.context_parallel_size):
        return view
    lanes = min(config.decode_context_parallel_size, config.tensor_parallel_size)
    copies = view.components[0][1] if len(view.components) == 1 else 1
    if copies % lanes == 0:
        return view
    # Aligned, nested head partitions need only the DCP subgroup. When the
    # replication stride straddles subgroup boundaries, gather complete heads.
    degree = view.degree // lanes if lanes % copies == 0 else 1
    return replace(view, degree=degree, components=())


def _group_index(pool):
    """Construct stage-local physical collectives once for all operators."""
    result = defaultdict(list)
    plan = pool.parallel_plan
    stages = {}
    for stage in range(plan.config.pipeline_parallel_size):
        for rank in plan.logical_ranks_for_pipeline_stage(stage):
            stages[rank] = stage
    for dim in ("tensor", "context", "decode_context", "data_context", "sequence", "expert"):
        for group in getattr(plan.rank_groups, dim):
            if len(group) > 1:
                result[stages[group[0]], dim].append(tuple(pool.ranks[i] for i in group))
    return {key: tuple(value) for key, value in result.items()}


_CONTEXT_ENTRIES = ("q_a_proj", "in_proj_qkvgfab", "engram")


def _ordered_context(model, graph):
    # Ordinary MLA reuses the complete, ordered KV writer and attention
    # source. GLM DSA has its own distributed latent and indexer gathers.
    return model.attention_layout == "mla" or any(op.role in ("compress", "recurrence") for op in graph.ops)


class _Partition:
    """Mutable construction state, discarded before step binding."""

    def __init__(self, graph, deployment, model, policies):
        self.graph, self.deployment, self.model = graph, deployment, model
        self.pools = deployment.worker_pools
        self.policies = policies
        self.matched = {name: set() for name in self.pools}
        self.ranks, self.stages, self.groups = {}, {}, {}
        self.values = {v.name: v for v in graph.inputs}
        self.producers = {}
        self.consumers = defaultdict(list)
        for op in graph.ops:
            for value in op.outputs:
                self.values[value.name] = value
                self.producers[value.name] = op
            for name in op.inputs:
                self.consumers[name].append(op)
        self.ffn = ffn_ops(graph, self.producers)
        self.placements, self.transfers = [], []
        self.by_name, self.by_role = {}, defaultdict(list)
        for pool in self.pools.values():
            name = pool.name
            plan = pool.parallel_plan
            if (plan.num_layers != model.num_hidden_layers or plan.num_experts != model.num_experts
                    or len(pool.ranks) != plan.config.worker_count):
                raise ValueError(f"{name}: model geometry or physical placement disagrees with plan")
            for index, rule in enumerate(policies[name]):
                if not isinstance(rule, ShardingRule):
                    raise TypeError(f"{name}: expected normalized sharding[{index}]")
                if rule.layers is not None and rule.layers[1] > plan.num_layers:
                    raise ValueError(f"{name}: sharding[{index}] layers {rule.layers} outside model")
            for layout in rank_layouts(pool, model):
                self.ranks[name, layout.physical_rank] = layout
            self.groups[name] = _group_index(pool)
            for stage in range(plan.config.pipeline_parallel_size):
                self.stages[name, stage] = pool.physical_ranks_for_pipeline_stage(stage)

    def collective(self, place, operation, dimension, payload, timing, *,
                   producer=None, consumer=None, phase="all", reduction=None):
        name = place.pool_name
        pool = self.pools[name]
        if phase != "all" and worker_role_phase(pool.role) not in ("colocated", phase):
            return
        key = place.stage, dimension
        if key not in self.groups[name]:
            return
        conditional_restore = (operation == "all_gather" and dimension in ("tensor", "sequence")
            and payload.layout == "sequence" and self.model.attention_layout == "mla"
            and _shared_sequence_backbone(pool.parallel_plan.config, self.model))
        self.transfers.append(Transfer(name, name, producer or place.op.name, consumer or place.op.name,
            operation, dimension, self.groups[name][key], payload, timing, reduction, phase, conditional_restore))

    def convert(self, place, source, target, producer, consumer, timing):
        """Local narrowing is free of network traffic. Partial sums must be consumed once."""
        if source == target:
            return
        config = self.pools[place.pool_name].parallel_plan.config
        if source.layout == "partial":
            self.collective(place, "all_reduce", "tensor", source, timing,
                            producer=producer, consumer=consumer, reduction="sum")
        elif source.layout in ("sequence", "sharded"):
            self.collective(place, "all_gather", source.dimension, source, timing,
                            producer=producer, consumer=consumer)
        elif source.layout != "replicated":
            raise ValueError(f"{place.op.name}: unsupported input layout {source.layout}")

    def pipeline(self, pool, start, stop, producer, consumer, view):
        """Plan each relay and its conditional TP restore before the rows are known."""
        if start > stop:
            raise ValueError(f"backward pipeline dependency {producer.name}→{consumer.name}")
        plan = pool.parallel_plan
        tp = plan.config.tensor_parallel_size
        payload = ValueLayout(view.value, "flat", degree=tp) if tp > 1 else view
        for stage in range(start, stop):
            key = pool.name, stage + 1, view.value.name
            if key in self.received:
                continue
            pairs = tuple((pool.ranks[group[stage]], pool.ranks[group[stage + 1]])
                          for group in plan.rank_groups.pipeline)
            self.transfers.append(Transfer(pool.name, pool.name, producer.name, consumer.name,
                "send_recv", "pipeline", pairs, payload, "before"))
            if tp > 1:
                groups = self.groups[pool.name][stage + 1, "tensor"]
                self.transfers.append(Transfer(pool.name, pool.name, producer.name, consumer.name,
                    "all_gather", "tensor", groups, payload, "before"))
            self.received.add(key)

    def crossing(self, src, dst, view):
        """Transfer every distinct boundary value along its actual def-use path."""
        source = self.pools[src.pool_name]
        destination = self.pools[dst.pool_name]
        producer, consumer = src.op, dst.op
        if source is destination and src.stage == dst.stage:
            return view
        # A→F delivers at the FFN layer. F→A returns to that same layer's
        # Attention stage before the next block's pipeline boundary.
        layer = (producer.layer if worker_role_operator_group(source.role) == "ffn"
                 else consumer.layer)
        if source is destination:
            send_stage, receive_stage = dst.stage, dst.stage
        else:
            if layer is None:
                raise ValueError("AF boundary lacks a decoder layer")
            send_stage = source.parallel_plan.layer_to_pipeline_stage[layer]
            receive_stage = destination.parallel_plan.layer_to_pipeline_stage[layer]
        if (src.stage != send_stage or dst.stage != receive_stage) and (
                producer.role == "indexer" or view.value.dtype in ("int32", "int64")
                or view.value.alias_of is not None):
            # Only the model's actual def-use edges can request a shared
            # pipeline buffer. A matching name alone cannot grant ownership.
            shared = v41_shared_pipeline_role(view.value.name)
            shared_v41 = (source is destination and self.model.v41_semantics is not None
                and shared is not None and shared[0] == producer.layer
                and view.value in producer.outputs and view.value.name in consumer.inputs
                and producer in self.model.symbolic_model_graph.operations(producer.layer, producer.role)
                and consumer in self.model.symbolic_model_graph.operations(consumer.layer, consumer.role))
            if not shared_v41:
                missing = (f"{source.name}: PP missing {view.value.name} from {producer.role} "
                           f"layer {producer.layer}→{consumer.layer} in hidden/residual protocol")
                if producer.role == "kv_update" and view.value.alias_of is not None:
                    raise NotImplementedError(f"{missing}. Keep the KV/index source on the consuming stage "
                                              "or provide its cache handoff")
                raise ValueError(missing)
        complete = ValueLayout(view.value)
        if view.layout != "replicated" and view.value.name not in self.restored:
            self.convert(src, view, complete, producer.name, producer.name, "after")
            self.restored.add(view.value.name)
        self.pipeline(source, src.stage, send_stage, producer,
                      consumer if source is destination else producer, complete)
        if source is not destination:
            key = destination.name, receive_stage, view.value.name
            if key not in self.received:
                pairs = activation_rank_pairs(source, destination, layer)
                self.transfers.append(Transfer(source.name, destination.name, producer.name, consumer.name,
                    "send_recv", "activation", pairs, complete, "before"))
                self.received.add(key)
            self.pipeline(destination, receive_stage, dst.stage, consumer, consumer, complete)
        return complete

    def before(self, place, delivered, owners):
        op = place.op
        pool = self.pools[place.pool_name]
        config = pool.parallel_plan.config
        for i, target in enumerate(place.inputs):
            value = target.value
            if value.kind == "parameter":
                continue
            producer = op.name
            if value.name in delivered:
                src = owners[value.name]
                producer = src.op.name
                source = self.crossing(src, place, delivered[value.name])
                if src.pool_name != place.pool_name:
                    producer = op.name
                if (source.layout == "sequence"
                        and (target.layout == "replicated" or target.layout == "sequence"
                             and target.degree != source.degree)):
                    # The same hidden activation feeds several projections.
                    # All consume the very same restored backing on this stage.
                    if value.name not in self.restored:
                        self.convert(place, source, target, producer, op.name, "before")
                        self.restored.add(value.name)
                else:
                    self.convert(place, source, target, producer, op.name, "before")
                if (op.role == "residual" and src.op.role == "combine"
                        and self.model.attention_layout == "dsa_mla"
                        and src.pool_name == place.pool_name
                        and source_moe_sequence_parallel(self.model, config)
                        and not _shared_sequence_backbone(config, self.model)
                        and not separate_sequence_backbone(config)):
                    # V32 splits only the MoE rows here. Its fused residual
                    # norm issues a separate full-row TP sum after the restore
                    # or pipeline receive, on the consuming stage's group.
                    self.collective(place, "all_reduce", "tensor", target, "before",
                                    producer=producer, consumer=op.name, reduction="sum")
            if ((op.role == "kv_update" and place.context_input is None or op.role == "select"
                 or value is place.context_input and op.role in _CONTEXT_ENTRIES)
                    and len(value.shape) >= 2
                    and value.shape[0] == "T" and value.name in self.producers):
                # vLLM 0.30 PCPManager builds the hidden restore index on
                # every partition_batch. DSA restores it even for replicated
                # decode rows. The KV gathers still cover only prefills.
                sampling = op.role == "select" and self.model.attention_layout == "dsa_mla"
                self.collective(place, "all_gather", "context", target, "before",
                                producer=producer, phase="all" if sampling else "prefill")
            if place.decode_inputs[i] != target:
                # PCP cache and decode queries are already replicated across PCP.
                # Exchange both Q and any remote GQA cache heads within TP.
                dim = ("tensor" if config.context_parallel_size > 1 or place.decode_inputs[i].degree == 1
                       and config.decode_context_parallel_size < config.tensor_parallel_size else "decode_context")
                self.collective(place, "all_gather", dim, target, "before", producer=producer, phase="decode")
            if op.role == "experts":
                dim = dispatch_dimension(config, model=self.model)
                if dim and value.shape and value.shape[0] == "T":
                    self.collective(place, "all_gatherv", dim, target, "before", producer=producer)

    def after(self, place, view, index):
        op = place.op
        config = self.pools[place.pool_name].parallel_plan.config
        value = view.value
        consumers = self.consumers[value.name]
        consumer = consumers[0].name if consumers else op.name
        if (worker_role_operator_group(self.pools[place.pool_name].role) is not None
                and (consumer in self.ffn) != (op.name in self.ffn)):
            consumer = op.name
        if op.role == "attention" and index == 0 and config.decode_context_parallel_size > 1:
            # A local softmax is not additive. Exchange the local log-sum-exp
            # and normalized output, then merge with exp(lse_i - global_lse).
            heads = self.model.num_attention_heads
            tp = config.tensor_parallel_size
            if config.decode_context_parallel_size == config.context_parallel_size:
                lanes = 1
            else:
                lanes = min(tp, config.decode_context_parallel_size)
            local_heads = heads // tp * lanes
            lse = LogicalValue(f"{op.name}.local_lse", "fp32", ("T", local_heads), ("tokens", "heads"))
            self.collective(place, "all_gather", "decode_context", ValueLayout(lse), "after",
                            consumer=consumer, phase="decode", reduction="logsumexp")
            self.collective(place, "all_gather", "decode_context", place.decode_outputs[0], "after",
                            consumer=consumer, phase="decode", reduction="softmax_merge")
        if op.role == "experts":
            dim = dispatch_dimension(config, model=self.model)
            if dim:
                self.collective(place, "reduce_scatterv", dim, view, "after", consumer=consumer, reduction="sum")
            if dim == "expert":
                view = _dispatch_rows(value, config) if config.tensor_parallel_size > 1 else ValueLayout(value)
            else:
                axes = independent_reductions() if config.independent_expert_axis else ("tensor",)
                for axis in axes:
                    self.collective(place, "all_reduce", axis, view, "after", consumer=consumer, reduction="sum")
                view = ValueLayout(value)
        if index:
            if view.layout == "partial":
                self.collective(place, "all_reduce", "tensor", view, "after",
                                consumer=consumer, reduction="sum")
                return ValueLayout(value)
            return view
        if place.output_layout == view.layout:
            return view
        if (view.layout == "partial" and place.output_layout == "sequence"
                and (config.sequence_parallel_size == config.tensor_parallel_size
                     or _shared_sequence_backbone(config, self.model))
                and dispatch_dimension(config, model=self.model) == "expert"):
            # Each TP participant contributes one partial for every row.
            # The sum is delivered directly to disjoint sequence owners.
            self.collective(place, "reduce_scatterv", "tensor", view, "after",
                            consumer=consumer, reduction="sum")
            return _dispatch_rows(value, config)
        if place.output_layout == "replicated":
            target = ValueLayout(value)
        elif place.output_layout == "sharded":
            target = tensor_view(value, config, self.model, role="", axis=_feature_axis(value))
        elif place.output_layout == "sequence":
            target = _sequence(value, config)
        else:
            raise ValueError(f"{op.name}: invalid boundary {place.output_layout!r}")
        self.convert(place, view, target, op.name, consumer, "after")
        return target

    def program(self, attention, ffn):
        delivered, owners = {}, {}
        self.received, self.restored = set(), set()
        seen_layer = False
        # A single restore before the fused projections supplies every
        # compressor (including the index), convolution and recurrence.
        # Ordinary attention in the same backbone also writes a full KV replica.
        causal = (attention.parallel_plan.config.context_parallel_size > 1
                  and _ordered_context(self.model, self.graph))
        ordered = None
        for op in self.graph.ops:
            pool = ffn if op.name in self.ffn else attention
            plan = pool.parallel_plan
            if op.layer is None:
                stage = plan.config.pipeline_parallel_size - 1 if seen_layer else 0
            else:
                if op.layer >= plan.num_layers:
                    raise ValueError(f"{op.name}: layer {op.layer} outside deployment")
                seen_layer = True
                stage = plan.layer_to_pipeline_stage[op.layer]
            place = _place(pool, self.model, op, tuple(self.values[name] for name in op.inputs),
                           stage, self.stages[pool.name, stage], self.policies[pool.name],
                           self.matched[pool.name], delivered, self.consumers[op.outputs[0].name])
            if causal:
                if op.role in _CONTEXT_ENTRIES:
                    ordered = place.inputs[0].value
                if op.role in ("compress", "convolution", "recurrence") and (
                        ordered is None or op.role == "compress" and ordered is not place.inputs[0].value):
                    raise ValueError(f"{op.name}: missing ordered context input")
                if ordered is not None:
                    place = replace(place, context_input=ordered)
                if op.role in ("o_proj", "engram"):
                    ordered = None
            self.placements.append(place)
            self.by_name[pool.name, op.name] = place
            self.by_role[pool.name, op.layer, op.role].append(place)
            self.before(place, delivered, owners)
            for i, view in enumerate(place.outputs):
                delivered[view.value.name] = self.after(place, view, i)
                owners[view.value.name] = place

    def build(self):
        af = self.deployment.mode in ("af_disagg", "pd_af_disagg")
        if af:
            routes = reciprocal_activation_routes(self.deployment)
            if routes is None:
                raise ValueError("AF requires reciprocal Attention and FFN routes")
        for pool in self.pools.values():
            if worker_role_operator_group(pool.role) == "ffn":
                continue
            ffn = self.pools[routes[pool.name].destination_pool] if af else pool
            self.program(pool, ffn)
        for name, rules in self.policies.items():
            for i, rule in enumerate(rules):
                if i not in self.matched[name]:
                    raise ValueError(f"{name}: unmatched sharding[{i}] {rule.role} layers={rule.layers}")
        edges = defaultdict(list)
        for t in self.transfers:
            edges[t.source_pool, t.producer].append(t)
            if (t.destination_pool, t.consumer) != (t.source_pool, t.producer):
                edges[t.destination_pool, t.consumer].append(t)
        return DistributedModelGraph(self.graph, self.deployment, tuple(self.placements), tuple(self.transfers),
            self.model, MappingProxyType(self.ranks), MappingProxyType(self.by_name),
            MappingProxyType({k: tuple(v) for k, v in self.by_role.items()}),
            MappingProxyType({k: tuple(v) for k, v in edges.items()}))


def distribute_model_graph(graph, deployment, *, model, policies) -> DistributedModelGraph:
    """Resolve all selectors on the logical graph, before physical lowering."""
    if not isinstance(graph, SymbolicModelGraph) or not isinstance(deployment, (DeploymentPlan, SourceDeployment)):
        raise TypeError("distribute_model_graph requires SymbolicModelGraph and DeploymentPlan")
    if not isinstance(policies, Mapping) or policies.keys() != deployment.worker_pools.keys():
        raise ValueError("sharding policies must cover every actual worker pool exactly once")
    if any(not isinstance(rules, tuple) for rules in policies.values()):
        raise TypeError("sharding policies require normalized tuples")
    if policies != deployment_policies(deployment):
        raise ValueError("sharding policies disagree with the deployment identity")
    return _Partition(graph, deployment, model, policies).build()
