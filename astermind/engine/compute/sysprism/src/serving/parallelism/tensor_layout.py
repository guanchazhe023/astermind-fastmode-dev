"""Local physical shapes and half-open intervals in the original logical tensors."""

from dataclasses import dataclass
from math import prod
from types import MappingProxyType
from typing import Mapping

from astermind.engine.compute.sysprism.src.serving.deployment.deployment_config import worker_role_operator_group
from astermind.engine.compute.sysprism.src.serving.workload.shape_inference import padded_vocab_size
from astermind.engine.compute.sysprism.src.serving.workload.symbolic_model_graph import LogicalValue
from .cp import context_query_intervals
from .pp import pipeline_lane, pipeline_layer_ranges_for_plan
from .rank_groups import RankCoordinates, rank_coordinates
from .tp import kv_head_interval, v4_shared_width


Interval = tuple[int, int]


def _interval(size, degree, lane):
    width, extra = divmod(size, degree)
    start = width * lane + min(lane, extra)
    return start, start + width + int(lane < extra)


@dataclass(frozen=True, slots=True)
class RankLayout:
    pool_name: str
    physical_rank: int
    coordinates: RankCoordinates
    groups: Mapping[str, tuple[int, ...]]
    layer_range: Interval
    query_head_range: Interval | None
    kv_head_range: Interval | None
    expert_ids: tuple[int, ...]
    expert_layers: tuple[int, ...]
    expert_tensor_lane: int
    expert_tensor_degree: int
    shared_experts: int

    def query_intervals(self, count, phase):
        return context_query_intervals(count, phase, len(self.groups["context"]), self.coordinates.context)

    def decode_interval(self, kv_length):
        """Local softmax range within the complete post-PCP cache replica."""
        if type(kv_length) is not int or kv_length < 0:
            raise ValueError("invalid decode cache length")
        group = self.groups["decode_context"]
        return _interval(kv_length, len(group), group.index(self.physical_rank))


def rank_layouts(pool, model):
    plan = pool.parallel_plan
    config = plan.config
    tp = config.tensor_parallel_size
    attention = worker_role_operator_group(pool.role) != "ffn"
    experts = model.num_experts > 0 and worker_role_operator_group(pool.role) != "attention"
    ranges = pipeline_layer_ranges_for_plan(plan, num_layers=model.num_hidden_layers)
    layers = tuple(tuple(i for i in range(lo, hi) if experts and model.layer_uses_moe(i))
                   for lo, hi in ranges)
    if attention and model.num_attention_heads % tp:
        raise ValueError(f"{pool.name}: query heads must divide TP")
    if experts and model.moe_intermediate_size % config.expert_tensor_parallel_size:
        raise ValueError(f"{pool.name}: routed intermediate must divide expert TP")
    groups = [{} for _ in pool.ranks]
    for dim in ("tensor", "pipeline", "expert", "sequence", "context", "decode_context", "data", "data_context"):
        for group in getattr(plan.rank_groups, dim):
            physical = tuple(pool.ranks[i] for i in group)
            for i in group:
                if dim in groups[i]:
                    raise ValueError(f"duplicate {dim} group membership in {pool.name}")
                groups[i][dim] = physical
    by_owner = [[] for _ in range(config.expert_parallel_size)]
    for expert, owner in enumerate(plan.expert_to_shard):
        by_owner[owner].append(expert)
    owned = tuple(map(tuple, by_owner))
    for logical, physical in enumerate(pool.ranks):
        c = rank_coordinates(config, logical)
        local = groups[logical]
        ep_lane = local["expert"].index(physical)
        expert_tp = config.expert_tensor_parallel_size
        if config.independent_expert_axis:
            lane = c.tensor
        elif config.enable_expert_parallel:
            lane = 0
        else:
            lane = local["data_context"].index(physical) * tp + c.tensor
        kv = None
        if attention:
            kv = (kv_head_interval(model.num_key_value_heads, tp, c.tensor)
                  if model.attention_layout == "standard_gqa" else (0, 1))
        yield RankLayout(pool.name, physical, c, MappingProxyType(local), ranges[c.pipeline],
            _interval(model.num_attention_heads, tp, c.tensor) if attention else None, kv,
            owned[ep_lane] if layers[c.pipeline] else (), layers[c.pipeline], lane, expert_tp,
            model.num_shared_experts if layers[c.pipeline] else 0)


@dataclass(frozen=True, slots=True)
class ValueLayout:
    value: LogicalValue
    layout: str = "replicated"
    axis: int | None = None
    degree: int = 1
    dimension: str = "tensor"
    # (width, replication) per independently partitioned component, e.g. Q/K/V.
    components: tuple[tuple[int, int], ...] = ()
    expert_axis: int | None = None
    padded_extent: int | None = None
    refined_block: int | None = None

    def __post_init__(self):
        if self.layout == "flat" and (type(self.degree) is not int or self.degree <= 1
                or self.dimension != "tensor" or self.axis is not None or self.components
                or self.expert_axis is not None or self.padded_extent is not None):
            raise ValueError(f"{self.value.name}: pipeline payload requires the complete TP group")
        if self.refined_block is not None:
            from astermind.engine.compute.sysprism.src.kernel.kernel_spec import fp8_moe_block_size
            if (self.layout != "sharded" or type(self.degree) is not int or self.degree <= 1
                    or self.dimension != "expert_tensor" or self.expert_axis != 0 or self.axis not in (1, 2)
                    or self.value.kind != "parameter" or self.value.dtype != "fp8"
                    or len(self.value.shape) != 3 or self.value.group_size != 128
                    or type(self.refined_block) is not int or self.refined_block >= 128
                    or self.padded_extent is not None):
                raise ValueError(f"{self.value.name}: refinement requires a routed block128 FP8 weight")
            width, hidden = self.value.shape[self.axis], self.value.shape[3 - self.axis]
            if self.axis == 1:
                width //= 2
            if (self.components != (((width, 1),) * 2 if self.axis == 1 else ())
                    or width % 128 or hidden % 128 or width % self.degree
                    or self.refined_block != fp8_moe_block_size(hidden, width // self.degree)):
                raise ValueError(f"{self.value.name}: incorrect refined FP8 scale grid")
        if self.padded_projection and (self.layout != "sharded" or self.axis is None
                or self.dimension != "tensor" or self.expert_axis is not None or type(self.padded_extent) is not int):
            raise ValueError(f"{self.value.name}: invalid padded projection layout")
        if self.axis is None:
            return
        size = self.value.shape[self.axis]
        if self.layout == "sequence":
            return
        if type(size) is not int:
            raise ValueError(f"{self.value.name}: cannot partition symbolic tensor width {size!r}")
        if self.padded_extent is not None and not self.components and self.padded_extent != padded_vocab_size(size):
            raise ValueError(f"{self.value.name}: padded projection needs logical component intervals")
        extent = self.padded_extent or size
        if self.components and sum(width for width, _ in self.components) != extent:
            raise ValueError(f"{self.value.name}: fused projection widths disagree")
        if self.padded_projection:
            count = len(self.components)
            parameter = self.value.kind == "parameter"
            if (size % count or size >= extent or count != (2 if parameter and self.axis == 0 else 1)
                    or parameter and (self.value.dtype != "fp8" or self.value.group_size != 128
                                      or len(self.value.shape) != 2)
                    or not parameter and (self.value.dtype != "bf16" or self.value.axes[self.axis] != "intermediate")
                    or extent != v4_shared_width(size // count, self.degree) * self.degree * count
                    or self.components != ((extent // count, 1),) * count):
                raise ValueError(f"{self.value.name}: invalid padded projection components")
        for width, copies in self.components or ((extent, 1),):
            if self.degree % copies or width % (self.degree // copies):
                raise ValueError(f"{self.value.name}: axis {self.axis} width {width} cannot divide {self.degree} lanes")
            # Block FP8 scales span both matrix axes. Packed low-bit
            # groups run along the input columns only.
            quantized_axis = self.axis == len(self.value.shape) - 1 or (
                self.value.dtype == "fp8" and self.axis == len(self.value.shape) - 2)
            group = self.refined_block or self.value.group_size
            if quantized_axis and group and self.degree > copies and width // (self.degree // copies) % group:
                raise ValueError(f"{self.value.name}: shard cuts a quantization group "
                                 f"(local width {width // (self.degree // copies)}, group {group})")

    @property
    def padded_projection(self):
        # Vocabulary views have no components and expose only live rows.
        return self.padded_extent is not None and bool(self.components)

    def for_rank(self, rank):
        if self.dimension == "expert_tensor":
            lane = rank.expert_tensor_lane
        elif self.degree > 1:
            group = rank.groups[self.dimension]
            if self.layout == "flat" and len(group) != self.degree:
                raise ValueError(f"{self.value.name}: pipeline degree differs from the TP group")
            lane = group.index(rank.physical_rank) // (len(group) // self.degree)
        else:
            lane = 0
        ids = rank.expert_ids if self.expert_axis is not None else None
        return TensorShard(self, lane, ids)


@dataclass(frozen=True, slots=True)
class TensorShard:
    layout: ValueLayout
    lane: int
    expert_ids: tuple[int, ...] | None

    @property
    def intervals(self) -> tuple[Interval, ...]:
        view = self.layout
        if view.axis is None:
            return ()
        size = view.value.shape[view.axis]
        if type(size) is not int:
            return ()
        if view.layout == "sequence":
            return (self.sequence_interval(size),)
        offset, intervals = 0, []
        for width, copies in view.components or ((view.padded_extent or size, 1),):
            lo, hi = _interval(width, view.degree // copies, self.lane // copies)
            if view.padded_projection:
                # Each half has its own zero tail. Offsets in the checkpoint
                # exclude these tails, including on a wholly padded rank.
                logical = size // len(view.components)
                if lo < logical:
                    intervals.append((offset + lo, offset + min(logical, hi)))
                offset += logical
            else:
                intervals.append((min(size, offset + lo), min(size, offset + hi)))
                offset += width
        return tuple(intervals)

    @property
    def local_width(self):
        view = self.layout
        if view.padded_projection:
            return view.padded_extent // view.degree
        return sum(hi - lo for lo, hi in self.intervals)

    def sequence_interval(self, rows):
        if self.layout.layout != "sequence" or type(rows) is not int or rows < 0:
            raise ValueError("sequence interval requires a sequence view and a nonnegative row count")
        width = -(-rows // self.layout.degree)
        return min(rows, self.lane * width), min(rows, (self.lane + 1) * width)

    def _bound_shape(self, shape):
        view = self.layout
        dims = list(shape)
        if (len(dims) != len(view.value.shape) or any(type(x) is not int or x < 0
                or type(global_size) is int and x != global_size
                for x, global_size in zip(dims, view.value.shape))):
            raise ValueError(f"{view.value.name}: invalid bound shape")
        return dims

    def pipeline_slice(self, shape):
        """Bind the shared send and receive layout to this tensor's live shape."""
        if self.layout.layout != "flat":
            raise ValueError("flat interval requires a pipeline payload")
        return pipeline_lane(prod(self._bound_shape(shape)), self.layout.degree, self.lane)

    def flat_interval(self, shape):
        start, length, _ = self.pipeline_slice(shape)
        return start, start + length

    def bind(self, shape):
        """Accept the bound global shape and return this rank's live extent."""
        view = self.layout
        if view.layout == "flat":
            _, length, _ = self.pipeline_slice(shape)
            return (length,)
        dims = self._bound_shape(shape)
        if view.axis is not None:
            if view.layout == "sequence":
                lo, hi = self.sequence_interval(dims[view.axis])
                dims[view.axis] = hi - lo
            else:
                dims[view.axis] = self.local_width
        if self.expert_ids is not None:
            dims[view.expert_axis] = len(self.expert_ids)
        return tuple(dims)


def tensor_view(value, config, model, *, role, axis, parameter=False, expert=False, shared=False):
    """Partition complete heads, fused gate/up halves, and packed vocab rows."""
    tp = config.expert_tensor_parallel_size if expert else config.tensor_parallel_size
    dim = "expert_tensor" if expert else "tensor"
    size = value.shape[axis]
    parts, padded = (), None
    if role == "qkv_proj":
        q = model.num_attention_heads * model.head_dim
        kv = model.num_key_value_heads * model.head_dim
        copies = max(1, tp // model.num_key_value_heads)
        if size == q + 2 * kv:
            parts = ((q, 1), (kv, copies), (kv, copies))
        elif size in (model.num_key_value_heads, kv) and copies > 1:
            parts = ((size, copies),)
    elif role == "in_proj_qkvgfab":
        # KimiK3KDADecode splits Q/K/V and G by head, keeps F-A whole
        # for F-B, and shards beta by head. Packing padding is physical.
        kda = model.kimi_k3_semantics
        heads, width = kda.kda_num_heads, kda.kda_head_dim
        projection = heads * width
        if size == 4 * projection + width + heads:
            parts = ((projection, 1),) * 4 + ((width, tp), (heads, 1))
        elif size == 3 * projection:
            parts = ((projection, 1),) * 3
        elif size == width and (parameter or len(value.shape) == 2):
            return ValueLayout(value)
    elif role == "gate_up_proj" and type(size) is int and (parameter or "gate_up" not in value.axes):
        parts = ((size // 2, 1),) * 2
    elif role in ("embedding", "lm_head") and size == model.vocab_size:
        padded = padded_vocab_size(size)
    if (shared and parameter and model.model_type == "glm_moe_dsa" and value.dtype == "fp8"
            and model.moe_intermediate_size % (tp * 128)):
        # MergedColumnParallelLinear can allow mismatched gate/up halves.
        # The paired RowParallelLinear still needs whole input blocks.
        raise ValueError(f"{value.name}: shared down_proj K={model.moe_intermediate_size}/{tp} "
                         "cuts a quantization group (block_k=128); routed scale refinement does not apply")
    if shared and model.model_type == "deepseek_v4" and model.weight_dtype == "fp8":
        count = 2 if parameter and role == "gate_up_proj" else 1
        logical = model.num_shared_experts * model.moe_intermediate_size
        if size != count * logical or parameter and (value.dtype != "fp8" or value.group_size != 128):
            raise ValueError(f"{value.name}: expected V4 shared block128 intermediate axis")
        physical = v4_shared_width(logical, tp) * tp
        if physical != logical:
            parts = ((physical, 1),) * count
            padded = count * physical
    refined = None
    if expert and parameter and model.model_type == "glm_moe_dsa" and model.weight_dtype == "fp8":
        from astermind.engine.compute.sysprism.src.serving.workload.model_config import glm_fp8_expert_block
        block = glm_fp8_expert_block(model, tp)
        if block is None:
            raise ValueError(f"{value.name}: expert TP={tp} requires an exact checkpoint128 divisor >= 32")
        if block != 128:
            refined = block
    return ValueLayout(value, "sharded", axis, tp, dim, parts,
                       0 if expert and parameter else None, padded, refined)
