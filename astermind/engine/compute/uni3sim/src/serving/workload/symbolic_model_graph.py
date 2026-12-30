"""Deployment-independent tensor program and per-invocation logical bindings."""

from dataclasses import dataclass, field
import math
from typing import Mapping, Tuple

from .model_config import ModelConfig


def _name(value, field):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} requires a nonempty name")


def _positive(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} requires a positive integer")


def _dimension(size):
    if type(size) is int:
        _positive(size, "dimension")
    elif size not in ("T", "B", "S", "K", "W", "C"):
        _name(size, "symbolic dimension")
        kind, _, count = size.partition(":")
        if (kind not in ("compressed", "window", "new") or not count.isascii()
                or not count.isdecimal() or count.startswith("0")):
            raise ValueError(f"unknown symbolic dimension {size!r}")


@dataclass(frozen=True, slots=True)
class LogicalValue:
    """One storage version. Quantized tensors retain unpacked logical extents."""

    name: str
    dtype: str
    shape: Tuple[int | str, ...]
    axes: Tuple[str, ...]
    alias_of: str | None = None
    kind: str = "activation"
    group_size: int | None = None

    def __post_init__(self):
        _name(self.name, "value")
        _name(self.dtype, "dtype")
        if self.kind not in ("input", "parameter", "state", "activation"):
            raise ValueError(f"{self.name}: unknown value kind")
        if (not isinstance(self.shape, tuple) or not isinstance(self.axes, tuple)
                or len(self.shape) != len(self.axes)):
            raise ValueError(f"{self.name}: each dimension needs an axis")
        for size, axis in zip(self.shape, self.axes, strict=True):
            _name(axis, "axis")
            _dimension(size)
        if self.kind == "parameter" and any(type(size) is not int for size in self.shape):
            raise ValueError(f"{self.name}: parameters must be static")
        if self.group_size is not None:
            _positive(self.group_size, "quantization group")
            if self.dtype not in ("fp8", "fp4", "mxfp4", "int4"):
                raise ValueError(f"{self.name}: unexpected quantization group")
        if self.alias_of is not None:
            _name(self.alias_of, "alias source")


@dataclass(frozen=True, slots=True)
class Routing:
    """Top-k is selected within the winning groups, before weight rescaling."""

    experts: int
    topk: int
    score: str
    groups: int
    topk_groups: int
    normalize: bool
    scale: float

    def __post_init__(self):
        for size in (self.experts, self.topk, self.groups, self.topk_groups):
            _positive(size, "routing dimension")
        if (self.score not in ("sigmoid", "softmax", "sqrtsoftplus")
                or self.experts % self.groups or self.groups < self.topk_groups
                or self.topk > self.experts // self.groups * self.topk_groups
                or type(self.normalize) is not bool or type(self.scale) not in (float, int)
                or not math.isfinite(self.scale) or self.scale <= 0):
            raise ValueError("invalid grouped routing or scoring parameters")


@dataclass(frozen=True, slots=True)
class LogicalOp:
    """Inputs refer to graph values in operand order, including state reads."""

    name: str
    role: str
    layer: int | None
    inputs: Tuple[str, ...]
    outputs: Tuple[LogicalValue, ...]
    variant: str | None = None
    condition: str = "always"
    ratio: int = 1
    routing: Routing | None = None
    # Norm epsilon, rotary width, activation bounds and Sinkhorn iterations
    # are mathematical constants, separate from runtime tensor operands.
    constants: tuple[float | int, ...] = ()

    def __post_init__(self):
        _name(self.name, "operation")
        _name(self.role, "semantic role")
        if self.variant is not None:
            _name(self.variant, "variant")
        if self.layer is not None and (type(self.layer) is not int or self.layer < 0):
            raise ValueError(f"{self.name}: invalid layer index {self.layer}")
        if not isinstance(self.inputs, tuple) or not self.inputs:
            raise ValueError(f"{self.name}: missing ordered operands")
        if not isinstance(self.outputs, tuple) or not self.outputs:
            raise ValueError(f"{self.name}: missing logical outputs")
        if self.condition not in ("always", "sample", "sparse", "confidence", "score", "capture", "fresh_index"):
            raise ValueError(f"{self.name}: invalid condition")
        _positive(self.ratio, "compression ratio")
        if self.routing is not None and (self.role != "topk" or not isinstance(self.routing, Routing)):
            raise ValueError(f"{self.name}: routing belongs to expert selection")
        if not isinstance(self.constants, tuple) or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in self.constants):
            raise ValueError(f"{self.name}: invalid mathematical constants")


def _check_operands(op, values):
    """Check contractions against their operands, independent of model identity."""
    result = op.outputs[0]
    x = values[op.inputs[0]]

    def require(ok, reason):
        if not ok:
            raise ValueError(f"{op.name}: {reason}")

    if op.role == "residual":
        arity = 1 if op.variant == "initialize" else 2
        require(len(op.inputs) == arity and all(
            (values[name].shape, values[name].dtype) == (result.shape, result.dtype)
            for name in op.inputs), "incompatible residual inputs")
    elif op.role == "split":
        require(all(v.alias_of == x.name and v.shape[:-1] == x.shape[:-1] for v in op.outputs)
                and sum(v.shape[-1] for v in op.outputs) == x.shape[-1], "invalid split views")
    elif op.role == "kv_update":
        require(x.kind == "state" and result.alias_of == x.name and len(op.outputs) == 1,
                "update must version its own cache")
    elif op.role == "index_quant":
        require(len(op.inputs) == len(op.outputs) == 2 and len(x.shape) == 3
                and result.shape == x.shape and result.dtype == "fp8" and result.group_size == x.shape[-1]
                and op.outputs[1].shape == values[op.inputs[1]].shape == x.shape[:-1]
                and op.outputs[1].dtype == "fp32", "invalid index query scale folding")
    elif op.role == "topk" and op.routing is not None:
        require(x.shape == ("T", op.routing.experts) and len(op.outputs) == 2
                and all(v.shape == ("T", op.routing.topk) for v in op.outputs),
                "expert scores and choices disagree")
    elif op.role == "experts":
        require(len(op.inputs) == 4, "experts require ids and both projections")
        ids, up, down = (values[name] for name in op.inputs[1:])
        require(ids.dtype == "int32" and up.kind == down.kind == "parameter"
            and len(down.shape) == 3 and up.shape == (
            down.shape[0], 2 * down.shape[2], down.shape[1])
            and x.shape == ("T", down.shape[1]) and result.shape == (*ids.shape, down.shape[1]),
            "expert contractions disagree")
    elif op.role == "qkv_proj" and len(op.outputs) == 3:
        q, k, v = op.outputs
        matrices = tuple(values[name] for name in op.inputs if values[name].kind == "parameter"
                         and len(values[name].shape) == 2)
        require(len(x.shape) == 2 and len(q.shape) == len(k.shape) == 3 and k.shape == v.shape
                and q.shape[-1] == k.shape[-1] and q.shape[1] % k.shape[1] == 0
                and len(matrices) == 3 and all(
                    y.shape[0] == x.shape[0] and w.shape == (math.prod(y.shape[1:]), x.shape[1])
                    for w, y in zip(matrices, op.outputs, strict=True)), "inconsistent QKV projections")
    elif op.role in ("o_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "gate_up_proj",
                     "down_proj", "indexer_wq_b", "indexer_wk", "indexer_weights_proj", "g_proj",
                     "routed_expert_down_proj", "routed_expert_up_proj", "lm_head", "router",
                     "e_proj", "f_b_proj") and len(op.inputs) >= 2:
        weight = values[op.inputs[1]]
        require(x.shape[0] == result.shape[0] and weight.shape == (
            math.prod(result.shape[1:]), math.prod(x.shape[1:])), "invalid projection shape")


def _check_dependency(producer, consumer, value):
    """An enabled op may discard only the documented conditional operands."""
    if producer is None:
        return
    if (value.kind == "state" and producer.layer != consumer.layer
            and producer.variant not in ("compressed", "compressed_index")):
        raise ValueError(f"{consumer.name}: foreign layer state {value.name}")
    if producer.condition == "always" or (
            producer.condition == consumer.condition and producer.ratio == consumer.ratio):
        return
    if (producer.role == "indexer" and consumer.role == "attention"
            and (producer.condition == "sparse" or
                 producer.condition == "fresh_index" and "retained_indices" in consumer.inputs)):
        return
    if (producer.condition == "score" and producer.ratio == consumer.ratio
            and producer.role in ("index_quant", "candidates") and consumer.role == "indexer"):
        return
    if producer.role == "markov" and producer.condition == "sample" and consumer.condition == "confidence":
        return
    raise ValueError(f"{consumer.name}: inconsistent conditional input {value.name}")


@dataclass(frozen=True, slots=True)
class SymbolicModelGraph:
    """One invocation. Draft invocations have independent row and state bindings."""

    inputs: Tuple[LogicalValue, ...]
    ops: Tuple[LogicalOp, ...]
    outputs: Tuple[str, ...]
    drafts: tuple["SymbolicModelGraph", ...] = ()
    max_context: int | None = None
    index_topk: int | None = None
    block_size: int | None = None
    capture_layers: tuple[int, ...] = ()
    _values: dict = field(init=False, repr=False, compare=False)
    _producers: dict = field(init=False, repr=False, compare=False)
    _fixed_operands: dict = field(init=False, repr=False, compare=False)
    _roles: dict = field(init=False, repr=False, compare=False)
    _routing: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not all(isinstance(items, tuple) and items
                   for items in (self.inputs, self.ops, self.outputs)):
            raise ValueError("logical graph requires inputs, operations and outputs")
        for size in (self.max_context, self.index_topk, self.block_size):
            if size is not None:
                _positive(size, "program limit")
        if not isinstance(self.drafts, tuple) or any(
                not isinstance(draft, SymbolicModelGraph) or draft.drafts for draft in self.drafts):
            raise ValueError("invalid draft programs")
        if (not isinstance(self.capture_layers, tuple)
                or any(type(i) is not int or i < 0 for i in self.capture_layers)
                or tuple(sorted(set(self.capture_layers))) != self.capture_layers
                or bool(self.capture_layers) != (self.block_size is not None)):
            raise ValueError("block draft requires distinct ordered target layers")
        values, producers, roles, routing = {}, {}, {}, {}
        fixed_operands, stale, used = {}, set(), set()
        last_index = None

        def produce(value, op):
            if not isinstance(value, LogicalValue) or value.name in values:
                raise ValueError(f"invalid or duplicate logical value {value!r}")
            if "C" in value.shape and self.block_size is None:
                raise ValueError(f"{value.name}: capture dimension requires a block draft")
            source = value.alias_of
            if source is not None:
                if source not in values or source in stale:
                    raise ValueError(f"{value.name}: unknown or stale alias source {source}")
                old = values[source]
                if (old.dtype, old.group_size) != (value.dtype, value.group_size):
                    raise ValueError(f"{value.name}: alias changes storage type")
                if old.kind == "parameter" or value.kind == "parameter":
                    if old.kind != value.kind or old.shape != value.shape or old.axes != value.axes:
                        raise ValueError(f"{value.name}: incompatible shared weights")
                if op is not None and source not in op.inputs:
                    raise ValueError(f"{value.name}: alias must read {source}")
                if old.kind == "state" or value.kind == "state":
                    if (op is None or old.kind != value.kind or old.shape != value.shape
                            or old.axes != value.axes or op.condition not in ("always", "fresh_index")):
                        raise ValueError(f"{value.name}: invalid state write")
                    stale.add(source)
            elif op is not None and value.kind == "state":
                raise ValueError(f"{value.name}: state write needs its prior version")
            values[value.name], producers[value.name] = value, op

        def consume(names, consumer):
            for name in names:
                _name(name, "operand")
                if name not in values or name in stale:
                    raise ValueError(f"{consumer}: missing producer or stale version for {name}")
                used.add(name)

        for value in self.inputs:
            produce(value, None)
        for op in self.ops:
            if not isinstance(op, LogicalOp):
                raise TypeError("logical graph requires LogicalOp instances")
            if op.name in fixed_operands:
                raise ValueError(f"duplicate logical operation {op.name}")
            consume(op.inputs, op.name)
            if op.condition in ("score", "sparse", "fresh_index") and self.index_topk is None:
                raise ValueError(f"{op.name}: index condition requires top-k capacity")
            fixed = True
            for name in op.inputs:
                producer = producers[name]
                _check_dependency(producer, op, values[name])
                if name == "retained_indices" or (producer is not None and producer.condition != "always"):
                    fixed = False
            # A conditional consumer can still have an invariant operand tuple.
            # Retain the exact operation so a different graph cannot borrow it.
            fixed_operands[op.name] = op if fixed else None
            for value in op.outputs:
                produce(value, op)
            _check_operands(op, values)
            key = op.layer, op.role
            roles[key] = (*roles[key], op) if key in roles else (op,)
            if op.routing is not None:
                if op.layer in routing or op.layer is None:
                    raise ValueError("expert selection needs a unique layer")
                routing[op.layer] = op.routing
            if op.role == "indexer":
                last_index = op.outputs[0].name
            if op.role == "attention" and op.variant in ("dsa_mla", "gated_dsa", "indexed"):
                if last_index is None or last_index not in op.inputs:
                    raise ValueError(f"{op.name}: missing latest indexer result {last_index}")
        consume(self.outputs, "model output")
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError("duplicate graph output")
        for name, value in values.items():
            if value.kind == "state" and name not in stale and name not in self.outputs:
                raise ValueError(f"missing final state {name}")
            if name not in used:
                raise ValueError(f"unused logical value {name}")
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_producers", producers)
        object.__setattr__(self, "_fixed_operands", fixed_operands)
        object.__setattr__(self, "_roles", roles)
        object.__setattr__(self, "_routing", routing)

    def operations(self, layer, role):
        key = layer, role
        return self._roles[key] if key in self._roles else ()

    def value(self, name):
        return self._values[name]

    def producer(self, name):
        return self._producers[name]

    @property
    def moe_layers(self):
        return tuple(self._routing)

    def target_bindings(self, target):
        """Initial hidden and shared parameter ports, before sampling or rollback."""
        if not isinstance(target, SymbolicModelGraph):
            raise TypeError("target binding requires a logical target")
        pairs = []
        if not self.capture_layers:
            if not any(self is draft for draft in target.drafts):
                raise ValueError("draft does not belong to target")
            port = self.value("previous_hidden")
            # NextN consumes the streams before the head collapse. Ordinary
            # MTP consumes the normalized target decoder output.
            source = target.operations(None, "hc_head")
            name = source[0].inputs[0] if source else "norm"
            value = target.value(name)
            if name not in target.outputs or (value.dtype, value.shape) != (port.dtype, port.shape):
                raise ValueError("previous_hidden disagrees with target output")
            pairs.append((port.name, name))
        for layer in self.capture_layers:
            port = self.value(f"capture.{layer}")
            capture, = target.operations(layer, "capture")
            value, = capture.outputs
            if (value.name not in target.outputs or (value.dtype, value.shape)
                    != (port.dtype, ("T", *port.shape[1:]))):
                raise ValueError(f"capture {layer} disagrees with target dimensions")
            pairs.append((port.name, value.name))
        for name in ("embedding.weight", "lm_head.weight"):
            if self.value(name) != target.value(name):
                raise ValueError(f"incompatible target vocabulary {name}")
            pairs.append((name, name))
        return tuple(pairs)

    def sequences(self, q_lens, kv_lens, phases, *, context_starts=None):
        if (not all(isinstance(items, tuple) for items in (q_lens, kv_lens, phases))
                or not len(q_lens) == len(kv_lens) == len(phases)):
            raise ValueError("need aligned query lengths, KV lengths and phases")
        for q, kv, phase in zip(q_lens, kv_lens, phases, strict=True):
            if (type(q) is not int or type(kv) is not int or not 0 < q <= kv
                    or self.max_context is not None and kv > self.max_context
                    or phase not in ("prefill", "decode")
                    or self.block_size is not None and q != self.block_size):
                raise ValueError("invalid query, KV length or phase for logical program")
        if context_starts is not None:
            if ("previous_hidden" not in self._values or type(context_starts) is not tuple
                    or len(context_starts) != len(q_lens)
                    or any(type(start) is not int or start < 0
                           or self.max_context is not None and start + kv > self.max_context
                           for start, kv in zip(context_starts, kv_lens, strict=True))):
                raise ValueError("draft context starts must fit the absolute position range")
            if not any(context_starts):
                context_starts = None
        return Sequences(q_lens, kv_lens, phases, sum(q_lens), sum(kv_lens), context_starts)

    def fresh_dense(self, seq):
        """Only a completely fresh causal prefix can omit the GLM top-k edge."""
        return self.index_topk is not None and seq.context_starts is None and bool(seq.q_lens) and all(
            p == "prefill" and q == kv <= self.index_topk
            for p, q, kv in zip(seq.phases, seq.q_lens, seq.kv_lens, strict=True))

    def bind(self, *, q_lens, kv_lens, phases, sample_rows, write_rows, routes,
             context_rows=(), force_sparse=False, confidence=False, capture_layers=(),
             reuse_index_from=None, context_rejected=None, context_starts=None):
        seq = self.sequences(q_lens, kv_lens, phases, context_starts=context_starts)
        for rows in (sample_rows, write_rows):
            if (not isinstance(rows, tuple) or any(type(i) is not int or not 0 <= i < seq.rows for i in rows)
                    or len(set(rows)) != len(rows)):
                raise ValueError("expected distinct valid query row indices")
        if type(force_sparse) is not bool or type(confidence) is not bool:
            raise TypeError("branch selectors must be booleans")
        if (not isinstance(capture_layers, tuple)
                or any(type(i) is not int or not self.operations(i, "capture") for i in capture_layers)
                or tuple(sorted(set(capture_layers))) != capture_layers):
            raise ValueError("captures require ordered, distinct target layers")
        if reuse_index_from is not None:
            if ("retained_indices" not in self._values or not isinstance(reuse_index_from, BoundGraph)
                    or reuse_index_from.graph is not self or reuse_index_from.reuse_index_from is not None
                    or reuse_index_from.sequences.context_starts != seq.context_starts
                    or len(reuse_index_from.sequences.q_lens) != seq.rows
                    or len(reuse_index_from.sample_rows) != seq.rows
                    or any(q != 1 or p != "decode" for q, p in zip(q_lens, phases, strict=True))):
                raise ValueError("draft index reuse needs the first pass and one selected row per decode")
            offset = 0
            first = reuse_index_from.sequences
            for row, q, kv, new_kv in zip(reuse_index_from.sample_rows, first.q_lens,
                                          first.kv_lens, kv_lens, strict=True):
                if not offset <= row < offset + q or new_kv <= kv - q + row - offset + 1:
                    raise ValueError("first pass selections must follow request order and precede decode")
                offset += q
        if self.block_size is not None:
            if context_rejected is None:
                context_rejected = (0,) * len(q_lens)
            if (not isinstance(context_rows, tuple) or len(context_rows) != len(q_lens)
                    or not isinstance(context_rejected, tuple) or len(context_rejected) != len(q_lens)
                    or any(type(c) is not int or type(r) is not int or not 0 <= r <= self.block_size
                           or not 0 <= c - r <= kv - q or r and c != self.block_size + 1
                           for c, r, kv, q in zip(context_rows, context_rejected, kv_lens, q_lens, strict=True))
                    or sample_rows != tuple(range(seq.rows))):
                raise ValueError("block draft needs new context rows and all query logits")
        elif context_rows != () or context_rejected is not None or confidence:
            raise ValueError("only a block draft accepts capture rows or confidence")
        if (not isinstance(routes, Mapping) or routes.keys() != self._routing.keys()
                or any(type(i) is not int for i in routes)):
            raise ValueError("routes must cover exactly the routed layers")
        by_layer = {}
        for layer, spec in self._routing.items():
            rows = routes[layer]
            if not isinstance(rows, tuple) or len(rows) != seq.rows:
                raise ValueError(f"layer {layer}: expected routing for every query row")
            counts = [0] * spec.experts
            for ids in rows:
                if (not isinstance(ids, tuple) or len(ids) != spec.topk
                        or any(type(i) is not int or not 0 <= i < spec.experts for i in ids)
                        or len(set(ids)) != spec.topk):
                    raise ValueError(f"layer {layer}: invalid top-k experts")
                if spec.topk_groups < spec.groups:
                    width = spec.experts // spec.groups
                    if len({i // width for i in ids}) > spec.topk_groups:
                        raise ValueError(f"layer {layer}: top-k experts exceed selected groups")
                for i in ids:
                    counts[i] += 1
            by_layer[layer] = rows, tuple(counts)
        sparse = force_sparse or not self.fresh_dense(seq)
        return BoundGraph(self, seq, sample_rows, write_rows, context_rows, sparse, confidence,
                          capture_layers, reuse_index_from, by_layer, context_rejected)


@dataclass(frozen=True, slots=True)
class Sequences:
    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    phases: tuple[str, ...]
    rows: int
    kv_rows: int
    context_starts: tuple[int, ...] | None = None

    def positions(self):
        """Absolute RoPE positions. A draft's KV may contain only a suffix."""
        starts = (0,) * len(self.q_lens) if self.context_starts is None else self.context_starts
        return tuple(i for start, q, kv in zip(starts, self.q_lens, self.kv_lens, strict=True)
                     for i in range(start + kv - q, start + kv))


@dataclass(frozen=True, slots=True)
class BoundGraph:
    """Only step facts change. Shapes and active edges are evaluated on demand."""

    graph: SymbolicModelGraph
    sequences: Sequences
    sample_rows: tuple[int, ...]
    write_rows: tuple[int, ...]
    context_rows: tuple[int, ...]
    sparse: bool
    confidence: bool
    capture_layers: tuple[int, ...]
    reuse_index_from: "BoundGraph | None"
    _routes: dict
    context_rejected: tuple[int, ...] | None = None

    def context_positions(self):
        """One slot per projected target row. Rejected suffixes have no write."""
        if self.context_rejected is None:
            raise ValueError("context positions require a block draft")
        positions = []
        seq = self.sequences
        for c, r, kv, q in zip(self.context_rows, self.context_rejected, seq.kv_lens, seq.q_lens, strict=True):
            positions.extend(range(kv - q - (c - r), kv - q))
            positions.extend((None,) * r)
        return tuple(positions)

    def selection_limits(self, indexer):
        """Causal capacity per query, independent of the chosen index values."""
        if indexer.role != "indexer" or self.graph.producer(indexer.outputs[0].name) is not indexer:
            raise ValueError("selection limits require this program's indexer")
        if self.reuse_index_from is not None:
            first = self.reuse_index_from
            limits = first.selection_limits(indexer)
            return tuple(limits[i] for i in first.sample_rows)
        if not self.enabled(indexer):
            return ()
        seq = self.sequences
        return tuple(min(self.graph.index_topk, visible // indexer.ratio)
                     for q, kv in zip(seq.q_lens, seq.kv_lens, strict=True)
                     for visible in range(kv - q + 1, kv + 1))

    def loads(self, layer):
        return self._routes[layer][1]

    def experts(self, layer):
        return self._routes[layer][0]

    def size(self, dim):
        if type(dim) is int:
            _positive(dim, "dimension")
            return dim
        seq = self.sequences
        if dim == "T":
            return seq.rows
        if dim == "K":
            return seq.kv_rows
        if dim == "B":
            return len(seq.q_lens)
        if dim == "S":
            return len(self.sample_rows)
        if dim == "W":
            return len(self.write_rows)
        if dim == "C" and self.graph.block_size is not None:
            return sum(self.context_rows)
        _dimension(dim)
        kind, _, n = dim.partition(":")
        if kind == "window":
            return sum(min(kv, int(n)) for kv in seq.kv_lens)
        if kind == "compressed":
            return sum(kv // int(n) for kv in seq.kv_lens)
        if kind == "new":
            return sum(kv // int(n) - (kv - q) // int(n)
                       for kv, q in zip(seq.kv_lens, seq.q_lens, strict=True))
        raise ValueError(f"unbound dimension {dim}")

    def shape(self, value):
        return tuple(self.size(d) for d in value.shape)

    def enabled(self, op):
        if op.condition == "always":
            return True
        if op.condition == "sample":
            return bool(self.sample_rows)
        if op.condition == "confidence":
            return self.confidence and bool(self.sample_rows)
        if op.condition == "capture":
            return op.layer in self.capture_layers
        if op.condition == "fresh_index":
            return self.reuse_index_from is None
        if op.condition == "sparse":
            return self.sparse
        if op.condition == "score":
            return any(kv // op.ratio > self.graph.index_topk for kv in self.sequences.kv_lens)
        raise ValueError(f"unknown condition {op.condition}")

    def inputs(self, op):
        if not self.enabled(op):
            return ()
        if self.graph._fixed_operands[op.name] is op:
            return op.inputs
        return tuple(name for name in op.inputs
                     if (name != "retained_indices" or self.reuse_index_from is not None)
                     and ((producer := self.graph.producer(name)) is None or self.enabled(producer)))

    @property
    def outputs(self):
        active = []
        for name in self.graph.outputs:
            op = self.graph.producer(name)
            if op is None or self.enabled(op):
                active.append(name)
            elif self.graph.value(name).kind == "state":
                active.append(self.graph.value(name).alias_of)
        return tuple(active)


def symbolic_forward(model: ModelConfig) -> SymbolicModelGraph:
    """Build once per immutable model instance, without a sample batch."""
    if not isinstance(model, ModelConfig):
        raise TypeError("symbolic_forward requires ModelConfig")
    return model.symbolic_model_graph
