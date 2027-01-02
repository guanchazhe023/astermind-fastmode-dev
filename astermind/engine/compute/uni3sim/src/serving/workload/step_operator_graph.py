"""Logical workload DAG containing compute, communication, and transfers."""

from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import runtime_lru_cache

from collections import ChainMap, OrderedDict, deque
from os.path import commonprefix

from dataclasses import dataclass, field, replace
import weakref
from types import FunctionType
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping, Optional, Tuple


class OperatorType(str, Enum):
    LINEAR = "linear"
    LM_HEAD = "lm_head"
    ROUTER = "router"
    FLASH_ATTN = "flash_attn"
    EAGER_ATTN = "eager_attn"
    FUSED_MOE = "fused_moe"
    NORM = "norm"
    ACTIVATION = "activation"
    ROTARY = "rotary"
    ELEMENTWISE = "elementwise"
    REDUCE = "reduce"
    GATHER = "gather"
    VECTOR = "vector"
    KV_UPDATE = "kv_update"
    COLLECTIVE = "collective"
    P2P = "p2p"
    PD_KV_TRANSFER = "pd_kv_transfer"
    AF_ACTIVATION_TRANSFER = "af_activation_transfer"
    MEMCPY = "memcpy"
    KV_OFFLOAD = "kv_offload"


@dataclass(frozen=True)
class OperatorNode:
    node_id: str
    kind: OperatorType
    pool_name: str
    shape: Mapping[str, int]
    dtype: Optional[str] = None
    variant: Optional[str] = None
    rank: Optional[int] = None
    attributes: Mapping[str, object] = None

    def accepts_bf16_tiled_reference(self) -> bool:
        """Select declared dense BF16 matrix programs with compatible operands."""
        attrs = self.attributes
        if (self.kind not in (OperatorType.LINEAR, OperatorType.LM_HEAD, OperatorType.ROUTER)
                or self.dtype != "bf16" or self.variant not in ("gemm", "gemv", "batched_gemm")
                or not {"weight_dtype", "weight_group_size", "has_bias"}.issubset(attrs)
                or attrs["weight_dtype"] != "bf16" or attrs["weight_group_size"] != 0
                or attrs["has_bias"] is not False or "weight_quantization" in attrs):
            return False
        if "output_dtype" in attrs and attrs["output_dtype"] not in (None, "bf16"):
            return (attrs["output_dtype"] == "fp32" and self.variant == "gemm" and self.shape["b"] == 1
                    and (self.kind is OperatorType.LINEAR or self.kind is OperatorType.ROUTER
                         and "gate_linear_source" in attrs and attrs["gate_linear_source"] == "vllm_0_30_cuda_cutedsl")
                    and "trans_b" in attrs and attrs["trans_b"] is True)
        if self.kind is OperatorType.ROUTER:
            # The separate BF16 logits projection uses the ordinary linear
            # operands. Fused scoring and route selection have their own ABI.
            return (self.variant == "gemm" and self.shape["b"] == 1
                    and "trans_b" in attrs and attrs["trans_b"] is True
                    and "score_function" not in attrs and "topk_method" not in attrs)
        if self.variant == "batched_gemm":
            return ("bmm_operand_views" in attrs or
                    "source_bmm_contiguous_operands" in attrs and attrs["source_bmm_contiguous_operands"] is True)
        return self.shape["b"] == 1

    def with_attributes(self, attributes: Mapping[str, object], *, node_id: str | None = None):
        """Derive annotations while sharing already validated immutable geometry."""
        if type(self) is not OperatorNode:
            raise TypeError("annotation derivation requires a canonical OperatorNode")
        if type(attributes) is not dict and type(attributes) is not MappingProxyType and not isinstance(attributes, Mapping):
            raise TypeError("workload attributes must be a mapping")
        identity = self.node_id if node_id is None else node_id
        if not isinstance(identity, str) or not identity:
            raise ValueError("workload node_id must be a non-empty string")
        # Recorded frames need independent public node objects, but a slot
        # with no attribute writes can share its already owned immutable
        # mapping.  A caller-supplied mapping, including an equal
        # MappingProxyType, still crosses the ordinary snapshot boundary.
        owned_attributes = (self.attributes if attributes is self.attributes
            else MappingProxyType(dict(attributes)))
        derived = object.__new__(OperatorNode)
        state = derived.__dict__
        state.update(self.__dict__)
        state["node_id"] = identity
        state["attributes"] = owned_attributes
        if "_field_update_capsule" in state:
            del state["_field_update_capsule"]
        return derived

    def _on_tensor_rank(self, node_id, rank, attributes):
        """Keep validated geometry, without carrying another lane's source receipts."""
        if type(self) is not OperatorNode or type(attributes) is not dict:
            raise TypeError("tensor rank binding requires a canonical node and its current fields")
        if type(node_id) is not str or not node_id or type(rank) is not int or rank < 0:
            raise ValueError("tensor rank binding requires a named node and a physical rank")
        derived = object.__new__(OperatorNode)
        derived.__dict__.update(node_id=node_id, kind=self.kind, pool_name=self.pool_name,
            shape=self.shape, dtype=self.dtype, variant=self.variant, rank=rank,
            attributes=MappingProxyType(attributes.copy()))
        return derived

    def _update_parent(self):
        """Inspect a template's frozen key types once per owned mapping pair."""
        if "_update_signature" in self.__dict__:
            state = self._update_signature
            if (self.shape is state[5] and self.attributes is state[6]
                    and self.kind is state[0] and self.pool_name is state[1]
                    and self.dtype is state[2] and self.variant is state[3] and self.rank is state[4]):
                return state
        if (type(self.shape) is not MappingProxyType or type(self.attributes) is not MappingProxyType
                or not all(type(k) is str and type(v) is int for k, v in self.shape.items())
                or not all(type(k) is str for k in self.attributes)):
            return None
        state = (self.kind, self.pool_name, self.dtype, self.variant, self.rank, self.shape, self.attributes)
        object.__setattr__(self, "_update_signature", state)
        return state

    def with_updates(self, shape_updates, attribute_updates, *, node_id=None, compose=False):
        """Derive owned fields and record their actual immutable write facts."""
        if type(compose) is not bool:
            raise TypeError("source write composition must be an explicit boolean")
        signature = self._update_parent() if type(self) is OperatorNode else None
        native = signature is not None and type(shape_updates) is dict and type(attribute_updates) is dict
        if native:
            # Validate the actual writes in order. Shape and attribute
            # updates are often small and need no concatenated key tuple.
            for key, value in shape_updates.items():
                if type(key) is not str or not key or type(value) is not int or value < 0:
                    native = False
                    break
            for key in attribute_updates:
                if type(key) is not str or not key:
                    native = False
                    break
        identity = self.node_id if node_id is None else node_id
        if not isinstance(identity, str) or not identity:
            raise ValueError("workload node_id must be a non-empty string")
        if not native:
            shape = dict(self.shape); shape.update(shape_updates)
            attributes = dict(self.attributes); attributes.update(attribute_updates)
            return replace(self, node_id=identity, shape=shape, attributes=attributes)
        shape = self.shape
        if shape_updates:
            values = self.shape.copy()
            values.update(shape_updates)
            shape = MappingProxyType(values)
        attributes = self.attributes.copy()
        attributes.update(attribute_updates)
        derived = object.__new__(OperatorNode)
        state = derived.__dict__
        state.update(self.__dict__)
        del state["_update_signature"]
        state["node_id"] = identity
        state["shape"] = shape
        state["attributes"] = MappingProxyType(attributes)
        # Keep the original recorded node alive only through its source owner.
        # Chained annotation passes must not lose their write facts when an
        # intermediate derived node is released.
        # Complete source bindings retain their immediate template parent.
        # Only explicit repeated-body/annotation composition flattens writes.
        lineage = _operator_node_field_updates_read(self) if compose else None
        parent, shapes, attrs = ((self, (), ()) if lineage is None else lineage)
        capsule = (_NODE_FIELD_UPDATE_MARKER, weakref.ref(parent), weakref.ref(derived),
            tuple(dict.fromkeys((*shapes, *shape_updates))) if shapes else tuple(shape_updates),
            tuple(dict.fromkeys((*attrs, *attribute_updates))) if attrs else tuple(attribute_updates),
            shape, derived.attributes,
            signature if parent is self else
            (parent.kind, parent.pool_name, parent.dtype, parent.variant, parent.rank,
                parent.shape, parent.attributes))
        state["_field_update_capsule"] = capsule
        return derived

    def __post_init__(self) -> None:
        for name in ("node_id", "pool_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"workload {name} must be a non-empty string")
        if type(self.kind) is not OperatorType:
            object.__setattr__(self, "kind", OperatorType(self.kind))
        # DMA nodes carry their geometry in attributes. For plain source
        # dictionaries check all dimensions in one pass, including zero.
        if type(self.shape) is dict and (not self.shape or all(
                type(key) is str and key and type(value) is int and value >= 0
                for key, value in self.shape.items())):
            normalized_shape = self.shape.copy()
        else:
            if not isinstance(self.shape, Mapping):
                raise TypeError("workload shape must be a mapping")
            invalid_shape_keys = [
                name for name in self.shape if not isinstance(name, str) or not name
            ]
            if invalid_shape_keys:
                raise TypeError(
                    "workload shape keys must be non-empty strings: "
                    f"{invalid_shape_keys}")
            invalid_shape_types = {
                name: value for name, value in self.shape.items()
                if isinstance(value, bool) or not isinstance(value, int)
            }
            if invalid_shape_types:
                raise TypeError(
                    f"workload shape dimensions must be integers: "
                    f"{invalid_shape_types}")
            normalized_shape = dict(self.shape)
            if any(value < 0 for value in normalized_shape.values()):
                raise ValueError("workload shape dimensions cannot be negative")
        object.__setattr__(self, "shape", MappingProxyType(normalized_shape))
        for name in ("dtype", "variant"):
            value = getattr(self, name)
            if value is not None and (
                    not isinstance(value, str) or not value.strip()):
                raise ValueError(
                    f"workload {name} must be a non-empty string or null")
        if self.rank is not None:
            if isinstance(self.rank, bool) or not isinstance(self.rank, int):
                raise TypeError("workload rank must be an integer or null")
            if self.rank < 0:
                raise ValueError("workload rank cannot be negative")
        if type(self.attributes) is dict:
            attributes = self.attributes.copy()
        elif self.attributes is None:
            attributes = {}
        elif isinstance(self.attributes, Mapping):
            attributes = dict(self.attributes)
        else:
            raise TypeError("workload attributes must be a mapping or null")
        object.__setattr__(self, "attributes", MappingProxyType(attributes))


_NODE_FIELD_UPDATE_MARKER = object()


def _node_update_source_unchanged():
    if OperatorNode is not _NODE_UPDATE_CANONICAL_TYPE:
        return False
    members = vars(OperatorNode)
    if tuple(members) != _NODE_UPDATE_CLASS_KEYS:
        return False
    for name, member in _NODE_UPDATE_CLASS_MEMBERS:
        if members[name] is not member:
            return False
    namespace = globals()
    for name, function, code, defaults, kwdefaults in _NODE_UPDATE_FUNCTION_SOURCE:
        if (name not in namespace or namespace[name] is not function or function.__code__ is not code
                or function.__defaults__ != defaults or function.__kwdefaults__ != kwdefaults):
            return False
    for function, code, defaults, kwdefaults in _NODE_UPDATE_METHOD_SOURCE:
        if (function.__code__ is not code or function.__defaults__ != defaults
                or function.__kwdefaults__ != kwdefaults):
            return False
    return True


def _operator_node_field_updates_read(node):
    """Read an owned capsule in an already source-checked synchronous batch."""
    if type(node) is not OperatorNode or "_field_update_capsule" not in node.__dict__:
        return None
    capsule = node.__dict__["_field_update_capsule"]
    if type(capsule) is not tuple or len(capsule) != 8 or capsule[0] is not _NODE_FIELD_UPDATE_MARKER:
        return None
    _, parent_reference, node_reference, shapes, attributes, shape, attrs, signature = capsule
    if (type(parent_reference) is not weakref.ReferenceType or type(node_reference) is not weakref.ReferenceType
            or type(shapes) is not tuple or type(attributes) is not tuple
            or node_reference() is not node or node.shape is not shape or node.attributes is not attrs):
        return None
    parent = parent_reference()
    if (type(parent) is not OperatorNode
            or not (node.kind is parent.kind is signature[0]
                    and node.pool_name is parent.pool_name is signature[1]
                    and node.dtype is parent.dtype is signature[2]
                    and node.variant is parent.variant is signature[3]
                    and node.rank is parent.rank is signature[4])
            or parent.shape is not signature[5] or parent.attributes is not signature[6]):
        return None
    return parent, shapes, attributes


def _operator_node_field_updates(node):
    """Return exact owner-issued field writes under the frozen-node contract."""
    if not _node_update_source_unchanged():return None
    return _operator_node_field_updates_read(node)


_NODE_UPDATE_CANONICAL_TYPE = OperatorNode
_NODE_UPDATE_CLASS_KEYS = tuple(vars(OperatorNode))
_NODE_UPDATE_CLASS_MEMBERS = tuple(vars(OperatorNode).items())
_NODE_UPDATE_FUNCTION_SOURCE = tuple((name, globals()[name], globals()[name].__code__,
    globals()[name].__defaults__, globals()[name].__kwdefaults__) for name in (
        "_node_update_source_unchanged", "_operator_node_field_updates", "_operator_node_field_updates_read"))
_NODE_UPDATE_METHOD_SOURCE = tuple((member, member.__code__, member.__defaults__,
    None if member.__kwdefaults__ is None else dict(member.__kwdefaults__))
    for member in vars(OperatorNode).values() if type(member) is FunctionType)


@dataclass(frozen=True)
class OperatorEdge:
    source: str
    destination: str
    kind: str = "data"

    def __post_init__(self) -> None:
        self._validate_fields(self.source, self.destination, self.kind)

    @staticmethod
    def _validate_fields(source, destination, kind):
        """Check a joined dependency even when only Host order is requested."""
        if not isinstance(source, str) or not source:
            raise ValueError("workload edge source must be a non-empty string")
        if not isinstance(destination, str) or not destination:
            raise ValueError("workload edge destination must be a non-empty string")
        if not isinstance(kind, str) or not kind:
            raise ValueError("workload edge kind must be a non-empty string")
        if kind not in ("data", "barrier", "ready", "completion"):
            raise ValueError(f"unknown workload edge kind: {kind!r}")


@dataclass(frozen=True)
class OperatorBlockRepeat:
    """One materialized block template plus exact recurrence edges."""

    block_id: str
    node_ids: Tuple[str, ...]
    repeat_count: int
    feedback_edges: Tuple[OperatorEdge, ...]
    trace_node_ids: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id:
            raise ValueError("workload block repeat ID must be non-empty")
        if not isinstance(self.node_ids, (list, tuple)):
            raise TypeError("workload block repeat node IDs must be a sequence")
        node_ids = tuple(self.node_ids)
        if (not node_ids
                or any(not isinstance(node_id, str) or not node_id
                       for node_id in node_ids)):
            raise ValueError(
                "workload block repeat node IDs must be non-empty strings")
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("workload block repeat node IDs must be unique")
        if (isinstance(self.repeat_count, bool)
                or not isinstance(self.repeat_count, int)
                or self.repeat_count < 2):
            raise ValueError(
                "workload block repeat count must be an integer >= 2")
        if not isinstance(self.feedback_edges, (list, tuple)):
            raise TypeError(
                "workload block repeat feedback edges must be a sequence")
        feedback_edges = tuple(self.feedback_edges)
        if any(not isinstance(edge, OperatorEdge) for edge in feedback_edges):
            raise TypeError(
                "workload block repeat feedback requires OperatorEdge objects")
        known = set(node_ids)
        if any(
                edge.source not in known or edge.destination not in known
                for edge in feedback_edges):
            raise ValueError(
                "workload block feedback edges must stay inside the template")
        if not isinstance(self.trace_node_ids, (list, tuple)):
            raise TypeError(
                "workload block repeat trace node IDs must be a sequence")
        trace_node_ids = tuple(
            (template_id, tuple(logical_ids))
            for template_id, logical_ids in self.trace_node_ids
        )
        template_ids = []
        logical_ids = []
        for template_id, occurrences in trace_node_ids:
            if template_id not in known:
                raise ValueError(
                    "workload block trace node is outside the template")
            if (len(occurrences) != self.repeat_count
                    or occurrences[0] != template_id
                    or any(not isinstance(node_id, str) or not node_id
                           for node_id in occurrences)):
                raise ValueError(
                    "workload block trace node occurrences must cover every "
                    "logical repeat")
            template_ids.append(template_id)
            logical_ids.extend(occurrences)
        if len(template_ids) != len(set(template_ids)):
            raise ValueError(
                "workload block trace template node IDs must be unique")
        if len(logical_ids) != len(set(logical_ids)):
            raise ValueError(
                "workload block logical trace node IDs must be unique")
        object.__setattr__(self, "node_ids", node_ids)
        object.__setattr__(self, "feedback_edges", feedback_edges)
        object.__setattr__(self, "trace_node_ids", trace_node_ids)


class _ParameterNodes(Mapping):
    """Ordered, read-only graph view of the current invocation's field writes.

    Local and joined graphs have separate node orders and collective nodes.
    They share only the updates to their identical, non-collective nodes.
    """

    def __init__(self, base, updates, materialized):
        self.base = base
        self.updates = updates
        self.materialized = materialized
        self._ordered = None

    def __iter__(self):
        return iter(self.base)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, name):
        original = self.base[name]
        if name not in self.updates:
            return original
        if name not in self.materialized:
            shape, attrs = self.updates[name]
            self.materialized[name] = original.with_updates(dict(shape), dict(attrs))
        return self.materialized[name]

    def copy(self):
        result = self.base.copy()
        for name in self.updates:
            result[name] = self[name]
        return result

    def ordered(self):
        if self._ordered is None:
            self._ordered = tuple(self.copy().values())
        return self._ordered


@dataclass(frozen=True)
class StepOperatorGraph:
    nodes: Tuple[OperatorNode, ...]
    edges: Tuple[OperatorEdge, ...]
    block_repeats: Tuple[OperatorBlockRepeat, ...]
    _is_node_binding: bool = field(init=False, repr=False, compare=False, default=False)
    _nodes_by_id: Mapping[str, OperatorNode] = field(
        init=False, repr=False, compare=False)
    _predecessors_by_id: Mapping[str, Tuple[str, ...]] = field(
        init=False, repr=False, compare=False)
    _topological_node_ids: Tuple[str, ...] = field(
        init=False, repr=False, compare=False)

    def __init__(self, nodes: Iterable[OperatorNode],
                 edges: Iterable[OperatorEdge] = (),
                 block_repeats: Iterable[OperatorBlockRepeat] = ()):
        object.__setattr__(self, "_is_node_binding", False)
        node_tuple = tuple(nodes)
        edge_tuple = tuple(edges)
        block_repeat_tuple = tuple(block_repeats)
        if not node_tuple:
            raise ValueError("StepOperatorGraph requires at least one node")
        by_id = {node.node_id: node for node in node_tuple}
        if len(by_id) != len(node_tuple):
            raise ValueError("workload node IDs must be unique")
        # Preserve both insertion orders, including duplicate edges. The
        # topological queue can consume the validated successors directly.
        predecessors = {name: [] for name in by_id}
        successors = {name: [] for name in by_id}
        for edge in edge_tuple:
            if edge.source not in successors or edge.destination not in predecessors:
                raise ValueError(f"workload edge references an unknown node: {edge}")
            if edge.source == edge.destination:
                raise ValueError("workload self-edges are not allowed")
            predecessors[edge.destination].append(edge.source)
            successors[edge.source].append(edge.destination)
        if any(
                not isinstance(repeat, OperatorBlockRepeat)
                for repeat in block_repeat_tuple):
            raise TypeError(
                "StepOperatorGraph block repeats require OperatorBlockRepeat objects")
        block_ids = [repeat.block_id for repeat in block_repeat_tuple]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("workload block repeat IDs must be unique")
        repeated_node_ids = []
        for repeat in block_repeat_tuple:
            unknown = set(repeat.node_ids).difference(by_id)
            if unknown:
                raise ValueError(
                    "workload block repeat references unknown nodes: "
                    f"{sorted(unknown)}")
            repeated_node_ids.extend(repeat.node_ids)
        if len(repeated_node_ids) != len(set(repeated_node_ids)):
            raise ValueError(
                "workload nodes cannot belong to multiple block repeats")
        object.__setattr__(self, "nodes", node_tuple)
        object.__setattr__(self, "edges", edge_tuple)
        object.__setattr__(self, "block_repeats", block_repeat_tuple)
        object.__setattr__(self, "_nodes_by_id", MappingProxyType(by_id))
        object.__setattr__(
            self, "_predecessors_by_id", MappingProxyType({
                node_id: tuple(source_ids)
                for node_id, source_ids in predecessors.items()
            }))
        object.__setattr__(
            self, "_topological_node_ids", self._compute_topological_order(successors))

    def __getattribute__(self, name):
        if name in ("nodes", "edges", "block_repeats"):
            state = object.__getattribute__(self, "__dict__")
            if name in ("nodes", "edges") and "_sink_projection" in state:
                body, nodes, tail, links, exports = state["_sink_projection"]
                if state[name] is (nodes if name == "nodes" else links):
                    if name not in exports:
                        exports[name] = body.nodes + tail if name == "nodes" else body.edges + links
                    return exports[name]
            if "_native_source_frame" in state:
                frame = state["_native_source_frame"]
                return frame.public_nodes() if name == "nodes" else frame.public_topology(name)
            if name == "edges" and "_edge_source" in state:
                original = state["_edge_source"]
                if state["edges"] is vars(original)["edges"]:
                    return original.edges
            if "_eager_occurrence" in state:
                occurrence = state["_eager_occurrence"]
                if name == "nodes" and state["nodes"] is occurrence.nodes:
                    return occurrence.nodes.ordered()
                if name == "edges" and state["edges"] is occurrence.edges:
                    return occurrence.ordered_edges()
            if name == "nodes" and "_parameter_groups" in state and type(state["nodes"]) is _ParameterNodes:
                return state["nodes"].ordered()
            if (name == "nodes" and "_compiled_mm_sites" in state
                    and state["nodes"] is state["_nodes_by_id"]):
                if "_compiled_nodes" not in state:
                    state["_compiled_nodes"] = tuple(state["nodes"].values())
                return state["_compiled_nodes"]
        return object.__getattribute__(self, name)

    @property
    def node_binding(self):
        """Identity of the current ordered node set, independent of inspection."""
        if (("_eager_occurrence" in vars(self) or "_sink_projection" in vars(self)
                or "_compiled_mm_sites" in vars(self)) and vars(self)["nodes"] is self._nodes_by_id):
            return self._nodes_by_id
        if "_parameter_groups" in self.__dict__:
            return self._nodes_by_id if self.__dict__["nodes"] is self._parameter_groups[1] else self.nodes
        return self.nodes

    @property
    def node_count(self):
        binding = self.node_binding
        if "_sink_projection" in vars(self) and binding is self._sink_projection[1]:
            # _append_sinks checked disjoint IDs and extended this order once.
            # Counting the ChainMap would reproduce every step-qualified name.
            return len(self._topological_node_ids)
        return len(binding)

    @property
    def edge_count(self):
        """Renaming step ports preserves the cardinality of the recorded DAG."""
        if "_sink_projection" in vars(self) and vars(self)["edges"] is self._sink_projection[3]:
            return self._sink_projection[0].edge_count + len(self._sink_projection[3])
        return len(vars(self)["edges"])

    @property
    def source_model_execution_version(self):
        """Optional validated caller context, separate from recorded nodes."""
        return self.__dict__["_source_model_execution_version"] if "_source_model_execution_version" in self.__dict__ else None

    def has_bound_model_execution_version(self, version):
        """Derived graphs inherit caller context, but only unchanged nodes retain its validation."""
        return (self.source_model_execution_version == version
                and "_versioned_nodes" in vars(self) and self._versioned_nodes is self.node_binding)

    def bind_model_execution_version(self, version):
        """Bind caller provenance without rewriting immutable source frames."""
        if not isinstance(version, str) or not version:
            raise ValueError("model source version must be explicit and nonempty")
        if self.source_model_execution_version is not None and self.source_model_execution_version != version:
            raise ValueError("workload graph source version disagrees with its actual model caller")
        nodes = self.node_binding
        check = None
        if "_version_updates" in self.__dict__:
            issued, changed = self._version_updates
            if issued is nodes:
                check = changed
        if check is None:
            check = self.nodes
        if any("source_model_execution_version" in node.attributes
                and node.attributes["source_model_execution_version"] != version for node in check):
            raise ValueError("workload node source version disagrees with its actual model caller")
        object.__setattr__(self, "_source_model_execution_version", version)
        object.__setattr__(self, "_versioned_nodes", nodes)

    def with_bf16_tiled_reference(self):
        """Select the tiled BF16 reference for eligible GEMM and BMM calls."""
        return self.with_nodes(
            node.with_attributes({"launch_strategy": "heuristic", **node.attributes, "bf16_gemm_model": "tiled_reference"})
            if node.accepts_bf16_tiled_reference() else node for node in self.nodes)

    def with_compiled_mm_out(self, rows: int, *, runtime_mode: str, mixed_batch: bool,
                             captured_nodes: frozenset[str] | None = None):
        """Bind this invocation's packed mm.out calls to its actual source segments."""
        from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
        from .traced_forward import _EagerOccurrence
        from .traced_operators import COMPILED_DENSE_PROJECTION_ROLES, COMPILED_FFN_ROLES

        if (type(rows) is not int or rows <= 0 or type(mixed_batch) is not bool
                or runtime_mode not in ("NONE", "FULL", "PIECEWISE")
                or (runtime_mode == "NONE") != (captured_nodes is None)
                or captured_nodes is not None and (type(captured_nodes) is not frozenset or not captured_nodes)):
            raise ValueError("compiled mm.out requires physical rows and matching source capture segments")
        batch = runtime_mode, mixed_batch
        roles = COMPILED_DENSE_PROJECTION_ROLES if captured_nodes is None else COMPILED_FFN_ROLES
        # Qualified names are already available without constructing all the
        # current tensor ports. Only an intact occurrence can supply them.
        occurrence = self._eager_occurrence if "_eager_occurrence" in vars(self) else None
        lazy = (not _BYPASS_REUSE.get() and type(self) is StepOperatorGraph
            and type(occurrence) is _EagerOccurrence and occurrence.matches(self))
        capture = lazy and occurrence.projection is not None and not occurrence.nodes.cache
        selected = occurrence.compiled_matrices(rows, captured_nodes, batch) if capture else None
        if selected is None:
            candidates = (self.node(name) for name in self._nodes_by_id
                if name.rsplit(":", 1)[-1] in roles and (captured_nodes is None or name in captured_nodes)
            ) if lazy else self.nodes
            selected = self._select_compiled_matrices(candidates, rows, captured_nodes, roles, batch)
            if capture and occurrence.nodes.cache:
                occurrence.remember_compiled_matrices(rows, captured_nodes, batch, selected)
        if not selected:
            return self
        if lazy:
            # Replacing a subset of existing keys preserves insertion order.
            # Keep each untouched node owned by the original occurrence.
            view = ChainMap(selected, self._nodes_by_id)
            result = self._bind_ordered_nodes(view, view)
            object.__setattr__(result, "nodes", result._nodes_by_id)
        else:
            result = self.with_nodes(selected[node.node_id] if node.node_id in selected else node for node in self.nodes)
        if "_eager_occurrence" in vars(self) or "_native_source_frame" in vars(self):
            # Preserve the actual ABI decision, including the captured subset.
            # Other graph edits must never inherit these source permissions.
            object.__setattr__(result, "_compiled_mm_sites",
                (weakref.ref(result), self, vars(result)["nodes"], vars(result)["edges"], frozenset(selected), batch))
        return result

    def _select_compiled_matrices(self, candidates, rows, captured_nodes, roles, batch):
        selected = {}
        for node in candidates:
            attrs = node.attributes
            if ((captured_nodes is None or node.node_id in captured_nodes)
                    and node.kind is OperatorType.LINEAR and node.variant == "gemm" and node.dtype == "bf16"
                    and node.node_id.rsplit(":", 1)[-1] in roles
                    and node.shape["b"] == 1 and node.shape["m"] == rows
                    and "source_compiled_mm_packed_k" in attrs):
                # SymbolicLinear checked the offset and strides on the actual
                # input and weight. Check tensor identity again on each binding.
                inputs = attrs["symbolic_tensor_inputs"]
                outputs = attrs["symbolic_tensor_outputs"]
                parameters = attrs["symbolic_parameter_inputs"]
                if (type(inputs) is not tuple or type(outputs) is not tuple
                        or len(inputs) != 2 or parameters != (inputs[1],) or inputs[0] == inputs[1]
                        or len(outputs) != 1 or outputs[0] in inputs
                        or any(type(port) is not str or not port for port in (*inputs, *outputs))):
                    raise ValueError("compiled mm.out requires separate input, weight and output tensor ports")
                selected[node.node_id] = self._compiled_projection(node, batch)
        return selected

    def _compiled_mm_binding(self):
        """Return the exact source and selected sites of this annotation."""
        if "_compiled_mm_sites" not in vars(self):
            return None
        reference, original, nodes, edges, selected, batch = self._compiled_mm_sites
        if (reference() is not self or vars(self)["nodes"] is not nodes or vars(self)["edges"] is not edges
                or self.block_repeats != original.block_repeats
                or self.source_model_execution_version != original.source_model_execution_version):
            return None
        return original, selected, batch

    @staticmethod
    def _compiled_projection(node, batch):
        mode, mixed = batch
        return node.with_attributes({**node.attributes,
            "source_compiled_mm_mode": mode, "source_compiled_mm_mixed": mixed,
            "source_compiled_mm_role": node.node_id.rsplit(":", 1)[-1]})

    def with_cuda_norm_source(self, source_launch_inputs=None):
        """Bind the vLLM CUDA RMSNorm variant to its recorded input layout."""
        if self.source_model_execution_version not in ("vllm_0_27_1", "vllm_0_30_0"):
            raise ValueError("CUDA Norm declaration requires the vLLM0.27.1 or 0.30 graph version")

        return self.with_nodes(self._cuda_norm_node(node, self.source_model_execution_version, source_launch_inputs)
            for node in self.nodes)

    @staticmethod
    def _cuda_norm_node(node, version, source_launch_inputs=None):
        attrs = node.attributes
        if node.kind is not OperatorType.NORM or node.variant not in ("rmsnorm", "add_rmsnorm"):
            return node
        v3 = version == "vllm_0_27_1"
        storage = "vllm_c_cuda" if v3 else "vllm_0_30_vllm_c_cuda"
        matches_storage = "source_storage_profile" in attrs and attrs["source_storage_profile"] == storage
        if v3 and (node.dtype != "bf16" or not matches_storage
                or not {"model_source_profile", "model_execution_version", "source_projection_only",
                    "symbolic_tensor_inputs", "symbolic_tensor_outputs", "symbolic_parameter_inputs"}.issubset(attrs)
                or attrs["model_source_profile"] != "vllm_0_27_1_deepseek_v3_sync_fp8"
                or attrs["source_projection_only"] is not True or attrs["model_execution_version"] != version):
            raise ValueError("CUDA Norm requires the traced vLLM0.27.1 V3 wrapper and tensor ports")
        if "source_input_layout" not in attrs or not matches_storage:
            if "source_batch_invariant" in attrs and "symbolic_tensor_inputs" in attrs:
                raise ValueError("declared CUDA Norm branch requires its traced wrapper and layout")
            return node
        if "symbolic_tensor_inputs" in attrs or "symbolic_tensor_outputs" in attrs:
            # SymbolicRMSNorm records final stride for the plain wrapper.
            # Gamma is the last input. Fused Norm mutates both activations.
            fused = node.variant == "add_rmsnorm"
            inputs, outputs = attrs["symbolic_tensor_inputs"], attrs["symbolic_tensor_outputs"]
            if (attrs["source_input_layout"] != ("contiguous" if fused else "unit_final_stride")
                    or len(inputs) != (3 if fused else 2) or inputs[-1:] != attrs["symbolic_parameter_inputs"]
                    or v3 and (len(set(inputs)) != len(inputs)
                        or any(type(port) is not str or not port for port in (*inputs, *outputs)))
                    or (outputs != inputs[:-1] if fused else len(outputs) != 1 or outputs[0] in inputs)):
                raise ValueError("CUDA Norm layout or residual ports conflict with the traced wrapper")
        if (source_launch_inputs is not None and node.node_id in source_launch_inputs
                or "source_batch_invariant" in attrs and attrs["source_batch_invariant"] is not False
                or "model_execution_version" in attrs and attrs["model_execution_version"] != version):
            raise ValueError("runtime Norm declaration conflicts with per-step source or version")
        return node.with_attributes({**attrs, "model_execution_version": version,
                                     "source_batch_invariant": False})

    def with_nodes(self, nodes: Iterable[OperatorNode]):
        """Bind validated nodes to the same complete, ordered dependency DAG."""
        if type(self) is not StepOperatorGraph:
            raise TypeError("graph binding requires a canonical StepOperatorGraph")
        nodes = tuple(nodes)
        if any(type(node) is not OperatorNode for node in nodes):
            raise TypeError("graph binding requires canonical OperatorNode objects")
        if (len(nodes) != len(self.nodes)
                or any(node.node_id != original.node_id
                    for node, original in zip(nodes, self.nodes))):
            raise ValueError("graph binding must preserve every node ID and its order")
        return self._bind_ordered_nodes(nodes, {node.node_id: node for node in nodes})

    def bind_rank_parameters(self, ranks, updates, *, collectives=()):
        """Apply disjoint field writes to matching local and joined nodes.

        Validate the actual writes at issue time. The ordered public tuples
        and individual nodes are materialized on demand from those same
        immutable packets. A version write requires ordinary node binding.
        """
        if any(type(graph) is not StepOperatorGraph or "_native_source_frame" in vars(graph)
               or "_parameter_groups" in vars(graph) for graph in (self, *ranks)):
            raise TypeError("rank parameters require ordinary canonical graphs")
        joined, local = self._nodes_by_id, tuple(graph._nodes_by_id for graph in ranks)
        materialized, all_updates, groups = {}, {}, []
        per_rank = tuple({} for _ in ranks)
        for targets, shape, attrs in updates:
            if (type(targets) is not tuple or not targets or type(shape) is not dict or type(attrs) is not dict
                    or any(type(k) is not str or not k or type(v) is not int or v < 0 for k, v in shape.items())
                    or any(type(k) is not str or not k for k in attrs)
                    or "source_model_execution_version" in attrs):
                raise ValueError("invalid parameter writes to a recorded workload")
            packet = MappingProxyType(shape.copy()), MappingProxyType(attrs.copy())
            names = []
            for slot, name in targets:
                if (type(slot) is not int or not 0 <= slot < len(local) or type(name) is not str
                        or name in all_updates or name not in joined or name not in local[slot]
                        or joined[name] is not local[slot][name] or type(joined[name]) is not OperatorNode):
                    raise ValueError("rank parameters must identify unique shared workload nodes")
                per_rank[slot][name] = all_updates[name] = packet
                names.append(name)
            groups.append((tuple(names), *packet))
        # A joined collective and its local submissions have different IDs
        # and tensor ports. Only their current invocation identity is shared.
        for name, submissions, invocation in collectives:
            if (name in all_updates or joined[name].kind is not OperatorType.COLLECTIVE
                    or type(invocation) is not str or not invocation):
                raise ValueError("collective parameters require a unique reduction and invocation")
            prior = joined[name].attributes["moe_invocation_id"]
            packet = MappingProxyType({}), MappingProxyType({"moe_invocation_id": invocation})
            participants = joined[name].attributes["participants"]
            submitted = []
            for graph, writes, key in zip(local, per_rank, submissions, strict=True):
                if key is None:
                    # A pipeline reduction has no local submission on other stages.
                    continue
                if (key in writes or key in joined or graph[key].kind is not OperatorType.COLLECTIVE
                        or graph[key].attributes["participants"] != participants
                        or graph[key].attributes["moe_invocation_id"] != prior):
                    raise ValueError("collective parameters disagree with the local submission")
                submitted.append(graph[key].rank)
                writes[key] = packet
            if tuple(submitted) != participants:
                raise ValueError("collective parameters must cover every participating rank in order")
            all_updates[name] = packet
            groups.append(((name,), *packet))
        bound = tuple(graph._parameter_graph(row, {} if collectives else materialized, None)
                      for graph, row in zip(ranks, per_rank, strict=True))
        return self._parameter_graph(all_updates, materialized, tuple(groups)), bound

    def _parameter_graph(self, updates, materialized, groups):
        view = _ParameterNodes(self._nodes_by_id, MappingProxyType(updates), materialized)
        derived = self._bind_ordered_nodes(view, view)
        object.__setattr__(derived, "_parameter_groups", (self, view, groups))
        if "_versioned_nodes" in vars(self) and self._versioned_nodes is self.nodes:
            object.__setattr__(derived, "_version_updates", (derived.node_binding, ()))
        return derived

    def rebind_parameters(self, template):
        """Apply already checked source writes to the same DAG with static annotations."""
        original, view, groups = self._parameter_groups
        if original.edges is not template.edges or original.block_repeats is not template.block_repeats:
            raise ValueError("source parameters require the original dependency graph")
        return template._parameter_graph(view.updates, {}, groups)

    def parameter_groups(self, template):
        """Return intact writes, including checks on every exposed node."""
        if "_parameter_groups" not in vars(self):
            return None
        original, view, groups = self._parameter_groups
        if (original is not template or type(view) is not _ParameterNodes or self.__dict__["nodes"] is not view
                or view.base is not template._nodes_by_id or groups is None):
            return None
        for name, node in view.materialized.items():
            if name not in view.updates:
                return None
            record = _operator_node_field_updates_read(node)
            shape, attrs = view.updates[name]
            if (record is None or node.node_id != name or record[0] is not view.base[name]
                    or record[1] != tuple(shape) or record[2] != tuple(attrs)
                    or any(node.shape[k] is not v for k, v in shape.items())
                    or any(node.attributes[k] is not v for k, v in attrs.items())):
                return None
        return groups

    @property
    def nodes_by_id(self):
        return self._nodes_by_id

    def append_sinks(self, nodes, edges):
        """Append independent sinks without sorting the entire DAG again.

        FIFO order is enqueue order. A sink is released by its last
        predecessor, in that predecessor's outgoing-edge order. Original
        edges precede all new edges, so a simultaneous release still keeps
        the old prefix. Earlier sinks use the ordinary full graph builder.
        """
        return self._append_sinks(nodes, edges, versioned_frame=None)

    def _append_sinks(self, nodes, edges, *, versioned_frame):
        # Only the transfer owner can verify a still-private model binding.
        native = (versioned_frame is not None and "_native_source_frame" in vars(self)
            and self._native_source_frame is versioned_frame)
        tail, links = tuple(nodes), tuple(edges)
        def full():
            return StepOperatorGraph(self.nodes + tail, self.edges + links, self.block_repeats)
        if (type(self) is not StepOperatorGraph or self.block_repeats or not tail
                or ("_native_source_frame" in self.__dict__ and not native)
                or any(type(node) is not OperatorNode for node in tail)
                or any(type(edge) is not OperatorEdge for edge in links)):
            return full()
        incoming = {node.node_id: [] for node in tail}
        model_nodes = self._nodes_by_id
        if len(incoming) != len(tail) or any(name in model_nodes for name in incoming):
            return full()
        position = {name: i for i, name in enumerate(self._topological_node_ids)}
        release = {name: (-1, i) for i, name in enumerate(incoming)}
        for edge_index, edge in enumerate(links):
            if edge.source not in position or edge.destination not in incoming:
                return full()
            incoming[edge.destination].append(edge.source)
            release[edge.destination] = max(release[edge.destination], (position[edge.source], edge_index))
        last = self._predecessors_by_id[self._topological_node_ids[-1]]
        if last and min(release.values())[0] < max(map(position.__getitem__, last)):
            return full()
        if native or ("_eager_occurrence" in vars(self) and self._eager_occurrence.matches(self)):
            # Keep the model ports intact. Export their step-qualified objects
            # only if a caller asks for the complete DAG. ChainMap preserves
            # the prefix insertion order and the new names are disjoint.
            nodes = MappingProxyType(ChainMap({node.node_id: node for node in tail}, model_nodes))
            parents = MappingProxyType(ChainMap({name: tuple(ids) for name, ids in incoming.items()},
                self._predecessors_by_id))
            graph = object.__new__(StepOperatorGraph)
            graph.__dict__.update(nodes=nodes, edges=links, block_repeats=(), _is_node_binding=False,
                _nodes_by_id=nodes, _predecessors_by_id=parents,
                _topological_node_ids=self._topological_node_ids + tuple(sorted(release, key=release.__getitem__)),
                _sink_projection=(self, nodes, tail, links, {}))
            if native or ("_versioned_nodes" in vars(self) and self._versioned_nodes is self.node_binding):
                object.__setattr__(graph, "_version_updates", (nodes, tail))
            return graph
        by_id = model_nodes.copy()
        by_id.update((node.node_id, node) for node in tail)
        parents = self._predecessors_by_id.copy()
        parents.update((name, tuple(values)) for name, values in incoming.items())
        graph = object.__new__(StepOperatorGraph)
        object.__setattr__(graph, "_is_node_binding", False)
        object.__setattr__(graph, "nodes", self.nodes + tail)
        object.__setattr__(graph, "edges", self.edges + links)
        object.__setattr__(graph, "block_repeats", ())
        object.__setattr__(graph, "_nodes_by_id", MappingProxyType(by_id))
        object.__setattr__(graph, "_predecessors_by_id", MappingProxyType(parents))
        object.__setattr__(graph, "_topological_node_ids", self._topological_node_ids
                           + tuple(sorted(release, key=release.__getitem__)))
        return graph

    def with_node_updates(self, updates):
        """Replace validated nodes in their existing insertion order."""
        if type(self) is not StepOperatorGraph or type(updates) is not dict:
            raise TypeError("graph updates require a canonical graph and node dictionary")
        if any(type(node) is not OperatorNode or type(name) is not str or name != node.node_id
               or name not in self._nodes_by_id for name, node in updates.items()):
            raise ValueError("node updates must preserve the existing graph identities")
        if "_native_source_frame" in self.__dict__:
            return self.with_nodes(updates[node.node_id] if node.node_id in updates else node for node in self.nodes)
        by_id = self._nodes_by_id.copy()
        by_id.update(updates)
        bound = self._bind_ordered_nodes(tuple(by_id.values()), by_id)
        # Only the exact node tuple which successfully passed the caller
        # version check can supply an already validated unchanged subset.
        if "_versioned_nodes" in self.__dict__ and self._versioned_nodes is self.nodes:
            object.__setattr__(bound, "_version_updates", (bound.nodes, tuple(updates.values())))
        return bound

    def _bind_ordered_nodes(self, nodes, by_id):
        derived = object.__new__(StepOperatorGraph)
        derived.__dict__.update(self.__dict__)
        if "_sink_projection" in vars(self):
            del derived.__dict__["_sink_projection"]
            object.__setattr__(derived, "edges", self.edges)
        for name in ("_versioned_nodes", "_version_updates", "_terminal_kv", "_glm_decode_binding",
                "_eager_occurrence", "_parameter_groups", "_compiled_mm_sites", "_compiled_nodes"):
            if name in derived.__dict__:
                del derived.__dict__[name]
        # Annotation writes preserve every endpoint. Keep public edge
        # materialization lazy on frames used only for launch selection.
        if "_native_source_frame" in vars(self) or "_eager_occurrence" in vars(self):
            object.__setattr__(derived, "_edge_source", self)
        object.__setattr__(derived, "block_repeats", self.block_repeats)
        if "_ep_source_binding" in derived.__dict__:
            del derived.__dict__["_ep_source_binding"]
        if "_native_source_frame" in derived.__dict__:
            del derived.__dict__["_native_source_frame"]
        object.__setattr__(derived, "nodes", nodes)
        object.__setattr__(derived, "_is_node_binding", True)
        object.__setattr__(derived, "_nodes_by_id", MappingProxyType(by_id))
        return derived

    @property
    def logical_node_count(self) -> int:
        return self.node_count + sum(
            (repeat.repeat_count - 1) * len(repeat.node_ids)
            for repeat in self.block_repeats
        )

    @property
    def logical_edge_count(self) -> int:
        repeated_edges = 0
        for repeat in self.block_repeats:
            node_ids = set(repeat.node_ids)
            internal_edge_count = sum(
                1 for edge in self.edges
                if edge.source in node_ids and edge.destination in node_ids
            )
            repeated_edges += (repeat.repeat_count - 1) * (
                internal_edge_count + len(repeat.feedback_edges))
        return len(self.edges) + repeated_edges

    def node(self, node_id: str) -> OperatorNode:
        # Native source frames keep the graph topology immutable while the
        # current invocation is represented by frame overlays. Resolve the
        # live node before falling back to the static lookup so lowering after
        # a topology inspection cannot reuse a prior step's payload.
        frame = self.__dict__.get("_native_source_frame")
        if frame is not None:
            try:
                return frame.node(node_id)
            except KeyError:
                pass
        try:
            return self._nodes_by_id[node_id]
        except KeyError as exc:
            raise KeyError(node_id) from exc

    def data_adjacency(self):
        """Index only data edges, preserving order and duplicate producers.

        Ordered rebinding preserves node IDs and shares the same immutable
        edges. No node payload or per-invocation routing is cached here.
        """
        if "_native_source_frame" in vars(self):
            from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
            from .traced_forward import _NativeSourceFrame
            frame = self._native_source_frame
            # Once exported, these edges belong to the current invocation.
            # A scratch-space hazard can also change their order or endpoints.
            if (not _BYPASS_REUSE.get() and type(frame) is _NativeSourceFrame
                    and frame.graph_reference() is self and "edges" not in frame.exported_topology
                    and frame.owner() is not None and vars(self)["edges"] is frame.workload_contract[1]
                    and frame.template.edges is frame.workload_contract[1]):
                return frame.template.data_adjacency()
        if "_data_adjacency" not in vars(self) or self._data_adjacency[0] is not self.edges:
            successors = {name: [] for name in self._nodes_by_id}
            predecessors = {name: [] for name in self._nodes_by_id}
            for edge in self.edges:
                if edge.kind == "data":
                    successors[edge.source].append(edge.destination)
                    predecessors[edge.destination].append(edge.source)
            indices = tuple(MappingProxyType({key: tuple(row) for key, row in adjacency.items()})
                for adjacency in (successors, predecessors))
            object.__setattr__(self, "_data_adjacency", (self.edges, indices))
        return self._data_adjacency[1]

    def predecessors(self, node_id: str) -> Tuple[str, ...]:
        parents = self._predecessors_by_id
        return parents[node_id] if node_id in parents else ()

    def incoming_edges(self, node_id: str) -> Tuple[OperatorEdge, ...]:
        """Ordered, typed edges for collective port validation."""
        edges = self.edges
        if "_incoming_edges" not in vars(self) or self._incoming_edges[0] is not edges:
            incoming = {}
            for edge in edges:
                if edge.destination not in incoming:
                    incoming[edge.destination] = []
                incoming[edge.destination].append(edge)
            index = MappingProxyType({name: tuple(row) for name, row in incoming.items()})
            object.__setattr__(self, "_incoming_edges", (edges, index))
        index = self._incoming_edges[1]
        return index[node_id] if node_id in index else ()

    def topological_order(self) -> Tuple[str, ...]:
        return self._topological_node_ids

    def summary_order(self) -> Tuple[str, ...]:
        """Canonical ready-queue tie break of the folded summary scheduler.

        Sort successor IDs independently of the input ports. The full
        rebuild uses the same dispatch rule without sharing any calls.
        """
        successors = {node.node_id: [] for node in self.nodes}
        for edge in self.edges:
            successors[edge.source].append(edge.destination)
        for row in successors.values():
            row.sort()
        return self._compute_topological_order(successors)

    def _compute_topological_order(self, successors) -> Tuple[str, ...]:
        indegree = {name: len(parents) for name, parents in self._predecessors_by_id.items()}
        ready = deque(name for name, count in indegree.items() if count == 0)
        order = []
        while ready:
            current = ready.popleft()
            order.append(current)
            for successor in successors[current]:
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    ready.append(successor)
        if len(order) != len(self.nodes):
            raise ValueError("StepOperatorGraph must be acyclic")
        return tuple(order)


@runtime_lru_cache(maxsize=512)
def _source_layer(node_id):
    labels = [part for part in node_id.split(":")
        if part.startswith("layer-") and part[6:].isascii() and part[6:].isdecimal()]
    return int(labels[0][6:]) if len(labels) == 1 else None


@runtime_lru_cache(maxsize=512)
def _relative_layer_id(value, layer):
    parts = value.split(":")
    return ":".join("layer-" + str(int(part[6:]) - layer)
        if part.startswith("layer-") and part[6:].isascii() and part[6:].isdecimal()
        else part for part in parts)


@runtime_lru_cache(maxsize=256)
def _source_layer_family_id(value):
    """Normalize only namespace fields that do not define layer topology."""
    parts = value.split(":")
    normalized = []
    for index, part in enumerate(parts):
        if part.startswith("layer-") and part[6:].isascii() and part[6:].isdecimal():
            normalized.append("layer-<family>")
        elif (part.startswith(("prefill-", "decode-"))
                and part.split("-", 1)[1].isascii()
                and part.split("-", 1)[1].isdecimal()):
            normalized.append("<pool>")
        elif part.startswith("rank-") and part[5:].isascii() and part[5:].isdecimal():
            normalized.append("rank-<rank>")
        elif (index and parts[index - 1] == "vllm"
                and part.isascii() and part.isdecimal()):
            normalized.append("<step>")
        else:
            normalized.append(part)
    return ":".join(normalized)


_SOURCE_REPEAT_TOPOLOGY_CACHE_SIZE = 32


# The cache is bounded and retains only immutable edge tuples, ordered node
# IDs/kinds and the normalized topology.
_SOURCE_LAYER_FAMILY_TOPOLOGY_CACHE = OrderedDict()


def _source_layer_family_topology(graph):
    """Return an immutable layer-family DAG key without dynamic node payloads."""
    if type(graph) is not StepOperatorGraph:
        return None
    state = vars(graph)
    if "_source_layer_family_topology" in state:
        return state["_source_layer_family_topology"]
    if (graph.block_repeats
            or any(type(node) is not OperatorNode for node in graph.nodes)):
        return None
    # A source-bound graph is rebuilt for each step while its immutable edge
    # tuple is commonly shared.  The normalized family topology depends on
    # the ordered node IDs/kinds and on that edge tuple, not on the per-step
    # node payloads.  Reuse the normalized result across those graph views,
    # retaining the edge tuple to make an ``id`` collision impossible.  The
    # short names/kinds check still closes the cache if a caller supplies a
    # different node binding with the same edge object.
    edges_object = graph.edges
    edge_key = id(edges_object)
    cached = _SOURCE_LAYER_FAMILY_TOPOLOGY_CACHE.get(edge_key)
    if cached is not None:
        retained_edges, names, kinds, result = cached
        current_nodes = graph.nodes
        if (retained_edges is edges_object
                and len(current_nodes) == len(names)
                and all(node.node_id == name and node.kind is kind
                        for node, name, kind in zip(current_nodes, names, kinds, strict=True))):
            _SOURCE_LAYER_FAMILY_TOPOLOGY_CACHE.move_to_end(edge_key)
            object.__setattr__(graph, "_source_layer_family_topology", result)
            return result
        del _SOURCE_LAYER_FAMILY_TOPOLOGY_CACHE[edge_key]
    nodes = graph.nodes
    names = tuple(node.node_id for node in nodes)
    kinds = tuple(node.kind for node in nodes)
    layer_labels = tuple(_source_layer(name) for name in names)
    positions = {name: index for index, name in enumerate(names)}
    try:
        edges = tuple((positions[edge.source], positions[edge.destination], edge.kind)
            for edge in edges_object)
    except KeyError:
        return None
    normalized_nodes = tuple((_source_layer_family_id(node.node_id), node.kind.value)
        for node in nodes)
    # Keep numeric layer labels in the immutable key.  The family IDs above
    # deliberately erase layer numbers, but compaction binding also relies on
    # each layer's ordered node positions.
    result = normalized_nodes, edges, layer_labels
    _SOURCE_LAYER_FAMILY_TOPOLOGY_CACHE[edge_key] = (edges_object, names, kinds, result)
    _SOURCE_LAYER_FAMILY_TOPOLOGY_CACHE.move_to_end(edge_key)
    if len(_SOURCE_LAYER_FAMILY_TOPOLOGY_CACHE) > _SOURCE_REPEAT_TOPOLOGY_CACHE_SIZE:
        _SOURCE_LAYER_FAMILY_TOPOLOGY_CACHE.popitem(last=False)
    object.__setattr__(graph, "_source_layer_family_topology", result)
    return result


@runtime_lru_cache(maxsize=_SOURCE_REPEAT_TOPOLOGY_CACHE_SIZE)
def _source_repeat_structure(nodes, edges):
    """Compile only the exact relative DAG; physical contracts remain live."""
    labels = tuple(_source_layer(name) for name, _ in nodes)
    layers, incoming = {}, {}
    for index, label in enumerate(labels):
        if label is not None:
            if label not in layers:
                layers[label], incoming[label] = [], []
            layers[label].append(index)
    for source, destination, kind in edges:
        label = labels[destination]
        if label is not None:
            incoming[label].append((source, destination, kind))

    ordered = tuple(sorted(layers))
    structures = []
    for label in ordered:
        # A destination and its intra-layer parents already have the same
        # relative ID in the node list. Only outside parents need a new name.
        relative = {index: _relative_layer_id(nodes[index][0], label) for index in layers[label]}
        ports = []
        for source, destination, kind in incoming[label]:
            if source not in relative:
                relative[source] = _relative_layer_id(nodes[source][0], label)
            ports.append((relative[source], relative[destination], kind))
        members = tuple((relative[index], nodes[index][1]) for index in layers[label])
        # Source recorders can emit inputs in absolute ID order. Layer 9
        # sorts after 10; such a rename does not change the dependency DAG.
        # Keep other input orders distinct, including reversed data ports.
        inputs = {}
        for (source, destination, _), edge in zip(incoming[label], ports, strict=True):
            if destination not in inputs:
                inputs[destination] = []
            inputs[destination].append((nodes[source][0], edge))
        ordered_inputs = []
        for destination in layers[label]:
            if destination in inputs:
                row = inputs[destination]
                by_id = row == sorted(row)
                values = tuple(edge for _, edge in row)
                ordered_inputs.append((by_id, tuple(sorted(values)) if by_id else values))
        structures.append((label, (members, tuple(sorted(ports, key=lambda edge: edge[0])),
                                   tuple(ordered_inputs))))
    return labels, tuple((label, tuple(layers[label])) for label in ordered), tuple(structures)


@runtime_lru_cache(maxsize=_SOURCE_REPEAT_TOPOLOGY_CACHE_SIZE)
def _source_repeat_layout(nodes, edges, candidates):
    """Compile index-only recurrence layout for an exact DAG and live groups."""
    layer_labels, layer_entries, _ = _source_repeat_structure(nodes, edges)
    layers = dict(layer_entries)
    selected = []
    for group in candidates:
        members = set(group)
        feedback_inputs, closed_inputs = set(), set()
        for source, destination, _ in edges:
            left, right = layer_labels[source], layer_labels[destination]
            if left in members and ((right in members and right - left not in (0, 1))
                    or (right not in members and left != group[-1])):
                break
            # Logical expansion replaces the first layer's external ports
            # with one consecutive group of feedback inputs. Keep a split
            # group explicit so an internal port never moves across them.
            if right == group[0]:
                if left != right:
                    if destination in closed_inputs:
                        break
                    feedback_inputs.add(destination)
                elif destination in feedback_inputs:
                    closed_inputs.add(destination)
        else:
            selected.append(group)
    if not selected:
        return None

    owner, renamed, repeats = {}, {}, []
    for number, group in enumerate(selected):
        template = layers[group[0]]
        for layer in group:
            for original, base in zip(layers[layer], template, strict=True):
                owner[original] = number
                renamed[original] = base
        feedback = {}
        for source, destination, kind in edges:
            left, right = layer_labels[source], layer_labels[destination]
            if left in group and right in group and right == left + 1:
                feedback[renamed[source], renamed[destination], kind] = None
        if not feedback:
            return None
        repeats.append((template, len(group), tuple(feedback),
            tuple((node, tuple(layers[layer][index] for layer in group))
                for index, node in enumerate(template))))

    retained = tuple(index for index in range(len(nodes))
        if index not in renamed or renamed[index] == index)
    compact_edges = {}
    for source, destination, kind in edges:
        source_group = owner[source] if source in owner else None
        destination_group = owner[destination] if destination in owner else None
        if source_group is not None and source_group == destination_group:
            if layer_labels[source] != layer_labels[destination] or renamed[source] != source:
                continue
        elif destination_group is not None and renamed[destination] != destination:
            continue
        source = renamed[source] if source in renamed else source
        destination = renamed[destination] if destination in renamed else destination
        compact_edges[source, destination, kind] = None
    return retained, tuple(compact_edges), tuple(repeats)




def _materialize_source_layer_layout(graph, layout):
    """Materialize current nodes from an immutable recurrence index layout."""
    # ``StepOperatorGraph.nodes`` resolves a native source frame to its
    # current materialized nodes.  Avoid a second frame lookup for each node.
    current_nodes = tuple(graph.nodes)
    names = tuple(node.node_id for node in current_nodes)
    retained, compact_edges, repeat_layouts = layout
    repeats = tuple(OperatorBlockRepeat(
        names[template[0]] + ":source-layer-repeat", tuple(names[index] for index in template),
        count, tuple(OperatorEdge(names[source], names[destination], kind)
            for source, destination, kind in feedback),
        tuple((names[node], tuple(names[index] for index in occurrences))
            for node, occurrences in trace))
        for template, count, feedback, trace in repeat_layouts)
    compact = StepOperatorGraph(tuple(current_nodes[index] for index in retained),
        tuple(OperatorEdge(names[source], names[destination], kind)
            for source, destination, kind in compact_edges), repeats)
    if (compact.logical_node_count != graph.logical_node_count
            or compact.logical_edge_count != graph.logical_edge_count):
        return graph
    if graph.source_model_execution_version is not None:
        compact.bind_model_execution_version(graph.source_model_execution_version)
    return compact


def _materialize_source_layer_repeats(graph, candidates):
    """Materialize a current graph from a validated layer recurrence layout."""
    names = tuple(node.node_id for node in graph.nodes)
    positions = {name: index for index, name in enumerate(names)}
    nodes = tuple((node.node_id, node.rank) for node in graph.nodes)
    edges = tuple((positions[edge.source], positions[edge.destination], edge.kind)
        for edge in graph.edges)
    layout = _source_repeat_layout(nodes, edges, candidates)
    if layout is None:
        return graph
    return _materialize_source_layer_layout(graph, layout)

def compact_source_layer_repeats(graph: StepOperatorGraph, node_contracts: Mapping) -> StepOperatorGraph:
    """Compress equal live layer contracts using the exact source dependency DAG.

    The cached layout contains only relative node indices. Physical contracts
    are compared again on every invocation, and all source IDs, nodes, repeats,
    and logical edge counts are bound and checked against the current graph.
    """
    if graph.block_repeats or set(node_contracts) != {node.node_id for node in graph.nodes}:
        return graph
    names = tuple(node.node_id for node in graph.nodes)
    prefix = commonprefix(names)
    prefix = prefix[:prefix.rfind(":") + 1]
    if any(part.startswith("layer-") and part[6:].isascii() and part[6:].isdecimal()
            for part in prefix.split(":")):
        prefix = ""
    positions = {name: index for index, name in enumerate(names)}
    nodes = tuple((node.node_id[len(prefix):], node.rank) for node in graph.nodes)
    edges = tuple((positions[edge.source], positions[edge.destination], edge.kind) for edge in graph.edges)
    _, layer_entries, structure_entries = _source_repeat_structure(nodes, edges)
    if len(layer_entries) < 3:
        return graph
    ordered = tuple(label for label, _ in layer_entries)
    structures = dict(structure_entries)
    signatures = {layer: tuple(node_contracts[names[index]] for index in indices)
        for layer, indices in layer_entries}
    candidates, position = [], 0
    while position < len(ordered):
        start, stop = position, position + 1
        while (stop < len(ordered) and ordered[stop] == ordered[stop - 1] + 1
                and structures[ordered[stop]] == structures[ordered[start]]
                and signatures[ordered[stop]] == signatures[ordered[start]]):
            stop += 1
        if stop - start >= 2:
            candidates.append(tuple(ordered[start:stop]))
        position = stop
    return _materialize_source_layer_repeats(graph, tuple(candidates))


class _SourceLayerCompaction:
    """One last validated source DAG layout; every physical contract stays live."""

    def __init__(self, graph, contracts, compact):
        self.predecessors = graph._predecessors_by_id
        from .traced_forward import _source_bound_topology
        self.edges = _source_bound_topology(graph)[0]
        self.ranks = tuple(node.rank for node in graph.nodes)
        layers = {}
        for node in graph.nodes:
            layer = _source_layer(node.node_id)
            if layer is not None:
                if layer not in layers:
                    layers[layer] = []
                layers[layer].append(node.node_id)
        self.layers = tuple(tuple(layers[layer]) for layer in sorted(layers))
        self.relations = self._relations(contracts)
        self.template = compact

    def _relations(self, contracts):
        signatures = tuple(tuple(contracts[name] for name in layer) for layer in self.layers)
        return tuple(left == right for left, right in zip(signatures, signatures[1:]))

    def bind(self, graph, contracts):
        from .traced_forward import _source_bound_topology
        if (type(graph) is not StepOperatorGraph or graph.block_repeats
                or graph._predecessors_by_id is not self.predecessors
                or graph.source_model_execution_version != self.template.source_model_execution_version
                or _source_bound_topology(graph)[0] is not self.edges
                or len(graph.nodes) != len(contracts)
                or any(node.rank != rank for node, rank in zip(graph.nodes, self.ranks, strict=True))
                or self._relations(contracts) != self.relations):
            return None
        # with_nodes preserves the complete verified compact topology, repeat
        # count and original logical trace IDs. Nodes are always current.
        return self.template.with_nodes(graph.node(node.node_id) for node in self.template.nodes)


class _LayerFamilyCompaction:
    """Immutable recurrence skeleton keyed by normalized Transformer topology."""

    def __init__(self, graph, contracts, compact):
        self.topology = _source_layer_family_topology(graph)
        self.source_model_execution_version = graph.source_model_execution_version
        names = tuple(node.node_id for node in graph.nodes)
        positions = {name: index for index, name in enumerate(names)}
        nodes = tuple((node.node_id, node.rank) for node in graph.nodes)
        edges = tuple((positions[edge.source], positions[edge.destination], edge.kind)
            for edge in graph.edges)
        _, entries, _ = _source_repeat_structure(nodes, edges)
        ordered = tuple(label for label, _ in entries)
        layer_positions = {label: index for index, label in enumerate(ordered)}
        groups = []
        for repeat in compact.block_repeats:
            labels = sorted({
                _source_layer(name)
                for _, occurrences in repeat.trace_node_ids
                for name in occurrences
                if _source_layer(name) is not None
            })
            if len(labels) < 2 or any(label not in layer_positions for label in labels):
                continue
            groups.append(tuple(layer_positions[label] for label in labels))
        self.groups = tuple(groups)
        self._source_layer_entries = entries
        # The normalized topology proves that node order, relative IDs, and
        # edge positions are unchanged on a warm bind. Keep only the index
        # layout. Current nodes and all dynamic contracts are materialized
        # afresh by bind().
        candidates = tuple(tuple(ordered[position] for position in group)
            for group in self.groups)
        nodes = tuple((node.node_id, node.rank) for node in graph.nodes)
        edges = tuple((positions[edge.source], positions[edge.destination], edge.kind)
            for edge in graph.edges)
        self.layout = _source_repeat_layout(nodes, edges, candidates)

    def bind(self, graph, contracts):
        if (self.topology is None or _source_layer_family_topology(graph) != self.topology
                or graph.source_model_execution_version != self.source_model_execution_version
                or set(contracts) != {node.node_id for node in graph.nodes}
                or not self.groups or self.layout is None):
            return None
        names = tuple(node.node_id for node in graph.nodes)
        for group in self.groups:
            signatures = [
                tuple(contracts[names[index]]
                    for index in self._source_layer_entries[position][1])
                for position in group
            ]
            if not signatures or any(signature != signatures[0] for signature in signatures[1:]):
                return None
        return _materialize_source_layer_layout(graph, self.layout)
