"""CPU symbolic eager forward tracing into the existing workload/storage contracts.

No tensor payloads or weights are allocated. Python references retain symbolic
storage exactly as the described forward does; graph records retain IDs only.
This models synchronous CPython eager scopes, not compiler liveness, asynchronous
GPU retirement, allocator reservation, or undocumented library workspace.
"""

from dataclasses import asdict, dataclass, field, fields, replace
from collections.abc import Mapping, MutableMapping, Sequence
from types import MappingProxyType
from collections import OrderedDict, defaultdict
from copy import copy
from functools import cached_property, lru_cache, wraps

from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE, _FAST_GLM_PP, check_serving_options, source_lookup
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import sys
import weakref
import operator
from math import prod, isfinite

from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_workload import fa3_dynamic_split_vector
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import (
    DTYPE_BYTES, VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM, VLLM_TORCH_SYMM_MEM_ALLREDUCE,
    vllm_mnnvl_fused_allreduce_rmsnorm_payload_supported,
    vllm_torch_symm_mem_allreduce_payload_supported,
)
from astermind.engine.compute.uni3sim.src.kernel.memory_access import AddressLevel, MemoryAllocation, TensorView, U64_MAX, region_end
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import (
    CollectiveConfig, SourceCollective, PipelineP2PConfig, SourcePipeline, worker_role_operator_group, worker_role_phase,
)
from .step_operator_graph import OperatorEdge, StepOperatorGraph, OperatorType, OperatorNode, _operator_node_field_updates, _operator_node_field_updates_read, _node_update_source_unchanged
from .source_checks_native import source_checks


def _frame_rebinding(value, prefix, view_counter, bound_names, collective_prefixes=()):
    """Compile binding leaves without a recursive closure retaining its frame."""
    if isinstance(value, str):
        if (value in bound_names or value == prefix or value.startswith(prefix + ":")
                or value == view_counter or value.startswith(view_counter + ":")
                or any(value == item or value.startswith(item + ":") for item in collective_prefixes)):
            return lambda rename: rename(value)
        return None
    if isinstance(value, (tuple, list, Mapping)):
        items = value.items() if isinstance(value, Mapping) else enumerate(value)
        changes = tuple((key, program) for key, item in items
            if (program := _frame_rebinding(item, prefix, view_counter, bound_names,
                collective_prefixes)) is not None)
        if not changes:
            return None
        if (type(value) is tuple and len(changes) == len(value)
                and all(type(item) is str for item in value)):
            # Ordered tensor ports consist entirely of renamed IDs. Keep
            # mixed or nested records on the general field-wise program.
            return lambda rename: tuple(map(rename, value))

        def apply(rename):
            result = dict(value) if isinstance(value, Mapping) else list(value)
            for key, program in changes:
                result[key] = program(rename)
            return tuple(result) if isinstance(value, tuple) else result

        return apply
    return None


class _ModuleFrameStorage(MutableMapping):
    """Exact source storage records, materialized only when a consumer reads them.

    Dead internal views/allocations need no Python contract objects during
    execution. Their original event IDs and typed geometry remain expandable;
    live output handles use the ordinary TensorView/MemoryAllocation owners.
    """
    def __init__(self, values, kind, stats):
        self.rows, self.kind, self.stats = dict(values), kind, stats

    def __len__(self): return len(self.rows)
    def __iter__(self): return iter(self.rows)
    def __contains__(self, name): return name in self.rows
    def __setitem__(self, name, value): self.rows[name] = value
    def __delitem__(self, name): del self.rows[name]

    def __getitem__(self, name):
        value = self.rows[name]
        if type(value) is tuple:
            template, rename, events = value
            if self.kind == "allocation":
                value = template.with_lifetime(name, events[template.allocated_event],
                    None if template.freed_event is None else events[template.freed_event])
            else:
                value = template.with_identity(name, rename(template.allocation_id))
            self.rows[name] = value
            self.stats[self.kind + "_materialized"] += 1
        return value

    @classmethod
    def tensor_rank_views(cls, source, names, stats):
        """Keep each current peer's aliases expandable at its own ports."""
        result = cls({}, "view", stats)
        rename = names.__getitem__
        result.rows = {names[name]: (view, rename, None) for name, view in source.items()}
        stats["view_bound"] += len(result)
        return result

    def view_backings(self):
        """Check all aliases without allocating unobserved view descriptors."""
        if self.kind != "view":
            raise TypeError("view backings require a view table")
        for name, value in self.rows.items():
            if type(value) is tuple:
                template, rename, _ = value
                yield name, rename(template.allocation_id)
            else:
                yield name, value.allocation_id

    def bind(self, name, template, rename, events):
        self.rows[name] = (template, rename, events)
        self.stats[self.kind + "_bound"] += 1

    def copy(self):
        result = object.__new__(_ModuleFrameStorage)
        result.rows, result.kind, result.stats = dict(self.rows), self.kind, self.stats
        return result


def _module_storage_snapshot(values):
    return values.copy() if type(values) is _ModuleFrameStorage else dict(values)


class _ForwardModuleFrame:
    """Detached metadata program recorded from one actual source invocation."""

    def __init__(self, trace, prefix, arguments, result, before):
        self.supported = False
        if (not isinstance(result, tuple) or not result
                or any(not isinstance(value, ForwardTensor) for value in result)
                or not before["persistent"] <= trace._persistent_ids
                or before["checkpoints"] != trace._checkpoints
                or before["workspaces"] != trace._workspace_capacities
                or before["captures"] != len(trace._captures)
                or not before["collectives"] <= trace._collective_ids
                or before["group"] is None and before["collectives"] != trace._collective_ids):
            return
        self.collectives = frozenset(trace._collective_ids - before["collectives"])
        self.collective_records = None
        self.collective_sequence = ()
        self.collective_prefix = None
        self.collective_sequence_prefix = None
        self.edges = tuple(trace._edges[before["edges"]:])
        self.collective_entry = None
        if before["group"] is not None:
            group, sequence_length, submissions, group_prefix = before["group"]
            rank = trace.rank
            self.collective_sequence_prefix = group_prefix[len(group.namespace) + 1:]
            self.collective_records = tuple(
                (identifier, group._contracts[identifier], group._layouts[identifier], current[rank])
                for identifier, current in group._submissions.items()
                if rank in current and (identifier not in submissions or submissions[identifier] != current[rank]))
            self.collective_sequence = tuple(group._sequences[rank][sequence_length:])
            self.collective_prefix = group_prefix
            if (len(self.collective_records) != len(self.collectives)
                    or len(self.collective_sequence) != len(self.collectives)):
                return
            if self.collective_sequence and sequence_length:
                # The group appends its barrier after tensor dependencies.
                # Only that edge follows the stream when its original source
                # also happened to produce a module argument.
                ids = group._sequence_ids[rank]
                previous = trace.qualify(ids[sequence_length - 1])
                first = trace.qualify(ids[sequence_length])
                for edge in reversed(self.edges):
                    if edge.kind == "barrier" and edge.source == previous and edge.destination == first:
                        self.collective_entry = edge
                        break
                else:
                    return
        self.persistent = frozenset(trace._persistent_ids - before["persistent"])
        self.prefix = prefix
        self.dependencies = before["dependencies"]
        self.arguments = tuple(None if value is None else value.view for value in arguments)
        self.readonly_views = frozenset(self.arguments[index].view_id
            for index in before["readonly_arguments"])
        self.readonly_allocations = frozenset(self.arguments[index].allocation_id
            for index in before["readonly_arguments"])
        self.argument_writers = tuple(None if value is None else before["writers"][value.view.allocation_id]
            for value in arguments)
        self.outputs = tuple((value.view.view_id,
            next((index for index, argument in enumerate(arguments) if value is argument), None))
            for value in result)
        self.nodes = tuple(trace._nodes.values())[before["nodes"]:]
        self.views = tuple(trace._views[name] for name in trace._views if name not in before["views"])
        # Logical prefix views of a padded allocation bind to valid rows,
        # even if the captured operator itself reads the whole allocation.
        self.active_prefix_views = tuple(view.view_id for view in self.views
            if view.view_id in trace._active_prefix_views)
        self.allocations = tuple(trace._allocations[name] for name in trace._allocations if name not in before["allocations"])
        self.events = tuple((event, *event.split(":", 2)[1:]) for event in trace._events[before["events"]:])
        if any(kind not in ("allocate", "return", "free") for _, kind, _ in self.events):
            return
        self.view_counter = trace.qualify("view")
        bound_names = {name for view in self.arguments if view is not None
            for name in (view.view_id, view.allocation_id)}
        bound_names.update(writer for writer in self.argument_writers if writer is not None)
        bound_names.update(self.dependencies)

        collective_prefixes = (() if self.collective_prefix is None else
            (self.collective_prefix, trace.qualify(self.collective_prefix)))
        self.node_rebindings = tuple((node, tuple((name, program) for name, value in node.attributes.items()
            if (program := _frame_rebinding(value, prefix, self.view_counter, bound_names,
                collective_prefixes)) is not None))
            for node in self.nodes)
        self.names = tuple((name, before["names"][name] if name in before["names"] else None, value)
            for name, value in trace._names.items() if name not in before["names"] or value != before["names"][name])
        ports = set()
        written = set()
        for node in self.nodes:
            for field in ("symbolic_tensor_inputs", "symbolic_tensor_outputs", "symbolic_tensor_controls", "symbolic_parameter_inputs"):
                if field in node.attributes:
                    ports.update(node.attributes[field])
            written.update(trace._views[name].allocation_id for name in node.attributes["symbolic_tensor_outputs"])
        touched = {trace._views[name].allocation_id for name in ports}
        touched.update(view.allocation_id for view in self.views)
        touched.update(allocation.allocation_id for allocation in self.allocations)
        self.external_views = tuple(before["views"][name] for name in ports if name in before["views"])
        self.external = {name: (before["allocations"][name], before["references"][name],
            before["writers"][name], before["readers"][name])
            for name in touched if name in before["allocations"]}
        if (self.readonly_allocations.intersection(written)
                or any(view.allocation_id in self.readonly_allocations for view in self.views)
                or any(value.view.allocation_id in self.readonly_allocations for value in result)):
            return
        self.writers = {name: trace._writers[name] for name in touched}
        self.readers = {name: set(trace._readers[name]) for name in touched}
        self.written = written
        output_views = {name for name, argument in self.outputs if argument is None}
        counts = {}
        for name in output_views:
            storage = trace._views[name].allocation_id
            if storage not in counts:
                counts[storage] = 0
            counts[storage] += 1
        for name in touched:
            expected = counts[name] if name in counts else 0
            if name in self.external:
                expected += before["references"][name]
                if name not in written and not before["readers"][name] <= trace._readers[name]:
                    return
            if trace._references[name] != expected:
                return
        self.supported = True
        self.node_templates = {node.node_id: node for node in self.nodes}
        for node in self.nodes:
            if type(node) is OperatorNode:
                object.__setattr__(node, "_module_source_frame", weakref.ref(self))

    def replay(self, trace, prefix, arguments, group=None, group_prefix=None, dependencies=()):
        substitutions = {}
        for source, target in zip(self.dependencies, dependencies, strict=True):
            substitutions[source] = target
        for old, old_writer, current in zip(self.arguments, self.argument_writers, arguments, strict=True):
            if old is None:
                continue
            pairs = [(old.view_id, current.view.view_id), (old.allocation_id, current.view.allocation_id)]
            if old_writer is not None:
                writer = trace._writers[current.view.allocation_id]
                if writer is None:
                    return None
                pairs.append((old_writer, writer))
            for source, target in pairs:
                if source in substitutions and substitutions[source] != target:
                    return None
                substitutions[source] = target
        old_view_start, new_view_start = None, None
        for name, initial, _ in self.names:
            if name == self.view_counter:
                old_view_start = -1 if initial is None else initial
                new_view_start = trace._names[name] if name in trace._names else -1

        local_collective_prefix = (None if self.collective_prefix is None else
            trace.qualify(self.collective_prefix))
        trace_namespace = trace.namespace

        # One bounded set of names per invocation. Ports, edges and storage
        # events share the same substitution, including deferred view reads.
        @lru_cache(maxsize=None)
        def rename(value):
            if value in substitutions:
                return substitutions[value]
            if (local_collective_prefix is not None
                    and (value == local_collective_prefix or value.startswith(local_collective_prefix + ":"))):
                result = trace_namespace + ":" + group_prefix + value[len(local_collective_prefix):]
            elif (self.collective_prefix is not None
                    and (value == self.collective_prefix or value.startswith(self.collective_prefix + ":"))):
                result = group_prefix + value[len(self.collective_prefix):]
            elif value == self.prefix or value.startswith(self.prefix + ":"):
                result = prefix + value[len(self.prefix):]
            elif old_view_start is not None and (value == self.view_counter or value.startswith(self.view_counter + ":")):
                index = 0 if value == self.view_counter else int(value[len(self.view_counter) + 1:])
                if index > old_view_start:
                    index += new_view_start - old_view_start
                    result = self.view_counter if index == 0 else self.view_counter + ":" + str(index)
                else:
                    result = value
            else:
                result = value
            return result

        def geometry(view):
            return view.offset_bytes, view.shape, view.strides_bytes, view.dtype, view.element_bytes

        for old in self.external_views:
            name = rename(old.view_id)
            if name not in trace._views:
                return None
            current_geometry, old_geometry = geometry(trace._views[name]), geometry(old)
            if ((current_geometry[1:] != old_geometry[1:]) if old.view_id in self.readonly_views
                    else current_geometry != old_geometry):
                return None
            if trace._views[name].allocation_id != rename(old.allocation_id):
                return None
        for name, (allocation, references, writer, readers) in self.external.items():
            target = rename(name)
            if target not in trace._allocations:
                return None
            actual = trace._allocations[target]
            readonly = name in self.readonly_allocations
            if (not readonly and actual.size_bytes != allocation.size_bytes or actual.memory_domain != allocation.memory_domain
                    or actual.device_id != allocation.device_id or not readonly and trace._references[target] != references
                    or trace._writers[target] != (None if writer is None else rename(writer))):
                return None
            if name in self.written and trace._readers[target] != {rename(reader) for reader in readers}:
                return None
        names = {}
        for name, initial, final in self.names:
            target = name if name == self.view_counter else rename(name)
            actual = trace._names[target] if target in trace._names else None
            if name == self.view_counter:
                names[target] = (-1 if actual is None else actual) + final - (-1 if initial is None else initial)
            else:
                if actual != initial:
                    return None
                names[target] = final
        if (any(rename(node.node_id) in trace._nodes for node in self.nodes)
                or any(rename(view.view_id) in trace._views for view in self.views)
                or any(rename(a.allocation_id) in trace._allocations for a in self.allocations)):
            return None
        collective_records = []
        if self.collective_records is not None:
            if (group is None or group_prefix is None or type(group) is not ForwardCollectiveGroup
                    or not any(trace is current for current in group.traces)):
                return None
            for identifier, contract, layout, submission in self.collective_records:
                if identifier == self.collective_prefix or identifier.startswith(self.collective_prefix + ":"):
                    target = group_prefix + identifier[len(self.collective_prefix):]
                else:
                    return None
                local_id = rename(submission)
                if target in group._submissions and trace.rank in group._submissions[target]:
                    return None
                current = contract.with_attributes(contract.attributes, node_id=target)
                if (target in group._contracts and group._contracts[target] != current
                        or target in group._layouts and group._layouts[target] != layout):
                    return None
                collective_records.append((target, current, layout, local_id))
            sequence_prefix = group_prefix[len(group.namespace) + 1:]
            collective_sequence = []
            for name in self.collective_sequence:
                if name == self.collective_sequence_prefix or name.startswith(self.collective_sequence_prefix + ":"):
                    collective_sequence.append(sequence_prefix + name[len(self.collective_sequence_prefix):])
                else:
                    return None
        events, returns = {}, {}
        position_offset = len(trace._events) - trace._next_event_ordinal
        for index, (event, kind, payload) in enumerate(self.events,
                start=trace._next_event_ordinal):
            target = rename(payload)
            events[event] = f"{index}:{kind}:{target}"
            if kind == "return":
                returns[target] = index + position_offset
        if len(events) != len(self.events):
            return None
        trace._events.extend(events.values())
        trace._return_event_positions.update(returns)
        trace._next_event_ordinal += len(self.events)
        trace._names.update(names)
        deferred_storage = bool(self.readonly_allocations)
        if deferred_storage and type(trace._allocations) is not _ModuleFrameStorage:
            trace._allocations = _ModuleFrameStorage(trace._allocations, "allocation", trace._module_frame_stats)
        if deferred_storage and type(trace._views) is not _ModuleFrameStorage:
            trace._views = _ModuleFrameStorage(trace._views, "view", trace._module_frame_stats)
        for allocation in self.allocations:
            target = rename(allocation.allocation_id)
            if deferred_storage:
                trace._allocations.bind(target, allocation, rename, events)
            else:
                trace._allocations[target] = allocation.with_lifetime(target, events[allocation.allocated_event],
                    None if allocation.freed_event is None else events[allocation.freed_event])
            trace._references[target] = 0
        trace._persistent_ids.update(rename(name) for name in self.persistent)
        for view in self.views:
            target = rename(view.view_id)
            if deferred_storage:
                trace._views.bind(target, view, rename, events)
            else:
                trace._views[target] = view.with_identity(target, rename(view.allocation_id))
            trace._view_references[target] = 0
        trace._active_prefix_views.update(rename(name) for name in self.active_prefix_views)
        for node, programs in self.node_rebindings:
            target = rename(node.node_id)
            attributes = {}
            for name, program in programs:
                attributes[name] = program(rename)
            # Replaying a module only renames ports. A source instruction
            # still has open extents, including in its storage attributes.
            if type(node) is _OperatorSite:
                trace._nodes[target] = node.with_attributes(
                    {**node.attributes, **attributes}, node_id=target)
            else:
                trace._nodes[target] = node.with_updates({}, attributes, node_id=target, compose=True)
        edges = tuple(OperatorEdge(
            trace.qualify(group._sequence_ids[trace.rank][-1]) if edge is self.collective_entry else rename(edge.source),
            rename(edge.destination), edge.kind) for edge in self.edges)
        if self.dependencies:
            # Binding external predecessors can change their lexical order.
            # Preserve call()'s data-then-barrier, sorted-source convention.
            positions = {rename(node.node_id): index for index, node in enumerate(self.nodes)}
            edges = tuple(sorted(edges, key=lambda edge: (
                positions[edge.destination], edge.kind != "data", edge.source)))
        trace._edges.extend(edges)
        if self.collective_records is not None:
            for target, contract, layout, local_id in collective_records:
                group._contracts[target] = contract
                group._layouts[target] = layout
                if target not in group._submissions:
                    group._submissions[target] = {}
                group._submissions[target][trace.rank] = local_id
            group._sequences[trace.rank].extend(collective_sequence)
            group._sequence_ids[trace.rank].extend(
                target for target, _, _, _ in collective_records)
            counts = group._invocation_counts[trace.rank]
            for name in collective_sequence:
                counts[name] = (counts[name] if name in counts else 0) + 1
        trace._collective_ids.update(rename(name) for name in self.collectives)
        for name, writer in self.writers.items():
            trace._writers[rename(name)] = None if writer is None else rename(writer)
        for name, readers in self.readers.items():
            target = rename(name)
            if name in self.external and name not in self.written:
                trace._readers[target].update(rename(reader) for reader in readers - self.external[name][3])
            else:
                trace._readers[target] = {rename(reader) for reader in readers}
        handles = {}
        result = []
        for name, argument in self.outputs:
            if argument is not None:
                result.append(arguments[argument])
            else:
                target = rename(name)
                if target not in handles:
                    handles[target] = trace._handle(trace._views[target])
                result.append(handles[target])
        return tuple(result)


_SOURCE_LAYOUT_CACHES = ContextVar("serving_source_layout_caches", default=None)
_SOURCE_LAYOUT_FACTORIES = ()


def _source_layout_cache(maxsize):
    """Keep the original bounded C LRU, owned by one experiment context."""
    def decorate(builder):
        global _SOURCE_LAYOUT_FACTORIES
        index = len(_SOURCE_LAYOUT_FACTORIES)
        _SOURCE_LAYOUT_FACTORIES += ((builder, maxsize),)
        default = lru_cache(maxsize=maxsize)(builder)

        def current():
            caches = _SOURCE_LAYOUT_CACHES.get()
            return default if caches is None else caches[index]

        @wraps(builder)
        def cached(*args, **kwargs):
            return current()(*args, **kwargs)

        cached.cache_info = lambda: current().cache_info()
        cached.cache_clear = lambda: current().cache_clear()
        cached.cache_parameters = default.cache_parameters
        return cached
    return decorate


@contextmanager
def _source_layout_cache_scope():
    caches = tuple(lru_cache(maxsize=limit)(builder)
        for builder, limit in _SOURCE_LAYOUT_FACTORIES)
    token = _SOURCE_LAYOUT_CACHES.set(caches)
    try:
        yield
    finally:
        _SOURCE_LAYOUT_CACHES.reset(token)
        for cache in caches:
            cache.cache_clear()


@_source_layout_cache(maxsize=4096)
def _source_allocation_template(device_id, memory_domain, size_bytes):
    """Reuse validated source storage geometry; each call binds fresh IDs/events."""
    return MemoryAllocation("source-allocation-layout", device_id, memory_domain,
        size_bytes, AddressLevel.OBJECT, None, None, "source-allocation-layout", None)


@_source_layout_cache(maxsize=2048)
def _dense_layout(shape, dtype):
    """Reuse a fully validated immutable layout, without retaining a trace.

    The caller checks concrete dimension types and dtype before lookup.
    New views validate their identities and reuse only validated geometry.
    """
    stride = DTYPE_BYTES[dtype]
    strides = []
    for dimension in reversed(shape):
        strides.append(stride)
        stride *= dimension
    return TensorView("layout", "layout", 0, shape, tuple(reversed(strides)), dtype, DTYPE_BYTES[dtype])


@_source_layout_cache(maxsize=4096)
def _strided_layout(shape, strides_bytes, dtype, offset_bytes):
    return TensorView("layout", "layout", offset_bytes, shape, strides_bytes, dtype, DTYPE_BYTES[dtype])


def _validate_layout_input(name, shape, dtype):
    if (not isinstance(name, str) or not name or not isinstance(shape, tuple)
            or not shape or any(type(d) is not int or d <= 0 for d in shape)):
        raise ValueError("symbolic tensors require a name and concrete positive dimensions")
    if dtype not in DTYPE_BYTES:
        raise NotImplementedError("symbolic forward requires an unpacked canonical dtype")
    if type(shape) is not tuple:
        raise TypeError("contract sequences must be immutable tuples")
    if type(dtype) is not str:
        raise ValueError("expected nonempty string")


@dataclass(frozen=True, slots=True)
class _SourceAxis:
    """An unbound positive extent times a static number of elements.

    Singleton branches use the exact constant 1. A variable extent never
    converts to an integer, so materializing a tensor or enumerating a batch
    before a request is an error.
    """
    name: str | tuple[str, ...]
    scale: int = 1
    bias: int = 0

    def __mul__(self, factor):
        if type(factor) is _SourceAxis:
            if self.bias or factor.bias:
                raise ValueError("products of affine source offsets are not extents")
            # E.g. the rejection buffer has independent batch and width.
            left = (self.name,) if type(self.name) is str else self.name
            right = (factor.name,) if type(factor.name) is str else factor.name
            return _SourceAxis(left + right, self.scale * factor.scale)
        if type(factor) is not int or factor <= 0:
            raise ValueError("source layout needs a positive static inner width")
        return _SourceAxis(self.name, self.scale * factor, self.bias * factor)

    __rmul__ = __mul__

    def __add__(self, constant):
        if type(constant) is not int:
            return NotImplemented
        return _SourceAxis(self.name, self.scale, self.bias + constant)

    __radd__ = __add__

    def __divmod__(self, divisor):
        if self.bias:
            raise ValueError("an affine byte offset is not a source extent")
        if type(divisor) is _SourceAxis and not divisor.bias and self.name == divisor.name:
            return divmod(self.scale, divisor.scale)
        if type(divisor) is int and divisor > 0 and not self.scale % divisor:
            return _SourceAxis(self.name, self.scale // divisor), 0
        raise ValueError("source row width must divide the unbound axis exactly")

    def __floordiv__(self, divisor):
        return divmod(self, divisor)[0]

    def __mod__(self, divisor):
        if self.bias and type(divisor) is int and divisor > 0 and not self.scale % divisor:
            return self.bias % divisor
        return divmod(self, divisor)[1]


@dataclass(frozen=True, slots=True)
class _SequencePorts:
    rows: int | _SourceAxis
    batch: int | _SourceAxis
    query: int | _SourceAxis
    kv: _SourceAxis
    capacity: _SourceAxis
    slots: _SourceAxis
    indices: _SourceAxis
    # The FIA wrapper selects direct K/V or the just-written page arena.
    fresh: bool | None = None
    page_tokens: int | None = None
    int32_logits: bool | None = None
    rotary_moves: tuple[str, ...] = ()
    decodes: int | _SourceAxis | None = None
    decode_rows: int | _SourceAxis | None = None
    prefill_rows: int | _SourceAxis | None = None
    prefill_batch: int | _SourceAxis | None = None
    fa3_prefill_split: bool | None = None


@dataclass(frozen=True, slots=True)
class _OperatorSite:
    """An internal source instruction. Only the bound node enters execution."""
    node_id: str
    kind: OperatorType
    pool_name: str
    shape: Mapping
    dtype: str
    variant: str
    rank: int
    attributes: Mapping

    def __post_init__(self):
        if type(self.shape) is not MappingProxyType:
            object.__setattr__(self, "shape", MappingProxyType(dict(self.shape)))
        if type(self.attributes) is not MappingProxyType:
            object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))

    accepts_bf16_tiled_reference = OperatorNode.accepts_bf16_tiled_reference

    def with_attributes(self, attributes, *, node_id=None):
        return replace(self, node_id=self.node_id if node_id is None else node_id,
            attributes=MappingProxyType(dict(attributes)))

    def with_updates(self, shape_updates, attribute_updates):
        return OperatorNode(self.node_id, self.kind, self.pool_name,
            {**self.shape, **shape_updates}, self.dtype, self.variant, self.rank,
            {**self.attributes, **attribute_updates})


@dataclass(frozen=True, slots=True)
class _ViewSite:
    view_id: str
    allocation_id: str
    offset_bytes: int | _SourceAxis
    shape: tuple
    strides_bytes: tuple
    dtype: str
    element_bytes: int

    def with_identity(self, name, allocation):
        return _ViewSite(name, allocation, self.offset_bytes, self.shape, self.strides_bytes,
            self.dtype, self.element_bytes)

    def bind(self, shape, strides, *, offset=None):
        return _bind_source_view(self, shape, strides, offset)


def _bind_source_view(view, shape, strides, offset):
    """Bind current identities to a checked layout, including resized views."""
    if type(view) is _ViewSite:
        if offset is None:
            offset = view.offset_bytes
    elif type(view) is not TensorView:
        return replace(view, shape=shape, strides_bytes=strides, offset_bytes=offset)
    # Only canonical primitives may reach the layout cache. In particular
    # bools, floats and tuple subclasses can compare equal to valid keys.
    if (not _BYPASS_REUSE.get() and type(shape) is tuple and type(strides) is tuple
            and type(offset) is int and type(view.dtype) is str and type(view.element_bytes) is int
            and view.dtype in DTYPE_BYTES and view.element_bytes == DTYPE_BYTES[view.dtype]
            and all(type(n) is int for n in shape) and all(type(n) is int for n in strides)):
        return _strided_layout(shape, strides, view.dtype, offset).with_identity(
            view.view_id, view.allocation_id)
    return TensorView(view.view_id, view.allocation_id, offset, shape, strides, view.dtype, view.element_bytes)


@dataclass(frozen=True, slots=True)
class _AllocationSite:
    allocation_id: str
    device_id: str
    memory_domain: str
    size_bytes: _SourceAxis
    allocated_event: str
    freed_event: str | None = None
    address_level = AddressLevel.OBJECT
    base_address_bytes = mapping_ref = None

    def with_lifetime(self, name, start, end):
        return replace(self, allocation_id=name, allocated_event=start, freed_event=end)

    def bind(self, size):
        return _source_allocation_template(self.device_id, self.memory_domain, size).with_lifetime(
            self.allocation_id, self.allocated_event, self.freed_event)


def _bind_source_allocation(allocation, size):
    """Only unaddressed local objects can share the allocation template."""
    if type(allocation) is _AllocationSite:
        return allocation.bind(size)
    if (type(allocation) is MemoryAllocation and allocation.address_level is AddressLevel.OBJECT
            and allocation.base_address_bytes is None and allocation.mapping_ref is None
            and type(allocation.device_id) is type(allocation.memory_domain) is str
            and type(size) is int and not _BYPASS_REUSE.get()):
        return _source_allocation_template(allocation.device_id, allocation.memory_domain, size).with_lifetime(
            allocation.allocation_id, allocation.allocated_event, allocation.freed_event)
    return replace(allocation, size_bytes=size)


def _source_dimension(extent):
    return type(extent) is _SourceAxis or type(extent) is int and extent > 0


def _release_forward_tensor(trace_reference, storage, view_id):
    # finalize keeps its callback alive globally. A bound trace method would
    # pin captured tensor handles and their entire trace after every step.
    trace = trace_reference()
    if trace is not None:
        trace._release(storage, view_id)


@dataclass(frozen=True)
class ForwardTensor:
    """A reference to a canonical view; Python aliases keep this handle alive."""

    trace: "ForwardTrace"
    view: TensorView

    @property
    def shape(self):
        return self.view.shape

    @property
    def dtype(self):
        return self.view.dtype

    @property
    def is_contiguous(self):
        stride = self.view.element_bytes
        for size, actual in zip(reversed(self.shape), reversed(self.view.strides_bytes), strict=True):
            if size != 1 and actual != stride:
                return False
            stride *= size
        return True

    def split(self, sizes, dim=-1):
        if dim not in (-1, len(self.shape) - 1) or sum(sizes) != self.shape[-1]:
            raise NotImplementedError("symbolic split requires a complete last-axis partition")
        offset = self.view.offset_bytes
        outputs = []
        for size in sizes:
            if type(size) is not int or size <= 0:
                raise ValueError("symbolic split sizes must be positive integers")
            outputs.append(self.trace.alias(self, self.trace.unique_name("view"),
                shape=(*self.shape[:-1], size), strides_bytes=self.view.strides_bytes,
                offset_bytes=offset))
            offset += size * self.view.strides_bytes[-1]
        return tuple(outputs)

    def phase_rows(self, phase, start, length):
        """Declare a view into a decode-first packed batch."""
        if phase not in ("prefill", "decode") or phase == "decode" and start:
            raise ValueError("packed attention requires a decode prefix")
        part = self.narrow(0, start, length)
        self.trace._phase_slices[part.view.view_id] = (
            phase + "_rows", "decode_rows" if phase == "prefill" else None, self.view.offset_bytes)
        return part

    def narrow(self, dim, start, length):
        """A source slice retaining its full backing, including head padding."""
        if type(dim) is not int or not -len(self.shape) <= dim < len(self.shape):
            raise ValueError("symbolic narrow dimension must identify an existing axis")
        dim %= len(self.shape)
        dynamic = self.trace._sequence_ports
        if (dynamic is not None and dim == 0 and type(length) is _SourceAxis
                and (start == 0 and length in (dynamic.rows, dynamic.batch, self.shape[0])
                    or length.name == "shifted_rows" and start in (0, 1)
                    or length.name == "B_plus_one" and start == 0
                    or length is dynamic.batch and start == 1)):
            # The actual active prefix is bounded at the capture input and
            # checked against the real parent allocation by the view binder.
            pass
        elif (dynamic is not None and dim == 0 and type(length) is _SourceAxis
                and (length is dynamic.decode_rows and start == 0
                    or length is dynamic.prefill_rows and start is dynamic.decode_rows)):
            pass
        elif dynamic is not None and type(length) is _SourceAxis and type(self.shape[dim]) is _SourceAxis:
            extent = self.shape[dim]
            if (dim != 0 or length.name != extent.name or self.view.offset_bytes != 0
                    or start != 0 and (type(start) is not _SourceAxis or start.name != extent.name)
                    or (start.scale if start else 0) + length.scale > extent.scale):
                raise ValueError("symbolic lane must fit its declared row extent")
            shape = (length, *self.shape[1:])
            return self.trace.alias(self, self.trace.unique_name("view"), shape=shape,
                strides_bytes=self.view.strides_bytes, offset_bytes=start * self.view.strides_bytes[dim])
        elif (type(start) is not int or type(length) is not int or start < 0 or length <= 0
                or start + length > self.shape[dim]):
            raise ValueError("symbolic narrow requires a nonempty in-bounds slice")
        shape = tuple(length if axis == dim else size for axis, size in enumerate(self.shape))
        return self.trace.alias(self, self.trace.unique_name("view"), shape=shape,
            strides_bytes=self.view.strides_bytes,
            offset_bytes=self.view.offset_bytes if not start else (
                start * self.view.strides_bytes[dim] if not self.view.offset_bytes else
                self.view.offset_bytes + start * self.view.strides_bytes[dim]))

    def transpose(self, dim0, dim1):
        """Swap two metadata axes without copying or releasing the backing."""
        ndim = len(self.shape)
        if any(type(dim) is not int or not -ndim <= dim < ndim for dim in (dim0, dim1)):
            raise ValueError("symbolic transpose dimensions must identify existing axes")
        dim0, dim1 = dim0 % ndim, dim1 % ndim
        axes = list(range(ndim))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        return self.trace.alias(self, self.trace.unique_name("view"),
            shape=tuple(self.shape[axis] for axis in axes),
            strides_bytes=tuple(self.view.strides_bytes[axis] for axis in axes),
            offset_bytes=self.view.offset_bytes)

    def unsqueeze(self, dim):
        """Insert a singleton view axis, preserving all original strides."""
        axes = len(self.shape) + 1
        if type(dim) is not int or not -axes <= dim < axes:
            raise ValueError("symbolic unsqueeze dimension must identify an insertion axis")
        dim %= axes
        stride = self.view.element_bytes if dim == len(self.shape) else self.shape[dim] * self.view.strides_bytes[dim]
        shape = (*self.shape[:dim], 1, *self.shape[dim:])
        strides = (*self.view.strides_bytes[:dim], stride, *self.view.strides_bytes[dim:])
        return self.trace.alias(self, self.trace.unique_name("view"), shape=shape,
            strides_bytes=strides, offset_bytes=self.view.offset_bytes)

    def expand(self, *shape):
        """Broadcast singleton axes as zero-stride views, without allocating."""
        if len(shape) != len(self.shape):
            raise NotImplementedError("symbolic expand requires explicit existing axes")
        dimensions, strides = [], []
        for original, requested, stride in zip(self.shape, shape, self.view.strides_bytes, strict=True):
            if requested == -1:
                requested = original
            if not _source_dimension(requested) or (original != requested and original != 1):
                raise ValueError("symbolic expand only broadcasts singleton dimensions")
            dimensions.append(requested)
            strides.append(0 if original != requested else stride)
        return self.trace.alias(self, self.trace.unique_name("view"), shape=tuple(dimensions),
            strides_bytes=tuple(strides), offset_bytes=self.view.offset_bytes)

    def view_as_shape(self, *shape):
        """Dense reshape, or split/merge contiguous trailing axes of row views."""
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if -1 in shape:
            if shape.count(-1) != 1 or any(d != -1 and not _source_dimension(d) for d in shape):
                raise ValueError("symbolic view accepts one inferred dimension and positive explicit dimensions")
            known = prod(d for d in shape if d != -1)
            if prod(self.shape) % known:
                raise ValueError("symbolic inferred view must preserve the number of elements")
            shape = tuple(prod(self.shape) // known if d == -1 else d for d in shape)
        if not shape or any(not _source_dimension(d) for d in shape) or prod(shape) != prod(self.shape):
            raise ValueError("symbolic view must preserve the number of elements")
        dense = self.trace._dense_view("layout", self.shape, self.dtype)
        result = self.trace._dense_view("layout", tuple(shape), self.dtype)
        strides = result.strides_bytes
        if not self.is_contiguous:
            if (len(self.shape) < 2 or len(shape) < 2 or shape[0] != self.shape[0]
                    or self.view.strides_bytes[1:] != dense.strides_bytes[1:]):
                raise NotImplementedError("symbolic view cannot merge noncontiguous storage chunks")
            strides = (self.view.strides_bytes[0], *strides[1:])
        return self.trace.alias(self, self.trace.unique_name("view"), shape=tuple(shape),
            strides_bytes=strides, offset_bytes=self.view.offset_bytes)


    def dim(self):
        return len(self.shape)


@dataclass(frozen=True)
class DeclaredNativeInitialPage:
    """Time-zero native storage values, with no invented compute/DMA writer."""
    model_sha256: str
    pool_name: str
    request_id: str
    epoch: int
    rank: int
    layer_name: str
    group_index: int
    logical_page: int
    block_id: int
    allocation_event: int
    block_tokens: int
    record_frequency_tokens: int
    token_start: int
    token_end: int
    arena: MemoryAllocation
    view: TensorView

    # Preserve the original typed view when a completed Host read puts
    # its content into a different physical HBM row and generation.
    completed_host_load: tuple[int, int, int, str, float] | None = None

    @property
    def resident_identity(self):
        if self.completed_host_load is None:
            return self.block_id, self.allocation_event
        return self.completed_host_load[1:3]

    def __post_init__(self):
        load = self.completed_host_load
        if load is not None and (type(load) is not tuple or len(load) != 5
                or any(type(value) is not int or value < 1 for value in load[:3])
                or type(load[3]) is not str or not load[3].startswith("simple-cpu-load:")
                or not load[3].endswith(f":cpu-{load[0]}:gpu-{load[1]}")
                or type(load[4]) not in (float, int) or not isfinite(load[4]) or load[4] <= 0):
            raise ValueError("declared native prefix lacks its completed Host read identity")
        if (any(type(value) is not str or not value for value in
                (self.model_sha256,self.pool_name,self.request_id,self.layer_name))
                or len(self.model_sha256)!=64 or any(c not in '0123456789abcdef' for c in self.model_sha256)
                or any(type(value) is not int or value<0 for value in
                    (self.rank,self.group_index,self.logical_page,self.block_id,self.token_start))
                or type(self.epoch) is not int or self.epoch<1
                or type(self.allocation_event) is not int or self.allocation_event<1
                or type(self.block_tokens) is not int or self.block_tokens<=0
                or self.record_frequency_tokens not in (1,2,4,128)
                or type(self.token_end) is not int
                or not self.logical_page*self.block_tokens<=self.token_start<self.token_end<=(self.logical_page+1)*self.block_tokens
                or type(self.arena) is not MemoryAllocation or type(self.view) is not TensorView
                or self.view.allocation_id!=self.arena.allocation_id
                or self.arena.device_id!=f'rank:{self.rank}' or self.arena.freed_event is not None
                or region_end(self.view.region())>self.arena.size_bytes
                or self.view.shape[0]!=self.block_tokens//self.record_frequency_tokens
                or len(self.view.shape)!=2):
            raise ValueError('declared initial native page requires its exact bounded typed arena/page/epoch')


@dataclass(frozen=True)
class CompletedNativePrefixOrigin:
    """Provenance for initialized regions of a fresh logical cache input.

    Original producer ports are never renamed to the new allocation. Native
    page/event/hash identities justify the logical projection; this is not a
    model of physical paged addresses and introduces no copy or duration.
    """

    model_sha256: str
    pool_name: str
    request_id: str
    layer_name: str
    rank: int
    computed_tokens: int
    prefix_digest: str
    record_frequency_tokens: int
    logical_slot_delta: int
    logical_input_view: TensorView
    native_pages: tuple
    # Required identity comes from the run-owned prepared input, independent
    # of whether native import has already published a block hash.
    fragment_transport_required: tuple = field(kw_only=True)
    contains_declared_initial_state: bool = field(init=False)

    def __reduce__(self):
        from functools import partial
        return partial(type(self), fragment_transport_required=self.fragment_transport_required), (
            self.model_sha256, self.pool_name, self.request_id, self.layer_name,
            self.rank, self.computed_tokens, self.prefix_digest, self.record_frequency_tokens,
            self.logical_slot_delta, self.logical_input_view, self.native_pages)

    def __hash__(self):
        # The run-owned digest binds the potentially large page/port witness.
        # Hashing every historical page at each source call is unnecessary.
        return hash((self.prefix_digest, self.request_id, self.layer_name,
            self.rank, self.logical_input_view.view_id, self.logical_slot_delta))

    def __post_init__(self):
        object.__setattr__(self,'contains_declared_initial_state',any(type(fragment) is DeclaredNativeInitialPage
            for page in self.native_pages for fragment in page[7]))
        if (any(type(value) is not str or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
                for value in (self.model_sha256, self.prefix_digest))
                or any(type(value) is not str or not value
                    for value in (self.pool_name, self.request_id, self.layer_name))
                or type(self.rank) is not int or self.rank < 0
                or type(self.computed_tokens) is not int or self.computed_tokens <= 0
                or self.record_frequency_tokens not in (1, 2, 4, 128)
                or type(self.record_frequency_tokens) is not int
                or type(self.logical_slot_delta) is not int or self.logical_slot_delta < 0
                or self.logical_slot_delta % self.record_frequency_tokens
                or type(self.logical_input_view) is not TensorView
                or len(self.logical_input_view.shape) < 2
                or type(self.native_pages) is not tuple or not self.native_pages):
            raise ValueError("completed native prefix origin requires exact immutable source and logical input identities")
        if (type(self.fragment_transport_required) is not tuple
                or len(self.fragment_transport_required) != len(self.native_pages)):
            raise ValueError("completed native input lost its immutable per-fragment source identities")
        capacity = prod(self.logical_input_view.shape[:-1])
        for page, required_transport in zip(self.native_pages, self.fragment_transport_required, strict=True):
            if type(page) is not tuple or len(page) != 8:
                raise ValueError("completed native prefix page requires its complete physical identity and fragments")
            group, logical, block_id, event, block_hash, start, end, fragments = page
            if (any(type(value) is not int or value < 0 for value in (group, logical, block_id, start))
                    or type(event) is not int or event < 1 or type(end) is not int
                    or not start < end <= self.computed_tokens
                    or (self.logical_slot_delta + end + self.record_frequency_tokens - 1)
                        // self.record_frequency_tokens > capacity
                    or block_hash is not None and (type(block_hash) is not str or not block_hash
                        or len(block_hash) % 2 or any(char not in "0123456789abcdef" for char in block_hash))
                    or type(fragments) is not tuple or not fragments
                    or block_hash is None and any(type(fragment) is not DeclaredNativeInitialPage
                        and (type(fragment) is not tuple or len(fragment) != 11) for fragment in fragments)):
                raise ValueError("completed native prefix page has invalid geometry/hash/allocation evidence")
            if (type(required_transport) is not tuple or len(required_transport) != len(fragments)
                    or any(type(value) is not bool for value in required_transport)):
                raise ValueError("completed native input lost its immutable per-fragment source identities")
            coverage = []
            for fragment, requires_transport in zip(fragments, required_transport, strict=True):
                if type(fragment) is DeclaredNativeInitialPage:
                    if (requires_transport or fragment.model_sha256!=self.model_sha256
                            or fragment.pool_name!=self.pool_name or fragment.rank!=self.rank
                            or fragment.layer_name!=self.layer_name or fragment.group_index!=group
                            or fragment.logical_page!=logical or fragment.resident_identity!=(block_id, event)
                            or fragment.record_frequency_tokens!=self.record_frequency_tokens
                            or fragment.view.dtype!=self.logical_input_view.dtype
                            or fragment.view.shape[-1]!=self.logical_input_view.shape[-1]
                            or not start<=fragment.token_start<fragment.token_end<=end):
                        raise ValueError('initial native page changed its actual model/page/epoch/source owner')
                    coverage.append((fragment.token_start,fragment.token_end))
                    continue
                if (type(fragment) is not tuple or len(fragment) != (11 if requires_transport else 10)):
                    raise ValueError("completed native input cannot downgrade its required original transport source")
                if type(fragment) is not tuple or len(fragment) not in (10, 11):
                    raise ValueError("completed native prefix needs its unchanged original producer port witnesses")
                lo, hi, step, pool, request, writer, port, clock, digest, prior_delta = fragment[:10]
                if (type(lo) is not int or type(hi) is not int or not start <= lo < hi <= end
                        or any(type(value) is not str or not value for value in (step, pool, request, writer))
                        or type(port) is not TensorView or port.dtype != self.logical_input_view.dtype
                        or len(port.shape) < 2
                        or port.shape[-1] != self.logical_input_view.shape[-1]
                        or type(prior_delta) is not int or prior_delta < 0
                        or (prior_delta + hi + self.record_frequency_tokens - 1)
                            // self.record_frequency_tokens > prod(port.shape[:-1])
                        or type(clock) not in (int, float) or not isfinite(clock) or clock < 0
                        or type(digest) is not str or len(digest) != 64
                        or any(char not in "0123456789abcdef" for char in digest)):
                    raise ValueError("completed native prefix fragment changed its actual producer/port/coverage")
                if len(fragment) == 11:
                    transport = fragment[10]
                    if (type(transport) is not tuple or len(transport) != 3
                            or transport[0] != "completed_pd_target_transport"
                            or type(transport[1]) is not tuple or not transport[1]
                            or type(transport[2]) is not tuple or len(transport[2]) != 7):
                        raise ValueError("completed native input lacks its original completed target transport witness")
                    route, original = transport[1:]
                    if (original[1] != pool or original[2] != request
                            or type(original[4]) is not tuple
                            or type(original[5]) not in (int, float) or original[5] > clock):
                        raise ValueError("completed target transport changed its original source revision/readiness")
                    matched = False
                    for source_rank, destination_rank, transfer_id, interval, count in route:
                        if (type(source_rank) is not int or source_rank < 0
                                or type(destination_rank) is not int or destination_rank < 0
                                or type(transfer_id) is not str or not transfer_id
                                or type(interval) is not tuple or len(interval) != 2
                                or any(type(t) not in (int, float) or not isfinite(t) for t in interval)
                                or not original[5] <= interval[0] <= interval[1] <= clock
                                or type(count) is not int or count <= 0):
                            raise ValueError("completed target transport lacks a real completed physical rank lane")
                        if destination_rank != self.rank:
                            continue
                        for owner, old_writer, old_port, spans, old_delta in original[4]:
                            if (owner == (source_rank, self.layer_name) and old_writer == writer
                                    and old_port is port and old_delta == prior_delta
                                    and any(a <= lo and b >= hi for a, b in spans)):
                                matched = True
                    if not matched:
                        raise ValueError("completed target transport substituted a source port or destination consumer")
                coverage.append((lo, hi))
            frontier = start
            for lo, hi in sorted(coverage):
                if lo > frontier:
                    raise ValueError("completed native prefix fragments leave an uninitialized hole")
                frontier = max(frontier, hi)
            if frontier != end:
                raise ValueError("completed native prefix fragments do not cover the claimed page")


@dataclass(frozen=True)
class _PDHiddenReceiveBinding:
    """One run-owned packet's rows in the adapter's independent D backing."""
    pool_name: str
    request_id: str
    model_sha256: str
    lease_id: int
    capacity_rows: int
    row_spans: tuple
    window: object
    phase: str
    reserved_time_s: float
    backing_views: tuple = field(kw_only=True)
    ready_time_s: float | None = None
    consumer_step_id: str | None = None

    def __post_init__(self):
        if (any(type(value) is not str or not value for value in (self.pool_name, self.request_id, self.model_sha256))
                or type(self.lease_id) is not int or self.lease_id <= 0
                or type(self.capacity_rows) is not int or self.capacity_rows <= 0
                or type(self.row_spans) is not tuple or not self.row_spans
                or self.phase not in ("in_flight", "resident", "consuming")
                or type(self.reserved_time_s) not in (int, float) or not isfinite(self.reserved_time_s) or self.reserved_time_s < 0):
            raise ValueError("PD hidden receive requires an actual named lease and finite physical reservation")
        end = 0
        for span in self.row_spans:
            if (type(span) is not tuple or len(span) != 2 or any(type(value) is not int for value in span)
                    or span[0] < end or span[1] <= 0 or span[0] + span[1] > self.capacity_rows):
                raise ValueError("PD hidden receive spans exceed or overlap their independent backing")
            end = span[0] + span[1]
        if (type(self.backing_views) is not tuple
                or any(type(row) is not tuple or len(row) != 3 for row in self.backing_views)
                or tuple(row[0] for row in self.backing_views) != self.window.destination_ranks):
            raise ValueError("PD hidden receive requires its exact per-rank original backing views")
        for rank,hidden,ids in self.backing_views:
            if (type(rank) is not int or any(type(view) is not TensorView for view in (hidden,ids))
                    or hidden.shape != (self.capacity_rows,self.window.model.hc_mult*self.window.model.hidden_size)
                    or ids.shape != (self.capacity_rows,) or hidden.dtype != "bf16" or ids.dtype != "int32"
                    or hidden.strides_bytes != (hidden.shape[1]*2,2) or ids.strides_bytes != (4,)
                    or hidden.allocation_id == ids.allocation_id
                    or any(view.view_id != view.allocation_id or view.offset_bytes != 0 for view in (hidden,ids))):
                raise ValueError("PD hidden receive changed its original hidden/ID allocation geometry")
        if self.phase == "in_flight":
            if self.ready_time_s is not None or self.consumer_step_id is not None:
                raise ValueError("in-flight PD data cannot claim completed reception or consumption")
        elif (type(self.ready_time_s) not in (int, float) or not isfinite(self.ready_time_s)
                or self.ready_time_s < self.reserved_time_s
                or self.phase == "resident" and self.consumer_step_id is not None
                or self.phase == "consuming" and (type(self.consumer_step_id) is not str or not self.consumer_step_id)):
            raise ValueError("resident/consuming PD data needs its real completed receive and consumer")


@dataclass(frozen=True)
class _CompletedPDReceiveInput:
    """A completed wire's rows in the one run-owned receiver allocation."""
    lease_id: int
    model_sha256: str
    pool_name: str
    request_id: str
    rank: int
    role: str
    row_spans: tuple
    ready_time_s: float
    backing_view: TensorView
    source_step_id: str
    source_ports: tuple
    shifted_input_ids: tuple


_KERNEL_LAUNCH_KINDS = frozenset((
    OperatorType.LINEAR, OperatorType.LM_HEAD, OperatorType.ROUTER,
    OperatorType.FLASH_ATTN, OperatorType.EAGER_ATTN, OperatorType.FUSED_MOE,
    OperatorType.NORM, OperatorType.ACTIVATION, OperatorType.ROTARY,
    OperatorType.ELEMENTWISE, OperatorType.REDUCE, OperatorType.GATHER,
    OperatorType.VECTOR, OperatorType.KV_UPDATE))
_TRANSPORT_KINDS = frozenset((
    OperatorType.COLLECTIVE, OperatorType.P2P, OperatorType.PD_KV_TRANSFER,
    OperatorType.AF_ACTIVATION_TRANSFER, OperatorType.MEMCPY, OperatorType.KV_OFFLOAD))


def _bind_node_launch_policy(node, policy):
    if node.kind in _KERNEL_LAUNCH_KINDS:
        if "launch_strategy" not in node.attributes or node.attributes["launch_strategy"] != policy:
            attrs = node.attributes.copy()
            attrs["launch_strategy"] = policy
            return node.with_attributes(attrs)
    elif node.kind not in _TRANSPORT_KINDS:
        raise ValueError(f"launch policy has no contract for workload kind {node.kind!r}")
    return node


class ForwardTrace:
    """Record one rank's declared synchronous forward without real tensors.

    Operators supply existing OperatorNodes and their source output layouts.
    Data and mutation dependencies, allocation/free events and alias ownership
    are inferred. Caller-local references remain live until reassigned, deleted
    or their function returns. Views retain their backing allocation. Internal
    workspace must be explicitly described by the operator's source program.
    """

    def __init__(self, *, rank: int = 0, namespace: str | None = None):
        if sys.implementation.name != "cpython":
            raise NotImplementedError("eager reference lifetimes require CPython")
        if type(rank) is not int or rank < 0:
            raise ValueError("forward trace requires a nonnegative physical rank")
        if namespace is not None and (not isinstance(namespace, str) or not namespace):
            raise ValueError("forward namespace must be nonempty when declared")
        self.rank = rank
        self.token_layout = None
        self._pipeline_source_shapes = {}
        self._pipeline_receive_shapes = {}
        self.mla_decode_layout = None
        self.collective_pool = None
        self.namespace = namespace
        self._allocations = {}
        self._references = {}
        self._view_references = {}
        self._views = {}
        self._writers = {}
        self._readers = {}
        self._events = []
        self._next_event_ordinal = 0
        self._return_event_positions = {}
        self._transport_event_positions = {}
        self._nodes = {}
        self._edges = []
        self._names = {}
        self._persistent_ids = set()
        self._completed_parameter_ids = set()
        self._external_input_origins = {}
        self._pd_receive_backings = {}
        self._pd_receive_origins_by_backing = {}
        self._native_prefix_origins_by_backing = {}
        self._checkpoints = {}
        self._collective_ids = set()
        self._workspace_capacities = {}
        self._marlin_storage = {}
        self._transposed_row_axes = {}
        self._cache_token_divisors = {}
        self._phase_metadata = {}
        self._phase_slices = {}
        self._capture = None
        self._captures = []
        self._sequence_ports = None
        self._active_prefix_views = set()
        self._source_program_cache = SourceProgramCache()
        # Whole-source bindings and repeated source bodies use the same
        # run-local program owner and eviction policy.
        self._module_frames = self._source_program_cache.programs
        self._module_frame_stats = {"hits": 0, "misses": 0, "declined": 0,
            "allocation_bound": 0, "allocation_materialized": 0,
            "view_bound": 0, "view_materialized": 0, "node_bound": 0}
        self._module_program_count = 0
        self._module_program_types = {}
        self._recorded_graph = None
        # Actual completed producer nodes retained for live backing only.
        # They remain provenance/frontiers in the full source trace, but the
        # ordinary V4 dispatcher excludes them from later priced step graphs.
        self._completed_source_producers = {}
        self._completed_epoch_count = 0

    def _has_mla_slot_proof(self, slots, capacity, dummy_rows):
        """Reuse only a retained native tuple's validated range/disjointness."""
        if "_mla_slot_proofs" not in self.__dict__:
            return False
        key = (id(slots), capacity, dummy_rows)
        if key not in self._mla_slot_proofs:
            return False
        if self._mla_slot_proofs[key] is not slots:
            raise RuntimeError("MLA slot proof identity collision")
        return True

    def _remember_mla_slot_proof(self, slots, capacity, dummy_rows):
        # The constructor calls this only after every original check passes.
        # Retaining the tuple prevents id reuse; the trace owns its lifetime.
        if "_mla_slot_proofs" not in self.__dict__:
            self._mla_slot_proofs = {}
        self._mla_slot_proofs[id(slots), capacity, dummy_rows] = slots
        if len(self._mla_slot_proofs) > 32:
            del self._mla_slot_proofs[next(iter(self._mla_slot_proofs))]

    def _module_program(self, module_type):
        """Name one homogeneous constructor scope without retaining its model."""
        self._module_program_count += 1
        self._module_program_types[self._module_program_count] = module_type
        return self._module_program_count

    def _call_module_frame(self, program, prefix, module, arguments, group=None, *, dependencies=(),
            readonly_arguments=()):
        """Replay one homogeneous frame with current tensor and dependency ports.

        Dependency ports bind actual preceding readers, such as a shared
        workspace's WAR predecessors. Replay still checks the complete live
        reader set before mutating state; missing ports decline the binding.
        """
        if type(program) is not int or program not in self._module_program_types:
            raise ValueError("module frame requires its registered constructor scope")
        if type(module) is not self._module_program_types[program]:
            raise ValueError("module frame type differs from its homogeneous constructor scope")
        if not isinstance(arguments, tuple):
            raise TypeError("module frame arguments must be a tuple")
        if (type(dependencies) is not tuple
                or any(type(name) is not str or name not in self._nodes for name in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            raise ValueError("module frame dependency ports must name distinct actual preceding nodes")
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("module frame needs its nonempty source prefix")
        if group is not None and (type(group) is not ForwardCollectiveGroup
                or not any(self is trace for trace in group.traces)):
            raise ValueError("module frame collective group must contain this source rank")
        tensors = tuple(value for value in arguments if value is not None)
        for tensor in tensors:
            self._check_tensor(tensor)
        if (type(readonly_arguments) is not tuple or len(set(readonly_arguments)) != len(readonly_arguments)
                or any(type(index) is not int or not 0 <= index < len(arguments)
                    or arguments[index] is None for index in readonly_arguments)):
            raise ValueError("readonly module ports must name distinct actual input arguments")
        layouts = tuple(None if value is None else (
            0 if index in readonly_arguments else value.view.offset_bytes,
            value.shape, value.view.strides_bytes, value.dtype,
            0 if index in readonly_arguments else self._references[value.view.allocation_id])
            for index, value in enumerate(arguments))
        aliases = tuple(left.view.allocation_id == right.view.allocation_id
            for left in tensors for right in tensors)
        writers = tuple(self._writers[value.view.allocation_id] for value in tensors)
        writer_aliases = tuple(left == right for left in writers for right in writers)
        has_predecessor = None if group is None else bool(group._sequence_ids[self.rank])
        key = (program, type(module).__call__, layouts, aliases, tuple(value is None for value in writers), writer_aliases,
            len(dependencies), readonly_arguments, has_predecessor)
        group_prefix = None if group is None else group.namespace + ":" + prefix
        if _BYPASS_REUSE.get():
            return module(*arguments)
        if key in self._module_frames:
            frame = self._source_program_cache.lookup(key)
            if frame is not None:
                replay = frame.replay(self, self.qualify(prefix), arguments,
                    group=group, group_prefix=group_prefix, dependencies=dependencies)
                if replay is not None:
                    self._module_frame_stats["hits"] += 1
                    self._module_frame_stats["node_bound"] += len(frame.nodes)
                    return replay
            self._source_program_cache.store_module_frame(key, None)
            self._module_frame_stats["declined"] += 1
            return module(*arguments)
        self._module_frame_stats["misses"] += 1
        before = {
            "readonly_arguments": readonly_arguments,
            "dependencies": dependencies,
            "views": _module_storage_snapshot(self._views), "allocations": _module_storage_snapshot(self._allocations),
            "references": dict(self._references), "writers": dict(self._writers),
            "readers": {name: set(readers) for name, readers in self._readers.items()},
            "names": dict(self._names), "events": len(self._events),
            "nodes": len(self._nodes), "edges": len(self._edges),
            "persistent": set(self._persistent_ids), "checkpoints": dict(self._checkpoints),
            "workspaces": dict(self._workspace_capacities), "captures": len(self._captures),
            "collectives": set(self._collective_ids),
            "group": None if group is None else (group, len(group._sequences[self.rank]),
                {identifier: submissions[self.rank] for identifier, submissions in group._submissions.items()
                    if self.rank in submissions}, group_prefix),
        }
        result = module(*arguments)
        frame = _ForwardModuleFrame(self, self.qualify(prefix), arguments, result, before)
        self._source_program_cache.store_module_frame(key, frame if frame.supported else None)
        return result

    def bind_launch_policy(self, policy):
        """Bind kernel selection while preserving transport-owned contracts."""
        if policy not in ("heuristic", "observed"):
            raise ValueError("virtual source requires an explicit supported launch policy")
        bound = {}
        changed = False
        for identifier, node in self._nodes.items():
            bound[identifier] = _bind_node_launch_policy(node, policy)
            changed |= bound[identifier] is not node
        if changed:
            self._nodes = bound

    def begin_capture(self, *, key, logical_tokens, model_input_tokens, inputs, runtime_mode="FULL", eager_kinds=(),
            padding_program="vllm_masked_minus1", source_stage=None, extra_inputs=None,
            source_graph_batch_size=None):
        """Bind static source ports while tracing the actual padded forward.

        This records a source graph's object identities, not CUDA pool
        reservation or a compiled allocation/replay observation.
        """
        fa3_aot = (source_stage is None and isinstance(extra_inputs,dict)
            and set(extra_inputs)=={"fa3_cu_query","fa3_used_key","fa3_scheduler_metadata"})
        pipeline = source_stage == "vllm_pipeline"
        af = source_stage == "midlayer_af"
        local_stage = pipeline or af
        pipeline_ports = ({"input_ids", "positions", "slot_mapping"},
            {"hidden_states", "residual", "positions", "slot_mapping"})
        stage_ports = (*pipeline_ports, {"hidden_states", "residual"}) if af else pipeline_ports
        open_rows = (self._sequence_ports is not None and type(logical_tokens) is _SourceAxis
            and logical_tokens is self._sequence_ports.rows)
        if (self._capture is not None or not isinstance(key, str) or not key
                or type(model_input_tokens) is not int or model_input_tokens < 1
                or not open_rows and (type(logical_tokens) is not int or not 0 < logical_tokens <= model_input_tokens)
                or (set(inputs) not in stage_ports if local_stage else set(inputs) != pipeline_ports[0])):
            raise ValueError("capture requires one explicit bucket and complete static source ports")
        if (runtime_mode not in ("FULL", "PIECEWISE") or not isinstance(eager_kinds, tuple)
                or len(eager_kinds) != len(set(eager_kinds))
                or (runtime_mode == "FULL" and eager_kinds)
                or (runtime_mode == "PIECEWISE" and set(eager_kinds) not in (
                    {"flash_attn", "kv_update"}, {"flash_attn", "kv_update", "eager_attn"}))):
            raise ValueError("piecewise source capture requires explicit eager boundaries")
        if padding_program not in ("vllm_masked_minus1", "sglang_zero_slot0_seq1"):
            raise ValueError("source capture requires a declared padding program")
        if padding_program == "sglang_zero_slot0_seq1" and (runtime_mode != "FULL" or logical_tokens >= model_input_tokens):
            raise ValueError("SGLang zero-slot padding requires an underfilled FULL capture")
        if source_stage not in (None, "vllm_pipeline", "midlayer_af", "sglang_eagle_draft_decode", "sglang_eagle_target_verify", "sglang_eagle_draft_extend"):
            raise ValueError("source capture stage must name a supported source boundary")
        if source_stage is not None and not local_stage and (runtime_mode != "FULL"
                or (logical_tokens != model_input_tokens and padding_program != "sglang_zero_slot0_seq1")):
            raise NotImplementedError("EAGLE source stage padding requires its explicit SGLang FULL program")
        if source_graph_batch_size is not None and (source_stage is None
                or type(source_graph_batch_size) is not int or source_graph_batch_size <= 0):
            raise ValueError("source graph request-batch identity requires a positive staged declaration")
        if extra_inputs is not None and ((source_stage is None and not fa3_aot) or not isinstance(extra_inputs, dict)
                or any(not isinstance(role, str) or not role or role in inputs for role in extra_inputs)):
            raise ValueError("additional capture inputs require distinct named staged source ports")
        if fa3_aot:
            for tensor in extra_inputs.values():self._check_tensor(tensor)
            seq=extra_inputs["fa3_used_key"]
            if runtime_mode!="FULL" or seq.dtype!="int32" or len(seq.shape)!=1:
                raise ValueError("FA3 FULL AOT requires its actual INT32 sequence input")
            b=seq.shape[0]
            n = (2 + int(fa3_dynamic_split_vector(b, None))) * ((b + 3) // 4 * 4) + 1
            if (not 1 <= b <= model_input_tokens or not open_rows and logical_tokens > b
                    or extra_inputs["fa3_cu_query"].dtype!="int32" or extra_inputs["fa3_cu_query"].shape!=(b+1,)
                    or extra_inputs["fa3_scheduler_metadata"].dtype!="int32" or extra_inputs["fa3_scheduler_metadata"].shape!=(n,)):
                raise ValueError("FA3 FULL AOT static ports must preserve actual padded metadata geometry")
        if local_stage and (extra_inputs is not None or source_graph_batch_size is not None):
            raise ValueError("pipeline capture takes only its original model stage ports")
        if source_stage is not None and not local_stage:
            batch = source_graph_batch_size
            if type(batch) is not int or batch <= 0:
                raise ValueError("EAGLE staged capture requires its explicit positive request batch")
            draft = source_stage == "sglang_eagle_draft_decode"
            if logical_tokens % (1 if draft else 3):
                raise ValueError("EAGLE stage logical rows must contain complete request windows")
            if model_input_tokens != batch * (1 if draft else 3):
                raise ValueError("EAGLE stage physical rows must be draft B or verify/extend3B")
            extras = {} if extra_inputs is None else extra_inputs
            expected = ({"hidden_states", "topk_p", "topk_index"} if draft else
                {"hidden_states", "num_correct_drafts", "num_accept_tokens"}
                if source_stage == "sglang_eagle_draft_extend" else set())
            if set(extras) != expected:
                raise ValueError("EAGLE stage requires every declared hidden/topk/acceptance input port")
            for role, tensor in extras.items():
                self._check_tensor(tensor)
                if role == "hidden_states":
                    valid = tensor.dtype == "bf16" and len(tensor.shape) == 2 and tensor.shape[0] == model_input_tokens
                elif role in ("topk_p", "topk_index"):
                    valid = tensor.shape == (batch, 1) and tensor.dtype == ("fp32" if role == "topk_p" else "int64")
                else:
                    valid = tensor.shape == (batch,) and tensor.dtype == "int32"
                if not valid:
                    raise ValueError("EAGLE stage input dtype/shape must match its source role")
        if any(capture["key"] == key for capture in self._captures):
            raise ValueError("source capture keys must be distinct within a forward")
        ports = {}
        all_inputs = {**inputs, **({} if extra_inputs is None else extra_inputs)}
        for role, tensor in all_inputs.items():
            self._check_tensor(tensor)
            if local_stage and role in ("hidden_states", "residual"):
                # A pipeline receive reconstructs the full wire tensor, then
                # narrows the two norm operands before entering the decoder.
                rows = model_input_tokens
                if pipeline and self.token_layout is not None and self.token_layout.sequence:
                    if self.token_layout.rows != rows:
                        raise ValueError("pipeline sequence layout disagrees with the capture bucket")
                    rows = self.token_layout.width
                if tensor.dtype != "bf16" or len(tensor.shape) != 2 or tensor.shape[0] != rows:
                    raise ValueError("pipeline hidden/residual ports require physical BF16 rows")
            elif role in inputs and tensor.shape != (model_input_tokens,):
                raise ValueError("capture source port must contain its physical token extent")
            if local_stage and role not in ("hidden_states", "residual") and tensor.dtype != (
                    "int32" if role == "input_ids" else "int64"):
                raise ValueError("pipeline capture token/position/slot dtype must match its source port")
            self._persistent_ids.add(tensor.view.allocation_id)
            self._retain_capture_tensor(tensor)
            ports[role] = {"storage_id": f"rank:{self.rank}:{key}:{role}",
                "allocation_id": tensor.view.allocation_id, "shape": tensor.shape, "dtype": tensor.dtype,
                "bytes": self._allocations[tensor.view.allocation_id].size_bytes}
        self._capture = {"key": key, "logical_tokens": logical_tokens,
            "source_stage": source_stage,
            "source_graph_batch_size": source_graph_batch_size,
            "runtime_mode": runtime_mode, "eager_kinds": tuple(eager_kinds),
            "model_input_tokens": model_input_tokens, "inputs": ports, "output": None,
            "begin_event": self._event("capture.begin"), "end_event": None,
            "node_start": len(self._nodes), "node_ids": (), "allocator_reserved_bytes": None,
            "padding_ids": "unknown_retained_in_vocabulary_source_buffer_values",
            "padding_positions": "unknown_retained_in_range_source_buffer_values",
            "padding_slot_mapping": -1, "actual_provider_bound": False,
            "input_backing_capacity_bound": False,
            "port_identity_scope": "logical_rank_bucket_role_not_physical_backing_identity",
            "cross_bucket_backing_relationship": None,
            "cross_bucket_allocator_reserved_bytes": None,
            "static_input_scope": "captured_active_port_slices_not_complete_worker_buffer_capacity_graph_local_allocation_ids_not_cross_step_physical_backing"}
        if self.token_layout is not None and len(self.token_layout.rank.groups["context"]) > 1:
            if self.token_layout.context is None:
                # A V1 dummy has no request shards and retains the worker inputs.
                self._capture["context_query_tokens"] = 0
            else:
                self._capture.update(context_query_tokens=self.token_layout.context.real_rows_by_rank[self.token_layout.lane],
                                     padding_ids=0, padding_positions=0)
        if padding_program == "sglang_zero_slot0_seq1":
            self._capture.update(padding_ids="caller_declared_retained_source_values",
                padding_positions=0, padding_slot_mapping=0, padding_sequence_length=1,
                anonymous_dummy_kv_write_rows=model_input_tokens - logical_tokens,
                dummy_cache_disjointness="caller_declared_not_observed")
            if source_stage is not None:
                self._capture["padding_attention_kv_length"] = 4 if source_stage == "sglang_eagle_target_verify" else 1
                if source_stage == "sglang_eagle_draft_decode":
                    self._capture["padding_ids"] = 0

    def mark_eager_attention(self, first):
        """Keep a decomposed custom attention op inside one eager boundary."""
        capture = self._capture
        if (capture is None or capture["runtime_mode"] != "PIECEWISE"
                or not capture["node_start"] <= first < len(self._nodes)):
            raise ValueError("eager attention must be inside an active PIECEWISE capture")
        if "eager_attention_ranges" not in capture:
            capture["eager_attention_ranges"] = []
        capture["eager_attention_ranges"].append((first, len(self._nodes)))

    def end_capture(self, output=None, *, outputs=None):
        if self._capture is None or self._capture["end_event"] is not None:
            raise ValueError("capture end requires one active source capture")
        if self._capture["source_stage"] is None:
            if outputs is not None:
                raise ValueError("ordinary capture retains its single-output source contract")
            self._check_tensor(output)
            named_outputs = {"hidden_states": output}
        else:
            if (output is not None or not isinstance(outputs, dict) or not outputs
                    or any(not isinstance(role, str) or not role for role in outputs)):
                raise ValueError("staged capture requires its complete named source output ports")
            pipeline = self._capture["source_stage"] in ("vllm_pipeline", "midlayer_af")
            draft = self._capture["source_stage"] == "sglang_eagle_draft_decode"
            expected = {"parent_list", "top_scores_index", "draft_tokens"} if draft else {"next_token_logits", "hidden_states"}
            if ((set(outputs) not in ({"hidden_states"}, {"hidden_states", "residual"})) if pipeline else set(outputs) != expected):
                raise ValueError("staged capture requires its complete named source output ports")
            for role, tensor in outputs.items():
                self._check_tensor(tensor)
                if pipeline:
                    valid = tensor.dtype == "bf16" and len(tensor.shape) == 2 and tensor.shape[0] == self._capture["model_input_tokens"]
                elif draft:
                    valid = tensor.dtype == "int64" and tensor.shape == (self._capture["source_graph_batch_size"], 2)
                else:
                    valid = (tensor.dtype == ("fp32" if role == "next_token_logits" else "bf16")
                        and len(tensor.shape) == 2 and tensor.shape[0] == self._capture["model_input_tokens"])
                if not valid:
                    raise ValueError("EAGLE stage output dtype/shape must match its complete source port")
            named_outputs = outputs
        ports = {}
        for role, tensor in named_outputs.items():
            self._check_tensor(tensor)
            self._persistent_ids.add(tensor.view.allocation_id)
            self._retain_capture_tensor(tensor)
            ports[role] = {"storage_id": f"rank:{self.rank}:{self._capture['key']}:{role}",
                "allocation_id": tensor.view.allocation_id, "shape": tensor.shape, "dtype": tensor.dtype,
                "bytes": self._allocations[tensor.view.allocation_id].size_bytes}
        if self._capture["source_stage"] is None:
            self._capture["output"] = ports["hidden_states"]
        else:
            self._capture["outputs"] = ports
        model_nodes = tuple(self._nodes)[self._capture["node_start"]:]
        eager = {name for name in model_nodes if self._nodes[name].kind.value in self._capture["eager_kinds"]
            or (self._capture["runtime_mode"] == "PIECEWISE" and self._nodes[name].kind is OperatorType.ELEMENTWISE
                and "source_attention_program" in self._nodes[name].attributes
                and self._nodes[name].attributes["source_attention_program"] == "ascend_0_18_piecewise_fia"
                and "source_component" in self._nodes[name].attributes
                and self._nodes[name].attributes["source_component"] == "symbolic_ascend_fia_output_copy")}
        if "eager_attention_ranges" in self._capture:
            start = self._capture["node_start"]
            for lo, hi in self._capture["eager_attention_ranges"]:
                eager.update(model_nodes[lo - start:hi - start])
        self._capture["model_node_ids"] = model_nodes
        if not eager and not _BYPASS_REUSE.get():
            self._capture["eager_node_ids"] = ()
            self._capture["node_ids"] = model_nodes
            self._capture["source_segments"] = (model_nodes,) if model_nodes else ()
        else:
            segments, current = [], []
            for node in model_nodes:
                if node in eager:
                    if current:
                        segments.append(tuple(current))
                        current = []
                else:
                    current.append(node)
            if current:
                segments.append(tuple(current))
            self._capture["eager_node_ids"] = tuple(node for node in model_nodes if node in eager)
            self._capture["node_ids"] = tuple(node for node in model_nodes if node not in eager)
            self._capture["source_segments"] = tuple(segments)
        self._capture["segment_scope"] = "source_op_split_regions_not_compiler_partitions_or_actual_replay_launches"
        self._capture["end_event"] = self._event("capture.end")
        self._captures.append(self._capture)
        self._capture = None

    @property
    def source_capture(self):
        if len(self._captures) > 1:
            raise ValueError("multi-stage source graphs require source_captures")
        return self._capture if self._capture is not None else (self._captures[0] if self._captures else None)

    @property
    def source_captures(self):
        if self._capture is not None:
            raise ValueError("source capture sequence cannot omit an unfinished active capture")
        return tuple(self._captures)

    @property
    def workspace_capacity_bytes(self):
        """Final declared arena sizes, without retaining managers or tensors."""
        return dict(self._workspace_capacities)

    def checkpoint(self, label):
        """Mark a source-program measurement boundary without tensor work."""
        if not isinstance(label, str) or not label or label in self._checkpoints:
            raise ValueError("forward checkpoint labels must be nonempty and unique")
        event = self._event(label)
        self._checkpoints[label] = event
        return event

    @property
    def checkpoints(self):
        return dict(self._checkpoints)

    def unique_name(self, prefix):
        """Stable module invocation/view IDs without per-model counters."""
        if self._recorded_graph is not None:
            raise ValueError("a bound source program is a closed forward trace")
        prefix = self.qualify(prefix)
        if prefix not in self._names:
            self._names[prefix] = 0
            return prefix
        self._names[prefix] += 1
        return f"{prefix}:{self._names[prefix]}"

    def qualify(self, name):
        if self.namespace is None or name.startswith(self.namespace + ":"):
            return name
        return self.namespace + ":" + name

    def _event(self, label):
        if self._recorded_graph is not None:
            raise ValueError("a bound source program is a closed forward trace")
        event = f"{self._next_event_ordinal}:{label}"
        self._next_event_ordinal += 1
        self._events.append(event)
        if label.startswith("return:"):
            self._return_event_positions[label.split(":", 1)[1]] = len(self._events) - 1
        elif label.startswith(("send:", "receive:")):
            self._transport_event_positions[label] = len(self._events) - 1
        return event

    def _handle(self, view):
        self._views[view.view_id] = view
        storage = view.allocation_id
        self._references[storage] += 1
        if view.view_id not in self._view_references:
            self._view_references[view.view_id] = 0
        self._view_references[view.view_id] += 1
        tensor = ForwardTensor(self, view)
        object.__setattr__(tensor, "_release_finalizer",
            weakref.finalize(tensor, _release_forward_tensor, weakref.ref(self),
                storage, view.view_id))
        return tensor

    def _retain_capture_tensor(self, tensor):
        # Capture owns this logical handle for the remaining trace lifetime.
        # Keep its reference count/lifetime unchanged when Python callers drop
        # it, without retaining tensor -> trace through a trace-owned list.
        # Detaching twice for an aliased static port is deliberately idempotent.
        tensor._release_finalizer.detach()

    def _release(self, storage, view_id):
        if (view_id not in self._view_references
                or self._view_references[view_id] <= 0):
            raise RuntimeError("forward tensor view reference underflow")
        self._view_references[view_id] -= 1
        self._references[storage] -= 1
        if self._references[storage] == 0:
            allocation = self._allocations[storage]
            self._allocations[storage] = allocation.with_lifetime(storage,
                allocation.allocated_event, self._event(f"free:{storage}"))

    def _completed_epoch_plan(self, step_id, completion_time_s):
        """Validate one physically completed epoch before mutating the trace."""
        if (not isinstance(step_id, str) or not step_id
                or type(completion_time_s) not in (int, float)
                or not isfinite(completion_time_s) or completion_time_s < 0):
            raise ValueError("source epoch completion needs a step ID and finite physical clock")
        if self._recorded_graph is not None or self._capture is not None:
            raise ValueError("source epoch retirement requires an open trace with no active capture")
        if not self._nodes:
            raise ValueError("source epoch retirement requires actual completed source nodes")
        live_allocations = {
            allocation_id for allocation_id, references in self._references.items()
            if references > 0 or (allocation_id in self._persistent_ids
                and self._allocations[allocation_id].freed_event is None)
        }
        if (not live_allocations
                or any(allocation_id not in self._allocations
                    or allocation_id not in self._writers
                    or allocation_id not in self._readers
                    for allocation_id in live_allocations)):
            raise ValueError("source epoch live backing ownership is incomplete")
        positions = {event: index for index, event in enumerate(self._events)}
        returns_by_writer = defaultdict(list)
        for event in self._events:
            label = event.split(":", 1)[1]
            if label.startswith("return:"):
                returns_by_writer[label[len("return:"):]].append(event)
        completed = {}
        retained_views = {
            view_id for view_id, count in self._view_references.items()
            if count > 0 and self._views[view_id].allocation_id in live_allocations
        }
        retained_views.update(view_id for view_id, view in self._views.items()
            if view.allocation_id in live_allocations
            and self._writers[view.allocation_id] is None)
        for allocation_id in live_allocations:
            allocation = self._allocations[allocation_id]
            if allocation.freed_event is not None:
                raise ValueError("source epoch cannot retain an already freed backing")
            writer = self._writers[allocation_id]
            if writer is None:
                continue
            if writer not in self._nodes:
                raise ValueError("source epoch live backing lost its actual last writer")
            node = self._nodes[writer]
            if "symbolic_tensor_outputs" not in node.attributes:
                raise ValueError("source epoch writer has no actual output-port contract")
            output_views = tuple(view_id
                for view_id in node.attributes["symbolic_tensor_outputs"]
                if (view_id in self._views
                    and self._views[view_id].allocation_id in live_allocations))
            if (not output_views
                    or not any(self._views[view_id].allocation_id == allocation_id
                        for view_id in output_views)):
                raise ValueError("source epoch writer outputs omit its live backing")
            completion_events = returns_by_writer[writer]
            if len(completion_events) != 1:
                raise ValueError("source epoch writer lacks one real completion event")
            completion_event, = completion_events
            if writer in self._completed_source_producers:
                prior = self._completed_source_producers[writer]
                if prior[0] is not node or prior[2] != completion_event:
                    raise ValueError("source epoch completed writer provenance changed")
                completed[writer] = (node, output_views, completion_event,
                    prior[3], prior[4])
            else:
                completed[writer] = (node, output_views, completion_event,
                    step_id, float(completion_time_s))
            retained_views.update(output_views)
        retained_views.update(view_id for view_id in self._external_input_origins
            if self._views[view_id].allocation_id in live_allocations)
        if any(view_id not in self._views
                or self._views[view_id].allocation_id not in live_allocations
                for view_id in retained_views):
            raise ValueError("source epoch retained view is outside live backing")
        retained_events = {
            self._allocations[allocation_id].allocated_event
            for allocation_id in live_allocations
        }
        retained_events.update(record[2] for record in completed.values())
        if any(event not in positions for event in retained_events):
            raise ValueError("source epoch carry-in references an unknown event")
        ordered_events = tuple(sorted(retained_events, key=positions.__getitem__))
        parameter_ids = self.parameter_allocation_ids & live_allocations
        return {
            "step_id": step_id,
            "completion_time_s": float(completion_time_s),
            "live_allocations": frozenset(live_allocations),
            "retained_views": frozenset(retained_views),
            "completed": completed,
            "events": ordered_events,
            "parameter_ids": frozenset(parameter_ids),
            "before": {
                "nodes": len(self._nodes), "edges": len(self._edges),
                "events": len(self._events), "views": len(self._views),
                "allocations": len(self._allocations),
                "writers": len(self._writers), "readers": len(self._readers),
                "reader_dependencies": sum(len(readers)
                    for readers in self._readers.values()),
            },
        }

    def _apply_completed_epoch(self, plan):
        """Atomically install one already validated completed frontier."""
        live = plan["live_allocations"]
        views = plan["retained_views"]
        completed = plan["completed"]
        completed_ids = set(completed)
        self._nodes = {node_id: record[0] for node_id, record in completed.items()}
        self._edges = []
        self._events = list(plan["events"])
        # Event ordinals identify physical boundaries. The lookup tables
        # instead index the compact list, which contains only allocations
        # and actual returns of the surviving writers.
        self._return_event_positions = {
            event.split(":", 2)[2]: index
            for index, event in enumerate(self._events)
            if event.split(":", 2)[1] == "return"}
        self._transport_event_positions.clear()
        self._phase_metadata = {key: value for key, value in self._phase_metadata.items()
            if key in live}
        self._cache_token_divisors = {key: value for key, value in self._cache_token_divisors.items()
            if key in live}
        self._phase_slices = {key: value for key, value in self._phase_slices.items()
            if key in views}
        self._marlin_storage = {key: value for key, value in self._marlin_storage.items()
            if key in views}
        self._transposed_row_axes = {key: value for key, value in self._transposed_row_axes.items()
            if key in views}
        self._active_prefix_views.intersection_update(views)
        if "_workspace_program" in vars(self):
            # ForwardWorkspace still owns the arena and appends to this
            # same list. Only the completed epoch's replay sites expire.
            name, alignment, locked, _, instructions = self._workspace_program
            instructions.clear()
            self._workspace_program = (name, alignment, locked, len(self._events), instructions)
            self._workspace_writes.clear()
            self._workspace_roots.intersection_update(live)
        self._views = {view_id: view for view_id, view in self._views.items()
            if view_id in views}
        self._allocations = {allocation_id: allocation
            for allocation_id, allocation in self._allocations.items()
            if allocation_id in live}
        self._references = {allocation_id: references
            for allocation_id, references in self._references.items()
            if allocation_id in live}
        self._view_references = {view_id: references
            for view_id, references in self._view_references.items()
            if view_id in views}
        self._writers = {allocation_id: writer
            for allocation_id, writer in self._writers.items()
            if allocation_id in live}
        self._readers = {allocation_id: set() for allocation_id in live}
        self._persistent_ids.intersection_update(live)
        self._completed_parameter_ids = set(plan["parameter_ids"])
        self._external_input_origins = {view_id: origin
            for view_id, origin in self._external_input_origins.items()
            if view_id in views}
        self._native_prefix_origins_by_backing = {
            backing: origins for backing, origins in self._native_prefix_origins_by_backing.items()
            if backing in self._allocations}
        self._pd_receive_backings = {backing: owner for backing, owner in self._pd_receive_backings.items()
            if backing in self._allocations}
        self._pd_receive_origins_by_backing = {backing: origins
            for backing, origins in self._pd_receive_origins_by_backing.items() if backing in self._allocations}
        self._checkpoints.clear()
        self._collective_ids.intersection_update(completed_ids)
        self._capture = None
        self._captures.clear()
        self._source_program_cache.programs.clear()
        self._module_program_types.clear()
        if "_mla_slot_proofs" in self.__dict__:
            self._mla_slot_proofs.clear()
        self._recorded_graph = None
        self._completed_source_producers = completed
        self._completed_epoch_count += 1
        return {**plan["before"],
            "retained_nodes": len(self._nodes),
            "retained_edges": len(self._edges),
            "retained_events": len(self._events),
            "retained_views": len(self._views),
            "retained_allocations": len(self._allocations),
            "retained_writers": len(self._writers),
            "retained_readers": len(self._readers),
            "retained_reader_dependencies": sum(len(readers)
                for readers in self._readers.values()),
            "retained_writer_frontiers": len(completed),
        }

    def retire_completed_epoch(self, step_id, *, completion_time_s):
        """Retire dead history after the caller's physical/native ACK."""
        return self._apply_completed_epoch(
            self._completed_epoch_plan(step_id, completion_time_s))

    def _check_tensor(self, tensor):
        if not isinstance(tensor, ForwardTensor) or tensor.trace is not self:
            raise ValueError("forward tensor belongs to a different trace")

    @staticmethod
    def _dense_view(name, shape, dtype):
        # Tuple/str subclasses compare equal to canonical cache keys, but the
        # memory contract rejects them. Preserve that boundary before lookup.
        if type(shape) is tuple and any(type(axis) is _SourceAxis for axis in shape):
            if not all(map(_source_dimension, shape)):
                raise ValueError("invalid source layout axis")
            width = DTYPE_BYTES[dtype]
            strides = tuple(prod(shape[index + 1:]) * width for index in range(len(shape)))
            return _ViewSite(name, name, 0, shape, strides, dtype, width)
        _validate_layout_input(name, shape, dtype)
        return _dense_layout(shape, dtype).with_identity(name, name)

    def tensor(self, name, shape, dtype, *, persistent=False, memory_domain="dram"):
        """Create independent activation storage, e.g. a source input or scratch."""
        if type(persistent) is not bool:
            raise TypeError("symbolic persistent flag must be boolean")
        name = self.qualify(name)
        view = self._dense_view(name, shape, dtype)
        return self._tensor_from_view(view, persistent=persistent, memory_domain=memory_domain)

    def parameter_view(self, name, shape, dtype):
        """Declare a readonly module parameter in this trace's storage owner.

        This is metadata only. The module source supplies its shape and dtype;
        no weight payload is loaded. Unlike activation handles, parameters stay
        live throughout the forward and never enter activation accounting.
        """
        name = self.qualify(name)
        layout = self._dense_view(name, shape, dtype)
        if name in self._views:
            existing = self._views[name]
            if (name not in self._persistent_ids or existing != layout
                    or self._writers[name] is not None):
                raise ValueError("source parameter identity or geometry changed")
            return existing
        if self._recorded_graph is not None:
            raise ValueError("cannot add parameters to a bound source trace")
        if name in self._allocations:
            raise ValueError("source parameter conflicts with an existing allocation")
        event = self._event(f"allocate:{name}")
        self._allocations[name] = _source_allocation_template(
            f"rank:{self.rank}", "dram", region_end(layout.region())).with_lifetime(name, event, None)
        self._views[name] = layout
        self._references[name] = 0
        self._view_references[name] = 0
        self._writers[name] = None
        self._readers[name] = set()
        self._persistent_ids.add(name)
        return layout

    def transposed_parameter_view(self, view, dim0, dim1):
        """Transpose the readonly parameter port while preserving its allocation."""
        if (view.view_id not in self._views or self._views[view.view_id] is not view
                or view.allocation_id not in self._persistent_ids or self._writers[view.allocation_id] is not None):
            raise ValueError("transposition requires this trace's readonly parameter")
        shape, strides = list(view.shape), list(view.strides_bytes)
        shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
        strides[dim0], strides[dim1] = strides[dim1], strides[dim0]
        name = f"{view.view_id}:transpose-{dim0}-{dim1}"
        alias = _strided_layout(tuple(shape), tuple(strides), view.dtype, view.offset_bytes).with_identity(
            name, view.allocation_id)
        if name in self._views:
            if self._views[name] != alias:
                raise ValueError("parameter transpose conflicts with an existing view")
            return self._views[name]
        if self._recorded_graph is not None:
            raise ValueError("cannot add a parameter view to a closed trace")
        self._views[name] = alias
        return alias

    def module_buffer(self, name, shape, dtype, *, memory_domain="dram"):
        """Get a mutable loader-owned buffer with one retained handle for this trace."""
        name = self.qualify(name)
        if name in self._views:
            view = self._views[name]
            if (name not in self._persistent_ids or view != self._dense_view(name, shape, dtype)
                    or self._allocations[view.allocation_id].memory_domain != memory_domain):
                raise ValueError("module buffer identity, location or geometry changed")
            return self._handle(view)
        buffer = self.tensor(name, shape, dtype, persistent=True, memory_domain=memory_domain)
        # This reference represents the module's own live handle.
        buffer._release_finalizer.detach()
        return buffer

    def _tensor_from_view(self, view, *, persistent=False, memory_domain="dram"):
        """Allocate from the exact view already validated by this call."""
        if memory_domain not in ("dram", "ddr", "buffer"):
            raise ValueError("forward allocation requires a declared dram, ddr or unbound on-chip buffer memory domain")
        name = view.view_id
        if name in self._allocations or name in self._views:
            raise ValueError("forward storage/view names must be unique")
        symbolic = type(view) is _ViewSite
        if symbolic and self._sequence_ports is None:
            raise ValueError("a dynamic view requires a source compiler")
        size_bytes = prod(view.shape) * view.element_bytes if symbolic else region_end(view.region())
        allocated_event = self._event(f"allocate:{name}")
        device_id = f"rank:{self.rank}"
        if symbolic:
            self._allocations[name] = _AllocationSite(name, device_id, memory_domain, size_bytes, allocated_event)
        elif type(memory_domain) is str and type(size_bytes) is int:
            self._allocations[name] = _source_allocation_template(device_id, memory_domain, size_bytes).with_lifetime(
                name, allocated_event, None)
        else:
            # Noncanonical values retain the full public constructor boundary.
            self._allocations[name] = MemoryAllocation(name, device_id, memory_domain,
                size_bytes, AddressLevel.OBJECT, None, None, allocated_event, None)
        self._references[name] = 0
        self._writers[name] = None
        self._readers[name] = set()
        if persistent:
            self._persistent_ids.add(name)
        return self._handle(view)

    def alias(self, tensor, name, *, shape, strides_bytes, offset_bytes=0, dtype=None):
        """Describe a typed view with an absolute offset into the same backing."""
        self._check_tensor(tensor)
        name = self.qualify(name)
        if not isinstance(name, str) or not name or name in self._views or name in self._allocations:
            raise ValueError("forward view names must be nonempty and unique")
        original = tensor.view
        if shape and original.view_id in self._phase_slices and shape[0] == original.shape[0]:
            self._phase_slices[name] = self._phase_slices[original.view_id]
        layout = self.token_layout
        if (layout is not None and layout.sequence and original.view_id in layout.sequence_slices
                and shape and shape[0] == original.shape[0] and strides_bytes[0] == original.strides_bytes[0]
                and offset_bytes == original.offset_bytes):
            # Singleton expansion may change the tail without changing
            # which sequence slice this alias denotes.
            layout.sequence_slices[name] = layout.sequence_slices[original.view_id]
        dtype = original.dtype if dtype is None else dtype
        if self._sequence_ports is not None and (type(original) is _ViewSite
                or type(offset_bytes) is _SourceAxis or any(type(n) is _SourceAxis for n in shape)):
            if (len(shape) != len(strides_bytes) or not all(map(_source_dimension, shape))
                    or type(offset_bytes) is not _SourceAxis and (type(offset_bytes) is not int or offset_bytes < 0)
                    or offset_bytes % DTYPE_BYTES[dtype]
                    or any(p % DTYPE_BYTES[dtype] for p in strides_bytes)):
                raise ValueError("invalid row-dependent alias")
            # Actual byte bounds are checked in _bind_native_storage.
            local = getattr(self, "_sequence_local_views", None)
            if local is not None and original.view_id in local:
                local.add(name)
            return self._handle(_ViewSite(name, original.allocation_id, offset_bytes,
                shape, strides_bytes, dtype, DTYPE_BYTES[dtype]))
        _validate_layout_input(name, shape, dtype)
        if type(strides_bytes) is not tuple:
            raise TypeError("contract sequences must be immutable tuples")
        if (type(offset_bytes) is not int or not 0 <= offset_bytes <= U64_MAX
                or any(type(stride) is not int or not 0 <= stride <= U64_MAX for stride in strides_bytes)):
            raise ValueError("expected unsigned 64-bit integer")
        width = DTYPE_BYTES[dtype]
        if offset_bytes % width or any(stride % width for stride in strides_bytes):
            raise ValueError("typed forward view offsets/strides must align to its element size")
        view = _strided_layout(shape, strides_bytes, dtype, offset_bytes).with_identity(name, original.allocation_id)
        if region_end(view.region()) > self._allocations[view.allocation_id].size_bytes:
            raise ValueError("forward view exceeds its backing storage")
        local = getattr(self, "_sequence_local_views", None)
        if local is not None and original.view_id in local:
            local.add(name)
        return self._handle(view)

    def declare_legacy_dummy_PP_input(self, tensor, *, role):
        """Declare inherited runner storage without a device write or value."""
        self._check_tensor(tensor)
        if (role not in ("hidden_states", "residual") or tensor.dtype != "bf16" or len(tensor.shape) != 2
                or not tensor.is_contiguous or tensor.view.offset_bytes != 0
                or tensor.view.allocation_id != self.qualify("worker.intermediate:" + role)
                or tensor.view.allocation_id not in self._persistent_ids
                or self._writers[tensor.view.allocation_id] is not None):
            raise ValueError("legacy dummy PP input requires its own persistent unknown active prefix")
        self._external_input_origins[tensor.view.view_id] = (role, tensor.view)

    def bind_completed_pd_receive_input(self, owned_tensor, binding, *, role):
        """Borrow the exact receiver allocation after its wire has completed.

        Only the local handle is new. Allocation/view identity and byte size
        remain the run-owned receiver's; no second storage or copy is created.
        The original allocation event is carry-in for this consumer trace.
        """
        if (type(owned_tensor) is not ForwardTensor or owned_tensor.trace is self
                or owned_tensor.trace.rank != self.rank or type(binding) is not _PDHiddenReceiveBinding
                or binding.phase != "resident" or role not in ("hidden", "ids")):
            raise ValueError("PD receive input requires its actual completed wire and independent owner")
        owner, view = owned_tensor.trace, owned_tensor.view
        window = binding.window
        actual = tuple((hidden if role == "hidden" else ids) for rank,hidden,ids in binding.backing_views
            if rank == self.rank)
        if (binding.pool_name != window.destination_pool or binding.request_id != window.request_id
                or binding.model_sha256 != window.model.config_sha256 or self.rank not in window.destination_ranks
                or sum(count for _,count in binding.row_spans) != window.token_end-window.token_start
                or view.allocation_id not in owner._persistent_ids or owner._views[view.view_id] is not view
                or view.view_id != view.allocation_id or view.offset_bytes != 0
                or view.shape != ((binding.capacity_rows,window.model.hc_mult*window.model.hidden_size)
                    if role == "hidden" else (binding.capacity_rows,))
                or view.dtype != ("bf16" if role == "hidden" else "int32")
                or not owned_tensor.is_contiguous):
            raise ValueError("PD receive input changed its actual leased backing or packet geometry")
        if len(actual) != 1 or actual[0] is not view:
            raise ValueError("PD receive consumer must use its lease's original allocation/view identity")
        allocation = owner._allocations[view.allocation_id]
        if allocation.freed_event is not None or allocation.size_bytes != prod(view.shape)*view.element_bytes:
            raise ValueError("PD receive input cannot borrow freed or oversized receiver storage")
        rank_index = window.destination_ranks.index(self.rank)
        ports = tuple(port if type(port) is TensorView else port.view for port in window.hidden_ports[rank_index])
        if (not ports or any(type(port) is not TensorView for port in ports)
                or type(window.shifted_input_ids) is not tuple
                or len(window.shifted_input_ids) != window.token_end-window.token_start):
            raise ValueError("PD receive input lost its completed packet's original producer ports/IDs")
        origin = _CompletedPDReceiveInput(binding.lease_id,binding.model_sha256,binding.pool_name,
            binding.request_id,self.rank,role,binding.row_spans,float(binding.ready_time_s),view,
            window.source_step_id,ports,window.shifted_input_ids)
        backing = view.allocation_id
        if backing in self._pd_receive_backings:
            if (self._pd_receive_backings[backing] != (owner,view)
                    or self._allocations[backing] is not allocation):
                raise ValueError("PD receive consumer cannot replace its one original allocation")
            origins = self._pd_receive_origins_by_backing[backing]
        else:
            if backing in self._allocations or view.view_id in self._views or self._recorded_graph is not None:
                raise ValueError("PD receive original backing conflicts with consumer source storage")
            origins = ()
        matching = tuple(item for item in origins if item.lease_id == origin.lease_id)
        if matching and matching != (origin,):
            raise ValueError("PD receive lease cannot change its completed wire origin")
        for prior in origins:
            if prior.lease_id != origin.lease_id and any(max(start,old) < min(start+count,old+size)
                    for start,count in origin.row_spans for old,size in prior.row_spans):
                raise ValueError("PD receive consumer cannot reuse rows before their prior physical ACK")
        if backing not in self._pd_receive_backings:
            self._allocations[backing] = allocation
            self._references[backing], self._writers[backing], self._readers[backing] = 0, None, set()
            self._persistent_ids.add(backing)
            self._pd_receive_backings[backing] = owner,view
            # This is the original owner's allocation event, not an allocate
            # operation performed by the consumer. It predates its Forward.
            if allocation.allocated_event not in self._events:
                self._events.insert(0,allocation.allocated_event)
        self._pd_receive_origins_by_backing[backing] = origins if matching else (*origins,origin)
        return self._handle(view)

    def retire_completed_pd_receive_inputs(self, lease_ids):
        """Drop read authority after the exact consumer's physical ACK."""
        if (type(lease_ids) is not tuple or len(set(lease_ids)) != len(lease_ids)
                or any(type(value) is not int or value <= 0 for value in lease_ids)):
            raise ValueError("PD receive input retirement requires distinct actual lease IDs")
        for backing,origins in tuple(self._pd_receive_origins_by_backing.items()):
            self._pd_receive_origins_by_backing[backing] = tuple(origin for origin in origins
                if origin.lease_id not in lease_ids)

    def _completed_pd_receive_reads(self, tensor):
        backing = tensor.view.allocation_id
        if backing not in self._pd_receive_backings:
            return ()
        _, original = self._pd_receive_backings[backing]
        view = tensor.view
        row_bytes = original.strides_bytes[0]
        if (view.dtype != original.dtype or len(view.shape) != len(original.shape)
                or view.shape[1:] != original.shape[1:] or view.strides_bytes != original.strides_bytes
                or view.offset_bytes % row_bytes):
            raise ValueError("PD receive reads require exact rows in the original backing")
        start, count = view.offset_bytes//row_bytes, view.shape[0]
        origins = tuple(origin for origin in self._pd_receive_origins_by_backing[backing]
            if any(lo <= start and start+count <= lo+length for lo,length in origin.row_spans))
        if len(origins) != 1:
            raise ValueError("PD receive read has no unique completed wire for its actual rows")
        return origins

    def _pd_receive_access_attributes(self, inputs, writes):
        """Apply the same completed-read/transport-write boundary to all launches."""
        if not self._pd_receive_backings:
            return {}
        for tensor in writes:
            if tensor.view.allocation_id in self._pd_receive_backings:
                raise ValueError("consumer cannot overwrite the receiver's transport-owned storage")
        origins = tuple(origin for tensor in inputs for origin in self._completed_pd_receive_reads(tensor))
        return {"symbolic_completed_pd_receive_inputs": origins} if origins else {}

    def declare_completed_native_prefix_input(self, tensor, origins):
        """Bind initialized logical regions to original completed native pages.

        This is an external logical input projection. It does not assert a
        shared physical backing, set a writer, generate a value, execute a
        copy or initialize any region outside the supplied page witnesses.
        """
        self._check_tensor(tensor)
        if (type(origins) is not tuple or not origins
                or tensor.view.allocation_id not in self._persistent_ids
                or self._writers[tensor.view.allocation_id] is not None
                    and self._writers[tensor.view.allocation_id] not in self._completed_source_producers
                or any(type(origin) is not CompletedNativePrefixOrigin
                    or origin.logical_input_view is not tensor.view
                    or origin.rank != self.rank for origin in origins)):
            raise ValueError("completed native prefix requires its actual live input view and validated origins")
        existing = ()
        if tensor.view.view_id in self._external_input_origins:
            prior = self._external_input_origins[tensor.view.view_id]
            if len(prior) != 3 or prior[0] != "completed_native_prefix":
                raise ValueError("native prefix cannot replace another external input contract")
            existing = prior[2]
        if set((item.request_id, item.logical_slot_delta) for item in existing).intersection(
                (item.request_id, item.logical_slot_delta) for item in origins):
            raise ValueError("native cache prefix input cannot be adopted twice")
        combined = (*existing, *origins)
        for ordinal, left in enumerate(combined):
            for right in combined[ordinal + 1:]:
                if max(left.logical_slot_delta, right.logical_slot_delta) < min(
                        left.logical_slot_delta + left.computed_tokens,
                        right.logical_slot_delta + right.computed_tokens):
                    raise ValueError("native cache input origins overlap an unreleased logical lane")
        self._external_input_origins[tensor.view.view_id] = (
            "completed_native_prefix", tensor.view, combined)
        self._native_prefix_origins_by_backing[tensor.view.allocation_id] = combined

    def retire_completed_native_prefix_inputs(self, request_ids):
        """Retire logical origins only after the owner's completed-request ACK."""
        if type(request_ids) is not tuple or any(type(key) is not str for key in request_ids):
            raise ValueError("native prefix retirement requires explicit completed request IDs")
        for backing, origins in tuple(self._native_prefix_origins_by_backing.items()):
            retained = tuple(origin for origin in origins if origin.request_id not in request_ids)
            view_id = origins[0].logical_input_view.view_id
            if retained:
                self._native_prefix_origins_by_backing[backing] = retained
                self._external_input_origins[view_id] = (
                    "completed_native_prefix", origins[0].logical_input_view, retained)
            else:
                del self._native_prefix_origins_by_backing[backing]
                del self._external_input_origins[view_id]

    def _legacy_dummy_PP_origin(self, tensor):
        self._check_tensor(tensor)
        if self._writers[tensor.view.allocation_id] is not None or tensor.view.view_id not in self._external_input_origins:
            return None
        bound = self._external_input_origins[tensor.view.view_id]
        if len(bound) == 3 and bound[0] == "completed_native_prefix":
            return None
        role, original = bound
        if original != tensor.view or tensor.view.allocation_id not in self._persistent_ids:
            raise ValueError("legacy dummy external input changed its bound layout or backing")
        return {"source": "vllm_0_30_legacy_dummy_PP_retained", "rank": self.rank, "role": role,
            "values_bound": False, "view": asdict(tensor.view),
            "allocation_bytes": self._allocations[tensor.view.allocation_id].size_bytes}

    def _complete_producer_view(self, tensor):
        """Resolve a same-layout alias to its one complete producer port."""
        self._check_tensor(tensor)
        writer = self._writers[tensor.view.allocation_id]
        if writer is None:
            raise ValueError("transfer requires an explicit source tensor producer")
        output_views = (self._completed_source_producers[writer][1]
            if writer in self._completed_source_producers else
            self._nodes[writer].attributes["symbolic_tensor_outputs"])
        ports = tuple(self._views[view_id] for view_id in output_views
            if self._views[view_id].allocation_id == tensor.view.allocation_id
            and self._views[view_id].shape == tensor.view.shape
            and self._views[view_id].strides_bytes == tensor.view.strides_bytes
            and self._views[view_id].offset_bytes == tensor.view.offset_bytes
            and self._views[view_id].dtype == tensor.view.dtype)
        if len(ports) != 1:
            raise ValueError("transfer must match exactly one complete producer region")
        return ports[0]

    def call(self, node: OperatorNode, inputs: tuple[ForwardTensor, ...], *, shape, dtype, out=None, writes=(), controls=(), parameters=()):
        """Record an operator, allocating its output unless source declares out.

        Reading aliases sees the current storage writer. Reusing out also waits
        for earlier readers/writers of that storage (WAR/WAW). Source operator
        contracts remain responsible for math, layout and supported branches.
        """
        if (not isinstance(node, OperatorNode) and not (
                self._sequence_ports is not None and type(node) is _OperatorSite) or node.rank != self.rank):
            raise ValueError("forward operator must declare this physical rank")
        node_id = self.qualify(node.node_id)
        if node_id in self._nodes:
            raise ValueError("forward operator IDs must be unique")
        if not isinstance(inputs, tuple) or (not inputs and out is None):
            raise ValueError("forward operators require tensor inputs or an explicit write-only output")
        for tensor in inputs:
            self._check_tensor(tensor)
        if not isinstance(writes, tuple):
            raise TypeError("symbolic mutation targets must be a tuple")
        for tensor in writes:
            self._check_tensor(tensor)
        if not isinstance(controls, tuple):
            raise TypeError("symbolic control dependencies must be a tuple")
        for tensor in controls:
            self._check_tensor(tensor)
        if out is not None:
            self._check_tensor(out)
            if out.view.shape != shape or out.view.dtype != dtype:
                raise ValueError("forward out layout disagrees with the declared result")
        targets = (*writes, out) if out is not None else writes
        pd_receive_attributes = self._pd_receive_access_attributes(inputs, targets)
        if type(parameters) is not tuple:
            raise TypeError("source parameter ports must be a tuple")
        for view in parameters:
            if (type(view) is not TensorView or view.view_id not in self._views
                    or self._views[view.view_id] is not view
                    or view.allocation_id not in self._persistent_ids
                    or self._writers[view.allocation_id] is not None):
                raise ValueError("parameter port requires this trace's readonly parameter")
        # Validate before recording any events or allocating output storage.
        layout = self._dense_view(node_id, shape, dtype)
        dependencies = set()
        for tensor in inputs:
            writer = self._writers[tensor.view.allocation_id]
            if writer is not None:
                dependencies.add(writer)
        for target in targets:
            storage = target.view.allocation_id
            writer = self._writers[storage]
            if writer is not None:
                dependencies.add(writer)
            dependencies.update(self._readers[storage])
        if "_workspace_roots" in vars(self) and targets:
            self._record_workspace_writes(node_id, inputs, targets, controls)
        result = self._tensor_from_view(layout) if out is None else out
        attrs = node.attributes.copy()
        parameter_ids = tuple(view.view_id for view in parameters) if parameters else ()
        attrs["symbolic_tensor_inputs"] = tuple(t.view.view_id for t in inputs) + parameter_ids
        attrs["symbolic_tensor_outputs"] = ((result.view.view_id,) + tuple(t.view.view_id for t in writes)
            if writes else (result.view.view_id,))
        if parameter_ids:
            attrs["symbolic_parameter_inputs"] = parameter_ids
        if self._native_prefix_origins_by_backing:
            backings = dict.fromkeys(tensor.view.allocation_id for tensor in (*inputs, *controls, *targets))
            native_inputs = tuple(origin for backing in backings if backing in self._native_prefix_origins_by_backing
                for origin in self._native_prefix_origins_by_backing[backing])
            initial_inputs = tuple(origin for origin in native_inputs if origin.contains_declared_initial_state)
            completed_inputs = tuple(origin for origin in native_inputs if not origin.contains_declared_initial_state)
            if completed_inputs:
                attrs["symbolic_completed_native_prefix_inputs"] = completed_inputs
            if initial_inputs:
                attrs["symbolic_declared_initial_native_prefix_inputs"] = initial_inputs
        if pd_receive_attributes:
            attrs.update(pd_receive_attributes)
        if controls:
            attrs["symbolic_tensor_controls"] = tuple(t.view.view_id for t in controls)
        self._nodes[node_id] = node.with_attributes(attrs, node_id=node_id)
        for source in sorted(dependencies):
            self._edges.append(OperatorEdge(source, node_id))
        if controls:
            control_dependencies = {self._writers[tensor.view.allocation_id] for tensor in controls}
            control_dependencies.discard(None)
            for source in sorted(control_dependencies - dependencies):
                self._edges.append(OperatorEdge(source, node_id, "barrier"))
        for tensor in inputs:
            self._readers[tensor.view.allocation_id].add(node_id)
        for view in parameters:
            self._readers[view.allocation_id].add(node_id)
        for target in (*writes, result):
            storage = target.view.allocation_id
            self._writers[storage] = node_id
            self._readers[storage].clear()
        self._event(f"return:{node_id}")
        return result

    def _record_workspace_writes(self, node_id, inputs, targets, controls):
        """Keep scratch write ordering separate from fixed tensor dependencies."""
        roots = self._workspace_roots
        scratch = {t.view.allocation_id: t.view.view_id for t in targets if t.view.allocation_id in roots}
        if not scratch:
            return
        if any(t.view.allocation_id in roots for t in (*inputs, *controls)) or any(self._readers[r] for r in scratch):
            raise ValueError("workspace inputs require explicit read dependencies")
        fixed = {self._writers[t.view.allocation_id] for t in (*inputs, *targets)
            if t.view.allocation_id not in scratch}
        for t in targets:
            if t.view.allocation_id not in scratch:
                fixed.update(self._readers[t.view.allocation_id])
        barriers = {self._writers[t.view.allocation_id] for t in controls}
        before = frozenset(self._writers[root] for root in scratch) - fixed - {None}
        self._workspace_writes.append((node_id, tuple(scratch.values()), before,
            frozenset(fixed), frozenset(barriers)))

    def call_effect(self, node, inputs, *, writes=(), controls=()):
        """Record a source launch with only declared in-place or no writes.

        A conditional kernel may launch while every lane skips its stores.
        Partial writes name real alias regions; this does not add element-level
        initialization tracking to the allocation-level dependency model.
        """
        if self._recorded_graph is not None:
            raise ValueError('a bound source program is a closed forward trace')
        if not isinstance(node, OperatorNode) or node.rank != self.rank:
            raise ValueError("forward effect must declare this physical rank")
        name=self.qualify(node.node_id)
        if name in self._nodes:
            raise ValueError("forward effect operator IDs must be unique")
        for values in (inputs,writes,controls):
            if type(values) is not tuple:
                raise TypeError("forward effect ports must be explicit tuples")
            for tensor in values:
                self._check_tensor(tensor)
        pd_receive_attributes = self._pd_receive_access_attributes(inputs,writes)
        dependencies={self._writers[tensor.view.allocation_id] for tensor in (*inputs,*writes)}
        dependencies.discard(None)
        for tensor in writes:
            dependencies.update(self._readers[tensor.view.allocation_id])
        if "_workspace_roots" in vars(self) and writes:
            self._record_workspace_writes(name, inputs, writes, controls)
        barriers={self._writers[tensor.view.allocation_id] for tensor in controls}
        barriers.discard(None)
        self._nodes[name]=node.with_attributes({**node.attributes,
            'symbolic_tensor_inputs':tuple(tensor.view.view_id for tensor in inputs),
            'symbolic_tensor_outputs':tuple(tensor.view.view_id for tensor in writes),
            **pd_receive_attributes,
            **({'symbolic_tensor_controls':tuple(tensor.view.view_id for tensor in controls)} if controls else {})},node_id=name)
        self._edges.extend(OperatorEdge(source,name) for source in sorted(dependencies))
        self._edges.extend(OperatorEdge(source,name,'barrier') for source in sorted(barriers-dependencies))
        for tensor in inputs:
            self._readers[tensor.view.allocation_id].add(name)
        for tensor in writes:
            storage=tensor.view.allocation_id
            self._writers[storage]=name
            self._readers[storage].clear()
        self._event(f'return:{name}')
        return name

    def call_outputs(self, node, inputs, *, outputs, workspace=(), controls=(), parameters=()):
        """One source operation with multiple independent fresh tensor outputs.

        Each output is (role, shape, dtype). Roles name storage; the call and
        input dependencies remain single. Optional source workspace uses the
        same layouts and is retained only within the operator scope. No tuple
        or graph record pins a handle after the caller releases it.
        """
        if (not isinstance(node, OperatorNode) and not (self._sequence_ports is not None and type(node) is _OperatorSite)) or node.rank != self.rank:
            raise ValueError("forward operator must declare this physical rank")
        name = self.qualify(node.node_id)
        if name in self._nodes or not isinstance(inputs, tuple) or not inputs:
            raise ValueError("multi-output call needs a fresh node and explicit inputs")
        for tensor in inputs:
            self._check_tensor(tensor)
        if not isinstance(controls, tuple):
            raise TypeError("symbolic control dependencies must be a tuple")
        for tensor in controls:
            self._check_tensor(tensor)
        if not isinstance(outputs, tuple) or not outputs:
            raise ValueError("multi-output call requires output role/shape/dtype tuples")
        if not isinstance(workspace, tuple):
            raise TypeError("operator workspace requires role/shape/dtype tuples")
        layouts = []
        for output in (*outputs, *workspace):
            if not isinstance(output, tuple) or len(output) != 3:
                raise TypeError("output layout must contain role, shape and dtype")
            role, shape, dtype = output
            if not isinstance(role, str) or not role:
                raise ValueError("output role must be a nonempty string")
            layout = self._dense_view(name + ":" + role, shape, dtype)
            if layout.view_id in self._views or layout.allocation_id in self._allocations:
                raise ValueError("multi-output storage IDs must be fresh")
            layouts.append(layout)
        if len({view.view_id for view in layouts}) != len(layouts):
            raise ValueError("multi-output roles must be unique")
        results = tuple(self._tensor_from_view(view) for view in layouts[:len(outputs)])
        scratch = tuple(self._tensor_from_view(view) for view in layouts[len(outputs):])
        self.call(node, inputs, shape=results[0].shape, dtype=results[0].dtype,
            out=results[0], writes=results[1:], controls=controls, parameters=parameters)
        # Keep scratch across the source operation, then let its local scope
        # release it. It is neither a returned tensor nor a separately priced op.
        del scratch
        return results

    @property
    def graph(self):
        if self._collective_ids:
            raise ValueError("rank-local collective traces require the joined group graph")
        if self._recorded_graph is not None:
            nodes, graph = self._recorded_graph
            if nodes is self._nodes and graph is not None and len(nodes) == len(graph.__dict__["nodes"]):
                return graph
        return StepOperatorGraph(tuple(self._nodes.values()), self._capture_program_edges())

    def _capture_program_edges(self):
        """Preserve synchronous source-stream boundaries around capture regions.

        Only capture entry/exit and PIECEWISE split boundaries are ordered.
        Adjacent region sinks join at the next region's first source operation,
        which gates its other independent roots. This linear-size boundary hub
        preserves the remaining intra-region DAG concurrency; it does not
        serialize every operation or infer compiler/internal stream parallelism.
        ForwardTrace describes one synchronous source program, not multistream
        execution. No new operator, tensor access or timing parameter is added.
        Ordinary traces without capture retain their exact original edges.
        """
        if not self._captures and self._capture is None:
            return tuple(self._edges)
        if self._capture is not None:
            raise ValueError("capture program boundaries require a finished source capture")
        names = tuple(self._nodes)
        regions = []

        def append_region(members, captured):
            if not members:
                return
            if not captured and regions and not regions[-1][1]:
                regions[-1][0].extend(members)
            else:
                regions.append((list(members), captured))

        cursor = 0
        for capture in self._captures:
            start = capture["node_start"]
            stop = start + len(capture["model_node_ids"])
            append_region(names[cursor:start], False)
            members, captured = [], None
            eager_indices = set()
            if "eager_attention_ranges" in capture:
                for lo, hi in capture["eager_attention_ranges"]:
                    eager_indices.update(range(lo, hi))
            for index, name in enumerate(names[start:stop], start):
                node = self._nodes[name]
                inside = not (index in eager_indices or node.kind.value in capture["eager_kinds"]
                    or (capture["runtime_mode"] == "PIECEWISE" and node.kind is OperatorType.ELEMENTWISE
                        and "source_attention_program" in node.attributes
                        and node.attributes["source_attention_program"] == "ascend_0_18_piecewise_fia"
                        and "source_component" in node.attributes
                        and node.attributes["source_component"] == "symbolic_ascend_fia_output_copy"))
                if members and inside != captured:
                    append_region(members, captured)
                    members = []
                members.append(name)
                captured = inside
            append_region(members, captured)
            cursor = stop
        append_region(names[cursor:], False)
        ownership = {name: index for index, (members, _) in enumerate(regions) for name in members}
        incoming, outgoing = set(), set()
        existing = {(edge.source, edge.destination) for edge in self._edges}
        for source, destination in existing:
            if source in ownership and destination in ownership and ownership[source] == ownership[destination]:
                incoming.add(destination)
                outgoing.add(source)
        barriers = []

        def barrier(source, destination):
            if (source, destination) not in existing:
                existing.add((source, destination))
                barriers.append(OperatorEdge(source, destination, "barrier"))

        for (before, before_capture), (after, after_capture) in zip(regions, regions[1:]):
            if not (before_capture or after_capture):
                continue
            first = after[0]
            if first in incoming:
                raise ValueError("capture boundary hub must be the next region's first source root")
            for source in before:
                if source not in outgoing:
                    barrier(source, first)
            for destination in after[1:]:
                if destination not in incoming:
                    barrier(first, destination)
        return (*self._edges, *barriers)

    @property
    def operator_order_by_rank(self):
        """Host forward call order, independent of legal DAG schedules."""
        if self._collective_ids:
            raise ValueError("collective traces require their joined group's call order")
        if "_capture_names" in vars(self) and type(self._nodes) is _EagerPorts:
            return {self.rank: self._capture_names[5]}
        return {self.rank: tuple(self._nodes)}

    @property
    def allocations(self):
        return tuple(self._allocations.values())

    @property
    def activation_allocations(self):
        if (type(self) is ForwardTrace and self._recorded_graph is not None
                and type(self._allocations) is MappingProxyType
                and type(self._persistent_ids) is frozenset and type(self._events) is tuple
                and "_closed_storage_inputs" in self.__dict__):
            allocations, persistent, events, activations = self.__dict__["_closed_storage_inputs"]
            if self._allocations is allocations and self._persistent_ids is persistent and self._events is events:
                if "_owned_memory_storage" in self.__dict__:
                    sites = activations.sites if type(activations) is _CaptureActivations else activations
                    return tuple(self._allocations[value.allocation_id] for value in sites)
                return activations
        return tuple(a for name, a in self._allocations.items() if name not in self._persistent_ids)

    @property
    def parameter_allocation_ids(self):
        """Readonly module parameters, charged by the model-weight ledger.

        These descriptors may be declared lazily while tracing a forward;
        their declaration is not a runtime parameter allocation or profile
        workspace growth. Only explicit validated parameter ports qualify.
        """
        return frozenset((*self._completed_parameter_ids,
            *(self._views[name].allocation_id for node in self._nodes.values()
                if "symbolic_parameter_inputs" in node.attributes
                for name in node.attributes["symbolic_parameter_inputs"])))

    @property
    def views(self):
        return tuple(self._views.values())

    @property
    def event_order(self):
        return tuple(self._events)


def _copy_capture_dicts(value):
    """Detach public mutable capture metadata; source tuples remain immutable."""
    if type(value) is dict:
        return {key: _copy_capture_dicts(item) for key, item in value.items()}
    return value


def _stage_subgraph_edges(edges, nodes, allowed_external):
    """Keep a stage's local edges; verify external endpoints belong to other stages.

    Cross-stage dependencies remain in the composed pipeline graph. They are
    omitted only from the stage-local template graph, and an endpoint that is
    neither local nor a node of another staged part fails closed.
    """
    if allowed_external is False:
        return tuple(edges)
    if not isinstance(allowed_external, (set, frozenset)):
        raise TypeError("stage subgraph external nodes must be a declared node-id set")
    local = set(nodes)
    kept = []
    for edge in edges:
        source_local, destination_local = edge.source in local, edge.destination in local
        if source_local and destination_local:
            kept.append(edge)
        elif ((source_local and edge.destination in allowed_external)
                or (destination_local and edge.source in allowed_external)):
            continue
        else:
            raise ValueError(f"staged source edge has an undeclared external endpoint: {edge}")
    return tuple(kept)


class ForwardSourceProgram:
    """Bind a recorded complete source to values from its actual source prefix.

    Bindings describe source-produced metadata fields, not a second model DAG.
    Every static operator, typed view, alias, lifetime and capture event remains
    in the complete trace. IDs are local to each graph; reusing their spelling
    never declares cross-step physical allocation or KV backing identity.
    """

    @cached_property
    def rank_programs(self):
        # A collective already owns its member programs. Only a program
        # used directly as a root needs a stable singleton rank table.
        return (self,)

    def __init__(self, source, prefix, *, node_bindings, allocation_bindings, collective_groups=None,
                 activation_graph=None, transient_allocation_bindings=(), view_bindings=(), capture_bindings=(), geometry_rebind=False,
                 stage_subgraph=False):
        if type(geometry_rebind) is not bool:
            raise TypeError("source geometry rebinding requires an explicit boolean")
        self.geometry_rebind = geometry_rebind
        if not isinstance(source, ForwardTrace) or not isinstance(prefix, ForwardTrace):
            raise TypeError("source program requires actual complete and prefix traces")
        if (source.namespace != prefix.namespace or source.rank != prefix.rank
                or source._capture is not None or prefix._capture is not None
                or source._checkpoints and not (geometry_rebind and source is prefix)
                or source._workspace_capacities and not (geometry_rebind and source is prefix
                    and (source._sequence_ports is not None or "_eager_workspace_template" in vars(source)))
                or (source._collective_ids and collective_groups is None and activation_graph is None)):
            raise ValueError("source program requires a closed ordinary rank-local source")
        self.source, self.prefix = source, prefix
        self.collective_attribute_bindings = ()
        self.collective_geometry_bindings = ()
        self.node_bindings = tuple(node_bindings)
        self._parameter_layout = None
        persistent_bindings = tuple(allocation_bindings)
        transient_bindings = tuple(transient_allocation_bindings)
        self.allocation_bindings = (*persistent_bindings, *transient_bindings)
        self.view_bindings, self.capture_bindings = tuple(view_bindings), tuple(capture_bindings)
        if len({target for target, _ in self.allocation_bindings}) != len(self.allocation_bindings):
            raise ValueError("source geometry allocation targets must be unique")
        if len({target for target, _ in self.view_bindings}) != len(self.view_bindings):
            raise ValueError("source geometry view targets must be unique")
        self.transient_origins = {origin for _, origin in transient_bindings}
        self.bound_prefix_views = {origin for _, origin in self.view_bindings}
        self.capture_fields = {}
        capture_targets = set()
        capture_geometry = ("logical_tokens", "model_input_tokens", "key", "inputs", "output")
        for target, origin, fields in self.capture_bindings:
            if (type(target) is not int or type(origin) is not int
                    or (fields != ("logical_tokens",)
                        and not (geometry_rebind and fields == capture_geometry))
                    or target in capture_targets or origin in self.capture_fields
                    or not 0 <= target < len(source.source_captures)
                    or not 0 <= origin < len(prefix.source_captures)
                    or any(type(capture["logical_tokens"]) is not int
                        or type(capture["model_input_tokens"]) is not int
                        or not 0 < capture["logical_tokens"] <= capture["model_input_tokens"]
                        for capture in (source.source_captures[target], prefix.source_captures[origin]))
                    or not geometry_rebind and source.source_captures[target]["logical_tokens"] != prefix.source_captures[origin]["logical_tokens"]):
                raise ValueError("source capture binding requires explicit matching logical token extents")
            capture_targets.add(target)
            self.capture_fields[origin] = fields
        for target, origin in self.view_bindings:
            left, right = source._views[target], prefix._views[origin]
            if ((left.dtype, left.element_bytes, len(left.shape)) != (
                    right.dtype, right.element_bytes, len(right.shape))
                    or not geometry_rebind and (left.shape, left.strides_bytes, left.offset_bytes) != (
                        right.shape, right.strides_bytes, right.offset_bytes)):
                raise ValueError("initial source view binding has incompatible typed geometry")
        if activation_graph is not None:
            # A rank's real dependencies can start at another pool. Validate
            # them on the single joined DAG instead of inventing local roots.
            if source is not prefix or type(activation_graph) is not StepOperatorGraph:
                raise ValueError("activation rank must reference its complete source graph")
            self.graph = activation_graph
            self._activation_nodes = tuple(source._nodes.values())
        elif collective_groups is not None:
            if (not isinstance(collective_groups, tuple) or len(collective_groups) != 2
                    or any(not isinstance(group, ForwardCollectiveGroup) for group in collective_groups)
                    or not any(source is trace for trace in collective_groups[0].traces)
                    or not any(prefix is trace for trace in collective_groups[1].traces)):
                raise ValueError("rank program requires its complete source and prefix collective groups")
            edges = _stage_subgraph_edges(source._capture_program_edges(), source._nodes, stage_subgraph)
            self.graph = StepOperatorGraph(tuple(source._nodes.values()), edges)
        else:
            self.graph = (StepOperatorGraph(tuple(source._nodes.values()),
                _stage_subgraph_edges(source._capture_program_edges(), source._nodes, stage_subgraph))
                if stage_subgraph is not False else source.graph)
        if stage_subgraph is not False:
            # Only the joined pipeline owns cross-stage dependencies. Retain
            # the validated boundary ports for subsequent scratch rebindings.
            self._external_stage_nodes = frozenset(name for edge in source._edges
                for name in (edge.source, edge.destination) if name in stage_subgraph)
        # A declaration binds open slots directly. It has no independently
        # recorded prefix to compare against the same symbolic instruction.
        unbound = geometry_rebind and prefix is source and source._sequence_ports is not None
        ignored_shapes, ignored_attributes = {}, {}
        for target, origin, shapes, attributes in self.node_bindings:
            node, current = source._nodes[target], prefix._nodes[origin]
            if not geometry_rebind and any(node.shape[name] != current.shape[name] for name in shapes):
                raise ValueError("source program initial shape binding disagrees with complete source")
            if not geometry_rebind and any(node.attributes[name] != current.attributes[name] for name in attributes):
                raise ValueError("source program initial attribute binding disagrees with complete source")
            if unbound:
                if (target != origin or not node.shape.keys() >= set(shapes)
                        or not node.attributes.keys() >= set(attributes)):
                    raise ValueError("declared source ports must identify their own instruction fields")
                continue
            if origin not in ignored_shapes:
                ignored_shapes[origin], ignored_attributes[origin] = set(), set()
            ignored_shapes[origin].update(shapes)
            ignored_attributes[origin].update(attributes)
        self.prefix_contract = () if unbound else tuple((name, node.kind, node.pool_name, node.dtype, node.variant, node.rank,
            {key: value for key, value in node.shape.items()
                if name not in ignored_shapes or key not in ignored_shapes[name]},
            {key: value for key, value in node.attributes.items()
                if name not in ignored_attributes or key not in ignored_attributes[name]})
            for name, node in prefix._nodes.items())
        self.ignored_shapes, self.ignored_attributes = ignored_shapes, ignored_attributes
        self.bound_prefix_allocations = {origin for _, origin in self.allocation_bindings}
        for target, origin in self.allocation_bindings:
            transient = origin in self.transient_origins
            if ((target in source._persistent_ids) != (not transient)
                    or (origin in prefix._persistent_ids) != (not transient)):
                raise ValueError("source geometry binding must preserve its declared persistent/transient role")
            left_allocation = self._allocation_geometry(source._allocations[target])
            right_allocation = self._allocation_geometry(prefix._allocations[origin])
            if (left_allocation[1:] if geometry_rebind else left_allocation) != (
                    right_allocation[1:] if geometry_rebind else right_allocation):
                raise ValueError("source program initial persistent allocation geometry disagrees")
            left, right = source._views[target], prefix._views[origin]
            if left.allocation_id != target or right.allocation_id != origin:
                raise ValueError("persistent program geometry requires the complete backing view")
            if ((left.dtype, left.element_bytes, len(left.shape)) != (
                    right.dtype, right.element_bytes, len(right.shape))
                    or not geometry_rebind and (left.shape, left.strides_bytes, left.offset_bytes) != (
                        right.shape, right.strides_bytes, right.offset_bytes)):
                raise ValueError("source program initial persistent view geometry disagrees")

    @staticmethod
    def _allocation_geometry(allocation):
        return (allocation.size_bytes, allocation.device_id, allocation.memory_domain,
            allocation.address_level, allocation.base_address_bytes, allocation.mapping_ref)

    def _capture_contract(self, trace):
        if not self.capture_fields:
            return trace.source_captures
        return tuple({name: value for name, value in capture.items()
            if index not in self.capture_fields or name not in self.capture_fields[index]}
            for index, capture in enumerate(trace.source_captures))

    def bind(self, prefix, *, native_frame=False):
        """Return a complete bound trace, or a cache miss for changed source structure."""
        if not isinstance(prefix, ForwardTrace):
            raise TypeError("source binding requires an actual prefix trace")
        if (prefix.namespace != self.source.namespace or prefix.rank != self.source.rank
                or tuple(prefix._nodes) != tuple(item[0] for item in self.prefix_contract)):
            return None
        if len(prefix.source_captures) != len(self.prefix.source_captures):
            return None
        for _, origin, _ in self.capture_bindings:
            capture = prefix.source_captures[origin]
            if (type(capture["logical_tokens"]) is not int or type(capture["model_input_tokens"]) is not int
                    or not 0 < capture["logical_tokens"] <= capture["model_input_tokens"]):
                return None
        if (prefix.event_order != self.prefix.event_order or self._capture_contract(prefix) != self._capture_contract(self.prefix)
                or prefix._persistent_ids != self.prefix._persistent_ids
                or prefix._references != self.prefix._references or prefix._writers != self.prefix._writers
                or prefix._readers != self.prefix._readers
                or tuple(prefix._allocations) != tuple(self.prefix._allocations)
                or tuple(prefix._views) != tuple(self.prefix._views)):
            return None
        for name, allocation in prefix._allocations.items():
            if name not in self.bound_prefix_allocations:
                if allocation != self.prefix._allocations[name]:
                    return None
            elif tuple(getattr(allocation, field) for field in ("device_id", "memory_domain", "address_level", "base_address_bytes", "mapping_ref", "allocated_event", "freed_event")) != tuple(
                    getattr(self.prefix._allocations[name], field) for field in ("device_id", "memory_domain", "address_level", "base_address_bytes", "mapping_ref", "allocated_event", "freed_event")):
                return None
        for name, view in prefix._views.items():
            if name not in self.bound_prefix_allocations and name not in self.bound_prefix_views:
                if view != self.prefix._views[name]:
                    return None
            else:
                old = self.prefix._views[name]
                if (view.allocation_id, view.offset_bytes, view.dtype, view.element_bytes, len(view.shape)) != (
                        old.allocation_id, old.offset_bytes, old.dtype, old.element_bytes, len(old.shape)):
                    return None
        for name, kind, pool, dtype, variant, rank, shape, attributes in self.prefix_contract:
            node = prefix._nodes[name]
            if (node.kind, node.pool_name, node.dtype, node.variant, node.rank) != (kind, pool, dtype, variant, rank):
                return None
            actual_shape = {key: value for key, value in node.shape.items()
                if name not in self.ignored_shapes or key not in self.ignored_shapes[name]}
            actual_attributes = {key: value for key, value in node.attributes.items()
                if name not in self.ignored_attributes or key not in self.ignored_attributes[name]}
            if actual_shape != shape or actual_attributes != attributes:
                return None
        result = copy(self.source)
        if not native_frame:
            result._nodes, result._allocations, result._views = (
                dict(self.source._nodes), dict(self.source._allocations), dict(self.source._views))
        if native_frame:
            # Several layers commonly read exactly the same prefix fields.
            # Share only identical reads, never a previous binding's values.
            if self._parameter_layout is None or self._parameter_layout[0] is not self.node_bindings:
                slots, layout = {}, {}
                for target, origin, shapes, attributes in self.node_bindings:
                    read = (origin, shapes, attributes)
                    if read not in slots:
                        slots[read] = len(slots)
                    layout[target] = slots[read]
                self._parameter_layout = self.node_bindings, MappingProxyType(layout), tuple(slots)
            _, layout, reads = self._parameter_layout
            packets = []
            for origin, shapes, attributes in reads:
                current = prefix._nodes[origin]
                shape = {name: current.shape[name] for name in shapes}
                if any(type(value) is not int or value < 0 for value in shape.values()):
                    raise ValueError("source frame requires canonical bound shape dimensions")
                packets.append((shape, {name: current.attributes[name] for name in attributes}))
            result._nodes = _source_rank_frame(self, _SourceParameterSlots(layout, packets))
            if result._nodes is None: return None
        elif self.source._collective_ids:
            for target, origin, shapes, attributes in self.node_bindings:
                node, current = result._nodes[target], prefix._nodes[origin]
                result._nodes[target] = node.with_updates(
                    {name: current.shape[name] for name in shapes},
                    {name: current.attributes[name] for name in attributes})
        else:
            validated_shapes = {}
            for target, origin, shapes, attributes in self.node_bindings:
                node, current = result._nodes[target], prefix._nodes[origin]
                bound_attributes = dict(node.attributes)
                for name in attributes:
                    bound_attributes[name] = current.attributes[name]
                if shapes:
                    shape = dict(node.shape)
                    for name in shapes:
                        shape[name] = current.shape[name]
                    # Bindings often update the same homogeneous attention shape
                    # in every layer. Validate once per exact shape in this bind;
                    # node IDs, rank and source annotations remain independently
                    # bound. Noncanonical values retain the ordinary constructor.
                    canonical = (type(node) is OperatorNode and all(
                        type(name) is str and type(value) is int
                        for name, value in shape.items()))
                    key = tuple(shape.items()) if canonical else None
                    if canonical and key in validated_shapes:
                        bound = node.with_attributes(bound_attributes)
                        object.__setattr__(bound, "shape", validated_shapes[key])
                    else:
                        bound = replace(node, shape=shape, attributes=bound_attributes)
                        if canonical:
                            validated_shapes[key] = bound.shape
                    result._nodes[target] = bound
                else:
                    result._nodes[target] = node.with_attributes(bound_attributes)
        native_storage = native_frame and _bind_native_storage(self, result, prefix._allocations, prefix._views)
        if not native_storage:
            if native_frame:
                result._allocations, result._views = dict(self.source._allocations), dict(self.source._views)
            self._bind_storage_parameters(result, prefix._allocations, prefix._views, prefix.source_captures)
        else:
            self._bind_capture_parameters(result, prefix.source_captures)
        if native_frame:
            result._recorded_graph = (result._nodes, None)
            _seal_native_bound_storage(self, result)
            if not self.source._collective_ids:
                result._recorded_graph = (result._nodes, _issue_source_frame(self, result, {}))
        else:
            graph = self.graph.with_nodes(result._nodes.values())
            result._recorded_graph = (result._nodes, graph)
        result._captures = [_copy_capture_dicts(capture) for capture in result.source_captures]
        return result


    def _bind_storage_parameters(self, result, allocations, views, captures):
        for target, origin in self.allocation_bindings:
            old = result._allocations[target]
            result._allocations[target] = allocations[origin].with_lifetime(
                target, old.allocated_event, old.freed_event)
            result._views[target] = views[origin].with_identity(target, target)
        for target, origin in self.view_bindings:
            old = result._views[target]
            result._views[target] = views[origin].with_identity(target, old.allocation_id)
        if self.view_bindings or self.transient_origins:
            for view in result._views.values():
                end = region_end(view.region())
                limit = result._allocations[view.allocation_id].size_bytes
                if end > limit:
                    raise ValueError(f"bound source view exceeds its actual backing allocation: {view!r}, {end=} {limit=}")
        self._bind_capture_parameters(result, captures)

    def _bind_capture_parameters(self, result, captures):
        if self.capture_bindings:
            result._captures = [dict(capture) for capture in self.source.source_captures]
            for target, origin, fields in self.capture_bindings:
                for name in fields:
                    if name != "output":
                        result._captures[target][name] = _copy_capture_dicts(captures[origin][name])
                        continue
                    source_capture = self.source.source_captures[target]
                    output = source_capture["output"]
                    storage_id = f"rank:{result.rank}:{source_capture['key']}:hidden_states"
                    if output["storage_id"] != storage_id:
                        raise ValueError("capture geometry requires its declared terminal hidden-state port")
                    view = result._views[output["allocation_id"]]
                    allocation = result._allocations[view.allocation_id]
                    result._captures[target][name] = {**output,
                        "storage_id": f"rank:{result.rank}:{captures[origin]['key']}:hidden_states",
                        "shape": view.shape, "bytes": allocation.size_bytes}


@dataclass(frozen=True, slots=True, eq=False)
class _CaptureActivations:
    """Read current backing values under a rank's validated local lifetimes."""

    sites: tuple[MemoryAllocation, ...]
    values: tuple[MemoryAllocation, ...]

    @classmethod
    def bind(cls, sites, ports, inputs):
        """Keep static storage and substitute each current input at all its lifetimes."""
        current = list(sites)
        for positions, value in zip(ports, inputs, strict=True):
            for i in positions:
                current[i] = value
        return cls(sites, tuple(current))

    def __len__(self):
        return len(self.sites)

    def __getitem__(self, index):
        site = self.sites[index]
        return self.values[index].with_lifetime(site.allocation_id, site.allocated_event, site.freed_event)


def _source_activation_allocations(trace):
    """Private closed storage for internal reporters; public receipts own copies."""
    if (type(trace) is ForwardTrace and "_owned_memory_storage" in trace.__dict__
            and "_closed_storage_inputs" in trace.__dict__):
        allocations, persistent, events, activations = trace.__dict__["_closed_storage_inputs"]
        if trace._allocations is allocations and trace._persistent_ids is persistent and trace._events is events:
            if ("_capture_lifetime_inputs" in vars(trace)
                    and trace._capture_lifetime_inputs[0] is trace._closed_storage_inputs
                    and (_BYPASS_REUSE.get() or not trace._owned_memory_storage[2].cache.keys() <= persistent)):
                return trace.activation_allocations
            return activations
    if type(trace) is ForwardTrace and "_capture_storage" in vars(trace) and "_eager_storage" in vars(trace):
        _, sealed, _, persistent, events = trace._eager_storage
        if trace._allocations is sealed and trace._events is events and trace._persistent_ids is persistent:
            return trace._capture_storage[3]
    return trace.activation_allocations


@dataclass(frozen=True, slots=True)
class _StepNames:
    """A reversible prefix change. Collective submissions have a second prefix."""

    source: str
    target: str
    nested: Mapping | None = None
    reverse: Mapping | None = None

    def __getitem__(self, old):
        if not old.startswith(self.source):
            raise ValueError("eager object is outside its recorded namespace")
        if self.nested is not None and old in self.nested:
            return self.nested[old]
        return self.target + old[len(self.source):]

    def original(self, name):
        if not name.startswith(self.target):
            raise KeyError(name)
        if self.reverse is not None and name in self.reverse:
            return self.reverse[name]
        return self.source + name[len(self.target):]

    def event(self, event):
        if event is None:
            return None
        if event.endswith((":capture.begin", ":capture.end")) and event.count(":") == 1:
            return event
        index, kind, name = event.split(":", 2)
        return f"{index}:{kind}:{self[name]}"


class _EagerPorts(Mapping):
    """Project only requested public identities from a closed local frame."""

    def __init__(self, field, base, names):
        self.field, self.base, self.names = field, base, names
        self.runtime_norm_inputs = False
        self.cache = {}
        self.receipts = {}
        self.ordered_nodes = None

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        return map(self.names.__getitem__, self.base)

    def __getitem__(self, name):
        if name not in self.cache:
            old = self.names.original(name)
            if self.field == "node":
                base = self.base
                owned_packet = False
                if type(base) is _SourceFrameNodes and old not in base.cache:
                    node = base.base[old]
                    changes, attrs = base.updates[old] if old in base.updates else ({}, {})
                    # Both owners snapshot plain dictionaries. Union merges
                    # their backing tables directly into a fresh dictionary,
                    # preserving the original order and updated values.
                    owned_packet = type(node) is OperatorNode and type(base.updates) is _SourceParameterSlots
                    values = node.attributes | attrs if owned_packet else {**node.attributes, **attrs}
                else:
                    node, changes = base[old], {}
                    values = node.attributes.copy()
                # Keep runtime-only Norm launch facts on the lowering body.
                # The public trace describes the model's own operands.
                if (self.runtime_norm_inputs and node.kind is OperatorType.NORM
                        and node.variant in ("rmsnorm", "add_rmsnorm")):
                    if values.pop("source_batch_invariant") is not False:
                        raise ValueError("compiled Norm differs from its runtime declaration")
                _bind_eager_ports(values, self.names)
                if type(node) is _OperatorSite:
                    current = OperatorNode(name, node.kind, node.pool_name, {**node.shape, **changes},
                        node.dtype, node.variant, node.rank, values)
                else:
                    current = node.with_attributes(values, node_id=name)
                if changes and type(node) is not _OperatorSite:
                    shape = node.shape | changes if owned_packet else {**node.shape, **changes}
                    object.__setattr__(current, "shape", MappingProxyType(shape))
                self._record_node(name, current)
            elif self.field == "view":
                view = self.base[old]
                current = view.with_identity(name, self.names[view.allocation_id])
            elif self.field == "allocation":
                allocation = self.base[old]
                current = allocation.with_lifetime(name, self.names.event(allocation.allocated_event),
                    self.names.event(allocation.freed_event))
            elif self.field == "predecessor":
                current = tuple(map(self.names.__getitem__, self.base[old]))
            else:
                raise ValueError("unknown eager port")
            self.cache[name] = current
        return self.cache[name]

    def _record_node(self, name, current):
        self.receipts[name] = (current, current.node_id, current.shape, current.attributes,
            current.kind, current.pool_name, current.dtype, current.variant, current.rank)

    def copy(self):
        return dict(self.items())

    def ordered(self):
        if self.ordered_nodes is None:
            self.ordered_nodes = tuple(self.values())
        return self.ordered_nodes


_CACHE_PORT_FIELDS = ("symbolic_tensor_inputs", "symbolic_tensor_outputs", "symbolic_parameter_inputs")


def _cache_port_attributes(base, name):
    if type(base) is _SourceFrameLookup:
        frame = base.frame
        origin = frame.origins[name]
        if origin is None:
            return (frame.detached_nodes[name] if name in frame.detached_nodes
                    else frame.base_nodes[name]).attributes
        base = frame.joined if origin == "collective" else frame.node_maps[origin]
    if type(base) is _SourceFrameNodes and name not in base.cache:
        attrs = base.base[name].attributes
        if name in base.updates:
            _, changes = base.updates[name]
            if not changes.keys().isdisjoint(_CACHE_PORT_FIELDS):
                return {**attrs, **changes}
        return attrs
    return base[name].attributes


class DeviceCachePorts:
    """Run-local names of tensor operands in one captured namespace.

    Captured layers often keep the same tensor names as shapes and expert
    routes change. Re-read the three current port sequences on every bind.
    Only immutable names can survive a step. Transient keys always belong
    to the current invocation, including when a capture is repeated.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.namespace = None
        self.rows = {}

    def bind(self, graph, namespaces, invocation):
        nodes = graph._nodes_by_id
        bypass = _BYPASS_REUSE.get()
        eager = not bypass and type(nodes) is _EagerPorts and nodes.field == "node"
        if eager:
            names = nodes.names
            # A collective can introduce a second prefix inside a tensor ID.
            # Snapshot both directions so in-place map edits invalidate rows.
            namespace = (names.source, names.target,
                None if names.nested is None else dict(names.nested),
                None if names.reverse is None else dict(names.reverse))
            if namespace != self.namespace:
                self.namespace = namespace
                self.rows = {}
        rows = self.rows

        def resolve(node_id, rank):
            prefix = namespaces[rank] if namespaces and rank in namespaces else ""
            if not eager or node_id in nodes.cache:
                attrs = (graph.node(node_id).attributes if bypass
                         else _cache_port_attributes(nodes, node_id))
                inputs, outputs, parameters = (attrs[k] if k in attrs else () for k in _CACHE_PORT_FIELDS)
                return (tuple(("parameter", x.removeprefix(prefix)) if x in parameters
                              else (invocation, x) for x in inputs),
                        tuple((invocation, x) for x in outputs))

            cached = node_id in rows
            if cached:
                old, prior_prefix, prior_inputs, prior_outputs, prior_parameters, reads, writes = rows[node_id]
            else:
                old = names.original(node_id)
            attrs = _cache_port_attributes(nodes.base, old)
            inputs = attrs["symbolic_tensor_inputs"] if "symbolic_tensor_inputs" in attrs else ()
            outputs = attrs["symbolic_tensor_outputs"] if "symbolic_tensor_outputs" in attrs else ()
            parameters = attrs["symbolic_parameter_inputs"] if "symbolic_parameter_inputs" in attrs else ()
            if (not cached or prior_prefix != prefix or prior_inputs is not inputs
                    or prior_outputs is not outputs or prior_parameters is not parameters):
                rename = names.__getitem__
                persistent = tuple(map(rename, parameters))
                reads = tuple(("parameter", name.removeprefix(prefix)) if name in persistent
                              else name for name in map(rename, inputs))
                writes = tuple(map(rename, outputs))
                if ((cached or len(rows) < self.capacity)
                        and type(inputs) is type(outputs) is type(parameters) is tuple
                        and all(type(x) is str for x in (*inputs, *outputs, *parameters))):
                    rows[node_id] = old, prefix, inputs, outputs, parameters, reads, writes
            bound = []
            for name in reads:
                bound.append((invocation, name) if isinstance(name, str) else name)
            if len(writes) == 1:
                return tuple(bound), ((invocation, writes[0]),)
            return tuple(bound), tuple((invocation, name) for name in writes)

        return resolve


_RANK_QUALIFY = ForwardTrace.qualify
_RANK_QUALIFY_CODE = _RANK_QUALIFY.__code__


@dataclass(frozen=True, slots=True)
class _LocalCollectiveOrder:
    """A rank-local port contains both the worker and the joined operation."""

    ranks: tuple
    submissions: Mapping

    @classmethod
    def compile(cls, frame):
        if (type(frame) is not ForwardCollectiveGroup or frame.subgroups or not frame._submissions
                or type(frame._submissions) is not dict or any(type(name) is not str for name in frame._submissions)
                or ForwardTrace.qualify is not _RANK_QUALIFY or _RANK_QUALIFY.__code__ is not _RANK_QUALIFY_CODE):
            return None
        ranks = []
        # Keep a reference to the joined name, not a separate slice per rank.
        expected = {name: (name, {}) for name in frame._submissions}
        for trace in frame.traces:
            if (type(trace) is not ForwardTrace or type(trace.namespace) is not str
                    or type(trace.rank) is not int or "qualify" in vars(trace)
                    or type(trace._collective_ids) not in (set, frozenset)):
                return None
            prefix = trace.namespace + ":"
            local = tuple(trace._collective_ids)
            joined = []
            for port in local:
                if type(port) is not str or not port.startswith(prefix):
                    return None
                name = port[len(prefix):]
                if name not in expected or trace.qualify(name) != port:
                    return None
                original, ports = expected[name]
                ports[trace.rank] = port
                joined.append(original)
            ranks.append((trace.rank, trace.namespace, local, tuple(joined)))
        if any(len(ports) != len(ranks) for _, ports in expected.values()):
            return None
        return cls(tuple(ranks), MappingProxyType({name: MappingProxyType(ports)
            for name, ports in expected.values()}))

    def matches(self, bound):
        if (type(bound._submissions) is not dict or len(bound.traces) != len(self.ranks)
                or ForwardTrace.qualify is not _RANK_QUALIFY
                or _RANK_QUALIFY.__code__ is not _RANK_QUALIFY_CODE or bound._submissions != self.submissions):
            return False
        for trace, (rank, namespace, local, _) in zip(bound.traces, self.ranks, strict=True):
            if (type(trace) is not ForwardTrace or "qualify" in vars(trace)
                    or type(trace.rank) is not int or trace.rank != rank or type(trace.namespace) is not str
                    or trace.namespace != namespace or type(trace._collective_ids) not in (set, frozenset)
                    or tuple(trace._collective_ids) != local):
                return False
        return True


@dataclass(frozen=True, slots=True)
class _LocalNameOrder:
    """Immutable sites of one compiled group, independent of step names."""

    source: str
    order: tuple
    members: frozenset
    suffixes: tuple
    collectives: _LocalCollectiveOrder | None = field(compare=False, repr=False)

    def bind(self, order, names, group=None, projection=None):
        if (order is not self.order or type(names) is not _StepNames
                or _BYPASS_REUSE.get()):
            return None
        # Rank and joined sites can use a single substitution only while
        # the group prefix preserves the rank prefix. Nested collective
        # IDs still have to go through the actual submission map.
        if group is not None:
            if (type(group) is not _StepNames or group.nested
                    or not names.source.startswith(group.source)
                    or names.target != group.target + names.source[len(group.source):]):
                return None
        root = names if group is None else group
        if (root.source != self.source or type(root.target) is not str
                or names.nested and not self.members.isdisjoint(names.nested)):
            return None
        if projection is not None and "order" in projection:
            previous, target, current = projection["order"]
            if previous is self and target == root.target:
                return current
        current = tuple(map(root.target.__add__, self.suffixes))
        if projection is not None:
            projection["order"] = self, root.target, current
        return current


def _bind_local_name_order(program, frame, source, order):
    """Keep at most one immutable order on this program, never a step ID."""
    if "_local_name_order" in vars(program):
        previous = program._local_name_order
        if previous.order is order and previous.source == source:
            frame._local_name_order = previous
            return
    if (type(order) is tuple and type(source) is str
            and all(type(site) is str and site.startswith(source) for site in order)):
        width = len(source)
        program._local_name_order = frame._local_name_order = _LocalNameOrder(
            source, order, frozenset(order), tuple(site[width:] for site in order),
            _LocalCollectiveOrder.compile(frame))


@dataclass(frozen=True, slots=True)
class _LocalStorageOrder:
    """Local lifetimes and the persistent ports of one storage snapshot."""

    events: tuple
    namespace: str
    persistent: frozenset
    suffixes: tuple
    nested: frozenset
    positions: tuple

    def bind_persistent(self, current, names, projection=None):
        if (current is not self.persistent or type(names) is not _StepNames
                or names.source != self.namespace + ":" or type(names.target) is not str
                or _BYPASS_REUSE.get() or current.intersection(names.nested or ()) != self.nested):
            return frozenset(map(names.__getitem__, current))
        if projection is not None:
            # A named capture can recur after a change of batch. Only the
            # collective ports can escape the ordinary prefix translation.
            submitted = tuple(names.nested[name] for _, name in self.positions)
            if not all(type(port) is str for port in submitted):
                return frozenset(map(names.__getitem__, current))
            if "persistent_names" in projection:
                order, target, ports, previous = projection["persistent_names"]
                if order is self and target == names.target and ports == submitted:
                    return previous
        values = map(names.target.__add__, self.suffixes)
        if self.positions:
            # Keep the original insertion order even for nested submissions.
            values = list(values)
            for index, name in self.positions:
                values[index] = names.nested[name]
        result = frozenset(values)
        if projection is not None:
            projection["persistent_names"] = self, names.target, submitted, result
        return result


def _bind_local_event_order(program, trace):
    """Validate immutable rank-local ports once, before lazy projection.

    Checkpoints and transfers use other name mappings. Collective submissions
    are local ports whose nested names come from the current invocation.
    """
    if trace._checkpoints or trace._transport_event_positions:
        return
    persistent = trace._persistent_ids
    if "_local_event_order" in vars(program):
        order = program._local_event_order
        if (order.events is trace._events and order.namespace == trace.namespace
                and order.persistent is persistent):
            trace._local_event_order = order
            return order
    order = _record_local_event_order(trace)
    if order is not None:
        program._local_event_order = order
    return order


def _record_local_event_order(trace, *, pipeline_namespace=None):
    """Seal the rank events whose only dynamic input is a step prefix.

    PP send and receive events refer to a joined operation. The enclosing
    pipeline prefix covers both those operations and the local rank ports.
    """
    if trace._checkpoints or type(trace._events) is not tuple:
        return
    namespace = pipeline_namespace if trace._transport_event_positions else trace.namespace
    if namespace is None:
        return
    prefix, rank_prefix = namespace + ":", trace.namespace + ":"
    if not rank_prefix.startswith(prefix):
        return
    for index, event in enumerate(trace._events):
        if type(event) is not str:
            return
        if event.endswith((":capture.begin", ":capture.end")):
            if event.count(":") != 1:
                return
            continue
        _, kind, name = event.split(":", 2)
        if kind in ("send", "receive"):
            port = kind + ":" + name
            if (port not in trace._transport_event_positions or trace._transport_event_positions[port] != index
                    or not name.startswith(prefix) or name.startswith(rank_prefix)):
                return
        elif not name.startswith(rank_prefix):
            return
    persistent = trace._persistent_ids
    if type(persistent) is not frozenset or any(
            type(name) is not str or not name.startswith(rank_prefix) for name in persistent):
        return
    nested = persistent.intersection(trace._collective_ids)
    width = len(prefix)
    trace._local_event_order = _LocalStorageOrder(
        trace._events, namespace, persistent, tuple(name[width:] for name in persistent),
        nested, tuple((i, name) for i, name in enumerate(persistent) if name in nested))
    return trace._local_event_order


@dataclass(frozen=True, slots=True)
class _RankEvents(Sequence):
    """A closed local event order with invocation-specific public names."""

    base: tuple
    names: _StepNames

    def __len__(self):
        return len(self.base)

    def __getitem__(self, position):
        if isinstance(position, slice):
            return tuple(map(self.names.event, self.base[position]))
        return self.names.event(self.base[position])

    def __iter__(self):
        return map(self.names.event, self.base)


@dataclass(frozen=True)
class _RankEdges(Sequence):
    """Private rank edges are only inspected for an explicit trace export."""

    base: tuple
    names: _StepNames

    def __len__(self):
        return len(self.base)

    @cached_property
    def _projected(self):
        from itertools import groupby

        # The forward sorts each call's data dependencies by local source ID.
        # A collective carries the step prefix twice. After a rename it can
        # sort on the opposite side of an ordinary input to the same call.
        edges = []
        for (destination, kind), group in groupby(self.base, operator.attrgetter("destination", "kind")):
            sources = [edge.source for edge in group]
            current = list(map(self.names.__getitem__, sources))
            if (kind == "data" and len(sources) > 1 and self.names.nested
                    and any(name in self.names.nested for name in sources) and sources == sorted(sources)):
                current.sort()
            target = self.names[destination]
            edges.extend(OperatorEdge(source, target, kind) for source in current)
        return tuple(edges)

    def __getitem__(self, position):
        return self._projected[position]


def _matrix_row_write(packet, rows):
    dims, attrs = packet
    return not attrs and len(dims) == 1 and "m" in dims and type(dims["m"]) is int and dims["m"] == rows


@dataclass(frozen=True)
class _EagerOccurrence:
    """A closed source graph with step-local object names."""

    body: StepOperatorGraph
    current: weakref.ReferenceType
    source_prefix: str
    target_prefix: str
    nodes: _EagerPorts
    edges: tuple
    names: _StepNames
    order: tuple
    predecessors: _EagerPorts
    exported: dict
    projection: dict | None = None
    nested_sites: Mapping | None = None
    local_capture: bool = False

    def compiled_matrices(self, rows, captured, batch):
        """Reissue one capture's projections if every current row write still matches."""
        if "compiled_matrices" not in self.projection:
            return None
        ports = self.nodes
        table = ports.base
        base, layout, names, previous, domain, slots, templates = self.projection["compiled_matrices"]
        original_rows, original_batch = domain
        if (type(table) is not _SourceFrameNodes or table.base is not base
                or type(table.updates) is not _SourceParameterSlots or table.updates.layout is not layout
                or ports.names != names or previous != captured or type(rows) is not int
                or original_rows != rows or original_batch != batch
                or not _node_update_source_unchanged()):
            return None
        if not all(_matrix_row_write(table.updates.packets[slot], rows) for slot in slots):
            return None
        for old, slot, stamp, _, _ in templates:
            if (old in table.cache or layout[old] != slot or base[old]._update_parent() is not stamp
                    or table.updates.parent_ids is not None and old in table.updates.parent_ids):
                return None
        selected = {}
        for _, _, _, source, compiled in templates:
            # Inspection objects belong to this step, even when their private
            # immutable shape and qualified tensor names have not changed.
            current = source.with_attributes(source.attributes)
            name = current.node_id
            ports.cache[name] = current
            ports._record_node(name, current)
            if compiled is not None:
                selected[name] = compiled.with_attributes(compiled.attributes)
        return selected

    def remember_compiled_matrices(self, rows, captured, batch, selected):
        """Keep only immutable row updates and validated source ports."""
        ports = self.nodes
        table = ports.base
        if (type(table) is not _SourceFrameNodes or type(table.base) is not MappingProxyType
                or type(table.updates) is not _SourceParameterSlots
                or type(table.updates.layout) is not MappingProxyType
                or ports.names.nested is not None or type(rows) is not int
                or not _node_update_source_unchanged()):
            return
        slots, templates = set(), []
        for name, source in ports.cache.items():
            old = ports.names.original(name)
            node = table.base[old]
            if (type(node) is not OperatorNode or old in table.cache or old not in table.updates
                    or table.updates.parent_ids is not None and old in table.updates.parent_ids):
                return
            stamp = node._update_parent()
            if stamp is None or any(type(v) not in (int, str, bool, type(None))
                    and not (type(v) is tuple and all(type(item) is str for item in v))
                    for v in node.attributes.values()):
                return
            if not _matrix_row_write(table.updates[old], rows):
                return
            slot = table.updates.layout[old]
            slots.add(slot)
            compiled = selected[name] if name in selected else None
            templates.append((old, slot, stamp, source.with_attributes(source.attributes),
                compiled.with_attributes(compiled.attributes) if compiled is not None else None))
        self.projection["compiled_matrices"] = (table.base, table.updates.layout, ports.names,
            captured, (rows, batch), tuple(slots), tuple(templates))

    def ordered_edges(self):
        if "edges" not in self.exported:
            rename = self.nodes.names.__getitem__
            edges = tuple(OperatorEdge(rename(e.source), rename(e.destination), e.kind) for e in self.edges)
            self.exported["edges"] = edges, tuple((e.source, e.destination, e.kind) for e in edges)
        return self.exported["edges"][0]

    def matches(self, graph):
        if (self.current() is not graph or graph.block_repeats or self.nodes is not vars(graph)["nodes"]
                or self.nodes is not graph._nodes_by_id or vars(graph)["edges"] is not self.edges
                or self.nodes.names is not self.names or self.nodes.field != "node"
                or self.names.source is not self.source_prefix or self.names.target is not self.target_prefix
                or graph._topological_node_ids is not self.order or graph._predecessors_by_id is not self.predecessors
                or self.predecessors.names is not self.names or self.predecessors.field != "predecessor"
                or self.predecessors.base is not self.body._predecessors_by_id
                or self.body.source_model_execution_version is not None
                and graph.source_model_execution_version != self.body.source_model_execution_version
                or len(self.nodes.receipts) != len(self.nodes.cache)):
            return False
        for name, fields in self.nodes.receipts.items():
            node = self.nodes.cache[name]
            if (node is not fields[0] or node.node_id is not fields[1] or node.shape is not fields[2]
                    or node.attributes is not fields[3] or node.kind is not fields[4]
                    or node.pool_name is not fields[5] or node.dtype is not fields[6]
                    or node.variant is not fields[7] or node.rank is not fields[8]):
                return False
            if "symbolic_pipeline_views" in node.attributes:
                # Qualifying a PP message creates new, publicly visible
                # dictionaries. Only materialized messages need this check.
                source = self.body.node(self.nodes.names.original(name))
                ports = {"symbolic_pipeline_views": source.attributes["symbolic_pipeline_views"]}
                _bind_eager_ports(ports, self.nodes.names)
                if node.attributes["symbolic_pipeline_views"] != ports["symbolic_pipeline_views"]:
                    return False
        if "edges" not in self.exported:
            return True
        edges, receipts = self.exported["edges"]
        return all(edge.source is source and edge.destination is destination and edge.kind is kind
            for edge, (source, destination, kind) in zip(edges, receipts, strict=True))


def _bind_eager_ports(attrs, names):
    if "symbolic_prefill_workspace_requests" in attrs and attrs["symbolic_prefill_workspace_requests"] is not None:
        attrs["symbolic_prefill_workspace_requests"] = tuple(
            {**item, "view_ids": tuple(map(names.__getitem__, item["view_ids"])),
             "callee_view_ids": tuple(map(names.__getitem__, item["callee_view_ids"]))}
            for item in attrs["symbolic_prefill_workspace_requests"])
    if "symbolic_decode_selector_workspace" in attrs and attrs["symbolic_decode_selector_workspace"] is not None:
        selector = attrs["symbolic_decode_selector_workspace"]
        attrs["symbolic_decode_selector_workspace"] = {**selector, "view_id": names[selector["view_id"]]}
    if "symbolic_decode_callee_views" in attrs:
        attrs["symbolic_decode_callee_views"] = {
            key: names[value] for key, value in attrs["symbolic_decode_callee_views"].items()}
    if "symbolic_shared_topk_clear" in attrs and attrs["symbolic_shared_topk_clear"] is not None:
        clear = attrs["symbolic_shared_topk_clear"]
        attrs["symbolic_shared_topk_clear"] = {**clear, "owner_node_id": names[clear["owner_node_id"]],
            "view_id": names[clear["view_id"]]}
    if "symbolic_prefill_gather_workspace" in attrs and attrs["symbolic_prefill_gather_workspace"] is not None:
        ws = attrs["symbolic_prefill_gather_workspace"]
        attrs["symbolic_prefill_gather_workspace"] = {**ws, "view_ids": tuple(map(names.__getitem__, ws["view_ids"])),
            "scale_fp32_view_id": names[ws["scale_fp32_view_id"]]}
    for key in ("source_topk_allocation_id", "source_topk_input_writer",
                "fa3_gqa_metadata_prepare_node", "fa3_full_aot_group", "fa3_full_aot_prepare_node",
                "fa3_full_aot_copy_node", "fa3_full_aot_clear_node"):
        if key in attrs and (key != "source_topk_input_writer" or attrs[key] is not None):
            attrs[key] = names[attrs[key]]
    for field in ("fa3_full_aot_input_producers", "fa3_full_input_producers"):
        if field in attrs:
            attrs[field] = tuple(None if name is None else names[name] for name in attrs[field])
    if "fa3_full_physical_parents" in attrs:
        attrs["fa3_full_physical_parents"] = tuple(
            (names[root], offset, shape, strides, names.event(start), names.event(end))
            for root, offset, shape, strides, start, end in attrs["fa3_full_physical_parents"])
    if "symbolic_pipeline_views" in attrs or "sequence_receive" in attrs:
        def qualify(view):
            return {**view, "view_id": names[view["view_id"]], "allocation_id": names[view["allocation_id"]]}
    if "sequence_receive" in attrs:
        full, local, start, stop, writer = attrs["sequence_receive"]
        attrs["sequence_receive"] = qualify(full), qualify(local), start, stop, names[writer]
    if "symbolic_pipeline_views" in attrs:
        views = attrs["symbolic_pipeline_views"]
        if "destination_postprocess_views" in views:
            # K3's receiver copies carry their own public alias identities.
            post = views["destination_postprocess_views"]
            residual = views["destination_residual_views"]
            views = {**views,
                "destination_postprocess_views": {k: qualify(v) for k, v in post.items()},
                "destination_residual_views": None if residual is None else {
                    k: v if k == "block_residual_backing_bytes" else qualify(v) for k, v in residual.items()}}
        if "sequence_send" in views:
            local, writer, outputs = views["sequence_send"]
            views = {**views, "sequence_send": (qualify(local), names[writer],
                tuple(qualify(view) for view in outputs))}
        attrs["symbolic_pipeline_views"] = {
            **views, "source": qualify(views["source"]), "destination": qualify(views["destination"]),
            "source_producer_views": tuple(qualify(view) for view in views["source_producer_views"])}
    for field in ("symbolic_tensor_inputs", "symbolic_tensor_outputs",
            "symbolic_marlin_arena_views", "symbolic_decode_index_buffers",
            "symbolic_tensor_input_allocations", "symbolic_tensor_output_allocations",
            "symbolic_tensor_controls", "symbolic_parameter_inputs"):
        if field in attrs:
            attrs[field] = tuple(map(names.__getitem__, attrs[field]))
    if "symbolic_projection_ports" in attrs:
        attrs["symbolic_projection_ports"] = tuple(
            (names[source], rows, k, None if copy is None else names[copy], None if fill is None else names[fill])
            for source, rows, k, copy, fill in attrs["symbolic_projection_ports"])
    if "symbolic_collective_input_producers" in attrs:
        attrs["symbolic_collective_input_producers"] = tuple(None if name is None else names[name]
            for name in attrs["symbolic_collective_input_producers"])


# These are the only attribute fields that _bind_eager_ports qualifies.  Keep
# the membership test outside the per-rank binding loop.  Most source nodes do
# not carry any rank-local port IDs, so calling the full binder for them only
# repeats a fixed sequence of dictionary lookups.
_EAGER_PORT_FIELDS = frozenset({
    "symbolic_prefill_workspace_requests", "symbolic_decode_selector_workspace",
    "symbolic_decode_callee_views", "symbolic_shared_topk_clear",
    "symbolic_prefill_gather_workspace", "source_topk_allocation_id",
    "source_topk_input_writer", "fa3_gqa_metadata_prepare_node", "fa3_full_aot_group",
    "fa3_full_aot_prepare_node", "fa3_full_aot_copy_node", "fa3_full_aot_clear_node",
    "fa3_full_aot_input_producers", "fa3_full_input_producers", "fa3_full_physical_parents",
    "symbolic_pipeline_views", "sequence_receive", "symbolic_tensor_inputs",
    "symbolic_tensor_outputs", "symbolic_marlin_arena_views", "symbolic_decode_index_buffers",
    "symbolic_tensor_input_allocations", "symbolic_tensor_output_allocations",
    "symbolic_tensor_controls", "symbolic_parameter_inputs", "symbolic_projection_ports",
    "symbolic_collective_input_producers",
})


def _rank_step_names(trace, namespace, group, *, joined=None, qualified=None):
    source, target = trace.namespace + ":", namespace + ":"
    if group is None:
        return _StepNames(source, target)
    # Only typed submissions and pipeline receives carry a second namespace.
    # A step named "layer-0" must never rewrite an ordinary layer port.
    if joined is None:
        nested = {old: target + group[old[len(source):]] for old in trace._collective_ids}
    else:
        nested = {old: target + qualified[key] for old, key in zip(trace._collective_ids, joined, strict=True)}
    for event in trace._transport_event_positions:
        if event.startswith("receive:") and source + event in trace._allocations:
            nested[source + event] = target + "receive:" + group[event.removeprefix("receive:")]
    if trace._transport_event_positions:
        # Edges on a pipeline worker also reference the stage's send node.
        # It belongs to the step, outside either worker's local prefix.
        source, target = group.source, group.target
    return _StepNames(source, target, nested, {new: old for old, new in nested.items()})


def _bind_eager_rank(bound, namespace, group=None, *, activation_names=None, collective_names=None):
    """Qualify just the typed source ports and lifetimes of a closed rank."""
    if (type(bound) is not ForwardTrace or bound._recorded_graph is None
            or any(capture["runtime_mode"] not in ("PIECEWISE", "FULL")
                or capture["source_stage"] is not None for capture in bound.source_captures)
            or bound._completed_parameter_ids
            or bound._external_input_origins or bound._pd_receive_backings or bound._native_prefix_origins_by_backing
            or bound._completed_source_producers):
        raise ValueError("step-local binding requires a closed eager source")
    source, target = bound.namespace + ":", namespace + ":"
    if collective_names is None:
        names = activation_names if activation_names is not None else _rank_step_names(bound, namespace, group)
        collective_ids = frozenset(map(names.__getitem__, bound._collective_ids))
    else:
        names, collective_ids = collective_names
    result = copy(bound)
    result.namespace = namespace
    if bound.source_captures:
        capture = _copy_capture_dicts(bound.source_capture)
        if "_capture_names" in vars(bound):
            capture["node_ids"], capture["model_node_ids"], capture["eager_node_ids"], capture["source_segments"] = bound._capture_names[:4]
        else:
            def qualify(site):
                # Joined TP submissions use the group's namespace. Their
                # rank-local storage still belongs to the worker's trace.
                return group[site] if group is not None and not site.startswith(source) else names[site]
            order = capture["model_node_ids"]
            projection = bound._persistent_projection if "_persistent_projection" in vars(bound) else None
            current = (bound._local_name_order.bind(order, names, group, projection)
                if "_local_name_order" in vars(bound) else None)
            if current is None:
                current = tuple(map(qualify, order))
            def project(sequence):
                return current if sequence == order else tuple(map(qualify, sequence))
            capture["model_node_ids"] = current
            capture["node_ids"] = project(capture["node_ids"])
            capture["eager_node_ids"] = project(capture["eager_node_ids"])
            capture["source_segments"] = tuple(map(project, capture["source_segments"]))
        for slot in (*capture["inputs"].values(), capture["output"]):
            slot["allocation_id"] = names[slot["allocation_id"]]
        result._captures = [capture]
    result._nodes = _EagerPorts("node", bound._nodes, names)
    result._collective_ids = collective_ids
    result._edges = _RankEdges(tuple(bound._edges), names)
    result._recorded_graph = (result._nodes, None)
    if "_capture_storage" in vars(bound):
        expected, result._events, result._persistent_ids, _ = bound._capture_storage
        if expected != namespace or activation_names is not None:
            raise ValueError("capture storage disagrees with its invocation")
    elif ("_local_event_order" in vars(bound) and bound._local_event_order.events is bound._events
            and names.source == bound._local_event_order.namespace + ":"
            and activation_names is None and not bound._checkpoints
            and (not bound._transport_event_positions and names.source == source
                or bound._transport_event_positions and type(group) is _StepNames and not group.nested
                and names.source == group.source and names.target == group.target)):
        result._events = _RankEvents(bound._events, names)
        projection = None
        if "_capture_names" in vars(bound):
            projection = bound._capture_names[6]
        elif "_persistent_projection" in vars(bound):
            projection = bound._persistent_projection
        result._persistent_ids = bound._local_event_order.bind_persistent(bound._persistent_ids, names, projection)
    else:
        checkpoint_events = set(bound._checkpoints.values())
        qualified = []
        for event in bound._events:
            if event in checkpoint_events or event.endswith((":capture.begin", ":capture.end")):
                qualified.append(event)
                continue
            index, kind, name = event.split(":", 2)
            if kind in ("send", "receive") and activation_names is None:
                if group is None:
                    raise ValueError("pipeline transport event requires its stage namespace group")
                qualified.append(f"{index}:{kind}:{group[name]}")
            else:
                qualified.append(names.event(event))
        result._events = tuple(qualified)
        result._persistent_ids = frozenset(map(names.__getitem__, bound._persistent_ids))
    result._checkpoints = dict(bound._checkpoints)
    result._transport_event_positions = {result._events[index].split(":", 1)[1]: index
        for index in bound._transport_event_positions.values()}
    allocations = _EagerPorts("allocation", bound._allocations, names)
    result._allocations = MappingProxyType(allocations)
    result._eager_storage = (bound, result._allocations, allocations, result._persistent_ids, result._events)
    result._views = MappingProxyType(_EagerPorts("view", bound._views, names))
    for field in ("_owned_memory_storage", "_closed_storage_inputs", "_capture_lifetime_inputs"):
        if field in result.__dict__:
            del result.__dict__[field]
    for field in ("_references", "_view_references", "_return_event_positions", "_names", "_writers", "_readers"):
        result.__dict__[field] = _TensorRankState(field, vars(bound)[field], names)
    return result


def _collective_step_names(bound, group):
    """Only retain checked collective identities in the current capture bucket."""
    cache = bound._capture_topology[1] if "_capture_topology" in vars(bound) and not _BYPASS_REUSE.get() else None
    if cache is not None:
        ranks = tuple((trace.rank, trace.namespace, frozenset(trace._collective_ids)) for trace in bound.traces)
        if "collectives" in cache:
            old_group, members, submissions, result = cache["collectives"]
            if group == old_group and ranks == members and bound._submissions == submissions:
                return result
    local = None
    if (cache is None and "_local_name_order" in vars(bound) and not _BYPASS_REUSE.get()
            and type(group) is _StepNames and group.nested is None and type(group.target) is str
            and bound._local_name_order.source == group.source):
        order = bound._local_name_order.collectives
        if order is not None and order.matches(bound):
            if "_local_projection" in vars(bound):
                cache = bound._local_projection
                if "local_ports" in cache:
                    saved, target, current = cache["local_ports"]
                    # Mapping equality verifies membership but ignores the
                    # public order of submissions and their participant IDs.
                    if (saved is order and target == group.target
                            and tuple(bound._submissions) == tuple(current[2])
                            and all(tuple(ports) == tuple(current[2][name][1])
                                for name, ports in bound._submissions.items())):
                        return current
            # Each joined name is qualified once. Rebuild all rank-local
            # ports in their original order under the current step prefix.
            local = {name: group[name] for name in bound._submissions}
    nested, per_rank, qualified = {}, [], {}
    for index, trace in enumerate(bound.traces):
        names = _rank_step_names(trace, group[trace.namespace], group,
            joined=None if local is None else order.ranks[index][3], qualified=local)
        names = _StepNames(names.source, names.target,
            MappingProxyType(names.nested), MappingProxyType(names.reverse))
        per_rank.append((names, frozenset(names.nested.values())))
        nested.update(names.nested)
    for name, ports in bound._submissions.items():
        if local is None and ports != {trace.rank: trace.qualify(name) for trace in bound.traces}:
            raise ValueError("eager collective lost its actual rank submissions")
        current = group[name] if local is None else local[name]
        qualified[name] = current, {rank: nested[old] for rank, old in ports.items()}
    joined = _StepNames(group.source, group.target, MappingProxyType(nested),
        MappingProxyType({new: old for old, new in nested.items()}))
    result = joined, tuple(per_rank), qualified
    if local is not None and cache is not None:
        cache["local_ports"] = order, group.target, result
    elif cache is not None:
        cache["collectives"] = group, ranks, {name: dict(ports) for name, ports in bound._submissions.items()}, result
    return result


def _versioned_frame_owner(graph):
    """Verify the compiled caller and every current writer before export."""
    if "_native_source_frame" not in vars(graph):
        return None
    frame = graph._native_source_frame
    if (type(frame) is not _NativeSourceFrame or frame.graph_reference() is not graph
            or frame.materialized is not None or frame.detached_nodes
            or "_versioned_nodes" not in vars(graph) or graph._versioned_nodes is not frame.layout[1]):
        return None
    # Ranks without collective submissions have an empty joined mapping.
    for table in (*frame.node_maps, frame.joined):
        if table and (type(table) is not _SourceFrameNodes or table.cache
                or type(table.updates) is not _SourceParameterSlots
                or any("source_model_execution_version" in attrs for _, attrs in table.updates.packets)):
            return None
    return frame.owner()


def _bind_eager_namespace(bound, namespace, *, runtime_norm_inputs=False):
    """Bind a real eager invocation before observing storage or attaching DMA.

    Only source object identities change. The original, current-step frame
    is private to lowering and owns the concrete physical parameter writes.
    """
    body = bound.graph
    nested_sites = None
    source, target = bound.namespace + ":", namespace + ":"
    if body.block_repeats:
        raise ValueError("bind the source namespace before layer compaction")
    transport_names = None
    base = _StepNames(source, target)
    if "_expert_nested_ports" in vars(bound):
        # The group-local reduction name includes the global MoE invocation.
        nested_sites = {name: base[prefix] + base[name[len(prefix):]]
            for name, prefix in bound._expert_nested_ports}
    if "_nested_ports" in vars(bound):
        # Qualify the group submission before wrapping it in a rank-local
        # port. A pipeline receiver also embeds its sender's namespace.
        group_names = _StepNames(source, target, nested_sites)
        nested = {name: base[prefix] + group_names[name[len(prefix):]]
            for name, prefix in bound._nested_ports}
        transport_names = _StepNames(source, target, nested, {new: old for old, new in nested.items()})
    if type(bound) is ForwardTrace:
        result = _bind_eager_rank(bound, namespace)
        nodes = result._nodes
    elif type(bound) is ForwardActivationGroup:
        names = transport_names
        result = copy(bound)
        result.namespace = namespace
        result.traces = tuple(_bind_eager_rank(trace, names[trace.namespace], activation_names=names)
            for trace in bound.traces)
        result._nested_ports = tuple((names[name], names[prefix]) for name, prefix in bound._nested_ports)
        groups = []
        for original in bound.collective_groups:
            current = copy(original)
            current.namespace = names[original.namespace]
            current._sequence_ids = {rank: list(map(names.__getitem__, ids))
                for rank, ids in original._sequence_ids.items()}
            current._contracts = _EagerPorts("node", original._contracts, names)
            current._layouts = {names[name]: layout for name, layout in original._layouts.items()}
            current._submissions = {names[name]: {r: names[old] for r, old in ports.items()}
                for name, ports in original._submissions.items()}
            groups.append(current)
        result._bind_workers(groups)
        nodes = _EagerPorts("node", body._nodes_by_id, names)
    elif type(bound) is ForwardPipelineGroup:
        group = _StepNames(source, target)
        result = copy(bound)
        result.namespace = namespace
        result.traces = tuple(_bind_eager_rank(trace, group[trace.namespace], group) for trace in bound.traces)
        by_rank = {trace.rank: trace for trace in result.traces}
        groups = []
        for original in bound.collective_groups:
            current = copy(original)
            current.namespace = group[original.namespace]
            current.traces = tuple(by_rank[rank] for rank in original.participants)
            current._sequence_ids = {rank: list(map(group.__getitem__, ids)) for rank, ids in original._sequence_ids.items()}
            current._contracts = _EagerPorts("node", original._contracts, group)
            current._layouts = {group[name]: layout for name, layout in original._layouts.items()}
            current._submissions = {}
            for name, ports in original._submissions.items():
                # Local submissions also contain the stage collective's
                # namespace. Use the same two-prefix mapping as each rank.
                current._submissions[group[name]] = {rank: by_rank[rank]._nodes.names[old]
                    for rank, old in ports.items()}
            groups.append(current)
        result.collective_groups = tuple(groups)
        nested = {}
        for trace in result.traces:
            nested.update(trace._nodes.names.nested)
        names = _StepNames(source, target, nested, {new: old for old, new in nested.items()})
        nodes = _EagerPorts("node", body._nodes_by_id, names)
    elif type(bound) is ForwardCollectiveGroup:
        group = _StepNames(source, target, nested_sites)
        qualify = group.__getitem__
        result = copy(bound)
        result.namespace = namespace
        if transport_names is None and not bound.subgroups:
            names, ranks, qualified = _collective_step_names(bound, group)
            result.traces = tuple(_bind_eager_rank(trace, qualify(trace.namespace), group, collective_names=ports)
                for trace, ports in zip(bound.traces, ranks, strict=True))
            result._sequence_ids = {rank: [qualified[name][0] for name in ids] for rank, ids in bound._sequence_ids.items()}
            result._contracts = _EagerPorts("node", bound._contracts, group)
            result._layouts = {qualified[name][0]: layout for name, layout in bound._layouts.items()}
            result._submissions = {qualified[name][0]: qualified[name][1].copy() for name in bound._submissions}
        else:
            result.traces = tuple(_bind_eager_rank(trace, qualify(trace.namespace), group,
                activation_names=transport_names) for trace in bound.traces)
            result._sequence_ids = {rank: list(map(qualify, ids)) for rank, ids in bound._sequence_ids.items()}
            result._contracts = _EagerPorts("node", bound._contracts, group)
            result._layouts = {qualify(name): layout for name, layout in bound._layouts.items()}
            result._submissions = {}
            nested = {} if nested_sites is None else nested_sites.copy()
            if transport_names is not None:
                nested.update(transport_names.nested)
            else:
                for trace in result.traces:
                    nested.update(trace._nodes.names.nested)
            for name, ports in bound._submissions.items():
                if ports != {trace.rank: trace.qualify(name) for trace in bound.traces}:
                    raise ValueError("eager collective lost its actual rank submissions")
                result._submissions[qualify(name)] = {rank: nested[old] for rank, old in ports.items()}
            names = _StepNames(source, target, nested, {new: old for old, new in nested.items()})
            by_rank = {trace.rank: trace for trace in result.traces}
            subgroups = []
            if nested_sites is not None:
                result._expert_nested_ports = tuple((qualify(name), qualify(prefix))
                    for name, prefix in bound._expert_nested_ports)
            for original in bound.subgroups:
                current = copy(original)
                current.namespace = names[original.namespace]
                current.traces = tuple(by_rank[rank] for rank in original.participants)
                if nested_sites is not None:
                    def local_name(name):
                        return base[name] if name.startswith(source) else name
                    current._sequences = {rank: list(map(local_name, steps)) for rank, steps in original._sequences.items()}
                    current._invocation_counts = {rank: {local_name(name): count for name, count in counts.items()}
                        for rank, counts in original._invocation_counts.items()}
                current._sequence_ids = {rank: list(map(names.__getitem__, ids))
                    for rank, ids in original._sequence_ids.items()}
                current._contracts = _EagerPorts("node", original._contracts, names)
                current._layouts = {names[name]: layout for name, layout in original._layouts.items()}
                current._submissions = {names[name]: {rank: names[old] for rank, old in ports.items()}
                    for name, ports in original._submissions.items()}
                subgroups.append(current)
            result.subgroups = tuple(subgroups)
        nodes = _EagerPorts("node", body._nodes_by_id, names)
    else:
        raise ValueError("eager invocation requires one local or shared tensor group")
    # All joined submissions already belong to the source DAG. Renaming is
    # a bijection. No graph join or topological sort is needed at invocation.
    names = nodes.names
    if runtime_norm_inputs:
        nodes.runtime_norm_inputs = True
        for trace in result.traces:
            trace._nodes.runtime_norm_inputs = True
    if "_capture_names" in vars(bound):
        order, projection = bound._capture_names[4], bound._capture_names[6]
    elif "_capture_topology" in vars(bound):
        order, projection = bound._capture_topology
    else:
        local = body.topological_order()
        local_names = bound._local_projection if "_local_projection" in vars(bound) else None
        order = (bound._local_name_order.bind(local, names, projection=local_names)
            if "_local_name_order" in vars(bound) else None)
        if order is None:
            order = tuple(map(names.__getitem__, local))
        projection = None
    graph = _issue_eager_graph(body, nodes, order, projection, nested_sites,
        versioned=type(bound) in (ForwardTrace, ForwardCollectiveGroup),
        local_capture="_local_projection" in vars(bound))
    result._recorded_graph = (nodes, graph) if type(result) is ForwardTrace else graph
    return result


def _issue_eager_graph(body, nodes, order, projection, nested_sites, *, versioned, local_capture=False):
    """Publish the current frame under its actual step names and ordered edges."""
    graph = object.__new__(StepOperatorGraph)
    edges = vars(body)["edges"]
    names = nodes.names
    graph.__dict__.update(nodes=nodes, edges=edges, block_repeats=(),
        _is_node_binding=True, _nodes_by_id=nodes,
        _predecessors_by_id=_EagerPorts("predecessor", body._predecessors_by_id, names),
        _topological_node_ids=order)
    object.__setattr__(graph, "_eager_occurrence", _EagerOccurrence(body, weakref.ref(graph), names.source, names.target,
        nodes, edges, names, order, graph._predecessors_by_id, {}, projection, nested_sites, local_capture))
    if body.source_model_execution_version is not None:
        # A versioned rank already checked the caller at compilation. Neither
        # the port rename nor a row write can introduce another caller. Keep
        # the proof local to this bind, before any inspection view can escape.
        if versioned and (_versioned_frame_owner(body) is not None
                or _versioned_parameter_frame(body)):
            object.__setattr__(graph, "_version_updates", (nodes, ()))
            graph.bind_model_execution_version(body.source_model_execution_version)
            object.__delattr__(graph, "_version_updates")
        else:
            graph.bind_model_execution_version(body.source_model_execution_version)
    return graph


def _versioned_parameter_frame(body):
    """A checked rank write cannot introduce a caller version."""
    if ("_parameter_groups" not in vars(body) or "_version_updates" not in vars(body)
            or "_glm_decode_binding" not in vars(body) or _BYPASS_REUSE.get()):
        return False
    from .traced_models import decode_source_binding
    issued, writes = body._version_updates
    binding = decode_source_binding(body)
    return (issued is body.node_binding and not writes and binding is not None
            and binding.owner(body) is not None)


def _seal_native_bound_storage(program, trace):
    """Own readonly closed storage; ordinary mutable source traces stay live.

    A source may legitimately edit its template after an earlier bind. Compare
    actual referents rather than IDs or hashes; changed input gets a fresh
    tuple and the storage owner's complete validation on first use.
    """
    if (type(program) is not ForwardSourceProgram or type(trace) is not ForwardTrace
            or trace._recorded_graph is None or type(trace._allocations) is not dict
            or any(type(value) is not MemoryAllocation for value in trace._allocations.values())
            or any(type(value) is not str for value in trace._persistent_ids)):
        return
    activations = tuple(value for name, value in trace._allocations.items() if name not in trace._persistent_ids)
    events = tuple(trace._events)
    if "_native_storage_tuples" in program.__dict__:
        old_activations, old_events = program.__dict__["_native_storage_tuples"]
        if (len(activations) == len(old_activations)
                and all(map(operator.is_, activations, old_activations))):
            activations = old_activations
        if len(events) == len(old_events) and all(map(operator.is_, events, old_events)):
            events = old_events
    program.__dict__["_native_storage_tuples"] = (activations, events)
    trace._allocations = MappingProxyType(trace._allocations)
    trace._persistent_ids = frozenset(trace._persistent_ids)
    trace._events = events
    trace.__dict__["_closed_storage_inputs"] = (trace._allocations, trace._persistent_ids, events, activations)


class _NativeStorageOverlay(Mapping):
    """Closed source mapping with independently bound current backing values."""

    __slots__ = ("base", "bindings", "current_values", "allocation", "preserve_backing", "cache", "values_cache")

    def __init__(self, base, bindings, values, *, allocation, preserve_backing=False, owned=False):
        if type(preserve_backing) is not bool:
            raise TypeError("native view backing preservation requires an explicit boolean")
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "bindings", bindings)
        # Ordinary prefixes retain their inputs. Only a fresh private
        # allocation/view issued inside the binder can transfer ownership.
        if not owned:
            values = {name: replace(values[name]) for name in dict.fromkeys(bindings.values())}
        object.__setattr__(self, "current_values", MappingProxyType(values))
        object.__setattr__(self, "allocation", allocation)
        object.__setattr__(self, "preserve_backing", preserve_backing)
        object.__setattr__(self, "cache", {})
        object.__setattr__(self, "values_cache", None)

    def __setattr__(self, name, value):
        raise TypeError("bound source storage is immutable")

    def __delattr__(self, name):
        raise TypeError("bound source storage is immutable")

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        return iter(self.base)

    def values(self):
        if self.values_cache is None:
            object.__setattr__(self, "values_cache", tuple(self[name] for name in self.base))
        return self.values_cache

    def __getitem__(self, name):
        if name not in self.cache:
            self.cache[name] = self._project(name)
        return self.cache[name]

    def _project(self, name):
        if name not in self.bindings:
            return replace(self.base[name])
        value = self.current_values[self.bindings[name]]
        if self.allocation:
            old = self.base[name]
            return value.with_lifetime(name, old.allocated_event, old.freed_event)
        return value.with_identity(name, self.base[name].allocation_id if self.preserve_backing else name)

    def capture_allocation(self, name):
        # A fresh projection already owns its fields. Keep it private to the
        # receipt, detaching only if this port was previously exposed.
        if name not in self.cache:
            return self._project(name)
        item = self.cache[name]
        return item.with_lifetime(item.allocation_id, item.allocated_event, item.freed_event)


def _source_view_layouts(trace):
    """Read current view geometry without reconstructing immutable static views.

    This projection exposes layout facts only. Callers that consume a port,
    allocation lifetime or public memory receipt still use the actual frame.
    """
    owned = trace.__dict__["_owned_memory_storage"] if "_owned_memory_storage" in trace.__dict__ else None
    if (type(trace) is ForwardTrace and type(owned) is tuple and len(owned) == 6
            and trace._allocations is owned[0] and trace._views is owned[1]
            and trace._persistent_ids is owned[4] and trace._events is owned[5]
            and type(owned[1]) is MappingProxyType
            and type(owned[3]) is _NativeStorageOverlay and owned[3].allocation is False
            and type(owned[3].base) is MappingProxyType):
        overlay = owned[3]
        return (overlay[name] if name in overlay.bindings else view
            for name, view in overlay.base.items())
    return trace._views.values()


class _RecordedSourceTable(MutableMapping):
    """Own one private recording until the first owner edit.

    A published frame may retain the original immutable table. A write
    switches this source back to ordinary live record checks, including
    subsequent edits through the same mapping.
    """
    __slots__ = ("records",)

    def __init__(self, values):
        object.__setattr__(self, "records", MappingProxyType(dict(values)))

    def __setattr__(self, name, value):
        raise TypeError("recorded source tables own their snapshots")

    def __delattr__(self, name):
        raise TypeError("recorded source tables own their snapshots")

    def _edit(self):
        if type(self.records) is MappingProxyType:
            object.__setattr__(self, "records", self.records.copy())
        return self.records

    def __len__(self): return len(self.records)
    def __iter__(self): return iter(self.records)
    def __contains__(self, key): return key in self.records
    def __getitem__(self, key): return self.records[key]
    def __setitem__(self, key, value): self._edit()[key] = value
    def __delitem__(self, key): del self._edit()[key]
    def keys(self): return self.records.keys()
    def values(self): return self.records.values()
    def items(self): return self.records.items()
    def copy(self): return self.records.copy()


def _own_source_tables(program):
    """Detach private completed traces before publishing them to the cache."""
    if not _BYPASS_REUSE.get():
        ranks = ((program,) if type(program) is ForwardSourceProgram and "rank_programs" not in vars(program)
                 else program.rank_programs)
        for rank in ranks:
            source = rank.source
            if type(source) is ForwardTrace and source._recorded_graph is None:
                for name in ("_nodes", "_allocations", "_views"):
                    table = vars(source)[name]
                    if type(table) is dict:
                        vars(source)[name] = _RecordedSourceTable(table)
    return program


def _recorded_table(values):
    if type(values) is _RecordedSourceTable and type(values.records) is MappingProxyType:
        return values.records
    return MappingProxyType(dict(values))


def _same_storage_records(current, recorded, keys):
    if type(current) is _RecordedSourceTable:
        current = current.records
        if current is recorded and type(current) is MappingProxyType:
            return True
    checks = source_checks()
    if checks is not None and checks.midlayer_ordered_bindings(current, recorded):
        return True
    return tuple(current) == keys and all(map(operator.is_, current.values(), recorded.values()))


def _bind_workspace_writes(trace, arena):
    """A growth starts a fresh backing. Only writes to the same backing wait."""
    writers, removed, added = {}, set(), set()
    for node, ports, before, fixed, barriers in trace._workspace_writes:
        roots = {arena._views[port].allocation_id for port in ports}
        after = {writers[r] for r in roots if r in writers} - fixed
        for prior in before - after:
            removed.add(OperatorEdge(prior, node))
            if prior in barriers:
                added.add(OperatorEdge(prior, node, "barrier"))
        for prior in after - before:
            added.add(OperatorEdge(prior, node))
            if prior in barriers:
                removed.add(OperatorEdge(prior, node, "barrier"))
        writers.update(dict.fromkeys(roots, node))
    if not removed and not added:
        return
    trace._workspace_delta = frozenset(removed), frozenset(added)
    # Preserve the source order of destinations on a non-collective rank.
    edges = [edge for edge in trace._edges if edge not in removed]
    edges.extend(added)
    positions = {node: i for i, node in enumerate(trace._nodes)}
    trace._edges = tuple(sorted(edges, key=lambda e: (
        positions[e.destination], e.kind == "barrier", e.source)))


def _workspace_storage(trace, allocation_base, view_base, events, workspace):
    """Project allocation lifetimes onto the actual ordered arena changes.

    A growth can release the old root either side of a new allocation. The
    forward workspace owns that decision, including retained chunk aliases.
    Preserve all other events and translate every reference by identity.
    """
    arena, changes, roots = workspace
    renames = {None: None}
    current, arena_names, positions = [], {}, {}
    def emit(position):
        if position in changes:
            for event in changes[position]:
                arena_names[event] = f"{len(current)}:{event.split(':', 1)[1]}"
                current.append(arena_names[event])
    for position, event in enumerate(events):
        emit(position)
        _, _, label = event.partition(":")
        kind, _, name = label.partition(":")
        if kind in ("allocate", "free") and name in roots:
            continue
        positions[position] = len(current)
        renames[event] = event if position == len(current) else f"{len(current)}:{label}"
        current.append(renames[event])
    emit(len(events))
    if len(arena_names) != len(arena._events):
        raise ValueError("workspace events do not match the recorded allocation sites")
    arena_names[None] = None
    allocations = {name: item.with_lifetime(name, renames[item.allocated_event], renames[item.freed_event])
        for name, item in allocation_base.items() if name not in roots}
    for name, item in arena._allocations.items():
        allocations[name] = item.with_lifetime(name, arena_names[item.allocated_event], arena_names[item.freed_event])
    # Peak-memory evidence lists live buffers in allocation order.
    allocations = {event.split(":", 2)[2]: allocations[event.split(":", 2)[2]]
        for event in current if event.split(":", 2)[1] == "allocate"}
    if len(allocations) != len(allocation_base) - len(roots) + len(arena._allocations):
        raise ValueError("workspace projection lost a backing allocation")
    views = {name: view for name, view in view_base.items() if view.allocation_id not in roots}
    views.update(arena._views)
    _bind_workspace_writes(trace, arena)
    trace._checkpoints = {label: renames[event] for label, event in trace._checkpoints.items()}
    trace._transport_event_positions = {key: positions[i] for key, i in trace._transport_event_positions.items()}
    trace._return_event_positions = {key: positions[i] for key, i in trace._return_event_positions.items()}
    trace._next_event_ordinal = len(current)
    trace._workspace_capacities = arena.workspace_capacity_bytes
    return MappingProxyType(allocations), MappingProxyType(views), tuple(current)


def _transient_allocation_slots(activations, bindings, origins):
    """Index all lifetimes driven by each input, in the snapshot's input order."""
    if not origins:
        return ()
    slots = {name: [] for name in origins}
    for i, item in enumerate(activations):
        name = item.allocation_id
        if name in bindings and bindings[name] in slots:
            slots[bindings[name]].append(i)
    return tuple(map(tuple, slots.values()))


def _detached_storage(allocations, views):
    """Retain private records, including the original lifetime and alias IDs."""
    return (MappingProxyType({name: value.with_lifetime(value.allocation_id,
        value.allocated_event, value.freed_event) for name, value in allocations.items()}),
        MappingProxyType({name: value.with_identity(value.view_id, value.allocation_id)
            for name, value in views.items()}))


def _install_native_storage(trace, allocation_overlay, view_overlay):
    trace._allocations = MappingProxyType(allocation_overlay)
    trace._views = MappingProxyType(view_overlay)
    trace._owned_memory_storage = (trace._allocations, trace._views,
        allocation_overlay, view_overlay, trace._persistent_ids, trace._events)


def _bind_native_storage(program, trace, allocations, views, *, fresh_cache=None, private_inputs=False, workspace=None):
    """Reuse detached storage after comparing the actual source template."""
    source = program.source
    dynamic = program.geometry_rebind
    if not dynamic and (program.view_bindings or program.capture_bindings or program.transient_origins):
        # Full eager prefixes can use the same detached storage, while
        # retaining their stricter initial geometry checks. A partial set
        # still needs the ordinary binder to validate every remaining alias.
        if (program.capture_bindings or not program.transient_origins
                or dict(program.view_bindings).keys() != source._views.keys()
                or dict(program.allocation_bindings).keys() != source._allocations.keys()):
            return False
        dynamic = True
    mutable_source = (type(source._allocations) in (dict, _RecordedSourceTable)
        and type(source._views) in (dict, _RecordedSourceTable)
        and type(source._persistent_ids) is set and type(source._events) is list)
    sealed_source = False
    if not mutable_source:
        owned = source.__dict__["_owned_memory_storage"] if "_owned_memory_storage" in source.__dict__ else None
        sealed_source = (not dynamic and type(owned) is tuple and len(owned) == 6
            and type(source._allocations) is MappingProxyType and type(source._views) is MappingProxyType
            and type(source._persistent_ids) is frozenset and type(source._events) is tuple
            and source._allocations is owned[0] and source._views is owned[1]
            and type(owned[2]) is _NativeStorageOverlay and owned[2].allocation is True
            and type(owned[3]) is _NativeStorageOverlay and owned[3].allocation is False
            and source._persistent_ids is owned[4] and source._events is owned[5])
        if not sealed_source:
            return False
    snapshot = program.__dict__["_native_storage_template"] if "_native_storage_template" in program.__dict__ else None
    owned = (type(fresh_cache) is str and snapshot is not None
        and program.allocation_bindings is snapshot[11] and program.view_bindings is snapshot[12]
        and fresh_cache == snapshot[17])
    if owned:
        if type(allocations[fresh_cache]) is not MemoryAllocation or type(views[fresh_cache]) is not TensorView:
            return False
    elif (snapshot is not None and program.allocation_bindings is snapshot[11]
            and program.view_bindings is snapshot[12] and type(allocations) is dict and type(views) is dict):
        if (any(type(allocations[name]) is not MemoryAllocation for name in snapshot[18])
                or any(type(views[name]) is not TensorView for name in snapshot[19])):
            return False
    else:
        for _, origin in program.allocation_bindings:
            if type(allocations[origin]) is not MemoryAllocation or type(views[origin]) is not TensorView:
                return False
        for _, origin in program.view_bindings:
            if type(views[origin]) is not TensorView:
                return False
    if (snapshot is None or not _same_storage_records(source._allocations, snapshot[0], snapshot[8])
            or not _same_storage_records(source._views, snapshot[1], snapshot[9])
            or source._persistent_ids != snapshot[2]
            or source._events != (snapshot[6] if sealed_source else snapshot[3])
            or program.allocation_bindings is not snapshot[11]
            or program.view_bindings is not snapshot[12] or program.capture_bindings is not snapshot[13]
            or program.transient_origins != snapshot[14] or dynamic is not snapshot[15]):
        unbound = source._sequence_ports is not None and dynamic
        variable_allocations = dict(program.allocation_bindings) if unbound else {}
        variable_views = dict(program.view_bindings) if unbound else {}
        if (any(type(value) is not MemoryAllocation and not (unbound and type(value) is _AllocationSite
                    and name in variable_allocations) for name, value in source._allocations.items())
                or any(type(value) is not TensorView and not (unbound and type(value) is _ViewSite
                    and (name in variable_allocations or name in variable_views))
                    for name, value in source._views.items())
                or any(type(name) is not str for name in source._persistent_ids)
                or not dynamic and any(target not in source._persistent_ids for target, _ in program.allocation_bindings)):
            return False
        allocation_base, view_base = (_recorded_table(table) if type(table) is _RecordedSourceTable
            else dict(table) for table in (source._allocations, source._views))
        # Both record types are frozen, validated by their constructors and
        # checked above. Detach the records without revalidating every static
        # strided region. Keep IDs from the record, including aliased views.
        owned_allocations, owned_views = _detached_storage(allocation_base, view_base)
        persistent, events = frozenset(source._persistent_ids), list(source._events)
        activations = tuple(value for name, value in owned_allocations.items() if name not in persistent)
        view_bindings = dict(program.allocation_bindings)
        view_bindings.update(program.view_bindings)
        # A repeated cache input is one write to the frame, regardless of
        # the number of distinct target lifetimes and view IDs it feeds.
        origin = None
        bindings = program.allocation_bindings
        if (type(bindings) is tuple and bindings and type(program.view_bindings) is tuple
                and not program.view_bindings
                and all(type(row) is tuple and type(row[0]) is type(row[1]) is str
                    and row[1] == bindings[0][1] for row in bindings)):
            origin = bindings[0][1]
        # Aliases can share a bound check only when the allocation *port*
        # also agrees. Distinct live sizes sharing a shape remain separate.
        bound_allocations = MappingProxyType(dict(program.allocation_bindings))
        limits = {}
        if dynamic:
            for target, port in program.view_bindings:
                root = view_base[target].allocation_id
                if root in bound_allocations:
                    limits[port, bound_allocations[root], None] = None
                else:
                    limits[port, None, allocation_base[root].size_bytes] = None
        origins = frozenset(program.transient_origins)
        snapshot = (allocation_base, view_base, persistent, events,
            owned_allocations, owned_views, tuple(events), activations,
            tuple(allocation_base), tuple(view_base), bound_allocations,
            program.allocation_bindings, program.view_bindings, program.capture_bindings,
            origins, dynamic, MappingProxyType(view_bindings), origin,
            frozenset(bound_allocations.values()), frozenset(view_bindings.values()), tuple(limits),
            _transient_allocation_slots(activations, bound_allocations, origins))
        program.__dict__["_native_storage_template"] = snapshot
    if dynamic:
        for origin, root, static_size in snapshot[20]:
            limit = static_size if root is None else allocations[root].size_bytes
            if region_end(views[origin].region()) > limit:
                raise ValueError(f"bound source view exceeds its actual backing allocation: {views[origin]!r}, {root=} {limit=}")
    # Only the eager binder creates these dictionaries and all records
    # privately for this one step. Keep all geometry and alias checks above.
    if private_inputs and type(allocations) is dict and type(views) is dict:
        owned = True
    allocation_base, view_base, events = snapshot[4:7]
    if workspace is not None:
        allocation_base, view_base, events = _workspace_storage(trace, allocation_base, view_base, events, workspace)
    allocation_overlay = _NativeStorageOverlay(allocation_base, snapshot[10], allocations, allocation=True, owned=owned)
    view_overlay = _NativeStorageOverlay(view_base, snapshot[16], views,
        allocation=False, preserve_backing=True, owned=owned)
    trace._persistent_ids, trace._events = snapshot[2], events
    _install_native_storage(trace, allocation_overlay, view_overlay)
    if not program.transient_origins and workspace is None:
        trace.__dict__["_closed_storage_inputs"] = (trace._allocations, trace._persistent_ids, trace._events, snapshot[7])
    return True


@dataclass(frozen=True, eq=False)
class _MaskedEmbeddingBinding:
    """Concrete caller-owned IDs for the input mask, before the shared decoder."""

    program: "ForwardCollectiveSourceProgram"
    ids: tuple[int, ...]


class ForwardPipelineSourceProgram(ForwardSourceProgram):
    """Compose the existing rank/collective programs across pipeline stages."""

    def __init__(self, source, stages):
        if (type(source) is not ForwardPipelineGroup or not stages
                or len(stages) != len(source.collective_groups or source.traces)):
            raise ValueError("pipeline source programs require one compiled program per stage")
        self.source, self.prefix, self.graph = source, source, source.graph
        self.stages = tuple(stages)
        self.rank_programs = tuple(rank for stage in self.stages for rank in stage.rank_programs)
        self.node_bindings = tuple(binding for rank in self.rank_programs for binding in rank.node_bindings)
        self.allocation_bindings = tuple(binding for rank in self.rank_programs for binding in rank.allocation_bindings)
        self.view_bindings = tuple(binding for rank in self.rank_programs for binding in rank.view_bindings)
        self.capture_bindings = ()
        self.collective_attribute_bindings = tuple(binding for stage in self.stages
            for binding in stage.collective_attribute_bindings)
        self.collective_geometry_bindings = tuple(binding for stage in self.stages
            for binding in stage.collective_geometry_bindings)
        layout = {}
        for stage in self.stages:
            # Rank-local slots use the same position in a stage recipe as
            # collective slots. Only the latter belong to the joined table.
            if type(stage.source) is ForwardCollectiveGroup:
                layout.update(stage._eager_axes[0])
        self._eager_axes = (MappingProxyType(layout), ())


class SourceProgramCache:
    """Run-owned structural branches and bounded transient bindings."""

    @check_serving_options
    def __init__(self, max_entries=128, *, hbm_slot_input=False):
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError("source program cache capacity must be a positive integer")
        if type(hbm_slot_input) is not bool:
            raise TypeError("the HBM slot input declaration must be boolean")
        # Only the existence of the slot tensor belongs to the program.
        # Actual pages, writes and allocator capacity always come from the step.
        self.hbm_slot_input = hbm_slot_input
        self.requires_source_memory = False
        self.max_entries = max_entries
        self.programs = OrderedDict()
        # Keys registered here describe finite source control flow. They must
        # never contain token IDs, request lengths, slots or route samples.
        self.decoders = {}
        self.eager_programs = {}
        self.activation_programs = {}
        self.capture_programs = {}
        self.full_programs = {}
        # Record only finite Q1 control branches. Exact token inputs stay
        # in the evictable programs table.
        self._retained_full_branches = set()
        self._retained_expert_visits = {}
        self.aot_programs = {}
        self.distributed_programs = {}
        self.v3_programs = {}
        self.v4_programs = {}
        self.structures = {}
        self._capture_bindings = OrderedDict()
        self._latest_capture = {}
        self._capture_names = OrderedDict()
        self._local_capture = None
        self.next_program_id = 0
        self._lookup_hit_count = 0
        self._lookup_miss_count = 0
        # Live DSpark recurrence is run-owned state, separate from evictable
        # recorded templates. Losing it cannot restart a request with new KV.
        self.dspark_sources = {}
        # Actual ordinary V4 target/tail state and explicitly transported
        # P hidden suffixes are run-owned, separate from evictable templates.
        self.v4_nextn_sources = {}
        self.v4_nextn_pd_windows = {}
        self.v4_nextn_pd_receives = {}
        self.v4_nextn_receive_serial = 0
        self.v4_nextn_receive_backings = {}
        self.v4_nextn_receive_configs = {}
        self.v4_native_cache_inputs = {}
        # Legacy dummy calls read the last prepared input buffer. These value
        # declarations live with the run, independently of template eviction.
        self.qwen_legacy_inputs = {}
        self.glm_legacy_inputs = {}
        # MTP dummy_run retains the real proposer's indexer toggle. This is
        # structural run history, independent of evictable graph templates.
        self.glm_mtp_legacy_states = {}
        self.glm_verification_names = {}
        self.mtp_programs = {}

    def namespace(self, model_type, pool, rank, source_version, *, cache_key=None):
        if cache_key is None:
            identity = self.next_program_id
            self.next_program_id += 1
        else:
            identity = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()
        return f"source-program:{model_type}:{pool}:rank-{rank}:{source_version}:{identity}"

    def _prefer_shared_expert_program(self, branch, namespace):
        """Avoid recording a whole model for each short run of equal inputs.

        None denotes a hit on the full input key. Two such hits in a row
        favor recording the next batch. When a shared run ends before
        promotion, give the next input the same initial extra window as a
        promotion. Further misses alone do not increase the wait for a
        stable input. Only promotion doubles an established window.
        The opaque name only informs this decision, never a cache lookup.
        """
        confirmations = 2
        if branch not in self._retained_expert_visits:
            self._retained_expert_visits[branch] = None, 0, 0
            return False
        previous, visits, limit = self._retained_expert_visits[branch]
        if namespace is None:
            self._retained_expert_visits[branch] = None, min(confirmations, visits + 1) if previous is None else 1, limit
            return False
        if previous is None and visits == confirmations:
            # The next input still gets its own recording. A short stay
            # there should not force another cold start on the very next miss.
            limit = min(self.max_entries, max(limit, visits))
            self._retained_expert_visits[branch] = None, 0, limit
            return False
        if previous is not None and previous != namespace:
            limit = min(self.max_entries, max(limit, 2 * confirmations))
        visits = visits + 1 if previous == namespace else 1
        if visits <= limit:
            self._retained_expert_visits[branch] = namespace, visits, limit
            return True
        self._retained_expert_visits[branch] = None, 0, min(2 * max(1, limit), self.max_entries)
        return False

    def lookup(self, key, *, structure_key=None):
        if _BYPASS_REUSE.get():
            self._lookup_miss_count += 1
            return None
        branch = key if structure_key is None else structure_key
        if key not in self.programs and branch in self.structures:
            self._retain(key, self.structures[branch])
        if key not in self.programs:
            source_lookup(found=False, populated=bool(self.programs))
            self._lookup_miss_count += 1
            return None
        if isinstance(self.programs[key], ForwardSourceProgram):
            source_lookup(found=True, populated=True)
        self._lookup_hit_count += 1
        self.programs.move_to_end(key)
        return self.programs[key]

    @property
    def lookup_hit_count(self):
        return self._lookup_hit_count

    @property
    def lookup_miss_count(self):
        return self._lookup_miss_count

    def store(self, key, program):
        self._store_layout(key, program, replace_branch=False)

    def _store_layout(self, key, program, *, replace_branch):
        """Optionally replace a branch's prior geometry within the same LRU."""
        if not isinstance(program, ForwardSourceProgram):
            raise TypeError("source cache entries must be actual recorded source programs")
        if replace_branch and not _BYPASS_REUSE.get():
            for previous in tuple(self.programs):
                if type(previous) is tuple and previous and previous[0] == key[0]:
                    del self.programs[previous]
        self._retain(key, program)

    def store_structure(self, key, program, *, structure_key=None):
        self.store(key, program)
        if not _BYPASS_REUSE.get():
            self.structures[key if structure_key is None else structure_key] = program

    def bind_masked_inputs(self, key, program, ids):
        # Explicit IDs are an invocation contract. The masked gather and the
        # remaining layers share one program independently of these values.
        binding = _MaskedEmbeddingBinding(program, ids)
        if not _BYPASS_REUSE.get():
            self.structures[key] = program
            self._retain((key, ids), binding)
        return binding

    def _bind_local_projection(self, program, source, namespace):
        """Retain one checked group of public names, never a KV or storage view."""
        if _BYPASS_REUSE.get() or type(source) is not ForwardCollectiveGroup:
            return
        last = self._local_capture
        if (last is None or last[0] is not program or last[1] != namespace
                or len(last[3]) != len(source.traces)):
            self._local_capture = program, namespace, {}, tuple({} for _ in source.traces)
        _, _, group, traces = self._local_capture
        source._local_projection = group
        for trace, projection in zip(source.traces, traces, strict=True):
            trace._persistent_projection = projection

    def bind_capture_group(self, program, source, namespace, *, storage_programs=None):
        """Retain only immutable rank-local lifetimes and group-wide names."""
        if _BYPASS_REUSE.get():
            return
        if type(source) is ForwardTrace:
            self.bind_capture_storage(program, source, namespace)
            return
        group = _StepNames(source.namespace + ":", namespace + ":")
        # A shared instruction DAG may have multiple entry workspaces.
        # Each receipt must belong to this invocation's storage snapshot.
        ranks = program.rank_programs if storage_programs is None else storage_programs
        for rank, trace in zip(ranks, source.traces, strict=True):
            self.bind_capture_storage(rank, trace, group[trace.namespace], group=group)
        if source.namespace == namespace:
            if type(source) is ForwardCollectiveGroup:
                _bind_local_name_order(program, source, group.source, program.graph.topological_order())
            return
        order = program.graph.topological_order()
        key = "topology", id(order), namespace
        if key in self._capture_names:
            original, projection = self._capture_names[key]
            if original is not order:
                raise ValueError("group order changed after compilation")
            self._capture_names.move_to_end(key)
        else:
            projection = tuple(map(group.__getitem__, order)), {}
            self._capture_names[key] = order, projection
            while len(self._capture_names) > self.max_entries:
                self._capture_names.popitem(last=False)
        source._capture_topology = projection

    def _capture_allocations(self, snapshot, overlay, inputs, *, private, local_order):
        """Rebind changed transient inputs of a private, unchanged lifetime table."""
        if private and inputs and id(snapshot) in self._latest_capture:
            # Use a key still owned by the bounded cache. The local sequence
            # is independent of the previous step's public namespace.
            prior = self._latest_capture[id(snapshot)]
            saved, (local, _) = self._capture_bindings[prior]
            if saved is not snapshot:
                raise RuntimeError("capture allocation identity collision")
            ports = snapshot[21]
            if (local_order and sum(map(len, ports)) < len(local)
                    and all(type(item) is MemoryAllocation for item in inputs)):
                # A mix of fixed and variable allocations needs a full
                # event sweep. Use the first detached table for the sites
                # and write every current value, including repeated inputs.
                sites = local.sites if type(local) is _CaptureActivations else local
                return _CaptureActivations.bind(sites, ports, inputs)
            if type(local) is _CaptureActivations:
                local = tuple(local)
            changed = [sites for sites, old, new in zip(ports, prior[2], inputs, strict=True)
                if old != new]
            if not changed:
                return local
            if len(changed) < len(inputs):
                current = list(local)
                for sites in changed:
                    for i in sites:
                        current[i] = overlay.capture_allocation(local[i].allocation_id)
                return tuple(current)
        return tuple(overlay.capture_allocation(item.allocation_id) for item in snapshot[7])

    def bind_capture_storage(self, program, trace, namespace, *, group=None):
        """Reuse the transient allocation sequence of an actual capture.

        The owner checked the complete storage template in _bind_native_storage.
        This snapshot fixes all lifetimes. Only immutable transient inputs are
        compared here. KV and other persistent views stay on the current trace.
        """
        snapshot = program._native_storage_template
        overlay = trace._owned_memory_storage[2]
        if (type(overlay) is not _NativeStorageOverlay or overlay.base is not snapshot[4]
                or overlay.bindings is not snapshot[10] or trace._events is not snapshot[6]
                or trace._persistent_ids is not snapshot[2]):
            raise ValueError("capture lost its bound allocation inputs")
        # A collective can qualify the rank's closed event order on demand.
        # Keep its operator topology in the requested capture namespace.
        local_order = group is not None and _bind_local_event_order(program, trace) is not None
        # The immutable snapshot fixes both the input order and the mapping
        # from each input to every allocation that reads it.
        inputs = tuple(overlay.current_values[name] for name in snapshot[14])
        key = id(snapshot), trace.namespace if local_order else namespace, inputs, local_order
        bindings = self._capture_bindings
        # Public transient records must be read and detached anew. Persistent
        # KV lookups do not expose any part of the activation sequence.
        private = not _BYPASS_REUSE.get() and overlay.cache.keys() <= snapshot[2]
        if private and key in bindings:
            saved, receipts = bindings[key]
            if saved is not snapshot:
                raise RuntimeError("capture allocation identity collision")
            bindings.move_to_end(key)
        else:
            local = self._capture_allocations(snapshot, overlay, inputs, private=private, local_order=local_order)
            if trace.namespace == namespace or local_order:
                receipts = local, None
            else:
                names = _rank_step_names(trace, namespace, group)
                # Expose only detached copies through public storage lookups.
                events = tuple(map(names.event, trace._events))
                # Share the exact translated strings with the ordered event
                # stream. Unknown endpoints still go through name validation
                # and the ordinary lifetime check.
                endpoints = dict(zip(trace._events, events, strict=True))
                endpoints[None] = None
                def endpoint(event):
                    return endpoints[event] if event in endpoints else names.event(event)
                renamed = tuple(item.with_lifetime(names[item.allocation_id],
                    endpoint(item.allocated_event), endpoint(item.freed_event)) for item in local)
                receipts = local, (namespace, events,
                    frozenset(map(names.__getitem__, trace._persistent_ids)), renamed)
            if private:
                bindings[key] = snapshot, receipts
                self._latest_capture[key[0]] = key
                while len(bindings) > self.max_entries:
                    expired, _ = bindings.popitem(last=False)
                    if expired[0] in self._latest_capture and self._latest_capture[expired[0]] is expired:
                        del self._latest_capture[expired[0]]
        trace._closed_storage_inputs = trace._allocations, trace._persistent_ids, trace._events, receipts[0]
        if private and inputs:
            # The input table fixes all target identities and lifetimes.
            # Keep this evidence attached only to the detached local receipt.
            trace._capture_lifetime_inputs = trace._closed_storage_inputs, snapshot[21], inputs
        elif "_capture_lifetime_inputs" in vars(trace):
            del trace._capture_lifetime_inputs
        if group is not None and trace.namespace == namespace:
            capture = trace.source_capture
            if capture is not None:
                _bind_local_name_order(program, trace, group.source, capture["model_node_ids"])
        if receipts[1] is not None:
            trace._capture_storage = receipts[1]
        if trace.namespace != namespace:
            # A bucket reuses the same canonical operator order, segment
            # membership and node names. Shape and KV ports remain live.
            capture = trace.source_capture
            if capture is None:
                # A repeated group namespace can have storage but no captured
                # operators. Keep just the last checked set of names on this
                # storage program. Views and allocation receipts stay local.
                if local_order and not _BYPASS_REUSE.get():
                    if "_persistent_projection" not in vars(program):
                        program._persistent_projection = {}
                    trace._persistent_projection = program._persistent_projection
                return
            order = trace._nodes.base
            key = id(order), namespace
            inputs = (capture["node_ids"], capture["model_node_ids"], capture["eager_node_ids"],
                capture["source_segments"], program.graph.topological_order() if group is None else ())
            if key in self._capture_names:
                original, before, projection = self._capture_names[key]
                if original is not order or inputs != before:
                    raise ValueError("capture order changed after compilation")
                self._capture_names.move_to_end(key)
            else:
                names = _rank_step_names(trace, namespace, group)
                public = {name: names[name] for name in order}
                def qualify(values):
                    if group is None:
                        return tuple(map(public.__getitem__, values))
                    return tuple(public[name] if name.startswith(names.source) else group[name] for name in values)
                ids, model, eager, segments, topology = inputs
                local = qualify(model)
                projection = (qualify(ids), local, qualify(eager),
                    tuple(local if segment is model else qualify(segment) for segment in segments),
                    qualify(topology), tuple(public.values()), {})
                self._capture_names[key] = order, inputs, projection
                while len(self._capture_names) > self.max_entries:
                    self._capture_names.popitem(last=False)
            trace._capture_names = projection

    def store_module_frame(self, key, frame):
        if frame is not None and (type(frame) is not _ForwardModuleFrame or not frame.supported):
            raise TypeError("source fragments require an actual supported recorded module body")
        self._retain(key, frame)

    def _retain(self, key, program):
        if _BYPASS_REUSE.get():
            return
        self.programs[key] = program
        self.programs.move_to_end(key)
        while len(self.programs) > self.max_entries:
            self.programs.popitem(last=False)

class ForwardWorkspace:
    """One explicitly initialized, aligned source workspace lane.

    Mirrors vLLM0.30 WorkspaceManager.get_simultaneous/_ensure_workspace_size.
    Views share a UINT8 arena. Growth drops the manager reference before new
    allocation; caller-retained views alone determine whether old storage
    overlaps. This models source live allocations, not allocator reserved
    bytes, asynchronous lanes, a warm runtime history or an installed GPU.
    """

    def __init__(self, trace, name, *, alignment_bytes, initial_capacity_bytes, locked, record=False):
        if not isinstance(trace, ForwardTrace) or not isinstance(name, str) or not name:
            raise TypeError("workspace requires a forward trace and nonempty source name")
        if (type(alignment_bytes) is not int or alignment_bytes <= 0
                or type(initial_capacity_bytes) is not int or initial_capacity_bytes < 0
                or type(locked) is not bool):
            raise ValueError("workspace requires explicit positive alignment, nonnegative initial size and lock state")
        self.trace, self.name = trace, name
        if name in trace._workspace_capacities:
            raise ValueError("source workspace names must be unique within a rank forward")
        self.alignment_bytes, self.locked = alignment_bytes, locked
        self._instructions = None
        if record:
            self._instructions = []
            trace._workspace_program = (name, alignment_bytes, locked, len(trace._events), self._instructions)
            trace._workspace_writes = []
            trace._workspace_roots = set()
        self._current = (None if initial_capacity_bytes == 0 else
            trace.tensor(trace.unique_name(name), (initial_capacity_bytes,), "uint8"))
        trace._workspace_capacities[name] = self.capacity_bytes
        if record and self._current is not None:
            trace._workspace_roots.add(self._current.view.allocation_id)

    @property
    def capacity_bytes(self):
        return 0 if self._current is None else self._current.shape[0]

    def record(self, kind, *parameters):
        """Record the request site, independent of whether this call grows the arena."""
        if self._instructions is not None:
            self._instructions.append((len(self.trace._events), kind, parameters))

    def get_simultaneous(self, *shapes_and_dtypes, port_prefix=None):
        if not shapes_and_dtypes:
            raise ValueError("workspace needs at least one nonempty typed layout")
        layouts, offsets, total = [], [], 0
        for item in shapes_and_dtypes:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("workspace layout must be a shape/dtype pair")
            shape, dtype = item
            layout = self.trace._dense_view("layout", shape, dtype)
            if self.alignment_bytes % layout.element_bytes:
                raise ValueError("workspace alignment must align every requested dtype")
            layouts.append(layout)
            offsets.append(total)
            size = region_end(layout.region())
            total += -(-size // self.alignment_bytes) * self.alignment_bytes
        if total > self.capacity_bytes:
            if self.locked:
                raise ValueError("locked source workspace cannot grow")
            self._current = None
            self._current = self.trace.tensor(self.trace.unique_name(self.name), (total,), "uint8")
            self.trace._workspace_capacities[self.name] = self.capacity_bytes
            if self._instructions is not None:
                self.trace._workspace_roots.add(self._current.view.allocation_id)
        prefix = self.name + ":view" if port_prefix is None else port_prefix
        return tuple(self.trace.alias(self._current, self.trace.unique_name(prefix),
            shape=layout.shape, strides_bytes=layout.strides_bytes, offset_bytes=offset, dtype=layout.dtype)
            for layout, offset in zip(layouts, offsets, strict=True))


def _pipeline_port(view):
    # Recursive asdict would turn symbolic axes into unrelated nested mappings.
    return {item.name: getattr(view, item.name) for item in fields(view)}


class ForwardPipelineGroup:
    """Synchronous PP transport between independent physical rank traces.

    Source scopes retain send buffers; receives allocate on the destination.
    This records data/control edges, not transport metadata, async retirement
    or a distributed runtime. Equal TP stages use flattened lane views,
    full receiver backings and separately traced destination all-gathers.
    """

    def __init__(self, traces, *, namespace, collective_groups=(), tensor_roles=("hidden_states", "residual"),
                 stage_tensor_roles=None, additional_stage_roles=()):
        if (not isinstance(traces, tuple) or len(traces) < 2
                or any(not isinstance(trace, ForwardTrace) or trace.namespace is None for trace in traces)
                or len({trace.rank for trace in traces}) != len(traces)
                or len({trace.namespace for trace in traces}) != len(traces)
                or not isinstance(namespace, str) or not namespace):
            raise ValueError("pipeline tracing requires distinct, namespaced stage ranks")
        auxiliary_roles = ("hidden_states", "aux_hidden_states_0", "aux_hidden_states_1", "aux_hidden_states_2")
        if tensor_roles not in (("hidden_states", "residual"), ("hidden_states", "pre_mix"), ("hidden_states",), auxiliary_roles):
            raise ValueError("pipeline tensor roles must match the source intermediate dictionary")
        self.traces, self.namespace, self.base_tensor_roles = traces, namespace, tensor_roles
        if collective_groups:
            if (not isinstance(collective_groups, tuple) or len(collective_groups) < 2
                    or any(not isinstance(group, ForwardCollectiveGroup) or len(group.traces) < 2
                        for group in collective_groups)
                    or len({len(group.traces) for group in collective_groups}) != 1
                    or tuple(trace for group in collective_groups for trace in group.traces) != traces):
                raise ValueError("sliced pipeline requires ordered equal multi-lane stage groups")
        self.collective_groups = collective_groups
        stage_count = len(traces) // (len(collective_groups[0].traces) if collective_groups else 1)
        if tensor_roles == auxiliary_roles:
            if (type(stage_tensor_roles) is not tuple or len(stage_tensor_roles) != stage_count
                    or any(type(roles) is not tuple or not roles or roles[0] != "hidden_states"
                        or len(set(roles)) != len(roles) or not set(roles) <= set(auxiliary_roles)
                        or tuple(sorted(roles[1:])) != auxiliary_roles[1:len(roles)] for roles in stage_tensor_roles)
                    or set(stage_tensor_roles[-1]) != set(auxiliary_roles)
                    or any(not set(before) <= set(after) for before, after in zip(stage_tensor_roles, stage_tensor_roles[1:]))):
                raise ValueError("auxiliary PP requires every stage's exact ordered tensor roles")
        elif stage_tensor_roles is not None:
            raise ValueError("ordinary PP tensor roles cannot carry auxiliary stage declarations")
        if (not isinstance(additional_stage_roles, tuple) or len(additional_stage_roles) not in (0, stage_count)
                or any(not isinstance(roles, tuple) or len(set(roles)) != len(roles)
                       or any(not isinstance(role, str) or not role or role in tensor_roles for role in roles)
                       for roles in additional_stage_roles)):
            raise ValueError("additional PP payloads require unique named roles at each source stage")
        if any(additional_stage_roles) and (stage_tensor_roles is not None or additional_stage_roles[-1]):
            raise ValueError("additional PP payloads require a next stage and no auxiliary slots")
        self.stage_tensor_roles = stage_tensor_roles
        self._recorded_graph = None
        self.additional_stage_roles = additional_stage_roles or ((),) * stage_count
        additional = tuple(dict.fromkeys(role for roles in self.additional_stage_roles for role in roles))
        self.tensor_roles = tensor_roles + additional
        self._previous = {trace.rank: None for trace in traces}

    @staticmethod
    def _span_writers(source, span, writer):
        """Find the actual row writes, including mixed phases and disjoint relay copies.

        The trace tracks the last writer per allocation. A shared buffer can
        have multiple disjoint outputs. Use the primary result for each
        backing, never a secondary initialization of the whole buffer.
        """
        start, end = span.offset_bytes, region_end(span.region())
        pieces = []

        def writes():
            yield source._nodes[writer]
            for key in reversed(source._nodes):
                if key != writer:
                    yield source._nodes[key]

        for node in writes():
            if node.kind is OperatorType.P2P or "symbolic_tensor_outputs" not in node.attributes:
                continue
            for key in node.attributes["symbolic_tensor_outputs"]:
                view = source._views[key]
                if view.allocation_id != span.allocation_id:
                    continue
                left = max(start, view.offset_bytes)
                right = min(end, region_end(view.region()))
                if left < right:
                    if view.strides_bytes != span.strides_bytes or view.dtype != span.dtype:
                        raise ValueError("pipeline write must preserve the transmitted row layout")
                    pieces.append((left, right, node.node_id, view))
                break
            if pieces and sum(b - a for a, b, _, _ in pieces) >= end - start:
                pieces.sort(key=lambda item: item[0])
                cursor = start
                for left, right, _, _ in pieces:
                    if left != cursor:
                        raise ValueError("pipeline writes must exactly cover the requested span")
                    cursor = right
                return tuple(item[2] for item in pieces), tuple(item[3] for item in pieces)
        raise ValueError("pipeline span lacks a complete set of current writes")

    def send(self, tensor, *, config, pool_name, tensor_name, frontier, out=None, received_view=None,
             source_span=None, original_shape=None):
        if not isinstance(config, (PipelineP2PConfig, SourcePipeline)) or tensor_name not in self.tensor_roles:
            raise ValueError("pipeline transport requires canonical config and intermediate tensor role")
        tp = len(self.collective_groups[0].traces) if self.collective_groups else 1
        if not 0 <= config.source_stage < config.destination_stage < len(self.traces) // tp:
            raise ValueError("pipeline stages are outside the declared rank placement")
        if tp == 1:
            source, destination = self.traces[config.source_stage], self.traces[config.destination_stage]
            lane = 0
        else:
            source_group = self.collective_groups[config.source_stage]
            if not any(tensor.trace is trace for trace in source_group.traces):
                raise ValueError("pipeline slice belongs to another source stage")
            lane = source_group.traces.index(tensor.trace)
            source = source_group.traces[lane]
            destination = self.collective_groups[config.destination_stage].traces[lane]
        stage_width = tp
        if source.token_layout is not None:
            rank = source.token_layout.rank
            tp = len(rank.groups["tensor"])
            if rank.groups["pipeline"][config.destination_stage] != destination.rank:
                raise ValueError("pipeline peer is outside the compiled rank lane")
        source._check_tensor(tensor)
        source._check_tensor(frontier)
        expanded = self.base_tensor_roles in (("hidden_states",), ("hidden_states", "pre_mix")) or self.stage_tensor_roles is not None
        additional = tensor_name not in self.base_tensor_roles
        full_rank = 3 if expanded and tensor_name == "hidden_states" else 2
        dtypes = (("uint8", "int32") if additional else
                  ("fp32",) if self.base_tensor_roles == ("hidden_states", "pre_mix") and tensor_name == "pre_mix"
                  else ("bf16", "fp16"))
        if tensor.dtype not in dtypes or len(tensor.shape) != (full_rank if tp == 1 else 1) or not tensor.is_contiguous:
            raise NotImplementedError("pipeline payload requires a contiguous full tensor or TP lane with its declared dtype")
        if original_shape is None:
            original_shape = tensor.shape
        if (tp == 1 and out is not None) or (tp > 1 and out is None):
            raise ValueError("sliced PP requires an explicit full-backing destination view")
        suffix = "" if stage_width == 1 else f":lane-{lane}"
        boundary = f"{self.namespace}:pp-{config.source_stage}-to-{config.destination_stage}"
        name = f"{boundary}:{tensor_name}{suffix}"
        if name in source._nodes:
            raise ValueError("pipeline tensor has already been sent across this boundary")
        roles = (self.base_tensor_roles + self.additional_stage_roles[config.source_stage]
                 if self.stage_tensor_roles is None else self.stage_tensor_roles[config.source_stage])
        if tensor_name not in roles:
            raise ValueError("pipeline tensor is not present at this stage's source boundary")
        index = roles.index(tensor_name)
        expected_previous = None if index == 0 else f"{boundary}:{roles[index - 1]}{suffix}"
        if self._previous[source.rank] != expected_previous:
            raise ValueError("pipeline sends must follow hidden_states then residual order" if self.stage_tensor_roles is None else
                "pipeline sends must follow the declared source tensor-dictionary order")
        writer = source._writers[tensor.view.allocation_id]
        ready = source._writers[frontier.view.allocation_id]
        if writer is None or ready is None:
            raise ValueError("pipeline transport requires produced data and a completed stage frontier")
        if out is None:
            received = destination.tensor("receive:" + name, tensor.shape, tensor.dtype)
        else:
            destination._check_tensor(out)
            if out.shape != tensor.shape or out.dtype != tensor.dtype or not out.is_contiguous:
                raise ValueError("pipeline receive view must match the transmitted lane")
            received = out
        size = prod(tensor.shape) * tensor.view.element_bytes
        writers = (writer,)
        if additional:
            source._check_tensor(source_span)
            if (received_view is not None or not source_span.is_contiguous
                    or source_span.view.allocation_id != tensor.view.allocation_id
                    or source_span.view.offset_bytes > tensor.view.offset_bytes
                    or region_end(tensor.view.region()) > region_end(source_span.view.region())):
                raise ValueError("pipeline lane requires its full contiguous source span")
            writers, producer_views = self._span_writers(source, source_span.view, writer)
        elif received_view is None:
            producer_views = tuple(source._views[key] for key in source._nodes[writer].attributes["symbolic_tensor_outputs"])
        else:
            if (writer in source._nodes or received_view.allocation_id != tensor.view.allocation_id
                    or received_view != source._views[received_view.view_id]):
                raise ValueError("pipeline relay requires its original external receive backing")
            producer_views = (received_view,)
        record = _OperatorSite if source._sequence_ports is not None else OperatorNode
        source._pipeline_source_shapes[name] = original_shape, tp, lane
        destination._pipeline_receive_shapes[received.view.view_id] = original_shape, tp, lane
        source._nodes[name] = record(name, OperatorType.P2P, pool_name, {}, dtype=None, variant=None, rank=source.rank,
            attributes={"bytes": size, "bytes_semantics": "payload",
                "direction": "point_to_point", "link": config.link,
                "participants": (source.rank, destination.rank), "operation": "send_recv",
                "source_rank": source.rank, "destination_rank": destination.rank,
                "reduction": None, "resource_id": config.resource_id,
                "source_stage": config.source_stage, "destination_stage": config.destination_stage,
                **({"infiniband_endpoint_path": config.infiniband_endpoint_path}
                    if config.infiniband_endpoint_path != "link_only" else {}),
                "payload_tensor": {"name": tensor_name, "shape": tensor.shape, "dtype": tensor.dtype, "bytes": size},
                "symbolic_tensor_inputs": (tensor.view.view_id,),
                "symbolic_tensor_outputs": (received.view.view_id,),
                "symbolic_tensor_output_allocations": (received.view.allocation_id,),
                **({"symbolic_pipeline_views": {
                    "source": _pipeline_port(tensor.view), "destination": _pipeline_port(received.view),
                    "source_backing_bytes": source._allocations[tensor.view.allocation_id].size_bytes,
                    "destination_backing_bytes": destination._allocations[received.view.allocation_id].size_bytes,
                    "source_producer_views": tuple(_pipeline_port(view) for view in producer_views)}})})
        source._edges.extend(OperatorEdge(key, name) for key in writers)
        previous = self._previous[source.rank]
        for dependency in (ready, previous):
            if dependency is not None and dependency not in writers:
                edge = OperatorEdge(dependency, name, "barrier")
                if edge not in source._edges:
                    source._edges.append(edge)
        source._readers[tensor.view.allocation_id].add(name)
        destination._writers[received.view.allocation_id] = name
        self._previous[source.rank] = name
        source._event("send:" + name)
        destination._event("receive:" + name)
        return received

    @property
    def operator_order_by_rank(self):
        return {rank: order for source in (self.collective_groups or self.traces)
            for rank, order in source.operator_order_by_rank.items()}

    def _bind_stage_traces(self, traces):
        """Keep each stage's collective submissions on the newly bound ranks."""
        if tuple(t.rank for t in traces) != tuple(t.rank for t in self.traces):
            raise ValueError("pipeline binding changed the ordered rank placement")
        by_rank = {trace.rank: trace for trace in traces}
        self.traces = traces
        self.collective_groups = tuple(copy(group) for group in self.collective_groups)
        for group in self.collective_groups:
            group.traces = tuple(by_rank[rank] for rank in group.participants)

    def _bind_rank_parameters(self, local_graphs, updates, reductions):
        if reductions and not _FAST_GLM_PP.get():
            raise ValueError("pipeline row binding requires static stage collectives")
        return ForwardCollectiveGroup._bind_rank_parameters(self, local_graphs, updates, reductions)

    def persistent_row_binding(self, local_graphs, allocation_ids):
        if not _FAST_GLM_PP.get() and (not self.collective_groups or any(
                "moe_invocation_id" in node.attributes
                for group in self.collective_groups for node in group._contracts.values())):
            raise ValueError("pipeline row binding requires static stage collectives")
        return ForwardCollectiveGroup.persistent_row_binding(self, local_graphs, allocation_ids)

    @property
    def graph(self):
        if self._recorded_graph is not None:
            return self._recorded_graph
        if self.collective_groups:
            parts = tuple(group._joined_parts() for group in self.collective_groups)
            graph = StepOperatorGraph(tuple(node for nodes, _ in parts for node in nodes),
                tuple(edge for _, edges in parts for edge in edges))
            graph.topological_order()
            return graph
        if any(trace._collective_ids for trace in self.traces):
            raise NotImplementedError("full-tensor PP group does not join TP collectives")
        graph = StepOperatorGraph(tuple(node for trace in self.traces for node in trace._nodes.values()),
            tuple(edge for trace in self.traces for edge in trace._capture_program_edges()))
        graph.topological_order()
        return graph


class ForwardActivationGroup:
    """Blocking full hidden/residual exchanges for the existing AF contract.

    This is the source projection of the configured AF service, not a claim
    that upstream vanilla vLLM implements its transport/provider. Each receive
    has independent storage; Python forward scopes determine its lifetime.
    """

    def __init__(self, deployment, pool_traces, *, collective_groups=(), graph_token_shape=None,
                 graph_eager_kinds=(), activation_lanes=None):
        if (deployment.mode not in ("af_disagg", "pd_af_disagg") or len(pool_traces) != 2
                or not set(pool_traces) <= set(deployment.worker_pools)
                or (deployment.mode == "af_disagg" and set(pool_traces) != set(deployment.worker_pools))):
            raise ValueError("activation tracing requires the two configured AF pools")
        selected = tuple(deployment.worker_pools[name] for name in pool_traces)
        phases = {worker_role_phase(pool.role) for pool in selected}
        if ({worker_role_operator_group(pool.role) for pool in selected} != {"attention", "ffn"}
                or len(phases) != 1
                or (deployment.mode == "af_disagg" and phases != {"colocated"})
                or (deployment.mode == "pd_af_disagg" and not phases <= {"prefill", "decode"})):
            raise ValueError("activation tracing requires an Attention/FFN pair in the same phase")
        for name, traces in pool_traces.items():
            if (not isinstance(traces, tuple) or tuple(trace.rank for trace in traces) != deployment.worker_pools[name].ranks
                    or any(not isinstance(trace, ForwardTrace) or trace.namespace is None for trace in traces)):
                raise ValueError("activation tracing requires each pool's ordered physical rank traces")
        self.traces = tuple(trace for traces in pool_traces.values() for trace in traces)
        if len({trace.rank for trace in self.traces}) != len(self.traces):
            raise ValueError("activation tracing requires independent physical workers")
        from astermind.engine.compute.uni3sim.src.serving.deployment.af_disagg import activation_rank_pairs
        self.deployment, self.pool_traces, self.collective_groups = deployment, pool_traces, collective_groups
        self._recorded_graph = None
        self.graph_token_shape, self.graph_eager_kinds = graph_token_shape, graph_eager_kinds
        self.attention_capture_inputs = {}
        by_rank = {t.rank: t for t in self.traces}
        self.groups = {t.rank: group for group in collective_groups for t in group.traces}
        expected_grouped = {rank for pool in selected if pool.parallel_plan.config.tensor_parallel_size > 1
                            for rank in pool.ranks}
        if (not isinstance(collective_groups, tuple) or set(self.groups) != expected_grouped
                or sum(len(group.traces) for group in collective_groups) != len(expected_grouped)):
            raise ValueError("activation collective groups must cover every TP participant once")
        self.parts = []
        for pool in selected:
            for stage in range(pool.parallel_plan.config.pipeline_parallel_size):
                ranks = pool.physical_ranks_for_pipeline_stage(stage)
                if len(ranks) == 1:
                    self.parts.append(by_rank[ranks[0]])
                else:
                    group = self.groups[ranks[0]]
                    if group.traces != tuple(by_rank[rank] for rank in ranks):
                        raise ValueError("activation collectives must match the stage's physical participants")
                    self.parts.append(group)
        self.destinations = {}
        self.pending = {}
        for src, dst in (selected, selected[::-1]):
            for layer in range(src.parallel_plan.num_layers):
                pairs = (activation_rank_pairs(src, dst, layer) if activation_lanes is None
                    else activation_lanes[src.name, dst.name, layer])
                senders = src.physical_ranks_for_pipeline_stage(src.parallel_plan.layer_to_pipeline_stage[layer])
                receivers = dst.physical_ranks_for_pipeline_stage(dst.parallel_plan.layer_to_pipeline_stage[layer])
                if (tuple(receiver for _, receiver in pairs) != receivers
                        or any(sender not in senders for sender, _ in pairs)):
                    raise ValueError("AF must cover the receiving stage exactly once from its paired senders")
                for sender, receiver in pairs:
                    key = layer, sender
                    if key not in self.destinations:
                        self.destinations[key] = []
                    self.destinations[key].append(by_rank[receiver])

    def peers(self, layer, sender):
        key = layer, sender
        return self.destinations[key] if key in self.destinations else ()

    def _bind_workers(self, groups):
        by_rank = {trace.rank: trace for trace in self.traces}
        self.pool_traces = {pool: tuple(by_rank[trace.rank] for trace in traces)
            for pool, traces in self.pool_traces.items()}
        self.destinations = {key: tuple(by_rank[peer.rank] for peer in peers)
                             for key, peers in self.destinations.items()}
        self.collective_groups = tuple(groups)
        for group in self.collective_groups:
            group.traces = tuple(by_rank[rank] for rank in group.participants)
        self.groups = {t.rank: group for group in self.collective_groups for t in group.traces}
        self.parts = tuple(self.groups[part.participants[0]] if isinstance(part, ForwardCollectiveGroup)
                           else by_rank[part.rank] for part in self.parts)
        self.pending = {}

    def begin_local_capture(self, trace, inputs, *, boundary):
        """A single worker's compute segment; AF sends remain outside it."""
        if self.graph_token_shape is None:
            return
        shape = self.graph_token_shape
        if trace.rank in self.attention_capture_inputs:
            inputs = {**inputs, **self.attention_capture_inputs[trace.rank]}
        trace.begin_capture(key=f"midlayer_af:{boundary}:{shape.runtime_mode}:{shape.model_input_tokens}",
            logical_tokens=shape.logical_tokens, model_input_tokens=shape.model_input_tokens,
            inputs=inputs, runtime_mode=shape.runtime_mode, eager_kinds=self.graph_eager_kinds,
            source_stage="midlayer_af")
        trace._capture["execution_scope"] = "midlayer_af_service_compute_segment_not_upstream_native_runtime"

    def end_local_capture(self, trace, outputs):
        if self.graph_token_shape is not None:
            trace.end_capture(outputs=outputs)

    def send(self, hidden_states, residual, *, source_pool, destination_pool, boundary, layer):
        """Retain producer ports, never future layers of receiver storage."""
        if (source_pool == destination_pool or source_pool not in self.pool_traces
                or destination_pool not in self.pool_traces or not isinstance(boundary, str) or not boundary):
            raise ValueError("activation exchange requires a named cross-pool boundary")
        traces = self.pool_traces[source_pool]
        if not any(hidden_states.trace is trace for trace in traces):
            raise ValueError("activation tensor must belong to the sending pool")
        source = hidden_states.trace
        source._check_tensor(hidden_states)
        source._check_tensor(residual)
        if (hidden_states.shape != residual.shape or hidden_states.dtype != residual.dtype
                or hidden_states.dtype != "bf16" or len(hidden_states.shape) != 2
                or not hidden_states.is_contiguous or not residual.is_contiguous):
            raise NotImplementedError("activation exchange requires equal contiguous full BF16 tensors")
        routes = tuple(route for route in self.deployment.routes if route.payload == "activation"
            and route.source_pool == source_pool and route.destination_pool == destination_pool)
        if len(routes) != 1:
            raise ValueError("activation exchange requires exactly one configured route")
        route = routes[0]
        peers = self.peers(layer, source.rank)
        for destination in peers:
            suffix = f":rank-{destination.rank}" if len(peers) > 1 else ""
            lane = self.deployment.route_for_pair(route, source.rank, destination.rank)
            self._send_pair(hidden_states, residual, destination, lane, boundary, suffix)

    def _send_pair(self, hidden_states, residual, destination, route, boundary, suffix):
        source = hidden_states.trace
        sent, previous = [], None
        for role, tensor in (("hidden_states", hidden_states), ("residual", residual)):
            name = source.qualify(f"{boundary}{suffix}:{role}:transfer")
            if name in source._nodes:
                raise ValueError("activation boundary cannot be emitted twice on one lane")
            # A model may return a same-layout view of its last output. Bind
            # the send to that exact producer region without inventing a copy
            # or relaxing the lowering boundary to accept unrelated aliases.
            port = source._complete_producer_view(tensor)
            writer = source._writers[tensor.view.allocation_id]
            output = destination.qualify("receive:" + name)
            size = prod(tensor.shape) * tensor.view.element_bytes
            source._nodes[name] = OperatorNode(name, OperatorType.AF_ACTIVATION_TRANSFER, route.source_pool, {}, rank=source.rank,
                attributes={"bytes": size, "bytes_semantics": "payload",
                    "direction": "point_to_point", "link": route.link,
                    "participants": (source.rank, destination.rank), "operation": "send_recv",
                    "source_rank": source.rank, "destination_rank": destination.rank,
                    "reduction": None, "resource_id": route.resource_id,
                    "destination_pool": route.destination_pool,
                    "payload_tensor": {"name": role, "shape": tensor.shape, "dtype": tensor.dtype, "bytes": size},
                    "symbolic_tensor_inputs": (port.view_id,), "symbolic_tensor_outputs": (output,),
                    "symbolic_af_boundary": boundary})
            source._edges.append(OperatorEdge(writer, name, "ready"))
            if previous is not None:
                source._edges.append(OperatorEdge(previous, name, "barrier"))
            source._readers[tensor.view.allocation_id].add(name)
            source._event("send:" + name)
            sent.append(source._nodes[name])
            previous = name
        key = boundary, destination.rank
        if key in self.pending:
            raise ValueError("AF requires exactly one sender per destination")
        self.pending[key] = sent

    def receive(self, destination, boundary):
        # Rank traces advance independently. A sender may have already
        # traced later layers. Allocate only at this rank's actual receive.
        key = boundary, destination.rank
        if key not in self.pending:
            raise ValueError(f"missing AF producer for {key}")
        tensors = []
        for message in self.pending.pop(key):
            payload = message.attributes["payload_tensor"]
            output = destination.tensor("receive:" + message.node_id, payload["shape"], payload["dtype"])
            if (output.view.view_id,) != message.attributes["symbolic_tensor_outputs"]:
                raise ValueError("AF receive storage disagrees with the sender's destination port")
            destination._writers[output.view.allocation_id] = message.node_id
            destination._event("receive:" + message.node_id)
            tensors.append(output)
        return tuple(tensors)

    @property
    def operator_order_by_rank(self):
        return {rank: order for source in self.parts
            for rank, order in source.operator_order_by_rank.items()}

    @property
    def graph(self):
        if self.pending:
            raise ValueError("AF has unused receives")
        if self._recorded_graph is not None:
            return self._recorded_graph
        parts = tuple(part._joined_parts() if isinstance(part, ForwardCollectiveGroup) else
            (tuple(part._nodes.values()), part._capture_program_edges()) for part in self.parts)
        graph = StepOperatorGraph(tuple(node for nodes, _ in parts for node in nodes),
            tuple(edge for _, edges in parts for edge in edges))
        graph.topological_order()
        return graph


class _TensorRankState(MutableMapping):
    """Expand a closed rank's reference and dependency tables on first use.

    Eager execution has finished. The ordinary graph and memory observers
    consume the recorded nodes and lifetimes, but a caller may still read
    or edit the local tables. Never expose another rank's mutable reader sets.
    """

    def __init__(self, field, records, names, *, sealed=False):
        self.field, self.records, self.names = field, records, names
        self.sealed = sealed
        self.bound = None

    def _table(self):
        if self.bound is None:
            rename = self.names.__getitem__
            if self.field == "_readers":
                container = frozenset if self.sealed else set
                self.bound = {rename(name): container(map(rename, readers)) for name, readers in self.records.items()}
            elif self.field == "_writers":
                self.bound = {rename(name): None if writer is None else rename(writer)
                    for name, writer in self.records.items()}
            elif self.field in ("_references", "_view_references", "_return_event_positions", "_names"):
                self.bound = {rename(name): count for name, count in self.records.items()}
            else:
                raise ValueError("unknown replicated rank state")
        return self.bound

    def __len__(self): return len(self.records if self.bound is None else self.bound)
    def __iter__(self): return iter(self._table())
    def __getitem__(self, name): return self._table()[name]
    def __setitem__(self, name, value): self._table()[name] = value
    def __delitem__(self, name): del self._table()[name]
    def copy(self): return self._table().copy()


def _seal_rank_state(trace, field):
    table = getattr(trace, field)
    if type(table) is _TensorRankState and table.bound is None:
        return MappingProxyType(_TensorRankState(field, table.records, table.names, sealed=True))
    if field == "_readers":
        return MappingProxyType({name: frozenset(readers) for name, readers in table.items()})
    return MappingProxyType(dict(table))


class _TensorRankAllocations(MutableMapping):
    """A bijective renaming of one closed eager allocation/event sequence.

    Reading a port materializes its own typed allocation. Peers can rebind
    whole persistent matrices independently. Exposing an activation or
    editing the set of allocations disables the shared lifetime projection.
    """

    def __init__(self, trace, frame, names, events):
        self.device = f"rank:{trace.rank}"
        self.names, self.events = MappingProxyType(names), MappingProxyType(events)
        self.order = tuple(trace._events)
        self.persistent = frozenset(trace._persistent_ids)
        self.templates = MappingProxyType({names[a.allocation_id]: a for a in frame.templates})
        self.inputs = frame.storage_inputs
        self.bound = {}

    def bind(self, allocation):
        return _source_allocation_template(self.device, allocation.memory_domain, allocation.size_bytes).with_lifetime(
            self.names[allocation.allocation_id], self.events[allocation.allocated_event],
            None if allocation.freed_event is None else self.events[allocation.freed_event])

    def __len__(self): return len(self.templates)
    def __iter__(self): return iter(self.templates)
    def __contains__(self, name): return name in self.templates

    def __getitem__(self, name):
        if name not in self.bound:
            self[name] = self.bind(self.templates[name])
        return self.bound[name]

    def __setitem__(self, name, value):
        if name not in self.templates:
            self.templates = MappingProxyType({**self.templates, name: None})
            self.inputs = None
        elif name not in self.persistent:
            self.inputs = None
        self.bound[name] = value

    def __delitem__(self, name):
        current = self.templates.copy()
        del current[name]
        self.templates = MappingProxyType(current)
        self.inputs = None
        if name in self.bound:
            del self.bound[name]

    def copy(self):
        other = object.__new__(_TensorRankAllocations)
        other.__dict__.update(self.__dict__)
        other.bound = self.bound.copy()
        return other


def _seal_rank_allocations(trace, allocations):
    """Close a private allocation table while retaining its lifetime proof."""
    trace._allocations = MappingProxyType(allocations)
    if type(allocations) is _TensorRankAllocations:
        trace._rank_allocation_binding = trace._allocations, allocations
        if _rank_activation_table(trace) is allocations:
            trace._events = allocations.order
            trace._persistent_ids = allocations.persistent


def _rank_activation_table(trace):
    if _BYPASS_REUSE.get():
        return None
    table = trace._allocations
    if type(table) is MappingProxyType and "_rank_allocation_binding" in trace.__dict__:
        sealed, current = trace._rank_allocation_binding
        if table is sealed:
            table = current
    if (type(trace) is not ForwardTrace or type(table) is not _TensorRankAllocations
            or table.inputs is None or table.device != f"rank:{trace.rank}"):
        return None
    if trace._events is table.order and trace._persistent_ids is table.persistent:
        return table
    if (type(trace._events) in (list, tuple) and len(trace._events) == len(table.order)
            and all(map(operator.is_, trace._events, table.order))
            and type(trace._persistent_ids) in (set, frozenset) and trace._persistent_ids == table.persistent
            and all(type(name) is str for name in trace._persistent_ids)):
        return table
    return None


def _eager_activation_source(trace):
    """Return the original rank and name projection until storage is observed."""
    if "_eager_storage" in vars(trace) and not _BYPASS_REUSE.get():
        bound, sealed, allocations, persistent, events = trace._eager_storage
        if (trace._allocations is sealed and trace._events is events and trace._persistent_ids is persistent
                and not allocations.cache):
            return bound, allocations.names
    return None


def _capture_allocation_ports(trace, allocations, events):
    """Recognize a private capture's declaration and current transient inputs."""
    if _BYPASS_REUSE.get() or type(trace) is not ForwardTrace:
        return None
    eager = _eager_activation_source(trace)
    if eager is not None:
        trace = eager[0]
    if ("_capture_lifetime_inputs" in vars(trace) and "_closed_storage_inputs" in vars(trace)
            and "_owned_memory_storage" in vars(trace)):
        closed, slots, inputs = trace._capture_lifetime_inputs
        if (closed is trace._closed_storage_inputs and closed[0] is trace._allocations
                and closed[1] is trace._persistent_ids and closed[2] is events is trace._events
                and closed[3] is allocations and trace._owned_memory_storage[2].cache.keys() <= closed[1]):
            return slots, inputs
    return None


def _rank_activation_inputs(trace):
    """Supply the existing lifetime sweep with current, unchanged storage."""
    eager = _eager_activation_source(trace)
    if eager is not None:
        bound, names = eager
        table = _rank_activation_table(bound)
        def current(allocation):
            if table is not None:
                # Bind the rank first, then qualify just the peak witnesses
                # under this invocation's namespace.
                allocation = table.bind(allocation)
            return allocation.with_lifetime(names[allocation.allocation_id],
                names.event(allocation.allocated_event), names.event(allocation.freed_event))
        if table is not None:
            return *table.inputs, current
        return _source_activation_allocations(bound), bound.event_order, current
    table = _rank_activation_table(trace)
    if table is not None:
        return *table.inputs, table.bind
    # A joined DMA graph has no native source frame of its own. Its ranks
    # still have the original storage, unless a caller inspected an export.
    if (type(trace) is ForwardTrace and "_owned_memory_storage" in vars(trace)
            and not trace._owned_memory_storage[2].cache and not _BYPASS_REUSE.get()):
        return _source_activation_allocations(trace), trace.event_order, None
    return trace.activation_allocations, trace.event_order, None


class _RankDeclarations:
    """Share exact rank projections during compilation of one tensor group.

    A different workspace history can change allocation order and hazards
    without changing the operators. Compare these tables independently.
    No storage values from a bound invocation can enter this index.
    """

    def __init__(self):
        self.tables = {}
        self.lanes = {}
        self.previous = {}
        self.name_sets = {}
        self.rank_projections = {}

    def name_table(self, namespace, names):
        """Only declarations with exactly the same local ports can share a translation."""
        key = namespace, frozenset(names)
        if key not in self.name_sets:
            self.name_sets[key] = {}
        return self.name_sets[key]

    def project_names(self, frame, target):
        # The suffix translation is fixed by the two worker namespaces.
        # Sharing the immutable strings does not share a trace's references
        # or events. Every declaration still has its own ordered tables.
        key = frame.source.namespace, target.namespace
        if key not in self.lanes:
            self.lanes[key] = {}, {}
        ids, labels = self.lanes[key]
        prefix = target.namespace + ":"
        if key not in frame.projections:
            names = {}
            for name, suffix in frame.suffixes:
                if name not in ids:
                    ids[name] = prefix + suffix
                names[name] = ids[name]
            frame.projections[key] = MappingProxyType(names)
        names = frame.projections[key]
        events = {}
        for event, label, name in frame.events:
            if event not in labels:
                labels[event] = label + names[name]
            events[event] = labels[event]
        return names, events

    def targets(self, source, field):
        table = vars(source)[field]
        key = (source.rank, field, len(table))
        if key not in self.tables:
            self.tables[key] = []
        for previous, targets in self.tables[key]:
            if previous == table and (type(table) is list or tuple(previous) == tuple(table)):
                break
        else:
            targets = {}
            self.tables[key].append((table, targets))
        # A different head, sampler or arena often leaves most of the
        # target unchanged. Compare the original declarations once, before
        # projecting any other lane. Keep the full event order and all
        # aliases in the equality check for each storage record.
        shared, projected = (), {}
        owner = source.namespace, field
        if field != "_edges" and owner in self.previous:
            previous, old = self.previous[owner]
            if old is not targets:
                projected = old
                shared = {name for name, record in table.items()
                    if name in previous and record == previous[name]}
        self.previous[owner] = table, targets
        return targets, shared, projected

    @staticmethod
    def project(layout, target, emit):
        targets, shared, previous = layout
        # The same physical rank can be bound under another local prefix.
        key = target.rank, target.namespace
        if key not in targets:
            targets[key] = emit(shared, previous[key]) if key in previous else emit((), None)
        return targets[key]


def _tensor_rank_state(source):
    """Capture local reference counts and hazards without sharing mutable readers."""
    state = {field: MappingProxyType(dict(source.__dict__[field])) for field in
        ("_references", "_view_references", "_return_event_positions", "_names", "_writers")}
    state["_readers"] = MappingProxyType({name: tuple(readers) for name, readers in source._readers.items()})
    return state


class _TensorRankFrame:
    """One invocation of an explicitly replicated, eager tensor program.

    The model owns the proof that these ranks execute the same operations,
    and supplies the rank-dependent attributes. Each participant retains
    its own name bindings for inspection of storage and tensor aliases.
    """

    def __init__(self, source, declarations=None):
        if (type(source) is not ForwardTrace or source._recorded_graph is not None
                or source._captures or source._capture is not None
                or source._completed_parameter_ids or source._external_input_origins
                or source._pd_receive_backings or source._native_prefix_origins_by_backing
                or source._completed_source_producers or source._transport_event_positions):
            raise ValueError("replicated tensor programs require local eager storage")
        self.source = source
        if source._sequence_ports is not None:
            if declarations is None:
                raise ValueError("symbolic rank projection requires a declaration scope")
            self.lanes = {field: declarations.targets(source, field)
                for field in ("_nodes", "_edges", "_allocations", "_views")}
        prefix = source.namespace + ":"
        names = source._nodes.keys() | source._views.keys() | source._allocations.keys() | source._names.keys()
        if any(not name.startswith(prefix) for name in names):
            raise ValueError("replicated tensor object is outside the source rank")
        self.state = _tensor_rank_state(source)
        if (any(not names.issuperset(table) for table in self.state.values())
                or any(writer is not None and writer not in names for writer in source._writers.values())
                or any(not names.issuperset(readers) for readers in source._readers.values())):
            raise ValueError("replicated tensor state must refer to local objects")
        if declarations is not None:
            self.projections = declarations.name_table(source.namespace, names)
        self.suffixes = tuple((name, name[len(prefix):]) for name in names)
        self.checkpoints = source._checkpoints.copy()
        checkpoint_events = set(self.checkpoints.values())
        self.events = []
        for event in source._events:
            if event in checkpoint_events:
                continue
            ordinal, kind, name = event.split(":", 2)
            if kind not in ("allocate", "return", "free") or name not in names:
                raise ValueError("replicated tensor programs require local eager events")
            self.events.append((event, ordinal + ":" + kind + ":", name))
        device = f"rank:{source.rank}"
        if any((type(a) is not MemoryAllocation and not (source._sequence_ports is not None and type(a) is _AllocationSite))
                or a.allocation_id != name
                or a.device_id != device or a.address_level is not AddressLevel.OBJECT
                for name, a in source._allocations.items()):
            raise ValueError("replicated tensor storage must be rank-local and unaddressed")
        self.templates = (tuple(source._allocations.values()) if source._sequence_ports is not None else
            tuple(a.with_lifetime(a.allocation_id, a.allocated_event, a.freed_event)
                for a in source._allocations.values()))
        self.storage_inputs = (tuple(a for a in self.templates if a.allocation_id not in source._persistent_ids),
            source.event_order)
        self._eager_port_nodes = frozenset(
            name for name, node in source._nodes.items()
            if _EAGER_PORT_FIELDS.intersection(node.attributes))

    def bind(self, target, bind_attributes, declarations=None, *, view_offsets=None):
        if type(target) is not ForwardTrace or target._nodes or target._events or target._recorded_graph is not None:
            raise ValueError("replicated tensor programs require a fresh target rank")
        source = self.source
        if declarations is not None and view_offsets is not None:
            raise ValueError("concrete rank offsets require an eager tensor frame")
        if declarations is None:
            prefix = target.namespace + ":"
            names = {name: prefix + suffix for name, suffix in self.suffixes}
            events = {event: label + names[name] for event, label, name in self.events}
        else:
            names, events = declarations.project_names(self, target)
        if self.checkpoints:
            # Measurement labels can be global or qualified by a local
            # operator (e.g. Marlin scratch). Preserve their event ordinals.
            source_prefix = source.namespace + ":"
            for label, event in self.checkpoints.items():
                local = (target.qualify(label[len(source_prefix):])
                         if label.startswith(source_prefix) else label)
                if local in target._checkpoints:
                    raise ValueError("replicated checkpoint names collide on the target rank")
                events[event] = target._checkpoints[local] = event.split(":", 1)[0] + ":" + local
            target._events = [events[event] for event in source._events]
        else:
            target._events = list(events.values())
        target._next_event_ordinal = source._next_event_ordinal
        target._workspace_capacities = source._workspace_capacities.copy()
        target._persistent_ids = set(map(names.__getitem__, source._persistent_ids))
        target._collective_ids = set(map(names.__getitem__, source._collective_ids))
        if source._sequence_ports is not None:
            if target._sequence_ports is not source._sequence_ports:
                raise ValueError("replicated declarations must share their sequence inputs")
            def storage(shared, previous):
                device = f"rank:{target.rank}"
                result = {}
                for a in self.templates:
                    name = names[a.allocation_id]
                    if a.allocation_id in shared:
                        result[name] = previous[name]
                        continue
                    start = events[a.allocated_event]
                    end = None if a.freed_event is None else events[a.freed_event]
                    if type(a) is _AllocationSite:
                        result[name] = _AllocationSite(name, device, a.memory_domain, a.size_bytes, start, end)
                    elif (type(a) is MemoryAllocation and type(a.memory_domain) is str and type(a.size_bytes) is int
                            and a.address_level is AddressLevel.OBJECT and a.base_address_bytes is None
                            and a.mapping_ref is None):
                        template = _source_allocation_template(device, a.memory_domain, a.size_bytes)
                        result[name] = template.with_lifetime(name, start, end)
                    else:
                        result[name] = replace(a, device_id=device, allocation_id=name, allocated_event=start, freed_event=end)
                return result

            def views(shared, previous):
                return {names[k]: previous[names[k]] if k in shared else
                    view.with_identity(names[k], names[view.allocation_id])
                    for k, view in source._views.items()}

            target._allocations = declarations.project(self.lanes["_allocations"], target, storage)
            target._views = declarations.project(self.lanes["_views"], target, views)
            declarations.rank_projections[target] = source, names
        else:
            target._allocations = _TensorRankAllocations(target, self, names, events)
            # Keep independently expandable aliases even for dead temporaries.
            target._views = _ModuleFrameStorage.tensor_rank_views(source._views, names, target._module_frame_stats)
            if view_offsets is not None:
                for name, offset in view_offsets.items():
                    local = names[name]
                    view = target._views[local]
                    bound = view.with_region(local, offset, view.shape, view.strides_bytes)
                    if region_end(bound.region()) > target._allocations[view.allocation_id].size_bytes:
                        raise ValueError("tensor rank slice exceeds its backing allocation")
                    target._views[local] = bound
        for field, records in self.state.items():
            target.__dict__[field] = _TensorRankState(field, records, names)

        def instructions(shared, previous):
            result = {}
            for name, node in source._nodes.items():
                if name in shared:
                    result[names[name]] = previous[names[name]]
                    continue
                attrs = node.attributes.copy()
                if name in self._eager_port_nodes:
                    _bind_eager_ports(attrs, names)
                bind_attributes(node, attrs, names)
                result[names[name]] = (replace(node, node_id=names[name], rank=target.rank, attributes=attrs)
                    if type(node) is _OperatorSite else node._on_tensor_rank(names[name], target.rank, attrs))
            return result

        def edges(shared, previous):
            return [OperatorEdge(names[e.source], names[e.destination], e.kind) for e in source._edges]

        if declarations is None:
            target._nodes, target._edges = instructions((), None), edges((), None)
        else:
            target._nodes = declarations.project(self.lanes["_nodes"], target, instructions)
            target._edges = declarations.project(self.lanes["_edges"], target, edges)


def uses_vllm030_device_dp_metadata(source_profile):
    """Synchronous V1 GPU runner. Other device runners own their own metadata."""
    return source_profile == "cuda_eager_inplace"


def vllm030_dp_metadata_upload(worker_pool, rank):
    """V1 dp_utils._run_ar sends four int32 fields per data lane."""
    shape = (4, worker_pool.parallel_plan.config.data_parallel_size)
    node = OperatorNode("dp-batch-metadata-h2d", OperatorType.MEMCPY, worker_pool.name, {}, rank=rank,
        attributes={"algorithm": "dma", "direction": "h2d", "link": "pcie", "bytes": 4 * prod(shape)})
    return shape, node


def trace_vllm030_dp_coordination(trace, group, worker_pool, *, padded):
    """Price the bound transport in vLLM V1's synchronous DP metadata exchange."""
    pool = worker_pool.name
    # A trace with a bound physical pool resolves the resource at submission.
    reduce = worker_pool.collective_for("all_reduce",
        participants=group.participants if trace.collective_pool is None else None)
    shape, upload = vllm030_dp_metadata_upload(worker_pool, trace.rank)
    if shape[1] != len(group.participants):
        raise ValueError("DP metadata width must match the physical data group")
    metadata = trace.tensor("dp-batch-metadata", shape, "int32")
    trace.call(upload, (), out=metadata, shape=shape, dtype="int32")
    group.call("dp-batch-metadata-all-reduce", metadata, pool_name=pool, config=reduce,
        inplace=True, group_dimension="data")
    # Each .item() is blocking. Kernel service for the scalar reductions and
    # the host processing between these copies still require separate evidence.
    previous = None
    # dp_utils._post_process_dp_padding reads max().item() for padding,
    # otherwise it transfers the entire int32 per-rank row with .cpu().
    counts_bytes = 4 if padded else 4 * shape[1]
    for name, size in (("graph-mode", 4), ("microbatch-flag", 1), ("padded-token-count", counts_bytes)):
        download = OperatorNode(f"dp-batch-{name}-d2h", OperatorType.MEMCPY, pool, {}, rank=trace.rank,
            attributes={"algorithm": "dma", "direction": "d2h", "link": "pcie", "bytes": size})
        current = trace.call_effect(download, (metadata,))
        if previous is not None:
            trace._edges.append(OperatorEdge(previous, current, "barrier"))
        previous = current
    return previous


def _variable_rows_total(rows):
    # Different replicas bind independent extents even when the same local
    # row expression is used to declare their dispatch ports.
    return _SourceAxis("dispatch") if any(type(row) is _SourceAxis for row in rows) else sum(rows)


def variable_collective_partitions(operation, dimension, participants, rows, row_shape, dtype, invocation, *, symbolic=False):
    """Physical row contract shared by rank submission and joined graph lowering."""
    if (operation not in ("all_gatherv", "reduce_scatterv")
            or dimension not in ("expert", "data", "data_context", "context", "tensor")
            or not isinstance(participants, tuple) or len(participants) < 2
            or any(type(r) is not int or r < 0 for r in participants) or len(set(participants)) != len(participants)
            or not isinstance(rows, tuple) or len(rows) != len(participants)
            or any(not (type(n) is int and n >= 0 or symbolic and type(n) is _SourceAxis) for n in rows)
            or not any(rows)
            or not isinstance(row_shape, tuple) or not row_shape
            or any(type(n) is not int or n <= 0 for n in row_shape) or dtype not in DTYPE_BYTES):
        raise ValueError("variable collective requires complete row geometry and a physical group")
    if invocation is not None and (not isinstance(invocation, str) or not invocation):
        raise ValueError("MoE invocation must be explicit and nonempty")
    if dimension == "tensor":
        if (operation != "reduce_scatterv" or invocation is not None
                or len(set(rows)) != 1 or len(row_shape) != 1 or dtype != "bf16"):
            raise ValueError("tensor scatter requires uniform BF16 projection shards without an expert invocation")
    elif operation == "reduce_scatterv" and invocation is None:
        raise ValueError("expert scatter requires its MoE invocation")
    row_bytes = prod(row_shape) * DTYPE_BYTES[dtype]
    return tuple(n * row_bytes for n in rows)


def tensor_projection_ports(projection, rank, pool_name, dtype, rows, width, output, copied, zeroed):
    """Identify the physical partial matrix, independent of layer and model names."""
    attrs = projection.attributes
    outputs = (output,)
    if "source_marlin_w8a16" in attrs:
        # Marlin also writes a reduction workspace and the input lock array.
        # Neither is a matrix port eligible for the TP scatter.
        inputs = attrs["symbolic_tensor_inputs"]
        if (attrs["source_marlin_w8a16"] is not True or attrs["weight_dtype"] != "fp8"
                or len(inputs) != 4 or inputs[2:] != attrs["symbolic_parameter_inputs"]
                or output != projection.node_id + ":output"
                or inputs[1] != projection.node_id + ":stream-k-locks"):
            raise ValueError("tensor scatter requires the Marlin matrix output and lock binding")
        outputs = (output, projection.node_id + ":global-reduce", inputs[1])
    if (projection.kind is not OperatorType.LINEAR or projection.variant != "gemm"
            or projection.rank != rank or projection.pool_name != pool_name
            or projection.dtype != dtype or attrs["has_bias"] is not False
            or "output_dtype" in attrs and attrs["output_dtype"] != dtype
            or attrs["symbolic_tensor_outputs"] != outputs
            or projection.shape["b"] != 1 or projection.shape["m"] != rows
            or projection.shape["n"] != width or projection.shape["k"] <= 0):
        raise ValueError("tensor scatter requires each rank's actual partial projection")
    return output, rows, projection.shape["k"], copied, zeroed


def _projection_ports(trace, tensor, writer, pool_name):
    """Bind the actual projection and padding views before their handles expire.

    Storage writers are per allocation. The last writer of a padded matrix
    only covers part of the collective payload, so retain both written ports.
    """
    if writer is None:
        raise ValueError("tensor scatter requires an actual projection producer")
    final = trace._nodes[writer]
    payload = tensor.view
    if final.kind not in (OperatorType.LINEAR, OperatorType.GATHER, OperatorType.ELEMENTWISE):
        raise ValueError("tensor scatter requires a projection or its zero-padded copy")
    if final.kind is OperatorType.LINEAR:
        projection, copied, zeroed = final, None, None
        source = payload
    else:
        # The outer write immediately follows the other write to this fresh
        # allocation. Its data edges also include the source of a prefix copy.
        fill_first = final.kind is OperatorType.GATHER
        prior_kind = OperatorType.ELEMENTWISE if fill_first else OperatorType.GATHER
        prior = next((trace._nodes[e.source] for e in reversed(trace._edges)
            if e.destination == writer and e.kind == "data" and trace._nodes[e.source].kind is prior_kind), None)
        if prior is None:
            raise ValueError("tensor scatter requires both writes to its padded input")
        copy, fill = (final, prior) if fill_first else (prior, final)
        if (copy.variant != "gather" or fill.variant != "elementwise"
                or fill.attributes["operation"] != "fill" or fill.attributes["source_constant"] != 0
                or len(copy.attributes["symbolic_tensor_inputs"]) != 1):
            raise ValueError("tensor scatter requires a projection copy and zero fill")
        copied, = copy.attributes["symbolic_tensor_outputs"]
        zeroed, = fill.attributes["symbolic_tensor_outputs"]
        source_id, = copy.attributes["symbolic_tensor_inputs"]
        source = trace._views[source_id]
        if len(source.shape) != 2 or source.shape[0] >= payload.shape[0]:
            raise ValueError("tensor scatter padding requires a short matrix prefix")
        origin = trace._writers[source.allocation_id]
        if origin is None:
            raise ValueError("tensor scatter padding requires the original projection")
        projection = trace._nodes[origin]
        offset = 0 if fill_first else source.shape[0]
        for name, start, count in ((copied, 0, source.shape[0]), (zeroed, offset, payload.shape[0] - offset)):
            view = trace._views[name]
            if (view.allocation_id != payload.allocation_id or view.dtype != payload.dtype
                    or view.shape != (count, payload.shape[1]) or view.strides_bytes != payload.strides_bytes
                    or view.offset_bytes != payload.offset_bytes + start * payload.strides_bytes[0]):
                raise ValueError("tensor scatter padding writes must cover the real prefix and zero tail")
    if source.dtype != payload.dtype or source.shape[1] != payload.shape[1]:
        raise ValueError("tensor scatter requires an actual output projection matrix")
    return tensor_projection_ports(projection, trace.rank, pool_name, payload.dtype,
        source.shape[0], source.shape[1], source.view_id, copied, zeroed)


_EDGE_TYPE = OperatorEdge
_EDGE_METHODS = tuple((name, method, method.__code__, method.__defaults__)
    for name in ("__init__", "__eq__", "__hash__", "__post_init__", "_validate_fields")
    for method in (getattr(OperatorEdge, name),))


class ForwardCollectiveGroup:
    """Join synchronous virtual TP calls without retaining tensor handles.

    Each rank owns its local graph and storage. Local collective calls
    update that rank's storage writers. Joining maps them to one communication
    node with all producer/consumer dependencies. Rank execution order in
    Python is never a cross-device storage lifetime order. Collective scratch,
    asynchronous retirement and actual provider selection are not inferred.
    """

    def __init__(self, traces, *, namespace, participant_nic_ids=(), ring_order=(), subgroups=(),
                 price_declared_tp_ring=False, mnnvl_fused_allreduce=False):
        if (not isinstance(traces, tuple) or len(traces) < 2
                or any(not isinstance(trace, ForwardTrace) for trace in traces)):
            raise ValueError("collective tracing requires at least two rank traces")
        if len({trace.rank for trace in traces}) != len(traces):
            raise ValueError("collective traces must have unique physical ranks")
        if (any(trace.namespace is None for trace in traces)
                or len({trace.namespace for trace in traces}) != len(traces)):
            raise ValueError("collective traces require distinct rank namespaces")
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("collective group requires a nonempty namespace")
        if (not isinstance(subgroups, tuple) or any(not isinstance(group, ForwardCollectiveGroup)
                or group.subgroups or not set(group.traces) <= set(traces) for group in subgroups)
                or len({group.namespace for group in subgroups}) != len(subgroups)
                or any(group.namespace == namespace for group in subgroups)):
            raise ValueError("collective subgroups must be distinct direct groups over these actual rank traces")
        self.subgroups = subgroups
        self.traces = traces
        self.namespace = namespace
        self.participants = tuple(trace.rank for trace in traces)
        if (not isinstance(participant_nic_ids, tuple)
                or (participant_nic_ids and (len(participant_nic_ids) != len(traces)
                    or any(not isinstance(nic, str) or not nic or nic != nic.strip() for nic in participant_nic_ids)))):
            raise ValueError("collective NIC mapping requires an explicit immutable physical ID per rank")
        self.participant_nic_ids = participant_nic_ids
        if (not isinstance(ring_order, tuple) or ring_order and (
                len(ring_order) != len(self.participants)
                or any(type(rank) is not int for rank in ring_order)
                or set(ring_order) != set(self.participants))):
            raise ValueError("collective ring order must be an immutable permutation of physical participants")
        self.ring_order = self.participants if not ring_order else ring_order
        if type(price_declared_tp_ring) is not bool:
            raise TypeError("TP ring reference selection must be boolean")
        self.price_declared_tp_ring = price_declared_tp_ring
        if type(mnnvl_fused_allreduce) is not bool or (mnnvl_fused_allreduce and len(traces) not in (4, 8)):
            raise ValueError("MNNVL fused all-reduce requires an explicit TP4 or TP8 group")
        self.mnnvl_fused_allreduce = mnnvl_fused_allreduce
        self._explicit_ring_order = bool(ring_order)
        self._sequences = {rank: [] for rank in self.participants}
        self._sequence_ids = {rank: [] for rank in self.participants}
        self._invocation_counts = {rank: {} for rank in self.participants}
        self._contracts = {}
        self._layouts = {}
        self._submissions = {}
        self._recorded_graph = None

    def _physical_collective(self, trace, pool_name, dimension, config):
        """Resolve the actual participants, including idle ranks without token layouts."""
        pool = trace.collective_pool
        logical = pool.logical_rank_for_physical_rank(trace.rank)
        members = pool.physical_rank_group(dimension, logical)
        if dimension == "data" and config.operation == "all_gather":
            from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import v41_engram_data_group
            members = v41_engram_data_group(pool, trace.rank)
        if pool.name != pool_name or members != self.participants:
            raise ValueError("collective disagrees with its physical pool, group or fabric")
        base = pool.collective_for(config.operation)
        resolved = pool.collective_for(config.operation, participants=self.participants)
        if config == base:
            return resolved
        # The V1 tensor scatter shares the TP gather's resource even though
        # its variable-row transport is declared alongside the MoE transfers.
        if (dimension == "tensor" and config.operation == "reduce_scatterv"
                and config == replace(base, resource_id=pool.collective_for("all_gather").resource_id)):
            gather = pool.collective_for("all_gather", participants=self.participants)
            return replace(resolved, resource_id=gather.resource_id)
        raise ValueError("collective disagrees with its physical pool, group or fabric")

    def _trace_tensor_ranks(self, capacities, forward, rank_attributes, *, declarations=None):
        """Run one local source per workspace history within this group only."""
        if self.subgroups or self._contracts or self._recorded_graph is not None:
            raise ValueError("replicated tensor programs require a fresh complete group")
        recorded = {}
        frames = {}
        for lane, (trace, capacity) in enumerate(zip(self.traces, capacities, strict=True)):
            if _BYPASS_REUSE.get() or capacity not in recorded:
                forward(trace, capacity)
                recorded[capacity] = trace
                continue
            source = recorded[capacity]
            if capacity not in frames:
                frames[capacity] = _TensorRankFrame(source, declarations)
            frames[capacity].bind(trace, rank_attributes(lane), declarations)
            self._bind_rank_submissions(source, trace)

    def _bind_rank_submissions(self, source, trace):
        """Restore the same collective order using this participant's own ports."""
        for state in (self._sequences, self._sequence_ids, self._invocation_counts):
            state[trace.rank] = state[source.rank].copy()
        for identifier in self._sequence_ids[trace.rank]:
            local = trace.qualify(identifier)
            if local not in trace._collective_ids or trace.rank in self._submissions[identifier]:
                raise ValueError("replicated rank requires its own collective submission")
            self._submissions[identifier][trace.rank] = local

    def retire_completed_epoch(self, step_id, *, completion_time_s):
        """Retire one physically/native-ACKed distributed source epoch."""
        groups = (self, *self.subgroups)
        if any(group._recorded_graph is not None for group in groups):
            raise ValueError("collective epoch retirement requires open source groups")
        plans = tuple(trace._completed_epoch_plan(step_id, completion_time_s)
            for trace in self.traces)
        completed_by_rank = {
            trace.rank: set(plan["completed"])
            for trace, plan in zip(self.traces, plans, strict=True)
        }
        retained = {}
        for group in groups:
            keep = {}
            for identifier, submissions in group._submissions.items():
                selected = {
                    rank: local_id for rank, local_id in submissions.items()
                    if local_id in completed_by_rank[rank]
                }
                if selected:
                    if set(selected) != set(group.participants):
                        raise ValueError(
                            "collective epoch frontier must retain every participant")
                    if (identifier not in group._contracts
                            or identifier not in group._layouts):
                        raise ValueError(
                            "collective epoch frontier lost its contract or layout")
                    keep[identifier] = selected
            retained[group] = keep
        reports = tuple(trace._apply_completed_epoch(plan)
            for trace, plan in zip(self.traces, plans, strict=True))
        for group in groups:
            keep = retained[group]
            group._contracts = {identifier: group._contracts[identifier]
                for identifier in keep}
            group._layouts = {identifier: group._layouts[identifier]
                for identifier in keep}
            group._submissions = keep
            group._sequences = {rank: [] for rank in group.participants}
            group._sequence_ids = {rank: [] for rank in group.participants}
            group._recorded_graph = None
        return reports

    def call(self, name, tensor, *, pool_name, config, inplace, dim=None, moe_invocation_id=None, output_shape=None,
             implementation=None, residual=None, rmsnorm_weight=None, rmsnorm_epsilon=None, group_dimension="tensor", controls=()):
        """All-reduce (fresh or in-place) or fresh, axis-expanding all-gather.

        Input bytes are per-rank logical bytes, as in PhysicalTransferConfig.
        Layout, dtype, storage mode and call order must agree on every rank.
        Invocation IDs are derived from module calls, not a model DAG table.
        Optional output_shape records the source's dense post-gather view;
        it allocates no additional backing and remains the public output port.
        """
        if self._recorded_graph is not None:
            raise ValueError("a bound collective source program is a closed forward trace")
        if not isinstance(name, str) or not name:
            raise ValueError("symbolic collective requires a nonempty module name")
        if not isinstance(tensor, ForwardTensor) or not any(tensor.trace is trace for trace in self.traces):
            raise ValueError("symbolic collective input belongs to another rank group")
        if not isinstance(config, (CollectiveConfig, SourceCollective)) or type(inplace) is not bool:
            raise TypeError("symbolic collective requires canonical config and explicit storage mode")
        layout = tensor.trace.token_layout
        if tensor.trace.collective_pool is not None:
            config = self._physical_collective(tensor.trace, pool_name, group_dimension, config)
        elif layout is not None and (layout.sequence and (layout.pool.parallel_plan.config.is_tensor_pipeline
                or layout.pool.parallel_plan.config.independent_expert_axis) or layout.ordered_context):
            if (pool_name != layout.pool.name or layout.rank.groups[group_dimension] != self.participants
                    or config != layout.pool.collective_for(config.operation)):
                raise ValueError("SP collective disagrees with its compiled pool, group or fabric")
            config = layout.pool.collective_for(config.operation, participants=self.participants)
        engram = (group_dimension == "data" and config.operation == "all_gather"
            and tensor.trace.collective_pool is not None and not inplace and dim == 0
            and len(tensor.shape) == 3 and (tensor.dtype == "int32" and tensor.shape[1:] == (2, 24)
                or tensor.dtype == "bf16" and tensor.shape[2] == 256))
        if (group_dimension not in ("tensor", "context", "sequence", "decode_context", "data", "expert")
                or group_dimension == "expert" and (not moe_invocation_id or config.operation != "all_reduce")
                or group_dimension in ("context", "sequence", "decode_context") and config.operation != "all_gather"
                or group_dimension == "data" and not engram and (config.operation != "all_reduce"
                    or not inplace or tensor.dtype != "int32" or tensor.shape != (4, len(self.traces)))):
            raise ValueError("source collectives require TP, PCP all-gather or in-place DP batch metadata reduction")
        # Device-independent traces may defer port binding to the deployed
        # pool. PhysicalTransferConfig always requires a complete RoCE map.
        if moe_invocation_id is not None and (not isinstance(moe_invocation_id, str) or not moe_invocation_id
                or config.operation != "all_reduce"):
            raise ValueError("MoE collective requires its explicit invocation and all-reduce")
        if not tensor.is_contiguous:
            raise NotImplementedError("symbolic collective requires a contiguous source input")
        from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import VLLM_MNNVL_LAMPORT, vllm_mnnvl_lamport_payload_supported
        if (implementation is None and self.mnnvl_fused_allreduce and group_dimension == "tensor"
                and config.link == "nvlink" and config.operation == "all_reduce"
                and tensor.dtype == "bf16" and len(tensor.shape) == 2 and tensor.shape[1] == 6144
                and vllm_torch_symm_mem_allreduce_payload_supported(
                    len(self.traces), prod(tensor.shape) * tensor.view.element_bytes)):
            implementation = VLLM_TORCH_SYMM_MEM_ALLREDUCE
        if implementation not in (None, VLLM_MNNVL_LAMPORT,
                "sglang_custom_all_reduce_v2", "sglang_flashinfer_allreduce_residual_rmsnorm",
                VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM, VLLM_TORCH_SYMM_MEM_ALLREDUCE):
            raise ValueError("collective implementation requires its existing source contract")
        mnnvl_fusion = implementation == VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM
        fused_norm = mnnvl_fusion or implementation == "sglang_flashinfer_allreduce_residual_rmsnorm"
        if mnnvl_fusion and (not self.mnnvl_fused_allreduce or group_dimension != "tensor"
                or not vllm_mnnvl_fused_allreduce_rmsnorm_payload_supported(
                    len(self.traces), prod(tensor.shape) * tensor.view.element_bytes)):
            raise ValueError("MNNVL fusion requires its bound TP group and workspace payload")
        if implementation == VLLM_MNNVL_LAMPORT:
            if (group_dimension != "tensor" or config.operation != "all_gather" or config.link != "nvlink"
                    or dim != 0 or output_shape is not None
                    or tensor.dtype != "bf16" or len(tensor.shape) != 2
                    or not vllm_mnnvl_lamport_payload_supported(
                        config.operation, prod(tensor.shape) * tensor.view.element_bytes, len(self.traces))):
                raise ValueError("MNNVL Lamport AG requires the native aligned TP2/TP4 BF16 row shard")
        elif implementation is not None and (config.operation != "all_reduce" or config.link != "nvlink"):
            raise ValueError("custom reduction implementation requires an NVLink all-reduce")
        if fused_norm:
            if (inplace or dim is not None or output_shape is not None or tensor.dtype != "bf16" or len(tensor.shape) != 2
                    or not isinstance(residual, ForwardTensor)
                    or not isinstance(rmsnorm_weight, TensorView if mnnvl_fusion else ForwardTensor)):
                raise ValueError("fused all-reduce/RMSNorm requires BF16 rank2 input, residual and weight")
            tensor.trace._check_tensor(residual)
            if not mnnvl_fusion:
                tensor.trace._check_tensor(rmsnorm_weight)
            weight_contiguous = (rmsnorm_weight.strides_bytes == (tensor.view.element_bytes,)
                if mnnvl_fusion else rmsnorm_weight.is_contiguous)
            if (residual.shape != tensor.shape or residual.dtype != tensor.dtype or not residual.is_contiguous
                    or rmsnorm_weight.shape != (tensor.shape[-1],) or rmsnorm_weight.dtype != tensor.dtype
                    or not weight_contiguous or isinstance(rmsnorm_epsilon, bool)
                    or not isinstance(rmsnorm_epsilon, (int, float)) or not isfinite(rmsnorm_epsilon) or rmsnorm_epsilon <= 0):
                raise ValueError("fused all-reduce/RMSNorm requires matching contiguous source ports and positive epsilon")
        elif residual is not None or rmsnorm_weight is not None or rmsnorm_epsilon is not None:
            raise ValueError("residual/RMSNorm ports require the explicit fused collective implementation")
        # A declared TP payload retains its lane type under every backend.
        # The route determines whether the typed NVLink ring is applicable.
        typed_payload = implementation is None and self.price_declared_tp_ring and group_dimension == "tensor"
        shape = tensor.shape
        if config.operation == "all_reduce":
            if dim is not None:
                raise ValueError("all-reduce has no gather dimension")
        elif config.operation == "all_gather":
            if inplace or type(dim) is not int or not -len(shape) <= dim < len(shape):
                raise ValueError("all-gather requires fresh output and an explicit valid dimension")
            dim %= len(shape)
            shape = tuple(size * len(self.traces) if axis == dim else size
                for axis, size in enumerate(shape))
        else:
            raise NotImplementedError("symbolic TP group supports only all-reduce and all-gather")
        if output_shape is not None and (config.operation != "all_gather"
                or not isinstance(output_shape, tuple) or not output_shape
                or not all(map(_source_dimension, output_shape))
                or prod(output_shape) != prod(shape)):
            raise ValueError("all-gather output reshape must preserve its fresh dense allocation")
        rank = tensor.trace.rank
        sequence = self._sequences[rank]
        counts = self._invocation_counts[rank]
        invocation = counts[name] if name in counts else 0
        identifier = self.namespace + ":" + name + (f":{invocation}" if invocation else "")
        contract = OperatorNode(identifier, OperatorType.COLLECTIVE, pool_name, {},
            dtype=tensor.dtype, rank=self.participants[0], attributes={
                "bytes": prod(tensor.shape) * tensor.view.element_bytes,
                "bytes_semantics": "per_rank_input", "direction": "collective",
                "link": config.link,
                "participants": self.participants, "operation": config.operation,
                **({"collective_group": group_dimension} if group_dimension != "tensor" else {}),
                **({"participant_nic_ids": self.participant_nic_ids}
                   if config.link == "roce" and self.participant_nic_ids else {}),
                "source_rank": None, "destination_rank": None,
                **({"ring_order": self.ring_order} if self._explicit_ring_order else {}),
                "reduction": "sum" if config.operation == "all_reduce" else None,
                "resource_id": config.resource_id,
                "symbolic_collective_storage": "inplace" if inplace else "fresh",
                "symbolic_collective_input_shape": tensor.shape,
                "symbolic_collective_dim": dim,
                **({"symbolic_tp_payload_dtype": tensor.dtype} if typed_payload else {}),
                **({"implementation": implementation} if implementation is not None else {}),
                **({"rmsnorm_epsilon": rmsnorm_epsilon, "symbolic_workspace_complete": False,
                    "symbolic_fused_outputs": ("normalized", "residual"), "symbolic_inputs_mutated": mnnvl_fusion}
                    if fused_norm else {}),
                **({"moe_invocation_id": moe_invocation_id} if moe_invocation_id is not None else {}),
            })
        layout = (tensor.shape, tensor.dtype, shape, output_shape,
            (residual.shape, residual.dtype, rmsnorm_weight.shape, rmsnorm_weight.dtype) if fused_norm else None)
        for other in self._sequences.values():
            if len(other) > len(sequence) and other[len(sequence)] != name:
                raise ValueError("symbolic collective order disagrees across ranks")
        if identifier in self._contracts:
            if contract != self._contracts[identifier] or layout != self._layouts[identifier]:
                raise ValueError("symbolic collective contract/layout disagrees across ranks")
            if rank in self._submissions[identifier]:
                raise ValueError("symbolic collective invocation collides with another module name")
        local = replace(contract, rank=rank)
        trace = tensor.trace
        input_producer = trace._writers[tensor.view.allocation_id]
        external_origin = trace._legacy_dummy_PP_origin(tensor)
        if external_origin is not None and (config.operation != "all_reduce" or inplace or dim is not None
                or implementation is not None or group_dimension != "tensor" or external_origin["role"] != "hidden_states"):
            raise ValueError("legacy dummy external collective input is confined to fresh stage-entry TP all-reduce")
        producer_port = tensor.view if external_origin is not None else None
        if dim == 1 and config.operation == "all_gather" and input_producer in trace._nodes:
            # Graph capture writes the live prefix of Attention.forward's
            # output. The next projection exchanges the whole physical buffer.
            producer = trace._nodes[input_producer]
            attrs = producer.attributes
            if (producer.kind is OperatorType.FLASH_ATTN or producer.kind is OperatorType.ELEMENTWISE
                    and "source_component" in attrs and attrs["source_component"] == "symbolic_ascend_fia_output_copy"):
                outputs = tuple(trace._views[v] for v in attrs["symbolic_tensor_outputs"])
                active = outputs[0]
                if tensor.view.view_id != active.view_id:
                    if (tensor.view.view_id != tensor.view.allocation_id
                            or active.allocation_id != tensor.view.allocation_id
                            or active.offset_bytes != 0 or active.dtype != tensor.dtype
                            or active.strides_bytes != tensor.view.strides_bytes
                            or len(active.shape) != 2 or active.shape[1:] != tensor.shape[1:]
                            or not tensor.is_contiguous):
                        raise ValueError("attention feature gather requires the owning buffer of the live prefix")
                    trace._nodes[input_producer] = producer.with_attributes({**attrs,
                        "symbolic_tensor_output_allocations": tuple(view.allocation_id for view in outputs)})
        if moe_invocation_id is not None and external_origin is None:
            producer = trace._nodes[input_producer] if input_producer is not None else None
            if producer is not None and "symbolic_glm_moe_sp_restore" in producer.attributes:
                proof = producer.attributes["symbolic_glm_moe_sp_restore"]
                if set(proof) != {"logical_rows", "gathered_rows", "tensor_parallel_size"}:
                    raise ValueError("GLM MoE SP restore requires its complete physical prefix geometry")
                rows, padded, lanes = (proof[key] for key in ("logical_rows", "gathered_rows", "tensor_parallel_size"))
                ports = tuple(trace._views[name] for name in producer.attributes["symbolic_tensor_outputs"])
                if (any(type(value) is not int or value <= 0 for value in (rows, padded, lanes))
                        or lanes != len(self.traces) or padded != -(-rows // lanes) * lanes
                        or producer.kind is not OperatorType.COLLECTIVE or producer.attributes["operation"] != "all_gather"
                        or producer.attributes["participants"] != self.participants
                        or len(tensor.shape) != 2 or tensor.shape[0] != rows or tensor.dtype != "bf16"
                        or tensor.view.offset_bytes != 0 or tensor.view.strides_bytes != (2 * tensor.shape[1], 2)
                        or not any(view.allocation_id == tensor.view.allocation_id and view.shape == (padded, tensor.shape[1])
                            and view.offset_bytes == 0 and view.dtype == "bf16" and view.strides_bytes == tensor.view.strides_bytes for view in ports)
                        or producer.attributes["symbolic_collective_input_shape"] != (padded // lanes, tensor.shape[1])):
                    raise ValueError("GLM MoE SP restore must consume the real-row prefix of its actual padded TP gather")
                producer_port = tensor.view
            else:
                producer_port = trace._complete_producer_view(tensor)
        if mnnvl_fusion:
            # vLLM supplies a new normalized output. The source writes the
            # residual sum back into the original allreduce_in storage.
            normalized = trace.call(local, (tensor, residual), shape=tensor.shape, dtype=tensor.dtype,
                writes=(tensor,), controls=controls, parameters=(rmsnorm_weight,))
            result = (normalized, tensor)
        elif fused_norm:
            # SGLang's FlashInfer wrapper allocates both empty_like outputs; it does
            # not mutate/alias x or residual. Workspace remains unbound.
            result = trace.call_outputs(local, (tensor, residual, rmsnorm_weight), controls=controls, outputs=(
                ("normalized", tensor.shape, tensor.dtype), ("residual", residual.shape, residual.dtype)))
        else:
            result = trace.call(local, (tensor,), shape=shape, dtype=tensor.dtype,
                out=tensor if inplace else None, controls=controls)
        local_id = trace.qualify(identifier)
        if producer_port is not None:
            attrs = trace._nodes[local_id].attributes
            trace._nodes[local_id] = trace._nodes[local_id].with_attributes({**attrs,
                "symbolic_tensor_inputs": (producer_port.view_id, *attrs["symbolic_tensor_inputs"][1:])})
        if output_shape is not None:
            result = result.view_as_shape(output_shape)
            trace._nodes[local_id] = trace._nodes[local_id].with_attributes({
                **trace._nodes[local_id].attributes, "symbolic_tensor_outputs": (result.view.view_id,)})
        trace._nodes[local_id] = trace._nodes[local_id].with_attributes({**trace._nodes[local_id].attributes,
            "symbolic_collective_input_producers": (input_producer,),
            **({"symbolic_collective_external_inputs": (external_origin,)} if external_origin is not None else {})})
        if sequence:
            previous_id = self._sequence_ids[rank][-1]
            trace._edges.append(OperatorEdge(trace.qualify(previous_id), local_id, "barrier"))
        trace._collective_ids.add(local_id)
        sequence.append(name)
        self._sequence_ids[rank].append(identifier)
        counts[name] = invocation + 1
        if identifier not in self._contracts:
            self._contracts[identifier] = contract
            self._layouts[identifier] = layout
            self._submissions[identifier] = {}
        self._submissions[identifier][rank] = local_id
        return result

    def call_variable(self, name, trace, tensor, *, pool_name, config, rows_by_rank, row_shape, dtype,
                      moe_invocation_id=None, group_dimension="expert", implementation=None, controls=()):
        """One rank's variable-row gather or sum-scatter submission.

        Empty inputs/outputs have no fake tensor or allocation. Every rank
        still submits the operation, preserving process-group ordering.
        """
        if (self._recorded_graph is not None or trace not in self.traces
                or not isinstance(name, str) or not name
                or not isinstance(config, (CollectiveConfig, SourceCollective))
                or config.operation not in ("all_gatherv", "reduce_scatterv")):
            raise ValueError("variable collective requires its current source rank and canonical operation")
        layout = trace.token_layout
        if trace.collective_pool is not None:
            config = self._physical_collective(trace, pool_name, group_dimension, config)
        elif layout is not None and layout.ordered_context:
            if (pool_name != layout.pool.name or layout.rank.groups[group_dimension] != self.participants
                    or config != layout.pool.collective_for(config.operation)):
                raise ValueError("variable context collective disagrees with the physical group")
            config = layout.pool.collective_for(config.operation, participants=self.participants)
        partitions = variable_collective_partitions(config.operation, group_dimension, self.participants,
            rows_by_rank, row_shape, dtype, moe_invocation_id, symbolic=True)
        if self._explicit_ring_order or self.participant_nic_ids:
            raise ValueError("variable direct-pairwise source does not infer ring/shared-NIC routing")
        if implementation == "vllm_pynccl_ep_hidden_graph" and (
                group_dimension != "expert" or dtype != "bf16" or row_shape != (6144,)):
            raise ValueError("vLLM EP graph service binds only the BF16 expert hidden collective")
        rank, gather = trace.rank, config.operation == "all_gatherv"
        if not gather and controls:
            raise ValueError("variable collective controls are supported on gather submissions")
        local_rows = rows_by_rank[self.participants.index(rank)]
        total_rows = _variable_rows_total(rows_by_rank)
        input_rows, output_rows = (local_rows, total_rows) if gather else (total_rows, local_rows)
        if input_rows:
            if (not isinstance(tensor, ForwardTensor) or tensor.trace is not trace or not tensor.is_contiguous
                    or tensor.shape != (input_rows, *row_shape) or tensor.dtype != dtype):
                raise ValueError("variable collective input disagrees with this participant's exact rows")
            trace._check_tensor(tensor)
        elif tensor is not None:
            raise ValueError("zero-row gather participants must not invent payload storage")
        input_producers = (trace._writers[tensor.view.allocation_id],) if input_rows else ()
        projection_ports = (_projection_ports(trace, tensor, input_producers[0], pool_name)
            if group_dimension == "tensor" else None)
        sequence = self._sequences[rank]
        counts = self._invocation_counts[rank]
        invocation = counts[name] if name in counts else 0
        identifier = self.namespace + ":" + name + (f":{invocation}" if invocation else "")
        for other in self._sequences.values():
            if len(other) > len(sequence) and other[len(sequence)] != name:
                raise ValueError("symbolic collective order disagrees across ranks")
        from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import VLLM_MNNVL_LAMPORT, vllm_mnnvl_lamport_payload_supported
        if implementation not in (None, VLLM_MNNVL_LAMPORT, "vllm_pynccl_ep_hidden_graph"):
            raise ValueError("variable collective implementation requires a source contract")
        if implementation == VLLM_MNNVL_LAMPORT:
            if (group_dimension != "tensor" or config.operation != "reduce_scatterv" or config.link != "nvlink"
                    or dtype != "bf16" or len(row_shape) != 1
                    or len(set(partitions)) != 1
                    or not vllm_mnnvl_lamport_payload_supported(config.operation, sum(partitions), len(partitions))):
                raise ValueError("MNNVL Lamport RS requires the native aligned TP2/TP4 BF16 uniform row shards")
        contract = OperatorNode(identifier, OperatorType.COLLECTIVE, pool_name, {}, dtype=dtype,
            rank=self.participants[0], attributes={
                "bytes": total_rows * prod(row_shape) * DTYPE_BYTES[dtype], "bytes_semantics": "aggregate_input" if gather else "per_rank_input",
                "direction": "collective", "link": config.link,
                "participants": self.participants, "operation": config.operation,
                "source_rank": None, "destination_rank": None,
                "reduction": None if gather else "sum", "resource_id": config.resource_id,
                "partition_bytes": partitions, "collective_group": group_dimension,
                "symbolic_variable_rows": rows_by_rank, "symbolic_variable_row_shape": row_shape,
                **({"implementation": implementation} if implementation is not None else {}),
                **({"moe_invocation_id": moe_invocation_id} if moe_invocation_id is not None else {})})
        layout = (rows_by_rank, row_shape, dtype)
        if identifier in self._contracts and (self._contracts[identifier] != contract
                or self._layouts[identifier] != layout or rank in self._submissions[identifier]):
            raise ValueError("variable collective contract or invocation disagrees across participants")
        local, local_id = replace(contract, rank=rank), trace.qualify(identifier)
        if output_rows:
            if tensor is None:
                result = trace.tensor(identifier + ":output", (output_rows, *row_shape), dtype)
                trace.call(local, (), shape=result.shape, dtype=dtype, out=result, controls=controls)
            else:
                result = trace.call(local, (tensor,), shape=(output_rows, *row_shape), dtype=dtype, controls=controls)
        else:
            # An empty reduce-scatter destination still contributes its full
            # expert result. Record the read and completion without storage.
            if local_id in trace._nodes:
                raise ValueError("variable collective invocation is not fresh")
            trace._nodes[local_id] = local.with_attributes({**local.attributes,
                "symbolic_tensor_inputs": (tensor.view.view_id,), "symbolic_tensor_outputs": ()}, node_id=local_id)
            writer = trace._writers[tensor.view.allocation_id]
            if writer is not None:
                trace._edges.append(OperatorEdge(writer, local_id))
            trace._readers[tensor.view.allocation_id].add(local_id)
            trace._event(f"return:{local_id}")
            result = None
        trace._nodes[local_id] = trace._nodes[local_id].with_attributes({**trace._nodes[local_id].attributes,
            "symbolic_collective_input_producers": input_producers,
            **({"symbolic_projection_ports": (projection_ports,)} if projection_ports is not None else {})})
        if sequence:
            previous_id = self._sequence_ids[rank][-1]
            trace._edges.append(OperatorEdge(trace.qualify(previous_id), local_id, "barrier"))
        trace._collective_ids.add(local_id)
        sequence.append(name)
        self._sequence_ids[rank].append(identifier)
        counts[name] = invocation + 1
        if identifier not in self._contracts:
            self._contracts[identifier], self._layouts[identifier], self._submissions[identifier] = contract, layout, {}
        self._submissions[identifier][rank] = local_id
        return result

    @property
    def operator_order_by_rank(self):
        """Preserve each source program's order with canonical collective IDs."""
        if self._recorded_graph is not None:
            frame = (self._recorded_graph.__dict__["_native_source_frame"]
                if "_native_source_frame" in self._recorded_graph.__dict__ else None)
            if "_eager_occurrence" in vars(self._recorded_graph):
                occurrence = self._recorded_graph._eager_occurrence
                if "_native_source_frame" in vars(occurrence.body):
                    owner = occurrence.body._native_source_frame.owner()
                    if type(owner) is ForwardCollectiveSourceProgram and self._sequences == owner.source._sequences:
                        if "_operator_order_by_rank" not in vars(owner):
                            owner._operator_order_by_rank = owner.source._joined_parts(order_only=True)
                        order = owner._operator_order_by_rank
                        projection = occurrence.projection
                        if projection is not None and "rank_order" in projection:
                            original, qualified = projection["rank_order"]
                            if original is order:
                                return dict(qualified)
                        qualified = {rank: tuple(map(occurrence.nodes.names.__getitem__, names))
                            for rank, names in order.items()}
                        if projection is not None:
                            # Capture segmentation compares the canonical names by
                            # identity. Reuse only this namespace's immutable order.
                            projection["rank_order"] = order, MappingProxyType(qualified)
                            return dict(qualified)
                        return qualified
            if type(frame) is _NativeSourceFrame:
                owner = frame.owner()
                if (type(owner) is ForwardCollectiveSourceProgram
                        and self._sequences == owner.source._sequences
                        and self._submissions == owner.source._submissions):
                    if "_operator_order_by_rank" not in owner.__dict__:
                        owner.__dict__["_operator_order_by_rank"] = owner.source._joined_parts(order_only=True)
                    return owner.__dict__["_operator_order_by_rank"]
        return self._joined_parts(order_only=True)

    def _joined_parts(self, *, order_only=False):
        mapping, joined = {}, {}
        for group in (self, *self.subgroups):
            reference = group._sequences[group.participants[0]]
            if any(sequence != reference for sequence in group._sequences.values()):
                raise ValueError("symbolic collective group has missing rank submissions")
            for identifier, submissions in group._submissions.items():
                if identifier in joined or set(submissions) != set(group.participants):
                    raise ValueError("symbolic collective group has missing or colliding rank submissions")
                inputs, outputs, producers, external_inputs, controls = [], [], [], [], []
                projection_ports = []
                for trace in group.traces:
                    local_id = submissions[trace.rank]
                    if local_id in mapping:
                        raise ValueError("one source call cannot belong to multiple collective groups")
                    mapping[local_id] = identifier
                    local = trace._nodes[local_id]
                    if "symbolic_projection_ports" in local.attributes:
                        projection_ports.extend(local.attributes["symbolic_projection_ports"])
                    if "symbolic_tensor_controls" in local.attributes:
                        controls.extend(local.attributes["symbolic_tensor_controls"])
                    inputs.extend(local.attributes["symbolic_tensor_inputs"])
                    outputs.extend(local.attributes["symbolic_tensor_outputs"])
                    if "symbolic_collective_input_producers" in local.attributes:
                        producers.extend(local.attributes["symbolic_collective_input_producers"])
                        external_inputs.extend(local.attributes["symbolic_collective_external_inputs"]
                            if "symbolic_collective_external_inputs" in local.attributes else
                            (None,) * len(local.attributes["symbolic_collective_input_producers"]))
                joined[identifier] = replace(group._contracts[identifier], attributes={
                    **group._contracts[identifier].attributes,
                    **({"v4_sequence_rows": self.v4_sequence_rows} if "v4_sequence_rows" in vars(self) else {}),
                    "symbolic_tensor_inputs": tuple(inputs), "symbolic_tensor_outputs": tuple(outputs),
                    "symbolic_collective_input_producers": tuple(producers),
                    **({"symbolic_projection_ports": tuple(projection_ports)} if projection_ports else {}),
                    **({"symbolic_tensor_controls": tuple(controls)} if controls else {}),
                    **({"symbolic_collective_external_inputs": tuple(external_inputs)} if any(value is not None for value in external_inputs) else {})})
        for identifier, node in tuple(joined.items()):
            if "symbolic_collective_input_producers" in node.attributes:
                joined[identifier] = node.with_attributes({**node.attributes,
                    "symbolic_collective_input_producers": tuple(mapping[name] if name in mapping else name
                        for name in node.attributes["symbolic_collective_input_producers"])})
        nodes, edges = [], set()
        # For ordinary edges the equality, hash and sort keys are the same
        # three strings. Sort those keys directly, preserving existing runs
        # of ordered dependencies within each rank.
        indexed = None
        if (not order_only and not _BYPASS_REUSE.get() and OperatorEdge is _EDGE_TYPE
                and all(getattr(OperatorEdge, name) is fn and fn.__code__ is code and fn.__defaults__ is defaults
                        for name, fn, code, defaults in _EDGE_METHODS)):
            indexed = {}
        emitted = set()
        check_only = order_only and not _BYPASS_REUSE.get()
        for trace in self.traces:
            if trace._collective_ids - set(mapping):
                raise ValueError("rank trace contains collectives from another group")
            if not order_only:
                for local_id, node in trace._nodes.items():
                    if local_id in mapping:
                        identifier = mapping[local_id]
                        if identifier not in emitted:
                            nodes.append(joined[identifier])
                            emitted.add(identifier)
                    else:
                        nodes.append(node)
            for edge in trace._capture_program_edges():
                source = mapping[edge.source] if edge.source in mapping else edge.source
                destination = mapping[edge.destination] if edge.destination in mapping else edge.destination
                if check_only:
                    OperatorEdge._validate_fields(source, destination, edge.kind)
                    continue
                if type(edge) is OperatorEdge and source is edge.source and destination is edge.destination:
                    # Revalidate the original immutable edge at this boundary.
                    edge.__post_init__()
                    joined_edge = edge
                else:
                    joined_edge = OperatorEdge(source, destination, edge.kind)
                if not order_only:
                    if indexed is not None:
                        if type(source) is str and type(destination) is str and type(joined_edge.kind) is str:
                            indexed.setdefault((source, destination, joined_edge.kind), joined_edge)
                            continue
                        # Keep the original comparison protocol for str subclasses.
                        edges.update(indexed.values())
                        indexed = None
                    edges.add(joined_edge)
        if order_only:
            return {trace.rank: tuple(mapping[name] if name in mapping else name for name in trace._nodes)
                for trace in self.traces}
        # A data edge already enforces the process-group order. Avoid duplicate
        # KernelCall dependencies when ranks contributed both edge kinds.
        if indexed is not None:
            keys = (row for row in indexed
                    if row[2] != "barrier" or (row[0], row[1], "data") not in indexed)
            return tuple(nodes), tuple(map(indexed.__getitem__, sorted(keys)))
        present = (edge for edge in edges if edge.kind != "barrier"
            or OperatorEdge(edge.source, edge.destination) not in edges)
        return tuple(nodes), tuple(sorted(present, key=operator.attrgetter("source", "destination", "kind")))

    @property
    def graph(self):
        if self._recorded_graph is not None:
            return self._recorded_graph
        graph = StepOperatorGraph(*self._joined_parts())
        graph.topological_order()
        return graph

    def _bind_rank_parameters(self, local_graphs, updates, reductions):
        """Bind current local and joined ports on a sealed storage layout."""
        # In a PP deployment only ranks in the owning stage submit a reduction.
        # Keep missing ports explicit so bind_rank_parameters checks participants.
        pipeline = type(self) is ForwardPipelineGroup
        if pipeline and reductions:
            ports = {name: group._submissions[name] for group in self.collective_groups
                     for name in reductions if name in group._contracts}
            collectives = tuple((name, tuple(ports[name].get(trace.rank)
                for trace in self.traces), invocation) for name, invocation in reductions.items())
        else:
            collectives = tuple((name, tuple(self._submissions[name][trace.rank]
                for trace in self.traces), invocation) for name, invocation in reductions.items())
        graph, locals_ = self.graph.bind_rank_parameters(local_graphs, updates, collectives=collectives)
        result = copy(self)
        traces = tuple(copy(trace) for trace in self.traces)
        if type(self) is ForwardPipelineGroup:
            result._bind_stage_traces(traces)
        else:
            result.traces = traces
        for trace, local in zip(traces, locals_, strict=True):
            trace._nodes = local.nodes_by_id
            trace._recorded_graph = (trace._nodes, local)
        if reductions:
            for group in (result.collective_groups if pipeline else (result,)):
                group._contracts = dict(group._contracts)
                for name in reductions.keys() & group._contracts.keys():
                    group._contracts[name] = group._contracts[name].with_updates(
                        {}, {"moe_invocation_id": reductions[name]})
        result._recorded_graph = graph
        return result

    def persistent_row_binding(self, local_graphs, allocation_ids):
        """Prepare whole persistent matrices for a variable leading dimension.

        A recording with an alias or slice needs the full view binder.
        Check that other allocations and activation lifetimes are independent.
        """
        if type(self) not in (ForwardCollectiveGroup, ForwardPipelineGroup) or self._recorded_graph is None:
            return None
        local_graphs = tuple(local_graphs)
        records = []
        for trace, graph, names in zip(self.traces, local_graphs, allocation_ids, strict=True):
            if (type(trace) is not ForwardTrace or type(trace._allocations) is not MappingProxyType
                    or type(trace._views) is not MappingProxyType or type(trace._events) is not tuple
                    or type(trace._persistent_ids) is not frozenset or trace._recorded_graph is None
                    or trace._recorded_graph[0] is not trace._nodes or trace._recorded_graph[1] is not graph):
                return None
            names = tuple(names)
            dynamic = frozenset(names)
            views = trace._views.copy()
            backings = (views.view_backings() if type(views) is _ModuleFrameStorage else
                ((name, view.allocation_id) for name, view in views.items()))
            if (not names or len(dynamic) != len(names) or not dynamic.issubset(trace._persistent_ids)
                    or any(backing in dynamic and key != backing for key, backing in backings)):
                return None
            for name in names:
                view = trace._views[name]
                if (view.allocation_id != name or view.view_id != name or view.offset_bytes
                        or trace._allocations[name].allocation_id != name
                        or len(view.shape) != 2 or view.strides_bytes != (
                            view.shape[1] * view.element_bytes, view.element_bytes)
                        or trace._allocations[name].size_bytes != prod(view.shape) * view.element_bytes):
                    return None
            activations = None if _rank_activation_table(trace) is not None else trace.activation_allocations
            records.append((trace, names, activations))
        return _PersistentRowBinding(self, local_graphs, tuple(records))


class _PersistentRowBinding:
    """Run-local graph and current storage for a recorded collective."""

    def __init__(self, source, local_graphs, records):
        self.source = source
        self.local_graphs = local_graphs
        self.records = records
        self.storage = None

    def _resize(self, rows, alternate):
        if type(rows) is not int or rows < 1:
            raise ValueError("persistent storage requires a positive number of rows")
        if alternate is not None and (type(alternate[0]) is not frozenset
                or type(alternate[1]) is not int or alternate[1] <= 0):
            raise ValueError("alternate cache extent requires named backings and positive rows")
        key = rows, alternate
        if self.storage is not None and self.storage[0] == key:
            return self.storage[1]
        storage = []
        for trace, names, _ in self.records:
            allocations, views = trace._allocations.copy(), trace._views.copy()
            for name in names:
                view = views[name]
                size = alternate[1] if alternate is not None and name in alternate[0] else rows
                if view.shape[0] != size:
                    shape = (size, view.shape[1])
                    allocations[name] = replace(allocations[name], size_bytes=size * shape[1] * view.element_bytes)
                    views[name] = ForwardTrace._dense_view(name, shape, view.dtype)
            storage.append((allocations, MappingProxyType(views)))
        self.storage = key, tuple(storage)
        return self.storage[1]

    def bind(self, updates, rows, *, reductions, alternate=None):
        storage = self._resize(rows, alternate)
        result = self.source._bind_rank_parameters(self.local_graphs, updates, reductions)
        for (_, _, activations), trace, arenas in zip(self.records, result.traces, storage, strict=True):
            _seal_rank_allocations(trace, arenas[0])
            trace._views = arenas[1]
            if activations is not None:
                trace._closed_storage_inputs = (trace._allocations, trace._persistent_ids, trace._events, activations)
        return result


def recorded_source_graph(source):
    """Inspect existing source bindings without joining a cold graph.

    Only recorded frames can carry a binding. A fresh trace still builds
    and validates its complete graph after launch and attention rewrites.
    Wrappers own their extra work and do not inherit a model receipt.
    """
    if not isinstance(source, (ForwardTrace, ForwardCollectiveGroup, ForwardActivationGroup)) or source._recorded_graph is None:
        return None
    return source.graph


class ForwardActivationSourceProgram(ForwardSourceProgram):
    """Two pools sharing one physical graph, with separate rank storage."""

    def __init__(self, source, graph, ranks, collectives):
        if (type(source) is not ForwardActivationGroup or type(graph) is not StepOperatorGraph
                or tuple(rank.source for rank in ranks) != source.traces
                or any(rank.graph is not graph for rank in ranks)):
            raise ValueError("activation program lost a physical rank or its joined graph")
        self.source, self.graph = source, graph
        self.rank_programs = ranks
        self.collective_attribute_bindings = ()
        self.collective_geometry_bindings = tuple((name, name) for name in collectives)


def _collective_geometry_fields(node):
    fields = ("bytes", "symbolic_collective_input_shape")
    if "symbolic_variable_rows" in node.attributes:
        fields = ("bytes", "symbolic_variable_rows", "partition_bytes", "bytes_semantics")
    return (*fields, "moe_invocation_id") if "moe_invocation_id" in node.attributes else fields


class ForwardCollectiveSourceProgram(ForwardSourceProgram):
    """Replay a complete source group with original submissions and local storage.

    Full collective contracts/layouts/submissions come from the complete source,
    never from extrapolating prefix payloads. The complete rank prefix checks
    current static contracts and supplies only current attention/KV parameters.
    """

    def __init__(self, source, prefix, *, node_bindings, allocation_bindings, collective_attribute_bindings=(),
                 transient_allocation_bindings=(), view_bindings=(), capture_bindings=(), collective_geometry_bindings=(),
                 geometry_rebind=False, stage_subgraph=False):
        if not isinstance(source, ForwardCollectiveGroup) or not isinstance(prefix, ForwardCollectiveGroup):
            raise TypeError("collective source program requires actual source/prefix groups")
        source_parts = source._joined_parts()
        if prefix is not source:
            prefix._joined_parts()
        def group_signature(group):
            return (group.namespace, group.participants, group.participant_nic_ids,
                group.ring_order, group._explicit_ring_order,
                tuple((member.namespace, member.participants, member.participant_nic_ids,
                    member.ring_order, member._explicit_ring_order) for member in group.subgroups))
        if group_signature(source) != group_signature(prefix):
            raise ValueError("collective source programs require matching explicit rank groups")
        self.collective_geometry_bindings = tuple(collective_geometry_bindings)
        for target, origin in self.collective_geometry_bindings:
            same_port = source is prefix and target is origin and type(target) is str
            if (not self._collective_geometry_matches(source, target)
                    or not same_port and not self._collective_geometry_matches(prefix, origin)):
                raise ValueError("initial collective geometry must be actual matching source facts")
            source_member, prefix_member = self._collective_owner(source, target), self._collective_owner(prefix, origin)
            actual = prefix_member._contracts[origin]
            expected = replace(source_member._contracts[target], node_id=actual.node_id)
            if geometry_rebind:
                expected = expected.with_updates({}, {"bytes": actual.attributes["bytes"]})
            if expected != actual or not geometry_rebind and source_member._layouts[target] != prefix_member._layouts[origin]:
                raise ValueError("initial collective geometry must be actual matching source facts")
        self.collective_attribute_bindings = tuple(collective_attribute_bindings)
        targets = tuple(binding[0] for binding in self.collective_attribute_bindings)
        if len(targets) != len(set(targets)):
            raise ValueError("collective attribute binding targets must be unique")
        local_bindings = []
        ignored = {}
        prefix_by_rank = {trace.rank: trace for trace in prefix.traces}
        for target, origin, attributes in self.collective_attribute_bindings:
            source_member = self._collective_owner(source, target)
            prefix_member = self._collective_owner(prefix, origin)
            if (source_member is None or prefix_member is None
                    or attributes != ("moe_invocation_id",)):
                raise ValueError("collective binding requires declared MoE invocation identity only")
            for name in attributes:
                if (name not in source_member._contracts[target].attributes or name not in prefix_member._contracts[origin].attributes
                        or source_member._contracts[target].attributes[name] != prefix_member._contracts[origin].attributes[name]
                        or type(prefix_member._contracts[origin].attributes[name]) is not str
                        or not prefix_member._contracts[origin].attributes[name]):
                    raise ValueError("initial collective attribute binding disagrees with complete source")
            ignored[origin] = attributes
            for trace in source_member.traces:
                current = prefix_by_rank[trace.rank]
                source_id, prefix_id = source_member._submissions[target][trace.rank], prefix_member._submissions[origin][current.rank]
                if any(trace._nodes[source_id].attributes[name] != source_member._contracts[target].attributes[name]
                        or current._nodes[prefix_id].attributes[name] != prefix_member._contracts[origin].attributes[name]
                        for name in attributes):
                    raise ValueError("collective local and joined invocation identities disagree")
                local_bindings.append((source_id, prefix_id, (), attributes))
        for target, origin in self.collective_geometry_bindings:
            source_member, prefix_member = self._collective_owner(source, target), self._collective_owner(prefix, origin)
            geometry_attributes = _collective_geometry_fields(prefix_member._contracts[origin])
            if origin in ignored and ignored[origin] != geometry_attributes:
                raise ValueError("collective geometry cannot overlap annotation bindings")
            ignored[origin] = geometry_attributes
            for trace in source_member.traces:
                current = prefix_by_rank[trace.rank]
                local_bindings.append((source_member._submissions[target][trace.rank],
                    prefix_member._submissions[origin][current.rank], (), geometry_attributes))
        self.ignored_collective_attributes = ignored
        self.prefix_collective_contracts = {
            identifier: self._collective_signature(node, ignored[identifier] if identifier in ignored else ())
            for member in (prefix, *prefix.subgroups) for identifier, node in member._contracts.items()}
        # Partition writes once by actual table ownership. In particular,
        # never rescan a large TP group for each view of every other rank.
        def partition(field, *sets):
            owners = {}
            for index, trace in enumerate(source.traces):
                for name in getattr(trace, field):
                    owners[name] = index if name not in owners else None
            assigned = set()
            for bindings in sets:
                parts = tuple([] for _ in source.traces)
                for binding in bindings:
                    target, origin = binding[:2]
                    if target in assigned:
                        raise ValueError("collective source program binding targets must be unique")
                    assigned.add(target)
                    if (target not in owners or owners[target] is None
                            or origin not in getattr(prefix.traces[owners[target]], field)):
                        raise ValueError("collective source program binding must belong to exactly one matching source/prefix rank")
                    parts[owners[target]].append(binding)
                yield parts

        instructions, = partition("_nodes", (*node_bindings, *local_bindings))
        persistent, temporary = partition("_allocations", allocation_bindings, transient_allocation_bindings)
        aliases, = partition("_views", view_bindings)
        # The same constructor already joined and validated this source.
        # Reuse only that local result; do not cache/close either public group.
        if source._recorded_graph is None:
            graph_nodes, graph_edges = source_parts
            graph_edges = _stage_subgraph_edges(graph_edges, (node.node_id for node in graph_nodes), stage_subgraph)
            graph = StepOperatorGraph(graph_nodes, graph_edges)
            graph.topological_order()
        else:
            graph = source.graph
        self.source, self.prefix, self.graph = source, prefix, graph
        self.rank_programs = tuple(ForwardSourceProgram(trace, current,
            node_bindings=instructions[i], allocation_bindings=persistent[i],
            collective_groups=(source, prefix),
            # In a joined expert pipeline, receives depend on another
            # stage's sends. The joined DAG owns those physical edges.
            activation_graph=graph if trace is current and (trace._sequence_ports is not None
                or geometry_rebind and stage_subgraph is False and trace._transport_event_positions) else None,
            transient_allocation_bindings=temporary[i], view_bindings=aliases[i],
            capture_bindings=capture_bindings, geometry_rebind=geometry_rebind,
            stage_subgraph=stage_subgraph)
            for i, (trace, current) in enumerate(zip(source.traces, prefix.traces, strict=True)))

    @staticmethod
    def _collective_owner(group, identifier):
        for member in (group, *group.subgroups):
            if identifier in member._contracts:
                return member
        return None

    @staticmethod
    def _collective_signature(node, ignored):
        return (node.node_id, node.kind, node.pool_name, node.shape, node.dtype, node.variant, node.rank,
            {name: value for name, value in node.attributes.items() if name not in ignored})

    @staticmethod
    def _collective_geometry_matches(group, identifier):
        """Validate actual typed ports, including the all-reduce alias contract."""
        owner = ForwardCollectiveSourceProgram._collective_owner(group, identifier)
        if owner is None:
            return False
        contract, layout = owner._contracts[identifier], owner._layouts[identifier]
        operation = contract.attributes["operation"]
        if operation in ("all_gatherv", "reduce_scatterv"):
            if len(layout) != 3:
                return False
            rows_by_rank, row_shape, dtype = layout
            if (dtype not in DTYPE_BYTES or not isinstance(row_shape, tuple) or not row_shape
                    or any(type(size) is not int or size <= 0 for size in row_shape)
                    or not isinstance(rows_by_rank, tuple) or len(rows_by_rank) != len(owner.participants)
                    or not all(type(rows) is _SourceAxis or type(rows) is int and rows >= 0
                        for rows in rows_by_rank)):
                return False
            total = _variable_rows_total(rows_by_rank)
            if type(total) is int and total <= 0:
                return False
            gather = operation == "all_gatherv"
            width = prod(row_shape) * DTYPE_BYTES[dtype]
            partitions = tuple(rows * width for rows in rows_by_rank)
            attributes = contract.attributes
            if (contract.dtype != dtype or attributes["participants"] != owner.participants
                    or attributes["symbolic_variable_rows"] != rows_by_rank
                    or attributes["symbolic_variable_row_shape"] != row_shape
                    or attributes["partition_bytes"] != partitions
                    or attributes["bytes"] != total * width
                    or attributes["bytes_semantics"] != ("aggregate_input" if gather else "per_rank_input")
                    or attributes["collective_group"] not in ("expert", "data", "data_context", "context", "tensor")):
                return False
            for trace in owner.traces:
                local = trace._nodes[owner._submissions[identifier][trace.rank]]
                if local.rank != trace.rank or local.dtype != dtype or any(
                        local.attributes[field] != attributes[field] for field in (
                        "operation", "participants", "bytes", "symbolic_variable_rows", "symbolic_variable_row_shape",
                        "partition_bytes", "bytes_semantics")):
                    return False
                local_rows = rows_by_rank[owner.participants.index(trace.rank)]
                input_rows, output_rows = (local_rows, total) if gather else (total, local_rows)
                inputs = local.attributes["symbolic_tensor_inputs"]
                outputs = local.attributes["symbolic_tensor_outputs"]
                if len(inputs) != int(bool(input_rows)) or len(outputs) != int(bool(output_rows)):
                    return False
                if inputs:
                    actual_input = trace._views[inputs[0]]
                    if (actual_input.shape, actual_input.dtype) != ((input_rows, *row_shape), dtype):
                        return False
                if outputs:
                    actual_output = trace._views[outputs[0]]
                    if (actual_output.shape, actual_output.dtype) != ((output_rows, *row_shape), dtype):
                        return False
            return True
        storage = contract.attributes["symbolic_collective_storage"]
        axis = contract.attributes["symbolic_collective_dim"]
        if (operation not in ("all_gather", "all_reduce")
                or storage not in (("fresh", "inplace") if operation == "all_reduce" else ("fresh",))
                or (operation == "all_gather" and (type(axis) is not int or not 0 <= axis < len(layout[0])))
                or (operation == "all_reduce" and axis is not None)
                or layout[4] is not None):
            return False
        value = contract.attributes["bytes"]
        if (not _source_dimension(value)
                or not all(map(_source_dimension, layout[0]))
                or contract.attributes["symbolic_collective_input_shape"] != layout[0]
                or value != prod(layout[0]) * DTYPE_BYTES[layout[1]]
                or layout[2] != tuple(n * len(owner.participants) if i == axis else n
                    for i, n in enumerate(layout[0]))):
            return False
        output_shape = layout[2] if layout[3] is None else layout[3]
        if (not all(map(_source_dimension, output_shape))
                or prod(output_shape) != prod(layout[2])
                or (storage == "inplace" and layout[3] is not None)):
            return False
        for trace in owner.traces:
            local = trace._nodes[owner._submissions[identifier][trace.rank]]
            if any(local.attributes[field] != contract.attributes[field] for field in (
                    "operation", "symbolic_collective_storage", "symbolic_collective_dim",
                    *_collective_geometry_fields(contract))):
                return False
            inputs, outputs = local.attributes["symbolic_tensor_inputs"], local.attributes["symbolic_tensor_outputs"]
            if len(inputs) != 1 or len(outputs) != 1:
                return False
            actual_input, actual_output = trace._views[inputs[0]], trace._views[outputs[0]]
            if (actual_input.shape, actual_input.dtype, actual_output.shape, actual_output.dtype, local.dtype) != (
                    layout[0], layout[1], output_shape, layout[1], layout[1]):
                return False
            if storage == "inplace":
                if inputs != outputs:
                    return False
            elif actual_input.allocation_id == actual_output.allocation_id:
                return False
            for view in (actual_input, actual_output):
                stride = view.element_bytes
                for size, actual in zip(reversed(view.shape), reversed(view.strides_bytes), strict=True):
                    if size != 1 and actual != stride:
                        return False
                    stride *= size
        return True

    def bind(self, prefix):
        if not isinstance(prefix, ForwardCollectiveGroup):
            raise TypeError("collective source binding requires its actual rank group prefix")
        native_frame = _native_source_scope(self, prefix)
        # Validate the same submissions without constructing a temporary
        # joined DAG that binding discards. Full signatures and rank-prefix
        # contracts are still checked below before rebinding the actual graph.
        reference = prefix._sequences[prefix.participants[0]]
        if any(sequence != reference for sequence in prefix._sequences.values()):
            raise ValueError("symbolic collective group has missing rank submissions")
        local_ids = set()
        for identifier, submissions in prefix._submissions.items():
            if set(submissions) != set(prefix.participants):
                raise ValueError("symbolic collective group has missing rank submissions")
            for trace in prefix.traces:
                local_id = submissions[trace.rank]
                local = trace._nodes[local_id]
                # Preserve the original required-port and iterable boundaries.
                tuple(local.attributes["symbolic_tensor_inputs"])
                tuple(local.attributes["symbolic_tensor_outputs"])
                local_ids.add(local_id)
        for trace in prefix.traces:
            if trace._collective_ids - local_ids:
                raise ValueError("rank trace contains collectives from another group")
        if any(getattr(prefix, name) != getattr(self.prefix, name) for name in (
                "namespace", "participants", "participant_nic_ids", "ring_order", "_explicit_ring_order",
                "_sequences", "_submissions")):
            return None
        geometry_origins = {origin for _, origin in self.collective_geometry_bindings}
        if set(prefix._layouts) != set(self.prefix._layouts):
            return None
        for name, layout in prefix._layouts.items():
            old = self.prefix._layouts[name]
            if name not in geometry_origins:
                if layout != old:
                    return None
            elif (len(layout) != len(old) or tuple(layout[index] for index in (1, 3, 4)) != tuple(old[index] for index in (1, 3, 4))):
                return None
        contracts = {identifier: self._collective_signature(node,
            self.ignored_collective_attributes[identifier] if identifier in self.ignored_collective_attributes else ())
            for identifier, node in prefix._contracts.items()}
        if contracts != self.prefix_collective_contracts:
            return None
        for target, origin, attributes in self.collective_attribute_bindings:
            for name in attributes:
                if name not in prefix._contracts[origin].attributes:
                    return None
                value = prefix._contracts[origin].attributes[name]
                if type(value) is not str or not value or any(
                        name not in trace._nodes[prefix._submissions[origin][trace.rank]].attributes
                        or trace._nodes[prefix._submissions[origin][trace.rank]].attributes[name] != value
                        for trace in prefix.traces):
                    return None
        for _, origin in self.collective_geometry_bindings:
            if not self._collective_geometry_matches(prefix, origin):
                return None
        traces = tuple(program.bind(trace, native_frame=native_frame) for program, trace in zip(self.rank_programs, prefix.traces, strict=True))
        if any(trace is None for trace in traces):
            return None
        result = copy(self.source)
        result.traces = traces
        if native_frame:
            result._layouts = dict(self.source._layouts)
            updates = {}
            for target, origin, attributes in self.collective_attribute_bindings:
                updates[target] = ({}, {name: prefix._contracts[origin].attributes[name] for name in attributes})
            for target, origin in self.collective_geometry_bindings:
                changes = {name: prefix._contracts[origin].attributes[name]
                    for name in _collective_geometry_fields(prefix._contracts[origin])}
                updates[target] = ({}, changes)
                result._layouts[target] = prefix._layouts[origin]
            result._contracts = _SourceFrameNodes(MappingProxyType(dict(self.source._contracts)),updates)
            joined = _SourceFrameNodes(MappingProxyType({target:self.graph.node(target) for target in updates}),updates)
        else:
            result._contracts = dict(self.source._contracts)
            result._layouts = dict(self.source._layouts)
            joined = {}
            for target, origin, attributes in self.collective_attribute_bindings:
                changes = {name: prefix._contracts[origin].attributes[name] for name in attributes}
                contract = result._contracts[target]
                result._contracts[target] = contract.with_updates({}, changes)
                original = self.graph.node(target)
                joined[target] = original.with_updates({}, changes)
            for target, origin in self.collective_geometry_bindings:
                contract = result._contracts[target]
                changes = {name: prefix._contracts[origin].attributes[name]
                    for name in _collective_geometry_fields(prefix._contracts[origin])}
                result._contracts[target] = contract.with_updates({}, changes)
                result._layouts[target] = prefix._layouts[origin]
                original = self.graph.node(target)
                joined[target] = original.with_updates({}, changes)
        # Every collective node, full submission and edge is retained from the
        # original complete group. Only current per-rank compute nodes change.
        if native_frame:
            result._recorded_graph = _issue_source_frame(self, result, joined)
        else:
            local = {name: node for trace in traces for name, node in trace._nodes.items()
                if name not in trace._collective_ids}
            result._recorded_graph = self.graph.with_nodes(
                local[node.node_id] if node.node_id in local else joined[node.node_id] if node.node_id in joined else node
                for node in self.graph.nodes)
            if type(self) is ForwardCollectiveSourceProgram:
                graph = result._recorded_graph
                if type(graph) is StepOperatorGraph:
                    object.__setattr__(graph, "_ep_source_binding", _EPSourceBinding(self, graph, result.traces))
        return result


class _EPSourceBinding:
    """Immutable receipt from one actual complete source-program bind."""

    __slots__ = ("program_reference", "graph_reference", "nodes", "edges", "token_domains", "node_layout")

    def __init__(self, program, graph, traces):
        if type(program) is not ForwardCollectiveSourceProgram or type(graph) is not StepOperatorGraph:
            raise TypeError("source receipt requires canonical source program and graph")
        object.__setattr__(self, "program_reference", weakref.ref(program))
        object.__setattr__(self, "graph_reference", weakref.ref(graph))
        object.__setattr__(self, "nodes", graph.nodes)
        object.__setattr__(self, "edges", graph.edges)
        object.__setattr__(self, "node_layout", _lineage_source_node_layout(program, graph))
        domains = []
        for trace in traces:
            if type(trace) is not ForwardTrace or type(trace.rank) is not int:
                domains = None
                break
            captures = trace.source_captures
            if len(captures) != 1:
                domains = None
                break
            capture = captures[0]
            if ("logical_tokens" not in capture or "model_input_tokens" not in capture
                    or type(capture["logical_tokens"]) is not int
                    or type(capture["model_input_tokens"]) is not int):
                domains = None
                break
            domains.append((trace.rank, capture["logical_tokens"], capture["model_input_tokens"]))
        object.__setattr__(self, "token_domains", None if domains is None else tuple(domains))

    def __setattr__(self, name, value):
        raise TypeError("source EP receipt is immutable")


def _ep_source_owner(graph, *, check_source=True):
    """Return the actual binding owner while its exact source receipt holds."""
    if type(graph) is not StepOperatorGraph or "_ep_source_binding" not in graph.__dict__:
        return None
    receipt = graph.__dict__["_ep_source_binding"]
    if type(receipt) is _NativeSourceFrame:
        return receipt.owner(check_source=check_source)
    if (type(receipt) is not _EPSourceBinding or receipt.graph_reference() is not graph
            or receipt.nodes is not graph.nodes or receipt.edges is not graph.edges):
        return None
    owner = receipt.program_reference()
    if type(owner) is not ForwardCollectiveSourceProgram:
        return None
    if check_source:
        from . import traced_models as source
        if not source._DENSE_METADATA_SOURCE_CONTRACT.unchanged():
            return None
    return owner


def _ep_source_token_domains(graph):
    """Return native capture pairs copied by the actual source issuer."""
    if _ep_source_owner(graph, check_source=False) is None:
        return None
    return graph.__dict__["_ep_source_binding"].token_domains


_SOURCE_LINEAGE_RECIPES = weakref.WeakKeyDictionary()


def _lineage_binding_recipe(program):
    if (type(program) not in (ForwardSourceProgram, ForwardCollectiveSourceProgram, ForwardActivationSourceProgram, ForwardPipelineSourceProgram) or type(program.graph) is not StepOperatorGraph
            or type(program.rank_programs) is not tuple):
        return None
    if any(type(rank) is not ForwardSourceProgram for rank in program.rank_programs):return None
    if any(type(node) not in (OperatorNode, _OperatorSite) or type(node.node_id) is not str for node in program.graph.nodes):return None
    declarations = (tuple(rank.node_bindings for rank in program.rank_programs),
        program.collective_attribute_bindings, program.collective_geometry_bindings)
    if program in _SOURCE_LINEAGE_RECIPES:
        graph_reference, previous, bindings = _SOURCE_LINEAGE_RECIPES[program]
        if graph_reference() is program.graph and len(declarations[0]) == len(previous[0]) and all(current is old
                for current, old in zip(declarations[0], previous[0], strict=True)) and all(
                    current is old for current, old in zip(declarations[1:], previous[1:], strict=True)):
            return bindings
    targets = {node.node_id for node in program.graph.nodes}
    writes = {}
    def write(target, origin, shapes, attrs):
        if (type(target) is not str or type(shapes) is not tuple or type(attrs) is not tuple
                or any(type(name) is not str for name in (*shapes, *attrs)) or target not in targets):
            return False
        if target in writes:
            return False
        writes[target] = (origin, shapes, attrs)
        return True
    for index, rank in enumerate(program.rank_programs):
        if type(rank) is not ForwardSourceProgram or type(rank.node_bindings) is not tuple:
            return None
        for binding in rank.node_bindings:
            if type(binding) is not tuple or len(binding) != 4:
                return None
            target, origin, shapes, attrs = binding
            if type(origin) is not str:
                return None
            if target not in targets:
                if target not in rank.source._collective_ids:
                    return None
                continue
            if not write(target, (index, origin), shapes, attrs):return None
    for binding in program.collective_attribute_bindings:
        if type(binding) is not tuple or len(binding) != 3:return None
        target, origin, attrs = binding
        if type(origin) is not str or not write(target, ("collective", origin), (), attrs):return None
    for binding in program.collective_geometry_bindings:
        if type(binding) is not tuple or len(binding) != 2:return None
        target, origin = binding
        if type(origin) is not str or not write(target, ("collective", origin), (),
                _collective_geometry_fields(program.graph.node(target))):return None
    bindings = tuple((node.node_id, *writes[node.node_id]) for node in program.graph.nodes if node.node_id in writes)
    _SOURCE_LINEAGE_RECIPES[program] = (weakref.ref(program.graph), declarations, bindings)
    return bindings


def _lineage_source_node_layout(program, graph):
    # Receipt payload is an untrusted recipe descriptor. Only the accessor
    # below establishes the actual-node facts from owner-issued lineage.
    bindings = _lineage_binding_recipe(program)
    template = program.graph
    if (bindings is None or len(template.nodes) != len(graph.nodes)
            or template.edges is not graph.edges):return None
    return weakref.ref(template), template.nodes, bindings


def _source_bound_node_layout(graph):
    if "_native_source_frame" in graph.__dict__:
        frame = graph.__dict__["_native_source_frame"]
        if type(frame) is _NativeSourceFrame and frame.owner() is not None:
            return frame.layout
        return None
    if _ep_source_owner(graph) is None or not _node_update_source_unchanged():
        return None
    receipt = graph.__dict__["_ep_source_binding"]
    layout = receipt.node_layout
    if layout is None:
        return None
    template = layout[0]()
    if (type(template) is not StepOperatorGraph or template.nodes is not layout[1]
            or template.edges is not graph.edges or template.block_repeats is not graph.block_repeats):
        return None
    # Recheck intrinsic seals, including parent/actual shape+attribute refs;
    # no mutable prefix validator or program-history audit is involved.
    bound = {target: (origin, shapes, attrs) for target, origin, shapes, attrs in layout[2]}
    referents = {}
    for base, actual in zip(template.nodes, graph.nodes, strict=True):
        if base.node_id not in bound:
            if actual is not base:return None
        else:
            updates = _operator_node_field_updates_read(actual)
            origin, shapes, attrs = bound[base.node_id]
            if updates is None or updates[0] is not base or updates[1] != shapes or updates[2] != attrs:return None
            for mapping, fields, kind in ((actual.shape, shapes, "shape"), (actual.attributes, attrs, "attributes")):
                for name in fields:
                    key = (origin, kind, name)
                    value = mapping[name]
                    if key in referents:
                        if referents[key] is not value:return None
                    else:referents[key] = value
    return layout


def _native_transfer_owner(graph):
    """Use only an unobserved, version-checked model with fixed edges."""
    if _BYPASS_REUSE.get():
        return None
    owner = _versioned_frame_owner(graph)
    if owner is None or "_frontier" not in vars(owner):
        return None
    frame = graph._native_source_frame
    if ("edges" in frame.exported_topology or type(graph._nodes_by_id) is not _SourceFrameLookup
            or graph._nodes_by_id.frame is not frame or owner.graph.edges is not vars(graph)["edges"]
            or frame.workload_contract[1] is not owner.graph.edges
            or graph.topological_order() is not owner.graph.topological_order()
            or graph._predecessors_by_id is not owner.graph._predecessors_by_id):
        return None
    return owner


def _terminal_body_nodes(model):
    if "_native_source_frame" in vars(model):
        return model._native_source_frame.nodes
    return model.node_binding


def _private_row_transfer_owner(graph):
    """Only a verified, model-only rank program owns a fixed transfer frontier."""
    if "_eager_occurrence" not in vars(graph):
        return None
    from .traced_models import _private_decode_program
    owner = _private_decode_program(graph)
    if (owner is not None and "_frontier" in vars(owner)
            and owner._model_only_nodes is owner.execution_contract[0]):
        return owner
    return None


class ForwardKVCacheGroup:
    """Join an executed virtual forward with externally owned KV DMA effects.

    KVCacheTierManager owns the persistent Host/HBM pages and their retirement.
    These events carry exact per-rank bytes; they do not manufacture activation
    tensors, physical page addresses or an unobserved DMA workspace lifetime.
    """

    def __init__(self, source, *, pool, step_id, transfer_attributes, step_graph=None):
        if isinstance(source, ForwardTrace):
            self.traces = (source,)
        elif isinstance(source, (ForwardCollectiveGroup, ForwardPipelineGroup, ForwardActivationGroup)):
            self.traces = source.traces
        else:
            raise TypeError("KV effects require the actual virtual model forward")
        if (not isinstance(transfer_attributes, dict) or set(transfer_attributes) != set(pool.ranks)
                or not all(transfer_attributes.values())):
            raise ValueError("KV effects require validated transfer intents for every rank")
        if not set(pool.ranks) <= {trace.rank for trace in self.traces}:
            raise ValueError("KV transfer owner ranks are absent from the virtual forward")
        identifiers = tuple(entry["ready_event"] for entry in transfer_attributes[pool.ranks[0]])
        if (len(set(identifiers)) != len(identifiers) or any(
                tuple(entry["ready_event"] for entry in entries) != identifiers
                for entries in transfer_attributes.values())):
            raise ValueError("KV offload ready_event values must be unique and shared by all ranks")
        graph = source.graph if step_graph is None else step_graph
        occurrence = graph._eager_occurrence if "_eager_occurrence" in vars(graph) else None
        owner = (occurrence.body._native_source_frame.owner() if type(occurrence) is _EagerOccurrence
            and occurrence.matches(graph) and "_native_source_frame" in vars(occurrence.body) else None)
        stores_only = (pool.parallel_plan.config.pipeline_parallel_size == 1
            and all(entry["direction"] != "load" for entries in transfer_attributes.values() for entry in entries))
        native = (_native_transfer_owner(graph) if stores_only and "_native_source_frame" in vars(graph) else None)
        rows = _private_row_transfer_owner(graph) if stores_only and occurrence is not None and owner is None else None
        if native is not None:
            roots, ends = native._frontier
            # A private local port keeps its ID, kind and rank. Only a
            # collective needs the current participant attributes below.
            base = graph._native_source_frame.base_nodes
            leaves = tuple((name, graph.node(name) if base[name].kind is OperatorType.COLLECTIVE
                            else base[name]) for name in ends)
        elif rows is not None:
            qualify = occurrence.nodes.names.__getitem__
            roots = tuple(map(qualify, rows._frontier[0]))
            leaves = tuple((qualify(name), occurrence.body.node(name)) for name in rows._frontier[1])
        elif owner is not None and "_frontier" in vars(owner):
            qualify = occurrence.nodes.names.__getitem__
            roots = tuple(map(qualify, owner._frontier[0]))
            # The private frame fixes kind and rank. Reading the public
            # object here would expose an otherwise unobserved model just
            # to connect a local copy. Keep its current qualified ID and
            # still read every collective's actual participant list.
            frame = _unobserved_source_frame(graph)
            base = frame.base_nodes if frame is not None else None
            leaves = []
            for name in owner._frontier[1]:
                current = qualify(name)
                if base is not None and base[name].kind is not OperatorType.COLLECTIVE:
                    leaves.append((current, base[name]))
                else:
                    leaf = graph.node(current)
                    leaves.append((leaf.node_id, leaf))
        else:
            incoming = {edge.destination for edge in graph.edges}
            outgoing = {edge.source for edge in graph.edges}
            roots = tuple(node.node_id for node in graph.nodes if node.node_id not in incoming)
            leaves = tuple((node.node_id, node) for node in graph.nodes if node.node_id not in outgoing)
        if not roots or not leaves:
            raise ValueError("KV effects require a nonempty model dependency graph")
        before, after, edges = [], [], []
        for rank in pool.ranks:
            if pool.parallel_plan.config.pipeline_parallel_size > 1:
                # An earlier stage ends at its send, not at the last
                # stage's sampler. The destination waits for its own
                # blocks before the first local compute. TP collectives
                # can be the terminal operation for several workers.
                local = {node.node_id for node in graph.nodes
                         if node.rank == rank or (node.kind is OperatorType.COLLECTIVE
                                                  and rank in node.attributes["participants"])}
                incoming = {edge.destination for edge in graph.edges if edge.source in local}
                outgoing = {edge.source for edge in graph.edges if edge.destination in local}
                roots = tuple(node.node_id for node in graph.nodes
                              if node.node_id in local and node.node_id not in incoming)
                leaves = tuple((node.node_id, node) for node in graph.nodes
                               if node.node_id in local and node.node_id not in outgoing)
                if not roots or not leaves:
                    raise ValueError(f"KV effects require a local stage frontier on rank {rank}")
            loads, evicts = [], []
            reuse_pages = not _BYPASS_REUSE.get()
            prototype = None
            suffix = f":tp-rank-{rank}" if len(pool.ranks) > 1 else ""
            for attributes in transfer_attributes[rank]:
                name = f"{step_id}:kv-offload:{attributes['ready_event']}{suffix}"
                # Within this rank the geometry is empty. Copy each page's
                # current attributes into its own immutable node snapshot.
                if (prototype is not None and prototype.pool_name is pool.name
                        and type(attributes) is dict and type(rank) is int):
                    node = prototype._on_tensor_rank(name, rank, attributes)
                else:
                    node = OperatorNode(name, OperatorType.KV_OFFLOAD, pool.name, {}, rank=rank,
                        attributes=attributes)
                    if reuse_pages:
                        prototype = node
                if attributes["direction"] == "load":
                    loads.append(node)
                elif attributes["direction"] in ("evict", "store"):
                    evicts.append(node)
                else:
                    raise ValueError("KV effects only accept load, evict and store directions")
            # A receiver absent from this batch is waiting in the Scheduler.
            # Its dependency is enforced by a future worker notification.
            # Synchronous demand loads still gate the consuming model row.
            edges.extend(OperatorEdge(load.node_id, root, "barrier") for load in loads
                         if "async_receiver" not in load.attributes for root in roots)
            # wait_for_save records the event on the local worker's
            # compute stream. Only a joint tail (e.g. an all-reduce)
            # waits for other ranks. Preserve synchronous evict barriers.
            local = None
            for evict in evicts:
                if evict.attributes["direction"] == "evict":
                    parents = leaves
                else:
                    if local is None or not reuse_pages:
                        local = tuple((name, leaf) for name, leaf in leaves if leaf.rank == rank
                            or leaf.kind is OperatorType.COLLECTIVE and rank in leaf.attributes["participants"])
                    parents = local
                for name, _ in parents:
                    edges.append(OperatorEdge(name, evict.node_id, "barrier"))
            before.extend(loads)
            after.extend(evicts)
        terminal = not before and not graph.block_repeats and type(graph) is StepOperatorGraph
        if terminal:
            self._graph = (graph.append_sinks(after, edges) if native is None else
                graph._append_sinks(after, edges, versioned_frame=graph._native_source_frame))
        else:
            self._graph = StepOperatorGraph((*before, *graph.nodes, *after), (*graph.edges, *edges))
        order = self._graph.topological_order()
        if terminal and order[:len(graph.topological_order())] == graph.topological_order():
            # The model DAG is an unchanged topological prefix. Keep its own
            # binding receipt, never assign it to the larger graph. Loads and
            # stores interleaved with model nodes need ordinary lowering.
            self.record_terminal(self._graph, graph)
        self._source = source

    @staticmethod
    def record_terminal(joined, model):
        object.__setattr__(joined, "_terminal_kv", (
            joined.node_binding, vars(joined)["edges"], model, _terminal_body_nodes(model), vars(model)["edges"]))

    @staticmethod
    def terminal_transfers(graph):
        """Return an intact model prefix and its current terminal DMA nodes."""
        if type(graph) is not StepOperatorGraph or "_terminal_kv" not in graph.__dict__:
            return None
        nodes, edges, model, body, dependencies = graph._terminal_kv
        if (graph.node_binding is not nodes or vars(graph)["edges"] is not edges or graph.block_repeats
                or _terminal_body_nodes(model) is not body or vars(model)["edges"] is not dependencies):
            return None
        if "_sink_projection" in vars(graph):
            return model, graph._sink_projection[2]
        return model, graph.nodes[len(body):]

    @classmethod
    def completion_boundary(cls, graph):
        """Read only the appended DMA nodes and edges of a sealed model DAG."""
        if _BYPASS_REUSE.get() or "_sink_projection" not in vars(graph):
            return None
        terminal = cls.terminal_transfers(graph)
        if terminal is None:
            return None
        model, tail = terminal
        body, nodes, _, links, exports = graph._sink_projection
        if (body is not model or graph.node_binding is not nodes or vars(graph)["edges"] is not links
                or exports or any(node.kind is not OperatorType.KV_OFFLOAD for node in tail)):
            return None
        if "_eager_occurrence" in vars(model):
            occurrence = model._eager_occurrence
            if _private_row_transfer_owner(model) is not None:
                return tail, links, nodes
            if (type(occurrence) is not _EagerOccurrence or not occurrence.matches(model)
                    or "_native_source_frame" not in vars(occurrence.body)):
                return None
            frame = occurrence.body._native_source_frame
        elif "_native_source_frame" in vars(model):
            frame = model._native_source_frame
            if (type(frame) is not _NativeSourceFrame or frame.graph_reference() is not model
                    or frame.materialized is not None or "edges" in frame.exported_topology):
                return None
        else:
            return None
        owner = frame.owner() if type(frame) is _NativeSourceFrame else None
        if (owner is None or "_model_only_nodes" not in vars(owner)
                or frame.workload_contract[0] is not owner._model_only_nodes):
            return None
        return tail, links, nodes

    @classmethod
    def _rebind_terminal(cls, graph, body, boundary):
        """Reattach this step's unchanged sinks after selecting a model implementation."""
        model = graph._sink_projection[0]
        tail, links, _ = boundary
        if "_eager_occurrence" not in vars(body):
            return None
        source, bound = model._eager_occurrence, body._eager_occurrence
        if (bound.nodes.names is not source.nodes.names or bound.edges is not source.edges
                or bound.body._predecessors_by_id is not source.body._predecessors_by_id
                or body.source_model_execution_version != graph.source_model_execution_version):
            return None
        joined = body.append_sinks(tail, links)
        if ("_sink_projection" not in vars(joined) or joined.topological_order() != graph.topological_order()
                or any(graph.node(node.node_id) is not node
                    or graph.predecessors(node.node_id) != joined.predecessors(node.node_id) for node in tail)):
            return None
        joined.bind_model_execution_version(graph.source_model_execution_version)
        cls.record_terminal(joined, body)
        if "_shared_experts" in vars(graph):
            object.__setattr__(joined, "_shared_experts", graph._shared_experts)
        return joined

    @property
    def operator_order_by_rank(self):
        # Capture offsets index the original trace's calls. External DMA
        # nodes have no trace positions and remain outside every capture.
        return self._source.operator_order_by_rank

    @property
    def graph(self):
        return self._graph


class ForwardLocalGroup:
    """One TP rank: the source's collective is an identity, not a transfer."""
    def __init__(self, trace):
        if not isinstance(trace, ForwardTrace):
            raise TypeError("local source group requires a ForwardTrace")
        self.traces = (trace,)
        self.participants = (trace.rank,)

    def call(self, name, tensor, *, pool_name, config, inplace):
        if config is not None or type(inplace) is not bool or not name or not pool_name:
            raise ValueError("TP1 source collective requires explicit absent communication config")
        self.traces[0]._check_tensor(tensor)
        return tensor


class _SourceParameterSlots(Mapping):
    """Cold node-to-slot layout with one current parameter packet per slot.

    Layouts are private immutable recipes. Values belong to this binding only;
    node IDs and each node's static fields remain in the recorded source.
    """
    __slots__ = ("layout", "packets", "parent_ids")
    def __init__(self, layout, packets, *, parent_ids=None):
        self.layout = layout
        self.parent_ids = parent_ids
        # Own each dynamic packet at its producer boundary.  Bound rank
        # frames can then share this already immutable slot table instead of
        # copying every Dense/MoE parameter mapping a second time.
        self.packets = tuple((MappingProxyType(dict(shape)), MappingProxyType(dict(attrs)))
            for shape, attrs in packets)

    @classmethod
    def _from_immutable_packets(cls, layout, packets, *, parent_ids=None):
        """Internal producer path for fresh, exclusively owned mapping proxies."""
        result = cls.__new__(cls)
        result.layout, result.packets, result.parent_ids = layout, packets, parent_ids
        return result

    def __setattr__(self, name, value):
        if hasattr(self, name): raise TypeError("source parameter slots are immutable")
        object.__setattr__(self, name, value)
    def __len__(self): return len(self.layout)
    def __iter__(self): return iter(self.layout)
    def __contains__(self, name): return name in self.layout
    def __getitem__(self, name):
        packet = self.packets[self.layout[name]]
        if self.parent_ids is None or name not in self.parent_ids:
            return packet
        # Replay one shape/stride write at each Q/O allocation. Keep
        # distinct source lifetimes and names on the public tensor ports.
        shape, attrs = packet
        parents = tuple((root, offset, dims, strides, start, end)
            for (root, start, end), (offset, dims, strides) in zip(
                self.parent_ids[name], attrs["fa3_full_physical_parents"], strict=True))
        return shape, MappingProxyType({**attrs, "fa3_full_physical_parents": parents})


class _SourceFrameNodes(Mapping):
    """One immutable actual binding; canonical node objects are inspection views."""
    __slots__ = ("base", "updates", "cache")
    def __init__(self, base, updates):
        self.base = base
        if type(updates) is _SourceParameterSlots:
            self.updates = updates
        else:
            self.updates = MappingProxyType({name: (MappingProxyType(shape), MappingProxyType(attrs))
                for name, (shape, attrs) in updates.items()})
        self.cache = {}
    def __setattr__(self, name, value):
        if hasattr(self, name): raise TypeError("source frame node binding is immutable")
        object.__setattr__(self, name, value)
    def __len__(self): return len(self.base)
    def __iter__(self): return iter(self.base)
    def __contains__(self, name): return name in self.base
    def __getitem__(self, name):
        if name not in self.cache:
            if name in self.updates:
                shape, attrs = self.updates[name]
                self.cache[name] = self.base[name].with_updates(dict(shape), dict(attrs))
            else:
                self.cache[name] = self.base[name].with_attributes(self.base[name].attributes)
        return self.cache[name]


_NATIVE_RANK_LAYOUTS = weakref.WeakKeyDictionary()


def _source_rank_frame(program, updates):
    base_nodes = program._activation_nodes if "_activation_nodes" in vars(program) else program.graph.nodes
    nodes = program.source._nodes
    current_nodes = None
    if program in _NATIVE_RANK_LAYOUTS:
        graph_reference, template_nodes, previous_nodes, base = _NATIVE_RANK_LAYOUTS[program]
        if graph_reference() is program.graph and base_nodes is template_nodes:
            if type(nodes) is _RecordedSourceTable and nodes.records is base:
                return _SourceFrameNodes(base, updates)
            current_nodes = tuple(nodes.values())
            if (len(previous_nodes) == len(current_nodes)
                    and all(map(operator.is_, current_nodes, previous_nodes))):
                return _SourceFrameNodes(base, updates)
    if current_nodes is None:
        current_nodes = tuple(nodes.values())
    if (len(base_nodes) != len(current_nodes)
            or any(type(actual) not in (OperatorNode, _OperatorSite) or node.node_id != actual.node_id
                for node, actual in zip(base_nodes, current_nodes, strict=True))):
        return None
    base = _recorded_table(nodes)
    _NATIVE_RANK_LAYOUTS[program] = (weakref.ref(program.graph), base_nodes, current_nodes, base)
    return _SourceFrameNodes(base, updates)


class _SourceFrameSequence(Sequence):
    """Own node-view inputs without retaining the frame that owns this view."""
    def __init__(self, frame):
        self.ids, self.origins = frame.ids, frame.origins
        self.base_nodes, self.node_maps = frame.base_nodes, frame.node_maps
        self.joined, self.detached_nodes = frame.joined, frame.detached_nodes
    def __setattr__(self, name, value):
        if hasattr(self, name): raise TypeError("source node sequence binding is immutable")
        object.__setattr__(self, name, value)
    def __len__(self): return len(self.ids)
    def __getitem__(self, index):
        if isinstance(index, slice): return tuple(self.node(name) for name in self.ids[index])
        return self.node(self.ids[index])
    def node(self, name):
        origin = self.origins[name]
        if origin is None:
            if name not in self.detached_nodes:
                self.detached_nodes[name] = self.base_nodes[name].with_attributes(self.base_nodes[name].attributes)
            return self.detached_nodes[name]
        if origin == "collective": return self.joined[name]
        return self.node_maps[origin][name]


class _SourceFrameLookup(Mapping):
    def __init__(self, frame): self.frame = frame
    def __len__(self): return len(self.frame.ids)
    def __iter__(self): return iter(self.frame.ids)
    def __getitem__(self, name): return self.frame.node(name)


_NATIVE_SOURCE_RECIPES = weakref.WeakKeyDictionary()


def _source_frame_traces(source):
    if type(source) is ForwardTrace:
        return (source,)
    if type(source) in (ForwardCollectiveGroup, ForwardActivationGroup, ForwardPipelineGroup):
        return source.traces
    raise TypeError("native source frames require actual local, collective or pipeline traces")


class _NativeSourceFrame:
    def __init__(self, program, result, graph, joined, compiled):
        self.program_reference, self.graph_reference = weakref.ref(program), weakref.ref(graph)
        self.template_reference = weakref.ref(program.graph)
        self.recipe_signature = _native_recipe_signature(program)
        traces = _source_frame_traces(result)
        self.trace_references = tuple(weakref.ref(trace) for trace in traces)
        self.trace_types = tuple(type(trace) for trace in traces)
        self.node_maps = tuple(trace._nodes for trace in traces)
        self.joined = joined
        (self.ids, self.origins, self.layout, self.workload_contract, self.routing_ids,
         self.expert_inputs, self.storage_rows, self.base_nodes, self.expected_rank_bases) = compiled
        self.materialized = None
        self.detached_nodes = {}
        self.nodes = _SourceFrameSequence(self)
        self.exported_topology = {}
        self.token_domains = (tuple((trace.rank, trace.source_captures[0]["logical_tokens"],
            trace.source_captures[0]["model_input_tokens"]) for trace in traces)
            if all(len(trace.source_captures) == 1 for trace in traces) else None)
    def owner(self, *, check_source=True):
        owner, graph = self.program_reference(), self.graph_reference()
        if (type(owner) not in (ForwardSourceProgram, ForwardCollectiveSourceProgram, ForwardActivationSourceProgram, ForwardPipelineSourceProgram) or owner.graph is not self.template
                or graph is None or graph.__dict__["_ep_source_binding"] is not self
                or self.expected_rank_bases is None
                or not _native_recipe_matches(owner, self.recipe_signature)):
            return None
        native = (check_source and type(owner.source) in (ForwardTrace, ForwardCollectiveGroup, ForwardPipelineGroup)
            and type(self.trace_types) is tuple and len(self.trace_types) == len(self.trace_references))
        # Keep the referent alive through its type and table checks. A dead
        # trace still needs the recorded type and its original node base.
        for index, (reference, nodes, expected) in enumerate(zip(
                self.trace_references, self.node_maps, self.expected_rank_bases, strict=True)):
            trace = reference()
            if nodes.base is not expected or (trace is not None and trace._nodes is not nodes):
                return None
            if native and (self.trace_types[index] is not ForwardTrace
                    or trace is not None and type(trace) is not ForwardTrace
                    or type(nodes) is not _SourceFrameNodes):
                native = False
        if check_source:
            if native and all(type(rank) is ForwardSourceProgram for rank in owner.rank_programs):
                if not _native_consumer_source_unchanged(): return None
            else:
                from . import traced_models as source
                if not source._DENSE_METADATA_SOURCE_CONTRACT.unchanged(): return None
        return owner
    def node(self, name):
        return self.nodes.node(name)
    def pool_name(self, name):
        # Pool membership cannot be changed by shape/attribute bindings. If
        # the current frame has already exported a node, honor that input.
        origin = self.origins[name]
        if origin is None:
            nodes = self.detached_nodes
        elif origin == "collective":
            nodes = self.joined.cache
        else:
            nodes = self.node_maps[origin].cache
        return (nodes[name] if name in nodes else self.base_nodes[name]).pool_name
    def public_topology(self, name):
        if name not in self.exported_topology:
            if name == "edges":
                value = tuple(replace(edge) for edge in self.workload_contract[1])
            elif name == "block_repeats":
                value = tuple(replace(repeat,
                    feedback_edges=tuple(replace(edge) for edge in repeat.feedback_edges))
                    for repeat in self.workload_contract[2])
            else:
                raise ValueError("unknown source topology export")
            self.exported_topology[name] = value
        return self.exported_topology[name]
    def fields(self, name):
        base = self.base_nodes[name]
        origin = self.origins[name]
        if origin is None: return base.shape, base.attributes
        if origin == "collective":
            base = self.joined.base[name]
            shape, attrs = self.joined.updates[name]
            return _OverlayFields(base.shape, shape), _OverlayFields(base.attributes, attrs)
        nodes = self.node_maps[origin]
        if name not in nodes.updates: return base.shape, base.attributes
        shape, attrs = nodes.updates[name]
        return _OverlayFields(base.shape, shape), _OverlayFields(base.attributes, attrs)
    def has_routing_attribute(self, fields):
        """Check both sources of each expert's attributes without building overlays."""
        for name in self.routing_ids:
            origin = self.origins[name]
            if type(origin) is int:
                updates = self.node_maps[origin].updates
                if name in updates:
                    _, current = updates[name]
                    base = self.base_nodes[name].attributes
                    for field in fields:
                        if field in current or field in base:
                            return True
                    continue
            _, attrs = self.fields(name)
            if any(field in attrs for field in fields):
                return True
        return False
    def local_expert_weights(self):
        """Read the placement and the current routing record for each local expert."""
        for name in self.routing_ids:
            node = self.base_nodes[name]
            origin = self.origins[name]
            if type(origin) is int:
                updates = self.node_maps[origin].updates
                if type(updates) is _SourceParameterSlots and name in updates.layout:
                    shape, attrs = updates[name]
                    # An ordinary routing write changes the invocation and counts
                    # but leaves the weight checks on the original rank fields.
                    if ("routing_provenance" in attrs and "intermediate" not in shape
                            and "source_logical_intermediate" not in attrs
                            and "owned_experts" not in attrs and "expert_rank" not in attrs):
                        yield node, node.shape, node.attributes, attrs
                        continue
            shape, attrs = self.fields(name)
            yield node, shape, attrs, attrs
    def public_nodes(self):
        if self.materialized is None:
            object.__setattr__(self,"materialized",tuple(self.node(name) for name in self.ids))
        return self.materialized

    @property
    def template(self):
        return self.template_reference()
    def __setattr__(self, name, value):
        if name in self.__dict__: raise TypeError("source frame binding is immutable")
        object.__setattr__(self,name,value)


class _OverlayFields(Mapping):
    def __init__(self, base, updates): self.base, self.updates = base, updates
    def __len__(self): return len(self.base)
    def __iter__(self): return iter(self.base)
    def __getitem__(self, name):
        return self.updates[name] if name in self.updates else self.base[name]


def _compile_frame_layout(program, traces, joined, rank_bases):
    """Resolve every write and its rank from the declared source ports."""
    template = program.graph
    bindings = _lineage_binding_recipe(program)
    origins = {node.node_id: "collective" if node.node_id in joined else None for node in template.nodes}
    for index, trace in enumerate(traces):
        for name in trace._nodes:
            if name in trace._collective_ids or name not in origins or origins[name] == "collective":
                continue
            if origins[name] is not None:
                raise ValueError("source frame has ambiguous rank node")
            origins[name] = index
    # Only unchanged activation storage may use the compiled projection.
    # Dynamic transient/view bindings retain their ordinary reporter path.
    static_storage = not any(rank.transient_origins for rank in program.rank_programs)
    rows = None if not static_storage else tuple((trace.rank, trace.activation_allocations,
        len(trace._views), MappingProxyType(trace.workspace_capacity_bytes)) for trace in _source_frame_traces(program.source))
    static_matches = all(node is template.node(name)
        for trace, base in zip(traces, rank_bases, strict=True)
        for name, node in base.items() if name not in trace._collective_ids)
    compiled = (tuple(node.node_id for node in template.nodes), MappingProxyType(origins),
        (weakref.ref(template), template.nodes, bindings),
        (tuple((node.node_id,node.kind.value,node.pool_name,node.rank) for node in template.nodes),
            template.edges, template.block_repeats, template.logical_node_count,template.logical_edge_count),
        tuple(node.node_id for node in template.nodes if node.kind is OperatorType.FUSED_MOE),
        tuple(node.node_id for node in template.nodes
              if node.kind in (OperatorType.FUSED_MOE, OperatorType.COLLECTIVE)), rows,
        MappingProxyType({node.node_id: node for node in template.nodes}),
        rank_bases if static_matches else None)
    _compile_model_frontier(program, compiled[3][0])
    _NATIVE_SOURCE_RECIPES[program] = (_native_recipe_signature(program),compiled)


def _compile_model_frontier(program, nodes):
    """Record model roots and sinks in source order for rank-local DMA."""
    incoming = {edge.destination for edge in program.graph.edges}
    outgoing = {edge.source for edge in program.graph.edges}
    program._frontier = (tuple(name for name in program.graph.nodes_by_id if name not in incoming),
        tuple(name for name in program.graph.nodes_by_id if name not in outgoing))
    # Workspace growth changes dependency edges, not the ordered node kinds.
    # Link the proof to this exact declaration, never a step's output graph.
    transfer_kind = OperatorType.KV_OFFLOAD.value
    program._model_only_nodes = None if any(row[1] == transfer_kind for row in nodes) else nodes


def _link_eager_frame(program):
    traces = _source_frame_traces(program.source)
    bases = []
    for rank in program.rank_programs:
        layout = _source_rank_frame(rank, {})
        if layout is None:
            raise ValueError("compiled rank sites disagree with their source order")
        bases.append(layout.base)
    joined = () if type(program.source) is ForwardTrace else program._eager_axes[0]
    _compile_frame_layout(program, traces, joined, tuple(bases))


def _workspace_topology(program, result, graph, compiled):
    """Bind only dependencies of the current scratch aliases, retaining the sites."""
    traces = _source_frame_traces(result)
    changes = tuple(t._workspace_delta for t in traces if "_workspace_delta" in vars(t))
    if not changes:
        return compiled
    # The most recent topology is sufficient for steady-state decoding.
    if "_workspace_order" in vars(program) and program._workspace_order[:2] == (id(compiled), changes):
        edges, parents, order = program._workspace_order[2:]
    else:
        removed, added = (frozenset().union(*items) for items in zip(*changes))
        if not removed.issubset(program.graph.edges):
            raise ValueError("scratch dependencies outside the source topology")
        if type(result) is ForwardTrace or type(result) is ForwardPipelineGroup and not result.collective_groups:
            edges = tuple(edge for t in traces for edge in t._edges)
            if type(result) is ForwardTrace and "_external_stage_nodes" in vars(program):
                edges = _stage_subgraph_edges(edges, graph._nodes_by_id, program._external_stage_nodes)
        else:
            # Joined collectives order edges within each pipeline stage.
            groups = result.collective_groups if type(result) is ForwardPipelineGroup else (result,)
            # Joined subgroup submissions (e.g. sequence gathers) are
            # members of the same pipeline stage as their parent group.
            stage = {node.node_id: i for i, group in enumerate(groups)
                for member in (group, *group.subgroups) for node in member._contracts.values()}
            for i, group in enumerate(groups):
                for t in group.traces:
                    stage.update(dict.fromkeys(t._nodes, i))
            edges = tuple(sorted((set(program.graph.edges) - removed) | added,
                key=lambda e: (stage[e.destination], e.source, e.destination, e.kind)))
        parents = {name: [] for name in graph._nodes_by_id}
        successors = {name: [] for name in parents}
        for edge in edges:
            parents[edge.destination].append(edge.source)
            successors[edge.source].append(edge.destination)
        parents = MappingProxyType({name: tuple(values) for name, values in parents.items()})
        object.__setattr__(graph, "_predecessors_by_id", parents)
        order = graph._compute_topological_order(successors)
        program._workspace_order = (id(compiled), changes, edges, parents, order)
    graph.__dict__.pop("_expert_adjacency", None)
    graph.__dict__.update(edges=edges, _predecessors_by_id=parents, _topological_node_ids=order,
        _workspace_dependencies=changes)
    nodes, _, repeats, count, _ = compiled[3]
    return (*compiled[:3], (nodes, edges, repeats, count, len(edges)), *compiled[4:])


def _issue_source_frame(program, result, joined):
    if program in _NATIVE_SOURCE_RECIPES and not _native_recipe_matches(program,_NATIVE_SOURCE_RECIPES[program][0]):
        del _NATIVE_SOURCE_RECIPES[program]
    if program not in _NATIVE_SOURCE_RECIPES:
        traces = _source_frame_traces(result)
        _compile_frame_layout(program, traces, joined, tuple(trace._nodes.base for trace in traces))
    graph = object.__new__(StepOperatorGraph)
    graph.__dict__.update(program.graph.__dict__)
    compiled = _NATIVE_SOURCE_RECIPES[program][1]
    if "_workspace_program" in vars(program.rank_programs[0].source):
        compiled = _workspace_topology(program, result, graph, compiled)
    frame = _NativeSourceFrame(program, result, graph, joined, compiled)
    object.__setattr__(graph, "_native_source_frame", frame)
    object.__setattr__(graph, "_ep_source_binding", frame)
    object.__setattr__(graph, "_is_node_binding", True)
    object.__setattr__(graph, "_nodes_by_id", _SourceFrameLookup(frame))
    return graph


def _native_recipe_signature(program):
    ranks = (id(program.rank_programs), tuple(weakref.ref(rank) for rank in program.rank_programs))
    return (weakref.ref(program.graph), ranks, tuple((rank.node_bindings,rank.allocation_bindings,
            rank.view_bindings,rank.capture_bindings) for rank in program.rank_programs),
        program.collective_attribute_bindings,program.collective_geometry_bindings,
        program.__dict__["_retained_full_execution_context"] if "_retained_full_execution_context" in program.__dict__ else None)


def _native_recipe_matches(program, signature):
    graph_reference, ranks, bindings, attrs, geometry, context = signature
    programs = program.rank_programs
    if (program.graph is not graph_reference() or id(programs) != ranks[0]
            or len(programs) != len(ranks[1]) or program.collective_attribute_bindings is not attrs
            or program.collective_geometry_bindings is not geometry
            or (program.__dict__["_retained_full_execution_context"]
                if "_retained_full_execution_context" in program.__dict__ else None) is not context):
        return False
    for rank, reference, (nodes, allocations, views, captures) in zip(programs, ranks[1], bindings, strict=True):
        if (rank is not reference() or rank.node_bindings is not nodes or rank.allocation_bindings is not allocations
                or rank.view_bindings is not views or rank.capture_bindings is not captures):
            return False
    return True


def _native_capture_output_contract(group, trace, capture):
    """Prove a capture's own terminal typed port, without renaming its backing."""
    port = capture["output"]
    if set(port) != {"storage_id", "allocation_id", "shape", "dtype", "bytes"}:
        return None
    if (type(port["shape"]) is not tuple or not port["shape"]
            or any(type(size) is not int or size <= 0 for size in port["shape"])
            or type(port["dtype"]) is not str):
        raise ValueError("source capture output requires exact typed dimensions and dtype")
    name = port["allocation_id"]
    if (name not in trace._views or name not in trace._allocations
            or name not in trace._persistent_ids or name not in trace._writers):
        raise ValueError("source capture output requires its actual persistent backing")
    view, allocation = trace._views[name], trace._allocations[name]
    if type(view) is not TensorView or type(allocation) is not MemoryAllocation:
        raise TypeError("source capture output requires canonical typed storage")
    # Revalidate current submitted values, including bool offsets and rank.
    checked_view = replace(view)
    replace(allocation)
    writer = trace._writers[name]
    if not capture["model_node_ids"]:
        return None
    terminal = capture["model_node_ids"][-1]
    expected_writer = (group._submissions[terminal][trace.rank]
        if type(group) is ForwardCollectiveGroup and terminal in group._submissions else terminal)
    if (view.view_id != name or view.allocation_id != name
            or allocation.allocation_id != name or allocation.device_id != f"rank:{trace.rank}"
            or region_end(checked_view.region()) > allocation.size_bytes
            or port["storage_id"] != f"rank:{trace.rank}:{capture['key']}:hidden_states"
            or port["shape"] != view.shape or port["dtype"] != view.dtype
            or type(port["bytes"]) is not int or port["bytes"] != allocation.size_bytes
            or writer != expected_writer
            or writer not in trace._nodes
            or view.view_id not in trace._nodes[writer].attributes["symbolic_tensor_outputs"]):
        raise ValueError("source capture output disagrees with its terminal typed port")
    if (view.offset_bytes != 0 or prod(view.shape) * view.element_bytes != allocation.size_bytes
            or len(view.shape) != 2 or view.shape[0] != capture["model_input_tokens"]):
        return None
    stride = view.element_bytes
    for size, actual in zip(reversed(view.shape), reversed(view.strides_bytes), strict=True):
        if actual != stride:
            return None
        stride *= size
    return (port["storage_id"], view.shape, view.dtype, allocation.size_bytes,
        view.offset_bytes, view.strides_bytes, allocation.device_id)


def _native_source_scope(program, prefix):
    single = type(program) is ForwardSourceProgram
    if single:
        if (type(prefix) is not ForwardTrace
                or "_retained_full_execution_context" not in program.__dict__
                or program.rank_programs != (program,)):
            return False
    elif (type(program) is not ForwardCollectiveSourceProgram or len(prefix.traces) < 2
            or len(prefix.traces) != len(program.rank_programs)):
        return False
    traces = _source_frame_traces(prefix)
    if not any(trace.source_captures for trace in traces):
        # A complete eager source has no graph padding or retained capture
        # outputs. The issuer still checks each rank's actual views, transient
        # storage, submissions and collective payloads in bind().
        return (not single and not program.collective_attribute_bindings
            and all(not rank.source.source_captures and not rank.prefix.source_captures
                    and not rank.capture_bindings for rank in program.rank_programs)
            and bool(program.collective_geometry_bindings))
    dynamic = all(rank.geometry_rebind and (
            rank.source.source_captures[0]["runtime_mode"] == "PIECEWISE"
            or (rank.source.source_captures[0]["runtime_mode"] == "FULL"
                and rank.source._nodes[rank.source.qualify("layer-0:attention")].attributes[
                    "source_model_execution_version"] == "vllm_0_11_0"))
        for rank in program.rank_programs)
    if dynamic and any(trace.source_captures[0]["runtime_mode"] == "FULL"
            and _native_capture_output_contract(group, trace, trace.source_captures[0]) is None
            for group in (program.source, program.prefix, prefix) for trace in _source_frame_traces(group)):
        return False
    if not dynamic and (program.collective_geometry_bindings
            or any(rank.transient_origins or any(target not in rank.source._persistent_ids
                for target,origin in rank.allocation_bindings) for rank in program.rank_programs)):
        return False
    for index,trace in enumerate(traces):
        captures = trace.source_captures
        if (len(captures) != 1 or type(captures[0]["logical_tokens"]) is not int
                or captures[0]["logical_tokens"] <= 0
                or type(captures[0]["model_input_tokens"]) is not int
                or captures[0]["logical_tokens"] > captures[0]["model_input_tokens"]): return False
        if not dynamic and captures[0]["logical_tokens"] != captures[0]["model_input_tokens"]:
            capture = captures[0]
            exact_fields = ("key","logical_tokens","model_input_tokens","runtime_mode","source_stage","source_graph_batch_size","inputs")
            if (not set(exact_fields) <= set(capture) or capture["runtime_mode"] != "FULL"
                    or capture["source_stage"] is not None): return False
            output = _native_capture_output_contract(prefix, trace, capture)
            if output is None or capture["output"] != _source_frame_traces(program.prefix)[index].source_captures[0]["output"]:
                return False
            for group in (program.source, program.prefix):
                recorded = _source_frame_traces(group)[index]
                actual = recorded.source_captures
                if (len(actual) != 1 or recorded.rank != trace.rank or not set(exact_fields) <= set(actual[0])
                        or any(capture[name] != actual[0][name] for name in exact_fields)): return False
                # The recorded prefix can be the very capture just checked above.
                # Distinct groups may submit different writers for the same port.
                if group is prefix and recorded is trace and actual[0] is capture:
                    continue
                if _native_capture_output_contract(group, recorded, actual[0]) != output:
                    return False
    if "_native_frame_scope" in program.__dict__:
        signature, eligible = program.__dict__["_native_frame_scope"]
        if _native_recipe_matches(program,signature): return eligible
    attention = tuple(node for node in program.graph.nodes if node.kind is OperatorType.FLASH_ATTN)
    eligible = (bool(attention) and (dynamic or all(node.shape["batch"] > 0 and (node.shape["q_len"] == 1
            or ("mathematical_program" in node.attributes
                and node.attributes["mathematical_program"] == "ascend_0_18_full_fia_softmax_v1"
                and "q_lens" in node.attributes and type(node.attributes["q_lens"]) is tuple
                and bool(node.attributes["q_lens"])
                and all(type(length) is int and length == 1 for length in node.attributes["q_lens"]))) for node in attention))
        and all(len(trace.source_captures) == 1 for trace in _source_frame_traces(program.source))
        and (not single or all(node.attributes["source_program"] == "vllm_0_30_fa3_gqa_full_decode"
            for node in attention)))
    program._native_frame_scope = (_native_recipe_signature(program),eligible)
    return eligible


def _source_bound_pool_names(graph, names):
    """Read every requested node's current pool without exporting its fields."""
    if "_native_source_frame" in graph.__dict__:
        frame = graph.__dict__["_native_source_frame"]
        if type(frame) is _NativeSourceFrame and frame.owner() is not None:
            # A binding changes shapes and attributes only. Until a node is
            # exported, every origin reads its pool from the same base map.
            # Keep per-node resolution for public views and callback inputs.
            if (not _BYPASS_REUSE.get() and "pool_name" not in frame.__dict__
                    and not frame.detached_nodes and (not frame.joined or not frame.joined.cache)
                    and not any(nodes.cache for nodes in frame.node_maps)
                    and type(names) is tuple and all(type(name) is str for name in names)):
                base = frame.base_nodes
                return {base[name].pool_name for name in names}
            return {frame.pool_name(name) for name in names}
    if "_eager_occurrence" in vars(graph):
        occurrence = graph._eager_occurrence
        if type(occurrence) is _EagerOccurrence and occurrence.matches(graph):
            return _source_bound_pool_names(occurrence.body, tuple(map(occurrence.nodes.names.original, names)))
    return {graph.node(name).pool_name for name in names}


def _unobserved_eager_occurrence(graph):
    """Return an untouched public rename of the current local nodes."""
    if (_BYPASS_REUSE.get() or type(graph) is not StepOperatorGraph
            or "_eager_occurrence" not in vars(graph)):
        return None
    occurrence = graph._eager_occurrence
    if type(occurrence) is not _EagerOccurrence or not occurrence.matches(graph):
        return None
    ports = occurrence.nodes
    if (type(ports) is not _EagerPorts or ports.cache or ports.ordered_nodes is not None
            or ports.base is not occurrence.body._nodes_by_id):
        return None
    return occurrence


def _unobserved_source_frame(graph):
    """Check visibility of the model ports. The caller verifies the owner."""
    if _BYPASS_REUSE.get() or type(graph) is not StepOperatorGraph:
        return None
    if "_eager_occurrence" in vars(graph):
        occurrence = _unobserved_eager_occurrence(graph)
        if occurrence is None:
            return None
        graph = occurrence.body
    if type(graph._nodes_by_id) is not _SourceFrameLookup or "_native_source_frame" not in vars(graph):
        return None
    frame = graph._nodes_by_id.frame
    if (type(frame) is not _NativeSourceFrame or frame.graph_reference() is not graph
            or frame is not graph._native_source_frame or not frame.ids
            or frame.materialized is not None or frame.detached_nodes):
        return None
    if any(table and (type(table) is not _SourceFrameNodes or table.cache)
            for table in (*frame.node_maps, frame.joined)):
        return None
    return frame


def _unobserved_forward_pool(graph):
    """Read a single pool only while the entire model binding is still private."""
    if _BYPASS_REUSE.get() or type(graph) is not StepOperatorGraph:
        return None
    tail = ()
    if "_sink_projection" in vars(graph):
        boundary = ForwardKVCacheGroup.completion_boundary(graph)
        if boundary is None:
            return None
        tail = boundary[0]
        graph = graph._sink_projection[0]
    frame = _unobserved_source_frame(graph)
    if frame is None:
        from .traced_models import _private_decode_program
        program = _private_decode_program(graph)
        if program is None or any(node.pool_name != program.pool.name for node in tail):
            return None
        return program.pool.name
    owner = frame.owner()
    if owner is None or "_eager_occurrence" not in vars(graph) and ("_retained_full_pool" not in vars(owner)
            or any(frame.exported_topology.values())
            or vars(graph)["edges"] is not frame.workload_contract[1]
            or vars(graph)["block_repeats"] is not frame.workload_contract[2]
            or graph._predecessors_by_id is not frame.template._predecessors_by_id):
        return None
    # Shape and attribute writes cannot change pool membership. Check the
    # actual bases, including the joined collective ports and this step's DMA.
    pool = frame.base_nodes[frame.ids[0]].pool_name
    if (any(node.pool_name != pool for node in frame.base_nodes.values())
            or frame.joined and any(node.pool_name != pool for node in frame.joined.base.values())
            or any(node.pool_name != pool for node in tail)):
        return None
    return pool


def _source_capture_segments(graph, rank, local_nodes, canonical_nodes, segments, *, include_pools):
    """Project a rank's actual capture through its canonical collective order.

    A native frame can retain this projection while the source order, exact
    segment membership and static pool assignments remain the same. Exported
    nodes may have been inspected or edited; read those from the live graph.
    """
    if len(canonical_nodes) != len(local_nodes):
        raise RuntimeError("source capture lost its canonical operator-order boundary")
    cache = None
    body = graph
    occurrence = None
    if "_eager_occurrence" in vars(graph):
        occurrence = graph._eager_occurrence
        if (type(occurrence) is _EagerOccurrence and occurrence.projection is not None
                and not occurrence.nodes.cache and occurrence.matches(graph)):
            # A captured namespace owns its qualified rank order. The
            # underlying native frame is shared by several different buckets.
            body = occurrence.body
    if not _BYPASS_REUSE.get() and "_native_source_frame" in vars(body):
        frame = body._native_source_frame
        if (type(frame) is _NativeSourceFrame and frame.token_domains is not None
                and not frame.detached_nodes and not any(nodes.cache for nodes in frame.node_maps)
                and (not frame.joined or not frame.joined.cache)
                and "pool_name" not in vars(frame)
                and type(segments) is tuple and type(local_nodes) is tuple and type(canonical_nodes) is tuple):
            owner = frame.owner()
            if owner is not None:
                if occurrence is not None and body is not graph:
                    cache = occurrence.projection
                else:
                    if "_capture_segments" not in vars(owner):
                        owner._capture_segments = {}
                    cache = owner._capture_segments
                key = rank, include_pools
                if cache is not None and key in cache:
                    base, local, canonical, regions, result = cache[key]
                    if (frame.base_nodes is base and local_nodes is local and segments is regions
                            and (canonical_nodes is canonical or len(canonical_nodes) == len(canonical)
                                and all(map(operator.is_, canonical_nodes, canonical)))):
                        return result
    # An intact, unique region already has precisely the local order.
    # Project by position. Split or reordered regions require a lookup.
    if (not _BYPASS_REUSE.get() and type(segments) is tuple and len(segments) == 1
            and segments[0] is local_nodes and type(local_nodes) is tuple
            and type(canonical_nodes) is tuple and all(type(name) is str for name in local_nodes)
            and len(set(local_nodes)) == len(local_nodes)):
        regions = (canonical_nodes,)
    else:
        canonical = dict(zip(local_nodes, canonical_nodes, strict=True))
        regions = (tuple(map(canonical.__getitem__, nodes)) for nodes in segments)
    projected = []
    for names in regions:
        pool = None
        if include_pools:
            pools = _source_bound_pool_names(graph, names)
            if len(pools) != 1:
                raise ValueError("a local source capture segment must belong to exactly one worker pool")
            pool, = pools
        projected.append((pool, names))
    result = tuple(projected)
    if (cache is not None and all(type(name) is str for name in local_nodes)
            and all(type(name) is str for name in canonical_nodes)
            and all(type(nodes) is tuple and all(type(name) is str for name in nodes) for nodes in segments)):
        cache[key] = frame.base_nodes, local_nodes, canonical_nodes, segments, result
    return result


def _source_bound_topology(graph):
    """Private topology identity for consumers of a checked native frame."""
    if "_native_source_frame" in graph.__dict__:
        frame = graph.__dict__["_native_source_frame"]
        if type(frame) is _NativeSourceFrame and frame.owner() is not None:
            return frame.workload_contract[1:3]
    return graph.edges, graph.block_repeats


def _source_bound_execution_projection(graph):
    if "_compiled_mm_sites" in vars(graph) and vars(graph)["nodes"] is graph._nodes_by_id:
        binding = graph._compiled_mm_binding()
        if binding is None:
            return None
        original, selected = binding
        # The workload digest describes the DAG and routing. Launch policy
        # belongs to the separately encoded current kernel plan. Check the
        # replaced operators before using the original occurrence's ports.
        for name in selected:
            node, source = graph.node(name), original.node(name)
            if (node.node_id != name or node.kind is not OperatorType.LINEAR
                    or source.kind is not node.kind or node.pool_name != source.pool_name
                    or node.rank != source.rank):
                return None
        graph = original
    if "_eager_occurrence" in vars(graph):
        occurrence = graph._eager_occurrence
        if (type(occurrence) is not _EagerOccurrence or not occurrence.matches(graph)
                or occurrence.projection is None or "_native_source_frame" not in vars(occurrence.body)):
            return None
        frame = occurrence.body._native_source_frame
        if type(frame) is not _NativeSourceFrame or frame.owner() is None:
            return None
        saved = occurrence.projection
        if "source" not in saved:
            nodes, edges, repeats, node_count, edge_count = frame.workload_contract
            rename = occurrence.nodes.names.__getitem__
            saved["source"] = frame.workload_contract
            saved["contract"] = (tuple((rename(name), kind, pool, rank) for name, kind, pool, rank in nodes),
                tuple(OperatorEdge(rename(edge.source), rename(edge.destination), edge.kind)
                    for edge in edges), repeats, node_count, edge_count)
        if saved["source"] is not frame.workload_contract:
            return None
        routing = []
        for original in frame.routing_ids:
            name = occurrence.nodes.names[original]
            if name in occurrence.nodes.cache:
                attrs = occurrence.nodes.cache[name].attributes
            else:
                _, attrs = frame.fields(original)
            routing.append((name, attrs["moe_invocation_id"], attrs["tokens_per_expert"], attrs["routing_provenance"]))
        return saved["contract"], tuple(routing)
    if "_native_source_frame" not in graph.__dict__:
        if "_glm_decode_binding" not in graph.__dict__:
            return None
        from .traced_models import _decode_source_execution_projection
        return _decode_source_execution_projection(graph)
    frame = graph.__dict__["_native_source_frame"]
    if type(frame) is not _NativeSourceFrame or frame.owner() is None: return None
    routing = []
    for name in frame.routing_ids:
        _, attrs = frame.fields(name)
        routing.append((name,attrs["moe_invocation_id"],attrs["tokens_per_expert"],attrs["routing_provenance"]))
    return frame.workload_contract, tuple(routing)


def _source_bound_storage_projection(source, graph):
    if "_native_source_frame" not in graph.__dict__: return None
    frame = graph.__dict__["_native_source_frame"]
    traces = _source_frame_traces(source)
    recorded = source._recorded_graph[1] if type(source) is ForwardTrace else source._recorded_graph
    if (type(frame) is not _NativeSourceFrame or frame.owner() is None or recorded is not graph
            or len(traces) != len(frame.trace_references) or frame.storage_rows is None
            or any(trace is not reference() for trace,reference in zip(traces,frame.trace_references,strict=True))): return None
    rows = tuple((row[0], _source_activation_allocations(trace), len(trace._views),
        MappingProxyType(trace.workspace_capacity_bytes))
        for row, trace in zip(frame.storage_rows, traces, strict=True))
    return len(frame.ids), len(frame.workload_contract[1]), rows


def _source_local_expert_fields(graph):
    """Read rank-local weights and live provenance without publishing nodes.

    A variable scatter needs the complete collective sequence. Public views
    may have been edited and must be checked using the original graph.
    """
    if _BYPASS_REUSE.get():
        return None
    if "_eager_occurrence" in vars(graph):
        occurrence = graph._eager_occurrence
        if type(occurrence) is not _EagerOccurrence or occurrence.nodes.cache or not occurrence.matches(graph):
            return None
        graph = occurrence.body
    if "_native_source_frame" not in vars(graph):
        return None
    frame = graph._native_source_frame
    if (type(frame) is not _NativeSourceFrame or frame.owner() is None
            or frame.graph_reference() is not graph or frame.materialized is not None or frame.detached_nodes
            or any(nodes.cache for nodes in frame.node_maps)
            or frame.joined is not None and frame.joined.cache):
        return None
    joined = 0 if frame.joined is None else len(frame.joined.base)
    if len(frame.expert_inputs) != len(frame.routing_ids) + joined:
        # Some retained collectives have no writable slots. Check those
        # operations directly while their public nodes are still unobserved.
        for name in frame.expert_inputs:
            node = frame.base_nodes[name]
            if node.kind is not OperatorType.COLLECTIVE or frame.origins[name] == "collective":
                continue
            if (frame.origins[name] is not None or "operation" not in node.attributes
                    or node.attributes["operation"] == "reduce_scatterv"):
                return None
    if frame.joined is not None:
        if any("operation" not in node.attributes or node.attributes["operation"] == "reduce_scatterv"
               for node in frame.joined.base.values()):
            return None
        if (type(frame.joined.updates) is not _SourceParameterSlots
                or any("operation" in attrs for _, attrs in frame.joined.updates.packets)):
            return None
    return frame.local_expert_weights()


def _source_bound_node_sequence(graph, *, expert_binding=False, local_ports=False):
    """Read live nodes, limiting expert checks to the compiled MoE and collective sites."""
    if expert_binding and "_eager_occurrence" in vars(graph) and not _BYPASS_REUSE.get():
        occurrence = graph._eager_occurrence
        if local_ports and type(occurrence) is _EagerOccurrence and "_glm_decode_binding" in vars(occurrence.body):
            from .traced_models import _private_decode_program
            program = _private_decode_program(graph)
            if program is not None:
                return tuple(map(occurrence.body.node, program.expert_inputs))
        if (type(occurrence) is _EagerOccurrence and occurrence.matches(graph)
                and "_native_source_frame" in vars(occurrence.body)):
            frame = occurrence.body._native_source_frame
            if type(frame) is _NativeSourceFrame and frame.owner() is not None:
                if local_ports:
                    # A rank-local ownership check has no step-named output.
                    # Read its actual operands without publishing renamed copies.
                    return tuple(map(frame.node, frame.expert_inputs))
                return tuple(occurrence.nodes[occurrence.nodes.names[name]] for name in frame.expert_inputs)
    if "_native_source_frame" in graph.__dict__:
        frame = graph.__dict__["_native_source_frame"]
        if type(frame) is _NativeSourceFrame and frame.owner() is not None:
            if expert_binding:
                # Only kinds and positions are static. Read the current ranks,
                # routes, splits and operation attributes from the bound frame.
                return tuple(map(frame.node, frame.expert_inputs))
            return frame.nodes
    return graph.nodes


def _bind_native_source_parameters(program, cache_shape, rank_values, collective_values):
    """Execute the already validated source recipe on actual current fields."""
    traces = []
    for rank_program, (updates, cache) in zip(program.rank_programs, rank_values, strict=True):
        result = copy(rank_program.source)
        result._nodes = _source_rank_frame(rank_program, updates)
        if result._nodes is None:
            return None
        result._recorded_graph = (result._nodes, None)
        prefix = rank_program.prefix
        view = prefix._views[cache]
        allocations = {cache: replace(prefix._allocations[cache], size_bytes=prod(cache_shape) * view.element_bytes)}
        views = {cache: ForwardTrace._dense_view(cache, cache_shape, view.dtype)}
        if not _bind_native_storage(rank_program, result, allocations, views, fresh_cache=cache):
            result._allocations, result._views = dict(rank_program.source._allocations), dict(rank_program.source._views)
            rank_program._bind_storage_parameters(result, allocations, views, rank_program.prefix.source_captures)
            _seal_native_bound_storage(rank_program, result)
        result._captures = [_copy_capture_dicts(capture) for capture in result.source_captures]
        traces.append(result)
    if type(program) is ForwardSourceProgram:
        if collective_values or len(traces) != 1:
            raise ValueError("rank-local source parameters cannot contain collective updates")
        result, = traces
        result._recorded_graph = (result._nodes, _issue_source_frame(program, result, {}))
        return result
    result = copy(program.source)
    result.traces = tuple(traces)
    result._layouts = dict(program.source._layouts)
    result._contracts = _SourceFrameNodes(MappingProxyType(dict(program.source._contracts)), collective_values)
    joined = _SourceFrameNodes(MappingProxyType({name:program.graph.node(name) for name in collective_values}), collective_values)
    result._recorded_graph = _issue_source_frame(program, result, joined)
    return result


def _source_functions_unchanged(records):
    checks = source_checks()
    if checks is not None and checks.midlayer_function_bindings(records):
        return True
    for function, code, defaults, kwdefaults in records:
        if (function.__code__ is not code or function.__defaults__ != defaults
                or function.__kwdefaults__ != kwdefaults):
            return False
    return True


def _allows_empty_slot_cache(cls):
    """copyreg may memoize an empty list when no class in the MRO declares slots."""
    return type(cls) is type and all("__slots__" not in vars(base) for base in cls.__mro__)


def _source_classes_identical(records):
    checks = source_checks()
    return checks is not None and checks.midlayer_class_bindings(records)


# Issued frames read an already recorded graph. Builders retain the complete
# traced_models source guard; consumers validate only their execution surface.
def _native_consumer_source_unchanged():
    if not _node_update_source_unchanged(): return False
    namespace = globals()
    for name, value in _NATIVE_CONSUMER_GLOBALS:
        if name not in namespace or namespace[name] is not value:
            return False
    if (not _source_classes_identical(_NATIVE_CONSUMER_NAMESPACES)
            and not _consumer_members_unchanged()):
        return False
    return _source_functions_unchanged(_NATIVE_CONSUMER_FUNCTIONS)


def _consumer_members_unchanged():
    for name, cls, bases, keys, reader, values, identical in _NATIVE_CONSUMER_CLASSES:
        if cls.__bases__ != bases: return False
        namespace = vars(cls)
        if "__slotnames__" in namespace and _allows_empty_slot_cache(cls):
            if type(namespace["__slotnames__"]) is not list or namespace["__slotnames__"]: return False
            current_keys = namespace.keys() - {"__slotnames__"}
        else:
            current_keys = namespace.keys()
        if current_keys != keys: return False
        # The complete key-set check above also proves every declared absent
        # member stays absent. Read present members in C, then compare identity;
        # equality-overloaded descriptors cannot satisfy this source guard.
        if len(values) == 1:
            if reader(namespace) is not values[0]: return False
        elif values and not all(map(identical, reader(namespace), values)):
            return False
    return True


def _native_consumer_snapshot():
    from types import FunctionType
    declarations = (
        ('_NativeSourceFrame', tuple(vars(_NativeSourceFrame))),
        ('_EagerOccurrence', ('matches',)),
        ('_EagerPorts', ('ordered', '__getitem__', '__iter__')),
        ('_SourceFrameNodes', tuple(vars(_SourceFrameNodes))),
        ('_SourceParameterSlots', tuple(vars(_SourceParameterSlots))),
        ('_SourceFrameSequence', tuple(vars(_SourceFrameSequence))),
        ('_SourceFrameLookup', tuple(vars(_SourceFrameLookup))),
        ('_OverlayFields', tuple(vars(_OverlayFields))),
        ('_NativeStorageOverlay', tuple(vars(_NativeStorageOverlay))),
        ('StepOperatorGraph', tuple(vars(StepOperatorGraph))),
        ('OperatorNode', tuple(vars(OperatorNode))),
        ('MemoryAllocation', tuple(vars(MemoryAllocation))),
        ('Mapping', tuple(vars(Mapping))), ('Sequence', tuple(vars(Sequence))),
        ('ForwardTrace', ('source_capture', 'source_captures', 'workspace_capacity_bytes',
            'activation_allocations', 'event_order', 'allocations', 'views', 'graph',
            '_nodes', '_allocations', '_persistent_ids', '_events', '_views', '_captures', '_capture', '_recorded_graph')),
        ('ForwardCollectiveGroup', ('graph', '_recorded_graph', 'traces')),
        ('ForwardSourceProgram', ('graph', 'source', 'rank_programs', 'node_bindings', 'allocation_bindings', 'view_bindings', 'capture_bindings', 'collective_attribute_bindings', 'collective_geometry_bindings')),
        ('ForwardCollectiveSourceProgram', ('graph', 'source', 'rank_programs', 'node_bindings', 'allocation_bindings', 'view_bindings', 'capture_bindings', 'collective_attribute_bindings', 'collective_geometry_bindings')),
        ('ForwardPipelineSourceProgram', ('graph', 'source', 'rank_programs', 'node_bindings', 'allocation_bindings', 'view_bindings', 'capture_bindings', 'collective_attribute_bindings', 'collective_geometry_bindings')))
    classes, functions, namespaces = [], [], []
    for name, names in declarations:
        cls = globals()[name]; namespace = vars(cls)
        names = tuple(dict.fromkeys((*names, '__getattribute__', '__getattr__', '__setattr__')))
        allow_slots = _allows_empty_slot_cache(cls)
        if allow_slots:
            # Pickle may have populated this empty CPython cache before import.
            names = tuple(key for key in names if key != "__slotnames__")
        members = tuple((key, key in namespace, namespace[key] if key in namespace else None) for key in names)
        complete = {key: value for key, value in namespace.items() if key != "__slotnames__" or not allow_slots}
        namespaces.append((cls, cls.__bases__, complete, allow_slots))
        keys = frozenset(complete)
        present_names = tuple(key for key, present, _ in members if present)
        values = tuple(value for _, present, value in members if present)
        reader = operator.itemgetter(*present_names) if present_names else None
        classes.append((name, cls, cls.__bases__, keys, reader, values, operator.is_))
        for _, present, member in members:
            if present and type(member) is FunctionType: functions.append(member)
            elif present and type(member) is property:
                functions.extend(function for function in (member.fget, member.fset, member.fdel) if function is not None)
    names = ('_source_frame_traces', '_native_consumer_source_unchanged', '_source_functions_unchanged',
        '_source_classes_identical', '_consumer_members_unchanged', '_allows_empty_slot_cache',
        '_native_recipe_matches', '_source_bound_node_layout',
        '_source_bound_execution_projection', '_source_bound_storage_projection', '_source_bound_node_sequence',
        '_source_activation_allocations', '_source_bound_topology', '_source_bound_pool_names', '_source_capture_segments',
        '_unobserved_forward_pool', '_unobserved_source_frame',
        '_ep_source_owner', '_ep_source_token_domains', '_node_update_source_unchanged')
    global_functions = tuple((name, globals()[name]) for name in names)
    functions.extend(function for _, function in global_functions)
    bindings = global_functions + tuple((name, globals()[name]) for name, _ in declarations)
    return (tuple(classes), tuple(namespaces), bindings, tuple((function, function.__code__, function.__defaults__,
        None if function.__kwdefaults__ is None else dict(function.__kwdefaults__)) for function in functions))


(_NATIVE_CONSUMER_CLASSES, _NATIVE_CONSUMER_NAMESPACES,
    _NATIVE_CONSUMER_GLOBALS, _NATIVE_CONSUMER_FUNCTIONS) = _native_consumer_snapshot()
