"""Structured kernel calls and dependencies after workload lowering."""

from dataclasses import dataclass, field, fields, replace
from gc import get_referents
from itertools import chain, repeat
from operator import add, is_, itemgetter
from typing import Iterable, Iterator, Tuple
from collections.abc import Mapping
from types import MappingProxyType

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelSpec, PhysicalTransferConfig, validate_source_launches
from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import (
    CacheUpdateBindings, ElementwiseBindings, FusedMoEBindings, MemoryBindings, SparseAttentionBindings, TransferBindings,
)
from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
from .memory_bindings import SourceCallMemory, TraceMemoryContext


def is_host_engram_gather(spec: KernelSpec) -> bool:
    """Host lookup and local gather share a variant but reserve different ports."""
    return (spec.kind is KernelType.VECTOR and spec.variant == "gather"
            and "engram_lookup_layout" in spec.attributes)


@dataclass(frozen=True)
class KernelCall:
    call_id: str
    kernel_spec: KernelSpec
    pool_name: str
    rank: int
    resource: str
    source_node_ids: Tuple[str, ...]
    dependencies: Tuple[str, ...] = field(default_factory=tuple)
    memory_bindings: MemoryBindings | ElementwiseBindings | CacheUpdateBindings | SparseAttentionBindings | FusedMoEBindings | TransferBindings | None = None
    memory_source: SourceCallMemory | None = None
    memory_unbound_reason: str | None = None
    source_launches: Tuple[Tuple[str, LaunchConfig | PhysicalTransferConfig], ...] | None = None

    def __post_init__(self) -> None:
        self._validate_recipe(self.kernel_spec, self.source_launches)
        for name in ("call_id", "pool_name", "resource"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"kernel call {name} must be a non-empty string")
        if self.memory_source is not None:
            if type(self.memory_source) is not SourceCallMemory or self.memory_source.rank != self.rank:
                raise ValueError("kernel memory provenance requires its source rank")
            if self.source_node_ids != (self.memory_source.node_id,):
                raise ValueError("kernel memory provenance requires its actual source node")
        if self.memory_bindings is not None:
            if not isinstance(self.memory_bindings, (MemoryBindings, ElementwiseBindings, CacheUpdateBindings, SparseAttentionBindings, FusedMoEBindings, TransferBindings)):
                raise TypeError("kernel memory binding requires a typed source contract")
            if isinstance(self.memory_bindings, TransferBindings) and self.kernel_spec.kind is not KernelType.MEMCPY:
                raise ValueError("Serving byte-copy ports require a MEMCPY call")
            if (self.memory_source is None or self.memory_bindings.call_id != self.call_id
                    or self.memory_bindings.rank != self.rank or self.memory_unbound_reason is not None):
                raise ValueError("kernel memory binding identity or provenance mismatch")
        if self.memory_unbound_reason is not None and (type(self.memory_unbound_reason) is not str or not self.memory_unbound_reason):
            raise ValueError("unavailable memory bindings require an explicit reason")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError("kernel call rank must be an integer")
        if self.rank < 0:
            raise ValueError("kernel call rank cannot be negative")
        if not isinstance(self.source_node_ids, (list, tuple)):
            raise TypeError(
                "kernel call source_node_ids must be a list or tuple")
        object.__setattr__(self, "source_node_ids", tuple(self.source_node_ids))
        if (not self.source_node_ids
                or any(not isinstance(node_id, str) or not node_id
                       for node_id in self.source_node_ids)):
            raise ValueError(
                "kernel call source_node_ids must contain non-empty strings")
        if len(self.source_node_ids) != len(set(self.source_node_ids)):
            raise ValueError("kernel call source_node_ids must be unique")
        if not isinstance(self.dependencies, (list, tuple)):
            raise TypeError("kernel call dependencies must be a list or tuple")
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        if any(not isinstance(dependency, str) or not dependency
               for dependency in self.dependencies):
            raise ValueError(
                "kernel call dependencies must contain non-empty strings")


    def with_dependencies(self, dependencies):
        """Bind current resource predecessors to an already validated call."""
        if type(self) is not KernelCall or type(dependencies) is not tuple:
            raise TypeError("dependency binding requires a canonical call and immutable tuple")
        if any(not isinstance(name, str) or not name or name == self.call_id for name in dependencies):
            raise ValueError("kernel dependencies require preceding call identities")
        if dependencies == self.dependencies:
            return self
        result = object.__new__(KernelCall)
        result.__dict__.update(self.__dict__)
        object.__setattr__(result, "dependencies", dependencies)
        return result

    def bind_source_call(self, call_id, source_node_id, dependencies):
        """Instantiate a compiled one-node lowering recipe at its actual ports."""
        if (type(self) is not KernelCall or self.memory_source is not None
                or self.memory_bindings is not None or self.memory_unbound_reason is not None
                or len(self.source_node_ids) != 1):
            raise ValueError("source call recipes require one unbound canonical source node")
        if (not isinstance(call_id, str) or not call_id or not isinstance(source_node_id, str) or not source_node_id
                or type(dependencies) is not tuple):
            raise ValueError("source call binding requires current IDs and predecessor ports")
        for name in dependencies:
            if not isinstance(name, str) or not name or name == call_id:
                raise ValueError("source call binding requires current IDs and predecessor ports")
        result = object.__new__(KernelCall)
        result.__dict__.update(self.__dict__, call_id=call_id, source_node_ids=(source_node_id,),
            dependencies=dependencies)
        return result

    @staticmethod
    def _validate_recipe(spec, launches):
        validate_source_launches(launches)
        if not isinstance(spec, KernelSpec):
            raise TypeError("kernel call requires a KernelSpec")
        if (launches is not None and spec.source_launches is not None
                and launches != spec.source_launches):
            raise ValueError("call source launches disagree with its selected KernelSpec stages")

    def with_kernel_spec(self, kernel_spec):
        """Bind a validated spec without changing this call's execution lane."""
        # Ordinary compute calls have no attached stage list or transfer
        # topology to rebind. Check the actual lane at every occurrence,
        # including interleaved stages with different specs and parents.
        if type(self) is KernelCall and type(kernel_spec) is KernelSpec:
            old = self.kernel_spec
            if kernel_spec is old:
                return self
            if (self.source_launches is None and type(old) is KernelSpec
                    and kernel_spec.transfer is old.transfer is None
                    and kernel_spec.kind is not KernelType.VECTOR):
                if (kernel_spec.kind is not old.kind or kernel_spec.hardware_id != old.hardware_id
                        or "compute" != self.resource):
                    raise ValueError("spec binding changes call structure; compile a corresponding plan")
                return self._copy_binding(kernel_spec, None)
        return self._bind_spec(kernel_spec, self.source_launches, reselected=False)

    @staticmethod
    def _same_transfer_topology(old, new):
        # Variable collectives may resize payloads but cannot reorder participants.
        return old is new or (type(old) is type(new) and all(
            getattr(new, item.name) == getattr(old, item.name)
            for item in fields(old) if item.name != "bytes"
            and not (item.name == "partition_bytes" and old.operation in ("all_gatherv", "reduce_scatterv"))))

    def _bind_spec(self, kernel_spec, launches, *, reselected, checked_recipes=None):
        if type(self) is not KernelCall or type(kernel_spec) is not KernelSpec:
            raise TypeError("compiled call binding requires canonical KernelCall and KernelSpec")
        remember = False
        if reselected:
            # Every port checks its own lane. For an identical change of
            # compute specs the structure check also has identical inputs.
            pair = id(kernel_spec), id(launches)
            if checked_recipes is None or type(launches) is not tuple:
                self._validate_recipe(kernel_spec, launches)
            elif pair in checked_recipes:
                if (checked_recipes[pair][2] is self.kernel_spec and self.resource == "compute"
                        and (kernel_spec is not self.kernel_spec or launches is not self.source_launches)):
                    return self._copy_binding(kernel_spec, launches)
            else:
                self._validate_recipe(kernel_spec, launches)
                remember = all(type(stage) is tuple and type(stage[1]) in (LaunchConfig, PhysicalTransferConfig)
                               for stage in launches)
                if remember:
                    checked_recipes[pair] = kernel_spec, launches, None
        old = self.kernel_spec
        if kernel_spec is old and launches is self.source_launches:
            return self
        if not reselected and self.source_launches is not None and any(
                getattr(kernel_spec, name) != getattr(old, name)
                for name in ("shape", "dtype", "variant", "attributes", "source_launches")):
            raise ValueError("changing source-bound call geometry requires reselecting its source launches")
        self._validate_bound_lane(kernel_spec)
        if remember and kernel_spec.transfer is None and type(old) is KernelSpec:
            checked_recipes[pair] = kernel_spec, launches, old
        return self._copy_binding(kernel_spec, launches)

    def _validate_bound_lane(self, kernel_spec):
        """A fixed stage can change its work but must keep its execution ports."""
        old = self.kernel_spec
        if kernel_spec.transfer is None:
            resource = "compute"
        elif kernel_spec.kind is KernelType.COMMUNICATION:
            resource = kernel_spec.transfer.resource_id
        elif (kernel_spec.kind is KernelType.MEMCPY and self.resource == "compute"
                and kernel_spec.transfer.algorithm == "aclrt_sdma_d2d"):
            # Empty-suffix Cat runs on the ordered model stream. The
            # original transfer and its topology are checked below.
            resource = self.resource
        else:
            resource = kernel_spec.transfer.link
        if (kernel_spec.kind is not old.kind
                or kernel_spec.hardware_id != old.hardware_id
                or (kernel_spec.kind is KernelType.VECTOR
                    and is_host_engram_gather(kernel_spec) != is_host_engram_gather(old))
                or resource != self.resource):
            raise ValueError("spec binding changes call structure; compile a corresponding plan")
        old_transfer = old.transfer
        new_transfer = kernel_spec.transfer
        if (old_transfer is None) != (new_transfer is None):
            raise ValueError("spec binding changes transfer structure; compile a corresponding plan")
        if old_transfer is not new_transfer and not self._same_transfer_topology(old_transfer, new_transfer):
            raise ValueError("spec binding changes transfer topology; compile a corresponding plan")

    def _copy_binding(self, kernel_spec, launches):
        result = object.__new__(KernelCall)
        fields_by_name = dict.copy(self.__dict__)
        fields_by_name["kernel_spec"] = kernel_spec
        fields_by_name["source_launches"] = launches
        object.__setattr__(result, "__dict__", fields_by_name)
        if self.memory_source is not None:
            return TraceMemoryContext((self.memory_source,)).bind_call(result)
        return result


@dataclass(frozen=True, slots=True)
class _OccurrencePort:
    """Resolve a missing field once on this invocation's call."""

    name: str

    def __get__(self, call, owner=None):
        if call is None or "_site" not in call.__dict__:
            raise AttributeError(self.name)
        site = call._site
        if self.name == "dependencies":
            value = tuple(map(call._ports.ids.__getitem__, site.parents))
        elif self.name == "source_node_ids":
            value = (call._ports.prefix + site.node,)
        else:
            value = getattr(site, self.name)
        object.__setattr__(call, self.name, value)
        return value


# Install after dataclass processing to preserve the constructor and defaults.
# Non-data descriptors leave all materialized fields on the ordinary lookup path.
for _port_name in ("pool_name", "rank", "resource", "dependencies", "source_node_ids"):
    setattr(KernelCall, _port_name, _OccurrencePort(_port_name))
_SOURCE_NODE_PORT = vars(KernelCall)["source_node_ids"]
_SOURCE_PORT_READER = _OccurrencePort.__get__, _OccurrencePort.__get__.__code__
_RESOURCE_PORT = vars(KernelCall)["resource"]
_STAGE_VALIDATORS = (validate_source_launches, validate_source_launches.__code__,
                     is_host_engram_gather, is_host_engram_gather.__code__)


@dataclass(frozen=True)
class KernelBlockRepeat:
    """One predicted block plan with recurrence dependencies."""

    block_id: str
    call_ids: Tuple[str, ...]
    repeat_count: int
    feedback_dependencies: Tuple[Tuple[str, Tuple[str, ...]], ...]
    trace_node_ids: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id:
            raise ValueError("kernel block repeat ID must be non-empty")
        if not isinstance(self.call_ids, (list, tuple)):
            raise TypeError("kernel block repeat call IDs must be a sequence")
        call_ids = tuple(self.call_ids)
        if (not call_ids
                or any(not isinstance(call_id, str) or not call_id
                       for call_id in call_ids)):
            raise ValueError(
                "kernel block repeat call IDs must be non-empty strings")
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("kernel block repeat call IDs must be unique")
        if (isinstance(self.repeat_count, bool)
                or not isinstance(self.repeat_count, int)
                or self.repeat_count < 2):
            raise ValueError("kernel block repeat count must be an integer >= 2")
        if not isinstance(self.feedback_dependencies, (list, tuple)):
            raise TypeError(
                "kernel block feedback dependencies must be a sequence")
        feedback_dependencies = tuple(
            (destination, tuple(sources))
            for destination, sources in self.feedback_dependencies
        )
        known = set(call_ids)
        destinations = []
        for destination, sources in feedback_dependencies:
            if destination not in known:
                raise ValueError(
                    "kernel block feedback destination is outside the block")
            if (not sources
                    or any(source not in known for source in sources)):
                raise ValueError(
                    "kernel block feedback sources must be inside the block")
            destinations.append(destination)
        if len(destinations) != len(set(destinations)):
            raise ValueError(
                "kernel block feedback destinations must be unique")
        object.__setattr__(self, "call_ids", call_ids)
        object.__setattr__(
            self, "feedback_dependencies", feedback_dependencies)
        if not isinstance(self.trace_node_ids, (tuple, list)):
            raise TypeError("kernel repeat source trace must be a sequence")
        traces = tuple((name, tuple(occurrences)) for name, occurrences in self.trace_node_ids)
        names, logical = [], []
        for name, occurrences in traces:
            if (not isinstance(name, str) or not name or len(occurrences) != self.repeat_count
                    or occurrences[0] != name
                    or any(not isinstance(value, str) or not value for value in occurrences)):
                raise ValueError("kernel repeat source trace must cover every actual occurrence")
            names.append(name)
            logical.extend(occurrences)
        if len(names) != len(set(names)) or len(logical) != len(set(logical)):
            raise ValueError("kernel repeat source trace identities must be unique")
        object.__setattr__(self, "trace_node_ids", traces)


@dataclass(frozen=True, slots=True)
class _CallSite:
    name: str
    node: str
    parents: tuple[int, ...]
    pool_name: str
    rank: int
    resource: str


@dataclass(frozen=True, slots=True)
class _InvocationPorts:
    prefix: str
    ids: tuple[str, ...]


def _plain_transfer_field(value):
    if type(value) is tuple:
        return all(map(_plain_transfer_field, value))
    return value is None or type(value) is str or type(value) is int or type(value) is float or type(value) is bool


_SITE_RESOURCE = _CallSite.resource


@dataclass(frozen=True, slots=True)
class _RepeatedStageRows:
    """Positions of identical source selections on one alternate order."""

    heads: tuple[int, ...]
    expand: itemgetter
    calls: tuple[KernelCall, ...]
    peers: tuple[KernelCall, ...]

    @staticmethod
    def compile(calls, rows):
        # Keep positions and calls of the cold template only. Do not keep
        # the selections or any reference to a later issued plan.
        if any(type(call._site) is not _CallSite for call in calls):
            return None
        positions = {}
        heads, indices, first, peers = [], [], [], []
        offset = 0
        for i, row in enumerate(rows):
            if type(row) is not tuple:
                return None
            end = offset + len(row)
            if id(row) in positions:
                index, start = positions[id(row)]
            else:
                # Every transfer still compares its full topology in order.
                index, start = i, offset
                current = calls[offset:end]
                if all(call.kernel_spec.transfer is None for call in current):
                    positions[id(row)] = i, offset
                heads.append(i)
                first.extend(current)
            indices.append(index)
            peers.extend(calls[start:start + len(row)])
            offset = end
        if len(heads) == len(rows):
            return None
        return _RepeatedStageRows(tuple(heads), itemgetter(*indices), tuple(first), tuple(peers))

    def select(self, calls, rows):
        # A new expert split or a changed selection on just one layer
        # requires the full scan. Equality of two specs is insufficient.
        fields = vars(KernelCall)
        specs = vars(KernelSpec)
        if ("resource" not in fields or fields["resource"] is not _RESOURCE_PORT
                or _OccurrencePort.__get__ is not _SOURCE_PORT_READER[0]
                or _OccurrencePort.__get__.__code__ is not _SOURCE_PORT_READER[1]
                or "__getattribute__" in vars(_CallSite) or "resource" not in vars(_CallSite)
                or vars(_CallSite)["resource"] is not _SITE_RESOURCE
                or "__getattribute__" in vars(PhysicalTransferConfig)
                or "kind" in specs or "hardware_id" in specs or "attributes" in specs
                or "variant" not in specs or specs["variant"] is not None
                or "source_launches" not in specs or specs["source_launches"] is not None
                or validate_source_launches is not _STAGE_VALIDATORS[0]
                or validate_source_launches.__code__ is not _STAGE_VALIDATORS[1]
                or is_host_engram_gather is not _STAGE_VALIDATORS[2]
                or is_host_engram_gather.__code__ is not _STAGE_VALIDATORS[3]
                or not all(map(is_, rows, self.expand(rows)))):
            return None
        selected = tuple(map(rows.__getitem__, self.heads))
        if any(type(row) is not tuple for row in selected):
            return None
        # Even a unique row between two occurrences can run a callback
        # during recipe validation or a transfer topology comparison.
        for call, stage in zip(self.calls, chain.from_iterable(selected), strict=True):
            if type(stage) is not tuple or len(stage) != 3:
                return None
            spec, launches, lane = stage
            old = call.kernel_spec
            if (type(old) is not KernelSpec or type(spec) is not KernelSpec
                    or type(old.hardware_id) is not str or type(spec.hardware_id) is not str
                    or old.variant is not None and type(old.variant) is not str
                    or spec.variant is not None and type(spec.variant) is not str
                    or type(lane) is not str or type(call.resource) is not str):
                return None
            if old.transfer is not spec.transfer and (
                    "_same_transfer_topology" in vars(call)
                    or any(type(t) is not PhysicalTransferConfig
                           or not all(map(_plain_transfer_field, vars(t).values()))
                           for t in (old.transfer, spec.transfer))):
                return None
            # A proxy over a foreign mapping can run custom membership code.
            if old.variant == "gather" and spec is not old:
                for attrs in (old.attributes, spec.attributes):
                    if type(attrs) is not MappingProxyType:
                        return None
                    try:
                        targets = get_referents(attrs)
                    except PermissionError:
                        # Hosts can disallow heap inspection. In that case
                        # compare every gather in the original source order.
                        return None
                    if len(targets) != 1 or type(targets[0]) is not dict or any(type(k) is not str for k in attrs):
                        return None
            if launches is not None and (type(launches) is not tuple
                    or spec.source_launches is not None and spec.source_launches is not launches
                    or any(type(item) is not tuple or len(item) != 2
                           or type(item[1]) is not LaunchConfig and type(item[1]) is not PhysicalTransferConfig
                           for item in launches)):
                return None
        for call, peer in zip(calls, self.peers, strict=True):
            if call.kernel_spec is not peer.kernel_spec or call.resource is not peer.resource:
                return None
        return self.calls, selected


@dataclass(frozen=True, slots=True)
class _SourceSlots:
    """Ordered physical operands before the provider chooses launch stages.

    Each source operator has exactly one completion port. A provider can emit
    multiple calls for one operator. Only these additional stages and their
    local edges depend on the current selection.
    """

    prefix: str
    names: tuple[str, ...]
    slots: tuple[_CallSite, ...]
    incoming: tuple[tuple[int, ...], ...] | None = None

    @classmethod
    def from_graph(cls, graph, namespace, deployment):
        prefix = namespace + ":"
        folded = bool(graph.block_repeats)
        names = graph.summary_order() if folded else graph.topological_order()
        positions = {name: i for i, name in enumerate(names)}
        slots = []
        for name in names:
            node = graph.node(name)
            if not name.startswith(prefix) or node.rank not in deployment.worker_pools[node.pool_name].ranks:
                raise ValueError("source site lies outside the compiled pool or namespace")
            inputs = graph.predecessors(name)
            parents = tuple(map(positions.__getitem__, sorted(inputs) if folded else inputs))
            if any(index >= len(slots) for index in parents):
                raise ValueError("source program requires topologically ordered inputs")
            local = name[len(prefix):]
            resource = node.attributes["resource_id"] if "resource_id" in node.attributes else "compute"
            slots.append(_CallSite(local, local, parents, node.pool_name, node.rank, resource))
        return cls(prefix, names, tuple(slots))

    @classmethod
    def activate(cls, graph, namespace, pool, declared, required):
        """Select immutable sites by role and resolve only live dependencies.

        An idle rank still runs the backbone. Extra token slices, fills,
        restores and transfers have their own current occurrence sites.
        Their number and order can move any predecessor's completion.
        """
        prefix = namespace + ":"
        names = graph.summary_order() if graph.block_repeats else graph.topological_order()
        slots, incoming = [], []
        positions = {name: index for index, name in enumerate(names)}
        for name in names:
            node = graph.node(name)
            if not name.startswith(prefix) or node.pool_name != pool.name or node.rank not in pool.ranks:
                raise ValueError("distributed submission outside the declared worker pool")
            local = name[len(prefix):]
            resource = node.attributes["resource_id"] if "resource_id" in node.attributes else "compute"
            if local in declared:
                site, kind = declared[local]
                if site.rank != node.rank or site.resource != resource or node.kind is not kind:
                    raise ValueError("conditional source changed a declared call site")
            else:
                site = _CallSite(local, local, (), node.pool_name, node.rank, resource)
            slots.append(site)
            inputs = graph.predecessors(name)
            incoming.append(tuple(map(positions.__getitem__, sorted(inputs) if graph.block_repeats else inputs)))
        if not graph.block_repeats and not required.issubset(site.node for site in slots):
            raise ValueError("conditional source omitted a required decoder operation")
        return cls(prefix, names, tuple(slots), tuple(incoming))

    def bind(self, selections):
        sites, names, recipes, terminals, continuation = [], [], [], [], []
        for site, stages in zip(self.slots, selections, strict=True):
            if not stages:
                raise ValueError("a source submission must select at least one kernel")
            for index, stage in enumerate(stages):
                # Every stage shares its operator's static input and rank.
                # A continuation reads the previous stage on this invocation.
                sites.append(site)
                recipes.append(stage)
                names.append(site.name if len(stages) == 1 else f"{site.name}:{index}")
                continuation.append(index != 0)
            terminals.append(len(sites) - 1)
        ids = tuple(self.prefix + name for name in names)
        ports = _InvocationPorts(self.prefix, tuple(map(ids.__getitem__, terminals)))
        if self.incoming is not None:
            dependencies = iter(self.incoming)
        calls = []
        for i, (site, (spec, launches, resource)) in enumerate(zip(sites, recipes, strict=True)):
            KernelCall._validate_recipe(spec, launches)
            if not isinstance(resource, str) or not resource:
                raise ValueError("a selected kernel needs an execution resource")
            view = object.__new__(KernelCall)
            view.__dict__.update(_site=site, _ports=ports, call_id=ids[i], kernel_spec=spec, source_launches=launches)
            if continuation[i]:
                object.__setattr__(view, "dependencies", (ids[i - 1],))
            elif self.incoming is not None:
                object.__setattr__(view, "dependencies", tuple(map(ports.ids.__getitem__, next(dependencies))))
            if resource != site.resource:
                object.__setattr__(view, "resource", resource)
            calls.append(view)
        plan = PhysicalKernelPlan(calls)
        by_id = {name: i for i, name in enumerate(ids)}
        order = tuple(by_id[c.call_id] for c in plan.topological_order())
        object.__setattr__(plan, "_source_sites", _SourceSites(self.prefix, tuple(sites), order,
            tuple(terminals), tuple(names), tuple(continuation), self.incoming))
        object.__setattr__(plan, "_site_calls", plan.calls)
        object.__setattr__(plan, "_site_order", plan.topological_order())
        return plan

    def _stage_inputs(self, plan):
        """Recover the source's ordered, unbound stages from its checked cold plan."""
        selected = {}
        previous = None
        for call in plan.calls:
            if (type(call) is not KernelCall or call.memory_source is not None
                    or call.memory_bindings is not None or call.memory_unbound_reason is not None
                    or len(call.source_node_ids) != 1):
                return None
            name, = call.source_node_ids
            if name != previous:
                if len(selected) == len(self.names) or name != self.names[len(selected)]:
                    return None
                selected[name] = []
                previous = name
            selected[name].append((call.kernel_spec, call.source_launches, call.resource))
        return selected if len(selected) == len(self.names) else None

    def reselect(self, selections, previous, *, issue=None):
        """Keep one alternate stage order for a ragged source invocation."""
        if _BYPASS_REUSE.get() or not _binding_source_intact():
            plan = self.bind(selections)
            return (plan if issue is None else plan._bind_source_namespace(*issue)), None
        selections = tuple(selections)
        widths = tuple(map(len, selections))
        # A completion port moves even if the total call count stays fixed.
        # The source also owns rank assignments and ordered parent positions.
        if previous is not None and previous[0] is self and previous[1] == widths:
            current = self._rebind_stages(previous[2], selections, issue=issue)
            if current is not None:
                return current, previous
        plan = self.bind(selections)
        plan._ensure_schedule_structure_token()
        if issue is not None and plan._transfer_positions() is not None:
            pattern = _RepeatedStageRows.compile(plan.calls, selections)
            if pattern is not None:
                object.__setattr__(plan, "_repeated_stage_rows", pattern)
        return (plan if issue is None else plan._bind_source_namespace(*issue)), (self, widths, plan)

    @staticmethod
    def _rebind_stages(template, selections, *, issue=None):
        transfers = template._transfer_positions()
        if transfers is None:
            return None
        checks, rows = template.calls, selections
        if issue is not None and "_repeated_stage_rows" in vars(template):
            selected = template._repeated_stage_rows.select(checks, rows)
            if selected is not None:
                checks, rows = selected
        calls = []
        for call, (spec, launches, lane) in zip(checks, chain.from_iterable(rows), strict=True):
            old = call.kernel_spec
            if type(lane) is not str or call.resource != lane:
                return None
            if spec is not old and (type(spec) is not KernelSpec or spec.kind is not old.kind
                    or spec.hardware_id != old.hardware_id or spec.variant != old.variant
                    or (spec.transfer is not old.transfer and not call._same_transfer_topology(old.transfer, spec.transfer))
                    or (spec.kind is KernelType.VECTOR and is_host_engram_gather(old) != is_host_engram_gather(spec))):
                return None
            KernelCall._validate_recipe(spec, launches)
            if issue is None:
                calls.append(call if spec is old and launches is call.source_launches else call._copy_binding(spec, launches))

        if issue is not None:
            return template._bind_source_namespace(*issue, stages=selections)

        # Only the graph and lane order survive. Install the newly selected
        # specs in both orders and recheck submission groups on issuance.
        sites = template._source_sites
        rows = tuple(calls)
        order = tuple(map(rows.__getitem__, sites.order))
        plan = object.__new__(PhysicalKernelPlan)
        plan.__dict__.update(calls=rows, block_repeats=(), memory_context=None,
            _last_wave=template._last_wave, _source_sites=sites, _site_calls=rows, _site_order=order,
            _schedule_structure_token=template._schedule_structure_token)
        plan._set_call_order(order, transfers)
        plan._link_submission_slots(template)
        return plan


@dataclass(frozen=True, slots=True)
class _SourceSites:
    """The topology and local names of an unbound program, in call order."""

    prefix: str
    sites: tuple[_CallSite, ...]
    order: tuple[int, ...]
    port_positions: tuple[int, ...] = ()
    names: tuple[str, ...] = ()
    continuation: tuple[bool, ...] = ()
    # A conditional occurrence can change parents without changing the
    # operations. Keep its completion ports through namespace binding.
    incoming: tuple[tuple[int, ...], ...] | None = None

    @classmethod
    def compile(cls, plan, prefix):
        def suffix(name):
            if not name.startswith(prefix):
                raise ValueError("kernel identity is outside its recorded source")
            return name[len(prefix):]

        if "_source_layout" in vars(plan) and "_source_layout_namespace" not in vars(plan):
            order, _ = plan._source_layout
            if not all(name.startswith(prefix) for name in order):
                raise ValueError("logical identity is outside its recorded source")
        positions = {c.call_id: i for i, c in enumerate(plan.calls)}
        sites = []
        for call in plan.calls:
            if (type(call) is not KernelCall or call.memory_source is not None
                    or call.memory_bindings is not None or call.memory_unbound_reason is not None
                    or len(call.source_node_ids) != 1):
                raise ValueError("source call recipes require one unbound canonical source node")
            sites.append(_CallSite(suffix(call.call_id), suffix(call.source_node_ids[0]),
                tuple(map(positions.__getitem__, call.dependencies)), call.pool_name, call.rank, call.resource))
        return cls(prefix, tuple(sites), tuple(positions[c.call_id] for c in plan._topological_calls))

    def reissue(self, calls, sources, previous):
        """Rebind changes to the same unbound sites under the same public names."""
        current = list(previous)
        changed = []
        for index, (call, source, view) in enumerate(zip(calls, sources, previous, strict=True)):
            # The selected resource can override the site's declaration.
            # Check every lane, even when the same immutable inputs recur.
            if call.resource is not view.resource:
                return None
            if call is source:
                continue
            if (view.memory_source is not None or view.memory_bindings is not None
                    or view.memory_unbound_reason is not None):
                return None
            current[index] = view._copy_binding(call.kernel_spec, call.source_launches)
            changed.append(index)
        return tuple(current), tuple(map(current.__getitem__, self.order)), tuple(changed)

    def bind(self, calls, prefix, input_ports, bind_input, *, nested_sites=None, stages=None):
        ids = (tuple(map(add, repeat(prefix), self.names)) if self.names else
            tuple(prefix + site.name for site in self.sites))
        if nested_sites:
            # Some collective IDs contain the step twice. Bind the source
            # port first, preserving provider stage suffixes and parent slots.
            nested = {name[len(self.prefix):]: value for name, value in nested_sites.items()}
            ids = tuple(nested[site.node] + name[len(prefix) + len(site.node):]
                if site.node in nested else name for site, name in zip(self.sites, ids, strict=True))
        ports = _InvocationPorts(prefix, tuple(map(ids.__getitem__, self.port_positions)) if self.port_positions else ids)
        # A bound input can supply its own call. Otherwise allocate the final
        # tuple of fresh occurrences directly, without an intermediate list.
        if input_ports:
            current = []
            views = repeat(None, len(ids))
        else:
            current = views = tuple(map(object.__new__, repeat(KernelCall, len(ids))))
        active = iter(self.incoming) if self.incoming is not None else None
        continuation = self.continuation or repeat(False, len(ids))
        previous = None
        if stages is not None:
            calls = chain.from_iterable(stages)
        for view, site, name, call, internal in zip(views, self.sites, ids, calls, continuation, strict=True):
            if active is not None and not internal:
                parents = next(active)
            if view is None:
                if call.source_node_ids[0] in input_ports:
                    if active is None:
                        parents = site.parents
                    current.append(bind_input(name, call.kernel_spec, site.pool_name, site.rank, call.resource,
                        prefix + site.node, (previous,) if internal else tuple(ports.ids[index] for index in parents),
                        launches=call.source_launches))
                    previous = name
                    continue
                view = object.__new__(KernelCall)
                current.append(view)
            fields_by_name = view.__dict__
            fields_by_name["_site"] = site
            fields_by_name["_ports"] = ports
            fields_by_name["call_id"] = name
            if stages is not None:
                fields_by_name["kernel_spec"], fields_by_name["source_launches"], resource = call
                if resource != site.resource:
                    fields_by_name["resource"] = resource
            else:
                fields_by_name["kernel_spec"] = call.kernel_spec
                fields_by_name["source_launches"] = call.source_launches
                if "resource" in call.__dict__:
                    fields_by_name["resource"] = call.resource
            if nested_sites and site.node in nested:
                fields_by_name["source_node_ids"] = (nested[site.node],)
            if internal:
                fields_by_name["dependencies"] = (previous,)
            elif active is not None:
                fields_by_name["dependencies"] = tuple(map(ports.ids.__getitem__, parents))
            previous = name
        return tuple(current), tuple(map(current.__getitem__, self.order))


def _static_transfer_fields():
    return ("__getattribute__" not in vars(KernelCall) and "kernel_spec" not in vars(KernelCall)
        and "__getattribute__" not in vars(KernelSpec) and KernelSpec.transfer is None)


def _canonical_transfer_positions(calls, start=0):
    """Index transfers in insertion order during the schedule's type check."""
    positions = []
    for i, call in enumerate(calls, start):
        if (type(call) is not KernelCall or type(call.call_id) is not str
                or type(call.kernel_spec) is not KernelSpec):
            return None
        transfer = call.kernel_spec.transfer
        if transfer is not None:
            if type(transfer) is not PhysicalTransferConfig:
                return None
            positions.append(i)
    return tuple(positions)


@dataclass(frozen=True)
class PhysicalKernelPlan:
    calls: Tuple[KernelCall, ...]
    block_repeats: Tuple[KernelBlockRepeat, ...]
    memory_context: TraceMemoryContext | None = None
    _topological_calls: Tuple[KernelCall, ...] = field(
        init=False, repr=False, compare=False)

    def __init__(self, calls: Iterable[KernelCall],
                 block_repeats: Iterable[KernelBlockRepeat] = (), *,
                 memory_context: TraceMemoryContext | None = None):
        if memory_context is not None and type(memory_context) is not TraceMemoryContext:
            raise TypeError("kernel plan memory context must be a trace receipt")
        object.__setattr__(self, "memory_context", memory_context)
        call_tuple = tuple(calls)
        block_repeat_tuple = tuple(block_repeats)
        if not call_tuple:
            raise ValueError("PhysicalKernelPlan requires at least one kernel call")
        if any(not isinstance(call, KernelCall) for call in call_tuple):
            raise TypeError("PhysicalKernelPlan requires KernelCall objects")
        positions = {call.call_id: index for index, call in enumerate(call_tuple)}
        if len(positions) != len(call_tuple):
            raise ValueError("kernel call IDs must be unique")
        for call in call_tuple:
            for dependency in call.dependencies:
                if dependency not in positions:
                    unknown = set(call.dependencies) - positions.keys()
                    raise ValueError(f"kernel call has unknown dependencies: {sorted(unknown)}")
                if dependency == call.call_id:
                    raise ValueError("kernel calls cannot depend on themselves")
        if any(
                not isinstance(repeat, KernelBlockRepeat)
                for repeat in block_repeat_tuple):
            raise TypeError(
                "PhysicalKernelPlan block repeats require KernelBlockRepeat objects")
        block_ids = [repeat.block_id for repeat in block_repeat_tuple]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("kernel block repeat IDs must be unique")
        repeated_call_ids = []
        for repeat in block_repeat_tuple:
            unknown = set(repeat.call_ids).difference(positions)
            if unknown:
                raise ValueError(
                    "kernel block repeat references unknown calls: "
                    f"{sorted(unknown)}")
            repeated_call_ids.extend(repeat.call_ids)
            if repeat.trace_node_ids:
                template_sources = {source for call_id in repeat.call_ids
                    for source in call_tuple[positions[call_id]].source_node_ids}
                if {name for name, _ in repeat.trace_node_ids} != template_sources:
                    raise ValueError("kernel repeat source trace must cover every template source")
            feedback_by_destination = {
                destination: sources
                for destination, sources in repeat.feedback_dependencies
            }
            repeated = set(repeat.call_ids)
            for call_id in repeat.call_ids:
                call = call_tuple[positions[call_id]]
                external_dependencies = tuple(
                    dependency for dependency in call.dependencies
                    if dependency not in repeated
                )
                if external_dependencies and call_id not in feedback_by_destination:
                    raise ValueError(
                        "kernel block external dependency lacks feedback: "
                        f"{call_id!r}")
                if (not external_dependencies
                        and call_id in feedback_by_destination):
                    raise ValueError(
                        "kernel block feedback has no first-iteration "
                        f"dependency: {call_id!r}")
        logical_sources = tuple(source for repeat in block_repeat_tuple
            for _, occurrences in repeat.trace_node_ids for source in occurrences)
        repeated = set(repeated_call_ids)
        if logical_sources:
            unrepeated_sources = {source for call in call_tuple if call.call_id not in repeated
                for source in call.source_node_ids}
            if (len(logical_sources) != len(set(logical_sources))
                    or set(logical_sources).intersection(unrepeated_sources)):
                raise ValueError("kernel repeat source occurrences overlap another source region")
        if len(repeated_call_ids) != len(set(repeated_call_ids)):
            raise ValueError(
                "kernel calls cannot belong to multiple block repeats")
        object.__setattr__(self, "calls", call_tuple)
        object.__setattr__(self, "block_repeats", block_repeat_tuple)
        self._set_call_order(self._compute_topological_order(positions))

    def _set_call_order(self, ordered, transfers=None):
        object.__setattr__(self, "_topological_calls", ordered)
        object.__setattr__(self, "_checked_orders", (self.calls, ordered, transfers))

    def _transfer_positions(self):
        """Only positions survive binding. Read every path and payload anew."""
        if (type(self) is not PhysicalKernelPlan or self.block_repeats or self.memory_context is not None
                or "_checked_orders" not in vars(self) or _BYPASS_REUSE.get()):
            return None
        rows, order, transfers = self._checked_orders
        if (transfers is None or rows is not self.calls or order is not self._topological_calls
                or not _binding_source_intact() or not _static_transfer_fields()):
            return None
        return transfers

    def _link_submission_slots(self, template):
        # Only positions survive a rename or a deployment. The partition
        # must match every current spec, launch tuple and memory binding.
        if "_renamed_slots" not in vars(template):
            object.__setattr__(template, "_renamed_slots", _SubmissionSlots(range(len(self.calls))))
        object.__setattr__(self, "_renamed_slots", template._renamed_slots)

    def _bind_transfer_calls(self, updates):
        """Install deployment paths without inheriting unbound schedule or price projections."""
        rows = list(self.calls)
        for index, call in updates.items():
            rows[index] = call
        # Insertion order and data edges determine every Kahn wave, including
        # ties. Replacing paths can change resources, never the wave order.
        if (type(updates) is not dict or self.block_repeats
                or "_checked_orders" not in vars(self) or "_last_wave" not in vars(self)
                or self._checked_orders[0] is not self.calls
                or self._checked_orders[1] is not self._topological_calls
                or not _binding_source_intact() or _BYPASS_REUSE.get()
                or any(type(call) is not KernelCall or call.call_id != self.calls[i].call_id
                       or call.dependencies != self.calls[i].dependencies for i, call in updates.items())):
            return replace(self, calls=rows)

        if "_binding_slots" in vars(self):
            ordered = list(self._topological_calls)
            for index, call in updates.items():
                slot = self._binding_slots[index]
                if ordered[slot] is not self.calls[index]:
                    return replace(self, calls=rows)
                ordered[slot] = call
            ordered = tuple(ordered)
        elif "_renamed_permutation" in vars(self):
            # The rename issued this exact order from insertion positions.
            # Reapply it to the installed paths without walking all IDs.
            ordered = tuple(map(rows.__getitem__, self._renamed_permutation))
        else:
            changed = {call.call_id: call for call in updates.values()}
            ordered = tuple(changed[c.call_id] if c.call_id in changed else c for c in self._topological_calls)
        result = object.__new__(PhysicalKernelPlan)
        object.__setattr__(result, "calls", tuple(rows))
        object.__setattr__(result, "block_repeats", self.block_repeats)
        object.__setattr__(result, "memory_context", self.memory_context)
        object.__setattr__(result, "_last_wave", self._last_wave)
        transfers = self._transfer_positions()
        # A partial replacement does not prove that the other paths are absent.
        if transfers is not None and (tuple(updates) != transfers or any(
                type(call.kernel_spec) is not KernelSpec or type(call.kernel_spec.transfer) is not PhysicalTransferConfig
                for call in updates.values())):
            transfers = None
        result._set_call_order(ordered, transfers)
        # The source proves the two orders and the compute lanes only. Keep
        # every transfer position, including unchanged local copies, so the
        # device scheduler can check the actual installed paths on each use.
        if self.memory_context is None:
            extension = self.terminal_extension()
            body, tail = (self, ()) if extension is None else extension
            binding = _bound_kernel_spec_projection(body)
            template = body if binding is None else binding[0]
            origin = template._terminal_body_token()
            current = body._schedule_structure_token if "_schedule_structure_token" in vars(body) else None
            if "_terminal_device_wave" in vars(self):
                # A renamed body retains no calls here. Its token proves
                # only the prefix, never the sink IDs or their parents.
                token, prefix_rows, order, appended = self._terminal_device_wave
                if prefix_rows is self.calls and order is self._topological_calls:
                    origin, tail = token, appended
            if origin is not None and (body is template or current is template._schedule_structure_token):
                object.__setattr__(result, "_deployment_order",
                    (origin, current, tuple(updates), result.calls, ordered, len(tail)))
                if tail and "_submission_prefix" in vars(self):
                    object.__setattr__(result, "_submission_prefix", self._submission_prefix)
                elif (tail and binding is not None and transfers is not None
                        and "_renamed_slots" in vars(template)):
                    # A deployment can change every transfer, including the
                    # sinks. Recheck *all* body members against the existing
                    # partition, then group this deployment's actual tail.
                    object.__setattr__(result, "_submission_prefix", template._renamed_slots)
                if not tail:
                    result._link_submission_slots(template)
                    # A deployment can rewrite every transfer. A checked
                    # reissue also identifies the unchanged public calls.
                    if binding is None and "_submission_edits" in vars(self):
                        binding = _checked_spec_projection(self, self._submission_edits)
                    if (binding is not None and transfers is not None and "call_id" not in vars(KernelCall)
                            and self._binding_slots is binding[0]._binding_slots
                            and all(call.call_id is self.calls[i].call_id for i, call in updates.items())):
                        object.__setattr__(result, "_submission_edits",
                            _BoundSpecProjection(result, *binding))
        return result

    @property
    def logical_call_count(self) -> int:
        return len(self.calls) + sum(
            (repeat.repeat_count - 1) * len(repeat.call_ids)
            for repeat in self.block_repeats
        )

    @property
    def memory_binding_coverage(self):
        """Explicit coverage of source-owned bindings, including folded calls."""
        if self.memory_context is None:
            return {"bound_logical_calls": 0, "total_logical_calls": self.logical_call_count,
                "complete": self.logical_call_count == 0,
                "unavailable": {"source_trace_not_supplied": self.logical_call_count}}
        bound, unavailable = 0, {}
        # Count actual occurrences: a representative cannot prove that every
        # folded layer has the same source port geometry or storage mapping.
        for call in self.logical_calls():
            if call.memory_bindings is not None:
                bound += 1
            else:
                reason = call.memory_unbound_reason
                if reason is None:
                    raise ValueError("source memory coverage requires an explicit unavailable reason")
                unavailable[reason] = (unavailable[reason] if reason in unavailable else 0) + 1
        return {"bound_logical_calls": bound, "total_logical_calls": self.logical_call_count,
            "complete": bound == self.logical_call_count, "unavailable": unavailable}

    def logical_calls(self):
        """Yield complete source-derived calls without expanding normal summaries.

        Legacy hand-authored repeats may omit source traces; callers asking
        for actual source identities must then receive an explicit refusal.
        """
        if "_source_layout" not in vars(self):
            yield from self._expanded_calls()
            return
        # Submission order and source order have different tie breaks.
        # The on-demand logical view follows the full source graph, including
        # parallel ranks and the original stage order within each operator.
        order, predecessors = self._source_layout
        if "_source_layout_namespace" in vars(self):
            original, target = self._source_layout_namespace
            names = {node: target + node[len(original):] for node in order}
            if "_nested_sites" in vars(self):
                names.update(self._nested_sites)
            order = names.values()
            predecessors = {names[node]: tuple(map(names.__getitem__, parents))
                for node, parents in predecessors.items()}
        groups = {name: [] for name in order}
        for call in self._expanded_calls():
            name, = call.source_node_ids
            groups[name].append(call)
        if any(not group for group in groups.values()):
            raise ValueError("expanded kernel calls do not cover the source graph")
        for name, group in groups.items():
            first = group[0]
            expected = tuple(groups[parent][-1].call_id for parent in predecessors[name])
            if expected != first.dependencies:
                if sorted(expected) != sorted(first.dependencies):
                    raise ValueError("expanded kernel dependencies disagree with source edges")
                group[0] = first.with_dependencies(expected)
            yield from group

    def _expanded_calls(self):
        if not self.block_repeats:
            yield from self.calls
            return
        by_id = {call.call_id: call for call in self.calls}
        owners, source_maps, feedback = {}, {}, {}
        for repeat in self.block_repeats:
            if not repeat.trace_node_ids:
                raise NotImplementedError("logical source calls require repeat trace_node_ids")
            source_maps[repeat.block_id] = dict(repeat.trace_node_ids)
            feedback[repeat.block_id] = dict(repeat.feedback_dependencies)
            for name in repeat.call_ids:
                owners[name] = repeat

        def identity(name, occurrence):
            call = by_id[name]
            repeat = owners[name]
            primary = call.source_node_ids[0]
            if not call.call_id.startswith(primary):
                raise NotImplementedError("source call identity is not derived from its primary node")
            return source_maps[repeat.block_id][primary][occurrence] + call.call_id[len(primary):]

        def final_identity(name):
            return identity(name, owners[name].repeat_count - 1) if name in owners else name

        emitted = set()
        for call in self.calls:
            if call.call_id not in owners:
                yield replace(call, dependencies=tuple(final_identity(name) for name in call.dependencies))
                continue
            repeat = owners[call.call_id]
            if repeat.block_id in emitted:
                continue
            emitted.add(repeat.block_id)
            members = tuple(by_id[name] for name in repeat.call_ids)
            for occurrence in range(repeat.repeat_count):
                for member in members:
                    dependencies = []
                    inserted_feedback = False
                    for name in member.dependencies:
                        if name in owners and owners[name] is repeat:
                            dependencies.append(identity(name, occurrence))
                        elif occurrence == 0:
                            dependencies.append(final_identity(name))
                        elif not inserted_feedback:
                            dependencies.extend(identity(previous, occurrence - 1)
                                for previous in feedback[repeat.block_id][member.call_id])
                            inserted_feedback = True
                    logical = KernelCall(identity(member.call_id, occurrence), member.kernel_spec,
                        member.pool_name, member.rank, member.resource,
                        tuple(source_maps[repeat.block_id][name][occurrence] for name in member.source_node_ids),
                        tuple(dependencies), source_launches=member.source_launches)
                    if self.memory_context is not None:
                        logical = self.memory_context.bind_call(logical)
                    elif member.memory_source is not None or member.memory_bindings is not None:
                        raise ValueError("repeated memory bindings require actual occurrence source receipts")
                    yield logical

    def __iter__(self) -> Iterator[KernelCall]:
        return iter(self.calls)

    def topological_order(self) -> Tuple[KernelCall, ...]:
        return self._topological_calls

    def _issued_call_ids(self, calls):
        """Return this issuance's checked names while both call orders are intact."""
        if (type(self) is not PhysicalKernelPlan or "_issued_names" not in self.__dict__
                or _BYPASS_REUSE.get() or not _binding_source_intact()
                or "__getattribute__" in vars(KernelCall) or "call_id" in vars(KernelCall)):
            return None
        rows, order, names, _, _ = self._issued_names
        if rows is self.calls and order is calls is self._topological_calls:
            return names
        return None

    def _issued_prediction_groups(self, calls, predictions):
        """Check that every current prediction still matches its representative."""
        names = self._issued_call_ids(calls)
        if names is None or type(predictions) is not dict or len(predictions) != len(names):
            return None
        _, _, _, groups, first = self._issued_names
        # Side streams and public callers may replace just one result. Only
        # a repeated group needs expansion, so itemgetter has multiple keys.
        if (first is None or not all(map(is_, names, predictions))
                or not all(map(is_, itemgetter(*first)(predictions), predictions.values()))):
            return None
        return groups, names, first

    def _issued_kernel_specs(self):
        """One spec per checked submission group of this exact plan."""
        order = self._topological_calls
        if self._issued_call_ids(order) is None or "kernel_spec" in vars(KernelCall):
            return None
        return (order[index].kernel_spec for index, _ in self._issued_names[3])

    def covers_call_ids(self, values):
        """Check actual submissions against the same immutable bound ID set."""
        if type(values) is dict:
            if "_issued_names" in self.__dict__:
                names = self._issued_call_ids(self._topological_calls)
                if names is not None and len(names) == len(values) and all(map(is_, names, values)):
                    return True
            if _bound_kernel_spec_projection(self) is not None:
                return self._binding_positions.keys() == values.keys()
        return set(values) == {call.call_id for call in self.calls}

    def _prepare_source_sites(self, prefix):
        if ("_source_sites" not in vars(self) or self._source_sites.prefix != prefix
                or self._site_calls is not self.calls or self._site_order is not self._topological_calls):
            object.__setattr__(self, "_source_sites", _SourceSites.compile(self, prefix))
            object.__setattr__(self, "_site_calls", self.calls)
            object.__setattr__(self, "_site_order", self._topological_calls)
        return self._source_sites

    def _bind_source_namespace(self, source, target, *, input_ports=(), bind_input=None, nested_sites=None,
                               projection=None, stages=None):
        """Reissue the same unbound DAG with this eager invocation's names."""
        if self.memory_context is not None or not source or not target:
            raise ValueError("source occurrence must be bound before request memory")
        if stages is not None and (input_ports or nested_sites or projection is not None or self.block_repeats):
            raise ValueError("direct stage binding requires an unbound source with a single namespace")

        def qualify(name):
            if not name.startswith(source):
                raise ValueError("kernel identity is outside its recorded source")
            if nested_sites and name in nested_sites:
                return nested_sites[name]
            return target + name[len(source):]

        # A uniform prefix substitution is a bijection. The validated
        # predecessor and topological orders survive even for parallel ties.
        binding = _bound_kernel_spec_projection(self)
        template = self if binding is None else binding[0]
        sites = template._prepare_source_sites(source)
        # A capture may recur as its KV lengths advance. A checked spec
        # binding keeps the lanes and parents but can change any recipe.
        retain = (projection is not None and binding is not None and not input_ports
            and not nested_sites and not self.block_repeats and sites.incoming is None
            and type(source) is str and type(target) is str and not _BYPASS_REUSE.get())
        issued = changed = origin = None
        if retain and "calls" in projection:
            last, name, rows, first, edits = projection["calls"]
            if last is sites and name == target:
                issued = sites.reissue(self.calls, *rows)
                if issued is not None:
                    calls, ordered, changed = issued
                    if edits == changed:
                        origin = first
        # A callback can consume a mutable port collection. Never read a
        # custom collection just to decide whether to carry a proof forward.
        direct = type(input_ports) in (tuple, frozenset, list, set, dict) and not input_ports
        if issued is None:
            calls, ordered = sites.bind(self.calls, target, input_ports, bind_input, nested_sites=nested_sites,
                                        stages=stages)
        names = {old.call_id: new.call_id for old, new in zip(self.calls, calls, strict=True)} if self.block_repeats else {}
        result = object.__new__(PhysicalKernelPlan)
        object.__setattr__(result, "calls", calls)
        result._set_call_order(ordered, None if input_ports or not direct else self._transfer_positions())
        # Renaming preserves Kahn waves as well as their order. A later
        # DMA can still depend on the final wave of the renamed body.
        if "_last_wave" in vars(self):
            object.__setattr__(result, "_last_wave", frozenset(map(qualify, self._last_wave)))
        object.__setattr__(result, "memory_context", None)
        repeats = self.block_repeats
        object.__setattr__(result, "block_repeats", repeats if not repeats else tuple(KernelBlockRepeat(
            qualify(block.block_id), tuple(map(names.__getitem__, block.call_ids)), block.repeat_count,
            tuple((names[dest], tuple(map(names.__getitem__, deps))) for dest, deps in block.feedback_dependencies),
            tuple((qualify(node), tuple(map(qualify, rows))) for node, rows in block.trace_node_ids))
            for block in repeats))
        if retain:
            # Reissuing the same edits preserves every other call by identity.
            # A different set starts a fresh run without linking prior plans.
            object.__setattr__(result, "_binding_slots", self._binding_slots)
            if origin is None or origin._binding_slots is not self._binding_slots:
                origin = result
            else:
                object.__setattr__(result, "_submission_edits", _BoundSpecProjection(result, origin, changed))
            projection["calls"] = sites, target, (self.calls, calls), origin, changed
        if (not self.block_repeats and "_schedule_structure_token" in self.__dict__
                and self._schedule_structure_token is not None and ("_bound_spec_projection" not in self.__dict__
                    or _bound_kernel_spec_projection(self) is not None)):
            # The bijection preserves positions and lanes, not call IDs.
            # Never use the body token to look up a map keyed by current IDs.
            object.__setattr__(result, "_renamed_schedule", (self._schedule_structure_token,
                result.calls, result._topological_calls))
            if not input_ports and type(sites) is _SourceSites and result._transfer_positions() is not None:
                object.__setattr__(result, "_renamed_permutation", sites.order)
                if (issued is None and nested_sites is None and type(target) is str
                        and type(input_ports) in (tuple, frozenset)):
                    # Direct bindings use one prefix and a single immutable
                    # port table. Input callbacks and nested names can differ.
                    object.__setattr__(result, "_source_output_ports", calls[0]._ports)
            result._link_submission_slots(template)
        if "_source_layout" in self.__dict__:
            # The source slots already checked every name and predecessor.
            # Only logical_calls() needs the expanded, qualified dependency
            # table. Summary scheduling consumes the physical repeats above.
            original = source
            if "_source_layout_namespace" in vars(self):
                original, previous = self._source_layout_namespace
                if previous != source:
                    raise ValueError("logical order belongs to another source namespace")
            object.__setattr__(result, "_source_layout", self._source_layout)
            object.__setattr__(result, "_source_layout_namespace", (original, target))
            if nested_sites:
                object.__setattr__(result, "_nested_sites", nested_sites)
        return result

    def _terminal_output_lookup(self):
        """Resolve sink parents using this invocation's actual completion IDs."""
        if ("_source_output_ports" not in vars(self) or self._transfer_positions() is None
                or "call_id" in vars(KernelCall) or "source_node_ids" not in vars(KernelCall)
                or vars(KernelCall)["source_node_ids"] is not _SOURCE_NODE_PORT
                or _OccurrencePort.__get__ is not _SOURCE_PORT_READER[0]
                or _OccurrencePort.__get__.__code__ is not _SOURCE_PORT_READER[1]):
            return None
        binding = _bound_kernel_spec_projection(self)
        source = self if binding is None else binding[0]
        if source._terminal_body_token() is None or source._source_output_ports is not self._source_output_ports:
            return None
        ports = self._source_output_ports
        prefix = ports.prefix
        size = len(prefix)
        # The final physical stage wins, even for non-contiguous groups.
        # Snapshot actual IDs before any provider callback. A published
        # source may differ from its site, so read it via the full path.
        outputs = {}
        for call in self.calls:
            if "source_node_ids" in call.__dict__ or call._ports is not ports:
                return None
            local = call._site.node
            if type(local) is not str:
                return None
            outputs[local] = call.call_id

        def resolve(name):
            if type(name) is not str:
                return {prefix + key: value for key, value in outputs.items()}[name]
            local = name[size:]
            if not name.startswith(prefix) or local not in outputs:
                raise KeyError(name)
            return outputs[local]

        return resolve

    def _terminal_body_token(self):
        """An unchanged or renamed source still establishes the final wave."""
        if (type(self) is not PhysicalKernelPlan or "_bound_spec_projection" in vars(self)
                or _BYPASS_REUSE.get() or not _binding_source_intact()):
            return None
        if "_renamed_schedule" in vars(self):
            token, rows, order = self._renamed_schedule
            return token if rows is self.calls and order is self._topological_calls else None
        if "_schedule_structure_token" in vars(self):
            return self._schedule_structure_token
        return None

    def append_terminal_calls(self, calls):
        """Extend an expanded plan with a validated, independent final wave.

        Kahn ordering here sorts each wave by insertion position. An added
        sink with a parent in the final wave follows every existing call.
        Earlier or interdependent sinks require a full topological sort.
        """
        tail = tuple(calls)
        if self.block_repeats or self.memory_context is not None:
            raise ValueError("terminal calls require an expanded unbound plan")
        binding = _bound_kernel_spec_projection(self)
        if (not tail or "_last_wave" not in self.__dict__
                or any(type(call) is not KernelCall for call in tail)):
            return PhysicalKernelPlan(self.calls + tail)
        if binding is not None:
            known = self._binding_positions
        else:
            token = self._terminal_body_token()
            if token is None:
                return PhysicalKernelPlan(self.calls + tail)
            known = {call.call_id for call in self.calls}
            if (len(known) != len(self.calls) or not self._last_wave
                    or any(c.call_id not in self._last_wave
                           for c in self._topological_calls[-len(self._last_wave):])):
                return PhysicalKernelPlan(self.calls + tail)
        names = {call.call_id for call in tail}
        if (len(names) != len(tail) or any(name in known for name in names)
                or any(self._last_wave.isdisjoint(call.dependencies)
                       or any(parent not in known for parent in call.dependencies)
                       or call.memory_source is not None or call.memory_bindings is not None
                       for call in tail)):
            return PhysicalKernelPlan(self.calls + tail)
        result = object.__new__(PhysicalKernelPlan)
        object.__setattr__(result, "calls", self.calls + tail)
        transfers = self._transfer_positions()
        if transfers is not None:
            suffix = _canonical_transfer_positions(tail, len(self.calls))
            transfers = None if suffix is None else transfers + suffix
        result._set_call_order(self._topological_calls + tail, transfers)
        if transfers is not None and "_renamed_permutation" in vars(self):
            suffix = tuple(range(len(self.calls), len(result.calls)))
            object.__setattr__(result, "_renamed_permutation", self._renamed_permutation + suffix)
        object.__setattr__(result, "block_repeats", ())
        object.__setattr__(result, "memory_context", None)
        object.__setattr__(result, "_last_wave", frozenset(names))
        if binding is not None:
            object.__setattr__(result, "_terminal_extension", (
                result.calls, result._topological_calls, self, self.calls, self._topological_calls, tail))
        else:
            # Only the device order is known. Do not retain the body or
            # authorize a split of the current prediction submissions.
            object.__setattr__(result, "_terminal_device_wave", (
                token, result.calls, result._topological_calls, tail))
            if "_renamed_slots" in vars(self):
                object.__setattr__(result, "_submission_prefix", self._renamed_slots)
        return result

    def terminal_extension(self, ordered_calls=None):
        """Return the intact body and its current suffix, if still attached."""
        if type(self) is not PhysicalKernelPlan or "_terminal_extension" not in self.__dict__:
            return None
        calls, order, body, prefix, ordered, tail = self._terminal_extension
        if (calls is not self.calls or order is not self._topological_calls
                or ordered_calls is not None and ordered_calls is not order
                or prefix is not body.calls or ordered is not body._topological_calls
                or self.block_repeats or self.memory_context is not None
                or _bound_kernel_spec_projection(body) is None):
            return None
        return body, tail

    def _ensure_schedule_structure_token(self):
        """Identify immutable schedule fields shared by consumers of this DAG.

        A freshly lowered plan can reach all three Host consumers before its
        first spec binding. Only canonical calls with immutable lane facts
        are eligible. Each new plan gets its own token, and spec binding
        replaces it when the variant changes. The timeline separately checks
        each sampler submission boundary against the bound stage.
        """
        if "_schedule_structure_token" not in self.__dict__:
            transfers = _canonical_transfer_positions(self.calls) if type(self) is PhysicalKernelPlan else None
            canonical = (transfers is not None
                and all(type(repeat) is KernelBlockRepeat for repeat in self.block_repeats))
            object.__setattr__(self, "_schedule_structure_token", object() if canonical else None)
            if (canonical and _static_transfer_fields() and self._checked_orders[0] is self.calls
                    and self._checked_orders[1] is self._topological_calls):
                self._set_call_order(self._topological_calls, transfers)

    def bind_kernel_specs(self, updates, source_launches=None):
        """Reuse this immutable DAG while binding current validated specs.

        Structural branch selection belongs to the compiled source program.
        This operation cannot add calls, move hardware/resources, alter
        source identities, or change dependencies/repeat layout.
        """
        if type(self) is not PhysicalKernelPlan or not isinstance(updates, Mapping):
            raise TypeError("compiled plan binding requires PhysicalKernelPlan and a named spec mapping")
        return self._bind_spec_updates(dict(updates), source_launches)

    def _bind_spec_updates(self, updates, source_launches, source_positions=None):
        """Apply current specs to both orders, optionally through checked source positions."""
        if not all(map(is_, map(type, updates), repeat(str))):
            raise TypeError("compiled spec binding names must be native strings")
        if source_launches is not None:
            if type(source_launches) is dict:
                covered = source_launches.keys() <= updates.keys()
            else:
                covered = isinstance(source_launches, Mapping) and set(source_launches).issubset(updates)
            if not covered:
                raise ValueError("reselected source launches require corresponding current specs")
        if "_binding_positions" not in self.__dict__:
            if any(type(call) is not KernelCall or type(call.call_id) is not str for call in self.calls):
                raise TypeError("compiled plan binding requires canonical named calls")
            positions = {call.call_id: index for index, call in enumerate(self.calls)}
            order = tuple(positions[call.call_id] for call in self._topological_calls)
            object.__setattr__(self, "_binding_positions", MappingProxyType(positions))
            object.__setattr__(self, "_binding_topological_indices", order)
            slots = [None] * len(order)
            for slot, index in enumerate(order):
                slots[index] = slot
            object.__setattr__(self, "_binding_slots", tuple(slots))
        positions = self._binding_positions if source_positions is None else source_positions
        if not updates.keys() <= positions.keys():
            unknown = updates.keys() - positions.keys()
            raise ValueError(f"unknown compiled call bindings: {sorted(unknown)}")
        self._ensure_schedule_structure_token()
        checked_recipes = {} if type(source_launches) is dict else None
        if not updates:
            return self
        rows = list(self.calls)
        ordered = rows if self.calls is self._topological_calls else list(self._topological_calls)
        slots = self._binding_slots
        changed = set()
        variant_changed = False
        previous = None
        checked_compute = {} if (not _BYPASS_REUSE.get() and _binding_source_intact()
            and (source_launches is None or type(source_launches) is dict)) else None
        last_compute = None
        for name, spec in updates.items():
            index = positions[name]
            old = self.calls[index]
            if source_launches is not None and name in source_launches:
                # The caller has reselected the actual source stages. Keep
                # the existing lane/transfer checks while replacing the old
                # stage descriptors; never retain a stale bound launch.
                stages = source_launches[name]
                # Retain only an already validated compute transition from
                # this binding. Each occurrence still owns its lane and
                # receives its own call, including its live memory ports.
                if (previous is not None and spec is previous[0] and stages is previous[1]
                        and old.kernel_spec is previous[2] and old.resource == "compute"
                        and type(old) is KernelCall):
                    call = old._copy_binding(spec, stages)
                else:
                    call = old._bind_spec(spec, stages, reselected=True, checked_recipes=checked_recipes)
                    if checked_recipes and old.kernel_spec is not spec:
                        pair = id(spec), id(stages)
                        if pair in checked_recipes and checked_recipes[pair][2] is old.kernel_spec:
                            previous = checked_recipes[pair]
            elif (checked_compute is not None and type(old) is KernelCall and old.source_launches is None
                    and type(old.resource) is str and old.resource == "compute" and old.memory_source is None):
                # Repeated layers can alternate the same few changes. Only an
                # identical pair of compute specs shares the structural check
                # within this binding. Copy each occurrence's own ports.
                if last_compute is None or last_compute[0] is not spec:
                    last_compute = checked_compute.get(id(spec))
                if last_compute is not None and last_compute[1] is old.kernel_spec:
                    call = old._copy_binding(spec, None)
                else:
                    call = old.with_kernel_spec(spec)
                    if (call is not old and type(spec) is KernelSpec and type(old.kernel_spec) is KernelSpec
                            and spec.transfer is None and spec.kind is not KernelType.VECTOR
                            and type(spec.hardware_id) is type(old.kernel_spec.hardware_id) is str):
                        last_compute = checked_compute[id(spec)] = spec, old.kernel_spec
            else:
                call = old.with_kernel_spec(spec)
            if call is not old:
                rows[index] = ordered[slots[index]] = call
                changed.add(index)
                if spec.variant != old.kernel_spec.variant:
                    variant_changed = True
        if not changed:
            return self
        calls = tuple(rows)
        result = object.__new__(PhysicalKernelPlan)
        result.__dict__.update(self.__dict__)
        if self._schedule_structure_token is not None and variant_changed:
            # Kind, hardware and transfer topology are checked by
            # with_kernel_spec(). Variant is also part of schedule structure.
            object.__setattr__(result, "_schedule_structure_token", object())
        object.__setattr__(result, "calls", calls)
        # Spec binding checks transfer presence and topology at every change.
        result._set_call_order(calls if ordered is rows else tuple(ordered), self._transfer_positions())
        previous = _bound_kernel_spec_projection(self)
        template, inherited = (self, ()) if previous is None else previous
        # Consecutive steps often replace exactly the same slots. Only the
        # sorted indices can survive, never an earlier call's dynamic fields.
        if len(changed) != len(inherited) or not changed.issuperset(inherited):
            inherited = tuple(sorted(changed.union(inherited)))
        object.__setattr__(result, "_bound_spec_projection", _BoundSpecProjection(result, template, inherited))
        return result

    def _compute_topological_order(self, positions) -> Tuple[KernelCall, ...]:
        # Lowering normally emits producers before consumers. A call becomes
        # ready one wave after its latest parent, with input order breaking
        # ties. This is exactly the wave order of the general traversal below.
        waves, depths = [], []
        for call in self.calls:
            depth = 0
            for dependency in call.dependencies:
                parent = positions[dependency]
                if parent >= len(depths):
                    break
                if depths[parent] >= depth:
                    depth = depths[parent] + 1
            else:
                if depth == len(waves):
                    waves.append([])
                waves[depth].append(call)
                depths.append(depth)
                continue
            break
        else:
            object.__setattr__(self, "_last_wave", frozenset(call.call_id for call in waves[-1]))
            return tuple(call for wave in waves for call in wave)

        # Arbitrary construction order, including potential cycles. Count
        # repeated edges on both sides so each parent is retired exactly once.
        indegree = [len(call.dependencies) for call in self.calls]
        successors = [[] for _ in self.calls]
        for index, call in enumerate(self.calls):
            for dependency in call.dependencies:
                successors[positions[dependency]].append(index)
        ready = [index for index, count in enumerate(indegree) if not count]
        ordered = []
        while ready:
            last_wave = ready
            next_ready = []
            for index in ready:
                ordered.append(self.calls[index])
                for successor in successors[index]:
                    indegree[successor] -= 1
                    if indegree[successor] == 0:
                        next_ready.append(successor)
            ready = sorted(next_ready)
        if len(ordered) != len(self.calls):
            raise ValueError("PhysicalKernelPlan dependencies must be acyclic")
        object.__setattr__(self, "_last_wave", frozenset(self.calls[index].call_id for index in last_wave))
        return tuple(ordered)


class _SubmissionSlots:
    """One candidate grouping shared across bindings of a source order."""

    __slots__ = ("indices", "partition", "observed", "_order")

    def __init__(self, indices):
        self.indices = indices
        self.partition = None
        self.observed = False
        self._order = None

    def __reduce_ex__(self, protocol):
        return type(self), (self.indices,)

    def _member_order(self, calls, members):
        """Map each call in a full body to its representative position."""
        stop = len(self.indices)
        if stop < 2 or self.indices != range(stop) or stop > len(calls):
            return None
        fields = vars(KernelCall)
        if ("__getattribute__" in fields or "__getattr__" in fields
                or "call_id" in fields or "kernel_spec" in fields
                or any(name not in fields or fields[name] is not None
                       for name in ("source_launches", "memory_bindings", "memory_source"))):
            return None
        # A tail recipe can execute user code before the original name pass.
        if stop < len(calls) and any(type(c) is not KernelCall or c.source_launches is not None
                                     for c in calls[stop:]):
            return None
        order = self._order
        if order is not None and order[0] is members:
            return order[1]
        positions = [None] * stop
        for group, slots in enumerate(members):
            for i in slots:
                positions[i] = group
        expand = itemgetter(*positions)
        self._order = members, expand
        return expand

    def bind(self, calls, first_ids, names=None):
        # A first prefill or a changing set of written slots may be seen
        # only once. Retain a pattern only when the same slots recur.
        if not self.observed:
            self.observed = True
            return _group_unbound_slots(calls, self.indices, first_ids)
        partition = self.partition
        if partition is not None:
            if self._matches(calls, first_ids, partition[1], names):
                return partition[0]
            self._order = None
            if names is not None:
                names.clear()
        # A changed group can leave partial names in first_ids. Regroup
        # this entire set of slots before using any of its representatives.
        return _group_unbound_slots(calls, self.indices, first_ids, self)

    def bind_extension(self, calls, first_ids, names=None):
        """Verify every renamed body member before considering the current sinks."""
        stop = len(self.indices)
        if self.indices != range(stop) or stop >= len(calls):
            return _group_unbound_slots(calls, range(len(calls)), first_ids)
        # Learn the prefix during a single ordered walk. A launch comparison
        # can run user code, so never regroup an already compared body.
        partition = self.partition
        if partition is None or not self._matches(calls, first_ids, partition[1], names):
            self._order = None
            if names:
                names.clear()
            layout = self if self.observed else None
            self.observed = True
            return _group_unbound_slots(calls, range(len(calls)), first_ids, layout)
        groups = partition[0]
        # A sink sharing a body spec must compare with its original head,
        # even when it has a different recipe from the other sinks.
        issued = {id(calls[i].kernel_spec) for i, _ in groups}
        if any(type(c) is not KernelCall or id(c.kernel_spec) in issued for c in calls[stop:]):
            if names:
                names.clear()
            return _group_unbound_slots(calls, range(len(calls)), first_ids)
        tail = _group_unbound_slots(calls, range(stop, len(calls)), first_ids)
        if tail is None:
            return None
        if names:
            names.extend(c.call_id for c in calls[stop:])
        return groups + tail

    def reissue_deployed(self, calls, source, changed):
        if "_submission_members" not in vars(source):
            return None
        base, slots, positions, partition, members, names, original = source._submission_members
        if (source._checked_orders is not base or source._binding_slots is not slots
                or changed != positions or partition is not self.partition):
            return None
        first = list(original)
        if self._matches(calls, first, members):
            return partition[0], names, first
        return None

    def remember_deployed(self, source, changed, names, first, partition):
        # A full match on this deployment already proved the entire group.
        # Check every future edit plus the first untouched member. In the
        # original order this preserves the group head even if it is edited.
        slots = source._binding_slots
        transfers = source._checked_orders[2]
        edits = {slots[i] for indices in (changed, transfers) for i in indices}
        members = []
        for group in partition[1]:
            fixed = False
            keep = []
            for index in group:
                if index in edits:
                    keep.append(index)
                elif not fixed:
                    keep.append(index)
                    fixed = True
            members.append(tuple(keep))
        # The partition can outlive a public namespace. Keep names and
        # their checked calls on that exact source, never on the shared slots.
        object.__setattr__(source, "_submission_members", (source._checked_orders, slots, changed,
            partition, tuple(members), names, tuple(first)))

    def _matches(self, calls, first_ids, members, names=None):
        from .timeline_native import interval_helper

        reusable = not _BYPASS_REUSE.get() and type(calls) is tuple
        native = interval_helper() if reusable else None
        expand = (self._member_order(calls, members)
                  if reusable and native is None and names is not None else None)
        if expand is not None:
            recipes, leaders = [], []
        seen = set()
        for slots in members:
            head = calls[slots[0]]
            if type(head) is not KernelCall:
                return False
            spec = head.kernel_spec
            launches = head.source_launches
            key = id(spec)
            # Distinct current specs prove no two groups merged. Check
            # each member for a split, a new launch or a memory binding.
            if (type(spec) is not KernelSpec or key in seen
                    or launches is not None and type(launches) is not tuple):
                return False
            seen.add(key)
            name = head.call_id
            if expand is not None:
                recipes.append((spec, launches))
                leaders.append(name)
                continue
            if native is not None:
                if not native.match_submission(calls, slots, first_ids, name, KernelCall, spec, launches):
                    return False
                continue
            for index in slots:
                call = calls[index]
                if (type(call) is not KernelCall or call.kernel_spec is not spec
                        or call.source_launches is not launches
                        or call.memory_source is not None or call.memory_bindings is not None):
                    return False
                first_ids[index] = name
        if expand is not None:
            # A deployed suffix is checked separately. Read each current
            # body name while checking that call's actual spec and ports.
            for call, (spec, launches) in zip(calls, expand(recipes)):
                if (type(call) is not KernelCall or call.kernel_spec is not spec
                        or call.source_launches is not launches
                        or call.memory_source is not None or call.memory_bindings is not None):
                    return False
                names.append(call.call_id)
            first_ids[:len(names)] = expand(leaders)
        return True


def _group_unbound_slots(calls, indices, first_ids, layout=None):
    """Group equal submissions, retaining each caller's topological position."""
    groups, first = [], {}
    if layout is not None:
        layout.partition = None
        members = {}
    for index in indices:
        call = calls[index]
        if (type(call) is not KernelCall or type(call.kernel_spec) is not KernelSpec
                or call.memory_source is not None or call.memory_bindings is not None):
            return None
        key = id(call.kernel_spec)
        if key not in first:
            group = [index, 1]
            first[key] = group
            groups.append(group)
            if layout is not None:
                members[key] = [index]
        else:
            group = first[key]
            launches = calls[group[0]].source_launches
            if launches == call.source_launches:
                group[1] += 1
                if layout is not None:
                    if launches is call.source_launches:
                        members[key].append(index)
                    else:
                        layout = None
            else:
                # Only one recipe per distinct spec qualifies for a pattern.
                layout = None
                group = [index, 1]
                groups.append(group)
        first_ids[index] = calls[group[0]].call_id
    result = tuple((index, count) for index, count in groups)
    if layout is not None and len(groups) < len(indices):
        if len(layout.indices) == len(indices):
            layout.partition = result, tuple(map(tuple, members.values()))
        else:
            # Keep only the body. A later invocation may have different
            # sinks, including sinks that join an existing body group.
            stop = len(layout.indices)
            body = tuple(tuple(i for i in row if i < stop) for row in members.values() if row[0] < stop)
            if len(body) < stop:
                layout.partition = tuple((row[0], len(row)) for row in body), body
    return result


def ordered_unbound_submissions(plan):
    """Return representatives and their expansion, never a price.

    A source binding proves which call slots were replaced. Keep at most
    one static partition on that exact template and verify every edited
    slot against the current ordered launches. Memory-bound calls retain the
    full source-readiness and library grouping path.
    """
    calls = plan.topological_order()
    extension = plan.terminal_extension(calls)
    if extension is not None:
        body, tail = extension
        rows = ordered_unbound_submissions(body)
        if rows is None:
            return None
        groups, names, first = rows
        first = list(first) + [None] * len(tail)
        extra = _group_unbound_slots(calls, range(len(names), len(calls)), first)
        if extra is None:
            return None
        names = names + tuple(c.call_id for c in tail)
        groups = (*groups, *extra)
        _record_issued_names(plan, calls, names, groups, first)
        return groups, names, first
    binding = _bound_kernel_spec_projection(plan)
    if binding is None:
        slots = (plan._renamed_slots if "_renamed_slots" in vars(plan) and not _BYPASS_REUSE.get()
                 and len(plan._renamed_slots.indices) == len(calls) else None)
        partition = slots.partition if slots is not None else None
        deployed = (_submission_spec_slots(plan, calls)
                    if partition is not None and "_submission_edits" in vars(plan) else None)
        if deployed is not None:
            issued = slots.reissue_deployed(calls, *deployed)
            if issued is not None:
                # Both current orders and all native name identities are
                # proven. Only the representative positions were reused.
                groups, names, first = issued
                object.__setattr__(plan, "_issued_names", (plan.calls, calls, names, groups, tuple(first)))
                return issued
        first = [None] * len(calls)
        issued_names = []
        if slots is not None:
            groups = slots.bind(calls, first, issued_names)
        elif "_submission_prefix" in vars(plan) and not _BYPASS_REUSE.get():
            groups = plan._submission_prefix.bind_extension(calls, first, issued_names)
        else:
            groups = _group_unbound_slots(calls, range(len(calls)), first)
        if groups is None:
            return None
        names = tuple(issued_names) if issued_names else tuple(c.call_id for c in calls)
        if len(names) != len(set(names)) or len(names) != len(plan.calls):
            raise ValueError("unbound submissions require complete unique call identities")
        if deployed is not None and groups is partition[0]:
            # A concurrent bind can replace the shared partition. Keep the
            # groups and members of the exact snapshot we just checked.
            slots.remember_deployed(*deployed, names, first, partition)
        if type(plan) is PhysicalKernelPlan:
            if "_renamed_schedule" in vars(plan):
                _, rows, order = plan._renamed_schedule
            elif "_terminal_device_wave" in vars(plan):
                _, rows, order, _ = plan._terminal_device_wave
            elif "_deployment_order" in vars(plan):
                _, _, _, rows, order, _ = plan._deployment_order
            else:
                return groups, names, first
            if rows is plan.calls and order is calls:
                _record_issued_names(plan, calls, names, groups, first)
        return groups, names, first
    template, changed = binding
    if "_submission_layout" in template.__dict__:
        base, order, positions, names, fixed, original, dynamic = template._submission_layout
        if base is template.calls and order is template._topological_calls and positions == changed:
            first = list(original)
            current = dynamic.bind(calls, first)
            return None if current is None else (sorted(fixed + current), names, first)
    positions = frozenset(changed)
    dynamic, static = [], []
    for slot, index in enumerate(template._binding_topological_indices):
        (dynamic if index in positions else static).append(slot)
    names = tuple(c.call_id for c in calls)
    first = [None] * len(calls)
    fixed = _group_unbound_slots(calls, static, first)
    if fixed is None:
        return None
    edited = _SubmissionSlots(tuple(dynamic))
    object.__setattr__(template, "_submission_layout", (
        template.calls, template._topological_calls, changed, names, fixed, tuple(first), edited))
    current = edited.bind(calls, first)
    return None if current is None else (sorted(fixed + current), names, first)


def _record_issued_names(plan, calls, names, groups, first):
    # Renaming, terminal waves and deployed transfers all prove that both
    # immutable orders contain the same calls. Each group covers one exact
    # current spec, possibly submitted on several different devices.
    if (not _BYPASS_REUSE.get() and _binding_source_intact()
            and "__getattribute__" not in vars(KernelCall) and "call_id" not in vars(KernelCall)
            and all(map(is_, map(type, names), repeat(str)))):
        # The expansion returned to the predictor can be a mutable list.
        # Never retain a current price or assume later prices still agree.
        representatives = tuple(first) if len(groups) < len(names) else None
        object.__setattr__(plan, "_issued_names", (plan.calls, calls, names, groups, representatives))


def hardware_for_call(call: KernelCall, hardware_by_id):
    """Return the HWSpec one planned call resolves to, or fail loud.

    A plan whose call names a hardware the caller supplied no spec for cannot
    be priced; the failure names the missing hardware rather than defaulting.
    """

    return require_hardware(call.kernel_spec.hardware_id, hardware_by_id)


def require_hardware(hardware_id: str, hardware_by_id):
    """Return the HWSpec for one hardware id, or fail loud when absent."""

    if hardware_id not in hardware_by_id:
        raise ValueError(f"no HWSpec supplied for {hardware_id}")
    return hardware_by_id[hardware_id]


class _BoundSpecProjection:
    """Run-local changed slots in the same immutable plan body."""
    __slots__ = ("owner_id", "calls", "topological_calls", "template", "base_calls", "repeats", "positions")

    def __init__(self, plan, template, positions):
        for name, value in (("owner_id", id(plan)), ("calls", plan.calls),
                ("topological_calls", plan._topological_calls),
                ("template", template), ("base_calls", template.calls),
                ("repeats", plan.block_repeats), ("positions", positions)):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise TypeError("bound spec projections are immutable")

    def __reduce_ex__(self, protocol):
        # Transport preserves the public plan, not this process's owner proof.
        return type(None), ()


def _binding_source_intact():
    return ("__getattribute__" not in vars(PhysicalKernelPlan)
        and all(getattr(owner, name) is function and function.__code__ is code
                for owner, name, function, code in _SPEC_BINDING_SOURCE))


def _bound_kernel_spec_projection(plan):
    """Return the checked template/changed slots, or use complete consumers."""
    if type(plan) is not PhysicalKernelPlan or type(plan.calls) is not tuple or not _binding_source_intact():
        return None
    binding = plan.__dict__["_bound_spec_projection"] if "_bound_spec_projection" in plan.__dict__ else None
    return _checked_spec_projection(plan, binding)


def _submission_spec_slots(plan, calls):
    if (type(plan) is not PhysicalKernelPlan or calls is not plan._topological_calls
            or plan._transfer_positions() is None or "call_id" in vars(KernelCall)
            or vars(KernelCall)["source_launches"] is not None or vars(KernelCall)["memory_bindings"] is not None
            or vars(KernelCall)["memory_source"] is not None):
        return None
    projection = _checked_spec_projection(plan, plan._submission_edits)
    if projection is None or projection[0]._transfer_positions() is not plan._checked_orders[2]:
        return None
    return projection


def _checked_spec_projection(plan, binding):
    if (type(binding) is not _BoundSpecProjection or binding.owner_id != id(plan)
            or binding.calls is not plan.calls or binding.topological_calls is not plan._topological_calls
            or binding.repeats is not plan.block_repeats
            or type(binding.template) is not PhysicalKernelPlan
            or type(binding.template.calls) is not tuple
            or binding.base_calls is not binding.template.calls
            or binding.template.block_repeats is not binding.repeats):
        return None
    return binding.template, binding.positions


_SPEC_BINDING_SOURCE = tuple((owner, name, getattr(owner, name), getattr(owner, name).__code__)
    for owner, name in ((PhysicalKernelPlan, "bind_kernel_specs"), (PhysicalKernelPlan, "_ensure_schedule_structure_token"),
                        (PhysicalKernelPlan, "_bind_spec_updates"),
                        (_SourceSlots, "bind"), (_SourceSlots, "reselect"), (_SourceSlots, "_rebind_stages"),
                        (_RepeatedStageRows, "compile"), (_RepeatedStageRows, "select"),
                        (KernelCall, "_same_transfer_topology"), (KernelCall, "_validate_bound_lane"),
                        (KernelCall, "_validate_recipe"), (_SourceSlots, "_stage_inputs"),
                        (_SourceSites, "bind"), (_SourceSites, "reissue"),
                        (KernelCall, "with_kernel_spec"),
                        (PhysicalKernelPlan, "_compute_topological_order"), (PhysicalKernelPlan, "append_terminal_calls"),
                        (KernelCall, "_bind_spec"), (KernelCall, "_copy_binding")))
