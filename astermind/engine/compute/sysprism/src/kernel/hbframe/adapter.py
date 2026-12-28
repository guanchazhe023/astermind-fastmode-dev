"""Stateful unified-program execution through HBFrame MemorySystem.

HBFrame owns placement and addresses for declared data objects. The default
detailed input is a post-Cache DRAM program, not unfiltered logical accesses.
Midlayer owns kernel prediction; this adapter maintains a separate storage
replay clock and returns statistics for the native overlap model.
Importing this module does not patch Midlayer's prediction path.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
import json
from math import prod
from typing import TYPE_CHECKING

from astermind.engine.compute.sysprism.src.kernel.memory_access import (
    EventKind, MemoryAccessProgram, Semantics, expand_tile_program, region_intervals, requested_bytes,
    _footprint_geometry, _separated_geometry,
)
from astermind.engine.compute.sysprism.src.kernel.memory_backend import ExternalMemoryNodeService


if TYPE_CHECKING:
    from memory_hierarchy.interface import MemoryResult, MemoryTask

def _cache_region_rows(geometry):
    """Represent a shared row lattice without enumerating every matrix row."""
    dimensions = {dims for _, _, dims in geometry}
    if len(dimensions) != 1:
        return None
    dims, = dimensions
    if not dims:
        return 0, dims, tuple((base, base+width) for base, width, _ in geometry)
    if len(dims) == 1:
        stride, _ = dims[0]
        row_bases = {base//stride*stride for base, _, _ in geometry}
        if len(row_bases) == 1 and all(base % stride + width <= stride for base, width, _ in geometry):
            return row_bases.pop(), dims, tuple((base % stride, base % stride+width)
                for base, width, _ in geometry)
    return None


def _split_cache_regions(program):
    """Use disjoint cache objects only where source regions actually overlap."""
    from bisect import bisect_left
    from astermind.engine.compute.sysprism.src.kernel.memory_access import EventRef, ProgramEvent, Span, Strided, Ordering
    geometry = {}
    for access in program.accesses:
        if access.allocation_id not in geometry:
            geometry[access.allocation_id] = set()
        geometry[access.allocation_id].add(access.region)
    boundaries = {}
    for allocation, regions in geometry.items():
        broadcast = any(isinstance(region, Strided) and any(count > 1 and stride == 0
            for count, stride in zip(region.counts, region.strides_bytes, strict=True)) for region in regions)
        rows = _cache_region_rows({_footprint_geometry(region) for region in regions})
        if rows is not None and not broadcast:
            spans = sorted(rows[2])
            if all(right <= left for (_, right), (left, _) in zip(spans, spans[1:])):
                continue
        spans = sorted(span for region in regions for span in region_intervals(region))
        if broadcast or any(right > left for (_, right), (left, _) in zip(spans, spans[1:])):
            boundaries[allocation] = sorted({point for span in spans for point in span})
    split_ids = {access.access_id for access in program.accesses if access.allocation_id in boundaries}
    if not split_ids:
        return program
    def refs(dependencies):
        return tuple(EventRef(ref.node_id, EventKind.BARRIER) if ref.node_id in split_ids else ref
            for ref in dependencies)
    accesses, events = [], [replace(event, dependencies=refs(event.dependencies)) for event in program.events]
    for access in program.accesses:
        dependencies = refs(access.dependencies)
        if access.access_id not in split_ids:
            accesses.append(replace(access, dependencies=dependencies));continue
        points = boundaries[access.allocation_id]
        parts = []
        # Broadcast lanes revisit the same source bytes. Keep each logical
        # visit; the LRU decides which later visits hit rather than inventing
        # a larger distinct object or charging every lane as a DRAM miss.
        repeats = (prod(count for count, stride in zip(access.region.counts, access.region.strides_bytes, strict=True)
            if stride == 0) if isinstance(access.region, Strided) else 1)
        for _ in range(repeats):
            for start, end in region_intervals(access.region):
                for index in range(bisect_left(points,start),bisect_left(points,end)):
                    part = replace(access, access_id=f'{access.access_id}.cachepart{len(parts)}',
                        region=Span(points[index],points[index+1]-points[index]), dependencies=dependencies,
                        evidence_refs=access.evidence_refs+(f'source-access:{access.access_id}',))
                    accesses.append(part)
                    parts.append(EventRef(part.access_id,part.completion))
        events.append(ProgramEvent(access.access_id,EventKind.BARRIER,None,None,None,tuple(parts)))
    return replace(program, accesses=tuple(accesses),events=tuple(events),
        coverage=replace(program.coverage,ordering=Ordering.PARTIAL))


def _cache_program(program, capacity_bytes=None, *, preserve_tiles=False, flush_dirty=False):
    """Select external-storage accesses without changing their object regions.

    A partial source DAG is executed by a stable ready-queue Cache model.
    Serialization order is a simulation policy, not a hardware issue trace.
    Register/shared-memory effects retain their causal edges as barriers.
    """
    from astermind.engine.compute.sysprism.src.kernel.memory_access import EventRef, ProgramEvent, Indirect, Indexed, Unmapped, TensorView, _causal_prefix_length
    on_chip = {allocation.allocation_id for allocation in program.allocations
        if allocation.memory_domain.startswith(("logical-shared", "logical-register-state"))}
    # If the used-view footprint upper bound fits, revisits cannot cause
    # capacity misses. Batch rectangular source loops before expansion;
    # this removes hits, not unresolved indices or actual DRAM requests.
    external = tuple(allocation for allocation in program.allocations if allocation.allocation_id not in on_chip)
    views = {view.view_id: view for view in program.views}
    used = {access.view_id for family in program.tile_programs for access in family.accesses
        if views[access.view_id].allocation_id not in on_chip}
    bounded = all(isinstance(views[name], TensorView) for name in used)
    footprint_bound = (sum(requested_bytes(views[name].region()) for name in used)
        + sum(requested_bytes(access.region) for access in program.accesses)) if bounded else capacity_bytes
    # In a logical read-inputs/write-output phase, stable ready order visits
    # each read template before the next. A small input stays resident through
    # its own revisits; a large input can batch only when every byte is read
    # once. Disjoint output stores are drained at the kernel boundary anyway.
    streaming = False
    if (capacity_bytes is not None and len(program.tile_programs) == 1 and bounded
            and not program.accesses and program.coverage.semantics is Semantics.LOGICAL
            and all(isinstance(views[access.view_id], TensorView) for access in program.tile_programs[0].accesses)):
        from astermind.engine.compute.sysprism.src.kernel.memory_access import Operation
        family, = program.tile_programs
        axes = {axis.axis_id: axis for axis in family.axes}
        operands = [views[access.view_id] for access in family.accesses]
        disjoint = True
        for index, left in enumerate(operands):
            for right in operands[index + 1:]:
                if left.allocation_id != right.allocation_id:
                    continue
                rows = _cache_region_rows((_footprint_geometry(left.region()), _footprint_geometry(right.region())))
                spans = () if rows is None else sorted(rows[2])
                if rows is None or any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
                    disjoint = False
        # A single coordinate-wise in-place pass first reads every coordinate,
        # then writes every coordinate in the stable ready-queue order. Exact
        # LRU sees one cold read and one eventual dirty write per source byte,
        # whether the complete operand fits or streams through the cache.
        inplace = False
        reads = tuple(access for access in family.accesses if access.operation is Operation.READ)
        writes = tuple(access for access in family.accesses if access.operation is Operation.WRITE)
        if len(reads) == len(writes) == 1:
            from astermind.engine.compute.sysprism.src.kernel.memory_access import TileDependency
            read, write = reads[0], writes[0]
            left, right = views[read.view_id], views[write.view_id]
            inplace = (flush_dirty and left.allocation_id == right.allocation_id
                and (left.offset_bytes, left.shape, left.strides_bytes, left.dtype, left.element_bytes)
                    == (right.offset_bytes, right.shape, right.strides_bytes, right.dtype, right.element_bytes)
                and read.iteration_axes == write.iteration_axes == read.view_axes == write.view_axes
                and not read.view_axis_divisors and not write.view_axis_divisors
                and not read.dependencies
                and write.dependencies == (TileDependency(read.access_id, EventKind.READ_READY, ()),))
        # Packed gate/up views can share storage while touching disjoint row
        # fields. Their one-pass traffic does not require scalar expansion.
        streaming = ((disjoint or inplace) and not family.causal_prefixes
            and all(_separated_geometry(width, dimensions)
                and requested_bytes(views[name].region()) == width * prod(count for _, count in dimensions)
                for name in used
                for _, width, dimensions in (_footprint_geometry(views[name].region()),))
            and all((not access.dependencies and (requested_bytes(views[access.view_id].region()) <= capacity_bytes
                or all(axes[name].count == 1 for name in set(access.iteration_axes)-set(access.view_axes))))
                if access.operation is Operation.READ else
                all(axes[name].count == 1 for name in set(access.iteration_axes)-set(access.view_axes))
                for access in family.accesses))
    if (not preserve_tiles and capacity_bytes is not None and program.tile_programs
            and all(allocation.size_bytes is not None for allocation in external)
            and bounded and (footprint_bound <= capacity_bytes or streaming)
            and all(not family.partitions
                and all(_causal_prefix_length(bound, {axis.axis_id:axis for axis in family.axes},
                    next(axis.extent for axis in family.axes if axis.axis_id==bound.index_axis)-1)
                    ==next(axis.extent for axis in family.axes if axis.axis_id==bound.axis_id)
                    for bound in family.causal_prefixes)
                and all(type(axis.extent) is int and axis.value_limit_access_id is None for axis in family.axes)
                and all(not access.unmapped and access.indirect_target is None and access.value_index is None
                    and access.atomic_add is None and access.predicate is None
                    and not any(dep.carry_axis is not None for dep in access.dependencies)
                    for access in family.accesses) for family in program.tile_programs)):
        program = replace(program, tile_programs=tuple(replace(family, causal_prefixes=(), axes=tuple(
            replace(axis, block=axis.extent) for axis in family.axes)) for family in program.tile_programs))
    program = expand_tile_program(program, max_accesses=None, max_dependencies=None)
    removed = {access.access_id for access in program.accesses if access.allocation_id in on_chip}
    removed.update(event.event_id for event in program.events if event.allocation_id in on_chip)
    def refs(dependencies):
        if not removed or not any(ref.node_id in removed for ref in dependencies):
            return dependencies
        return tuple(EventRef(ref.node_id, EventKind.BARRIER) if ref.node_id in removed else ref
            for ref in dependencies)
    events = []
    for event in program.events:
        dependencies = refs(event.dependencies)
        events.append(ProgramEvent(event.event_id, EventKind.BARRIER, None, None, None, dependencies)
            if event.event_id in removed else event if dependencies is event.dependencies
            else replace(event, dependencies=dependencies))
    accesses = []
    capacities = {allocation.allocation_id: allocation.size_bytes for allocation in program.allocations}
    for access in program.accesses:
        if access.access_id in removed:
            events.append(ProgramEvent(access.access_id, EventKind.BARRIER, None, None, None, refs(access.dependencies)))
        else:
            if (isinstance(access.region, (Indirect, Indexed, Unmapped)) or access.predicate is not None
                    or capacities[access.allocation_id] is None):
                raise NotImplementedError(f"{program.program_id}/{access.access_id}: unresolved external-storage region")
            dependencies = refs(access.dependencies)
            accesses.append(access if dependencies is access.dependencies else
                replace(access, dependencies=dependencies))
    result = (program if not on_chip and program.coverage.executable else
        replace(program, allocations=tuple(a for a in program.allocations if a.allocation_id not in on_chip),
            views=tuple(v for v in program.views if v.allocation_id not in on_chip),
            events=tuple(events), accesses=tuple(accesses), coverage=replace(program.coverage, executable=True)))
    if preserve_tiles:
        if any(scope.op_ids != ("gemm", "pipeline") for scope in result.scopes):
            raise ValueError("preserved tiles require the disjoint GEMM pipeline region producer")
        return result
    return _split_cache_regions(result)


def lru_detail_trace(program, *, capacity_bytes, flush_dirty, residency_profile=()):
    """Replay a resolved Cache-before DAG; return source + Cache records.

    Each disjoint region is one immutable cache object, as in the native tile
    LRU. Equal regions share a key even through different views. Overlapping
    source ranges are subdivided without changing their logical coordinates.
    A call starts cold. Graded records are expectations, not DRAM regions.
    Build build/lru_sim_detail.so using the command in its C source first.
    """
    return _lru_detail_records(_cache_program(program, capacity_bytes, flush_dirty=flush_dirty),
        capacity_bytes=capacity_bytes, flush_dirty=flush_dirty, residency_profile=residency_profile)


def _lru_detail_records(program, *, capacity_bytes, flush_dirty, residency_profile=()):
    """Replay the already resolved, disjoint Cache regions once."""
    import ctypes
    from pathlib import Path
    import numpy as np
    from astermind.engine.compute.sysprism.src.kernel.cache_traffic_sim import _residency_profile_arrays
    from astermind.engine.compute.sysprism.src.kernel.memory_access import Operation, Ordering

    if program.coverage.semantics not in (Semantics.LOGICAL, Semantics.ISSUED):
        raise NotImplementedError("Cache analysis consumes Cache-before logical or issued accesses")
    if (len({scope.rank for scope in program.scopes}) != 1
            or len({allocation.device_id for allocation in program.allocations}) != 1):
        raise NotImplementedError("one L2 replay describes one physical rank/device")
    if any(allocation.freed_event is not None for allocation in program.allocations):
        raise NotImplementedError("detail LRU replay does not yet process in-stream frees")
    if type(capacity_bytes) is not int or capacity_bytes <= 0 or capacity_bytes > 2**63 - 1:
        raise ValueError("L2 byte capacity must fit a positive signed 64-bit integer")
    if type(flush_dirty) is not bool or (residency_profile and flush_dirty):
        raise ValueError("drain mode must be boolean; graded residency has no exact dirty drain")
    nodes = {node.event_id: node for node in program.events}
    nodes.update({access.access_id: access for access in program.accesses})
    access_map = {access.access_id: access for access in program.accesses}
    ordered = tuple(access_map[identity] for identity in TopologicalSorter({
        identity: tuple(ref.node_id for ref in node.dependencies)
        for identity, node in nodes.items()}).static_order() if identity in access_map)
    if not ordered or len(ordered) >= 2**29:
        raise ValueError("detail LRU trace length must fit the shared C index representation")
    identities, encodings, keys, sizes = {}, {}, [], []
    for access in ordered:
        if (access.entry not in (None, "l2_cache") or access.repeat != 1 or access.predicate is not None
                or access.policy is not None):
            raise NotImplementedError("detail LRU requires unconditional single accesses at entry='l2_cache', without policy overrides")
        # Resolved regions are immutable and remain live for the entire trace.
        encoding = (access.allocation_id, id(access.region))
        if encoding not in encodings:
            geometry = _footprint_geometry(access.region)
            size = requested_bytes(access.region)
            _, width, dimensions = geometry
            footprint = width*prod(count for _, count in dimensions) if _separated_geometry(width, dimensions) else sum(
                end-start for start, end in region_intervals(access.region))
            if size > 2**63 - 1 or footprint != size:
                raise NotImplementedError(f"{program.program_id}/{access.access_id}: LRU region has "
                    f"{size} requested bytes and {footprint} distinct bytes; objects must fit the C byte-size field")
            identity = (access.allocation_id, geometry)
            if identity not in identities:
                identities[identity] = len(identities)
            encodings[encoding] = identities[identity], size
        # Every occurrence goes to C in the original ready-queue order.
        key, size = encodings[encoding]
        keys.append(key)
        sizes.append(size)
    key_array = np.ascontiguousarray(keys, dtype=np.uint64)
    size_array = np.ascontiguousarray(sizes, dtype=np.int64)
    operations = np.ascontiguousarray([access.operation is Operation.WRITE for access in ordered], dtype=np.uint8)
    occupancy, fractions = _residency_profile_arrays(residency_profile)
    records = np.empty(2 * len(ordered), dtype=np.dtype([
        ("key", "u8"), ("source_index", "i4"), ("trigger_index", "i4"), ("dependency_index", "i4"),
        ("size_bytes", "i8"), ("operation", "i4"), ("kind", "i4"),
        ("exact", "i4"), ("miss_bytes", "f8"), ("dram_bytes", "f8")], align=True))
    library = ctypes.CDLL(str(Path(__file__).resolve().parents[3] / "build/lru_sim_detail.so"))
    replay = library.simulate_lru_trace_detail
    replay.restype = None
    replay.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int32, ctypes.c_int64] + [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p]
    count = ctypes.c_int64()
    totals = np.zeros(4, dtype=np.int64)
    replay(key_array.ctypes.data, size_array.ctypes.data, operations.ctypes.data,
        len(ordered), capacity_bytes, occupancy.ctypes.data, fractions.ctypes.data,
        len(occupancy), flush_dirty, records.ctypes.data, ctypes.byref(count), totals.ctypes.data)
    return ordered, records[:count.value], totals


def _coalesce_cache_requests(accesses, events, drained):
    """Batch disjoint requests with identical readiness; never remove rereads.

    Final dirty drains can join their writer dependencies at the kernel exit.
    Cache miss decisions have already been made before this batching step.
    """
    from astermind.engine.compute.sysprism.src.kernel.memory_access import EventRef, Operation, Span, Strided, merge_intervals
    groups = {}
    for access in accesses:
        scope_key = (access.allocation_id, access.view_id, access.operation, access.visibility_domain)
        key = (*scope_key, "drain" if access.access_id in drained else access.dependencies)
        if access.operation is not Operation.READ and access.access_id not in drained:
            key = (*key, access.access_id)
        if key not in groups:
            groups[key] = []
        groups[key].append(access)
    combined, redirects = [], {}
    for group in groups.values():
        if len(group) == 1:
            combined.extend(group)
            continue
        # Equal nonempty regions already prove overlap. Keep every reread
        # without enumerating and sorting the rows of large strided operands.
        if len({access.region for access in group}) < len(group):
            combined.extend(group)
            continue
        region = None
        rows = _cache_region_rows(tuple(_footprint_geometry(access.region) for access in group))
        if rows is not None:
            base, dimensions, spans = rows
            spans = sorted(spans)
            if any(right > left for (_, right), (left, _) in zip(spans, spans[1:])):
                combined.extend(group)
                continue
            merged = merge_intervals(spans)
            if len(merged) == 1:
                start, end = merged[0]
                width = end-start
                if not dimensions:
                    region = Span(base+start, width)
                else:
                    stride, count = dimensions[0]
                    region = (Span(base+start, count*width) if width == stride else
                        Strided(base+start, (count,), (stride,), width))
        if region is None:
            spans = sorted(interval for access in group for interval in region_intervals(access.region))
            if any(right > left for (_, right), (left, _) in zip(spans, spans[1:])):
                combined.extend(group)
                continue
            merged = merge_intervals(spans)
            if len(merged) == 1:
                region = Span(merged[0][0], merged[0][1] - merged[0][0])
            else:
                stride = merged[1][0] - merged[0][0]
                width = merged[0][1] - merged[0][0]
                if any(end-start != width or start != merged[0][0] + index*stride
                        for index, (start, end) in enumerate(merged)):
                    combined.extend(group)
                    continue
                region = Strided(merged[0][0], (len(merged),), (stride,), width)
        first = group[0]
        combined.append(replace(first, region=region,
            dependencies=tuple(dict.fromkeys(ref for access in group for ref in access.dependencies)),
            evidence_refs=tuple(dict.fromkeys(ref for access in group for ref in access.evidence_refs))))
        redirects.update((access.access_id, first.access_id) for access in group)
    def refs(dependencies):
        if not redirects or not any(ref.node_id in redirects for ref in dependencies):
            return (dependencies if len(set(dependencies)) == len(dependencies) else
                tuple(dict.fromkeys(dependencies)))
        return tuple(dict.fromkeys(EventRef(redirects[ref.node_id], ref.kind)
            if ref.node_id in redirects else ref for ref in dependencies))
    def update(node):
        dependencies = refs(node.dependencies)
        return node if dependencies is node.dependencies else replace(node, dependencies=dependencies)
    return tuple(update(access) for access in combined), tuple(update(event) for event in events)


def cache_after_program(program, *, capacity_bytes, flush_dirty, preserve_tiles=False):
    """Export resolved region-LRU misses/writebacks using the canonical IR.

    This does not replace native prediction or claim a measured CTA schedule.
    Source dependencies and stable ready ties determine the Cache replay order.
    A final dirty drain is optional but must be requested explicitly; without
    it, unresolved dirty output is not presented as a complete DRAM program.
    """
    from astermind.engine.compute.sysprism.src.kernel.memory_access import EventRef, Operation, ProgramEvent, Ordering

    program = _cache_program(program, capacity_bytes, preserve_tiles=preserve_tiles, flush_dirty=flush_dirty)
    if not program.accesses:
        return replace(program, program_id=program.program_id + ".dram",
            coverage=replace(program.coverage, semantics=Semantics.TRANSACTION))
    ordered, records, totals = _lru_detail_records(program,
        capacity_bytes=capacity_bytes, flush_dirty=flush_dirty)
    if not flush_dirty and totals[3]:
        raise NotImplementedError("dirty cache output requires an explicit drain or a persistent Cache owner")
    source_ids = {access.access_id for access in ordered}

    def refs(dependencies):
        if not any(ref.node_id in source_ids for ref in dependencies):
            return dependencies
        return tuple(EventRef._from_source(ref.node_id, EventKind.BARRIER)
            if ref.node_id in source_ids else ref for ref in dependencies)

    events = []
    for event in program.events:
        dependencies = refs(event.dependencies)
        events.append(event if dependencies is event.dependencies else
            replace(event, dependencies=dependencies))
    accesses = []
    drained = set()
    cursor = 0
    namespace = program.program_id + ".lru_detail"
    existing_ids = source_ids | {event.event_id for event in events}
    if any(identity.startswith(namespace + ".") for identity in existing_ids):
        raise ValueError("source node IDs collide with the detailed LRU export namespace")

    def emit(record):
        source = ordered[int(record["source_index"])]
        dependencies = list(refs(source.dependencies))
        trigger = int(record["trigger_index"])
        if trigger < len(ordered):
            dependencies.extend(refs(ordered[trigger].dependencies))
        if record["kind"] != 0 and record["source_index"] != record["trigger_index"]:
            dependencies.append(EventRef._from_source(source.access_id, EventKind.BARRIER))
        operation = Operation.WRITE if record["operation"] else Operation.READ
        updates = dict(access_id=f"{namespace}.{len(accesses)}",
            semantics=Semantics.TRANSACTION, entry="dram", source_engine="lru_sim_detail",
            policy="writeback-full-object-store", request_shape_ref="lru-object-region",
            dependencies=tuple(dict.fromkeys(dependencies)),
            evidence_refs=source.evidence_refs + (f"source-access:{source.access_id}",
                "fully-associative byte-capacity object LRU; no cache-line address claim"))
        if preserve_tiles and operation is source.operation:
            # Reuse the validated GEMM region, direction and repeat count.
            # The new program still validates all storage edges and visibility.
            access = object.__new__(type(source))
            access.__dict__.update(source.__dict__, **updates)
        else:
            access = replace(source, **updates, operation=operation,
                completion=EventKind.WRITE_VISIBLE if operation is Operation.WRITE else EventKind.READ_READY)
        accesses.append(access)
        if record["kind"] == 2:
            drained.add(access.access_id)
        return EventRef._from_source(access.access_id, access.completion)

    for index, source in enumerate(ordered):
        dependencies = list(refs(source.dependencies))
        while cursor < len(records) and records[cursor]["trigger_index"] == index:
            record = records[cursor]
            if record["dram_bytes"] > 0:
                dependencies.append(emit(record))
            dependency = int(record["dependency_index"])
            if dependency >= 0:
                dependencies.append(EventRef._from_source(ordered[dependency].access_id, EventKind.BARRIER))
            cursor += 1
        events.append(ProgramEvent._from_source(source.access_id, EventKind.BARRIER, None, None, None,
            tuple(dict.fromkeys(dependencies))))
    for record in records[cursor:]:
        emit(record)
    if not preserve_tiles:
        accesses, events = _coalesce_cache_requests(accesses, events, drained)
    else:
        accesses, events = tuple(accesses), tuple(events)
    return replace(program, program_id=program.program_id + ".dram",
        coverage=replace(program.coverage, semantics=Semantics.TRANSACTION, ordering=Ordering.PARTIAL,
            limitations=program.coverage.limitations + (
                "cold-cache region LRU; stable DAG-ready order, not a hardware instruction trace",
                "explicit final dirty drain" if flush_dirty else "no resident dirty output")),
        accesses=accesses, events=events)


def cache_after_kernel(kernel, hardware, bindings, *, program_id, source_program=None):
    """One Cache-before -> DRAM conversion for every kernel's unified output.

    Cache scheduling follows the source dependency DAG with stable ready ties.
    Each kernel starts cold, matching the current per-kernel Midlayer boundary.
    Object declarations and regions come exclusively from the unified program.
    """
    from astermind.engine.compute.sysprism.src.kernel.kernel_base import build_memory_access_program
    from astermind.engine.compute.sysprism.src.kernel.memory_access import Granularity
    source = (build_memory_access_program(kernel, hardware, bindings,
        Granularity.KERNEL, program_id=program_id) if source_program is None else source_program)
    if source.coverage.semantics is Semantics.TRANSACTION and all(
            access.entry == "dram" for access in source.accesses):
        return source
    if hardware.l2_replacement_residency_profile:
        raise NotImplementedError("graded Cache residency does not identify exact DRAM regions")
    return cache_after_program(source, capacity_bytes=int(hardware.l2_replacement_capacity_bytes),
        flush_dirty=True)


def _object_kind(role):
    if role == "embedding":
        return "weight_embedding"
    return "activation" if role == "activation_selection" else role


@dataclass(frozen=True)
class HBFrameSimulation:
    """One real-object DAG result in ps, with source inputs retained.

    Initial content setup is reported separately. Replay timestamps do not
    constrain the final kernel time computed by Midlayer.
    """

    program: MemoryAccessProgram
    results: tuple[MemoryResult, ...]
    initializations: tuple[MemoryResult, ...]
    address_semantics: str = "explicit_dram_regions"
    memory_task: MemoryTask | None = None
    path_services: tuple[tuple[str, float, float], ...] = ()
    direction_services: tuple[tuple[str, float, float], ...] = ()
    resource_time_s: float = 0.0
    first_response_s: float = 0.0
    limitations: tuple[str, ...] = ()
    node_services: tuple[ExternalMemoryNodeService, ...] = ()
    path_node_services: tuple[tuple[str, ExternalMemoryNodeService], ...] = ()


class HBFrameAdapter:
    """Initialize source storage once, then execute unified memory programs."""

    def __init__(self, memory_system=None, *, deployment=None, allow_tiered=False):
        if (memory_system is None) == (deployment is None):
            raise ValueError("Provide an initialized MemorySystem or a canonical deployment")
        from memory_hierarchy.config import MemorySystemConfig
        config = memory_system.config if memory_system is not None else MemorySystemConfig.from_inputs(deployment=deployment)
        resolved = config.resolved_topology_policy
        hbm_only = not (resolved is None or tuple(resolved.l1_tiers) != ("hbm",)
                or any(tuple(order) != ("hbm",) for order in resolved.placement_orders.values())
                or any(tier in config.memory_topology.nodes for tier in ("hbf", "remote_hbf")))
        if not hbm_only and not allow_tiered:
            raise ValueError("HBFrame joint simulation requires HBM-only placement and no HBF tier")
        self.tiered = not hbm_only
        self.serving_events = None
        self._weight_aliases = {}
        self.memory_system = memory_system
        self._deployment = deployment
        self.time_ps = 0
        self._sequence = 0
        self._step_open = False
        self._ready_results = {}
        self.execution_stats = {"timed_kernels": 0}


    def object_uid(self, allocation, source=None):
        """Storage lifetime identity; views and kernel IDs do not create copies."""
        uid = _source_object_uid(allocation, source)
        return self._weight_aliases[uid] if uid in self._weight_aliases else uid

    @staticmethod
    def _compile_program(program):
        """Compile immutable geometry and topology, without reading storage state."""
        on_chip = {a.allocation_id for a in program.allocations
                   if a.memory_domain.startswith(("logical-shared", "logical-register-state"))}
        events = {event.event_id: event for event in program.events}
        accesses = {access.access_id: access for access in program.accesses}
        intervals, compact_entries = {}, {}
        for access in program.accesses:
            if access.allocation_id in on_chip:
                continue
            if access.predicate is not None:
                raise NotImplementedError("replay requires resolved access predicates")
            if access.semantics is not Semantics.TRANSACTION or access.entry != "dram":
                raise NotImplementedError("timed HBFrame work requires post-Cache DRAM transactions")
            base, width, dimensions = _footprint_geometry(access.region)
            remaining = []
            for stride, count in dimensions:
                if stride == width:
                    width *= count
                elif remaining and stride == remaining[-1][0] * remaining[-1][1]:
                    row_stride, rows = remaining[-1]
                    remaining[-1] = (row_stride, rows * count)
                else:
                    remaining.append((stride, count))
            if len(remaining) == 1:
                from memory_hierarchy.task import MemoryTraceEntry
                stride, count = remaining[0]
                compact_entries[access.access_id] = (MemoryTraceEntry(access.access_id, 0,
                    access.operation.value, base, width, repeat_count=count, stride_bytes=stride),)
                intervals[access.access_id] = ((base, base+(count-1)*stride+width),)
            else:
                intervals[access.access_id] = region_intervals(access.region)
                if sum(end-start for start, end in intervals[access.access_id]) != requested_bytes(access.region):
                    raise NotImplementedError("replay does not expand overlapping/broadcast regions")
        for event in program.events:
            if event.kind is EventKind.INITIALIZED and event.allocation_id not in on_chip:
                intervals[event.event_id] = region_intervals(event.region)
        nodes = {**events, **accesses}
        order = tuple(TopologicalSorter({key: tuple(d.node_id for d in node.dependencies)
                                         for key, node in nodes.items()}).static_order())
        ordered = tuple((uid, nodes[uid], uid in events) for uid in order)
        return intervals, compact_entries, ordered

    def _lower_compiled(self, program, compiled, *, rank_id, source_memory):
        """Bind this invocation's objects and submit its physical accesses."""
        from memory_hierarchy.interface import MemoryAccess, MemoryTask
        roles = source_memory.allocation_roles() if source_memory is not None else {}
        objects = {a.allocation_id: (self.object_uid(a, source_memory),
            _object_kind(roles[a.allocation_id]) if a.allocation_id in roles else "buffer")
            for a in program.allocations}
        producer_allocations = ({view.allocation_id for view, producer in zip(
            source_memory.inputs, source_memory.input_producers, strict=True) if producer is not None}
            if source_memory is not None else set())
        producer_allocations.update(event.allocation_id for event in program.events
            if event.kind is EventKind.INITIALIZED and any(
                ref.kind is EventKind.COMPUTE_DONE for ref in event.dependencies))
        allocations = {a.allocation_id: a for a in program.allocations}
        on_chip = {uid for uid,a in allocations.items()
                   if a.memory_domain.startswith(("logical-shared", "logical-register-state"))}
        scopes = {scope.scope_id: scope for scope in program.scopes}
        intervals, compact_entries, order = compiled
        self._sequence += 1
        prefix = f"midlayer:{self._sequence}:{program.program_id}"
        results, initializations, lowered = [], [], []
        known_ranges = {}
        completion = {}
        for node_id, node, is_event in order:
            dependencies = tuple(dict.fromkeys(uid for dep in node.dependencies
                                               for uid in completion[dep.node_id]))
            completion[node_id] = dependencies
            if is_event and node.kind in (
                    EventKind.COMPUTE_DONE, EventKind.BARRIER, EventKind.LOGICAL_AVAILABLE):
                continue
            if is_event and node.kind not in (EventKind.ALLOCATED, EventKind.FREED) and dependencies:
                continue  # Internal access edges already carry this availability.
            allocation_id = node.allocation_id
            if allocation_id in on_chip:
                continue
            allocation = allocations[allocation_id]
            uid, kind = objects[allocation.allocation_id]
            if self.serving_events is not None and self.serving_events.managed_kv and kind == "kv_cache":
                continue
            attrs = {"midlayer_program_id": program.program_id,
                     "midlayer_binding_id": program.binding_id,
                     "midlayer_source_id": node_id,
                     "midlayer_allocation_id": allocation.allocation_id,
                     "address_semantics": "explicit_dram_regions"}
            if not is_event:
                scope = scopes[node.scope_id]
                attrs.update(midlayer_view_id=node.view_id,
                             midlayer_call_id=scope.call_id, midlayer_op_ids=scope.op_ids,
                             midlayer_stream=scope.stream, midlayer_entry=node.entry,
                             midlayer_source_engine=node.source_engine, midlayer_policy=node.policy,
                             midlayer_request_shape_ref=node.request_shape_ref,
                             midlayer_evidence_refs=node.evidence_refs)
            if is_event and node.kind is EventKind.ALLOCATED:
                results.append(self._apply_access(
                    f"{prefix}:{node_id}", uid, "allocate", 0, rank_id, attrs,
                    data_size=allocation.size_bytes, data_kind=kind))
                known_ranges.clear()
                continue
            if is_event and node.kind is EventKind.FREED:
                continue  # Midlayer owns last-consumer retirement.
            initializing = is_event
            action = "write" if initializing else node.operation.value
            repeat = 1 if initializing else node.repeat
            spans = intervals[node_id]
            if initializing:
                if uid not in known_ranges:
                    known = []
                    for replica in self.memory_system.memory_manager.placements.replicas_for(uid):
                        if (replica.rank_id == rank_id or replica.tier in ("remote_hbf", "dram", "storage")) and replica.state not in ("released", "invalid", "allocated"):
                            known.extend(replica.attrs["initialized_ranges"] if "initialized_ranges" in replica.attrs
                                         else ((replica.object_offset_bytes, replica.object_end_bytes),))
                    known.sort()
                    known_ranges[uid] = known
                known = known_ranges[uid]
                missing = []
                for start, end in spans:
                    cursor = start
                    for left, right in known:
                        if cursor < min(left, end):
                            missing.append((cursor, min(left, end)))
                        cursor = max(cursor, right) if left <= end else end
                    if cursor < end:
                        missing.append((cursor, end))
                spans = missing
                if spans and allocation.allocation_id in producer_allocations:
                    raise ValueError(f"producer output is not initialized in HBFrame: {allocation.allocation_id}")
                if spans and self.memory_system.config.hbf_backend == "hbf_device" and any(
                        replica.tier in ("hbf", "remote_hbf") for replica in
                        self.memory_system.memory_manager.placements.replicas_for(uid)):
                    raise NotImplementedError("initial HBF contents must be declared before device initialization or written through a timed MemoryTask")
            emitted = []
            for occurrence in range(repeat):
                for index, (start, end) in enumerate(spans):
                    access_uid = f"{prefix}:{node_id}:{occurrence}:{index}"
                    if initializing:
                        initializations.append(self._apply_access(
                            access_uid, uid, action, end-start, rank_id, {**attrs, "initial_contents": True},
                            offset=start, data_size=allocation.size_bytes,
                            data_kind=kind))
                        known_ranges.clear()
                    else:
                        semantic = ("weight_read" if kind.startswith("weight") else "activation_read" if kind == "activation" else "read") if action == "read" else action
                        access = MemoryAccess(
                            access_uid=access_uid, semantic_op=semantic, data_uid=uid,
                            data_kind=kind, offset_bytes=start, size_bytes=end-start,
                            data_size_bytes=allocation.size_bytes,
                            dependency_access_uids=dependencies,
                            trace_entries=compact_entries[node_id] if node_id in compact_entries else (), attrs=attrs)
                        lowered.append(access)
                        emitted.append(access_uid)
            if not initializing:
                completion[node_id] = tuple(emitted)
        attrs = {"midlayer_program_id": program.program_id,
                 "midlayer_source_kind": None if source_memory is None else source_memory.kind.value,
                 "timing_scope": "memory_only_untimed_compute", "state_only": False}
        task = (MemoryTask(task_uid=prefix, issue_time_ps=self.time_ps, step_uid=prefix,
            operator_uid=prefix, rank_id=rank_id, accesses=tuple(lowered), attrs=attrs) if lowered else None)
        return tuple(results), tuple(initializations), task

    def _prepare_program(self, program, *, rank_id):
        """Validate and compile post-Cache work for the caller-owned timeline."""
        program = expand_tile_program(program, max_accesses=None, max_dependencies=None)
        if any(scope.rank != rank_id for scope in program.scopes):
            raise ValueError("program must describe the submitted rank only")
        unknown = [a.allocation_id for a in program.allocations if a.size_bytes is None]
        if unknown:
            raise NotImplementedError(f"unresolved allocation capacities: {unknown}")
        if not program.coverage.executable:
            raise NotImplementedError(
                "program retains unresolved logical targets/values; "
                f"coverage limitations: {program.coverage.limitations}")
        return program, self._compile_program(program)

    def _apply_access(self, uid, data_uid, action, size, rank_id, attrs, *,
                      offset=0, data_size, data_kind):
        """Apply one zero-time allocation or initial-content declaration."""
        from memory_hierarchy.interface import MemoryAccess, MemoryTask
        task = MemoryTask(
            task_uid=uid, issue_time_ps=self.time_ps, step_uid=uid,
            operator_uid=uid, rank_id=rank_id, attrs={"state_only": True},
            accesses=(MemoryAccess(
                access_uid=uid, semantic_op=action, data_uid=data_uid,
                data_kind=data_kind, offset_bytes=offset, size_bytes=size,
                data_size_bytes=data_size, attrs=attrs),))
        return self._apply_state_task(task)

    def _apply_state_task(self, task):
        """Commit a state-only Task at the caller's tick without advancing time."""
        if not self._step_open:
            raise RuntimeError("state updates require an open memory replay step")
        if not task.attrs["state_only"]:
            raise ValueError("timed storage tasks must use submit/advance")
        if self.serving_events is None:
            self.memory_system.submit(task)
            for result in self.memory_system.advance(task.issue_time_ps):
                self._ready_results[result.task_uid] = result
            if task.task_uid not in self._ready_results:
                raise RuntimeError("state-only task did not complete at its issue time")
            result = self._ready_results.pop(task.task_uid)
        else:
            result = self.serving_events.wait_for_task(task)
        if not result.accepted or result.error is not None:
            raise RuntimeError(result.error or "MemoryTask was rejected")
        if result.completion_time_ps != task.issue_time_ps:
            raise RuntimeError("state-only task must not advance simulated time")
        self.memory_system.take_completed_step_observations(task.step_uid)
        return result


    def measure_kernel(self, kernel, hardware, program, *, rank_id, source_memory,
                       bindings=None, pipeline_plan=None):
        """Obtain external statistics before the native overlap calculation."""
        from astermind.engine.compute.sysprism.src.kernel.kernel_spec import KernelType
        from astermind.engine.compute.sysprism.src.kernel.model_contract import PipelineWorkPlan
        if hardware.l2_replacement_residency_profile:
            raise NotImplementedError("graded Cache residency does not identify exact DRAM regions")
        if kernel.kind is KernelType.GEMM and isinstance(pipeline_plan, PipelineWorkPlan):
            from astermind.engine.compute.sysprism.src.kernel.memory_access_builder import gemm_pipeline_access_program
            source = gemm_pipeline_access_program(kernel, bindings, pipeline_plan,
                program_id=program.program_id)
            dram = cache_after_program(source, capacity_bytes=int(hardware.l2_replacement_capacity_bytes),
                flush_dirty=True, preserve_tiles=True)
        else:
            dram = cache_after_kernel(kernel, hardware, None,
                program_id=program.program_id, source_program=program)
        completed = self.simulate_program(dram, rank_id=rank_id, source_memory=source_memory)
        if completed.memory_task is None:
            return completed
        return self._service_statistics(completed, completed.results[-1])

    def simulate(self, program, *, rank_id):
        """Retained memory-only entry point for an already post-Cache program."""
        return self.simulate_program(program, rank_id=rank_id)

    def simulate_program(self, program, *, rank_id, source_memory=None):
        """Resolve one kernel's MemoryTask, advancing concurrent transfers when bound."""
        if program.coverage.semantics is not Semantics.TRANSACTION or any(
                access.entry != "dram" for access in program.accesses):
            raise NotImplementedError("timed HBFrame work requires post-Cache DRAM transactions")
        owns_step = not self._step_open
        if owns_step:
            self.begin_step()
        try:
            prepared = self.submit_prediction(HBFrameSimulation(program, (), ()),
                rank_id=rank_id, source_memory=source_memory, time_ps=self.time_ps)
            task = prepared.memory_task
            if task is None:
                return prepared
            if self.serving_events is not None:
                result = self.serving_events.wait_for_task(task)
                self.time_ps = result.completion_time_ps
                self.memory_system.complete_consumer(task.task_uid, self.time_ps)
                return self.complete_prediction(prepared, result)
            self.submit(task)
            while True:
                for result in self.advance(self.time_ps):
                    if result.task_uid != task.task_uid:
                        raise RuntimeError(f"unexpected memory replay completion {result.task_uid}")
                    return self.complete_prediction(prepared, result)
                next_time = self.next_event_time_ps
                if next_time is None:
                    raise RuntimeError("unfinished kernel memory replay has no future event")
                if next_time < self.time_ps:
                    raise RuntimeError("storage replay clock cannot move backwards")
                self.time_ps = next_time
        except BaseException:
            if owns_step:
                self.abort_step()
            raise
        finally:
            if owns_step and self._step_open:
                self.end_step()

    @staticmethod
    def _service_statistics(completed, result):
        """Separate directional service budgets from byte-weighted latency."""
        service = {"read": 0.0, "write": 0.0}
        latency_work = {"read": 0.0, "write": 0.0}
        resource_time, first_response = 0.0, 0.0
        limitations = []
        for component_uid, component in result.backend_stats.items():
            if "resource_service_time_ps" in component:
                resource_time = max(resource_time, component["resource_service_time_ps"] * 1e-12)
                for kind in service:
                    key = kind + "_resource_time_ps"
                    if key in component:
                        service[kind] = max(service[kind], component[key] * 1e-12)
            else:
                for kind in service:
                    key = kind + "_response_coverage_time_ps"
                    service[kind] = max(service[kind], component[key] * 1e-12)
                # Retain coupled read/write busy coverage for aggregate pricing.
                # These are access response intervals, not isolated bus/NAND work.
                intervals = sorted((row.start_time_ps, row.completion_time_ps)
                    for row in result.access_results if row.component_uid == component_uid)
                covered, end = 0, 0
                for left, right in intervals:
                    covered += max(0, right - max(left, end))
                    end = max(end, right)
                resource_time = max(resource_time, covered * 1e-12)
                limitations.append("device response coverage includes internal device queueing; used as effective service, not a resource lower bound")
        observed = {row.access_uid: row for row in result.access_results}
        node_routes = {"read": set(), "write": set()}
        transferred = {"read": 0, "write": 0}
        for access in completed.memory_task.accesses:
            if access.action not in service:
                continue
            size = (sum(entry.size_bytes * entry.repeat_count for entry in access.trace_entries)
                if access.trace_entries else access.size_bytes)
            row = observed[access.access_uid]
            node_routes[access.action].add((
                row.tier, row.component_uid, "midlayer_source_id" in access.attrs))
            transferred[access.action] += size
            separated = (row.component_uid in result.backend_stats
                and "resource_service_time_ps" in result.backend_stats[row.component_uid])
            if separated:
                latency_work[access.action] += row.response_latency_ps * size * 1e-12
                if access.action == "read":
                    first_response = max(first_response, row.response_latency_ps * 1e-12)
            # With no resource/latency decomposition the response is already
            # included in effective coverage; do not charge it a second time.
        # Live devices provide response coverage rather than isolated resource
        # work. Keep their effective service in aggregate/Roofline predictions too.
        resource_time = max(resource_time, *service.values())
        node_services = []
        if len(result.backend_stats) == 1:
            component_uid, = result.backend_stats
            component = result.backend_stats[component_uid]
            for kind in service:
                # A single HBM component provides a separated resource and
                # response measurement. A mixed route needs its own node DAG.
                if (node_routes[kind] == {("hbm", component_uid, True)}
                        and "resource_service_time_ps" in component
                        and transferred[kind] > 0 and service[kind] > 0):
                    node_services.append(ExternalMemoryNodeService(
                        "dram", "hbm", component_uid, kind, transferred[kind],
                        service[kind], latency_work[kind] / transferred[kind]))
        return replace(completed, resource_time_s=resource_time,
            first_response_s=first_response,
            direction_services=tuple((kind, service[kind], latency_work[kind]) for kind in service),
            node_services=tuple(node_services),
            limitations=tuple(dict.fromkeys(limitations)))

    @staticmethod
    def bind_memory_paths(completed, paths):
        """Normalize measured service with the native path's work denominator.

        T_path is a whole-kernel budget. The native pipeline subsequently uses
        work_fraction * worker_count to obtain its per-worker stage service.
        The latency projection is weighted by bytes, not an unweighted mean of
        requests with different sizes or counts.
        """
        totals = {kind: sum(size for _, action, size in paths if action == kind)
            for kind in ("read", "write")}
        directional = {kind: (service, latency) for kind, service, latency in completed.direction_services}
        measured = {node.access_kind: node for node in completed.node_services}
        path_counts = {kind: sum(action == kind for _, action, _ in paths)
            for kind in ("read", "write")}
        services = []
        path_node_services = []
        for name, kind, size in paths:
            if not directional and completed.memory_task is None:
                service, latency = 0.0, 0.0
            else:
                service, latency = directional[kind]
            denominator = totals[kind]
            services.append((name, service * size / denominator if denominator else 0.0,
                latency / denominator if denominator else 0.0))
            # With multiple same-direction paths the old aggregate
            # apportionment remains an estimate, not a node measurement.
            if kind in measured and path_counts[kind] == 1:
                path_node_services.append((name, measured[kind]))
        return replace(completed, path_services=tuple(services),
            path_node_services=tuple(path_node_services))


    def begin_step(self):
        self.memory_system.prepare_step(() if self.serving_events is None else
            tuple(self.serving_events.kernel_tasks.values()))
        self._step_open = True

    def submit_prediction(self, prepared, *, rank_id, source_memory, time_ps):
        """Bind one post-Cache task at the current storage replay timestamp."""
        self.time_ps = time_ps
        source, compiled = self._prepare_program(prepared.program, rank_id=rank_id)
        results, initializations, task = self._lower_compiled(
            source, compiled, rank_id=rank_id, source_memory=source_memory)
        if self.serving_events is not None:
            kernels = self.serving_events.kernel_tasks
            call_id = self.serving_events.active_call_id
            if call_id in kernels:
                managed = kernels[call_id]
                accesses = managed.accesses if task is None else (*task.accesses, *managed.accesses)
                task = managed.copy_with(issue_time_ps=time_ps, accesses=accesses)
        self.execution_stats["timed_kernels"] += 1
        return replace(prepared, results=results, initializations=initializations,
            memory_task=task)

    def submit(self, task):
        self.memory_system.submit(task)

    def advance(self, time_ps):
        """Return completions at the supplied storage replay timestamp."""
        self.time_ps = time_ps
        values = (*self._ready_results.values(), *self.memory_system.advance(time_ps))
        self._ready_results.clear()
        return values

    @property
    def next_event_time_ps(self):
        if self._ready_results:
            return self.time_ps
        return self.memory_system.next_event_time_ps

    def complete_prediction(self, prepared, result):
        if result is None:
            return prepared
        if not result.accepted or result.error is not None:
            raise RuntimeError(result.error or "MemoryTask rejected")
        self.memory_system.take_completed_step_observations(prepared.memory_task.step_uid)
        return replace(prepared, results=(*prepared.results, result))

    def apply_state(self, task, time_ps):
        """Apply a zero-time lifecycle update at a caller-owned timestamp."""
        if task is None:
            return
        self.time_ps = time_ps
        self._apply_state_task(task.copy_with(issue_time_ps=time_ps))

    def complete_consumer(self, identity, time_ps):
        self.memory_system.complete_consumer(identity, time_ps)

    def end_step(self):
        self._step_open = False

    def abort_step(self):
        self.memory_system.abort_step()
        self._step_open = False

    def close(self):
        if self.memory_system is not None:
            self.memory_system.close()


def _source_object_uid(allocation, source):
    if source is not None:
        persistent = dict(source.persistent_allocations)
        if allocation.allocation_id in persistent:
            return "midlayer-persistent:" + persistent[allocation.allocation_id]
    return "midlayer-object:" + json.dumps((
        allocation.device_id, allocation.memory_domain,
        allocation.allocation_id, allocation.allocated_event), separators=(",", ":"))
