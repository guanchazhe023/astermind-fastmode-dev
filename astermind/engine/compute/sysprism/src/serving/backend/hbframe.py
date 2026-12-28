"""Bind Serving deployments, kernel calls and storage lifetimes to HBFrame."""

from dataclasses import replace
from graphlib import TopologicalSorter

from astermind.engine.compute.sysprism.src.kernel.hbframe.adapter import HBFrameAdapter, _object_kind, _source_object_uid
from astermind.engine.compute.sysprism.src.kernel.memory_access import EventKind, region_intervals


class HBFrameServingAdapter(HBFrameAdapter):
    """Own the Serving metadata needed to run physical kernel memory tasks."""

    def __init__(self, memory_system=None, *, deployment=None, allow_tiered=False):
        super().__init__(memory_system, deployment=deployment, allow_tiered=allow_tiered)
        self._rank_ids = None
        self._kv_layout = None
        self._replica_rank_groups = ()
        self._initial_weight_regions = ()

    def initialize_serving(self, model, serving_deployment, block_size_tokens):
        """Declare dense source storage before constructing the scheduler."""
        from memory_hierarchy.interface import MemorySystem
        if self.memory_system is not None:
            return
        if model.model_type not in ("qwen3", "llama") or model.num_experts:
            if self.tiered:
                raise NotImplementedError("HBFrame tiered Serving requires a dense Qwen3 or Llama source")
            return
        from memory_hierarchy.interface import MemoryDataLayout, RankMemoryData, WeightRegionSpec
        from memory_hierarchy.state import KVStateConfig
        from astermind.engine.compute.sysprism.src.serving.kv_cache.model_residency import deployment_weight_placements
        if block_size_tokens != KVStateConfig.kv_block_size_tokens:
            raise ValueError("native KV block size does not match the HBFrame deployment")
        self.validate_deployment(serving_deployment, model=model)
        weights = {}
        for row in deployment_weight_placements(model, serving_deployment):
            if not row["storage_bytes"]:
                if row["alias_of"] == "model.embed_tokens.weight":
                    rank = row["physical_rank"]
                    self._weight_aliases[f"midlayer-persistent:rank:{rank}:lm-head:weight"] = (
                        f"midlayer-persistent:rank:{rank}:embedding:weight")
                continue
            name = row["object"].rsplit("/", 1)[-1]
            layer, identity = _dense_weight_identity(name)
            key = row["physical_rank"], layer, identity
            weights[key] = weights[key] + row["storage_bytes"] if key in weights else row["storage_bytes"]
        self._serving_weights = {rank: {
            f"midlayer-persistent:rank:{rank}:{identity}": size
            for (owner, _, identity), size in weights.items() if owner == rank}
            for rank in self._rank_ids}
        self.memory_system = MemorySystem.initialize(MemoryDataLayout(tuple(
            RankMemoryData(rank, tuple(
                WeightRegionSpec(f"midlayer-persistent:rank:{rank}:{identity}", size, "weight", layer)
                for (owner, layer, identity), size in weights.items() if owner == rank),
                self._kv_layout[rank]) for rank in self._rank_ids)), deployment=self._deployment)

    def validate_deployment(self, serving_deployment, *, model=None, source_owned_kv=False):
        self._rank_ids = _memory_ranks(serving_deployment)
        pools = tuple(serving_deployment.worker_pools.values())
        if len(pools) > 1:
            if any((pool.parallel_plan.config, pool.hardware_id) !=
                    (pools[0].parallel_plan.config, pools[0].hardware_id) for pool in pools[1:]):
                raise NotImplementedError("replica initialization requires identical per-pool rank layouts")
            self._replica_rank_groups = tuple(pool.ranks for pool in pools)
        if type(source_owned_kv) is not bool:
            raise TypeError("source-owned KV declaration must be explicit")
        if self.memory_system is None:
            if (model is not None and model.target_semantics is not None
                    and model.target_semantics.workload_contract == "kimi_k2_6_vllm_0_27_1_logical_v1"):
                from astermind.engine.compute.sysprism.src.serving.kv_cache.model_residency import kimi_k25_outer_loader_payload_bytes
                from memory_hierarchy.interface import WeightRegionSpec
                # The default source loads these modules even for text-only
                # requests. Declare their actual parameters without inventing
                # kernel accesses; the existing initial-weight tasks commit them.
                initial_weights = []
                for pool in pools:
                    entries = kimi_k25_outer_loader_payload_bytes(model,
                        pool.parallel_plan.config, vision_tensor_parallel_mode="weights")
                    initial_weights.extend((rank, WeightRegionSpec(
                        f"midlayer-persistent:rank:{rank}:{path}", size, "weight", -1))
                        for rank in pool.ranks for path, size in entries.items())
                self._initial_weight_regions = tuple(initial_weights)
            if source_owned_kv:
                # RankMemoryData permits absent token/layer KV layout. Actual
                # KV objects still come from source allocation/view programs
                # and their allocate/read/write tasks with exact byte sizes.
                # This disables only the legacy token-allocation interface.
                self._kv_layout = {rank:() for rank in self._rank_ids}
            else:
                if model is None:
                    raise ValueError("Source initialization requires the Midlayer model's KV layout")
                self._kv_layout = kv_layout_from_deployment(model, serving_deployment)
        elif self.memory_system.data_layout.rank_ids != self._rank_ids:
            raise ValueError("HBFrame physical ranks do not match the Midlayer deployment")

    def communication_tasks(self, call, program):
        """Commit participant tensor regions, not the collective's word/packet trace."""
        from memory_hierarchy.interface import MemoryAccess, MemoryTask
        from astermind.engine.compute.sysprism.src.kernel.memory_communication import communication_operand_layouts
        allocations = {a.allocation_id: a for a in program.allocations}
        views = {view.view_id: view for view in program.views}
        reads, writes = communication_operand_layouts(call.kernel_spec)
        ports = tuple((action, views[name], rank) for action, names, operands in (
            ("read", call.memory_bindings.read_views, reads),
            ("write", call.memory_bindings.write_views, writes))
            for name, (rank, _) in zip(names, operands, strict=True))
        roles = call.memory_source.allocation_roles() if call.memory_source is not None else {}
        before, after = [], []
        reserved = set()
        reduces = call.kernel_spec.transfer.operation in ("all_reduce", "reduce_scatter")
        prefix = f"midlayer:{self._sequence + 1}:{call.call_id}.communication"
        self._sequence += 1
        for action, view, rank in ports:
            allocation = allocations[view.allocation_id]
            if allocation.size_bytes is None:
                raise ValueError("communication requires declared allocation capacities")
            uid = self.object_uid(allocation, call.memory_source)
            kind = _object_kind(roles[allocation.allocation_id]) if allocation.allocation_id in roles else "buffer"
            if action == "write" and (uid, rank) not in reserved:
                reserved.add((uid, rank))
                before.append(MemoryAccess(f"reserve:{len(reserved)}", "allocate", uid, kind,
                    data_size_bytes=allocation.size_bytes, rank_id=rank))
            for left, right in region_intervals(view.region()):
                row = MemoryAccess(f"{action}:{len(before) + len(after)}", action, uid, kind,
                    offset_bytes=left, size_bytes=right-left,
                    data_size_bytes=allocation.size_bytes, rank_id=rank)
                (before if action == "read" else after).append(row)
        read_regions = {(a.data_uid, a.offset_bytes, a.offset_bytes + a.size_bytes)
            for a in before if a.action == "read"}
        written = set()
        for index, access in enumerate(after):
            key = access.data_uid, access.offset_bytes, access.offset_bytes + access.size_bytes
            if key in written or not reduces and key in read_regions:
                after[index] = replace(access, semantic_op="replica_write")
            written.add(key)
        if reduces:
            by_object = {}
            for access in after:
                if access.data_uid not in by_object:
                    by_object[access.data_uid] = set()
                by_object[access.data_uid].add((access.offset_bytes, access.offset_bytes + access.size_bytes))
            for ranges in by_object.values():
                ordered = sorted(ranges)
                if any(right > left for (_, right), (left, _) in zip(ordered, ordered[1:])):
                    raise NotImplementedError("shared reduction outputs require identical or disjoint regions")
        if not before or not after:
            raise ValueError("communication must declare its source and destination regions")
        def task(phase, accesses):
            uid = prefix + "." + phase
            return MemoryTask(uid, 0, uid, call.call_id, tuple(accesses), attrs={"state_only": True})
        return task("prepare", before), task("commit", after)

    def initialize_sources(self, sources, programs):
        """Import source-owned initial state once; Midlayer owns call execution."""
        from memory_hierarchy.interface import MemoryAccess, MemorySystem, MemoryTask
        if hasattr(self, "_serving_weights"):
            for source in sources:
                sizes = self._serving_weights[source.rank]
                roles = source.allocation_roles()
                for allocation in source.allocations:
                    if allocation.allocation_id in roles and roles[allocation.allocation_id] == "weight":
                        uid = self.object_uid(allocation, source)
                        if uid not in sizes:
                            raise ValueError(f"Forward weight {uid!r} is missing from the HBFrame inventory")
                        if sizes[uid] != allocation.size_bytes:
                            raise ValueError(f"initialized HBFrame weight {uid!r} has a different source size")
        if self.memory_system is None:
            if self._rank_ids is None or self._kv_layout is None:
                raise ValueError("Bind the Midlayer deployment and model before source initialization")
            data = memory_data_from_sources(sources, rank_ids=self._rank_ids,
                kv_bytes_by_rank=self._kv_layout, replica_rank_groups=self._replica_rank_groups,
                initial_weight_regions=self._initial_weight_regions)
            initial_tasks = initial_tasks_from_programs(
                zip(sources, programs, strict=True))
            declared = {(access.data_uid, access.rank_id)
                for task in initial_tasks for access in task.accesses}
            replica_weights = []
            for rank in data.ranks:
                for weight in rank.weights:
                    if (weight.region_uid, rank.rank_id) not in declared:
                        replica_weights.append(MemoryAccess(f"replica-weight:{len(replica_weights)}",
                            "allocate", weight.region_uid, "weight", rank_id=rank.rank_id,
                            data_size_bytes=weight.size_bytes))
                        replica_weights.append(MemoryAccess(f"replica-weight:{len(replica_weights)}",
                            "replica_write", weight.region_uid, "weight", rank_id=rank.rank_id,
                            size_bytes=weight.size_bytes, data_size_bytes=weight.size_bytes,
                            attrs={"initial_contents": True}))
            if replica_weights:
                initial_tasks += (MemoryTask("midlayer:replica-weights", 0, "midlayer:replica-weights",
                    "midlayer:replica-weights", tuple(replica_weights), attrs={"state_only": True}),)
            self.memory_system = MemorySystem.initialize(data, deployment=self._deployment, initial_tasks=initial_tasks)
            self._deployment = self._kv_layout = None
            self._initial_weight_regions = ()

    def consumer_objects(self, program, source, rank_id, communication=()):
        """Describe storage identities; Midlayer decides their last consumer."""
        roles = source.allocation_roles() if source is not None else {}
        objects = {}
        for allocation in program.allocations:
            if allocation.memory_domain.startswith(("logical-shared", "logical-register-state")):
                continue
            kind = _object_kind(roles[allocation.allocation_id]) if allocation.allocation_id in roles else "buffer"
            if self.serving_events is not None and self.serving_events.managed_kv and kind == "kv_cache":
                continue
            uid = self.object_uid(allocation, source)
            ranks = ({access.rank_id for task in communication for access in task.accesses
                if access.data_uid == uid} if communication else (rank_id,))
            for rank in ranks:
                objects[(uid, rank)] = (allocation, kind)
        return objects

    def release_objects(self, identity, objects):
        from memory_hierarchy.interface import MemoryAccess, MemoryTask
        accesses = tuple(MemoryAccess(f"release:{index}", "release", uid, kind,
            rank_id=rank, data_size_bytes=allocation.size_bytes)
            for index, (uid, rank, allocation, kind) in enumerate(objects))
        if accesses:
            self._sequence += 1
            uid = f"midlayer:{self._sequence}:{identity}:retire"
            self.apply_state(MemoryTask(uid, self.time_ps, uid, identity, accesses,
                attrs={"state_only": True}), self.time_ps)
        self.complete_consumer(identity, self.time_ps)


def _memory_ranks(serving_deployment):
    """Physical ranks are declared by Midlayer, independently of TP/EP/PP/DP."""
    if serving_deployment.mode != "colocated" or any(
            pool.role != "colocated" for pool in serving_deployment.worker_pools.values()):
        raise NotImplementedError("HBFrame integration requires colocated inference pools")
    ranks = tuple(sorted(rank for pool in serving_deployment.worker_pools.values() for rank in pool.ranks))
    if ranks != tuple(range(len(ranks))):
        raise NotImplementedError("HBFrame integration requires ordered physical ranks starting at zero")
    return ranks


def initial_tasks_from_programs(programs):
    """Import source-declared persistent storage, never future producer outputs.

    Logical bindings carry the same allocations/events as their exported
    program; native generated work supplies the actual pre-Cache program.
    Transient inputs and outputs retain their normal runtime allocation lifetime.
    """
    from memory_hierarchy.interface import MemoryAccess, MemoryTask
    objects = {}
    for source, program in programs:
        persistent = dict(source.persistent_allocations)
        initialized_workspace = set()
        if "memory_initialized_workspace" in source.attributes:
            workspace = dict(zip((role for role, _ in source.attributes["symbolic_callee_views"]),
                source.workspace_views, strict=True))
            initialized_workspace.update(workspace[role].allocation_id
                for role in source.attributes["memory_initialized_workspace"])
        roles = source.allocation_roles()
        ready = None
        for allocation in program.allocations:
            if allocation.allocation_id not in persistent:
                continue
            if allocation.size_bytes is None:
                raise ValueError("Initial storage requires a declared object capacity")
            rank = int(allocation.device_id.removeprefix("rank:"))
            uid = _source_object_uid(allocation, source)
            key = (uid, rank)
            kind = _object_kind(roles[allocation.allocation_id]) if allocation.allocation_id in roles else "buffer"
            if key not in objects:
                objects[key] = [allocation.size_bytes, kind, []]
            size, previous_kind, regions = objects[key]
            if size != allocation.size_bytes:
                raise ValueError("Initial source declarations disagree on persistent object capacity")
            if kind != "buffer":
                if previous_kind not in ("buffer", kind):
                    raise ValueError("Initial source declarations disagree on persistent object kind")
                objects[key][1] = kind
            if kind.startswith("weight") or allocation.allocation_id in initialized_workspace:
                regions.append((0, size))
            else:
                # INITIALIZED is a region-level caller declaration. A
                # persistent object may have old input regions and later
                # producer regions in the same program. Only import events
                # whose closure excludes COMPUTE_DONE/current writes.
                if ready is None:
                    events = {event.event_id: event for event in program.events}
                    ready = {}
                    for event_uid in TopologicalSorter({name: tuple(ref.node_id for ref in event.dependencies
                            if ref.node_id in events) for name, event in events.items()}).static_order():
                        event = events[event_uid]
                        ready[event_uid] = event.kind in (EventKind.ALLOCATED, EventKind.BARRIER, EventKind.INITIALIZED) and all(
                            ref.node_id in ready and ready[ref.node_id] for ref in event.dependencies)
                regions.extend(interval for event in program.events
                    if event.allocation_id == allocation.allocation_id
                    and event.kind is EventKind.INITIALIZED and ready[event.event_id]
                    for interval in region_intervals(event.region))
    accesses = []
    for (uid, rank), (size, kind, regions) in objects.items():
        accesses.append(MemoryAccess(f"initial:{len(accesses)}", "allocate", uid, kind,
            rank_id=rank, data_size_bytes=size))
        merged = []
        for left, right in sorted(regions):
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        for left, right in merged:
            accesses.append(MemoryAccess(f"initial:{len(accesses)}", "replica_write", uid, kind,
                offset_bytes=left, size_bytes=right-left, data_size_bytes=size, rank_id=rank,
                attrs={"initial_contents": True}))
    return (() if not accesses else (MemoryTask("midlayer:initial", 0, "midlayer:initial",
        "midlayer:initial", tuple(accesses), attrs={"state_only": True}),))


def _dense_weight_identity(name):
    if name in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        return -1, {"model.embed_tokens.weight": "embedding:weight",
            "model.norm.weight": "final-norm:weight", "lm_head.weight": "lm-head:weight"}[name]
    prefix, layer, path = name.split(".", 3)[1:]
    if prefix != "layers":
        raise ValueError(f"unsupported dense weight object {name!r}")
    suffix = {
        "input_layernorm.weight": "input-norm",
        "post_attention_layernorm.weight": "post-attn-norm",
        "self_attn.qkv_proj.weight": "qkv",
        "self_attn.o_proj.weight": "o-proj",
        "self_attn.q_norm.weight": "q-norm",
        "self_attn.k_norm.weight": "k-norm",
        "mlp.gate_up_proj.weight": "gate-up",
        "mlp.down_proj.weight": "down",
    }[path]
    return int(layer), f"layer-{layer}:{suffix}:weight"


def memory_data_from_sources(sources, *, rank_ids, kv_bytes_by_rank, replica_rank_groups=(),
                             initial_weight_regions=()):
    """Declare weights from actual parameter ports, preserving source identity."""
    from memory_hierarchy.interface import MemoryDataLayout, RankMemoryData, WeightRegionSpec
    weights = {rank: {} for rank in rank_ids}
    for source in sources:
        roles = source.allocation_roles()
        for allocation in source.allocations:
            if allocation.allocation_id not in roles or roles[allocation.allocation_id] != "weight":
                continue
            uid = _source_object_uid(allocation, source)
            weights[source.rank][uid] = WeightRegionSpec(uid, allocation.size_bytes, "weight", -1)
    if replica_rank_groups:
        populated = next(group for group in replica_rank_groups if all(weights[rank] for rank in group))
        for group in replica_rank_groups:
            for source_rank, rank in zip(populated, group, strict=True):
                if weights[rank]:
                    continue
                # Independent DP workers load the same parameters. Project
                # their declarations, never their runtime contents or KV state.
                prefix = f"midlayer-persistent:rank:{source_rank}:"
                for weight in weights[source_rank].values():
                    if not weight.region_uid.startswith(prefix):
                        raise ValueError("replica parameter lacks its source-owned rank identity")
                    uid = f"midlayer-persistent:rank:{rank}:" + weight.region_uid.removeprefix(prefix)
                    weights[rank][uid] = replace(weight, region_uid=uid)
    for rank, weight in initial_weight_regions:
        weights[rank][weight.region_uid] = weight
    return MemoryDataLayout(tuple(RankMemoryData(rank, tuple(weights[rank].values()),
        tuple(kv_bytes_by_rank[rank])) for rank in rank_ids))


def kv_layout_from_deployment(model, serving_deployment):
    """Project Midlayer's own layer partition and KV storage rules."""
    _memory_ranks(serving_deployment)
    result = {}
    for pool in serving_deployment.worker_pools.values():
        plan = pool.parallel_plan
        if plan.config.context_parallel_size != 1 or plan.config.sequence_parallel_size != 1:
            raise NotImplementedError("CP/SP require an explicit source-declared per-rank KV layout")
        for stage in range(plan.config.pipeline_parallel_size):
            layers = tuple(layer for layer, owner in enumerate(plan.layer_to_pipeline_stage) if owner == stage)
            sizes = tuple((layer, model.kv_bytes_per_token_for_layer_range(
                plan.config.tensor_parallel_size, layer, layer + 1)) for layer in layers)
            for rank in pool.physical_ranks_for_pipeline_stage(stage):
                result[rank] = sizes
    return result


def initialize_adapter(data, deployment, *, serving_deployment, initial_programs=()):
    """Use the caller's data declarations and canonical physical deployment."""
    from memory_hierarchy.interface import MemorySystem
    if data.rank_ids != _memory_ranks(serving_deployment):
        raise ValueError("declared physical ranks do not match the Midlayer deployment")
    return HBFrameServingAdapter(MemorySystem.initialize(data, deployment=deployment,
        initial_tasks=initial_tasks_from_programs(initial_programs)))
