"""Physical fabrics shared by Serving configuration entry points."""

from astermind.engine.compute.sysprism.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.sysprism.src.kernel.kernel_spec import communication_backend
from astermind.engine.compute.sysprism.src.kernel.predictors.protobridge.adapter import (
    a800_proxy_profile_config_sha256, development_profile_config_sha256, resolve_registered_profile,
)
from astermind.engine.compute.sysprism.src.serving.parallelism.parallel_config import ParallelConfig
from astermind.engine.compute.sysprism.src.serving.parallelism.ep import dispatch_dimension
from astermind.engine.compute.sysprism.src.serving.parallelism.pp import pipeline_layer_ranges, pipeline_layer_ranges_for_model
from astermind.engine.compute.sysprism.src.serving.parallelism.tp import validate_gqa_parallelism

from .deployment_config import (
    CollectiveConfig, PipelineP2PConfig, RouterConfig, ScaleOutNetwork, WorkerPoolConfig,
    worker_role_operator_group, worker_role_phase,
)


def p2p_resource_id(link: str, source_pool: str, destination_pool: str) -> str:
    endpoints = tuple(sorted((source_pool, destination_pool)))
    return f"{link}:{endpoints[0]}--{endpoints[1]}"


def pd_transfer_link(hardware_by_id, requested: str | None) -> str:
    """Choose only a fabric with declared services at both PD endpoints."""
    if requested is not None and (not isinstance(requested, str) or not requested):
        raise ValueError("deployment.transfer_link must name a physical link")
    missing = [hw.hardware_id for hw in hardware_by_id.values()
               if any(key not in hw.interconnect or hw.interconnect[key] is None
                      for key in ("infiniband_bw_bytes_s", "pcie_bw_bytes_s"))]
    if requested == "infiniband" or requested is None and not missing:
        if missing:
            raise ValueError(f"PD InfiniBand requires PCIe and InfiniBand bandwidth at both endpoints, missing {missing}")
        return "infiniband"
    if len(hardware_by_id) != 1:
        raise ValueError("cross-hardware PD requires a common bilateral InfiniBand route")
    hardware, = hardware_by_id.values()
    link = HWSpec.intra_node_rank_link(hardware.hardware_id)
    if requested is not None and requested != link:
        raise ValueError(f"{hardware.hardware_id} has no declared {requested!r} rank fabric, expected {link!r}")
    hardware.analytical_link_bandwidth_bytes_s(link)
    return link


def protobridge_p2p_profile(hardware_id: str, requested_link: str):
    """Resolve the registered point-to-point profile for one hardware."""
    if requested_link == "roce":
        raise NotImplementedError(f"{hardware_id}: ProtoBridge lacks a registered RoCE send_recv profile")

    digest = development_profile_config_sha256(
        hardware_id, "send_recv", link=requested_link)
    profile = resolve_registered_profile(digest)
    if requested_link != profile.link:
        raise ValueError(
            "point-to-point link disagrees with the registered ProtoBridge "
            f"profile: requested={requested_link!r}, profile={profile.link!r}")
    return profile, digest


def tensor_profile_digests(hardware_id, backend, supplied):
    """Resolve the registered tensor profiles, including explicitly selected proxies."""
    if backend == "communication_roofline":
        if supplied != (None, None):
            raise ValueError("analytical Roofline collectives do not accept ProtoBridge profile SHA256 values")
        return supplied
    if backend != "protobridge_surrogate":
        raise ValueError(f"unknown collective backend: {backend!r}")
    operations = ("all_reduce", "all_gather")
    expected = tuple(development_profile_config_sha256(hardware_id, op) for op in operations)
    if supplied == (None, None) or supplied == expected:
        return expected
    if hardware_id == "nvidia_h200" and supplied == tuple(
            a800_proxy_profile_config_sha256(hardware_id, op) for op in operations):
        return supplied
    raise ValueError("ProtoBridge collective profile SHA256 values do not match the registered hardware/operation profiles")


def tensor_collective_configs(
    pool_name: str,
    tensor_parallel_size: int,
    hardware_id: str,
    backend: str,
    all_reduce_profile_sha256: str | None,
    all_gather_profile_sha256: str | None,
    *, rank_nic_ids=(), remote_link=None,
) -> tuple[CollectiveConfig, ...]:
    if not isinstance(pool_name, str) or not pool_name:
        raise ValueError("tensor collective pool name must be non-empty")
    if (isinstance(tensor_parallel_size, bool)
            or not isinstance(tensor_parallel_size, int)):
        raise TypeError("tensor parallel size must be an integer")
    if tensor_parallel_size == 1:
        return ()
    if tensor_parallel_size < 1:
        raise ValueError("tensor parallel size must be positive")
    if backend == "communication_roofline":
        link = (remote_link if remote_link is not None else
                HWSpec.configured_rank_link(hardware_id, intra_node=True, participant_nic_ids=rank_nic_ids))
        digests = tensor_profile_digests(hardware_id, backend,
            (all_reduce_profile_sha256, all_gather_profile_sha256))
        algorithms = ("ring", "ring")
        topologies = ("ring", "ring")
    elif backend == "protobridge_surrogate":
        supplied_digests = (
            all_reduce_profile_sha256,
            all_gather_profile_sha256,
        )
        if any(digest is None for digest in supplied_digests):
            raise ValueError(
                "ProtoBridge collectives require explicit all-reduce and "
                "all-gather profile SHA256 values")
        digests = tensor_profile_digests(hardware_id, backend, supplied_digests)
        proxy_selected = (hardware_id == "nvidia_h200" and
            digests[0] == a800_proxy_profile_config_sha256(hardware_id, "all_reduce"))
        if tensor_parallel_size != 2 and not proxy_selected:
            raise NotImplementedError(
                "TP>2 ProtoBridge requires the explicit H200 A800-parameter proxy profiles")
        profiles = tuple(
            resolve_registered_profile(digest)
            for digest in digests
            if digest is not None
        )
        links = {profile.link for profile in profiles}
        if len(links) != 1:
            raise ValueError(
                "ProtoBridge tensor profiles disagree on physical link")
        link = next(iter(links))
        algorithms = tuple(profile.algorithm for profile in profiles)
        topologies = tuple(profile.topology for profile in profiles)
    else:
        raise ValueError(
            f"unknown tensor collective backend: {backend!r}")
    resource_id = f"{link}:{pool_name}:tensor-fabric"
    return (
        CollectiveConfig(
            "all_reduce",
            algorithms[0],
            link,
            topologies[0],
            resource_id,
            backend,
            digests[0],
        ),
        CollectiveConfig(
            "all_gather",
            algorithms[1],
            link,
            topologies[1],
            resource_id,
            backend,
            digests[1],
        ),
    )


def moe_data_collective_configs(pool_name, hardware_id, data_parallel_size, backend, *,
                                model, rank_nic_ids=(), remote_link=None):
    """Model variable dispatch on an ideal pairwise fabric at the declared link rate."""
    if data_parallel_size == 1 or model.num_experts == 0:
        return ()
    link = (remote_link if remote_link is not None else
            HWSpec.configured_rank_link(hardware_id, intra_node=True, participant_nic_ids=rank_nic_ids))
    return tuple(CollectiveConfig(operation, "pairwise", link, "fully_connected",
        f"{link}:{pool_name}:expert-fabric", backend,
        development_profile_config_sha256(hardware_id, operation, link=link) if backend == "protobridge_surrogate" else None)
        for operation in ("all_gatherv", "reduce_scatterv"))


def pipeline_p2p_configs(
    pool_name: str,
    pipeline_parallel_size: int,
    *,
    hardware_id: str,
    backend: str,
    tensor_parallel_size: int = 1,
    ranks_per_node: int | None = None,
    infiniband_endpoint_path: str = "link_only",
    scale_out: ScaleOutNetwork | None = None,
    rank_nic_ids: tuple[str, ...] = (),
    node_ids: tuple[str, ...] = (),
) -> tuple[PipelineP2PConfig, ...]:
    communication_backend(backend)
    if (infiniband_endpoint_path not in ("link_only", "pcie_gpudirect_reference")
            or infiniband_endpoint_path == "pcie_gpudirect_reference" and
            (backend != "communication_roofline" or ranks_per_node is None)):
        raise ValueError("explicit GPUDirect reference needs an analytical backend and rank-to-node placement")
    if not isinstance(pool_name, str) or not pool_name:
        raise ValueError("pipeline P2P pool name must be non-empty")
    if (isinstance(pipeline_parallel_size, bool)
            or not isinstance(pipeline_parallel_size, int)):
        raise TypeError("pipeline parallel size must be an integer")
    if pipeline_parallel_size == 1:
        return ()
    if (isinstance(tensor_parallel_size, bool)
            or not isinstance(tensor_parallel_size, int)
            or tensor_parallel_size < 1):
        raise ValueError("pipeline tensor parallel size must be positive")
    if ranks_per_node is not None:
        if (isinstance(ranks_per_node, bool)
                or not isinstance(ranks_per_node, int)
                or ranks_per_node < 1):
            raise ValueError("pipeline ranks per node must be positive")
    if pipeline_parallel_size >= 2:
        configs = []
        for source_stage in range(pipeline_parallel_size - 1):
            # Use the first lane as the boundary template. The plan
            # resolves the actual endpoints of each send after DP expansion.
            first = source_stage * tensor_parallel_size
            if node_ids and scale_out is not None and ranks_per_node is None:
                src, dst = node_ids[first], node_ids[first + tensor_parallel_size]
            elif ranks_per_node is not None:
                src = f"node-{first // ranks_per_node}"
                dst = f"node-{(first + tensor_parallel_size) // ranks_per_node}"
            else:
                src = dst = "node-0"
            crosses_node = src != dst
            link = (scale_out.link if crosses_node and scale_out is not None else
                    HWSpec.configured_rank_link(hardware_id, intra_node=not crosses_node,
                                                participant_nic_ids=rank_nic_ids))
            digest = protobridge_p2p_profile(hardware_id, link)[1] if backend == "protobridge_surrogate" else None
            name = f"{src}-to-{dst}" if backend == "communication_roofline" and crosses_node else src
            resource_id = f"{link}:{pool_name}:{name}"
            configs.append(PipelineP2PConfig(
                source_stage,
                source_stage + 1,
                "send_recv",
                link,
                "point_to_point",
                resource_id,
                backend,
                digest,
                infiniband_endpoint_path if crosses_node else "link_only",
            ))
        return tuple(configs)
    raise NotImplementedError(
        "production pipeline P2P configuration requires positive PP")


def pool_parallelism(model, *, tp, pp, dp, cp, ep=None, sp=None, dcp=1, ep_axis=None, enable_expert_parallel=None):
    """Normalize explicit group relationships before assigning physical ranks."""
    if ep_axis not in (None, "shared", "independent"):
        raise ValueError("ep_axis must be shared or independent")
    if enable_expert_parallel is not None:
        if ep is not None or ep_axis is not None or type(enable_expert_parallel) is not bool:
            raise ValueError("enable_expert_parallel requires a boolean and implicit shared EP")
        # Historical CLI supplies the shared-axis switch, not a degree.
        # ParallelConfig checks the unit group and owns its actual extent.
        enabled = enable_expert_parallel
    elif type(ep) is not int or ep < 1:
        raise ValueError("ep must be a positive integer")
    else:
        enabled = ep > 1
    independent = ep_axis == "independent"
    if sp is None:
        sp = tp if not independent and enabled and dp > 1 and model.attention_layout != "dsv4_sparse_mla" else 1
    parallel = ParallelConfig(tensor_parallel_size=tp, pipeline_parallel_size=pp, data_parallel_size=dp,
        context_parallel_size=cp, enable_expert_parallel=enabled, sequence_parallel_size=sp,
        decode_context_parallel_size=dcp, expert_parallel_degree=ep if independent else None)
    if ep is not None and parallel.expert_parallel_size != ep:
        raise ValueError(f"vLLM EP={ep} must be 1 or TP × DP × CP = {parallel.expert_parallel_size}")
    if enabled and not model.num_experts:
        raise ValueError("expert parallelism requires a MoE model")
    return parallel


def pipeline_node_ids(name, parallelism, ranks_per_node, *, bind_ports):
    """Map logical ranks to nodes when the fabric models per-node ports.

    Heterogeneous P/D uses the separate bilateral service. Its endpoint
    contract has no shared NIC identity. The PP links still use the supplied
    rank placement in pipeline_p2p_configs.
    """
    if ranks_per_node is None:
        return ()
    if type(ranks_per_node) is not int or ranks_per_node < 1:
        raise ValueError(f"{name}: ranks_per_node must be a positive integer")
    if not bind_ports:
        # A bilateral-only transport has no per-node placement for a
        # collective, so the declared intra-stage fabric must be local.
        width = parallelism.worker_count // (parallelism.pipeline_parallel_size * parallelism.data_parallel_size)
        if ranks_per_node < parallelism.worker_count and ranks_per_node % width:
            raise ValueError(f"{name}: bilateral transport needs complete tensor groups on each node")
        return ()
    return tuple(f"{name}:node-{rank // ranks_per_node}" for rank in range(parallelism.worker_count))


def build_worker_pool(name, role, hardware_id, parallelism, *, model, backend,
                      profile_digests=(None, None), ranks=(), node_ids=None, ranks_per_node=None,
                      infiniband_endpoint_path="link_only", pipeline_layer_partition=None,
                      kv_cache=None, kv_transfer_layout=None, sharding=(), rank_nic_ids=(), scale_out=None):
    """Derive physical communication from a single pool's parallel groups."""
    # Geometry is checked only once the physical role is known. An AF FFN
    # pool never owns Q/K/V, and Attention does not own expert weights.
    group = worker_role_operator_group(role)
    if group == "ffn" and parallelism.decode_context_parallel_size > 1:
        raise ValueError("DCP requires an Attention owner")
    if group == "attention" and parallelism.enable_expert_parallel:
        raise ValueError("EP requires an FFN owner")
    if model.attention_layout == "standard_gqa":
        validate_gqa_parallelism(model, parallelism, attention=group != "ffn", ffn=group != "attention")
    if node_ids is None:
        node_ids = pipeline_node_ids(name, parallelism, ranks_per_node,
            bind_ports=scale_out is not None or worker_role_phase(role) == "colocated")
    tp = parallelism.tensor_parallel_size
    cp = parallelism.context_parallel_size
    independent = parallelism.independent_expert_axis
    stage_width = parallelism.worker_count // (parallelism.pipeline_parallel_size * parallelism.data_parallel_size)
    group_size = max(tp, cp, parallelism.expert_parallel_size if independent else 1)
    if (model.num_experts and not independent and (model.attention_layout == "standard_gqa"
            or model.attention_layout == "dsa_mla" and model.weight_dtype == "fp8" and cp == 1)):
        # Synchronous V1 dispatch exchanges its metadata over DP, even at TP1.
        group_size = max(group_size, parallelism.data_parallel_size)
    if pipeline_layer_partition is not None:
        ranges = pipeline_layer_ranges(model.num_hidden_layers, parallelism.pipeline_parallel_size,
                                      pipeline_layer_partition)
        pipeline_layer_partition = tuple(end - start for start, end in ranges)
        for start, _ in ranges[1:]:
            if (worker_role_operator_group(role) != "ffn" and model.indexer_types
                    and model.indexer_types[start] != "full"):
                source = max(i for i in range(start) if model.indexer_types[i] == "full")
                raise ValueError(f"{name}: PP missing top-k index transfer {source}→{start} "
                                 "(hidden and residual protocol)")
    if (pipeline_layer_partition is None and parallelism.pipeline_parallel_size > 1
            and worker_role_operator_group(role) != "ffn"):
        # The native allocator and the model may require stage boundaries
        # different from an even split (e.g. a local full indexer). Apply
        # the same partition to each engine, even when P and D use different PP.
        pp = parallelism.pipeline_parallel_size
        stages = pipeline_layer_ranges_for_model(model, pp)
        if stages != pipeline_layer_ranges(model.num_hidden_layers, pp):
            pipeline_layer_partition = tuple(end - start for start, end in stages)
    communication_backend(backend)
    if group_size > 1 and backend == "protobridge_surrogate" and profile_digests == (None, None):
        profile_digests = tensor_profile_digests(hardware_id, backend, profile_digests)
    # A rank alone on its node never needs a local peer link. Protocol
    # profiles still supply their registered local collective contract.
    remote_link = (scale_out.link if scale_out is not None and backend == "communication_roofline"
                   and len(set(node_ids)) == parallelism.worker_count and not rank_nic_ids else None)
    collectives = tensor_collective_configs(name, group_size, hardware_id, backend, *profile_digests,
        rank_nic_ids=rank_nic_ids, remote_link=remote_link)
    dispatch = dispatch_dimension(parallelism, model=model)
    if dispatch and worker_role_operator_group(role) != "attention":
        size = parallelism.expert_parallel_size if dispatch == "expert" else parallelism.data_parallel_size * cp
        collectives += moe_data_collective_configs(name, hardware_id, size, backend, model=model,
            rank_nic_ids=rank_nic_ids, remote_link=remote_link)
    pipeline = pipeline_p2p_configs(name, parallelism.pipeline_parallel_size, hardware_id=hardware_id,
        backend=backend, tensor_parallel_size=stage_width, ranks_per_node=ranks_per_node,
        infiniband_endpoint_path=infiniband_endpoint_path, scale_out=scale_out, rank_nic_ids=rank_nic_ids, node_ids=node_ids)
    return WorkerPoolConfig(name, role, hardware_id, parallelism, ranks, node_ids=node_ids,
        collectives=collectives, pipeline_p2p=pipeline, pipeline_layer_partition=pipeline_layer_partition,
        kv_cache=kv_cache, kv_transfer_layout=kv_transfer_layout, sharding=sharding, rank_nic_ids=rank_nic_ids, scale_out=scale_out)


def plan_worker_pools(mode, pools, *, model, transfer_link=None, router=RouterConfig(),
                      pipeline_layer_partition=None, activation_link=None,
                      route_backend=None,
                      kv_resource_id=None, dedicated_ib_nodes=True):
    """Connect physical worker pools and enforce the existing mode contracts."""
    from .af_disagg import build_af_disagg_plan
    from .colocated import build_colocated_plan
    from .deployment_config import DeploymentConfig, RouteConfig
    from .pd_disagg import build_pd_disagg_plan

    if type(dedicated_ib_nodes) is not bool:
        raise TypeError("dedicated_ib_nodes must be boolean")
    if pipeline_layer_partition is not None and mode != "colocated":
        raise ValueError("use per-pool pipeline partitions for disaggregated deployments")

    if mode in ("pd_disagg", "af_disagg", "pd_af_disagg"):
        communication_backend(route_backend)

    def route(src, dst, payload, link, resource=None):
        digest = None
        if route_backend == "protobridge_surrogate":
            _, digest = protobridge_p2p_profile(src.hardware_id, link)
        return RouteConfig(src.name, dst.name, payload, "send_recv", link,
            resource_id=p2p_resource_id(link, src.name, dst.name) if resource is None else resource,
            backend=route_backend, backend_config_sha256=digest)

    routes = []
    if dedicated_ib_nodes and mode == "pd_disagg" and transfer_link == "infiniband" and len({p.hardware_id for p in pools}) == 1:
        # One dedicated node per instance. Heterogeneous transports have a
        # route-level two-endpoint bound, no separate per-NIC service model.
        from dataclasses import replace
        pools = [p if p.node_ids else replace(
            p, node_ids=("node:" + p.name,) * p.parallelism.worker_count) for p in pools]
    if mode in ("af_disagg", "pd_af_disagg"):
        for phase in ("colocated", "prefill", "decode"):
            local = [pool for pool in pools if worker_role_phase(pool.role) == phase]
            attention = [pool for pool in local if worker_role_operator_group(pool.role) == "attention"]
            ffn = [pool for pool in local if worker_role_operator_group(pool.role) == "ffn"]
            for a, f in zip(attention, ffn, strict=True):
                for src, dst in ((a, f), (f, a)):
                    if src.scale_out is not None and set(src.node_ids).isdisjoint(dst.node_ids):
                        link = src.scale_out.link
                    else:
                        link = HWSpec.intra_node_rank_link(src.hardware_id) if activation_link is None else activation_link
                    routes.append(route(src, dst, "activation", link))
    if mode in ("pd_disagg", "pd_af_disagg"):
        engines = [pool for pool in pools if worker_role_operator_group(pool.role) != "ffn"]
        for p in (pool for pool in engines if worker_role_phase(pool.role) == "prefill"):
            for d in (pool for pool in engines if worker_role_phase(pool.role) == "decode"):
                routes.append(route(p, d, "kv", transfer_link, kv_resource_id))
    config = DeploymentConfig(mode, tuple(pools), tuple(routes), router=router)
    geometry = dict(num_layers=model.num_hidden_layers, num_experts=model.num_experts)
    if mode == "colocated":
        return build_colocated_plan(config, **geometry, pipeline_layer_partition=pipeline_layer_partition)
    if mode == "af_disagg":
        return build_af_disagg_plan(config, **geometry)
    if mode in ("pd_disagg", "pd_af_disagg"):
        return build_pd_disagg_plan(config, **geometry)
    raise ValueError(f"unsupported deployment mode {mode!r}")
