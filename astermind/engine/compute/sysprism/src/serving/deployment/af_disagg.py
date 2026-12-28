"""Attention/FFN disaggregated deployment validation and builder."""

from dataclasses import replace

from .deployment_config import (
    DeploymentConfig,
    worker_role_operator_group,
    worker_role_phase,
)
from .deployment_plan import DeploymentPlan, build_deployment_plan


def validate_af_config(config: DeploymentConfig) -> None:
    """Require one-to-one Attention/FFN pairs with reciprocal routes."""

    if not isinstance(config, DeploymentConfig):
        raise TypeError("AF validation requires a DeploymentConfig")
    if config.mode == "af_disagg":
        expected_phases = ("colocated",)
    elif config.mode == "pd_af_disagg":
        expected_phases = ("prefill", "decode")
    else:
        raise ValueError("AF validation requires af_disagg or pd_af_disagg mode")

    if config.mode == "af_disagg":
        allowed_payloads = {"activation"}
    elif config.mode == "pd_af_disagg":
        allowed_payloads = {"activation", "kv"}
    else:
        raise ValueError("AF route validation received an unknown mode")
    unexpected_payloads = sorted({
        route.payload for route in config.routes
        if route.payload not in allowed_payloads
    })
    if unexpected_payloads:
        raise ValueError(
            f"{config.mode} has unsupported route payloads: "
            f"{unexpected_payloads}")

    pools_by_name = {pool.name: pool for pool in config.worker_pools}
    pairs = []
    expected_pool_names = set()
    for phase in expected_phases:
        by_group = {}
        for operator_group in ("attention", "ffn"):
            matches = [
                pool for pool in config.worker_pools
                if worker_role_phase(pool.role) == phase
                and worker_role_operator_group(pool.role) == operator_group
            ]
            if not matches:
                raise ValueError(
                    f"AF deployment requires at least one {phase} "
                    f"{operator_group} pool")
            by_group[operator_group] = tuple(matches)
            expected_pool_names.update(pool.name for pool in matches)
        if len(by_group["attention"]) != len(by_group["ffn"]):
            raise ValueError(
                f"AF deployment requires equal {phase} Attention and FFN "
                "pool counts; found "
                f"{len(by_group['attention'])} and {len(by_group['ffn'])}")
        pairs.append((phase, by_group["attention"], by_group["ffn"]))

    unexpected_pools = sorted(set(pools_by_name) - expected_pool_names)
    if unexpected_pools:
        raise ValueError(
            f"AF deployment has non-AF or duplicate-phase pools: {unexpected_pools}")

    activation_routes = tuple(
        route for route in config.routes if route.payload == "activation")
    for route in activation_routes:
        if (route.source_pool not in pools_by_name
                or route.destination_pool not in pools_by_name):
            raise ValueError(
                "activation route references a pool outside the AF deployment: "
                f"{route.source_pool!r}->{route.destination_pool!r}")
        source = pools_by_name[route.source_pool]
        destination = pools_by_name[route.destination_pool]
        source_phase = worker_role_phase(source.role)
        destination_phase = worker_role_phase(destination.role)
        source_group = worker_role_operator_group(source.role)
        destination_group = worker_role_operator_group(destination.role)
        if (source_phase != destination_phase
                or {source_group, destination_group} != {"attention", "ffn"}):
            raise ValueError(
                "activation routes must connect Attention and FFN pools in "
                f"the same phase: {route.source_pool!r}->{route.destination_pool!r}")

    expected_directed_routes = set()
    for phase, attention_pools, ffn_pools in pairs:
        ffn_names = {pool.name for pool in ffn_pools}
        paired_ffn_names = set()
        for attention_pool in attention_pools:
            forward = [
                route for route in activation_routes
                if route.source_pool == attention_pool.name
                and route.destination_pool in ffn_names
            ]
            if len(forward) != 1:
                raise ValueError(
                    "AF deployment requires exactly one outgoing activation "
                    f"route for {phase} Attention pool "
                    f"{attention_pool.name!r}; found {len(forward)}")
            ffn_name = forward[0].destination_pool
            if ffn_name in paired_ffn_names:
                raise ValueError(
                    f"AF deployment pairs {phase} FFN pool {ffn_name!r} "
                    "with more than one Attention pool")
            paired_ffn_names.add(ffn_name)
            reverse = [
                route for route in activation_routes
                if route.source_pool == ffn_name
                and route.destination_pool == attention_pool.name
            ]
            if len(reverse) != 1:
                raise ValueError(
                    "AF deployment requires exactly one activation route for "
                    f"{ffn_name!r}->{attention_pool.name!r}; found "
                    f"{len(reverse)}")
            expected_directed_routes.update((
                (attention_pool.name, ffn_name),
                (ffn_name, attention_pool.name),
            ))
        if paired_ffn_names != ffn_names:
            raise ValueError(
                f"AF deployment must pair every {phase} FFN pool exactly "
                f"once; unpaired={sorted(ffn_names - paired_ffn_names)}")

    actual_directed_routes = [
        (route.source_pool, route.destination_pool)
        for route in activation_routes
    ]
    if (len(actual_directed_routes) != len(expected_directed_routes)
            or set(actual_directed_routes) != expected_directed_routes):
        raise ValueError(
            "AF deployment activation routes must be exactly the reciprocal "
            "one-to-one Attention/FFN pairs")


def build_af_disagg_plan(config: DeploymentConfig, *, num_layers: int,
                         num_experts: int = 0):
    validate_af_config(config)
    if config.mode == "pd_af_disagg":
        from .pd_disagg import build_pd_disagg_plan
        return build_pd_disagg_plan(
            config, num_layers=num_layers, num_experts=num_experts)
    return build_deployment_plan(config, num_layers=num_layers, num_experts=num_experts)


def reciprocal_activation_routes(deployment: DeploymentPlan):
    """Return the unique outgoing activation per physical pool, or None for a mismatched plan."""
    pools = deployment.worker_pools
    result = {}
    for route in deployment.routes:
        if route.payload != "activation":
            continue
        src, dst = pools[route.source_pool], pools[route.destination_pool]
        if (src.name in result or worker_role_phase(src.role) != worker_role_phase(dst.role)
                or {worker_role_operator_group(src.role), worker_role_operator_group(dst.role)}
                   != {"attention", "ffn"}):
            return None
        result[src.name] = route
    if result.keys() != pools.keys() or any(
            result[route.destination_pool].destination_pool != name for name, route in result.items()):
        return None
    return result


def activation_pair(deployment: DeploymentPlan, attention_name: str) -> DeploymentPlan:
    """The physical Attention/FFN endpoints participating in one invocation."""
    if deployment.mode not in ("af_disagg", "pd_af_disagg"):
        raise ValueError("activation tracing requires an AF deployment")
    attention = deployment.worker_pools[attention_name]
    routes = reciprocal_activation_routes(deployment)
    if worker_role_operator_group(attention.role) != "attention" or routes is None:
        raise ValueError("AF requires a reciprocal same-phase FFN partner for each Attention Scheduler")
    ffn = deployment.worker_pools[routes[attention_name].destination_pool]
    # Keep physical ranks, group identities and route IDs. Unrelated replicas
    # and PD handoffs do not participate in this invocation's activation graph.
    pair = {attention_name: attention, ffn.name: ffn}
    groups = {name: tuple(pool for pool in members if pool in pair)
              for name, members in deployment.data_parallel_groups.items() if any(p in pair for p in members)}
    return replace(deployment, worker_pools=pair, data_parallel_groups=groups,
                   routes=(routes[attention_name], routes[ffn.name]))


def activation_rank_pairs(source, destination, layer):
    """Send a complete boundary value once per receiving physical copy.

    TP and orthogonal EP both hold replicas after the boundary reduction.
    PCP rows and DP requests are distinct and must match at both ends.
    """
    from astermind.engine.compute.sysprism.src.serving.parallelism.rank_groups import rank_coordinates, rank_from_coordinates

    if (worker_role_phase(source.role) != worker_role_phase(destination.role)
            or {worker_role_operator_group(source.role), worker_role_operator_group(destination.role)}
            != {"attention", "ffn"}):
        raise ValueError("activation endpoints must be a same-phase Attention/FFN pair")
    src, dst = source.parallel_plan, destination.parallel_plan
    if (src.num_layers != dst.num_layers or type(layer) is not int or not 0 <= layer < src.num_layers):
        raise ValueError("AF needs a valid common decoder layer")
    if ((src.config.data_parallel_size, src.config.context_parallel_size)
            != (dst.config.data_parallel_size, dst.config.context_parallel_size)):
        raise ValueError("AF requires matching DP requests and PCP intervals")
    # The flattened local replica index preserves matching lanes at equal
    # widths and distributes fan-out across all complete sender copies.
    src_ep = src.config.expert_parallel_size if src.config.independent_expert_axis else 1
    dst_ep = dst.config.expert_parallel_size if dst.config.independent_expert_axis else 1
    pairs = []
    for logical in dst.logical_ranks_for_pipeline_stage(dst.layer_to_pipeline_stage[layer]):
        lane = rank_coordinates(dst.config, logical)
        tensor, expert = divmod(lane.tensor * dst_ep + lane.expert, src_ep)
        sender = rank_from_coordinates(src.config, data=lane.data, pipeline=src.layer_to_pipeline_stage[layer],
            context=lane.context, tensor=tensor % src.config.tensor_parallel_size, expert=expert)
        pairs.append((source.physical_rank_for_logical_rank(sender),
                      destination.physical_rank_for_logical_rank(logical)))
    return tuple(pairs)


def validate_af_placement(deployment, model):
    """Check the execution requirements of full-row GQA activation service."""
    from astermind.engine.compute.sysprism.src.serving.parallelism.tp import validate_gqa_parallelism

    routes = reciprocal_activation_routes(deployment)
    if not routes:
        raise ValueError("AF needs reciprocal same-phase Attention and FFN routes")
    for pool in deployment.worker_pools.values():
        config = pool.parallel_plan.config
        attention = worker_role_operator_group(pool.role) == "attention"
        if pool.parallel_plan.num_layers != model.num_hidden_layers:
            raise ValueError(f"{pool.name}: AF layer count disagrees with the model")
        if not config.is_rank_local or len(pool.ranks) != config.worker_count:
            raise NotImplementedError(f"{pool.name}: full AF exchange needs replicated boundary rows and stage-local TP groups")
        if attention and config.enable_expert_parallel:
            raise ValueError("AF expert parallelism belongs to the FFN pool")
        if not attention and pool.kv_cache is not None:
            raise ValueError(f"{pool.name}: FFN cannot own an Attention KV cache")
        validate_gqa_parallelism(model, config, attention=attention, ffn=not attention)
        if config.tensor_parallel_size > 1:
            pool.collective_for("all_reduce")
            if attention:
                pool.collective_for("all_gather")
        if attention:
            for stage in range(config.pipeline_parallel_size - 1):
                pool.pipeline_p2p_for(stage, stage + 1)
