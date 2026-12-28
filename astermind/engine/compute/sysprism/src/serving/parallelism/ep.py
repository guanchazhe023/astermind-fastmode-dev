"""Expert-parallel plan rules."""

from dataclasses import replace
from astermind.engine.compute.sysprism.src.kernel.kernel_spec import linear_expert_partition

from .tp import source_moe_sequence_parallel


def dispatch_dimension(config, *, model=None):
    """All-gather disjoint input rows. Independent EP enters with full replicas."""
    if config.independent_expert_axis:
        return None
    if model is not None and model.attention_layout == "standard_gqa" and model.num_experts:
        # vLLM gathers hidden states and logits over PCP within each TP
        # lane. The TP sum follows the PCP sum-scatter. DP with EP instead
        # splits the router input over TP even without model-wide SP.
        if config.data_parallel_size == 1:
            return "data_context" if config.context_parallel_size > 1 else None
        # With DP the stage's expert group includes PCP as well as TP.
        # Dispatch once across the existing group, including idle lanes.
        if config.enable_expert_parallel:
            return "expert"
    # An internal MoE sequence split gives every tensor lane distinct
    # rows even when the rest of the model runs with replicated inputs.
    if model is not None and source_moe_sequence_parallel(model, config):
        return "expert"
    # With one DP queue the DSA router consumes the restored hidden rows.
    # The runner dispatches across PCP, then sums the tensor lanes.
    if (model is not None and model.attention_layout == "dsa_mla" and config.sequence_parallel_size > 1
            and config.context_parallel_size > 1 and config.data_parallel_size == 1):
        return "data_context"
    # DCP splits keys inside TP. It supplies no new rows to the router.
    if (config.enable_expert_parallel and not config.single_tensor_group_per_stage
            and config.sequence_parallel_size == config.tensor_parallel_size):
        return "expert"
    if config.data_parallel_size * config.context_parallel_size > 1:
        return "data_context"
    return None


def dispatched_expert_rows(model, config, rows_by_replica):
    """Physical rows after context gathering and per-queue TP padding."""
    if (len(rows_by_replica) != config.data_parallel_size
            or any(type(rows) is not int or rows < 0 for rows in rows_by_replica) or not any(rows_by_replica)):
        raise ValueError("Expert dispatch needs the physical rows of every replica")
    tp = config.tensor_parallel_size
    split = dispatch_dimension(config, model=model) == "expert"
    return config.context_parallel_size * sum(-(-rows // tp) * tp if split else rows for rows in rows_by_replica)


def profile_expert_rows(model, config, tokens):
    """A full dummy batch runs on each worker. Independent EP stays local."""
    if dispatch_dimension(config, model=model) is None:
        return tokens
    return dispatched_expert_rows(model, config, (tokens,) * config.data_parallel_size)


def apply(plan, config):
    dispatch = dispatch_dimension(config)
    if not config.enable_expert_parallel and not (dispatch and plan.num_experts):
        return plan
    if plan.num_experts <= 0:
        raise ValueError("expert parallelism requires num_experts > 0")
    ep_size = config.expert_parallel_size
    mapping = []
    for ep_rank in range(ep_size):
        mapping.extend(ep_rank for _ in linear_expert_partition(plan.num_experts, ep_size, ep_rank))
    if len(mapping) != plan.num_experts:
        raise RuntimeError("expert placement does not cover global experts")
    communication_rules = ()
    if dispatch:
        communication_rules += (
            "expert_dispatch_all_gatherv",
            "expert_combine_reduce_scatterv",
        )
    if config.tensor_parallel_size > 1 and dispatch != "expert":
        communication_rules += ("expert_output_all_reduce",)
    if config.independent_expert_axis:
        communication_rules += ("expert_axis_all_reduce",)
    return replace(
        plan,
        expert_to_shard=tuple(mapping),
        enabled_strategies=plan.enabled_strategies + (("expert_parallel",) if config.enable_expert_parallel else ()),
        communication_rules=(
            plan.communication_rules + communication_rules),
    )


def independent_reductions():
    """Routed weights are sliced on TP inside each orthogonal EP owner."""
    return ("tensor", "expert")


def local_expert_counts(counts, owned):
    """Keep global expert indexing, including inactive and empty owners."""
    members = frozenset(owned)
    return tuple(count if expert in members else 0 for expert, count in enumerate(counts))
