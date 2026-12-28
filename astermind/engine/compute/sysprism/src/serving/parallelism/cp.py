"""Context ownership is orthogonal to stage ownership."""

from dataclasses import replace


def apply(plan, config):
    if config.decode_context_parallel_size > 1:
        plan = replace(plan, enabled_strategies=plan.enabled_strategies + ("decode_context_parallel",),
            communication_rules=plan.communication_rules + ("decode_context_attention_merge",))
    if config.context_parallel_size == 1:
        return plan
    return replace(plan, enabled_strategies=plan.enabled_strategies + ("prefill_context_parallel",),
        communication_rules=plan.communication_rules + ("context_kv_all_gather", "context_hidden_restore"))


def context_query_intervals(count, phase, degree, lane):
    """Pinned PCPManager order: front and mirrored tail, decode replicated."""
    if (type(count) is not int or count < 0 or phase not in ("prefill", "decode")
            or type(lane) is not int or type(degree) is not int or not 0 <= lane < degree):
        raise ValueError("invalid context query extent, phase or lane")
    if count == 0:
        return ()
    if phase == "decode" or degree == 1:
        return ((0, count),)
    chunk = -(-count // (2 * degree))
    return tuple((i * chunk, min((i + 1) * chunk, count))
                 for i in (lane, 2 * degree - 1 - lane) if i * chunk < count)
