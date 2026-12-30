"""Uniform distinct top-k routing for the V4.1 Flash workload."""

from collections import Counter, defaultdict

from .runtime_inputs import seeded_expert_routes, seeded_expert_token_counts
from .step_operator_graph import OperatorType as Op


_ROUTING = "user_uniform_flash_gpu_fpga"


def prompt_histogram(model, tokens, *, group, layer, seed):
    """Use one integer histogram for every tensor shard of a prompt group."""
    return seeded_expert_token_counts(tokens, model.num_experts, model.num_experts_per_tok,
        source_id=_ROUTING, root_seed=seed, moe_invocation_id=f"prefill-{group}:layer-{layer}")


def token_microbatches(concurrency, microbatches):
    if (type(concurrency) is not int or concurrency <= 0
            or type(microbatches) is not int or microbatches not in (1, 2, 3)):
        raise ValueError("provide a positive batch and 1, 2 or 3 FPGA microbatches")
    groups = min(concurrency, microbatches)
    return tuple(range(i * concurrency // groups, (i + 1) * concurrency // groups) for i in range(groups))


def routed_decode(add, model, pools, *, batches, route_step, layer, seed, routers):
    """One full chip/microbatch join, with a return to each contributing GPU.

    Keep token and expert identities through both packs. Only routed rows
    are microbatched. The GPU router and shared expert see the full DP batch.
    """
    dec, ep = pools["decode_gpu"], pools["experts"]
    owners = ep.parallel_plan.expert_to_shard
    routes = seeded_expert_routes(sum(map(len, batches)), model.num_experts, model.num_experts_per_tok,
        source_id=_ROUTING, root_seed=seed, moe_invocation_id=f"step-{route_step}:layer-{layer}:decode")
    returned = {rank: [] for rank in routers}
    for mb, tokens in enumerate(batches):
        assignments = defaultdict(lambda: defaultdict(list))
        for token in tokens:
            gpu = dec.ranks[token % len(dec.ranks)]
            for expert in routes[token]:
                chip = ep.ranks[owners[expert]]
                assignments[chip][gpu].append((token, expert))
        for chip, by_gpu in sorted(assignments.items()):
            prefix = f"layer-{layer}:mb-{mb}:chip-{chip}"
            counts = Counter(expert for records in by_gpu.values() for _, expert in records)
            incoming = []
            for gpu, records in sorted(by_gpu.items()):
                name = f"{prefix}:gpu-{gpu}"
                shape = dict(rows=len(records), hidden=model.hidden_size)
                packed = add(name + ":dispatch-pack", Op.GATHER, dec.name, gpu, shape,
                    (routers[gpu],), assignments=tuple(records))
                sent = add(name + ":dispatch", Op.P2P, ep.name, chip, shape, (packed,),
                    source_rank=gpu, destination_rank=chip)
                stored = add(name + ":receive-ddr", Op.MEMCPY, ep.name, chip, shape, (sent,),
                    direction="network_to_ddr")
                incoming.append(add(name + ":read-ddr", Op.MEMCPY, ep.name, chip, shape, (stored,),
                    direction="ddr_to_buffer"))
            shape = dict(rows=sum(counts.values()), hidden=model.hidden_size)
            packed = add(prefix + ":expert-pack", Op.GATHER, ep.name, chip, shape, incoming,
                expert_order=tuple(sorted(counts)))
            # Tokens selecting the same expert share a matrix only within
            # their own microbatch on its owning chip.
            done = add(prefix + ":experts", Op.FUSED_MOE, ep.name, chip,
                dict(**shape, intermediate=model.moe_intermediate_size), (packed,),
                expert_rows=tuple(sorted(counts.items())), swiglu_limit=model.swiglu_limit)
            for gpu, records in sorted(by_gpu.items()):
                name = f"{prefix}:gpu-{gpu}"
                shape = dict(rows=len(records), hidden=model.hidden_size)
                packed = add(name + ":return-pack", Op.GATHER, ep.name, chip, shape, (done,),
                    assignments=tuple(records))
                stored = add(name + ":write-ddr", Op.MEMCPY, ep.name, chip, shape, (packed,),
                    direction="hbm_to_ddr")
                outgoing = add(name + ":read-return", Op.MEMCPY, ep.name, chip, shape, (stored,),
                    direction="ddr_to_network")
                returned[gpu].append(add(name + ":return", Op.P2P, ep.name, chip, shape, (outgoing,),
                    source_rank=chip, destination_rank=gpu))
    return returned
