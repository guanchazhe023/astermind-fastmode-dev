"""Dynamic kernel oracle. Recompute every changed price with no class reuse."""

import argparse
import json
from pathlib import Path
from random import Random

from catalog import check, load
from device import a, split_network
from interval import install
from layout import Layout
from project import Projection
from routes import ri


def compare(p, width, n):
    rng = Random(12290000 + 100 * p.layout.tp + width)
    edges = [1, 15, 16, 17, 255, 256, 257, 511, 512, 1024, 2046, 2047, 2048, 2049, 4095, 8192, 65536]
    cap = min(262142, (p.layout.block_count // width - 2) * 16)
    r = p.by_width[width]
    program, draws, mode = r.program, r.draws, r.mode
    old = len(r.experts)
    max_error = 0
    fallback = 0
    for index in range(n):
        if index < len(edges):
            lengths = [min(edges[index], cap)] * width
        elif index % 2:
            lengths = [min(rng.choice(edges), cap) for _ in range(width)]
        else:
            lengths = [rng.randint(1, cap) for _ in range(width)]
        seq = 900000 + 1000 * width + index
        rows = [["decode", 1, h, 0, 1] for h in lengths]
        fast = p(rows, seq)
        # A direct call for every changed physical kernel without extrapolation
        # or tile/active-expert cache. Use the same unmodified source launches.
        try:
            r.mode, r.program, r.draws = "delta", None, None
            raw = r.update(rows, seq)
        finally:
            r.mode, r.program, r.draws = mode, program, draws
        if draws:
            sample = draws.sample(seq)
            rt = r.rt
            for j, (call, _, _) in enumerate(r.moe):
                gid = ri._shared_routing_group_id(
                    step_id=f"prefill-0:vllm:{seq}",
                    layer_index=3,
                    tokens=width,
                    num_experts=256,
                    topk=8,
                    model_config_sha256=r.model,
                    pool_name="prefill-0",
                    tensor_parallel_size=p.device.tp,
                    expert_parallel_size=1,
                    expert_rank_group=(call.rank,),
                    expert_placement_strategy="linear",
                )
                h = ri.seeded_expert_token_counts(
                    width,
                    256,
                    8,
                    source_id=rt.source_id,
                    root_seed=rt.root_seed,
                    moe_invocation_id=gid,
                    distribution=rt.distribution,
                    hot_expert_count=rt.hot_expert_count,
                    hot_expert_weight=rt.hot_expert_weight,
                )
                if tuple(h) != tuple(sample[259 * j + 3 : 259 * (j + 1)]):
                    raise AssertionError(("router", seq, j))
        err = abs(fast["device_ps"] - raw["device_ps"])
        max_error = max(max_error, err)
        fallback = fast["fallbacks"]
        if err > 1:
            raise AssertionError((p.layout, seq, lengths, fast, raw))
    return dict(
        layout=vars(p.layout),
        width=width,
        cases=n,
        max_ps=max_error,
        state_fallbacks=fallback,
        added_classes=len(r.experts) - old,
        compiled=bool(draws),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tp", type=int)
    parser.add_argument("pp", type=int)
    parser.add_argument("--blocks", type=int, default=109941)
    parser.add_argument("--widths", default="1,2,4,8,9,16,32,64")
    parser.add_argument("--catalog")
    parser.add_argument("--experts")
    parser.add_argument("--n", type=int, default=24)
    args = parser.parse_args()
    check(Path.cwd())
    split_network()
    install()
    with a.metadata_collection_scope():
        p = Projection(Layout(args.tp, args.pp, block_count=args.blocks))
        if args.catalog:
            meta = load(args.catalog, p)
        if args.experts:
            from expert_profiles import load as restore

            restore(args.experts, p, meta["hash"])
        widths = range(1, 65) if args.widths == "all" else list(map(int, args.widths.split(",")))
        for width in widths:
            if width not in p.by_width:
                p([["decode", 1, i + 1, 0, 1] for i in range(width)], width + 8)
            print(json.dumps(compare(p, width, args.n)), flush=True)


if __name__ == "__main__":
    main()
