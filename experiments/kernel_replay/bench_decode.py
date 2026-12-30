"""Identical per-step differential with a separate Python routing oracle."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

from device import a, split_network
from identity import check
from layout import Layout
from project import Projection
from catalog import load
from routes import ri
from interval import install


def probe(p, width, n):
    r = p.by_width[width]
    draws = r.draws
    if not draws and width > 1:
        raise ValueError("build the current native route sampler")
    rt = r.rt
    for step in (0, 2182, 833882):
        if not draws:
            break
        buf = draws.sample(step)
        for j, (call, mult, flag) in enumerate(r.moe[: draws.n]):
            gid = ri._shared_routing_group_id(
                step_id=f"prefill-0:vllm:{step}",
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
            hist = ri.seeded_expert_token_counts(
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
            if tuple(hist) != tuple(buf[259 * j + 3 : 259 * (j + 1)]):
                raise ValueError("native draws differ from dev")
    samples = [[["decode", 1, 500 + i + k, 0, 1] for k in range(width)] for i in range(n)]
    warm = dict(r.experts)

    def measure(toggle):
        r.draws = draws if toggle else None
        r.experts = warm.copy()
        results, wall, cpu = [], [], []
        for i, rows in enumerate(samples):
            t0, c0 = perf_counter_ns(), thread_time_ns()
            value = p(rows, i + 1000)
            cpu.append((thread_time_ns() - c0) / 1000)
            wall.append((perf_counter_ns() - t0) / 1000)
            results.append(value["device_ps"])
        return results, dict(
            p50_us=statistics.median(wall),
            p95_us=sorted(wall)[int(0.95 * n)],
            mean_us=statistics.mean(wall),
            thread_us=statistics.mean(cpu),
            entries=len(r.experts),
        )

    normal, base = measure(False)
    fast, trial = measure(True)
    if fast != normal:
        raise ValueError("different step prices")
    return dict(
        width=width,
        n=n,
        pp=p.device.pp,
        base=base,
        trial=trial,
        entries=len(warm),
        distinct_prices=len(set(fast)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("pp", type=int, choices=(2, 4))
    parser.add_argument("--experts")
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()
    check(Path.cwd())
    split_network()
    install()
    with a.metadata_collection_scope():
        p = Projection(Layout(8, args.pp, block_count=109941 if args.pp == 2 else 286195), batch_experts=True)
        meta = load(args.catalog, p)
        if args.experts:
            from expert_profiles import load as restore

            restore(args.experts, p, meta["hash"])
        for width in (1, 2, 4, 8, 16, 32, 64):
            print(json.dumps(probe(p, width, args.n)), flush=True)


if __name__ == "__main__":
    main()
