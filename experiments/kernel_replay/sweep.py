"""Validate the optional Decode catalog, native sampler and packed inputs."""

import argparse
import json
import random
from pathlib import Path

from device import Device, a, measured, split_network
from identity import check
from packed_step import PackedIncremental
from routes import sampler
from src.serving.workload import runtime_inputs as ri

from catalog import load


def inputs(blocks):
    rng = random.Random(20261228)
    for w in range(1, 65):
        cap = min((blocks - 100) // w * 16 - 1, 262140)
        for j in (0, 1):
            bounds = (
                1,
                15,
                16,
                17,
                255,
                256,
                257,
                511,
                512,
                513,
                2047,
                2048,
                2049,
                4097,
                16383,
                16384,
                16385,
                32769,
                65535,
                131071,
                262139,
            )
            lengths = [min(cap, rng.choice(bounds) if not j else rng.randint(1, cap)) for _ in range(w)]
            yield "width", 94000 + 3 * w + j, [["decode", 1, n, 0, 1] for n in lengths]
    for w in (1, 2, 8, 9, 33, 64):
        for j, h in enumerate((0, 8192, 90112)):
            rows = [["decode", 1, 100 + i * 217, 0, 1] for i in range(w - 1)] + [
                ["prefill", 8193 - w, h, 0, 0]
            ]
            yield "chunk", 81000 + 5 * w + j, rows


def run(catalog, pp):
    check(Path.cwd())
    split_network()
    blocks = 109941 if pp == 2 else 286195
    d = Device("compact", block_count=blocks, pp=pp)
    p = PackedIncremental(d)
    failures = 0
    with a.metadata_collection_scope():
        load(catalog, p)
        if len(p.by_width) != 64:
            raise ValueError("build --widths all for this sweep")
        full = Device(78, block_count=blocks, pp=pp)
        for name, seq, rows in inputs(blocks):
            # Check every catalog width against a fresh representative build.
            # Check packed-step specialization against the 78-layer reference.
            order = full if name == "chunk" else d
            base = measured(order, rows, seq)
            rate = p(rows, seq)
            diff = rate["device_ps"] - base["device_ps"]
            result = {
                "case": name,
                "pp": pp,
                "seq": seq,
                "rows": rows,
                "delta": diff,
                "reference": base,
                "optimized": rate,
                "native": sampler() is not None,
            }
            if name == "width":
                probe = p.by_width[len(rows)]
                rt = probe.rt
                for c, _, _ in probe.moe:
                    gid = ri._shared_routing_group_id(
                        step_id=f"prefill-0:vllm:{seq}",
                        layer_index=3,
                        tokens=len(rows),
                        num_experts=256,
                        topk=8,
                        model_config_sha256=probe.model,
                        pool_name="prefill-0",
                        tensor_parallel_size=8,
                        expert_parallel_size=1,
                        expert_rank_group=(c.rank,),
                        expert_placement_strategy="linear",
                    )
                    expected = ri.seeded_expert_token_counts(
                        len(rows),
                        256,
                        8,
                        source_id=rt.source_id,
                        root_seed=rt.root_seed,
                        moe_invocation_id=gid,
                        distribution=rt.distribution,
                        hot_expert_count=rt.hot_expert_count,
                        hot_expert_weight=rt.hot_expert_weight,
                    )
                    if expected != probe.histogram(seq, c.rank):
                        raise ValueError("routing draw mismatch")
                result["routing_vectors"] = pp
            failures += bool(diff)
            print(json.dumps(result), flush=True)
    if failures:
        raise SystemExit(f"{failures} changed device price(s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalog")
    p.add_argument("--pp", type=int, choices=(2, 4), default=2)
    x = p.parse_args()
    run(x.catalog, x.pp)
