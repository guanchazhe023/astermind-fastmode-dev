"""Direct stage-by-stage oracle on all widths. Never loads precomputed latency files."""
import argparse
import json
from collections import Counter
from dataclasses import replace
from math import fsum
from pathlib import Path
from random import Random

from catalog import load
from device import a, split_network
from identity import check
from layout import Layout
from project import Projection


def lengths(w, capacity):
    # For constant length x this is the exact conservative L2 guard used by components.
    lo, hi = 1, 262145
    while hi > lo + 1:
        x = (lo + hi) // 2
        if w * (4228 + 132*x + 1024*((x+255)//256) + 4 + 8192 + 16384) <= capacity:
            lo = x
        else:
            hi = x
    edge = (2, 127, 128, 129, 255, 256, 257, 2047, 2048, 2049, 16384, 16385, 32768, lo, hi)
    for x in set(edge):
        if x <= 262144:
            yield (x,) * w
    rng = Random(1729 + w)
    for x in (256, 2048, 16384, lo):
        row = tuple(min(262144, max(2, x + rng.randrange(-128, 129))) for _ in range(w))
        yield row
        yield row[::-1]
    yield (2048,) * (w - 1) + (2047,)


def direct(recipe, kv):
    selected = tuple(min(n, 2048) for n in kv)
    sparse = []
    for i, (s, mult) in enumerate(recipe.attn):
        attrs = dict(s.attributes, kv_lens=kv)
        if "selected_kv_lens" in attrs:
            attrs["selected_kv_lens"] = selected
        actual = replace(s, shape=dict(s.shape, kv_len=max(kv), topk=max(selected)), attributes=attrs)
        cost = recipe.predict(actual)
        if i == 0:
            scores = cost.t_per_group["decode_logits"]
            select = cost.t_per_group["decode_topk"]
            index = mult * cost.t_total_s
        else:
            sparse.append(mult * cost.t_total_s)
    return (scores, select, fsum(sparse)), index + fsum(sparse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("pp", type=int, choices=(2, 4))
    args = parser.parse_args()
    check(Path.cwd())
    split_network()
    layout = Layout(8, args.pp, block_count={2: 109941, 4: 286195}[args.pp])
    with a.metadata_collection_scope():
        engine = Projection(layout, batch_experts=True)
        load(args.catalog, engine)
        for w in range(1, 65):
            recipe = engine.by_width[w]
            program = recipe.program
            counts = Counter()
            for kv in dict.fromkeys(lengths(w, program.cache_capacity)):
                if sum((n + 15) // 16 for n in kv) >= layout.block_count:
                    counts["over_pool"] += 1
                    continue
                components = program.components(kv)
                expected, total = direct(recipe, kv)
                if components is not None and components != expected:
                    raise AssertionError((w, kv, components, expected))
                if recipe.attention(kv) != total:
                    raise AssertionError(("attention", w, kv))
                counts["native" if components is None else "formula"] += 1
            print(json.dumps(dict(width=w, pp=args.pp, **counts)), flush=True)


if __name__ == "__main__":
    main()
