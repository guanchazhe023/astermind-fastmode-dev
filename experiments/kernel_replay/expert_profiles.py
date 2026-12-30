"""Observed block-FP8 expert classes, not batch durations.

No interpolation or changes to launch selection. A missing class takes
the standard dev estimator. A held-out histogram in an existing class
is repriced independently before publishing.
"""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from catalog import canonical


def identity(catalog_hash):
    return {"schema": 2, "catalog": catalog_hash, "builder": sha256(Path(__file__).read_bytes()).hexdigest()}


def load(path, engine, catalog_hash):
    doc = json.loads(Path(path).read_bytes())
    digest = doc.pop("sha256")
    if digest != sha256(canonical(doc)).hexdigest() or doc["identity"] != identity(catalog_hash):
        raise ValueError("incompatible or damaged expert table")
    hits = 0
    for width, entries in doc["classes"].items():
        r = engine.by_width[int(width)]
        for row in entries:
            *key, price = row
            if (
                type(key[0]) is not bool
                or len(key) not in (2, 4)
                or any(type(k) is not int or k < 1 for k in key[1:])
                or tuple(key) in r.experts
                or type(price) is not float
                or price <= 0
            ):
                raise ValueError("invalid or duplicate expert class")
            r.experts[tuple(key)] = price
            hits += 1
    # A bank is scoped to the sampler, seed, width, catalog and batch-shared
    # routing policy. A diagnostic stage run may still use the class cache.
    count = 0
    enabled = os.getenv("SYSPRISM_DISABLE_BANK") != "1"
    for width, values in doc.get("bank", {}).items():
        r = engine.by_width[int(width)]
        if len(values) != doc["steps"] or any(
            type(x) is not float or not math.isfinite(x) or x <= 0 for x in values
        ):
            raise ValueError("invalid expert bank")
        if enabled and r.draws is not None and r.draws.shared:
            if sampler_digest() != doc["sampler"]:
                raise ValueError("expert sampler changed, rebuild the bank")
            r.expert_bank = tuple(values)
            count += len(values)
    return {"count": hits, "bank_steps": count, "hash": digest}


def sampler_digest():
    return sha256(Path(os.environ["SYSPRISM_EXPERT_DRAWS"]).read_bytes()).hexdigest()


def prepare_bank(r, steps):
    """Precompute the exact routed term at real per-Cell scheduler indices."""
    d = r.draws
    if not d or not d.shared or "other" in d.kinds:
        raise ValueError("bank requires shared compiled block-FP8 routing")
    return [d.total(d.sample(seq)) for seq in range(steps)]


def fit(r, samples):
    if r.draws is None or "other" in r.draws.kinds:
        raise ValueError("requires compiled block-FP8 sampler")
    original = set(r.experts)
    checked = set()
    first = {}
    for index in range(samples):
        buf = r.draws.sample(5000000 + index)
        for j, (call, _, flag) in enumerate(r.moe):
            off = 0 if r.draws.shared else j * 259
            active, padded, peak = buf[off : off + 3]
            key = (
                (flag, active)
                if r.draws.kinds[j] == "naive"
                else (flag, active, padded, max(peak, (r.width + 3) // 4))
            )
            if key not in r.experts:
                first[key] = index
                r.expert(call, flag, tuple(buf[off + 3 : off + 259]))
                if key not in r.experts:
                    raise ValueError("derived key differs from estimator")
            elif key not in checked and index != first.get(key):
                # Re-execute all stages on a distinct observation.
                mode = r.mode
                try:
                    r.mode = "delta"
                    raw = r.expert(call, flag, tuple(buf[off + 3 : off + 259]))
                finally:
                    r.mode = mode
                if raw != r.experts[key]:
                    raise ValueError(f"inconsistent expert class {key}")
                checked.add(key)
    return [(*k, r.experts[k]) for k in sorted(checked - original)]


def main():
    from device import a, split_network
    from identity import check
    from project import Projection
    from layout import Layout
    from catalog import load as restore
    import time

    p = argparse.ArgumentParser()
    p.add_argument("catalog")
    p.add_argument("output", type=Path)
    p.add_argument("--pp", type=int, required=True)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--blocks", type=int)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--widths", default="all")
    args = p.parse_args()
    check(Path.cwd())
    split_network()
    blocks = args.blocks or {(8, 2): 109941, (8, 4): 286195}.get((args.tp, args.pp))
    if not blocks or args.samples < 2 or args.steps < 0:
        p.error("specify this layout's actual --blocks and at least two samples")
    engine = Projection(Layout(args.tp, args.pp, block_count=blocks), batch_experts=True)
    with a.metadata_collection_scope():
        meta = restore(args.catalog, engine)
        result = {"identity": identity(meta["hash"]), "classes": {}, "samples": args.samples,
                  "steps": args.steps, "sampler": sampler_digest(), "bank": {}}
        widths = sorted(engine.by_width) if args.widths == "all" else list(map(int, args.widths.split(",")))
        for width in widths:
            if width < 2:
                continue
            t = time.perf_counter()
            entries = fit(engine.by_width[width], args.samples)
            if args.steps:
                result["bank"][str(width)] = prepare_bank(engine.by_width[width], args.steps)
            print(
                json.dumps(dict(width=width, entries=len(entries), seconds=time.perf_counter() - t)),
                flush=True,
            )
            result["classes"][str(width)] = entries
    result["sha256"] = sha256(canonical(result)).hexdigest()
    with args.output.open("xb") as f:
        f.write(canonical(result))


if __name__ == "__main__":
    main()
