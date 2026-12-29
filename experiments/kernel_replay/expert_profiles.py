"""Observed block-FP8 expert classes, not batch durations.

No interpolation or changes to launch selection. A missing class takes
the standard dev estimator. A held-out histogram in an existing class
is repriced independently before publishing.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from catalog import canonical


def identity(catalog_hash):
    return {"schema": 1, "catalog": catalog_hash, "builder": sha256(Path(__file__).read_bytes()).hexdigest()}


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
    return {"count": hits, "hash": digest}


def fit(r, samples):
    if r.draws is None or "other" in r.draws.kinds:
        raise ValueError("requires compiled block-FP8 sampler")
    original = set(r.experts)
    checked = set()
    first = {}
    for index in range(samples):
        buf = r.draws.sample(5000000 + index)
        for j, (call, _, flag) in enumerate(r.moe):
            off = j * 259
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
    p.add_argument("--widths", default="all")
    args = p.parse_args()
    check(Path.cwd())
    split_network()
    blocks = args.blocks or {(8, 2): 109941, (8, 4): 286195}.get((args.tp, args.pp))
    if not blocks or args.samples < 2:
        p.error("specify this layout's actual --blocks and at least two samples")
    engine = Projection(Layout(args.tp, args.pp, block_count=blocks))
    with a.metadata_collection_scope():
        meta = restore(args.catalog, engine)
        result = {"identity": identity(meta["hash"]), "classes": {}, "samples": args.samples}
        widths = sorted(engine.by_width) if args.widths == "all" else list(map(int, args.widths.split(",")))
        for width in widths:
            if width < 2:
                continue
            t = time.perf_counter()
            entries = fit(engine.by_width[width], args.samples)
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
