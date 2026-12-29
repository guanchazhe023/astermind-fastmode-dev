"""Optional exact per-length prices for the width-one Decode attention subgraph.

The values are the indexer and sparse-attention contribution alone. Their
original binary64 precision survives JSON encoding. All other kernels, the
expert branch, transport, admission, and completion keep their original path.
"""

from hashlib import sha256
from pathlib import Path
from math import isfinite
import argparse
import json
from random import Random
from time import perf_counter

from catalog import canonical, load


def binding(digest):
    return dict(
        schema=1,
        catalog=digest,
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
        kind="single_decode_attention",
        first_kv=2,
    )


class Lengths:
    def __init__(self, program, values):
        self.raw = program
        self.prices = tuple(values)
        self.hits = 0
        self.misses = 0

    @property
    def fallbacks(self):
        return self.raw.fallbacks

    def evaluate(self, kv):
        (length,) = kv
        if 2 <= length < len(self.prices) + 2:
            self.hits += 1
            return self.prices[length - 2]
        self.misses += 1
        return self.raw.evaluate(kv)


def restore(path, engine, digest):
    doc = json.loads(Path(path).read_bytes())
    checksum = doc.pop("sha256")
    if sha256(canonical(doc)).hexdigest() != checksum or doc["binding"] != binding(digest):
        raise ValueError("wrong or damaged attention table")
    values = doc["prices"]
    if not 1 <= len(values) <= 262143 or any(
        type(v) is not float or not isfinite(v) or v <= 0 for v in values
    ):
        raise ValueError("invalid attention price")
    r = engine.by_width[1]
    if r.width != 1 or r.program is None or isinstance(r.program, Lengths):
        raise ValueError("requires an unwrapped width-one program")
    r.program = Lengths(r.program, values)
    return dict(through=len(values) + 1, hash=checksum)


def main():
    from device import a, split_network
    from identity import check
    from project import Projection
    from layout import Layout

    p = argparse.ArgumentParser()
    p.add_argument("catalog", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, default=65536)
    p.add_argument("--verify", type=int, default=64)
    args = p.parse_args()
    check(Path.cwd())
    split_network()
    c = json.loads(args.catalog.read_bytes())["contract"]
    g = c["geometry"]
    if not 2 <= args.limit <= min(262144, (g["block_count"] - 1) * g["block_size"]):
        p.error("length outside the deployment")
    with a.metadata_collection_scope():
        engine = Projection(Layout(c["tp"], c["pp"], **g))
        meta = load(args.catalog, engine)
        r = engine.by_width[1]
        t = perf_counter()
        prices = [r.attention((v,)) for v in range(2, args.limit + 1)]
        elapsed = perf_counter() - t
        selected = {2, 15, 16, 17, 255, 256, 257, 511, 512, 1023, 2047, 2048, 2049, 4095, 8192, args.limit}
        selected.update(Random(20261229).sample(range(2, args.limit + 1), min(args.verify, len(prices))))
        selected = sorted(v for v in selected if v <= args.limit)
        raw, mode = r.program, r.mode
        try:
            r.program = None
            r.mode = "delta"
            for v in selected:
                actual = r.attention((v,))
                if prices[v - 2] != actual:
                    raise ValueError(f"direct dev attention disagrees at KV={v}: {prices[v - 2]} vs {actual}")
        finally:
            r.program = raw
            r.mode = mode
        doc = {"binding": binding(meta["hash"]), "prices": prices}
        doc["sha256"] = sha256(canonical(doc)).hexdigest()
        with args.out.open("xb") as f:
            f.write(canonical(doc))
        miss = r.attention((args.limit + 1,)) if args.limit < 262144 else None
        result = restore(args.out, engine, meta["hash"])
        if any(r.attention((v,)) != price for v, price in enumerate(prices, 2)):
            raise ValueError("length table round trip failed")
        if miss is not None and (r.attention((args.limit + 1,)) != miss or r.program.misses != 1):
            raise ValueError("incorrect miss fallback")
        print(json.dumps(dict(result, checked=selected, seconds=elapsed, bytes=args.out.stat().st_size)))


if __name__ == "__main__":
    main()
