"""Exercise ordered price accumulation on previously extracted full-dev labels."""

import argparse
import json
from pathlib import Path

from device import Device, a, split_network
from identity import check
from interval import install
from packed_step import PackedIncremental

from catalog import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("catalog", type=Path)
    p.add_argument("--pp", type=int, required=True, choices=(2, 4))
    p.add_argument("--warm", action="store_true")
    args = p.parse_args()
    check(Path.cwd())
    install()
    split_network()
    d = Device("compact", pp=args.pp, block_count=109941 if args.pp == 2 else 286195)
    p = PackedIncremental(d, ordered=True)
    failed = 0
    with a.metadata_collection_scope():
        load(args.catalog, p)
        records = list(map(json.loads, args.inputs.read_bytes().splitlines()))
        if args.warm:
            # A distinct alternate length for every packed width, before the
            # selected examples. The comparison must exercise update(), too.
            from packed_step import key

            for x in records:
                width = key(x["rows"])
                if width is not None and width not in p.packed:
                    queries = [["decode", 1, 512 + j, 0, 1] for j in range(width - 1)]
                    queries.append(["prefill", 8193 - width, 123, 0, 0])
                    p(queries, 900000 + width)
        for x in records:
            if x["reference"]["depth"] != 78:
                raise RuntimeError("expected full-dev labels")
            quote = p(x["rows"], x["step"])
            delta = quote["device_ps"] - x["reference"]["device_ps"]
            failed += bool(delta)
            print(json.dumps(dict(x, former_delta=x["delta"], delta=delta, ordered=quote)), flush=True)
    if failed:
        raise SystemExit(f"{failed} changed device predictions")


if __name__ == "__main__":
    main()
