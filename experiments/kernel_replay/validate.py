"""Fixed-input dev device differential suite, including pipeline and chunk edges."""

import argparse
import json
import random
import sys
import traceback
from pathlib import Path

from device import Device, a, measured, split_network
from update import Incremental


def cases():
    for idx, rows in json.loads(
        (Path(__file__).resolve().parent / "workloads" / "long-fixed.json").read_text()
    ):
        yield "recorded", idx, rows
    for j, (q, h, g) in enumerate(
        (
            (1, 0, 1),
            (17, 0, 1),
            (65, 0, 0),
            (255, 0, 1),
            (256, 65, 1),
            (511, 0, 1),
            (1025, 0, 1),
            (2048, 0, 1),
            (2113, 0, 1),
            (4096, 0, 0),
            (8192, 0, 0),
        )
    ):
        yield "prefill", 500 + j, [["prefill", q, h, 0, g]]
    for j, (h, q, g) in enumerate(
        ((127, 11, 0), (1024, 101, 1), (2049, 3, 1), (8191, 128, 1), (33000, 513, 0), (66201, 2049, 1))
    ):
        yield "mixed", 600 + j, [["decode", 1, h, 0, 1], ["prefill", q, 0, 0, g]]
    r = random.Random(1228)
    for w in [1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32, 48, 64]:
        for j, limit in enumerate((93, 2049, 30000)):
            limit = min(limit, 109900 // w * 16 - 1)
            yield "decode", w * 1000 + j, [["decode", 1, r.randint(1, limit), 0, 1] for _ in range(w)]


def main():
    from identity import check

    check(Path.cwd())
    split_network()
    parser = argparse.ArgumentParser()
    parser.add_argument("--pp", type=int, choices=(2, 4), default=2)
    parser.add_argument("--mode", choices=("kernel", "compact"), default="compact")
    args = parser.parse_args()
    count = 109941 if args.pp == 2 else 286195
    full = Device(78, block_count=count, pp=args.pp)
    small = Device("compact" if args.mode == "compact" else 7, block_count=count, pp=args.pp)
    price = Incremental(small, "kernel")
    failures = 0
    with a.metadata_collection_scope():
        for kind, seq, rows in cases():
            record = {"pp": args.pp, "mode": args.mode, "category": kind, "seq": seq, "rows": rows}
            try:
                reference = record["reference"] = measured(full, rows, seq)
                value = record["experiment"] = price(rows, seq)
                record["delta"] = value["device_ps"] - reference["device_ps"]
            except (ArithmeticError, RuntimeError, ValueError, AssertionError, TypeError) as ex:
                record.update(error=type(ex).__name__, message=str(ex)[:420])
                traceback.print_exc(file=sys.stderr)
            print(json.dumps(record), flush=True)
            failures += record.get("delta") != 0
    if failures:
        raise SystemExit(f"{failures} fixed comparisons failed")


if __name__ == "__main__":
    main()
