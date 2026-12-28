"""Recheck extremes of each observed phase against a native 78-layer device."""

import argparse
import json
from pathlib import Path

from device import Device, a, measured, split_network
from identity import check


def select(group):
    by = {}
    for line, receipt in enumerate(group):
        b = receipt["rows"]
        if receipt.get("chunk"):
            phase = "packed_mixed" if len(b) > 1 else "packed_prefill"
        elif all(r[0] == "decode" for r in b):
            phase = "d1" if len(b) == 1 else "multi"
        elif all(r[0] == "prefill" for r in b):
            phase = "prefill"
        else:
            phase = "mixed"
        context = sum(r[1] + r[2] for r in b)
        for name, score in (("length_min", -context), ("length_max", context), ("width_max", len(b))):
            key = (phase, name)
            if key not in by or by[key][0] < score:
                by[key] = (score, line, receipt)
    seen = set()
    for (phase, name), (_, line, r) in sorted(by.items()):
        if line not in seen:
            seen.add(line)
            yield phase, name, r


def rows(inputs):
    opts = json.loads(Path(str(inputs) + ".options").read_bytes())
    for cell in sorted(opts["shares"]):
        with Path(str(inputs) + "." + cell + ".rows").open() as f:
            for receipt in map(json.loads, f):
                yield dict(receipt, cell=cell)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--pp", choices=(2, 4), type=int, required=True)
    args = p.parse_args()
    check(Path.cwd())
    split_network()
    device = Device(78, pp=args.pp, block_count=109941 if args.pp == 2 else 286195)
    failed = 0
    with a.metadata_collection_scope():
        for prefix in args.inputs:
            opts = json.loads(Path(str(prefix) + ".options").read_bytes())
            if opts["pp"] != args.pp:
                raise ValueError("wrong layout")
            for phase, metric, r in select(rows(prefix)):
                ref = measured(device, r["rows"], r["seq"])
                delta = r["device_ps"] - ref["device_ps"]
                failed += bool(delta)
                print(
                    json.dumps(
                        {
                            "case": prefix.name,
                            "cell": r["cell"],
                            "step": r["seq"],
                            "phase": phase,
                            "selection": metric,
                            "rows": r["rows"],
                            "reference": ref,
                            "observed": r["device_ps"],
                            "delta": delta,
                        }
                    ),
                    flush=True,
                )
    if failed:
        raise SystemExit(f"{failed} device changes")


if __name__ == "__main__":
    main()
