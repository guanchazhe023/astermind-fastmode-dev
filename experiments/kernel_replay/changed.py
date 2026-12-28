"""Reprice every changed service time identified by the numerical comparison."""

import argparse
import json
from itertools import islice
from pathlib import Path

from device import Device, a, measured, split_network
from identity import check


def row(prefix, suffix, i):
    with Path(str(prefix) + suffix).open() as f:
        return json.loads(next(islice(f, i, i + 1)))


def run():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("report", type=Path)
    opt = p.parse_args()
    check(Path.cwd())
    split_network()
    devices = {}
    failed = 0
    with a.metadata_collection_scope():
        for name, meta in json.loads(opt.report.read_bytes())["reductions"].items():
            if meta["row_changes"].get("device_ps", 0) != len(meta["first_device_deltas"]):
                raise RuntimeError("comparison list truncated")
            left, right = (opt.directory / v for v in name.split("/"))
            pp = json.loads(Path(str(left) + ".options").read_bytes())["pp"]
            for tail, i, delta in meta["first_device_deltas"]:
                if not tail.startswith(".cell_c") or not tail.endswith(".rows") or "/" in tail:
                    raise ValueError("not a deployed Cell")
                expected = row(left, tail, i)
                revised = row(right, tail, i)
                if (
                    expected["rows"] != revised["rows"]
                    or delta != revised["device_ps"] - expected["device_ps"]
                ):
                    raise RuntimeError("inputs or change list do not agree")
                if pp not in devices:
                    devices[pp] = Device(78, pp=pp, block_count=109941 if pp == 2 else 286195)
                ref = measured(devices[pp], revised["rows"], i)
                diff = revised["device_ps"] - ref["device_ps"]
                failed += bool(diff)
                print(
                    json.dumps(
                        {
                            "case": name,
                            "tail": tail,
                            "seq": i,
                            "rows": revised["rows"],
                            "reference": ref,
                            "grouped": expected["device_ps"],
                            "ordered": revised["device_ps"],
                            "delta": diff,
                            "kind": revised["kind"],
                        }
                    ),
                    flush=True,
                )
    if failed:
        raise SystemExit(f"{failed} ordered results differ from full dev")


if __name__ == "__main__":
    run()
