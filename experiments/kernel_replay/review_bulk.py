"""Check ordered prices, simulated results and wall clock in a one-Cell comparison."""

import argparse
import json
from pathlib import Path

from review import results_changed


def compare(prefix):
    def read(mode, ext):
        return json.loads(Path(f"{prefix}-{mode}.{ext}").read_bytes())

    ref = read("native", "json")
    expected = read("native", "totals")
    rows = {}
    for mode in ("native", "old", "burst"):
        data, metrics = read(mode, "json"), read(mode, "totals")
        steps, counts = metrics["steps"], metrics["counts"]
        if read(mode, "cfg") != read("native", "cfg") or results_changed(ref, data):
            raise ValueError(f"{prefix} {mode}: event or input mismatch")
        if not metrics["price_digest"] or any(
            metrics[k] != expected[k] for k in ("steps", "price_digest")
        ):
            raise ValueError(f"{prefix} {mode}: ordered prices differ")
        if any(r["status"] != "completed" for r in data["result"]["requests"].values()):
            raise ValueError(f"{prefix} {mode}: unfinished requests")
        bulk = metrics["decode"].get("storage_bulk", 0)
        if mode != "burst" and (bulk or counts.get("moe_bank")):
            raise ValueError("unexpected acceleration in control")
        if mode == "burst" and not bulk:
            raise ValueError("no stable reservation was exercised")
        report = dict(steps=steps, bulk=bulk, bank=counts.get("moe_bank", 0))
        decode = sum(n for k, n in counts.items() if k.startswith("path_decode_"))
        if steps == 513 and decode == 512 and counts.get("shape_cold") == 1:
            report["decode_wall_us"] = metrics["after_first_s"] * 1e6 / decode
        rows[mode] = report
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", nargs="+")
    args = parser.parse_args()
    print(json.dumps({p: compare(p) for p in args.prefix}, indent=2))
