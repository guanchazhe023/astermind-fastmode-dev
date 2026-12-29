"""Check raw validation receipts. Optionally recount old P/M coverage from scheduled rows."""
import json
import sys
from collections import Counter
from pathlib import Path

from pm_edges import inputs
from review_parallel import require
from shape_cases import cases
from shape_projection import shape_key


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def bag(rows):
    return Counter(json.dumps(row) for row in rows)


def review(root, pp, archive=None):
    attn = records(root / f"attn{pp}.jsonl")
    require([r["width"] for r in attn] == list(range(1, 65)), "missing Decode width")
    require(all(r["pp"] == pp and r["formula"] > 0 for r in attn), "invalid Attention receipt")
    report = dict(decode={k: sum(r.get(k, 0) for r in attn) for k in ("formula", "native", "over_pool")})
    groups = dict(keys=list(cases()), edge=list(inputs()))
    require(len({shape_key(r) for r in groups["keys"]}) == 298, "incomplete template space")
    if archive:
        files = ("v6p2", "v6tail2") if pp == 2 else ("v6p4",)
        old = [r for name in files for r in records(archive / (name + ".jsonl"))]
        require(all(shape_key(r["r"]) for r in old), "unexpected fallback")
        groups["next"] = [r["r"] for r in old if not r["available"]]
        report["eligible"] = dict(previous=len(old)-len(groups["next"]), current=len(old),
                                  max_width=max(len(r["r"]) for r in old))
    for name, rows in groups.items():
        vals = records(root / f"{name}{pp}.jsonl")
        require(bag(r["r"] for r in vals) == bag(rows), "input cohort differs")
        require(all(not r["diffs"] and r["delta_ps"] == 0 and tuple(r["sk"]) == shape_key(r["r"])
                    and r["ref_ps"] == r["trial"]["device_ps"] for r in vals), "kernel discrepancy")
        report[name] = dict(samples=len(vals), templates=sum(r["compile_s"] > 0 for r in vals),
                            original_s=sum(r["original"] for r in vals),
                            pricing_s=sum(r["fast"] for r in vals),
                            build_s=sum(r["compile_s"] for r in vals))
    full = records(root / f"full{pp}.jsonl")
    require(len(full) == 23 and all(r["delta_ps"] == 0 and r["full_ps"] == r["trial"]["device_ps"]
                                    for r in full), "full dev mismatch")
    report["full"] = dict(Counter(r["trial"]["kind"] for r in full))
    return report


if __name__ == "__main__":
    print(json.dumps({pp: review(Path(sys.argv[1]), pp, Path(sys.argv[2]) if len(sys.argv) > 2 else None)
                      for pp in (2, 4)}, indent=2))
