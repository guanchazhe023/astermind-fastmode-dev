"""Aggregate by logical Batch count. Do not average the window averages."""

import argparse
import csv
import json
from math import floor, fsum
from pathlib import Path

HERE = Path(__file__).parent
AREAS = ("east", "west", "central")
BUDGET_SECONDS = 36000


def aggregate(model, stages, pp, run):
    unit = [model[f"{run}{pp}_{area}"] for area in AREAS]
    series = "30-60" if run in ("sim", "opt", "best", "ord") else "5-12"
    traces = [
        json.loads((HERE / "workloads" / "geo" / f"{area}-{series}.json").read_bytes()) for area in AREAS
    ]

    def total(field):
        return sum(x[field] for x in unit)

    assert all(
        x["requests"] == tr["total"] and x["cards"] == 256 for x, tr in zip(unit, traces, strict=True)
    )
    n = total("steps")

    def mean(field):
        return fsum(x[field] * x["steps"] for x in unit) / n

    inside = mean("batch_us")
    outside = mean("outside_us")
    wall = total("start_to_result_s")
    loop = total("loop_s")
    assert abs(loop * 1e6 / n - inside - outside) < 1e-5
    d = [stages[x["case"]] for x in unit]
    return {
        "series": run,
        "pp": pp,
        "cards": 256,
        "cells": unit[0]["cells"],
        "windows": len(unit),
        "warm_s_per_window": traces[0]["warm"],
        "scored_s_per_window": traces[0]["score"],
        "requests": total("requests"),
        "scored": sum(x["scored"] for x in traces),
        "missing_parents": sum(x["missing_parents"] for x in traces),
        "output": total("output"),
        "batches": n,
        "batches_per_request": n / total("requests"),
        "prefill": total("prefill"),
        "mixed": total("mixed"),
        "decode": total("decode"),
        "decode_pct": 100 * total("decode") / n,
        "burst": total("burst"),
        "burst_pct": 100 * total("burst") / n,
        "burst_count": total("spans"),
        "active_kv_hits": total("prefix_hit"),
        "preemptions": total("preemptions"),
        "build": total("build"),
        "update": total("update"),
        "solves": total("waves"),
        "wire_hits": total("wire_hits"),
        "start_to_result_s": wall,
        "cold_s": wall - loop,
        "loop_s": loop,
        "wall_ms_batch": wall * 1e3 / n,
        "loop_ms_batch": loop * 1e3 / n,
        "batch_us": inside,
        "outside_us": outside,
        "device_us": mean("dev_us"),
        "wire_us": mean("wire_us"),
        "input_us": mean("input_us"),
        "transport_us": mean("transport_us"),
        "schedule_us": mean("sched_us"),
        "feedback_us": mean("finish_us"),
        "rest_us": mean("rest_us"),
        "build_s": total("build_s"),
        "tail_build_s": total("prefill_build_s"),
        "chunk_updates": total("chunk_repriced"),
        "chunk_update_s": total("chunk_repriced_s"),
        "decode_update_s": total("decode_repriced_s"),
        "resident_skips": sum(x["observer"].get("prefix_pages_skipped", 0) for x in d),
        "reports": sum(x["observer"].get("reports", 0) for x in d),
        "examined": sum(x["observer"].get("examined", 0) for x in d),
        "max_single_cell_steps": max(max(s["loads"].values()) for s in d),
        "limit_groups_10h": floor(BUDGET_SECONDS / wall),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("verified", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.verified.read_bytes())
    if not data["verified"]:
        raise ValueError("verification incomplete")
    records = {x["case"]: x for x in data["profiles"]}
    summaries = []
    budgets = {}
    for series in ("g", "h", "k", "lru", "native", "sim", "opt", "best", "ord"):
        if not all(f"{series}{pp}_{a}" in records for pp in (2, 4) for a in AREAS):
            continue
        pair = [aggregate(records, data["details"], pp, series) for pp in (2, 4)]
        summaries += pair
        wall = sum(x["start_to_result_s"] for x in pair)
        groups = floor(BUDGET_SECONDS / wall)
        budgets[series] = {
            "seconds_per_pair": wall,
            "minutes_per_pair": wall / 60,
            "paired_groups": groups,
            "distinct_inputs_per_group": pair[0]["requests"],
            "scored_per_group": pair[0]["scored"],
            "hypothetical_input_runs_per_layout": groups * pair[0]["requests"],
            "effective_scored_runs_per_layout": groups * pair[0]["scored"],
            "budget_s": BUDGET_SECONDS,
            "assumed_parallelism": 1,
        }
    with (args.output / "scale.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summaries[0])
        w.writeheader()
        w.writerows(summaries)
    (args.output / "budget.json").write_text(json.dumps(budgets, indent=1))


if __name__ == "__main__":
    main()
