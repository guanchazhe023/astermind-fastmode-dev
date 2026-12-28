"""Recompute disjoint wall-time accounts and compare paired event receipts.

Run this file directly with Python 3.11+. No SysPrism installation needed.
"""

import argparse
import csv
import json
import statistics as st
import struct
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
from math import ceil, fsum
from pathlib import Path

ROW = (
    "seq",
    "ids",
    "rows",
    "at",
    "duration",
    "device_ps",
    "local_ps",
    "remote_ps",
    "done",
    "top",
    "kv_events",
    "step_id",
    "grant",
)
PHASES = ("workload_construction", "kernel_lowering", "kernel_cost", "timeline_construction")
VOLATILE = {
    "pid",
    "worker_pid",
    "route_wall_s",
    "allocation_wall_s",
    "network_frame_wall_s",
    "search_wall_s",
    "snapshot_wall_s",
}


def read(path):
    return json.loads(Path(path).read_bytes())


def records(path):
    with Path(path).open("rb") as f:
        yield from map(json.loads, f)


def normalize(obj):
    if isinstance(obj, dict):
        return {k: normalize(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [normalize(v) for v in obj]
    return obj


def phase(row):
    s = {v[0] for v in row["rows"]}
    return "mixed" if len(s) > 1 else next(iter(s))


def quantile(v, q):
    return sorted(v)[ceil(q * len(v)) - 1]


def per_bucket(rows):
    out = {}
    decode_updates = [r for r in rows if r["kind"] == "update" and phase(r) == "decode"]
    for key, group in [
        *((k, [r for r in rows if phase(r) == k]) for k in ("prefill", "mixed", "decode")),
        ("decode_first", [r for r in rows if phase(r) == "decode" and r["kind"] == "build"]),
        ("decode_update", decode_updates),
        ("single_update", [r for r in decode_updates if len(r["rows"]) == 1]),
        ("one_in_burst", [r for r in rows if r["decision"] == "burst" and len(r["rows"]) == 1]),
        ("multi_update", [r for r in decode_updates if len(r["rows"]) > 1]),
    ]:
        if not group:
            continue
        stats = {"n": len(group)}
        for field in ["inside", "elapsed", "link", "wire", "schedule", "finish", "attn", "route", "moe"]:
            x = [v.get(field, 0) * 1e6 for v in group]
            stats[field + "_us"] = [st.mean(x), st.median(x), quantile(x, 0.95)]
        out[key] = stats
    return out


def profile(prefix):
    p = str(prefix)
    r = read(p + ".json")
    opts = read(p + ".options")
    cfg = read(p + ".cfg")
    t = r["stamps"]
    result = r["result"]
    req = result["requests"]
    if set(req) != {x["id"] for x in cfg["requests"]} or not all(
        x["status"] == "completed" for x in req.values()
    ):
        raise ValueError("incomplete requests")
    if any(req[x["id"]]["received_tokens"] != x["output_tokens"] for x in cfg["requests"]):
        raise ValueError("output count")
    cells = opts.get("cells", 1)
    rows = []
    workers = []
    flows = []
    loads = {}
    kv = Counter()
    terminal_kv_files = 0
    for cell in sorted({x["cell"] for x in cfg["requests"]}):
        file = p + ("." + cell if cells > 1 else "")
        worker = read(file + ".worker")
        workers.append(worker)
        if Path(file + ".kv").exists():
            kv.update(read(file + ".kv"))
            terminal_kv_files += 1
        elif Path(file + ".totals").exists():
            kv.update(read(file + ".totals").get("residency") or {})
        elif opts.get("residency", "native") != "native":
            raise ValueError("missing KV counters")
        sub = list(records(file + ".rows"))
        loads[cell] = len(sub)
        for i, x in enumerate(sub):
            if (
                x["seq"] != i
                or x["done"] - x["at"] != x["duration"]
                or (i and sub[i - 1]["done"] > x["at"])
            ):
                raise ValueError((file, i, "nonserial clock"))
            if x["duration"] != (x["device_ps"] + x["local_ps"] + x["remote_ps"]) * 10**6:
                raise ValueError((file, i, "charge"))
            if x["decision"] == "burst":
                if x["grant"] is not None and x["done"] >= x["grant"]:
                    raise ValueError("burst crossed a grant")
                if not all(a == "decode" and b == e == 1 for a, b, c, d, e in x["rows"]):
                    raise ValueError("non-decode burst")
        rows.extend(sub)
        flows.extend(records(file + ".wire"))
    if not flows or not all(
        w["lanes"] == 8 and w["bytes_per_lane"] == 1536 * w["n"] and w["allocations"][0][1] == 8
        for w in flows
    ):
        raise ValueError("absent or malformed wave ledger")
    if len(rows) != result["measurement"]["request_execution"]["batches"]:
        raise ValueError("lost rows")
    if not rows or set(loads) != {x["cell"] for x in cfg["requests"]}:
        raise ValueError("invalid membership")
    if opts.get("residency") == "check" and (not kv["reports"] or kv["reports"] != kv["compared"]):
        raise ValueError("unchecked page residency")
    if opts.get("interval_lru") and not all(w.get("interval_lru") for w in workers):
        raise ValueError("LRU option not applied")
    loop_oracle = max(
        (x["lru"] for x in rows if x.get("lru")), key=lambda x: x.get("programs", 0), default={}
    )
    if opts.get("checked_lru") and not (
        loop_oracle.get("checked") and loop_oracle["checked"] == loop_oracle["programs"]
    ):
        raise ValueError("missing LRU checks")
    if len({w["source"] for w in workers}) != 1:
        raise ValueError("inconsistent kernel version")
    n = len(rows)
    v = sum(w["worker_ready"] - w["worker_start"] for w in workers)
    loop = t["run1"] - t["run0"] - v
    cold = r["init"] + r["wall"] - loop
    if loop <= 0:
        raise ValueError("timer")
    g = lambda k: fsum(x.get(k, 0) for x in rows)
    devices = {key: fsum(x["phases"].get(key, 0) for x in rows) for key in PHASES}
    devices["update"] = fsum(x["inside"] for x in rows if x["kind"] == "update")
    devices["build_other"] = g("inside") - sum(devices.values())
    components = {
        **devices,
        "service_boundary": g("link") - g("inside"),
        "ring": g("ring"),
        "flow": g("flow"),
        "wire_other": g("wire") - g("ring") - g("flow"),
        "batch_inputs": g("input"),
        "scheduler": g("schedule"),
        "feedback": g("finish"),
    }
    # Other cells can advance during the outstanding grant in a multi-cell run.
    # Worker-to-worker waits may overlap; use only the parent residual there.
    if cells == 1:
        components["worker_other"] = g("elapsed") - sum(components.values())
        if abs(components["worker_other"]) < 1e-8:
            components["worker_other"] = 0
    components["engine_other"] = loop - fsum(components.values())
    if min(components.values()) < -1e-6:
        raise ValueError((p, "overlapping accounting", components))
    us = {key: s * 1e6 / n for key, s in components.items()}
    totals = Counter(x["decision"] for x in rows)
    price = Counter(x["kind"] for x in rows)
    batch = Counter(phase(x) for x in rows)
    output = sum(x["output_tokens"] for x in cfg["requests"])
    prefix_hit = sum(r.get("summary", {}).get("scheduler_hit_tokens", {}).values())
    tariff = g("input") + g("link") + g("wire")
    batch_groups = Counter()
    cost_groups = Counter()
    for x in rows:
        key = x["kind"] + "_" + ("chunk" if x.get("chunk") else phase(x))
        batch_groups[key] += 1
        cost_groups[key] += x["inside"]
    m = {
        "case": Path(p).name,
        "pp": opts.get("pp", 2),
        "cards": 8 * opts.get("pp", 2) * cells,
        "cells": cells,
        "active": len(loads),
        "requests": len(req),
        "output": output,
        "steps": n,
        "steps_per_request": n / len(req),
        "cold_s": cold,
        "service_setup_s": v,
        "loop_s": loop,
        "start_to_result_s": r["init"] + r["wall"],
        "ms_batch": loop * 1e3 / n,
        "prefill": batch["prefill"],
        "mixed": batch["mixed"],
        "decode": batch["decode"],
        "build": price["build"],
        "build_s": g("inside") - devices["update"],
        "update": price["update"],
        "update_s": devices["update"],
        "burst": totals["burst"],
        "spans": sum(x.get("position") == 0 for x in rows),
        "stable": totals["stable"],
        "wire_hits": sum(x["wire_hit"] for x in rows),
        "waves": len(flows),
        "prefix_hit": prefix_hit,
        "input_us": us["batch_inputs"],
        "dev_us": g("inside") * 1e6 / n,
        "transport_us": us["service_boundary"],
        "wire_us": g("wire") * 1e6 / n,
        "sched_us": us["scheduler"],
        "finish_us": us["feedback"],
        "rest_us": us.get("worker_other", 0) + us["engine_other"],
        "ms_including_start": (r["init"] + r["wall"]) * 1000 / n,
        "batch_us": tariff * 1e6 / n,
        "outside_us": (loop - tariff) * 1e6 / n,
        "prefill_build_s": cost_groups["build_prefill"] + cost_groups["build_mixed"],
        "chunk_repriced": batch_groups["update_chunk"],
        "chunk_repriced_s": cost_groups["update_chunk"],
        "decode_repriced_s": cost_groups["update_decode"],
        "preemptions": result["measurement"]["request_execution"]["preemptions"],
        "mode": opts["mode"],
        "scheduler": opts["scheduler"],
        "residency": opts.get("residency", "native"),
        "catalog_load_s": sum(
            (w.get("catalog") or {}).get("load_s", 0) for w in workers if w.get("first_client", True)
        ),
        "input_tokens": sum(q["input_tokens"] for q in cfg["requests"]),
        "max_done_s": max(x["completed_ns"] for x in req.values()) / 1e9,
    }
    checks = {
        "source": workers[0]["source"],
        "tree": workers[0].get("tree"),
        "block_counts": sorted({w["native_blocks"] for w in workers}),
        "loads": loads,
        "block_sizes": sorted({w["native_size"] for w in workers}),
        "truncated_history": opts["summary"],
        "delivery": opts["delivery"],
        "observer": kv,
        "final_observer_files": terminal_kv_files,
        "lru": loop_oracle,
        "gc": r.get("gc"),
        "device_samples": batch_groups,
        "device_seconds": cost_groups,
        "stage_groups": workers[0].get("stages"),
        "catalog": workers[0].get("catalog"),
        "flow_peak_gbytes_s": max(max(u[4] for u in x["allocations"]) for x in flows),
        "flow_lanes": sorted({w["lanes"] for w in flows}),
        "decisions": totals,
        "events": {
            k: len(result[k])
            for k in (
                "request_state_events",
                "produced_outputs",
                "transfers",
                "event_log",
                "compute_completions",
            )
        },
        "us": us,
        "omitted": r.get("summary", {}).get("omitted_rows", {}),
        "buckets": per_bucket(rows) if cells == 1 else None,
    }
    return m, checks


def results_changed(x, y):
    different = []
    for k in set(x["result"]) | set(y["result"]):
        if k == "measurement":
            continue
        j, l = x["result"].get(k), y["result"].get(k)
        if j != l and normalize(j) != normalize(l):
            different.append(k)
    if x.get("state") != y.get("state"):
        different.append("state")
    if normalize(x.get("summary")) != normalize(y.get("summary")):
        different.append("summary")
    if x["result"]["measurement"]["request_execution"] != y["result"]["measurement"]["request_execution"]:
        different.append("counters")
    for k in (
        "simulated_time_ns",
        "compute_placement",
        "timeline_granularity",
        "isl_scope",
        "output_delivery",
        "compute_mode",
    ):
        if x["result"]["measurement"].get(k) != y["result"]["measurement"].get(k):
            different.append("measurement." + k)
    return sorted(different)


def compare(pa, pb):
    a, b = (str(v) for v in (pa, pb))
    x, y = (read(v + ".json") for v in (a, b))
    opts = read(a + ".options")
    marks = Counter()
    pairs = 0
    weight = total = worst = 0
    clock_skew = 0
    changes = []
    if read(a + ".cfg") != read(b + ".cfg"):
        marks["config"] += 1
    if opts.get("cells", 1) > 1:
        tails = ["." + k + ".rows" for k in opts["shares"]]
    else:
        tails = [".rows"]
    for tail in tails:
        va, vb = (records(v + tail) for v in (a, b))
        for r, s in zip_longest(va, vb):
            if r is None or s is None:
                marks["len"] += 1
                continue
            pairs += 1
            weight += r["device_ps"]
            delta = abs(r["device_ps"] - s["device_ps"])
            total += delta
            worst = max(worst, delta)
            clock_skew = max(clock_skew, abs(r["done"] - s["done"]))
            if delta and len(changes) < 50:
                changes.append([tail, r["seq"], s["device_ps"] - r["device_ps"]])
            for key in ROW:
                if r.get(key) != s.get(key):
                    marks[key] += 1
    different = results_changed(x, y)
    if not pairs or not weight:
        raise ValueError("empty comparison")
    return {
        "steps": pairs,
        "row_changes": dict(marks),
        "changed_results": sorted(different),
        "device_wmape_pct": 100 * total / weight,
        "max_device_ps": worst,
        "max_done_shift_ps": clock_skew / 1e6,
        "first_device_deltas": changes,
        "pass": not (sum(marks.values()) or different),
    }


def price_digest(directory, reference, trial):
    a = str(directory / reference)
    b = str(directory / trial)
    base = read(a + ".json")
    r = read(b + ".json")
    w = read(b + ".worker")
    t = r["stamps"]
    loop = t["run1"] - t["run0"] - w["worker_ready"] + w["worker_start"]
    stats = read(b + ".totals")
    digest = sha256()
    n = 0
    for x in records(a + ".rows"):
        digest.update(struct.pack("<QQQ", x["device_ps"], x["local_ps"], x["remote_ps"]))
        n += 1
    match = n == stats["steps"] and digest.hexdigest() == stats["price_digest"]
    changes = results_changed(base, r)
    return {
        "n": n,
        "same_prices": match,
        "changed_results": changes,
        "loop_s": loop,
        "us_batch": loop * 1e6 / n,
        "start_to_result_s": r["init"] + r["wall"],
        "phase_totals_s": stats["totals"],
        "pass": match and not changes and read(a + ".cfg") == read(b + ".cfg"),
    }


def builtins(directory, reference):
    rows = list(records(directory / (reference + ".rows")))
    t = list(records(directory / "base_fast.rows"))
    out = {}
    for mode in ("detail", "fast", "reuse"):
        p = str(directory / ("base_" + mode))
        data = read(p + ".json")
        z = list(records(p + ".rows"))
        differences = [abs(x["duration"] - y["duration"]) for x, y in zip(t, z, strict=True)]
        if len(z) != len(rows) or not all(
            x["status"] == "completed" for x in data["result"]["requests"].values()
        ):
            raise ValueError("incomplete built-in control")
        out[mode] = {
            "ms_batch": data["loop"] * 1000 / len(z),
            "start_to_result_s": data["init"] + data["wall"],
            "built": sum(x["quote_s"] is not None for x in z),
            "quote_ms_batch": sum(x["quote_s"] or 0 for x in z) * 1000 / len(z),
            "bypassed": sum(x["quote_s"] is None for x in z),
            "same_inputs": all(
                x["rows"] == y["rows"] and x["ids"] == y["ids"] for x, y in zip(z, rows, strict=True)
            ),
            "changed_vs_fast": sum(bool(d) for d in differences),
            "wmape_vs_fast_pct": 100 * sum(differences) / sum(x["duration"] for x in t),
            "simulated_ms": sum(x["duration"] for x in z) / 1e15,
        }
    return out


def actual(directory, pp):
    sets = [
        list(records(directory / (prefix + str(pp) + ".rows")))
        for prefix in ("actual", "order_check", "warm_check")
    ]
    raw, ordered, warm = sets
    phases = Counter()
    for x, y, z in zip(raw, ordered, warm, strict=True):
        for k in ("case", "cell", "step", "rows", "reference", "observed"):
            if x[k] != y[k] or y[k] != z[k]:
                raise ValueError("changed selected row")
        phases[x["phase"]] += 1
        if x["reference"]["depth"] != 78 or x["delta"] != x["observed"] - x["reference"]["device_ps"]:
            raise ValueError("full-depth comparison required")
        for t in (y, z):
            if t["delta"] != t["ordered"]["device_ps"] - x["reference"]["device_ps"]:
                raise ValueError("invalid ordered delta")
        if x["phase"].startswith("packed") and z["ordered"]["kind"] != "update":
            raise ValueError("missing repricing")
    return {
        "n": len(raw),
        "phases": phases,
        "original_exact": sum(x["delta"] == 0 for x in raw),
        "original_max_ps": max(abs(x["delta"]) for x in raw),
        "ordered_exact": sum(x["delta"] == 0 for x in ordered),
        "warm_exact": sum(x["delta"] == 0 for x in warm),
        "pass": len(phases) == 6
        and len({r["case"] for r in raw}) == 3
        and all(x["delta"] == 0 for x in ordered + warm),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    spec = read(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = []
    details = {}
    paired = {}
    for case in spec["cases"]:
        m, d = profile(args.directory / case)
        metrics.append(m)
        details[case] = d
        print(case, m["steps"], "{:.4f} ms".format(m["ms_batch"]), flush=True)
    with (args.output / "profiles.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=metrics[0])
        w.writeheader()
        w.writerows(metrics)
    ok = bool(metrics and spec["pairs"])
    for a, b in spec["pairs"] + spec.get("controls", []):
        key = f"{a}/{b}"
        d = paired[key] = compare(args.directory / a, args.directory / b)
        d["negative_control"] = [a, b] in spec.get("controls", [])
        ok &= d["pass"] != d["negative_control"]
        print(key, d["pass"], d["row_changes"], d["changed_results"], flush=True)
    fixed = {}
    for case in spec.get("fixed", []):
        samples = list(records(args.directory / (case + ".rows")))
        good = [r for r in samples if r.get("delta") == 0]
        fixed[case] = {
            "n": len(samples),
            "exact": len(good),
            "max_delta_ps": max(abs(v.get("delta", 0)) for v in samples),
        }
        ok &= len(good) == len(samples) == 69
    for case in spec.get("sweeps", []):
        items = list(records(args.directory / (case + ".rows")))
        widths = Counter(len(x["rows"]) for x in items if x["case"] == "width")
        packed = Counter(len(x["rows"]) for x in items if x["case"] == "chunk")
        pp = int(case[-1])
        vectors = sum(x.get("routing_vectors", 0) for x in items)
        same = sum(
            x["delta"] == 0 and x["reference"]["device_ps"] == x["optimized"]["device_ps"] for x in items
        )
        fixed[case] = {
            "n": len(items),
            "exact": same,
            "widths": widths,
            "packed": packed,
            "routing_vectors": vectors,
        }
        ok &= same == len(items) == 146 and vectors == 128 * pp
        ok &= widths == {i: 2 for i in range(1, 65)} and packed == {i: 3 for i in (1, 2, 8, 9, 33, 64)}
        ok &= all(x["pp"] == pp and x["native"] for x in items)
    if spec.get("lru"):
        counters = read(args.directory / "lru_check.log")
        fixed["lru"] = counters
        ok &= counters["programs"] == counters["checked"] == 5000
    digests = {}
    for a, b in spec.get("digests", []):
        digests[b] = price_digest(args.directory, a, b)
        ok &= digests[b]["pass"]
    stock = {}
    if spec.get("builtins"):
        stock = builtins(args.directory, "zfull")
        ok &= all(v["same_inputs"] for v in stock.values())
        ok &= stock["detail"]["changed_vs_fast"] == 0 and stock["reuse"]["bypassed"] > 0
    for pp in spec.get("actual", []):
        samples = actual(args.directory, pp)
        fixed["geo_pp" + str(pp)] = samples
        ok &= samples["pass"]
    reductions = {}
    for a, b in spec.get("reductions", []):
        key = f"{a}/{b}"
        d = reductions[key] = compare(args.directory / a, args.directory / b)
        # These have a different floating-point order. Report every change
        # and retain a separate strict pass flag. Planning and transfer prices
        # must be unaffected, including for the rounding-sensitive inputs.
        ok &= not (set(d["row_changes"]) - {"device_ps", "duration", "at", "done", "grant"})
        ok &= d["max_device_ps"] <= 1
        print("order", key, d["row_changes"], d["max_device_ps"], flush=True)
    (args.output / "verified.json").write_text(
        json.dumps(
            {
                "verified": ok,
                "scope": "Strict pairs, controls, digests, fixed samples. Numerical order comparisons are shown separately.",
                "paired": paired,
                "fixed": fixed,
                "profiles": metrics,
                "details": details,
                "digests": digests,
                "stock": stock,
                "reductions": reductions,
            },
            indent=1,
        )
    )
    if not ok:
        raise SystemExit("comparison failure")


if __name__ == "__main__":
    main()
