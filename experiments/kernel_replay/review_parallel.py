"""Strict pairing of dev and accelerated Jiateng replay receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path


def require(condition, what):
    if not condition:
        raise AssertionError(what)


def audit(case):
    require(case["requests"], "empty case")
    owners = []
    counts = Counter()
    for name, c in case["cells"].items():
        require(not c["pending"] and not any(c["kv"].values()), (name, "leaked KV"))
        require(
            all(c.get("shared_isl", [True])) and not any(c.get("reserved", [])), "invalid sharing or KV state"
        )
        for rid, receipt in c["handoffs"].items():
            require(receipt["partitions"] and receipt.get("end_time_ticks"), ("incomplete transfer", rid))
            require(int(receipt["end_time_ticks"]) > int(receipt["start_time_ticks"]), rid)
            owners.append([receipt["source_dp"], receipt["destination_dp"]])
            if receipt["failures"]:
                require(case["requests"][rid]["status"] != "completed", ("failed transfer admitted", rid))
        for m in c["prices"]:
            require(m["device_ps"] > 0 and m["transfers"] > 0, ("missing device or traffic", name))
            counts[m["kind"]] += 1
        require(len(c["prices"]) == sum(len(s) for _, s in c["steps"]), ("steps", name))
    for req in case["config"]["requests"]:
        rid = req["id"]
        q = case["requests"][rid]
        if q["status"] == "completed":
            require(q["received_tokens"] == req["output_tokens"], ("number of outputs", rid))
    if "attempts" in case:
        require(max(Counter(case["attempts"]).values()) > 1, "no retry")
    return dict(
        n=len(case["requests"]),
        counts=counts,
        owner_pairs=owners,
        peak_flows=case["communication"]["peak_active_flows"],
        cold_s=case["cold_s"],
        run_s=case["run_s"],
    )


def paired(full, fast):
    base, trial = audit(full), audit(fast)
    require(full["status"] == "completed", "normal pairing requires a fully completed reference")
    for key in ("config", "status", "requests", "outputs", "completions", "transfers", "batches"):
        require(full[key] == fast[key], key)

    def events(x):
        return {k: v for k, v in x["communication"].items() if not k.endswith("_wall_s")}

    require(events(full) == events(fast), "communication counters")
    require(set(full["cells"]) == set(fast["cells"]), "cell names")
    for name, a in full["cells"].items():
        b = fast["cells"][name]
        for key in ("handoffs", "kv", "pending", "steps"):
            require(a[key] == b[key], (name, key))
        require(a["runtime"]["full"] and not b["runtime"]["full"], "mode mismatch")
        for key in ("source", "layout", "local_gbps", "overlap"):
            require(a["runtime"][key] == b["runtime"][key], ("runtime", key))
        for i, (x, y) in enumerate(zip(a["prices"], b["prices"], strict=True)):
            for key in (
                "seq",
                "pool",
                "rows",
                "device_ps",
                "local_ps",
                "transfers",
                "live_operators",
                "plan_nodes",
            ):
                require(x[key] == y[key], (name, i, key, x[key], y[key]))
    return dict(full=base, project=trial, ratio=base["run_s"] / trial["run_s"], match=True)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("trial", type=Path)
    arg.add_argument("--full", type=Path)
    args = arg.parse_args()
    trial = json.loads(args.trial.read_bytes())
    report = paired(json.loads(args.full.read_bytes()), trial) if args.full else audit(trial)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
