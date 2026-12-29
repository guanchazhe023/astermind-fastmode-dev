"""Paired no-detail runs. Preserve ordered component hashes per Cell and request receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from review import results_changed
from review_parallel import require


def read(prefix, ext):
    return json.loads(Path(str(prefix) + "." + ext).read_bytes())


def summarize(prefix):
    data = read(prefix, "json")
    opts = read(prefix, "options")
    scene = read(prefix, "cfg")
    results = data["result"]["requests"]
    require(set(results) == {q["id"] for q in scene["requests"]}, "request cohort")
    for q in scene["requests"]:
        item = results[q["id"]]
        require(item["status"] == "completed" and item["received_tokens"] == q["output_tokens"], q["id"])
    hashes = {}
    counts = Counter()
    times = Counter()
    init = 0
    services = 0
    for cell in opts["shares"]:
        head = str(prefix) + "." + cell
        info = read(head, "worker")
        if info["first_client"]:
            init += info["worker_ready"] - info["worker_start"]
            services += 1
        receipt = read(head, "totals")
        hashes[cell] = (receipt["steps"], receipt["price_digest"])
        require(receipt["price_digest"] and receipt["steps"] > 0, cell)
        times.update(receipt["totals"])
        counts.update(receipt["counts"])
    require(services == 1, "one shared service required")
    n = sum(k[0] for k in hashes.values())
    require(n == data["result"]["measurement"]["request_execution"]["batches"], "missing batches")
    t = data["stamps"]
    run = t["run1"] - t["run0"] - init
    return (
        dict(
            active=len(hashes),
            requests=len(results),
            batches=n,
            steps_per_req=n / len(results),
            cold_s=data["init"] + data["wall"] - run,
            loop_s=run,
            us=run * 1e6 / n,
            whole_s=data["init"] + data["wall"],
            counts=counts,
            totals=times,
        ),
        hashes,
        data,
        scene,
    )


def compare(prefix):
    a, ah, x, c = summarize(str(prefix) + "-native")
    b, bh, y, d = summarize(str(prefix) + "-burst")
    diff = results_changed(x, y)
    return dict(
        native=a,
        burst=b,
        same_prices=ah == bh,
        same_input=c == d,
        changed=diff,
        ok=not diff and ah == bh and c == d,
        ratio=a["loop_s"] / b["loop_s"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    args = parser.parse_args()
    result = compare(args.prefix)
    print(json.dumps(result))
    require(result["ok"], "geographic replay discrepancy")
