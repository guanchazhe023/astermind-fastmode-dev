"""Compare native and accelerated request states and per-Cell timing receipts."""

import json
import sys
from itertools import zip_longest
from pathlib import Path


def compare(before, after):
    def load(path):
        return json.loads(Path(path).read_bytes())

    def files(prefix):
        p = Path(prefix)
        return {f.name[len(p.name):] for f in p.parent.glob(p.name + ".*.totals")} or {".totals"}

    left, right = (load(p + ".json") for p in (before, after))
    if not left["state"] or left["state"] != right["state"]:
        raise ValueError("request states or timestamps differ")
    keys = files(before)
    if keys != files(after):
        raise ValueError("active Cell sets differ")
    batches = merged = 0
    for key in sorted(keys):
        a, b = (load(p + key) for p in (before, after))
        if a["steps"] != b["steps"] or a["price_digest"] != b["price_digest"]:
            raise ValueError(f"batch count or price digest differs for {key}")
        if a["price_digest"] is None:
            fields = ("ids", "rows", "at", "done", "duration", "device_ps", "local_ps", "remote_ps")
            path = key.removesuffix(".totals") + ".rows"
            count = 0
            with open(before + path) as f, open(after + path) as g:
                for count, (x, y) in enumerate(zip_longest(f, g), 1):
                    if x is None or y is None:
                        raise ValueError("incomplete trace")
                    u, v = json.loads(x), json.loads(y)
                    for field in fields:
                        if u[field] != v[field]:
                            raise ValueError(f"{key} batch {count}: {field} differs")
            if count != a["steps"]:
                raise ValueError("incomplete batch records")
        batches += a["steps"]
        merged += b["counts"].get("burst", 0)
    if not batches or batches != right["result"]["measurement"]["request_execution"]["batches"]:
        raise ValueError("worker and engine batch counts differ")
    print(json.dumps(dict(requests=len(left["state"]), batches=batches, burst=merged,
                          native_wall_s=left["wall"], fast_wall_s=right["wall"])))


if __name__ == "__main__":
    compare(*sys.argv[1:])
