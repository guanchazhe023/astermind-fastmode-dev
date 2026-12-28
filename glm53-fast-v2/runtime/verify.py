"""Compare logical steps to the original V1 trace, independently of wall time."""

import hashlib
import json
from pathlib import Path

import numpy as np


def check(root):
    if not __debug__:
        raise RuntimeError("Do not use -O")
    result = root / "results"
    expected = json.loads((root / "expected.json").read_bytes())

    def load(mode):
        return json.loads((result / mode / "run.json").read_bytes())

    ref = load("base")
    seconds = {2340: "120", 102988: "1800"}[ref["n"]]
    golden = expected[seconds]
    quotes = np.load(result / "base/quotes.npy")[:, :3]
    times = np.load(result / "base/times.npy")
    assert set(p.name for p in result.iterdir() if p.is_dir()) >= {"base", "span"}
    info = {}
    for folder in sorted(result.iterdir()):
        if not folder.is_dir():
            continue
        m = folder.name
        run = load(m)
        for key in ("n", "rows", "full", "state", "phases", "configs"):
            assert run[key] == golden[key], (m, key)
        assert run["inputs"] == ref["inputs"] and run["manifest"]["verified_after_init"]
        assert (
            run["flow_up"]["contended_intervals"]
            and run["output"]["downlink"]["contended_intervals"]
        )
        assert all(w[0] == w[1] > 0 for w in run["isl"])
        assert (
            run["output"]["time_sha"]
            == golden["time_sha"]
            == hashlib.sha256(times.tobytes()).hexdigest()
        )
        assert np.array_equal(np.load(folder / "times.npy"), times)
        assert np.array_equal(np.load(folder / "quotes.npy")[:, :3], quotes)
        n = run["n"]
        sched = run["methods"]["schedule"][0]
        assert sched == run["methods"]["update_from_output"][0]
        fast = run["fast"]
        steps = fast.get("interior", 0) + fast.get("page_steps", 0)
        assert sched + steps == n
        hits = run["hits"].get("wire_hits", 0)
        assert (hits > 0) == (m in ("wire", "fastwire", "span3", "span"))
        assert (sched < n) == (m in ("fast", "fastwire", "span3", "span"))
        segments = fast.get("spans", 0)
        assert (segments < steps) == (m in ("span", "span3"))
        info[m] = dict(
            batches=n,
            scheduler_calls=sched,
            wire_hits=hits,
            fast_steps=steps,
            spans=segments,
        )
    out = dict(
        passed=True,
        seconds=int(seconds),
        modes=info,
        reference=golden["full"],
        timestamp_sha=golden["time_sha"],
    )
    (root / "verified.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Verified", seconds, "s", list(info), ref["n"], "logical steps per mode")


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1])
