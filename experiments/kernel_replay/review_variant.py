"""Compare two project runs on the same input, including the ordered prices per Cell."""

import json
from pathlib import PurePosixPath
import sys

from review_geo import results_changed, summarize
from review_parallel import require


def paired_receipts(control, trial):
    a, ha, x, c = summarize(control)
    b, hb, y, d = summarize(trial)
    # A and B may be launched from two separate worktrees.
    for receipt in (x, y):
        p = receipt["result"]["provenance"]
        root = PurePosixPath(p["midlayer_root"])
        expected = ("astermind", "engine", "compute", "upstream")
        require(root.is_absolute() and root.parts[-4:] == expected, "unexpected engine location")
        p["midlayer_root"] = "/".join(expected)
    require(c == d, "the replay inputs differ")
    require(ha == hb, "per-Cell steps or ordered compute/network prices differ")
    require(not results_changed(x, y), "request results or event counters differ")
    return a, b


def compare(control, trial):
    a, b = paired_receipts(control, trial)
    counts = ("shape", "shape_cold", "shape_fallback")
    require(not any(a["counts"][k] for k in counts), "expected the Decode-only control first")
    require(b["counts"]["shape_cold"] > 0, "no P/M template generated")
    return dict(control=a, trial=b, loop_speedup=a["loop_s"] / b["loop_s"], matched=True)


if __name__ == "__main__":
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
