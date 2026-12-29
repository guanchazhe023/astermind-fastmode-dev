"""Paired short-window profile. Aggregate wall time before dividing by committed batches."""
import json
import sys
from collections import Counter
from pathlib import Path

from review_parallel import require
from review_variant import paired_receipts


def profile(old, new, pp):
    counts, times = Counter(), Counter()
    windows = {}
    for area in ("central", "east", "west"):
        name = f"p{pp}-{area}"
        a, b = paired_receipts(old / name, new / name)
        require(sum(v for k, v in b["counts"].items() if k.startswith("path_")) == b["batches"],
                "incomplete path coverage")
        counts.update(b["counts"])
        times.update(b["totals"])
        windows[area] = dict(requests=b["requests"], batches=b["batches"], matched=True,
                             old_s=a["loop_s"], new_s=b["loop_s"], cold_s=b["cold_s"])
    n = sum(v["batches"] for v in windows.values())
    wall = sum(v["new_s"] for v in windows.values())
    paths = {k[5:]: dict(n=count, s=times[k], mean_us=times[k]*1e6/count)
             for k, count in sorted(counts.items()) if k.startswith("path_") and count}
    pm = sum(v["s"] for k, v in paths.items() if k.startswith(("shape", "chunk")))
    dec = sum(v["s"] for k, v in paths.items() if k.startswith("decode_"))
    widths = {int(k[9:]): v for k, v in counts.items() if k.startswith("pm_width_")}
    require(sum(widths.values()) == sum(v["n"] for k, v in paths.items()
                                        if k.startswith(("shape", "chunk"))), "missing P/M width")
    require(abs(pm + dec - times["build_inside"] - times["update_inside"]) < 1e-6, "backend totals")
    return dict(windows=windows, batches=n, paths=paths, pm_widths=widths,
                old_us=sum(v["old_s"] for v in windows.values())*1e6/n, new_us=wall*1e6/n,
                cold_s=sum(v["cold_s"] for v in windows.values()), loop_s=wall,
                split_s=dict(pm=pm, decode=dec, wire=times["wire"],
                             engine_and_other=wall-pm-dec-times["wire"]),
                subcomponents_s={k: v for k, v in times.items() if k.startswith(("pm_", "decode_"))},
                wire_hits=counts["wire_hits"], burst=counts["burst"])


if __name__ == "__main__":
    old, new = map(Path, sys.argv[1:])
    print(json.dumps({pp: profile(old, new, pp) for pp in (2, 4)}, indent=2))
