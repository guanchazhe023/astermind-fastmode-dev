"""Fixed-schedule differential: no scheduler feedback and no prepriced network."""

import argparse
import gc
import json
import traceback
from collections import Counter
from pathlib import Path
from time import perf_counter

from device import a, split_network
from distributed import Distributed
from identity import check
from layout import Layout, Native
from project import Projection
from traffic import observed, tp_waves
from catalog import load
from check_transfer import audit


def cases(dp):
    for k in range(5):
        rows = []
        for r in range(dp):
            if k == 4 and r > 0:
                continue
            if k == 0:
                rows.append(["prefill", 128 + r * 16, 0, r, 1])
            else:
                rows.append(["decode", 1, 2046 + 3 * r + k, r, 1])
                if k in (1, 2) and not r:
                    rows.append(["decode", 1, 128 + k, r, 1])
                if k == 3:
                    rows.append(["prefill", 64 + r * 2, 44, r, 1])
        yield k + 5, rows


def test(d, inputs, catalog=None, experts=None):
    t = perf_counter()
    ref = Native(d)
    init = perf_counter() - t
    p = Distributed(d) if d.dp > 1 or d.ep > 1 else Projection(d)
    if catalog:
        meta = load(catalog, p)
        if experts:
            from expert_profiles import load as restore

            meta["expert_classes"] = restore(experts, p, meta["hash"])
    elif experts:
        raise ValueError("--experts requires --catalog")
    cold = perf_counter() - t - init
    for seq, rows in inputs:
        record = dict(layout=vars(d), seq=seq, rows=rows, init_full=init, init_trial=cold)
        try:
            z, m = ref.run(rows, seq)
            record.update(
                full_s=m["execute"],
                full_ps=round(z.execution_timeline.duration_s * 1e12),
                full_calls=m["count"],
                full_phases=m["phases"],
            )
            counts = observed(z)
            p.network = True
            trial = p(rows, seq)
            waves = trial.pop("waves") if "waves" in trial else tp_waves(d, rows)
            audit(z, waves)
            record["rank_order"] = True
            del z
            actual = Counter(item for wave in waves for item in wave)
            delta = trial["device_ps"] - record["full_ps"]
            record.update(
                trial=trial,
                delta_ps=delta,
                transfers=sum(counts.values()),
                traffic_match=counts == actual,
                ok=abs(delta) <= 1 and counts == actual,
            )
            if counts != actual:
                record["missing"] = str(counts - actual)[:350]
                record["added"] = str(actual - counts)[:350]
        except Exception as e:
            record.update(ok=False, error=str(e)[:500])
            traceback.print_exc()
        yield record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("layouts", nargs="+", help="TP_PP[_DP_EP]")
    parser.add_argument("--catalog")
    parser.add_argument("--experts")
    parser.add_argument("--blocks", type=int, default=109941)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--cases", help="JSON list of [step, rows]")
    args = parser.parse_args()
    check(Path.cwd())
    split_network()
    errors = 0
    with a.metadata_collection_scope():
        for name in args.layouts:
            try:
                d = Layout(*map(int, name.split("_")), block_count=args.blocks)
                inputs = (
                    json.loads(Path(args.cases).read_bytes())
                    if args.cases
                    else list(cases(d.dp))[: args.steps]
                )
                for record in test(d, inputs, args.catalog, args.experts):
                    print(json.dumps(record), flush=True)
                    errors += not record["ok"]
            except Exception as e:
                print(json.dumps(dict(name=name, error=str(e)[:500], ok=False)), flush=True)
                errors += 1
                traceback.print_exc()
            gc.collect()
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
