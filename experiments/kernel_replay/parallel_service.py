"""Separate version-pinned process for rank-aware Jiateng replay."""

import json
from pathlib import Path
import sys
from time import perf_counter

from identity import check, REV


def main():
    t = perf_counter()
    check(Path.cwd())
    from layout import Layout, Native, a
    from device import split_network
    from distributed import Distributed
    from interval import install
    from project import Projection
    from traffic import compact, ep_waves, observed, tp_waves
    from collections import Counter

    cfg = json.loads(sys.argv[1])
    d = Layout(**cfg["layout"])
    full = cfg["full"]
    if not full:
        install()
    split_network()
    ep = d.dp > 1 or d.ep > 1
    scope = cfg.get("expert_scope", "stage" if full or ep else "batch")
    if scope not in ("batch", "stage") or (scope == "batch" and (full or ep)):
        raise ValueError("invalid expert scope for the selected deployment")

    def new_engine():
        if full:
            return Native(d)
        if ep:
            return Distributed(d)
        return Projection(d, batch_experts=scope == "batch")

    engine = new_engine()
    engine.network = True
    catalog = None
    with a.metadata_collection_scope():
        if cfg.get("catalog"):
            if ep or full:
                raise ValueError("Decode catalogs require homogeneous TP projection")
            from catalog import load

            catalog = load(cfg["catalog"], engine)
            import os

            if os.getenv("SYSPRISM_LENGTH_PRICES"):
                from length_prices import restore as restore_lengths
                catalog["length_prices"] = restore_lengths(os.environ["SYSPRISM_LENGTH_PRICES"], engine, catalog["hash"])
            if os.getenv("SYSPRISM_EXPERT_CLASSES"):
                from expert_profiles import load as restore

                catalog["experts"] = restore(os.environ["SYSPRISM_EXPERT_CLASSES"], engine, catalog["hash"])
        print(json.dumps(dict(cold_s=perf_counter() - t, source=REV, catalog=catalog, expert_scope=scope)), flush=True)
        engines = {}
        projections = {}
        initial = engine
        for line in sys.stdin:
            rows, (pool, seq) = json.loads(line)
            if pool not in engines:
                engines[pool] = (
                    initial if not engines else new_engine()
                )
                engines[pool].network = True
                if len(engines) > 1 and catalog:
                    load(cfg["catalog"], engines[pool])
                    if "length_prices" in catalog:
                        restore_lengths(os.environ["SYSPRISM_LENGTH_PRICES"], engines[pool], catalog["hash"])
                    if "experts" in catalog:
                        restore(os.environ["SYSPRISM_EXPERT_CLASSES"], engines[pool], catalog["hash"])
            engine = engines[pool]
            d.check_rows(rows)
            if full:
                z, m = engine.run(rows, seq)
                waves = ep_waves(z, 78) if ep else tp_waves(d, rows)
                if Counter(x for w in waves for x in w) != observed(z):
                    raise ValueError("unexpected dev communication")
                from check_transfer import audit

                audit(z, waves)
                m.update(
                    kind="full",
                    device_ps=round(z.execution_timeline.duration_s * 1e12),
                    inside=m["execute"],
                    depth=78,
                )
                del z
            else:
                if not ep and d.tp == 8 and d.pp in (1, 2, 4):
                    if pool not in projections:
                        from shape_projection import ShapeProjection

                        projections[pool] = ShapeProjection(engine)
                    m = projections[pool](rows, seq)
                else:
                    m = engine(rows, seq)
                waves = m.pop("waves") if ep else tp_waves(d, rows)
            m["traffic"] = compact(waves)
            print(json.dumps(m), flush=True)


if __name__ == "__main__":
    main()
