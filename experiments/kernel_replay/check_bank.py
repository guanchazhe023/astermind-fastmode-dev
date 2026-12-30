"""Reprice every stored step, then probe end-of-bank and KV transitions."""
import argparse
import json
from pathlib import Path

from catalog import load
from device import a, split_network
import expert_profiles
from identity import check
from layout import Layout
from project import Projection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("catalog")
    p.add_argument("classes")
    p.add_argument("--pp", type=int, choices=(2, 4), required=True)
    args = p.parse_args()
    check(Path.cwd())
    split_network()
    layout = Layout(8, args.pp, block_count={2: 109941, 4: 286195}[args.pp])
    with a.metadata_collection_scope():
        engine = Projection(layout, batch_experts=True)
        meta = load(args.catalog, engine)
        info = expert_profiles.load(args.classes, engine, meta["hash"])
        points = probes = 0
        for w in range(2, 65):
            r = engine.by_width[w]
            bank, draws = r.expert_bank, r.draws
            if not bank or not draws.shared:
                raise AssertionError(("expected shared bank", w))
            for seq, value in enumerate(bank):
                if value != draws.total(draws.sample(seq)):
                    raise AssertionError((w, seq))
                points += 1
            for seq in (0, len(bank) - 1, len(bank), len(bank) + 1, 66403):
                rows = [["decode", 1, 2040 + j + seq % 9, 0, 1] for j in range(w)]
                actual = r.update(rows, seq)
                if actual["moe_path"] != ("bank" if seq < len(bank) else "online"):
                    raise AssertionError(("step bounds", w, seq))
                # Use the original dev routing generator, without a native sampler.
                import routes
                from unittest.mock import patch
                r.draws = None
                try:
                    with patch.object(routes, "sampler", return_value=None):
                        expected = r.update(rows, seq)
                finally:
                    r.draws = draws
                if actual["device_ps"] != expected["device_ps"]:
                    raise AssertionError(("price", w, seq))
                probes += 1
        if points != info["bank_steps"]:
            raise AssertionError("unexpected bank coverage")
        print(json.dumps(dict(pp=args.pp, points=points, probes=probes)))


if __name__ == "__main__":
    main()
