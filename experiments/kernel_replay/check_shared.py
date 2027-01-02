"""Compare a shared-load projection to the 78-layer critical path with first-stage routed costs."""

import json
from pathlib import Path
import sys

from device import a, split_network
from identity import check
from interval import install
from layout import Layout, Native
from project import Projection
from ordered import critical
from shape_projection import ShapeProjection


def main(pp):
    check(Path.cwd())
    split_network()
    install()
    layout = Layout(8, pp, block_count={1: 26255, 2: 109941, 4: 286195}[pp])
    engine = Projection(layout, batch_experts=True)
    price = ShapeProjection(engine) if pp == 1 else engine
    oracle = Native(layout)

    def decode(width, base):
        return [["decode", 1, base + i * (480 if pp == 1 else 2441), 0, 1] for i in range(width)]

    cases = [
        decode(24, 8500),
        decode(24, 8501),
        decode(1, 2047),
        decode(1, 2048),
        decode(3, 9500),
        decode(3, 9501),
        [["prefill", 5342, 0, 0, 1]],
        decode(2, 91) + [["prefill", 412, 0, 0, 1], ["prefill", 307, 8192, 0, 1]],
        decode(1, 15) + [["prefill", 8191, 0, 0, 0]],
        decode(1, 16) + [["prefill", 8191, 8191, 0, 0]],
    ]
    if pp == 1:
        cases.extend(decode(1, n) + [["prefill", 301, 140, 0, 1]] for n in (17, 18))
    for i, rows in enumerate(cases):
        seq = 66403 + i
        actual = price(rows, seq)
        if i in (1, 5):
            recipe = engine.by_width[len(rows)]
            draws, recipe.draws = recipe.draws, None
            try:
                if engine(rows, seq)["device_ps"] != actual["device_ps"]:
                    raise AssertionError("compiled and Python draws differ")
            finally:
                recipe.draws = draws
        full, _ = oracle.run(rows, seq)
        # Use dev unchanged. This checks the homogeneous shared-load assumption
        # on the observed critical path, not equivalence to native routing.
        native = round(full.execution_timeline.duration_s * 1e12)
        path = list(critical(full))
        routed = [v for name, v in path if name.endswith(":mlp:routed")]
        if len(routed) != 75:
            raise AssertionError(("unexpected routed calls", len(routed)))
        total = 0.0
        for name, value in path:
            total += routed[0] if name.endswith(":mlp:routed") else value
        ref = round(total * 1e12)
        del full
        error = actual["device_ps"] - ref
        if abs(error) > 1:
            raise AssertionError((i, actual, ref, error))
        print(json.dumps(dict(pp=pp, case=i, kind=actual["kind"], seq=seq, native_ps=native, shared_ps=ref, delta_ps=error)), flush=True)


def check_catalog(pp, table):
    from catalog import load

    layout = Layout(8, pp, block_count={1: 26255, 2: 109941, 4: 286195}[pp])
    projection = Projection(layout, batch_experts=True)
    meta = load(table, projection)
    if meta["widths"] != list(range(1, 65)):
        raise ValueError("expected the full 1..64 Decode catalog")
    for w, recipe in projection.by_width.items():
        if w == 1:
            continue
        if recipe.draws is None or recipe.draws.n != 1:
            raise ValueError("shared histogram check requires the C++ sampler")
        for seq in (123, 8015, 66403):
            expected = recipe.histogram(seq, 0)
            actual = tuple(recipe.draws.sample(seq)[3:259])
            if actual != expected or recipe.histograms(seq) != [expected] * pp:
                raise AssertionError((w, seq, "load mismatch"))
        rows = [["decode", 1, 3000 + i, 0, 1] for i in range(w)]
        compiled = projection(rows, 66403)
        sampler, recipe.draws = recipe.draws, None
        try:
            if compiled["device_ps"] != projection(rows, 66403)["device_ps"]:
                raise AssertionError((w, "compiled vs Python price"))
        finally:
            recipe.draws = sampler
    print(json.dumps(dict(pp=pp, widths_checked=63, samples=189)))


if __name__ == "__main__":
    with a.metadata_collection_scope():
        if len(sys.argv) == 3:
            check(Path.cwd())
            split_network()
            install()
            check_catalog(int(sys.argv[1]), sys.argv[2])
        else:
            main(int(sys.argv[1]))
