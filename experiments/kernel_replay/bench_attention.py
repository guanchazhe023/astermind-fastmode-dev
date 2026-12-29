"""Measure the same Decode attention inputs with dev, interval LRU and the formula.
The LRU-only timers wrap the two compiled calls. No scheduler or MoE is timed.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from catalog import load
from device import a, split_network
from identity import check
from interval import ReplayLoops
from layout import Layout
from project import Projection
from src.kernel import cache_traffic_sim as sim


class CounterCheck:
    """Price both solvers on each uncached loop, including dirty writeback."""

    def __init__(self, native, interval):
        self.native = native
        self.interval = interval
        self.times = []

    def __getattr__(self, key):
        return getattr(self.native, key)

    def simulate_lru_object_loops(self, program, groups, stages, capacity, slots, target):
        n = 5 * stages + 1
        expected = (ctypes.c_int64 * n)()
        args = program, groups, stages, capacity, slots
        timings = [0, 0]
        for i in ((1, 0) if len(self.times) % 2 else (0, 1)):
            call = (self.native.simulate_lru_object_loops, self.interval.fn)[i]
            out = (target, expected)[i]
            start = perf_counter_ns()
            code = call(*args, out)
            timings[i] = perf_counter_ns() - start
            if code:
                raise RuntimeError(code)
        if target[:n] != list(expected):
            raise AssertionError("LRU per-stage counters differ")
        self.times.append(timings)


def measure(recipe, samples, native, interval):
    program = recipe.program
    mode = recipe.mode
    counters = CounterCheck(native, interval)
    times = [[], [], []]
    falls = program.fallbacks
    errors = []
    try:
        recipe.mode = "delta"  # avoid the reduced-key memo in all three paths
        for index, kv in enumerate(samples):
            prices = [None] * 3
            for i in ((0, 1, 2) if index % 2 else (2, 1, 0)):
                sim._lib = interval if i == 1 else native
                recipe.program = program if i == 2 else None
                start = perf_counter_ns()
                prices[i] = recipe.attention(kv)
                times[i].append((perf_counter_ns() - start) / 1000)
            if prices[0] != prices[1]:
                raise AssertionError(("interval", kv, prices))
            if prices[0] != prices[2]:
                errors.append(dict(kv=kv, dev=prices[0], formula=prices[2]))
        sim._lib = counters
        recipe.program = None
        for kv in samples:
            recipe.attention(kv)
    finally:
        sim._lib = native
        recipe.program, recipe.mode = program, mode
    if not counters.times:
        raise RuntimeError("No LRU calls reached the compiled solver")
    return dict(
        n=len(samples), width=recipe.width, first=samples[0][0],
        median_us=[round(median(vals), 3) for vals in times],
        lru_calls=len(counters.times),
        lru_mean_us_per_input=[round(sum(vals) / len(samples) / 1000, 3)
                               for vals in zip(*counters.times)],
        fallbacks=program.fallbacks - falls, errors=errors,
    )


def measure_pm(engine, native, interval):
    """Compare each solver on exactly the same indexer spec from a real P/M template."""
    from shape_projection import Template, shape_key

    for mixed in (False, True):
        for tokens in (512, 4096, 8192):
            rows = [["decode", 1, 4096, 0, 1]] if mixed else []
            rows.append(["prefill", tokens - len(rows), 0, 0, 1])
            engine.layout.check_rows(rows)
            template = Template(engine.device, shape_key(rows))
            audit = {}
            template.price(rows, 12345, audit)
            spec = audit["specs"]["layer-0:attention:indexer", ""]
            predict = engine.by_width[4].predict
            counters = CounterCheck(native, interval)
            samples = [[], []]
            try:
                sim._lib = counters
                reference = predict(spec)
                for j in range(6):
                    for i in ((0, 1) if j % 2 else (1, 0)):
                        sim._lib = (native, interval)[i]
                        start = perf_counter_ns()
                        price = predict(spec)
                        samples[i].append((perf_counter_ns() - start) / 1000)
                        if price.t_per_group != reference.t_per_group or price.t_total_s != reference.t_total_s:
                            raise AssertionError(("indexer", tokens, mixed))
            finally:
                sim._lib = native
            if not counters.times:
                raise RuntimeError("Missing indexer LRU counters")
            print(json.dumps(dict(
                mixed=mixed, tokens=tokens, median_indexer_us=[round(median(v), 3) for v in samples],
                lru_us=[round(sum(v) / 1000, 3) for v in zip(*counters.times)],
            )), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--pp", type=int, choices=(2, 4), default=4)
    parser.add_argument("--pm", action="store_true")
    args = parser.parse_args()
    check(Path.cwd())
    split_network()
    native = sim._lib
    interval = ReplayLoops(native, os.environ["SYSPRISM_INTERVAL_LRU"], False)
    with a.metadata_collection_scope():
        layout = Layout(8, args.pp, block_count={2: 109941, 4: 286195}[args.pp])
        engine = Projection(layout, batch_experts=True)
        load(args.catalog, engine)
        if args.pm:
            return measure_pm(engine, native, interval)
        failed = False
        for w in (4, 16):
            for start in (501, 2040, 8193, 32769):
                inputs = [tuple(start + j * 7 + i for j in range(w)) for i in range(20)]
                for kv in inputs:
                    layout.check_rows([["decode", 1, v - 1, 0, 1] for v in kv])
                row = measure(engine.by_width[w], inputs, native, interval)
                print(json.dumps(row), flush=True)
                failed |= bool(row["errors"])
        if failed:
            raise AssertionError("Formula differs from dev, see output")


if __name__ == "__main__":
    main()
