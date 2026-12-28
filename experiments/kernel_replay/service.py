"""Standalone SysPrism device process. The two src module trees never mix."""

import json
import sys
import time
from pathlib import Path

start = time.perf_counter()
from identity import REV, check

dev_tree = check(Path.cwd())
import adapter as a
from device import Device, measured, split_network


def serve(mode):
    from interval import install

    loops = install()
    split_network()
    size = {
        "full": 78,
        "three": 3,
        "compact": "compact",
        "compact-build": "compact",
        "chunks": "compact",
        "ordered": "compact",
    }.get(mode, 7)
    device = Device(size, int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    if mode in ("full", "three", "seven", "layers", "compact-build"):
        price = lambda rows, i: measured(device, rows, i)
    elif mode in ("chunks", "ordered"):
        from packed_step import PackedIncremental

        price = PackedIncremental(device, ordered=mode == "ordered")
    else:
        from update import Incremental

        price = Incremental(device, "kernel" if mode == "compact" else mode)
    catalog = None
    if len(sys.argv) > 5 and sys.argv[5]:
        from catalog import load

        t = time.perf_counter()
        with a.metadata_collection_scope():
            catalog = load(sys.argv[5], price)
        catalog["load_s"] = time.perf_counter() - t
    from routes import sampler

    print(
        json.dumps(
            {
                "init": time.perf_counter() - start,
                "source": REV,
                "native_routes": sampler() is not None,
                "interval_lru": loops is not None,
                "checked_lru": loops.check if loops else False,
                "tree": dev_tree,
                "catalog": catalog,
                "mode": mode,
                "layers": device.original,
                "stages": device.stages,
                "weights": device.weights,
                "routed": device.routed,
            }
        ),
        flush=True,
    )
    with a.metadata_collection_scope():
        for line in sys.stdin:
            request = json.loads(line)
            if len(request) == 2:
                value = price(*request)
            else:
                h, seq, k, budget, wire, lean = request
                value = []
                for i in range(k):
                    m = price([["decode", 1, n + i, 0, 1] for n in h], seq + i)
                    if budget is not None:
                        budget -= m["device_ps"] + wire
                        if budget < 0:
                            break
                    if lean:
                        value.append([m["device_ps"], m["inside"], m["kind"] == "build"])
                    else:
                        value.append(m)
            if loops and loops.check:
                items = value if isinstance(value, list) else [value]
                if items:
                    items[-1]["lru"] = dict(loops.stats)
            print(json.dumps(value), flush=True)


if __name__ == "__main__":
    if not Path(a.__file__).is_relative_to(Path(__file__).resolve().parent):
        raise RuntimeError("wrong schedule adapter")
    if not Path(sys.modules["src.serving.execution"].__file__).is_relative_to(Path.cwd() / "src"):
        raise RuntimeError("wrong SysPrism import")
    serve(sys.argv[1])
