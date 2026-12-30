"""Standalone SysPrism device process. The two src module trees never mix."""

import json
import os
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
    scope = sys.argv[7] if len(sys.argv) > 7 else ("batch" if mode == "project" else "stage")
    if scope not in ("stage", "batch") or (scope == "batch" and mode != "project"):
        raise ValueError("invalid expert routing scope")
    if mode == "project":
        from layout import Layout
        from project import Projection

        price = Projection(
            Layout(8, int(sys.argv[4]), block_size=int(sys.argv[2]), block_count=int(sys.argv[3])),
            batch_experts=scope == "batch",
        )
        device = price.device
    else:
        device = Device(size, int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    if mode in ("full", "three", "seven", "layers", "compact-build"):
        price = lambda rows, i: measured(device, rows, i)
    elif mode == "project":
        pass
    elif mode in ("chunks", "ordered"):
        from packed_step import PackedIncremental

        price = PackedIncremental(device, ordered=mode == "ordered")
    else:
        from update import Incremental

        price = Incremental(device, "kernel" if mode == "compact" else mode)
    if any(os.getenv(k) for k in ("SYSPRISM_LEARN_DIR", "SYSPRISM_EXTRA_DIR", "SYSPRISM_SINGLE_PROMPTS")):
        raise ValueError("this build does not read or record per-batch prompt plans")
    local = {}
    catalog = None
    if len(sys.argv) > 5 and sys.argv[5]:
        from catalog import load

        t = time.perf_counter()
        with a.metadata_collection_scope():
            catalog = load(sys.argv[5], price)
            if os.getenv("SYSPRISM_LENGTH_PRICES"):
                from length_prices import restore as restore_lengths

                catalog["length_prices"] = restore_lengths(
                    os.environ["SYSPRISM_LENGTH_PRICES"], price, catalog["hash"]
                )
            if os.getenv("SYSPRISM_EXPERT_CLASSES"):
                from expert_profiles import load as load_experts

                catalog["experts"] = load_experts(
                    os.environ["SYSPRISM_EXPERT_CLASSES"], price, catalog["hash"]
                )
            if len(sys.argv) > 6 and sys.argv[6] == "single":
                from single import export

                local["single"] = export(price)
        catalog["load_s"] = time.perf_counter() - t
    if mode == "project":
        from shape_projection import ShapeProjection

        price = ShapeProjection(price)
    from routes import sampler

    print(
        json.dumps(
            {
                **local,
                "init": time.perf_counter() - start,
                "source": REV,
                "native_routes": sampler() is not None,
                "interval_lru": loops is not None,
                "checked_lru": loops.check if loops else False,
                "tree": dev_tree,
                "catalog": catalog,
                "mode": mode,
                "expert_scope": scope,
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
                        value.append([m["device_ps"], m["inside"], m["kind"] == "build",
                                      m.get("attn_path"), m.get("attn", 0), m.get("moe", 0),
                                      m.get("moe_path"), m.get("route", 0)])
                    else:
                        value.append(m)
            if loops and loops.check and (len(request) == 2 or not lean):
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
