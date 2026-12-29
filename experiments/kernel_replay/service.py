"""Standalone SysPrism device process. The two src module trees never mix."""

import json
import sys
import time
from pathlib import Path

start = time.perf_counter()
from identity import REV, PP_TREE, check

dev_tree = check(Path.cwd(), allow_pp=True)
import adapter as a
from device import Device, measured, split_network
from moe_reuse import native_sampler


def serve(mode, scope, independent):
    import os

    if any(os.getenv(k) for k in ("SYSPRISM_INTERVAL_LRU", "SYSPRISM_EXPERT_DRAWS", "SYSPRISM_LRU_CHECK")):
        raise ValueError("Strict prediction requires original SysPrism LRU and routing")
    split_network()
    if mode not in ("full", "ordered"):
        raise ValueError("use full for dev or ordered for the three-layer experimental projection")
    device = Device(78 if mode == "full" else "compact", int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                    tp=int(sys.argv[6]) if len(sys.argv) > 6 else 8)
    device.expert_scope, device.independent_moe = scope, independent
    if mode == "full":
        price = lambda rows, i: measured(device, rows, i)
    else:
        from packed_step import PackedIncremental

        price = PackedIncremental(device, ordered=True)
    catalog = None
    if len(sys.argv) > 5 and sys.argv[5]:
        from catalog import load

        t = time.perf_counter()
        with a.metadata_collection_scope():
            catalog = load(sys.argv[5], price)
        catalog["load_s"] = time.perf_counter() - t

    preparation = mode == "ordered" and os.environ.get("GLM53_PREDICTION_PREP", "1") != "0"
    if preparation:
        from preparation import prepared_price

        price = prepared_price(price)

    if mode == "ordered" and device.tp < 4:
        # Long prefill can select a kernel without schedule_metadata for
        # these TP widths. Do not assign a guessed value to that field.
        decode_price = price
        reference = Device(78, int(sys.argv[2]), int(sys.argv[3]), device.pp, tp=device.tp)

        reference.independent_moe = independent

        def price(rows, i):
            if all(p == "decode" and q == 1 and h > 0 and d == 0 and lg == 1
                   for p, q, h, d, lg in rows):
                return decode_price(rows, i)
            if scope == "batch":
                from full_batch import full_batch
                return full_batch(reference, rows, i, independent)
            result = measured(reference, rows, i)
            result["source"] = "full-nondecode"
            return result

    print(
        json.dumps(
            {
                "init": time.perf_counter() - start,
                "source": REV + ("+pp-q1" if dev_tree == PP_TREE else ""),
                "tp": device.tp,
                "prediction_preparation": preparation,
                "native_routes": mode == "ordered" and device.fast_moe and native_sampler() is not None,
                "exact_moe_cache": mode == "ordered" and device.fast_moe and not independent,
                "interval_lru": False,
                "checked_lru": False,
                "tree": dev_tree,
                "catalog": catalog,
                "mode": mode,
                "expert_scope": scope,
                "independent_moe": independent,
                "prediction": "dev78" if mode == "full" else "dev_dynamic_three_templates",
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
                h, seq, k, budget, wire, lean = request[:6]
                forward = len(request) == 7 and request[-1] is True
                value = []
                for i in range(k):
                    m = price([["decode", 1, n + i, 0, 1] for n in h], seq + i)
                    if budget is not None:
                        budget -= m["device_ps"] + wire
                        if budget < 0:
                            if forward:
                                value.append(dict(m, over_budget=True))
                            break
                    if lean and not forward:
                        value.append([m["device_ps"], m["inside"], m["kind"] == "build"])
                    else:
                        value.append(m)
            print(json.dumps(value), flush=True)


if __name__ == "__main__":
    if not Path(a.__file__).is_relative_to(Path(__file__).resolve().parent):
        raise RuntimeError("wrong schedule adapter")
    if not Path(sys.modules["src.serving.execution"].__file__).is_relative_to(Path.cwd() / "src"):
        raise RuntimeError("wrong SysPrism import")
    scope = sys.argv[7] if len(sys.argv) > 7 else "stage"
    independent = len(sys.argv) > 8 and bool(int(sys.argv[8]))
    if sys.argv[1] == "full" and scope != "stage":
        raise ValueError("full uses dev routing")
    if scope not in ("stage", "batch"):
        raise ValueError("unknown routing scope")
    serve(sys.argv[1], scope, independent)
