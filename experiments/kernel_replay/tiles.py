"""Read actual kernel launches and charged CPU time. Diagnostic only."""

import json
from collections import Counter
from functools import wraps
from pathlib import Path
from time import perf_counter

from device import Device, a, kp, measured, split_network
from identity import check


def main():
    check(Path.cwd())
    split_network()
    device = Device("compact")
    price = kp.predict
    charged = Counter()
    counter = Counter()

    @wraps(price)
    def instrument(spec, *args, **kw):
        t = perf_counter()
        p = price(spec, *args, **kw)
        charged[spec.kind.name] += perf_counter() - t
        counter[spec.kind.name] += 1
        return p

    kp.predict = instrument

    def describe(l):
        return {
            "algorithm": l.algorithm,
            "tile": dict(l.tiling.tile_shape) if l.tiling else None,
            "depth": l.tiling.pipeline_depth if l.tiling else None,
        }

    def inspect(z, total):
        for c in z.physical_kernel_plan.calls:
            if c.rank != 0:
                continue
            spec = c.kernel_spec
            key = c.call_id.split(":", 4)[-1]
            if spec.kind.name not in ("GEMM", "FUSED_MOE"):
                continue
            if key.rsplit(":", 1)[-1].isdigit():
                key = key.rsplit(":", 1)[0]
            if key not in (
                "layer-0:attention:qkv-a",
                "layer-0:attention:q-b",
                "layer-0:mlp:gate-up",
                "layer-1:mlp:routed",
            ):
                continue
            launches = {name: describe(l) for name, l in (c.source_launches or ()) if name in ("w1", "w2")}
            if spec.launch:
                launches["main"] = describe(spec.launch)
            examples[key] = {
                "shape": dict(spec.shape),
                "dtype": spec.dtype,
                "quantization": spec.attributes.get("weight_quantization"),
                "launches": launches,
                "cost_us": z.predictions[c.call_id].t_total_s * 1e6,
            }

    try:
        with a.metadata_collection_scope():
            for width in [1, 2, 3, 4, 8, 9, 16, 31, 32, 33, 48, 64, 256, 8192]:
                examples = {}
                charged.clear()
                counter.clear()
                rows = (
                    [["decode", 1, 35 + i, 0, 1] for i in range(width)]
                    if width <= 64
                    else [["prefill", width, 0, 0, 1]]
                )
                info = measured(device, rows, 1000 + width, train=inspect)
                print(
                    json.dumps(
                        {
                            "width": width,
                            "parts_s": charged,
                            "calls": counter,
                            "inside": info["inside"],
                            "examples": examples,
                        }
                    ),
                    flush=True,
                )
    finally:
        kp.predict = price


if __name__ == "__main__":
    main()
