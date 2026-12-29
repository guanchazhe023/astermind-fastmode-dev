from device import a, split_network
from project import Projection
from layout import Layout
from interval import install
from identity import check
from pathlib import Path
import argparse
import json
from shape_projection import Template, shape_key
from time import perf_counter
from random import Random
from ordered import critical
import traceback


def main():
    parser = argparse.ArgumentParser(
        description="Read scheduled rows only. Do not restore trace-specific plans."
    )
    parser.add_argument("pp", type=int, choices=(2, 4))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pp = args.pp
    d0 = 109941 if pp == 2 else 286195
    src = args.source
    check(Path.cwd())
    split_network()
    install()
    p = Projection(Layout(8, pp, block_count=d0))
    g = Projection(Layout(8, pp, block_count=d0))
    templates = {}
    samples = []
    for item in json.loads(src.read_bytes()):
        if not shape_key(item):
            raise ValueError("expected a template-eligible P/M row list")
        samples.append((src.name, item))
    Random(1742).shuffle(samples)
    save = p.device.run
    last = []

    def capture(r, k):
        z, m = save(r, k)
        last.append(z)
        return z, m

    p.device.run = capture
    if not samples:
        raise ValueError("missing inputs")
    with args.output.open("x") as out:
        for i, (region, r) in enumerate(samples):
            seq = 6100000 + i
            sk = shape_key(r)
            compile_s = 0
            if sk and sk not in templates:
                start = perf_counter()
                templates[sk] = Template(g.device, sk)
                compile_s = perf_counter() - start
            t = templates.get(sk)
            row = dict(compile_s=compile_s, i=i, seq=seq, r=r, region=region, sk=sk, available=t is not None)
            ad = {}

            def full():
                start = perf_counter()
                obj = p(r, seq)
                row.update(
                    original=perf_counter() - start,
                    phases=obj["phases"],
                    ref_ps=obj["device_ps"],
                    kind=obj["kind"],
                )

            def try_fast():
                if t is not None:
                    start = perf_counter()
                    try:
                        x = t.price(r, seq, ad)
                        row.update(fast=perf_counter() - start, trial=x)
                    except Exception as e:
                        row["error"] = str(e)[:230]
                        if i < 30:
                            traceback.print_exc()

            if i % 2:
                full()
                try_fast()
            else:
                try_fast()
                full()
            z = last.pop()
            if "trial" in row:
                row["delta_ps"] = row["trial"]["device_ps"] - row["ref_ps"]
                diffs = []
                ids = {x.call_id: x for x in z.physical_kernel_plan.calls}
                for k, v in critical(z):
                    x = ids[k]
                    nm = x.source_node_ids[0]
                    role = nm.split(":", 4)[4], k[len(nm) :]
                    s = ad["specs"].get(role)
                    if s != x.kernel_spec or ad["prices"].get(role) != v:
                        fields = (
                            [f for f in vars(s) if getattr(s, f) != getattr(x.kernel_spec, f)]
                            if s
                            else ["missing"]
                        )
                        diffs.append([role, fields, ad["prices"].get(role, 0) - v])
                row["diffs"] = diffs
            print(json.dumps(row), file=out, flush=True)
            if t and ("error" in row or row["diffs"] or row["delta_ps"]):
                raise ValueError((region, i))


if __name__ == "__main__":
    with a.metadata_collection_scope():
        main()
