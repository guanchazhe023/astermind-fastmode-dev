"""Optional, version-locked, data-only specializations for Decode and complete chunks.

Only the static scalar and inputs needed to reprice the changing kernels are
saved. Every width has a separate dev run. No complete batch time is saved.
"""

import argparse
import json
from collections.abc import Mapping
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from device import Device, a, split_network
from identity import REV, check
from src.kernel.kernel_spec import (
    KernelSpec,
    KernelType,
    L2ExecutionContext,
    PhysicalTransferConfig,
)
from src.kernel.launch_config.launch_config import LaunchConfig
from src.kernel.launch_config.tiling_spec import TilingSpec
from update import Recipe
from packed_step import Packed, PackedIncremental

TYPES = {
    cls.__name__: cls
    for cls in (KernelSpec, L2ExecutionContext, PhysicalTransferConfig, LaunchConfig, TilingSpec)
}


def encode(x):
    if type(x) in (int, float, bool, str, type(None)):
        return x
    if type(x) is KernelType:
        return ["kind", x.value]
    if isinstance(x, Mapping):
        return ["map", [[encode(k), encode(v)] for k, v in x.items()]]
    if type(x) in (list, tuple):
        return [type(x).__name__, [encode(v) for v in x]]
    name = type(x).__name__
    if TYPES.get(name) is not type(x):
        raise TypeError(name)
    return [name, {f.name: encode(getattr(x, f.name)) for f in fields(x) if f.init}]


def decode(x):
    if type(x) in (int, float, bool, str, type(None)):
        return x
    key, obj = x
    if key == "kind":
        return KernelType(obj)
    if key == "map":
        return {decode(k): decode(v) for k, v in obj}
    if key == "tuple":
        return tuple(map(decode, obj))
    if key == "list":
        return list(map(decode, obj))
    cls = TYPES[key]
    if set(obj) != {f.name for f in fields(cls) if f.init}:
        raise ValueError("invalid field list")
    return cls(**{k: decode(v) for k, v in obj.items()})


def contract(device):
    here = Path(__file__).parent
    local = {
        name: sha256((here / name).read_bytes()).hexdigest()
        for name in ("adapter.py", "device.py", "update.py", "ordered.py", "packed_step.py", "catalog.py",
                     "moe_reuse.py", "uniform_moe.c")
    }
    return {
        "schema": 5,
        "physical_layers": device.original,
        "local": local,
        "dev": REV,
        "tree": check(Path.cwd(), allow_pp=True),
        "pp": device.pp,
        "tp": device.tp,
        "model": a.MODEL_SHA,
        "hardware": "nvidia_h200",
        "graph": "NONE",
        "geometry": device.geometry,
        "method": a.METHOD,
        "launch": a.LAUNCH,
        "seed": 20261225,
        "stages": device.stages,
    }


def freeze(program):
    return {
        "width": program.width,
        "static": program.static,
        "order": program.path.freeze(),
        "attn": encode(program.attn),
        "routed": encode(
            [(c.rank, c.kernel_spec, c.source_launches, n, concurrent) for c, n, concurrent in program.moe]
        ),
    }


def restore(device, entry, *, chunk=False):
    w = entry["width"]
    if chunk:
        program = Packed(device, 8192, "state")
        program.ordered = True
        program.query = (1,) * (w - 1) + (8193 - w,)
        program.phases = ("decode",) * (w - 1) + ("prefill",)
        program.metadata = entry["order"]["metadata"]
    else:
        program = Recipe(device, w, "kernel")
    from ordered import OrderedSum

    program.path = OrderedSum.restore(device, entry["order"])
    program.static = entry["static"]
    program.attn = decode(entry["attn"])
    program.moe = [
        (SimpleNamespace(rank=rank, kernel_spec=s, source_launches=l), m, flag)
        for rank, s, l, m, flag in decode(entry["routed"])
    ]
    if [(c.rank, n) for c, n, _ in program.moe] != [(device.tp * i, n) for i, (_, n) in enumerate(device.routed)]:
        raise ValueError("invalid rank mapping")
    if [m for s, m in program.attn] != [21, 21, 57] or any(
        s.attributes["q_lens"] != (program.query if chunk else (1,) * w) for s, m in program.attn
    ):
        raise ValueError("invalid attention mapping")
    return program


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def load(path, engine):
    data = json.loads(Path(path).read_bytes())
    digest = data.pop("sha256")
    if sha256(canonical(data)).hexdigest() != digest or data["contract"] != contract(engine.device):
        raise ValueError("catalog damaged or not compatible with this run")
    if engine.mode != "kernel" or not engine.device.compact:
        raise ValueError("only compact Decode is supported")
    for entry in data["entries"]:
        w = entry["width"]
        if type(w) is not int or not 1 <= w <= 64 or w in engine.by_width:
            raise ValueError("duplicate/unsupported width")
        engine.by_width[w] = restore(engine.device, entry)
    for entry in data["chunks"]:
        w = entry["width"]
        if type(w) is not int or not 1 <= w <= 64 or w in engine.packed:
            raise ValueError("invalid chunk width")
        engine.packed[w] = restore(engine.device, entry, chunk=True)
    engine.offline_chunks = frozenset(engine.packed)
    engine.offline = frozenset(engine.by_width)
    return {"widths": sorted(engine.by_width), "chunks": sorted(engine.packed), "hash": digest}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--pp", type=int, default=2)
    p.add_argument("--tp", type=int, default=8, choices=[1, 2, 4, 8])
    p.add_argument("--block-count", type=int)
    p.add_argument("--widths", default="1,2,3,4,5,6,7,8")
    p.add_argument("--chunk-widths", default="", help="widths including the single unfinished Prefill")
    args = p.parse_args()
    chunks = sorted({int(w) for w in args.chunk_widths.split(",") if w})
    if any(not 1 <= w <= 64 for w in chunks):
        p.error("invalid chunk width")
    path = Path(args.output)
    widths = (
        list(range(1, 65)) if args.widths == "all" else sorted({int(v) for v in args.widths.split(",")})
    )
    if not widths or min(widths) < 1 or max(widths) > 64:
        raise ValueError("widths 1..64 required")
    check(Path.cwd(), allow_pp=True)
    split_network()
    blocks = args.block_count or {(8, 2):109941, (8, 4):286195}.get((args.tp, args.pp))
    if not blocks or blocks < 1:
        p.error("pass --block-count from the actual vLLM .worker native_blocks")
    device = Device("compact", pp=args.pp, tp=args.tp, block_count=blocks)
    engine = PackedIncremental(device, ordered=True)
    data = {"contract": contract(device), "entries": [], "chunks": []}
    with a.metadata_collection_scope():
        for width in widths:
            t = perf_counter()
            start = [["decode", 1, 1 + i, 0, 1] for i in range(width)]
            engine(start, 100000 + width)
            r = engine.by_width[width]
            frozen = freeze(r)
            restored = restore(device, json.loads(canonical(frozen)))
            probe = [["decode", 1, 2073 + i, 0, 1] for i in range(width)]
            for seq in (272 + width, 373 + width):
                if r.update(probe, seq)["device_ps"] != restored.update(probe, seq)["device_ps"]:
                    raise ValueError("restore mismatch")
            data["entries"].append(frozen)
            print(json.dumps({"width": width, "seconds": perf_counter() - t}), flush=True)
        for w in chunks:
            t = perf_counter()
            rows = [["decode", 1, i + 1, 0, 1] for i in range(w - 1)]
            rows.append(["prefill", 8193 - w, 0, 0, 0])
            engine(rows, 200000 + w)
            program = engine.packed[w]
            entry = freeze(program)
            entry["width"] = w
            restored = restore(device, json.loads(canonical(entry)), chunk=True)
            shifted = [[p, q, h + 8192, d, lg] for p, q, h, d, lg in rows]
            if program.quote(shifted, w)["device_ps"] != restored.quote(shifted, w)["device_ps"]:
                raise ValueError("chunk restore mismatch")
            data["chunks"].append(entry)
            print(json.dumps({"chunk_width": w, "seconds": perf_counter() - t}), flush=True)
    data["sha256"] = sha256(canonical(data)).hexdigest()
    with path.open("xb") as f:
        f.write(canonical(data))


if __name__ == "__main__":
    main()
