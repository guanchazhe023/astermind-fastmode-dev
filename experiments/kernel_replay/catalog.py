"""Optional, version-locked, data-only specializations for pure Decode.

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

from attention import DecodeAttention
from device import Device, a, split_network
from identity import REV, TREE, check
from src.kernel.kernel_spec import (
    KernelSpec,
    KernelType,
    L2ExecutionContext,
    PhysicalTransferConfig,
)
from src.kernel.launch_config.launch_config import LaunchConfig
from src.kernel.launch_config.tiling_spec import TilingSpec
from update import Incremental, Recipe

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
        for name in ("adapter.py", "device.py", "update.py", "attention.py", "routes.py", "catalog.py")
    }
    return {
        "schema": 1,
        "local": local,
        "dev": REV,
        "tree": TREE,
        "pp": device.pp,
        "tp": 8,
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
        "attn": encode(program.attn),
        "routed": encode(
            [(c.rank, c.kernel_spec, c.source_launches, n, concurrent) for c, n, concurrent in program.moe]
        ),
    }


def restore(device, entry):
    w = entry["width"]
    program = Recipe(device, w, "kernel")
    program.static = entry["static"]
    program.attn = decode(entry["attn"])
    program.moe = [
        (SimpleNamespace(rank=rank, kernel_spec=s, source_launches=l), m, flag)
        for rank, s, l, m, flag in decode(entry["routed"])
    ]
    if [(c.rank, n) for c, n, _ in program.moe] != [(8 * i, n) for i, (_, n) in enumerate(device.routed)]:
        raise ValueError("invalid rank mapping")
    if [m for s, m in program.attn] != [21, 21, 57] or any(
        s.attributes["q_lens"] != (1,) * w for s, m in program.attn
    ):
        raise ValueError("invalid attention mapping")
    program.program = DecodeAttention(program)
    if w == 1:
        # Recover the price for eight distinct experts. No particular
        # per-step expert count is retained for larger widths.
        program.update([["decode", 1, 1, 0, 1]], 100001, check=True)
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
    return {"widths": sorted(engine.by_width), "hash": digest}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--pp", type=int, choices=(2, 4), default=2)
    p.add_argument("--widths", default="1,2,3,4,5,6,7,8")
    args = p.parse_args()
    path = Path(args.output)
    widths = (
        list(range(1, 65)) if args.widths == "all" else sorted({int(v) for v in args.widths.split(",")})
    )
    if not widths or min(widths) < 1 or max(widths) > 64:
        raise ValueError("widths 1..64 required")
    check(Path.cwd())
    split_network()
    device = Device("compact", pp=args.pp, block_count=109941 if args.pp == 2 else 286195)
    engine = Incremental(device, "kernel")
    data = {"contract": contract(device), "entries": []}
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
    data["sha256"] = sha256(canonical(data)).hexdigest()
    with path.open("xb") as f:
        f.write(canonical(data))


if __name__ == "__main__":
    main()
