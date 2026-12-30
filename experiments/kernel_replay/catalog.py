"""Optional, version-locked, data-only specializations for pure Decode.

Only the static scalar and inputs needed to reprice the changing kernels are
saved. Every width has a separate dev run. No complete batch time is saved.
"""

import argparse
import json
from collections.abc import Mapping
from copy import copy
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
        for name in (
            "adapter.py",
            "device.py",
            "update.py",
            "attention.py",
            "routes.py",
            "catalog.py",
            "project.py",
            "layout.py",
            "packed_step.py",
            "ordered.py",
            "interval.py",
            "hot.py",
            "route.cc",
            "interval_lru.cc",
            "identity.py",
        )
    }
    return {
        "schema": 2,
        "project": getattr(device, "project", False),
        "layers": device.original,
        "local": local,
        "dev": REV,
        "tree": TREE,
        "pp": device.pp,
        "tp": getattr(device, "tp", 8),
        "model": a.MODEL_SHA,
        "hardware": "nvidia_h200",
        "graph": "NONE",
        "geometry": device.geometry,
        "method": a.METHOD,
        "launch": a.LAUNCH,
        "seed": 20261225,
        "stages": device.stages,
    }


def warm_experts(program):
    """Enumerate feasible active counts only for the plain, unaligned launch."""
    if not getattr(program.device, "project", False) or not 2 <= program.width <= 8:
        return []
    seen = set()
    for call, _, flag in program.moe:
        launch = dict(call.source_launches)
        if "_naive_" not in launch["w1"].algorithm or any("align" in x for x in launch):
            return []
        if flag in seen:
            continue
        seen.add(flag)
        for active in range(8, 8 * program.width + 1):
            q, rem = divmod(8 * program.width, active)
            hist = (q + 1,) * rem + (q,) * (active - rem) + (0,) * (256 - active)
            program.expert(call, flag, hist)
    return [
        (flag, active, program.experts[flag, active])
        for flag in sorted(seen)
        for active in range(8, 8 * program.width + 1)
    ]


def freeze(program):
    return {
        "width": program.width,
        "experts": warm_experts(program),
        "static": program.static,
        "attn": encode(program.attn),
        "routed": encode(
            [(c.rank, c.kernel_spec, c.source_launches, n, concurrent) for c, n, concurrent in program.moe]
        ),
    }


def restore(device, entry):
    w = entry["width"]
    tp = getattr(device, "tp", 8)
    program = Recipe(device, w, "kernel")
    program.static = entry["static"]
    program.attn = decode(entry["attn"])
    program.moe = [
        (SimpleNamespace(rank=rank, kernel_spec=s, source_launches=l), m, flag)
        for rank, s, l, m, flag in decode(entry["routed"])
    ]
    if [(c.rank, n) for c, n, _ in program.moe] != [(tp * i, n) for i, (_, n) in enumerate(device.routed)]:
        raise ValueError("invalid rank mapping")
    if [m for _, m in program.attn] != [21, 21, 57] or any(
        spec.attributes["q_lens"] != (1,) * w for spec, _ in program.attn
    ):
        raise ValueError("invalid Decode attention mapping")
    for flag, active, price in entry["experts"]:
        if (
            not 2 <= w <= 8
            or not 8 <= active <= 8 * w
            or not price > 0
            or type(flag) is not bool
            or (flag, active) in program.experts
        ):
            raise ValueError("invalid active-expert entry")
        program.experts[flag, active] = price
    if getattr(device, "project", False):
        import hot

        program.draws = hot.create(program)
    program.program = DecodeAttention(program)
    if w == 1:
        # Recover the price for eight distinct experts. No particular
        # per-step expert count is retained for larger widths.
        # The projected catalog uses shared routing. Verify the original
        # per-rank counts before applying a different online policy. With
        # one token the eight distinct experts have a fixed TP-only cost.
        if getattr(device, "project", False) and not getattr(device, "batch_experts", False):
            program.device = copy(device)
            program.device.batch_experts = True
        try:
            program.update([["decode", 1, 1, 0, 1]], 100001, check=True)
        finally:
            program.device = device
    return program


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def load(path, engine):
    data = json.loads(Path(path).read_bytes())
    digest = data.pop("sha256")
    if sha256(canonical(data)).hexdigest() != digest or data["contract"] != contract(engine.device):
        raise ValueError("catalog damaged or not compatible with this run")
    if engine.mode not in ("kernel", "state") or not engine.device.compact:
        raise ValueError("only compact Decode is supported")
    if set(data) != {"entries", "contract"}:
        raise ValueError("only Decode entries are accepted")
    for entry in data["entries"]:
        w = entry["width"]
        if type(w) is not int or not 1 <= w <= 64 or w in engine.by_width:
            raise ValueError("duplicate/unsupported width")
        engine.by_width[w] = restore(engine.device, entry)
    return {
        "widths": sorted(engine.by_width),
        "hash": digest,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--pp", type=int, default=2)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--blocks", type=int)
    p.add_argument("--project", action="store_true")
    p.add_argument("--widths", default="1,2,3,4,5,6,7,8")
    args = p.parse_args()
    path = Path(args.output)
    widths = list(range(1, 65)) if args.widths == "all" else sorted({int(v) for v in args.widths.split(",")})
    if not widths or min(widths) < 1 or max(widths) > 64:
        raise ValueError("widths 1..64 required")
    check(Path.cwd())
    split_network()
    blocks = args.blocks or {(8, 2): 109941, (8, 4): 286195}.get((args.tp, args.pp))
    if not blocks:
        p.error("specify the actual --blocks for this layout")
    if args.project:
        from project import Projection
        from layout import Layout

        engine = Projection(Layout(args.tp, args.pp, block_count=blocks), batch_experts=True)
        device = engine.device
    else:
        if args.tp != 8 or args.pp not in (2, 4):
            p.error("use --project for other layouts")
        device = Device("compact", pp=args.pp, block_count=blocks)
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
