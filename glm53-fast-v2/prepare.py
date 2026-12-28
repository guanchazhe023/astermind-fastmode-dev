"""Build an independent W41 tree for the paired OperatorPlan replay."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(repo, dest):
    if not __debug__ or sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Linux and Python 3.12 with assertions enabled")
    if not (Path(os.environ["ORBITServe_VLLM030_SOURCE"]) / "vllm").is_dir():
        raise SystemExit("Set ORBITServe_VLLM030_SOURCE to a checkout of vLLM 0.30.0")
    ref = repo / "glm53-fast"
    manifest = json.loads((ref / "reference/manifest.json").read_bytes())
    files = json.loads((ROOT / "reference/source.json").read_bytes())
    dest.mkdir(parents=True)
    engine = dest / "engine"
    for k in manifest:
        if k.endswith(".so"):
            continue
        # Reproduce the V1 profile's W41 tree, not the formal migration release.
        src = ref / "engine" / k
        if not src.exists() or k.endswith(
            (
                "/fast_mode/comm_reuse.py",
                "/fast_mode/token_bytes.py",
                "/compute/native_cell_storage.py",
            )
        ):
            src = repo / k
        data = src.read_bytes()
        if k.endswith("/vllm_scheduler_process.py"):
            before = '            assert pipeline_partition_value\n            os.environ["VLLM_PP_LAYER_PARTITION"]=pipeline_partition_value'
            after = '            if pipeline_partition_value:\n                os.environ["VLLM_PP_LAYER_PARTITION"]=pipeline_partition_value\n            else:\n                os.environ.pop("VLLM_PP_LAYER_PARTITION",None)'
            text = data.decode().replace("\r\n", "\n")
            assert text.count(before) == 1
            data = text.replace(before, after).encode()
        if k in files:
            data = data.replace(b"\r\n", b"\n")
            if hashlib.sha256(data).hexdigest() != files[k]:
                raise ValueError("Wrong W41 source: " + k)
        p = engine / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    shutil.copytree(
        ROOT / "engine",
        engine,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so"),
    )
    shutil.copytree(
        ROOT / "runtime",
        dest / "runtime",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copyfile(
        repo / "fig9-h200/inputs/kimi-k3-8-1-2-1.json", dest / "runtime/scene.json"
    )
    shutil.copyfile(ROOT / "reference/expected.json", dest / "expected.json")
    lib = engine / "astermind/engine"
    upstream = lib / "compute/upstream"
    op = lib / "compute/fast_mode/operator_plan"

    def compile_shared(target, *sources, cc="g++", opts=("-std=c++17", "-O3")):
        target.parent.mkdir(exist_ok=True)
        subprocess.run(
            [cc, "-shared", "-fPIC", *opts, *sources, "-o", target], check=True
        )

    native = lib / "comm/native_allocator.cc"
    compile_shared(
        lib / "build/libcomm_allocator.so", native, opts=("-std=c++17", "-O2")
    )
    compile_shared(
        upstream / "build/lru_sim.so",
        upstream / "src/kernel/csrc/lru_sim.c",
        cc="gcc",
        opts=("-O3",),
    )
    compile_shared(
        lib / "comm/link.so",
        lib / "comm/flows.cc",
        native,
        opts=("-std=c++17", "-O3", "-ffp-contract=off"),
    )
    compile_shared(
        op / "plan.so", op / "plan.cc", opts=("-std=c++17", "-O3", "-ffp-contract=off")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--repo", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    build(args.repo.resolve(), args.dest.resolve())
