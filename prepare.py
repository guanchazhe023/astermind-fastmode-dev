"""Build the scoring-only OperatorPlan extension from a full git clone."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(repo, dest):
    if not __debug__ or sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Linux and Python 3.12 with assertions enabled")
    if not (Path(os.environ["ORBITServe_VLLM030_SOURCE"]) / "vllm").is_dir():
        raise SystemExit("Set ORBITServe_VLLM030_SOURCE to a checkout of vLLM 0.30.0")
    ref = repo / "glm53-fast"
    manifest = json.loads((ref / "reference/manifest.json").read_bytes())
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
        if k.endswith("/network_host.py"):
            # W41 Fast normally isolates external transfers. Enable the live
            # max-min allocator before any request or executor is created.
            flag = b'shared_bandwidth=not getattr(host, "fast_mode", False)'
            assert data.count(flag) == 1
            data = data.replace(flag, b"shared_bandwidth=True")
        if k.endswith("/vllm_scheduler_process.py"):
            before = '            assert pipeline_partition_value\n            os.environ["VLLM_PP_LAYER_PARTITION"]=pipeline_partition_value'
            after = '            if pipeline_partition_value:\n                os.environ["VLLM_PP_LAYER_PARTITION"]=pipeline_partition_value\n            else:\n                os.environ.pop("VLLM_PP_LAYER_PARTITION",None)'
            text = data.decode().replace("\r\n", "\n")
            assert text.count(before) == 1
            data = text.replace(before, after).encode()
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
    for module in ("k3_policy.py", "partial19.py"):
        shutil.copyfile(ref / "runtime" / module, dest / "runtime" / module)
    lib = engine / "astermind/engine"
    upstream = lib / "compute/upstream"
    op = lib / "compute/fast_mode/operator_plan"

    for name in TABLES:
        (op / name).write_bytes(git("show", f"{CALIBRATION}:{PROFILE}/{name}"))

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


# Import only the W41 engine, scoring primitives and numerical model inputs.
# None of the former benchmark drivers, requests or results are used.
W41 = "014c90fb5bf4bda9fe91379ea865c46d2856a628"
CALIBRATION = "28d829a634b12852f6e327d0822714d48a2911d2"
PROFILE = "glm53-fast-v2/engine/astermind/engine/compute/fast_mode/operator_plan"
TABLES = (
    "scalars.txt",
    "policy.model",
    "glm-5.3.json",
    "nvidia_h200_vllm030_native_cpu.json",
)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def prepare(dest):
    for ref in (W41, CALIBRATION):
        if subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "-e", ref + "^{commit}"],
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode:
            raise SystemExit(
                "A full clone is required. Fetch the branch history before building."
            )
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        git(
            "archive",
            "--format=tar",
            "-o",
            str(repo / "w41.tar"),
            W41,
            "astermind",
            "glm53-fast/engine",
            "glm53-fast/reference/manifest.json",
            "glm53-fast/runtime/k3_policy.py",
            "glm53-fast/runtime/partial19.py",
        )
        with tarfile.open(repo / "w41.tar") as archive:
            archive.extractall(repo, filter="data")
        build(repo, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set ORBITServe_VLLM030_SOURCE to the vLLM 0.30.0 checkout. Run bash DEST/runtime/start.sh REQUESTS.json after building.",
    )
    parser.add_argument("dest", type=Path)
    prepare(parser.parse_args().dest.resolve())
