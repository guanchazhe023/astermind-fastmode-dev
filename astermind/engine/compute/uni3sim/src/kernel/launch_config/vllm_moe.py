"""Device-specific Triton MoE settings from the pinned vLLM wheels.

The CUDA source chooses a file by device, local experts and W2.shape[-1].
try_get_optimal_moe_config chooses the closest batch key in file order.
Only the six discrete launch fields enter this projection. No vLLM import
or GPU runtime is needed to read the installed package.
"""

from base64 import urlsafe_b64encode
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import Distribution
import json
import os
from pathlib import Path
import re
import sys
from types import MappingProxyType

from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import SM90_SOURCE_HARDWARE_IDS


# vLLM fused top-k dispatch uses these compiled expert counts on SM90.
SOURCE_TOPK_EXPERT_COUNTS = frozenset({1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
                                     192, 320, 384, 448, 576})

_CONFIG_DIR = "vllm/model_executor/layers/fused_moe/configs"
_FIELDS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages")


@lru_cache(maxsize=None)
def _installed_configs(version):
    """Resolve the exact SDK without adding its site-packages to sys.path."""
    if version not in ("0.11.0", "0.30.0"):
        raise ValueError(f"unsupported vLLM MoE source version {version!r}")
    if version == "0.30.0" and "MIDLAYER_VLLM030_PYTHON" in os.environ:
        executable = Path(os.environ["MIDLAYER_VLLM030_PYTHON"]).absolute()
        if not executable.is_file():
            raise FileNotFoundError(executable)
        prefix = executable.parent.parent
    else:
        prefix = Path(sys.prefix)
        matches = [pkg for pkg in Distribution.discover(name="vllm")
                   if pkg.version.split("+", 1)[0] == version]
        if len(matches) == 1:
            return _config_files(matches[0], version)
        if matches:
            raise RuntimeError(f"multiple installed vLLM {version} distributions in the current environment")
        if prefix.parent.name == "envs":
            prefix = prefix.parent / f"sim-vllm-{version}"
    paths = {path.resolve() for path in (prefix / "lib").glob("python*/site-packages/vllm-*.dist-info")}
    if len(paths) != 1:
        raise RuntimeError(f"expected one installed vLLM {version} wheel under {prefix}")
    return _config_files(Distribution.at(paths.pop()), version)


def _config_files(package, version):
    if package.version.split("+", 1)[0] != version:
        raise RuntimeError(f"expected vLLM {version}, found {package.version}")
    files = package.files
    if files is None:
        raise ValueError(f"vLLM {version} wheel has no file manifest")
    result = {}
    for entry in files:
        if str(entry.parent) == _CONFIG_DIR:
            if entry.name in result:
                raise ValueError(f"duplicate MoE configuration in vLLM {version}: {entry}")
            result[entry.name] = entry
    return result


def _read_tiles(entry):
    payload = entry.read_binary()
    digest = urlsafe_b64encode(sha256(payload).digest()).decode().rstrip("=")
    if entry.hash is None or entry.hash.mode != "sha256" or entry.hash.value != digest:
        raise ValueError(f"vLLM MoE configuration differs from the installed wheel manifest: {entry}")
    raw = json.loads(payload)
    if not isinstance(raw, dict):
        raise ValueError(f"invalid vLLM MoE configuration: {entry}")
    rows = []
    for key, config in raw.items():
        if key == "triton_version":
            continue
        if not re.fullmatch("[1-9][0-9]*", key) or not isinstance(config, dict) or set(config) != set(_FIELDS):
            raise ValueError(f"invalid vLLM MoE launch fields in {entry} at batch {key}")
        if any(type(value) is not int or value <= 0 for value in config.values()):
            raise ValueError(f"expected positive vLLM MoE launch parameters in {entry} at batch {key}")
        rows.append((int(key), *(config[name] for name in _FIELDS)))
    if not rows:
        raise ValueError(f"empty vLLM MoE configuration: {entry}")
    return tuple(rows)


@lru_cache(maxsize=None, typed=True)
def bundled_moe_tiles(hardware_id, version, *, block_fp8=False):
    if hardware_id not in SM90_SOURCE_HARDWARE_IDS or type(block_fp8) is not bool:
        raise ValueError("expected a supported SM90 device and an explicit block-FP8 flag")
    if block_fp8 and version != "0.30.0":
        raise ValueError("the block-FP8 source requires vLLM 0.30.0")
    suffix = ",dtype=fp8_w8a8,block_shape=[128,128]" if block_fp8 else ""
    pattern = re.compile(r"E=([1-9][0-9]*),N=([1-9][0-9]*),device_name="
                         + re.escape(hardware_id.upper() + suffix + ".json"))
    tiles = {}
    for name, entry in _installed_configs(version).items():
        match = pattern.fullmatch(name)
        if match:
            tiles[tuple(map(int, match.groups()))] = _read_tiles(entry)
    if not tiles:
        raise ValueError(f"missing bundled vLLM {version} MoE configurations for {hardware_id}")
    return MappingProxyType(tiles)


def select_moe_tile(hardware_id, version, tokens, local_experts, intermediate, *, block_fp8=False):
    """Follow fused_moe.py for bundled settings and its CUDA default branches."""
    if any(type(value) is not int or value <= 0 for value in (tokens, local_experts, intermediate)):
        raise ValueError("MoE token count, local experts and intermediate width must be positive integers")
    configs = bundled_moe_tiles(hardware_id, version, block_fp8=block_fp8)
    key = local_experts, intermediate
    if key in configs:
        row = min(configs[key], key=lambda candidate: abs(candidate[0] - tokens))
        _, bm, bn, bk, group, warps, stages = row
        return bm, bn, min(bk, 128) if block_fp8 else bk, group, warps, stages
    # A shape absent from the wheel selects get_default_config. A missing
    # package or invalid source row has already failed above.
    if version == "0.11.0":
        return (16, 32, 64, 1, 4, 3) if tokens <= local_experts else (64, 64, 32, 8, 4, 3)
    if block_fp8:
        return (16 if tokens <= 64 else 64, 64 if tokens <= 8 else 128, 128,
                1 if tokens <= 16 else 32, 4, 4 if tokens <= 4 else 3)
    return default_v030_bf16_moe_config(tokens, local_experts)


def default_v030_bf16_moe_config(tokens, local_experts, *, batch_invariant=False):
    """vLLM 0.30 unquantized CUDA default without bundled overrides."""
    if type(batch_invariant) is not bool:
        raise TypeError("batch_invariant must be boolean")
    if batch_invariant:
        # get_moe_configs skips file lookup. get_default_config fixes the
        # tile and group, leaving warps and stages to Triton 3.7.1 CUDAOptions.
        return 64, 64, 32, 8, 4, 3
    block_m = 16 if tokens <= 32 else 32 if tokens <= 96 else 64 if tokens <= 512 else 128
    return (block_m, 64 if tokens <= 64 else 128, 128 if tokens <= 64 else 64,
            16 if tokens // local_experts > 128 else 1, 4 if tokens <= 128 else 8,
            4 if tokens <= 32 else 3)
