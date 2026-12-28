#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$#" -ne 1 ]; then echo "Usage: bash runtime/start.sh REQUESTS.json" >&2; exit 2; fi
trace="$(realpath "$1")"
cd "$root/engine"
: "${ORBITServe_VLLM030_SOURCE:?Set the absolute path of the vLLM 0.30.0 source tree}"
export ORBITServe_VLLM030_PYTHON="$(command -v "${PYTHON:-python3.12}")"
export MIDLAYER_VLLM030_SOURCE="$ORBITServe_VLLM030_SOURCE" MIDLAYER_VLLM030_PYTHON="$ORBITServe_VLLM030_PYTHON"
export W41_TEST_INLINE=1 S64_EAGER=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS='' VLLM_NO_USAGE_STATS=1 VLLM_LOGGING_LEVEL=ERROR
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/astermind/engine/compute/upstream:$PWD:$ORBITServe_VLLM030_SOURCE"
unset PYTHONOPTIMIZE
"$ORBITServe_VLLM030_PYTHON" -B "$root/runtime/replay.py" "$trace"
