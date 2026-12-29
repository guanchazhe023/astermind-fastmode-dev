#!/usr/bin/env bash
# Run from any directory under WSL. All generated records use an explicit prefix.
set -euo pipefail
folder="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$folder/../.." && pwd)"
export SYSPRISM_SRC="${SYSPRISM_SRC:?Set SYSPRISM_SRC to the pinned dev export}"
export ORBITServe_VLLM030_SOURCE="${ORBITServe_VLLM030_SOURCE:?Set ORBITServe_VLLM030_SOURCE to the vLLM source tree}"
P="${PYTHON:-python3}"
P="$(command -v "$P")"
test -d "$ORBITServe_VLLM030_SOURCE/vllm"
test -d "$SYSPRISM_SRC/src"
export ORBITServe_VLLM030_PYTHON="$P"
export MIDLAYER_VLLM030_SOURCE="$ORBITServe_VLLM030_SOURCE" MIDLAYER_VLLM030_PYTHON="$P"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS='' VLLM_NO_USAGE_STATS=1 VLLM_LOGGING_LEVEL=ERROR
export ORBITServe_GLM53_MEMORY_PROJECTION="$folder/projection.json"
unset PYTHONOPTIMIZE ASTERMIND_SYSPRISM_REPLAY
if [[ -n "${SYSPRISM_EXPERT_DRAWS:-}${SYSPRISM_INTERVAL_LRU:-}${SYSPRISM_LRU_CHECK:-}" ]]; then
  echo "Remove custom routing/LRU overrides for the dev-only predictor." >&2
  exit 2
fi
if [[ ${1:-} == catalog ]]; then
  shift
  out=$(realpath -m "$1")
  shift
  cd "$SYSPRISM_SRC"
  export PYTHONPATH=".:$folder:$ORBITServe_VLLM030_SOURCE"
  exec "$P" -B "$folder/catalog.py" "$out" "$@"
fi
export PYTHONPATH="$root:$root/astermind/engine/compute/upstream:$ORBITServe_VLLM030_SOURCE"
exec "$P" -B -m experiments.kernel_replay.run "$@"
