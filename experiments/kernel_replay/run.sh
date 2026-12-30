#!/usr/bin/env bash
# Run from any directory under WSL. All generated records use an explicit prefix.
set -euo pipefail
folder="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$folder/../.." && pwd)"
export SYSPRISM_SRC="${SYSPRISM_SRC:-/root/uni3dev_5a4509d/new}"
export ORBITServe_VLLM030_SOURCE="${ORBITServe_VLLM030_SOURCE:-/root/orbitserve-vllm030-source}"
P="${PYTHON:-/root/fast_roofline_1224/replayenv/bin/python}"
P="$(command -v "$P")"
test -d "$ORBITServe_VLLM030_SOURCE/vllm"
test -d "$SYSPRISM_SRC/src"
export ORBITServe_VLLM030_PYTHON="$P"
export MIDLAYER_VLLM030_SOURCE="$ORBITServe_VLLM030_SOURCE" MIDLAYER_VLLM030_PYTHON="${SYSPRISM_VLLM_WHEEL_PYTHON:-/root/.orbitserve-viz-20261120/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS='' VLLM_NO_USAGE_STATS=1 VLLM_LOGGING_LEVEL=ERROR
export ORBITServe_GLM53_MEMORY_PROJECTION="$folder/projection.json"
unset PYTHONOPTIMIZE
if [[ ${1:-} == check_bank || ${1:-} == probe_shapes || ${1:-} == paired_shapes || ${1:-} == check_shared || ${1:-} == matrix || ${1:-} == probe_v4 || ${1:-} == audit_decode || ${1:-} == review_cases || ${1:-} == bench_attention || ${1:-} == bench_decode || ${1:-} == validate_bindings || ${1:-} == check_boundaries || ${1:-} == length_prices ]]; then
  script="$1"
  shift
  cd "$SYSPRISM_SRC"
  export PYTHONPATH=".:$folder:$ORBITServe_VLLM030_SOURCE"
  exec "$P" -B "$folder/$script.py" "$@"
fi
if [[ ${1:-} == changed ]]; then
  folder_in="$(realpath "$2")"
  report="$(realpath "$3")"
  cd "$SYSPRISM_SRC"
  export PYTHONPATH=".:$folder:$ORBITServe_VLLM030_SOURCE"
  unset SYSPRISM_EXPERT_DRAWS SYSPRISM_INTERVAL_LRU
  exec "$P" -B "$folder/changed.py" "$folder_in" "$report"
fi
if [[ ${1:-} == recheck || ${1:-} == lru-check ]]; then
  op=$1
  shift
  if [[ $op == recheck ]]; then
    inp="$(realpath "$1")"
    catfile="$(realpath "$2")"
    shift 2
    set -- "$inp" "$catfile" "$@"
    script=recheck
  else
    export SYSPRISM_LRU_CHECK=1
    script=lru_check
  fi
  cd "$SYSPRISM_SRC"
  export PYTHONPATH=".:$folder:$ORBITServe_VLLM030_SOURCE"
  exec "$P" -B "$folder/$script.py" "$@"
fi
if [[ ${1:-} == trace-check ]]; then
  shift
  pp="$1"
  shift
  inputs=()
  for prefix in "$@"; do inputs+=("$(realpath -m "$prefix")"); done
  cd "$SYSPRISM_SRC"
  export PYTHONPATH=".:$folder:$ORBITServe_VLLM030_SOURCE"
  unset SYSPRISM_INTERVAL_LRU SYSPRISM_EXPERT_DRAWS
  exec "$P" -B "$folder/trace_check.py" --pp "$pp" "${inputs[@]}"
fi
if [[ ${1:-} == verify-fixed || ${1:-} == tiles || ${1:-} == catalog || ${1:-} == sweep ]]; then
  script=validate
  [[ $1 == tiles ]] && script=tiles
  [[ $1 == catalog ]] && script=catalog
  [[ $1 == sweep ]] && script=sweep
  shift
  if [[ $script == catalog || $script == sweep ]]; then
    outfile="$(realpath -m "$1")"
    shift
    set -- "$outfile" "$@"
  fi
  cd "$SYSPRISM_SRC"
  export PYTHONPATH=".:$folder:$ORBITServe_VLLM030_SOURCE"
  exec "$P" -B "$folder/$script.py" "$@"
fi
export PYTHONPATH="$root:$root/astermind/engine/compute/upstream:$ORBITServe_VLLM030_SOURCE"
if [[ ${1:-} == experts ]]; then
  shift
  input="$(realpath "$1")"
  output="$(realpath -m "$2")"
  shift 2
  cd "$SYSPRISM_SRC"
  export PYTHONPATH=".:$folder:$ORBITServe_VLLM030_SOURCE"
  exec "$P" -B "$folder/expert_profiles.py" "$input" "$output" "$@"
fi
if [[ ${1:-} != fast_mode ]]; then
  echo "Use run.sh fast_mode OUTPUT [--config SCENARIO] for Decode replay" >&2
  exit 2
fi
shift
if [[ ${1:-} == --private-trace ]]; then
  shift
  exec "$P" -B -m experiments.kernel_replay.run "$@"
fi
exec "$P" -B -m experiments.kernel_replay.parallel_run "$@"
