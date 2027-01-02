#!/usr/bin/env bash
# Short deterministic PP1 vs PP4 regression. Use a fresh directory per run.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$(realpath -m "${1:?new output directory}")"
mkdir "$out"
export PYTHONHASHSEED=1229
unset SYSPRISM_LENGTH_PRICES SYSPRISM_EXPERT_CLASSES
run() { bash "$here/run.sh" "$@"; }
run check_shared 1
WIDTHS=1,2,3,4 EXPERT_SAMPLES=64 EXPERT_STEPS=512 LENGTH_LIMIT=4096 \
  bash "$here/variant.sh" prepare "$out" 1
echo '[[0,32,513],[50000000,16455,48],[2000000000,540,19],[4000000000,128,100]]' >"$out/mixed.json"
echo '[[0,32,2049],[0,32,2049]]' >"$out/stable.json"
pair() {
  local pp="$1" name="$2" mode
  for mode in native burst; do
    (
      args=()
      if [[ $mode == burst ]]; then
        args+=(--interior-step --residency frontier)
        if [[ $pp == 1 ]]; then
          export SYSPRISM_LENGTH_PRICES="$out/p1.lut" SYSPRISM_EXPERT_CLASSES="$out/p1.classes"
          args+=(--local-single --catalog "$out/p1.cat")
        fi
      fi
      if [[ $name == stable ]]; then args+=(--no-trace); fi
      run fast_mode --private-trace "$out/$name-$pp-$mode" --pp "$pp" --scheduler "$mode" \
        --workload "$out/$name.json" --prefix-caching --delivery first_then_rest --summary --max-span 64 "${args[@]}"
    )
  done
  "${PYTHON:-python3}" "$here/compare_tp8.py" "$out/$name-$pp-native" "$out/$name-$pp-burst"
}
pair 1 mixed
pair 4 mixed
pair 1 stable
