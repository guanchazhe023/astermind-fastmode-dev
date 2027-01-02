#!/usr/bin/env bash
# Only Decode uses persistent tables. Build in a separate directory per layout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mode="${1:?prepare, replay or scene}"
dir="$(realpath -m "${2:?table directory}")"
pp="${3:?PP1, PP2 or PP4}"
[[ $pp == 1 || $pp == 2 || $pp == 4 ]] || exit 2
export PYTHONHASHSEED=1229
base="$dir/p$pp"
run() { bash "$here/run.sh" "$@"; }
case "$mode" in
  prepare)
    mkdir -p "$dir"
    # Keep existing PP2/4 catalog signatures. The pinned TP8 pool uses 16-token pages.
    geometry=()
    if [[ $pp == 1 ]]; then
      if [[ -n ${4:-} ]]; then
        run fast_mode --private-trace "$base.blocks" --pp 1 --config "$4" --prefix-caching --probe-pool
        geometry=(--blocks "$(cat "$base.blocks")")
      else
        geometry=(--blocks "${BLOCKS:-26255}")
      fi
    fi
    run catalog "$base.cat" --project --pp "$pp" "${geometry[@]}" --widths "${WIDTHS:-all}"
    run experts "$base.cat" "$base.classes" --pp "$pp" "${geometry[@]}" --samples "${EXPERT_SAMPLES:-8192}" --steps "${EXPERT_STEPS:-2048}"
    run length_prices "$base.cat" "$base.lut" --limit "${LENGTH_LIMIT:-65536}"
    ;;
  replay|scene)
    target="$(realpath -m "${4:?new output prefix}")"
    scope="${7:-batch}"
    if [[ $mode == scene ]]; then
      [[ $pp == 1 ]] || { echo "scene requires PP1" >&2; exit 2; }
      source_args=(--config "${5:?SimulationConfig JSON}")
    else
      region="${5:-east}"
      window="${6:-5-12}"
      case "$region" in east|central|west) ;; *) exit 2;; esac
      case "$window" in 5-12|30-60) ;; *) exit 2;; esac
      source_args=(--cells "${CELLS:-$((32/pp))}" --horizon-seconds 7200 --workload "$here/workloads/geo/$region-$window.json")
    fi
    mkdir -p "$(dirname "$target")"
    export SYSPRISM_LENGTH_PRICES="$base.lut" SYSPRISM_EXPERT_CLASSES="$base.classes"
    run fast_mode --private-trace "$target" --pp "$pp" "${source_args[@]}" --prefix-caching \
      --delivery first_then_rest --summary --no-trace --catalog "$base.cat" \
      --scheduler burst --residency frontier --expert-scope "$scope" --local-single --interior-step --max-span "${MAX_SPAN:-64}"
    ;;
  *) echo 'expected prepare, replay or scene' >&2; exit 2;;
esac
