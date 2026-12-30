#!/usr/bin/env bash
# Shared entry for the two branches. Only Decode uses persistent tables.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mode="${1:?prepare or replay}"
dir="$(realpath -m "${2:?table directory}")"
pp="${3:?PP2 or PP4}"
[[ $pp == 2 || $pp == 4 ]] || exit 2
export PYTHONHASHSEED=1229
base="$dir/p$pp"
run() { bash "$here/run.sh" "$@"; }
case "$mode" in
  prepare)
    mkdir -p "$dir"
    run catalog "$base.cat" --project --pp "$pp" --widths all
    run experts "$base.cat" "$base.classes" --pp "$pp" --samples 8192 --steps "${EXPERT_STEPS:-2048}"
    run length_prices "$base.cat" "$base.lut" --limit 65536
    ;;
  replay)
    target="$(realpath -m "${4:?new output prefix}")"
    region="${5:-east}"
    window="${6:-5-12}"
    scope="${7:-batch}"
    case "$region" in east|central|west) ;; *) exit 2;; esac
    case "$window" in 5-12|30-60) ;; *) exit 2;; esac
    mkdir -p "$(dirname "$target")"
    export SYSPRISM_LENGTH_PRICES="$base.lut" SYSPRISM_EXPERT_CLASSES="$base.classes"
    run fast_mode --private-trace "$target" --pp "$pp" --cells "$((32/pp))" --prefix-caching \
      --delivery first_then_rest --summary --no-trace --horizon-seconds 7200 \
      --workload "$here/workloads/geo/$region-$window.json" --catalog "$base.cat" \
      --scheduler burst --residency frontier --expert-scope "$scope" --local-single --interior-step --max-span "${MAX_SPAN:-64}"
    ;;
  *) echo 'expected prepare or replay' >&2; exit 2;;
esac
