#!/usr/bin/env bash
# One launch P, then 512 Decode steps. All three modes keep the same network.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dir="$(realpath "$1")"
out="$(realpath -m "$2")"
pp="${3:?PP2 or PP4}"
[[ $pp == 2 || $pp == 4 ]] || exit 2
mkdir -p "$out"
b="$dir/p$pp"
export SYSPRISM_LENGTH_PRICES="$b.lut" SYSPRISM_EXPERT_CLASSES="$b.classes"
if (( $# < 4 )); then set -- "$@" arrivals 1 16 64; fi
for w in "${@:4}"; do
    f="$here/workloads/arrivals.json"
    if [[ $w != arrivals ]]; then
        [[ $w =~ ^[1-9][0-9]?$ && $w -le 64 ]] || exit 2
        f="$out/p$pp-$w.workload"
        "${PYTHON:-python3}" -c 'import json,sys;print(json.dumps([[0,32,513]]*int(sys.argv[1])))' "$w" >"$f"
    fi
    for mode in burst old native; do
        unset SYSPRISM_DISABLE_BULK SYSPRISM_DISABLE_BANK
        flags=(--scheduler burst --residency frontier --interior-step --local-single)
        if [[ $mode != burst ]]; then export SYSPRISM_DISABLE_BULK=1 SYSPRISM_DISABLE_BANK=1; fi
        if [[ $mode == old ]]; then flags+=(--max-span 32); fi
        if [[ $mode == native ]]; then flags=(--scheduler native --residency native); fi
        prefix="$out/p$pp-$w-$mode"
        bash "$here/run.sh" fast_mode --private-trace "$prefix" --pp "$pp" --cells 1 --prefix-caching \
          --delivery first_then_rest --summary --no-trace --workload "$f" --catalog "$b.cat" "${flags[@]}"
    done
    "${PYTHON:-python3}" -B "$here/review_bulk.py" "$out/p$pp-$w" > "$out/p$pp-$w.checked"
done
