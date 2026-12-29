#!/usr/bin/env bash
# Use a local filesystem for the timed experiment. Only compact receipts are saved.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="${PYTHON:-python3}"
catalogs="$(realpath "$1")"
folder="$(realpath -m "$2")"
mkdir -p "$folder"
pp="$3"
area="$4"
p="$catalogs/p$pp"
out="$folder/p$pp-$area"
if [[ ! -s "$p.lut" ]];then
 bash "$here/run.sh" length_prices "$p.cat" "$p.lut" --limit 65536 >"$p.lengths"
fi
for sched in native burst;do
    mode=native
    unset SYSPRISM_EXPERT_CLASSES SYSPRISM_LENGTH_PRICES
    if [[ $sched == burst ]];then
        mode=frontier
        export SYSPRISM_EXPERT_CLASSES="$p.classes" SYSPRISM_LENGTH_PRICES="$p.lut"
    fi
    bash "$here/run.sh" fast_mode --private-trace "$out-$sched" --pp "$pp" --cells "$((32/pp))" \
      --prefix-caching --delivery first_then_rest --summary --no-trace --horizon-seconds 7200 \
      --workload "$here/workloads/geo/$area-5-12.json" --scheduler "$sched" --residency "$mode" --catalog "$p.cat"
done
"$python" "$here/review_geo.py" "$out" >"$out.pair"
