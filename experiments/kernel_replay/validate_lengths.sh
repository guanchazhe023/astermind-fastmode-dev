#!/usr/bin/env bash
# After validate_summary.sh. Keep its identical case, output contract and catalog.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="${PYTHON:-python3}"
dir="$(realpath "$1")"
pp="$2"
p="$dir/p$pp"
run(){ bash "$here/run.sh" "$@"; }
run length_prices "$p.cat" "$p.lut" --limit 65536 >"$p.lengths"
for i in 1 2 3;do
    for mode in off on;do
        if [[ $mode == on ]];then export SYSPRISM_LENGTH_PRICES="$p.lut";else unset SYSPRISM_LENGTH_PRICES;fi
        run fast_mode --private-trace "$p-$mode-$i" --pp "$pp" --workload "$here/workloads/stable.json" --summary \
            --catalog "$p.cat" --delivery first_then_rest --scheduler burst --no-trace --count-outputs
    done
done
PYTHONPATH="$here/../.." "$python" - "$p" <<'PY'
from experiments.kernel_replay.review import price_digest
from pathlib import Path
import json,sys
p=Path(sys.argv[1])
data={}
for i in range(1,4):
    for mode in ("off","on"):
        name=f"{p.name}-{mode}-{i}"
        v=price_digest(p.parent,p.name+"-native",name)
        worker=json.loads((p.parent/(name+".worker")).read_bytes())
        if ("length_prices" in worker["catalog"])!=(mode=="on") or not v["pass"]:
            raise ValueError("counterfactual or prices changed")
        data[name]=v
with open(str(p)+".lookup","x") as out:
    json.dump(data,out,indent=2)
PY
