#!/usr/bin/env bash
# Each trace preserves the supplied arrival times, sizes and session IDs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="${PYTHON:-python3}"
folder="$(realpath "$1")"
pp="$2"
name="$3"
p="$folder/p$pp"
infile="$here/workloads/$name.json"
test -s "$p.cat" && test -s "$p.classes"
export SYSPRISM_EXPERT_CLASSES="$p.classes"
for sched in native burst;do
    mode=check
    if [[ $sched == burst ]];then mode=frontier;fi
    bash "$here/run.sh" fast_mode --private-trace --expert-scope stage "$p-$name-$sched" --pp "$pp" --workload "$infile" \
      --prefix-caching --residency "$mode" --delivery first_then_rest --catalog "$p.cat" --scheduler "$sched"
done
PYTHONPATH="$here/../.." "$python" - "$p-$name" <<'PY'
from experiments.kernel_replay.review import profile,compare
import json,sys
p=sys.argv[1]
data={tag:profile(p+"-"+tag)[0] for tag in ("native","burst")}
data["check"]=compare(p+"-native",p+"-burst")
with open(p+".trace","x") as out:
    json.dump(data,out,indent=2)
if not data["check"]["pass"]:
    raise SystemExit("trace mismatch")
PY
