#!/usr/bin/env bash
# Only Decode has a prebuilt catalog.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dir="$(realpath -m "$1")"
python="${PYTHON:-python3}"
pp="$2"
p="$dir/p$pp"
test -s "$p.cat" && test -s "$p.classes"
run() { bash "$here/run.sh" "$@"; }
opts=(--pp "$pp" --workload "$here/workloads/arrivals.json")
run fast_mode --private-trace --expert-scope stage --reference "$p-full" "${opts[@]}" --scheduler native
run fast_mode --private-trace --expert-scope stage "$p-online" "${opts[@]}" --scheduler native
export SYSPRISM_EXPERT_CLASSES="$p.classes"
for sched in native burst;do
    run fast_mode --private-trace --expert-scope stage "$p-$sched" "${opts[@]}" --catalog "$p.cat" --scheduler "$sched"
    run fast_mode --private-trace --expert-scope stage "$p-stable-$sched" --pp "$pp" --workload "$here/workloads/stable.json" \
      --scheduler "$sched" --catalog "$p.cat" --delivery first_then_rest
done
PYTHONPATH="$here/../.." "$python" - "$p" <<'PY'
from experiments.kernel_replay.review import profile, compare
import json,sys
p=sys.argv[1]
names=("full","online","native","burst","stable-native","stable-burst")
data={tag:profile(p+"-"+tag)[0] for tag in names}
data["checks"]={tag:compare(p+"-full",p+"-"+tag) for tag in names[1:4]}
data["checks"]["long"]=compare(p+"-stable-native",p+"-stable-burst")
with open(p+".window","x") as out:
    json.dump(data,out,indent=2)
if not all(v["pass"] for v in data["checks"].values()):
    raise SystemExit("window mismatch")
PY
