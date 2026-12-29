#!/usr/bin/env bash
# Positive control, not a general workload estimate. First prompt is priced online.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="${PYTHON:-python3}"
dir="$(realpath -m "$1")"
mkdir -p "$dir"
pp="$2"
p="$dir/p$pp"
run(){ bash "$here/run.sh" "$@"; }
run catalog "$p.cat" --project --pp "$pp" --widths 1 >"$p.catalog-log"
for tag in native burst lean counts;do
    opts=(--scheduler burst)
    case $tag in
    native) opts=(--scheduler native);;
    lean) opts+=(--no-trace);;
    counts) opts+=(--no-trace --count-outputs);;
    esac
    run fast_mode --private-trace "$p-$tag" --pp "$pp" --workload "$here/workloads/stable.json" \
      --summary --catalog "$p.cat" --delivery first_then_rest "${opts[@]}"
done
PYTHONPATH="$here/../.." "$python" - "$p" <<'PY'
from experiments.kernel_replay.review import profile,compare,price_digest
from pathlib import Path
import json,sys
p=Path(sys.argv[1])
result={tag:profile(str(p)+"-"+tag)[0] for tag in ("native","burst")}
result["check"]=compare(str(p)+"-native",str(p)+"-burst")
for tag in ("lean","counts"):
    result[tag]=price_digest(p.parent, p.name+"-native",p.name+"-"+tag)
with open(str(p)+".summary","x") as out:
    json.dump(result,out,indent=2)
if not all(result[k]["pass"] for k in ("check","lean","counts")):
    raise SystemExit("inconsistent summary")
PY
