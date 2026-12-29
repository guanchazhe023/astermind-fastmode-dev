#!/usr/bin/env bash
# Explicit artifacts. Run in a dedicated directory with both native libraries set.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
python="${PYTHON:-python3}"
dir="$(realpath -m "$1")"
mkdir -p "$dir"
: "${SYSPRISM_EXPERT_DRAWS:?point to the compiled route library}"
: "${SYSPRISM_INTERVAL_LRU:?point to the compiled LRU library}"
case "$2" in
2) blocks=109941 ;;
4) blocks=286195 ;;
*) echo "expected PP2 or PP4" >&2; exit 2 ;;
esac
pp="$2"
p="$dir/p$pp"
run() { bash "$here/run.sh" "$@"; }
run check_boundaries >"$p.guards" 2>&1
"$python" "$here/validation_set.py" "$pp" >"$p.cases"
run catalog "$p.cat" --pp "$pp" --project --widths all >"$p.build"
run experts "$p.cat" "$p.classes" --pp "$pp" --samples 8192 >"$p.fit"
run bench_decode "$p.cat" "$pp" --n 512 >"$p.unseeded"
run bench_decode "$p.cat" "$pp" --n 512 --experts "$p.classes" >"$p.seeded"
run matrix "8_$pp" --blocks "$blocks" --catalog "$p.cat" --experts "$p.classes" --cases "$p.cases" >"$p.paired"
run validate_bindings 8 "$pp" --blocks "$blocks" --catalog "$p.cat" --experts "$p.classes" --widths all --n 20 >"$p.kernels"
