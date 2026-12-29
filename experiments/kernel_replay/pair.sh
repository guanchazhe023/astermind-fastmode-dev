#!/usr/bin/env bash
# Reproduce the 12-step full-depth versus online replay from one directory.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$(realpath -m "${1:?supply a new output directory}")"
if [[ -e $out ]]; then echo "Output directory already exists: $out" >&2; exit 1; fi
mkdir -p "$out"
unset SYSPRISM_INTERVAL_LRU SYSPRISM_EXPERT_DRAWS SYSPRISM_LRU_CHECK
bash "$here/run.sh" fast_mode --private-trace --expert-scope stage --reference "$out/reference" --fresh-wire --repeat >"$out/reference.log" 2>&1 || { tail -20 "$out/reference.log"; exit 1; }
bash "$here/run.sh" fast_mode --private-trace --expert-scope stage "$out/online" --scheduler burst >"$out/online.log" 2>&1 || { tail -20 "$out/online.log"; exit 1; }
echo '{"cases":["reference","online"],"pairs":[["reference","online"]]}' > "$out/manifest.json"
python3 "$here/review.py" "$out" "$out/manifest.json" "$out"
