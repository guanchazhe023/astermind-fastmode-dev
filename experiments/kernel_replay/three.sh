#!/usr/bin/env bash
# Strict native scheduler, no whole-batch reuse. Require explicit offline coverage.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tp=${1:?Expected TP PP output-prefix}; pp=${2:?Expected PP}; out=${3:?Expected new output prefix}
shift 3
table="${GLM53_CATALOG_DIR:-$here/../../catalog}/t$tp-p$pp.json"
if [[ ! -s "$table" ]]; then
  echo "Missing $table. Build the deployment-specific catalog first." >&2
  exit 2
fi
for arg in "$@"; do
  case "$arg" in --tp|--pp|--tp=*|--pp=*|--catalog*|--scheduler*) echo "Use the positional TP and PP. This entry pins the catalog and scheduler." >&2;exit 2;; esac
done
exec bash "$here/run.sh" ordered "$out" --tp "$tp" --pp "$pp" --scheduler native --catalog "$table" "$@"
