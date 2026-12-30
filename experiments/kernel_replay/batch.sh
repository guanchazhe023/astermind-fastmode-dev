#!/usr/bin/env bash
# Ordered replay shares one expert sample per batch. Override with --expert-scope stage.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tp=${1:?Expected TP PP output-prefix}; pp=${2:?Expected PP}; out=${3:?Expected new output prefix}
shift 3
table="${GLM53_CATALOG_DIR:-$here/../../catalog}/t$tp-p$pp.json"
[[ -s "$table" ]] || { echo "missing $table" >&2; exit 2; }
for arg in "$@"; do
  case "$arg" in --tp|--pp|--tp=*|--pp=*|--catalog*) echo "Use positional TP and PP" >&2; exit 2;; esac
done
exec bash "$here/run.sh" ordered "$out" --tp "$tp" --pp "$pp" --catalog "$table" \
  --scheduler burst "$@"
