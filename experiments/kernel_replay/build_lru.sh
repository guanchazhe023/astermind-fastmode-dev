#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/interval_lru.so}"
temp="$(mktemp "$out.XXXXXX")"
trap 'rm -f -- "$temp"' EXIT
"${CXX:-g++}" -O3 -Wall -Wextra -std=c++17 -fPIC -shared "$here/interval_lru.cc" -o "$temp"
mv -- "$temp" "$out"
