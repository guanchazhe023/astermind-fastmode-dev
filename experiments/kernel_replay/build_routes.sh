#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/route.so}"
include=()
lib=(-lcrypto)
if [[ -n "${OPENSSL_INCLUDE:-}" ]]; then
  include+=("-I$OPENSSL_INCLUDE" "-I$OPENSSL_INCLUDE/$(gcc -dumpmachine)")
  lib=(-l:libcrypto.so.3)
fi
tmp="$(mktemp "$out.XXXXXX")"
trap 'rm -f -- "$tmp"' EXIT
"${CXX:-g++}" -O3 -Wall -Wextra -std=c++17 -fPIC -shared "${include[@]}" "$here/route.cc" "${lib[@]}" -o "$tmp"
mv -- "$tmp" "$out"
