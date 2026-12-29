#!/usr/bin/env bash
# Run the actual Jiateng timeline and compare all request and communication receipts.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
dir="$(realpath -m "$1")"
mkdir -p "$dir"
python="${PYTHON:-python3}"
shift
for item in "$@";do
 case $item in
 ep32) options="--tp 1 --dp 32";;
 tp8dp4) options="--tp 8 --dp 4";;
 tp1pp8) options="--tp 1 --pp 8 --dp 1";;
 tp16pp2) options="--tp 16 --pp 2 --dp 1";;
 pd16) options="--pd --tp 1 --dp 16 --stagger";;
 pd4tp8) options="--pd --tp 8 --dp 4 --stagger";;
 ep8) options="--tp 1 --dp 8";;
 tp4dp2) options="--tp 4 --dp 2";;
 pd2) options="--pd";;
 pd-late) options="--pd --stagger";;
 pd4) options="--pd --tp 4 --dp 4";;
 tp8) options="--tp 8 --dp 1";;
 pd4-late) options="--tp 4 --dp 4 --pd --stagger";;
 tp8pp2) options="--tp 8 --dp 1 --pp 2";;
 tp8pp4) options="--tp 8 --dp 1 --pp 4";;
 tp16) options="--tp 16 --dp 1";;
 pp8) options="--tp 2 --pp 8 --dp 1";;
 ep16) options="--tp 1 --dp 16";;
 pd8) options="--pd --tp 1 --dp 8";;
 pd1) options="--pd --tp 16 --dp 1";;
 capacity|link)
  bash "$here/run.sh" fast_mode "$dir/$item.json" --pd --fault "$item"
  "$python" "$here/review_parallel.py" "$dir/$item.json" >"$dir/$item.check"
  continue;;
 *) echo "unknown case $item" >&2; exit 2;;
 esac
 for mode in project full;do
  flags=(--expert-scope stage)
  if [[ $mode == full ]]; then flags+=(--reference); fi
  bash "$here/run.sh" fast_mode "$dir/$item-$mode.json" $options "${flags[@]}" --decode-tokens 5
 done
 "$python" "$here/review_parallel.py" "$dir/$item-project.json" --full "$dir/$item-full.json" >"$dir/$item.pair"
done
