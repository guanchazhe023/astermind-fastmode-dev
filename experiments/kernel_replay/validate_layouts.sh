#!/usr/bin/env bash
# All TP x PP combinations considered by the pinned FP8 model, or selected EP groups.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
dir="$(realpath -m "$1")"
mkdir -p "$dir"
python="${PYTHON:-python3}"
case "$2" in
tp) layouts=()
    for t in 1 2 4 8 16;do
      for p in $(seq 1 21);do layouts+=("${t}_${p}");done
    done;;
ep) layouts=(1_1_8_8 4_1_2_8 2_1_4_8 8_1_2_16 4_1_4_16 2_1_8_16 1_1_16_16 8_1_4_32 1_1_32_32 2_1_16_32 4_1_8_32 16_1_2_32);;
*) echo "expected tp or ep" >&2; exit 2;;
esac
errors=0
for layout in "${layouts[@]}";do
 prefix="$dir/$layout"
 if [[ -e "$prefix.jsonl" ]];then echo "Use an empty output directory" >&2;exit 2;fi
 if [[ $2 == ep ]];then
   IFS=_ read -r tp pp dp ep <<< "$layout"
   "$python" "$here/ep_cases.py" "$dp" >"$prefix.cases"
   inputs="$prefix.cases"
 else
   inputs="$here/workloads/layers.json"
 fi
 if ! bash "$here/run.sh" matrix "$layout" --cases "$inputs" >"$prefix.part" 2>"$prefix.err";then
   if [[ $(wc -l <"$prefix.part") != 1 ]] || ! grep -q 'available_kv_bytes cannot be negative or zero' "$prefix.part";then
     echo "failed $layout" >&2
     errors=$((errors+1))
   fi
 fi
 mv "$prefix.part" "$prefix.jsonl"
done
test "$errors" = 0
