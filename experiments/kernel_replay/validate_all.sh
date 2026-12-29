#!/usr/bin/env bash
# Long differential suite. Fresh output directory, local storage recommended.
set -euo pipefail
export PYTHONHASHSEED=1229
here="$(cd "$(dirname "$0")" && pwd)"
cd_from="$PWD"
dest="$(realpath -m "${1:?new verification directory}")"
python="${PYTHON:-python3}"
mkdir "$dest"
cd "$here"/../..
export PYTHON="$(command -v "$python")"
unset ASTERMIND_PARALLEL SYSPRISM_CATALOG SYSPRISM_SINGLE_PROMPTS SYSPRISM_EXPERT_CLASSES \
      SYSPRISM_LEARN_DIR SYSPRISM_EXTRA_DIR SYSPRISM_LENGTH_PRICES
: "${SYSPRISM_EXPERT_DRAWS:?absolute path to native expert sampler}"
: "${SYSPRISM_INTERVAL_LRU:?absolute path to compiled interval cache}"
mkdir "$dest"/{checks,windows,timing,packed,narrow}
bash "$here/run.sh" check_boundaries -v > "$dest/checks/boundaries.log" 2>&1
"$PYTHON" -m unittest -v experiments.kernel_replay.test_replay tests.unit.runtime.test_fast_relay \
   > "$dest/checks/unit.log" 2>&1
for mode in tp ep;do bash "$here/validate_layouts.sh" "$dest/$mode" "$mode";done
for layout in 1_8 2_4 4_2 8_2 16_1;do
    bash "$here/run.sh" matrix "$layout" --cases "$here/workloads/packed.json" > "$dest/packed/$layout.jsonl"
    [[ $layout == 8_2 ]] && continue
    IFS=_ read -r tp pp <<< "$layout"
    p="$dest/narrow/t$tp"
    widths=1,2,4,8,16,32,64
    bash "$here/run.sh" catalog "$p.cat" --tp "$tp" --pp "$pp" --blocks 109941 --project \
        --widths "$widths" >"$p.build"
    bash "$here/run.sh" matrix "$layout" --catalog "$p.cat" --cases "$here/workloads/narrow.json" >"$p.jsonl"
done
bash "$here/validate_live.sh" "$dest/live" tp8 tp16 tp8pp2 tp8pp4 pp8 tp4dp2 ep8 ep16 \
    tp1pp8 tp16pp2 tp8dp4 ep32 pd16 pd4tp8 pd1 pd2 pd4 pd8 pd-late pd4-late capacity link
for pp in 2 4;do
    bash "$here/validate_parallel.sh" "$dest/cert" "$pp"
    for d in windows timing;do
        cp "$dest/cert/p$pp".{cat,classes} "$dest/$d/"
        bash "$here/validate_window.sh" "$dest/$d" "$pp"
    done
    for area in morning night west;do
        bash "$here/validate_trace.sh" "$dest/windows" "$pp" "$area"
        "$PYTHON" "$here/validate_samples.py" "$dest/windows/p$pp-$area-native" "$dest/samples/p$pp-$area"
    done
    bash "$here/validate_summary.sh" "$dest/summary" "$pp"
    bash "$here/validate_lengths.sh" "$dest/summary" "$pp"
    for area in central east west;do
        bash "$here/validate_geo.sh" "$dest/cert" "$dest/geo" "$pp" "$area"
    done
done
"$PYTHON" "$here/verify_parallel.py" "$dest" > "$dest/verified.partial"
mv "$dest/verified.partial" "$dest/verified.json"
cd "$cd_from"
