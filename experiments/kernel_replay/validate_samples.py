"""Hold out actual scheduled rows. Price with unprojected dev at their real step IDs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess


def select(rows):
    # Every prompt-bearing batch, then first and last Decode per width.
    keep = set()
    spans = {}
    for i, r in enumerate(rows):
        if any(x[0] == "prefill" for x in r["rows"]):
            keep.add(i)
        else:
            spans.setdefault(len(r["rows"]), []).append(i)
    for ids in spans.values():
        keep.update((ids[0], ids[-1]))
    return [rows[i] for i in sorted(keep)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix", type=Path, help="native trace prefix")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    source = str(args.prefix)
    raw = [json.loads(line) for line in open(source + ".rows")]
    opts = json.loads(Path(source + ".options").read_bytes())
    pp = opts["pp"]
    worker = json.loads(Path(source + ".worker").read_bytes())
    blocks = worker["native_blocks"]
    if opts["scheduler"] != "native" or worker["mode"] != "project" or worker["native_size"] != 16:
        raise ValueError("requires the single-Cell native scheduler and project backend")
    sample = select(raw)
    path = args.output.resolve()
    path.mkdir(parents=True, exist_ok=False)
    cases = path / "cases.json"
    cases.write_text(json.dumps([[r["seq"], r["rows"]] for r in sample]))
    cmd = [
        "bash",
        str(Path(__file__).with_name("run.sh").resolve()),
        "matrix",
        f"8_{pp}",
        "--cases",
        str(cases),
        "--blocks",
        str(blocks),
        "--catalog",
        opts["catalog"],
    ]
    if worker["catalog"].get("experts"):
        classes = Path(opts["catalog"]).with_suffix(".classes")
        if json.loads(classes.read_bytes())["sha256"] != worker["catalog"]["experts"]["hash"]:
            raise ValueError("cannot locate the same expert table")
        cmd.extend(["--experts", str(classes)])
    with (path / "pairs.jsonl").open("x") as out:
        subprocess.run(cmd, check=True, stdout=out)
    deltas = []
    report = Counter()
    with open(path / "pairs.jsonl") as f:
        for r, raw_ref in zip(sample, f, strict=True):
            ref = json.loads(raw_ref)
            if not ref["ok"] or r["rows"] != ref["rows"] or r["seq"] != ref["seq"]:
                raise ValueError("invalid fixed replay")
            phases = set(x[0] for x in r["rows"])
            report["mixed" if len(phases) > 1 else phases.pop()] += 1
            deltas.append(abs(r["device_ps"] - ref["full_ps"]))
    data = dict(
        selected=report, source_batches=len(raw), max_abs_ps=max(deltas), nonzero=sum(bool(x) for x in deltas)
    )
    print(json.dumps(data))
    if max(deltas) > 1:
        raise ValueError("original instrumented device time changed")
    (path / "sample.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
