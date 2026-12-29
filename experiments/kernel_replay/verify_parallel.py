"""Recheck persisted paired receipts. Missing groups are failures."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from review_parallel import audit, paired, require
from review import compare, price_digest, profile


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as f:
        return list(map(json.loads, f))


def validate_matrix_inputs(path, batch):
    """Reproduce the inputs from source, not from the result directory."""
    group = path.parent.name
    folder = Path(__file__).with_name("workloads")
    blocks = 109941
    dp = ep = 1
    if group in ("tp", "packed"):
        tp, pp = map(int, path.stem.split("_"))
        cases = read(folder / ("layers.json" if group == "tp" else "packed.json"))
    elif group == "narrow":
        tp = int(path.stem[1:])
        pp = {1: 8, 2: 4, 4: 2, 16: 1}[tp]
        cases = read(folder / "narrow.json")
    elif group == "ep":
        from ep_cases import cases as distributed

        tp, pp, dp, ep = map(int, path.stem.split("_"))
        cases = list(distributed(dp))
    elif group == "cert":
        from validation_set import samples as planned

        tp, pp = 8, int(path.stem[1:])
        blocks = 286195 if pp == 4 else blocks
        cases = list(planned(pp))
    else:
        return
    expected = dict(tp=tp, pp=pp, dp=dp, ep=ep, block_size=16, block_count=blocks)
    for m, (seq, items) in zip(batch, cases, strict=True):
        require(m["layout"] == expected and m["seq"] == seq and m["rows"] == items, (path, seq))


def check_matrix(files):
    rejects = []
    valid = []
    for path, n in files:
        batch = rows(path)
        if len(batch) == 1 and "available_kv_bytes cannot be negative or zero" in batch[0].get("error", ""):
            require(batch[0].get("name") == path.stem, path)
            rejects.append(path.stem)
            continue
        require(len(batch) == n, (path, len(batch), n))
        validate_matrix_inputs(path, batch)
        for x in batch:
            require(
                x["ok"]
                and x["rank_order"]
                and x["traffic_match"]
                and x["full_ps"] > 0
                and x["transfers"] > 0
                and x["full_calls"] > 0,
                (path, x.get("seq")),
            )
            error = x["trial"]["device_ps"] - x["full_ps"]
            require(error == x["delta_ps"] and abs(error) <= 1, (path, x["seq"], error))
            valid.append(x)
    require(valid, "no valid pairs")
    kinds = Counter(x["trial"]["kind"] for x in valid)
    totals = {}
    for k, n in kinds.items():
        subset = [x for x in valid if x["trial"]["kind"] == k]
        full = [x["full_s"] for x in subset]
        trial = [x["trial"]["inside"] for x in subset]
        totals[k] = dict(
            n=n,
            full_median_s=median(full),
            project_median_s=median(trial),
            summed_wall_ratio=sum(full) / sum(trial),
        )
    return dict(
        pairs=len(valid),
        rejected_hbm=rejects,
        max_delta_ps=max(abs(x["delta_ps"]) for x in valid),
        cases=totals,
    )


def layouts(root):
    tp = check_matrix([(root / "tp" / f"{t}_{p}.jsonl", 6) for t in (1, 2, 4, 8, 16) for p in range(1, 22)])
    ep = check_matrix(
        [
            (root / "ep" / f"{t}_1_{d}_{t * d}.jsonl", 13)
            for t, d in (
                (1, 8),
                (2, 4),
                (4, 2),
                (1, 16),
                (2, 8),
                (4, 4),
                (8, 2),
                (1, 32),
                (2, 16),
                (4, 8),
                (8, 4),
                (16, 2),
            )
        ]
    )
    require(
        not ep["rejected_hbm"]
        and set(tp["rejected_hbm"]) == {"1_1", "1_2", "1_3", "1_4", "1_5", "1_6", "2_1", "2_2", "4_1"},
        "unexpected HBM rejection count",
    )
    extra = check_matrix(
        [(root / "packed" / f"{t}_{p}.jsonl", 9) for t, p in ((1, 8), (2, 4), (4, 2), (8, 2), (16, 1))]
        + [(root / "narrow" / f"t{t}.jsonl", 13) for t in (1, 2, 4, 16)]
    )
    require(extra["pairs"] == 97, "missing cross-layout fragment")
    return dict(tp=tp, ep=ep, extra=extra)


def live(root):
    folder = root / "live"
    result = {}
    for name in (
        "tp8",
        "tp16",
        "tp8pp2",
        "tp8pp4",
        "pp8",
        "tp4dp2",
        "ep8",
        "ep16",
        "pd1",
        "pd2",
        "pd4",
        "pd8",
        "pd-late",
        "pd4-late",
        "tp1pp8",
        "tp16pp2",
        "tp8dp4",
        "ep32",
        "pd16",
        "pd4tp8",
    ):
        full, trial = [read(folder / f"{name}-{tag}.json") for tag in ("full", "project")]
        for data in (full, trial):
            for c in data["cells"].values():
                require(all(c["shared_fabric"]) and all(c["shared_isl"]), name)
            require(data["communication"]["rate_allocations"] > 0, name)
        result[name] = paired(full, trial)
        require(
            all(v["status"] == "completed" for v in trial["requests"].values()), (name, "dropped requests")
        )
        if name.startswith("pd"):
            cell = trial["cells"]["cellA"]
            shape = cell["runtime"]["layout"]
            tp, dp = shape["tp"], shape["dp"]
            prompts = {
                r["id"]: r["input_tokens"] for r in trial["config"]["requests"] if r["output_tokens"] > 1
            }
            require(set(cell["handoffs"]) == set(prompts), (name, "missing or extra migration"))
            for rid, record in cell["handoffs"].items():
                src, dst = record["source_dp"], record["destination_dp"]
                require(0 <= src < dp and 0 <= dst < dp, (name, rid, "ownership"))
                require(len(record["partitions"]) == tp and not record["failures"], (name, rid, "fragments"))
                for lane, part in enumerate(record["partitions"]):
                    require(
                        part["source"] == f"satA-gpu-{src * tp + lane}"
                        and part["target"] == f"satB-gpu-{dst * tp + lane}"
                        and part["bytes"] > 0,
                        (name, rid, lane, "wrong endpoint"),
                    )
        if name in ("pd-late", "pd4-late", "pd16", "pd4tp8"):
            require(
                "late" in trial["requests"]
                and any(a != b for a, b in result[name]["project"]["owner_pairs"]),
                name,
            )
    for name in ("capacity", "link"):
        d = read(folder / (name + ".json"))
        result[name] = audit(d)
        failed = sorted(k for k, v in d["requests"].items() if v["status"] != "completed")
        require(failed == (["r0", "r2"] if name == "link" else []), name)
    return result


def cert(root):
    folder = root / "cert"
    results = {}
    for pp in (2, 4):
        name = f"p{pp}"
        raw = check_matrix([(folder / (name + ".paired"), 209)])
        requests = rows(folder / (name + ".kernels"))
        require([v["width"] for v in requests] == list(range(1, 65)), name)
        require(all(r["max_ps"] <= 1 and r["cases"] == 20 for r in requests), name)
        raw.update(
            kernel_cases=sum(r["cases"] for r in requests), kernel_max_ps=max(r["max_ps"] for r in requests)
        )
        for table in ("unseeded", "seeded"):
            measurements = rows(folder / f"{name}.{table}")
            require(
                [m["width"] for m in measurements] == [1, 2, 4, 8, 16, 32, 64]
                and all(m["n"] == 512 for m in measurements),
                name,
            )
            raw[table] = {m["width"]: m["trial"] for m in measurements}
        results[name] = raw
    return results


def window(root):
    summaries = {}
    for pp in (2, 4):
        p = root / "windows" / f"p{pp}"
        for spec in ("", "-stable", "-morning", "-night", "-west"):
            prefix = str(p) + spec + "-"
            ref = "native" if spec else "full"
            group = {}
            for tag in ("native", "burst") if spec else ("full", "online", "native", "burst"):
                if tag != ref:
                    detail = compare(prefix + ref, prefix + tag)
                    require(detail["pass"] and detail["max_device_ps"] == 0, (prefix, tag, detail))
                group[tag] = profile(prefix + tag)[0]
            summaries[p.name + spec] = group
    return summaries


def summaries(root):
    folder = root / "summary"
    reports = {}
    for pp in (2, 4):
        name = f"p{pp}"
        reference = name + "-native"
        check = compare(folder / reference, folder / (name + "-burst"))
        require(check["pass"] and check["steps"] == 8192, name)
        result = {}
        for tag in ("lean", "counts", *(f"{mode}-{n}" for n in (1, 2, 3) for mode in ("off", "on"))):
            key = name + "-" + tag
            v = price_digest(folder, reference, key)
            require(v["pass"] and v["n"] == 8192, (key, v))
            meta = read(folder / (key + ".worker"))["catalog"]
            require(("length_prices" in meta) == tag.startswith("on-"), tag)
            result[tag] = v["us_batch"]
        for mode in ("off", "on"):
            result[mode + "_median"] = median(result[mode + "-" + str(i)] for i in (1, 2, 3))
        reports[name] = result
    return reports


def samples(root):
    from validate_samples import select

    stats = {}
    for pp in (2, 4):
        for area in ("morning", "night", "west"):
            key = f"p{pp}-{area}"
            source = rows(root / "windows" / f"{key}-native.rows")
            data = select(source)
            path = root / "samples" / key / "pairs.jsonl"
            report = check_matrix([(path, len(data))])
            parts = Counter()
            for a, b in zip(data, rows(path), strict=True):
                require(a["seq"] == b["seq"] and a["rows"] == b["rows"], key)
                require(abs(a["device_ps"] - b["full_ps"]) <= 1, key)
                phases = {r[0] for r in a["rows"]}
                parts["mixed" if len(phases) > 1 else phases.pop()] += 1
            stats[key] = dict(total=len(source), phases=parts, max_ps=report["max_delta_ps"])
    return stats


def geo(root):
    import review_geo as g

    stats = {}
    for pp in (2, 4):
        for area in ("central", "east", "west"):
            key = f"p{pp}-{area}"
            prefix = str(root / "geo" / key)
            pair = g.compare(prefix)
            require(pair["ok"], key)
            stats[key] = pair
    return stats


def timing(root):
    result = {}
    for pp in (2, 4):
        prefix = str(root / "timing" / f"p{pp}") + "-"
        group = {}
        for tag in ("full", "online", "native", "burst", "stable-native", "stable-burst"):
            if tag not in ("full", "stable-native"):
                reference = "stable-native" if tag.startswith("stable") else "full"
                check = compare(prefix + reference, prefix + tag)
                require(check["pass"] and check["max_device_ps"] == 0, tag)
            group[tag] = profile(prefix + tag)[0]
        result[str(pp)] = group
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("groups", nargs="*")
    args = parser.parse_args()
    tasks = dict(
        layouts=layouts,
        live=live,
        cert=cert,
        windows=window,
        summaries=summaries,
        samples=samples,
        geo=geo,
        timing=timing,
    )
    checked = {k: tasks[k](args.root) for k in (args.groups or tasks)}
    print(json.dumps(checked, indent=2))
