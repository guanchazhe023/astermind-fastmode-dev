"""Build four independent GLM-5.3 workload bundles with a shared local-hour profile."""
import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from astermind.workload import contract as K
from astermind.workload.loader import load_workload_bundle

HERE = Path(__file__).resolve().parent
GEO = HERE / "geography"
REFERENCE = HERE.parent / "main_composite_chat/bundles/chatgpt_123c_all_work_weekday"
HOURS = (8, 12, 16, 20)
SEED, LIMIT = 42, 40960
RATES = {"short": 36, "long_input": 20/3, "hidden": .4, "agent_codex": .4}
SHAPES = {"short": (256, 64), "long_input": (8192, 256), "hidden": (256, 8192)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def geography():
    split = json.loads((GEO / "region_splits.json").read_bytes())["countries"]
    profiles = defaultdict(dict)
    for row in read_csv(GEO / "profiles/work_weekday.csv"):
        profiles[row["country"]][int(row["local_hour"])] = float(row["hour_weight"])
    gateways = json.loads((REFERENCE / "gateways.json").read_bytes())
    mapping = {rid: g["gateway_id"] for g in gateways for rid in g["served_region_ids"]}
    meta = {}
    for row in read_csv(GEO / "countries.csv"):
        iso = row["iso2"]
        profile = profiles[row["country_or_region"]]
        assert set(profile) == set(range(24)) and min(profile.values()) >= 0
        default = dict(region_suffix="", share=1, utc_offset_h=row["timezone_utc_offset_h"])
        for sub in split.get(iso, [default]):
            rid = "country_" + iso.lower() + ("_" + sub["region_suffix"] if sub["region_suffix"] else "")
            meta[rid] = (iso, mapping[rid], float(sub["utc_offset_h"]),
                         float(row["bundle_country_pct"]) * sub["share"],
                         [profile[h] / sum(profile.values()) for h in range(24)])
    assert len(meta) == 145 and len(gateways) == 35 and set(mapping) == set(meta)
    return meta


def regional_weights(meta, start, seconds):
    # Integrate over local wall-clock minutes, including fractional offset zones.
    return {rid: share * sum(curve[math.floor((start/3600 + offset + (i+.5)/60) % 24)]
                             for i in range(seconds//60)) / (seconds//60)
            for rid, (_, _, offset, share, curve) in meta.items()}


def allocate(n, weights):
    exact = [n*x/sum(weights) for x in weights]
    counts = [math.floor(x) for x in exact]
    order = sorted(range(len(weights)), key=lambda i: exact[i]-counts[i], reverse=True)
    for i in order[:n-sum(counts)]:
        counts[i] += 1
    return counts


def placements(name, meta, rate_rows, *, budgets=None, seed=SEED):
    # Keep total warmup and scored task budgets fixed separately across windows.
    for phase, offset, duration in (("warmup",-60,60), ("measure",0,300)):
        starts = [h*3600+offset for h in HOURS]
        ws = [regional_weights(meta, t, duration) for t in starts]
        budget = budgets[phase] if budgets else round(RATES[name]*duration*len(HOURS))
        counts = budget if isinstance(budget, list) else allocate(budget, [sum(w.values()) for w in ws])
        for h, t, n, weights in zip(HOURS, starts, counts, ws, strict=True):
            rng = random.Random(K.stable_seed(str(seed), name, phase, str(h)))
            # Randomized systematic rounding preserves rare regions in expectation.
            regions = sorted(meta)
            rng.shuffle(regions)
            norm = sum(weights.values())
            p, chosen = rng.random(), []
            for rid in regions:
                p += n*weights[rid]/norm
                chosen.extend([rid]*math.floor(p))
                p %= 1
            assert len(chosen)==n
            rng.shuffle(chosen)
            actual = Counter(chosen)
            for rid in sorted(meta):
                iso, gateway, utc_offset, _, _ = meta[rid]
                rate_rows.append(dict(workload=name, utc_hour=h, phase=phase, start_s=t,
                                      duration_s=duration, iso2=iso, region_id=rid, gateway=gateway,
                                      local_hour=(t/3600+utc_offset)%24,
                                      target_tasks_s=n/duration*weights[rid]/norm,
                                      tasks=actual[rid], realized_tasks_s=actual[rid]/duration))
            if budgets and name != "agent_codex":
                # ServeGen supplies the timestamps separately, preserve only region allocation.
                for rid in chosen:
                    yield h,phase,rid,t
                continue
            gaps = [rng.gammavariate(1/1.5**2,1) for _ in range(n+1)]
            elapsed, scale = 0, duration/sum(gaps)
            for rid, gap in zip(chosen, gaps):
                elapsed += gap*scale
                start = min(t+duration-.000001, round(t+elapsed,6))
                yield h,phase,rid,start


def build(name, out, meta, rates, access_mode="gateway_sgl"):
    agent = name=="agent_codex"
    roots = sorted(placements(name,meta,rates),key=lambda v:v[-1])
    if agent:
        pool = json.loads((GEO / "codex-40960.json").read_bytes())
        shapes = random.Random(SEED).sample(pool,len(roots))
    else:
        shapes = [[(*SHAPES[name],0,0,0)]] * len(roots)
    return write_bundle(name, out, meta, roots, shapes, access_mode=access_mode)


def write_bundle(name, out, meta, roots, shapes, *, access_mode="gateway_sgl",
                 features=None, settings=None, seed=SEED):
    folder = out / "bundles" / name
    folder.mkdir(parents=True)
    agent = name == "agent_codex"
    rows, bins, windows = [], defaultdict(lambda:[0]*4), Counter()
    details = {}
    for i, ((hour,phase,rid,start), steps) in enumerate(zip(roots,shapes,strict=True)):
        gateway = meta[rid][1] if access_mode == "gateway_sgl" else None
        task = f"{name}-{hour:02d}-{phase}-{i:05d}"
        windows[hour,phase] += 1
        t, parent = start, None
        for j,(prompt,output,history,gap,_) in enumerate(steps):
            assert 0<=history<prompt and prompt+output<=LIMIT and output>0
            t = round(t+gap,6)
            req = f"{task}-{j:04d}"
            slo,tt,e2e = (("interactive_short",3,30) if output<=256 else
                          ("interactive_long",3,120) if output<=1024 else ("normal_long",10,300))
            new = prompt-history
            row = dict(request_id=req, arrival_time_s=t, user_region_id=rid, access_mode=access_mode,
                       ingress_id=gateway or rid, gateway_id=gateway, model_family="glm-5.3",
                       prompt_tokens=prompt, new_user_tokens=new, context_tokens_before_turn=history,
                       output_tokens=output, input_bytes=K.input_bytes(new,{}),
                       output_bytes=K.output_bytes(256 if name=="hidden" else output,{}),
                       context_window_tokens=LIMIT,slo_class=slo,ttft_deadline_s=tt,e2e_deadline_s=e2e,
                       session_id=task if agent else None,turn_index=j,session_turn_count=len(steps) if agent else None,
                       inter_turn_gap_s=gap if parent else None,session_start_time_s=start if agent else None,
                       session_ttl_s=None,seed=seed+i)
            if features:
                info = features[i]
                details[req] = info
                if "visible_output_tokens" in info:
                    row["output_bytes"] = K.output_bytes(info["visible_output_tokens"], {})
                if "media_bytes" in info:
                    row["input_bytes"] = K.input_bytes(info["text_tokens"], {}) + info["media_bytes"]
            if agent:
                row.update(arrival_time_mode="after_dependency_completion" if parent else "absolute",
                           depends_on_request_id=parent,source_trace_time_s=t,source_api_time_s=0)
            rows.append(row)
            parent=req
            stats=bins[int(t)//60*60,rid]
            for k,value in enumerate((1,prompt,new,output)):
                stats[k]+=value
    rows.sort(key=lambda r:(r["arrival_time_s"],r["request_id"]))
    times=[dict(zip(K.TIMEBIN_FIELDS,(t,t+60,rid,*bins[t,rid]),strict=True)) for t,rid in sorted(bins)]
    for resource in ("regions.json","gateways.json"):
        (folder/resource).write_bytes((REFERENCE/resource).read_bytes())
    (folder/"session_requests.jsonl").write_bytes(K.canonical_jsonl_bytes(rows))
    (folder/"timebin_demand.csv").write_bytes(K.canonical_timebin_csv_bytes(times))
    summary=dict(tasks=len(roots),requests=len(rows),regions_used=len({r["user_region_id"] for r in rows}),
                 gateways_used=len({r["gateway_id"] for r in rows if r["gateway_id"] is not None}),
                 windows=[dict(utc_hour=h,warmup_tasks=windows[h,"warmup"],measure_tasks=windows[h,"measure"])
                          for h in HOURS])
    if details:
        summary["request_features"] = details
    (folder/"workload_summary.json").write_bytes(K.canonical_json_bytes(summary))
    manifest=dict(schema_version=K.CAUSAL_BUNDLE_SCHEMA if agent else K.BUNDLE_SCHEMA,
                  canonicalization=K.CANONICALIZATION, workload_id=name, seed=seed,
                  time_horizon_s=86400, profile="work_weekday",utc_hours=HOURS,warmup_s=60,measure_s=300,
                  mean_tasks_per_window_second=RATES.get(name), gamma_cv=1.5,
                  source=("UW SyFi TraceLab v0.0.1 (CC BY 4.0) https://github.com/uw-syfi/TraceLab, filtered and re-timed"
                          if agent else "ServeGen controlled shapes with regenerated Gamma arrivals"),
                  timing="UTC seconds. Agent source times are nominal, source API times are placeholders. Release successors after completion plus gap.",
                  bundle_sha256=K.bundle_hash(name,folder))
    if settings:
        manifest.update(settings)
        if not agent:
            manifest.pop("gamma_cv")
    if name == "hidden":
        manifest["visible_tail_tokens"] = 256
    (folder/K.MANIFEST_FILE).write_bytes(K.canonical_json_bytes(manifest))
    loaded=load_workload_bundle(folder)
    assert len(loaded.session_requests)==len(rows)==sum(t["request_count"] for t in loaded.timebin_demand)
    print(name, summary["tasks"], "tasks,", len(rows), "calls", flush=True)
    return loaded


def main(out, access_mode="gateway_sgl"):
    meta, rates = geography(), []
    for name in RATES:
        build(name,out,meta,rates,access_mode)
    if access_mode == "direct_user_sgl":
        for row in rates:
            row["gateway"] = None
    save_rates(out, rates)


def save_rates(out, rates):
    save_csv(out/"region-rates.csv",rates)
    countries={}
    for r in rates:
        key=tuple(r[k] for k in ("workload","utc_hour","phase","iso2"))
        item=countries.setdefault(key, {**{k:r[k] for k in ("workload","utc_hour","phase","iso2","start_s","duration_s")},
                                       "target_tasks_s":0,"tasks":0})
        item["target_tasks_s"]+=r["target_tasks_s"]
        item["tasks"]+=r["tasks"]
        item["realized_tasks_s"]=item["tasks"]/item["duration_s"]
    save_csv(out/"country-rates.csv",list(countries.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,required=True,help="New output directory")
    parser.add_argument("--access-mode", choices=("gateway_sgl",), default="gateway_sgl",
                        help=argparse.SUPPRESS)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    main(args.out, args.access_mode)

