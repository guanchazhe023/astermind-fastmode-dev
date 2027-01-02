"""Build Gateway-only AsterMind workloads from ServeGen distributions and TraceLab."""
import argparse
import ast
import csv
import gc
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from . import generate as base

PROFILES = {"chat": ("language", "m-large"), "reasoning": ("reason", "deepseek-r1"),
            "multimodal": ("multimodal", "mm-image")}
AGENT = "agent_codex"
PHASES = {"warmup": (-60, 60), "measure": (0, 300)}


def load_profiles(path, category, model):
    """Read only the eight trace windows and matching histograms, not all days."""
    from servegen import Category, Client, ClientPool
    folder = path / "data" / category / model
    starts = sorted(h*3600 + off for h in base.HOURS for off, _ in PHASES.values())
    clients = []
    for f in sorted(folder.glob("chunk-*-dataset.json"), key=lambda p: int(p.name.split("-")[1])):
        client = int(f.name.split("-")[1])
        with (folder/f"chunk-{client}-trace.csv").open() as stream:
            traces = {int(t): (dict(rate=float(rate), cv=float(cv),
                                    pat=(pat,(float(a),float(b)))) if pat else None)
                      for t,rate,cv,pat,a,b in csv.reader(stream)}
        ticks = {s: max(t for t in traces if t <= s) for s in starts}
        trace = {s: traces[t] for s,t in ticks.items()}
        if not any(trace.values()):
            continue
        data = json.loads(f.read_bytes())
        cache, dataset = {}, {}
        for s,t in ticks.items():
            if not trace[s]:
                continue
            stamp = max(int(x) for x in data if int(x) <= t)
            if stamp not in cache:
                fields = {}
                for key,raw in data[str(stamp)].items():
                    pdf = ast.literal_eval(raw)
                    if not pdf:
                        raise ValueError(f"empty active histogram {f} {stamp} {key}")
                    if isinstance(next(iter(pdf)),int):
                        values = [0.] * (max(pdf)+1)
                        for token, prob in pdf.items():
                            values[token] = prob
                    else:
                        values = list(pdf.values())
                    fields[key] = values
                cache[stamp] = fields
            dataset[s] = cache[stamp]
        clients.append(Client(client, trace=trace, dataset=dataset))
    if not clients:
        raise ValueError(f"no active clients under {folder}")
    return ClientPool.from_clients(Category(category), model, clients)


def convert(d, args):
    feature = {}
    output = int(d["output_tokens"])
    if "text_tokens" in d:
        media = {k: list(map(int,d[k])) for k in ("image_tokens","audio_tokens","video_tokens")}
        count = sum(sum(xs) for xs in media.values())
        text = int(d["text_tokens"])
        prompt = text + count
        feature = dict(text_tokens=text, **media, media_bytes=count*args.media_bytes_per_token)
    else:
        prompt = int(d["input_tokens"])
    if min(prompt, output) <= 0 or prompt+output > base.LIMIT:
        return None
    if "reason_ratio" in d:
        ratio = float(d["reason_ratio"])
        if not 0 <= ratio <= 1:
            raise ValueError("reason_ratio outside [0,1]")
        hidden = min(output-1, round(output*ratio))
        feature = dict(reason_ratio=ratio, reasoning_tokens=hidden,
                       visible_output_tokens=output-hidden)
    return [(prompt, output, 0, 0, 0)], feature


def sample_window(pool, start, duration, n, args):
    """Use native timestamps and lengths. Thin uniformly to the exact budget."""
    from servegen import generate_workload
    view = pool.span(start, start+duration)
    clients = sum(bool(x.rate) for x in view.get())
    if not clients:
        raise ValueError(f"no clients at {start}")
    seed = base.K.stable_seed(str(args.seed),pool.model,str(start)) % (2**32)
    for attempt in range(5):
        target = (n+clients+1) * (2**attempt)
        generated = generate_workload(view, {0:target/duration}, duration, seed=seed)
        valid = []
        for item in generated:
            converted = convert(item.data, args)
            if converted is not None:
                valid.append((start+float(item.timestamp), *converted))
        if len(valid) >= n:
            indices = sorted(random.Random(seed).sample(range(len(valid)), n))
            return [valid[i] for i in indices], dict(start_s=start, active_clients=clients,
                generated=len(generated), invalid_or_over_limit=len(generated)-len(valid),
                selected=n, duration_s=duration)
    raise ValueError(f"could not sample {n} valid requests at {start}")


def statistics(name,bundle,phase):
    rows = [r for r in bundle.session_requests
            if phase=="all" or r["request_id"].split("-")[2]==phase]
    features = bundle.summary.get("request_features", {})
    duration = {"all":1440, "warmup":240, "measure":1200}[phase]
    roots = sum(r["turn_index"]==0 for r in rows)
    def mean(key):
        return round(fmean(r[key] for r in rows), 3)
    def rate(key):
        return round(sum(r[key] for r in rows)/duration, 3)
    def p95(key):
        return sorted(r[key] for r in rows)[math.ceil(.95*len(rows))-1]
    visible = [features.get(r["request_id"],{}).get("visible_output_tokens",r["output_tokens"])
               for r in rows]
    return dict(workload=name, phase=phase, tasks=roots, calls=len(rows),
        tasks_per_s=round(roots/duration,5), calls_per_window_s=round(len(rows)/duration,5),
        mean_prompt=mean("prompt_tokens"), mean_new=mean("new_user_tokens"),
        mean_output=mean("output_tokens"), mean_visible=round(fmean(visible),3),
        p95_prompt=p95("prompt_tokens"),p95_output=p95("output_tokens"),
        prompt_tokens_per_window_s=rate("prompt_tokens"),
        new_tokens_per_window_s=rate("new_user_tokens"),output_tokens_per_window_s=rate("output_tokens"),
        mean_upload_bytes=mean("input_bytes"),mean_download_bytes=mean("output_bytes"))


def build(args):
    sys.path.insert(0,str(args.servegen.resolve()))
    from servegen import __file__ as source
    if not Path(source).resolve().is_relative_to(args.servegen.resolve()):
        raise ValueError(f"unexpected ServeGen source {source}")
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    meta, rates, stats = base.geography(), [], []
    agent_n = args.agent_tasks or max(1, round(480*args.scale))
    budgets = dict(measure=agent_n, warmup=max(1,round(agent_n/5)))
    roots = sorted(base.placements(AGENT,meta,rates,budgets=budgets,seed=args.seed),key=lambda v:v[-1])
    pool = json.loads((base.GEO/"codex-40960.json").read_bytes())
    rng = random.Random(args.seed)
    shapes = []
    # Sample whole chains without replacement within each cycle.
    while len(shapes)<len(roots):
        shapes.extend(rng.sample(pool,min(len(pool),len(roots)-len(shapes))))
    agent = base.write_bundle(AGENT,out,meta,roots,shapes,seed=args.seed,
        settings=dict(mean_tasks_per_window_second=len(roots)/1440,
                      source_tasks=len(pool), repeated_tasks=max(0,len(roots)-len(pool))))
    stats.extend(statistics(AGENT,agent,p) for p in ("measure","warmup","all"))
    by_phase = Counter((hour,phase) for (hour,phase,_,_),steps in zip(roots,shapes,strict=True)
                       for _ in steps)
    for name,(category,model) in PROFILES.items():
        custom = getattr(args,name+"_calls")
        budgets = (dict(measure=custom,warmup=max(1,round(custom/5))) if custom else
                   {p:[by_phase[h,p] for h in base.HOURS] for p in PHASES})
        regions = defaultdict(list)
        for h,p,rid,t in base.placements(name,meta,rates,budgets=budgets,seed=args.seed):
            regions[h,p,t].append(rid)
        pool = load_profiles(args.servegen,category,model)
        roots,shapes,features,windows = [],[],[],[]
        for (h,p,t),ids in sorted(regions.items(),key=lambda kv:kv[0][-1]):
            samples,info = sample_window(pool,t,PHASES[p][1],len(ids),args)
            windows.append(info)
            for rid,(at,steps,feature) in zip(ids,samples,strict=True):
                roots.append((h,p,rid,min(t+PHASES[p][1]-.000001,round(at,6))))
                shapes.append(steps)
                if feature:
                    features.append(feature)
        settings = dict(source=f"Alibaba ServeGen {category}/{model}",source_windows=windows,
                        timing="UTC seconds, native client inter-arrivals thinned to window quotas.",
                        mean_tasks_per_window_second=len(roots)/1440)
        if name=="multimodal":
            settings["media_bytes_per_token"]=args.media_bytes_per_token
        if name=="reasoning":
            settings["reasoning_policy"]="Hidden prefix, round(output_tokens*reason_ratio), keep at least one visible token."
        bundle = base.write_bundle(name,out,meta,roots,shapes,seed=args.seed,
                                   features=features,settings=settings)
        stats.extend(statistics(name,bundle,p) for p in ("measure","warmup","all"))
        del pool,bundle
        gc.collect()
    base.save_rates(out,rates)
    base.save_csv(out/"trace-stats.csv",stats)


def positive(value):
    n=int(value)
    if n<1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--servegen",type=Path,required=True,help="Local ServeGen checkout with data/")
    p.add_argument("--out",type=Path,required=True,help="New output directory")
    p.add_argument("--scale",type=float,default=1.,help="Multiplier on 480 measured Codex tasks")
    p.add_argument("--agent-tasks",type=positive,help="Measured Codex tasks, overrides scale")
    for name in PROFILES:
        p.add_argument("--"+name+"-calls",type=positive,
                       help="Measured calls, defaults to matching Codex calls in each window")
    p.add_argument("--media-bytes-per-token",type=positive,default=256)
    p.add_argument("--seed",type=int,default=base.SEED)
    args=p.parse_args()
    if not math.isfinite(args.scale) or args.scale<=0:
        p.error("scale must be positive and finite")
    build(args)
