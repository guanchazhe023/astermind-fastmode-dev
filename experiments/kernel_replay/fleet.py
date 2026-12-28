"""One fixed synthetic topology with real lengths, sessions, ingress and arrival times."""

import json
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path


def slot(session, n):
    return int(sha256(session.encode()).hexdigest(), 16) % n


def expand(cfg, filename, count):
    """Replicate the template PP stages and project a common ground terminal per Cell."""
    meta = json.loads(Path(filename).read_text())
    arrivals = meta["trace"]
    base = cfg["physical"]
    groups = [{"id": "ground-resources", "satellites": ["ground"]}]
    sats = [{"id": "ground"}]
    links = []
    terminals = sorted({x[4] for x in arrivals})
    devices = [
        {
            "id": "gateway",
            "satellite": "ground",
            "kind": "terminal",
            "external_access": True,
            "max_external_links": count,
        }
    ]
    for gw in terminals:
        devices.append({"id": gw, "satellite": "ground", "kind": "terminal", "external_access": True})
        links.append(
            {"id": gw + "-gateway", "source": gw, "target": "gateway", "bandwidth_gbps": 1, "latency_ns": 0}
        )
    cells = []
    for i in range(count):
        suffix = f"_c{i:02d}"

        def tag(s, suffix=suffix):
            return s if s in ("ground", "gateway") else s + suffix

        c = deepcopy(cfg["cells"][0])
        c["id"] = tag(c["id"])
        for k in ("ingress_device", "output_device"):
            c[k] = tag(c[k])
        c["external_terminals"] = list(map(tag, c["external_terminals"]))
        for place in c["placements"]:
            place["device"] = tag(place["device"])
        cells.append(c)
        owned = list(map(tag, base["cells"][0]["satellites"]))
        groups.append({"id": c["id"], "satellites": owned})
        sats.extend({"id": s} for s in owned)
        for d in base["devices"]:
            if d["satellite"] != "ground":
                devices.append(dict(d, id=tag(d["id"]), satellite=tag(d["satellite"])))
        for link in base["links"]:
            links.append(
                dict(link, id=tag(link["id"]), source=tag(link["source"]), target=tag(link["target"]))
            )
    cfg.update(
        cells=cells, physical={"satellites": sats, "cells": groups, "devices": devices, "links": links}
    )
    seen = {}
    opened = set()
    work = []
    for rid, sess, _turn, ts, gw, b, q, o, _prefix, parent in arrivals:
        cell = cells[slot(sess, count)]["id"]
        # A truncated prompt can start a new root under the same trace
        # session. Keep its placement, but never invent a parent edge.
        if parent in seen:
            if seen[parent][0] != sess:
                raise ValueError("cross-session parent")
            branch = seen[parent][1]
        else:
            branch = sess if sess not in opened else f"{sess}|cold:{rid}"
            opened.add(sess)
        work.append(
            {
                "id": rid,
                "user_device": gw,
                "cell": cell,
                "arrival_ns": round((ts - meta["anchor"] + meta["warm"]) * 1e9),
                "input_tokens": q,
                "input_bytes": b,
                "output_tokens": o,
                "output_bytes_per_token": 4,
                "session_id": branch,
                "context_id": rid,
                "parent_context_id": parent if parent in seen else None,
            }
        )
        seen[rid] = (sess, branch)
    cfg["requests"] = work
    return cfg


def extract(source, output, warm, score):
    """Keep request and session IDs, raw gateway, lengths and existing window parents."""
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    gateways = {x["gateway_id"]: x["lon_deg"] for x in json.loads((source / "gateways.json").read_text())}
    stats = [Counter() for _ in range(24)]
    records = []
    for path in sorted(source.glob("block*.jsonl")):
        buf = path.read_bytes()
        digest.update(buf)
        for line in buf.splitlines():
            r = json.loads(line)
            x = gateways[r[4]]
            key = "west" if x < -30 else "east" if x >= 60 else "central"
            stats[int(r[3] // 3600)][key] += 1
            records.append(r)
    if (
        digest.hexdigest() != json.loads((source / "index.json").read_text())["sha"]
        or len(records) != 391826
    ):
        raise ValueError("trace mismatch")
    for region in ["east", "west", "central"]:
        hour = max(range(24), key=lambda h: stats[h][region] / sum(stats[h].values()))
        anchor = hour * 3600 + 28 * 60
        trace = [r for r in records if anchor - warm <= r[3] < anchor + score]
        measured = [r for r in trace if r[3] >= anchor]
        ids = {r[0] for r in trace}
        data = {
            "sha256": digest.hexdigest(),
            "region": region,
            "hour": hour,
            "hour_counts": stats[hour],
            "anchor": anchor,
            "warm": warm,
            "score": score,
            "total": len(trace),
            "scored": len(measured),
            "missing_parents": sum(r[-1] is not None and r[-1] not in ids for r in measured),
            "gateways": Counter(r[4] for r in measured),
            "trace": trace,
        }
        with (output / f"{region}-{warm}-{score}.json").open("x") as f:
            json.dump(data, f, indent=1)
        print(region, hour, len(trace), len(measured), data["missing_parents"])


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("output")
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--score", type=int, default=12)
    a = p.parse_args()
    extract(a.source, a.output, a.warm, a.score)
