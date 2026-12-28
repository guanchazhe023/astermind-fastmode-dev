"""Two identical isolated Cells, fixed rank placement and controlled external links."""

import copy
import json
from itertools import combinations
from pathlib import Path

from astermind.builder.config import SimulationConfig


def fleet_scene(name):
    assert name == "tp_pp"
    a = {"tp": 8, "pp": 2, "dp": 1, "ep": 1}
    cfg = json.loads((Path(__file__).with_name("scene.json")).read_bytes())
    p = cfg["physical"]
    devices = [f"g{i}" for i in range(16)]
    p["cells"][0]["satellites"] = ["sat0"]
    p["satellites"] = [{"id": "sat0"}, {"id": "ground"}]
    p["devices"] = p["devices"][:2] + [
        dict(id=g, satellite="sat0", kind="gpu") for g in devices
    ]
    p["links"] = p["links"][:1] + [
        dict(
            id=f"{x}-{y}",
            source=x,
            target=y,
            latency_ns=0 if j == 0 else 1000,
            bandwidth_gbps=900 if j == 0 else 400,
        )
        for x, y in [*combinations(devices, 2), *((g, "exit") for g in devices)]
        for j in [int(y == "exit" or int(x[1:]) // 8 != int(y[1:]) // 8)]
    ]
    cfg.update(compute_mode="fast_mode", output_delivery="first_then_rest")
    c = cfg["cells"][0]
    c.update(
        model="configs/model/glm-5.3.json",
        max_model_len=262144,
        max_batched_tokens=8192,
        max_requests=64,
        scheduler_adapter="vllm_0_30",
        kv_block_size_tokens=64,
        wide_ep_enabled=a["dp"] > 1,
        expert_routing_seed=20261225,
        output_device=devices[8 if a["pp"] == 2 else 0],
        parallel={k: a[k] for k in ("tp", "pp", "dp", "ep")},
    )
    return cfg


def scene(layout):
    assert layout in ("wide_ep", "tp_pp")
    src = fleet_scene(layout)
    src["communication"]["inter_parameters"] = dict(hop_processing_us=0.0)
    p = src["physical"]
    p["satellites"].append(dict(id="sat1"))
    p["cells"][0]["satellites"].append("sat1")
    for d in p["devices"][2:]:
        d["satellite"] = "sat" + str(int(d["id"][1:]) // 8)
    p["devices"].extend(
        dict(id="sw" + str(i), satellite="sat" + str(i), kind="terminal")
        for i in range(2)
    )
    links = p["links"]
    p["links"] = links[:1] + [
        l
        for l in links[1:]
        if l["latency_ns"] == 0 or (l["target"] == "exit" and int(l["source"][1:]) < 8)
    ]
    for i in range(16):
        p["links"].append(
            dict(
                id="uplink" + str(i),
                source="g" + str(i),
                target="sw" + str(i // 8),
                bandwidth_gbps=900,
                latency_ns=0,
            )
        )
    p["links"].append(
        dict(id="isl", source="sw0", target="sw1", bandwidth_gbps=400, latency_ns=1000)
    )
    return src


def config(layout, n, seconds, work):
    src = scene(layout)
    base = src["physical"]
    p = {k: [] for k in base}
    p.update(
        cells=[base["cells"][1]],
        satellites=[dict(id="ground")],
        devices=[dict(base["devices"][0], max_external_links=n)],
    )
    cells = []
    for i in range(n):
        cid = f"cell-{i:03d}"

        def rename(k):
            return k if k == "gateway" else cid + "-" + k

        p["cells"].append(dict(id=cid, satellites=[rename("sat0"), rename("sat1")]))
        p["satellites"].extend(dict(id=rename(s)) for s in ("sat0", "sat1"))
        p["devices"].extend(
            dict(d, id=rename(d["id"]), satellite=rename(d["satellite"]))
            for d in base["devices"][1:]
        )
        p["links"].extend(
            dict(
                l,
                id=rename(l["id"]),
                source=rename(l["source"]),
                target=rename(l["target"]),
            )
            for l in base["links"]
        )
        c = copy.deepcopy(src["cells"][0])
        c.update(
            id=cid,
            ingress_device=rename(c["ingress_device"]),
            output_device=rename(c["output_device"]),
            external_terminals=[rename("exit")],
        )
        for rank in c["placements"]:
            rank["device"] = rename(rank["device"])
        cells.append(c)
    return SimulationConfig.model_validate(
        dict(
            src,
            physical=p,
            requests=work,
            cells=cells,
            cell_selection="session_fixed",
            fast_cell_local_history=False,
            horizon_ns=(seconds + 86400 * 10) * 10**9,
        )
    )
