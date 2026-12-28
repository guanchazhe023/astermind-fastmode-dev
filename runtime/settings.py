"""Construct the TP8 x PP2 deployment. The caller supplies unassigned requests."""

from itertools import combinations

from astermind.builder.config import SimulationConfig


def config(n, requests):
    if type(n) is not int or n < 2:
        raise ValueError("Scored replay requires at least two candidate Cells")
    if not requests:
        raise ValueError("Supply at least one request")
    p = {
        "cells": [{"id": "ground-resources", "satellites": ["ground"]}],
        "satellites": [{"id": "ground"}],
        "devices": [
            {"id": "gateway", "satellite": "ground", "kind": "terminal"},
            {
                "id": "hub",
                "satellite": "ground",
                "kind": "terminal",
                "external_access": True,
                "max_external_links": 2 * n,
            },
        ],
        "links": [
            {
                "id": "trunk",
                "source": "gateway",
                "target": "hub",
                "bandwidth_gbps": 1,
                "latency_ns": 0,
            }
        ],
    }
    cells = []
    for i in range(n):
        cid = f"cell-{i:03d}"
        sats = [f"{cid}-sat{j}" for j in range(2)]
        switches = [f"{cid}-sw{j}" for j in range(2)]
        cards = [f"{cid}-g{j}" for j in range(16)]
        port = f"{cid}-in"
        down = f"{cid}-out"
        p["cells"].append({"id": cid, "satellites": sats})
        p["satellites"].extend({"id": s} for s in sats)
        p["devices"].append(
            {
                "id": down,
                "satellite": sats[1],
                "kind": "terminal",
                "external_access": True,
            }
        )
        p["devices"].append(
            {
                "id": port,
                "satellite": sats[0],
                "kind": "terminal",
                "external_access": True,
            }
        )
        p["devices"].extend(
            {"id": s, "satellite": sats[j], "kind": "terminal"}
            for j, s in enumerate(switches)
        )
        p["devices"].extend(
            {"id": g, "satellite": sats[j // 8], "kind": "gpu"}
            for j, g in enumerate(cards)
        )

        def link(src, dst, bw, ns=0):
            p["links"].append(
                {
                    "id": src + "-" + dst,
                    "source": src,
                    "target": dst,
                    "bandwidth_gbps": bw,
                    "latency_ns": ns,
                }
            )

        link("hub", port, 1, 1_000_000)
        link("hub", down, 1, 1_000_000)
        link(cards[8], down, 400, 1000)
        for j in range(2):
            group = cards[8 * j : 8 * j + 8]
            for x, y in combinations(group, 2):
                link(x, y, 900)
            for g in group:
                link(g, switches[j], 900)
        for g in cards[:8]:
            link(g, port, 400, 1000)
        link(*switches, 400, 1000)
        cells.append(
            {
                "id": cid,
                "model": "configs/model/glm-5.3.json",
                "hardware_id": "nvidia_h200",
                "hardware": "configs/hardware/nvidia_h200.yaml",
                "parallel": {"tp": 8, "dp": 1, "pp": 2, "ep": 1},
                "placements": [{"rank": j, "device": g} for j, g in enumerate(cards)],
                "ingress_device": cards[0],
                "output_device": cards[8],
                "egress_mode": "distributed",
                "external_terminals": [port, down],
                "wide_ep_enabled": False,
                "expert_routing_seed": 20261225,
                "max_requests": 64,
                "max_model_len": 262144,
                "max_batched_tokens": 8192,
                "kv_block_size_tokens": 64,
                "scheduler_adapter": "vllm_0_30",
                "enable_chunked_prefill": True,
                "prefix_caching": True,
            }
        )

    # W41's per-turn admission and load bookkeeping. The score function replaces
    # the default selector before the event loop starts.
    return SimulationConfig.model_validate(
        {
            "physical": p,
            "cells": cells,
            "ground_owners": ["ground"],
            "requests": requests,
            "compute_mode": "fast_mode",
            "output_delivery": "first_then_rest",
            "communication": {
                "ep_strategy": "direct",
                "inter_parameters": {"hop_processing_us": 0.0},
            },
            "cell_selection": "least_loaded_per_turn",
            "fast_cell_local_history": True,
            "horizon_ns": max(r["arrival_ns"] for r in requests) + 864000 * 10**9,
        }
    )
