"""Replay regular score-based placement, vLLM scheduling and OperatorPlan.

Input is a JSON object with integer cells and a requests list in arrival order.
Each request needs id, arrival_ns, input_tokens, output_tokens. Optional fields
are input_bytes, output_bytes_per_token, session_id and parent_context_id.
Prompts include the previous turns. Use the parent request id for its context.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import partial19
from astermind.engine.comm.event_runtime import RuntimeCommunication
from astermind.engine.compute.fast_mode.continuation import AdmissionFence
from astermind.engine.compute.fast_mode.operator_plan import token_bytes
from astermind.engine.compute.fast_mode.operator_plan.continuation import install
from astermind.engine.compute.fast_mode.operator_plan.executor import Batch
from astermind.engine.compute.fast_mode.operator_plan.predictor import Surface
from astermind.engine.compute.fast_mode.predictor import Row
from astermind.engine.compute.fast_mode.summary import FastSummary
from astermind.engine.policies import admission
from astermind.engine.simulation import Simulation
from identity import audit_startup
from scoring import ScoredPlacement
from settings import config


def workload(data):
    requests = []
    rows = {}
    for item in data["requests"]:
        if "cell" in item or "cell_id" in item or "prefix_hit_tokens" in item:
            raise ValueError("Supply unassigned requests without forced prefix hits")
        rid = item["id"]
        session = item.get("session_id", rid)
        parent = item.get("parent_context_id")
        q = item["input_tokens"]
        t = item["arrival_ns"]
        if rid in rows or (requests and t < requests[-1]["arrival_ns"]):
            raise ValueError("Use unique request ids and nondecreasing arrival_ns")
        previous = rows.get(parent)
        if parent is not None and (
            previous is None or previous["session_id"] != session
        ):
            raise ValueError("Parent must be an earlier request in this session")
        rows[rid] = {
            "session_id": session,
            "parent": parent,
            "prompt_tokens": q,
            "output_tokens": item["output_tokens"],
            "turn_index": 0 if previous is None else previous["turn_index"] + 1,
            "context_tokens_before_turn": 0
            if previous is None
            else previous["prompt_tokens"] + previous["output_tokens"],
        }
        requests.append(
            {
                "id": rid,
                "user_device": "gateway",
                "session_id": session,
                "context_id": rid,
                "parent_context_id": parent,
                "arrival_ns": t,
                "input_tokens": q,
                "output_tokens": item["output_tokens"],
                "input_bytes": item.get("input_bytes", 4 * q),
                "output_bytes_per_token": item.get("output_bytes_per_token", 4),
            }
        )
    return config(data["cells"], requests), rows


def attach(sim, sm, model, counts):
    batches = []
    live = sim.network.communication_policy
    internal = RuntimeCommunication(
        live.network, live.loop, live.policy, shared_bandwidth=False
    )
    for cid, ex in sim.executors.items():
        batch = Batch(ex, model, internal)

        def priced(step, lengths, b=batch):
            rows = []
            for v in step.schedule.requests:
                q = v.scheduled_tokens
                flag = step.generated_tokens[v.request_id]
                ph = "decode" if v.phase == "decode" and q == 1 and flag else "prefill"
                rows.append(Row(ph, q, v.computed_tokens, v.data_parallel_rank, flag))
            return b.estimate(tuple(rows))

        ex.prepare_batch = priced
        install(sim, sm, cid, batch, counts)
        batches.append(batch)
    return batches


def run(data):
    settings, rows = workload(data)
    model = Surface()
    with audit_startup(True):
        sim = Simulation(settings, cell_init_workers=1)
    with (
        sim,
        patch.object(admission, "legacy_cell_history", admission.legacy_cell_history),
    ):
        sm = FastSummary(
            sim, compact_history=True, pair_steps=True, overlap_cells=False
        )
        sim._admission_fence = AdmissionFence(sim.config.requests, sim.host.end)
        sim.loop.events.count_only = True
        sim._stream_arrivals = True
        counts = Counter()
        batches = attach(sim, sm, model, counts)
        partial19.install(sim.cells.values(), rows, {})
        placement = ScoredPlacement(sim, rows)
        sim._select = placement
        network = sim.network.communication_policy
        assert network.shared_bandwidth
        start = perf_counter()
        sim.run()
        wall = perf_counter() - start
        for rid, req in rows.items():
            state = sim.state[rid]
            if (
                state["status"] != "completed"
                or state["received_tokens"] != req["output_tokens"]
            ):
                raise RuntimeError((rid, state))
        n = sum(b.steps for b in batches)
        assert placement.calls == len(rows) == sim._admission_fence.selected
        assert n == sm.counts["batches"] and all(b.pending is None for b in batches)
        return {
            "requests": placement.calls,
            "candidates": placement.candidates,
            "local_prefix_wins": placement.prefix_wins,
            "batches": n,
            "wall_s": wall,
            "us_per_batch": wall * 1e6 / n,
            "selection_s": placement.seconds,
            "selection_us_per_request": placement.seconds * 1e6 / placement.calls,
            "selection_us_per_batch": placement.seconds * 1e6 / n,
            "external_peak_flows": network.stats["peak_active_flows"],
            "external_allocations": network.stats["rate_allocations"],
            "isl_contended": sum(b.net.wire_stats[1] for b in batches),
            "wire_hits": sum(b.wire_hits for b in batches),
            "fast_steps": counts["interior"] + counts["page_steps"],
            "spans": counts["spans"],
            "placements": {i: s["cell"] for i, s in sim.state.items()},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    token_bytes.enable()
    print(json.dumps(run(json.loads(parser.parse_args().input.read_bytes()))))
