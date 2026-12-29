"""Adapt a native vLLM batch to the pinned SysPrism dev execution context.

Only the production analytical predictor is accepted. No AsterMind imports.
The adapter supplies the scheduler's (phase, query, past, data rank, logits) rows.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

from evaluation.serving.simulation.case import (
    _prepare_execution,
    metadata_collection_scope,
)
from src.serving.parallelism.pp import pipeline_layer_ranges_for_model
from src.serving.schedule.schedule_step import ScheduledRequest, ScheduleStep
from src.serving.workload.model_config import load_model_config

MODEL = Path("configs/model/glm-5.3.json")
MODEL_SHA = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
METHOD = "two_step"
LAUNCH = "heuristic"


def config(hw, tp, pp, dp, ep, axis="shared", *, context=262144, width=64, budget=8192, seed=42):
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("GLM model mismatch")
    m = load_model_config(MODEL)
    layers = pipeline_layer_ranges_for_model(m, pp)
    n = tp * pp * dp * (ep if axis == "independent" else 1)
    dep = {
        "mode": "colocated",
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "ep": ep,
        "ranks_per_node": min(n, 8),
        "pipeline_layer_partition": [b - a for a, b in layers],
    }
    if axis == "independent":
        dep["ep_axis"] = axis
    reqs = [
        {"request_id": f"r{i}", "token_ids": [42] * 128, "output_tokens": 3, "output_token_ids": [1, 2, 3]}
        for i in range(dp)
    ]
    return {
        "model": "glm-5.3",
        "hardware": hw,
        "deployment": dep,
        "prediction": {"compute": METHOD, "launch": LAUNCH, "communication": "protobridge_surrogate"},
        "scheduler": {
            "max_model_len": context,
            "max_batched_tokens": budget,
            "max_requests": width,
            "version": "0.30.0",
        },
        "kv_cache": {"connector": "none", "dtype": "fp8_ds_mla"},
        "workload": {"requests": reqs, "arrival": {"mode": "instant"}},
        "expert_routing": {"seed": seed},
        "mtp": {"enabled": False},
    }


def prepare(data):
    policy = data.get("prediction", {})
    if (policy.get("compute"), policy.get("launch")) != (METHOD, LAUNCH):
        raise ValueError("Requires SysPrism two_step / heuristic")
    with metadata_collection_scope():
        plan = _prepare_execution(data, None)
    p = plan.sources["prediction"]
    if (p["compute"], p["launch"]) != (METHOD, LAUNCH):
        raise ValueError(p)
    if (plan.model.weight_dtype, plan.model.compute_dtype) != ("fp8", "bf16"):
        raise ValueError("Unexpected numeric precision")
    if METHOD != "operator_roofline" and any(
        hw.is_specification_projection for hw in plan.hardware.values()
    ):
        raise ValueError("Specification-only profile cannot be a reference")
    return plan


def execute(exe, rows, index, *, block_count=109941, block_size=16):
    if (exe.compute, exe.launch) != (METHOD, LAUNCH):
        raise RuntimeError("Reference backend changed")
    (pool,) = exe.deployment.worker_pools
    old = exe._runtime_by_pool[pool]
    prompts, records, page = {}, [], Counter()
    for i, (phase, q, h, replica, logits) in enumerate(rows):
        rid = f"r{index}_{i}"
        is_p = phase == "prefill"
        if not is_p and (phase != "decode" or q != 1 or not logits):
            raise ValueError(rows)
        prompts[rid] = h + q + 1 - logits if is_p else h
        blocks = (q + h + block_size - 1) // block_size
        first = page[replica] + 1
        page[replica] += blocks
        records.append(
            ScheduledRequest(
                rid,
                phase,
                q if is_p else 0,
                0 if is_p else q,
                computed_tokens=h,
                raw_model_output_tokens=logits,
                data_parallel_rank=replica,
                kv_block_ids=(tuple(range(first, first + blocks)),),
                kv_block_size_tokens=block_size,
                kv_block_count=block_count,
            )
        )
    step = ScheduleStep(f"{pool}:vllm:{index}", pool, tuple(records))
    exe._runtime_by_pool[pool] = replace(old, symbolic_source_prompt_lengths_by_request=prompts)
    try:
        result = exe.execute_step(step, embedding_token_ids=(42,) * step.token_count)
    finally:
        exe._runtime_by_pool[pool] = old
    assert len(result.physical_kernel_plan.calls) == len(result.predictions) > 0
    assert set(result.predictions) == {x.call_id for x in result.physical_kernel_plan.calls}
    assert all(math.isfinite(p.t_total_s) and p.t_total_s >= 0 for p in result.predictions.values())
    return result
