"""Re-evaluate a full dev timeline under batch routing (TP1/2 P/M fallback)."""
from dataclasses import replace
from time import perf_counter

from device import kp, measured
from src.serving.kernel_lowering.execution_timeline import build_execution_timeline
from update import Recipe


def full_batch(device, rows, seq, independent=False):
    t = perf_counter()
    captured = []
    result = measured(device, rows, seq, train=lambda z, _: captured.append(z))
    z, = captured
    plan = z.physical_kernel_plan
    recipe = Recipe(device, sum(x[1] for x in rows), "state")
    counts = recipe.histogram(seq, 0)
    predictions = dict(z.predictions)
    calls, seen = [], []
    for c in plan.calls:
        if not c.call_id.endswith(":mlp:routed"):
            calls.append(c)
            continue
        if not kp._bound_fp8_source_call(c):
            raise ValueError("expected FP8 expert source call")
        s = c.kernel_spec
        if s.hardware_id != "nvidia_h200" or s.attributes["expert_parallel_size"] != 1:
            raise ValueError("full batch requires H200 EP1")
        if c.rank == 0 and tuple(s.attributes["tokens_per_expert"]) != counts:
            raise ValueError("inconsistent canonical expert load")
        attrs = dict(s.attributes, tokens_per_expert=counts, local_tokens_per_expert=counts)
        spec = replace(s, attributes=attrs)
        bound = replace(c, kernel_spec=spec)
        calls.append(bound)
        key = (spec, c.source_launches, c.rank // device.tp if independent else None)
        cost = next((price for sig, price in seen if sig == key), None)
        if cost is None:
            cost = kp._predict_bound_fp8_source_call(bound, recipe.predict_expert)
            seen.append((key, cost))
        predictions[c.call_id] = cost
    if not seen:
        raise ValueError("no routed experts in full plan")
    if any(kp._concurrent_w1_eligible(key[0], recipe.hw) for key, _ in seen):
        def evaluate(spec, hw, method, *, memory_bindings):
            if hw != recipe.hw or method != "two_step" or memory_bindings is not None:
                raise ValueError("unexpected expert evaluation context")
            return recipe.predict_expert(spec)
        kp._price_glm_concurrent_w1(calls, predictions, device.plan.hardware, evaluate)
    # DAG dependencies and stream assignments are unchanged. Recompute the critical path.
    timeline = build_execution_timeline(plan, predictions)
    result.update(device_ps=round(timeline.duration_s * 1e12), inside=perf_counter()-t,
                  rebound_groups=len(seen), source="full-nondecode-batch")
    return result
