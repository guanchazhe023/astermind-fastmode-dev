"""SysPrism GLM-5.3 device-only reference for an isolated process."""

import math
import os
import re
from collections import Counter
from dataclasses import replace
from functools import wraps
from time import perf_counter

import adapter as a
from moe_reuse import ExpertCache
from evaluation.serving.simulation import case_config
from src.kernel.kernel_spec import KernelCost
from src.serving.execution import ServingExecutionContext
from src.serving.kernel_lowering import kernel_predict as kp


def split_network():
    price = kp._price_call

    @wraps(price)
    def split(plan, n, loc, fn, *args, **kwargs):
        if getattr(getattr(args[0], "transfer", None), "operation", None) is not None:
            return KernelCost(0.0, {}, 0.0, "network priced separately", {})
        return price(plan, n, loc, fn, *args, **kwargs)

    kp._price_call = split


def representatives(model, cuts):
    """Represent full and shared layers within each rank group independently."""
    if (
        model.num_hidden_layers != 78
        or model.num_dense_layers != 3
        or model.indexer_types.count("full") != 21
    ):
        raise ValueError("unexpected GLM model")
    weights, types, stages, routed = [], [], [], []
    for j, (start, end) in enumerate(cuts):
        # First sparse-attention call on each stage constructs its own metadata.
        types_ = model.indexer_types[start:end]
        if types_[0] != "full":
            raise ValueError("stage must own its first indexer")
        dense = 3 if j == 0 else 0
        full = types_.count("full") - dense
        shared = types_.count("shared")
        routed.append((len(weights) + (2 if j == 0 else 0), end - start - dense))
        if j == 0:
            counts, kind = [1, 2, full, shared], ["full", "full", "full", "shared"]
        else:
            counts, kind = [1, shared, full - 1], ["full", "shared", "full"]
        if min(counts) < 1 or sum(counts) != end - start:
            raise ValueError("invalid representative layer counts")
        weights.extend(counts)
        types.extend(kind)
        stages.append(len(counts))
    return tuple(weights), tuple(types), stages, routed


class Device:
    def __init__(self, size=78, block_size=16, block_count=109941, pp=2, *, tp=8):
        self.geometry = {"block_size": block_size, "block_count": block_count}
        self.tp = tp
        self.fast_moe = os.environ.get("GLM53_MOE_FAST", "1") != "0"
        self.expert_cache = ExpertCache()
        if (size not in (78, "compact") and (tp != 8 or pp not in (2, 4))) or size not in (3, 7, 78, "compact") or (size == 3 and pp != 2):
            raise ValueError("supports PP2/PP4 and the PP2 three-layer diagnostic")
        self.pp = pp
        # The trace supplies three kernel templates on two TP groups.
        # Keep the actual physical partition for pricing and the wire model.
        trace_pp = 2 if size == "compact" else pp
        cfg = a.config("nvidia_h200", tp, trace_pp, 1, 1, seed=20261225)
        cfg["graph_mode"] = "NONE"
        base = a.load_model_config(a.MODEL)
        cuts = a.pipeline_layer_ranges_for_model(base, pp)
        self.original = [b - a0 for a0, b in cuts]
        if size in (78, "compact"):
            self.weights, self.routed = (), ()
        else:
            self.weights, types, stages, self.routed = representatives(base, cuts)
        self.compact = size == "compact"
        if self.compact:
            self.stages = [2, 1]
            if self.original[0] <= 3 or any(base.indexer_types[i] != "full" for i, _ in cuts):
                raise ValueError("three-template projection needs dense layers on the first stage and local indexers")
            self.routed = [(min(stage + 1, 2), count - (3 if stage == 0 else 0))
                           for stage, count in enumerate(self.original)]
            self.weights = (3, 57, 18)
            types = ("full", "shared", "full")
        elif size == 78:
            self.stages = self.original
        elif size == 3:
            self.weights = (3, 18, 57)
            self.stages = [1, 2]
            types = ("full", "full", "shared")
        else:
            self.stages = stages
        self.size = sum(self.stages)
        self.split = self.stages[0]
        cfg["deployment"]["pipeline_layer_partition"] = self.stages
        loader = case_config._load_case_model

        def small(name):
            real = loader(name)
            subset = replace(
                real,
                num_hidden_layers=self.size,
                num_dense_layers=1 if size == 3 or self.compact else 2,
                indexer_types=types,
            )
            # Keep the original model's routing identity for the same step/ranks.
            # Three layers is retained only to reproduce the naive control.
            if size != 3:
                subset.__dict__["expert_routing_assumption_semantics_sha256"] = (
                    real.expert_routing_assumption_semantics_sha256
                )
            return subset

        if size != 78:
            case_config._load_case_model = small
        try:
            plan = a.prepare(cfg)
        finally:
            case_config._load_case_model = loader
        self.plan = plan
        self.ctx = ServingExecutionContext(
            plan.model,
            plan.deployment,
            plan.hardware,
            a.LAUNCH,
            a.METHOD,
            plan.runtime,
            operator_program=plan.program,
            materialize_timeline_details=True,
        )

    def run(self, rows, seq):
        ctx = self.ctx
        prev = ctx._phase_wall_time_s.copy()
        t = perf_counter()
        z = a.execute(ctx, rows, seq, **self.geometry)
        t1 = perf_counter()
        phases = {k: v - prev[k] for k, v in ctx._phase_wall_time_s.items()}
        meta = {
            "execute": t1 - t,
            "reuse": {k: v["reuses"] for k, v in ctx.cache_stats()["step_reuse"].items() if k != "steps"},
            "phases": phases,
            "count": len(z.physical_kernel_plan.calls),
            "logical": z.physical_kernel_plan.logical_call_count,
        }
        return z, meta


_LAYER = re.compile(r":layer-(\d+):")


def expanded_time(z, weights):
    """Keep the real embedding, output head and all PP copy spans once."""
    starts = [math.inf] * len(weights)
    stops = [0.0] * len(weights)
    for it in z.execution_timeline.intervals:
        # A free collective can be released before both receive copies
        # finish. It must not move a layer start into the PP boundary.
        if it.end_time_s == it.start_time_s:
            continue
        match = _LAYER.search(it.call_id)
        if match:
            i = int(match.group(1))
            starts[i] = min(starts[i], it.start_time_s)
            stops[i] = max(stops[i], it.end_time_s)
    if any(a >= b for a, b in zip(starts, stops)) or any(b > a + 1e-13 for b, a in zip(stops, starts[1:])):
        raise ValueError("representative layers cannot overlap or be empty")
    return math.fsum(
        [z.execution_timeline.duration_s]
        + [(b - a) * (w - 1) for a, b, w in zip(starts, stops, weights, strict=True)]
    )


def measured(device, rows, index, train=None):
    t = perf_counter()
    z, m = device.run(rows, index)
    n = device.size
    histogram = Counter()
    for c in z.physical_kernel_plan.calls:
        transfer = c.kernel_spec.transfer
        if transfer and transfer.operation:
            if z.predictions[c.call_id].t_total_s != 0:
                raise RuntimeError("device duplicated a network service")
            histogram[
                transfer.operation, transfer.participants, transfer.bytes, transfer.bytes_semantics
            ] += 1
    items = sum(x[1] for x in rows)
    # The pinned dev produces a logits slot for EVERY scheduled row. A
    # chunk's raw output may be discarded later by the scheduler.
    expected = Counter()
    tp = device.tp
    shard = 12288 // tp
    for stage, n_layers in enumerate(device.stages):
        ranks = tuple(range(stage * tp, (stage + 1) * tp))
        if tp > 1:
            expected["all_reduce", ranks, 12288 * items, "per_rank_input"] += 2 * n_layers + int(
                stage == len(device.stages) - 1
            )
            if stage:
                expected["all_gather", ranks, shard * items, "per_rank_input"] += 2
        if stage:
            for rank in ranks:
                expected["send_recv", (rank - tp, rank), shard * items, "payload"] += 2
    if tp > 1:
        expected["all_gather", ranks, (309760 // tp) * len(rows), "per_rank_input"] += 1
    if histogram != expected:
        raise RuntimeError(f"communication structure changed: {histogram}")
    if device.compact:
        from ordered import OrderedSum
        from update import Recipe

        sample = Recipe(device, items, "state")
        sample.bind_experts(z, index)
        path = OrderedSum(device, z, sample.prices)
        duration = path.base
    else:
        duration = z.execution_timeline.duration_s if n == 78 else expanded_time(z, device.weights)
    price = round(duration * 1e12)
    m.update(device_ps=price, kind="build", depth=n, seq=index, inside=perf_counter() - t)
    if train is not None:
        if device.compact:
            train(z, duration, sample, path)
        else:
            train(z, duration)
    return m
