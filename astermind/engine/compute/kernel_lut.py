"""Experimental per-execution latency tables, trained only by native predictions."""
from bisect import bisect_left
from collections import Counter, OrderedDict
from dataclasses import replace

from src.kernel.kernel_spec import KernelKind, KernelPrediction
from src.serving.kernel_lowering.kernel_predict import predict_kernel_plan


_ATTENTION = frozenset((KernelKind.FLASH_ATTN, KernelKind.EAGER_ATTN,
                        KernelKind.SPARSE_ATTN, KernelKind.SPARSE_ATTN_INDEXER))
_SUPPORTED = _ATTENTION | {KernelKind.GEMM, KernelKind.VECTOR, KernelKind.KV_CACHE}


def interpolate(a, b, fraction):
    """Keep the native timing breakdown. Never invent source diagnostics."""
    if (a.bottleneck_group != b.bottleneck_group or a.t_launch_s != b.t_launch_s
            or a.t_per_group.keys() != b.t_per_group.keys()
            or a.t_per_resource.keys() != b.t_per_resource.keys()):
        return None

    def mix(x, y):
        return x + fraction * (y - x)

    def blend(xs, ys):
        return {k: mix(v, ys[k]) for k, v in xs.items()}

    return KernelPrediction(mix(a.t_total_s, b.t_total_s),
                            blend(a.t_per_group, b.t_per_group),
                            a.t_launch_s, a.bottleneck_group,
                            blend(a.t_per_resource, b.t_per_resource))


class Curve:
    """Sorted Detail samples. Neither extrapolations nor hits become anchors."""
    __slots__ = ("xs", "ys")

    def __init__(self):
        self.xs, self.ys = [], []

    def lookup(self, x):
        i = bisect_left(self.xs, x)
        if i < len(self.xs) and self.xs[i] == x:
            return self.ys[i], "exact"
        if 0 < i < len(self.xs):
            lo, hi = self.xs[i - 1], self.xs[i]
            if hi - lo <= min(256, lo // 8):
                return interpolate(self.ys[i - 1], self.ys[i], (x - lo) / (hi - lo)), "linear"
        return None, "miss"

    def add(self, x, result):
        i = bisect_left(self.xs, x)
        if i < len(self.xs) and self.xs[i] == x:
            return 0
        self.xs.insert(i, x)
        self.ys.insert(i, replace(result, diagnostics=None) if result.diagnostics else result)
        if len(self.xs) <= 16:
            return 1
        drop = 0 if i > 8 else -1
        self.xs.pop(drop)
        self.ys.pop(drop)
        return 0


def coordinate(spec, context):
    """One physical dimension varies. Match all remaining shape coordinates."""
    kind, shape = spec.kind, spec.shape
    if kind not in _SUPPORTED or spec.transfer is not None:
        return None
    # Detail can price a mathematical program even without a launch selector.
    # Only successful native predictions ever enter a curve. Keep analytical
    # and launch-backed samples apart, even at the same logical shape.
    reason = getattr(spec, "unsupported_reason", None)
    if spec.execution_support != "supported" and reason != "launch_selector_unavailable":
        return None
    phase, history = context
    axis = None
    extra = ()
    if kind is KernelKind.GEMM:
        axis = "m"
    elif kind in _ATTENTION:
        # Decode may shift every sequence by the same offset. Preserve the
        # ragged distribution, batch size and query lengths in the key.
        if all(q == 0 for q in phase):
            axis = "kv_len"
            extra = tuple(k - history[0] for k in history)
        else:
            extra = (phase, history)
    elif kind is KernelKind.KV_CACHE:
        # Inserts and compression can be periodic even at a fixed token count.
        ratio = shape.get("compress_ratio", 1)
        extra = tuple(k % ratio for k in history) if ratio > 1 else ()
    if axis and shape.get(axis, 0) > 0:
        x = shape[axis]
        fixed = tuple((k, v) for k, v in shape.items() if k != axis)
    else:
        x, fixed = 0, tuple(shape.items())
    launch = spec.launch
    program = (reason, getattr(launch, "algorithm", None), getattr(launch, "block", None),
               spec.attributes.get("mathematical_program"), spec.attributes.get("operation"))
    if any(not isinstance(v, (type(None), str, int, tuple)) for v in program):
        return None
    return (kind, spec.hardware_id, spec.dtype, spec.variant, program,
            spec.attributes.get("graph_runtime_mode"), fixed, extra), x


class KernelLUT:
    """A bounded online profile for one model, placement and hardware set."""

    def __init__(self, stats=None, capacity=16384):
        if capacity < 1:
            raise ValueError("positive kernel LUT capacity required")
        self.stats = Counter() if stats is None else stats
        self.capacity = capacity
        self.tables = OrderedDict()
        self.points = 0

    @staticmethod
    def tag(plan, schedule):
        rows = schedule.requests
        if not rows or plan.block_repeats or any(r.phase not in ("prefill", "decode") for r in rows):
            return
        queries = tuple(r.scheduled_tokens if r.phase == "prefill" else 0 for r in rows)
        history = tuple(r.computed_tokens for r in rows)
        object.__setattr__(plan, "_lut_context", (queries, history))

    def predict(self, plan, hardware_by_id, method, memo, *, communication=None, external_ids=None):
        options = dict(communication=communication, external_ids=external_ids)
        context = getattr(plan, "_lut_context", None)
        if context is None or memo is None:
            return predict_kernel_plan(plan, hardware_by_id, method, memo, **options)
        phases = tuple(q > 0 for q in context[0])
        ready, pending = {}, []
        counts = Counter()
        for i, call in enumerate(plan.calls):
            spec = call.kernel_spec
            item = coordinate(spec, context)
            if item is None:
                counts["lut_bypass"] += 1
                continue
            signature, x = item
            key = (method, id(hardware_by_id[spec.hardware_id]), phases, call.pool_name,
                   call.rank, i, signature)
            curve = self.tables.get(key)
            if curve is not None:
                self.tables.move_to_end(key)
                result, mode = curve.lookup(x)
                if result is not None:
                    ready[call.call_id] = result
                    counts["lut_" + mode] += 1
                    continue
            pending.append((call.call_id, key, x))
        # All calls stay visible to FA3 grouping and the execution graph. All
        # communication, including ISL transfers, remains native for every step.
        results = predict_kernel_plan(plan, hardware_by_id, method, memo,
                                      prefilled=ready, **options)
        counts["lut_miss"] += len(pending)
        for cid, key, x in pending:
            curve = self.tables.get(key)
            if curve is None:
                curve = self.tables[key] = Curve()
            self.points += curve.add(x, results[cid])
            while self.points > self.capacity:
                _, evicted = self.tables.popitem(last=False)
                self.points -= len(evicted.xs)
                counts["lut_evictions"] += 1
        self.stats.update(counts)
        return results
