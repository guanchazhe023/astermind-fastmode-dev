"""Read-only Detail kernel tables for Fast mode, independent of batch reuse.

Coordinates describe physical kernels. An observed time is never the measured
latency of a batch. The communication executor releases inter-satellite events.
"""
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.kernel.kernel_spec import KernelKind, KernelPrediction
from src.serving.kernel_lowering.kernel_predict import predict_kernel_plan

from .kernel_samples import deployment_key, describe


SCHEMA = "astermind.kernel-table.v1"
_ATTN = {"FLASH_ATTN", "EAGER_ATTN", "SPARSE_ATTN", "SPARSE_ATTN_INDEXER"}
_ATTN_SIZES = {"q_len", "kv_len", "q_lens", "kv_lens", "selected_kv_lens",
               "swa_kv_lens", "split_counts", "topk"}
_VECTOR_SIZES = ("element_count", "elements", "rows", "seq_len", "tok", "source_rows")


def coordinate(identity, shape):
    """Select one or two scale variables. Keep categorical axes separate."""
    kind = identity[0]
    fields = dict(shape)
    if kind == "GEMM":
        axes, values = ("m",), (fields.pop("m"), 0)
    elif kind in _ATTN:
        # Decode sweeps along cached tokens. For mixed batches the query
        # length is independent of the history, so both dimensions matter.
        n = fields.get("batch", 1)
        q = fields.get("q_lens", fields.get("q_len", 1) * n)
        kv = fields.get("kv_lens", fields.get("kv_len", 0) * n)
        axes, values = ("query_tokens", "cached_tokens"), (q, kv - q)
        fields = {k: v for k, v in fields.items() if k not in _ATTN_SIZES}
    elif kind in ("FUSED_MOE", "UNFUSED_MOE"):
        # The native forward still samples each layer. Include actual work on
        # this rank, including zero-token experts, rather than just batch size.
        axes = ("active", "local_rows")
        values = fields.pop("active"), fields.pop("local_rows")
        fields.pop("max_rows")
        fields.pop("tokens", None)
    elif kind in ("VECTOR", "KV_CACHE"):
        axis = next((k for k in _VECTOR_SIZES if k in fields), None)
        axes, values = ((axis,), (fields[axis], 0)) if axis else ((), (0, 0))
        fields = {k: v for k, v in fields.items() if k not in _VECTOR_SIZES}
    elif kind == "COMMUNICATION":
        axes, values = ("bytes",), (fields.pop("bytes"), 0)
    else:
        # Other kernel families require an exact physical shape.
        axes, values = (), (0, 0)
    return (identity, tuple(fields.items()), axes), values


def _tuples(obj):
    return tuple(_tuples(v) for v in obj) if isinstance(obj, (list, tuple)) else obj


def _mix(rows):
    """Positive weighted average of the physical cost and resource timings."""
    if len(rows) == 1:
        return rows[0][0]
    weight = sum(n for _, n in rows)
    groups, resources = Counter(), Counter()
    total = launch = 0.
    bottlenecks = set()
    for p, count in rows:
        w = count / weight
        total += p.t_total_s * w
        launch += p.t_launch_s * w
        for k, v in p.t_per_group.items():
            groups[k] += v * w
        for k, v in p.t_per_resource.items():
            resources[k] += v * w
        bottlenecks.add(p.bottleneck_group)
    name = next(iter(bottlenecks)) if len(bottlenecks) == 1 else "mixed"
    return KernelPrediction(total, dict(groups), launch, name, dict(resources))


def _decode(timing):
    total, launch, bottleneck, groups, resources = timing
    return KernelPrediction(total, dict(groups), launch, bottleneck, dict(resources))


def compile_table(deployment, samples):
    """Compress observations of equivalent local work across layers and ranks."""
    groups = defaultdict(lambda: defaultdict(list))
    summary = Counter()
    transfers = Counter()
    for sample in samples:
        summary["schedules"] += 1
        for raw, fields, timing, count in sample["observations"]:
            if timing is None:
                summary["external_calls"] += count
                transfers[_tuples(raw), _tuples(fields)] += count
                continue
            summary["local_calls"] += count
            group, point = coordinate(_tuples(raw), fields)
            groups[group][point].append((_decode(timing), count))
    curves = []
    for key, points in groups.items():
        anchors = []
        for (x, y), rows in sorted(points.items()):
            p = _mix(rows)
            bounds = [r.t_total_s for r, _ in rows]
            anchors.append([x, y, [p.t_total_s, p.t_launch_s, p.bottleneck_group,
                                   dict(p.t_per_group), dict(p.t_per_resource)],
                            sum(n for _, n in rows), min(bounds), max(bounds)])
        curves.append([key, anchors])
        summary["points"] += len(anchors)
    if not curves:
        raise ValueError("no local Detail kernel samples")
    # Retain the discrete payload grid for ISLsim reference runs. No scalar
    # time is substituted for a transfer on a live network.
    return dict(schema=SCHEMA, deployment=deployment, summary=dict(summary), curves=curves,
                transfer_shapes=[[key, shape, n] for (key, shape), n in transfers.items()])


def write_table(path, document):
    from .table_layouts import pack_layouts
    document = pack_layouts(document)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with gzip.open(pending, "wt", encoding="utf-8") as stream:
            json.dump(document, stream, allow_nan=False, separators=(",", ":"))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _blend(x, u, v, a, b):
    if a is None or b is None:
        return None
    return _mix(((a, v-x), (b, x-u)))


def _blend_total(x, u, v, a, b):
    """The same two weights, sum order and divisions as _mix, scalar only."""
    if a is None or b is None:
        return None
    left, right = v - x, x - u
    weight = left + right
    return a * (left / weight) + b * (right / weight)


class _Surface:
    """Piecewise bilinear interpolation inside the measured grid only."""

    def __init__(self, anchors):
        if not anchors:
            raise ValueError("empty offline kernel curve")
        self.grid = {}
        for x, y, value, count, low, high in anchors:
            column = self.grid.setdefault(x, {})
            if y in column or count <= 0 or not 0 <= low <= high:
                raise ValueError("invalid offline kernel anchor")
            column[y] = _decode(value)
        self.xs = sorted(self.grid)
        self.ys = {x: sorted(c) for x, c in self.grid.items()}

        self.support = None
        self._clock_columns = {}

    def clock_column(self, x):
        """Bounded, immutable prices for integer history operands.

        Keep a bounded set of measured columns per physical curve. The
        clock projection is identical to scalar lookup followed by ticks().
        Outside this domain lookup still handles ragged interpolation.
        """
        from astermind.engine.clock import ticks
        if x in self._clock_columns:
            return self._clock_columns[x]
        if len(self._clock_columns) >= 4 or x not in self.grid:
            return None
        ys = self.ys[x]
        if (not all(type(y) is int for y in ys) or len(ys) < 2
                or ys[-1] - ys[0] > 65536
                or sum(len(v) for _, v in self._clock_columns.values()) + ys[-1] - ys[0] + 1 > 131072):
            return None
        column = array("q")
        try:
            for y in range(ys[0], ys[-1]+1):
                column.append(ticks(self._at(x, y, True)))
        except (OverflowError, TypeError):
            return None
        result = ys[0], memoryview(column.tobytes()).cast("q")
        self._clock_columns[x] = result
        return result

    def _at(self, x, y, total_only=False):
        column = self.grid[x]
        if y in column:
            return column[y].t_total_s if total_only else column[y]
        ys = self.ys[x]
        j = bisect_left(ys, y)
        if j == 0 or j == len(ys):
            return None
        u, v = ys[j-1], ys[j]
        if total_only:
            return _blend_total(y, u, v, column[u].t_total_s, column[v].t_total_s)
        return _blend(y, u, v, column[u], column[v])

    def lookup(self, x, y, *, total_only=False):
        value, mode = self._lookup(x, y, total_only)
        if value is None and self.support is not None:
            # Keep old prices, including interpolated ones, byte for byte.
            value, mode = self.support._lookup(x, y, total_only)
            if value is not None:
                return value, "support_" + mode
        return value, mode

    def _lookup(self, x, y, total_only):
        blend = _blend_total if total_only else _blend
        if x in self.grid:
            value = self._at(x, y, total_only)
            if value is not None:
                return value, ("point" if y in self.grid[x] else "linear")
        i = bisect_left(self.xs, x)
        if i == 0 or i == len(self.xs) or x == self.xs[-1]:
            return None, "miss"
        if x not in self.grid:
            u, v = self.xs[i-1], self.xs[i]
            value = blend(x, u, v, self._at(u, y, total_only), self._at(v, y, total_only))
            if value is not None:
                return value, "linear"
        # Ragged two-dimensional grids (e.g. active experts and local rows)
        # need not have a rectangular cell. Use the narrowest pair of columns
        # enclosing the query in a trapezoid. All weights remain nonnegative.
        bracket = None
        for u in reversed(self.xs[:i]):
            for v in self.xs[i + int(x in self.grid):]:
                if bracket and v - u >= bracket[0]:
                    break
                left, right = self.ys[u], self.ys[v]
                low = (v-x)*left[0] + (x-u)*right[0]
                high = (v-x)*left[-1] + (x-u)*right[-1]
                value = (v-u)*y
                if low <= value <= high:
                    f = (value-low) / (high-low) if high > low else 0.
                    bracket = (v-u, u, v, f)
                    break
        if not bracket:
            return None, "miss"
        _, u, v, f = bracket

        def sample(col):
            ys = self.ys[col]
            return self._at(col, ys[0] + f * (ys[-1]-ys[0]), total_only)

        return blend(x, u, v, sample(u), sample(v)), "linear"


class OfflineKernelTable:
    """One immutable kernel table per Cell. Never write replay results into it."""

    isolated_isl = None

    def __init__(self, document, deployment, stats, policy="strict"):
        if document.get("schema") != SCHEMA or not document.get("curves"):
            raise ValueError("invalid offline kernel table")
        if document.get("deployment") != deployment:
            raise ValueError("offline kernel table does not match this deployment")
        if policy not in ("strict", "detail", "family"):
            raise ValueError("kernel table policy must be strict, detail or family")
        self.curves = {_tuples(key): _Surface(anchors) for key, anchors in document["curves"]}
        if len(self.curves) != len(document["curves"]):
            raise ValueError("duplicate offline kernel curve")
        for raw, anchors in document.get("routing_support", ()):
            key = _tuples(raw)
            curve = self.curves.get(key)
            if (curve is None or key[-1] != ("active", "local_rows")
                    or key[0][0] not in ("FUSED_MOE", "UNFUSED_MOE")
                    or curve.support is not None):
                raise ValueError("invalid offline routing support")
            curve.support = _Surface(anchors)
        self.stats, self.policy = stats, policy
        from .table_layouts import expand_layouts
        self.archive = expand_layouts(document).get("graph_archive") if policy in ("strict", "family") else None

    @classmethod
    def load(cls, config, stats):
        from copy import copy
        from pathlib import Path
        from src.serving.backend.vllm_scheduler_process import inline_runtime
        runtime = inline_runtime.get()
        path = Path(config.kernel_table_file).resolve()
        deployment = deployment_key(config)
        policy = config.kernel_table_policy
        # Compare the compressed inputs, including changes at the same path.
        payload = path.read_bytes()
        key = payload, policy
        prototype = runtime.tables.get(key) if runtime is not None else None
        if prototype is None:
            from .table_archive import load_document
            document = load_document(payload)
            prototype = cls(document, deployment, None, policy)
            prototype._deployment = deployment
            prototype.preloaded = {} if runtime is not None else None
            if runtime is not None:
                runtime.tables[key] = prototype
        elif prototype._deployment != deployment:
            raise ValueError("offline kernel table does not match this deployment")
        # Runtime counters, archive consumption and ISL bindings are Cell-local.
        table = copy(prototype)
        table.stats = stats
        if config.isolated_isl_table_file:
            from astermind.engine.comm.isolated_table import IsolatedISLTable
            table.isolated_isl = IsolatedISLTable.load(
                config.isolated_isl_table_file, config.isolated_isl_contract, stats)
        return table

    def predict(self, plan, hardware_by_id, method, memo, *, communication=None, external_ids=None):
        if method != "midlayer":
            raise ValueError("offline kernel table requires midlayer predictions")
        results, seen, prices = {}, {}, {}
        counts = Counter(offline_batches=1)
        for call in plan.calls:
            cid, spec = call.call_id, call.kernel_spec
            if (communication is not None and spec.kind is KernelKind.COMMUNICATION
                    and (external_ids is None or cid in external_ids)):
                results[cid] = communication(cid, spec)
                counts["offline_isl"] += 1
                continue
            found = seen.get(id(spec))
            if found is None:
                group, point = coordinate(*describe(spec))
                key = group, point
                found = prices.get(key)
                if found is None:
                    curve = self.curves.get(group)
                    found = (None, "miss") if curve is None else curve.lookup(*point)
                    prices[key] = found
                seen[id(spec)] = found
            value, mode = found
            if value is None:
                counts["offline_miss"] += 1
                if self.policy == "strict":
                    self.stats.update(counts)
                    raise LookupError(f"offline kernel table miss on {cid}: {coordinate(*describe(spec))}")
            else:
                results[cid] = value
                counts["offline_" + mode] += 1
        self.stats.update(counts)
        if not counts["offline_miss"]:
            return results
        if memo is None:
            # The non-memoized native path ignores prefilled calls.
            from src.serving.kernel_lowering.kernel_predict import KernelPredictionMemo
            memo = KernelPredictionMemo()
        return predict_kernel_plan(plan, hardware_by_id, method, memo, prefilled=results,
                                   communication=communication, external_ids=external_ids)
