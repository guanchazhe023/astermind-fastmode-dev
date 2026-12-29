"""Keep dev's floating-point addition order for representative builds and packed updates.

A weighted sum of three spans and the sequential additions of the critical
kernels can straddle a half-picosecond. Bind short vectors of *prices* from
the observed representative DAG, including the first sparse metadata, then
add in the order of the original GLM layers. No additional graph, launch or
kernel evaluation is needed. Warm Decode uses grouped sums except near rounding boundaries.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import accumulate, pairwise

from device import _LAYER, a


@lru_cache(maxsize=1)
def source_types():
    m = a.load_model_config(a.MODEL)
    if m.num_hidden_layers != 78 or m.num_dense_layers != 3 or m.indexer_types.count("full") != 21:
        raise ValueError("unsupported indexer layout")
    return tuple(m.indexer_types)


def critical(z):
    # Multiple ranks can finish a collective at the same time. Only a single
    # contiguous predecessor chain is used. The aggregate must be verified.
    end = z.execution_timeline.duration_s
    chain = []
    for iv in sorted(z.execution_timeline.intervals, key=lambda x: x.end_time_s, reverse=True):
        if iv.end_time_s == end and iv.start_time_s < end:
            t = z.predictions[iv.call_id].t_total_s
            if iv.start_time_s + t != end:
                raise ValueError("unsupported non-additive kernel time")
            chain.append((iv.call_id, t))
            end = iv.start_time_s
    if end != 0:
        raise ValueError("incomplete critical path")
    return reversed(chain)


class OrderedSum:
    def __init__(self, d, z, experts):
        if not d.compact:
            raise ValueError("requires compact device")
        stages = tuple(accumulate(d.original, initial=0))
        layers = defaultdict(list)
        outside = defaultdict(list)
        last = -1
        for name, v in critical(z):
            m = _LAYER.search(name)
            if m:
                i = int(m[1])
                if i not in (last, last + 1):
                    raise ValueError("non-serial layers")
                last = i
                layers[i].append((name[m.end() :], v))
            else:
                outside[last].append(v)
        if last != d.size - 1 or len(outside[1]) != 2 or d.size != 3 or len(experts) != d.pp:
            raise ValueError("expected two receiver copies per pipeline boundary")
        self.first = dict(layers[0])
        self.shared = dict(layers[1])
        self.experts = experts
        self.metadata = next(
            z.predictions[c.call_id].t_per_group["schedule_metadata"]
            for c in z.physical_kernel_plan.calls
            if c.rank == 0 and c.call_id.endswith(":layer-0:attention:sparse")
        )
        self.sparse = self.first["attention:sparse"]
        self.ordinary = self.shared["attention:sparse"]
        self.indexer = self.first["attention:indexer"]
        types = source_types()
        self.steps = []
        self.vectors = []
        self.patches = []

        def boundary(i):
            self.steps.append(len(self.vectors))
            self.vectors.append(outside[i])

        boundary(-1)
        templates = {}
        for stage, (begin, end) in enumerate(pairwise(stages)):
            if types[begin] != "full":
                raise ValueError("first stage indexer not full")
            if stage:
                boundary(1)  # one pair of local receive copies per physical boundary
            for i in range(begin, end):
                dense = i < 3
                first = i == begin
                full = types[i] == "full"
                index = 0 if dense else 2 if full else 1
                key = (stage, index, first)
                if key not in templates:
                    templates[key] = len(self.vectors)
                    vector = []
                    for field, t in layers[index]:
                        if field == "input-norm" and i:
                            t = self.shared["input-norm"]
                        if field == "attention:indexer":
                            self.patches.append((vector, len(vector), 0))
                        if field == "attention:sparse":
                            self.patches.append((vector, len(vector), 1 if first else (3 + d.pp if full else 2)))
                        if field == "mlp:routed":
                            self.patches.append((vector, len(vector), 3 + stage))
                        vector.append(t)
                    self.vectors.append(vector)
                self.steps.append(templates[key])
        boundary(d.size - 1)
        self.order = [self.vectors[k] for k in self.steps]
        self.base = self.evaluate(self.indexer, self.sparse, self.ordinary, self.experts)

    def evaluate(self, indexer, first, ordinary, experts, metadata=None):
        # A non-leading full indexer still carries TopK overhead. Only its
        # schedule setup disappears. Shared indexers have a different cost.
        rest = first - (self.metadata if metadata is None else metadata)
        bind = (indexer, first, ordinary, *experts, rest)
        for group, index, source in self.patches:
            group[index] = bind[source]
        total = 0.0
        # Explicit additions match ExecutionTimeline. Python 3.12 sum() is
        # compensated and intentionally does not use that rounding order.
        for group in self.order:
            for price in group:
                total += price
        return total

    def freeze(self):
        # Preserve aliases without serializing executable objects or a full DAG.
        lookup = {id(v): j for j, v in enumerate(self.vectors)}
        return {
            "metadata": self.metadata,
            "steps": self.steps,
            "vectors": self.vectors,
            "patches": [(lookup[id(v)], i, src) for v, i, src in self.patches],
        }

    @classmethod
    def restore(cls, d, entry):
        obj = cls.__new__(cls)
        obj.metadata = entry["metadata"]
        obj.steps = entry["steps"]
        obj.vectors = entry["vectors"]
        obj.order = [obj.vectors[i] for i in obj.steps]
        obj.patches = [(obj.vectors[j], i, k) for j, i, k in entry["patches"]]
        if len(obj.order) != 78 + d.pp + 1 or sum(map(len, obj.order)) > 3800:
            raise ValueError("unsupported GLM critical path")
        return obj

    @staticmethod
    def checked(grouped, sequential):
        # A change larger than floating point summation error is a structural
        # failure, not a rounding correction.
        if abs(grouped - sequential) > max(1e-15, abs(sequential) * 2e-12):
            raise ArithmeticError(f"ordered path changed service time {grouped} vs {sequential}")
        return round(sequential * 1e12)
