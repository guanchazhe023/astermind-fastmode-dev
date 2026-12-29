"""One retained EP device DAG. Only rebind homogeneous single-token Decode.

A change in token counts per replica invalidates the graph, even if the
aggregate count is unchanged. No TTFT or network price is retained.
"""

from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

from device import kp
from routes import ri, draw
from src.serving.kernel_lowering.execution_timeline import build_execution_timeline


def signature(layout, rows):
    if not all(r[0] == "decode" for r in rows):
        return None
    shards = [[] for _ in range(layout.dp)]
    for _, q, h, rank, _ in rows:
        shards[rank].append(q + h)
    return tuple(tuple(v) for v in shards)


class EPGraph:
    def __init__(self, native, result, shards, seq):
        self.layout = native.layout
        if native.ctx._device_resource_order != "source" or native.ctx.host_launch_profiles:
            raise ValueError("source-ordered device-only graph required")
        self.widths = tuple(map(len, shards))
        self.runtime = native.plan.runtime.expert_routing
        self.model = native.plan.model.expert_routing_assumption_semantics_sha256
        self.hardware = native.plan.hardware
        self.plan = result.physical_kernel_plan
        self.static = dict(result.predictions)
        self.groups = []
        self.tokens = None
        groups = {}
        for c in self.plan.calls:
            if c.call_id.endswith(":mlp:routed"):
                if c.source_launches or c.kernel_spec.launch:
                    raise ValueError("unsupported expert launch")
                tokens = c.kernel_spec.shape["tokens"]
                if self.tokens not in (None, tokens):
                    raise ValueError("unequal routed shard shapes")
                self.tokens = tokens
                tag = "routed", c.rank
            elif c.call_id.endswith((":attention:indexer", ":attention:sparse")):
                dp = c.rank // self.layout.tp
                # Empty replicas keep dev's fixed padding, including synthetic
                # attention. A change of active ranks invalidates widths.
                if not shards[dp]:
                    continue
                tag = c.call_id.rsplit(":", 1)[-1], dp
            else:
                continue
            spec = c.kernel_spec
            # Source metadata launches can differ between the first and later layers.
            variants = groups.setdefault(tag, [])
            for known, ids in variants:
                if known == spec:
                    ids.append(c.call_id)
                    break
            else:
                ids = [c.call_id]
                variants.append((spec, ids))
                self.groups.append((tag, spec, ids))
        if not self.tokens:
            raise ValueError("no expert calls")
        self.evaluate(shards, seq, check=result)

    def counts(self, seq):
        d = self.layout
        gid = ri._shared_routing_group_id(
            step_id=f"prefill-0:vllm:{seq}",
            layer_index=3,
            tokens=self.tokens,
            num_experts=256,
            topk=8,
            model_config_sha256=self.model,
            pool_name="prefill-0",
            tensor_parallel_size=d.tp,
            expert_parallel_size=d.ep,
            expert_rank_group=tuple(range(d.ep)),
            expert_placement_strategy="linear",
        )
        return draw(self.runtime, self.tokens, gid)

    def evaluate(self, shards, seq, check=None):
        if tuple(map(len, shards)) != self.widths:
            raise ValueError("shard signature changed")
        start = perf_counter()
        counts = self.counts(seq)
        prices = self.static.copy()
        for (kind, rank), spec, ids in self.groups:
            attrs = dict(spec.attributes)
            shape = dict(spec.shape)
            if kind == "routed":
                owned = set(attrs["owned_experts"])
                local = tuple(x if i in owned else 0 for i, x in enumerate(counts))
                attrs.update(tokens_per_expert=counts, local_tokens_per_expert=local)
            else:
                kv = shards[rank]
                selected = tuple(min(t, 2048) for t in kv)
                attrs["kv_lens"] = kv
                if "selected_kv_lens" in attrs:
                    attrs["selected_kv_lens"] = selected
                shape.update(kv_len=max(kv), topk=max(selected))
            if check and (shape != spec.shape or attrs != spec.attributes):
                raise ValueError(
                    f"EP binding differs at {ids[0]}: {sorted(k for k in attrs if attrs[k] != spec.attributes[k])}"
                )
            new = replace(spec, shape=shape, attributes=attrs)
            price = kp.predict(new, self.hardware[new.hardware_id], "two_step")
            for cid in ids:
                if check and price.t_total_s != prices[cid].t_total_s:
                    raise ValueError(f"EP price differs at {cid}")
                prices[cid] = price
        charged = perf_counter()
        timeline = build_execution_timeline(self.plan, prices, materialize_timeline_details=True)
        if check and timeline.duration_s != check.execution_timeline.duration_s:
            raise ValueError("EP timeline changed")
        end = perf_counter()
        result = SimpleNamespace(
            physical_kernel_plan=self.plan, predictions=prices, execution_timeline=timeline
        )
        return result, dict(
            execute=end - start,
            phases=dict(rebind=charged - start, timeline=end - charged),
            count=len(self.groups),
            logical=self.plan.logical_call_count,
        )
