"""Experimental shape-only GLM-5.3 TP8 projector. No trace-derived plans."""

from collections import defaultdict
from dataclasses import replace
from itertools import accumulate, pairwise
from time import perf_counter
from types import SimpleNamespace

from device import kp
from ordered import critical, metadata_cost, source_types
from packed_step import key
from update import Recipe
from src.serving.kernel_lowering.lower_operator_graph import (
    _select_node_specs,
    select_prepared_expert_source_launches,
)
from src.serving.workload.traced_operators import _indexer_prefill_chunks, _sparse_remap
from src.serving.workload.traced_models import _glm_packed_index_capacity


def packed_input(rows):
    """Obtain the same internal order as the GLM trace without changing the external key."""
    from src.serving.schedule.schedule_step import ScheduledRequest, ScheduleStep
    from src.serving.workload.runtime_inputs import vllm_0_30_source_model_inputs

    requests = tuple(
        ScheduledRequest(
            str(i),
            p,
            q if p == "prefill" else 0,
            q if p == "decode" else 0,
            computed_tokens=h,
            raw_model_output_tokens=lg,
            data_parallel_rank=d,
        )
        for i, (p, q, h, d, lg) in enumerate(rows)
    )
    lengths = tuple(h + q + 1 - lg if p == "prefill" else h for p, q, h, d, lg in rows)
    _, _, spec = vllm_0_30_source_model_inputs(
        ScheduleStep("bind", "prefill-0", requests), embedding_token_ids=None, prompt_lengths=lengths
    )
    return (
        tuple(spec["model_query_lengths"]),
        tuple(rows[i][1] + rows[i][2] for i in spec["request_permutation"]),
        tuple(spec["model_attention_phases"]),
    )


def shape_key(rows):
    if not rows or len(rows) > 64 or rows[-1][0] != "prefill" or key(rows) or any(r[3] for r in rows):
        return None
    ps = sum(x[0] == "prefill" for x in rows)
    if any(x[0] != "decode" or x[1] != 1 for x in rows[:-ps]) or any(
        x[0] != "prefill" or x[1] < 2 for x in rows[-ps:]
    ):
        return None
    T = sum(r[1] for r in rows)
    if T > 8192:
        return None
    return len(rows), ps == len(rows), ("short" if T < 32 else "aligned" if T % 4 == 0 else "padded")


def synthetic(width, pure, alignment):
    total = {"short": 31, "aligned": 4096, "padded": 4093}[alignment]
    p = width if pure else 1
    return (
        [["decode", 1, 512, 0, 1] for _ in range(width - p)]
        + [["prefill", 2, 0, 0, 1] for _ in range(p - 1)]
        + [["prefill", total - (width - p) - 2 * (p - 1), 0, 0, 1]]
    )


def rebind(node, initial, original_width, rows):
    s = dict(node.shape)
    a = dict(node.attributes)
    n = len(rows)
    T = sum(r[1] for r in rows)
    v = node.variant
    suffix = node.node_id.split(":", 4)[4]
    if v.startswith("dsa_"):
        q = tuple(r[1] for r in rows)
        kv = tuple(r[1] + r[2] for r in rows)
        selected = tuple(min(h, 2048) for h in kv)
        s.update(batch=n, q_len=max(q), kv_len=max(kv), topk=max(selected))
        a.update(q_lens=q, kv_lens=kv)
        if "request_phases" in a:
            phases = tuple(r[0] for r in rows)
            a.update(request_phases=phases, source_prefill_chunks=_indexer_prefill_chunks(q, kv, phases))
        if "selected_kv_lens" in a:
            a["selected_kv_lens"] = selected
            if "packed_sparse_remap" in a:
                a["packed_sparse_remap"] = _sparse_remap(
                    q, _glm_packed_index_capacity(8192, 64, 0), s["num_query_heads"], a["indexer_type"], False
                )
    elif suffix.startswith(("target-sampler", "lm-head", "logits-row-select")):
        for field in ("rows", "elements", "m"):
            if field in s:
                s[field] = s[field] // original_width * n
        if "source_rows" in s:
            s["source_rows"] = T
            a["selected_indices"] = tuple(v - 1 for v in accumulate(r[1] for r in rows))
    else:
        for field in ("m", "rows", "elements", "tok", "tokens"):
            if field in s:
                if s[field] % initial:
                    raise ValueError("unsupported extent")
                s[field] = s[field] // initial * T
        if "source_rows" in a:
            a["source_rows"] = T
        if "embedding_token_ids" in a:
            a.update(embedding_token_ids=(42,) * T, index_count=T)
        if "bmm_operand_views" in a:
            b = [list(x) for x in a["bmm_operand_views"]]
            b[0][4] = b[0][4] // initial * T
            b[2][4] = b[2][4] // initial * T
            if suffix.endswith("q-absorb"):
                b[2][0] = T * 1024
                a["c_batch_stride_elements"] = T * 512
            a["bmm_operand_views"] = tuple(tuple(x) for x in b)
        if "mla_q_concat_views" in a:
            b = [list(x) for x in a["mla_q_concat_views"]]
            for item in b:
                item[0] = T
            b[0][4] = T * 1024
            a["mla_q_concat_views"] = tuple(tuple(x) for x in b)
        if "torch213_copy_views" in a:
            a["torch213_copy_views"] = ((T, 6144),) + tuple(a["torch213_copy_views"][1:])
    if v in ("rmsnorm", "add_rmsnorm"):
        a.update(source_batch_invariant=False)
    if v == "dsv32_moe_route":
        a.update(source_grouped_topk="vllm_0_30_cuda_default_fused")
    if node.accepts_bf16_tiled_reference():
        a.update(launch_strategy="heuristic", bf16_gemm_model="tiled_reference")
    return replace(node, shape=s, attributes=a)


class Template:
    def __init__(self, d, pattern):
        if d.tp != 8 or d.pp not in (1, 2, 4) or not d.compact or not d.project:
            raise ValueError("only GLM H200 TP8 PP1/2/4 in project")
        rows = synthetic(*pattern)
        self.T = sum(r[1] for r in rows)
        self.width = len(rows)
        self.pattern = pattern
        self.d = d
        z, meta = d.run(rows, 8200000 + int(pattern[0]) * 2 + int(pattern[1]))
        self.graph = z.workload
        # Critical, positive compute calls only. Preserve interleaving when
        # one operator expands to multiple physical calls. Rank transfers
        # remain the responsibility of the existing wire/flow model.
        self.order = []
        ids = {x.call_id: x for x in z.physical_kernel_plan.calls}
        self.nodes = {}
        self.moe = {}
        for name, t in critical(z):
            x = ids[name]
            node = self.graph._nodes_by_id[x.source_node_ids[0]]
            role = node.node_id.split(":", 4)[-1]
            if role.endswith("mlp:routed"):
                self.moe[role] = x
            self.nodes[role] = node
            self.order.append((role, name[len(node.node_id) :]))
        if len(self.moe) != 2:
            raise ValueError("unexpected experts")
        self.compile = meta

    def price(self, rows, seq, audit=None):
        memo = self.d.ctx._cost_memo
        memo._clear_plan_values()
        try:
            with (
                kp.memory_prediction_source_scope(),
                kp.compute_scope("two_step"),
                kp.prediction_cache_scope(preparation=memo._preparation),
            ):
                return self._price(rows, seq, audit)
        finally:
            memo._clear_plan_values()

    def _price(self, rows, seq, audit):
        if self.pattern != shape_key(rows):
            raise ValueError("shape mismatch")
        d = self.d
        # The adapter fixes token IDs to 42. The underlying input packer,
        # not arrival order, determines the per-request attention lengths.
        self.d.layout.check_rows(rows)
        T = sum(r[1] for r in rows)
        if sum(r[0] == "prefill" for r in rows) > 1:
            query, kv, phases = packed_input(rows)
            rows = tuple((p, q, h - q, 0, 1) for q, h, p in zip(query, kv, phases, strict=True))
            if shape_key(rows) != self.pattern:
                raise ValueError("phase after packing")
        rec = Recipe(d, T, "delta")
        hw = rec.hw
        rec.predict = lambda s: d.ctx._cost_memo.predict(s, hw, "two_step")
        start = perf_counter()
        prices = {}
        specs = {}
        unique = {}
        bind = 0
        for role, node in self.nodes.items():
            if role in self.moe:
                continue
            # Shared-index and full-index attention differ even for the same
            # total row count. In particular has_indexer affects norm and Q.
            norm = role.split(":", 1)[1] if role.startswith("layer-") else role
            family = (
                norm
                if norm.startswith("attention:")
                and norm
                not in ("attention:sparse", "attention:indexer", "attention:fused-q", "attention:norm-rope")
                else role
            )
            if family not in unique:
                t0 = perf_counter()
                n = rebind(node, self.T, self.width, rows)
                p = d.plan
                ss = _select_node_specs(
                    n, self.graph, p.deployment, p.hardware, p.deployment.worker_pools[n.pool_name], hw
                )
                bind += perf_counter() - t0
                unique[family] = [(s, rec.predict(s)) for s in ss]
            for idx, (s, pred) in enumerate(unique[family]):
                suffix = "" if len(unique[family]) == 1 else ":" + str(idx)
                prices[role, suffix] = pred.t_total_s
                specs[role, suffix] = s
                if role == "layer-0:attention:sparse":
                    metadata = metadata_cost(s, pred)
        before = perf_counter()
        moe = []
        shared = rec.histogram(seq, 0) if d.batch_experts else None
        for j in range(d.pp):
            role = "layer-1:mlp:routed" if not j else "layer-2:mlp:routed"
            c = self.moe[role]
            shape = dict(c.kernel_spec.shape, tokens=T)
            counts = shared if shared is not None else rec.histogram(seq, j * d.tp)
            attrs = dict(c.kernel_spec.attributes, tokens_per_expert=counts, local_tokens_per_expert=counts)
            s = replace(c.kernel_spec, shape=shape, attributes=attrs)
            launches = select_prepared_expert_source_launches(
                shape,
                s.dtype,
                dict(routed_weight_dtype="fp8", expert_parallel_size=1),
                hw,
                reference="modular_triton_no_dp_ep_ue8m0",
            )
            new = SimpleNamespace(kernel_spec=s, source_launches=launches)
            moe.append(rec.expert(new, False, counts))
            if j < 2:
                specs[role, ""] = s
                prices[role, ""] = moe[-1]
        if d.pp == 1:
            # The two-stage donor also contains a routed full-indexer layer.
            # In PP1 both routed roles execute in the same TP group.
            prices["layer-2:mlp:routed", ""] = moe[0]
            specs["layer-2:mlp:routed", ""] = specs["layer-1:mlp:routed", ""]
        done = perf_counter()
        layers = defaultdict(list)
        outside = defaultdict(list)
        last = -1
        for role, index in self.order:
            if role.startswith("layer-"):
                group, field = role.split(":", 1)
                last = int(group[6:])
                layers[last].append((field, prices[role, index]))
            else:
                outside[last].append(prices[role, index])
        total = 0.0
        for v in outside[-1]:
            total += v
        types = source_types()
        spans = {}
        for j, (lo, hi) in enumerate(pairwise(accumulate(d.original, initial=0))):
            if j:
                for v in outside[1]:
                    total += v
            for i in range(lo, hi):
                k = 0 if i < 3 else (2 if types[i] == "full" else 1)
                flags = j, k, i == lo, i == 0
                if flags not in spans:
                    span = []
                    for field, v in layers[k]:
                        if field == "input-norm" and i:
                            v = prices["layer-1:input-norm", ""]
                        if field == "attention:sparse" and types[i] == "full":
                            v = prices["layer-0:attention:sparse", ""] - (0 if i == lo else metadata)
                        if field == "mlp:routed":
                            v = moe[j]
                        span.append(v)
                    spans[flags] = span
                for v in spans[flags]:
                    total += v
        for v in outside[2]:
            total += v
        if audit is not None:
            audit.update(specs=specs, prices=prices)
        return dict(
            device_ps=round(total * 1e12),
            inside=perf_counter() - start,
            kind="shape",
            seq=seq,
            bind=bind,
            kernels=before - start - bind,
            moe=done - before,
        )


class ShapeProjection:
    """Online templates for project, with conservative fallback to the three-layer path."""

    def __init__(self, projection):
        self.projection = projection
        self.templates = {}

    def __call__(self, rows, seq):
        self.projection.layout.check_rows(rows)
        sk = shape_key(rows)
        if sk is None:
            response = self.projection(rows, seq)
            if response["kind"] == "build" and not key(rows) and any(r[0] == "prefill" for r in rows):
                response["kind"] = "shape_fallback"
            return response
        start = perf_counter()
        cold = sk not in self.templates
        if cold:
            self.templates[sk] = Template(self.projection.device, sk)
        build_s = perf_counter() - start if cold else 0.0
        response = self.templates[sk].price(rows, seq)
        response["shape_build"] = build_s
        response["inside"] = perf_counter() - start
        response["kind"] = "shape_cold" if cold else "shape"
        return response
