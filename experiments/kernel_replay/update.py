"""Specialize an observed dev kernel plan for pure one-token Decode.

Serving contract: exactly GLM 5.3, PP=2 or 4, TP=8, EP=DP=1, native synchronous
vLLM, seeded expert routing. Each width has its own kernel launch recipe.
There is deliberately no interpolation, full-batch memo, nor GEMM LUT.
"""

from dataclasses import replace
from math import fsum
from time import perf_counter
from types import SimpleNamespace

from device import kp, measured
from routes import draw
from src.serving.workload import runtime_inputs as ri


class Recipe:
    def __init__(self, device, width, mode):
        self.width = width
        self.device = device
        self.hw = device.plan.hardware["nvidia_h200"]
        self.rt = device.plan.runtime.expert_routing
        self.model = device.plan.model.expert_routing_assumption_semantics_sha256
        self.hits = 0
        self.mode = mode
        self.experts = {}
        self.indexers = {}
        self.sparse = {}
        self.program = None
        self.draws = None
        self.expert_bank = ()

    def histogram(self, seq, rank):
        rt = self.rt
        gid = ri._shared_routing_group_id(
            step_id=f"prefill-0:vllm:{seq}",
            layer_index=3,
            tokens=self.width,
            num_experts=256,
            topk=8,
            model_config_sha256=self.model,
            pool_name="prefill-0",
            tensor_parallel_size=getattr(self.device, "tp", 8),
            expert_parallel_size=1,
            expert_rank_group=(rank,),
            expert_placement_strategy="linear",
        )
        return draw(rt, self.width, gid)

    def histograms(self, seq):
        if getattr(self.device, "batch_experts", False):
            return [self.histogram(seq, 0)] * len(self.moe)
        return [self.histogram(seq, c.rank) for c, _, _ in self.moe]

    def train(self, z, total_s):
        calls = {
            c.call_id.split(":", 4)[-1]: c
            for c in z.physical_kernel_plan.calls
            if c.rank is not None and c.rank % getattr(self.device, "tp", 8) == 0 and ":layer-" in c.call_id
        }

        def item(key):
            call = calls[key]
            return call, z.predictions[call.call_id]

        def time(key):
            return item(key)[1].t_total_s

        self.static = total_s
        self.attn = []
        # For compact PP the first sparse kernel buys metadata once per
        # stage (width-only). The edge correction is in the static part.
        attn = (
            [
                ("0:attention:indexer", 21),
                ("0:attention:sparse", 21),
                ("1:attention:sparse", 57),
            ]
            if self.device.compact
            else [
                ("0:attention:indexer", 21),
                ("0:attention:sparse", self.device.pp),
                ("1:attention:sparse", 21 - self.device.pp),
                ("3:attention:sparse", 57),
            ]
        )
        for k, mult in attn:
            c, p = item("layer-" + k)
            s = c.kernel_spec
            if s.attributes["topk_capacity"] != 2048 or "reused_selection_kv_lens" in s.attributes:
                raise ValueError("unsupported attention layout")
            self.attn.append((s, mult))
            self.static -= mult * p.t_total_s
        self.moe = []
        for layer, mult in self.device.routed:
            prefix = f"layer-{layer}:mlp:"
            c, p = item(prefix + "routed")
            if not kp._bound_fp8_source_call(c):
                raise ValueError("expected dev FP8 experts")
            flag = False
            if kp._concurrent_w1_eligible(c.kernel_spec, self.hw):
                ready = time(prefix + "router") + time(prefix + "route")
                ready += p.t_per_group["fp8_expert/input_fp8_quant"] + p.t_per_group["fp8_expert/moe_fill"]
                shared = time(prefix + "shared:gate-up") + time(prefix + "shared:silu-mul")
                down = item(prefix + "shared:down")[1]
                flag = kp._glm_shared_quantizer_overlaps_w1(
                    ready, shared, down.t_per_group["trtllm_scale_1x128"]
                )
            self.moe.append((c, mult, flag))
            self.static -= mult * p.t_total_s

        if self.mode == "kernel":
            from attention import DecodeAttention

            self.program = DecodeAttention(self)

    def predict(self, spec):
        return kp.predict(spec, self.hw, "two_step")

    def attention(self, kv):
        if self.program is not None:
            value = self.program.evaluate(kv)
            if value is not None:
                return value
        selected = tuple(min(v, 2048) for v in kv)
        parts = []
        # Formula misses use the full ordered lengths for BOTH subgraphs.
        active = self.mode != "delta"
        ikey = skey = kv
        index = self.indexers.get(ikey) if active else None
        sparse = self.sparse.get(skey) if active else None
        if index is not None and sparse is not None:
            return index + sparse
        for i, (s, mult) in enumerate(self.attn):
            if (i == 0 and index is not None) or (i > 0 and sparse is not None):
                continue
            attrs = dict(s.attributes, kv_lens=kv)
            if "selected_kv_lens" in attrs:
                attrs.update(selected_kv_lens=selected)
            shape = dict(s.shape, kv_len=max(kv), topk=max(selected))
            new = replace(s, shape=shape, attributes=attrs)
            price = mult * self.predict(new).t_total_s
            if i == 0:
                index = price
            else:
                parts.append(price)
        if sparse is None:
            sparse = fsum(parts)
        if active:
            if len(self.indexers) >= 4096:
                self.indexers.clear()
            if len(self.sparse) >= 4096:
                self.sparse.clear()
            self.indexers[ikey] = index
            self.sparse[skey] = sparse
        return index + sparse

    def expert(self, call, flag, counts):
        s = call.kernel_spec
        key = None
        if self.mode != "delta":
            # For the supported block-FP8 launch, W1/W2 traffic depends on
            # active experts, total rows (width*8) and padded M tiles. The
            # optional alignment kernel also consumes the busiest bin count.
            launches = dict(call.source_launches)
            tile = int(launches["w1"].tiling.tile_shape["m"])
            t2 = int(launches["w2"].tiling.tile_shape["m"])
            if tile != t2 or s.attributes["expert_parallel_size"] != 1:
                raise ValueError("unsupported expert launch")
            active = 256 - counts.count(0)
            if "_naive_" in launches["w1"].algorithm and "moe_align" not in launches:
                key = (flag, active)
            elif "_aligned_" in launches["w1"].algorithm and "moe_align" in launches:
                padded = sum((n + tile - 1) // tile for n in counts if n)
                key = (flag, active, padded, max(max(counts), (self.width + 3) // 4))
            else:
                key = (flag, counts)
            if key in self.experts:
                self.hits += 1
                return self.experts[key]
        attrs = dict(s.attributes, tokens_per_expert=counts, local_tokens_per_expert=counts)
        rebound = SimpleNamespace(
            kernel_spec=replace(s, attributes=attrs), source_launches=call.source_launches
        )
        price = kp._predict_bound_fp8_source_call(
            rebound, self.predict, shared_expert_quantizer_in_flight=flag
        )
        if key is not None:
            self.experts[key] = price.t_total_s
        return price.t_total_s

    def update(self, rows, seq, check=False):
        t = perf_counter()
        kv = tuple(r[2] + 1 for r in rows)
        prev_misses = self.program.fallbacks if self.program else 0
        prev_hits = getattr(self.program, "hits", 0)
        attention = self.attention(kv)
        attn_path = ("native" if not self.program or self.program.fallbacks > prev_misses
                     else "table" if getattr(self.program, "hits", 0) > prev_hits else "formula")
        a = perf_counter()
        singleton = self.width == 1 and self.mode != "delta" and not check
        draws = None if check else self.draws
        banked = draws is not None and 0 <= seq < len(self.expert_bank)
        if banked:
            # Only the routed MoE contribution. Attention still sees every KV length.
            expert = self.expert_bank[seq]
        elif draws:
            hist = draws.sample(seq)
        elif singleton:
            # Always 8 distinct experts. No per-expert device in this TP-only setup.
            hist = self.singleton
        else:
            hist = self.histograms(seq)
            if self.width == 1:
                self.singleton = hist
        if check:
            for counts, (c, _, _) in zip(hist, self.moe):
                if counts != tuple(c.kernel_spec.attributes["tokens_per_expert"]):
                    raise ValueError("native dev routing mismatch")
        b = perf_counter()
        if banked:
            self.hits += len(self.moe)
        elif draws:
            expert = draws.total(hist)
        elif singleton:
            expert = self.single_price
        else:
            expert = fsum(m * self.expert(c, flag, h) for h, (c, m, flag) in zip(hist, self.moe))
            if self.width == 1:
                self.single_price = expert
        price = round(fsum((self.static, attention, expert)) * 1e12)
        end = perf_counter()
        return {
            "device_ps": price,
            "seq": seq,
            "kind": "update",
            "inside": end - t,
            "count": len(self.attn) + len(self.moe),
            "fallbacks": self.program.fallbacks if self.program else None,
            "attn": a - t,
            "attn_path": attn_path,
            "moe_path": "bank" if banked else "single" if singleton else "online",
            "route": b - a,
            "moe": end - b,
            "hits": self.hits,
            "attn_entries": len(self.indexers),
            "moe_entries": len(self.experts),
            "execute": end - t,
            "phases": {},
        }


class Incremental:
    def __init__(self, device, mode):
        if mode not in ("delta", "state", "pages", "kernel"):
            raise ValueError(mode)
        self.mode = mode
        self.device = device
        self.by_width = {}

    def __call__(self, rows, seq):
        start = perf_counter()
        if not rows or not all(
            p == "decode" and q == 1 and h > 0 and d == 0 and lg == 1 for p, q, h, d, lg in rows
        ):
            return measured(self.device, rows, seq)
        w = len(rows)
        if w in self.by_width:
            return self.by_width[w].update(rows, seq)
        recipe = Recipe(self.device, w, self.mode)
        price = measured(self.device, rows, seq, train=recipe.train)
        baseline = recipe.update(rows, seq, check=True)
        if price["device_ps"] != baseline["device_ps"]:
            raise RuntimeError(f"training mismatch {price} {baseline}")
        self.by_width[w] = recipe
        price["inside"] = perf_counter() - start
        return price
