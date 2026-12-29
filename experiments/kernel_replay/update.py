"""Specialize an observed dev kernel plan for pure one-token Decode.

Serving contract: exactly GLM 5.3, fixed TP and stage partition, EP=DP=1, native synchronous
vLLM, seeded expert routing. Each width has its own kernel launch recipe.
There is deliberately no interpolation, full-batch memo, nor GEMM LUT.
"""

from dataclasses import fields, replace
from time import perf_counter
from types import SimpleNamespace

from device import kp, measured
from moe_reuse import uniform_counts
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
        self.attention_cache = {}
        self.path = None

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
            tensor_parallel_size=self.device.tp,
            expert_parallel_size=1,
            expert_rank_group=(rank,),
            expert_placement_strategy="linear",
        )
        # Same group ID and seed as dev. The C path only implements the pinned
        # uniform distribution. Small batches save little from crossing the ABI.
        if (self.device.fast_moe and self.width >= 128
                and rt.distribution == ri._UNIFORM_ROUTING_DISTRIBUTION
                and rt.hot_expert_count is None and rt.hot_expert_weight is None):
            prefix = (
                f"midlayer:{ri._SEEDED_ROUTING_ALGORITHM}:{rt.source_id}:"
                f"{rt.root_seed}:{gid}:{rt.distribution}:None:None:"
            ).encode("utf-8")
            counts = uniform_counts(prefix, self.width)
            if counts is not None:
                return counts
        return ri.seeded_expert_token_counts(
            self.width, 256, 8, source_id=rt.source_id, root_seed=rt.root_seed,
            moe_invocation_id=gid, distribution=rt.distribution,
            hot_expert_count=rt.hot_expert_count, hot_expert_weight=rt.hot_expert_weight,
        )

    def bind_experts(self, z, seq):
        calls = {
            c.call_id.split(":", 4)[-1]: c
            for c in z.physical_kernel_plan.calls
            if c.rank is not None and c.rank % self.device.tp == 0 and ":layer-" in c.call_id
        }

        def item(key):
            call = calls[key]
            return call, z.predictions[call.call_id]

        def time(key):
            return item(key)[1].t_total_s

        self.moe = []
        self.prices = []
        for stage, (layer, mult) in enumerate(self.device.routed):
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
            price = p.t_total_s
            rank = self.device.tp * stage
            if getattr(self.device, "expert_scope", "stage") == "batch":
                # Project the observed rank-zero sample onto the other stages
                # after the native cold trace. Preserve the physical launch.
                if stage == 0:
                    counts = self.histogram(seq, 0)
                    if tuple(c.kernel_spec.attributes["tokens_per_expert"]) != counts:
                        raise ValueError("donor route differs from the selected batch sample")
                attrs = dict(c.kernel_spec.attributes, tokens_per_expert=counts,
                             local_tokens_per_expert=counts)
                c = SimpleNamespace(rank=rank, kernel_spec=replace(c.kernel_spec, attributes=attrs),
                                    source_launches=c.source_launches)
            elif c.rank != rank:
                if not self.device.compact or seq is None or stage < 2:
                    raise ValueError("unexpected routing group")
                counts = self.histogram(seq, rank)
                price = self.expert(c, flag, counts)
                attrs = dict(c.kernel_spec.attributes, tokens_per_expert=counts,
                             local_tokens_per_expert=counts)
                c = SimpleNamespace(rank=rank, kernel_spec=replace(c.kernel_spec, attributes=attrs),
                                    source_launches=c.source_launches)
            self.moe.append((c, mult, flag))
            self.prices.append(price)
        if getattr(self.device, "expert_scope", "stage") == "batch":
            self.prices, _ = self.price_experts([counts] * len(self.moe))
            if abs(self.prices[0] - item(f"layer-{self.device.routed[0][0]}:mlp:routed")[1].t_total_s) > 1e-14:
                raise ValueError("unsupported rank-zero expert price")

    def train(self, z, total_s, sample=None, path=None):
        calls = {
            c.call_id.split(":", 4)[-1]: c
            for c in z.physical_kernel_plan.calls
            if c.rank is not None and c.rank % self.device.tp == 0 and ":layer-" in c.call_id
        }

        def item(key):
            call = calls[key]
            return call, z.predictions[call.call_id]

        self.path = path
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
        if sample is None:
            self.bind_experts(z, None)
        else:
            self.moe, self.prices = sample.moe, sample.prices
        for (_, mult, _), price in zip(self.moe, self.prices, strict=True):
            self.static -= mult * price

    def predict(self, spec):
        return kp.predict(spec, self.hw, "two_step")

    def predict_expert(self, spec):
        if not self.device.fast_moe or getattr(self.device, "independent_moe", False):
            return self.predict(spec)
        return self.device.expert_cache.predict(spec, self.predict)

    def attention(self, kv):
        # A recipe belongs to one immutable model/plan/hardware and exact
        # Decode width. The full ordered KV tuple binds every varying field.
        cached = self.attention_cache.get(kv)
        if cached is not None:
            self.hits += 1
            return cached
        selected = tuple(min(n, 2048) for n in kv)
        costs = []
        for spec, _ in self.attn:
            attrs = dict(spec.attributes, kv_lens=kv)
            if "selected_kv_lens" in attrs:
                attrs.update(selected_kv_lens=selected)
            shape = dict(spec.shape, kv_len=max(kv), topk=max(selected))
            costs.append(self.predict(replace(spec, shape=shape, attributes=attrs)))
        values = tuple(c.t_total_s for c in costs) + (costs[1].t_per_group["schedule_metadata"],)
        if len(self.attention_cache) >= 4096:
            self.attention_cache.clear()
        self.attention_cache[kv] = values
        return values

    def routing(self, seq):
        if getattr(self.device, "expert_scope", "stage") == "batch":
            # Rank 0 is the canonical sample for this step only, even in PP4.
            return [self.histogram(seq, 0)] * len(self.moe)
        return [self.histogram(seq, c.rank) for c, _, _ in self.moe]

    def expert_groups(self):
        """Exact equivalence within a fixed H200/TP/EP1 recipe, no persistent prices."""
        if hasattr(self, "_sources"):
            return self._sources
        signatures, sources = [], []
        for i, (c, _, flag) in enumerate(self.moe):
            spec = c.kernel_spec
            if spec.hardware_id != "nvidia_h200" or spec.attributes["expert_parallel_size"] != 1:
                raise ValueError("batch routing requires the validated H200 EP1 configuration")
            # Only these two fields are overwritten by expert() below. Keep the
            # complete remaining spec including memory context and both launch sets.
            attrs = dict(spec.attributes, tokens_per_expert=(), local_tokens_per_expert=())
            fixed = tuple((f.name, getattr(spec, f.name)) for f in fields(spec) if f.name != "attributes")
            signature = (type(spec), fixed, attrs, c.source_launches, flag)
            sources.append(next((j for j, s in enumerate(signatures) if s == signature), i))
            signatures.append(signature)
        self._sources = tuple(sources)
        return self._sources

    def price_experts(self, hist):
        sources = range(len(self.moe))
        if getattr(self.device, "expert_scope", "stage") == "batch" and not self.device.independent_moe:
            sources = self.expert_groups()
        prices = []
        calls = 0
        for i, ((c, _, flag), h, source) in enumerate(zip(self.moe, hist, sources, strict=True)):
            if source < i and hist[source] == h:
                prices.append(prices[source])
            else:
                prices.append(self.expert(c, flag, h))
                calls += 1
        return prices, calls

    def expert(self, call, flag, counts):
        # Rebind the current histogram before checking individual stage inputs.
        spec = call.kernel_spec
        attrs = dict(spec.attributes, tokens_per_expert=counts, local_tokens_per_expert=counts)
        rebound = SimpleNamespace(
            kernel_spec=replace(spec, attributes=attrs), source_launches=call.source_launches,
            call_id=getattr(call, "call_id", "dev-routed"),
        )
        return kp._predict_bound_fp8_source_call(
            rebound, self.predict_expert, shared_expert_quantizer_in_flight=flag
        ).t_total_s

    def update(self, rows, seq, check=False):
        t = perf_counter()
        if self.path is None or len(self.attn) != 3:
            raise ValueError("Use full for unprojected execution")
        kv = tuple(r[2] + 1 for r in rows)
        before = self.hits
        indexer, first, shared, metadata = self.attention(kv)
        a = perf_counter()
        hist = self.routing(seq)
        if check and any(h != tuple(c.kernel_spec.attributes["tokens_per_expert"])
                         for h, (c, _, _) in zip(hist, self.moe, strict=True)):
            raise ValueError("native dev routing mismatch")
        b = perf_counter()
        experts, calls = self.price_experts(hist)
        end_moe = perf_counter()
        seconds = self.path.evaluate(indexer, first, shared, experts, metadata)
        price = round(seconds * 1e12)
        end = perf_counter()
        return dict(device_ps=price, seq=seq, kind="update", inside=end-t,
                    count=len(self.attn)+calls, moe_calls=calls, attn=a-t, route=b-a,
                    moe=end_moe-b, reduce=end-end_moe, hits=self.hits,
                    exact_attention_hit=self.hits > before, execute=end-t, phases={})


class Incremental:
    def __init__(self, device, mode):
        if mode != "kernel" or not device.compact:
            raise ValueError(mode)
        self.mode = mode
        self.device = device
        self.by_width = {}
        self.offline = frozenset()

    def __call__(self, rows, seq):
        start = perf_counter()
        if not rows or not all(
            p == "decode" and q == 1 and h > 0 and d == 0 and lg == 1 for p, q, h, d, lg in rows
        ):
            return measured(self.device, rows, seq)
        w = len(rows)
        if w in self.by_width:
            result = self.by_width[w].update(rows, seq)
            result["source"] = "offline-decode" if w in self.offline else "online-decode"
            return result
        recipe = Recipe(self.device, w, self.mode)
        price = measured(self.device, rows, seq, train=recipe.train)
        baseline = recipe.update(rows, seq, check=True)
        if price["device_ps"] != baseline["device_ps"]:
            raise RuntimeError(f"training mismatch {price} {baseline}")
        self.by_width[w] = recipe
        price["source"] = "build-decode"
        price["inside"] = perf_counter() - start
        return price
