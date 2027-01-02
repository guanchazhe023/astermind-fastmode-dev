"""Symbolic transformer forward. Only model mathematics belongs here.

Linear maps are written in checkpoint orientation [out, in]. A contraction
can expose multiple named axes on either side. In particular, MLA expands
the cached latent space mathematically even when a backend absorbs those
matrices into the query and output. Neither choice allocates physical KV.
"""

from math import prod

from .model_config import ModelConfig
from .symbolic_model_graph import SymbolicModelGraph, LogicalOp, LogicalValue, Routing


class _Forward:
    def __init__(self, model, draft_layer=None):
        self.m = model
        self.h = model.hidden_size
        self.dtype = model.compute_dtype
        self.draft_layer = draft_layer
        self.layer = None
        self.inputs = []
        self.ops = []
        self.outputs = []
        self.states = {}
        self.indices = None
        self.condition = "always"
        self.ids = self.input("token_ids", ("T",), "query")
        self.positions = self.input("positions", ("T",), "query")
        self.samples = self.input("sample_rows", ("S",), "sample")
        self.writes = self.input("write_rows", ("W",), "write")
        self.lengths = tuple(self.input(key, ("B",), "request", "int32")
                             for key in ("q_lens", "kv_lens", "phases"))

    def name(self, local):
        return local if self.layer is None else f"layers.{self.layer}.{local}"

    def input(self, name, shape, axes, dtype="int64"):
        value = LogicalValue(name, dtype, shape, tuple(axes.split()), kind="input")
        self.inputs.append(value)
        return value

    def weight(self, name, shape, axes, dtype=None, *, alias=None):
        m = self.m
        dtype = self.dtype if dtype is None else dtype
        # FP8 block shape is validated at config load. V4 routed FP4 uses
        # groups of 32 independently of ordinary linear block quantization.
        group = None
        if dtype == "fp8":
            group = m.weight_group_size or 128
        elif dtype == "fp4":
            group = 32
        elif dtype in ("int4", "mxfp4"):
            group = m.weight_group_size
        value = LogicalValue(self.name(name), dtype, shape, tuple(axes.split()), alias, "parameter", group)
        self.inputs.append(value)
        return value

    def tensor(self, name, shape, axes, dtype=None):
        return LogicalValue(self.name(name), self.dtype if dtype is None else dtype,
                            shape, tuple(axes.split()))

    def emit(self, role, name, args, results, **options):
        if self.condition != "always":
            options["condition"] = self.condition
        op_name = results[0].name if name is None else self.name(name)
        self.ops.append(LogicalOp(op_name, role, self.layer, tuple(v.name for v in args),
                                  results, **options))
        return results

    def one(self, role, name, args, shape, axes, *, dtype=None, **options):
        result = self.tensor(name, shape, axes, dtype)
        self.emit(role, name, args, (result,), **options)
        return result

    def hidden(self, role, name, args, **options):
        return self.one(role, name, args, ("T", self.h), "query hidden", **options)

    def state(self, name, shape, axes, dtype=None, group=None):
        value = LogicalValue(self.name(name + ".0"), self.dtype if dtype is None else dtype,
                             shape, tuple(axes.split()), None, "state", group)
        self.inputs.append(value)
        return value

    def write(self, state):
        root, _, version = state.name.rpartition(".")
        result = LogicalValue(f"{root}.{int(version) + 1}", state.dtype, state.shape,
                              state.axes, state.name, "state", state.group_size)
        self.states[root] = result.name
        return result

    def update(self, state, *values, variant, rows=None, positions=None):
        result = self.write(state)
        args = (state, *values, self.positions if positions is None else positions,
                self.writes if rows is None else rows, *self.lengths)
        self.emit("kv_update", None, args, (result,), variant=variant)
        return result

    def norm(self, x, name):
        weight = self.weight(name + ".weight", (x.shape[-1],), x.axes[-1])
        return self.one("norm", name, (x, weight), x.shape, " ".join(x.axes),
                        variant="rms", constants=(self.m.rms_norm_eps,))

    def linear(self, x, role, name, shape, axes, *, dtype=None, bias=False, condition="always", ratio=1):
        width = prod(x.shape[1:])
        out = prod(shape)
        if dtype is None:
            dtype = self.m.weight_dtype_for_module("model." + self.name(name), "Linear")
        args = [x, self.weight(name + ".weight", (out, width), "output input", dtype)]
        if bias:
            args.append(self.weight(name + ".bias", (out,), "output"))
        return self.one(role, name, args, (x.shape[0], *shape), x.axes[0] + " " + axes,
                        condition=condition, ratio=ratio)

    def rope(self, x, name, width, *, inverse=False, condition="always", ratio=1):
        return self.one("rope", name, (x, self.positions), x.shape, " ".join(x.axes),
                        variant=self.m.rope_scaling_type, constants=(-width if inverse else width,),
                        condition=condition, ratio=ratio)

    def index_query(self, q, weights, *, condition="always", ratio=1):
        """Scale each FP8 query head independently and fold its scale into the score."""
        return self.emit("index_quant", "index_quant", (q, weights), (
            LogicalValue(self.name("index_q_fp8"), "fp8", q.shape, q.axes, group_size=q.shape[-1]),
            self.tensor("index_weights_fp32", weights.shape, "query index_heads", "fp32")),
            variant="fold_scale", condition=condition, ratio=ratio)

    def gqa(self, x):
        m = self.m
        heads, kv_heads, dim = m.num_attention_heads, m.num_key_value_heads, m.head_dim
        operands = [x]
        results = []
        for part, count in (("q", heads), ("k", kv_heads), ("v", kv_heads)):
            name = f"self_attn.{part}_proj"
            dtype = m.weight_dtype_for_module("model." + self.name(name), "Linear")
            operands.append(self.weight(name + ".weight", (count * dim, self.h), "output input", dtype))
            if m.attention_bias:
                operands.append(self.weight(name + ".bias", (count * dim,), "output"))
            results.append(self.tensor(name, ("T", count, dim),
                                       "query heads channel" if part == "q" else "query kv_heads channel"))
        q, k, v = self.emit("qkv_proj", "self_attn.qkv_proj", operands, tuple(results))
        if m.qk_norm:
            q, k = self.norm(q, "self_attn.q_norm"), self.norm(k, "self_attn.k_norm")
        width = dim if m.rotary_dim is None else m.rotary_dim
        q, k = self.rope(q, "q_rope", width), self.rope(k, "k_rope", width)
        cache = self.state("kv", ("K", 2, kv_heads, dim), "context key_value kv_heads channel")
        cache = self.update(cache, k, v, variant="gqa")
        output = self.one("attention", "attention", (q, cache, *self.lengths),
                          q.shape, "query heads channel", variant="gqa")
        return self.linear(output, "o_proj", "self_attn.o_proj", (self.h,), "hidden")

    def indexer(self, x, latent, kind):
        m = self.m
        recurrent = self.draft_layer is not None and m.index_share_for_mtp_iteration
        if recurrent:
            self.condition = "fresh_index"
        width, heads = m.index_head_dim, m.index_n_heads
        prefix = "self_attn.indexer."
        key = self.linear(x, "indexer_wk", prefix + "wk", (width,), "index_channel", dtype=self.dtype)
        affine = tuple(self.weight(prefix + "k_norm." + part, (width,), "index_channel", "fp32")
                       for part in ("weight", "bias"))
        key = self.one("norm", prefix + "k_norm", (key, *affine), key.shape, "query index_channel",
                       variant="layer")
        q = self.linear(latent, "indexer_wq_b", prefix + "wq_b", (heads, width),
                        "index_heads index_channel")
        weights = self.linear(x, "indexer_weights_proj", prefix + "weights_proj",
                              (heads,), "index_heads", dtype=self.dtype)
        if kind == "dsa_mla":
            key = self.rope(key, "index_k_rope", m.qk_rope_head_dim)
            q = self.rope(q, "index_q_rope", m.qk_rope_head_dim)
        q, weights = self.index_query(q, weights)
        state = self.state("index_cache", ("K", width), "context index_channel", "fp8", 128)
        state = self.update(state, key, variant="index")
        self.indices = self.one("indexer", "indices", (q, state, weights, *self.lengths),
                                ("T", m.index_topk), "query selection", dtype="int32",
                                variant="causal_topk", condition=(
                                    "sparse" if kind == "dsa_mla" and self.draft_layer is None else "always"))
        if recurrent:
            self.outputs.append(self.indices.name)
            self.condition = "always"

    def mla(self, x, kind):
        m = self.m
        heads, rank, pe = m.num_attention_heads, m.kv_lora_rank, m.qk_rope_head_dim
        latent = self.linear(x, "q_a_proj", "self_attn.q_a_proj", (m.q_lora_rank,), "q_latent")
        latent = self.norm(latent, "self_attn.q_a_layernorm")
        q = self.linear(latent, "q_b_proj", "self_attn.q_b_proj", (heads, m.head_dim), "heads channel")
        packed = self.linear(x, "kv_a_proj_with_mqa", "self_attn.kv_a_proj_with_mqa",
                             (rank + pe,), "latent_and_pe")
        kv, pos = self.emit("split", "kv_split", (packed,), (
            LogicalValue(self.name("kv_latent"), self.dtype, ("T", rank), ("query", "kv_latent"), packed.name),
            LogicalValue(self.name("k_pe"), self.dtype, ("T", pe), ("query", "pe"), packed.name)))
        kv = self.norm(kv, "self_attn.kv_a_layernorm")
        if kind in ("mla", "dsa_mla"):
            q, pos = self.rope(q, "q_rope", pe), self.rope(pos, "k_rope", pe)
        cache = self.state("latent_cache", ("K", rank + pe), "context latent_and_pe")
        cache = self.update(cache, kv, pos, variant="latent_and_pe")
        # Only the first rank coordinates enter the expansion. The PE tail
        # is shared across heads and consumed by attention without expansion.
        expanded = m.qk_nope_head_dim + m.v_head_dim
        path = "self_attn.kv_b_proj"
        weight = self.weight(path + ".weight", (heads * expanded, rank), "output kv_latent",
                             m.weight_dtype_for_module("model." + self.name(path), "Linear"))
        split = self.one("kv_b_proj", path, (cache, weight), ("K", heads, expanded),
                         "context heads key_and_value", constants=(m.qk_nope_head_dim, m.v_head_dim))
        args = [q, split, cache, *self.lengths]
        if kind in ("dsa_mla", "gated_dsa"):
            if kind == "gated_dsa" or self.draft_layer is not None or m.indexer_types[self.layer] == "full":
                self.indexer(x, latent, kind)
            if self.indices is None:
                raise ValueError(f"layer {self.layer}: shared DSA has no preceding indexer")
            args.append(self.indices)
            if self.draft_layer is not None and m.index_share_for_mtp_iteration:
                args.append(self.input("retained_indices", ("T", m.index_topk), "query selection", "int32"))
        out = self.one("attention", "attention", args, ("T", heads, m.v_head_dim),
                       "query heads value", variant=kind)
        if m.kimi_k3_semantics is not None and m.kimi_k3_semantics.mla_use_output_gate:
            gate = self.linear(x, "g_proj", "self_attn.g_proj", (heads, m.v_head_dim), "heads value")
            out = self.one("gate", "output_gate", (out, gate), out.shape, "query heads value", variant="sigmoid")
        return self.linear(out, "o_proj", "self_attn.o_proj", (self.h,), "hidden")

    def activation(self):
        m = self.m
        if m.kimi_k3_semantics is not None:
            s = m.kimi_k3_semantics
            return "situ", (s.activation_situ_beta, s.activation_situ_linear_beta)
        if m.hidden_act != "silu":
            raise ValueError(f"unsupported gated activation {m.hidden_act!r}")
        return "swiglu", (m.swiglu_limit,) if m.swiglu_limit else ()

    def dense(self, x, *, shared=False):
        m = self.m
        width = m.num_shared_experts * m.moe_intermediate_size if shared else m.intermediate_size
        prefix = "mlp.shared_experts." if shared else "mlp."
        pair = self.linear(x, "gate_up_proj", prefix + "gate_up_proj", (2, width), "gate_up intermediate",
                           bias=m.mlp_bias)
        variant, constants = self.activation()
        active = self.one("activation", prefix + "activation", (pair,), ("T", width), "query intermediate",
                          variant=variant, constants=constants)
        return self.linear(active, "down_proj", prefix + "down_proj", (self.h,), "hidden", bias=m.mlp_bias)

    def routing(self):
        m, target = self.m, self.m.target_semantics
        if target is not None:
            return Routing(m.num_experts, m.num_experts_per_tok, target.moe_score_function,
                           target.moe_group_count, target.moe_topk_group_count,
                           target.moe_normalize_topk_probability, m.routed_scaling_factor), target.moe_router_dtype
        if m.kimi_k3_semantics is not None:
            return Routing(m.num_experts, m.num_experts_per_tok, "sigmoid", 1, 1, True,
                           m.routed_scaling_factor), m.kimi_k3_semantics.moe_router_dtype
        grouped = m.moe_group_count is not None
        return Routing(m.num_experts, m.num_experts_per_tok, "sigmoid" if grouped else "softmax",
                       m.moe_group_count if grouped else 1, m.moe_topk_group_count if grouped else 1,
                       m.moe_normalize_topk_probability, m.routed_scaling_factor), self.dtype

    def ffn(self, x):
        m = self.m
        use_moe = (m.layer_uses_moe(self.layer) if self.draft_layer is None
                   else m.mtp_layer_uses_moe(self.layer - m.num_hidden_layers))
        if not use_moe:
            return self.dense(x)
        spec, dtype = self.routing()
        e, k, width = spec.experts, spec.topk, m.moe_intermediate_size
        router = self.weight("mlp.gate.weight", (e, self.h), "expert hidden")
        scores = self.one("router", "router", (x, router), ("T", e), "query expert", dtype=dtype)
        args = [scores]
        if self.layer < m.num_hash_layers:
            args.extend((self.ids, self.weight("mlp.gate.tid2eid", (m.vocab_size, k), "vocab choice", "int32")))
            method = "hash"
        elif spec.score != "softmax":
            args.append(self.weight("mlp.gate.e_score_correction_bias", (e,), "expert", "fp32"))
            method = "noaux_tc"
        else:
            method = "topk"
        ids, weights = self.emit("topk", "routing", args, (
            self.tensor("expert_ids", ("T", k), "query choice", "int32"),
            self.tensor("expert_weights", ("T", k), "query choice", "fp32")), variant=method, routing=spec)
        source = m.kimi_k3_semantics
        if source is None:
            routed = x
        else:
            routed = self.linear(x, "routed_expert_down_proj", "mlp.routed_expert_down_proj",
                                 (source.routed_expert_hidden_size,), "latent")
        hidden = routed.shape[1]
        params = []
        for name, shape, axes in (("gate_up_proj", (e, 2 * width, hidden), "expert gate_up input"),
                                  ("down_proj", (e, hidden, width), "expert output intermediate")):
            path = self.name(f"mlp.experts.0.{name}")
            dtype = m.expert_dtype or m.weight_dtype_for_module(
                "model." + path, "RoutedExperts" if source is not None else "Linear")
            params.append(self.weight(f"mlp.experts.{name}.weight", shape, axes, dtype))
        variant, constants = self.activation()
        active = self.one("experts", "experts", (routed, ids, *params), ("T", k, hidden),
                          "query choice channel", variant=variant, constants=constants)
        mixed = self.one("combine", "weighted_sum", (active, weights), routed.shape,
                         " ".join(routed.axes), variant="weighted_sum")
        if source is not None:
            if source.latent_moe_use_norm:
                mixed = self.norm(mixed, "mlp.routed_expert_norm")
            mixed = self.linear(mixed, "routed_expert_up_proj", "mlp.routed_expert_up_proj",
                                (self.h,), "hidden")
        if m.num_shared_experts:
            mixed = self.hidden("combine", "shared_sum", (mixed, self.dense(x, shared=True)), variant="add")
        return mixed

    def ordinary(self, x, layers):
        residual = None
        for layer in layers:
            self.layer = layer
            if residual is not None:
                x = self.hidden("residual", "input_sum", (x, residual))
            residual = x
            x = self.norm(x, "input_layernorm")
            x = self.gqa(x) if self.m.attention_layout == "standard_gqa" else self.mla(x, self.m.attention_layout)
            residual = self.hidden("residual", "post_attention_sum", (x, residual))
            x = self.ffn(self.norm(residual, "post_attention_layernorm"))
        return self.hidden("residual", "output_sum", (x, residual))

    def kda(self, x):
        source = self.m.kimi_k3_semantics
        n, d, kernel = source.kda_num_heads, source.kda_head_dim, source.short_conv_kernel_size
        weight = self.weight("in_proj_qkvgfab.weight", (4 * n * d + d + n, self.h), "output hidden")
        qkv, gate, low, beta = self.emit("in_proj_qkvgfab", "kda_inputs", (x, weight), (
            self.tensor("qkv", ("T", 3, n, d), "query qkv heads channel"),
            self.tensor("gate", ("T", n, d), "query heads channel"),
            self.tensor("f_a", ("T", d), "query channel"),
            self.tensor("beta", ("T", n), "query heads")))
        decay = self.linear(low, "f_b_proj", "f_b_proj", (n, d), "heads channel")
        tail = self.state("conv_state", ("B", 3, n, d, kernel - 1), "request qkv heads channel history")
        filters = self.weight("conv1d.weight", (3, n, d, kernel), "qkv heads channel tap", "fp32")
        convolved, _ = self.emit("convolution", "short_conv", (qkv, tail, filters, *self.lengths), (
            self.tensor("convolved", qkv.shape, "query qkv heads channel"), self.write(tail)),
            variant="causal_silu")
        matrix = self.state("recurrent", ("B", n, d, d), "request heads key value", "fp32")
        bias = self.weight("dt_bias", (n, d), "heads channel", "fp32")
        a = self.weight("A_log", (n,), "heads", "fp32")
        output, _ = self.emit("recurrence", "delta", (convolved, decay, beta, bias, a, matrix, *self.lengths), (
            self.tensor("delta", gate.shape, "query heads channel"), self.write(matrix)),
            variant="kda", constants=(source.gate_lower_bound,))
        norm = self.norm(output, "o_norm")
        gated = self.one("gate", "output_gate", (norm, gate), gate.shape, "query heads channel", variant="sigmoid")
        return self.linear(gated, "o_proj", "self_attn.o_proj", (self.h,), "hidden")

    def hybrid(self, x, layers):
        """AttnRes reads all completed blocks plus the current prefix sum."""
        source = self.m.kimi_k3_semantics
        blocks = []

        def attend(prefix, name):
            norm = self.weight(name + ".norm", (self.h,), "hidden")
            proj = self.weight(name + ".proj", (self.h,), "hidden")
            return self.hidden("attention_residual", name, (prefix, *blocks, norm, proj),
                               constants=(source.rms_norm_eps,))

        prefix = None
        for layer in layers:
            self.layer = layer
            # The embedding initializes the first block. A pending MLP
            # delta exists only after a decoder layer has run.
            prefix = (self.hidden("residual", "prefix", (x,), variant="initialize") if prefix is None
                      else self.hidden("residual", "prefix", (prefix, x)))
            x = attend(prefix, "attention_res")
            if layer % source.attention_residual_block_size == 0:
                blocks.append(prefix)
                prefix = None
            x = self.norm(x, "input_layernorm")
            kind = source.layer_attention_types[layer]
            x = self.kda(x) if kind == "kda" else self.mla(x, kind)
            prefix = x if prefix is None else self.hidden("residual", "post_attention_sum", (prefix, x))
            x = self.ffn(self.norm(attend(prefix, "mlp_res"), "post_attention_layernorm"))
        self.layer = None
        return attend(self.hidden("residual", "output_sum", (prefix, x)), "output_attn_res")

    def compress(self, x, ratio, width, name):
        """A sliding gate history produces one latent per completed group."""
        overlap = 2 if ratio == 4 else 1
        v41 = self.m.v41_semantics is not None
        projection = (ratio if v41 else 2 * overlap) * width
        args = [x, self.weight(name + ".projection", (projection, self.h), "output hidden"),
                self.weight(name + ".norm", (width,), "channel")]
        if not v41:
            args.append(self.weight(name + ".ape", (ratio, overlap * width), "offset channel", "fp32"))
        outputs = [self.tensor(name + ".rows", (f"new:{ratio}", width), "compressed channel")]
        if ratio > 1:
            history = self.state(name + ".history", (f"window:{ratio * overlap}", projection),
                                 "window projection", "fp32")
            args.append(history)
            outputs.append(self.write(history))
        self.emit("compress", name, (*args, self.positions, self.writes, *self.lengths), tuple(outputs),
                  variant="gated" if v41 else "gated_ape", ratio=ratio,
                  constants=(self.m.compress_rope_theta,))
        return outputs[0]

    def compressed_attention(self, x, latent, ratio):
        m, source = self.m, self.m.v41_semantics
        layer = self.layer
        kv_source = source is None or layer in source.kv_source_layer_ids
        index_source = ratio == 4 if source is None else layer in source.index_source_layer_ids
        if kv_source:
            compressed = self.compress(x, ratio, m.head_dim, "compressor")
            cache = self.state("compressed", (f"compressed:{ratio}", m.head_dim), "compressed channel")
            self.compressed = self.update(cache, compressed, variant="compressed")
            self.indices = None
            if index_source:
                if source is None:
                    key = self.compress(x, ratio, m.index_head_dim, "index_compressor")
                else:
                    key = self.linear(compressed, "indexer_wk", "indexer.wk", (m.index_head_dim,),
                                      "index_channel", dtype=self.dtype)
                    key = self.norm(key, "indexer.k_norm")
                cache = self.state("index_cache", (f"compressed:{ratio}", m.index_head_dim),
                                   "compressed index_channel", "fp8", 128)
                self.index_cache = self.update(cache, key, variant="compressed_index")
        if self.compressed is None or self.compressed.shape[0] != f"compressed:{ratio}":
            raise ValueError(f"layer {layer} needs a matching compressed KV source")
        if index_source:
            q = self.linear(latent, "indexer_wq_b", "indexer.wq_b", (m.index_n_heads, m.index_head_dim),
                            "index_heads index_channel", condition="score", ratio=ratio)
            weights = self.linear(x, "indexer_weights_proj", "indexer.weights_proj", (m.index_n_heads,),
                                  "index_heads", dtype=self.dtype)
            q = self.rope(q, "index_q_rope", m.qk_rope_head_dim, condition="score", ratio=ratio)
            q, weights = self.index_query(q, weights, condition="score", ratio=ratio)
            args = [self.positions, *self.lengths, self.index_cache, q, weights]
            if source is not None and layer >= source.candidate_source_layer_id:
                if layer == source.candidate_source_layer_id:
                    self.candidates = self.one("candidates", "candidate_blocks", tuple(args),
                                               ("T", source.candidate_topk_blocks), "query block",
                                               dtype="int32", condition="score", ratio=ratio,
                                               constants=(source.candidate_block_size,))
                args.append(self.candidates)
            self.indices = self.one("indexer", "indices", args, ("T", m.index_topk), "query selection",
                                    dtype="int32", variant="compressed_topk", ratio=ratio)
        if self.indices is not None:
            return "indexed", (self.compressed, self.indices)
        return "compressed", (self.compressed,)

    def sparse(self, x):
        m = self.m
        d, heads, groups = m.head_dim, m.num_attention_heads, m.o_groups
        if heads % groups:
            raise ValueError("each output group requires whole query heads")
        ratio = m.compress_ratios[self.layer]
        latent = self.linear(x, "q_a_proj", "attn.wq_a", (m.q_lora_rank,), "q_latent")
        latent = self.norm(latent, "attn.q_norm")
        q = self.linear(latent, "q_b_proj", "attn.wq_b", (heads, d), "heads channel")
        q = self.one("norm", "q_head_norm", (q,), q.shape, "query heads channel",
                     variant="rms_no_affine", constants=(m.rms_norm_eps,))
        q = self.rope(q, "q_rope", m.qk_rope_head_dim)
        kv_weight = self.weight("attn.wkv.weight", (d, self.h), "channel hidden", m.weight_dtype)
        gamma = self.weight("attn.kv_norm.weight", (d,), "channel")
        cache = self.state("swa", (f"window:{m.window_size}", d), "window channel")

        def project(value, name):
            kv = self.one("kv_a_proj_with_mqa", name, (value, kv_weight), (value.shape[0], d),
                          value.axes[0] + " channel")
            return self.one("norm", name + "_norm", (kv, gamma), kv.shape, " ".join(kv.axes),
                            variant="rms", constants=(m.rms_norm_eps,))

        if m.is_dspark_draft:
            context = project(self.context, "context_kv")
            cache = self.update(cache, context, variant="context_rope", rows=self.context_writes,
                                positions=self.context_positions)
        kv = self.rope(project(x, "kv"), "k_rope", m.qk_rope_head_dim)
        cache = self.update(cache, kv, variant="swa")
        sink = self.weight("attn.sink", (heads,), "heads", "fp32")
        variant, extra = ("block_noncausal" if m.is_dspark_draft else "swa"), ()
        if ratio:
            variant, extra = self.compressed_attention(x, latent, ratio)
        output = self.one("attention", "attention", (q, cache, sink, *self.lengths, *extra), q.shape,
                          "query heads channel", variant=variant, ratio=max(ratio, 1), constants=(m.window_size,))
        inv = self.rope(output, "inverse_rope", m.qk_rope_head_dim, inverse=True)
        weight = self.weight("attn.wo_a.weight", (groups, m.o_lora_rank, heads // groups * d),
                             "group output input", m.weight_dtype)
        grouped = self.one("o_a_proj", "attn.wo_a", (inv, weight),
                           ("T", groups, m.o_lora_rank), "query group o_latent")
        return self.linear(grouped, "o_proj", "attn.wo_b", (self.h,), "hidden")

    def engram(self, x, history):
        source, c = self.m.v41_semantics, self.m.hc_mult
        table = source.engram_layer_ids.index(self.layer)
        features = source.engram_n_heads * (source.engram_max_ngram_size - 1) * source.engram_head_dim
        args = (x, self.ids, self.positions, history, *self.lengths,
                self.weight("engram.table", (source.engram_num_embeddings[table], source.engram_head_dim),
                            "hash channel", "fp8"),
                self.weight("engram.wkv", ((c + 1) * self.h, features), "output input", self.m.weight_dtype),
                self.weight("engram.q", (c, self.h), "streams hidden"),
                self.weight("engram.k", (c, self.h), "streams hidden"))
        return self.one("engram", "engram", args, x.shape, "query streams hidden", variant="ngram",
                        constants=(source.engram_max_ngram_size, source.engram_n_heads,
                                   source.engram_vocab_size, source.engram_compressed_vocab_size,
                                   source.engram_pad_token_id))

    def multistream(self, x, layers):
        """Explicit pre/post hyper-connections, including delayed V4.1 pre-mix."""
        m, c = self.m, self.m.hc_mult
        shape, axes = ("T", c, self.h), "query streams hidden"
        delayed = m.v41_semantics is not None and self.draft_layer is None
        if delayed:
            history = self.input("lookback", ("B", m.v41_semantics.engram_max_ngram_size - 1),
                                 "request history", "int32")
        if self.draft_layer is None:
            x = self.one("broadcast", "streams", (x,), shape, axes)
        self.compressed = None
        carried = ()
        for layer in layers:
            self.layer = layer
            if delayed and layer in m.v41_semantics.engram_layer_ids:
                x = self.engram(x, history)
            for branch in ("attn", "ffn"):
                mix = c * (2 + c)
                prefix = "hc_" + branch
                args = (x, *carried,
                        self.weight(prefix + "_fn", (mix, c * self.h), "mix input", "fp32"),
                        self.weight(prefix + "_base", (mix,), "mix", "fp32"),
                        self.weight(prefix + "_scale", (3,), "coefficient", "fp32"))
                sub = self.tensor(prefix + "_input", ("T", self.h), "query hidden")
                post = self.tensor(prefix + "_post_mix", ("T", c), "query streams", "fp32")
                res = self.tensor(prefix + "_res_mix", ("T", c, c), "query source destination", "fp32")
                if delayed:
                    carried = (self.tensor(prefix + "_pre_mix", ("T", c), "query streams", "fp32"),)
                self.emit("hc_pre", prefix + "_pre", args, (sub, post, res, *carried),
                          variant="delayed" if delayed else "sinkhorn", constants=(m.hc_sinkhorn_iters,))
                sub = self.norm(sub, branch + "_norm")
                out = self.sparse(sub) if branch == "attn" else self.ffn(sub)
                x = self.one("hc_post", prefix + "_post", (out, x, post, res), shape, axes)
            if not delayed and not m.is_dspark_draft and self.draft_layer is None:
                capture = self.hidden("capture", "capture", (x,), variant="stream_mean", condition="capture")
                self.outputs.append(capture.name)
        self.layer = None
        self.outputs.append(x.name)
        if delayed:
            return self.hidden("hc_head", "hc_head", (x, *carried), variant="collapse")
        return self.hidden("hc_head", "hc_head", (
            x, self.weight("hc_head_fn", (c, c * self.h), "streams input", "fp32"),
            self.weight("hc_head_base", (c,), "streams", "fp32"),
            self.weight("hc_head_scale", (1,), "coefficient", "fp32")), variant="learned")

    def draft_input(self, x):
        m = self.m
        e = self.norm(x, "enorm")
        if m.attention_layout == "dsv4_sparse_mla":
            shape = ("T", m.hc_mult, self.h)
            previous = self.input("previous_hidden", shape, "query streams hidden", self.dtype)
            e = self.linear(e, "e_proj", "e_proj", (self.h,), "hidden")
            w = self.weight("h_proj.weight", (self.h, self.h), "output input", m.weight_dtype)
            h = self.one("h_proj", "h_proj", (self.norm(previous, "hnorm"), w), shape, "query streams hidden")
            return self.one("combine", "draft_input", (h, e), shape, "query streams hidden",
                            variant="broadcast_add")
        previous = self.input("previous_hidden", ("T", self.h), "query hidden", self.dtype)
        h = self.norm(previous, "hnorm")
        weight = self.weight("eh_proj.weight", (self.h, 2 * self.h), "hidden embedding_hidden")
        return self.hidden("eh_proj", "eh_proj", (e, h, weight))

    def block_context(self):
        m = self.m
        captures = tuple(self.input(f"capture.{layer}", ("C", self.h), "capture hidden", self.dtype)
                         for layer in m.dspark_target_layer_ids)
        w = self.weight("main_proj.weight", (self.h, len(captures) * self.h), "output input", m.weight_dtype)
        main = self.one("main_proj", "main_proj", (*captures, w), ("C", self.h), "capture hidden")
        self.context = self.norm(main, "main_norm")
        self.context_positions = self.input("context_positions", ("C",), "capture")
        self.context_writes = self.input("context_write_rows", ("C",), "capture")

    def markov(self, x, logits):
        m = self.m
        rank, count = m.dspark_markov_rank, m.dspark_block_size
        w1 = self.weight("markov.w1", (m.vocab_size, rank), "vocab rank")
        w2 = self.weight("markov.w2", (m.vocab_size, rank), "vocab rank")
        previous = self.one("select", "anchors", (self.ids,), ("B",), "request", dtype="int64",
                            variant="anchor", constants=(count, m.dspark_noise_token_id))
        embeddings = []
        for index in range(count):
            name = f"markov.{index}"
            previous, embedding = self.emit("markov", name, (previous, logits, w1, w2), (
                self.tensor(name + ".token", ("B",), "request", "int64"),
                self.tensor(name + ".embedding", ("B", rank), "request rank")),
                variant="biased_argmax", constants=(index, count), condition="sample")
            embeddings.append(embedding)
            self.outputs.append(previous.name)
        w = self.weight("confidence.weight", (1, self.h + rank), "output input", "fp32")
        confidence = self.one("confidence", "confidence", (x, *embeddings, w),
                              ("B", count), "request proposal", dtype="fp32",
                              condition="confidence", variant="sigmoid")
        self.outputs.append(confidence.name)

    def forward(self, layers, drafts=()):
        m = self.m
        table = (m.vocab_size, self.h)
        embedding = self.weight("embedding.weight", table, "vocab hidden")
        head = self.weight("lm_head.weight", table, "vocab hidden",
                           alias=embedding.name if m.tie_word_embeddings else None)
        if self.draft_layer is not None:
            x = self.hidden("embedding", "embedding", (self.ids, embedding, self.positions),
                            variant="mask_position_zero")
            x = self.draft_input(x)
        else:
            x = self.hidden("embedding", "embedding", (self.ids, embedding))
        if m.is_dspark_draft:
            self.block_context()
        if m.attention_layout == "dsv4_sparse_mla":
            x = self.multistream(x, layers)
        elif m.attention_layout == "hybrid_kda_mla":
            x = self.hybrid(x, layers)
        elif m.attention_layout in ("standard_gqa", "mla", "dsa_mla"):
            x = self.ordinary(x, layers)
            self.outputs.append(x.name)
        else:
            raise ValueError(f"unknown attention layout {m.attention_layout}")
        self.layer = None
        head_hidden = x
        x = self.norm(head_hidden, "norm")
        self.outputs.append(x.name)
        selected = self.one("select", "selected", (x, self.samples), ("S", self.h), "sample hidden",
                            condition="sample")
        logits = self.one("lm_head", "logits", (selected, head), ("S", m.vocab_size), "sample vocab",
                          condition="sample")
        self.outputs.append(logits.name)
        if m.is_dspark_draft:
            self.markov(head_hidden, logits)
        else:
            sampled = self.one("sample", "sampled", (logits,), ("S",), "sample", dtype="int64", condition="sample")
            self.outputs.append(sampled.name)
        return SymbolicModelGraph(tuple(self.inputs), tuple(self.ops), (*self.outputs, *self.states.values()),
                            drafts, m.max_position_embeddings, m.index_topk or None,
                            m.dspark_block_size, m.dspark_target_layer_ids or ())


def build_model_graph(model: ModelConfig) -> SymbolicModelGraph:
    if model.rms_norm_eps is None:
        raise ValueError("logical forward requires a configured rms_norm_eps")
    if model.is_dspark_draft:
        return _Forward(model).forward(model.dspark_layer_indices)
    drafts = tuple(_Forward(model, layer).forward((layer,))
                   for layer in range(model.num_hidden_layers, model.num_hidden_layers + model.num_mtp_layers))
    return _Forward(model).forward(range(model.num_hidden_layers), drafts)
