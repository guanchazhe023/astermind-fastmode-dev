"""V4.1 Flash GPU work for prompt processing and autoregressive decode.

One TP template describes equal prompt shards. Decode has one independent
source chain per active DP lane. No latency, device throughput or native
launch choices enter this graph.
"""

from .step_operator_graph import OperatorType as Op
from .v41_heterogeneous_experts import prompt_histogram


class GPUForward:
    """Emit the embedding, decoder sublayers and final token selection in order."""

    def __init__(self, add, model, pool, *, rank, rows, context, group):
        self.add, self.model, self.pool, self.rank = add, model, pool, rank
        self.tp = pool.parallel_plan.config.tensor_parallel_size
        self.phase = pool.role
        self.query = context if self.phase == "prefill" else 1
        self.rows, self.context, self.group = rows, context, group
        self.tokens = rows * self.query
        self.prefix = f"{self.phase}-{group}:"
        self.output = None

    def op(self, name, kind, shape, *, variant=None, dtype="bf16", wait_for=(), **attributes):
        parents = () if self.output is None else (self.output,)
        self.output = self.add(self.prefix + name, kind, self.pool.name, self.rank, shape,
                               parents + tuple(wait_for), variant=variant, dtype=dtype, **attributes)
        return self.output

    def linear(self, name, k, n, *, rows=None, groups=1, weight="fp8", output="bf16", kind=Op.LINEAR):
        self.op(name, kind, dict(b=groups, m=self.tokens if rows is None else rows, k=k, n=n),
                variant="gemm", weight_dtype=weight, output_dtype=output)

    def collective(self, name, operation, per_rank_elements):
        if self.tp > 1:
            self.op(name, Op.COLLECTIVE, dict(elements=per_rank_elements), operation=operation)

    def embedding(self):
        # The embedding lookup reads one BF16 row and materializes a
        # hidden row per token. Embedding-table residency is unknown.
        self.op("embedding", Op.GATHER, dict(rows=self.tokens, hidden=self.model.hidden_size))
        self.collective("embedding-reduce", "all_reduce", self.tokens * self.model.hidden_size)

    def engram(self):
        m, source = self.model, self.model.v41_semantics
        heads = source.engram_n_heads * (source.engram_max_ngram_size - 1)
        width = heads * source.engram_head_dim
        local_heads = heads // self.tp
        self.op("engram-host", Op.GATHER, dict(rows=self.tokens * local_heads, hidden=source.engram_head_dim),
                variant="gather", engram_local_heads=local_heads, engram_lookup_layout="pure_text_hash_slice")
        self.collective("engram-gather", "all_gather", self.tokens * width // self.tp)
        if self.tp > 1 and self.tokens > 1:
            self.op("engram-reorder", Op.ELEMENTWISE, dict(element_count=self.tokens * width),
                    variant="elementwise", operation="copy", reads=1, writes=1)
        self.linear("engram-wkv", width, (m.hc_mult + 1) * m.hidden_size)
        self.op("engram-gate", Op.ELEMENTWISE, dict(element_count=self.tokens * m.hc_mult * m.hidden_size),
                variant="elementwise", operation="unary", reads=1, writes=1,
                source_component="vllm_0_30_v41_engram_gate")

    def mhc(self, name, first):
        m = self.model
        self.op(name, Op.VECTOR, dict(element_count=self.tokens * m.hc_mult * m.hidden_size,
                hidden=m.hidden_size, hc_mult=m.hc_mult), variant="mhc_pre" if first else "mhc_post_pre",
                sinkhorn_iters=m.hc_sinkhorn_iters)

    def _compress(self, ratio):
        m, n, d = self.model, self.tokens, self.model.head_dim
        self.linear("compress-proj", m.hidden_size, ratio * d, weight="bf16", output="fp32")
        old = self.context - self.query
        finished = self.rows * (self.context // ratio - old // ratio)
        lengths = dict(state_old_lens=(old,) * self.rows, state_new_lens=(self.context,) * self.rows)
        self.op("compress", Op.VECTOR, dict(element_count=n*d, rows=n, hidden=d, batch=self.rows,
                compress_ratio=ratio), variant="dsv41_save_compress_norm", ring_rows=2 if ratio == 2 else 0,
                **lengths)
        if finished:
            # Only complete states have an index K and a stored cache row.
            self.linear("index-wk", d, m.index_head_dim, rows=finished, weight="bf16")
        for name, record, quantization, stage in (
                ("cache", m.dsv4_cache_record_bytes, "fp8_ds_mla", "store"),
                ("index-cache", m.index_head_dim + 4, "fp8_e4m3_with_ue8m0_scale", None)):
            self.op(name, Op.KV_UPDATE, dict(element_count=finished*record, seq_len=n,
                    compress_ratio=ratio, state_bytes=record), dtype="uint8", variant="dsv4_compressed_state_cache",
                    cache_layout="paged_dsv4_compressed", cache_write_semantics="append",
                    quantization=quantization, finish_stage=stage, **lengths)

    def _index(self, layer, ratio, geometry, lengths):
        m, src = self.model, self.model.v41_semantics
        heads, d, n = m.index_n_heads, m.index_head_dim, self.tokens
        self.linear("index-weights", m.hidden_size, heads, weight="bf16", output="fp32")
        if self.context // ratio <= m.index_topk:
            self.op("all-indices", Op.VECTOR, dict(element_count=n*m.index_topk, seq_len=n,
                    compress_ratio=ratio, topk_capacity=m.index_topk), dtype="int32",
                    variant="dsv4_short_context_topk", position_bytes=8)
            return
        self.linear("index-wq", m.q_lora_rank, heads * d)
        self.op("index-query", Op.VECTOR, dict(element_count=n*heads*d, seq_len=n,
                num_query_heads=heads, head_dim=d, rope_dim=m.qk_rope_head_dim),
                variant="dsv4_indexer_q_rope_quant")
        candidate = {}
        if layer >= src.candidate_source_layer_id:
            candidate = dict(candidate_mode="write" if layer == src.candidate_source_layer_id else "mask",
                candidate_width=(self.rows if self.phase == "prefill" else 1) * (self.context // ratio),
                candidate_output_columns=src.candidate_topk_blocks)
        self.op("score", Op.EAGER_ATTN, dict(**geometry, num_query_heads=heads, head_dim=d),
                variant="dsv4_indexer_" + self.phase, dtype="int32", request_phases=(self.phase,) * self.rows,
                score_function="weighted_dot_product_topk", score_accumulator_dtype="fp32",
                cache_layout="paged_mla_indexer", cache_quantization="fp8_e4m3_with_ue8m0_scale",
                topk_sentinel=-1, context_parallel_size=1, **lengths, **candidate)

    def route(self, layer):
        m, src, n = self.model, self.model.v41_semantics, self.tokens
        self.prefix = f"{self.phase}-{self.group}:layer-{layer}:"
        h, d, q = m.hidden_size, m.head_dim, m.q_lora_rank
        heads, groups = m.num_attention_heads // self.tp, m.o_groups // self.tp
        if layer in src.engram_layer_ids:
            self.engram()
        self.mhc("attention-mhc", layer == 0)
        self.linear("wq-kv", h, q + d)
        self.op("q-kv-norm", Op.NORM, dict(rows=n, q_hidden=q, kv_hidden=d),
                variant="dsv4_q_kv_rmsnorm", epsilon=m.target_semantics.rms_norm_eps,
                source_component="vllm_0_30_symbolic_v4_qkv_norm")
        self.linear("wq-b", q, heads * d)
        self.op("swa", Op.KV_UPDATE, dict(element_count=n*(heads+1)*d, seq_len=n, num_query_heads=heads,
                padded_query_heads=m.num_attention_heads, head_dim=d, rope_dim=m.qk_rope_head_dim,
                cache_token_bytes=m.dsv4_cache_record_bytes), variant="dsv4_qnorm_rope_kv_insert",
                cache_layout="paged_dsv4_swa", cache_write_semantics="append", quantization="fp8_ds_mla",
                slot_mapping_all_valid=True, apply_q_norm=False, distinct_rope_positions=self.query)
        ratio = m.compress_ratios[layer]
        topk = min(self.context // ratio, m.index_topk) if ratio else 0
        geometry = dict(batch=self.rows, q_len=self.query, kv_len=self.context, topk=topk,
                        compress_ratio=max(1, ratio))
        lengths = dict(q_lens=(self.query,) * self.rows, kv_lens=(self.context,) * self.rows,
                       topk_capacity=m.index_topk, topk_index_dtype="int32", causal=True)
        if layer in src.kv_source_layer_ids:
            self._compress(ratio)
        if layer in src.index_source_layer_ids:
            self._index(layer, ratio, geometry, lengths)
        selection = ("candidate_upper_bound" if not ratio else "all_completed_states"
                     if self.context // ratio <= m.index_topk else "declared_causal_topk")
        self.op("attention", Op.EAGER_ATTN, dict(**geometry, num_query_heads=m.num_attention_heads,
                qk_head_dim=d, v_head_dim=d, window_size=m.window_size, compressed_state_bytes=m.dsv4_cache_record_bytes,
                swa_token_bytes=m.dsv4_cache_record_bytes), variant="dsv4_sparse_" + self.phase,
                live_query_heads=heads, compressed_tier=bool(ratio), indexer_type="shared", kv_layout="mla",
                kv_dist="uniform", selected_kv_lens=(topk,) * self.rows, compressed_selection=selection,
                swa_kv_lens=(min(m.window_size, self.context),) * self.rows, **lengths)
        # The grouped BF16 wo_a has no FP8 input quantizer.
        self.linear("wo-a", heads*d // groups, m.o_lora_rank, groups=groups, weight="bf16")
        self.linear("wo-b", groups * m.o_lora_rank, h)
        self.collective("attention-reduce", "all_reduce", n * h)
        self.mhc("ffn-mhc", False)
        self.linear("router", h, m.num_experts, weight="bf16", output="fp32", kind=Op.ROUTER)
        return self.op("topk", Op.VECTOR, dict(element_count=n*m.num_experts, rows=n,
            experts=m.num_experts, topk=m.num_experts_per_tok), variant="dsv4_moe_route", dtype="fp32",
            expert_id_selection="score_topk", routed_scaling_factor=m.routed_scaling_factor)

    def shared(self):
        # Fork at the router. The shared MLP and routed branch join at
        # the add, with compute contention handled by the physical plan.
        router = self.output
        m = self.model
        # Historical shared FFN shards are padded to whole 128-column blocks.
        width = -(-m.moe_intermediate_size // (128 * self.tp)) * 128
        self.linear("shared-w13", m.hidden_size, 2 * width)
        self.op("shared-silu", Op.ACTIVATION, dict(element_count=self.tokens * width, tok=self.tokens,
            intermediate=width), variant="silu", swiglu_limit=m.swiglu_limit)
        self.linear("shared-w2", width, m.hidden_size)
        shared, self.output = self.output, router
        return shared

    def merge(self, shared, *, returns=()):
        m = self.model
        if self.phase == "decode":
            self.op("weighted-merge", Op.VECTOR, dict(element_count=self.tokens * m.hidden_size,
                tokens=self.tokens, hidden=m.hidden_size, topk=m.num_experts_per_tok,
                experts=m.num_experts, intermediate=m.moe_intermediate_size), variant="moe_sum",
                work_fraction=1.0, routed_weights_dtype="fp32", wait_for=returns)
        self.op("shared-add", Op.ELEMENTWISE, dict(element_count=self.tokens*m.hidden_size),
                variant="elementwise", operation="add", reads=2, writes=1, wait_for=(shared,))
        self.collective("ffn-reduce", "all_reduce", self.tokens * m.hidden_size)

    def prompt_layer(self, layer, seed):
        m = self.model
        self.route(layer)
        shared = self.shared()
        counts = prompt_histogram(m, self.tokens, group=self.group, layer=layer, seed=seed)
        self.op("routed", Op.FUSED_MOE, dict(tokens=self.tokens, experts=m.num_experts,
                topk=m.num_experts_per_tok, hidden=m.hidden_size, intermediate=m.moe_intermediate_size // self.tp),
                variant="routed_experts", tokens_per_expert=counts, swiglu_limit=m.swiglu_limit,
                source_expert_tensor_parallel_size=self.tp,
                routed_scaling_factor=m.routed_scaling_factor)
        # The common W4A16 program includes weighting and top-k reduction.
        self.merge(shared)

    def sample(self):
        m = self.model
        self.prefix = f"{self.phase}-{self.group}:final:"
        streams = dict(element_count=self.tokens * m.hidden_size * m.hc_mult,
                       hidden=m.hidden_size, hc_mult=m.hc_mult)
        self.op("mhc-post", Op.VECTOR, streams, variant="mhc_post", collapse=False)
        self.op("hc-collapse", Op.VECTOR, streams, variant="mhc_post", collapse=True)
        self.op("norm", Op.NORM, dict(rows=self.tokens, hidden=m.hidden_size), variant="rmsnorm",
                epsilon=m.target_semantics.rms_norm_eps)
        self.op("logits-rows", Op.VECTOR, dict(element_count=self.rows*m.hidden_size, rows=self.rows,
                hidden=m.hidden_size, source_rows=self.tokens), variant="vllm_logits_row_select",
                index_source="query_start_loc_int32", model_execution_version="vllm_0_30_0",
                selected_indices=tuple(range(self.query - 1, self.tokens, self.query)))
        self.linear("lm-head", m.hidden_size, m.vocab_size // self.tp, rows=self.rows,
                    weight="bf16", kind=Op.LM_HEAD)
        self.collective("logits-gather", "all_gather", self.rows * m.vocab_size // self.tp)
        logits = dict(element_count=self.rows*m.vocab_size, rows=self.rows, vocab=m.vocab_size)
        self.op("cast", Op.VECTOR, logits, variant="vllm_logits_fp32_cast",
                sampling_source="vllm_0_30_plain_sampler_bf16")
        self.op("sample", Op.VECTOR, logits, dtype="fp32", variant="vllm_plain_greedy_sample",
                sampling_source="vllm_0_30_plain_greedy_bf16", stage="argmax")
