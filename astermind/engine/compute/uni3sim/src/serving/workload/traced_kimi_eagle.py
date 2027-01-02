"""K3's external BF16 Eagle3DeepseekV2ForCausalLM, vLLM 0.30.

Adapted from deepseek_eagle3.py, deepseek_v2.py and layers/mla.py.
The proposer owns the auxiliary projection, position/ID updates and sampling.
Each invocation here executes the draft layer again on its live query rows.
"""

from types import SimpleNamespace

from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import gqa_embedding_source

from .model_config import load_k3_eagle_config
from .traced_forward import ForwardCollectiveGroup
from .traced_models import (
    DeepseekV2MLADecodeAttention, DeepseekV2MLAInput, MLAContextPrefillBackend, MLAFreshPrefillBackend, QwenMLP,
    _FA3_MLA_DECODE_THRESHOLD, _FA3MLAGroup, _fa3_mla_decode_metadata, _fa3_mla_slots,
)
from .traced_operators import (
    SymbolicBatchedLinear, SymbolicConcat, SymbolicLinear, SymbolicMLACacheUpdate,
    SymbolicRMSNorm, SymbolicRotary, SymbolicRowParallelLinear, SymbolicTPLogitsProcessor,
    SymbolicVocabParallelEmbedding,
)


class _EagleMLAInput(DeepseekV2MLAInput):
    """The ordinary MLA input program with the first Eagle layer's doubled K."""

    def __init__(self, trace, model, pool, heads, rotary_cache):
        self.trace, self.model, self.heads = trace, model, heads
        self.input_width = 2 * model.hidden_size
        # DeepSeekV2FusedQkvAProjLinear disables TP. The dedicated 7168-input
        # low-latency GEMM does not apply to the concatenated 14336 channels.
        self.fused_qkv_a_proj = SymbolicLinear(trace, "eagle3:qkv-a", pool, self.input_width,
            model.q_lora_rank + model.kv_lora_rank + model.qk_rope_head_dim)
        self.q_a_layernorm = SymbolicRMSNorm(trace, "eagle3:q-a-norm", pool,
            model.q_lora_rank, model.rms_norm_eps, model_execution_version="vllm_0_30_0")
        self.kv_a_layernorm = SymbolicRMSNorm(trace, "eagle3:kv-a-norm", pool,
            model.kv_lora_rank, model.rms_norm_eps, model_execution_version="vllm_0_30_0")
        self.q_b_proj = SymbolicLinear(trace, "eagle3:q-b", pool, model.q_lora_rank,
            heads * (model.qk_nope_head_dim + model.qk_rope_head_dim))
        self.rotary_emb = SymbolicRotary(trace, "eagle3:rope", pool,
            heads, 1, model.qk_rope_head_dim, rotary_cache, model_execution_version="vllm_0_30_0")


class _EagleMLADecode(DeepseekV2MLADecodeAttention):
    """Use the common absorbed-query and value BMM on the draft cache view."""

    def __init__(self, draft, prefix, metadata):
        self.trace, self.model, self.heads = draft.trace, draft.model, draft.heads
        self.name, self.pool = prefix, draft.pool
        self.cache, self.page = draft.cache, draft.cache_page
        self.q_absorb = SymbolicBatchedLinear.mla(self.trace, prefix + ":q-absorb",
            self.pool, self.heads, self.model, key=True)
        self.v_up = SymbolicBatchedLinear.mla(self.trace, prefix + ":v-up",
            self.pool, self.heads, self.model, key=False)
        self.latent = _FA3MLAGroup(self.trace, self.pool, metadata, prefix=prefix + ":mla",
                                  eagle_page=self.page)

    def _forward_mqa(self, query, *, public_output_rows=None):
        if public_output_rows is not None:
            raise ValueError("EAGLE FA3 requires live, unpadded query rows")
        return self.latent.forward(self.trace, self.name, self.pool, query, self.cache)


class KimiEagle3:
    """One TP rank of the K3 draft. Parameter names stay stable across passes."""

    def __init__(self, trace, pool, group, config, *, hardware, max_model_len, cache,
                 cache_page, rotary_cache, gather_config):
        model = self.model = SimpleNamespace(**load_k3_eagle_config())
        if (hardware.hardware_id != "nvidia_h200" or not isinstance(group, ForwardCollectiveGroup)
                or trace not in group.traces or trace.mla_decode_layout is not None
                or model.num_attention_heads % len(group.traces) or model.draft_vocab_size != model.vocab_size):
            raise NotImplementedError("K3 EAGLE requires H200 TP, unpartitioned context and the full target vocabulary")
        trace._check_tensor(cache)
        trace._check_tensor(rotary_cache)
        if (type(max_model_len) is not int or not 0 < max_model_len <= model.max_position_embeddings
                or rotary_cache.dtype != "bf16" or not rotary_cache.is_contiguous
                or rotary_cache.shape != (model.max_position_embeddings, model.qk_rope_head_dim)
                or type(cache_page) is not tuple or len(cache_page) != 2
                or any(type(n) is not int or n <= 0 for n in cache_page)
                or len(cache.shape) != 2 or cache.dtype != "bf16" or not cache.is_contiguous
                or cache.view.offset_bytes or cache.shape[1] * 2 != cache_page[0]):
            raise ValueError("K3 EAGLE requires the declared RoPE table and the complete scheduler arena")
        self.trace, self.pool, self.group, self.config = trace, pool, group, config
        self.hardware, self.max_model_len = hardware, max_model_len
        self.cache_page = cache_page
        self.heads = model.num_attention_heads // len(group.traces)
        self.fused_embedding = gqa_embedding_source(hardware.hardware_id, "vllm_0_30_0",
            len(group.traces)) == "vocab_embedding"
        page = (cache_page[0] - cache_page[1]) // 1152
        self.cache = trace.alias(cache, "eagle3:cache", shape=(cache.shape[0], page, 576),
            strides_bytes=(cache_page[0], 1152, 2), offset_bytes=cache_page[1])
        width = model.hidden_size

        def norm(name):
            return SymbolicRMSNorm(trace, "eagle3:" + name, pool,
                width, model.rms_norm_eps, model_execution_version="vllm_0_30_0")

        self.input_layernorm = norm("input-norm")
        self.hidden_norm = norm("hidden-norm")
        self.post_attention_layernorm = norm("post-attention-norm")
        self.norm = norm("norm")
        self.inputs = _EagleMLAInput(trace, model, pool, self.heads, rotary_cache)
        self.kv_b_proj = SymbolicLinear(trace, "eagle3:kv-b", pool, model.kv_lora_rank,
            self.heads * (model.qk_nope_head_dim + model.v_head_dim))
        self.o_proj = SymbolicRowParallelLinear(SymbolicLinear(trace, "eagle3:o-proj", pool,
            self.heads * model.v_head_dim, width), group, config)
        # Same dense gate/up, SiLU and down forward inherited by DeepseekV2MLP.
        self.mlp = QwenMLP(trace, model, pool, "eagle3:mlp", group=group,
            collective=config, model_execution_version="vllm_0_30_0")
        self.head = SymbolicTPLogitsProcessor(trace, "eagle3:lm-head", pool,
            hidden_size=width, vocab_size=model.draft_vocab_size, group=group, config=gather_config)

    def __call__(self, input_ids, positions, hidden_states, *, token_ids, q_lens, kv_lens,
                 pages, slot_mapping, slots, prefix):
        model, trace, pool = self.model, self.trace, self.pool
        if (type(prefix) is not str or not prefix or type(q_lens) is not tuple or not q_lens
                or type(kv_lens) is not tuple or type(pages) is not tuple or len(pages) != 4
                or pages[:2] != self.cache.shape[:2]
                or _fa3_mla_slots(pages, q_lens, kv_lens, self.max_model_len) != slots):
            raise ValueError("K3 EAGLE requires the live scheduler pages and their exact append slots")
        rows = sum(q_lens)
        if (type(token_ids) is not tuple or len(token_ids) != rows
                or hidden_states.shape != (rows, model.hidden_size) or hidden_states.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"):
            raise ValueError("K3 EAGLE requires one ID, position and BF16 hidden vector per query")
        update = SymbolicMLACacheUpdate(trace, prefix + ":kv-update", pool, self.cache, slot_mapping,
            latent_dim=model.kv_lora_rank, rope_dim=model.qk_rope_head_dim, slots=slots, eagle_page=self.cache_page)
        decode = max(q_lens) <= _FA3_MLA_DECODE_THRESHOLD
        if decode:
            metadata = _fa3_mla_decode_metadata(self.hardware, self.heads, q_lens, kv_lens,
                pages, self.max_model_len)
            attention = _EagleMLADecode(self, prefix, metadata)
        elif min(q_lens) > _FA3_MLA_DECODE_THRESHOLD:
            backend, cache, context = MLAFreshPrefillBackend, self.cache, {}
            if q_lens != kv_lens:
                # The draft page is interleaved with 24 target layers.
                # A context in the first page alone is a dense logical
                # arena after selecting its actual scheduler block.
                page, history = pages[1], kv_lens[0] - q_lens[0]
                # align_mla_chunked_context_workspace_size guarantees
                # at least one page even when the 64K cap is smaller.
                if len(q_lens) != 1 or history > page:
                    raise NotImplementedError("K3 EAGLE context requires one request and one history page/chunk")
                cache = self.cache.narrow(0, pages[3][0][0], 1).view_as_shape(page, 576)
                context = dict(context_lengths=(history,), context_offsets=(0,))
                backend = MLAContextPrefillBackend
            attention = backend(trace, model, pool, prefix,
                heads=self.heads, q_lens=q_lens, cache=cache, torch213_copy=True,
                module_path="model.layers.0.self_attn", kv_b_proj=self.kv_b_proj,
                fa3_hardware=self.hardware, **context)
        else:
            raise NotImplementedError("K3 EAGLE requires a prefill or a complete FA3 MQA group")
        input_embeds = SymbolicVocabParallelEmbedding(trace, prefix + ":embedding", pool, model.hidden_size,
            model.vocab_size, self.group, self.config, token_ids=token_ids, fused=self.fused_embedding,
            model_execution_version="vllm_0_30_0")(input_ids)
        # The outer model retains input_embeds until its final norm. The
        # decoder's normalized embeddings live only through the MLP.
        embeds = self.input_layernorm(input_embeds)
        # This checkpoint omits norm_before_residual and norm_output. Both
        # defaults preserve the pre-normalization value for the residual.
        residual = hidden_states
        hidden_states = SymbolicConcat(trace, prefix + ":input-cat", pool)(
            embeds, self.hidden_norm(hidden_states), torch213_cat=True)
        hidden_states = self._attention(positions, hidden_states, update, attention, decode, prefix)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        del embeds
        return self.norm(hidden_states, residual)

    def _attention(self, positions, hidden_states, update, attention, decode, prefix):
        # Release the wrapper's Q/K/V views and output before the MLP.
        with self.inputs(positions, hidden_states) as (query, latent, rope):
            update(latent, rope)
            output = self.trace.tensor(prefix + ":attention-output",
                (query.shape[0], self.heads * self.model.v_head_dim), "bf16")
            if decode:
                attention._decode_into(query, output)
            else:
                attention(query, latent, rope, output)
            return self.o_proj(output)[0]

    def compute_logits(self, hidden_selected, *, prefix):
        # The full draft vocabulary equals the target's. No d2t scatter.
        if type(prefix) is not str or not prefix:
            raise ValueError("K3 EAGLE logits require the current draft invocation")
        return self.head(hidden_selected)
