"""Versioned DeepSeek-V3 forwards on shared virtual Tensor operators.

The0.27.1 profile binds upstream/tags/v0.27.1 deepseek_v2.py and mla.py.
The0.11 TP1 profile binds the pinned native Scheduler installation's
model_executor/models/deepseek_v2.py, layers/mla.py and v1/attention/backends/
mla/common.py: Q projection precedes KV normalization, K is concatenated,
and context output is merged into fresh storage before copying to the caller.
Both retain explicit source identity and reuse the existing FP8/MLA useful
mathematical payloads. Provider selection, workspace and physical capacity
remain independent; neither profile claims a native GPU execution.

Real tensor-parallel input stages with a local Torch lookup retain the 0.27.1
masked source nodes independently of expert placement. Other parallel/dummy
contexts retain the reviewed useful-payload aggregate of mask, INT64
gather and masked fill plus TP reduction. That
aggregate omits auxiliary materializations/foreign-row reads/separate launches
and does not claim native0.27 equivalence.
"""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from types import MappingProxyType

from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_workload import fa3_mla_source_revision_for_model
from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import linear_expert_partition
from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
from .expert_execution import expert_frame, source_trace, trace_expert_replicas
from .traced_forward import ForwardCollectiveGroup, ForwardPipelineGroup, ForwardTrace, SourceProgramCache, _RankDeclarations, _SequencePorts, _SourceAxis
from .model_config import is_deepseek_v3_parallel_model_scope
from .traced_token_layout import MLAReplicaContext, mla_context_workspace_rows, mla_dispatch_rows, mla_replica_groups
from .traced_models import (
    DeepseekV2MLAInput, DeepseekV2MLADecodeAttention, DeepseekV2MLP,
    DeepseekV2KimiMoERunner, Qwen3DecoderLayer, Qwen3Model,
    DeepseekV2MLAFreshPrefillAttention, DeepseekV2MLAMixedAttention,
    MLAFreshPrefillBackend, MLAContextPrefillBackend, MLADummyAttention,
    _DenseMetadataSourceGuard, _DENSE_METADATA_SOURCE_CONTRACT, _STORAGE_PROFILE, _idle_storage_permutation,
    _latent_group, _projection_lanes, _replica_pipeline_namespace, _source_expert_resolutions, _source_linear,
    _trace_replicated_tensor_source, _vocabulary_width,
    _run_vllm030_pipeline_stages, _run_vllm_legacy_dummy_stages,
)
from .traced_operators import (
    SymbolicAdd, SymbolicBatchedLinear, SymbolicConcat, SymbolicLinear,
    SymbolicEmbedding, SymbolicGreedy, SymbolicLogitsRowSelect, SymbolicMLACacheUpdate, SymbolicMLALatentDecode,
    SymbolicOperator, SymbolicPositionZeroMask, SymbolicRMSNorm, SymbolicRotary, SymbolicRowParallelLinear,
    SymbolicScalarMultiply, SymbolicTorchBinary, SymbolicTPLogitsProcessor, SymbolicVocabParallelEmbedding,
    SymbolicCopy, SymbolicFillZero, SymbolicGather, _UNBOUND_ROUTE,
)
from .step_operator_graph import OperatorType
from .model_config import (DEEPSEEK_V3_CONFIG_SHA256, DEEPSEEK_V3_L32_CONFIG_SHA256,
    validate_named_target_identity)


SOURCE_PROFILE = "vllm_0_27_1_deepseek_v3_sync_fp8"
SOURCE_PROFILE_011 = "vllm_0_11_deepseek_v3_sync_fp8"
_FP32_ROUTER_MAX_ROWS = 16


@dataclass(frozen=True)
class _V3MoEContext:
    tensor_size: int
    expert_size: int = 1
    expert_rank: int = 0
    expert_tp_size: int | None = None
    group: object = None
    rows: tuple = ()
    dispatch: object = None
    combine: object = None
    moe_sequence_parallel: bool = False
    gather: object = None
    logical_rows: int = 0
    tensor_lane: int = 0
    model_sequence_parallel: bool = False

    def shard(self, trace, hidden, *, pool, name):
        chunk = -(-self.logical_rows // self.tensor_size)
        padded = chunk * self.tensor_size
        if hidden.shape[0] != self.logical_rows:
            raise ValueError("V3 internal MoE SP must receive its actual full request rows")
        if padded != self.logical_rows:
            output = trace.tensor(trace.unique_name(name + ":padded"), (padded, hidden.shape[1]), hidden.dtype)
            SymbolicCopy(trace, name + ":pad-copy", pool)(hidden, output.narrow(0, 0, self.logical_rows))
            SymbolicFillZero(trace, name + ":pad-zero", pool)(output.narrow(0, self.logical_rows, padded - self.logical_rows))
            return output.narrow(0, self.tensor_lane * chunk, chunk)
        shard = hidden.narrow(0, self.tensor_lane * chunk, chunk)
        cloned = trace.tensor(trace.unique_name(name + ":clone"), shard.shape, shard.dtype)
        return SymbolicCopy(trace, name + ":clone-copy", pool)(shard, cloned)


class DeepseekV3ExpertInputQuant(SymbolicOperator):
    """Declared modular FP8 group128 input/FP32 scales before DP dispatch."""

    def __call__(self, hidden):
        rows, width = hidden.shape
        if hidden.dtype != "bf16" or width % 128:
            raise ValueError("V3 modular input quantization requires whole128 BF16 groups")
        node = self.node(OperatorType.VECTOR, {"rows": rows, "hidden": width, "elements": rows * width},
            "bf16", "dsv3_expert_input_quant", {"source_component": "vllm_0_27_1_symbolic_expert_input_quant",
                "group_size": 128, "output_dtype": "fp8", "scale_dtype": "fp32",
                "scale_layout": "logical_row_major_unswizzled", "symbolic_workspace_complete": False})
        return self.trace.call_outputs(node, (hidden,), outputs=(("values", hidden.shape, "fp8"),
            ("scales", (rows, width // 128), "fp32")))


class DeepseekV3Rotary(SymbolicRotary):
    """Interleaved YaRN uses the precomputed cache; no cache values computed."""

    def __call__(self, positions, query, key):
        rows = query.shape[0]
        layout = ({"source_input_layout": "contiguous"} if query.is_contiguous and key.is_contiguous else
            {"source_input_layout": "unit_final_stride"} if all(
                tensor.view.strides_bytes[-1] == tensor.view.element_bytes for tensor in (query, key)) else {})
        if not positions.is_contiguous or not self.cache.is_contiguous:
            layout = {}
        node = self.node(OperatorType.ROTARY, {"elements": rows * (self.heads + 1) * self.head_dim,
            "seq_len": rows, "num_query_heads": self.heads, "num_kv_heads": 1,
            "head_dim": self.head_dim}, "bf16", "rotary", {"key_present": True, "is_neox": False,
                "source_rope_program": "vllm_fused_rotary", **layout,
                "model_execution_version": self.model_execution_version})
        self.trace.call(node, (positions, query, key, self.cache), shape=query.shape, dtype="bf16", out=query, writes=(key,))
        return query, key


class DeepseekV3MLAInput(DeepseekV2MLAInput):
    """Reuse the MLA wrapper forward, with V3's exact source constructors."""

    def __init__(self, trace, model, pool, prefix, *, layer_index, tp_size, rotary_cache,
                 source_version="vllm_0_27_1"):
        self.trace, self.model, self.heads = trace, model, model.num_attention_heads // tp_size
        self.input_width = model.hidden_size
        path = f"model.layers.{layer_index}.self_attn"
        self.fused_qkv_a_proj = _source_linear(trace, model, pool, prefix + ":qkv-a", model.hidden_size,
            model.q_lora_rank + model.kv_lora_rank + model.qk_rope_head_dim, path + ".fused_qkv_a_proj")
        self.q_a_layernorm = SymbolicRMSNorm(trace, prefix + ":q-a-norm", pool,
            model.q_lora_rank, model.target_semantics.rms_norm_eps,
            storage_program="vllm_c_cuda_0_11" if source_version == "vllm_0_11_0" else "vllm_c_cuda",
            model_execution_version=source_version)
        self.kv_a_layernorm = SymbolicRMSNorm(trace, prefix + ":kv-a-norm", pool,
            model.kv_lora_rank, model.target_semantics.rms_norm_eps,
            storage_program="vllm_c_cuda_0_11" if source_version == "vllm_0_11_0" else "vllm_c_cuda",
            model_execution_version=source_version)
        self.q_b_proj = _source_linear(trace, model, pool, prefix + ":q-b", model.q_lora_rank,
            self.heads * (model.qk_nope_head_dim + model.qk_rope_head_dim), path + ".q_b_proj")
        self.rotary_emb = DeepseekV3Rotary(trace, prefix + ":rope", pool,
            self.heads, 1, model.qk_rope_head_dim, rotary_cache, model_execution_version=source_version)


class DeepseekV3MLAInput011(DeepseekV3MLAInput):
    """Pinned0.11 layers/mla.py forward_native ordering, no fused RMSNorm."""

    @contextmanager
    def __call__(self, positions, hidden_states):
        model, rows = self.model, hidden_states.shape[0]
        qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
        q_c, kv_lora = qkv_lora.split((model.q_lora_rank, model.kv_lora_rank + model.qk_rope_head_dim))
        q_c = self.q_a_layernorm(q_c)
        q = self.q_b_proj(q_c)[0]
        kv_c, k_pe = kv_lora.split((model.kv_lora_rank, model.qk_rope_head_dim))
        latent = self.kv_a_layernorm(kv_c)
        q = q.view_as_shape(rows, self.heads, model.qk_nope_head_dim + model.qk_rope_head_dim)
        k_pe = k_pe.unsqueeze(1)
        _, k_pe = self.rotary_emb(positions, q.narrow(-1, model.qk_nope_head_dim, model.qk_rope_head_dim), k_pe)
        yield q, latent, k_pe


class DeepseekV3PrefillBackend011(MLAFreshPrefillBackend):
    """0.11 MLACommonImpl expands latent KV then torch.cat materializes K."""

    def _expand_kv(self, latent, rope):
        model, rows = self.model, latent.shape[0]
        kv = self.kv_b_proj(latent)[0].view_as_shape(rows, self.heads, model.qk_nope_head_dim + model.v_head_dim)
        nope, value = kv.split((model.qk_nope_head_dim, model.v_head_dim))
        key = SymbolicConcat(self.trace, self.prefix + ":concat-key", self.pool)(
            nope, rope.expand(rows, self.heads, model.qk_rope_head_dim))
        return key, value


class DeepseekV3ContextBackend011(MLAContextPrefillBackend, DeepseekV3PrefillBackend011):
    """0.11 merges O/LSE into fresh output, then copies to caller output."""

    def __call__(self, query, latent, rope, output):
        fresh = self.trace.tensor(self.trace.unique_name(self.prefix + ":context-merged-output"), output.shape, "bf16")
        super().__call__(query, latent, rope, fresh)
        self.copy_output(fresh, output)


class DeepseekV3DecodeAttention(DeepseekV2MLADecodeAttention):
    """Reuse absorption, cache append, latent attention and output forward."""

    def __init__(self, trace, model, pool, prefix, *, layer_index, group, collective,
                 kv_lens, cache, slots, slot_tensor, rotary_cache, q_lens=None,
                 attention_source=None, source_batch_invariant=None, source_version="vllm_0_27_1", reduce_results=True,
                 source_rows=None, source_batch=None, decode_backend=None):
        self.trace, self.model, self.name = trace, model, prefix
        self.layer_index = layer_index
        self.graph_token_shape = None
        input_type = DeepseekV3MLAInput011 if source_version == "vllm_0_11_0" else DeepseekV3MLAInput
        self.inputs = input_type(trace, model, pool, prefix, layer_index=layer_index,
            tp_size=1 if group is None else len(group.traces), rotary_cache=rotary_cache, source_version=source_version)
        self.heads = self.inputs.heads
        self.update = SymbolicMLACacheUpdate(trace, prefix + ":kv-update", pool, cache, slot_tensor,
            latent_dim=model.kv_lora_rank, rope_dim=model.qk_rope_head_dim, slots=slots)
        self.backend_source = decode_backend
        dynamic = trace._sequence_ports is not None
        if dynamic and source_batch is None:
            source_batch = trace._sequence_ports.batch
        self.q_lens = (1,) * len(kv_lens) if q_lens is None else q_lens
        self.rows = (trace._sequence_ports.rows if source_rows is None else source_rows) if dynamic else sum(self.q_lens)
        if decode_backend is not None:
            self.q_absorb = SymbolicBatchedLinear.mla(trace, prefix + ":q-absorb", pool, self.heads, model, key=True)
            self.latent = decode_backend
            self.v_up = SymbolicBatchedLinear.mla(trace, prefix + ":v-up", pool, self.heads, model, key=False)
        else:
            self.q_absorb = SymbolicBatchedLinear(trace, prefix + ":q-absorb", pool,
                self.heads, model.qk_nope_head_dim, model.kv_lora_rank)
            self.concat = SymbolicConcat(trace, prefix + ":concat-query", pool)
            multiquery = False if dynamic else any(q > 1 for q in self.q_lens)
            options = ({"q_lens": self.q_lens, "source_profile": attention_source,
                "source_batch_invariant": source_batch_invariant} if multiquery or dynamic else {})
            self.latent = SymbolicMLALatentDecode(trace, prefix + ":latent", pool,
                heads=self.heads, kv_lens=kv_lens, cache=cache,
                source_rows=self.rows, source_batch=source_batch, source_query_length=1, **options)
            self.v_up = SymbolicBatchedLinear(trace, prefix + ":v-up", pool, self.heads, model.kv_lora_rank, model.v_head_dim)
        projection = _source_linear(trace, model, pool, prefix + ":o-proj",
            self.heads * model.v_head_dim, model.hidden_size, f"model.layers.{layer_index}.self_attn.o_proj")
        if type(reduce_results) is not bool or group is not None and trace not in group.traces:
            raise ValueError("V3 attention output requires its actual TP group and explicit reduction branch")
        self.o_proj = projection if group is None or not reduce_results else SymbolicRowParallelLinear(projection, group, collective)

    def __call__(self, positions, hidden_states):
        rows = self.rows
        if (hidden_states.shape != (rows, self.model.hidden_size) or hidden_states.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"):
            raise ValueError("V3 MLA decode requires all declared BF16 query rows and INT64 positions")
        with self.inputs(positions, hidden_states) as (query, latent, rope):
            return self.o_proj(self._mla(query, latent, rope))[0]


class DeepseekV3PrefillAttention(DeepseekV2MLAFreshPrefillAttention):
    """Versioned MLA prefill, BF16/no fused output quant.

    Reuse the mathematical body after constructing the official V3 FP8
    projections. The source returns a fresh backend output, then copies it
    into the caller slice; context additionally gathers and merges O/LSE.
    """

    def __init__(self, trace, model, pool, prefix, *, layer_index, group, collective,
                 q_lens, cache, slots, slot_tensor, rotary_cache, context_chunk_rows=None,
                 context_lengths=(), context_offsets=(), context_chunk_alignment=None, context_page_runs=None,
                 source_version="vllm_0_27_1", reduce_results=True, fa3_hardware=None, fa3_length_inputs=None,
                 source_rows=None, source_batch=None, source_kv_lens=None):
        self.trace, self.model, self.pool, self.prefix = trace, model, pool, prefix
        self.q_lens, self.cache = q_lens, cache
        self.rows = (trace._sequence_ports.rows if source_rows is None else source_rows) if trace._sequence_ports is not None else sum(q_lens)
        input_type = DeepseekV3MLAInput011 if source_version == "vllm_0_11_0" else DeepseekV3MLAInput
        self.inputs = input_type(trace, model, pool, prefix, layer_index=layer_index,
            tp_size=1 if group is None else len(group.traces), rotary_cache=rotary_cache, source_version=source_version)
        self.heads = self.inputs.heads
        self.update = SymbolicMLACacheUpdate(trace, prefix + ":kv-update", pool, cache, slot_tensor,
            latent_dim=model.kv_lora_rank, rope_dim=model.qk_rope_head_dim, slots=slots)
        path = f"model.layers.{layer_index}.self_attn"
        if bool(context_lengths) != (bool(context_offsets) or context_page_runs is not None):
            raise ValueError("V3 batched contexts require matching lengths and offsets or pages")
        backend = ((DeepseekV3ContextBackend011 if context_lengths else DeepseekV3PrefillBackend011)
            if source_version == "vllm_0_11_0" else
            (MLAContextPrefillBackend if context_lengths else MLAFreshPrefillBackend))
        context = {"context_lengths": context_lengths, "context_offsets": context_offsets,
            "context_chunk_rows": context_chunk_rows, "context_chunk_alignment": context_chunk_alignment,
            "context_page_runs": context_page_runs} if context_lengths else {}
        self.prefill_backend = backend(trace, model, pool, prefix,
            heads=self.heads, q_lens=q_lens, cache=cache, module_path=path,
            fa3_hardware=fa3_hardware, fa3_length_inputs=fa3_length_inputs, fa3_model_version=source_version,
            source_rows=self.rows, source_batch=source_batch, source_kv_lens=source_kv_lens, **context)
        projection = _source_linear(trace, model, pool, prefix + ":o-proj",
            self.heads * model.v_head_dim, model.hidden_size, path + ".o_proj")
        if type(reduce_results) is not bool or group is not None and trace not in group.traces:
            raise ValueError("V3 attention output requires its actual TP group and explicit reduction branch")
        self.o_proj = projection if group is None or not reduce_results else SymbolicRowParallelLinear(projection, group, collective)

    def __call__(self, positions, hidden_states):
        rows = self.rows
        if hidden_states.shape != (rows, self.model.hidden_size) or positions.shape != (rows,):
            raise ValueError("fresh MLA inputs must cover all declared sequence rows")
        with self.inputs(positions, hidden_states) as (query, latent, rope):
            self.update(latent, rope)
            output = self.trace.tensor(self.trace.unique_name(self.prefix + ":attention-output"),
                (rows, self.heads * self.model.v_head_dim), "bf16")
            self._forward_mha(query, latent, rope, output)
            return self.o_proj(output)[0]


class _V3MixedSlots:
    """One model invocation's cache writes, split after the Q1 prefix."""

    def __init__(self, slots, num_decodes):
        self.all, self.num_decodes = slots, num_decodes
        if type(slots) is _SourceAxis:
            self.prefill = _SourceAxis("prefill_slots")
            self.decode = _SourceAxis("decode_slots")
        else:
            self.prefill = slots[num_decodes:]
            self.decode = slots[:num_decodes] if num_decodes else ()


class DeepseekV3MixedAttention(DeepseekV2MLAMixedAttention):
    """Ordinary MLA decode prefix and prefill suffix share QKV/RoPE."""

    def __init__(self, trace, model, pool, prefix, *, layer_index, group, collective,
                 q_lens, kv_lens, cache, slot_mapping, slot_tensor, rotary_cache, context_chunk_rows=None,
                 context_chunk_alignment=None, context_page_runs=None, source_version="vllm_0_27_1",
                 reduce_results=True, fa3_hardware=None, fa3_length_inputs=None, decode_backend=None):
        self.trace, self.model, self.prefix = trace, model, prefix
        slots, num_decodes = slot_mapping.all, slot_mapping.num_decodes
        ports = trace._sequence_ports
        dynamic = ports is not None
        self.rows = ports.rows if dynamic else sum(q_lens)
        self.num_decodes = num_decodes
        self.decode_rows = (0 if num_decodes == 0 else ports.decode_rows) if dynamic else sum(q_lens[:num_decodes])
        self.prefill_rows = (ports.rows if num_decodes == 0 else ports.prefill_rows) if dynamic else self.rows - self.decode_rows
        self.graph_token_shape = None
        self.update = SymbolicMLACacheUpdate(trace, prefix + ":kv-update", pool, cache, slot_tensor,
            latent_dim=model.kv_lora_rank, rope_dim=model.qk_rope_head_dim, slots=slots)
        if dynamic:
            prefill_q, prefill_kv = _SourceAxis("prefill_q_lens"), _SourceAxis("prefill_kv_lens")
            context_lengths, offsets = (), ()
            prefill_batch = ports.batch if num_decodes == 0 else ports.prefill_batch
        else:
            prefill_q, prefill_kv = q_lens[num_decodes:], kv_lens[num_decodes:]
            context_lengths = tuple(k - q for q, k in zip(prefill_q, prefill_kv))
            offsets, cursor = [], num_decodes
            if context_page_runs is None:
                for q, context in zip(prefill_q, context_lengths, strict=True):
                    offsets.append(slots[cursor] - context)
                    cursor += q
            prefill_batch = None
        self.prefill = DeepseekV3PrefillAttention(trace, model, pool, prefix + ":prefill",
            layer_index=layer_index, group=group, collective=collective,
            q_lens=prefill_q, cache=cache, slots=slot_mapping.prefill,
            slot_tensor=slot_tensor.narrow(0, self.decode_rows, self.prefill_rows), rotary_cache=rotary_cache,
            context_lengths=context_lengths if not dynamic and any(context_lengths) else (),
            context_offsets=tuple(offsets) if not dynamic and any(context_lengths) else (), context_chunk_rows=context_chunk_rows,
            context_chunk_alignment=context_chunk_alignment, context_page_runs=context_page_runs,
            source_version=source_version, reduce_results=reduce_results, fa3_hardware=fa3_hardware, fa3_length_inputs=fa3_length_inputs,
            source_rows=self.prefill_rows, source_batch=prefill_batch, source_kv_lens=prefill_kv)
        self.decode = None
        if num_decodes:
            decode_q = _SourceAxis("decode_q_lens") if dynamic else q_lens[:num_decodes]
            decode_kv = _SourceAxis("decode_kv_lens") if dynamic else kv_lens[:num_decodes]
            self.decode = DeepseekV3DecodeAttention(trace, model, pool, prefix + ":decode",
                layer_index=layer_index, group=group, collective=collective, kv_lens=decode_kv,
                cache=cache, slots=slot_mapping.decode, slot_tensor=slot_tensor.narrow(0, 0, self.decode_rows),
                rotary_cache=rotary_cache, source_version=source_version, reduce_results=reduce_results,
                q_lens=decode_q, source_rows=self.decode_rows, source_batch=num_decodes, decode_backend=decode_backend)

    def __call__(self, positions, hidden_states):
        if self.trace._sequence_ports is None:
            return super().__call__(positions, hidden_states)
        rows = self.rows
        if hidden_states.shape != (rows, self.model.hidden_size) or positions.shape != (rows,):
            raise ValueError("mixed MLA inputs must cover decode and fresh prefill rows")
        with self.prefill.inputs(positions, hidden_states) as (query, latent, rope):
            self.update(latent, rope)
            output = self.trace.tensor(self.trace.unique_name(self.prefix + ":attention-output"),
                (rows, self.prefill.heads * self.model.v_head_dim), "bf16")
            self.prefill._forward_mha(query.narrow(0, self.decode_rows, self.prefill_rows),
                latent.narrow(0, self.decode_rows, self.prefill_rows), rope.narrow(0, self.decode_rows, self.prefill_rows),
                output.narrow(0, self.decode_rows, self.prefill_rows))
            if self.decode is not None:
                self.decode._decode_into(query.narrow(0, 0, self.decode_rows),
                    output.narrow(0, 0, self.decode_rows))
            return self.prefill.o_proj(output)[0]


def _v3_sharded_tensor_workers(pool):
    """One expert shard per tensor rank, with no inter-group dispatch."""
    config = pool.parallel_plan.config
    return (config.enable_expert_parallel and config.is_rank_local
        and config.pipeline_parallel_size == 1 and config.tensor_parallel_size == config.expert_parallel_size == 8
        and not config.independent_expert_axis
        and HWSpec.source_contract_supported("h200_partial_source_programs", pool.hardware_id))


def _v3_hopper_gate(pool):
    config = pool.parallel_plan.config
    return (HWSpec.source_contract_supported("vllm_0_27_1_dsv3_router_float_out", pool.hardware_id)
        and config.is_rank_local
        and config.tensor_parallel_size == 8 and config.pipeline_parallel_size == 1
        and not config.enable_expert_parallel and not config.independent_expert_axis)


class DeepseekV3GroupedRouting(SymbolicOperator):
    def __init__(self, trace, name, pool, model, *, source_version="vllm_0_27_1"):
        super().__init__(trace, name, pool)
        self.model = model
        self.source_prefix = {"vllm_0_11_0": "vllm_0_11", "vllm_0_27_1": "vllm_0_27_1"}[source_version]
        self.bias = trace.tensor(name + ":correction-bias", (model.num_experts,), "fp32", persistent=True)

    def __call__(self, hidden, logits):
        model, rows = self.model, hidden.shape[0]
        if (hidden.dtype != "bf16" or logits.dtype not in ("bf16", "fp32")
                or logits.dtype == "fp32" and self.source_prefix != "vllm_0_27_1"
                or logits.shape != (rows, model.num_experts)):
            raise ValueError("DeepSeek-V3 routing requires its typed gate logits")
        node = self.node(OperatorType.VECTOR, {"tokens": rows, "experts": model.num_experts,
            "topk": model.num_experts_per_tok, "hidden": model.hidden_size,
            "intermediate": model.moe_intermediate_size}, logits.dtype, "moe_topk", {
                "source_component": self.source_prefix + "_symbolic_grouped_routing",
                "source_program": f"{self.source_prefix}_{logits.dtype}_sigmoid_bias_grouped_topk",
                "mathematical_program": f"{logits.dtype}_sigmoid_bias_grouped_topk_flops_bytes_v1",
                "normalize_topk_probability": model.target_semantics.moe_normalize_topk_probability,
                "expert_group_count": model.target_semantics.moe_group_count,
                "topk_group_count": model.target_semantics.moe_topk_group_count,
                "routed_scaling_factor": 1.0})
        return self.trace.call_outputs(node, (logits, self.bias), outputs=(
            ("weights", (rows, model.num_experts_per_tok), "fp32"),
            ("ids", (rows, model.num_experts_per_tok), "int32")))


class DeepseekV3Experts(SymbolicOperator):
    def __init__(self, trace, name, pool, model, *, resolution, invocation_id, layer, tp_size=8,
                 expert_parallel_size=1, expert_rank=0, expert_tp_size=None):
        super().__init__(trace, name, pool)
        self.model, self.resolution, self.invocation = model, resolution, invocation_id
        self.layer = layer
        if resolution is _UNBOUND_ROUTE and trace._sequence_ports is None:
            raise ValueError("V3 unbound expert routes require an open source program")
        if not is_deepseek_v3_parallel_model_scope(model, tp_size, 1, expert_parallel=expert_parallel_size > 1):
            raise ValueError("V3 expert widths require whole source FP8 scale blocks")
        expert_tp = (1 if expert_parallel_size > 1 else tp_size) if expert_tp_size is None else expert_tp_size
        if (type(expert_parallel_size) is not int or expert_parallel_size < 1
                or type(expert_rank) is not int or not 0 <= expert_rank < expert_parallel_size
                or type(expert_tp) is not int or expert_tp < 1
                or expert_parallel_size > 1 and expert_tp != 1 or model.moe_intermediate_size % expert_tp
                or model.moe_intermediate_size // expert_tp % 128):
            raise ValueError("V3 expert source requires whole block128 FP8 shards and a valid linear owner")
        self.tp_size = tp_size
        self.expert_size, self.expert_rank, self.expert_tp = expert_parallel_size, expert_rank, expert_tp
        frame = expert_frame()
        if frame is None:
            self.owned = linear_expert_partition(model.num_experts, expert_parallel_size, expert_rank)
        else:
            if resolution is _UNBOUND_ROUTE:
                if frame.resolutions is not None or frame.traces[trace.rank] is not trace:
                    raise ValueError("open V3 expert requires its deployed rank and unbound route")
                shard = frame.program.expert_shards[trace.rank, layer]
            else:
                shard = frame.shard(trace, resolution)
                self.invocation = resolution.routing_provenance["moe_invocation_id"]
            self.shard = shard
            self.owned = shard.layout.expert_ids
            self.expert_size, self.expert_rank = len(shard.participants), shard.owner
            self.expert_tp = shard.layout.expert_tensor_degree

    def __call__(self, hidden, weights, ids, *, input_scales=None):
        model, rows = self.model, hidden.shape[0]
        unbound = self.resolution is _UNBOUND_ROUTE
        counts = _UNBOUND_ROUTE if unbound else self.resolution.tokens_per_expert
        if (hidden.shape != (rows, model.hidden_size) or hidden.dtype != ("bf16" if input_scales is None else "fp8")
                or input_scales is not None and (input_scales.shape != (rows, model.hidden_size // 128) or input_scales.dtype != "fp32")
                or weights.shape != (rows, model.num_experts_per_tok) or weights.dtype != "fp32"
                or ids.shape != weights.shape or ids.dtype != "int32"
                or not unbound and (len(counts) != model.num_experts or sum(counts) != rows * model.num_experts_per_tok)):
            raise ValueError("DeepSeek-V3 experts require conserved declared routing and typed ports")
        owned = self.owned
        local_counts = (_UNBOUND_ROUTE if unbound else tuple(counts[index] for index in owned))
        provenance = {"layer_index": self.layer} if unbound else dict(self.resolution.routing_provenance)
        node = self.node(OperatorType.FUSED_MOE, {"tokens": rows, "experts": model.num_experts,
            "topk": model.num_experts_per_tok, "hidden": model.hidden_size,
            "intermediate": model.moe_intermediate_size // self.expert_tp}, "bf16", "full", {
                "source_component": "symbolic_dsv3_routed_experts", "expert_parallel_size": self.expert_size,
                "expert_rank": self.expert_rank, "owned_experts": owned,
                "tokens_per_expert": counts, "local_tokens_per_expert": local_counts,
                "source_expert_tensor_parallel_size": self.expert_tp,
                **({"source_dispatched_input_dtype": "fp8", "source_input_quantization": "pre_dispatch_group128_fp32_scales"}
                    if input_scales is not None else {}),
                "expert_placement_strategy": "linear", "moe_invocation_id": self.invocation,
                "output_is_reduced": False, "routed_scaling_factor": 1.0,
                "routed_weight_dtype": "fp8", "checkpoint_weight_dtype": "fp8", "weight_group_size": 0,
                "routing_source_stage": "moe_topk", "routing_provenance": provenance,
                "symbolic_workspace_complete": False})
        return self.trace.call(node, (hidden, weights, ids) if input_scales is None else (hidden, weights, ids, input_scales),
            shape=hidden.shape, dtype="bf16")


class DeepseekV3MoERunner(DeepseekV2KimiMoERunner):
    """Modular FP8 TP/DP/EP source, with explicit prepare/finalize ports."""

    def __init__(self, trace, model, pool, prefix, group, collective, *, layer, resolution, invocation,
                 source_version="vllm_0_27_1", expert_context=None, hardware_id=None, small_gate=False):
        tp_size = 1 if group is None else len(group.traces)
        if group is not None and trace not in group.traces:
            raise ValueError("V3 MoE must use its actual physical tensor group")
        if expert_context is not None and (not isinstance(expert_context, _V3MoEContext) or expert_context.tensor_size != tp_size):
            raise ValueError("V3 MoE requires a normalized physical expert context")
        context = _V3MoEContext(tp_size) if expert_context is None else expert_context
        self.trace, self.context = trace, context
        self.expert_parallel_size, self.invocation_id = context.expert_size, invocation
        # GateLinear receives out_dtype=None for this checkpoint. Its small
        # CUDA wrapper calls torch.empty(dtype=None) after the model loader
        # restores the process default FP32. F.linear retains BF16 instead.
        self.gate = SymbolicLinear(trace, prefix + ":router", pool, model.hidden_size,
            model.num_experts, kind=OperatorType.ROUTER, output_dtype="fp32" if small_gate else None)
        self.shared_experts = DeepseekV2MLP(trace, model, pool, prefix + ":shared", tp_size=1 if context.moe_sequence_parallel else tp_size,
            intermediate_size=model.moe_intermediate_size, module_path=f"model.layers.{layer}.mlp.shared_experts",
            reduce_results=False)
        self.router = DeepseekV3GroupedRouting(trace, prefix + ":route", pool, model, source_version=source_version)
        self.routed_experts = DeepseekV3Experts(trace, prefix + ":routed", pool, model,
            resolution=resolution, invocation_id=invocation, tp_size=tp_size, expert_parallel_size=context.expert_size,
            expert_rank=context.expert_rank, expert_tp_size=context.expert_tp_size, layer=layer)
        self.input_quant = DeepseekV3ExpertInputQuant(trace, prefix + ":input-quant", pool)
        self.output_scale = SymbolicScalarMultiply(trace, prefix + ":output-scale", pool, model.routed_scaling_factor)
        torch213_output = (source_version == "vllm_0_27_1" and tp_size == 8
            and context.expert_size == 1 and context.group is None and hardware_id is not None
            and HWSpec.source_contract_supported("torch213_bf16_inplace_scalar_mul", hardware_id))
        add = SymbolicTorchBinary if torch213_output else SymbolicAdd
        self.add = add(trace, prefix + ":shared-add", pool)
        self.group, self.config, self.name, self.pool = group, collective, prefix, pool

    def __call__(self, hidden):
        context = self.context
        layout = self.trace.token_layout
        local_rows = context.model_sequence_parallel or layout is not None and layout.ordered_context and layout.sequence_output
        if context.moe_sequence_parallel and not local_rows and hidden is not None:
            hidden = context.shard(self.trace, hidden, pool=self.pool, name=self.name + ":sequence")
        shared_output, fused_output = self._forward_impl(hidden, hidden, hidden)
        if hidden is None:
            return None
        frame = expert_frame()
        if frame is not None:
            fused_output, shared_output = frame.reduce_shard(fused_output, self.routed_experts.shard,
                self.routed_experts.invocation, shared_output)
        if shared_output.shape != fused_output.shape:
            raise ValueError("V3 shared and routed experts must produce equal output shapes")
        fused_output = self.output_scale(fused_output)
        result = self.add(shared_output, fused_output)
        if frame is not None or local_rows:
            return result
        if context.moe_sequence_parallel:
            gathered = self.group.call(self.name + ":sequence-restore", result, pool_name=self.pool,
                config=context.gather, inplace=False, dim=0)
            return gathered if gathered.shape[0] == context.logical_rows else gathered.narrow(0, 0, context.logical_rows)
        if self.group is None:
            return result
        return self.group.call(self.name + ":all-reduce", result, pool_name=self.pool, config=self.config, inplace=False,
            moe_invocation_id=self.invocation_id if self.expert_parallel_size > 1 else None)

    def _forward_impl(self, hidden, router_logits, shared_input):
        logits = None if hidden is None else self.gate(hidden)[0]
        return self._apply_quant_method(hidden, logits, shared_input)

    def _apply_quant_method(self, hidden, logits, shared_input):
        shared = None if hidden is None else self.shared_experts(shared_input)
        weights, ids = (None, None) if hidden is None else self.router(hidden, logits)
        context = self.context
        if context.group is None:
            return shared, self.routed_experts(hidden, weights, ids)
        values, scales = (None, None) if hidden is None else self.input_quant(hidden)
        layout = self.trace.token_layout
        dimension = (layout.dispatch if layout is not None and layout.ordered_context else
                     "expert" if context.moe_sequence_parallel else "data")
        values, weights, ids, scales = tuple(context.group.call_variable(self.name + ":dispatch-" + role, self.trace, value,
            pool_name=self.pool, config=context.dispatch, rows_by_rank=context.rows, row_shape=(width,), dtype=dtype,
            group_dimension=dimension) for role, value, width, dtype in (
                ("input", values, self.routed_experts.model.hidden_size, "fp8"),
                ("weights", weights, self.routed_experts.model.num_experts_per_tok, "fp32"),
                ("ids", ids, self.routed_experts.model.num_experts_per_tok, "int32"),
                ("scales", scales, self.routed_experts.model.hidden_size // 128, "fp32")))
        fused = self.routed_experts(values, weights, ids, input_scales=scales)
        combined = context.group.call_variable(self.name + ":combine", self.trace, fused,
            pool_name=self.pool, config=context.combine, rows_by_rank=context.rows,
            row_shape=(self.routed_experts.model.hidden_size,), dtype="bf16", group_dimension=dimension,
            moe_invocation_id=self.invocation_id)
        if hidden is None:
            return None, None
        output = self.trace.tensor(self.trace.unique_name(self.name + ":finalize-output"), hidden.shape, "bf16")
        return shared, SymbolicCopy(self.trace, self.name + ":finalize-copy", self.pool)(combined, output)


class DeepseekV3Decoder(Qwen3DecoderLayer):
    def __init__(self, trace, model, pool, prefix, *, attention, mlp, source_version="vllm_0_27_1", sequence_context=None, tensor_group=None):
        if source_version not in ("vllm_0_11_0", "vllm_0_27_1"):
            raise NotImplementedError("V3 decoder Norm requires its explicit0.11 or0.27.1 source")
        self.remote_ffn = None
        self.input_layernorm = SymbolicRMSNorm(trace, prefix + ":input-norm", pool,
            model.hidden_size, model.target_semantics.rms_norm_eps,
            storage_program="vllm_c_cuda_0_11" if source_version == "vllm_0_11_0" else "vllm_c_cuda",
            model_execution_version=source_version)
        self.post_attention_layernorm = SymbolicRMSNorm(trace, prefix + ":post-attn-norm", pool,
            model.hidden_size, model.target_semantics.rms_norm_eps,
            storage_program="vllm_c_cuda_0_11" if source_version == "vllm_0_11_0" else "vllm_c_cuda",
            model_execution_version=source_version)
        self._source_prefix, self.attention_input = prefix, "q_a_proj"
        self.ffn_input = "router" if isinstance(mlp, DeepseekV3MoERunner) else "gate_up_proj"
        self.self_attn, self.mlp = attention, mlp
        self.trace, self.pool, self.prefix, self.sequence_context, self.tensor_group = trace, pool, prefix, sequence_context, tensor_group

    def __call__(self, positions, hidden, residual=None):
        if self.sequence_context is None:
            return super().__call__(positions, hidden, residual)
        context = self.sequence_context
        input_sp = residual is not None and hidden.shape[0] != positions.shape[0]
        if residual is None:
            residual, hidden = hidden, self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        if input_sp:
            gathered = self.tensor_group.call(self.prefix + ":sp-attention-input", hidden, pool_name=self.pool,
                config=context.gather, inplace=False, dim=0)
            hidden = gathered.narrow(0, 0, positions.shape[0]) if gathered.shape[0] != positions.shape[0] else gathered
        hidden = self.self_attn(positions, hidden)
        chunk = -(-context.logical_rows // context.tensor_size)
        padded_rows = chunk * context.tensor_size
        if hidden.shape[0] != padded_rows:
            padded = self.trace.tensor(self.trace.unique_name(self.prefix + ":attention-padded"), (padded_rows, hidden.shape[1]), "bf16")
            SymbolicCopy(self.trace, self.prefix + ":attention-pad-copy", self.pool)(hidden, padded.narrow(0, 0, hidden.shape[0]))
            SymbolicFillZero(self.trace, self.prefix + ":attention-pad-zero", self.pool)(padded.narrow(0, hidden.shape[0], padded_rows - hidden.shape[0]))
            hidden = padded
        hidden = self.tensor_group.call_variable(self.prefix + ":sp-attention-output", self.trace, hidden,
            pool_name=self.pool, config=context.combine, rows_by_rank=(chunk,) * context.tensor_size,
            row_shape=(hidden.shape[1],), dtype="bf16", group_dimension="tensor")
        if not input_sp:
            residual = context.shard(self.trace, residual, pool=self.pool, name=self.prefix + ":residual-chunk")
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden), residual


def _validate_context_embedding(layout, group, scheduled_ids):
    """Verify the current TP input against the original queue, including PCP padding."""
    if (group is not layout.tensor_group or group.participants != layout.rank.groups["tensor"]
            or layout.model_execution_version != "vllm_0_27_1" or layout.context is None):
        raise ValueError("V3 context embedding requires its own 0.27.1 tensor group and row layout")
    indices = layout.local_indices
    valid = len(indices)
    ids = layout.input_ids
    padding = layout.context.is_padding_by_rank[layout.lane]
    if (not isinstance(ids, tuple) or len(ids) != layout.rows or valid > layout.rows
            or padding != (False,) * valid + (True,) * (layout.rows - valid)
            or any(not 0 <= i < len(scheduled_ids) or ids[row] != scheduled_ids[i]
                   for row, i in enumerate(indices))
            or any(ids[row] != 0 or layout.context.slots_by_rank[layout.lane][row] != -1
                   for row in range(valid, layout.rows))):
        raise ValueError("V3 context embedding IDs disagree with scheduled rows or PCP padding")


class DeepseekV3Model(Qwen3Model):
    def __init__(self, trace, model, pool, group, collective, *, input_ids, kv_lens, slots,
                 cache_capacity_tokens, resolutions, invocations, q_lens, num_decodes,
                 attention_source=None, source_batch_invariant=None, context_chunk_rows=None, context_chunk_alignment=None,
                 context_page_runs=None, source_version="vllm_0_27_1",
                 layer_range=None, expert_context=None, dummy_run=False, dummy_workspace_min_rows=None, fa3_hardware=None, fa3_length_inputs=None,
                 source_phase=None, hardware_id, decode_metadata=None, small_gate=False):
        first, end = (0, model.num_hidden_layers) if layer_range is None else layer_range
        if not 0 <= first < end <= model.num_hidden_layers:
            raise ValueError("V3 source stage requires a nonempty contiguous layer range")
        self.first_stage, self.last_stage = first == 0, end == model.num_hidden_layers
        self.trace = trace
        self.model_execution_version = source_version
        self.sequence_context = expert_context if expert_context is not None and expert_context.model_sequence_parallel else None
        self.tensor_group, self.pool = group, pool
        self.hidden_size = model.hidden_size
        tp_size = 1 if group is None else len(group.traces)
        if group is not None and source_version != "vllm_0_27_1":
            raise NotImplementedError("V3 TP embedding requires its source-bound0.27.1 masked program")
        embedding_width = model.hidden_size
        masked_tp = self.first_stage and not dummy_run and tp_size > 1
        local_table = HWSpec.source_contract_supported("h200_partial_source_programs", hardware_id)
        layout = trace.token_layout
        if layout is not None and layout.ordered_context:
            # MoE may span context lanes. The first-stage vocabulary and
            # reduction still belong to the TP group of this one lane.
            masked_tp = masked_tp and local_table
            if masked_tp:
                _validate_context_embedding(layout, group, input_ids)
                embedding_width = _vocabulary_width(trace, model, pool, group, "embedding")
            input_ids = layout.input_ids
        elif masked_tp:
            # A replicated backbone owns its own TP table on the input
            # stage. Downstream expert shards do not participate in this sum.
            local = expert_context is None or expert_context.group is None
            # A single pipeline stage does not imply a native mask/gather
            # provider. Keep the same useful TP payload as a split pipeline.
            masked_tp = local_table or (local and self.last_stage
                and HWSpec.source_contract_supported("vllm_0_27_1_symbolic_masked_embedding", hardware_id)
                and (expert_context is None or expert_context.expert_size == 1))
            if masked_tp:
                embedding_width = _vocabulary_width(trace, model, pool, group, "embedding")
                for lane in _projection_lanes(trace)[1:]:
                    _vocabulary_width(lane, model, pool, group, "embedding")
        torch213_tp1 = (group is None and source_version == "vllm_0_27_1"
            and local_table
            and model.compute_dtype == "bf16" and model.hidden_size % 128 == 0)
        tp1_embedding = (SymbolicEmbedding(trace, "embedding", pool, model.hidden_size,
            "bf16", vocab_size=model.vocab_size, model_execution_version=source_version)
            if group is None else None)
        self.embed_tokens = ((partial(tp1_embedding, torch213_table=True, token_ids=input_ids)
            if torch213_tp1 else tp1_embedding) if group is None
            else SymbolicVocabParallelEmbedding(trace, "embedding", pool, embedding_width,
                model.vocab_size, group, collective, token_ids=None if dummy_run else input_ids,
                input_values_source="legacy_dummy_retained_buffer" if dummy_run else None,
                **({"fused": False, "mask_program": "vllm_0_27_1",
                    "model_execution_version": "vllm_0_27_1"} if masked_tp else {}))) if self.first_stage else None
        self.rope_cache = trace.tensor("model.rope-cache", (model.max_position_embeddings, model.qk_rope_head_dim),
            "bf16", persistent=True)
        rows = trace._sequence_ports.rows if trace._sequence_ports is not None else len(slots)
        slot_tensor = None if dummy_run else trace.tensor("slot_mapping", (rows,), "int64", persistent=True)
        self.layers = []
        if fa3_length_inputs is None and fa3_hardware is not None:
            fa3_length_inputs = {}
        from .traced_models import _FA3MLAGroup
        decode_backend = None if decode_metadata is None else _FA3MLAGroup(trace, pool, decode_metadata)
        mixed_slots = None
        for layer in range(first, end):
            prefix = f"layer-{layer}"
            partial_attention = self.sequence_context is not None and model.layer_uses_moe(layer)
            cache = None if dummy_run else trace.tensor(prefix + ":kv-cache", (cache_capacity_tokens,
                model.kv_lora_rank + model.qk_rope_head_dim), "bf16", persistent=True)
            if dummy_run:
                inputs = DeepseekV3MLAInput(trace, model, pool, prefix + ":attention", layer_index=layer,
                    tp_size=tp_size, rotary_cache=self.rope_cache)
                projection = _source_linear(trace, model, pool, prefix + ":attention:o-proj",
                    inputs.heads * model.v_head_dim, model.hidden_size, f"model.layers.{layer}.self_attn.o_proj")
                if group is not None and not partial_attention:
                    projection = SymbolicRowParallelLinear(projection, group, collective)
                attention = MLADummyAttention(trace, model, pool, prefix + ":attention", inputs=inputs,
                    projection=projection, workspace_min_rows=dummy_workspace_min_rows)
            elif (source_phase != "decode" if trace._sequence_ports is not None else num_decodes < len(q_lens)):
                # Keep the native tuple slices alive across these layers so
                # the trace can validate each once per cache capacity.
                if mixed_slots is None or type(slots) is not tuple:
                    mixed_slots = _V3MixedSlots(slots, num_decodes)
                attention = DeepseekV3MixedAttention(trace, model, pool, prefix + ":attention", layer_index=layer,
                    group=group, collective=collective, q_lens=q_lens, kv_lens=kv_lens,
                    cache=cache, slot_mapping=mixed_slots, slot_tensor=slot_tensor, rotary_cache=self.rope_cache,
                    context_chunk_rows=context_chunk_rows, context_chunk_alignment=context_chunk_alignment,
                    context_page_runs=context_page_runs,
                    source_version=source_version, reduce_results=not partial_attention, fa3_hardware=fa3_hardware,
                    fa3_length_inputs=fa3_length_inputs, decode_backend=decode_backend)
            else:
                attention = DeepseekV3DecodeAttention(trace, model, pool, prefix + ":attention", layer_index=layer,
                    group=group, collective=collective, kv_lens=kv_lens, cache=cache, slots=slots,
                    slot_tensor=slot_tensor, rotary_cache=self.rope_cache, q_lens=q_lens,
                    attention_source=attention_source, source_batch_invariant=source_batch_invariant, source_version=source_version,
                    reduce_results=not partial_attention, decode_backend=decode_backend)
            if model.layer_uses_moe(layer):
                mlp = DeepseekV3MoERunner(trace, model, pool, prefix + ":mlp", group, collective,
                    layer=layer, resolution=resolutions[layer], invocation=invocations[layer], source_version=source_version,
                    expert_context=expert_context, hardware_id=hardware_id, small_gate=small_gate)
            else:
                mlp = DeepseekV2MLP(trace, model, pool, prefix + ":mlp", intermediate_size=model.intermediate_size,
                    tp_size=tp_size, module_path=f"model.layers.{layer}.mlp", reduce_results=group is not None,
                    reduction_group=group, reduction_config=collective)
            self.layers.append(DeepseekV3Decoder(trace, model, pool, prefix, attention=attention, mlp=mlp,
                sequence_context=self.sequence_context if partial_attention else None, tensor_group=group,
                source_version=source_version))
        self.norm = (SymbolicRMSNorm(trace, "final-norm", pool, model.hidden_size,
            model.target_semantics.rms_norm_eps,
            storage_program="vllm_c_cuda_0_11" if source_version == "vllm_0_11_0" else "vllm_c_cuda",
            model_execution_version=source_version) if self.last_stage else None)

    def __call__(self, input_ids, positions, intermediate_tensors=None):
        if self.sequence_context is None:
            return super().__call__(input_ids, positions, intermediate_tensors)
        if not self.first_stage or not self.last_stage or intermediate_tensors is not None:
            raise ValueError("V3 across-layer SP is confined to the actual PP1 source branch")
        hidden = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        # Preserve the actual0.27.1 shape condition, including its one-row
        # branch, rather than inventing a GPU-runner padding/reorder receipt.
        if hidden.shape[0] != positions.shape[0]:
            combined = SymbolicConcat(self.trace, "sp-final-pair", self.pool)(hidden, residual)
            combined = self.tensor_group.call("sp-final-pair-gather", combined, pool_name=self.pool,
                config=self.sequence_context.gather, inplace=False, dim=0)
            if combined.shape[0] != positions.shape[0]:
                combined = combined.narrow(0, 0, positions.shape[0])
            hidden, residual = combined.split((self.hidden_size, self.hidden_size))
        hidden, _ = self.norm(hidden, residual)
        return hidden


class DeepseekV3MTPPredictorLayer:
    """Actual0.27.1 predictor, including all rows of its first draft pass.

    The caller owns shifted draft IDs, previous target/recycle hidden states,
    the routing resolution and sampling. This component does not implement
    target rejection, proposer input preparation or a complete MTP request.
    Source deepseek_mtp.py:103-134 returns pre-norm logits hidden plus a
    separately normalized recycle; compute_logits applies another head norm
    to the pre-norm input. No target IDs are substituted for draft IDs.
    Multiquery calls explicitly select causal Triton MLA with threshold one,
    or uniform BF16 FlashMLA with threshold128 and BATCH_INVARIANT=False.
    These source branches do not bind an installed attention provider.
    """

    def __init__(self, trace, model, pool, prefix, *, group, collective, gather,
                 input_token_ids, q_lens, kv_lens, slots, cache_capacity_tokens,
                 resolution, invocation_id, source_max_model_len=None, max_batched_tokens=None,
                 attention_source=None, source_batch_invariant=None, cache=None, rotary_cache=None, slot_tensor=None,
                 fa3_hardware=None, fa3_length_inputs=None):
        from .model_config import validate_named_target_identity
        validate_named_target_identity(model)
        if (model.model_id != "deepseek-ai/DeepSeek-V3" or model.model_type != "deepseek_v3"
                or model.num_hidden_layers not in (32,61) or model.mtp_architecture != "deepseek_mtp"
                or model.num_mtp_layers != 1 or not model.mtp_layer_uses_moe(0)
                or model.compute_dtype != "bf16" or model.weight_dtype != "fp8"
                or not (len(group.traces) == 8
                    or model.config_sha256 == DEEPSEEK_V3_L32_CONFIG_SHA256 and len(group.traces) == 4)):
            raise NotImplementedError("V3 draft body requires registered0.27.1 FP8 single-MTP-layer TP source")
        validate_named_target_identity(model)
        if (not isinstance(q_lens, tuple) or not q_lens or any(type(q) is not int or q < 1 for q in q_lens)
                or not isinstance(kv_lens, tuple) or len(kv_lens) != len(q_lens)
                or any(type(k) is not int or not q <= k <= model.max_position_embeddings
                    for q, k in zip(q_lens, kv_lens))):
            raise ValueError("V3 draft body requires positive source query lengths and complete logical contexts")
        rows = sum(q_lens)
        num_decodes = next((index for index, q in enumerate(q_lens) if q > 1), len(q_lens))
        flashmla = attention_source == "vllm_0_27_1_causal_flashmla_bf16_source"
        if fa3_hardware is not None:
            if flashmla or fa3_hardware.hardware_id!="nvidia_h200":
                raise ValueError("FA3 MTP prefill cannot replace the declared FlashMLA provider or hardware")
            fa3_mla_source_revision_for_model(fa3_hardware, "vllm_0_27_1")
        if attention_source not in (None, "vllm_0_27_1_causal_triton_mla_source", "vllm_0_27_1_causal_flashmla_bf16_source"):
            raise NotImplementedError("V3 draft attention requires the declared0.27.1 causal source branch")
        if flashmla:
            if source_batch_invariant is not False:
                raise NotImplementedError("V3 FlashMLA source requires explicit BATCH_INVARIANT=False")
            if len(set(q_lens)) != 1 or max(q_lens) > 128:
                raise NotImplementedError("V3 FlashMLA source requires uniform queries<=128")
            num_decodes = len(q_lens)
        elif source_batch_invariant is not None:
            raise ValueError("V3 BATCH_INVARIANT declaration requires the explicit FlashMLA source")
        if num_decodes < len(q_lens) and attention_source is None:
            raise NotImplementedError("V3 multiquery draft body requires explicit causal Triton MLA or FlashMLA source selection")
        if any(q == 1 for q in q_lens[num_decodes:]):
            raise NotImplementedError("V3 draft body requires source decode-prefix query order")
        if source_max_model_len is not None and (type(source_max_model_len) is not int
                or not max(kv_lens) <= source_max_model_len <= model.max_position_embeddings):
            raise ValueError("V3 draft source maximum length must contain every context")
        if max_batched_tokens is not None and (type(max_batched_tokens) is not int or max_batched_tokens < rows):
            raise ValueError("V3 draft source batch limit must contain every query row")
        if any(q > 1 for q in q_lens) and (source_max_model_len is None or max_batched_tokens is None):
            raise NotImplementedError("V3 multiquery draft body requires explicit source context and batch limits")
        if (type(cache_capacity_tokens) is not int or cache_capacity_tokens < sum(kv_lens)
                or not isinstance(slots, tuple) or len(slots) != rows or len(set(slots)) != rows
                or any(type(s) is not int or not 0 <= s < cache_capacity_tokens for s in slots)):
            raise ValueError("V3 draft cache requires distinct declared logical slots and complete context capacity")
        if not flashmla and any(q > 1 and k > q for q, k in zip(q_lens, kv_lens)):
            contexts = tuple(k - q for q, k in zip(q_lens[num_decodes:], kv_lens[num_decodes:]))
            if sum(contexts) > mla_context_workspace_rows(source_max_model_len):
                raise NotImplementedError("V3 draft context exceeds the guaranteed single-chunk source workspace")
            starts, cursor = [], 0
            for q, k in zip(q_lens, kv_lens):
                starts.append(slots[cursor] - (k - q))
                cursor += q
            if (any(start < 0 for start in starts)
                    or any(start + k > following for start, k, following in zip(starts, kv_lens, starts[1:]))
                    or slots != tuple(slot for start, q, k in zip(starts, q_lens, kv_lens)
                        for slot in range(start + k - q, start + k))):
                raise ValueError("V3 draft context requires disjoint logical cache coordinates")
        self.trace, self.model, self.rows, self.kv_lens = trace, model, rows, kv_lens
        self.position_values = tuple(position for q, k in zip(q_lens, kv_lens) for position in range(k - q, k))
        self.embed_tokens = SymbolicVocabParallelEmbedding(trace, prefix + ":embedding", pool,
            model.hidden_size, model.vocab_size, group, collective, token_ids=input_token_ids, fused=False,
            mask_program="vllm_0_27_1", model_execution_version="vllm_0_27_1")
        if len(input_token_ids) != rows:
            raise ValueError("V3 draft token IDs must cover its own draft rows")
        self.position_mask = SymbolicPositionZeroMask(trace, prefix + ":position-mask", pool)
        eps = model.target_semantics.rms_norm_eps
        self.enorm = SymbolicRMSNorm(trace, prefix + ":embedding-norm", pool, model.hidden_size, eps,
            model_execution_version="vllm_0_27_1")
        self.hnorm = SymbolicRMSNorm(trace, prefix + ":hidden-norm", pool, model.hidden_size, eps,
            model_execution_version="vllm_0_27_1")
        self.concat = SymbolicConcat(trace, prefix + ":concat", pool)
        # The source uses plain torch.nn.Linear, without the checkpoint's
        # quant_config, for the embedding/hidden merge projection.
        self.eh_proj = SymbolicLinear(trace, prefix + ":eh-proj", pool, 2 * model.hidden_size, model.hidden_size)
        if rotary_cache is None:
            rotary_cache = trace.tensor(prefix + ":rope-cache",
                (model.max_position_embeddings, model.qk_rope_head_dim), "bf16", persistent=True)
        if cache is None:
            cache = trace.tensor(prefix + ":kv-cache", (cache_capacity_tokens,
                model.kv_lora_rank + model.qk_rope_head_dim), "bf16", persistent=True)
        if slot_tensor is None:
            slot_tensor = trace.tensor(prefix + ":slot-mapping", (rows,), "int64", persistent=True)
        for value in (rotary_cache, cache, slot_tensor):
            trace._check_tensor(value)
        if (cache.shape != (cache_capacity_tokens, model.kv_lora_rank + model.qk_rope_head_dim)
                or cache.dtype != "bf16" or slot_tensor.shape != (rows,) or slot_tensor.dtype != "int64"
                or rotary_cache.shape != (model.max_position_embeddings, model.qk_rope_head_dim)
                or rotary_cache.dtype != "bf16"):
            raise ValueError("V3 recurrent draft requires the same typed logical KV/rotary storage and current slots")
        self.cache, self.rotary_cache = cache, rotary_cache
        if num_decodes < len(q_lens):
            attention = DeepseekV3MixedAttention(trace, model, pool, prefix + ":attention",
                layer_index=model.num_hidden_layers, group=group, collective=collective,
                q_lens=q_lens, kv_lens=kv_lens, slot_mapping=_V3MixedSlots(slots, num_decodes),
                cache=cache, slot_tensor=slot_tensor, rotary_cache=rotary_cache,
                context_chunk_rows=None if source_max_model_len is None else mla_context_workspace_rows(source_max_model_len),
                fa3_hardware=fa3_hardware,fa3_length_inputs=fa3_length_inputs)
        else:
            attention = DeepseekV3DecodeAttention(trace, model, pool, prefix + ":attention",
                layer_index=model.num_hidden_layers, group=group, collective=collective,
                kv_lens=kv_lens, cache=cache, slots=slots, slot_tensor=slot_tensor, rotary_cache=rotary_cache,
                q_lens=q_lens, attention_source=attention_source, source_batch_invariant=source_batch_invariant)
        mlp = DeepseekV3MoERunner(trace, model, pool, prefix + ":mlp", group, collective,
            layer=model.num_hidden_layers, resolution=resolution, invocation=invocation_id)
        self.mtp_block = DeepseekV3Decoder(trace, model, pool, prefix + ":decoder", attention=attention, mlp=mlp)
        self.residual_add = SymbolicAdd(trace, prefix + ":residual-add", pool)
        self.head_norm = SymbolicRMSNorm(trace, prefix + ":head-norm", pool, model.hidden_size, eps,
            model_execution_version="vllm_0_27_1")
        self.head = SymbolicTPLogitsProcessor(trace, prefix + ":head", pool,
            hidden_size=model.hidden_size, vocab_size=model.vocab_size, group=group, config=gather,
            model_execution_version="vllm_0_27_1")

    def __call__(self, input_ids, positions, previous_hidden_states, *, position_values):
        rows, model = self.rows, self.model
        for value in (input_ids, positions, previous_hidden_states):
            self.trace._check_tensor(value)
        if (input_ids.shape != (rows,) or input_ids.dtype != "int32"
                or positions.shape != (rows,) or positions.dtype != "int64"
                or previous_hidden_states.shape != (rows, model.hidden_size) or previous_hidden_states.dtype != "bf16"
                or not isinstance(position_values, tuple)
                or any(type(p) is not int for p in position_values)
                or position_values != self.position_values):
            raise ValueError("V3 draft body requires its own typed IDs, positions, previous hidden and exact contexts")
        embedded = self.embed_tokens(input_ids)
        embedded = self.position_mask(positions, embedded, position_values=position_values,
            model_execution_version="vllm_0_27_1")
        embedded, previous = self.enorm(embedded), self.hnorm(previous_hidden_states)
        hidden = self.eh_proj(self.concat(embedded, previous))[0]
        hidden, residual = self.mtp_block(positions, hidden, None)
        pre_final_hidden = self.residual_add(residual, hidden)
        return pre_final_hidden, self.head_norm(pre_final_hidden)

    def compute_logits(self, pre_final_hidden):
        return self.head(self.head_norm(pre_final_hidden))


def _stamp_v3_source_nodes(trace, model, profile, tp_size, version, *, source_batch_invariant=None):
    if source_batch_invariant is not None and (
            source_batch_invariant is not False or version != "vllm_0_27_1" or profile != SOURCE_PROFILE):
        raise ValueError("V3 normalization branch requires the explicit0.27.1 non-invariant source")
    for identifier, node in tuple(trace._nodes.items()):
        if (node.kind is OperatorType.ROUTER and "output_dtype" in node.attributes
                and node.attributes["output_dtype"] == "fp32"):
            x, weight = (trace._views[name] for name in node.attributes["symbolic_tensor_inputs"])
            out, = (trace._views[name] for name in node.attributes["symbolic_tensor_outputs"])
            if (version != "vllm_0_27_1" or tp_size != 8 or profile != SOURCE_PROFILE
                    or (x.dtype, weight.dtype, out.dtype) != ("bf16", "bf16", "fp32")
                    or (x.shape[-1], weight.shape, out.shape[-1]) != (7168, (256, 7168), 256)
                    or any(t.offset_bytes or tuple(t.strides_bytes) != stride for t, stride in
                        ((x, (14336, 2)), (weight, (14336, 2)), (out, (1024, 4))))):
                raise ValueError("Hopper V3 small router requires aligned BF16 operands and packed FP32 logits")
            moe = model.target_semantics
            trace._nodes[identifier] = node.with_attributes({**node.attributes,
                "gate_linear_source": "vllm_0_27_1_dsv3_router_float_out",
                "score_function": moe.moe_score_function, "topk_method": moe.moe_topk_method,
                "expert_group_count": moe.moe_group_count, "topk_group_count": moe.moe_topk_group_count,
                "normalize_topk_probability": moe.moe_normalize_topk_probability})
        if node.kind is OperatorType.NORM and source_batch_invariant is False:
            if ("model_execution_version" not in node.attributes
                    or node.attributes["model_execution_version"] != version
                    or "source_storage_profile" not in node.attributes
                    or node.attributes["source_storage_profile"] != "vllm_c_cuda"
                    or ("source_batch_invariant" in node.attributes
                        and node.attributes["source_batch_invariant"] is not False)):
                raise ValueError("V3 normalization source disagrees with its declared CUDA storage program")
            # layernorm.RMSNorm.forward_cuda and FlashMLA.forward_mqa read
            # the same envs.VLLM_BATCH_INVARIANT in the pinned0.27.1 source.
            # Only FlashMLA declares this fact here. Ordinary target runs
            # can separately bind the CUDA wrapper during execution.
            node = replace(node, attributes={**node.attributes,
                "source_batch_invariant": False})
            trace._nodes[identifier] = node
        if ("source_component" in node.attributes and node.attributes["source_component"] in (
                "symbolic_mla_fresh_prefill_mathematical", "symbolic_mla_context_prefill_mathematical",
                "symbolic_mla_decode_mathematical", "symbolic_mla_cache_update", "symbolic_dsv3_routed_experts",
                "vllm_0_27_1_symbolic_grouped_routing", "vllm_0_11_symbolic_grouped_routing",
                "vllm_0_27_1_symbolic_mtp_eager", "vllm_0_27_1_symbolic_mtp_position_where")):
            trace._nodes[identifier] = replace(node, attributes={**node.attributes,
                "source_model_profile": profile, "source_tensor_parallel_size": tp_size,
                "source_model_config_sha256": model.config_sha256,
                "source_target_layers": model.num_hidden_layers,
                "source_model_execution_version": version})


def _v3_step_lengths(model, step, pool, input_ids, positions, slot_mapping, cache_capacity_tokens,
                     source_max_model_len, max_batched_tokens, *, dummy_run=False, native_pages=False, native_decode=False):
    """Validate the concrete V3 row and cache domain before tracing or binding."""
    if (step.pool_name != pool.name or not step.requests or any(
            # Resume can replay part of an already generated sequence. The
            # scheduler reports the previous high-water interval separately.
            # At most one new decode row remains when MTP is disabled.
            not ((r.phase == "decode" and r.computed_tokens > 0 and r.input_tokens == 0
                  and r.scheduled_tokens - r.recomputed_tokens <= 1)
                or (r.phase == "prefill" and r.scheduled_tokens > 0 and r.computed_tokens >= 0))
            or r.mtp_proposer_mode != "disabled" for r in step.requests)):
        raise NotImplementedError("DeepSeek-V3 requires ordinary single-token decode and/or prefill with MTP off")
    rows = sum(r.scheduled_tokens for r in step.requests)
    for name, values in (("input_ids", input_ids), ("positions", positions), ("slot_mapping", slot_mapping)):
        if not isinstance(values, tuple) or len(values) != rows or any(type(value) is not int for value in values):
            raise ValueError(f"DeepSeek-V3 {name} requires explicit scheduled metadata")
    if (any(not 0 <= value < model.vocab_size for value in input_ids)
            or not dummy_run and positions != tuple(p for r in step.requests
                for p in range(r.computed_tokens, r.computed_tokens + r.scheduled_tokens))
            or any(not 0 <= value < model.max_position_embeddings for value in positions)):
        raise ValueError("DeepSeek-V3 IDs/positions must match its checkpoint and source contexts")
    q_lens = tuple(r.scheduled_tokens for r in step.requests)
    kv_lens = tuple(r.computed_tokens + r.scheduled_tokens for r in step.requests)
    num_decodes = next((index for index, q in enumerate(q_lens) if q > 1), len(q_lens))
    if any(q == 1 for q in q_lens[num_decodes:]):
        raise NotImplementedError("DeepSeek-V3 requires source decode-prefix order: query-length one before prefill")
    if source_max_model_len is not None and (type(source_max_model_len) is not int
            or not max(kv_lens) <= source_max_model_len <= model.max_position_embeddings):
        raise ValueError("DeepSeek-V3 source maximum length must contain every logical context")
    if max_batched_tokens is not None and (type(max_batched_tokens) is not int or max_batched_tokens < rows):
        raise ValueError("DeepSeek-V3 source batch limit must contain all scheduled rows")
    if pool.parallel_plan.config.pipeline_parallel_size > 1 and max_batched_tokens is None:
        raise ValueError("DeepSeek-V3 pipeline requires the explicit source worker intermediate capacity")
    histories = tuple(r.computed_tokens for r in step.requests[num_decodes:])
    context_page_runs = None
    if any(histories) and source_max_model_len is None:
        raise NotImplementedError("DeepSeek-V3 context prefill requires an explicit source context limit")
    pages = None
    if native_decode or any(histories) and native_pages:
        from .traced_models import _fa3_mla_slots, _fa3_mla_table_width, _mla_paged_context_runs, _mla_source_block_size

        page = _mla_source_block_size(step, pool)
        count = step.requests[0].kv_block_count
        if (any(len(r.kv_block_ids) != 1 or r.kv_block_count != count for r in step.requests)
                or count * page != cache_capacity_tokens):
            raise ValueError("DeepSeek-V3 cache geometry must agree with the scheduler pages")
        table = tuple(r.kv_block_ids[0] for r in step.requests)
        # The scheduler owns the table. Validate private writes separately
        # from shared read-only history before slicing its physical runs.
        pages = count, page, _fa3_mla_table_width(page, source_max_model_len), table
        if slot_mapping != _fa3_mla_slots(pages, q_lens, kv_lens, source_max_model_len, backend="DeepSeek-V3"):
            raise ValueError("DeepSeek-V3 append slots disagree with the scheduler pages")
        if any(histories):
            context_page_runs = _mla_paged_context_runs(table[num_decodes:], histories, page)
    elif any(histories):
        starts, cursor = [], 0
        for request in step.requests:
            starts.append(slot_mapping[cursor] - request.computed_tokens)
            cursor += request.scheduled_tokens
        if (any(start < 0 for start in starts)
                or any(start + k > following for start, k, following in zip(starts, kv_lens, starts[1:]))
                or slot_mapping != tuple(start + position for start, q, k in zip(starts, q_lens, kv_lens)
                    for position in range(k - q, k))):
            raise ValueError("DeepSeek-V3 context requires disjoint logical slots, not native page IDs")
    if not dummy_run and (type(cache_capacity_tokens) is not int
            or pages is None and cache_capacity_tokens < sum(kv_lens)
            or len(set(slot_mapping)) != rows or any(not 0 <= slot < cache_capacity_tokens for slot in slot_mapping)):
        raise ValueError("DeepSeek-V3 cache requires declared logical contexts and distinct update slots")
    return rows, q_lens, kv_lens, num_decodes, context_page_runs, pages


def trace_deepseek_v3_decode(model, step, pool, expert_routing, *, input_ids, positions, slot_mapping,
        cache_capacity_tokens, source_profile, target_sampling_source=None,
        source_max_model_len=None, max_batched_tokens=None, source_program_cache=None,
        _replica_context=None, _dummy_run=False, fa3_hardware=None, native_decode=False,
        _sequence_ports=None, _open_phase=None, _open_namespace=None, _open_small_gate=False,
        _open_declarations=None):
    """Official V3 prefill/mixed/decode source with optional explicit greedy.

    Inputs are already in decode-prefix source order (query threshold one),
    without an invented persistent InputBatch or runtime reorder receipt.
    """
    config = pool.parallel_plan.config
    from .model_config import validate_named_target_identity, DEEPSEEK_V3_L32_CONFIG_SHA256
    validate_named_target_identity(model)
    if source_program_cache is not None and type(source_program_cache) is not SourceProgramCache:
        raise TypeError("V3 source reuse requires its run-local SourceProgramCache")
    if _replica_context is not None and not isinstance(_replica_context, MLAReplicaContext):
        raise TypeError("V3 distributed source requires its normalized replica context")
    if (type(_dummy_run) is not bool or _dummy_run and (_replica_context is None
            or source_profile != SOURCE_PROFILE or len(step.requests) != 1
            or step.requests[0].request_id != "_dummy_req_0" or step.token_count != 1
            or input_ids != (0,) or positions != (0,) or slot_mapping != (-1,)
            or cache_capacity_tokens is not None or type(source_max_model_len) is not int)):
        raise ValueError("V3 dummy source requires its private one-row DP dummy without request/cache coordinates")
    source011 = source_profile == SOURCE_PROFILE_011
    open_source = _sequence_ports is not None
    if _open_declarations is not None and (not open_source or type(_open_declarations) is not _RankDeclarations):
        raise ValueError("V3 tensor declarations require open sequence ports and a rank declaration scope")
    if open_source and (not isinstance(_sequence_ports, _SequencePorts) or _open_phase not in ("decode", "prefill", "mixed")
            or source011 or _replica_context is not None or _dummy_run or step is not None
            or not _open_namespace or not config.is_rank_local or config.pipeline_parallel_size != 1):
        raise NotImplementedError("V3 open source requires the0.27.1 PP1/DP1 eager target")
    if not open_source and (_open_phase is not None or _open_namespace is not None):
        raise ValueError("V3 source phase requires open sequence ports")
    local_tp4 = (not source011 and model.config_sha256 == DEEPSEEK_V3_L32_CONFIG_SHA256
        and model.num_hidden_layers == 32 and config.tensor_parallel_size == 4)
    source_version = "vllm_0_11_0" if source011 else "vllm_0_27_1"
    sampler = "vllm_0_11_plain_greedy_bf16" if source011 else "vllm_0_27_1_plain_greedy_bf16"
    if source011 and (config.tensor_parallel_size != 1 or config.pipeline_parallel_size != 1
            or model.num_hidden_layers != 61 or config.enable_expert_parallel or _replica_context is not None):
        raise NotImplementedError("native0.11 MLA source currently requires TP1")
    if (source_profile not in (SOURCE_PROFILE, SOURCE_PROFILE_011) or model.model_id != "deepseek-ai/DeepSeek-V3"
            or model.model_type != "deepseek_v3"
            or model.compute_dtype != "bf16" or model.weight_dtype != "fp8"
            or not is_deepseek_v3_parallel_model_scope(model, config.tensor_parallel_size, config.pipeline_parallel_size,
                expert_parallel=config.enable_expert_parallel or _replica_context is not None and _replica_context.expert_size > 1)
            or len(pool.ranks) != config.worker_count
            or not config.single_tensor_group_per_stage):
        raise NotImplementedError("DeepSeek-V3 requires FP8 legal whole-block TP/EP/nonempty PP, CP1 with "
            "explicit0.11.0 TP1/PP1 or0.27.1 source; "
            f"received source_profile={source_profile!r}")
    if fa3_hardware is not None:
        if source011 or fa3_hardware.hardware_id != pool.hardware_id:
            raise ValueError("DeepSeek FA3 source binding requires its explicit0.27.1 hardware pool")
        fa3_mla_source_revision_for_model(fa3_hardware, source_version)
    if target_sampling_source not in ((sampler,) if source011 else (None, sampler)):
        raise NotImplementedError(
            f"DeepSeek-V3 {'0.11.0' if source011 else '0.27.1'} target sampling requires "
            f"plain greedy source {sampler!r}; received {target_sampling_source!r}")
    context_chunk_alignment = context_page_runs = decode_metadata = decode_key = pages = None
    prefill_group = False
    if open_source:
        rows = _sequence_ports.rows
        q_lens, kv_lens = _SourceAxis("q_lens"), _SourceAxis("kv_lens")
        num_decodes = _sequence_ports.batch if _open_phase == "decode" else 0 if _open_phase == "prefill" else _sequence_ports.decodes
    else:
        from .traced_models import _MLAContextGather, SourceDevice, _mla_native_page_table, _mla_source_block_size

        native = not source011 and _replica_context is None and _mla_native_page_table(step, config)
        rows, q_lens, kv_lens, num_decodes, context_page_runs, pages = _v3_step_lengths(
            model, step, pool, input_ids, positions, slot_mapping, cache_capacity_tokens, source_max_model_len,
            max_batched_tokens, dummy_run=_dummy_run, native_pages=native, native_decode=native_decode)
        if native_decode:
            from .traced_models import _fa3_mla_decode_metadata
            if (not native or fa3_hardware is None or not num_decodes or any(q <= 512 for q in q_lens[num_decodes:])
                    or max(kv_lens) != max(kv_lens[:num_decodes])):
                raise NotImplementedError("V3 FA3 requires Q1 decode with the full batch maximum and native pages")
            count, page, width, table = pages
            decode_metadata = _fa3_mla_decode_metadata(fa3_hardware, model.num_attention_heads // config.tensor_parallel_size,
                q_lens[:num_decodes], kv_lens[:num_decodes], (count, page, width, table[:num_decodes]),
                source_max_model_len, version=source_version)
            _, metadata = decode_metadata
            decode_key = count, page, width, metadata["fa3_mla_splits"], metadata["fa3_mla_decode_revision"]
        prefill = step.requests[num_decodes:]
        if source011 and any(r.phase == "decode" for r in prefill):
            raise NotImplementedError("DeepSeek-V3 0.11 requires single-token decode")
        if any(r.computed_tokens for r in prefill):
            if source011:
                if not all(r.computed_tokens for r in prefill):
                    raise NotImplementedError("DeepSeek-V3 0.11 requires history on every context request")
                if sum(r.computed_tokens for r in prefill) > mla_context_workspace_rows(source_max_model_len):
                    raise NotImplementedError("DeepSeek-V3 0.11 context exceeds the source guaranteed single-chunk workspace")
            else:
                context_chunk_alignment = _mla_source_block_size(step, pool)
                if (context_page_runs is not None and source_program_cache is not None
                        and not source_program_cache.requires_source_memory):
                    workspace = mla_context_workspace_rows(source_max_model_len)
                    context_page_runs = _MLAContextGather.plan(tuple(r.computed_tokens for r in prefill),
                        cache_capacity_tokens, context_page_runs, workspace, context_chunk_alignment, equal_shares=True)
        # Experts sharded over the same TP ranks keep a single KV arena
        # per worker. Their router and mathematical decode stay unchanged.
        sharded_prompt = _v3_sharded_tensor_workers(pool)
        # One prompt may follow a decode prefix. Its history must have a
        # fixed number of gather views even as the pages move. An explicit
        # memory trace still materializes every run of the current request.
        prefill_group = (len(prefill) == 1 and prefill[0].phase == "prefill"
            and (type(context_page_runs) is _MLAContextGather
                or decode_metadata is not None and not prefill[0].computed_tokens)
            and source_program_cache is not None and not source_program_cache.requires_source_memory
            and type(fa3_hardware) is SourceDevice and (_v3_hopper_gate(pool) or sharded_prompt)
            and model.num_hidden_layers > 1 and expert_frame() is None)
    small_gate = (_open_small_gate if open_source else not source011 and _replica_context is None
        and not _dummy_run and _v3_hopper_gate(pool) and rows <= _FP32_ROUTER_MAX_ROWS)
    namespace = _open_namespace if open_source else step.step_id
    # Independent replicas join on the global invocation, even though their
    # backbone TP submissions have distinct local namespaces.
    frame = expert_frame()
    invocation_root = frame.namespace if frame is not None else namespace
    invocations = (tuple(f"{invocation_root}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
        if _replica_context is None else _replica_context.invocations)
    resolutions = ((_UNBOUND_ROUTE,) * model.num_hidden_layers if open_source else
        _source_expert_resolutions(model, step, pool, expert_routing, invocations, rows)
        if _replica_context is None else _replica_context.resolutions)
    pipeline_decode = ((config.pipeline_parallel_size > 1 or decode_metadata is not None)
        and not open_source and num_decodes == len(q_lens) and all(q == 1 for q in q_lens))
    reusable = (source_program_cache is not None and not _BYPASS_REUSE.get()
        and (prefill_group or pipeline_decode) and not source011 and _replica_context is None
        and config.tensor_parallel_size > 1 and (prefill_group or not config.enable_expert_parallel)
        and not config.independent_expert_axis
        and config.data_parallel_size == config.sequence_parallel_size == config.decode_context_parallel_size == 1
        and _STORAGE_SOURCE.unchanged() and _DENSE_METADATA_SOURCE_CONTRACT.unchanged())
    if reusable:
        from .traced_models import _MLASourceProgram, _same_decode_nodes
        placement = _MLASourceProgram.current_placement(model, pool)
        reusable = placement is None or type(placement.operations) is MappingProxyType
    program = None
    if reusable:
        if prefill_group:
            from .traced_models import _fa3_prefill_splits

            # Full earlier chunks have fixed geometry. For the last one a
            # single row can change strides, a full workspace omits a view,
            # and FA3 can select different split buffers. Rebind every page.
            chunks = 0 if context_page_runs is None else len(context_page_runs.chunks)
            tail_layout = None
            if chunks:
                tail = context_page_runs.chunks[-1][0][2]
                split = _fa3_prefill_splits(q_lens[num_decodes:], (tail,),
                    model.num_attention_heads // config.tensor_parallel_size, False, fa3_hardware.num_compute_units)
                tail_layout = tail == 1, chunks > 1 and tail == workspace, split
            # A short final prompt can switch out of paged FA3. Its
            # mathematical decode readers have no prepare or page ports.
            # With sharded experts both full batches and short tails can
            # use mathematical decode. Keep their latest layouts separately.
            branch = ("v3-context", id(pool), chunks, bool(num_decodes), decode_metadata is not None,
                sharded_prompt and rows == max_batched_tokens)
            key = (branch, model, q_lens,
                source_profile, target_sampling_source, source_max_model_len, max_batched_tokens,
                cache_capacity_tokens, context_chunk_alignment, fa3_hardware, tail_layout, decode_key)
        else:
            key = ("v3-pp-q1", model, id(pool), q_lens, source_profile, target_sampling_source,
                source_max_model_len, max_batched_tokens, decode_key)
        program = source_program_cache.lookup(key)
        # A caller may retain the initial workers. Check their recorded
        # nodes and edges before deriving another step from those workers.
        if program is not None and (program.model is not model or not program.matches_placement(placement)
                or not program.topology_unchanged(program.graph)
                or not _same_decode_nodes(program.templates[()][1])):
            program = None
        if program is not None:
            from astermind.engine.compute.uni3sim.src.serving._reuse import bound_source
            from .traced_forward import _bind_eager_namespace

            if not program.source_unchanged():
                raise ValueError("V3 pipeline storage ports changed after source recording")
            routes = program.layer_routes(resolutions, invocations)
            if not prefill_group:
                result = program.bind_decode_rows(input_ids=input_ids, ordering=None, kv_lens=kv_lens,
                    slots=slot_mapping, capacity=cache_capacity_tokens, flashmla_pages=None,
                    decode_metadata=decode_metadata, routes=routes)
                if result.namespace != namespace:
                    result = _bind_eager_namespace(result, namespace)
                return bound_source(result)
            namespace = program.source.namespace
    if _replica_context is not None:
        stages = tuple(_replica_context.traces[stage * config.tensor_parallel_size:(stage + 1) * config.tensor_parallel_size]
            for stage in range(config.pipeline_parallel_size))
        groups = _replica_context.tensor_groups if config.tensor_parallel_size > 1 else (None,) * len(stages)
    else:
        stages = tuple(tuple(source_trace(rank=rank, namespace=f"{namespace}:rank-{rank}")
            for rank in pool.physical_ranks_for_pipeline_stage(stage)) for stage in range(config.pipeline_parallel_size))
        groups = tuple(None if len(traces) == 1 else _latent_group(traces,
            namespace if len(stages) == 1 else f"{namespace}:stage-{stage}", pool, step,
            model_execution_version=source_version) for stage, traces in enumerate(stages))
    if open_source:
        for stage in stages:
            for trace in stage:
                trace._sequence_ports = _sequence_ports
    mapping = pool.parallel_plan.layer_to_pipeline_stage
    ranges = tuple((mapping.index(stage), mapping.index(stage) + mapping.count(stage)) for stage in range(len(stages)))
    if mapping != tuple(stage for stage, (first, end) in enumerate(ranges) for _ in range(first, end)):
        raise ValueError("V3 requires complete contiguous pipeline layer assignments")
    collective = None if config.tensor_parallel_size == 1 else pool.collective_for("all_reduce")
    gather = None if config.tensor_parallel_size == 1 else pool.collective_for("all_gather")

    def forward(trace, stage, incoming):
        group = groups[stage]
        lane = stages[stage].index(trace)
        tp = config.tensor_parallel_size
        token_layout = trace.token_layout
        causal = token_layout is not None and token_layout.ordered_context
        if _replica_context is None or expert_frame() is not None:
            expert = _V3MoEContext(tp, config.expert_parallel_size, lane if config.enable_expert_parallel else 0)
        else:
            replica = _replica_context
            sp = replica.moe_sequence_parallel
            layout = replica.layouts[trace.rank]
            owners = layout.groups["expert"]
            sources = layout.groups[token_layout.dispatch if causal else "expert" if sp else "data"]
            expert = _V3MoEContext(tp, len(owners), owners.index(trace.rank), layout.expert_tensor_degree,
                replica.distribution_groups[sources],
                mla_dispatch_rows(replica.rows, replica.layouts, sources, tp, sp),
                pool.collective_for("all_gatherv"), pool.collective_for("reduce_scatterv"), sp, gather,
                token_layout.rows if causal else rows, lane, sp and not causal and config.pipeline_parallel_size == 1)
        network = DeepseekV3Model(trace, model, pool.name, group, collective,
            input_ids=input_ids,
            kv_lens=kv_lens, slots=slot_mapping, cache_capacity_tokens=cache_capacity_tokens,
            resolutions=resolutions, invocations=invocations, q_lens=q_lens, num_decodes=num_decodes,
            context_chunk_rows=None if source_max_model_len is None else mla_context_workspace_rows(source_max_model_len),
            context_chunk_alignment=context_chunk_alignment, context_page_runs=context_page_runs,
            source_version=source_version, fa3_hardware=fa3_hardware, expert_context=expert,
            layer_range=(0, 1) if program is not None else ranges[stage],
            dummy_run=_dummy_run, dummy_workspace_min_rows=mla_context_workspace_rows(source_max_model_len) if _dummy_run else None,
            source_phase=_open_phase, hardware_id=pool.hardware_id, decode_metadata=decode_metadata, small_gate=small_gate)
        ids = trace.tensor("input_ids", (token_layout.rows if causal else rows,), "int32") if network.first_stage else None
        pos = trace.tensor("positions", (rows,), "int64")
        hidden = network(ids, pos, intermediate_tensors=incoming)
        if not network.last_stage:
            return hidden
        if _dummy_run:
            SymbolicGather(trace, "dummy:selected-hidden", pool.name)(hidden, 1, indices=(rows - 1,))
            return None
        indices = trace.tensor("logits_indices", (_sequence_ports.batch if open_source else len(q_lens),), "int32")
        ends, offset = [], 0
        if open_source:
            ends = _sequence_ports.indices
        else:
            for length in q_lens:
                offset += length
                ends.append(offset - 1)
        selected = SymbolicLogitsRowSelect(trace, "logits-row-select", pool.name)(hidden, indices,
            selected_indices=ends if open_source else tuple(ends), model_execution_version=source_version, hardware_id=pool.hardware_id)
        logits = (SymbolicLinear(trace, "lm-head", pool.name, model.hidden_size,
            model.vocab_size, kind=OperatorType.LM_HEAD)(selected)[0] if group is None else
            SymbolicTPLogitsProcessor(trace, "lm-head", pool.name, hidden_size=model.hidden_size,
                vocab_size=model.vocab_size, group=group, config=gather, model_execution_version=source_version)(selected))
        if target_sampling_source is not None:
            sampled = SymbolicGreedy(trace, "target-sampler", pool.name)(logits, model_execution_version=source_version)

    traces = tuple(trace for stage in stages for trace in stage)
    if len(stages) > 1:
        source = ForwardPipelineGroup(traces, namespace=_replica_pipeline_namespace(step, _replica_context),
            collective_groups=tuple(groups) if config.tensor_parallel_size > 1 else ())
        source.source_scope = {"model_execution_version": source_version, "source_projection_only": True,
            "pipeline_layer_partition": tuple(end - first for first, end in ranges),
            "actual_provider_bound": False, "normal_capacity_accepted": False}
        # 0.27.1 parallel_state's flattened lane receive/gather and the
        # SP-off gpu_model_runner copy_ are the same shared source program.
        # Preserve0.27.1 identity instead of applying the helper's0.30 tag.
        if _dummy_run:
            _run_vllm_legacy_dummy_stages(source, rows=rows, hidden_size=model.hidden_size,
                max_batched_tokens=max_batched_tokens, run_stage=forward)
        else:
            layout = traces[0].token_layout
            _run_vllm030_pipeline_stages(source, pool,
                rows=layout.rows if layout is not None and layout.ordered_context else rows,
                hidden_size=model.hidden_size, max_batched_tokens=max_batched_tokens,
                run_stage=forward, mark_source_projection=False)
    elif (frame is None and _replica_context is None and not _BYPASS_REUSE.get()
            and (open_source or (source_program_cache is not None or _STORAGE_PROFILE.get() is step)
                and type(input_ids) is type(positions) is type(slot_mapping) is tuple)
            and (_v3_hopper_gate(pool) or _v3_sharded_tensor_workers(pool)) and _STORAGE_SOURCE.unchanged()):
        # Co-located expert partitions share the same TP row layout.
        # Validate every local projection, then bind each rank's storage,
        # vocabulary, expert ownership and collective submissions.
        source = groups[0]
        def tensor_forward(trace, _):
            trace._projection_lanes = stages[0]
            try:
                forward(trace, 0, None)
            finally:
                del trace._projection_lanes

        if open_source and _open_declarations is None:
            _open_declarations = _RankDeclarations()
        _trace_replicated_tensor_source(model, stages[0], source, (None,) * len(traces),
            config.expert_parallel_size, lambda trace, _: forward(trace, 0, None),
            replicated=True, group_forward=tensor_forward, declarations=_open_declarations,
            masked_token_ids=None if open_source else input_ids)
    else:
        for trace in traces:
            forward(trace, 0, None)
        source = traces[0] if groups[0] is None else groups[0]
    if program is not None:
        # The current first layer supplies each rank's actual tensor shapes,
        # page slices and FP8 storage. All layer routes were resolved above.
        result = program.bind_context_rows(source, routes, slot_mapping)
        if result.namespace != step.step_id:
            result = _bind_eager_namespace(result, step.step_id)
        return bound_source(result)
    for trace in traces:
        for identifier, node in tuple(trace._nodes.items()):
            if (local_tp4 and "source_component" in node.attributes and node.attributes["source_component"] in (
                    "symbolic_mla_decode_mathematical", "symbolic_mla_cache_update",
                    "vllm_0_27_1_symbolic_grouped_routing", "symbolic_dsv3_routed_experts")):
                node = replace(node, attributes={**node.attributes,
                    "source_model_config_sha256":model.config_sha256,
                    "source_model_profile":source_profile,"source_tensor_parallel_size":config.tensor_parallel_size,
                    "source_target_layers":model.num_hidden_layers,"source_model_execution_version":source_version})
                trace._nodes[identifier] = node
            if not source011:
                node = node.with_attributes({**node.attributes, "source_projection_only": True,
                    "model_execution_version": source_version, "model_source_profile": source_profile,
                    **({"slot_mapping_scope": "native_scheduler_page_slots"} if pages is not None
                        and node.kind is OperatorType.KV_UPDATE and node.variant == "mla_kv_cache" else {}),
                    **({"source_ordered_context": True}
                        if trace.token_layout is not None and trace.token_layout.ordered_context else {}),
                    **({"source_dummy_run": True, "source_actual_request_count": 0} if _dummy_run else {})})
                if ("source_component" in node.attributes
                        and node.attributes["source_component"] == "vllm_0_30_symbolic_vocab_embedding"):
                    node = node.with_attributes({**node.attributes,
                        "source_component": "vllm_0_27_1_symbolic_vocab_embedding_aggregate",
                        "embedding_source": "vllm_0_27_1_useful_tp_embedding_aggregate",
                        "aggregated_source_operations": ("mask_ids", "int64_gather", "masked_fill"),
                        "omitted_auxiliary_details": ("masked_id_and_mask_materializations", "foreign_row_zero_gather_reads", "separate_launches"),
                        "native_source_equivalence_bound": False})
            if ("source_component" in node.attributes and node.attributes["source_component"] in (
                    "symbolic_mla_fresh_prefill_mathematical", "symbolic_mla_context_prefill_mathematical")):
                trace._nodes[identifier] = replace(node, attributes={**node.attributes,
                    "source_model_profile": source_profile, "source_tensor_parallel_size": config.tensor_parallel_size})
            else:
                trace._nodes[identifier] = node
        if not source011:
            _stamp_v3_source_nodes(trace, model, source_profile, config.tensor_parallel_size, source_version)
    if reusable:
        if prefill_group and any(model.weight_dtype_for_module(
                f"model.layers.{layer}.self_attn.kv_b_proj", "Linear") != "fp8"
                for layer in range(model.num_hidden_layers)):
            return source
        program = _MLASourceProgram(source, model, pool, placement)
        if prefill_group:
            program.compile_context_rows(source, chunks, mixed=bool(num_decodes))
            # Keep only the latest layout of each source branch.
            source_program_cache._store_layout(key, program, replace_branch=True)
            return source
        program.compile_decode_rows(fa3_capacity=cache_capacity_tokens if decode_metadata is not None else None)
        source_program_cache.store(key, program)
        return program.snapshot()
    return source


def _v3_dispatch_declaration(model, rows, moe_sp):
    return {
        "source_dense_layers": model.num_dense_layers, "source_hidden_size": model.hidden_size,
        "source_moe_intermediate_size": model.moe_intermediate_size, "source_topk": model.num_experts_per_tok,
        "source_moe_groups": (model.target_semantics.moe_group_count, model.target_semantics.moe_topk_group_count),
        "source_routed_scale": model.routed_scaling_factor, "source_vocab_size": model.vocab_size,
        "source_data_parallel_rows": rows, "source_moe_sequence_parallel": moe_sp,
    }


def _dp_routes(model, step, pool, routing, work_rows, moe_sp):
    tp = pool.parallel_plan.config.tensor_parallel_size
    invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    physical_rows = sum(-(-count // tp) * tp for count in work_rows) if moe_sp else sum(work_rows)
    resolutions = _source_expert_resolutions(model, step, pool, routing, invocations, physical_rows)
    return invocations, physical_rows, resolutions


def _v3_idle_storage(model, pool, placement, routing, requests, moe_sp):
    """A dummy row runs the full backbone, including local PP buffers.

    Variable collectives allocate by local and total rows. DeepseekV3Experts
    returns the full gathered shape irrespective of the histogram. Its
    private workspace is outside this caller-storage projection.
    """
    from .runtime_inputs import dispatch_histograms

    cfg = pool.parallel_plan.config
    if not cfg.enable_expert_parallel or not placement.expert_shards:
        return None
    for layer, _, participants in placement.expert_layers:
        if any(placement.expert_shards[r, layer].dispatch != participants for r in participants):
            return None

    def check_routes(step, active):
        work = tuple(sum(queue) if queue else 1 for queue in active)
        _, total, resolutions = _dp_routes(model, step, pool, routing, work, moe_sp)
        checked = {}
        for layer, ordinal, participants in placement.expert_layers:
            resolution = resolutions[layer]
            if participants not in checked:
                split = mla_dispatch_rows(work, placement.ranks, participants, cfg.tensor_parallel_size, moe_sp)
                counts = dispatch_histograms(routing, model, pool, resolution.routing_provenance,
                                             participants, split, ordinal)
                checked[participants] = tuple(map(sum, zip(*counts, strict=True)))
            if (resolution.tokens_per_expert != checked[participants]
                    or sum(resolution.tokens_per_expert) != total * model.num_experts_per_tok):
                raise ValueError(f"{step.step_id}: per-source routes disagree with the current global histogram")

    return _idle_storage_permutation(model, pool, placement, routing, requests, check_routes)


def compile_v3_eager_programs(program, runtimes, cache, devices, *, step_request_bound=None,
                              query_tokens=None):
    from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
    from .traced_models import (_compile_eager_axes, _fa3_prefill_splits, _link_source_program,
        _register_eager_program, _mla_caller_hardware)

    model = program.model
    if _BYPASS_REUSE.get() or model.model_type != "deepseek_v3":
        return
    for name, pool_program in program.pools.items():
        pool, runtime = pool_program.pool, runtimes[name]
        config = pool.parallel_plan.config
        independent = config.independent_expert_axis
        if (runtime.symbolic_forward_source != SOURCE_PROFILE or runtime.graph_execution.enabled
                or config.pipeline_parallel_size != 1 or config.data_parallel_size != 1
                or runtime.mtp_draft_sampling_source == "vllm_0_27_1_eager_full_logits_greedy"
                or not independent and not config.is_rank_local
                or independent and (not pool_program.tensor_sources
                    or any(not local.parallel_plan.config.is_rank_local for _, _, local in pool_program.tensor_sources))):
            continue
        fa3_hardware = _mla_caller_hardware(pool, runtime, devices)
        branches, prefill = {}, None
        hopper = _v3_hopper_gate(pool)
        sharded = _v3_sharded_tensor_workers(pool)
        tensor_workers = hopper or sharded
        budget = query_tokens[name] if query_tokens is not None and name in query_tokens else None
        phases = ("decode", "prefill", "mixed")
        if budget is not None and pool.role != "colocated":
            phases = (pool.role,)
        for phase in phases:
            gates = (False, True) if hopper else (False,)
            split_modes = (False, True) if fa3_hardware is not None and phase != "decode" else (False,)
            sequences = (False,) if phase == "mixed" else (True, False)
            if budget is not None and phase != "decode":
                # History chunks with more than one token take the concrete
                # context path. Here at most one fresh prompt follows the
                # one-token prefix and it fills the remaining budget.
                gates = (hopper and budget <= _FP32_ROUTER_MAX_ROWS,)
                if phase == "prefill":
                    sequences = (True,)
                elif budget <= 2:
                    continue
            for one_sequence, split, small_gate in product(sequences, split_modes, gates):
                if not one_sequence and step_request_bound == 1:
                    continue
                # Each decode request contributes exactly one row. The bound
                # is checked before dispatch, including after client refill.
                if (hopper and phase == "decode" and not small_gate and (one_sequence
                        or step_request_bound is not None and step_request_bound <= _FP32_ROUTER_MAX_ROWS)):
                    continue
                # These branches bind only fresh causal prefill. The decode
                # prefix is excluded, so at most 16 keys fit in one FA3
                # 128-key tile and cannot allocate split workspaces.
                if small_gate and split:
                    continue
                if (split and budget is not None and prefill is not None
                        and (phase == "prefill" or step_request_bound == 2)):
                    # Use the actual traced head geometry. With two rows in
                    # a mixed batch, exactly one token precedes the prompt.
                    lens = (budget if phase == "prefill" else budget - 1,)
                    if _fa3_prefill_splits(lens, lens, prefill.shape["num_query_heads"],
                            prefill.attributes["causal"], int(fa3_hardware.num_compute_units)) == 1:
                        continue
                rows = 1 if phase == "decode" and one_sequence else _SourceAxis("T")
                batch = 1 if one_sequence else _SourceAxis("B")
                decodes = batch if phase == "decode" else 0 if phase == "prefill" else _SourceAxis("decodes")
                decode_rows = rows if phase == "decode" else 0 if phase == "prefill" else _SourceAxis("decode_rows")
                prefill_rows = 0 if phase == "decode" else rows if phase == "prefill" else _SourceAxis("prefill_rows")
                prefill_batch = 0 if phase == "decode" else batch if phase == "prefill" else _SourceAxis("prefill_batch")
                ports = _SequencePorts(rows, batch, 1 if phase == "decode" else _SourceAxis("max_query"),
                    _SourceAxis("kv"), _SourceAxis("capacity"), _SourceAxis("slots"), _SourceAxis("indices"),
                    decodes=decodes, decode_rows=decode_rows, prefill_rows=prefill_rows, prefill_batch=prefill_batch,
                    fa3_prefill_split=split)
                namespace = "source:" + name
                declarations = _RankDeclarations() if tensor_workers else None
                def forward(_dp, local_id, local):
                    return trace_deepseek_v3_decode(model, None, local, runtime.expert_routing,
                        input_ids=_SourceAxis("input_ids"), positions=_SourceAxis("positions"), slot_mapping=ports.slots,
                        cache_capacity_tokens=ports.capacity, source_profile=SOURCE_PROFILE,
                        target_sampling_source=runtime.target_sampling_source,
                        source_max_model_len=runtime.symbolic_source_max_model_len,
                        max_batched_tokens=runtime.symbolic_source_max_batched_tokens,
                        fa3_hardware=fa3_hardware, _sequence_ports=ports, _open_phase=phase, _open_namespace=local_id,
                        _open_small_gate=small_gate, _open_declarations=declarations)
                if independent:
                    source = trace_expert_replicas(pool_program, namespace, None, None, forward)
                else:
                    source = forward(0, namespace, pool)
                traces = (source,) if isinstance(source, ForwardTrace) else source.traces
                branch = _compile_eager_axes(source, rows, batch,
                    mla_projections=None if declarations is None else declarations.rank_projections)
                _register_eager_program(branch, None)
                if (phase in ("decode", "prefill") and devices is not None
                        and config.tensor_parallel_size > 1 and not independent
                        and (not config.enable_expert_parallel or sharded)):
                    # The TP sequence is fixed even when each lane owns a
                    # different shard. Expert counts and reductions stay live.
                    # Fresh prompts select their actual FA3 split and gate
                    # before binding lengths, embedding shards and routes.
                    branch._v3_tensor_pool = pool
                    device = devices[pool.hardware_id]
                    if device.supports_source_contract("vllm_source_vector_launch_binding"):
                        branch.graph.bind_model_execution_version(runtime.model_execution_version)
                    branch._retained_full_execution_context = (device, runtime.graph_execution,
                        runtime.norm_source_batch_invariant)
                # Read static per-rank head geometry from the actual TP source,
                # including when several TP groups serve independent experts.
                if fa3_hardware is not None and phase == "prefill" and prefill is None:
                    prefill = next(node for node in traces[0]._nodes.values() if node.variant == "mla_prefill")
                # All ranks and dependency slots are linked at startup. For
                # TP8 the first compact submission can compare actual layer
                # contracts instead of speculating on every open router,
                # split and sequence branch (including unused branches).
                _link_source_program(branch, program.deployment, branches.values(), defer_fold=tensor_workers)
                branches[phase, one_sequence, split, small_gate] = branch
        cache.v3_programs[name] = (model, pool, runtime.target_sampling_source,
            fa3_hardware, prefill, MappingProxyType(branches))


def bind_v3_eager_program(model, step, pool, runtime, *, input_ids, positions, slot_mapping,
        cache_capacity_tokens, cache, expert_routes=None):
    from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE, bound_source
    from .traced_forward import _bind_eager_namespace
    from .traced_models import _bind_eager_axes, _fa3_prefill_layout, _source_expert_resolutions

    if _BYPASS_REUSE.get() or pool.name not in cache.v3_programs:
        return None
    if any(r.scheduled_tokens > 1 and r.computed_tokens for r in step.requests):
        return None
    rows, q_lens, kv_lens, decodes, _, _ = _v3_step_lengths(model, step, pool, input_ids, positions, slot_mapping,
        cache_capacity_tokens, runtime.symbolic_source_max_model_len, runtime.symbolic_source_max_batched_tokens)
    phase = "decode" if decodes == len(q_lens) else "prefill" if decodes == 0 else "mixed"
    owner, placement, sampler, hardware, prefill, branches = cache.v3_programs[pool.name]
    one_sequence = len(q_lens) == 1
    if (owner is not model or placement is not pool or sampler != runtime.target_sampling_source
            or runtime.symbolic_forward_source != SOURCE_PROFILE or runtime.graph_execution.enabled
            or pool.parallel_plan.config.independent_expert_axis != (expert_routes is not None)):
        raise ValueError("V3 binding disagrees with its compiled deployment or source")
    fa3_prefill = None
    if prefill is not None and phase != "decode":
        fa3_prefill = _fa3_prefill_layout(prefill, hardware, q_lens[decodes:], kv_lens[decodes:])
    split = fa3_prefill is not None and fa3_prefill[1] is not None
    small_gate = _v3_hopper_gate(pool) and rows <= _FP32_ROUTER_MAX_ROWS
    branch = branches[phase, one_sequence, split, small_gate]
    control = ("v3_eager", model, pool.name, phase, one_sequence, split, small_gate)
    previous = cache.lookup(control)
    if previous is not None and previous is not branch:
        raise ValueError("V3 source program changed after initialization")
    if expert_routes is None:
        invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
        resolutions = _source_expert_resolutions(model, step, pool, runtime.expert_routing, invocations, rows)
        expert_routes = invocations, resolutions
    arguments = dict(input_ids=input_ids, positions=positions, slot_mapping=slot_mapping,
        cache_capacity_tokens=cache_capacity_tokens, graph_token_shape=None,
        source_profile=runtime.symbolic_forward_source, model_execution_version=runtime.model_execution_version)
    if fa3_prefill is not None:
        arguments["fa3_prefill"] = fa3_prefill
    result = _bind_eager_axes(branch, model, arguments, q_lens, kv_lens,
        routes=expert_routes)
    if "_v3_tensor_pool" in vars(branch) and not cache.requires_source_memory:
        # Bind this invocation's transient sizes to the validated rank-local
        # lifetimes before projecting the step ID. Persistent KV views stay live.
        cache.bind_capture_group(branch, result, result.namespace)
    # A single trace owns its rank suffix. Groups keep it on their children.
    namespace = f"{step.step_id}:rank-{result.rank}" if isinstance(result, ForwardTrace) else step.step_id
    if result.namespace != namespace:
        result = _bind_eager_namespace(result, namespace)
    if pool.parallel_plan.config.independent_expert_axis:
        result.namespace = step.step_id + ":joined"
    if previous is None:
        cache.store_structure(control, branch)
        return result
    return bound_source(result)


def trace_deepseek_v3_data_parallel_forward(model, step, pool, expert_routing, *, input_ids,
        slot_mapping_by_replica, cache_capacity_tokens_by_replica, source_max_model_len, max_batched_tokens,
        source_profile=SOURCE_PROFILE, target_sampling_source="vllm_0_27_1_plain_greedy_bf16", fa3_hardware=None):
    """Complete0.27.1 target DP forward with explicit modular FP8 prepare.

    PP>1 uses MoE-only SP when EP is enabled; the full hidden/residual PP
    ports remain replicated over TP. PP1 keeps shards across MoE layers.
    Native CPU0.30 Scheduler/cache receipts
    are separate from these caller-declared source coordinates and version.
    """
    from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import build_parallel_plan
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
    from .model_config import is_deepseek_v3_data_parallel_model_scope
    from .runtime_inputs import ExpertRoutingInput
    if not isinstance(expert_routing, ExpertRoutingInput):
        raise TypeError("V3 DP source requires explicit canonical routing input")
    config = pool.parallel_plan.config
    tp, dp, pp = config.tensor_parallel_size, config.data_parallel_size, config.pipeline_parallel_size
    if (source_profile != SOURCE_PROFILE
            or not is_deepseek_v3_data_parallel_model_scope(model, config) or len(pool.ranks) != config.worker_count):
        raise NotImplementedError("V3 DP source requires 0.27.1 whole-block FP8 TP/DP or linear global EP, CP1")
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import source_moe_sequence_parallel
    moe_sp = source_moe_sequence_parallel(model, config)
    if (not isinstance(input_ids, tuple) or len(input_ids) != step.token_count or not step.requests
            or step.pool_name != pool.name or len({request.request_id for request in step.requests}) != len(step.requests)
            or not isinstance(slot_mapping_by_replica, tuple) or len(slot_mapping_by_replica) != dp
            or not isinstance(cache_capacity_tokens_by_replica, tuple) or len(cache_capacity_tokens_by_replica) != dp):
        raise ValueError("V3 DP source requires distinct original requests, IDs and per-replica cache coordinates")
    requests, ids = [[] for _ in range(dp)], [[] for _ in range(dp)]
    offset = 0
    for request in step.requests:
        owner = request.data_parallel_rank
        if not 0 <= owner < dp:
            raise ValueError("V3 DP request owner is outside the physical deployment")
        requests[owner].append(request)
        ids[owner].extend(input_ids[offset:offset + request.scheduled_tokens])
        offset += request.scheduled_tokens
    rows = tuple(sum(request.scheduled_tokens for request in replica) for replica in requests)
    work_rows = tuple(count if count else 1 for count in rows)
    for replica, count in enumerate(rows):
        slots, capacity = slot_mapping_by_replica[replica], cache_capacity_tokens_by_replica[replica]
        if count:
            if not isinstance(slots, tuple) or len(slots) != count or type(capacity) is not int or capacity <= 0:
                raise ValueError("V3 active DP source needs one explicit slot per actual row and its cache capacity")
        elif slots is not None or capacity is not None:
            raise ValueError("idle V3 DP source cannot invent request/cache coordinates")
    from .traced_models import _pool_placement
    placement = _pool_placement(model, pool)
    traces = tuple(ForwardTrace(rank=rank, namespace=f"{step.step_id}:rank-{rank}") for rank in pool.ranks)
    layouts, tensor, distribution, joined = mla_replica_groups(
        model, pool, step, traces, requests, moe_sp, "vllm_0_27_1")
    invocations, physical_rows, resolutions = _dp_routes(model, step, pool, expert_routing, work_rows, moe_sp)
    ranges = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
    local_config = replace(config, data_parallel_size=1, enable_expert_parallel=False)
    plan = build_parallel_plan(local_config, num_layers=model.num_hidden_layers, num_experts=model.num_experts,
        pipeline_layer_partition=tuple(end - first for first, end in ranges))
    for replica, count in enumerate(rows):
        local_traces = tuple(t for t in traces if layouts[t.rank].coordinates.data == replica)
        groups = tuple(tensor[replica, stage] for stage in range(pp)) if tp > 1 else ()
        local_pool = replace(pool, ranks=tuple(t.rank for t in local_traces), parallel_plan=plan,
            node_ids=tuple(pool.node_id_for_physical_rank(t.rank) for t in local_traces) if pool.node_ids else ())
        context = MLAReplicaContext(local_traces, groups, distribution, layouts, work_rows, replica, resolutions, invocations,
            config.expert_parallel_size, moe_sp)
        from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import ScheduledRequest
        local_requests = tuple(requests[replica]) if count else (ScheduledRequest("_dummy_req_0", "decode", 0, 1,
            computed_tokens=1, data_parallel_rank=replica),)
        local_step = replace(step, requests=local_requests, finished_request_ids=(), preempted_request_ids=())
        trace_deepseek_v3_decode(model, local_step, local_pool, expert_routing, input_ids=tuple(ids[replica]) if count else (0,),
            positions=tuple(position for request in requests[replica]
                for position in range(request.computed_tokens, request.computed_tokens + request.scheduled_tokens)) if count else (0,),
            slot_mapping=slot_mapping_by_replica[replica] if count else (-1,), cache_capacity_tokens=cache_capacity_tokens_by_replica[replica],
            source_profile=source_profile, target_sampling_source=target_sampling_source,
            source_max_model_len=source_max_model_len, max_batched_tokens=max_batched_tokens, _replica_context=context,
            _dummy_run=not count, fa3_hardware=fa3_hardware)
    # Carry the model and scheduler declarations on the input boundary.
    # Expert calls are physical consumers and cannot serve as their own layout proof.
    declaration = _v3_dispatch_declaration(model, rows, moe_sp)
    for trace in traces:
        for key, node in tuple(trace._nodes.items()):
            attrs = {**node.attributes, "source_projection_only": True,
                "model_execution_version": "vllm_0_27_1", "model_source_profile": source_profile}
            if node.kind is OperatorType.NORM and node.node_id.endswith(":layer-0:input-norm"):
                attrs.update(declaration)
            trace._nodes[key] = node.with_attributes(attrs)
    joined.source_scope = {"source_projection_only": True, "model_execution_version": "vllm_0_27_1",
        "source_data_parallel_rows": rows, "source_expert_physical_rows": physical_rows,
        "source_model_rows_including_dummy": work_rows,
        "model_sequence_parallel": moe_sp and pp == 1, "moe_internal_sequence_parallel": moe_sp and pp > 1,
        "source_sp_shape_branch": "v0271_literal_hidden_rows_vs_position_rows; GPU runner padding not inferred",
        "source_dispatch_input": "fp8_group128_and_fp32_scales_after_local_routing",
        "normal_capacity_accepted": False, "actual_provider_bound": False,
        "idle_source_scope": "legacy GPUModelRunner complete one-row dummy backbone; metadata=None MLA zero output; no cache writes/logits/sampler",
        "dummy_profile_workspace_scope": "source maximum-length lower bound; max_num_seqs/block_size contribution unbound",
        "dummy_input_values_source": "retained legacy input/position buffers; values unknown, no reset",
        "dummy_pipeline_source": "local persistent intermediates; no PP send/recv or TP receive gather"}
    if (_STORAGE_PROFILE.get() is step and not rows[0] and not _BYPASS_REUSE.get()
            and _STORAGE_SOURCE.unchanged()):
        permutation = _v3_idle_storage(model, pool, placement, expert_routing, requests, moe_sp)
        if permutation is not None:
            joined._idle_storage_permutation = permutation
    return joined


def trace_deepseek_v3_mtp_forward(model, step, pool, expert_routing, *, input_ids, positions, slot_mapping,
        cache_capacity_tokens, source_profile, source_max_model_len, max_batched_tokens, max_requests,
        draft_input_token_ids, block_size_tokens, attention_source, source_batch_invariant=None, fa3_hardware=None):
    """Complete synchronous0.27 version-bound padded greedy source, batched/K2.

    Fresh target sampling or verification/rejection, first all-row draft and recurrent draft
    execute on real virtual ports. Draft IDs/acceptance are explicit workload
    scenarios, never numerically inferred. Native/provider, asynchronous host
    service and normal allocator capacity are independent unsupported gates.
    """
    from .traced_sampling import MTPSourceOps, prepare_padded_drafter, sample_padded_raw_logits
    from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import schedule_step_sha256
    config = pool.parallel_plan.config
    from .model_config import validate_named_target_identity
    validate_named_target_identity(model)
    flashmla = attention_source == "vllm_0_27_1_causal_flashmla_bf16_source"
    # deepseek_mtp.py locates the NextN layer from config.num_hidden_layers.
    # The registered local L32 source changes that count alone and retains
    # one NextN layer. Its dummy-weight/source scope is distinct from an
    # official checkpoint or an installed native provider.
    registered_layers = ((model.config_sha256 == DEEPSEEK_V3_CONFIG_SHA256 and model.num_hidden_layers == 61)
        or (model.config_sha256 == DEEPSEEK_V3_L32_CONFIG_SHA256 and model.num_hidden_layers == 32))
    if not registered_layers:
        raise NotImplementedError("V3 MTP requires registered FP8 target/layer identity")
    if (source_profile != SOURCE_PROFILE or model.model_id != "deepseek-ai/DeepSeek-V3"
            or model.model_type != "deepseek_v3" or model.num_hidden_layers not in (32,61)
            or model.compute_dtype != "bf16" or model.weight_dtype != "fp8"
            or pool.hardware_id != "nvidia_h200" or not (config.tensor_parallel_size == 8
                or model.config_sha256 == DEEPSEEK_V3_L32_CONFIG_SHA256 and config.tensor_parallel_size == 4)
            or config.enable_expert_parallel or any(value != 1 for value in (config.pipeline_parallel_size,
                config.sequence_parallel_size, config.context_parallel_size, config.data_parallel_size))
            or attention_source not in ("vllm_0_27_1_causal_triton_mla_source", "vllm_0_27_1_causal_flashmla_bf16_source")):
        raise NotImplementedError("V3 MTP requires explicit0.27.1 causal MLA source, official FP8 H200 TP8 EP-off")
    if fa3_hardware is not None:
        if flashmla or fa3_hardware.hardware_id!=pool.hardware_id:
            raise ValueError("FA3 MTP binding requires its declared Triton-decode/FA3-prefill source scenario")
        fa3_mla_source_revision_for_model(fa3_hardware, "vllm_0_27_1")
    if flashmla and source_batch_invariant is not False:
        raise NotImplementedError("V3 FlashMLA source requires explicit BATCH_INVARIANT=False")
    if not flashmla and source_batch_invariant is not None:
        raise ValueError("V3 BATCH_INVARIANT declaration requires the explicit FlashMLA source")
    if step.pool_name != pool.name or not step.requests:
        raise ValueError("V3 MTP source requires a nonempty matching request pool")
    batch = len(step.requests)
    q_lens = tuple(r.scheduled_tokens for r in step.requests)
    verified = tuple(r.mtp_verified_tokens for r in step.requests)
    accepted = tuple(r.mtp_accepted_tokens for r in step.requests)
    kv_lens = tuple(r.computed_tokens + r.scheduled_tokens for r in step.requests)
    rows = sum(q_lens)
    fresh = all(r.phase == "prefill" and r.computed_tokens == 0
        and r.mtp_verified_tokens == r.mtp_proposed_tokens == r.mtp_accepted_tokens == 0
        and r.raw_model_output_tokens in (0, 1) and r.scheduled_tokens > 1 for r in step.requests)
    if flashmla and (len(set(q_lens)) != 1 or max(q_lens) > 128):
        raise NotImplementedError("V3 FlashMLA source requires uniform queries<=128")
    if (any(r.mtp_proposer_mode != "padded" or r.mtp_proposer_tokens != 2 for r in step.requests)
            or (not fresh and any(r.phase != "decode" or v < 1 or q != v + 1 or not 0 <= ac <= v
                or r.raw_model_output_tokens != ac + 1 or r.computed_tokens <= 0
                for r, q, v, ac in zip(step.requests, q_lens, verified, accepted)))):
        raise NotImplementedError("V3 MTP source requires fresh prompts or full verify rows and two padded drafts")
    next_positions = tuple(k - r.mtp_rejected_tokens for r, k in zip(step.requests, kv_lens))
    if (any(type(cap) is not int or cap < 1 for cap in
            (source_max_model_len, max_batched_tokens, max_requests, block_size_tokens))
            or not max(kv_lens) <= source_max_model_len <= model.max_position_embeddings
            or rows > max_batched_tokens or batch > max_requests or max(next_positions) >= source_max_model_len):
        raise ValueError("V3 MTP source capacities must contain every target and draft position")
    if not flashmla and sum(r.computed_tokens for r in step.requests) > mla_context_workspace_rows(source_max_model_len):
        raise NotImplementedError("V3 MTP target context exceeds the guaranteed single-chunk source workspace")
    # Each logical request owns its entire target/recurrent arena. An all-
    # accepted request may append beyond its target extent; reserve that row
    # before placing the next request, rather than aliasing its context.
    arena_starts, offset = [], 0
    row_starts, cursor = [], 0
    for q, k, following in zip(q_lens, kv_lens, next_positions):
        arena_starts.append(offset)
        row_starts.append(cursor)
        offset += max(k, following + 1)
        cursor += q
    retained = tuple(start + q - r.mtp_rejected_tokens - 1
        for start, q, r in zip(row_starts, q_lens, step.requests))
    expected_positions = tuple(p for q, k in zip(q_lens, kv_lens) for p in range(k - q, k))
    expected_slots = tuple(start + p for start, q, k in zip(arena_starts, q_lens, kv_lens)
        for p in range(k - q, k))
    if (type(cache_capacity_tokens) is not int or cache_capacity_tokens < offset
            or not isinstance(slot_mapping, tuple) or any(type(s) is not int for s in slot_mapping)
            or not isinstance(positions, tuple) or any(type(p) is not int for p in positions)
            or slot_mapping != expected_slots or positions != expected_positions):
        raise ValueError("V3 MTP requires complete disjoint logical cache positions, not native page IDs")
    if (not isinstance(input_ids, tuple) or len(input_ids) != rows
            or any(type(token) is not int or not 0 <= token < model.vocab_size for token in input_ids)
            or not isinstance(draft_input_token_ids, tuple) or len(draft_input_token_ids) != 2
            or any(not isinstance(ids, tuple) for ids in draft_input_token_ids)
            or tuple(len(ids) for ids in draft_input_token_ids) != (rows, batch)
            or any(type(token) is not int or not 0 <= token < model.vocab_size
                for ids in draft_input_token_ids for token in ids)):
        raise ValueError("V3 MTP requires explicit typed target IDs and independent per-pass draft IDs")
    if any(draft_input_token_ids[0][i] != input_ids[i + 1] for i in range(rows - 1) if i not in retained):
        raise ValueError("V3 first-pass draft IDs disagree with the source shift at non-sampled rows")
    target_values = tuple(start + i for start, count in zip(row_starts, verified) for i in range(count))
    bonus_values = tuple(start + count for start, count in zip(row_starts, verified))
    traces = tuple(ForwardTrace(rank=rank, namespace=f"{step.step_id}:rank-{rank}") for rank in pool.ranks)
    group = ForwardCollectiveGroup(traces, namespace=step.step_id)
    collective, gather = pool.collective_for("all_reduce"), pool.collective_for("all_gather")
    invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    resolutions = _source_expert_resolutions(model, step, pool, expert_routing, invocations, rows)
    draft_resolutions = tuple(expert_routing.resolve(step_id=step.step_id, layer_index=None,
        moe_invocation_id=f"{step.step_id}:mtp-pass-{index}:moe", schedule_step_sha256=schedule_step_sha256(step),
        tokens=count, num_experts=model.num_experts, topk=model.num_experts_per_tok,
        model_config_sha256=model.config_sha256, pool_name=pool.name, tensor_parallel_size=config.tensor_parallel_size,
        expert_parallel_size=1, expert_rank_group=(pool.ranks[0],), expert_placement_strategy="linear",
        moe_layer_ordinal=sum(model.layer_uses_moe(layer) for layer in range(model.num_hidden_layers)),
        assumption_model_semantics_sha256=(model.expert_routing_assumption_semantics_sha256
            if expert_routing.source_kind == "explicit_assumption" else None)) for index, count in enumerate((rows, batch)))

    def forward(trace):
        fa3_length_inputs={} if fa3_hardware is not None else None
        ops = MTPSourceOps(trace, "mtp-source", pool.name, model_execution_version="vllm_0_27_1")
        ids = trace.tensor("input_ids", (rows,), "int32")
        pos = trace.tensor("positions", (rows,), "int64")
        # Fresh prompts have no SpecDecodeMetadata: only request-end logits
        # are sampled. Verify keeps the five metadata transfers and explicit
        # all-row gather of _calc_spec_decode_metadata.
        selected_rows = retained if fresh else tuple(range(rows))
        query_start = trace.tensor("parent.query-start", (max_requests + 1,), "int32", persistent=True).narrow(0, 0, batch + 1)
        # Explicit default CUDA/Linux source scenario: PIN_MEMORY=True.
        # gpu_model_runner derives fresh logits indices on the GPU.
        def pinned_h2d(out):
            return ops.h2d(out, host_memory_kind="pinned")
        indices = (ops.unary(query_start.narrow(0, 1, batch), expression="add", scalar=-1)
            if fresh else pinned_h2d(trace.tensor("target.logits-indices", (len(selected_rows),), "int32")))
        prefix = None
        if not fresh:
            prefix = pinned_h2d(trace.tensor("target.cu-draft-tokens", (batch,), "int32"))
            sampled_prefix = pinned_h2d(trace.tensor("target.cu-sampled-tokens", (batch,), "int32"))
            target_indices = pinned_h2d(trace.tensor("target.target-indices", (sum(verified),), "int32"))
            bonus_indices = pinned_h2d(trace.tensor("target.bonus-indices", (batch,), "int32"))
            selected_ids = ops.gather(ids, indices, selected_indices=selected_rows)
            shifted_indices = ops.unary(target_indices, expression="add", scalar=1)
            previous_draft = ops.gather(selected_ids, shifted_indices, selected_indices=tuple(i + 1 for i in target_values))
        network = DeepseekV3Model(trace, model, pool.name, group, collective, input_ids=input_ids,
            kv_lens=kv_lens, slots=slot_mapping, cache_capacity_tokens=cache_capacity_tokens,
            resolutions=resolutions, invocations=invocations, q_lens=q_lens, num_decodes=batch if flashmla else 0,
            attention_source=attention_source, source_batch_invariant=source_batch_invariant,
            context_chunk_rows=mla_context_workspace_rows(source_max_model_len),
            fa3_hardware=fa3_hardware,fa3_length_inputs=fa3_length_inputs, hardware_id=pool.hardware_id)
        hidden = network(ids, pos)
        selected_hidden = ops.gather(hidden, indices, selected_indices=selected_rows)
        logits = SymbolicTPLogitsProcessor(trace, "lm-head", pool.name, hidden_size=model.hidden_size,
            vocab_size=model.vocab_size, group=group, config=gather, model_execution_version="vllm_0_27_1")(selected_hidden)
        if fresh:
            sampled = SymbolicGreedy(trace, "target-sampler", pool.name)(logits,
                model_execution_version="vllm_0_27_1")
        else:
            sampled = sample_padded_raw_logits(ops, logits, prefix=prefix, previous_draft=previous_draft,
                target_indices=target_indices, bonus_indices=bonus_indices, verified=verified, accepted=accepted,
                target_values=target_values, bonus_values=bonus_values)
        backup = pinned_h2d(trace.tensor("mtp.backup-next-token", (max_requests,), "int32", persistent=True).narrow(0, 0, batch))
        discard = trace.tensor("parent.discard-mask", (max_requests,), "bool", persistent=True).narrow(0, 0, batch)
        next_ids, sample_indices, rejected = prepare_padded_drafter(ops, sampled, discard, backup, query_start,
            vocab_size=model.vocab_size, valid_sampled_counts=tuple(ac + 1 for ac in accepted), discarded_rows=(False,) * batch, prefix=prefix)
        #0.27 padded mode passes views of all target tensors; unlike0.11 it
        # does not materialize all-row advanced-index copies here.
        draft_ids = trace.tensor("mtp.input-ids", (max_batched_tokens,), "int32", persistent=True)
        draft_pos = trace.tensor("mtp.positions", (max_batched_tokens,), "int64", persistent=True)
        draft_hidden = trace.tensor("mtp.hidden-states", (max_batched_tokens, model.hidden_size), "bf16", persistent=True)
        unused_embeds = trace.tensor("mtp.inputs-embeds", (max_batched_tokens, model.hidden_size), "bf16", persistent=True)
        arange = trace.tensor("mtp.arange", (max(max_requests + 1, max_batched_tokens),), "int32", persistent=True)
        first_ids, first_pos, first_hidden = draft_ids.narrow(0, 0, rows), draft_pos.narrow(0, 0, rows), draft_hidden.narrow(0, 0, rows)
        if rows > 1:
            ops.copy(ids.narrow(0, 1, rows - 1), first_ids.narrow(0, 0, rows - 1))
        ops.scatter(next_ids, sample_indices, first_ids, selected_indices=retained)
        ops.copy(pos, first_pos)
        ops.copy(hidden, first_hidden)
        predictor = DeepseekV3MTPPredictorLayer(trace, model, pool.name, "mtp-pass-0", group=group,
            collective=collective, gather=gather, input_token_ids=draft_input_token_ids[0], q_lens=q_lens,
            kv_lens=kv_lens, slots=slot_mapping, cache_capacity_tokens=cache_capacity_tokens,
            resolution=draft_resolutions[0], invocation_id=f"{step.step_id}:mtp-pass-0:moe",
            source_max_model_len=source_max_model_len, max_batched_tokens=max_batched_tokens,
            attention_source=attention_source, source_batch_invariant=source_batch_invariant,
            fa3_hardware=fa3_hardware,fa3_length_inputs=fa3_length_inputs)
        pre_final, recycle = predictor(first_ids, first_pos, first_hidden, position_values=positions)
        sample_hidden = ops.gather(pre_final, sample_indices, selected_indices=retained)
        selected_positions = ops.gather(first_pos, sample_indices, selected_indices=retained)
        recurrent_hidden = ops.gather(recycle, sample_indices, selected_indices=retained)
        first_draft = ops.unary(predictor.compute_logits(sample_hidden), "argmax")
        seq_lens = trace.tensor("parent.seq-lens", (max_requests,), "int32", persistent=True).narrow(0, 0, batch)
        if rejected is not None:
            ops.binary(seq_lens, rejected, "subtract", inplace=True)
        blocks = trace.tensor("parent.block-table", (max_requests, -(-source_max_model_len // block_size_tokens)), "int32", persistent=True).narrow(0, 0, batch)
        slots_buffer = trace.tensor("mtp.slot-mapping-buffer", (max_batched_tokens,), "int64", persistent=True)
        out_pos, out_slots = draft_pos.narrow(0, 0, batch), slots_buffer.narrow(0, 0, batch)
        next_draft_id = ops.unary(first_draft, "cast_ids")
        ops.step_metadata(selected_positions, blocks, seq_lens, out_positions=out_pos, out_slots=out_slots,
            block_size=block_size_tokens, max_model_len=source_max_model_len)
        ops.copy(next_draft_id, draft_ids.narrow(0, 0, batch))
        ops.copy(recurrent_hidden, draft_hidden.narrow(0, 0, batch))
        recurrent = DeepseekV3MTPPredictorLayer(trace, model, pool.name, "mtp-pass-1", group=group,
            collective=collective, gather=gather, input_token_ids=draft_input_token_ids[1], q_lens=(1,) * batch,
            kv_lens=tuple(p + 1 for p in next_positions),
            slots=tuple(start + p for start, p in zip(arena_starts, next_positions)), cache_capacity_tokens=cache_capacity_tokens,
            resolution=draft_resolutions[1], invocation_id=f"{step.step_id}:mtp-pass-1:moe",
            source_max_model_len=source_max_model_len, max_batched_tokens=max_batched_tokens,
            attention_source=attention_source, source_batch_invariant=source_batch_invariant,
            cache=predictor.cache, rotary_cache=predictor.rotary_cache,
            slot_tensor=out_slots,fa3_hardware=fa3_hardware,fa3_length_inputs=fa3_length_inputs)
        pre_final_next, recycle_next = recurrent(draft_ids.narrow(0, 0, batch), out_pos,
            draft_hidden.narrow(0, 0, batch), position_values=next_positions)
        second_draft = ops.unary(recurrent.compute_logits(pre_final_next), "argmax")
        output = ops.stack((first_draft, second_draft))

    for trace in traces:
        forward(trace)
        _stamp_v3_source_nodes(trace, model, source_profile, config.tensor_parallel_size, "vllm_0_27_1",
            source_batch_invariant=source_batch_invariant)
    return group


def build_deepseek_v3_mtp_workload(step, model, deployment, *, runtime_inputs,
        kv_cache_events=(), trace_observer=None, devices=None):
    """Production boundary for the explicit 0.27 padded source projection."""
    from .traced_models import _check_source_inputs
    _check_source_inputs(deployment, runtime_inputs, devices)
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_events import KVCacheAction, KVCacheEvent
    if deployment.mode != "colocated":
        raise NotImplementedError("V3 MTP source requires colocated placement")
    if trace_observer is not None and not callable(trace_observer):
        raise TypeError("symbolic trace observer must be callable")
    if any(not isinstance(event, KVCacheEvent) for event in kv_cache_events):
        raise TypeError("V3 symbolic workload requires normalized cache events")
    if any(event.action in (KVCacheAction.LOAD, KVCacheAction.EVICT,
                            KVCacheAction.STORE) for event in kv_cache_events):
        raise NotImplementedError("V3 MTP host KV transfers are not source-bound")
    if not step.requests:
        raise ValueError("V3 MTP source requires a nonempty request batch")
    pool = deployment.worker_pools[step.pool_name]
    if pool.kv_cache is None:
        raise ValueError("V3 MTP requires its explicit HBM KV block-size configuration")
    block_size = next(tier.block_size_tokens for tier in pool.kv_cache.tiers if tier.name.lower() == "hbm")
    from .runtime_inputs import V32PaddedMTPInputs
    frame = runtime_inputs.model_source_inputs
    if frame is not None:
        if (not isinstance(frame, V32PaddedMTPInputs)
                or frame.request_ids != tuple(request.request_id for request in step.requests)
                or frame.block_size_tokens != block_size):
            raise ValueError("V3 current padded frame must match request order and configured cache block size")
        draft_ids = frame.draft_input_token_ids
    else:
        draft_ids = runtime_inputs.v3_mtp_draft_input_token_ids
    positions, slots, capacity = [], [], 0
    for request in step.requests:
        total = request.computed_tokens + request.scheduled_tokens
        next_position = total - request.mtp_rejected_tokens
        active = tuple(range(request.computed_tokens, total))
        positions.extend(active)
        slots.extend(capacity + position for position in active)
        capacity += max(total, next_position + 1)
    source = trace_deepseek_v3_mtp_forward(model, step, pool, runtime_inputs.expert_routing,
        input_ids=runtime_inputs.embedding_token_ids, positions=tuple(positions), slot_mapping=tuple(slots),
        cache_capacity_tokens=capacity, source_profile=runtime_inputs.symbolic_forward_source,
        source_max_model_len=runtime_inputs.symbolic_source_max_model_len,
        max_batched_tokens=runtime_inputs.symbolic_source_max_batched_tokens,
        max_requests=runtime_inputs.symbolic_source_max_requests,
        draft_input_token_ids=draft_ids,
        block_size_tokens=block_size, attention_source=runtime_inputs.v3_mtp_attention_source,
        source_batch_invariant=runtime_inputs.v3_mtp_batch_invariant,
        fa3_hardware=(devices[pool.hardware_id] if devices is not None
            and runtime_inputs.v3_mtp_attention_source=="vllm_0_27_1_causal_triton_mla_source" else None))
    graph = source.graph
    graph.bind_model_execution_version(runtime_inputs.model_execution_version)
    if trace_observer is not None:
        trace_observer(source, graph)
    return graph


# Include the V3 expert and dummy bodies as well as the shared tensor operators.
_STORAGE_SOURCE = _DenseMetadataSourceGuard((__name__,))
_STORAGE_SOURCE.seal()
