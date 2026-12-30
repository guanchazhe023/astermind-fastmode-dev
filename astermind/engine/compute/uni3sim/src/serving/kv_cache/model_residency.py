"""Static, rank-local model-weight residency for KV capacity planning."""

from dataclasses import dataclass, replace
from math import lcm

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.physical_storage import (
    ExpertWeights, block_fp8_scale_bytes, deepgemm_padded_rows, glm_fp8_routed_backend,
    glm_fp8_storage_profile, glm_workspace_bytes, kimi_k3_local_expert_width, kimi_k3_source_workspace_bytes,
    v4_context_workspace,
    uses_block_fp8_startup, v4_storage_profile,
    v41_linear_workspaces, v41_postload_linears,
)
from astermind.engine.compute.uni3sim.src.serving.parallelism.ep import profile_expert_rows
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import ParallelPlan
from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import build_rank_groups, rank_coordinates, rank_from_coordinates
from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import mlp_tensor_degrees, source_moe_sequence_parallel, v41_engram_host_rows_by_rank
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import linear_expert_partition, DTYPE_BYTES
from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_model, pipeline_layer_ranges
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
    GLM_BLOCK_FP8_CONFIG_SHA256S, KIMI_K2_CONFIG_SHA256,
    KIMI_K2_7_CODE_CONFIG_SHA256, DEEPSEEK_V41_FLASH_CONFIG_SHA256,
    DSV4SchedulerCacheGroup, ModelConfig, dsv4_retained_window_start, glm_fp8_expert_block,
    is_qwen3_moe_source_model_scope, is_qwen3_moe_pipeline_model_scope,
    is_dense_parallel_model_scope,
    kimi_k3_weight_geometry_gap,
)
from astermind.engine.compute.uni3sim.src.serving.workload.shape_inference import padded_vocab_size


# Unique binding for the DeepGEMM dependency pinned by vLLM 0.30's
# cmake/external_projects/deepgemm.cmake. This is a source storage profile,
# not a declaration that the runtime selected or loaded this provider.
GLM_SM90_DEEP_GEMM_STORAGE_SOURCE = {
    "repository": "https://github.com/vllm-project/DeepGEMM",
    "revision": "e1f418c2a4f20818221f6b0e578b4c2f634d4c3f",
    "source_file": "csrc/apis/layout.hpp",
    "source_symbol": "transform_sf_into_required_layout",
    "scope": "arch_major=9, FP32 SFB, recipe=(1,128,128), is_sfa=false",
    "workspace_alignment_file": "csrc/jit_kernels/heuristics/runtime.hpp",
    "workspace_alignment_symbol": "HeuristicsRuntime::get_theoretical_mk_alignment_for_contiguous_layout",
}


@dataclass(frozen=True)
class ModelRankResidency:
    """Analytical model bytes resident on one physical inference rank."""

    rank: int
    tensor_parallel_rank: int
    pipeline_parallel_rank: int
    expert_parallel_rank: int
    layer_start: int
    layer_end: int
    embedding_bytes: int
    decoder_layer_bytes: int
    mtp_bytes: int
    final_norm_bytes: int
    lm_head_bytes: int
    additional_parameter_bytes: int = 0
    data_parallel_rank: int = 0
    context_parallel_rank: int = 0

    def __post_init__(self) -> None:
        for name in (
                "rank", "tensor_parallel_rank", "pipeline_parallel_rank",
                "expert_parallel_rank", "layer_start", "layer_end",
                "embedding_bytes", "decoder_layer_bytes",
                "mtp_bytes", "final_norm_bytes", "lm_head_bytes", "additional_parameter_bytes", "data_parallel_rank", "context_parallel_rank"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"model residency {name} must be an integer")
            if value < 0:
                raise ValueError(f"model residency {name} cannot be negative")
        if self.layer_end <= self.layer_start:
            raise ValueError("model residency layer range must be non-empty")

    @property
    def weight_resident_bytes(self) -> int:
        return (
            self.embedding_bytes
            + self.decoder_layer_bytes
            + self.mtp_bytes
            + self.final_norm_bytes
            + self.lm_head_bytes
            + self.additional_parameter_bytes
        )


def _require_divisible(value: int, divisor: int, label: str) -> int:
    if value % divisor:
        raise NotImplementedError(
            f"analytical model residency requires {label}={value} to be "
            f"divisible by {divisor}")
    return value // divisor


def routed_weight_floors(model, pool, distributed):
    """Packed K3 checkpoint values only. No padding, scales, other weights or scratch."""
    latent = model.kimi_k3_semantics.routed_expert_hidden_size
    for rank in pool.ranks:
        owner = distributed.rank_layout(pool.name, rank)
        width = model.moe_intermediate_size // owner.expert_tensor_degree
        count = len(owner.expert_ids)
        yield rank, count, len(owner.expert_layers) * count * 3 * latent * width // 2


def kimi_k3_marlin_postload_parameter_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    pipeline_parallel_rank: int = 0,
    pipeline_layer_partition: tuple[int, ...] | None = None,
    expert_parallel_rank: int = 0,
) -> dict[str, int]:
    """Rank-local text weights for the declared vLLM0.30 K3 Marlin profile.

    This is source storage accounting, not model loading or provider selection.
    It includes KDA alignment, the routed source minimum partition and K3's decode-time W_UK/W_UV copies, preserves
    replicated latent projections, and prices MXFP4 values plus group32 scales.
    Stage-local EP owns whole experts instead of padded TP expert shards.
    The text-only scope excludes the parent vision tower and all runtime buffers.
    """
    if not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("K3 residency requires ModelConfig and ParallelConfig")
    source = model.kimi_k3_semantics
    if (source is None
            or model.config_extraction_path != "text_config" or model.compute_dtype != "bf16"
            or model.weight_dtype != "mxfp4" or model.weight_group_size != 32
            or model.num_mtp_layers or model.tie_word_embeddings):
        raise NotImplementedError("K3 Marlin residency requires the exact BF16/MXFP4 group32 text config")
    pp = parallelism.pipeline_parallel_size
    ep = parallelism.expert_parallel_size
    # Weight ownership does not require a native DP execution source.
    gap = kimi_k3_weight_geometry_gap(model, parallelism)
    if gap is not None:
        raise NotImplementedError(f"K3 Marlin residency requires valid shards ({gap})")
    if type(expert_parallel_rank) is not int or not 0 <= expert_parallel_rank < ep:
        raise ValueError("K3 Marlin expert rank is outside the deployment")
    ranges = (pipeline_layer_ranges(model.num_hidden_layers, pp, pipeline_layer_partition)
        if pipeline_layer_partition is not None else pipeline_layer_ranges_for_model(model, pp))
    if type(pipeline_parallel_rank) is not int or not 0 <= pipeline_parallel_rank < pp:
        raise ValueError("K3 pipeline rank is outside the deployment")
    layer_start, layer_end = ranges[pipeline_parallel_rank]
    tp = parallelism.tensor_parallel_size
    h = model.hidden_size
    local_heads = _require_divisible(model.num_attention_heads, tp, "K3 attention heads")
    local_kda_heads = _require_divisible(source.kda_num_heads, tp, "K3 KDA heads")
    local_projection = _require_divisible(source.kda_num_heads * source.kda_head_dim, tp, "K3 KDA projection")
    _require_divisible(model.moe_intermediate_size, tp, "K3 routed intermediate")
    local_moe = kimi_k3_local_expert_width(model, parallelism)
    local_experts = len(linear_expert_partition(model.num_experts, ep, expert_parallel_rank))
    model_sp = source_moe_sequence_parallel(model, parallelism)
    # Default VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=0 replicates both the
    # sequence-parallel dense MLP and the ineligible shared expert MLP.
    dense_tp, shared_tp = mlp_tensor_degrees(model, parallelism, moe_sequence_parallel=model_sp)
    local_shared = _require_divisible(model.moe_intermediate_size * model.num_shared_experts, shared_tp, "K3 shared intermediate")
    local_dense = _require_divisible(model.intermediate_size, dense_tp, "K3 dense intermediate")
    local_vocab = _require_divisible(padded_vocab_size(model.vocab_size), tp, "K3 padded vocabulary")
    if local_moe % 64 or source.routed_expert_hidden_size % 32:
        raise NotImplementedError("K3 Marlin residency requires whole source-padded local expert tiles")
    latent = source.routed_expert_hidden_size
    routed = ExpertWeights.mxfp4(local_experts, latent, local_moe)
    entries: dict[str, int] = {}

    def add(path: str, elements: int, element_bytes: int) -> None:
        if path in entries:
            raise ValueError(f"duplicate K3 parameter inventory entry: {path}")
        entries[path] = elements * element_bytes

    if pipeline_parallel_rank == 0:
        add("language_model.model.embed_tokens.weight", local_vocab * h, 2)
    if pipeline_parallel_rank == pp - 1:
        add("language_model.lm_head.weight", local_vocab * h, 2)
        add("language_model.model.norm.weight", h, 2)
        add("language_model.model.output_attn_res_norm.weight", h, 2)
        add("language_model.model.output_attn_res_proj.weight", h, 2)
    for layer in range(layer_start, layer_end):
        kind = source.layer_attention_types[layer]
        prefix = f"language_model.model.layers.{layer}"
        for name in ("input_layernorm", "post_attention_layernorm",
                     "self_attention_res_norm", "mlp_res_norm",
                     "self_attention_res_proj", "mlp_res_proj"):
            add(f"{prefix}.{name}.weight", h, 2)
        attn = f"{prefix}.self_attn"
        if kind == "kda":
            local_input_rows = 4 * local_projection + source.kda_head_dim + local_kda_heads
            padded_input_rows = -(-local_input_rows // 16) * 16
            add(f"{attn}.in_proj_qkvgfab.weight", padded_input_rows * h, 2)
            add(f"{attn}.f_b_proj.weight", local_projection * source.kda_head_dim, 2)
            add(f"{attn}.dt_bias", local_projection, 4)
            add(f"{attn}.conv1d.weight", 3 * local_projection * source.short_conv_kernel_size, 4)
            add(f"{attn}.A_log", local_kda_heads, 4)
            add(f"{attn}.o_norm.weight", source.kda_head_dim, 2)
            add(f"{attn}.o_proj.weight", local_projection * h, 2)
        elif kind in ("mla_nope", "gated_dsa"):
            gate_width = local_heads * model.v_head_dim
            fused_rows = model.q_lora_rank + model.kv_lora_rank + model.qk_rope_head_dim
            if kind == "gated_dsa":
                add(f"{attn}.fused_qkv_a_proj.weight", fused_rows * h, 2)
                add(f"{attn}.g_proj.weight", gate_width * h, 2)
                add(f"{attn}.dsa_indexer.wq_index.weight",
                    model.q_lora_rank * model.index_n_heads * model.index_head_dim, 2)
                add(f"{attn}.dsa_indexer.wkv_index.weight", h * (model.index_head_dim + model.index_n_heads), 2)
                add(f"{attn}.dsa_indexer.k_norm_affine", 2 * model.index_head_dim, 4)
            else:
                add(f"{attn}.fused_qkv_a_g_proj.weight", (fused_rows + gate_width) * h, 2)
            add(f"{attn}.q_a_layernorm.weight", model.q_lora_rank, 2)
            add(f"{attn}.kv_a_layernorm.weight", model.kv_lora_rank, 2)
            add(f"{attn}.q_b_proj.weight", local_heads * (model.qk_nope_head_dim + model.qk_rope_head_dim) * model.q_lora_rank, 2)
            kv_b_elements = local_heads * (model.qk_nope_head_dim + model.v_head_dim) * model.kv_lora_rank
            add(f"{attn}.kv_b_proj.weight", kv_b_elements, 2)
            add(f"{attn}.W_UK", kv_b_elements // 2, 2)
            add(f"{attn}.W_UV", kv_b_elements // 2, 2)
            add(f"{attn}.o_proj.weight", local_heads * model.v_head_dim * h, 2)
        else:
            raise ValueError(f"unhandled K3 attention type: {kind}")
        if model.layer_uses_moe(layer):
            moe = f"{prefix}.block_sparse_moe"
            add(f"{moe}.gate.weight", model.num_experts * h, 2)
            add(f"{moe}.gate.e_score_correction_bias", model.num_experts, 4)
            add(f"{moe}.routed_expert_down_proj.weight", latent * h, 2)
            add(f"{moe}.routed_expert_norm.weight", latent, 2)
            add(f"{moe}.routed_expert_up_proj.weight", latent * h, 2)
            add(f"{moe}.shared_experts.gate_up_proj.weight", 2 * local_shared * h, 2)
            add(f"{moe}.shared_experts.down_proj.weight", local_shared * h, 2)
            add(f"{moe}.experts.w13_weight_packed", routed.gate_up, 1)
            add(f"{moe}.experts.w13_weight_scale", routed.gate_up_scales, 1)
            add(f"{moe}.experts.w2_weight_packed", routed.down, 1)
            add(f"{moe}.experts.w2_weight_scale", routed.down_scales, 1)
        else:
            add(f"{prefix}.mlp.gate_up_proj.weight", 2 * local_dense * h, 2)
            add(f"{prefix}.mlp.down_proj.weight", local_dense * h, 2)
    return entries


def dsv4_context_workspace_bytes(model, parallelism, *, max_batched_tokens, source_multiprocessors):
    """Additional allowance for changing PCP row layouts between eager steps.

    The startup trace includes the actual cold profile allocations. Reserve
    the full public copies and expert workspace conservatively on top for
    other row mixtures and a retained arena. Executed peaks already include
    those allocations and must fit the resulting budget without re-adding it.
    """
    _validate_dsv4_parallel_inventory(model, parallelism)
    if parallelism.decode_context_parallel_size != 1:
        raise NotImplementedError("V4 ordered context workspace needs the full decode key interval")
    if (parallelism.context_parallel_size <= 1 or type(max_batched_tokens) is not int
            or max_batched_tokens <= 0 or type(source_multiprocessors) is not int or source_multiprocessors <= 0):
        raise ValueError("V4 context workspace requires PCP and positive token and SM counts")
    tokens = max_batched_tokens
    rows = profile_expert_rows(model, parallelism, tokens)
    logical = _require_divisible(model.moe_intermediate_size, parallelism.expert_tensor_parallel_size,
                                 "V4 expert intermediate")
    _require_divisible(logical, 32, "V4 expert scale groups")
    return v4_context_workspace(model, parallelism, tokens=tokens, rows=rows, logical=logical,
                                source_multiprocessors=source_multiprocessors)


def kimi_k25_outer_loader_payload_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    vision_tensor_parallel_mode: str,
) -> dict[str, int]:
    """Active-tower BF16 parameters for the exact K2.6 and K2.7-Code configs.

    vLLM 0.30 KimiK25Config/KimiK25VisionConfig retain the legacy vt_* keys
    as metadata, while the constructor defaults define H=1152, I=4304,
    27 layers and 16 heads. KimiK25Config replaces mm_hidden_size==H with
    the text hidden size. CompressedTensorsConfig is ignored for the tower
    and projector, so every parameter here is BF16, including biases/norms.
    This is an explicit enabled-tower, no-offload constructor scenario;
    no image input does not establish language_model_only/vision_chunk skip.
    Buffers, post-load storage, text weights, reserves and KV are excluded.
    The outer constructor is local to one TP group, independently of PP placement.
    """
    if not isinstance(model, ModelConfig):
        raise TypeError("Kimi outer payload requires ModelConfig")
    if not isinstance(parallelism, ParallelConfig):
        raise TypeError("Kimi outer payload requires ParallelConfig")
    if (model.model_type != "kimi_k2"
            or model.config_sha256 not in (KIMI_K2_CONFIG_SHA256, KIMI_K2_7_CODE_CONFIG_SHA256)
            or model.config_extraction_path != "text_config"
            or model.compute_dtype != "bf16" or model.hidden_size != 7168):
        raise NotImplementedError("Kimi outer payload requires the exact BF16 Kimi-K2.6 or Kimi-K2.7-Code parent config")
    if not parallelism.is_rank_local or parallelism.pipeline_parallel_size != 1:
        raise NotImplementedError("Kimi outer payload requires PP=DP=CP=SP=1")
    if vision_tensor_parallel_mode not in ("weights", "data"):
        raise ValueError("vision tensor parallel mode must be weights or data")
    # vision.is_vit_use_data_parallel forces DP when heads cannot split.
    tp = parallelism.tensor_parallel_size
    vision_tp = 1 if vision_tensor_parallel_mode == "data" or 16 % tp else tp
    h, intermediate, layers = 1152, 4304, 27
    local_h = _require_divisible(h, vision_tp, "vision hidden_size")
    local_i = _require_divisible(intermediate, vision_tp, "vision intermediate_size")
    entries: dict[str, int] = {}

    def add(path: str, elements: int) -> None:
        if path in entries:
            raise ValueError(f"duplicate Kimi outer loader parameter: {path}")
        entries[path] = 2 * elements

    add("vision_tower.patch_embed.proj.weight", h * 3 * 14 * 14)
    add("vision_tower.patch_embed.proj.bias", h)
    add("vision_tower.patch_embed.pos_emb.weight", 64 * 64 * h)
    for layer in range(layers):
        prefix = f"vision_tower.encoder.blocks.{layer}"
        for norm in ("norm0", "norm1"):
            add(f"{prefix}.{norm}.weight", h)
            add(f"{prefix}.{norm}.bias", h)
        add(f"{prefix}.wqkv.weight", 3 * local_h * h)
        add(f"{prefix}.wqkv.bias", 3 * local_h)
        add(f"{prefix}.wo.weight", h * local_h)
        add(f"{prefix}.wo.bias", h)
        add(f"{prefix}.mlp.fc0.weight", local_i * h)
        add(f"{prefix}.mlp.fc0.bias", local_i)
        add(f"{prefix}.mlp.fc1.weight", h * local_i)
        add(f"{prefix}.mlp.fc1.bias", h)
    for suffix in ("weight", "bias"):
        add(f"vision_tower.encoder.final_layernorm.{suffix}", h)
        add(f"mm_projector.pre_norm.{suffix}", h)
    # Patchmerger's two ReplicatedLinear modules never shard their parameters.
    merged = 2 * 2 * h
    add("mm_projector.linear_1.weight", merged * merged)
    add("mm_projector.linear_1.bias", merged)
    add("mm_projector.linear_2.weight", model.hidden_size * merged)
    add("mm_projector.linear_2.bias", model.hidden_size)
    return entries


def outer_model_parameter_bytes(model, parallelism, scheduler_version):
    """Check the parent loader before consuming an extracted text inventory."""
    # The registered V4.1 text worker disables images. Its vision modules
    # and delimiters reside on meta, as in dsv41_known_rank_storage.
    if (model.config_extraction_path == "$" or model.kimi_k3_semantics is not None
            or model.v41_semantics is not None and scheduler_version == "0.30.0"):
        return 0
    if scheduler_version != "0.30.0" or model.model_type != "kimi_k2":
        raise NotImplementedError("normal KV capacity cannot use an extracted text_config as complete "
                                  "model residency without an outer loader and offload binding")
    # KimiK25ForConditionalGeneration.__init__ constructs both tower and
    # projector outside make_layers on every stage. Our native ModelConfig
    # leaves vision_chunk enabled, mm_encoder_tp_mode=weights and no offload.
    group = ParallelConfig(tensor_parallel_size=parallelism.tensor_parallel_size)
    return sum(kimi_k25_outer_loader_payload_bytes(model, group, vision_tensor_parallel_mode="weights").values())


def dsv4_routed_loader_payload_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
) -> dict[str, int]:
    """Return the V4 EP-off routed loader payload on one TP rank.

    This is the aligned Marlin source constructor inventory, before conversion;
    it cannot be supplied to the normal KV capacity allocator as residency.
    DeepseekV4MoE's non-MegaMoE FusedMoEFactory retains every expert with
    intermediate_size / TP. Mxfp4MoEMethod.create_weights registers packed
    uint8 gate/up and down matrices plus one uint8 UE8M0 scale per 32 input
    elements (vLLM 0.30 quantization/mxfp4.py). Converted scales, padding,
    workspaces, other model weights, MTP and runtime reserves are excluded.
    The MARLIN oracle rounds H to 256 and local I to 128; this subset rejects
    dimensions needing that padding instead of charging unpadded allocations.
    """
    if not isinstance(model, ModelConfig):
        raise TypeError("V4 loader payload requires ModelConfig")
    if not isinstance(parallelism, ParallelConfig):
        raise TypeError("V4 loader payload requires ParallelConfig")
    if model.is_dspark_draft:
        raise NotImplementedError("DSpark draft residency requires its own shared vocabulary/three-layer/head inventory, not target V4 weights")
    if (model.model_type != "deepseek_v4" or model.expert_dtype != "fp4"
            or model.compute_dtype != "bf16"):
        raise NotImplementedError("V4 loader payload requires BF16/MXFP4 V4")
    if (not parallelism.is_rank_local
            or parallelism.pipeline_parallel_size != 1
            or parallelism.enable_expert_parallel):
        raise NotImplementedError(
            "V4 loader payload requires non-MegaMoE EP-off, PP=DP=CP=SP=1")
    local_intermediate = _require_divisible(
        model.moe_intermediate_size, parallelism.tensor_parallel_size,
        "moe_intermediate_size")
    # The outer DeepseekV4MoE metadata also asserts E divisible by TP.
    _require_divisible(model.num_experts, parallelism.tensor_parallel_size, "num_experts")
    _require_divisible(model.hidden_size, 256, "Marlin hidden_size")
    _require_divisible(local_intermediate, 128, "Marlin local moe_intermediate_size")
    # Refuse source floor division that would truncate a scale group.
    weights = ExpertWeights.mxfp4(model.num_experts, model.hidden_size, local_intermediate)
    return {
        "experts_per_rank": model.num_experts,
        "intermediate_size_per_rank": local_intermediate,
        "layers": model.num_hidden_layers,
        "w13_packed_bytes_per_layer": weights.gate_up,
        "w2_packed_bytes_per_layer": weights.down,
        "w13_ue8m0_bytes_per_layer": weights.gate_up_scales,
        "w2_ue8m0_bytes_per_layer": weights.down_scales,
    }


def _dsv4_non_routed_loader_inventory(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    attention_backend: str,
    local_shared_intermediate: int | None = None,
    layer_indices: tuple[int, ...] | None = None,
    v41_fp4_projection: bool = False,
) -> tuple[dict[str, int], dict[str, int], dict[str, tuple[int, ...] | None]]:
    """Inventory selected V4 non-routed constructor parameters per TP rank.

    The explicit FlashMLA/non-MegaMoE/EP-off scenario uses NVIDIA model.py,
    attention.py and compressor.py in vLLM 0.30. FP8 serialized linears use
    Fp8LinearMethod.create_weights: one byte per value and one UE8M0 byte per
    128x128 block (32x32 for V4.1 MXFP8). Compressors, index weights, gate, norms and vocabulary
    weights are BF16; APE/mHC/sinks/correction biases are explicitly FP32.
    Hash tables are replicated INT32. Values describe registered parameters
    before post-load conversion, not allocator-ready runtime residency. KV,
    rotary/topk buffers, broadcast-weight derivation and scratch/reserves are
    separate. Public target callers select the original complete target;
    the dedicated DSpark owner explicitly selects its actual appended layers.
    """
    v41 = model.v41_semantics is not None
    if v41_fp4_projection:
        if (model.config_sha256 != DEEPSEEK_V41_FLASH_CONFIG_SHA256 or model.is_dspark_draft
                or model.model_type != "deepseek_v41" or layer_indices is not None):
            raise ValueError("V4.1 FP4 projection requires the complete registered text target")
        # Keep the independent all-matrix FP4 projection's declared 128-wide shards.
        tp = parallelism.tensor_parallel_size
        shared_blocks = _require_divisible(
            model.moe_intermediate_size * model.num_shared_experts, 128, "shared intermediate")
        local_shared = ((shared_blocks + tp - 1) // tp) * 128
    elif local_shared_intermediate is None:
        routed = dsv4_routed_loader_payload_bytes(model, parallelism)
        local_shared = routed["intermediate_size_per_rank"] * model.num_shared_experts
    else:
        # The parallel source owner supplies its actual padded shared shard,
        # including full replication for PP1 model SP. Public loader/buffer
        # entry points retain the original narrow source boundary.
        block = model.weight_group_size if v41 else 128
        if (type(local_shared_intermediate) is not int or local_shared_intermediate <= 0
                or local_shared_intermediate % block):
            raise ValueError(f"V4 shared inventory requires whole {block}-wide blocks")
        local_shared = local_shared_intermediate
    if attention_backend != "flashmla":
        raise NotImplementedError("V4 parameter payload requires explicit FlashMLA")
    if model.weight_dtype != "fp8" or model.tie_word_embeddings:
        raise NotImplementedError("V4 parameter payload requires FP8 and separate vocabulary weights")
    if model.target_semantics is None or model.target_semantics.moe_topk_method != "noaux_tc":
        raise NotImplementedError("V4 parameter payload requires the text noaux_tc routing source")
    if layer_indices is None:
        layers = range(model.num_hidden_layers)
    elif (type(layer_indices) is tuple and all(type(layer) is int for layer in layer_indices)
            and (model.is_dspark_draft and layer_indices == model.dspark_layer_indices
                or not model.is_dspark_draft and model.mtp_architecture == "deepseek_mtp"
                    and model.num_mtp_layers == 1
                    and layer_indices == (model.num_hidden_layers,))):
        # Dedicated draft owners validate geometry before supplying either
        # the exact three DSpark layers or the one ordinary NextN tail.
        layers = layer_indices
    else:
        raise ValueError("V4 constructor layer selection requires exact DSpark or ordinary NextN appended layers")
    tp = parallelism.tensor_parallel_size
    h = model.hidden_size
    d = model.head_dim
    local_heads = _require_divisible(model.num_attention_heads, tp, "num_attention_heads")
    if local_heads > 128:
        raise NotImplementedError("V4 FlashMLA source supports at most 128 local heads")
    local_groups = _require_divisible(model.o_groups, tp, "o_groups")
    heads_per_group = _require_divisible(model.num_attention_heads, model.o_groups, "heads per output group")
    local_vocab = _require_divisible(padded_vocab_size(model.vocab_size), tp, "padded_vocab_size")
    entries: dict[str, int] = {}
    element_bytes_by_path: dict[str, int] = {}
    loader_shape_by_path: dict[str, tuple[int, ...] | None] = {}

    def add(path: str, elements: int, element_bytes: int, shape: tuple[int, ...] | None = None) -> None:
        if path in entries:
            raise ValueError(f"duplicate V4 loader parameter: {path}")
        entries[path] = elements * element_bytes
        element_bytes_by_path[path] = element_bytes
        if shape is not None:
            product = 1
            for dim in shape:
                product *= dim
            if product != elements:
                raise ValueError(f"V4 loader shape disagrees with element count: {path}")
        loader_shape_by_path[path] = shape

    def fp8_linear(path: str, outputs: int, inputs: int) -> None:
        add(f"{path}.weight", outputs * inputs, 1, (outputs, inputs))
        block = model.weight_group_size if v41 else 128
        scale_shape = ((outputs + block - 1) // block, (inputs + block - 1) // block)
        add(f"{path}.weight_scale_inv", scale_shape[0] * scale_shape[1], 1, scale_shape)

    def compressor(path: str, ratio: int, width: int) -> None:
        coff = 2 if ratio == 4 else 1
        add(f"{path}.fused_wkv_wgate.weight", 2 * coff * width * h, 2, (2 * coff * width, h))
        add(f"{path}.norm.weight", width, 2, (width,))
        add(f"{path}.ape", ratio * coff * width, 4, (ratio, coff * width))

    add("model.embed_tokens.weight", local_vocab * h, 2, (local_vocab, h))
    add("lm_head.weight", local_vocab * h, 2, (local_vocab, h))
    add("model.norm.weight", h, 2, (h,))
    # V4.1 collapses the final stream with carried coefficients.
    if not v41:
        add("model.hc_head_fn", model.hc_mult * model.hc_mult * h, 4, (model.hc_mult, model.hc_mult * h))
        add("model.hc_head_base", model.hc_mult, 4, (model.hc_mult,))
        add("model.hc_head_scale", 1, 4, (1,))
    mix = (2 + model.hc_mult) * model.hc_mult
    for layer in layers:
        prefix = f"model.layers.{layer}"
        attn = f"{prefix}.attn"
        ffn = f"{prefix}.ffn"
        add(f"{prefix}.attn_norm.weight", h, 2, (h,))
        add(f"{prefix}.ffn_norm.weight", h, 2, (h,))
        for branch in ("attn", "ffn"):
            add(f"{prefix}.hc_{branch}_fn", mix * model.hc_mult * h, 4, (mix, model.hc_mult * h))
            add(f"{prefix}.hc_{branch}_base", mix, 4, (mix,))
            add(f"{prefix}.hc_{branch}_scale", 3, 4, (3,))
        fp8_linear(f"{attn}.fused_wqa_wkv", model.q_lora_rank + d, h)
        fp8_linear(f"{attn}.wq_b", local_heads * d, model.q_lora_rank)
        fp8_linear(f"{attn}.wo_a", local_groups * model.o_lora_rank, heads_per_group * d)
        fp8_linear(f"{attn}.wo_b", h, local_groups * model.o_lora_rank)
        add(f"{attn}.q_norm.weight", model.q_lora_rank, 2, (model.q_lora_rank,))
        add(f"{attn}.kv_norm.weight", d, 2, (d,))
        # FlashMLA.get_padded_num_q_heads defines 64/128 sink allocation.
        add(f"{attn}.attn_sink", 64 if local_heads <= 64 else 128, 4, (64 if local_heads <= 64 else 128,))
        if v41:
            source = model.v41_semantics
            # V4.1 C1/C2 produce one shared KV/index cache only on source
            # layers. V4.1 compressor.py owns no APE or indexer compressor.
            if layer in source.kv_source_layer_ids:
                raw_ratio = model.compress_ratios[layer]
                width = raw_ratio * d
                add(f"{attn}.compressor.fused_wkv_wgate.weight", width * h, 2, (width, h))
                add(f"{attn}.compressor.norm.weight", d, 2, (d,))
                add(f"{attn}.indexer.wk.weight", model.index_head_dim * d, 2, (model.index_head_dim, d))
                add(f"{attn}.indexer.k_norm.weight", model.index_head_dim, 2, (model.index_head_dim,))
            if layer in source.index_source_layer_ids:
                indexer = f"{attn}.indexer"
                fp8_linear(f"{indexer}.wq_b", model.index_n_heads * model.index_head_dim, model.q_lora_rank)
                add(f"{indexer}.weights_proj.weight", model.index_n_heads * h, 2, (model.index_n_heads, h))
            if layer in source.engram_layer_ids:
                # common/engram.py: wkv is replicated after gather, q/k
                # tensors are source BF16 per-stream normalization weights.
                feature_width = source.engram_n_heads * (source.engram_max_ngram_size - 1) * source.engram_head_dim
                fp8_linear(f"{prefix}.engram.wkv", (model.hc_mult + 1) * h, feature_width)
                for name in ("q_weight", "k_weight"):
                    add(f"{prefix}.engram.{name}", model.hc_mult * h, 2, (model.hc_mult, h))
        else:
            ratio = model.kernel_compress_ratios[layer]
            if ratio > 1:
                compressor(f"{attn}.compressor", ratio, d)
            if ratio == 4:
                indexer = f"{attn}.indexer"
                fp8_linear(f"{indexer}.wq_b", model.index_n_heads * model.index_head_dim, model.q_lora_rank)
                add(f"{indexer}.weights_proj.weight", model.index_n_heads * h, 2, (model.index_n_heads, h))
                compressor(f"{indexer}.compressor", ratio, model.index_head_dim)
        add(f"{ffn}.gate.weight", model.num_experts * h, 2, (model.num_experts, h))
        if v41 and not v41_fp4_projection:
            # The pinned parent has vision_n_layers > 0. The text-only
            # tower stub does not remove the MoE's image routing bias.
            add(f"{ffn}.gate.bias_vl", model.num_experts, 4, (model.num_experts,))
        if layer < model.num_hash_layers:
            add(f"{ffn}.gate.tid2eid", model.vocab_size * model.num_experts_per_tok, 4, (model.vocab_size, model.num_experts_per_tok))
        else:
            # Validated text configs use topk_method=noaux_tc.
            add(f"{ffn}.gate.e_score_correction_bias", model.num_experts, 4, (model.num_experts,))
        if local_shared:
            fp8_linear(f"{ffn}.shared_experts.gate_up_proj", 2 * local_shared, h)
            fp8_linear(f"{ffn}.shared_experts.down_proj", h, local_shared)
    return entries, element_bytes_by_path, loader_shape_by_path



def dsv4_non_routed_loader_payload_bytes(
    model: ModelConfig, parallelism: ParallelConfig, *, attention_backend: str,
) -> dict[str, int]:
    """Return source loader byte counts for non-routed V4 parameters."""
    entries, _, _ = _dsv4_non_routed_loader_inventory(model, parallelism, attention_backend=attention_backend)
    return entries


def dsv4_postload_parameter_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    hardware_id: str,
    linear_backend: str,
    routed_backend: str,
) -> dict[str, int]:
    """Target-off registered parameter payload for a declared SM90 profile.

    Explicit CUDA DeepGEMM block-FP8 linears plus non-batched Marlin MXFP4
    routed experts, ordinary sharded vocabulary, FlashMLA and EP-off/PP1.
    This is source storage accounting, not runtime backend selection.

    fp8_utils.deepgemm_post_process_weight_scale_block upcasts checkpoint
    UE8M0 scales to FP32. The pinned SM90 SFB (128,128) layout is unchanged
    (same storage branch as GLM_SM90_DEEP_GEMM_STORAGE_SOURCE), including
    wo_a's grouped-BMM view. Marlin repack changes layout but retains packed
    4-bit payload; mxfp4_marlin_process_scales returns UE8M0 after its BF16
    intermediate, so that temporary must not double resident scale bytes.
    Replaced loader tensors are not retained parameters. Buffers, transient
    conversion peak, kernel workspaces and runtime reserves are excluded;
    this inventory alone cannot establish normal available-KV capacity.
    """
    if (not HWSpec.source_contract_supported("vllm_0_30_sm90_deepgemm_marlin_storage", hardware_id)
            or linear_backend != "deep_gemm"
            or routed_backend != "marlin"):
        raise NotImplementedError("V4 post-load parameters require explicit SM90 DeepGEMM/Marlin source storage")
    return _dsv4_sm90_postload_parameters(model, parallelism)


def _dsv4_sm90_postload_parameters(model, parallelism):
    routed = dsv4_routed_loader_payload_bytes(model, parallelism)
    parameters = dsv4_non_routed_loader_payload_bytes(
        model, parallelism, attention_backend="flashmla")
    for path in parameters:
        if path.endswith(".weight_scale_inv"):
            parameters[path] *= 4
    for layer in range(model.num_hidden_layers):
        prefix = f"model.layers.{layer}.ffn.experts"
        parameters[f"{prefix}.w13_weight"] = routed["w13_packed_bytes_per_layer"]
        parameters[f"{prefix}.w2_weight"] = routed["w2_packed_bytes_per_layer"]
        parameters[f"{prefix}.w13_weight_scale"] = routed["w13_ue8m0_bytes_per_layer"]
        parameters[f"{prefix}.w2_weight_scale"] = routed["w2_ue8m0_bytes_per_layer"]
    return parameters


def dsv4_mtp_postload_parameter_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
) -> dict[str, int]:
    """One ordinary V4 NextN layer's owned post-load bytes per TP rank.

    The target embedding and LM head are aliases and are deliberately absent.
    Separate replicated e/h projections and norms remain owned by the draft.
    This is the pinned H200 DeepGEMM/Marlin TP8/PP1 source inventory only.
    """
    if (not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig)):
        raise TypeError("V4 MTP residency requires ModelConfig and ParallelConfig")
    if (model.model_id != "deepseek-ai/DeepSeek-V4-Flash"
            or model.mtp_architecture != "deepseek_mtp" or model.num_mtp_layers != 1
            or parallelism.tensor_parallel_size != 8 or parallelism.pipeline_parallel_size != 1
            or parallelism.data_parallel_size != 1 or parallelism.context_parallel_size != 1
            or parallelism.sequence_parallel_size != 1 or parallelism.enable_expert_parallel):
        raise NotImplementedError("V4 MTP residency requires Flash TP8/PP1/DP1/CP1/SP1/EP-off")
    layer = model.num_hidden_layers
    parameters, _, _ = _dsv4_non_routed_loader_inventory(
        model, parallelism, attention_backend="flashmla", layer_indices=(layer,))
    for name in tuple(parameters):
        if (name in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight")
                or name.startswith("model.hc_head_")):
            del parameters[name]
        elif name.endswith(".weight_scale_inv"):
            parameters[name] *= 4
    prefix = f"model.layers.{layer}"
    parameters = {(name.replace(prefix + ".", prefix + ".mtp_block.", 1)
        if name.startswith(prefix + ".") else name): size for name, size in parameters.items()}
    routed = dsv4_routed_loader_payload_bytes(model, parallelism)
    experts = prefix + ".mtp_block.ffn.experts"
    parameters[f"{experts}.w13_weight"] = routed["w13_packed_bytes_per_layer"]
    parameters[f"{experts}.w2_weight"] = routed["w2_packed_bytes_per_layer"]
    parameters[f"{experts}.w13_weight_scale"] = routed["w13_ue8m0_bytes_per_layer"]
    parameters[f"{experts}.w2_weight_scale"] = routed["w2_ue8m0_bytes_per_layer"]
    hidden = model.hidden_size
    for projection in ("e_proj", "h_proj"):
        parameters[f"{prefix}.{projection}.weight"] = hidden * hidden
        parameters[f"{prefix}.{projection}.weight_scale_inv"] = (
            -(-hidden // 128) * -(-hidden // 128) * 4)
    for norm in ("enorm", "hnorm", "shared_head.norm"):
        parameters[f"{prefix}.{norm}.weight"] = hidden * 2
    parameters[f"{prefix}.hc_head_fn"] = model.hc_mult * model.hc_mult * hidden * 4
    parameters[f"{prefix}.hc_head_base"] = model.hc_mult * 4
    parameters[f"{prefix}.hc_head_scale"] = 4
    return parameters


def dsv4_pd_prefill_mtp_capture_buffer_bytes(
    model: ModelConfig,
    *,
    max_batched_tokens: int,
    rolling_request_capacity: int = 0,
) -> dict[str, int]:
    """Persistent target 4H capture exported by P to the ordinary MTP D.

    The PD prefill target remains MTP-off: it owns no NextN weights or draft
    cache.  It nevertheless retains the source ``_mtp_hidden_buffer`` used to
    hand the pre-hc_head target state to the decode-stage proposer.
    The optional analysis-PD ring adds192 rows per active request to include
    the native128-token SWA's partially retained64-token boundary page;
    its capacity bound is independent of prompt length and chunk count.
    """

    if (not isinstance(model, ModelConfig) or model.model_id != "deepseek-ai/DeepSeek-V4-Flash"
            or model.mtp_architecture != "deepseek_mtp" or model.num_mtp_layers != 1):
        raise NotImplementedError(
            "V4 PD MTP capture requires the single Flash NextN layer")
    if type(max_batched_tokens) is not int or max_batched_tokens <= 0:
        raise ValueError(
            "V4 PD MTP capture requires positive integer max_batched_tokens")
    if type(rolling_request_capacity) is not int or rolling_request_capacity < 0:
        raise ValueError("V4 PD rolling suffix requires a nonnegative active-request capacity")
    row = max_batched_tokens * model.hc_mult * model.hidden_size * model.dtype_bytes
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import DSV4_PD_HIDDEN_RING_ROWS
    return {"target.model._mtp_hidden_buffer": row,
        **({"analysis_PD.active_request_rolling_hidden_suffix": rolling_request_capacity
            * DSV4_PD_HIDDEN_RING_ROWS * model.hc_mult * model.hidden_size * model.dtype_bytes}
            if rolling_request_capacity else {})}


def dsv4_mtp_model_buffer_bytes(model: ModelConfig, *, max_batched_tokens: int) -> dict[str, int]:
    """Persistent V4 decode MTP target-capture and draft residual buffers."""

    target = dsv4_pd_prefill_mtp_capture_buffer_bytes(
        model, max_batched_tokens=max_batched_tokens)
    row = target["target.model._mtp_hidden_buffer"]
    return {
        **target,
        "draft.speculator.hidden_states": row,
    }


def dsv4_pd_hidden_receive_buffer_bytes(model: ModelConfig, *, max_batched_tokens: int) -> dict[str, int]:
    """Explicit adapter storage; this is not a claimed native vLLM buffer."""
    target = dsv4_pd_prefill_mtp_capture_buffer_bytes(model, max_batched_tokens=max_batched_tokens)
    return {"adapter.pd_hidden_receive.hidden_states": target["target.model._mtp_hidden_buffer"],
        "adapter.pd_hidden_receive.shifted_input_ids": max_batched_tokens * DTYPE_BYTES["int32"]}


def _validate_dsv4_parallel_inventory(model, parallelism):
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import validate_v4_parallelism
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_deepseek_v4_parallel_model_scope
    if not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("V4 parallel inventory requires ModelConfig and ParallelConfig")
    # DCP changes KV intervals and the reduction, not the owned weights.
    if not is_deepseek_v4_parallel_model_scope(model, parallelism.tensor_parallel_size,
            parallelism.pipeline_parallel_size, expert_parallel=parallelism.enable_expert_parallel):
        raise NotImplementedError("V4 parallel parameter inventory requires the exact modular V4 checkpoint geometry")
    validate_v4_parallelism(model, parallelism)
    if model.v41_semantics is not None and (
            model.config_sha256 != DEEPSEEK_V41_FLASH_CONFIG_SHA256
            or model.config_extraction_path != "text_config" or model.weight_group_size != 32
            or model.num_hash_layers or model.is_dspark_draft):
        raise NotImplementedError("V4.1 requires the registered group32 text target without hash MoE")


def _dsv4_parallel_rank_shape(model, parallelism, logical_rank, pipeline_layer_partition):
    """One source owner for the conditional parameter and model-buffer scopes."""
    from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import build_parallel_plan
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import v4_local_shape

    _validate_dsv4_parallel_inventory(model, parallelism)
    if type(logical_rank) is not int or not 0 <= logical_rank < parallelism.worker_count:
        raise ValueError("V4 parallel parameter rank is outside its actual worker plan")
    if pipeline_layer_partition is not None:
        # The plan's PP1 strategy has no cut to apply; validate an explicit
        # declaration here as well so a truncated full-model claim fails.
        pipeline_layer_ranges(model.num_hidden_layers, parallelism.pipeline_parallel_size, pipeline_layer_partition)
    plan = build_parallel_plan(parallelism, num_layers=model.num_hidden_layers, num_experts=model.num_experts,
        pipeline_layer_partition=pipeline_layer_partition)
    return v4_local_shape(model, plan, logical_rank)


def dsv4_parallel_postload_parameter_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    logical_rank: int,
    *,
    pipeline_layer_partition: tuple[int, ...] | None = None,
) -> dict[str, int]:
    """One rank's declared SM90 modular target parameter bytes, DCP1.

    Reuse the constructor inventory and actual parallel shape owner. Dense
    V4 FP8 scales become FP32. V4.1 uses SM90 MXFP8 Marlin and BF16
    grouped output, with Engram tables in host memory. Routed values and scales retain
    Marlin's padded local intermediate. PP1 TP*DP EP replicates shared
    weights for model SP; other shared weights use only TP, never DP.
    Parameter bytes exclude model buffers, workspace/conversion peaks,
    absorption state, KV and reserves. This does not bind a GPU provider or
    admit a normal capacity policy. Existing loader/placement APIs retain
    their narrower source scope.
    """
    local = _dsv4_parallel_rank_shape(model, parallelism, logical_rank, pipeline_layer_partition)
    return _dsv4_owned_parameter_bytes(model, parallelism, local)


def _dsv4_owned_parameter_bytes(model, parallelism, local, *, checkpoint_layout=False):
    parameters, _, shapes = _dsv4_non_routed_loader_inventory(model, parallelism, attention_backend="flashmla",
        local_shared_intermediate=local["shared_down_kn"][0])
    stage = local["pipeline_stage"]
    layers = local["layers"]
    parameters = {name: size for name, size in parameters.items()
        if (name.startswith("model.layers.") and int(name.split(".")[2]) in layers
            or name == "model.embed_tokens.weight" and stage == 0
            or name in ("lm_head.weight", "model.norm.weight") and stage == parallelism.pipeline_parallel_size - 1
            or name.startswith("model.hc_head_"))}
    if model.v41_semantics is not None:
        if not checkpoint_layout:
            v41_postload_linears(parameters, shapes)
    else:
        for name in parameters:
            if name.endswith(".weight_scale_inv"):
                parameters[name] *= 4
    weights = ExpertWeights.mxfp4(len(local["expert_ids"]), model.hidden_size, local["routed_down_kn"][0])
    for layer in layers:
        prefix = f"model.layers.{layer}.ffn.experts"
        parameters[f"{prefix}.w13_weight"] = weights.gate_up
        parameters[f"{prefix}.w2_weight"] = weights.down
        parameters[f"{prefix}.w13_weight_scale"] = weights.gate_up_scales
        parameters[f"{prefix}.w2_weight_scale"] = weights.down_scales
    return parameters


def _dsv4_dspark_rank_shape(model, parallelism, logical_rank):
    from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import build_parallel_plan
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import dspark_local_shape
    if not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("DSpark inventory requires ModelConfig and ParallelConfig")
    plan = build_parallel_plan(parallelism, num_layers=3, num_experts=model.num_experts)
    local = dspark_local_shape(model, plan, logical_rank)
    if any(ratio != 1 for ratio in local["layer_compress_ratios"]):
        raise NotImplementedError("DSpark inventory requires its three SWA-only source layers")
    return local


def dsv4_dspark_postload_parameter_bytes(
    model: ModelConfig, parallelism: ParallelConfig, logical_rank: int, *,
    hardware_id: str, linear_backend: str, routed_backend: str, confidence_head_loaded: bool,
) -> dict[str, int]:
    """Owned draft parameters for an explicit standalone SM90 source profile.

    Three real appended layers, ordinary TP or uniform EP, no DP/CP/SP or
    draft PP split in this inventory's current subset. The upstream loader's
    wider target/draft parallel combinations remain a separate source scope.
    Target-aliased embedding and LM head are deliberately excluded: they
    belong to their target owners, and a combined runtime must prove that
    alias/placement before counting them once. Main projection/norm and the
    BF16 Markov pair are replicated, confidence is loaded FP32 independently
    of whether a request calls it. Dense FP8 block scales become FP32 under
    the explicit DeepGEMM profile; Marlin packed values and UE8M0 scales use
    actual physical intermediate/owned expert shapes. This is not normal
    residency, loader/provider execution, reserves, conversion peak or KV.
    """
    if (hardware_id != "nvidia_h200" or linear_backend != "deep_gemm" or routed_backend != "marlin"):
        raise NotImplementedError("DSpark post-load inventory requires explicit H200 DeepGEMM/Marlin storage")
    if type(confidence_head_loaded) is not bool:
        raise TypeError("DSpark confidence-head loading must be explicitly boolean")
    local = _dsv4_dspark_rank_shape(model, parallelism, logical_rank)
    return _dsv4_dspark_owned_parameter_bytes(model, parallelism, local, confidence_head_loaded)


def _dsv4_dspark_data_rank_shape(model, parallelism, logical_rank):
    from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import build_parallel_plan
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import dspark_data_parallel_local_shape
    if not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("DSpark DP inventory requires ModelConfig and ParallelConfig")
    plan = build_parallel_plan(parallelism, num_layers=3, num_experts=model.num_experts)
    return dspark_data_parallel_local_shape(model, plan, logical_rank)


def dsv4_dspark_data_parallel_postload_parameter_bytes(
    model: ModelConfig, parallelism: ParallelConfig, logical_rank: int, *,
    hardware_id: str, linear_backend: str, routed_backend: str, confidence_head_loaded: bool,
) -> dict[str, int]:
    """Owned modular draft TP*DP/global-EP parameters, not normal memory.

    Reuse the standalone constructor inventory with actual distributed
    expert ownership/physical Marlin shards. Model-SP replicates shared
    experts; otherwise only TP shards them. Main/Markov/confidence and
    context projections remain replicated. Target vocabulary aliases,
    native arenas, runner/kernel state, workspace/reserves and provider
    selection are separate; this API admits no allocator policy.
    """
    if hardware_id != "nvidia_h200" or linear_backend != "deep_gemm" or routed_backend != "marlin":
        raise NotImplementedError("DSpark DP inventory requires explicit H200 DeepGEMM/Marlin storage")
    if type(confidence_head_loaded) is not bool:
        raise TypeError("DSpark confidence-head loading must be explicitly boolean")
    local = _dsv4_dspark_data_rank_shape(model, parallelism, logical_rank)
    return _dsv4_dspark_owned_parameter_bytes(model, parallelism, local, confidence_head_loaded)


def _dsv4_dspark_owned_parameter_bytes(model, parallelism, local, confidence_head_loaded):
    parameters, _, _ = _dsv4_non_routed_loader_inventory(model, parallelism, attention_backend="flashmla",
        local_shared_intermediate=local["shared_down_kn"][0], layer_indices=local["layers"])
    del parameters["model.embed_tokens.weight"]
    del parameters["lm_head.weight"]
    for name in parameters:
        if name.endswith(".weight_scale_inv"):
            parameters[name] *= 4
    experts, intermediate, hidden = len(local["expert_ids"]), local["routed_down_kn"][0], model.hidden_size
    for layer in local["layers"]:
        prefix = f"model.layers.{layer}.ffn.experts"
        parameters[f"{prefix}.w13_weight"] = experts * 2 * intermediate * (hidden // 2)
        parameters[f"{prefix}.w2_weight"] = experts * hidden * (intermediate // 2)
        parameters[f"{prefix}.w13_weight_scale"] = experts * 2 * intermediate * (hidden // 32)
        parameters[f"{prefix}.w2_weight_scale"] = experts * hidden * (intermediate // 32)
    main_inputs = hidden * len(model.dspark_target_layer_ids)
    parameters["model.main_proj.weight"] = hidden * main_inputs
    parameters["model.main_proj.weight_scale_inv"] = -(-hidden // 128) * -(-main_inputs // 128) * 4
    parameters["model.main_norm.weight"] = hidden * 2
    parameters["model.markov_head.markov_w1.weight"] = model.vocab_size * model.dspark_markov_rank * 2
    parameters["model.markov_head.markov_w2.weight"] = padded_vocab_size(model.vocab_size) * model.dspark_markov_rank * 2
    if confidence_head_loaded:
        parameters["model.confidence_head.proj.weight"] = (hidden + model.dspark_markov_rank) * 4
    return parameters


def dsv4_dspark_model_buffer_bytes(
    model: ModelConfig, parallelism: ParallelConfig, logical_rank: int, *, max_batched_tokens: int,
) -> dict[str, int]:
    """Standalone constructor buffers; no target aliases/native cache or fit.

    Every draft rank constructs the top-k buffer even though all draft layers
    use SWA-only attention. Equal SWA rotary constructor keys share storage.
    No first-target-layer mHC broadcast is constructed in appended layers.
    Request inputs, model-runner buffers, KV, shared workspace/kernel state,
    target auxiliary captures, conversion peaks and reserves are excluded.
    """
    _dsv4_dspark_rank_shape(model, parallelism, logical_rank)
    return _dsv4_dspark_constructor_buffers(model, max_batched_tokens)


def dsv4_dspark_data_parallel_model_buffer_bytes(
    model: ModelConfig, parallelism: ParallelConfig, logical_rank: int, *, max_batched_tokens: int,
) -> dict[str, int]:
    """Complete draft constructor buffers on each distributed source rank."""
    _dsv4_dspark_data_rank_shape(model, parallelism, logical_rank)
    return _dsv4_dspark_constructor_buffers(model, max_batched_tokens)


def _dsv4_dspark_constructor_buffers(model, max_batched_tokens):
    if type(max_batched_tokens) is not int or max_batched_tokens <= 0:
        raise ValueError("DSpark model buffers require positive integer max_batched_tokens")
    return {"model.topk_indices_buffer": max_batched_tokens * model.index_topk * 4,
        "model.shared_swa_rotary.cos_sin_cache": model.max_position_embeddings * model.qk_rope_head_dim * 4}


def dsv4_dspark_combined_rank_storage_bytes(
    target: ModelConfig, draft: ModelConfig, parallelism: ParallelConfig, logical_rank: int, *,
    max_batched_tokens: int, confidence_head_loaded: bool,
    pipeline_layer_partition: tuple[int, ...] | None = None,
) -> dict:
    """Owned target/draft parameters and model buffers on one physical rank.

    Declared H200 SM90 DeepGEMM/Marlin storage only. A complete PP1 draft
    lives on each last-stage TP/DP worker. Vocabulary sharing is local to
    that worker; a PP>1 final stage first constructs its own target embedding.
    Equal SWA RoPE keys share storage, while target/draft top-k, norms and
    mHC parameters remain independent. Activations, native KV, compiler/
    library state and declared runtime reserves are separate accounting.
    """
    if not isinstance(target, ModelConfig) or not isinstance(draft, ModelConfig):
        raise TypeError("DSpark combined storage requires normalized target/draft configs")
    if (target.is_dspark_draft or not draft.is_dspark_draft or draft.model_id != target.model_id + "-DSpark"
            or any(getattr(target, name) != getattr(draft, name) for name in (
                "num_hidden_layers", "hidden_size", "num_attention_heads", "num_experts", "moe_intermediate_size",
                "vocab_size", "head_dim", "q_lora_rank", "qk_rope_head_dim", "hc_mult", "o_groups",
                "o_lora_rank", "window_size", "max_position_embeddings", "compute_dtype", "weight_dtype"))):
        raise ValueError("DSpark combined storage requires its matching registered target and draft")
    if type(confidence_head_loaded) is not bool:
        raise TypeError("DSpark confidence-head loading must be explicitly boolean")
    if not isinstance(parallelism, ParallelConfig):
        raise TypeError("DSpark combined storage requires ParallelConfig")
    if parallelism.context_parallel_size != 1:
        raise NotImplementedError("DSpark requires its exact modular target and draft cache geometry, CP1")
    local = _dsv4_parallel_rank_shape(target, parallelism, logical_rank, pipeline_layer_partition)
    target_parameters = dsv4_parallel_postload_parameter_bytes(target, parallelism, logical_rank,
        pipeline_layer_partition=pipeline_layer_partition)
    target_buffers = dsv4_parallel_model_buffer_bytes(target, parallelism, logical_rank,
        max_batched_tokens=max_batched_tokens, pipeline_layer_partition=pipeline_layer_partition)
    draft_parameters, draft_buffers, aliases = {}, {}, []
    tp, pp = parallelism.tensor_parallel_size, parallelism.pipeline_parallel_size
    last = local["pipeline_stage"] == pp - 1
    draft_rank = None
    if last:
        if pp > 1:
            target_parameters["model.embed_tokens.weight"] = padded_vocab_size(target.vocab_size) // tp * target.hidden_size * 2
        target_buffers["model._mtp_hidden_buffer"] = max_batched_tokens * target.hc_mult * target.hidden_size * 2
        draft_parallel = replace(parallelism, pipeline_parallel_size=1)
        draft_rank = logical_rank // (tp * pp) * tp + logical_rank % tp
        if parallelism.data_parallel_size > 1:
            parameters = dsv4_dspark_data_parallel_postload_parameter_bytes
            buffers = dsv4_dspark_data_parallel_model_buffer_bytes
        else:
            parameters = dsv4_dspark_postload_parameter_bytes
            buffers = dsv4_dspark_model_buffer_bytes
        draft_parameters = parameters(draft, draft_parallel, draft_rank, hardware_id="nvidia_h200",
            linear_backend="deep_gemm", routed_backend="marlin", confidence_head_loaded=confidence_head_loaded)
        draft_buffers = buffers(draft, draft_parallel, draft_rank, max_batched_tokens=max_batched_tokens)
        aliases.extend(({"alias": "draft/model.embed_tokens.weight", "owner": "target/model.embed_tokens.weight"},
            {"alias": "draft/lm_head.weight", "owner": "target/lm_head.weight"}))

        def swa_rope_key(model):
            semantics = model.target_semantics
            if semantics is None or semantics.rope_type != "dsv4_yarn":
                raise NotImplementedError("DSpark combined buffers require their source SWA rotary constructor")
            # build_deepseek_v4_rope overwrites the SWA factor/original limit
            # and both mscales. Remaining key fields must still agree.
            return (model.head_dim, model.qk_rope_head_dim, model.max_position_embeddings,
                model.compute_dtype, semantics.rope_theta, semantics.rope_beta_fast, semantics.rope_beta_slow,
                "deepseek_yarn", False, 1.0, model.max_position_embeddings, 0, 0)

        rope = "model.shared_swa_rotary.cos_sin_cache"
        if rope in target_buffers and swa_rope_key(target) == swa_rope_key(draft):
            if target_buffers[rope] != draft_buffers[rope]:
                raise ValueError("equal DSpark SWA rotary keys disagree on their backing bytes")
            del draft_buffers[rope]
            aliases.append({"alias": "draft/" + rope, "owner": "target/" + rope})
    parameter_bytes = sum(target_parameters.values()) + sum(draft_parameters.values())
    buffer_bytes = sum(target_buffers.values()) + sum(draft_buffers.values())
    return {"logical_rank": logical_rank, "pipeline_stage": local["pipeline_stage"], "draft_logical_rank": draft_rank,
        "target_parameters": target_parameters, "draft_owned_parameters": draft_parameters,
        "target_model_buffers": target_buffers, "draft_owned_model_buffers": draft_buffers, "aliases": tuple(aliases),
        "known_parameter_bytes": parameter_bytes, "known_constructor_buffer_bytes": buffer_bytes,
        "known_resident_bytes": parameter_bytes + buffer_bytes, "normal_capacity_accepted": False,
        "scope": "declared_source_parameters_and_model_buffers; KV_activations_runtime_reserves_separate"}


@dataclass(frozen=True)
class _V41RankStorage:
    parameter_bytes: int
    buffer_bytes_excluding_token_map: int
    token_map_minimum_bytes: int

    @property
    def minimum_bytes(self):
        return self.parameter_bytes + self.buffer_bytes_excluding_token_map + self.token_map_minimum_bytes


def dsv41_known_rank_storage(
    model: ModelConfig, plan: ParallelPlan, *, max_batched_tokens: int, source_multiprocessors: int,
) -> tuple[_V41RankStorage, ...]:
    """SM90 text target storage by logical rank, before KV and startup reserves.

    vLLM 0.30's limit_mm_per_prompt.image=0 builds the vision tower,
    aligner and delimiter parameters on meta. NVIDIA Engram embeddings
    (values and scales) are pinned host tensors with UVA views. Their
    staging and hash metadata are device storage. The token map's INT32
    extent is len(tokenizer), unavailable in the registered config.
    """
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import v4_local_shape

    if not isinstance(plan, ParallelPlan):
        raise TypeError("V4.1 storage requires the deployed ParallelPlan")
    cfg = plan.config
    _validate_dsv4_parallel_inventory(model, cfg)
    if model.v41_semantics is None:
        raise ValueError("V4.1 storage requires the registered text target")
    if type(max_batched_tokens) is not int or max_batched_tokens <= 0:
        raise ValueError("V4.1 storage requires positive integer max_batched_tokens")
    if type(source_multiprocessors) is not int or source_multiprocessors <= 0:
        raise ValueError("V4.1 Marlin storage requires a positive integer SM count")
    pipeline_layer_ranges_for_plan(plan, num_layers=model.num_hidden_layers)
    if (len(plan.expert_to_shard) != model.num_experts or any(type(owner) is not int
            or not 0 <= owner < cfg.expert_parallel_size for owner in plan.expert_to_shard)):
        raise ValueError("V4.1 storage requires one valid owner per routed expert")
    # Equal layer ranges and local expert counts have equal byte totals.
    # Never average the last EP shard or distribute an endpoint across PP.
    totals = {}
    ranks = []
    for rank in range(cfg.worker_count):
        local = v4_local_shape(model, plan, rank)
        key = local["layers"], len(local["expert_ids"])
        if key not in totals:
            parameters = _dsv4_owned_parameter_bytes(model, cfg, local)
            buffers = _dsv41_constructor_buffers(model, cfg.tensor_parallel_size, max_batched_tokens,
                                                  local["layers"], expert_parallel=cfg.expert_parallel_size > 1)
            buffers.update(v41_linear_workspaces(parameters, source_multiprocessors))
            # build_compressed_token_map assigns one output ID per input
            # token. Each distinct normalized ID has at least one preimage.
            # NgramHashState is shared across local Engram layers.
            source = model.v41_semantics
            has_map = any(layer in local["layers"] for layer in source.engram_layer_ids)
            totals[key] = _V41RankStorage(sum(parameters.values()), sum(buffers.values()),
                source.engram_compressed_vocab_size * 4 if has_map else 0)
        ranks.append(totals[key])
    return tuple(ranks)


def v41_device_engram_table_bytes(model, shards):
    """Packed table sizes by head shard and layer, using the reference prime buckets."""
    source = model.v41_semantics
    heads = (source.engram_max_ngram_size - 1) * source.engram_n_heads
    if type(shards) is not int or shards < 1:
        raise ValueError("Engram requires a positive table shard count")
    if heads % shards:
        raise NotImplementedError(f"{heads} Engram hash heads cannot split evenly across {shards} shards")
    record = source.engram_head_dim + source.engram_head_dim // 32
    return tuple(tuple(rows * record for rows in partition)
                 for partition in v41_engram_host_rows_by_rank(model, shards))


def _v41_hash_metadata(source):
    tables = len(source.engram_layer_ids)
    heads = (source.engram_max_ngram_size - 1) * source.engram_n_heads
    return {"model.engram_hash.primes": tables * heads * 8,
            "model.engram_hash.multipliers": tables * source.engram_max_ngram_size * 8}


def _v41_runner_bytes(model, max_requests, *, device_history_tokens):
    # SymbolicV41NgramHash uses a vocabulary-sized INT32 map. The V2
    # worker retains three lookback IDs and a length per request. In
    # gpu/states.py the full history uses UVA on SM90.
    return 4 * (model.vocab_size + max_requests * model.v41_semantics.engram_max_ngram_size
                + device_history_tokens)


def v41_rank_storage(model, pool, hardware, *, max_batched_tokens, max_model_len, max_requests):
    """HBM inventory for the V4.1 text worker, excluding KV and temporary allocations."""
    if (hardware.hardware_id != pool.hardware_id or pool.role != "colocated"
            or model.v41_semantics is None or any(type(limit) is not int or limit < 1
                for limit in (max_batched_tokens, max_model_len, max_requests))):
        raise ValueError("V4.1 residency requires the deployed colocated worker and positive scheduler limits")
    # The traced runner gathers lookback and hashes on every pipeline
    # stage. Constructors already charge primes and multipliers on stages
    # owning a table, and offsets on every stage. Keep the replay floor
    # independent of these additional forward-program requirements.
    metadata = sum(_v41_hash_metadata(model.v41_semantics).values())
    if hardware.is_aggregate_gpu_projection:
        rows = v41_projected_rank_storage(model, pool, max_batched_tokens=max_batched_tokens,
            max_model_len=max_model_len, max_requests=max_requests)
        runner = _v41_runner_bytes(model, max_requests, device_history_tokens=max_requests * max_model_len)
        return tuple(row if row["engram_table_bytes"] else
                     dict(row, buffer_bytes=row["buffer_bytes"] + metadata + runner) for row in rows)
    if hardware.hardware_id not in ("nvidia_h200", "nvidia_h20"):
        raise NotImplementedError("V4.1 residency needs an SM90 worker or a whole-device projection")
    rows = dsv41_known_rank_storage(model, pool.parallel_plan, max_batched_tokens=max_batched_tokens,
        source_multiprocessors=hardware.num_compute_units)
    runner = _v41_runner_bytes(model, max_requests, device_history_tokens=0)
    return tuple(dict(parameter_bytes=row.parameter_bytes, engram_table_bytes=0,
        buffer_bytes=row.buffer_bytes_excluding_token_map + runner + (0 if row.token_map_minimum_bytes else metadata))
        for row in rows)


def v41_checkpoint_weight_bytes(model, plan):
    """Text shards before device packing, excluding placement-dependent Engram tables."""
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import v4_local_shape
    if model.v41_semantics is None:
        raise ValueError("V4.1 checkpoint residency needs the shared-source model")
    return tuple(sum(_dsv4_owned_parameter_bytes(model, plan.config,
        v4_local_shape(model, plan, rank), checkpoint_layout=True).values())
        for rank in range(plan.config.worker_count))


def v41_projected_rank_storage(model, pool, *, max_batched_tokens, max_model_len, max_requests):
    """Text-only mathematical layout, independent of native post-load packing.

    Use the graph's MXFP8 matrices, packed MXFP4 experts, and actual local
    tensor-parallel Engram buckets. Both tables and token history live in
    device memory. There are no assumed SM counts, locks or host links.
    """
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import v4_local_shape, v41_engram_data_group

    plan = pool.parallel_plan
    cfg = plan.config
    _validate_dsv4_parallel_inventory(model, cfg)
    source = model.v41_semantics
    if source is None or any(type(limit) is not int or limit < 1
                             for limit in (max_batched_tokens, max_model_len, max_requests)):
        raise ValueError("V4.1 projection requires the text target and positive scheduler limits")
    tp = cfg.tensor_parallel_size
    shared = source_moe_sequence_parallel(model, cfg)
    width = len(v41_engram_data_group(pool, pool.ranks[0])) if shared else 1
    shards = v41_device_engram_table_bytes(model, tp * width)
    ranks = []
    for rank, physical in enumerate(pool.ranks):
        local = v4_local_shape(model, plan, rank)
        parameters = _dsv4_owned_parameter_bytes(model, cfg, local, checkpoint_layout=True)
        buffers = _dsv41_constructor_buffers(model, tp, max_batched_tokens, local["layers"],
                                              expert_parallel=cfg.enable_expert_parallel)
        lane = local["tensor_group"].index(rank)
        if shared:
            lane = lane * width + v41_engram_data_group(pool, physical).index(physical)
        tables = sum(size for layer, size in zip(source.engram_layer_ids, shards[lane], strict=True)
                     if layer in local["layers"])
        if tables:
            buffers["engram.history_and_map"] = _v41_runner_bytes(
                model, max_requests, device_history_tokens=max_requests * max_model_len)
        ranks.append(dict(parameter_bytes=sum(parameters.values()), buffer_bytes=sum(buffers.values()),
                          engram_table_bytes=tables))
    return tuple(ranks)


def v4_resident_floor(model, pool, device, *, scheduler, draft, replay_only, evidence):
    """Describe the buffers and weight placement actually known for a mixed-cache worker."""
    if model.v41_semantics is not None and not replay_only:
        inputs = evidence["source_profile_inputs"]
        inventory = inputs["v41_storage_by_rank"]
        scope = ("V4.1 text weights, device buffers and vocabulary-sized token map. "
                 "Engram tables and request histories use " + inputs["engram_placement"])
        return tuple(sum(row.values()) for row in inventory), scope, dict(engram_placement=inputs["engram_placement"])
    if model.v41_semantics is not None and device.is_aggregate_gpu_projection:
        inventory = v41_projected_rank_storage(model, pool,
            max_batched_tokens=scheduler["max_batched_tokens"], max_requests=scheduler["max_requests"],
            max_model_len=scheduler["max_model_len"])
        scope = ("MXFP8 checkpoint linears, MXFP4 experts, device buffers, vocabulary-sized token map "
                 "and sharded Engram in HBM. Excludes native packing, provider and startup reserves.")
        return tuple(sum(row.values()) for row in inventory), scope, dict(
            projected_storage_by_rank=inventory, engram_placement="device")
    known, scope = v4_replay_resident_floor(model, pool.parallel_plan,
        max_batched_tokens=scheduler["max_batched_tokens"], draft=draft, hardware_id=pool.hardware_id,
        source_multiprocessors=device.num_compute_units if model.v41_semantics is not None else None)
    return known, scope, {}


def v4_replay_resident_floor(model, plan, *, max_batched_tokens, draft=None, source_multiprocessors=None,
                             hardware_id=None):
    """Known resident storage only, independent of the supplied native KV budgets."""
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan

    if model.v41_semantics is not None:
        if draft is not None:
            raise NotImplementedError("V4.1 storage requires a target without a draft")
        storage = dsv41_known_rank_storage(model, plan, max_batched_tokens=max_batched_tokens,
            source_multiprocessors=source_multiprocessors)
        return tuple(row.minimum_bytes for row in storage), (
            "V4.1 SM90 post-load parameters and device buffers with Engram token_map lower bound, "
            "excluding pinned host tables and startup reserves")
    config = plan.config
    ranks = range(config.worker_count)
    ranges = pipeline_layer_ranges_for_plan(plan, num_layers=model.num_hidden_layers)
    partition = tuple(end - first for first, end in ranges)
    if draft is not None:
        return tuple(dsv4_dspark_combined_rank_storage_bytes(model, draft, config, rank,
            max_batched_tokens=max_batched_tokens, confidence_head_loaded=False,
            pipeline_layer_partition=partition)["known_resident_bytes"] for rank in ranks), (
                "SM90 target and DSpark parameters and model buffers excluding optional confidence head")
    packing = ("Reference FP8 scales and MXFP4 expert packing" if v4_storage_profile(hardware_id) == "reference_fp8_mxfp4"
               else "SM90 target parameters")
    return tuple(sum(dsv4_parallel_postload_parameter_bytes(model, config, rank,
        pipeline_layer_partition=partition).values()) + sum(dsv4_parallel_model_buffer_bytes(
            model, config, rank, max_batched_tokens=max_batched_tokens,
            pipeline_layer_partition=partition).values()) for rank in ranks), (
                f"{packing} and model buffers excluding any optional NextN tail")


def dsv4_model_buffer_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    max_batched_tokens: int,
) -> dict[str, int]:
    """Unique V4 model-owned persistent tensors under the CUDA MTP-off source.

    The model owns one shared INT32 top-k buffer, not one per C4 indexer.
    finalize_mhc_broadcast_weights retains one FP32 first-layer reduction.
    get_rope caches the FP32 rotary keys actually used by target layers.
    Flash uses SWA and compressed; Pro MTP-off uses compressed only. C4/C128,
    compressor and indexer share these objects, not one per layer. The draft
    tail does not add an MTP-off key. Extent uses checkpoint limits, not the shorter
    Serving max_model_len. CUDA has no ROCm-only compressor scratch, and
    MTP-off has no target hidden buffer. Runtime/attention metadata, library
    state, KV storage, activations and reserves remain outside this scope.
    """
    # Reuse the complete dtype/parallelism/layout source boundary.
    dsv4_non_routed_loader_payload_bytes(model, parallelism, attention_backend="flashmla")
    return dsv4_parallel_model_buffer_bytes(model, parallelism, 0, max_batched_tokens=max_batched_tokens)


def dsv4_parallel_model_buffer_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    logical_rank: int,
    *,
    max_batched_tokens: int,
    pipeline_layer_partition: tuple[int, ...] | None = None,
) -> dict[str, int]:
    """Declared model-owned persistent buffers for one modular V4 target rank.

    Every GPU worker constructs one shared INT32 top-k buffer, even when
    its DP replica has no request. RoPE cache keys follow only its actual
    PP layers; compressor/indexer modules share equal constructor keys.
    Only stage0 retains the first-layer FP32 mHC broadcast reduction.
    Weights, KV, runner input/metadata buffers, workspace, library state,
    conversion peaks and reserves are separate. This constructor inventory
    does not bind normal memory policy, selected provider, or GPU execution.
    """
    local = _dsv4_parallel_rank_shape(model, parallelism, logical_rank, pipeline_layer_partition)
    if type(max_batched_tokens) is not int or max_batched_tokens <= 0:
        raise ValueError("V4 model buffers require positive integer max_batched_tokens")
    if model.v41_semantics is not None:
        if any(layer in local["layers"] for layer in model.v41_semantics.engram_layer_ids):
            raise NotImplementedError("V4.1 needs Engram token_map extent for complete buffers. "
                                      "Use dsv41_known_rank_storage for the device lower bound.")
        return _dsv41_constructor_buffers(model, parallelism.tensor_parallel_size, max_batched_tokens,
                                          local["layers"], expert_parallel=parallelism.expert_parallel_size > 1)
    semantics = model.target_semantics
    if semantics is None or semantics.rope_type != "dsv4_yarn":
        raise NotImplementedError("V4 buffers require the declared V4 YaRN source")
    extent = semantics.rope_original_max_position_embeddings * semantics.rope_factor
    if int(extent) != extent:
        raise NotImplementedError("V4 compressed rotary cache extent must be integral")
    entries = {"model.topk_indices_buffer": max_batched_tokens * model.index_topk * 4}
    if local["pipeline_stage"] == 0:
        entries["model.layers.0.hc_attn_fn_broadcast"] = (2 + model.hc_mult) * model.hc_mult * model.hidden_size * 4
    # kernel_compress_ratios includes the draft tail; MTP-off constructs
    # target layers only. Pro's sole SWA-only ratio is in that draft tail.
    target_ratios = tuple(model.kernel_compress_ratios[layer] for layer in local["layers"])
    if any(ratio <= 1 for ratio in target_ratios):
        entries["model.shared_swa_rotary.cos_sin_cache"] = model.max_position_embeddings * model.qk_rope_head_dim * 4
    if any(ratio > 1 for ratio in target_ratios):
        entries["model.shared_compressed_rotary.cos_sin_cache"] = int(extent) * model.qk_rope_head_dim * 4
    return entries


def dsv4_request_cache_peak(model: ModelConfig, prompt_tokens: int, context_tokens: int, *,
                           decode_only: bool = False) -> dict:
    """Peak whole pages for a cold, unchunked prompt then single-token decode.

    Apply vLLM 0.11 KVCacheManager.allocate_slots to the scheduler reference
    groups. Release expired *whole* pages using the computed prefix, then
    allocate through the end of the step. A PD receiver reserves retained
    pages plus its first decode slot before transfer. No hits or lookahead.
    """
    if (type(prompt_tokens) is not int or type(context_tokens) is not int
            or type(decode_only) is not bool or (decode_only and context_tokens == prompt_tokens)
            or not 1 <= prompt_tokens <= context_tokens <= model.max_position_embeddings):
        raise ValueError("invalid V4 prompt or context for cache pages")
    groups = model.dsv4_scheduler_cache_groups(16)

    def inventory(end):
        prefix = 0 if end == prompt_tokens else end - 1
        pages = []
        for group in groups:
            block = group.block_tokens
            start = (0 if not prefix or group.window_tokens is None else
                     dsv4_retained_window_start(prefix, group.window_tokens, block))
            blocks = -(-(end - start) // block)
            pages.append(dict(kind=group.kind, lifecycle=group.lifecycle, window_tokens=group.window_tokens,
                first_resident_token=start, block_tokens=block, blocks_per_request_per_layer=blocks,
                page_bytes=group.page_bytes, layer_indices=group.layer_indices,
                resident_bytes_per_request=blocks * group.page_bytes * len(group.layer_indices)))
        return dict(kv_bytes=sum(p["resident_bytes_per_request"] for p in pages),
                    cache_page_groups=tuple(pages), kv_peak_context_tokens=end,
                    kv_page_source="vllm_0_11_0_scheduler_groups_cold_unchunked")

    # Moving a decode step forward by a common page period cannot reduce
    # its page count. Stream groups only grow. Window starts advance by
    # at most that period. Check the last period and the full prompt.
    period = lcm(*(g.block_tokens for g in groups if g.window_tokens is not None))
    first = prompt_tokens + int(decode_only)
    peak = inventory(first)
    for end in range(max(first + 1, context_tokens - period + 1), context_tokens + 1):
        step = inventory(end)
        if step["kv_bytes"] > peak["kv_bytes"]:
            peak = step
    return peak


def flash_gpu_decode_capacity(
    model: ModelConfig,
    *,
    scheme: str,
    concurrency: int,
    context_tokens: int,
    hbm_capacity_bytes: int,
    source_persistent_bytes: int,
    source_workspace_bytes: int | None,
    source_logical_arena_bytes: int | None = None,
) -> dict:
    """Logical, MTP-off Flash GPU D-only inventory; no native allocator claim.

    ``tp8`` retains every expert with one eighth of its intermediate width;
    ``dp8_ep8`` retains 32 complete experts per rank and replicates non-routed
    parameters. Both use the source loader's MXFP4/group32 and FP8/group128
    storage, not the H200 post-load/Marlin storage profile. EP ownership is
    the existing integer linear partition, without padding or replication.

    Persistent and workspace inputs are rank-local maxima from the actual
    virtual source. Workspace may be unknown, never an implied zero. Cache
    residency uses the model owner's seven lifecycle/page groups, whereas
    the optionally reported source virtual arena is not resident storage.
    All normal-runtime reserves and backend-specific layouts remain unbound.
    """
    if not isinstance(model, ModelConfig):
        raise TypeError("Flash GPU decode capacity requires ModelConfig")
    if (model.model_id != "deepseek-ai/DeepSeek-V4-Flash"
            or model.model_type != "deepseek_v4" or model.num_hidden_layers != 43
            or model.hidden_size != 4096 or model.moe_intermediate_size != 2048
            or model.num_experts != 256 or model.num_experts_per_tok != 6
            or model.weight_dtype != "fp8" or model.expert_dtype != "fp4"
            or model.compute_dtype != "bf16"):
        raise NotImplementedError("GPU D-only inventory requires the unchanged Flash geometry")
    if scheme not in ("tp8", "dp8_ep8"):
        raise ValueError("Flash GPU decode capacity scheme must be tp8 or dp8_ep8")
    for name, value in (("concurrency", concurrency), ("context_tokens", context_tokens),
            ("hbm_capacity_bytes", hbm_capacity_bytes)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"Flash GPU decode {name} must be a positive integer")
    if concurrency not in (1, 128, 192):
        raise ValueError("Flash GPU decode capacity permits internal C1 or formal C128/C192 only")
    if context_tokens > model.max_position_embeddings:
        raise ValueError("Flash GPU decode context exceeds checkpoint capacity")
    if type(source_persistent_bytes) is not int or source_persistent_bytes < 0:
        raise ValueError("source persistent bytes must be an explicit nonnegative integer")
    for name, value in (("source_workspace_bytes", source_workspace_bytes),
            ("source_logical_arena_bytes", source_logical_arena_bytes)):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer or explicitly unknown")

    tp = 8 if scheme == "tp8" else 1
    parameter_parallelism = ParallelConfig(tensor_parallel_size=tp)
    non_routed = dsv4_non_routed_loader_payload_bytes(
        model, parameter_parallelism, attention_backend="flashmla")
    routed = dsv4_routed_loader_payload_bytes(model, parameter_parallelism)
    routed_keys = ("w13_packed_bytes_per_layer", "w2_packed_bytes_per_layer",
        "w13_ue8m0_bytes_per_layer", "w2_ue8m0_bytes_per_layer")
    ep = 1 if scheme == "tp8" else 8
    routed_per_layer = {key: _require_divisible(routed[key], ep, key) for key in routed_keys}
    routed_bytes = model.num_hidden_layers * sum(routed_per_layer.values())
    non_routed_bytes = sum(non_routed.values())
    weights = routed_bytes + non_routed_bytes

    # All schemes retain the single KV head on each active attention rank.
    # Fractions describe the model owner's amortized stream-byte convention;
    # the page inventory below rounds each lifecycle group independently.
    exact_lifecycle = model.dsv4_cache_event_bytes(0, context_tokens)
    lifecycle_bytes = -(-exact_lifecycle.numerator // exact_lifecycle.denominator)
    cache_pages = []
    for group in model.dsv4_scheduler_cache_groups(16):
        retained = context_tokens if group.window_tokens is None else min(
            context_tokens, group.window_tokens)
        blocks = -(-retained // group.block_tokens)
        cache_pages.append({"kind": group.kind, "lifecycle": group.lifecycle,
            "retained_tokens_per_request": retained, "block_tokens": group.block_tokens,
            "blocks_per_request_per_layer": blocks, "page_bytes": group.page_bytes,
            "layer_indices": group.layer_indices,
            "resident_bytes_per_request": blocks * group.page_bytes * len(group.layer_indices)})
    pages_per_request = sum(entry["resident_bytes_per_request"] for entry in cache_pages)
    ranks = []
    for rank in range(8):
        requests = (tuple(range(concurrency)) if scheme == "tp8" else
            tuple(request for request in range(concurrency) if request % 8 == rank))
        owned = (tuple(range(model.num_experts)) if scheme == "tp8" else
            tuple(linear_expert_partition(model.num_experts, 8, rank)))
        cache = len(requests) * pages_per_request
        known_without_workspace = weights + source_persistent_bytes + cache
        known_required = (known_without_workspace if source_workspace_bytes is None else
            known_without_workspace + source_workspace_bytes)
        ranks.append({"rank": rank, "local_request_ids": requests,
            "local_request_count": len(requests), "owned_experts": owned,
            "expert_intermediate_size": routed["intermediate_size_per_rank"],
            "routed_loader_payload_bytes": routed_bytes,
            "non_routed_loader_payload_bytes": non_routed_bytes,
            "weight_payload_bytes": weights, "known_persistent_bytes": source_persistent_bytes,
            "cache_lifecycle_bytes": len(requests) * lifecycle_bytes,
            "cache_page_budget_bytes": cache,
            "source_workspace_bytes": source_workspace_bytes,
            "source_logical_arena_bytes": source_logical_arena_bytes,
            "known_required_lower_bound_bytes": known_required,
            "known_inventory_headroom_bytes": hbm_capacity_bytes - known_required,
            "capacity_rejected": known_required > hbm_capacity_bytes})
    rejected = any(row["capacity_rejected"] for row in ranks)
    return {"scheme": scheme, "concurrency": concurrency, "context_tokens": context_tokens,
        "hbm_capacity_bytes_per_rank": hbm_capacity_bytes,
        "weight_storage_scope": "logical_loader_payload_not_native_postload",
        "non_routed_loader_parameters": non_routed, "routed_loader_bytes_per_layer": routed_per_layer,
        "cache_lifecycle_bytes_per_request": lifecycle_bytes,
        "cache_lifecycle_exact_fraction_per_request": (exact_lifecycle.numerator, exact_lifecycle.denominator),
        "cache_page_budget_bytes_per_request": pages_per_request, "cache_page_groups": tuple(cache_pages),
        "ranks": tuple(ranks), "peak_known_required_lower_bound_bytes": max(
            row["known_required_lower_bound_bytes"] for row in ranks),
        "source_workspace_bound": source_workspace_bytes is not None,
        "unknown_native_workspace_bytes": None, "unknown_allocator_runtime_reserve_bytes": None,
        "native_cache_layout_equivalent": False, "normal_capacity_accepted": False,
        "logical_arena_charged_as_resident": False,
        "status": "capacity_rejected" if rejected else "known_inventory_fits_reserve_unbound"}


def _dsv41_fp4_cache_groups(model: ModelConfig) -> tuple[DSV4SchedulerCacheGroup, ...]:
    """V4.1 FP8 MLA pages in the aggregate packed-weight decode projection."""
    source = model.v41_semantics
    record = model.dsv4_cache_record_bytes
    swa_block = model.dsv4_swa_block_tokens
    # Keep the 64-token long-cache block of the original aggregate scenario.
    # vLLM 0.30 DeepSeek-V4.1 supports this block on its 584B/576B path.
    stream_block = 64
    groups = [DSV4SchedulerCacheGroup(
        "swa_window_cache", "sliding_window", swa_block,
        model._dsv4_scheduler_group_page(swa_block, record),
        model.window_size, tuple(range(model.num_hidden_layers)))]
    for ratio in (1, 2):
        layers = tuple(layer for layer in source.kv_source_layer_ids
                       if model.compress_ratios[layer] == ratio)
        if not layers:
            continue
        groups.extend(DSV4SchedulerCacheGroup(
            f"{kind}_r{ratio}", "stream", stream_block,
            model._dsv4_scheduler_group_page(stream_block // ratio, row_bytes),
            None, layers)
            for kind, row_bytes in (("compressed_kv_cache", record), ("indexer_k_cache", 132)))
        if ratio == 2:
            # CompressorStateCache CircularBufferSpec owns one eight-entry
            # FP32 [KV, score] ring per request, with no MLA page alignment.
            ring_rows = 8
            groups.append(DSV4SchedulerCacheGroup(
                "compressor_state_cache_r2", "sliding_window", ring_rows,
                ring_rows * 2 * model.head_dim * 4, ring_rows, layers))
    return tuple(groups)


def _dsv41_constructor_buffers(model, tp, rows, layers, *, expert_parallel):
    """Unique V4.1 device buffers independent of the tokenizer and provider."""
    source = model.v41_semantics
    table_count = len(source.engram_layer_ids)
    heads = (source.engram_max_ngram_size - 1) * source.engram_n_heads
    local_heads = _require_divisible(heads, tp, "Engram heads")
    buffers = {
        "model.topk_indices_buffer": rows * model.index_topk * 4,
        "model.candidate_block_buffer": rows * source.candidate_topk_blocks * 4,
        # EngramLayout is constructed before make_layers on every stage.
        # NgramHashState registers the same offsets tensor, not a second copy.
        "model.engram_hash.offsets": table_count * heads * 8,
    }
    if expert_parallel:
        for layer in layers:
            buffers[f"model.layers.{layer}.ffn.experts._expert_map"] = model.num_experts * 4
    if 0 in layers:
        buffers["model.layers.0.hc_attn_fn_broadcast"] = (2 + model.hc_mult) * model.hc_mult * model.hidden_size * 4
    # common/rope.py uses plain RoPE only for ratio zero. C1 and C2
    # share the same get_rope key and FP32 YaRN allocation.
    if any(model.compress_ratios[layer] == 0 for layer in layers):
        buffers["model.shared_swa_rotary.cos_sin_cache"] = model.max_position_embeddings * model.qk_rope_head_dim * 4
    if any(model.compress_ratios[layer] > 0 for layer in layers):
        semantics = model.target_semantics
        if semantics is None or semantics.rope_type != "dsv4_yarn":
            raise NotImplementedError("V4.1 compressed rotary storage requires the registered YaRN source")
        extent = semantics.rope_original_max_position_embeddings * semantics.rope_factor
        if int(extent) != extent:
            raise NotImplementedError("V4.1 compressed rotary cache extent must be integral")
        buffers["model.shared_compressed_rotary.cos_sin_cache"] = int(extent) * model.qk_rope_head_dim * 4
    if any(layer in layers for layer in source.engram_layer_ids):
        buffers.update(_v41_hash_metadata(source))
        for layer in source.engram_layer_ids:
            if layer in layers:
                # With D node-local DP table shards, staging has D times
                # as many rows and 1/D as many heads per TP rank.
                buffers[f"model.layers.{layer}.engram.staging"] = rows * local_heads * source.engram_head_dim * 2
    return buffers


def _dsv41_fp4_buffer_inventory(model: ModelConfig, tp: int, rows: int) -> dict[str, int]:
    """Full-model all-matrix FP4 projection with its declared vocabulary-sized map."""
    buffers = _dsv41_constructor_buffers(model, tp, rows, range(model.num_hidden_layers), expert_parallel=False)
    buffers["model.engram_hash.token_map"] = model.vocab_size * 4
    return buffers


def dsv41_routed_weight_bytes(model: ModelConfig) -> tuple[int, int]:
    """Packed values and group32 scales for all V4.1 routed experts."""
    if model.model_type != "deepseek_v41" or model.is_dspark_draft or model.expert_dtype != "fp4":
        raise ValueError("routed MXFP4 inventory requires the V4.1 target")
    experts = model.num_hidden_layers * model.num_experts
    hidden, intermediate = model.hidden_size, model.moe_intermediate_size
    scales = experts * (
        2 * intermediate * _require_divisible(hidden, 32, "FP4 expert hidden width")
        + hidden * _require_divisible(intermediate, 32, "FP4 expert intermediate"))
    return experts * 3 * hidden * intermediate // 2, scales


def flash_fp4_decode_capacity(
    model: ModelConfig,
    *,
    deployment: str,
    concurrency: int,
    hbm_capacity_bytes: int,
    initial_context_tokens: int = 100000,
    decode_tokens: int = 32,
    known_workspace_bytes_per_rank: int | None = None,
    fpga_cards: int = 16,
    gpu_count: int = 8,
    microbatch_size: int = 128,
    mtp_enabled: bool = False,
    mtp_spec_tokens: int = 1,
) -> dict:
    """Conditional static capacity for the all-matrix-FP4 Flash scenario.

    Matrix values use one packed nibble plus one uint8 group32 scale, with
    no resident FP8 matrix/scale copy. This is a user-declared storage
    scenario, not a native quantizer/provider or post-load layout binding.
    Source parameter shapes, nonmatrix dtypes, model buffers and KV lifecycle
    pages come from their existing owners. TP8/EP8 keeps 32 complete I2048
    experts per GPU; the TP axis shards only the non-routed inventory.

    The max initial context reserves every requested output token and uses
    the named full-checkpoint model-buffer inventory. Unknown workspace and
    allocator/runtime reserves stay unknown; they never certify deployment.
    A supplied known workspace is a rank-local resident requirement, not a
    sum of nonconcurrent source requests or a virtual address-space extent.
    """
    if not isinstance(model, ModelConfig):
        raise TypeError("FP4 Flash capacity requires ModelConfig")
    v41 = (model.model_type == "deepseek_v41" and model.config_sha256 == DEEPSEEK_V41_FLASH_CONFIG_SHA256
           and not model.is_dspark_draft)
    v4 = (model.model_type == "deepseek_v4"
          and (model.model_id, model.num_hidden_layers, model.hidden_size, model.moe_intermediate_size, model.num_experts) in (
              ("deepseek-ai/DeepSeek-V4-Flash", 43, 4096, 2048, 256),
              ("deepseek-ai/DeepSeek-V4-Pro", 61, 7168, 3072, 384)))
    if (not (v4 or v41) or model.num_experts_per_tok != 6 or model.weight_dtype != "fp8"
            or model.expert_dtype != "fp4" or model.compute_dtype != "bf16"):
        raise NotImplementedError("all-matrix FP4 capacity requires supported V4 or V4.1 source geometry")
    if v41 and (gpu_count != 8 or fpga_cards != 16 or mtp_enabled):
        raise ValueError("V4.1 capacity requires the eight-GPU MTP-off scenario with sixteen FPGA cards when offloaded")
    if deployment not in ("tp8_ep8", "dp8_ep8", "dp8_fpga"):
        raise ValueError("FP4 Flash deployment must be tp8_ep8, dp8_ep8 or dp8_fpga")
    if type(fpga_cards) is not int or fpga_cards not in (16, 32):
        raise ValueError("FPGA cards must be 16 or 32 (two chips per card)")
    if deployment != "dp8_fpga" and fpga_cards != 16:
        raise ValueError("FPGA card override requires dp8_fpga")
    chip_count = fpga_cards * 2
    if type(gpu_count) is not int or gpu_count not in (8, 16):
        raise ValueError("GPU count must be 8 or 16")
    if gpu_count == 16 and deployment != "dp8_fpga":
        raise ValueError("16 GPUs require the FPGA direct-switch scenario")
    if type(microbatch_size) is not int or microbatch_size not in (32, 64, 128, 256):
        raise ValueError("invalid microbatch size")
    if gpu_count == 8 and microbatch_size != 128:
        raise ValueError("8-GPU compatibility scenario requires BS128")
    if type(mtp_enabled) is not bool:
        raise TypeError("MTP capacity flag must be boolean")
    if type(mtp_spec_tokens) is not int or not 1 <= mtp_spec_tokens <= 3:
        raise ValueError("MTP speculative tokens must be an integer in 1..3")
    if not mtp_enabled and mtp_spec_tokens != 1:
        raise ValueError("MTP speculative tokens require MTP capacity enabled")
    if mtp_enabled:
        if (model.model_id, model.num_hidden_layers, model.num_experts) != ("deepseek-ai/DeepSeek-V4-Pro", 61, 384):
            raise ValueError("MTP capacity requires the DeepSeek-V4 Pro geometry")
        if model.mtp_architecture != "deepseek_mtp" or model.num_mtp_layers != 1:
            raise ValueError("MTP capacity requires the single source NextN draft layer")
        if deployment != "dp8_fpga" or gpu_count != 16:
            raise ValueError("MTP capacity is restricted to the declared 16-GPU FPGA scenario")
        if model.num_hidden_layers + model.num_mtp_layers > len(model.compress_ratios):
            raise ValueError("MTP draft layer requires its declared compress-ratio slot")
        if model.kernel_compress_ratios[model.num_hidden_layers] != 1:
            raise NotImplementedError("MTP draft layer must map to the SWA-only kernel ratio-1 slot")
    if type(concurrency) is not int or concurrency not in tuple(microbatch_size * mb for mb in (1, 2, 3)):
        raise ValueError("concurrency must equal microbatch size times 1, 2 or 3")
    for name, value in (("hbm_capacity_bytes", hbm_capacity_bytes),
            ("initial_context_tokens", initial_context_tokens), ("decode_tokens", decode_tokens)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"FP4 Flash {name} must be a positive integer")
    end_context = initial_context_tokens + decode_tokens
    if end_context > model.max_position_embeddings:
        raise ValueError("FP4 Flash initial context plus decode tokens exceeds the model limit")
    if (known_workspace_bytes_per_rank is not None and
            (type(known_workspace_bytes_per_rank) is not int or known_workspace_bytes_per_rank < 0)):
        raise ValueError("known workspace must be a nonnegative resident byte requirement or None")

    tp = 8 if deployment == "tp8_ep8" else 1
    local_requests = concurrency if tp == 8 else concurrency // gpu_count
    parallelism = ParallelConfig(tensor_parallel_size=tp)
    entries, element_widths, shapes = _dsv4_non_routed_loader_inventory(
        model, parallelism, attention_backend="flashmla", v41_fp4_projection=v41)
    matrices, nonmatrices, removed_scales = [], [], []
    for path, original_bytes in entries.items():
        shape = shapes[path]
        if shape is None:
            raise ValueError("FP4 Flash inventory requires an explicit source shape for every parameter")
        if path.endswith(".weight_scale_inv"):
            removed_scales.append({"parameter": path, "original_shape": shape,
                "original_bytes_not_retained": original_bytes})
            continue
        is_matrix = (path.endswith(".weight") and len(shape) >= 2) or path.endswith("_fn")
        if is_matrix:
            groups_per_row = _require_divisible(shape[-1], 32, "FP4 matrix row width")
            rows = 1
            for extent in shape[:-1]:
                rows *= extent
            values = rows * shape[-1]
            scales = rows * groups_per_row
            matrices.append({"parameter": path, "shape": shape,
                "fp4_value_elements": values, "fp4_value_bytes": values // 2,
                "uint8_group32_scale_bytes": scales, "total_bytes": values // 2 + scales})
        else:
            # APE is a positional addend and tid2eid is an integer routing
            # table; their two dimensions do not make them matrix operands.
            if len(shape) >= 2 and not path.endswith((
                    ".ape", ".gate.tid2eid", ".engram.q_weight", ".engram.k_weight")):
                raise ValueError(f"unclassified nonmatrix Flash parameter: {path}")
            nonmatrices.append({"parameter": path, "shape": shape,
                "source_element_bytes": element_widths[path], "resident_bytes": original_bytes})
    non_routed_values = sum(row["fp4_value_bytes"] for row in matrices)
    non_routed_scales = sum(row["uint8_group32_scale_bytes"] for row in matrices)
    nonmatrix_bytes = sum(row["resident_bytes"] for row in nonmatrices)
    if v41:
        global_routed_values, global_routed_scales = dsv41_routed_weight_bytes(model)
    else:
        routed = dsv4_routed_loader_payload_bytes(model, ParallelConfig(tensor_parallel_size=1))
        global_routed_values = model.num_hidden_layers * (
            routed["w13_packed_bytes_per_layer"] + routed["w2_packed_bytes_per_layer"])
        global_routed_scales = model.num_hidden_layers * (
            routed["w13_ue8m0_bytes_per_layer"] + routed["w2_ue8m0_bytes_per_layer"])
    mtp_draft = None
    if mtp_enabled:
        # The appended source NextN draft layer owns one routed expert set on
        # the same FPGA EP64 placement; the non-routed draft inventory (all
        # matrices packed FP4 + group32 scales) stays DP-replicated on GPUs,
        # with the shared target embedding/lm-head reused per the source MTP
        # branch. The draft layer's KV uses the SWA-only ratio-1 lifecycle.
        draft_routed_values = routed["w13_packed_bytes_per_layer"] + routed["w2_packed_bytes_per_layer"]
        draft_routed_scales = routed["w13_ue8m0_bytes_per_layer"] + routed["w2_ue8m0_bytes_per_layer"]
        global_routed_values += draft_routed_values
        global_routed_scales += draft_routed_scales

        def mtp_linear_fp4_bytes(outputs: int, inputs: int) -> dict:
            values_bytes = outputs * inputs // 2
            scale_bytes = outputs * (inputs // 32)
            return {"values": values_bytes, "scales": scale_bytes,
                "total": values_bytes + scale_bytes}

        # Source NextN draft layer inventory per the pinned V4 nvidia source
        # (mtp.py:96-140 keeps e_proj/h_proj separate; attention.py:243-284
        # builds fused_wqa_wkv with input hidden_size, outputs q_lora_rank +
        # head_dim and a separate wq_b; model.py:1167-1209 gives the decoder
        # layer exactly two hc sets (hc_attn_fn/base/scale and
        # hc_ffn_fn/base/scale) plus attn_norm/ffn_norm; SharedHead owns one
        # norm; the MoE gate owns e_score_correction_bias):
        #   eh pair: h_proj and e_proj, each h x h;
        #   fused_wqa_wkv: (q_lora_rank + head_dim) x h;
        #   wq_b: heads * head_dim x q_lora_rank;
        #   wo_a: o_groups * o_lora_rank x (heads / o_groups) * head_dim;
        #   wo_b: h x o_groups * o_lora_rank;
        #   shared_mlp up/down, router gate.
        # All matrices packed FP4 with group32 E8M0 scales, charged once.
        # Small fp32/fp16 parameters (norms, sink, hc fn/base/scale, gate
        # bias) stay at their source dtype and are charged individually.
        draft_matrices = {}
        draft_matrices["h_proj"] = mtp_linear_fp4_bytes(model.hidden_size, model.hidden_size)
        draft_matrices["e_proj"] = mtp_linear_fp4_bytes(model.hidden_size, model.hidden_size)
        draft_matrices["fused_wqa_wkv"] = mtp_linear_fp4_bytes(
            model.q_lora_rank + model.head_dim, model.hidden_size)
        draft_matrices["wq_b"] = mtp_linear_fp4_bytes(
            model.num_attention_heads * model.head_dim, model.q_lora_rank)
        heads_per_group = model.num_attention_heads // model.o_groups
        draft_matrices["wo_a"] = mtp_linear_fp4_bytes(
            model.o_groups * model.o_lora_rank, heads_per_group * model.head_dim)
        draft_matrices["wo_b"] = mtp_linear_fp4_bytes(model.hidden_size,
            model.o_groups * model.o_lora_rank)
        draft_matrices["shared_mlp_up"] = mtp_linear_fp4_bytes(
            2 * model.moe_intermediate_size, model.hidden_size)
        draft_matrices["shared_mlp_down"] = mtp_linear_fp4_bytes(
            model.hidden_size, model.moe_intermediate_size)
        draft_matrices["router"] = mtp_linear_fp4_bytes(model.num_experts, model.hidden_size)
        draft_matrix_shapes = {
            "h_proj": (model.hidden_size, model.hidden_size),
            "e_proj": (model.hidden_size, model.hidden_size),
            "fused_wqa_wkv": (model.q_lora_rank + model.head_dim, model.hidden_size),
            "wq_b": (model.num_attention_heads * model.head_dim, model.q_lora_rank),
            "wo_a": (model.o_groups * model.o_lora_rank, heads_per_group * model.head_dim),
            "wo_b": (model.hidden_size, model.o_groups * model.o_lora_rank),
            "shared_mlp_up": (2 * model.moe_intermediate_size, model.hidden_size),
            "shared_mlp_down": (model.hidden_size, model.moe_intermediate_size),
            "router": (model.num_experts, model.hidden_size)}
        draft_fp4_values = sum(v["values"] for v in draft_matrices.values())
        draft_fp4_scales = sum(v["scales"] for v in draft_matrices.values())
        matrices = list(matrices)
        for path, entry in draft_matrices.items():
            matrices.append({"parameter": f"model.layers.61.mtp.{path}", "shape": draft_matrix_shapes[path],
                "fp4_value_elements": entry["values"] * 2, "fp4_value_bytes": entry["values"],
                "uint8_group32_scale_bytes": entry["scales"], "total_bytes": entry["total"]})
        non_routed_values += draft_fp4_values
        non_routed_scales += draft_fp4_scales
        # Nonmatrix fp32/fp16 parameters: the draft layer's attn_norm /
        # ffn_norm / q_norm / kv_norm / enorm / hnorm, SharedHead.norm,
        # the attn_sink, both hc fn/base/scale sets, and the gate's
        # e_score_correction_bias. Charged once at source dtype.
        mix = (2 + model.hc_mult) * model.hc_mult
        draft_nonmatrix_entries = []
        def draft_add(path, elements, element_bytes, shape):
            draft_nonmatrix_entries.append({"parameter": f"model.layers.61.mtp.{path}",
                "shape": shape, "source_element_bytes": element_bytes,
                "resident_bytes": elements * element_bytes})
        draft_add("attn_norm.weight", model.hidden_size, 2, (model.hidden_size,))
        draft_add("ffn_norm.weight", model.hidden_size, 2, (model.hidden_size,))
        draft_add("q_norm.weight", model.q_lora_rank, 2, (model.q_lora_rank,))
        draft_add("kv_norm.weight", model.head_dim, 2, (model.head_dim,))
        draft_add("enorm.weight", model.hidden_size, 2, (model.hidden_size,))
        draft_add("hnorm.weight", model.hidden_size, 2, (model.hidden_size,))
        draft_add("shared_head.norm.weight", model.hidden_size, 2, (model.hidden_size,))
        draft_add("attn.attn_sink", 64 if model.num_attention_heads <= 64 else 128, 4,
            (64 if model.num_attention_heads <= 64 else 128,))
        draft_add("hc_head_fn", model.hc_mult * model.hc_mult * model.hidden_size, 4,
            (model.hc_mult, model.hc_mult * model.hidden_size))
        draft_add("hc_head_base", model.hc_mult, 4, (model.hc_mult,))
        draft_add("hc_head_scale", 1, 4, (1,))
        for branch in ("attn", "ffn"):
            draft_add(f"hc_{branch}_fn", mix * model.hc_mult * model.hidden_size, 4,
                (mix, model.hc_mult * model.hidden_size))
            draft_add(f"hc_{branch}_base", mix, 4, (mix,))
            draft_add(f"hc_{branch}_scale", 3, 4, (3,))
        draft_add("ffn.gate.e_score_correction_bias", model.num_experts, 4, (model.num_experts,))
        draft_norm_bytes = sum(e["resident_bytes"] for e in draft_nonmatrix_entries)
        nonmatrix_bytes += draft_norm_bytes
        nonmatrices = list(nonmatrices) + draft_nonmatrix_entries
        mtp_draft = {"layer_index": model.num_hidden_layers, "routed_fp4_value_bytes": draft_routed_values,
            "routed_group32_scale_bytes": draft_routed_scales,
            "non_routed_fp4_value_bytes": draft_fp4_values, "non_routed_group32_scale_bytes": draft_fp4_scales,
            "nonmatrix_bytes": draft_norm_bytes, "shared_target_vocabulary": True,
            "kv_cache_slot": "swa_window_cache_ratio1"}
    offload = deployment == "dp8_fpga"
    routed_values = 0 if offload else _require_divisible(global_routed_values, 8, "EP8 FP4 values")
    routed_scales = 0 if offload else _require_divisible(global_routed_scales, 8, "EP8 group32 scales")
    values, scales = non_routed_values + routed_values, non_routed_scales + routed_scales
    parameters = values + scales + nonmatrix_bytes
    # MTP rectangular verify runs up to (1 + k) * local_requests physical rows
    # through the same topk selection path; the shared buffer must cover
    # verify_rows, not the single-row local_requests budget.
    topk_rows = local_requests
    if mtp_enabled:
        topk_rows = min(local_requests * (1 + mtp_spec_tokens), microbatch_size * (1 + mtp_spec_tokens))
    buffers = (_dsv41_fp4_buffer_inventory(model, tp, topk_rows) if v41
               else dsv4_model_buffer_bytes(model, parallelism, max_batched_tokens=topk_rows))
    if mtp_enabled:
        verify_rows = topk_rows
        buffers["mtp.draft_fused_eh_buffer"] = verify_rows * 2 * model.hidden_size * model.dtype_bytes
        buffers["mtp.verify_positions_int64"] = verify_rows * 8
        buffers["mtp.draft_positions_int64"] = verify_rows * 8
        # The draft layer owns its own SWA rope cache: dsv4_model_buffer_bytes
        # only budgets the compressed-rope slot, so the ratio-1 draft rope is
        # charged here explicitly instead of relying on unpriced sharing.
        buffers["mtp.draft_swa_rope_fp32"] = model.max_position_embeddings * model.qk_rope_head_dim * 4
        # Known target-owned MTP hidden buffer: the last-stage target model
        # allocates one (max_num_batched_tokens, hc_mult * hidden) bf16
        # buffer when speculative decoding is active. It is a declared
        # persistent buffer, not an unknown workspace.
        buffers["model._mtp_hidden_buffer"] = verify_rows * model.hc_mult * model.hidden_size * model.dtype_bytes
        # Draft activations beyond the fused eh buffer, the positions
        # arrays, and the declared MTP hidden buffer stay unknown runtime
        # workspace.
    persistent_bytes = sum(buffers.values())
    fixed_bytes = parameters + persistent_bytes
    if known_workspace_bytes_per_rank is not None:
        fixed_bytes += known_workspace_bytes_per_rank
    groups = _dsv41_fp4_cache_groups(model) if v41 else model.dsv4_scheduler_cache_groups(16)

    def cache_pages(tokens):
        pages = []
        for group in groups:
            retained = tokens if group.window_tokens is None else min(tokens, group.window_tokens)
            blocks = -(-retained // group.block_tokens)
            pages.append({"kind": group.kind, "lifecycle": group.lifecycle,
                "retained_tokens_per_request": retained, "block_tokens": group.block_tokens,
                "blocks_per_request_per_layer": blocks, "page_bytes": group.page_bytes,
                "layer_indices": group.layer_indices,
                "resident_bytes_per_request": blocks * group.page_bytes * len(group.layer_indices)})
        return tuple(pages)

    def page_bytes(tokens):
        return sum(row["resident_bytes_per_request"] for row in cache_pages(tokens))

    pages = cache_pages(end_context)
    pages_per_request = sum(row["resident_bytes_per_request"] for row in pages)
    rank_kv = local_requests * pages_per_request
    mtp_draft_kv_bytes = 0
    if mtp_enabled:
        # The draft layer's SWA-only ratio-1 slot retains one sliding-window
        # state per request; the per-request cap keeps the page count flat
        # once the window is full.
        draft_group = next(g for g in groups if g.kind == "swa_window_cache")
        draft_blocks = -(-min(end_context, draft_group.window_tokens) // draft_group.block_tokens)
        mtp_draft_kv_bytes = draft_blocks * draft_group.page_bytes
        rank_kv += local_requests * mtp_draft_kv_bytes
    known_bytes = fixed_bytes + rank_kv
    ranks = []
    for rank in range(gpu_count):
        ranks.append({"rank": rank, "gpu_server_index": rank // 8,
            "nic_id": f"gpu-nic:{rank // 2}" if offload else None, "local_requests": local_requests,
            "local_request_ids": (tuple(range(concurrency)) if tp == 8 else
                tuple(range(rank, concurrency, gpu_count))),
            "routed_experts_on_gpu": (() if offload else linear_expert_partition(model.num_experts, 8, rank)),
            "routed_intermediate_per_owned_expert": model.moe_intermediate_size,
            "fp4_matrix_value_bytes": values, "matrix_group32_uint8_scale_bytes": scales,
            "nonmatrix_parameter_bytes": nonmatrix_bytes, "weight_payload_bytes": parameters,
            "known_model_persistent_buffer_bytes": persistent_bytes,
            "kv_page_budget_bytes": rank_kv, "known_workspace_bytes": known_workspace_bytes_per_rank,
            "known_residency_inventory_bytes": known_bytes,
            "headroom_before_unknown_reserve_bytes": hbm_capacity_bytes - known_bytes,
            "mtp_draft_kv_page_budget_bytes": (local_requests * mtp_draft_kv_bytes if mtp_enabled else 0),
            "unknown_workspace_bytes": None,
            "unknown_additional_native_workspace_bytes": None,
            "unknown_allocator_runtime_reserve_bytes": None})
    chips = []
    if offload:
        chip_values = _require_divisible(global_routed_values, chip_count, "FPGA EP FP4 values")
        chip_scales = _require_divisible(global_routed_scales, chip_count, "FPGA EP group32 scales")
        for chip in range(chip_count):
            chips.append({"chip_rank": chip, "physical_rank": gpu_count + chip,
                "card_index": chip // 2, "fpga_server_index": chip // 16,
                "chip_index_on_card": chip % 2,
                "hbm_capacity_bytes": 32000000000, "ddr_capacity_bytes": 16000000000,
                "owned_experts": linear_expert_partition(model.num_experts, chip_count, chip),
                "intermediate_per_owned_expert": model.moe_intermediate_size,
                "fp4_matrix_value_bytes": chip_values, "matrix_group32_uint8_scale_bytes": chip_scales,
                "known_routed_weight_residency_bytes": chip_values + chip_scales,
                "unknown_hbm_workspace_bytes": None, "unknown_ddr_staging_bytes": None,
                "unknown_runtime_reserve_bytes": None, "gpu_kv_stays_on_gpu": True})
    engram = None
    fpga_rejected = any(chip["known_routed_weight_residency_bytes"] > chip["hbm_capacity_bytes"] for chip in chips)
    if v41:
        source = model.v41_semantics
        record_size = source.engram_head_dim + _require_divisible(source.engram_head_dim, 32, "Engram FP8 row width")
        table_bytes = tuple(rows * record_size for rows in source.engram_num_embeddings)
        host_table_bytes_by_rank = (0,) * gpu_count
        total_host_placement_bytes = 0
        if offload:
            for chip in chips:
                rank = chip["chip_rank"]
                # Modulo row sharding assigns exactly this many records to
                # rank, even when a table row count does not divide by 32.
                rows = tuple((total + chip_count - 1 - rank) // chip_count
                             for total in source.engram_num_embeddings)
                table_residency = sum(rows) * record_size
                hbm_residency = chip["known_routed_weight_residency_bytes"] + table_residency
                chip.update(engram_table_rows=rows, engram_table_bytes=table_residency,
                            known_hbm_residency_bytes=hbm_residency,
                            headroom_before_unknown_hbm_reserve_bytes=chip["hbm_capacity_bytes"] - hbm_residency)
            fpga_rejected = any(chip["known_hbm_residency_bytes"] > chip["hbm_capacity_bytes"] for chip in chips)
        else:
            host_rows = v41_engram_host_rows_by_rank(model, tp)
            host_table_bytes_by_rank = tuple(sum(host_rows[rank % tp]) * record_size for rank in range(gpu_count))
            total_host_placement_bytes = sum(host_table_bytes_by_rank)
        for rank_inventory, table_residency in zip(ranks, host_table_bytes_by_rank, strict=True):
            rank_inventory["engram_host_table_bytes"] = table_residency
        engram = {
            "placement": "fpga_hbm_row_shards" if offload else ("host_tp_head_shards" if tp > 1 else "host_dp_replica_mappings"),
            "layer_indices": source.engram_layer_ids, "table_rows": source.engram_num_embeddings,
            "row_fp8_plus_group32_scale_bytes": record_size, "table_bytes": table_bytes,
            "host_table_bytes_by_gpu_rank": host_table_bytes_by_rank,
            "logical_host_table_bytes_if_all_rank_mappings_distinct": total_host_placement_bytes,
            "physical_host_table_bytes": 0 if offload else None,
            "host_capacity_bytes": None, "unknown_host_runtime_reserve_bytes": None,
        }
    # Conditional static upper bound: an infeasible fixed inventory has no
    # admissible initial context. Host capacity remains a separate condition.
    def total_bytes_for_context(context):
        total = fixed_bytes + local_requests * page_bytes(context + decode_tokens)
        if mtp_enabled:
            draft_blocks = -(-min(context + decode_tokens, draft_group.window_tokens) // draft_group.block_tokens)
            total += local_requests * draft_blocks * draft_group.page_bytes
        return total
    maximum = None
    if total_bytes_for_context(0) <= hbm_capacity_bytes and not (v41 and fpga_rejected):
        low, high = 0, model.max_position_embeddings - decode_tokens
        while low < high:
            middle = (low + high + 1) // 2
            if total_bytes_for_context(middle) <= hbm_capacity_bytes:
                low = middle
            else:
                high = middle - 1
        maximum = low
    raw = model.dsv4_cache_event_bytes(0, end_context)
    result = {"deployment": deployment, "gpu_count": gpu_count, "microbatch_size": microbatch_size, "concurrency": concurrency, "attention_tensor_parallel_size": tp,
        "initial_context_tokens": initial_context_tokens, "decode_tokens": decode_tokens,
        "end_context_tokens": end_context, "hbm_capacity_bytes_per_rank": hbm_capacity_bytes,
        "matrix_storage_scope": "user_declared_packed_fp4_values_and_uint8_group32_scales_no_fp8_weight_copy",
        "non_routed_matrix_parameters": tuple(matrices), "nonmatrix_parameters": tuple(nonmatrices),
        "old_fp8_scale_parameters_removed": tuple(removed_scales),
        "non_routed_fp4_value_bytes": non_routed_values, "non_routed_group32_scale_bytes": non_routed_scales,
        "global_routed_fp4_value_bytes": global_routed_values, "global_routed_group32_scale_bytes": global_routed_scales,
        "gpu_ranks": tuple(ranks), "fpga_chips": tuple(chips),
        "model_persistent_buffer_inventory": buffers,
        "persistent_scope": "existing_full_checkpoint_model_buffer_inventory_estimate_not_actual_peak",
        "cache_page_groups": pages, "cache_page_budget_bytes_per_request": pages_per_request,
        "cache_lifecycle_exact_fraction_bytes_per_request": (raw.numerator, raw.denominator),
        "mtp_enabled": mtp_enabled, "mtp_speculative_tokens_per_cycle": (1 if mtp_enabled else 0),
        "mtp_max_target_tokens_per_cycle": (2 if mtp_enabled else 1),
        "mtp_draft_inventory": mtp_draft,
        "known_workspace_bytes_per_rank": known_workspace_bytes_per_rank,
        "known_workspace_bound": known_workspace_bytes_per_rank is not None,
        "unknown_native_workspace_bytes_per_rank": None, "unknown_allocator_runtime_reserve_bytes_per_rank": None,
        "conditional_static_max_initial_context_tokens": maximum,
        "conditional_static_max_total_context_tokens": None if maximum is None else maximum + decode_tokens,
        "maximum_context_scope": "selected_static_inventory_and_pages_before_unknown_workspace_reserves",
        "capacity_rejection_basis": "selected_static_inventory_not_native_allocator_measurement",
        "parameters_and_kv_alone_exceed_capacity": parameters + rank_kv > hbm_capacity_bytes,
        "logical_arena_charged_as_resident": False, "native_cache_layout_equivalent": False,
        "normal_capacity_accepted": False, "native_provider_bound": False,
        "status": "capacity_rejected" if known_bytes > hbm_capacity_bytes or fpga_rejected else
            "known_inventory_fits_workspace_and_reserve_unbound"}
    if v41:
        result["engram_table_inventory"] = engram
        result["maximum_context_scope"] = "selected_static_gpu_inventory_and_v41_pages_conditional_on_host_placement_and_unknown_reserves"
    return result


def _attention_parameter_count(model: ModelConfig, tp_size: int) -> int:
    if model.attention_layout != "standard_gqa":
        raise NotImplementedError(
            "analytical model residency currently supports standard GQA; "
            f"got {model.attention_layout!r}")
    if model.attention_bias:
        raise NotImplementedError(
            "analytical model residency does not yet have a source-backed "
            "attention-bias placement contract")
    query_heads = _require_divisible(
        model.num_attention_heads, tp_size, "num_attention_heads")
    query_width = query_heads * model.head_dim
    kv_width = (
        model.kv_heads_per_tensor_parallel_rank(tp_size) * model.head_dim)
    projections = model.hidden_size * (2 * query_width + 2 * kv_width)
    qk_norm = 2 * model.head_dim if model.qk_norm else 0
    return projections + qk_norm


def _block_fp8_plan(model, parallelism, partition, deployed_plan=None):
    from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import build_parallel_plan
    if partition is None:
        ranges = pipeline_layer_ranges_for_model(model, parallelism.pipeline_parallel_size)
        partition = tuple(end - start for start, end in ranges)
    plan = build_parallel_plan(parallelism, num_layers=model.num_hidden_layers,
        num_experts=model.num_experts, pipeline_layer_partition=partition)
    if deployed_plan is not None:
        if (not isinstance(deployed_plan, ParallelPlan) or deployed_plan.config != plan.config
                or deployed_plan.num_layers != plan.num_layers
                or deployed_plan.rank_groups != plan.rank_groups or deployed_plan.num_experts != plan.num_experts
                or deployed_plan.layer_to_pipeline_stage != plan.layer_to_pipeline_stage
                or deployed_plan.expert_to_shard != plan.expert_to_shard):
            raise ValueError("FP8 residency requires the deployed tensor, pipeline and expert placement")
        return deployed_plan
    return plan


def _glm_fp8_local_shape(model, plan, rank):
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import mla_local_shape
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_glm_fp8_attention_model_scope
    parallelism = plan.config
    tp = parallelism.tensor_parallel_size
    if not is_glm_fp8_attention_model_scope(model, tp) or model.num_shared_experts != 1:
        raise NotImplementedError(f"GLM whole128 projections need integral attention shards and one shared expert, "
            f"TP={tp}, heads={model.num_attention_heads}, shared_experts={model.num_shared_experts}")
    local = mla_local_shape(model, plan, rank)
    local["routed_fp8_block"] = glm_fp8_expert_block(model, parallelism.expert_tensor_parallel_size)
    # Sequence-parallel MLPs keep the complete weights on each participant.
    # Only an actual tensor split must preserve the block boundaries.
    for role in ("shared", "dense"):
        intermediate = local[f"{role}_down_kn"][0]
        if intermediate % 128:
            degree = local[f"{role}_tensor_parallel_size"]
            raise NotImplementedError(f"GLM whole128 {role} intermediate={intermediate} on rank {rank} "
                f"at {role} TP={degree}")
    return local


def _add_block_fp8_linear(add, model, path, outputs, inputs, *, quantized=True):
    dtype = model.weight_dtype_for_module(path, "Linear") if quantized else "bf16"
    if dtype == "bf16":
        add(path + ".weight", outputs * inputs, 2)
    elif dtype == "fp8":
        add(path + ".weight", outputs * inputs, 1)
        add(path + ".weight_scale_inv", block_fp8_scale_bytes(outputs, inputs), 1)
    else:
        raise NotImplementedError(f"unsupported block-FP8 linear storage dtype: {dtype}")


def _add_block_fp8_stage_parameters(add, model, local, parallelism):
    h = model.hidden_size
    vocab = _require_divisible(padded_vocab_size(model.vocab_size),
        parallelism.tensor_parallel_size, "block-FP8 vocabulary")
    if local["pipeline_stage"] == 0:
        add("model.embed_tokens.weight", vocab * h, 2)
    if local["pipeline_stage"] == parallelism.pipeline_parallel_size - 1:
        _add_block_fp8_linear(add, model, "lm_head", vocab, h)
        add("model.norm.weight", h, 2)
    return vocab


def _add_block_fp8_mla_parameters(add, model, local, layer, *, include_mla_absorption):
    h = model.hidden_size
    heads = local["query_heads"]
    prefix = f"model.layers.{layer}"
    attn = prefix + ".self_attn"
    _add_block_fp8_linear(add, model, attn + ".fused_qkv_a_proj",
        model.q_lora_rank + model.kv_lora_rank + model.qk_rope_head_dim, h)
    _add_block_fp8_linear(add, model, attn + ".q_b_proj", heads * model.head_dim, model.q_lora_rank)
    _add_block_fp8_linear(add, model, attn + ".kv_b_proj",
        heads * (model.qk_nope_head_dim + model.v_head_dim), model.kv_lora_rank)
    _add_block_fp8_linear(add, model, attn + ".o_proj", h, heads * model.v_head_dim)
    for name, width in (("q_a_layernorm", model.q_lora_rank),
                        ("kv_a_layernorm", model.kv_lora_rank)):
        add(attn + "." + name + ".weight", width, 2)
    for name in ("input_layernorm", "post_attention_layernorm"):
        add(prefix + "." + name + ".weight", h, 2)
    if include_mla_absorption:
        if model.weight_dtype_for_module(attn + ".kv_b_proj", "Linear") != "fp8":
            raise NotImplementedError("block-FP8 MLA absorption requires retained FP8 kv_b_proj")
        add(attn + ".W_UK_T", heads * model.qk_nope_head_dim * model.kv_lora_rank, 2)
        add(attn + ".W_UV", heads * model.kv_lora_rank * model.v_head_dim, 2)


def _add_block_fp8_mlp_parameters(add, model, local, layer, *, is_moe):
    h = model.hidden_size
    prefix = f"model.layers.{layer}.mlp"
    if is_moe:
        experts = len(local["expert_ids"])
        intermediate = local["down_kn"][0]
        routed = prefix + ".experts"
        if any(model.weight_dtype_for_module(routed + ".0." + name, "Linear") != "fp8"
               for name in ("gate_proj", "up_proj", "down_proj")):
            raise NotImplementedError("block-FP8 payload requires FP8 routed experts")
        block = local["routed_fp8_block"] if model.model_type == "glm_moe_dsa" else 128
        weights = ExpertWeights.block_fp8(experts, h, intermediate, block)
        add(routed + ".w13_weight", weights.gate_up, 1)
        add(routed + ".w2_weight", weights.down, 1)
        add(routed + ".w13_weight_scale_inv", weights.gate_up_scales, 1)
        add(routed + ".w2_weight_scale_inv", weights.down_scales, 1)
        _add_block_fp8_linear(add, model, prefix + ".gate", model.num_experts, h, quantized=False)
        add(prefix + ".gate.e_score_correction_bias", model.num_experts, 4)
        shared = local["shared_down_kn"][0]
        _add_block_fp8_linear(add, model, prefix + ".shared_experts.gate_up_proj", 2 * shared, h)
        _add_block_fp8_linear(add, model, prefix + ".shared_experts.down_proj", h, shared)
    else:
        dense = local["dense_down_kn"][0]
        _add_block_fp8_linear(add, model, prefix + ".gate_up_proj", 2 * dense, h)
        _add_block_fp8_linear(add, model, prefix + ".down_proj", h, dense)


def glm_block_fp8_loader_payload_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    include_mla_absorption: bool,
    logical_rank: int | None = None,
    pipeline_layer_partition: tuple[int, ...] | None = None,
    include_mtp: bool = False,
) -> dict[str, int]:
    """GLM block-FP8 payload under explicit source placement, not normal KV.

    Fp8LinearMethod/create_fp8_scale_parameter and Fp8MoEMethod.create_weights
    define FP8 values and FP32 scales. RoutedExperts.weight_loader repeats
    each checkpoint scale along both axes before slicing. Exact BF16 exclusions
    and quant_config=None modules remain separate parameters. The plan
    assigns expert IDs and each owner's intermediate tensor slices separately.

    include_mla_absorption declares the DCP1 CUDA MLA post-load
    branch: retain original FP8 kv_b_proj and add the disjoint BF16 W_UK_T
    and W_UV views of its dequantized storage once. No extra dequant tensor
    is charged on top of these views. Other backend conversions, persistent
    buffers, workspace/reserves and actual loader/provider binding are
    excluded. An explicit logical_rank projects the existing exact TP/DP/EP/PP
    source domain; omitting it preserves the legacy PP1-only API. Optional
    MTP owns one appended layer on the last stage, with an independent PP>1
    embedding and a target-aliased head. Repeated draft calls do not multiply
    resident weights. This inventory is not allocator-ready residency.
    """
    if not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("GLM FP8 payload requires ModelConfig and ParallelConfig")
    if not isinstance(include_mla_absorption, bool):
        raise TypeError("include_mla_absorption must be boolean")
    if type(include_mtp) is not bool:
        raise TypeError("GLM payload include_mtp must be boolean")
    if (model.config_sha256 not in GLM_BLOCK_FP8_CONFIG_SHA256S
            or model.model_type != "glm_moe_dsa" or model.weight_dtype != "fp8"
            or model.compute_dtype != "bf16" or model.tie_word_embeddings
            or model.quantized_weight_targets != ("Linear",)):
        raise NotImplementedError("GLM FP8 payload requires the exact official GLM-5.2-FP8/GLM-5.3 config")
    if logical_rank is None:
        if not parallelism.is_rank_local or parallelism.pipeline_parallel_size != 1:
            raise NotImplementedError("GLM FP8 payload requires PP=DP=CP=SP=1 or an explicit logical_rank")
        logical_rank = 0
    if type(logical_rank) is not int or not 0 <= logical_rank < parallelism.worker_count:
        raise ValueError("GLM payload logical rank is outside its worker pool")
    # Decode key intervals partition KV reads, not checkpoint tensors.
    if parallelism.context_parallel_size != 1 and include_mtp:
        raise NotImplementedError("GLM whole128 PCP absorption requires MTP-off")
    if include_mtp and (model.mtp_architecture != "glm_moe_dsa_mtp" or model.num_mtp_layers != 1):
        raise NotImplementedError("GLM payload requires one source-defined appended MTP layer")
    plan = _block_fp8_plan(model, parallelism, pipeline_layer_partition)
    local = _glm_fp8_local_shape(model, plan, logical_rank)
    h = model.hidden_size
    entries: dict[str, int] = {}

    def add(path: str, elements: int, element_bytes: int) -> None:
        if path in entries:
            raise ValueError(f"duplicate GLM FP8 payload parameter: {path}")
        entries[path] = elements * element_bytes

    def linear(path: str, outputs: int, inputs: int, *, quantized: bool = True) -> None:
        _add_block_fp8_linear(add, model, path, outputs, inputs, quantized=quantized)

    vocab = _add_block_fp8_stage_parameters(add, model, local, parallelism)
    last_stage = local["pipeline_stage"] == parallelism.pipeline_parallel_size - 1
    draft = include_mtp and last_stage
    layers = local["layers"] + ((model.num_hidden_layers,) if draft else ())
    for layer in layers:
        is_draft = layer == model.num_hidden_layers
        prefix = f"model.layers.{layer}"
        attn = prefix + ".self_attn"
        _add_block_fp8_mla_parameters(add, model, local, layer,
            include_mla_absorption=include_mla_absorption)
        indexer_type = "full" if is_draft else model.indexer_types[layer]
        if indexer_type == "full":
            indexer = attn + ".indexer"
            linear(indexer + ".wq_b", model.index_n_heads * model.index_head_dim, model.q_lora_rank)
            linear(indexer + ".wk_weights_proj", model.index_head_dim + model.index_n_heads, h, quantized=False)
            add(indexer + ".k_norm.weight", model.index_head_dim, 4)
            add(indexer + ".k_norm.bias", model.index_head_dim, 4)
        elif indexer_type != "shared":
            raise ValueError("GLM FP8 payload requires full/shared source indexer types")
        _add_block_fp8_mlp_parameters(add, model, local, layer,
            is_moe=model.mtp_layer_uses_moe(0) if is_draft else model.layer_uses_moe(layer))
    if draft:
        prefix = f"model.layers.{model.num_hidden_layers}"
        # nn.Linear constructs eh_proj without quant_config. The head is
        # replaced by the last-stage target head; PP>1 retains its own embed.
        add(prefix + ".eh_proj.weight", h * 2 * h, 2)
        for name in ("enorm", "hnorm", "shared_head.norm"):
            add(prefix + "." + name + ".weight", h, 2)
        if parallelism.pipeline_parallel_size > 1:
            add("draft.model.embed_tokens.weight", vocab * h, 2)
    return entries


def glm_block_fp8_postload_parameter_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    hardware_id: str,
    linear_backend: str,
    routed_backend: str,
    include_mla_absorption: bool,
    logical_rank: int | None = None,
    pipeline_layer_partition: tuple[int, ...] | None = None,
    include_mtp: bool = False,
) -> dict[str, int]:
    """Registered payload under an explicit SM90 block-FP8 source profile.

    vLLM's CUDA block processing leaves E4M3 weights/FP32 scales in their
    registered shapes. DeepGEMM's pinned SM90 (128,128) SFB branch checks and
    returns the same scale tensor, including its FP32 dtype; it neither
    broadcasts scales to full rows nor packs them as SM100 INT UE8M0. Optional
    value requantization is in-place. DeepGEMM MoE uses the same conversion.
    Triton retains the loader's refined scales on both axes.
    Parameter replacement and ordinary MLA views follow the loader inventory.
    This does not count kernel state/workspaces, peak temporaries, driver or
    allocator reserves, and does not establish actual provider selection.
    """
    # vLLM 0.30 prepare_fp8_moe_layer_for_fi swaps gate/up for CUTLASS.
    # It pads only non-block weights and reserves scale expansion for TRT-LLM.
    # Thus this branch retains the same FP8 payload and FP32 scale count.
    # convert_to_fp8_moe_kernel_format returns Triton weights and scales unchanged.
    backend = glm_fp8_routed_backend(model, parallelism)
    if (not HWSpec.source_contract_supported("vllm_0_30_sm90_block_fp8_storage", hardware_id)
            or linear_backend != "deep_gemm"):
        raise NotImplementedError("GLM post-load payload requires the explicit SM90 DeepGEMM linear profile")
    if backend == "triton" and routed_backend != backend:
        raise NotImplementedError(f"GLM {routed_backend} needs whole128 scales; refined FP8 experts require Triton")
    if routed_backend not in ("deep_gemm", backend):
        raise NotImplementedError("GLM post-load payload requires the explicit SM90 routed backend")
    # The owner validates exact config, block geometry, TP/EP and dtype here.
    # No storage delta is introduced by this source branch; do not charge
    # both old and replacement Parameter wrappers for their shared payload.
    return glm_block_fp8_loader_payload_bytes(
        model, parallelism, include_mla_absorption=include_mla_absorption, logical_rank=logical_rank,
        pipeline_layer_partition=pipeline_layer_partition, include_mtp=include_mtp)


def _deepseek_v3_block_fp8_source_version(model, source_version):
    if source_version is not None:
        return source_version
    semantics = model.target_semantics
    if semantics is not None and semantics.workload_contract == "deepseek_v3_vllm_0_27_1_logical_v1":
        return "vllm_0_27_1"
    raise NotImplementedError("V3 post-load residency requires an explicit source version")


def deepseek_v3_block_fp8_postload_parameter_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    hardware_id: str | None,
    source_version: str | None,
    logical_rank: int,
    pipeline_layer_partition: tuple[int, ...] | None = None,
    parallel_plan: ParallelPlan | None = None,
) -> dict[str, int]:
    """Rank-local V3 FP8 parameters and MLA absorption views for 0.27.1.

    The checkpoint's 128x128 E4M3 blocks retain one FP32 inverse scale per
    block. The 0.27.1 MLA program also owns the disjoint BF16 W_UK_T/W_UV
    views materialized from kv_b_proj; the original FP8 projection and scales
    remain resident. The router stays BF16 as declared by the model source,
    rather than inheriting the legacy element-only approximation.
    Expert IDs and intermediate shards come from the deployed parallel plan.
    Workspace, conversion peaks, runtime reserves and KV are separate.
    """
    if not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("V3 FP8 residency requires ModelConfig and ParallelConfig")
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_deepseek_v3_parallel_model_scope
    source_version = _deepseek_v3_block_fp8_source_version(model, source_version)
    if (source_version != "vllm_0_27_1"
            or not is_deepseek_v3_parallel_model_scope(
                model, parallelism.tensor_parallel_size, parallelism.pipeline_parallel_size,
                expert_parallel=parallelism.enable_expert_parallel)
            or model.tie_word_embeddings):
        raise NotImplementedError(
            "V3 post-load residency requires registered 0.27.1 block-FP8 MLA source geometry")
    if type(logical_rank) is not int or not 0 <= logical_rank < parallelism.worker_count:
        raise ValueError("V3 FP8 logical rank is outside its worker pool")
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import mla_local_shape
    plan = _block_fp8_plan(model, parallelism, pipeline_layer_partition, parallel_plan)
    local = mla_local_shape(model, plan, logical_rank)
    entries: dict[str, int] = {}

    def add(path: str, elements: int, element_bytes: int) -> None:
        if path in entries:
            raise ValueError(f"duplicate V3 FP8 residency parameter: {path}")
        entries[path] = elements * element_bytes

    _add_block_fp8_stage_parameters(add, model, local, parallelism)
    for layer in local["layers"]:
        _add_block_fp8_mla_parameters(add, model, local, layer, include_mla_absorption=True)
        _add_block_fp8_mlp_parameters(add, model, local, layer, is_moe=model.layer_uses_moe(layer))
    return entries


def _glm_workspace_rank(parallelism, logical_rank):
    if logical_rank is None:
        if parallelism.independent_expert_axis and parallelism.enable_expert_parallel:
            raise ValueError("independent EP workspace requires an explicit logical rank")
        return 0
    if type(logical_rank) is not int or not 0 <= logical_rank < parallelism.worker_count:
        raise ValueError("GLM MoE workspace logical rank is outside its worker pool")
    return logical_rank


def glm_block_fp8_moe_workspace_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    hardware_id: str,
    tokens: int,
    logical_rank: int | None = None,
) -> dict[str, int]:
    """One cross-layer workspace request for the source-selected MoE branch.

    TritonOrDeepGemmExperts.workspace_shapes uses unpadded M*topk rows below
    the SM90 128-row DeepGEMM boundary and DeepGEMM's expert-padded rows at or
    above it. Both branches share workspace13 with the initial output view,
    allocate workspace2 simultaneously, and round each view to 256 bytes.
    The allocation is reused across layers rather than summed per layer.
    Independent EP bounds each rank by all assignments selecting its local
    experts; the rank's complete backbone output remains unchanged. Standalone
    apply output, dispatch and library scratch remain separate.
    """
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("GLM MoE workspace tokens must be a positive integer")
    if not HWSpec.source_contract_supported("vllm_0_30_sm90_block_fp8_storage", hardware_id):
        raise NotImplementedError("GLM MoE workspace requires explicit SM90 block-FP8 storage")
    rank = _glm_workspace_rank(parallelism, logical_rank)
    independent = parallelism.independent_expert_axis and parallelism.enable_expert_parallel
    local = _glm_fp8_local_shape(model, _block_fp8_plan(model, parallelism, None), rank)
    owners = len(local["expert_ids"]) if independent else model.num_experts
    backend = glm_fp8_routed_backend(model, parallelism)
    if owners and backend != "flashinfer_cutlass":
        glm_block_fp8_postload_parameter_bytes(model, parallelism, hardware_id=hardware_id,
            linear_backend="deep_gemm", routed_backend=backend, include_mla_absorption=False, logical_rank=rank)
        if parallelism.enable_expert_parallel and not independent:
            raise NotImplementedError("GLM Triton workspace requires EP-off or an independent expert axis")
    size = glm_workspace_bytes(backend, profile_expert_rows(model, parallelism, tokens),
        model.num_experts_per_tok, owners, model.hidden_size, local["down_kn"][0])
    return {"worker.shared_moe_workspace": size}


def glm_block_fp8_deepgemm_workspace_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    hardware_id: str,
    tokens: int,
    logical_rank: int | None = None,
) -> dict[str, int]:
    """One declared aligned DeepGEMM workspace request, not total peak."""
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("GLM DeepGEMM workspace tokens must be a positive integer")
    if tokens < 128:
        raise NotImplementedError(
            "GLM DeepGEMM workspace requires the aligned M>=128 source branch")
    if parallelism.enable_expert_parallel and not parallelism.independent_expert_axis:
        raise NotImplementedError("GLM DeepGEMM workspace requires EP-off or an independent expert axis")
    return glm_block_fp8_moe_workspace_bytes(
        model, parallelism, hardware_id=hardware_id, tokens=tokens, logical_rank=logical_rank)


def _glm_block_fp8_deepgemm_call_geometry(
    model: ModelConfig, parallelism: ParallelConfig, *, hardware_id: str, tokens: int,
    logical_rank: int | None = None,
) -> tuple[int, int, int]:
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("GLM DeepGEMM workspace tokens must be a positive integer")
    rank = _glm_workspace_rank(parallelism, logical_rank)
    # Reuse the exact source-config, dtype, TP/EP and hardware boundary.
    glm_block_fp8_postload_parameter_bytes(
        model, parallelism, hardware_id=hardware_id,
        linear_backend="deep_gemm", routed_backend="deep_gemm",
        include_mla_absorption=False, logical_rank=rank)
    independent = parallelism.independent_expert_axis and parallelism.enable_expert_parallel
    if parallelism.enable_expert_parallel and not independent:
        raise NotImplementedError("GLM DeepGEMM workspace requires EP-off or an independent expert axis")
    intermediate = _require_divisible(model.moe_intermediate_size, parallelism.expert_tensor_parallel_size,
                                      "routed intermediate")
    local_experts = (len(_glm_fp8_local_shape(model, _block_fp8_plan(model, parallelism, None), rank)["expert_ids"])
                     if independent else model.num_experts)
    padded = deepgemm_padded_rows(tokens, model.num_experts_per_tok, local_experts, model.hidden_size, intermediate)
    return padded, intermediate, model.hidden_size


def glm_block_fp8_deepgemm_call_allocation_bytes(
    model: ModelConfig, parallelism: ParallelConfig, *, hardware_id: str, tokens: int,
    logical_rank: int | None = None,
) -> dict[str, int]:
    """Unique tensor allocations outside the shared workspace for one call.

    Same explicit SM90 EP-off or independent-EP, unchunked BF16/SILU FP8-block
    source scenario as glm_block_fp8_deepgemm_workspace_bytes: no expert metadata, no LoRA,
    router weight on output, ordinary FP32 (not UE8M0) scales. Modular apply
    allocates output independently and uses that as the final output alias.
    Prepare quantizes input; deepgemm_moe_permute allocates scales and INT32
    metadata; fused SiLU/mul/quant allocates only its FP32 scales because its
    FP8 output is a workspace13 view. All MM results also reuse workspace.

    Each value is one object's payload, not an allocation count times layers.
    The sum is a conservative call allocation envelope, not a simultaneous
    live peak: permutation-local count/start buffers can die before activation
    scales exist. Caller inputs/routing outputs, shared experts, library state
    or scratch, allocator overhead and whole-worker reserves are excluded.
    No device/provider execution or normal-capacity acceptance is implied.
    """
    padded, intermediate, k = _glm_block_fp8_deepgemm_call_geometry(
        model, parallelism, hardware_id=hardware_id, tokens=tokens, logical_rank=logical_rank)
    if not padded:
        return {name: 0 for name in (
            "moe.call.output", "moe.prepare.quantized_input", "moe.prepare.input_scales",
            "moe.permute.expert_start_loc", "moe.permute.input_scales", "moe.permute.expert_ids",
            "moe.permute.inv_perm", "moe.permute.expert_num_tokens", "moe.activation.output_scales")}
    return {
        "moe.call.output": tokens * k * 2,
        "moe.prepare.quantized_input": tokens * k,
        "moe.prepare.input_scales": tokens * (k // 128) * 4,
        "moe.permute.expert_start_loc": model.num_experts * 4,
        "moe.permute.input_scales": padded * (k // 128) * 4,
        "moe.permute.expert_ids": padded * 4,
        "moe.permute.inv_perm": tokens * model.num_experts_per_tok * 4,
        "moe.permute.expert_num_tokens": model.num_experts * 4,
        "moe.activation.output_scales": padded * (intermediate // 128) * 4,
    }


def glm_block_fp8_constructor_buffer_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    max_batched_tokens: int,
    max_requests: int,
    logical_rank: int | None = None,
    pipeline_layer_partition: tuple[int, ...] | None = None,
    include_mtp: bool = False,
    num_speculative_tokens: int = 0,
) -> dict[str, int]:
    """Persistent source tensor payload outside registered GLM-5.3 parameters.

    Ordinary CUDA SparseMLACommonImpl/CP1, eager and no HiSparse; model construction
    runs in the loader's BF16 default-dtype context. Counts one shared logical
    top-k object, separate physical/count/request objects per index group, and
    one shared default-RoPE cache. Streams/events, runtime allocator overhead,
    With explicit rank placement, target groups follow the actual PP slice.
    Sequential MTP adds one final-stage index group. Its active top-k alias
    uses the target buffer, but the original constructor tensor stays retained
    by the non-Module index group/backend; count that old backing separately.
    Equal target/draft RoPE keys share one cache. Streams/events, backend
    workspaces, post-load conversions and KV remain outside this scope.
    This is a constructor scenario, not observed residency or available-KV.
    Keys name unique logical object owners, not state_dict parameter paths.
    """
    if not isinstance(model, ModelConfig) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("GLM constructor buffers require ModelConfig and ParallelConfig")
    if (model.config_sha256 not in GLM_BLOCK_FP8_CONFIG_SHA256S
            or model.compute_dtype != "bf16" or model.target_semantics is None):
        raise NotImplementedError("GLM constructor buffers require the exact BF16-compute GLM block-FP8 config")
    if type(include_mtp) is not bool or type(num_speculative_tokens) is not int:
        raise TypeError("GLM constructor MTP state requires a boolean and integer depth")
    if num_speculative_tokens < 0 or include_mtp != (num_speculative_tokens > 0):
        raise ValueError("GLM constructor MTP requires an explicit positive depth exactly when enabled")
    for value in (max_batched_tokens, max_requests):
        if type(value) is not int or value <= 0:
            raise ValueError("GLM constructor buffer limits must be explicit positive integers")
    if max_requests > max_batched_tokens:
        raise ValueError("GLM constructor request limit cannot exceed the native batch-token limit")
    if logical_rank is None and (not parallelism.is_rank_local or parallelism.pipeline_parallel_size != 1):
        raise NotImplementedError("GLM constructor buffers require PP=DP=CP=SP=1 or an explicit logical_rank")
    if logical_rank is not None and (type(logical_rank) is not int or not 0 <= logical_rank < parallelism.worker_count):
        raise ValueError("GLM constructor logical rank is outside its worker pool")
    if include_mtp and (model.mtp_architecture != "glm_moe_dsa_mtp" or model.num_mtp_layers != 1):
        raise NotImplementedError("GLM constructor requires one appended MTP layer")
    plan = _block_fp8_plan(model, parallelism, pipeline_layer_partition)
    local = _glm_fp8_local_shape(model, plan, 0 if logical_rank is None else logical_rank)
    semantics = model.target_semantics
    if (semantics.rope_type != "default" or semantics.rope_layout != "interleaved"
            or semantics.indexer_rope_layout != semantics.rope_layout):
        raise NotImplementedError("GLM constructor buffers require identical default main/indexer RoPE cache keys")
    entries = {"model.topk_indices_buffer": max_batched_tokens * model.index_topk * 4}
    # get_sparse_mla_index_group_max_rows, sequential drafting branch.
    workspace_rows = min(max_batched_tokens, max_requests * (1 + num_speculative_tokens))
    owners = [("model", tuple(model.indexer_types[layer] for layer in local["layers"]))]
    if include_mtp and local["pipeline_stage"] == parallelism.pipeline_parallel_size - 1:
        owners.append(("draft", ("full",)))
        # The constructor retains one top-k backing per index group owner.
        # With index_share_for_mtp_iteration the appended MTP group's active
        # top-k aliases the retained backing; the kv_capacity merge subtracts
        # the portion already expressed by the startup profile's persistent
        # profile.mtp.topk tensor. This inventory keeps the complete entry.
        entries["draft.retained_constructor_topk_indices"] = max_batched_tokens * model.index_topk * 4
    for owner, kinds in owners:
        current_group = -1
        for indexer_type in kinds:
            if indexer_type not in ("full", "shared"):
                raise ValueError("GLM constructor buffers require full/shared indexer types")
            # A PP stage starting with a shared consumer still owns a group.
            if indexer_type == "full" or current_group == -1:
                current_group += 1
                prefix = f"{owner}.index_groups.{current_group}"
                entries[prefix + ".physical_topk_indices"] = (workspace_rows + 1) * model.index_topk * 4
                entries[prefix + ".valid_topk_counts"] = (workspace_rows + 1) * 4
                entries[prefix + ".request_ids"] = workspace_rows * 4
    # get_rope caches by dimension, max_position, style, parameters and dtype.
    # All layers and both main/indexer calls use the same key here. The cache
    # spans the HF maximum, not the shorter Scheduler max_model_len input.
    entries["model.shared_rotary.cos_sin_cache"] = model.max_position_embeddings * model.qk_rope_head_dim * 2
    return entries


def _linear_weight_bytes(
    model: ModelConfig,
    *,
    out_features: int,
    in_features: int,
    module_path: str,
    module_type: str = "Linear",
) -> int:
    """Return source-defined resident storage for one local linear shard."""

    for name, value in (
            ("out_features", out_features), ("in_features", in_features)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"target residency {name} must be positive")
    dtype = model.weight_dtype_for_module(module_path, module_type)
    parameters = out_features * in_features
    if dtype in ("bf16", "fp16"):
        return parameters * model.dtype_bytes
    if dtype == "fp8":
        return parameters
    if dtype == "int4":
        group_size = model.weight_group_size
        if in_features % group_size:
            raise NotImplementedError(
                "INT4 residency requires input features divisible by the "
                "weight group size")
        if parameters % 2:
            raise NotImplementedError(
                "INT4 residency requires an even packed parameter count")
        packed_weights = parameters // 2
        bf16_group_scales = out_features * (in_features // group_size) * 2
        return packed_weights + bf16_group_scales
    raise NotImplementedError(
        f"unsupported target resident weight dtype: {dtype!r}")


def _target_attention_weight_bytes(
    model: ModelConfig,
    tp_size: int,
    layer_index: int,
    indexer_type: str,
) -> int:
    """Pinned vLLM MLA/DSA attention weights resident on one TP rank."""

    local_heads = _require_divisible(
        model.num_attention_heads, tp_size, "num_attention_heads")
    prefix = f"model.layers.{layer_index}.self_attn"
    total = _linear_weight_bytes(
        model,
        out_features=(
            model.q_lora_rank + model.kv_lora_rank
            + model.qk_rope_head_dim),
        in_features=model.hidden_size,
        module_path=f"{prefix}.fused_qkv_a_proj",
    )
    total += _linear_weight_bytes(
        model,
        out_features=local_heads * model.head_dim,
        in_features=model.q_lora_rank,
        module_path=f"{prefix}.q_b_proj",
    )
    total += _linear_weight_bytes(
        model,
        out_features=local_heads * (
            model.qk_nope_head_dim + model.v_head_dim),
        in_features=model.kv_lora_rank,
        module_path=f"{prefix}.kv_b_proj",
    )
    total += _linear_weight_bytes(
        model,
        out_features=model.hidden_size,
        in_features=local_heads * model.v_head_dim,
        module_path=f"{prefix}.o_proj",
    )
    # Decoder RMSNorms plus the latent Q/KV RMSNorms are TP replicated.
    total += (
        2 * model.hidden_size + model.q_lora_rank + model.kv_lora_rank
    ) * model.dtype_bytes
    if indexer_type not in ("none", "full", "shared"):
        raise ValueError(
            f"unknown target attention indexer type: {indexer_type!r}")
    if model.attention_layout == "dsa_mla" and indexer_type == "full":
        indexer = f"{prefix}.indexer"
        total += _linear_weight_bytes(
            model,
            out_features=model.index_n_heads * model.index_head_dim,
            in_features=model.q_lora_rank,
            module_path=f"{indexer}.wq_b",
        )
        total += _linear_weight_bytes(
            model,
            out_features=model.index_head_dim + model.index_n_heads,
            in_features=model.hidden_size,
            module_path=f"{indexer}.wk_weights_proj",
        )
        # Indexer.k_norm uses vLLM LayerNorm, whose constructor explicitly
        # registers both affine parameters in FP32, independent of activations.
        total += 2 * model.index_head_dim * 4
    return total


def _target_dense_mlp_weight_bytes(
    model: ModelConfig,
    tp_size: int,
    layer_index: int,
) -> int:
    local_intermediate = _require_divisible(
        model.intermediate_size, tp_size, "intermediate_size")
    prefix = f"model.layers.{layer_index}.mlp"
    return (
        _linear_weight_bytes(
            model,
            out_features=2 * local_intermediate,
            in_features=model.hidden_size,
            module_path=f"{prefix}.gate_proj",
        )
        + _linear_weight_bytes(
            model,
            out_features=model.hidden_size,
            in_features=local_intermediate,
            module_path=f"{prefix}.down_proj",
        )
    )


def _mla_mlp_degrees(model, parallelism):
    return mlp_tensor_degrees(model, parallelism,
        moe_sequence_parallel=source_moe_sequence_parallel(model, parallelism))


def _target_moe_weight_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    layer_index: int,
    expert_rank: int = 0,
) -> int:
    local_experts = linear_expert_partition(model.num_experts, parallelism.expert_parallel_size, expert_rank)
    # Check packing and scales on each physical matrix, before summing.
    intermediate = _require_divisible(model.moe_intermediate_size, parallelism.expert_tensor_parallel_size,
                                      "local expert intermediate_size" if parallelism.enable_expert_parallel
                                      else "non-EP routed intermediate_size")
    prefix = f"model.layers.{layer_index}.mlp"
    routed = 0
    for expert_index in local_experts:
        expert = f"{prefix}.experts.{expert_index}"
        routed += _linear_weight_bytes(
            model,
            out_features=2 * intermediate,
            in_features=model.hidden_size,
            module_path=f"{expert}.gate_proj",
        )
        routed += _linear_weight_bytes(
            model,
            out_features=model.hidden_size,
            in_features=intermediate,
            module_path=f"{expert}.down_proj",
        )
    shared_intermediate = (
        model.moe_intermediate_size * model.num_shared_experts)
    _, shared_tp = _mla_mlp_degrees(model, parallelism)
    local_shared = _require_divisible(
        shared_intermediate, shared_tp, "shared expert intermediate_size")
    shared = f"{prefix}.shared_experts"
    shared_bytes = (
        _linear_weight_bytes(
            model,
            out_features=2 * local_shared,
            in_features=model.hidden_size,
            module_path=f"{shared}.gate_proj",
        )
        + _linear_weight_bytes(
            model,
            out_features=model.hidden_size,
            in_features=local_shared,
            module_path=f"{shared}.down_proj",
        )
    )
    router_bytes = _linear_weight_bytes(
        model,
        out_features=model.num_experts,
        in_features=model.hidden_size,
        module_path=f"{prefix}.gate",
        module_type="GateLinear",
    )
    if model.target_semantics is None:
        raise AssertionError("target MoE residency lost target semantics")
    if model.target_semantics.moe_topk_method == "noaux_tc":
        correction_bias_bytes = model.num_experts * 4
    elif model.target_semantics.moe_topk_method == "group_limited_greedy":
        correction_bias_bytes = 0
    else:
        raise AssertionError(
            "unhandled target MoE top-k method: "
            f"{model.target_semantics.moe_topk_method!r}")
    return routed + shared_bytes + router_bytes + correction_bias_bytes


def _target_decoder_layer_weight_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    layer_index: int,
    expert_rank: int = 0,
) -> int:
    if model.attention_layout == "dsa_mla":
        indexer_type = model.indexer_types[layer_index]
    elif model.attention_layout == "mla":
        indexer_type = "none"
    else:
        raise ValueError(
            "target decoder residency requires MLA or DSA-MLA attention")
    total = _target_attention_weight_bytes(
        model,
        parallelism.tensor_parallel_size,
        layer_index,
        indexer_type,
    )
    if model.layer_uses_moe(layer_index):
        return total + _target_moe_weight_bytes(
            model, parallelism, layer_index, expert_rank)
    dense_tp, _ = _mla_mlp_degrees(model, parallelism)
    return total + _target_dense_mlp_weight_bytes(model, dense_tp, layer_index)


def _target_mtp_weight_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    share_target_vocabulary: bool = False,
    expert_rank: int = 0,
) -> int:
    """Return source-defined target draft weights on one last-stage rank."""

    if model.model_type == "glm_moe_dsa":
        if (model.mtp_architecture != "glm_moe_dsa_mtp"
                or model.num_mtp_layers != 1):
            raise NotImplementedError(
                "target MTP residency supports the single GLM-5.2 draft layer")
        indexer_type = "full"
    elif model.model_type == "deepseek_v3":
        if (model.mtp_architecture != "deepseek_mtp"
                or model.num_mtp_layers != 1):
            raise NotImplementedError(
                "target MTP residency supports the single DeepSeek-V3 "
                "NextN draft layer")
        # DeepSeek-V3 has no DSA indexer; the NextN layer is a plain-MLA
        # MoE decoder layer plus eh_proj and the shared embedding/head.
        indexer_type = "none"
    else:
        raise NotImplementedError(
            "target MTP residency supports a single source-backed GLM-5.2 "
            "or DeepSeek-V3 draft layer")
    if not model.mtp_layer_uses_moe(0):
        raise NotImplementedError(
            "target MTP residency requires its source-defined MoE layer")
    tp_size = parallelism.tensor_parallel_size
    layer_index = model.num_hidden_layers
    local_vocab = _require_divisible(
        padded_vocab_size(model.vocab_size), tp_size, "padded_vocab_size")
    decoder_bytes = _target_attention_weight_bytes(
        model, tp_size, layer_index, indexer_type)
    decoder_bytes += _target_moe_weight_bytes(
        model, parallelism, layer_index, expert_rank)
    merge_bytes = _linear_weight_bytes(
        model,
        out_features=model.hidden_size,
        in_features=2 * model.hidden_size,
        module_path=f"model.layers.{layer_index}.eh_proj",
    )
    draft_embedding_bytes = local_vocab * model.hidden_size * model.dtype_bytes
    draft_head_bytes = _linear_weight_bytes(
        model,
        out_features=local_vocab,
        in_features=model.hidden_size,
        module_path=f"model.layers.{layer_index}.shared_head.head",
    )
    if share_target_vocabulary:
        # vLLM 0.30 llm_base_proposer and GPU-v2 eagle/utils both replace
        # every MTP shared_head.head with the target head. Embedding sharing
        # is restricted to PP1; PP>1 retains the draft's own embedding.
        draft_head_bytes = 0
        if parallelism.pipeline_parallel_size == 1:
            draft_embedding_bytes = 0
    # enorm, hnorm, and shared_head.norm are replicated on every TP rank.
    draft_norm_bytes = 3 * model.hidden_size * model.dtype_bytes
    return (
        decoder_bytes
        + merge_bytes
        + draft_embedding_bytes
        + draft_head_bytes
        + draft_norm_bytes
    )


def _dense_mlp_parameter_count(model: ModelConfig, tp_size: int) -> int:
    if model.mlp_bias:
        raise NotImplementedError(
            "analytical model residency does not yet have a source-backed "
            "MLP-bias placement contract")
    local_intermediate = _require_divisible(
        model.intermediate_size, tp_size, "intermediate_size")
    return 3 * model.hidden_size * local_intermediate


def _moe_parameter_count(
    model: ModelConfig,
    parallelism: ParallelConfig,
    expert_rank: int = 0,
) -> int:
    if model.model_type != "qwen3_moe" or model.num_shared_experts != 0:
        raise NotImplementedError(
            "analytical MoE model residency currently supports Qwen3MoE "
            "without shared experts")
    router = model.hidden_size * model.num_experts
    local_experts = len(linear_expert_partition(model.num_experts, parallelism.expert_parallel_size, expert_rank))
    width, remainder = divmod(model.moe_intermediate_size, parallelism.expert_tensor_parallel_size)
    if remainder:
        raise NotImplementedError("routed expert intermediate_size must be divisible by TP "
                                  f"of the local expert ({parallelism.expert_tensor_parallel_size})")
    return router + local_experts * 3 * model.hidden_size * width


def _decoder_layer_parameter_count(
    model: ModelConfig,
    parallelism: ParallelConfig,
    layer_index: int,
    expert_rank: int = 0,
) -> int:
    return (_attention_layer_parameter_count(model, parallelism)
            + _ffn_layer_parameter_count(model, parallelism, layer_index, expert_rank))


def _ffn_layer_parameter_count(model, parallelism, layer_index, expert_rank=0):
    # This pool never constructs QKV, embeddings or the LM head. Its TP
    # degree need only partition the dense or routed intermediate weights.
    mlp = (_moe_parameter_count(model, parallelism, expert_rank)
           if model.layer_uses_moe(layer_index)
           else _dense_mlp_parameter_count(model, parallelism.tensor_parallel_size))
    return model.hidden_size + mlp  # Replicated post-attention RMSNorm.


def _attention_layer_parameter_count(
    model: ModelConfig,
    parallelism: ParallelConfig,
) -> int:
    # The input RMSNorm and attention projections execute on the AF Attention
    # pool. The post-attention RMSNorm and MLP weights reside on its FFN peer.
    return model.hidden_size + _attention_parameter_count(
        model, parallelism.tensor_parallel_size)


def pool_layer_partition(model, pool):
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
    if pool.parallel_plan.config.pipeline_parallel_size == 1:
        return None
    stages = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
    if stages == pipeline_layer_ranges_for_model(model, len(stages)):
        return None
    return tuple(end - start for start, end in stages)


def worker_residencies(model, parallelism, *, worker_role, deployment, pipeline_layer_partition,
                       hardware_id, scheduler_version, plain_mla=False, include_mtp=False,
                       v4_weight_storage_profile=None, parallel_plan=None, model_execution_version=None,
                       implementation=None, k3_workspace=None):
    """Bind the execution source and local ownership before any budget calculation."""
    if implementation is not None and implementation.workspace is not None:
        if k3_workspace is not None:
            raise ValueError("cannot override the physical implementation's workspace")
        k3_workspace = implementation.workspace.evidence
    eagle = k3_workspace is not None and "eagle3_weight_bytes_per_rank" in k3_workspace
    if eagle and (model.kimi_k3_semantics is None or model.is_kimi_k31_pro
            or scheduler_version != "0.30.0" or hardware_id != "nvidia_h200"
            or worker_role != "colocated" or deployment != "colocated"):
        raise NotImplementedError("K3 EAGLE3 residency needs the colocated vLLM 0.30 H200 source")
    # The external drafter does not change K3's native layer count. A
    # startup floor may also ask for the worker inventory before scheduling.
    if eagle:
        include_mtp = False
    residency_options = {"worker_role": worker_role, "include_mtp": include_mtp,
                         "hardware_id": hardware_id}
    if parallel_plan is not None and model.attention_layout in (
            "mla", "dsa_mla", "standard_gqa", "hybrid_kda_mla", "dsv4_sparse_mla"):
        residency_options["parallel_plan"] = parallel_plan
    outer = outer_model_parameter_bytes(model, parallelism, scheduler_version)
    if model.attention_layout == "standard_gqa" and model_execution_version is not None:
        residency_options["model_execution_version"] = model_execution_version
    elif scheduler_version == "0.30.0" and not (plain_mla and model.model_type == "deepseek_v3"):
        residency_options["model_execution_version"] = "vllm_0_30_0"
    if v4_weight_storage_profile is not None:
        residency_options["v4_weight_storage_profile"] = v4_weight_storage_profile
    if uses_block_fp8_startup(model):
        residency_options["glm_weight_storage_profile"] = (implementation.weight_profile if implementation is not None
            else glm_fp8_storage_profile(model, parallelism, hardware_id=hardware_id))
    if pipeline_layer_partition is not None:
        residency_options["pipeline_layer_partition"] = pipeline_layer_partition
    if worker_role in ("attention", "prefill-attention", "decode-attention"):
        residency_options["af_deployment"] = deployment
    residencies = model_rank_residencies(model, parallelism, **residency_options)
    if eagle:
        weight = k3_workspace["eagle3_weight_bytes_per_rank"]
        if (type(weight) is not int or weight <= 0 or weight != sum(
                k3_workspace["eagle3_weight_bytes_by_component"].values())):
            raise ValueError("K3 EAGLE3 resident weight inventory disagrees with its TP shard")
        residencies = tuple(replace(row, mtp_bytes=weight) for row in residencies)
    if outer:
        residencies = tuple(replace(row, additional_parameter_bytes=row.additional_parameter_bytes + outer)
                            for row in residencies)
    return residencies


def _v41_resident_inventory(model, pool, hardware, scheduler, evidence, replay_only):
    context = scheduler["max_model_len"]
    basis = "V4.1 text weights and known device buffers"
    if "source_profile_inputs" in evidence:
        inventory = evidence["source_profile_inputs"]["v41_storage_by_rank"]
    elif replay_only and hardware.is_aggregate_gpu_projection:
        inventory = v41_projected_rank_storage(model, pool, max_batched_tokens=scheduler["max_batched_tokens"],
            max_model_len=context, max_requests=scheduler["max_requests"])
    elif replay_only:
        known = dsv41_known_rank_storage(model, pool.parallel_plan,
            max_batched_tokens=scheduler["max_batched_tokens"], source_multiprocessors=hardware.num_compute_units)
        inventory = tuple(dict(parameter_bytes=row.parameter_bytes,
            buffer_bytes=row.minimum_bytes - row.parameter_bytes, engram_table_bytes=0) for row in known)
    elif (hardware.is_aggregate_gpu_projection or hardware.supports_source_contract(
            "vllm_0_30_sm90_deepgemm_marlin_storage")) and all(
            scheduler[k] is not None for k in ("max_batched_tokens", "max_model_len", "max_requests")):
        inventory = v41_rank_storage(model, pool, hardware, max_batched_tokens=scheduler["max_batched_tokens"],
            max_model_len=context, max_requests=scheduler["max_requests"])
    else:
        basis = "V4.1 checkpoint weights excluding Engram, device packing and buffers"
        return basis, v41_checkpoint_weight_bytes(model, pool.parallel_plan), ()
    return (basis, tuple(row["parameter_bytes"] for row in inventory),
            tuple(row["buffer_bytes"] + row["engram_table_bytes"] for row in inventory))


def pool_resident_inventory(model, pool, hardware, *, deployment, scheduler, evidence, replay_only):
    """Independently known weights and buffers, even if scheduling or device binding failed."""
    if model.v41_semantics is not None:
        return _v41_resident_inventory(model, pool, hardware, scheduler, evidence, replay_only)
    version = evidence["model_execution_version"] if "model_execution_version" in evidence else None
    basis = "text weights"
    release = scheduler["version"]
    k3_workspace = None
    if model.kimi_k3_semantics is not None:
        # A failed scheduler binding does not invalidate the static reference layout.
        basis = "K3 vLLM 0.30 text weights with reference Marlin packing"
        release = "0.30.0"
        if "source_workspace_budget" in evidence:
            k3_workspace = evidence["source_workspace_budget"]
            if "eagle3_weight_bytes_per_rank" in k3_workspace:
                basis += " and external BF16 EAGLE3 with separate embedding and head"
    rows = worker_residencies(model, pool.parallel_plan.config, worker_role=pool.role, deployment=deployment,
        hardware_id=pool.hardware_id, scheduler_version=release, model_execution_version=version,
        parallel_plan=pool.parallel_plan, pipeline_layer_partition=pool_layer_partition(model, pool),
        k3_workspace=k3_workspace)
    return basis, tuple(row.weight_resident_bytes for row in rows), ()


def v4_worker_storage_supported(model, parallelism, hardware, *, deployment, worker_role,
                                include_mtp, include_pd_mtp_prefill_capture, has_startup_storage):
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
        is_deepseek_v4_data_parallel_model_scope, is_deepseek_v4_parallel_model_scope,
    )
    return (model.attention_layout == "dsv4_sparse_mla"
        and (hardware.supports_source_contract("vllm_0_30_sm90_deepgemm_marlin_storage")
             or hardware.is_aggregate_gpu_projection and deployment == "colocated" and not include_mtp
             and not include_pd_mtp_prefill_capture and has_startup_storage)
        and ((deployment == "colocated" and worker_role == "colocated")
            or (deployment == "pd_disagg" and worker_role in ("prefill", "decode")
                and hardware.hardware_id == "nvidia_h200"  # Separate PD framework coverage contract.
                and parallelism.tensor_parallel_size == 8
                and parallelism.pipeline_parallel_size == 1
                and parallelism.data_parallel_size == 1
                and not parallelism.enable_expert_parallel))
        and parallelism.decode_context_parallel_size == 1
        and (deployment == "colocated" or parallelism.context_parallel_size == 1)
        and (is_deepseek_v4_data_parallel_model_scope(model, parallelism)
            if parallelism.data_parallel_size > 1 else is_deepseek_v4_parallel_model_scope(model,
                parallelism.tensor_parallel_size, parallelism.pipeline_parallel_size,
                expert_parallel=parallelism.enable_expert_parallel)))


def matches_v4_storage(hardware_id, profile):
    return profile is not None and v4_storage_profile(hardware_id) == profile


def glm_draft_storage_supported(model, hardware, deployment, worker_role):
    return (uses_block_fp8_startup(model) and model.mtp_architecture == "glm_moe_dsa_mtp"
            and model.num_mtp_layers == 1 and model.index_share_for_mtp_iteration
            and hardware.supports_source_contract("vllm_0_30_sm90_block_fp8_storage")
            and (deployment, worker_role) in (("pd_disagg", "decode"), ("colocated", "colocated"),
                                             ("pd_disagg", "prefill")))


def v4_buffer_requirements(model, parallelism, hardware, *, pool_name, scheduler_version, v4_scope,
        v4_weight_storage_profile, deployment, worker_pool, parallel_plan, has_startup_storage,
        max_batched_tokens, max_model_len, max_requests, include_mtp, include_pd_mtp_prefill_capture,
        pipeline_layer_partition):
    """Declare persistent model buffers, including any role-owned speculative tail."""
    if (scheduler_version != "0.30.0" or not v4_scope
            or not matches_v4_storage(hardware.hardware_id, v4_weight_storage_profile)):
        raise NotImplementedError(f"{pool_name}: normal V4 source capacity requires explicit vLLM 0.30.0 "
            f"SM90 DeepGEMM/Marlin storage for post-load FP8 scales and MXFP4 expert weights "
            f"(hardware={hardware.hardware_id}, scheduler={scheduler_version}, "
            f"storage_profile={v4_weight_storage_profile!r})")
    # The existing policy's framework reserve must include these model
    # buffers once. Do not silently subtract them a second time or omit
    # them because Serving uses a shorter sequence limit than the config.
    if model.v41_semantics is not None:
        if (deployment != "colocated" or worker_pool is None or worker_pool.parallel_plan is not parallel_plan
                or worker_pool.name != pool_name or not has_startup_storage):
            raise ValueError("V4.1 capacity requires the deployed pool and a compiled per-rank storage profile")
        inventory = v41_rank_storage(model, worker_pool, hardware, max_batched_tokens=max_batched_tokens,
            max_model_len=max_model_len, max_requests=max_requests)
        buffer_bytes_by_rank = tuple(row["buffer_bytes"] + row["engram_table_bytes"] for row in inventory)
    else:
        mtp_buffer_bytes = (sum(dsv4_mtp_model_buffer_bytes(
            model, max_batched_tokens=max_batched_tokens).values()) if include_mtp else 0)
        prefill_capture_bytes = (sum(
            dsv4_pd_prefill_mtp_capture_buffer_bytes(
                model, max_batched_tokens=max_batched_tokens,
                rolling_request_capacity=max_requests).values())
            if include_pd_mtp_prefill_capture else 0)
        buffer_bytes_by_rank = tuple(sum(dsv4_parallel_model_buffer_bytes(model, parallelism, rank,
            max_batched_tokens=max_batched_tokens, pipeline_layer_partition=pipeline_layer_partition).values())
            + mtp_buffer_bytes + prefill_capture_bytes
            for rank in range(parallelism.worker_count))
    return buffer_bytes_by_rank


def model_rank_residencies(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    worker_role: str,
    include_mtp: bool = False,
    model_execution_version: str | None = None,
    hardware_id: str | None = None,
    v4_weight_storage_profile: str | None = None,
    glm_weight_storage_profile: str | None = None,
    pipeline_layer_partition: tuple[int, ...] | None = None,
    af_deployment: str | None = None,
    parallel_plan: ParallelPlan | None = None,
) -> tuple[ModelRankResidency, ...]:
    """Return source-defined text-model weight bytes for every pool rank.

    A ModelConfig extracted from a multimodal text_config carries only the
    text submodel. This diagnostic does not account for the parent tower or
    projector; normal capacity must reject that incomplete inventory unless
    a complete outer-model residency/skip/loader binding is supported.

    A deployed parallel plan supplies the actual PP layers and expert
    participants. Standalone vLLM projections only infer native ownership.
    Explicit vllm_0_30_0 supports the BF16 GLM source scenario with
    ordinary vocab-parallel embeddings (VLLM_REPLICATE_EMBED disabled).
    It accounts for source-defined post-load MTP vocabulary aliases, not
    actual loader execution, reserves or native PP/runtime acceptance.
    None preserves the existing independent draft-vocabulary inventory.
    V4 additionally requires an explicit SM90 DeepGEMM/Marlin source storage
    profile; it uses actual PP layers and TP*DP or linear-EP expert ownership,
    preserves shared replication for PP1 model SP, and includes the root mHC
    parameters separately from decoder layers. Independent DeepSeek-V3 FP8
    validates the caller's actual hardware and execution source at its block-
    scale/MLA-absorption storage boundary; its MTP draft placement remains
    unbound. This parameter accounting
    does not admit the narrower buffer/placement/capacity APIs. Model buffers and runtime reserves are owned by the memory
    policy, not counted as weights here. The profile does not select or
    verify a runtime provider. Explicit ``ffn`` additionally exposes the
    existing matched-TP dense BF16 AF post-attention norm/MLP inventory;
    embedding, final norm and vocabulary head remain on Attention. This
    weight-only role does not establish a KV plan or complete worker budget.
    """

    if not isinstance(model, ModelConfig):
        raise TypeError("model residency requires ModelConfig")
    if not isinstance(parallelism, ParallelConfig):
        raise TypeError("model residency requires ParallelConfig")
    if not isinstance(include_mtp, bool):
        raise TypeError("model residency include_mtp must be boolean")
    dsv3_fp8 = model.model_type == "deepseek_v3" and model.weight_dtype == "fp8"
    if (parallelism.independent_expert_axis and parallelism.enable_expert_parallel
            and glm_weight_storage_profile is None and v4_weight_storage_profile is None
            and not dsv3_fp8 and model.kimi_k3_semantics is None
            and model.weight_dtype not in ("bf16", "fp16", "mixed_int4_bf16")):
        raise NotImplementedError("orthogonal EP needs a post-load storage layout for the sharded expert format")
    if v4_weight_storage_profile is not None:
        if (v4_weight_storage_profile != v4_storage_profile(hardware_id)
                or model.model_type not in ("deepseek_v4", "deepseek_v41")
                or model.v41_semantics is not None and (include_mtp or worker_role != "colocated")
                or v4_weight_storage_profile == "reference_fp8_mxfp4" and (include_mtp or worker_role != "colocated")
                or model_execution_version != "vllm_0_30_0"
                or worker_role not in ("colocated", "prefill", "decode")):
            raise NotImplementedError("V4 weight storage profile requires explicit 0.30 whole-model SM90 DeepGEMM/Marlin")
        if include_mtp and (worker_role != "decode" or model.model_id != "deepseek-ai/DeepSeek-V4-Flash"
                or parallelism.tensor_parallel_size != 8 or parallelism.pipeline_parallel_size != 1
                or parallelism.data_parallel_size != 1 or parallelism.context_parallel_size != 1
                or parallelism.sequence_parallel_size != 1 or parallelism.enable_expert_parallel
                or pipeline_layer_partition not in (None, (model.num_hidden_layers,))):
            raise NotImplementedError("V4 MTP residency requires Flash TP8/PP1/DP1/CP1/SP1/EP-off decode")
        ranges = (pipeline_layer_ranges(model.num_hidden_layers, parallelism.pipeline_parallel_size, pipeline_layer_partition)
            if pipeline_layer_partition is not None else pipeline_layer_ranges_for_model(model, parallelism.pipeline_parallel_size))
        partition = tuple(end - first for first, end in ranges)
        from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import v4_local_shape
        _validate_dsv4_parallel_inventory(model, parallelism)
        plan = _block_fp8_plan(model, parallelism, partition, parallel_plan)
        residencies = []
        for rank in range(parallelism.worker_count):
            coords = rank_coordinates(parallelism, rank)
            first, end = ranges[coords.pipeline]
            payload = _dsv4_owned_parameter_bytes(model, parallelism, v4_local_shape(model, plan, rank),
                checkpoint_layout=v4_weight_storage_profile == "reference_fp8_mxfp4")
            embedding = payload["model.embed_tokens.weight"] if first == 0 else 0
            last = end == model.num_hidden_layers
            head = payload["lm_head.weight"] if last else 0
            norm = payload["model.norm.weight"] if last else 0
            decoder = sum(size for name, size in payload.items() if name.startswith("model.layers."))
            additional = sum(payload.values()) - embedding - head - norm - decoder
            mtp = (sum(dsv4_mtp_postload_parameter_bytes(model, parallelism).values())
                if include_mtp and last else 0)
            expert_rank = plan.rank_groups.for_rank("expert", rank).index(rank)
            residencies.append(ModelRankResidency(rank, coords.tensor, coords.pipeline, expert_rank,
                first, end, embedding, decoder, mtp, norm, head, additional,
                data_parallel_rank=coords.data, context_parallel_rank=coords.context))
        return tuple(residencies)
    if dsv3_fp8 and parallelism.independent_expert_axis and parallelism.enable_expert_parallel:
        if worker_role not in ("colocated", "prefill", "decode") or include_mtp:
            raise NotImplementedError("V3 independent-EP residency requires a whole-model target and MTP-off")
        plan = _block_fp8_plan(model, parallelism, pipeline_layer_partition, parallel_plan)
        from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
        ranges = pipeline_layer_ranges_for_plan(plan, num_layers=model.num_hidden_layers)
        residencies = []
        for rank in range(parallelism.worker_count):
            payload = deepseek_v3_block_fp8_postload_parameter_bytes(
                model, parallelism, hardware_id=hardware_id, source_version=model_execution_version,
                logical_rank=rank, pipeline_layer_partition=pipeline_layer_partition, parallel_plan=plan)
            coords = rank_coordinates(parallelism, rank)
            start, end = ranges[coords.pipeline]
            embedding = payload["model.embed_tokens.weight"] if start == 0 else 0
            head = payload["lm_head.weight"] if end == model.num_hidden_layers else 0
            norm = payload["model.norm.weight"] if end == model.num_hidden_layers else 0
            decoder = sum(payload.values()) - embedding - head - norm
            expert_rank = plan.rank_groups.for_rank("expert", rank).index(rank)
            residencies.append(ModelRankResidency(
                rank, coords.tensor, coords.pipeline, expert_rank, start, end,
                embedding, decoder, 0, norm, head, data_parallel_rank=coords.data,
                context_parallel_rank=coords.context))
        return tuple(residencies)
    if model.kimi_k3_semantics is not None:
        if model_execution_version != "vllm_0_30_0" or worker_role != "colocated" or include_mtp:
            raise NotImplementedError("K3 residency requires explicit0.30 colocated Marlin target-off storage")
        plan = _block_fp8_plan(model, parallelism, pipeline_layer_partition, parallel_plan)
        from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
        ranges = pipeline_layer_ranges_for_plan(plan, num_layers=model.num_hidden_layers)
        residencies = []
        for rank in range(parallelism.worker_count):
            coords = rank_coordinates(parallelism, rank)
            layer_start, layer_end = ranges[coords.pipeline]
            expert_rank = plan.rank_groups.for_rank("expert", rank).index(rank)
            payload = kimi_k3_marlin_postload_parameter_bytes(model, parallelism,
                pipeline_parallel_rank=coords.pipeline, pipeline_layer_partition=pipeline_layer_partition,
                expert_parallel_rank=expert_rank)
            embedding = payload["language_model.model.embed_tokens.weight"] if coords.pipeline == 0 else 0
            head = payload["language_model.lm_head.weight"] if coords.pipeline == len(ranges) - 1 else 0
            final_norm = sum(payload[path] for path in (
                "language_model.model.norm.weight", "language_model.model.output_attn_res_norm.weight",
                "language_model.model.output_attn_res_proj.weight") if coords.pipeline == len(ranges) - 1)
            decoder = sum(size for path, size in payload.items() if path.startswith("language_model.model.layers."))
            residencies.append(ModelRankResidency(rank, coords.tensor, coords.pipeline, expert_rank,
                layer_start, layer_end, embedding, decoder, 0, final_norm, head,
                data_parallel_rank=coords.data, context_parallel_rank=coords.context))
        return tuple(residencies)
    glm_fp8 = (model.model_type == "glm_moe_dsa" and model.weight_dtype == "fp8"
        and bool(model.quantized_weight_targets))
    if glm_weight_storage_profile is not None and not glm_fp8:
        raise ValueError("GLM weight storage profile requires official GLM block FP8")
    if glm_fp8:
        backend = glm_fp8_routed_backend(model, parallelism)
        storage = glm_fp8_storage_profile(model, parallelism, hardware_id=hardware_id)
        reference = storage == "reference_block_fp8_loader"
        if reference and (include_mtp or worker_role != "colocated"):
            raise NotImplementedError("reference GLM FP8 storage requires a colocated target without MTP")
        if hardware_id is None and backend == "triton":
            raise NotImplementedError("refined GLM FP8 storage requires explicit SM90 hardware")
        if (glm_weight_storage_profile != storage or model_execution_version != "vllm_0_30_0"
                or worker_role not in ("colocated", "prefill", "decode")):
            raise NotImplementedError(f"official GLM block-FP8 normal residency requires explicit vLLM 0.30 {storage} "
                f"whole-model storage, got {glm_weight_storage_profile}, role={worker_role}")
        plan = _block_fp8_plan(model, parallelism, pipeline_layer_partition, parallel_plan)
        from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
        ranges = pipeline_layer_ranges_for_plan(plan, num_layers=model.num_hidden_layers)
        residencies = []
        # A profile-only inventory has no device identity. SM90 preserves
        # its loader payload. Concrete workers also validate the providers.
        inventory = glm_block_fp8_loader_payload_bytes
        provider = {}
        if hardware_id is not None and not reference:
            inventory = glm_block_fp8_postload_parameter_bytes
            provider = dict(hardware_id=hardware_id, linear_backend="deep_gemm", routed_backend=backend)
        for rank in range(parallelism.worker_count):
            payload = inventory(
                model, parallelism, **provider, include_mla_absorption=True, logical_rank=rank,
                pipeline_layer_partition=pipeline_layer_partition,
                include_mtp=include_mtp)
            coords = rank_coordinates(parallelism, rank)
            start, end = ranges[coords.pipeline]
            last = end == model.num_hidden_layers
            embedding = payload["model.embed_tokens.weight"] if start == 0 else 0
            head = payload["lm_head.weight"] if last else 0
            norm = payload["model.norm.weight"] if last else 0
            # The draft shares the target head. Its embedding aliases only
            # when the first and last stage are the same physical worker.
            mtp_bytes = 0
            if include_mtp and last:
                mtp_bytes = sum(size for name, size in payload.items()
                    if name.startswith(f"model.layers.{model.num_hidden_layers}."))
                if start:
                    mtp_bytes += payload["draft.model.embed_tokens.weight"]
                if mtp_bytes <= 0:
                    raise RuntimeError("GLM FP8 MTP residency lost its appended layer payload")
            decoder = sum(payload.values()) - embedding - head - norm - mtp_bytes
            expert_rank = plan.rank_groups.for_rank("expert", rank).index(rank)
            residencies.append(ModelRankResidency(
                rank, coords.tensor, coords.pipeline, expert_rank, start, end,
                embedding, decoder, mtp_bytes, norm, head, data_parallel_rank=coords.data,
                context_parallel_rank=coords.context))
        return tuple(residencies)
    legacy_unquantized_storage = (model_execution_version in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0")
        and model.model_type in ("qwen3", "qwen3_moe", "llama")
        and model.weight_dtype == model.compute_dtype and model.weight_dtype in ("bf16", "fp16"))
    if model_execution_version not in (None, "vllm_0_30_0") and not legacy_unquantized_storage:
        raise ValueError("unsupported model residency execution version")
    whole_model_roles = {"colocated", "prefill", "decode"}
    attention_roles = {"attention", "prefill-attention", "decode-attention"}
    ffn_role = worker_role == "ffn"
    if af_deployment is not None and not (af_deployment in ("af_disagg", "pd_af_disagg")
            and (ffn_role or worker_role in attention_roles)):
        raise ValueError("AF residency needs a matching Attention or FFN role")
    if af_deployment is not None:
        from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import validate_gqa_parallelism
        if not ffn_role and parallelism.enable_expert_parallel:
            raise ValueError("AF expert parallelism belongs to the FFN pool")
        validate_gqa_parallelism(model, parallelism, attention=not ffn_role, ffn=ffn_role)
    ffn_dense = model.model_type in ("qwen3", "llama") and not model.num_experts
    ffn_moe = ffn_role and is_qwen3_moe_source_model_scope(model)
    if ffn_role and (not (ffn_dense or ffn_moe)
            or model.compute_dtype != "bf16" or model.weight_dtype != "bf16"
            or model.hidden_act != "silu" or model.mlp_bias or model.rms_norm_eps is None
            or include_mtp or model.num_mtp_layers or (af_deployment is None and (
                parallelism.tensor_parallel_size not in ((1,) if ffn_moe else (1, 2))
                or parallelism.pipeline_parallel_size != 1 or parallelism.enable_expert_parallel
                or not parallelism.is_rank_local))):
        raise NotImplementedError("AF FFN residency requires BF16 dense Qwen3/Llama or Qwen3MoE "
                                  "and the AF deployment for distributed FFN ownership")
    # The orthogonal expert axis duplicates the TP backbone, not the input
    # queues. Its weight shards are counted per expert owner below.
    one_input_group = (parallelism.context_parallel_size == parallelism.data_parallel_size
                       == parallelism.sequence_parallel_size == parallelism.decode_context_parallel_size == 1)
    distributed_moe = (model_execution_version == "vllm_0_30_0" and model.model_type == "qwen3_moe"
        and (worker_role in whole_model_roles or af_deployment is not None))
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_glm_mtp_data_parallel_model_scope
    glm_mtp_dp = include_mtp and is_glm_mtp_data_parallel_model_scope(model, parallelism)
    # PCP, DCP, SP and independent EP affect the execution program. For
    # ordinary MLA, only the actual layer, tensor and expert slices below
    # determine parameter residency. MTP retains its own placement rules.
    distributed_glm = (model_execution_version == "vllm_0_30_0" and model.model_type == "glm_moe_dsa"
        and model.compute_dtype == model.weight_dtype == "bf16" and worker_role in whole_model_roles
        and (not include_mtp or glm_mtp_dp or parallelism.independent_expert_axis
             and parallelism.pipeline_parallel_size == parallelism.data_parallel_size
             == parallelism.context_parallel_size == 1))
    distributed_mla = (model.attention_layout == "mla" and not include_mtp
        and worker_role in whole_model_roles and (
            model.model_type == "kimi_k2" and model_execution_version == "vllm_0_30_0"
            or model.model_type == "deepseek_v3" and model_execution_version is None))
    # An orthogonal expert group changes only expert ownership. Its
    # individual MLA projections still obey the ordinary TP group checks.
    orthogonal_mla = (model_execution_version == "vllm_0_30_0" and parallelism.independent_expert_axis
        and model.model_type in ("glm_moe_dsa", "kimi_k2") and parallelism.enable_expert_parallel
        and worker_role in whole_model_roles)
    if orthogonal_mla:
        from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import validate_mla_parallelism
        validate_mla_parallelism(model, parallelism)
    if model_execution_version == "vllm_0_30_0":
        if model.model_type in ("qwen3", "llama"):
            # Qwen3Model inherits Qwen2Model's embedding/decoder/norm
            # placement. Qwen3ForCausalLM ties its padded ParallelLMHead to
            # embed_tokens when configured. The shared dense inventory below
            # includes Q/K RMSNorm weights and counts this alias once.
            if (model.compute_dtype not in ("bf16", "fp16") or model.weight_dtype != model.compute_dtype
                    or (model.compute_dtype == "fp16" and model.model_type != "qwen3")
                    or model.num_experts or (model.model_type == "qwen3" and not model.qk_norm) or include_mtp
                    or model.num_mtp_layers or worker_role not in whole_model_roles | attention_roles | {"ffn"}
                    or (worker_role in attention_roles and af_deployment is None and parallelism.pipeline_parallel_size > 1)
                    or not is_dense_parallel_model_scope(model, parallelism.tensor_parallel_size,
                        parallelism.pipeline_parallel_size, attention=not ffn_role or af_deployment is None,
                        ffn=worker_role not in attention_roles or af_deployment is None)
                    or parallelism.enable_expert_parallel):
                raise NotImplementedError("vLLM0.30 dense Qwen3/Llama residency requires unquantized 16-bit legal TP/PP, EP-off/MTP-off whole-model pools")
        elif model.model_type == "qwen3_moe":
            # 0.30 Qwen3Moe retains the shared padded vocabulary/GQA
            # inventory. Shared EP owns complete experts. Only an
            # orthogonal TP group further shards each local expert.
            if (not is_qwen3_moe_source_model_scope(model)
                    or include_mtp or worker_role not in whole_model_roles | attention_roles | {"ffn"}
                    or (worker_role in attention_roles and (parallelism.enable_expert_parallel
                        or af_deployment is None and (parallelism.tensor_parallel_size > 1 or parallelism.pipeline_parallel_size > 1)))
                    or (af_deployment is None and (
                        parallelism.pipeline_parallel_size != 1 and not is_qwen3_moe_pipeline_model_scope(
                            model, parallelism.tensor_parallel_size, parallelism.pipeline_parallel_size)
                        or model.num_attention_heads % parallelism.tensor_parallel_size
                        or not parallelism.enable_expert_parallel
                            and model.moe_intermediate_size % parallelism.tensor_parallel_size))
                    or (not parallelism.is_rank_local and not distributed_moe)):
                raise NotImplementedError(
                    "vLLM0.30 Qwen3MoE residency requires validated BF16 "
                    "legal TP/PP and a valid MTP-off worker placement")
        elif model.model_type == "kimi_k2":
            from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_kimi_k2_parallel_model_scope
            if (include_mtp or worker_role not in whole_model_roles
                    or not is_kimi_k2_parallel_model_scope(model, parallelism.tensor_parallel_size,
                        parallelism.pipeline_parallel_size,
                        expert_parallel=parallelism.enable_expert_parallel and not parallelism.independent_expert_axis)):
                raise NotImplementedError("vLLM0.30 K2 text diagnostic residency requires legal TP/DP/PP, uniform EP or whole-group expert TP and MTP-off")
        elif (model.model_type != "glm_moe_dsa" or model.compute_dtype != "bf16"
                or model.weight_dtype != "bf16" or model.tie_word_embeddings):
            raise NotImplementedError(
                "vLLM 0.30 residency requires BF16 GLM with separate target vocabulary weights or dense BF16 Qwen3")
    if worker_role not in whole_model_roles | attention_roles | {"ffn"}:
        raise NotImplementedError(
            "analytical KV capacity requires a whole-model or AF Attention "
            f"scheduler pool, got worker role {worker_role!r}")
    distributed_dense = (model_execution_version == "vllm_0_30_0" and model.model_type in ("qwen3", "llama"))
    if not one_input_group and not (distributed_moe or distributed_glm or distributed_mla or distributed_dense):
        raise NotImplementedError(
            "this loader requires DP=CP=SP=1 without distributed residency evidence")
    if model.compute_dtype not in ("bf16", "fp16"):
        raise NotImplementedError(
            "analytical model residency currently supports BF16 or FP16")
    if (model.model_type not in ("kimi_k2", "glm_moe_dsa", "deepseek_v3")
            and model.weight_dtype != model.compute_dtype):
        raise NotImplementedError(
            "analytical non-target model residency requires unquantized "
            "weights")
    if (model.num_mtp_layers
            and model.model_type not in ("kimi_k2", "glm_moe_dsa", "deepseek_v3")):
        raise NotImplementedError(
            "analytical model residency requires a complete MTP draft-weight "
            "placement contract")
    if model.model_type not in (
            "qwen3", "llama", "qwen3_moe", "kimi_k2", "glm_moe_dsa",
            "deepseek_v3"):
        raise NotImplementedError(
            "analytical model residency currently supports Qwen3, Qwen3MoE, "
            "Llama, Kimi-K2.6, GLM-5.2, and DeepSeek-V3")
    if (model_execution_version != "vllm_0_30_0" and model.model_type == "qwen3_moe"
            and parallelism.tensor_parallel_size > model.num_experts):
        raise NotImplementedError("legacy Qwen3MoE residency requires TP <= num_experts")
    tp_size = parallelism.tensor_parallel_size
    pp_size = parallelism.pipeline_parallel_size
    layer_ranges = (pipeline_layer_ranges(model.num_hidden_layers, pp_size, pipeline_layer_partition)
        if pipeline_layer_partition is not None else pipeline_layer_ranges_for_model(model, pp_size))
    groups = build_rank_groups(parallelism)
    if parallel_plan is not None:
        from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
        if (not isinstance(parallel_plan, ParallelPlan) or parallel_plan.config != parallelism
                or parallel_plan.rank_groups != groups or parallel_plan.num_experts != model.num_experts
                or pipeline_layer_ranges_for_plan(parallel_plan, num_layers=model.num_hidden_layers) != layer_ranges):
            raise ValueError("residency requires the current tensor, pipeline and expert placement")
        groups = parallel_plan.rank_groups
        if model.num_experts:
            owners = tuple(owner for owner in range(parallelism.expert_parallel_size)
                for _ in linear_expert_partition(model.num_experts, parallelism.expert_parallel_size, owner))
            if parallel_plan.expert_to_shard != owners:
                raise ValueError("expert loader requires the deployed linear partition")
    if model.model_type == "qwen3_moe" and pp_size != 1 and model_execution_version is None:
        raise NotImplementedError(
            "Qwen3MoE pipeline residency requires a model execution version "
            "for embedding, final-norm and LM-head replication")
    if model.tie_word_embeddings and pp_size > 1 and not (
            model.model_type in ("llama", "qwen3", "qwen3_moe")
            and (worker_role in whole_model_roles or af_deployment is not None)):
        raise NotImplementedError(
            "tied embeddings across pipeline ranks require an explicit "
            "cross-rank storage contract")
    local_vocab = 0 if ffn_role else _require_divisible(
        padded_vocab_size(model.vocab_size), tp_size, "padded_vocab_size")
    moe_replicated_vocabulary = (model_execution_version is not None and model.model_type == "qwen3_moe" and pp_size > 1)
    embedding_parameters = local_vocab * model.hidden_size
    element_bytes = model.dtype_bytes
    residencies = []
    target_model = model.model_type in ("kimi_k2", "glm_moe_dsa", "deepseek_v3")
    if include_mtp:
        if worker_role not in whole_model_roles:
            raise NotImplementedError(
                "MTP residency requires a whole-model scheduler pool")
        mtp_bytes = _target_mtp_weight_bytes(
            model, parallelism,
            share_target_vocabulary=model_execution_version == "vllm_0_30_0")
    else:
        mtp_bytes = 0
    for pp_rank, (layer_start, layer_end) in enumerate(layer_ranges):
        if worker_role in whole_model_roles:
            if target_model:
                decoder_bytes = sum(
                    _target_decoder_layer_weight_bytes(
                        model, parallelism, layer_index)
                    for layer_index in range(layer_start, layer_end)
                )
                decoder_parameters = None
            else:
                decoder_parameters = sum(
                    _decoder_layer_parameter_count(
                        model, parallelism, layer_index)
                    for layer_index in range(layer_start, layer_end)
                )
                decoder_bytes = decoder_parameters * element_bytes
        elif worker_role in attention_roles:
            if target_model:
                raise NotImplementedError(
                    "target analytical residency does not support AF splitting")
            decoder_parameters = sum(
                _attention_layer_parameter_count(model, parallelism)
                for unused_layer_index in range(layer_start, layer_end)
            )
            decoder_bytes = decoder_parameters * element_bytes
        elif ffn_role:
            decoder_parameters = sum(_ffn_layer_parameter_count(model, parallelism, layer_index)
                for layer_index in range(layer_start, layer_end))
            decoder_bytes = decoder_parameters * element_bytes
        else:
            raise AssertionError("validated worker role disappeared")
        for tp_rank in range(tp_size):
            rank = pp_rank * tp_size + tp_rank
            embedding_bytes = (
                embedding_parameters * element_bytes if (pp_rank == 0 or moe_replicated_vocabulary) and not ffn_role else 0)
            final_norm_bytes = (
                model.hidden_size * element_bytes
                if (pp_rank == pp_size - 1 or moe_replicated_vocabulary) and not ffn_role else 0)
            lm_head_bytes = (
                embedding_parameters * element_bytes
                if (pp_rank == pp_size - 1 or moe_replicated_vocabulary)
                # Qwen2Model and LlamaModel construct embed_tokens on first
                # and last PP ranks when tied. The last rank aliases its
                # LM head to that local storage. Distinct ranks each retain
                # one vocabulary copy, while PP1 counts the alias once.
                and (not model.tie_word_embeddings or (pp_size > 1 and not moe_replicated_vocabulary)) and not ffn_role else 0)
            residencies.append(ModelRankResidency(
                rank=rank,
                tensor_parallel_rank=tp_rank,
                pipeline_parallel_rank=pp_rank,
                expert_parallel_rank=(
                    tp_rank if parallelism.enable_expert_parallel else 0),
                layer_start=layer_start,
                layer_end=layer_end,
                embedding_bytes=embedding_bytes,
                decoder_layer_bytes=decoder_bytes,
                mtp_bytes=(mtp_bytes if pp_rank == pp_size - 1 else 0),
                final_norm_bytes=final_norm_bytes,
                lm_head_bytes=lm_head_bytes,
            ))
    result = []
    independent = parallelism.independent_expert_axis
    for replica in range(parallelism.data_parallel_size):
        for residency in residencies:
            for context_rank in range(parallelism.context_parallel_size):
                for axis in range(parallelism.expert_parallel_size if independent else 1):
                    rank = rank_from_coordinates(parallelism, data=replica, pipeline=residency.pipeline_parallel_rank,
                        context=context_rank, tensor=residency.tensor_parallel_rank, expert=axis)
                    ep_rank = groups.for_rank("expert", rank).index(rank) if parallelism.enable_expert_parallel else 0
                    decoder_bytes = residency.decoder_layer_bytes
                    draft_bytes = residency.mtp_bytes
                    layers = range(residency.layer_start, residency.layer_end)
                    if model.model_type == "qwen3_moe" and parallelism.enable_expert_parallel and worker_role not in attention_roles:
                        count = _ffn_layer_parameter_count if ffn_role else _decoder_layer_parameter_count
                        decoder_bytes = sum(count(model, parallelism, layer, ep_rank) for layer in layers) * element_bytes
                    elif target_model and parallelism.enable_expert_parallel and ep_rank:
                        decoder_bytes = sum(_target_decoder_layer_weight_bytes(model, parallelism, layer, ep_rank)
                            for layer in layers)
                        if draft_bytes:
                            draft_bytes = _target_mtp_weight_bytes(model, parallelism, expert_rank=ep_rank,
                                share_target_vocabulary=model_execution_version == "vllm_0_30_0")
                    result.append(replace(residency, rank=rank, context_parallel_rank=context_rank,
                        data_parallel_rank=replica, expert_parallel_rank=ep_rank, decoder_layer_bytes=decoder_bytes,
                        mtp_bytes=draft_bytes))
    result.sort(key=lambda residency: residency.rank)
    return tuple(result)


def _glm_projection_storage(model, role, local, parameter, intervals, shape):
    """Compare a distributed matrix with the ordinary post-load projection.

    MLA keeps the dequantized absorption views together with kv_b_proj.
    Splits of a fused loader parameter cannot be inferred from one logical
    submatrix. They need the fused tensor's complete storage binding.
    """
    value = parameter.value
    if role in ("q_a_proj", "kv_a_proj_with_mqa", "indexer_wk", "indexer_weights_proj"):
        if parameter.axis is not None:
            raise NotImplementedError(f"{value.name}: split on axis {parameter.axis} needs the fused loader shard")
        return 0, False
    if role in ("q_b_proj", "kv_b_proj", "o_proj"):
        degree = len(local["tensor_group"])
        default_axis = 1 if role == "o_proj" else 0
    elif role in ("gate_up_proj", "down_proj"):
        degree = local["shared_tensor_parallel_size" if ".shared_experts." in value.name
                       else "dense_tensor_parallel_size"]
        default_axis = 1 if role == "down_proj" else 0
    elif role in ("router", "indexer_wq_b"):
        degree, default_axis = 1, None
    else:
        raise NotImplementedError(f"{value.name}: no block-FP8 loader binding for {role}")
    original = list(value.shape)
    if degree > 1:
        original[default_axis] = _require_divisible(original[default_axis], degree, value.name)
    else:
        default_axis = None
    path = "model." + value.name.removesuffix(".weight")
    dtype = "bf16" if role == "router" else model.weight_dtype_for_module(path, "Linear")
    if value.dtype != dtype or dtype not in ("fp8", "bf16"):
        raise ValueError(f"{value.name}: distributed dtype={value.dtype} disagrees with loader dtype={dtype}")
    if dtype == "fp8" and any(start % 128 or end % 128 for start, end in intervals):
        raise ValueError(f"{value.name}: {intervals} cut 128-wide FP8 scale blocks")
    if role == "kv_b_proj":
        head_width = model.qk_nope_head_dim + model.v_head_dim
        if parameter.axis == 1 or any(start % head_width or end % head_width for start, end in intervals):
            raise NotImplementedError(f"{value.name}: absorption needs whole {head_width}-wide heads, got {intervals}")

    def storage(rows, columns):
        elements = rows * columns
        if dtype == "bf16":
            return 2 * elements
        return elements + block_fp8_scale_bytes(rows, columns) + (2 * elements if role == "kv_b_proj" else 0)

    return storage(*shape) - storage(*original), (shape != original or parameter.axis != default_axis)


def projection_weight_deltas(model, pool, distributed):
    """Replace default projection storage with the chosen physical shards.

    Only the explicit rules need a delta. Norms, tied vocabulary, expert
    ownership and loader storage are already in the rank inventory. A graph
    may bind the same weight at multiple reads, but the storage is unique.
    """
    name = pool.name
    if distributed is None and (not hasattr(pool, "sharding") or not pool.sharding):
        return ()
    if distributed is None or distributed.deployment.worker_pools[name] is not pool:
        raise ValueError(f"{name}: explicit sharding needs the deployment's distributed graph")
    plan = pool.parallel_plan
    tp = plan.config.tensor_parallel_size
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
    stages = pipeline_layer_ranges_for_plan(plan, num_layers=model.num_hidden_layers)
    for stage, expected in enumerate(stages):
        for local in plan.logical_ranks_for_pipeline_stage(stage):
            rank = pool.ranks[local]
            layout = distributed.rank_layout(name, rank)
            if tuple(layout.layer_range) != expected:
                raise ValueError(f"{name} rank {rank}: distributed layer range disagrees with pipeline placement")
            if model.attention_layout == "standard_gqa" and not pool.role.endswith("ffn"):
                lane = plan.rank_groups.for_rank("tensor", local).index(local)
                width = model.kv_heads_per_tensor_parallel_rank(tp)
                start = lane // max(1, tp // model.num_key_value_heads) * width
                if layout.kv_head_range != (start, start + width):
                    raise ValueError(f"{name} rank {rank}: KV heads disagree with the native Attention shard")
            if model.num_experts and plan.config.enable_expert_parallel:
                expert = plan.rank_groups.for_rank("expert", local).index(local)
                layers = tuple(i for i in range(*expected) if model.layer_uses_moe(i)
                               and not pool.role.endswith("attention"))
                ids = tuple(i for i, owner in enumerate(plan.expert_to_shard) if owner == expert) if layers else ()
                if (layout.expert_layers != layers or layout.expert_ids != ids
                        or layout.expert_tensor_degree != plan.config.expert_tensor_parallel_size):
                    raise ValueError(f"{name} rank {rank}: expert inventory disagrees with the distributed graph")
    if not pool.sharding:
        return ()
    roles = tuple(dict.fromkeys(rule.role for rule in pool.sharding))
    block_fp8 = model.config_sha256 in GLM_BLOCK_FP8_CONFIG_SHA256S
    if block_fp8:
        local_shape = _glm_fp8_local_shape(model, plan, 0)
    changed_layout = False
    physical = {rank: i for i, rank in enumerate(pool.ranks)}
    deltas = [0] * len(physical)
    seen = {}
    for layer in (*range(model.num_hidden_layers), None):
        for role in roles:
            for placement in distributed.placements_for(name, layer, role):
                if not placement.rule_indices:
                    continue
                parameters = [(i, item) for i, item in enumerate(placement.inputs) if item.value.kind == "parameter"]
                if not parameters:
                    continue
                if (layer is None or len(parameters) != 1 or not block_fp8 and (
                        model.attention_layout != "standard_gqa" or model.weight_dtype != model.compute_dtype)):
                    raise NotImplementedError(f"{name}/{placement.op.name}: need explicit loader storage for this shard")
                index, parameter = parameters[0]
                if block_fp8:
                    shape = parameter.value.shape
                    if len(shape) != 2 or any(type(size) is not int or size <= 0 for size in shape):
                        raise ValueError(f"{name}/{placement.op.name}: expected a concrete block-FP8 matrix")
                else:
                    shape, default_elements = _projection_shape(model, role, tp, layer)
                stage = plan.layer_to_pipeline_stage[layer]
                owners = tuple(pool.ranks[i] for i in plan.logical_ranks_for_pipeline_stage(stage))
                if placement.stage != stage or set(placement.ranks) != set(owners) or len(placement.ranks) != len(owners):
                    raise ValueError(f"{name}/{placement.op.name}: projection disagrees with PP owners")
                for rank in owners:
                    shard = distributed.rank_shard(name, placement.op.name, rank)
                    if (shard.rank.physical_rank != rank or shard.placement != placement
                            or len(shard.inputs) != len(placement.inputs)):
                        raise ValueError(f"{name}/{placement.op.name}: mismatched physical shard on rank {rank}")
                    intervals = shard.inputs[index].intervals
                    axis = parameter.axis
                    local_matrix = list(shape)
                    if axis is not None:
                        if type(axis) is not int or axis not in (-2, -1, 0, 1) or not intervals:
                            raise ValueError(f"{name}/{placement.op.name}: missing matrix shard on rank {rank}")
                        axis %= 2
                        previous = width = 0
                        for start, end in sorted(intervals):
                            if type(start) is not int or type(end) is not int or not previous <= start < end <= shape[axis]:
                                raise ValueError(f"{name}/{placement.op.name}: invalid weight intervals on rank {rank}")
                            previous = end
                            width += end - start
                        local_matrix[axis] = width
                    key = rank, parameter.value.name
                    storage = shape, axis, intervals
                    if key in seen:
                        if seen[key] != storage:
                            raise ValueError(f"{name}: incompatible shards for shared parameter {key}")
                        continue
                    seen[key] = storage
                    if block_fp8:
                        delta, changed = _glm_projection_storage(model, role, local_shape,
                            parameter, intervals, local_matrix)
                        changed_layout |= changed
                    else:
                        delta = (local_matrix[0] * local_matrix[1] - default_elements) * model.dtype_bytes
                    deltas[physical[rank]] += delta
    return tuple(deltas) if seen and (not block_fp8 or changed_layout) else ()


def _projection_shape(model, role, tp, layer):
    """Logical (out, in) and default local elements in the GQA inventory."""
    hidden = model.hidden_size
    q = model.num_attention_heads * model.head_dim
    if role == "qkv_proj":
        kv = model.num_key_value_heads * model.head_dim
        local_kv = model.kv_heads_per_tensor_parallel_rank(tp) * model.head_dim
        return (q + 2 * kv, hidden), (q // tp + 2 * local_kv) * hidden
    if role == "o_proj":
        return (hidden, q), hidden * (q // tp)
    if role == "router" and model.layer_uses_moe(layer):
        return (model.num_experts, hidden), model.num_experts * hidden
    if role in ("gate_up_proj", "down_proj") and not model.layer_uses_moe(layer):
        size = model.intermediate_size
        if role == "gate_up_proj":
            return (2 * size, hidden), 2 * (size // tp) * hidden
        return (hidden, size), hidden * (size // tp)
    raise NotImplementedError(f"{role} layer {layer}: explicit sharding needs a bound parameter inventory")


def model_weight_placements(model: ModelConfig, parallelism: ParallelConfig, *,
                            pipeline_layer_partition: tuple[int, ...] | None = None,
                            model_execution_version: str | None = None) -> tuple[dict, ...]:
    """Describe unquantized Qwen3/Llama parameter shards, checked against residency.

    Object identifiers are rank-local logical identities, not device addresses.
    Vocabulary shapes include the existing vocabulary padding contract.
    """
    if model.model_type not in ("qwen3", "llama", "qwen3_moe"):
        raise NotImplementedError("placement requires Qwen3, Qwen3MoE or Llama")
    from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import build_parallel_plan

    tp = parallelism.tensor_parallel_size
    plan = build_parallel_plan(parallelism, num_layers=model.num_hidden_layers, num_experts=model.num_experts,
        pipeline_layer_partition=pipeline_layer_partition)
    residencies = model_rank_residencies(model, parallelism, worker_role="colocated", parallel_plan=plan,
        pipeline_layer_partition=pipeline_layer_partition, model_execution_version=model_execution_version)
    h = model.hidden_size
    vocab = padded_vocab_size(model.vocab_size)
    q = model.num_attention_heads * model.head_dim
    kv = model.num_key_value_heads * model.head_dim
    rows = []
    for residency in residencies:
        rank = residency.rank
        tr = residency.tensor_parallel_rank
        expert_degree = parallelism.expert_tensor_parallel_size
        if parallelism.independent_expert_axis:
            expert_lane = tr
        elif parallelism.enable_expert_parallel:
            expert_lane = 0
        else:
            expert_lane = plan.rank_groups.for_rank("data_context", rank).index(rank) * tp + tr
        start = len(rows)

        def add(name, shape, axis=None, alias_of=None, *, shard_count=None, shard_rank=None, object_name=None, object_view=None):
            local = list(shape)
            interval = None
            if axis is not None:
                count = tp if shard_count is None else shard_count
                index = tr if shard_rank is None else shard_rank
                width = _require_divisible(shape[axis], count, name)
                interval = (index * width, (index + 1) * width)
                local[axis] = width
            elements = 1
            for dimension in local:
                elements *= dimension
            is_vocab = name in ("model.embed_tokens.weight", "lm_head.weight")
            logical_shape = (model.vocab_size, h) if is_vocab else shape
            rows.append({"rank": rank, "tensor_parallel_rank": tr,
                "pipeline_parallel_rank": residency.pipeline_parallel_rank,
                "parameter": name, "logical_shape": logical_shape, "storage_shape": shape, "local_shape": tuple(local),
                "dtype": model.weight_dtype, "shard_axis": axis, "shard_interval": interval,
                "shard_intervals": None if interval is None else (interval,),
                "placement_status": "alias" if alias_of is not None else "replicated" if axis is None else "tp_shard",
                "storage_kind": "alias" if alias_of is not None else "values", "metadata_for": None,
                "storage_bytes": 0 if alias_of is not None else elements * model.dtype_bytes,
                "object": f"rank:{rank}/{alias_of if alias_of is not None else (name if object_name is None else object_name)}",
                "object_view": object_view, "alias_of": alias_of, "object_byte_interval": None, "physical_address": None,
                "physical_layout": "unknown", "expert_parallel_rank": residency.expert_parallel_rank,
                "global_padding_elements": (vocab - model.vocab_size) * h if is_vocab else 0})

        if residency.embedding_bytes or model.tie_word_embeddings and residency.lm_head_bytes:
            add("model.embed_tokens.weight", (vocab, h), 0)
        for layer in range(residency.layer_start, residency.layer_end):
            prefix = f"model.layers.{layer}"
            add(prefix + ".input_layernorm.weight", (h,))
            add(prefix + ".post_attention_layernorm.weight", (h,))
            attn = prefix + ".self_attn"
            for name, width in (("q_proj", q), ("k_proj", kv), ("v_proj", kv)):
                # QKVParallelLinear replicates each KV-head shard over
                # TP/KV ranks once TP exceeds the global KV-head count.
                count = tp if name == "q_proj" else min(tp, model.num_key_value_heads)
                index = tr if name == "q_proj" else tr // max(1, tp // model.num_key_value_heads)
                add(attn + "." + name + ".weight", (width, h), 0,
                    shard_count=count, shard_rank=index,
                    object_name=attn + ".qkv_proj.weight", object_view=name)
            add(attn + ".o_proj.weight", (h, q), 1)
            if model.qk_norm:
                add(attn + ".q_norm.weight", (model.head_dim,))
                add(attn + ".k_norm.weight", (model.head_dim,))
            mlp = prefix + ".mlp"
            if model.layer_uses_moe(layer):
                add(mlp + ".gate.weight", (model.num_experts, h))
                for expert in range(model.num_experts):
                    if parallelism.enable_expert_parallel and plan.expert_to_shard[expert] != residency.expert_parallel_rank:
                        continue
                    expert_path = mlp + f".experts.{expert}"
                    for name in ("gate_proj", "up_proj"):
                        add(expert_path + "." + name + ".weight", (model.moe_intermediate_size, h), 0,
                            shard_count=expert_degree, shard_rank=expert_lane, object_name=mlp + ".experts.w13_weight",
                            object_view=f"expert={expert},projection={name}")
                    add(expert_path + ".down_proj.weight", (h, model.moe_intermediate_size), 1,
                        shard_count=expert_degree, shard_rank=expert_lane, object_name=mlp + ".experts.w2_weight",
                        object_view=f"expert={expert},projection=down_proj")
            else:
                for name in ("gate_proj", "up_proj"):
                    add(mlp + "." + name + ".weight", (model.intermediate_size, h), 0,
                        object_name=mlp + ".gate_up_proj.weight", object_view=name)
                add(mlp + ".down_proj.weight", (h, model.intermediate_size), 1)
        if residency.final_norm_bytes:
            add("model.norm.weight", (h,))
        if residency.lm_head_bytes and not model.tie_word_embeddings:
            add("lm_head.weight", (vocab, h), 0)
        elif model.tie_word_embeddings and residency.final_norm_bytes:
            add("lm_head.weight", (vocab, h), 0, "model.embed_tokens.weight")
        actual = sum(row["storage_bytes"] for row in rows[start:])
        if actual != residency.weight_resident_bytes:
            raise ValueError(f"dense placement rank {rank} disagrees with residency: {actual} != {residency.weight_resident_bytes}")
    return tuple(rows)


def dense_weight_placements(model: ModelConfig, parallelism: ParallelConfig) -> tuple[dict, ...]:
    """Compatibility entry point for the dense-only inventory."""
    if model.model_type not in ("qwen3", "llama") or model.num_experts:
        raise NotImplementedError("dense placement requires a dense Qwen3 or Llama")
    return model_weight_placements(model, parallelism)


def deployment_weight_placements(model: ModelConfig, deployment, *, v4_weight_storage_profile: str | None = None,
                                 model_execution_version: str | None = None) -> tuple[dict, ...]:
    """Bind supported whole-model placements to declared deployment pools.

    Physical ranks are deployment labels; no device UUID or address is inferred.
    Each colocated pool is an independent model instance.
    """
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import DeploymentPlan

    if not isinstance(deployment, DeploymentPlan):
        raise TypeError("weight placement requires a DeploymentPlan")
    if deployment.mode != "colocated":
        raise NotImplementedError("weight placement requires colocated instances")
    result = []
    for pool in deployment.worker_pools.values():
        if pool.role != "colocated":
            raise NotImplementedError("weight placement requires whole-model pools")
        if v4_weight_storage_profile is None:
            partition = tuple(pool.parallel_plan.layer_to_pipeline_stage.count(stage)
                for stage in range(pool.parallel_plan.config.pipeline_parallel_size))
            placements = model_weight_placements(model, pool.parallel_plan.config,
                pipeline_layer_partition=partition, model_execution_version=model_execution_version)
        else:
            if (v4_weight_storage_profile != "sm90_deepgemm_marlin" or model.model_type != "deepseek_v4"
                    or model_execution_version not in (None, "vllm_0_30_0")
                    or not HWSpec.source_contract_supported("vllm_0_30_sm90_deepgemm_marlin_storage", pool.hardware_id)):
                raise NotImplementedError("V4 placement requires explicit vLLM 0.30 SM90 DeepGEMM/Marlin source profile")
            placements = dsv4_postload_inventory_diagnostic(model, pool.parallel_plan.config)
            if any(row["placement_status"] == "unresolved" for row in placements):
                raise NotImplementedError("V4 source profile has unresolved placement")
            residencies = model_rank_residencies(model, pool.parallel_plan.config, worker_role="colocated",
                hardware_id=pool.hardware_id, model_execution_version="vllm_0_30_0",
                v4_weight_storage_profile=v4_weight_storage_profile)
            for residency in residencies:
                actual = sum(row["storage_bytes"] for row in placements if row["rank"] == residency.rank)
                if actual != residency.weight_resident_bytes:
                    raise ValueError("V4 placement disagrees with model residency")
        if v4_weight_storage_profile is None:
            from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges
            layer_ranges = pipeline_layer_ranges(model.num_hidden_layers,
                pool.parallel_plan.config.pipeline_parallel_size, partition)
        else:
            layer_ranges = pipeline_layer_ranges_for_model(model, pool.parallel_plan.config.pipeline_parallel_size)
        expected_stages = tuple(stage for stage, (start, end) in enumerate(layer_ranges) for _ in range(start, end))
        if pool.parallel_plan.layer_to_pipeline_stage != expected_stages:
            raise NotImplementedError("weight placement requires the model residency pipeline partition")
        for row in placements:
            logical_rank = row["rank"]
            physical_rank = pool.physical_rank_for_logical_rank(logical_rank)
            if v4_weight_storage_profile is not None:
                routed = row["placement_status"] == "routed_loader_geometry"
                storage_shape = row["storage_shape"] if routed else row["loader_shape"]
                local_shape = storage_shape
                if routed:
                    dimensions = list(row["logical_shape"])
                    dimensions[row["shard_axis"]] = sum(end - start for start, end in row["shard_intervals"])
                    local_shape = tuple(dimensions)
                name = row["parameter"]
                if name.endswith(".weight_scale_inv"):
                    storage_kind, metadata_for = "fp32_scale_per_128x128", name[:-len("weight_scale_inv")] + "weight"
                elif name.endswith("_weight_scale"):
                    storage_kind, metadata_for = "ue8m0_scale_per_32_input_values", name[:-len("_scale")]
                elif routed:
                    storage_kind, metadata_for = row["storage_kind"], None
                else:
                    storage_kind, metadata_for = "values", None
                intervals = row["shard_intervals"]
                represented_weight_shape = None
                represented_weight_intervals = None
                logical_shape = row["logical_shape"]
                if routed and metadata_for is not None:
                    represented_weight_shape = logical_shape
                    represented_weight_intervals = intervals
                    scale_shape = list(logical_shape)
                    scale_shape[-1] = _require_divisible(scale_shape[-1], 32, "MXFP4 scale input dimension")
                    logical_shape = tuple(scale_shape)
                    if row["shard_axis"] == len(scale_shape) - 1:
                        if any(start % 32 or end % 32 for start, end in intervals):
                            raise NotImplementedError("MXFP4 scale shard must align to 32 input values")
                        intervals = tuple((start // 32, end // 32) for start, end in intervals)
                    dimensions = list(logical_shape)
                    dimensions[row["shard_axis"]] = sum(end - start for start, end in intervals)
                    local_shape = tuple(dimensions)
                if not routed and intervals is None and row["shard_interval"] is not None:
                    intervals = (row["shard_interval"],)
                row = {**row, "tensor_parallel_rank": logical_rank, "pipeline_parallel_rank": 0,
                    "expert_parallel_rank": 0, "local_shape": local_shape,
                    "loader_shape": storage_shape, "storage_shape": None, "alias_of": None, "object_view": None,
                    "physical_layout": "unknown after post-load conversion",
                    "storage_profile": v4_weight_storage_profile, "object_byte_interval": None,
                    "storage_kind": storage_kind, "metadata_for": metadata_for, "shard_intervals": intervals,
                    "logical_shape": logical_shape, "represented_weight_shape": represented_weight_shape,
                    "represented_weight_shard_intervals": represented_weight_intervals,
                    "shard_interval": None if routed else row["shard_interval"]}
            result.append({**row, "instance": pool.name, "pool": pool.name,
                "hardware_id": pool.hardware_id, "physical_rank": physical_rank,
                "device_uuid": None,
                "object": f"pool:{pool.name}/{row['object']}"})
    return tuple(result)


def dsv4_routed_mxfp4_placements(model: ModelConfig, parallelism: ParallelConfig) -> tuple[dict, ...]:
    """V4 routed-expert loader tensors only; not a complete model inventory.

    The bound constructor profile is EP-off, with all experts on each TP rank.
    Returned shapes describe the source loader tensors, before Marlin repack.
    Gate and up intermediate slices are disjoint in the global fused parameter.
    """
    payload = dsv4_routed_loader_payload_bytes(model, parallelism)
    tp = parallelism.tensor_parallel_size
    experts = payload["experts_per_rank"]
    local_i = payload["intermediate_size_per_rank"]
    h = model.hidden_size
    total_i = model.moe_intermediate_size
    rows = []
    for rank in range(tp):
        lo, hi = rank * local_i, (rank + 1) * local_i
        entries = (
            ("w13_weight", "mxfp4", (experts, 2 * total_i, h),
             (experts, 2 * local_i, h // 2), ((lo, hi), (total_i + lo, total_i + hi)),
             payload["w13_packed_bytes_per_layer"], 1, "packed_values"),
            ("w2_weight", "mxfp4", (experts, h, total_i),
             (experts, h, local_i // 2), ((lo, hi),),
             payload["w2_packed_bytes_per_layer"], 2, "packed_values"),
            ("w13_weight_scale", "ue8m0", (experts, 2 * total_i, h),
             (experts, 2 * local_i, h // 32), ((lo, hi), (total_i + lo, total_i + hi)),
             payload["w13_ue8m0_bytes_per_layer"], 1, "scale_per_32_input_values"),
            ("w2_weight_scale", "ue8m0", (experts, h, total_i),
             (experts, h, local_i // 32), ((lo, hi),),
             payload["w2_ue8m0_bytes_per_layer"], 2, "scale_per_32_input_values"),
        )
        for layer in range(payload["layers"]):
            for suffix, dtype, logical, storage, intervals, size, axis, kind in entries:
                name = f"model.layers.{layer}.ffn.experts.{suffix}"
                rows.append({"rank": rank, "parameter": name, "logical_shape": logical,
                    "storage_shape": storage, "dtype": dtype, "shard_axis": axis,
                    "shard_intervals": intervals, "storage_bytes": size,
                    "object": f"rank:{rank}/{name}", "storage_kind": kind,
                    "padding": "none; unsupported when Marlin alignment would require padding",
                    "physical_layout": "loader tensor; post-load layout unknown",
                    "physical_address": None})
    return tuple(rows)


def dsv4_postload_inventory_diagnostic(model: ModelConfig, parallelism: ParallelConfig) -> tuple[dict, ...]:
    """Complete SM90 source-profile byte inventory, with explicit unresolved placement.

    This is a diagnostic toward placement, not a complete placement manifest:
    non-routed parameter shapes and global shard ownership have not been bound.
    It does not establish a selected runtime backend or available KV capacity.
    """
    source, element_bytes, loader_shapes = _dsv4_non_routed_loader_inventory(model, parallelism, attention_backend="flashmla")
    postload = _dsv4_sm90_postload_parameters(model, parallelism)
    routed = dsv4_routed_mxfp4_placements(model, parallelism)
    rows = []
    for rank in range(parallelism.tensor_parallel_size):
        for name, size in source.items():
            dtype = ("int32" if name.endswith(".gate.tid2eid") else
                "fp32" if element_bytes[name] == 4 or name.endswith(".weight_scale_inv") else
                "bf16" if element_bytes[name] == 2 else "fp8")
            is_vocab = name in ("model.embed_tokens.weight", "lm_head.weight")
            vocab_extent = padded_vocab_size(model.vocab_size) // parallelism.tensor_parallel_size
            logical_shape = (model.vocab_size, model.hidden_size) if is_vocab else None
            shard_axis = 0 if is_vocab else None
            interval = (rank * vocab_extent, (rank + 1) * vocab_extent) if is_vocab else None
            status = "vocab_shard" if is_vocab else "unresolved"
            intervals = None
            local_padding = 0
            # attention.py v0.30 uses disable_tp for fused Q/KV-A and a
            # replicated indexer Q projection; WQ-B/WO-A are column-parallel,
            # WO-B is row-parallel. Keep scale geometry in block coordinates.
            shape = loader_shapes[name]
            linear = name.rsplit(".", 1)[0]
            replicated = (name == "model.norm.weight" or name.startswith("model.hc_head_")
                or ".hc_attn_" in name or ".hc_ffn_" in name
                or name.endswith((".attn_norm.weight", ".ffn_norm.weight", ".attn.q_norm.weight", ".attn.kv_norm.weight",
                    ".ffn.gate.weight", ".ffn.gate.tid2eid", ".ffn.gate.e_score_correction_bias", ".attn.indexer.weights_proj.weight"))
                or ".compressor." in name)
            if shape is not None and (replicated or linear.endswith(".attn.fused_wqa_wkv") or linear.endswith(".attn.indexer.wq_b")):
                logical_shape, status = shape, "replicated"
            elif shape is not None and (linear.endswith(".attn.wq_b") or linear.endswith(".attn.wo_a") or linear.endswith(".attn.wo_b")):
                axis = 1 if linear.endswith(".attn.wo_b") else 0
                weight_shape = loader_shapes[linear + ".weight"]
                if not name.endswith(".weight_scale_inv") or weight_shape[axis] % 128 == 0:
                    global_shape = list(shape)
                    global_shape[axis] *= parallelism.tensor_parallel_size
                    logical_shape = tuple(global_shape)
                    shard_axis = axis
                    interval = (rank * shape[axis], (rank + 1) * shape[axis])
                    status = "tp_shard"
            elif name.endswith(".attn.attn_sink"):
                local_heads = model.num_attention_heads // parallelism.tensor_parallel_size
                logical_shape = (model.num_attention_heads,)
                shard_axis = 0
                interval = (rank * local_heads, (rank + 1) * local_heads)
                local_padding = shape[0] - local_heads
                status = "tp_shard"
            elif shape is not None and linear.endswith(".ffn.shared_experts.down_proj"):
                axis = 1
                weight_shape = loader_shapes[linear + ".weight"]
                if not name.endswith(".weight_scale_inv") or weight_shape[axis] % 128 == 0:
                    global_shape = list(shape)
                    global_shape[axis] *= parallelism.tensor_parallel_size
                    logical_shape, shard_axis = tuple(global_shape), axis
                    interval = (rank * shape[axis], (rank + 1) * shape[axis])
                    status = "tp_shard"
            elif shape is not None and linear.endswith(".ffn.shared_experts.gate_up_proj"):
                # MergedColumnParallelLinear stores rank-local gate then up.
                half = shape[0] // 2
                weight_shape = loader_shapes[linear + ".weight"]
                if shape[0] % 2 == 0 and (not name.endswith(".weight_scale_inv") or weight_shape[0] % 256 == 0):
                    global_half = half * parallelism.tensor_parallel_size
                    logical_shape = (2 * global_half, shape[1])
                    shard_axis = 0
                    intervals = ((rank * half, (rank + 1) * half),
                        (global_half + rank * half, global_half + (rank + 1) * half))
                    status = "tp_shard"
            rows.append({"rank": rank, "parameter": name, "dtype": dtype,
                "storage_bytes": postload[name], "source_loader_bytes": size,
                "local_elements": size // element_bytes[name], "loader_shape": loader_shapes[name],
                "logical_shape": logical_shape, "shard_axis": shard_axis, "shard_interval": interval,
                "shard_intervals": intervals, "local_padding_elements": local_padding,
                "global_padding_elements": (padded_vocab_size(model.vocab_size) - model.vocab_size) * model.hidden_size if is_vocab else None,
                "placement_status": status, "object": f"rank:{rank}/{name}",
                "physical_address": None})
        for row in routed:
            if row["rank"] == rank:
                rows.append({**row, "placement_status": "routed_loader_geometry",
                    "storage_bytes": postload[row["parameter"]],
                    "physical_layout": "post-load Marlin layout unknown"})
        expected = sum(postload.values())
        actual = sum(row["storage_bytes"] for row in rows if row["rank"] == rank)
        if actual != expected:
            raise ValueError(f"V4 diagnostic rank {rank} disagrees with post-load inventory: {actual} != {expected}")
    return tuple(rows)
