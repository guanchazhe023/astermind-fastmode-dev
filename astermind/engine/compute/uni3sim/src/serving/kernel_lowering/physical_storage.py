"""Storage contracts for the physical implementations used by Serving.

Inputs are already sharded. The caller owns layer placement, expert IDs,
lifetimes and the set of live operations. No device capacity enters here.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES
from astermind.engine.compute.uni3sim.src.serving.parallelism.ep import profile_expert_rows
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges, pipeline_layer_ranges_for_model
from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates
from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import glm_fp8_workspace_elements
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
    GLM_BLOCK_FP8_CONFIG_SHA256S, KIMI_K3_CONFIG_SHA256, ModelConfig, glm_fp8_expert_block,
    kimi_k3_execution_geometry_gap, load_k3_eagle_config,
)


@dataclass(frozen=True, slots=True)
class ExpertWeights:
    """Packed bytes of one local layer, with scales stored separately."""

    gate_up: int
    down: int
    gate_up_scales: int
    down_scales: int

    @classmethod
    def mxfp4(cls, experts, hidden, intermediate):
        """Two values per byte, one UE8M0 scale per group of 32 input values."""
        if (type(experts) is not int or experts < 0 or any(type(n) is not int or n <= 0 or n % 32
                for n in (hidden, intermediate))):
            raise ValueError("MXFP4 requires a local expert count and complete group32 matrices")
        elements = experts * hidden * intermediate
        return cls(elements, elements // 2, elements // 16, elements // 32)

    @classmethod
    def block_fp8(cls, experts, hidden, intermediate, block):
        if (type(experts) is not int or experts < 0 or type(block) is not int or block not in (32, 64, 128)
                or any(type(n) is not int or n <= 0 for n in (hidden, intermediate))):
            raise ValueError("block FP8 requires local expert dimensions and a supported scale tile")
        elements = experts * hidden * intermediate
        scales = experts * block_fp8_scale_bytes(intermediate, hidden, block)
        return cls(2 * elements, elements, 2 * scales, scales)


def block_fp8_scale_bytes(outputs, inputs, block=128):
    """One FP32 inverse scale per loaded tile (ordinary linear or routed expert)."""
    return -(-outputs // block) * -(-inputs // block) * 4


def glm_fp8_routed_backend(model, parallelism):
    """SM90 routed storage and workspace provider, separate from dense DeepGEMM."""
    degree = parallelism.expert_tensor_parallel_size
    block = glm_fp8_expert_block(model, degree)
    if block is None:
        if model.config_sha256 not in GLM_BLOCK_FP8_CONFIG_SHA256S:
            raise NotImplementedError("GLM FP8 payload requires the exact official GLM-5.2-FP8/GLM-5.3 config")
        raise NotImplementedError(f"GLM width={model.moe_intermediate_size}, expert TP={degree} "
                                  "needs integral shards and an FP8 block of at least 32")
    if block != 128:
        return "triton"
    if not parallelism.independent_expert_axis and (
            parallelism.data_parallel_size > 1 or parallelism.enable_expert_parallel):
        return "flashinfer_cutlass"
    return "deep_gemm"


def v4_storage_profile(hardware_id):
    """Choose reference packing only for unbound aggregate GPU projections."""
    if hardware_id is not None and HWSpec.source_contract_supported("aggregate_gpu_source_roofline", hardware_id):
        return "reference_fp8_mxfp4"
    if hardware_id is None or HWSpec.source_contract_supported("vllm_0_30_sm90_deepgemm_marlin_storage", hardware_id):
        return "sm90_deepgemm_marlin"
    return None


def glm_fp8_storage_profile(model, parallelism, *, hardware_id=None):
    if hardware_id is not None and HWSpec.source_contract_supported("aggregate_gpu_source_roofline", hardware_id):
        return "reference_block_fp8_loader"
    return {"deep_gemm": "sm90_deepgemm", "flashinfer_cutlass": "sm90_deepgemm_flashinfer_cutlass",
            "triton": "sm90_deepgemm_triton"}[glm_fp8_routed_backend(model, parallelism)]


def v41_postload_linears(parameters, shapes):
    """vLLM 0.30 SM90 ModelOpt MXFP8 default, excluding load-time temporaries."""
    # KMxfp8Static expands each 32x32 checkpoint scale across its 32
    # output rows. EmulationMxfp8LinearKernel replaces grouped wo_a
    # with BF16 at load and keeps the expanded E8M0 scale. All other
    # projections use prepare_mxfp8_layer_for_marlin, including its
    # minimum-area marlin_padded_nk tile and replacement (not a copy).
    for name in tuple(parameters):
        if not name.endswith(".weight_scale_inv"):
            continue
        prefix = name.removesuffix(".weight_scale_inv")
        weight = prefix + ".weight"
        n, k = shapes[weight]
        if prefix.endswith(".wo_a"):
            parameters[weight] = n * k * 2
        else:
            n, k = min(((-(-n // tn) * tn, -(-k // tk) * tk) for tn, tk in ((64, 128), (128, 64))),
                       key=lambda shape: (shape[0] * shape[1], sum(shape)))
            parameters[weight] = n * k
        del parameters[name]
        if k % 32:
            raise NotImplementedError("MXFP8 input width requires whole groups of 32")
        parameters[prefix + ".weight_scale"] = n * (k // 32)


def v41_linear_workspaces(parameters, source_multiprocessors):
    """One INT32 lock per SM for each ordinary Marlin projection."""
    return {path.removesuffix(".weight_scale") + ".workspace": source_multiprocessors * 4
            for path in parameters if path.endswith(".weight_scale") and not path.endswith(".wo_a.weight_scale")}


def uses_kimi_int4_marlin(model, config, hardware, runtime, launch_strategy):
    """vLLM 0.30 oracle/int_wna16.py, standard EP-off MarlinExperts.

    The pinned symmetric compressed-tensors checkpoints have no actorder,
    input quantization, expert bias or zero points. RDNA3 is HIP-only and
    TrtLlmMxint4ExpertsMonolithic requires SM100. Bind the next compatible
    default only for eager, unpadded shards admitting all three candidates.
    """
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
        KIMI_K2_CONFIG_SHA256, KIMI_K2_7_CODE_CONFIG_SHA256, is_kimi_k2_parallel_model_scope)

    tp = config.tensor_parallel_size
    return (runtime.model_execution_version == "vllm_0_30_0"
        and runtime.symbolic_forward_source == "vllm_0_30_k2_6_int4_sync_explicit_allreduce"
        and launch_strategy == "heuristic" and not runtime.graph_execution.enabled
        and hardware.supports_source_contract("vllm_0_30_kimi_int4_marlin")
        and not hardware.is_specification_projection and config.is_rank_local
        and config.pipeline_parallel_size == 1 and not config.enable_expert_parallel
        and not config.independent_expert_axis
        and model.config_sha256 in (KIMI_K2_CONFIG_SHA256, KIMI_K2_7_CODE_CONFIG_SHA256)
        and is_kimi_k2_parallel_model_scope(model, tp, 1)
        and model.weight_group_size == 32 and model.moe_intermediate_size // tp % 128 == 0
        and model.num_hidden_layers > model.num_dense_layers)


def marlin_workspace(model, expert_rows, hidden, intermediate, source_multiprocessors, *, legacy=False):
    """Modular BF16 arena, alignment and serial W13/W2 reduction scratch.

    Covers the modular K2 INT4 and V4/K3 MXFP4 sources. The W2
    reduction can be wider than W13 when the intermediate is sharded.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import marlin_alignment_geometry
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_operators import SymbolicV4RoutedExperts

    routes = expert_rows * model.num_experts_per_tok
    marlin_common = max(routes * max(intermediate, hidden), expert_rows * hidden) * 2
    marlin_workspace2 = routes * max(2 * intermediate, hidden) * 2
    if legacy:
        block, _ = marlin_alignment_geometry(expert_rows, model.num_experts_per_tok,
                                             model.num_experts, model.num_experts)
        blocks = (block,)
    else:
        # EP estimates M with ceil(M*localE/globalE) before choosing a block.
        # A full-E heuristic alone can miss that discontinuity. This is a
        # memory envelope, not a launch selector or provider decision.
        block = None
        blocks = (8, 16, 32, 48, 64)
        marlin_common = -(-marlin_common // 256) * 256
        marlin_workspace2 = -(-marlin_workspace2 // 256) * 256
    alternatives = []
    for candidate in blocks:
        capacity = routes + model.num_experts * (candidate - 1)
        if routes < model.num_experts:
            capacity = min(capacity, routes * candidate)
        elements = SymbolicV4RoutedExperts.scratch_elements(
            max(2 * intermediate, hidden), capacity, candidate, source_multiprocessors)
        alignment = (capacity * 4 + (-(-capacity // candidate)) * 4 + 4
            + (model.num_experts + 1) * 4 + source_multiprocessors * 4 * 4)
        alternatives.append((capacity, elements * 4, alignment))
    sorted_capacity = max(value[0] for value in alternatives)
    marlin_reduce = max(value[1] for value in alternatives)
    marlin_alignment = max(value[2] for value in alternatives)
    marlin_upper_bound = marlin_common + marlin_workspace2 + marlin_reduce + marlin_alignment
    return {
        "marlin_modular_arena_bytes": marlin_common + marlin_workspace2,
        "marlin_reduce_scratch_bytes": marlin_reduce,
        "marlin_alignment_bytes": marlin_alignment,
        "marlin_upper_bound_bytes": marlin_upper_bound,
        "marlin_block_size": block,
        "marlin_block_sizes_bound": blocks,
        "marlin_sorted_capacity": sorted_capacity,
    }


def deepgemm_padded_rows(rows, topk, local_experts, hidden, intermediate):
    """SM90 contiguous permutation before the two expert matrices."""
    alignment = 128
    if rows < alignment or (2 * intermediate) % alignment or hidden % alignment:
        raise NotImplementedError("GLM DeepGEMM workspace requires the aligned M>=128 source branch; Triton workspace is unbound")
    if not local_experts:
        return 0
    routed = rows * topk
    padded = routed + min(routed, local_experts) * (alignment - 1)
    return -(-padded // alignment) * alignment


def glm_workspace_bytes(backend, rows, topk, local_experts, hidden, intermediate):
    """One reusable BF16 arena. Output aliases workspace13, workspace2 overlaps it."""
    if backend == "flashinfer_cutlass":
        # FlashInferExperts.workspace_shapes returns (M,K), (0,), (M,K).
        return -(-(rows * hidden * 2) // 256) * 256
    if backend not in ("triton", "deep_gemm"):
        raise ValueError(f"unknown block FP8 storage implementation {backend!r}")
    if not local_experts:
        return 0
    routes = (deepgemm_padded_rows(rows, topk, local_experts, hidden, intermediate)
              if backend == "deep_gemm" and rows >= 128 else rows * topk)
    common, second = glm_fp8_workspace_elements(rows, routes, hidden, intermediate)
    return sum(-(-(view * 2) // 256) * 256 for view in (common, second))


def glm_workspace_startup(model, parallelism):
    """Whether to preallocate the arena, and the source of the declaration."""
    backend = glm_fp8_routed_backend(model, parallelism)
    independent = parallelism.independent_expert_axis and parallelism.enable_expert_parallel
    # CUTLASS and refined Triton request the arena at the expert invocation.
    source = {
        "flashinfer_cutlass": ("vLLM0.30 GLM FP8 FlashInfer CUTLASS workspace_shapes plus FlashInfer 0.6.18.post1 "
                               "getWorkspaceInfo and getWorkspaceDeviceBufferSizes temporary storage for rank-local experts; "),
        "triton": "vLLM0.30 GLM refined FP8 TritonExperts.workspace_shapes on DP-gathered rows; ",
        "deep_gemm": ("vLLM0.30 GLM FP8 M=1 Triton and maximum-M DeepGEMM workspace_shapes"
                      + (" with rank-local independent-EP expert ownership; " if independent else "; ")),
    }[backend]
    return backend == "deep_gemm", source + "one cross-layer 256B-rounded workspace plus maximum nonretained startup storage"


def _causal_copy_bounds(model, config, tokens):
    """CausalTokenLayout's distinct BF16 allocations for one ordered region."""
    cp = config.context_parallel_size
    if cp == 1:
        return {}
    # All contiguous copies in a permutation write the same backing.
    # Engram exchanges mHC streams. Other projections and select use H.
    streams = model.hc_mult if model.v41_semantics is not None else 1
    full = tokens * streams * model.hidden_size * model.dtype_bytes
    return {"pcp_gather": cp * full, "pcp_restore": full, "pcp_return": full}


def v4_context_workspace(model, parallelism, *, tokens, rows, logical, source_multiprocessors):
    """Physical PCP copies plus the reusable expert workspace for a validated V4 shard."""
    hidden = model.hidden_size
    marlin = marlin_workspace(model, rows, hidden, -(-logical // 128) * 128, source_multiprocessors)
    public = _causal_copy_bounds(model, parallelism, tokens)
    if not parallelism.independent_expert_axis:
        public.update(gather_hidden_weights_ids=rows * (hidden * 2 + model.num_experts_per_tok * 8),
                      expert_output=rows * hidden * 2, combine_and_finalize_copy=2 * tokens * hidden * 2)
    elif parallelism.enable_expert_parallel:
        public["expert_axis_output"] = rows * hidden * 2
    return {**marlin, "source_expert_physical_rows_upper_bound": rows,
            "distributed_public_tensor_components": public,
            "distributed_public_tensor_upper_bound_bytes": sum(public.values()),
            "activation_workspace_upper_bound_bytes": marlin["marlin_upper_bound_bytes"] + sum(public.values()),
            "scope": "additional conservative PCP row and Marlin allowance over the cold trace, "
                     "including possible overlap with storage already visible in that trace"}


def kimi_k3_local_expert_width(model, parallelism):
    """Physical W2 columns shared by post-load weights and Marlin scratch."""
    from astermind.engine.compute.uni3sim.src.serving.workload.shape_inference import infer_gemm_dimensions

    # KimiMoE pads each TP partition before any additional DP/PCP slicing.
    # Stage-local EP owns whole experts. Independent EP retains TP sharding.
    constructor_tp = (parallelism.tensor_parallel_size
                      if parallelism.independent_expert_axis or not parallelism.enable_expert_parallel else 1)
    _, _, padded = infer_gemm_dimensions(model, "experts.w2_weight", 1, tp_size=constructor_tp)
    lanes, partial = divmod(parallelism.expert_tensor_parallel_size, constructor_tp)
    if partial or not lanes or padded % lanes:
        raise ValueError("K3 physical expert intermediate requires whole padded shards")
    return padded // lanes


def uses_k3_call_workspaces(model, parallelism, hardware_id):
    """Ordinary TP stages with synchronous, logical BF16 expert intermediates."""
    return (model.kimi_k3_semantics is not None and not model.is_kimi_k31_pro
            and parallelism.is_rank_local and not parallelism.enable_expert_parallel
            and not parallelism.independent_expert_axis
            and parallelism.tensor_parallel_size > 1 and parallelism.pipeline_parallel_size > 1
            and HWSpec.source_contract_supported("aggregate_gpu_source_roofline", hardware_id))


def k3_logical_expert_bytes(model, parallelism, expert_rows):
    # BF16 gate/up, activation and routed output are conservatively live
    # together inside the modular expert call. No private provider scratch.
    routes = expert_rows * model.num_experts_per_tok
    shard = -(-model.moe_intermediate_size // parallelism.expert_tensor_parallel_size)
    latent = model.kimi_k3_semantics.routed_expert_hidden_size
    return routes * (3 * shard + latent) * DTYPE_BYTES[model.compute_dtype]


def k3_chunk_workspace(model, parallelism, tokens, max_requests):
    """KDA prefill call bound, local to one shard and the active packed rows."""
    source = model.kimi_k3_semantics
    heads = source.kda_num_heads // parallelism.tensor_parallel_size
    width = source.kda_head_dim
    bf16_matrix = tokens * heads * width * 2
    kda_intra = (2 * tokens * heads * 64 * 2
        + tokens * heads * 16 * 4)
    kda_other_phase_bound = (kda_intra + 7 * bf16_matrix
        + tokens * heads * width * 4 + 2 * heads * width * width * 4)
    chunks = (tokens + 63 * min(max_requests, tokens)) // 64
    kda_recurrent_live_bound = (
        6 * bf16_matrix + chunks * heads * width * width * 2
        + heads * width * width * 4 + tokens * heads * width * 4
        + tokens * heads * 64 * 2 + tokens * heads * 4
        + 2 * chunks * 8 + (max_requests + 1) * 8)
    return max(kda_other_phase_bound, kda_recurrent_live_bound), kda_recurrent_live_bound, chunks


def k31_query_head_alignment(hardware_id):
    """vLLM 0.30 BF16 FlashMLA query, output and LSE backing alignment."""
    if hardware_id is None:  # Device-independent reference uses the original SM90 layout.
        return 64
    return 128 if HWSpec.source_contract_supported(
        "vllm_0_30_flashmla_bf16_128_head_alignment", hardware_id) else 64


def _k3_eagle_storage(model, parallelism, tokens, requests, depth, max_model_len):
    """vLLM 0.30 DeepseekV2Eagle3Model and sequential SpecDecodeBaseProposer."""
    draft = load_k3_eagle_config()
    tp, sp = parallelism.tensor_parallel_size, parallelism.sequence_parallel_size
    h, vocab = draft["hidden_size"], draft["vocab_size"]
    if (model.config_sha256 != KIMI_K3_CONFIG_SHA256 or not depth
            or model.hidden_size != h or model.vocab_size != vocab or draft["draft_vocab_size"] != vocab
            or draft["num_attention_heads"] % tp or vocab % tp or draft["intermediate_size"] % tp
            or (parallelism.pipeline_parallel_size, parallelism.data_parallel_size,
                parallelism.context_parallel_size, parallelism.decode_context_parallel_size) != (1, 1, 1, 1)):
        raise NotImplementedError("K3 EAGLE3 needs its paired target, verification columns and PP1/DP1/CP1")
    aux = len(draft["eagle_config"]["eagle_aux_hidden_state_layer_ids"])
    q, kv = draft["q_lora_rank"], draft["kv_lora_rank"]
    nope, rope, v = draft["qk_nope_head_dim"], draft["qk_rope_head_dim"], draft["v_head_dim"]
    heads, mlp = draft["num_attention_heads"] // tp, draft["intermediate_size"] // tp
    # FC and DeepSeekV2FusedQkvAProjLinear disable TP. The unquantized
    # MLA W_UK_T / W_UV are transposed views of the local KV-B shard.
    weights = {
        "embed_tokens": 2 * (vocab // tp) * h,
        "lm_head": 2 * (vocab // tp) * h,
        "fc": 2 * h * aux * h,
        "rms_norms": 2 * (4 * h + q + kv),
        "fused_qkv_a_proj": 2 * (2 * h) * (q + kv + rope),
        "q_b_proj": 2 * heads * (nope + rope) * q,
        "kv_b_proj": 2 * heads * (nope + v) * kv,
        "o_proj": 2 * h * heads * v,
        "mlp": 2 * 3 * h * mlp,
    }
    hidden = 2 * tokens * h
    persistent = {
        "rope_cos_sin": 2 * draft["max_position_embeddings"] * rope,
        "input_ids": 4 * tokens, "positions": 8 * tokens, "slot_mapping": 8 * tokens,
        "hidden_states": hidden, "inputs_embeds": hidden,
        "arange": 4 * max(requests + 1, tokens), "backup_next_token_ids": 4 * requests,
    }
    # Target and draft execute sequentially. Bound live storage at capture
    # and again during the draft. In SP the split outputs retain the whole
    # gathered backing, including the padded tail. GPUModelRunner keeps its
    # concatenated auxiliary input while the proposer holds the FC result.
    local = -(-tokens // sp) * h * 2
    gathered = local * sp * (1 + aux)
    capture = aux * local
    if sp > 1:
        capture += (1 + aux) * local + aux * sp * local
    # The outer model holds input_embeds while the layer retains its
    # normalized embedding and the double-width attention input. The
    # residual aliases the proposer's persistent hidden_states. MLA keeps
    # QKV-A, normalized Q/KV latents, Q and the preallocated output alive.
    projections = q + kv + rope + q + kv + heads * (nope + rope + v)
    absorbed = heads * 2 * kv  # projected query and latent result
    expanded = heads * (nope + v + nope + rope + v)  # KV-B, K and fresh output
    attention = projections + max(absorbed, expanded, 2 * h)  # or O and TP reduction
    layer = 4 * hidden + 2 * tokens * max(attention, 3 * mlp)
    # FA3 flash_api.cpp varlen MQA allocates FP32 partial O/LSE for
    # every live query, even when dynamic splitting uses fewer partitions.
    # Bound the split count by the source cap and the 64-row K tiles.
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _FA3_MLA_DECODE_THRESHOLD
    context = model.max_position_embeddings if max_model_len is None else max_model_len
    if type(context) is not int or not 0 < context <= draft["max_position_embeddings"]:
        raise ValueError("K3 EAGLE3 requires a valid context extent")
    rows = min(tokens, requests * _FA3_MLA_DECODE_THRESHOLD)
    splits = min(128, -(-context // 64))
    mqa = 4 * heads * rows * (1 + (splits * (kv + 1) if splits > 1 else 0))
    # MLAContextPrefillBackend keeps the suffix O/LSE across expansion
    # of the gathered history. Only a single <=64K prefix chunk is bound.
    continued = 0
    if tokens > _FA3_MLA_DECODE_THRESHOLD and context > tokens:
        history = min(context, 65536)
        continued = (2 * history * (kv + rope + heads * (nope + v + nope + rope))
                     + tokens * heads * (2 * v + 2 * 4))
    caller = {
        "target_output_and_aux": gathered,
        "aux_concat_and_fc": (aux + 1) * hidden,
        "layer": layer,
        "attention_scratch": max(mqa, continued),
        "selected_hidden_and_positions": requests * (2 * h * 2 + 8),
        "logits": 2 * requests * (vocab // tp + 2 * vocab),
        # Four padded prepare outputs and the recursive INT32 input cast.
        "padded_inputs": requests * 4 * (4 + int(depth > 1)),
        # argmax returns INT64. K=1 is a view, K>1 also stacks the vectors.
        "candidate_ids": requests * depth * 8 * (1 + int(depth > 1)),
    }
    return {
        "eagle3_weight_bytes_by_component": weights,
        "eagle3_weight_bytes_per_rank": sum(weights.values()),
        "eagle3_weight_sharing": "separate embedding and head until torch.equal is proven per tensor",
        "eagle3_cache_bytes_per_token": 2 * (kv + rope),
        "eagle3_persistent_bytes": persistent,
        "eagle3_target_capture_extra_bytes": capture,
        "eagle3_draft_caller_bytes": caller,
    }


def kimi_k3_source_workspace_bytes(
    model: ModelConfig,
    parallelism: ParallelConfig,
    *,
    max_batched_tokens: int,
    max_requests: int,
    source_multiprocessors: int | None,
    pipeline_layer_partition: tuple[int, ...] | None = None,
    max_model_len: int | None = None,
    hardware_id: str | None = None,
    spec_depth: int = 0,
    eagle3: bool = False,
) -> dict[str, object]:
    """Conservative visible workspaces for the declared eager K3 source.

    A null source_multiprocessors selects logical expert activations only.
    Each TP worker runs KDA on its local heads. Distributed Marlin envelopes
    every source block size at the worker's padded expert width. Public
    communication tensors are deliberately added even if
    an executed activation witness already includes them. Compiler/provider
    state and other runtime reserves remain separate policy inputs.
    """
    if not isinstance(model, ModelConfig):
        raise TypeError("K3 source workspace requires normalized model metadata")
    source = model.kimi_k3_semantics
    if (source is None
            or model.compute_dtype != "bf16" or model.weight_dtype != "mxfp4"):
        raise NotImplementedError("K3 source workspace requires the exact BF16/MXFP4 text config")
    if not isinstance(parallelism, ParallelConfig):
        raise TypeError("K3 source workspace requires normalized parallelism")
    tp, dp, pp = (parallelism.tensor_parallel_size, parallelism.data_parallel_size,
        parallelism.pipeline_parallel_size)
    independent = parallelism.independent_expert_axis
    gap = kimi_k3_execution_geometry_gap(model, parallelism)
    if gap is not None:
        raise NotImplementedError(f"K3 source workspace requires valid shards ({gap})")
    ranges = (pipeline_layer_ranges(model.num_hidden_layers, pp, pipeline_layer_partition)
        if pipeline_layer_partition is not None else pipeline_layer_ranges_for_model(model, pp))
    for name, value in (("max_batched_tokens", max_batched_tokens), ("max_requests", max_requests)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"K3 source workspace {name} must be positive")
    if source_multiprocessors is not None and (type(source_multiprocessors) is not int or source_multiprocessors <= 0):
        raise ValueError("K3 source workspace source_multiprocessors must be positive")

    tokens = max_batched_tokens
    # KimiK3KDADecode and its prefill subclass project and retain state
    # locally. TP only reduces the output after the recurrent calculation.
    kda_upper_bound, kda_recurrent_live_bound, chunks = k3_chunk_workspace(
        model, parallelism, tokens, max_requests)

    latent = source.routed_expert_hidden_size
    lanes = dp * parallelism.context_parallel_size
    legacy = tp == lanes == 1 and not parallelism.enable_expert_parallel
    # The dispatcher, independently of shared weight sharding, determines
    # how many physical rows (including padded tails) enter Marlin.
    expert_rows = profile_expert_rows(model, parallelism, tokens)
    if source_multiprocessors is None:
        expert_bytes = k3_logical_expert_bytes(model, parallelism, expert_rows)
        expert_workspace = {"logical_expert_activation_bytes": expert_bytes}
    else:
        local_width = kimi_k3_local_expert_width(model, parallelism)
        expert_workspace = marlin_workspace(model, expert_rows, latent, local_width, source_multiprocessors,
                                             legacy=legacy)
        expert_bytes = expert_workspace["marlin_upper_bound_bytes"]
    distributed = {}
    if lanes > 1 and not independent:
        distributed = {
            "gather_latent_weights_ids": expert_rows * (latent * 2 + model.num_experts_per_tok * 8),
            "expert_output": expert_rows * latent * 2,
            "combine_and_finalize_copy": 2 * tokens * latent * 2,
        }
    if independent and parallelism.enable_expert_parallel:
        distributed["expert_axis_output"] = expert_rows * latent * 2
    if tp > 1:
        # Fresh latent reduction/norm output plus shared/output hidden
        # branches are bounded at full local tokens even under model SP.
        distributed["latent_reduce_and_norm"] = 2 * tokens * latent * 2
        distributed["shared_and_output_hidden"] = 4 * tokens * model.hidden_size * 2
    distributed.update(_causal_copy_bounds(model, parallelism, tokens))
    distributed_bytes = sum(distributed.values())

    from astermind.engine.compute.uni3sim.src.serving.workload.traced_sampling import vllm030_worker_storage_bytes
    worker_allocations = vllm030_worker_storage_bytes(tokens=max_batched_tokens,
        max_requests=max_requests, inputs_embeds_size=model.hidden_size, dtype="bf16")
    if model.is_kimi_k31_pro:
        worker_allocations["dsa_topk_indices"] = max_batched_tokens * model.index_topk * DTYPE_BYTES["int32"]
    worker_persistent = sum(worker_allocations.values())
    if type(spec_depth) is not int or not 0 <= spec_depth <= 127 or spec_depth and pp != 1:
        raise ValueError("K3 verification workspace requires PP1 and a valid MLA query width")
    if type(eagle3) is not bool:
        raise TypeError("K3 EAGLE3 selection must be boolean")
    draft = {}
    if eagle3:
        draft = _k3_eagle_storage(model, parallelism, tokens, max_requests, spec_depth, max_model_len)
        worker_persistent += sum(draft["eagle3_persistent_bytes"].values())
    verification = {}
    if spec_depth:
        # Bound the public buffers in _calc_spec_decode_metadata and
        # sample_padded_raw_logits. Input IDs, accepted counts and starts
        # already belong to VLLM030WorkerStorage. Sum the short-lived ports
        # conservatively with the measured-in-the-trace prefill live set.
        rows = min(tokens, max_requests * (spec_depth + 1))
        verification = {
            "selected_and_normalized_bf16_hidden": 2 * rows * model.hidden_size * 2,
            # BF16 local logits, all-gather, reorder and selected logits.
            "bf16_logits": 4 * rows * model.vocab_size * 2,
            # Raw + working target logits or both bonus casts.
            "fp32_logits": 2 * rows * model.vocab_size * 4,
            # Selected rows, target/bonus indices, two prefix vectors,
            # selected IDs, shifted indices, drafts, sampled IDs and argmax.
            "indices_and_feedback": (6 * rows + 2 * max_requests) * 4 + rows * 8,
        }
    sparse_bytes = [0] * pp
    gather = 0
    if model.is_kimi_k31_pro and max_model_len is not None:
        if type(max_model_len) is not int or not 0 < max_model_len <= model.max_position_embeddings:
            raise ValueError("K3 sparse workspace requires a valid constructor context")
        # trace_kimi_k3_forward retains one padded BF16 query per DSA
        # stage. The distinct indexer arena holds both aligned FP8 gather
        # ports from _fp8_indexer_gather_workspace at compression ratio one.
        local_heads = model.num_attention_heads // tp
        alignment = k31_query_head_alignment(hardware_id)
        query = tokens * (-(-local_heads // alignment) * alignment) * (model.kv_lora_rank + model.qk_rope_head_dim) * 2
        gather = sum(-(-(40 * max_model_len * width) // 256) * 256 for width in (model.index_head_dim, 4))
        sparse_bytes = [query + gather if "gated_dsa" in source.layer_attention_types[first:end] else 0
                        for first, end in ranges]
    pipeline_persistent = [0]
    pipeline_transient = [0]
    if pp > 1:
        pipeline_persistent, pipeline_transient = [], []
        hidden_matrix = max_batched_tokens * model.hidden_size * 2
        for stage, (start, end) in enumerate(ranges):
            received_blocks = -(-start // source.attention_residual_block_size)
            model_blocks = -(-end // source.attention_residual_block_size)
            pipeline_persistent.append(0 if stage == 0 else (1 + received_blocks) * hidden_matrix)
            transient = (1 + model_blocks) * hidden_matrix
            if tp == 1 and stage > 0:
                # The shared PP receive loop retains its last `received`
                # residual tensor across run_stage, including every block.
                transient += received_blocks * hidden_matrix
            if tp > 1 and stage > 0:
                # A lane's wire is a view into a full receive allocation.
                # Both full receive and full all-gather outputs coexist.
                transient += 2 * (1 + received_blocks) * hidden_matrix
            pipeline_transient.append(transient)
    rank_stages = tuple(rank_coordinates(parallelism, rank).pipeline
                        for rank in range(parallelism.worker_count))
    sparse_bytes = tuple(sparse_bytes[stage] for stage in rank_stages)
    pipeline_persistent = tuple(pipeline_persistent[stage] for stage in rank_stages)
    pipeline_transient = tuple(pipeline_transient[stage] for stage in rank_stages)
    pipeline_p2p = max(persistent + transient for persistent, transient in zip(
        pipeline_persistent, pipeline_transient, strict=True))
    return {
        "kda_chunk_upper_bound_bytes": kda_upper_bound,
        "kda_recurrent_live_bound_bytes": kda_recurrent_live_bound,
        "kda_varlen_chunk_upper_bound": chunks,
        **expert_workspace,
        **draft,
        "activation_workspace_upper_bound_bytes": kda_upper_bound + expert_bytes + distributed_bytes
            + sum(verification.values()),
        **({"verification_workspace_bytes": verification, "spec_depth": spec_depth} if spec_depth else {}),
        "distributed_public_tensor_upper_bound_bytes": distributed_bytes,
        "distributed_public_tensor_components": distributed,
        "source_expert_physical_rows_upper_bound": expert_rows,
        "worker_persistent_bytes": worker_persistent,
        "sparse_workspace_bytes_by_rank": (None if model.is_kimi_k31_pro and max_model_len is None else
            sparse_bytes),
        "indexer_workspace_bytes_by_rank": tuple(gather if size else 0 for size in sparse_bytes),
        "pipeline_p2p_working_bytes": pipeline_p2p,
        "pipeline_intermediate_persistent_bytes_by_rank": pipeline_persistent,
        "pipeline_transient_upper_bound_bytes_by_rank": pipeline_transient,
        "scope": "visible eager source workspace envelope; declared runtime/compiler/provider reserves remain separate",
    }


def uses_block_fp8_startup(model: ModelConfig) -> bool:
    """Block-quantized DSA owns source activation and constructor reserves."""
    return (model.attention_layout == "dsa_mla" and model.weight_dtype == "fp8"
            and bool(model.quantized_weight_targets))


class MissingPoolMemoryPolicy(ValueError):
    """No binding applies. Contradictory or invalid inputs are separate errors."""


def _workspace_compute_units(device, workspace):
    """Aggregate throughput alone cannot determine per-unit scratch storage."""
    if not hasattr(device, "num_compute_units"):
        raise MissingPoolMemoryPolicy(
            f"{device.hardware_id}: {workspace} workspace requires scheduling.num_compute_units")
    return device.num_compute_units


def _k3_tp_receive(name):
    return name.endswith((":receive:hidden_states", ":receive:residual"))


def _pipeline_transient(name):
    # A TP receiver first takes a wire slice into a full tensor, then
    # gathers into a second full tensor. Both typed receive ports belong
    # to the PP envelope. Runner buffers and copy nodes are distinct.
    return (":receive:" in name and ":pp-" in name
            or _k3_tp_receive(name)
            or name.endswith((":block-residual", ":pipeline:prefix-add", ":output-attn-res")))


def _k31_indexer_arena(name):
    return name.endswith(":k31.indexer.workspace")


def _k31_reserved_storage(name):
    # The first indexer arena is retained at its full constructor size.
    # Distinct growth allocations and the separate sparse output stay live.
    return _pipeline_transient(name) or _k31_indexer_arena(name)


@dataclass(frozen=True, slots=True)
class RankWorkspace:
    """Storage outside the caller trace, with its overlap rule for a live witness."""

    retained: int
    temporary: int
    pipeline_retained: int | None
    pipeline_temporary: int | None
    indexer_retained: int = 0

    def __post_init__(self):
        if ((self.pipeline_retained is None) != (self.pipeline_temporary is None)
                or any(type(n) is not int or n < 0 for n in (self.retained, self.temporary))
                or type(self.indexer_retained) is not int or not 0 <= self.indexer_retained <= self.retained
                or self.indexer_retained and self.pipeline_retained is None
                or self.pipeline_retained is not None and any(type(n) is not int or not 0 <= n <= total
                    for n, total in ((self.pipeline_retained, self.retained), (self.pipeline_temporary, self.temporary)))):
            raise ValueError("invalid live or retained workspace byte counts")

    def reconcile(self, peak, record):
        if self.pipeline_temporary is None:
            return peak + self.temporary, {}
        # The startup trace excludes residual views only when a separate
        # pipeline envelope owns them. Preserve the PP1 caller witness.
        overlap = sum(item["size_bytes"] for item in record["peak_live_storage"]
                      if _pipeline_transient(item["allocation_id"])) if self.pipeline_temporary else 0
        indexer = 0
        if self.indexer_retained:
            arenas = tuple(item["size_bytes"] for item in record["peak_live_storage"]
                           if _k31_indexer_arena(item["allocation_id"]))
            if len(arenas) > 1 or arenas and arenas[0] != self.indexer_retained:
                raise ValueError("K3.1 live indexer arena disagrees with its retained workspace")
            if arenas:
                indexer = arenas[0]
        return peak - overlap - indexer + self.temporary, dict(
            indexer_workspace_witness_bytes=indexer,
            pipeline_transient_witness_bytes=overlap,
            pipeline_intermediate_persistent_bytes=self.pipeline_retained,
            pipeline_transient_upper_bound_bytes=self.pipeline_temporary)


@dataclass(frozen=True, slots=True)
class ExecutionWorkspace:
    """Bind a source report once, in local worker order, before HBM accounting."""

    ranks: tuple[RankWorkspace, ...]
    communication: int
    common_temporary: int
    evidence: Mapping

    @classmethod
    def bind(cls, values, count):
        required = {"activation_workspace_upper_bound_bytes", "pipeline_p2p_working_bytes", "worker_persistent_bytes"}
        if (type(count) is not int or count <= 0 or not isinstance(values, Mapping)
                or not required <= set(values)
                or any(type(values[k]) is not int or values[k] < 0 for k in required)):
            raise ValueError("normal source capacity requires explicit nonnegative workspace bounds")
        persistent = values["worker_persistent_bytes"]
        temporary = values["activation_workspace_upper_bound_bytes"]
        communication = values["pipeline_p2p_working_bytes"]
        names = ("pipeline_intermediate_persistent_bytes_by_rank", "pipeline_transient_upper_bound_bytes_by_rank")
        if not any(name in values for name in names):
            if "sparse_workspace_bytes_by_rank" in values or "indexer_workspace_bytes_by_rank" in values:
                raise ValueError("sparse workspace requires ranked storage")
            return cls((RankWorkspace(persistent, temporary, None, None),) * count, communication, temporary, values)
        if not all(name in values for name in names):
            raise ValueError("ranked PP capacity requires both persistent and transient bounds")

        def valid(rows):
            return (isinstance(rows, tuple) and len(rows) == count
                    and all(type(n) is int and n >= 0 for n in rows))

        held, peak = (values[name] for name in names)
        if not valid(held) or not valid(peak):
            raise ValueError("ranked PP capacity requires one nonnegative bound per local rank")
        if max(a + b for a, b in zip(held, peak, strict=True)) != communication:
            raise ValueError("ranked PP working storage disagrees with its aggregate bound")
        # Older explicit reports predate the sparse indexer.
        sparse = values["sparse_workspace_bytes_by_rank"] if "sparse_workspace_bytes_by_rank" in values else (0,) * count
        if not valid(sparse):
            raise ValueError("sparse workspace requires a nonnegative byte count per rank")
        indexers = (values["indexer_workspace_bytes_by_rank"]
                    if "indexer_workspace_bytes_by_rank" in values else (0,) * count)
        if not valid(indexers) or any(i > s for i, s in zip(indexers, sparse, strict=True)):
            raise ValueError("indexer workspace must fit inside each rank's sparse workspace")
        ranks = tuple(RankWorkspace(persistent + a + size, temporary + b, a, b, index)
                      for a, b, size, index in zip(held, peak, sparse, indexers, strict=True))
        return cls(ranks, 0, temporary, values)


@dataclass(frozen=True, slots=True)
class PhysicalStorage:
    """The implementation's weight layout and additional live storage, independent of policy."""

    weight_profile: str | None
    workspace: ExecutionWorkspace | None

    def __post_init__(self):
        if self.weight_profile is not None and (not isinstance(self.weight_profile, str) or not self.weight_profile):
            raise ValueError("physical weight storage requires a nonempty profile")
        if self.workspace is not None and not isinstance(self.workspace, ExecutionWorkspace):
            raise TypeError("physical storage requires a bound execution workspace")

    @property
    def reference(self):
        return self.weight_profile in ("reference_block_fp8_loader", "reference_fp8_mxfp4")

    def evidence(self):
        if self.workspace is None:
            return {}
        return {"source_workspace_budget": self.workspace.evidence}


def resolve_physical_storage(model, parallelism, hardware, *, max_model_len, max_batched_tokens,
                             max_requests, pipeline_layer_partition, k3_spec_depth=0, k3_eagle3=False):
    """Resolve the same local geometry for configured envelopes and traced workers."""
    if type(k3_eagle3) is not bool:
        raise TypeError("K3 EAGLE3 selection must be boolean")
    if k3_eagle3 and (model.kimi_k3_semantics is None
            or not hardware.supports_source_contract("vllm_0_30_kimi_k3_eagle3")):
        raise NotImplementedError("K3 EAGLE3 storage requires the H200 K3 source")
    if model.kimi_k3_semantics is not None:
        units = None if hardware.is_aggregate_gpu_projection else _workspace_compute_units(hardware, "Marlin expert")
        workspace = kimi_k3_source_workspace_bytes(model, parallelism, max_batched_tokens=max_batched_tokens,
            max_requests=max_requests, max_model_len=max_model_len, source_multiprocessors=units,
            pipeline_layer_partition=pipeline_layer_partition, hardware_id=hardware.hardware_id,
            spec_depth=k3_spec_depth, eagle3=k3_eagle3)
        if uses_k3_call_workspaces(model, parallelism, hardware.hardware_id):
            if units is not None:
                raise ValueError("logical K3 call storage cannot stand in for Marlin workspaces")
            # The caller now owns the entire temporary peak. Keep component
            # bounds as evidence, but only persistent runner buffers remain
            # outside the sweep. These are distinct from per-step receives.
            held = workspace["pipeline_intermediate_persistent_bytes_by_rank"]
            workspace.update(
                scope="K3 logical scratch and public tensors swept at their calls; runner buffers retained",
                caller_managed_workspace=True,
                activation_workspace_upper_bound_bytes=0,
                pipeline_p2p_working_bytes=max(held),
                pipeline_transient_upper_bound_bytes_by_rank=(0,) * len(held))
        return PhysicalStorage(None, ExecutionWorkspace.bind(workspace, parallelism.worker_count))
    if model.attention_layout == "dsv4_sparse_mla":
        return PhysicalStorage(v4_storage_profile(hardware.hardware_id), None)
    if uses_block_fp8_startup(model):
        return PhysicalStorage(glm_fp8_storage_profile(model, parallelism, hardware_id=hardware.hardware_id), None)
    return PhysicalStorage(None, None)


def validate_storage_source(pool, *, version, model_execution_version, block_fp8, reference, v4):
    if block_fp8 and (version != "0.30.0" or model_execution_version != "vllm_0_30_0"
            or not reference and not HWSpec.source_contract_supported("vllm_0_30_sm90_block_fp8_storage", pool.hardware_id)):
        raise MissingPoolMemoryPolicy(f"{pool.name}: block-FP8 storage requires the vLLM 0.30.0 SM90 source, "
            f"got {pool.hardware_id}, Scheduler {version}, model {model_execution_version}")
    if v4 and (version != "0.30.0" or model_execution_version != "vllm_0_30_0"
            or not reference and not HWSpec.source_contract_supported("vllm_0_30_sm90_deepgemm_marlin_storage", pool.hardware_id)):
        raise MissingPoolMemoryPolicy(f"{pool.name}: V4 storage requires the vLLM 0.30.0 SM90 source or "
            "an analytical whole-device projection, "
            f"got {pool.hardware_id}, Scheduler {version}, model {model_execution_version}")


def resolve_startup_implementation(model, pool, hardware, *, deployment, scheduler, model_execution_version,
                                   launch_strategy, replay_only, layer_partition):
    """Only analytical whole-device projections can stand in for a native layout."""
    device = None if hardware is None else hardware[pool.hardware_id]
    projected = (device is not None and device.is_aggregate_gpu_projection
                 and deployment == pool.role == "colocated" and launch_strategy == "heuristic")
    validate_storage_source(pool, version=scheduler["version"], model_execution_version=model_execution_version,
        block_fp8=uses_block_fp8_startup(model), reference=projected,
        v4=model.attention_layout == "dsv4_sparse_mla" and not replay_only)
    if replay_only:
        return PhysicalStorage(None, None)
    if device is None and (model.kimi_k3_semantics is not None or model.attention_layout == "dsv4_sparse_mla"):
        raise MissingPoolMemoryPolicy(f"{pool.name}: missing deployed hardware for worker residency")
    if device is None and uses_block_fp8_startup(model):
        return PhysicalStorage(glm_fp8_storage_profile(model, pool.parallel_plan.config,
                                                      hardware_id=pool.hardware_id), None)
    return resolve_physical_storage(model, pool.parallel_plan.config, device,
        max_model_len=scheduler["max_model_len"], max_batched_tokens=scheduler["max_batched_tokens"],
        max_requests=scheduler["max_requests"], pipeline_layer_partition=layer_partition,
        k3_spec_depth=scheduler["k3_spec_depth"] if "k3_spec_depth" in scheduler else 0,
        k3_eagle3=scheduler["k3_eagle3"] if "k3_eagle3" in scheduler else False)
