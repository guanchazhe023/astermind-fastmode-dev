"""Framework control contracts and source-specific execution requirements.

Physical rank ownership and transfer requirements come from the distributed
graph. Scheduler control and versioned source selection retain their own
input and evidence checks.
"""

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec

from .deployment_plan import SourceDeployment, DeploymentPlan
from .deployment_config import worker_role_operator_group, worker_role_phase

from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
    DEEPSEEK_V4_FLASH_CONFIG_SHA256,
    DEEPSEEK_V41_FLASH_CONFIG_SHA256,
    ModelConfig,
    is_validated_qwen3_moe_ep2_model_scope,
    is_qwen3_moe_source_model_scope,
    is_kimi_k2_parallel_model_scope,
)


def is_whole_model_pool(deployment, pool):
    """P, D and independent replicas all own their complete model program.

    This only answers the placement question. Version, dtype, launch, KV
    transport and collective support are still checked by their own owners.
    Capture identity is scoped by pool, rank and key in the executor.
    """
    if deployment.mode == "colocated":
        return pool.role == "colocated"
    return deployment.mode == "pd_disagg" and pool.role in ("prefill", "decode")


def is_deepseek_parallel_source_scope(pool, model, *, model_execution_version, symbolic_forward_source, graph_enabled):
    """Versioned complete V3/V4 target TP/DP/EP/PP source geometry only.

    This admits source construction, without accepting operator prices,
    native GPU workers, normal memory budgets or model accuracy.
    """
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (is_deepseek_v3_parallel_model_scope,
        is_deepseek_v3_data_parallel_model_scope, is_deepseek_v4_parallel_model_scope,
        is_deepseek_v4_data_parallel_model_scope)
    if not isinstance(model, ModelConfig) or type(graph_enabled) is not bool:
        return False
    config = pool.parallel_plan.config
    if (graph_enabled or len(pool.ranks) != config.worker_count
            or (config.context_parallel_size != 1 and model.attention_layout != "dsv4_sparse_mla")):
        return False
    if pool.role != "colocated":
        # The ordinary V3 program uses the same whole-target TP/PP stages
        # at either endpoint. V4 has a distinct cache and admission protocol.
        if (model.model_type != "deepseek_v3" or pool.role not in ("prefill", "decode")
                or not config.single_tensor_group_per_stage or config.enable_expert_parallel):
            return False
    if model.model_type == "deepseek_v3":
        if model_execution_version != "vllm_0_27_1" or symbolic_forward_source != "vllm_0_27_1_deepseek_v3_sync_fp8":
            return False
        local, distributed = is_deepseek_v3_parallel_model_scope, is_deepseek_v3_data_parallel_model_scope
    elif model.model_type in ("deepseek_v4", "deepseek_v41"):
        if (not (HWSpec.source_contract_supported("vllm_0_30_symbolic_v4_sparse", pool.hardware_id)
                 or (model.v41_semantics is not None or config.data_parallel_size == 1)
                 and HWSpec.source_contract_supported(
                     "aggregate_gpu_source_roofline", pool.hardware_id))
                or model_execution_version != "vllm_0_30_0" or symbolic_forward_source != "vllm_0_30_v4_sync_fp8_ds_mla"):
            return False
        local, distributed = is_deepseek_v4_parallel_model_scope, is_deepseek_v4_data_parallel_model_scope
    else:
        return False
    return (distributed(model, config) if config.data_parallel_size > 1 else
        local(model, config.tensor_parallel_size, config.pipeline_parallel_size, expert_parallel=config.enable_expert_parallel))


def kimi_k3_runtime_source_gap(pool, model, runtime_inputs):
    """Return the first unbound source fact, independently of device pricing."""
    from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import (
        K3_DEFAULT_TAIL, KIMI_K3_FORWARD_SOURCE, KIMI_K31_PRO_FORWARD_SOURCE, ForwardInputs)
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import kimi_k3_execution_geometry_gap

    if not isinstance(runtime_inputs, ForwardInputs) or not isinstance(model, ModelConfig):
        return "requires typed model and runtime inputs"
    if model.model_type != "kimi_linear" or model.kimi_k3_semantics is None:
        return "requires the hybrid KDA/MLA checkpoint"
    expected = KIMI_K31_PRO_FORWARD_SOURCE if model.is_kimi_k31_pro else KIMI_K3_FORWARD_SOURCE
    if runtime_inputs.model_execution_version != "vllm_0_30_0" or runtime_inputs.symbolic_forward_source != expected:
        return f"requires vllm_0_30_0 and {expected}"
    if (runtime_inputs.graph_execution.enabled or runtime_inputs.mtp_draft_sampling_source is not None
            or runtime_inputs.mtp_proposer_execution_source is not None):
        return "requires eager execution without speculative decoding"
    plan = pool.parallel_plan
    config = plan.config
    if pool.role != "colocated" or len(pool.ranks) != config.worker_count:
        return "requires a colocated worker for every physical rank"
    gap = kimi_k3_execution_geometry_gap(model, config)
    if gap is not None:
        return gap
    stages = plan.layer_to_pipeline_stage
    if (plan.num_layers != model.num_hidden_layers or plan.num_experts != model.num_experts
            or len(stages) != model.num_hidden_layers or stages != tuple(sorted(stages))
            or set(stages) != set(range(config.pipeline_parallel_size))):
        return "requires the checkpoint layers and experts on nonempty contiguous pipeline stages"
    local_heads = model.kimi_k3_semantics.kda_num_heads // config.tensor_parallel_size
    if runtime_inputs.k3_kda_decode_backend == "native" and local_heads not in (12, 24, 48, 96):
        return f"native KDA decode requires 12, 24, 48 or 96 local heads, got {local_heads}"
    if config.expert_tensor_parallel_size == 1:
        tiers = (None,)
    elif not config.independent_expert_axis and config.data_parallel_size > 1:
        tiers = (K3_DEFAULT_TAIL, "ALLREDUCE_OVERLAP")
    else:
        tiers = (K3_DEFAULT_TAIL, "ALLREDUCE_OVERLAP", "COLUMN_PARALLEL")
    if runtime_inputs.k3_latent_tail_tier not in tiers:
        return f"requires latent tier in {tiers}, got {runtime_inputs.k3_latent_tail_tier!r}"
    return None


def is_kimi_k3_runtime_source_scope(pool, model, runtime_inputs):
    return kimi_k3_runtime_source_gap(pool, model, runtime_inputs) is None


def uses_vllm030_ascend_platform(hardware: HWSpec) -> bool:
    """Select the model plugin only for device execution, never for a specification projection."""
    return not hardware.is_specification_projection and hardware.supports_source_contract("vllm_0_30_ascend_platform")


def require_k3_checkpoint_support(hardware: HWSpec, model: ModelConfig) -> None:
    """Check the resolved vLLM quantizer before checking individual expert kernels."""
    # KimiK3ForConditionalGenerationConfig rewrites compressed-tensors to
    # mxfp4 before Platform.verify_quantization. A registered ModelSlim
    # W4A16_MXFP4 scheme does not register the mxfp4 checkpoint interface.
    if (uses_vllm030_ascend_platform(hardware) and not model.is_kimi_k31_pro
            and model.kimi_k3_semantics is not None and model.weight_dtype == "mxfp4"):
        raise NotImplementedError(
            f"{hardware.hardware_id}: vLLM-Ascend 0.30.0 NPUPlatform does not accept the "
            "Kimi K3 checkpoint's normalized mxfp4 quantization (group32 FP4 weights, BF16 activations)")


def is_dspark_runtime_source_scope(pool, model, runtime_inputs):
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_deepseek_v4_parallel_model_scope, is_deepseek_v4_data_parallel_model_scope
    config = pool.parallel_plan.config
    mapping = pool.parallel_plan.layer_to_pipeline_stage
    return (pool.hardware_id == "nvidia_h200" and pool.role == "colocated"
        and runtime_inputs.symbolic_forward_source == "vllm_0_30_v4_dspark"
        and not runtime_inputs.graph_execution.enabled and config.context_parallel_size == config.sequence_parallel_size == 1
        and len(pool.ranks) == config.worker_count and pool.parallel_plan.num_layers == len(mapping) == model.num_hidden_layers
        and pool.parallel_plan.num_experts == model.num_experts and mapping == tuple(sorted(mapping))
        and set(mapping) == set(range(config.pipeline_parallel_size))
        and (is_deepseek_v4_data_parallel_model_scope(model, config) if config.data_parallel_size > 1 else
            is_deepseek_v4_parallel_model_scope(model, config.tensor_parallel_size, config.pipeline_parallel_size,
                expert_parallel=config.enable_expert_parallel)))


def gqa_eager_source(hardware_id):
    """Select a pinned platform program or a logical eager reference."""
    from astermind.engine.compute.uni3sim.src.serving.workload.rope_dispatch import pinned_rope_runtime

    if HWSpec.source_contract_supported("aggregate_gpu_source_roofline", hardware_id):
        # Only the eager source graph and its storage semantics are used.
        return "cuda_eager_inplace"
    return {"vllm_ascend": "vllm_ascend_eager", "vllm_cuda_in_tree": "cuda_eager_inplace",
            "vllm_metax": "cuda_eager_inplace"}[pinned_rope_runtime(hardware_id)]


def vllm011_dense_device_scope(hardware_id, dtype, tp, pp):
    """Existing 0.11 CUDA runner domains, independent of the CPU scheduler."""
    # The SM90 port of this release implements BF16 TP1/2 on a whole
    # decoder only. The original SM80 runner also owns FP16 and PP.
    return (HWSpec.source_contract_supported("vllm_0_11_sm80_model_runner", hardware_id)
            or (HWSpec.source_contract_supported("vllm_0_11_sm90_model_runner", hardware_id)
                and dtype == "bf16" and tp in (1, 2) and pp == 1))


def versioned_gqa_ep2_geometry(model, config):
    """Shared geometry of the older CUDA, MACA and Ascend EP2 programs."""
    return (is_validated_qwen3_moe_ep2_model_scope(model) and model.num_experts in (2, 128)
        and config.tensor_parallel_size == config.expert_parallel_size == 2
        and config.enable_expert_parallel and config.is_rank_local and config.pipeline_parallel_size == 1)


def _has_cuda_gqa_embedding(hardware_id):
    return HWSpec.source_contract_supported("vllm_0_30_symbolic_vocab_embedding", hardware_id)


def _embedding_component(hardware_id, version, tp):
    if tp == 1:
        return "embedding"
    if version == "vllm_0_30" and _has_cuda_gqa_embedding(hardware_id):
        return "vocab_embedding"
    return "masked_embedding"


def _gqa_sampling_dtype(hardware_id, version, dtype):
    """The original SM80 runner and the 0.30 source also implement FP16 sampling."""
    return dtype == "bf16" or (dtype == "fp16" and (version == "vllm_0_30" or (
        version == "vllm_0_11" and HWSpec.source_contract_supported("vllm_0_11_sm80_model_runner", hardware_id))))


def gqa_device_program(hardware_id, scheduler_version, *, dtype="bf16", model=None, parallelism=None):
    """Resolve the device program independently of deployment combinations."""
    if scheduler_version not in ("0.11.0", "0.30.0"):
        raise ValueError(f"unsupported vLLM Scheduler version {scheduler_version!r}")
    if dtype not in ("bf16", "fp16"):
        raise NotImplementedError(f"{hardware_id} has no {dtype} GQA sampling source")
    if (model is None) != (parallelism is None):
        raise ValueError("GQA source placement requires both model and parallelism")
    if model is not None and (model.compute_dtype != dtype or model.attention_layout != "standard_gqa"):
        raise ValueError("GQA source placement conflicts with model layout or dtype")
    tp = 1 if parallelism is None else parallelism.tensor_parallel_size
    # Vendor runners for the older scheduler expose BF16 sampling only.
    # The control plane can also drive the independent 0.30 device program.
    version = "vllm_0_30"
    if scheduler_version == "0.11.0":
        for candidate in ("vllm_0_18", "vllm_0_24", "vllm_0_11"):
            if (_gqa_sampling_dtype(hardware_id, candidate, dtype)
                    and HWSpec.source_contract_supported(f"{candidate}_symbolic_plain_greedy", hardware_id)):
                version = candidate
                break
    embedding = _embedding_component(hardware_id, version, tp)
    gaps = [part for part in (embedding, "logits_boundary", "plain_greedy")
            if not HWSpec.source_contract_supported(f"{version}_symbolic_{part}", hardware_id)]
    if gaps:
        raise NotImplementedError(f"{hardware_id} has no {version} GQA source: missing {', '.join(gaps)}")
    return gqa_eager_source(hardware_id), version


def validate_v4_nextn(model, depth):
    """Match the native ordinary V4 proposer, independently of DSpark."""
    if (model.config_sha256 != DEEPSEEK_V4_FLASH_CONFIG_SHA256
            or model.mtp_architecture != "deepseek_mtp" or depth != model.num_mtp_layers):
        raise ValueError("vLLM 0.30 ordinary NextN requires V4 Flash with one native draft layer and depth 1")


def v4_mhc_deep_gemm(model, devices, *, compute, declared, dspark):
    """Resolve the vLLM 0.30 CUDA distribution's optional mHC projection.

    envs.py enables the bundled provider by default. DSpark has a separate
    disabled-source contract. Operator Roofline needs no optional launches.
    An ordinary broadcast still calls the pinned symbol with the flag off.
    """
    if declared is not None and type(declared) is not bool:
        raise TypeError("V4 mHC DeepGEMM declaration must be boolean")
    if dspark or compute == "operator_roofline" or any(hw.roofline_only for hw in devices):
        return False if declared is None else declared
    if compute not in ("two_step", "impl_aware_roofline"):
        raise ValueError("unknown V4 compute model")
    if not devices or not all(hw.supports_source_contract("vllm_0_30_symbolic_mhc") for hw in devices):
        raise NotImplementedError("V4 mHC requires the vLLM 0.30 TileLang program on each device")
    available = all(hw.supports_source_contract("sm90_tf32_hc_prenorm_gemm_impl") for hw in devices)
    if not available and (model.v41_semantics is None or declared):
        raise NotImplementedError("V4 mHC requires the pinned DeepGEMM tf32_hc_prenorm_gemm symbol")
    return available if declared is None else declared


def mla_model_source(model, *, draft_depth=0, draft_model=None):
    """Bind the existing MLA device program, sampler and model execution version."""
    from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import KIMI_K3_FORWARD_SOURCE, KIMI_K31_PRO_FORWARD_SOURCE

    if model.is_dspark_draft:
        raise ValueError("DSpark is a draft only. Select its target as model and bind mtp.draft_model")
    if draft_model is not None:
        from astermind.engine.compute.uni3sim.src.serving.workload.model_config import validate_dspark_pair
        validate_dspark_pair(model, draft_model)
        if draft_depth != draft_model.dspark_block_size:
            raise ValueError("DSpark depth must match its registered block size")
        return "vllm_0_30_v4_dspark", "vllm_0_30_V2_greedy", "vllm_0_30_0"
    if model.attention_layout == "dsv4_sparse_mla":
        if draft_depth:
            validate_v4_nextn(model, draft_depth)
        return "vllm_0_30_v4_sync_fp8_ds_mla", "vllm_0_30_plain_greedy_bf16", "vllm_0_30_0"
    if draft_depth and model.attention_layout == "mla" and model.weight_dtype == "fp8":
        raise NotImplementedError(
            "FP8 MLA MTP requires an explicit causal attention source and per-pass draft token IDs. "
            "The vLLM 0.27.1 padded draft program supports colocated execution only")
    if draft_depth and (model.attention_layout != "dsa_mla" or model.weight_dtype != "fp8"):
        raise NotImplementedError("ordinary draft admission requires the block-FP8 DSA target and draft source")
    if model.compute_dtype != "bf16":
        raise NotImplementedError(f"no ordinary MLA sampler for {model.compute_dtype}")
    if model.kimi_k3_semantics is not None:
        source = KIMI_K31_PRO_FORWARD_SOURCE if model.is_kimi_k31_pro else KIMI_K3_FORWARD_SOURCE
    elif model.attention_layout == "mla" and model.weight_dtype == "mixed_int4_bf16":
        source = "vllm_0_30_k2_6_int4_sync_explicit_allreduce"
    elif model.attention_layout == "mla" and model.weight_dtype == "fp8":
        return ("vllm_0_27_1_deepseek_v3_sync_fp8", "vllm_0_27_1_plain_greedy_bf16", "vllm_0_27_1")
    elif model.attention_layout == "dsa_mla" and model.weight_dtype in ("bf16", "fp8"):
        source = f"vllm_0_30_v32_{model.weight_dtype}_sync_explicit_allreduce"
    else:
        raise NotImplementedError(f"no ordinary MLA program for {model.model_id} "
                                  f"({model.attention_layout}, {model.weight_dtype})")
    sampler = "vllm_0_30_rejection_raw_logits_bf16" if draft_depth else "vllm_0_30_plain_greedy_bf16"
    return source, sampler, "vllm_0_30_0"


def gqa_model_source(hardware_id: str, scheduler_version: str, dtype: str, *,
                     model=None, parallelism=None) -> tuple[str, str, str]:
    """Return the eager model program, sampler and model source version."""
    source, version = gqa_device_program(hardware_id, scheduler_version, dtype=dtype,
                                         model=model, parallelism=parallelism)
    return source, f"{version}_plain_greedy_{dtype}", f"{version}_0"


def gqa_source_for_version(hardware_id: str, model_execution_version: str, dtype: str) -> tuple[str, str]:
    """Check an explicit device version against the source selected by every entry."""
    if model_execution_version == "vllm_0_30_0":
        release = "0.30.0"
    elif model_execution_version in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0"):
        release = "0.11.0"
    else:
        raise NotImplementedError(f"unsupported GQA model execution version {model_execution_version!r}")
    if not _gqa_sampling_dtype(hardware_id, model_execution_version.removesuffix("_0"), dtype):
        raise NotImplementedError(f"{model_execution_version} has no {dtype} GQA sampling source on {hardware_id}")
    source, sampler, version = gqa_model_source(hardware_id, release, dtype)
    if version != model_execution_version:
        raise NotImplementedError(
            f"{hardware_id} requires {version} for this GQA device program, got {model_execution_version}; legacy fallback is forbidden")
    return source, sampler


def validate_qwen3_moe_expert_group(model: ModelConfig, config) -> None:
    """Qwen3MoeSparseMoeBlock checks TP even when experts use EP."""
    if not is_qwen3_moe_source_model_scope(model):
        raise NotImplementedError("Qwen3MoE requires unquantized BF16 routed layers, SiLU and default RoPE")
    if config.tensor_parallel_size > model.num_experts:
        raise NotImplementedError("Qwen3MoE source requires TP <= the number of experts")


def validate_gqa_source_layout(pool, model: ModelConfig) -> None:
    """Validate physical GQA inputs independently of sampling, capture and scheduling."""
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import validate_gqa_parallelism

    plan = pool.parallel_plan
    if len(pool.ranks) != plan.config.worker_count:
        raise ValueError(f"{pool.name}: physical worker count disagrees with GQA deployment")
    if plan.num_layers != model.num_hidden_layers or plan.num_experts != model.num_experts:
        raise ValueError(f"{pool.name}: GQA layer/expert counts disagree with the model")
    pipeline_layer_ranges_for_plan(plan, num_layers=model.num_hidden_layers)
    validate_gqa_parallelism(model, plan.config)
    if model.num_experts:
        validate_qwen3_moe_expert_group(model, plan.config)


def gqa_embedding_source(hardware_id, model_execution_version, tp):
    """Resolve the first stage's actual local, masked or fused embedding."""
    version = model_execution_version.removesuffix("_0")
    component = _embedding_component(hardware_id, version, tp)
    if not HWSpec.source_contract_supported(f"{version}_symbolic_{component}", hardware_id):
        raise NotImplementedError(f"{hardware_id} lacks the {version} {component} source for TP{tp}")
    return component


def is_kimi_k2_rank_local_source_scope(pool, model):
    """Eager K2 text source geometry; device lowering remains a separate gate."""
    config = pool.parallel_plan.config
    return (pool.role in ("colocated", "prefill", "decode")
        and config.single_tensor_group_per_stage and len(pool.ranks) == config.worker_count
        and is_kimi_k2_parallel_model_scope(model, config.tensor_parallel_size,
            config.pipeline_parallel_size, expert_parallel=config.enable_expert_parallel))



def is_kimi_k2_data_parallel_source_scope(pool, model, *, model_execution_version, symbolic_forward_source, graph_enabled):
    """Versioned eager K2 DP source geometry, separate from all pricing gates."""
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_kimi_k2_data_parallel_model_scope
    config = pool.parallel_plan.config
    mapping = pool.parallel_plan.layer_to_pipeline_stage
    return (type(graph_enabled) is bool and not graph_enabled
        and model_execution_version == "vllm_0_30_0"
        and symbolic_forward_source == "vllm_0_30_k2_6_int4_sync_explicit_allreduce"
        and pool.role == "colocated"
        and len(pool.ranks) == config.worker_count and len(mapping) == model.num_hidden_layers
        and mapping == tuple(sorted(mapping)) and set(mapping) == set(range(config.pipeline_parallel_size))
        and is_kimi_k2_data_parallel_model_scope(model, config))

def is_glm_fp8_mtp_rank_local_source_scope(pool, model):
    """Whole-block stage EP cache/source geometry for the declared MTP program."""
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_glm_mtp_tensor_model_scope
    config = pool.parallel_plan.config
    mapping = pool.parallel_plan.layer_to_pipeline_stage
    return (pool.hardware_id == "nvidia_h200" and pool.role == "colocated" and config.is_rank_local
        and config.enable_expert_parallel and model.weight_dtype == "fp8"
        and len(pool.ranks) == config.worker_count and pool.parallel_plan.num_experts == model.num_experts
        and pool.parallel_plan.num_layers == model.num_hidden_layers == len(mapping)
        and mapping == tuple(sorted(mapping)) and set(mapping) == set(range(config.pipeline_parallel_size))
        and is_glm_mtp_tensor_model_scope(model, config.tensor_parallel_size, expert_parallel=True))


def is_glm_fp8_rank_local_source_scope(pool, model: ModelConfig) -> bool:
    """Whole-block FP8 TP/PP source with optional stage-local expert ownership."""
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_glm_fp8_tensor_model_scope
    config = pool.parallel_plan.config
    mapping = pool.parallel_plan.layer_to_pipeline_stage
    return (is_glm_fp8_tensor_model_scope(model, config.tensor_parallel_size)
        and (HWSpec.source_contract_supported("vllm_0_30_glm_packed_mla", pool.hardware_id)
             or HWSpec.source_contract_supported("aggregate_gpu_source_roofline", pool.hardware_id)
             and pool.role == "colocated" and not config.enable_expert_parallel)
        and config.single_tensor_group_per_stage
        and (not config.enable_expert_parallel or config.expert_parallel_size == config.tensor_parallel_size
             and pool.parallel_plan.num_experts == model.num_experts)
        and len(pool.ranks) == config.worker_count and len(mapping) == model.num_hidden_layers
        and config.pipeline_parallel_size <= model.num_hidden_layers
        and mapping == tuple(sorted(mapping)) and set(mapping) == set(range(config.pipeline_parallel_size)))


def is_glm_fp8_data_parallel_source_scope(pool, model: ModelConfig) -> bool:
    """Exact ordinary FP8 target DP placement; source/provider gates remain."""
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_glm_fp8_data_parallel_model_scope
    config = pool.parallel_plan.config
    mapping = pool.parallel_plan.layer_to_pipeline_stage
    return (HWSpec.source_contract_supported("vllm_0_30_glm_packed_mla", pool.hardware_id)
        and pool.role == "colocated" and is_glm_fp8_data_parallel_model_scope(model, config)
        and len(pool.ranks) == config.worker_count and pool.parallel_plan.num_experts == model.num_experts
        and pool.parallel_plan.num_layers == len(mapping) == model.num_hidden_layers
        and mapping == tuple(sorted(mapping)) and set(mapping) == set(range(config.pipeline_parallel_size)))


def is_glm_fp8_eager_expert_pool(pool, model: ModelConfig, runtime) -> bool:
    """Ordinary V3.2 expert shards are independent of attention KV storage."""
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import flashinfer_fp8_partition_limitation
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import GLM_BLOCK_FP8_CONFIG_SHA256S, GLM_MOE_DSA_5_3_CONFIG_SHA256

    # Keep the existing draft identity. Matching target layers alone cannot
    # establish the combined target and draft program.
    if ((runtime.glm_target_num_speculative_tokens or runtime.mtp_draft_sampling_source is not None)
            and model.config_sha256 != GLM_MOE_DSA_5_3_CONFIG_SHA256):
        return False
    config = pool.parallel_plan.config
    if (pool.role not in ("colocated", "prefill", "decode")
            or model.config_sha256 not in GLM_BLOCK_FP8_CONFIG_SHA256S):
        return False
    if not HWSpec.source_contract_supported("bf16_fp8_expert_source_launch_binding", pool.hardware_id):
        # The SM90 EP operand contract covers whole experts with deferred
        # quantization. It cannot bind Triton, drafts or cross-DP dispatch.
        if (not HWSpec.source_contract_supported("flashinfer_sm90_block_fp8_ep_math", pool.hardware_id)
                or not config.enable_expert_parallel or not runtime.uses_glm_packed_index_groups()
                or config.data_parallel_size != 1
                or runtime.glm_target_num_speculative_tokens or runtime.mtp_draft_sampling_source is not None):
            return False
    if (config.enable_expert_parallel
            and flashinfer_fp8_partition_limitation(model.num_experts, config.expert_parallel_size) is not None):
        return False
    if config.independent_expert_axis and config.enable_expert_parallel:
        # A replicated backbone feeds its own complete token shard to
        # every owner. CUTLASS consumes whole, equally partitioned experts.
        return (config.expert_tensor_parallel_size == 1
            and runtime.glm_target_num_speculative_tokens == 0 and runtime.mtp_draft_sampling_source is None)
    if config.context_parallel_size > 1:
        # PCP prepares BF16 rows and routes before the same complete-expert
        # CUTLASS invocation. The expert group never includes another PP stage.
        return (config.enable_expert_parallel
            and is_glm_fp8_distributed_source_scope(pool, model) and runtime.uses_glm_packed_index_groups()
            and runtime.glm_target_num_speculative_tokens == 0)
    if config.data_parallel_size > 1:
        # NoDPEP does not implement dispatch over a flattened TP x DP group.
        return config.enable_expert_parallel and is_glm_fp8_data_parallel_source_scope(pool, model)
    return is_glm_fp8_rank_local_source_scope(pool, model)


def is_glm_fp8_rank_local_cutlass_source_scope(pool, model: ModelConfig, runtime) -> bool:
    """vLLM 0.30 CUDA CUTLASS on each block-FP8 expert rank, after any dispatch."""
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_glm53_fp8_dp_mtp_model_scope

    config = pool.parallel_plan.config
    mtp = (runtime.glm_target_num_speculative_tokens == 5
        and runtime.mtp_draft_sampling_source == "vllm_0_30_legacy_full_logits_greedy"
        and runtime.target_sampling_source == "vllm_0_30_rejection_raw_logits_bf16")
    return (is_glm_fp8_eager_expert_pool(pool, model, runtime) and config.enable_expert_parallel
        and runtime.glm_rank_local_cutlass_experts
        and runtime.model_execution_version == "vllm_0_30_0" and runtime.serving_framework == "vllm"
        and runtime.vllm_model_runner is None and not runtime.graph_execution.enabled
        and runtime.symbolic_forward_source == "vllm_0_30_v32_fp8_sync_explicit_allreduce"
        and (runtime.glm_target_num_speculative_tokens == 0 and runtime.mtp_draft_sampling_source is None
            or mtp and runtime.attention_cache_dtype == "fp8_ds_mla"
            and (config.is_rank_local or is_glm53_fp8_dp_mtp_model_scope(model, config))
            or config.is_rank_local and runtime.glm_k5_target_without_draft()))


def is_glm_fp8_cuda_tp8_graph_source_scope(pool, model: ModelConfig, runtime) -> bool:
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import GLM_BLOCK_FP8_CONFIG_SHA256S

    config = pool.parallel_plan.config
    # The captured fused TP reduction and norm consume all rows on each rank.
    # Its capture slots cannot stand in for eager sequence shards.
    return (pool.hardware_id == "nvidia_h200" and config.is_rank_local and runtime.uses_glm_tp8_full_decode()
            and model.config_sha256 in GLM_BLOCK_FP8_CONFIG_SHA256S
            and runtime.graph_execution.device_version in (None, runtime.model_execution_version)
            and pool.role == "colocated" and is_glm_fp8_rank_local_source_scope(pool, model)
            and config.tensor_parallel_size == len(pool.ranks) == 8 and config.pipeline_parallel_size == 1
            and config.expert_parallel_size == 1 and not config.enable_expert_parallel)


def glm_fp8_cuda_dp_graph_limitation(pool, model: ModelConfig, runtime) -> str | None:
    """Check V1 dispatch independently of the step's actual capture bucket."""
    config = pool.parallel_plan.config
    graph = runtime.graph_execution
    if (runtime.model_execution_version != "vllm_0_30_0" or runtime.serving_framework != "vllm"
            or runtime.vllm_model_runner is not None
            or runtime.symbolic_forward_source != "vllm_0_30_v32_fp8_sync_explicit_allreduce"
            or graph.device_version not in (None, runtime.model_execution_version)):
        return "synchronized FP8 target dispatch requires the vLLM 0.30 V1 CUDA runner"
    if config.independent_expert_axis or config.data_parallel_size == 1 or pool.role != "colocated":
        return "synchronized dispatch requires colocated replicas with a shared data group"
    if config.context_parallel_size > 1:
        # vLLM 0.30 CudaPlatform.check_and_update_config and VllmConfig:
        # even the V2 PCP runner cannot join a CUDA data group.
        return "vLLM 0.30 CUDA rejects PCP > 1 with DP > 1 and implements PCP only in V2"
    if config.decode_context_parallel_size > 1:
        # FlashMLASparseMetadataBuilder needs an LSE for every query.
        if model.num_attention_heads // config.tensor_parallel_size >= 32:
            return "vLLM 0.30 FlashMLA sparse DCP without PCP requires mixed FP8 with fewer than 32 local heads"
        return "DCP analytical attention needs dynamic key intervals and partial softmax merges outside capture"
    if config.enable_expert_parallel and config.sequence_parallel_size not in (1, config.tensor_parallel_size):
        return "the FP8 expert dispatch requires SP1 or a split across the entire TP group"
    if (model.attention_layout != "dsa_mla" or model.kv_lora_rank != 512
            or model.qk_rope_head_dim != 64 or model.index_head_dim != 128
            or model.num_attention_heads // config.tensor_parallel_size > 64 or model.index_topk % 128
            or runtime.glm_prefill_attention_source != "force_sparse_mqa"):
        return "sparse MQA requires 512+64 MLA, 128-wide index keys, aligned top-k and at most 64 local heads"
    if not is_glm_fp8_data_parallel_source_scope(pool, model):
        return "missing distributed FP8 target source for this hardware, layer partition or projection shards"
    if not graph.enabled and (config.pipeline_parallel_size > 1 or runtime.attention_cache_dtype != "fp8_ds_mla"):
        return "uncaptured V1 coordination requires one stage and packed FP8 MLA"
    if runtime.glm_graph_max_requests is None:
        return "V1 dispatch needs the scheduler request limit for decode keys and index workspace"
    if (graph.configured_mode not in ("NONE", "FULL_AND_PIECEWISE", "PIECEWISE", "FULL_DECODE_ONLY")
            or graph.uniform_decode_query_len != 1 or runtime.glm_target_num_speculative_tokens
            or runtime.mtp_draft_sampling_source is not None):
        return "FlashMLA FULL requires uniform one-token target-only decode"
    return None


def is_glm_fp8_cuda_dp_graph_source_scope(pool, model: ModelConfig, runtime) -> bool:
    return glm_fp8_cuda_dp_graph_limitation(pool, model, runtime) is None


def is_glm_dp4_flashmla_injection_scope(deployment, model: ModelConfig, runtime) -> bool:
    """Captured DP4 runtime eligible for partial injection of FlashMLA geometry."""
    if deployment.mode != "colocated" or len(deployment.worker_pools) != 1:
        return False
    pool, = deployment.worker_pools.values()
    config = pool.parallel_plan.config
    return (runtime.graph_execution.uniform_decode_mode == "FULL" and runtime.attention_cache_dtype == "fp8_ds_mla"
        and config.data_parallel_size == 4 and config.pipeline_parallel_size == 1
        and config.expert_parallel_size == 8 and model.num_attention_heads // config.tensor_parallel_size == 32
        and is_glm_fp8_cuda_dp_graph_source_scope(pool, model, runtime))


def validate_observed_launch_scope(deployment: DeploymentPlan, model: ModelConfig, runtime) -> None:
    """Reject incompatible source programs before allocating a scheduler.

    A compatible deployment still needs the kernel owner's per-call evidence.
    """
    if model.model_type == "glm_moe_dsa" and not is_glm_dp4_flashmla_injection_scope(deployment, model, runtime):
        raise NotImplementedError(
            f"{model.model_id} has no matching observed evidence for this deployment. "
            "The H200 FlashMLA observations cover only TP2/DP4/EP8 full-graph decode "
            "with four live rows per replica and MTP disabled. "
            "Use prediction.launch=heuristic for source-derived launches. "
            "You can keep prediction.compute=two_step.")


def _glm_bf16_shards(model, config):
    """Backbone and shared weights use TP. Routed weights use the expert tensor group."""
    tp = config.tensor_parallel_size
    return (model.model_type == "glm_moe_dsa" and model.attention_layout == "dsa_mla"
        and model.compute_dtype == model.weight_dtype == "bf16"
        and not model.num_attention_heads % tp and not model.hidden_size % tp
        and not model.intermediate_size % tp and not (model.moe_intermediate_size * model.num_shared_experts) % tp
        and not model.moe_intermediate_size % config.expert_tensor_parallel_size
        and not (-(-model.vocab_size // 64) * 64) % tp)


def is_glm_bf16_tensor_source_scope(pool, model: ModelConfig) -> bool:
    """A single tensor group, including a local backbone of independent EP."""
    config = pool.parallel_plan.config
    return (_glm_bf16_shards(model, config) and config.single_tensor_group_per_stage
        and len(pool.ranks) == config.tensor_parallel_size and config.pipeline_parallel_size == 1)


def is_glm_bf16_pipeline_source_scope(pool, model: ModelConfig) -> bool:
    """Static placement domain; current attention-program dependencies are runtime checks."""
    config = pool.parallel_plan.config
    if (not _glm_bf16_shards(model, config) or config.pipeline_parallel_size <= 1
            or config.context_parallel_size != 1 or len(pool.ranks) != config.worker_count):
        return False
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import separate_sequence_backbone
    if separate_sequence_backbone(config):
        # Explicit SP requires a real gather fabric and a complete PP path.
        if (not {"all_gather", "all_reduce"} <= {c.operation for c in pool.collectives}
                or {(edge.source_stage, edge.destination_stage) for edge in pool.pipeline_p2p}
                != {(i, i+1) for i in range(config.pipeline_parallel_size-1)}):
            return False
    assignments = pool.parallel_plan.layer_to_pipeline_stage
    for stage in range(config.pipeline_parallel_size):
        layers = tuple(index for index, owner in enumerate(assignments) if owner == stage)
        if not layers or layers != tuple(range(layers[0], layers[-1] + 1)):
            return False
    return True


def is_glm_pcp_source_scope(pool, model: ModelConfig) -> bool:
    return pool.parallel_plan.config.context_parallel_size > 1 and is_glm_distributed_source_scope(pool, model)


def is_glm_fp8_distributed_source_scope(pool, model: ModelConfig) -> bool:
    """Select the row-distributed backbone before binding its expert provider."""
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_glm_fp8_tensor_model_scope

    config = pool.parallel_plan.config
    if config.context_parallel_size == 1:
        return is_glm_fp8_data_parallel_source_scope(pool, model)
    # The same local projections consume rows restored from SP. DCP
    # changes key intervals and the query gather, not expert ownership.
    return (HWSpec.source_contract_supported("vllm_0_30_glm_packed_mla", pool.hardware_id)
        and model.attention_layout == "dsa_mla"
        and is_glm_fp8_tensor_model_scope(model, config.tensor_parallel_size)
        and config.pipeline_parallel_size <= model.num_hidden_layers
        and len(pool.ranks) == config.worker_count and pool.parallel_plan.num_experts == model.num_experts
        and pool.parallel_plan.num_layers == model.num_hidden_layers)


def is_glm_distributed_source_scope(pool, model: ModelConfig) -> bool:
    """Distributed BF16 rows. Each context lane follows the deployed PP ranges."""
    config = pool.parallel_plan.config
    return (_glm_bf16_shards(model, config)
        and (config.context_parallel_size > 1 or config.data_parallel_size > 1 and config.pipeline_parallel_size == 1)
        and pool.parallel_plan.num_layers == model.num_hidden_layers
        and pool.parallel_plan.num_experts == model.num_experts
        and len(pool.ranks) == config.worker_count)


def is_gqa_dp_expert_layout(config):
    """DP replicas contain local PCP shards on the shared stage expert axis."""
    return config.data_parallel_size > 1 and not config.independent_expert_axis


def is_qwen3_moe_dp_sp_source_scope(pool, model: ModelConfig) -> bool:
    """Ordinary0.30 DP source derives internal MoE SP from TP/DP/EP.

    With tensor-sharded experts the router needs the complete input on each
    TP lane, irrespective of how the backbone partitions the norm rows.
    """
    config = pool.parallel_plan.config
    tp, dp = config.tensor_parallel_size, config.data_parallel_size
    return (model.model_type == "qwen3_moe" and model.attention_layout == "standard_gqa"
        and model.compute_dtype == model.weight_dtype == "bf16" and model.num_shared_experts == model.num_dense_layers == 0
        and model.num_mtp_layers == 0 and model.rope_scaling_type == "default" and model.hidden_act == "silu"
        and is_gqa_dp_expert_layout(config)
        and (config.decode_context_parallel_size == 1 or config.pipeline_parallel_size == 1)
        and ((config.enable_expert_parallel and model.num_experts > 0)
            or (not config.enable_expert_parallel
                and model.moe_intermediate_size % (tp * dp * config.context_parallel_size) == 0))
        and config.pipeline_parallel_size <= model.num_hidden_layers
        and len(pool.ranks) == config.worker_count
        and model.num_attention_heads % tp == model.hidden_size % tp == 0
        and (model.num_key_value_heads % tp == 0 or tp % model.num_key_value_heads == 0)
        and HWSpec.source_contract_supported("symbolic_unquantized_experts", pool.hardware_id))


def supports_dp_full_gqa(pool, model: ModelConfig) -> bool:
    """V1 Q1 replay uses one FA3 metadata packet per TP worker, including idle workers."""
    config = pool.parallel_plan.config
    return (is_qwen3_moe_dp_sp_source_scope(pool, model)
        and config.context_parallel_size == config.decode_context_parallel_size == config.pipeline_parallel_size == 1
        and model.head_dim == 128
        and HWSpec.source_contract_supported("vllm_0_30_fa3_gqa_fresh_prefill", pool.hardware_id))


def is_validated_standalone_af_ep2_scope(
    deployment: DeploymentPlan,
    model: ModelConfig,
) -> bool:
    """Return whether the exact source-backed standalone AF+EP2 slice applies."""

    if not isinstance(deployment, (DeploymentPlan, SourceDeployment)):
        raise TypeError("AF+EP2 scope requires a DeploymentPlan")
    if not isinstance(model, ModelConfig):
        raise TypeError("AF+EP2 scope requires a ModelConfig")
    if deployment.mode != "af_disagg" or len(deployment.worker_pools) != 2:
        return False
    attention_pools = tuple(
        pool for pool in deployment.worker_pools.values()
        if worker_role_operator_group(pool.role) == "attention"
        and worker_role_phase(pool.role) == "colocated"
    )
    ffn_pools = tuple(
        pool for pool in deployment.worker_pools.values()
        if worker_role_operator_group(pool.role) == "ffn"
        and worker_role_phase(pool.role) == "colocated"
    )
    if len(attention_pools) != 1 or len(ffn_pools) != 1:
        return False
    attention_pool = attention_pools[0]
    ffn_pool = ffn_pools[0]
    if (attention_pool.ranks != (0, 1)
            or ffn_pool.ranks != (2, 3)
            or attention_pool.kv_cache is not None
            or ffn_pool.kv_cache is not None):
        return False
    for pool, expected_ep_size in (
            (attention_pool, 1), (ffn_pool, 2)):
        parallelism = pool.parallel_plan.config
        if not (
            pool.hardware_id == "nvidia_a800"
            and len(pool.ranks) == 2
            and parallelism.worker_count == 2
            and parallelism.tensor_parallel_size == 2
            and parallelism.expert_parallel_size == expected_ep_size
            and parallelism.pipeline_parallel_size == 1
            and parallelism.is_rank_local
            and {
                collective.operation for collective in pool.collectives
            } == {"all_reduce", "all_gather"}
            and len(pool.collectives) == 2
        ):
            return False
    expected_routes = {
        (attention_pool.name, ffn_pool.name),
        (ffn_pool.name, attention_pool.name),
    }
    if (
        len(deployment.routes) != 2
        or {
            (route.source_pool, route.destination_pool)
            for route in deployment.routes
        } != expected_routes
        or any(
            route.payload != "activation"
            or route.link != "nvlink"
            or isinstance(deployment, DeploymentPlan) and (
                route.algorithm != "send_recv" or route.topology != "point_to_point")
            for route in deployment.routes
        )
    ):
        return False
    return (
        model.architecture == "Qwen3MoeForCausalLM"
        and model.model_type == "qwen3_moe"
        and model.attention_layout == "standard_gqa"
        and model.hidden_size == 128
        and model.intermediate_size == 256
        and model.moe_intermediate_size == 128
        and model.num_attention_heads == 2
        and model.num_key_value_heads == 2
        and model.num_hidden_layers == 2
        and model.head_dim == 64
        and model.vocab_size == 128
        and model.max_position_embeddings == 128
        and model.num_experts == 2
        and model.num_experts_per_tok == 1
        and model.num_dense_layers == 0
        and model.num_shared_experts == 0
        and model.num_mtp_layers == 0
        and model.mtp_architecture == "none"
        and model.routed_scaling_factor == 1.0
        and not model.tie_word_embeddings
        and not model.attention_bias
        and not model.mlp_bias
        and model.qk_norm
        and model.compute_dtype == "bf16"
        and model.weight_dtype == "bf16"
        and model.weight_group_size == 0
        and model.quantized_weight_targets == ()
        and model.quantized_weight_ignore == ()
    )


def is_v4_declared_initial_colocated_source_scope(deployment, model, runtime):
    """Retained initial-page state requires full token streams on each TP lane."""
    # RuntimeInputs validates the mHC provider separately. Both projection
    # branches use the same native page layout and cache write ownership.
    if (deployment.mode != "colocated" or len(deployment.worker_pools) != 1
            or model.attention_layout != "dsv4_sparse_mla"
            or runtime.v4_nextn_num_speculative_tokens != 0
            or runtime.attention_cache_dtype != "fp8_ds_mla"
            or runtime.symbolic_workspace_initial_capacity_bytes is None
            or runtime.v4_source_prompt_lengths_by_request is None
            or type(runtime.v4_source_use_deep_gemm) is not bool):
        return False
    pool = next(iter(deployment.worker_pools.values()))
    config = pool.parallel_plan.config
    return (config.data_parallel_size == config.context_parallel_size == config.sequence_parallel_size == 1
        and (config.pipeline_parallel_size == 1 or model.model_type == "deepseek_v4")
        and not config.independent_expert_axis
        and is_deepseek_parallel_source_scope(pool, model,
            model_execution_version=runtime.model_execution_version,
            symbolic_forward_source=runtime.symbolic_forward_source, graph_enabled=runtime.graph_execution.enabled))


def is_v4_ordinary_nextn_pd_source_scope(deployment, model, runtime):
    """Exact Flash TP8-per-side ordinary NextN analysis-PD geometry."""
    if (deployment.mode != "pd_disagg" or len(deployment.worker_pools) != 2
            or model.config_sha256 != DEEPSEEK_V4_FLASH_CONFIG_SHA256
            or runtime.symbolic_forward_source != "vllm_0_30_v4_sync_fp8_ds_mla"
            or runtime.model_execution_version != "vllm_0_30_0"
            or runtime.v4_nextn_num_speculative_tokens != 5
            or runtime.attention_cache_dtype != "fp8_ds_mla" or runtime.graph_execution.enabled):
        return False
    pools = tuple(deployment.worker_pools.values())
    if {pool.role for pool in pools} != {"prefill", "decode"}:
        return False
    return all(pool.hardware_id == "nvidia_h200" and len(pool.ranks) == 8
        and pool.parallel_plan.config.tensor_parallel_size == 8
        and pool.parallel_plan.config.pipeline_parallel_size == 1
        and pool.parallel_plan.config.data_parallel_size == 1
        and pool.parallel_plan.config.context_parallel_size == 1
        and pool.parallel_plan.config.sequence_parallel_size == 1
        and not pool.parallel_plan.config.enable_expert_parallel for pool in pools)
