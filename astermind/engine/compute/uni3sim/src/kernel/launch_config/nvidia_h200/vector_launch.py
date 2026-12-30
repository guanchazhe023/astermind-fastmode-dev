"""NVIDIA H200 source-bound vector launch selection.

vLLM 0.30 runs DeepSeek-V4's two-tier sparse attention through the SM90
FlashMLA sparse kernels (``vllm/model_executor/models/deepseek_v4/nvidia/
flashmla.py``).  The non-duration launch facts below come from the
``kc_v4attn_models__v030`` campaign ``window_01.launch.json`` records
(grid/block/registers only; durations are never consumed):

* decode main kernel
  ``sm90::decode::sparse::flash_fwd_splitkv_mla_fp8_sparse_kernel`` launches
  grid ``(HQ // 64, 1, sms // (HQ // 64))`` with block ``(384, 1, 1)``
  (HQ64 -> ``(1, 1, 132)``, HQ128 -> ``(2, 1, 66)`` on the 132-SM H200).
* prefill main kernel launches grid ``(q_len * HQ // 64, 1, 1)`` with block
  ``(384, 1, 1)``.
* decode always submits its split combine. Compressed C1/C2/C4 first maps
  local indices with one 128-thread CTA per token.

DSA sparse variants require their own source binding; they cannot project
another hardware package's analytical geometry.
"""

from dataclasses import replace
from typing import Mapping, Optional


def moe_count_sort_grid_axis():
    """The retained count-and-sort kernel advances through blockIdx.y."""
    return 1


def moe_count_sort_source_program():
    """Name the independently bound CUDA auxiliary argument/dataflow ABI.

    vLLM0.30 moe_align_sum_kernels.cu's public non-LoRA wrapper passes a
    null token mask to _count_and_sort_expert_tokens: an INT32 atomic rank
    in cumsum selects each routed item's sorted-token output. The existing
    memory owner separately checks the exact observed algorithms, geometry
    and routing context before using this ABI. This is no compiler-resource
    or cross-runtime launch declaration.
    """
    return "cuda_moe_count_sort_int32_unmasked"


from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    K3_GATE_MULTI_STREAM_TOKEN_THRESHOLD, K3_PACKED_GATE_REFERENCE, K3_NOPE_GATE_VARIANTS,
    K3_NOPE_KEY_VARIANTS, K3_NOPE_QUERY_VARIANTS, K3_NOPE_VARIANTS,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import StripedCopyProgram
from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import (
    dsv4_decode_stage_launches, dsv4_prefill_stage_launches, dsv4_sparse_main_geometry,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    ceil_div, k3_nope_cache_insert_launch, require_dtype, require_shape, require_variant)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.source_vector_launch import (
    SOURCE_VECTOR_VARIANTS, select_fused_q_kv_rmsnorm, select_fused_mtp_input_rmsnorm, select_k3_attention_residual, select_kimi_k3_situ_launch, select_mla_rope_launch,
    select_source_vector_launch, select_torch_vector_launch)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.cache_launch import CACHE_VARIANTS, select_cache_launch
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.embedding_launch import vocab_parallel_embedding_geometry
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.moe_aux_launch import (
    SOURCE_MOE_AUX_VARIANTS, select_source_moe_aux_launch)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.kda_launch import select_kda_decode_launch, select_kda_prefill_launch


_DSV4_SPARSE_VARIANTS = ("dsv4_sparse_prefill", "dsv4_sparse_decode")
_MHC_TILELANG_VARIANTS = (
    "mhc_post_prenorm", "mhc_pre_norm", "mhc_pre_norm_broadcast",
    "mhc_post", "hc_head",
)

_V41_SWA_SOURCE_COMPONENT = "vllm_0_30_v41_swa_insert"


def _validate_v41_swa_source(shape, attributes):
    """Validate the no-QNorm V4.1 packed-SWA source before choosing its CTA grid.

    The outer lowering carries the exact caller marker, but direct KV launch
    selection also needs the source-owned cache ABI. A V4.1 marker on an
    ordinary cache layout would otherwise reuse the same eight-warp geometry
    while naming a different device program.
    """
    if "source_component" not in attributes:
        return False
    component = attributes["source_component"]
    if component == "vllm_0_30_symbolic_v4_swa_insert":
        return False
    if component != _V41_SWA_SOURCE_COMPONENT:
        raise NotImplementedError(
            "V4 SWA insert requires a recognized vLLM 0.30 source identity")
    required = {"cache_layout", "cache_write_semantics", "quantization",
                "slot_mapping_all_valid", "apply_q_norm"}
    if not required.issubset(attributes):
        raise NotImplementedError(
            "V4.1 SWA insert requires its complete source/cache identity")
    if (attributes["cache_layout"] != "paged_dsv4_swa"
            or attributes["cache_write_semantics"] not in (
                "append", "all_PAD_no_store", "masked_target_context_overwrite")
            or attributes["quantization"] != "fp8_ds_mla"
            or type(attributes["slot_mapping_all_valid"]) is not bool
            or attributes["apply_q_norm"] is not False):
        raise NotImplementedError(
            "V4.1 SWA insert requires the packed 584-byte no-QNorm source layout")
    required_shape = {"head_dim", "rope_dim", "cache_token_bytes"}
    if not required_shape.issubset(shape):
        raise NotImplementedError(
            "V4.1 SWA insert requires its complete packed tiling shape")
    if (shape["head_dim"] != 512 or shape["rope_dim"] != 64
            or shape["cache_token_bytes"] != 584):
        raise NotImplementedError(
            "V4.1 SWA insert requires 512D/64D RoPE and 584-byte records")
    return True


def select_sparse_attn_indexer_launch(shape, dtype, variant, attributes, hardware):
    """Preserve the public zero-work alias descriptor, with no CUDA work.

    The singleton LaunchConfig is the existing Core representation of an
    alias, not an observed or predicted one-thread GPU launch. The indexer
    predictor validates alias storage and returns zero work for it. A real
    indexer instead requires its complete prepared multi-stage recipe.
    """
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("H200 index reuse requires H200 hardware")
    if variant != "dsa_index_reuse":
        raise NotImplementedError("H200 indexer requires its complete prepared source recipe")
    require_dtype(dtype, ("int32",))
    require_shape(shape, ("element_count",))
    if attributes["reuse_semantics"] != "alias":
        raise ValueError("index reuse must alias its current producer without copying")
    return LaunchConfig("dsa_index_alias", (1, 1, 1), (1, 1, 1),
        execution_variant="dsa_index_reuse")


def pytorch_int32_int64_cast_launch(elements, variant):
    """Torch2.8 SM90 Copy entry, bound independently of the sm80 binary."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import pytorch_2_8_integer_copy_launch
    return pytorch_2_8_integer_copy_launch(elements, variant, "sm90")


def pytorch_logits_cast_launch(shape, dtype, attributes):
    """SM90 Float-output Copy: BF16 bits expanded by one IMAD.U32 per value."""
    source = attributes["sampling_source"]
    if source in ("vllm_0_30_plain_sampler_bf16", "vllm_0_30_plain_sampler_fp16", "vllm_0_30_symbolic_mtp_eager"):
        require_dtype(dtype, ("bf16", "fp16"))
        if ("copy_input_contiguous" not in attributes or attributes["copy_input_contiguous"] is not True
                or "copy_dispatch" in attributes or source not in (f"vllm_0_30_plain_sampler_{dtype}", "vllm_0_30_symbolic_mtp_eager")):
            raise ValueError("Torch2.13 sampler cast requires matching dtype and contiguous logits")
        from .torch_vector_launch import torch213_contiguous_cast_geometry
        elements, = require_shape(shape, ("element_count",))
        return replace(torch213_contiguous_cast_geometry(elements, dtype, "fp32"),
            execution_variant="vllm_logits_fp32_cast")
    require_dtype(dtype, ("bf16",))
    elements, = require_shape(shape, ("element_count",))
    if attributes["sampling_source"] != "vllm_0_11_plain_sampler_bf16" or "copy_dispatch" in attributes:
        raise ValueError("H200 logits Copy requires its0.11 BF16 source")
    if "copy_input_contiguous" not in attributes or attributes["copy_input_contiguous"] is not True:
        raise NotImplementedError("H200 logits Copy requires proven contiguous input")
    if elements <= 0 or 4 * (elements - 1) > 2**31 - 1:
        raise NotImplementedError("H200 logits Copy requires an unsplit32-bit iterator")
    return LaunchConfig(algorithm="pytorch_2_8_sm90_bfloat_to_float",
        grid=((-(-elements // 512)), 1, 1), block=(128, 1, 1),
        source_program=StripedCopyProgram(2, 2, 4, 4, 1, True),
        parameters={"registers_per_thread": 30.0, "values_per_thread": 4.0},
        execution_variant="vllm_logits_fp32_cast")


def pytorch_id_narrow_launch(shape, dtype, attributes):
    """SM90 Int-output Copy reads the low32 word at each Long input address."""
    require_dtype(dtype, ("int64",))
    elements, rows = require_shape(shape, ("element_count", "rows"))
    if "sampling_source" in attributes and attributes["sampling_source"] in ("vllm_0_30_plain_greedy_bf16", "vllm_0_30_plain_greedy_fp16"):
        if attributes["stage"] != "output_int32" or elements != rows:
            raise ValueError("Torch2.13 greedy output cast requires one fresh argmax ID per row")
        from .torch_vector_launch import torch213_contiguous_cast_geometry
        return replace(torch213_contiguous_cast_geometry(elements, dtype, "int32"),
            execution_variant="vllm_plain_greedy_sample")
    if (attributes["sampling_source"] != "vllm_0_11_plain_greedy_bf16"
            or attributes["stage"] != "output_int32" or elements != rows):
        raise ValueError("H200 ID narrowing requires its0.11 greedy INT64 output source")
    if elements <= 0 or 8 * (elements - 1) > 2**31 - 1:
        raise NotImplementedError("H200 ID narrowing requires one unsplit32-bit iterator")
    return LaunchConfig(algorithm="pytorch_2_8_sm90_int64_to_int32",
        grid=((-(-elements // 512)), 1, 1), block=(128, 1, 1),
        source_program=StripedCopyProgram(4, 8, 4, 4, 1, False),
        parameters={"registers_per_thread": 30.0, "values_per_thread": 4.0},
        execution_variant="vllm_plain_greedy_sample")


def pytorch_argmax_source_launch(shape, dtype, attributes):
    """Select the version-bound FP32 last-axis greedy source geometry."""
    if "sampling_source" in attributes and attributes["sampling_source"] in ("vllm_0_30_plain_greedy_bf16", "vllm_0_30_plain_greedy_fp16"):
        from .sampler_launch import torch213_argmax_geometry
        rows, vocab = require_shape(shape, ("rows", "vocab"))
        if (dtype != "fp32" or attributes["stage"] != "argmax" or vocab < 8192 or vocab % 128
                or rows * vocab * 4 >= 2**31):
            raise ValueError("Torch2.13 physical argmax requires aligned FP32 vocabulary rows in one iterator")
        launch = torch213_argmax_geometry(rows, vocab, dtype, attributes["source_num_compute_units"],
            attributes["source_max_threads_per_unit"])
        if launch.grid[0] != rows:
            raise ValueError("physical argmax requires one output row per CTA group")
        return replace(launch, execution_variant="vllm_plain_greedy_sample")

    require_dtype(dtype, ("fp32",))
    elements, rows, vocab = require_shape(shape, ("element_count", "rows", "vocab"))
    if ("sampling_source" not in attributes or "stage" not in attributes
            or attributes["sampling_source"] != "vllm_0_11_plain_greedy_bf16"
            or attributes["stage"] != "argmax"):
        raise ValueError("H200 argmax requires its0.11 contiguous FP32 greedy source")
    source_properties = ("source_num_compute_units", "source_max_threads_per_unit")
    if any(key not in attributes for key in source_properties):
        raise ValueError("argmax requires its complete positive hardware source properties")
    sms, threads_per_sm = (attributes[key] for key in source_properties)
    if any(type(value) is not int or value <= 0 for value in (sms, threads_per_sm)):
        raise ValueError("argmax requires explicit positive hardware source properties")
    if threads_per_sm < 512:
        raise NotImplementedError("argmax source requires admission of its maximum512-thread block")
    if (rows <= 0 or vocab <= 128 or elements != rows * vocab
            or max(4 * elements, 8 * rows) >= 2**31):
        raise NotImplementedError("argmax source requires vectorized contiguous unsplit32-bit rows")
    dim0, dim1 = vocab // 4, rows
    x = min(1 << (dim0.bit_length() - 1), 512, 32)
    y = min(1 << (dim1.bit_length() - 1), 512 // x)
    x = min(1 << (dim0.bit_length() - 1), 512 // y)
    step_input = x
    values_per_thread = -(-vocab // step_input)
    reduce_y = values_per_thread >= min(y * 16, 256)
    step_output = 1
    if reduce_y:
        step_input *= y
    else:
        step_output *= y
    grid_x = -(-rows // step_output)
    values_per_thread = -(-vocab // step_input)
    target_grid = sms * (threads_per_sm // (x * y))
    ctas = 1
    if reduce_y and values_per_thread >= 256 and grid_x <= target_grid:
        ctas = max(min(-(-target_grid // grid_x), -(-values_per_thread // 16)),
            -(-values_per_thread // 256))
    shared = 16 * x * y if reduce_y or x > 32 else 0
    return LaunchConfig(algorithm="pytorch_2_8_sm90_argmax_float_long",
        execution_variant="vllm_plain_greedy_sample", grid=(grid_x, ctas, 1), block=(x, y, 1),
        parameters={"registers_per_thread": 32.0, "values_per_thread": 4.0,
            "input_vector_size": 4.0, "dynamic_shared_bytes": float(shared),
            "static_shared_bytes": 1040.0,
            "global_partial_bytes": float(16 * rows * ctas if ctas > 1 else 0),
            "global_semaphore_bytes": float(4 * grid_x if ctas > 1 else 0)})


def select_k3_nope_launch(shape, dtype, variant, attributes):
    """Keep the caller's phase while selecting its actual MLA stage."""
    require_dtype(dtype, ("bf16",))
    stage = attributes["stage"]
    if variant in K3_NOPE_VARIANTS and stage == "q_kv_norm":
        rows, q, kv = require_shape(shape, ("rows", "q_lora_rank", "kv_lora_rank"))
        return select_fused_q_kv_rmsnorm(rows, q, kv, variant)
    if variant in K3_NOPE_KEY_VARIANTS and stage == "key_cache_concat":
        return k3_nope_cache_insert_launch(shape, variant, query=False)
    if variant in K3_NOPE_QUERY_VARIANTS and stage == "query_cache_concat":
        return k3_nope_cache_insert_launch(shape, variant, query=True)
    if variant in K3_NOPE_GATE_VARIANTS and stage == "output_gate":
        rows, elements = require_shape(shape, ("rows", "element_count"))
        if rows >= K3_GATE_MULTI_STREAM_TOKEN_THRESHOLD:
            # The gate pointer starts 2112 BF16 values into fused_qkv_a_g_proj.
            # Offline Inductor generates x%width + (2112+width)*(x//width)
            # for that load only. All row starts retain 16-byte alignment.
            if ("source_math_reference" not in attributes
                    or attributes["source_math_reference"] != K3_PACKED_GATE_REFERENCE
                    or elements + rows * (1536 + 512 + 64) >= 2**31):
                raise ValueError("K3 packed gate needs its int32-indexed Inductor suffix reference")
        elif ("source_math_reference" not in attributes
                or attributes["source_math_reference"] != "torch_2_13_inductor_pointwise_static"):
            raise ValueError("K3 gate needs its shape-specialized Inductor reference")
        # Torch2.13 triton_heuristics.pointwise, triton.autotune_pointwise=False
        # yields its single deterministic 1-D config. Generated sigmoid+mul
        # carries two BF16 loads, one store and no intermediate.
        hint = 1 << (elements - 1).bit_length()
        tile = min(hint, max(256, min(hint // 128, 1024)))
        return LaunchConfig("torch_2_13_sm90_inductor_static_k3_sigmoid_mul",
            (ceil_div(elements, tile), 1, 1), (128, 1, 1), execution_variant=variant,
            parameters={"source_values_per_cta": float(tile)})
    raise ValueError("K3 NoPE requires an exact supported source stage")


def owns_select_vector_launch(shape, dtype, variant, attributes, hardware):
    del dtype, hardware
    if (variant == "rmsnorm" and "source_storage_profile" in attributes
            and attributes["source_storage_profile"] == "vllm_0_30_v4_mtp_shared_head_triton"):
        return True
    if variant in ("dsv32_moe_route", "kimi_moe_route") and "source_grouped_topk" in attributes:
        return True
    if "source_moe_router_stage" in attributes:
        return True
    if variant == "fp8_group_quant" and "source_program" in attributes and attributes["source_program"] == "kimi_k31_fused_q_quant_weight_fold":
        return True
    if variant == "kimi_k3_moe_route" and "routing_source" in attributes:
        return True
    if variant in K3_NOPE_VARIANTS:
        stage = attributes["stage"]
        return (stage == "q_kv_norm"
            or variant in K3_NOPE_KEY_VARIANTS and stage == "key_cache_concat"
            or variant in K3_NOPE_QUERY_VARIANTS and stage == "query_cache_concat"
            or variant in K3_NOPE_GATE_VARIANTS and stage == "output_gate"
            and "source_math_reference" in attributes)
    if variant in ("kimi_k3_kda_decode", "kimi_k3_situ", "kimi_k3_attn_res", "kimi_k3_kda_prefill",
                   "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill"):
        return True
    if variant in (SOURCE_VECTOR_VARIANTS | SOURCE_MOE_AUX_VARIANTS) and "model_execution_version" in attributes:
        return True
    if variant == "elementwise" and {"tensor_iterator_source", "pointwise_source_operation"} & attributes.keys():
        return True
    return (variant in ("vllm_embedding_id_widen", "vllm_logits_row_select", "vllm_logits_fp32_cast")
        or variant == "vllm_plain_greedy_sample" and (attributes["stage"] == "output_int32"
            or "source_num_compute_units" in attributes)
        or variant == "gather" and ("index_select_source" in attributes or "mla_q_concat_views" in attributes
            or "torch213_copy_views" in attributes
            or "torch213_mla_cat_views" in attributes or "torch213_cat_views" in attributes)
        or variant == "elementwise" and "operation" in attributes
        and attributes["operation"] == "cast_int32_int64")


def select_vector_launch(shape, dtype, variant, attributes, hardware):
    if (variant == "rmsnorm" and "source_storage_profile" in attributes
            and attributes["source_storage_profile"] == "vllm_0_30_v4_mtp_shared_head_triton"):
        require_dtype(dtype, ("bf16",))
        rows, hidden = require_shape(shape, ("rows", "hidden"))
        if (hidden < 1 or rows < 1 or attributes["epsilon"] <= 0
                or attributes["model_execution_version"] != "vllm_0_30_0" or attributes["source_input_layout"] != "contiguous"):
            raise ValueError("invalid vLLM 0.30 V4 MTP shared-head RMSNorm source")
        # MTPSharedHeadRMSNormKernel launches one program per token with Triton's default four warps.
        return LaunchConfig("vllm_0_30_sm90_v4_mtp_shared_head_rmsnorm", (rows, 1, 1), (128, 1, 1),
            execution_variant="rmsnorm")
    if variant == "dsv4_mtp_input_norm":
        return select_fused_mtp_input_rmsnorm(shape, dtype, attributes)
    if hardware is not None and hardware.hardware_id != "nvidia_h200":
        raise ValueError("SM90 vector source requires H200 hardware")
    if variant in ("dsv32_moe_route", "kimi_moe_route") and "source_grouped_topk" in attributes:
        from .k3_moe_launch import select_modular_router_launch
        return select_modular_router_launch(shape, dtype, variant, attributes, hardware)
    if "source_moe_router_stage" in attributes:
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.moe_router_launch import select_legacy_router_stage
        return select_legacy_router_stage(shape, dtype, variant, attributes, hardware)
    if variant == "kimi_k3_kda_decode":
        return select_kda_decode_launch(shape, dtype, variant, attributes, hardware)
    if variant in ("kimi_k3_kda_prefill", "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill"):
        return select_kda_prefill_launch(shape, dtype, variant, attributes, hardware)
    if variant == "kimi_k3_attn_res":
        require_dtype(dtype, ("bf16",))
        return select_k3_attention_residual(shape, attributes)
    if variant == "fp8_group_quant" and "source_program" in attributes and attributes["source_program"] == "kimi_k31_fused_q_quant_weight_fold":
        require_dtype(dtype, ("bf16",))
        rows, dim, elements = require_shape(shape, ("rows", "columns", "element_count"))
        if rows % 32 or dim != 128 or elements != rows * 128 or attributes["group_size"] != 128:
            raise ValueError("K3.1 fused query quantization requires complete [tokens,32,128] BF16 queries")
        return LaunchConfig("kimi_k31_fused_q_quant_weight_fold", (rows // 32, 32, 1),
            (32, 1, 1), execution_variant=variant)
    if variant == "kimi_k3_moe_route" and "routing_source" in attributes:
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.k3_moe_launch import select_k3_single_group_route
        return select_k3_single_group_route(shape, dtype, attributes, hardware)
    if variant in K3_NOPE_VARIANTS:
        return select_k3_nope_launch(shape, dtype, variant, attributes)
    if variant == "kimi_k3_situ":
        return select_kimi_k3_situ_launch(shape, dtype, variant, attributes, hardware)
    if variant in SOURCE_MOE_AUX_VARIANTS and "model_execution_version" in attributes:
        return select_source_moe_aux_launch(shape, dtype, variant, attributes, hardware)
    if variant in SOURCE_VECTOR_VARIANTS and "model_execution_version" in attributes:
        return select_source_vector_launch(shape, dtype, variant, attributes, hardware)
    if variant in SOURCE_VECTOR_VARIANTS:
        raise NotImplementedError(
            "H200 vector launch requires an explicit bound model_execution_version")
    if variant == "elementwise" and "pointwise_source_operation" in attributes:
        if (attributes["reads"] != 2 or attributes["writes"] != 1
                or {"candidate_stage", "engram_width", "engram_query_lens", "engram_mask_stage",
                    "engram_lookback_contexts"} & attributes.keys()):
            raise ValueError("Torch2.13 binary iterator requires two inputs and one output")
        return select_vllm030_vector_stage(shape, dtype, variant, attributes, hardware)
    if (variant == "elementwise" and "tensor_iterator_source" in attributes
            and attributes["operation"] != "cast_int32_int64"):
        if attributes["tensor_iterator_source"] == "pytorch_2_13_sm90":
            if attributes["operation"] != "fill":
                raise NotImplementedError("Torch2.13 public vector dispatch binds only the explicit fill program")
            if (type(attributes["reads"]) is not int or attributes["reads"] != 0
                    or type(attributes["writes"]) is not int or attributes["writes"] != 1):
                raise ValueError("Torch2.13 fill requires zero reads and one write")
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.torch_vector_launch import select_torch213_fill_launch
            return replace(select_torch213_fill_launch(shape, dtype, attributes, hardware),
                execution_variant=variant)
        return select_torch_vector_launch(shape, dtype, variant, attributes, hardware)
    if variant == "vllm_logits_fp32_cast":
        return pytorch_logits_cast_launch(shape, dtype, attributes)
    if variant == "vllm_plain_greedy_sample":
        if attributes["stage"] == "argmax":
            if hardware is not None and (
                    attributes["source_num_compute_units"] != int(hardware.num_compute_units)
                    or attributes["source_max_threads_per_unit"] != int(hardware.max_threads_per_unit)):
                raise ValueError("argmax source hardware properties disagree with HWSpec")
            return pytorch_argmax_source_launch(shape, dtype, attributes)
        return pytorch_id_narrow_launch(shape, dtype, attributes)
    if variant == "gather" and "torch213_copy_views" in attributes:
        from .torch_vector_launch import torch213_model_buffer_copy_launch
        if (attributes["scattered"] is not False or attributes["index_count"] != 0
                or attributes["gather_factor"] != 1 or attributes["materialized_output"] is not True
                or {"index_select_source", "materialization_source", "mla_q_concat_views", "torch213_cat_views",
                    "torch213_mla_cat_views", "torch213_embedding_sms", "torch213_cat_sms", "mla_context_page_tokens",
                    "k3_context_key_heads", "mathematical_program"} & attributes.keys()):
            raise ValueError("Torch copy requires a materialized payload with no indices")
        launch = torch213_model_buffer_copy_launch(shape, dtype, attributes["torch213_copy_views"])
        if launch is None:
            raise NotImplementedError("A contiguous Torch buffer copy requires a D2D transfer")
        return launch
    if variant == "gather" and "torch213_cat_views" in attributes:
        from .torch_vector_launch import torch213_cat_launch
        if ("torch213_cat_sms" not in attributes or attributes["torch213_cat_sms"] != hardware.num_compute_units
                or {"index_select_source", "mla_q_concat_views", "torch213_mla_cat_views", "torch213_copy_views",
                    "materialization_source"} & attributes.keys()):
            raise ValueError("Torch2.13 matrix cat requires its own source views and device SM count")
        return torch213_cat_launch(shape, dtype, attributes)
    if variant == "gather" and "torch213_mla_cat_views" in attributes:
        from .torch_vector_launch import torch213_mla_cat_launch
        if ("torch213_cat_sms" not in attributes or attributes["torch213_cat_sms"] != hardware.num_compute_units
                or "index_select_source" in attributes or "mla_q_concat_views" in attributes):
            raise ValueError("Torch2.13 MLA cat requires its own source views and device SM count")
        return torch213_mla_cat_launch(shape, dtype, attributes)
    if variant == "gather" and "mla_q_concat_views" in attributes:
        from .flashmla_sparse_launch import concat_mla_q_launch, normalize_mla_q_concat_views
        normalize_mla_q_concat_views(shape, dtype, attributes)
        return concat_mla_q_launch(shape["rows"], standalone=True)
    if variant == "vllm_logits_row_select" and ("torch213_index_aligned" in attributes
            or "source_dummy_run" in attributes):
        from .torch_vector_launch import torch213_logits_index_recipe
        select, = torch213_logits_index_recipe(shape, dtype, attributes, hardware, index_dtype="int64")
        return select
    if variant in ("gather", "vllm_logits_row_select"):
        require_dtype(dtype, ("bf16",))
        rows, hidden, source_rows, elements = require_shape(
            shape, ("rows", "hidden", "source_rows", "element_count"))
        if variant == "gather":
            if attributes["index_select_source"] != "vllm_0_11_embedding":
                raise ValueError("H200 embedding gather requires its0.11 source")
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import pytorch_2_8_embedding_gather_domain
            if not pytorch_2_8_embedding_gather_domain(rows, hidden, source_rows, elements, "nvidia_h200", hardware):
                raise NotImplementedError("H200 embedding gather requires its bounded aligned32-bit source domain")
        elif (attributes["model_execution_version"] != "vllm_0_11_0"
                or attributes["index_source"] != "query_start_loc_int32_to_int64"):
            raise ValueError("H200 row selection requires its0.11 materialized Long indices")
        elif (rows <= 0 or source_rows <= 0 or hidden <= 0 or hidden % 128
                or elements != rows * hidden
                or max(2 * source_rows * hidden, 2 * elements, 8 * rows) >= 2**31):
            raise NotImplementedError("H200 row selection requires contiguous aligned unsplit rows")
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import pytorch_2_8_row_gather_launch
        return pytorch_2_8_row_gather_launch(rows, hidden, variant, "sm90",
            small_index=variant == "gather" and rows <= 16)
    if variant == "elementwise" and attributes["operation"] == "fill":
        # The accepted FA3 source emits exactly one INT32 semaphore Fill.
        # Other fills need their own explicit TensorIterator source contract.
        require_dtype(dtype, ("int32",))
        if (set(attributes) != {"operation", "reads", "writes"}
                or type(attributes["reads"]) is not int or attributes["reads"] != 0
                or type(attributes["writes"]) is not int or attributes["writes"] != 1):
            raise ValueError("FA3 semaphore Fill requires zero reads and one write")
        elements, = require_shape(shape, ("element_count",))
        if elements != 1:
            raise NotImplementedError("unqualified H200 Fill requires the single-INT32 FA3 semaphore source")
        return LaunchConfig("fa3_semaphore_reset", (1, 1, 1), (128, 1, 1),
            execution_variant="elementwise")
    require_dtype(dtype, ("int32",))
    elements, = require_shape(shape, ("element_count",))
    if variant == "vllm_embedding_id_widen":
        rows, = require_shape(shape, ("rows",))
        if attributes["embedding_source"] == "vllm_0_30_unquantized_tp1":
            from .torch_vector_launch import torch213_contiguous_cast_geometry
            if rows != elements or attributes["copy_input_contiguous"] is not True:
                raise ValueError("Torch2.13 ID widening requires one contiguous INT32 ID per row")
            return replace(torch213_contiguous_cast_geometry(elements, "int32", "int64"), execution_variant=variant)
        if rows != elements or attributes["embedding_source"] != "vllm_0_11_unquantized_tp1":
            raise ValueError("H200 integer Copy requires its0.11 embedding source")
    elif variant == "elementwise":
        if attributes["operation"] == "cast_int32_int64" and attributes["tensor_iterator_source"] == "pytorch_2_13_sm90":
            if (type(attributes["reads"]) is not int or attributes["reads"] != 1
                    or type(attributes["writes"]) is not int or attributes["writes"] != 1
                    or "source_input_layout" in attributes and attributes["source_input_layout"] not in (
                        "contiguous", "contiguous_aligned_16")):
                raise ValueError("Torch2.13 integer widening requires one contiguous input and one output")
            from .torch_vector_launch import torch213_contiguous_cast_geometry
            return replace(torch213_contiguous_cast_geometry(elements, dtype, "int64"), execution_variant=variant)
        if (attributes["operation"] != "cast_int32_int64"
                or attributes["tensor_iterator_source"] != "pytorch_2_8_sm90"):
            raise ValueError("H200 integer Copy requires its exact SM90 source")
    else:
        raise ValueError("H200 integer Copy variant is unsupported")
    return pytorch_int32_int64_cast_launch(elements, variant)


def mhc_post_prenorm_config(tokens: int, hidden: int, hc_mult: int):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_mhc import mhc_fused_source_config
    return mhc_fused_source_config(tokens, hidden, hc_mult)


def select_mhc_stage_launches(shape, dtype, variant, attributes, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config import dsv4_mhc

    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("mHC stages require H200 HWSpec")
    return dsv4_mhc.select_mhc_stage_launches(
        shape, dtype, variant, attributes, hardware, select_target_vector_launch)


def owns_select_target_vector_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> bool:
    del shape, dtype, attributes, hardware
    return variant in ("mla_rope", "layernorm", "dsv4_moe_route", "dsv4_inv_rope_fp8_quant", "dsv4_short_context_topk", "dsv41_save_compress_norm", "dsv4_q_kv_rmsnorm", "dsv32_fused_norm_rope", "dsv32_fused_q", "dsv32_eh_norm", "dsv32_embed_eh_norm", "dsv32_embed_norm") or variant in _MHC_TILELANG_VARIANTS


def select_target_vector_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig:
    """vLLM FusedQKVRMSNormKernel: token x two independent reductions."""
    if hardware is not None and hardware.hardware_id != "nvidia_h200":
        raise ValueError("H200 target vector source requires H200 hardware")
    if variant == "mhc_post" and "mathematical_program" in attributes and attributes["mathematical_program"] == "v41_hc_weighted_collapse":
        require_dtype(dtype, ("bf16",))
        elements, hidden, streams = require_shape(shape, ("element_count", "hidden", "hc_mult"))
        if elements % (hidden * streams):
            raise ValueError("V4.1 HC collapse requires whole stream rows")
        return LaunchConfig("vllm_0_30_hc_collapse_triton", (elements // (hidden * streams), (hidden + 1023) // 1024, 1),
            (128, 1, 1), execution_variant="mhc_post")
    if variant == "mla_rope":
        return select_mla_rope_launch(shape, dtype, attributes, hardware)
    if variant == "layernorm":
        raise NotImplementedError("H200 LayerNorm requires its complete FP32 cast/native-layernorm/cast source recipe")
    if variant == "dsv4_moe_route":
        require_dtype(dtype, ("fp32",))
        if ("source_component" not in attributes
                or attributes["source_component"] != "vllm_0_30_symbolic_v4_routing"):
            raise NotImplementedError(
                "V4 modular routing requires its exact symbolic source identity")
        rows, experts, topk = require_shape(shape, ("rows", "experts", "topk"))
        if attributes["routing_source"] == "vllm_0_30_cuda_hash_top6_pure_text":
            if (attributes["expert_id_selection"] != "hash_table"
                    or experts not in (256, 384) or topk != 6):
                raise ValueError("V4 hash launch requires normalized top6 hash selection")
            # topk_softplus_sqrt_kernels.cu launchDsv4HashTopk: four
            # token warps/CTA, with warp>=num_rows returning in the tail.
            return LaunchConfig("vllm_dsv4_hash_top6_cuda_source_projection",
                (-(-rows // 4), 1, 1), (128, 1, 1), execution_variant=variant)
        if (attributes["routing_source"] != "vllm_0_30_triton_top6_pure_text"
                or attributes["expert_id_selection"] != "score_topk"
                or experts not in (256, 384) or topk != 6):
            raise ValueError("V4 route launch requires explicit pure-text Triton top6 source")
        # dsv4_topk.py: one CTA/token, num_warps=1. FP32 contiguous logits
        # and bias, renormalize=True, INT32 output, no VL are source assumptions.
        return LaunchConfig("vllm_dsv4_top6_triton_source_projection",
            (rows, 1, 1), (32, 1, 1), execution_variant=variant)
    if variant == "dsv4_inv_rope_fp8_quant":
        if ("source_component" not in attributes
                or attributes["source_component"] != "vllm_0_30_symbolic_v4_inverse_rope"):
            raise NotImplementedError(
                "V4 inverse-RoPE requires its symbolic source identity")
        require_dtype(dtype, ("fp8", "bf16"))
        rows, heads = require_shape(shape, ("seq_len", "num_query_heads"))
        if dtype == "bf16":
            return LaunchConfig("dsv41_fused_inv_rope_bf16", (rows, heads, 1), (32, 1, 1),
                execution_variant=variant)
        # SM90 FP32 scale rows have 16-byte TMA alignment too: _impl
        # launches padding rows to zero-fill them. __call__ sets one warp.
        aligned_rows = -(-rows // 4) * 4
        return LaunchConfig("dsv4_fused_inv_rope_fp8_quant_analytical",
            (aligned_rows, heads, 1), (32, 1, 1), execution_variant=variant)
    if variant == "dsv41_save_compress_norm":
        require_dtype(dtype, ("bf16",))
        if ("source_component" not in attributes
                or attributes["source_component"] != "vllm_0_30_v41_compressor_latent"):
            raise NotImplementedError(
                "V4.1 fused save/compress/norm requires its latent producer source identity")
        rows, batch, ratio, hidden = require_shape(shape, ("rows", "batch", "compress_ratio", "hidden"))
        if hidden != 512 or ratio not in (1, 2) or not 1 <= batch <= rows:
            raise ValueError("V4.1 Triton compression requires positive C1/C2 request groups and width 512")
        programs = rows if ratio == 1 else batch + (rows + 1) // 2
        return LaunchConfig("vllm_0_30_sm90_v41_fused_save_compress_norm",
            (programs, 1, 1), (128, 1, 1), execution_variant=variant)
    if variant == "dsv4_short_context_topk":
        if ("source_component" not in attributes
                or attributes["source_component"] != "vllm_0_30_symbolic_v4_short_topk"):
            raise NotImplementedError(
                "V4 short-context fill requires its symbolic source identity")
        require_dtype(dtype, ("int32",))
        rows, capacity, ratio, elements = require_shape(shape, (
            "seq_len", "topk_capacity", "compress_ratio", "element_count"))
        if ratio not in (1, 2, 4) or elements != rows * capacity:
            raise ValueError("V4/V4.1 short-context fill requires complete C1/C2/C4 output rows")
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.v4_indexer_launch import short_context_fill_launch
        return short_context_fill_launch(rows, execution_variant=variant)
    if variant == "dsv4_q_kv_rmsnorm":
        if ("source_component" not in attributes
                or attributes["source_component"] != "vllm_0_30_symbolic_v4_qkv_norm"):
            raise NotImplementedError(
                "V4 fused Q/KV norm requires its symbolic source identity")
    require_dtype(dtype, ("bf16",))
    if variant == "dsv32_fused_norm_rope":
        rows, = require_shape(shape, ("rows",))
        if type(attributes["has_indexer"]) is not bool:
            raise TypeError("DSA norm/RoPE requires its explicit indexer branch")
        packed = attributes["mla_cache_dtype"] == "fp8_ds_mla"
        if packed and (shape["kv_hidden"], shape["rope_dim"], attributes["cache_slot_scope"]) != (
                512, 64, "all_rows_valid_slots_projection"):
            raise NotImplementedError("packed FP8 DSA requires 512 NoPE values, 64 RoPE values and valid cache slots")
        if (attributes["mla_cache_dtype"] not in ("bf16", "fp8_ds_mla")
                or attributes["cache_slot_scope"] not in (
                    "all_rows_valid_slots_projection", "outputs_only_no_cache_slots")
                or attributes["index_rope_interleave"] is not True):
            raise NotImplementedError("DSA norm/RoPE source requires its BF16 cache and interleaved index RoPE")
        # common/kernels.py::fused_norm_rope fixes grid=(num_tokens,4),
        # including idle pid0/3 in shared-indexer layers. The compiler's
        # non-autotuned four-warp default is independently bound to H200
        # by all68 kc_dsa_fused_norm_rope__v030 window_01 observations
        # (IDX0/IDX1,34 each), rather than the local Triton3.4 install.
        # Block equality with those same records is consistency only;
        # registers/shared resources remain separately unbound for0.30.
        return LaunchConfig(
            algorithm="vllm_0_30_sm90_dsa_fused_norm_rope",
            grid=(rows, 4, 1), block=(128, 1, 1), execution_variant=variant)
    if variant == "dsv32_fused_q":
        rows, heads, index_heads = require_shape(shape, ("rows", "q_heads", "index_heads"))
        grid_heads = max(-(-heads // 2), index_heads if attributes["has_indexer"] else 1)
        # common/kernels.py explicitly num_warps=1; the CuTeDSL alternative
        # requires SM100 and FP8 MQA, so cannot run on this SM90 BF16 path.
        return LaunchConfig(
            algorithm="vllm_v32_fused_q_triton_bf16_sm90",
            grid=(rows, 3, grid_heads), block=(32, 1, 1), execution_variant=variant)
    if variant == "dsv32_embed_norm":
        rows, hidden = require_shape(shape, ("rows", "hidden"))
        block = 1 << (hidden - 1).bit_length()
        # fused_embed_norm.py explicitly selects this many warps.
        warps = min(32, max(4, block // 512))
        return LaunchConfig("vllm_v32_fused_embed_norm_triton",
            (rows, 1, 1), (32 * warps, 1, 1), execution_variant=variant)
    if variant in ("dsv32_eh_norm", "dsv32_embed_eh_norm"):
        rows, hidden = require_shape(shape, ("rows", "hidden"))
        if "source_eh_norm_program" in attributes:
            if (attributes["source_eh_norm_program"] != "vllm_0_30_triton_3_7_1_sm90_h6144"
                    or hidden != 6144 or dtype != "bf16"):
                raise ValueError("SM90 EH norm requires the qualified BF16 source")
            return LaunchConfig(f"vllm_0_30_sm90_{variant}_triton_3_7_1", (rows, 1, 1), (128, 1, 1),
                execution_variant=variant, parameters={"dynamic_shared_bytes": 16.0})
        # vLLM 0.30 fused_eh_norm / fused_embed_eh_norm use grid=(T,)
        # without an explicit num_warps. Local Triton 3.4.0 NVIDIA
        # CUDAOptions defaults to four warps. This analytical projection
        # is explicitly NOT a binding of the unavailable 0.30 runtime's
        # compiler. Its version/default must be rechecked for W2.
        return LaunchConfig(
            algorithm="vllm_v32_eh_norm_local_triton_3_4_default_projection",
            grid=(rows, 1, 1), block=(128, 1, 1), execution_variant=variant)
    if variant in _MHC_TILELANG_VARIANTS:
        elements, hidden, hc_mult = require_shape(
            shape, ("element_count", "hidden", "hc_mult"))
        if elements % (hidden * hc_mult):
            raise ValueError("mHC elements must contain complete stream rows")
        tokens = elements // (hidden * hc_mult)
        if variant == "mhc_post_prenorm":
            config = mhc_post_prenorm_config(tokens, hidden, hc_mult)
            if config is None:
                raise ValueError("mHC fused post/prenorm shape is not supported")
            tile_n, splits = config
            if (shape["tile_n"], shape["n_splits"]) != config:
                raise ValueError("mHC fused post/prenorm split geometry disagrees")
            grid = (tokens, hc_mult * (hc_mult + 2) // tile_n, splits)
            threads = 128
        elif variant in ("mhc_pre_norm", "mhc_pre_norm_broadcast"):
            grid, threads = (tokens, 1, 1), 96
        elif variant in ("mhc_post", "hc_head"):
            grid, threads = (tokens, 1, 1), 128
        else:
            raise AssertionError(f"unhandled mHC variant {variant!r}")
        return LaunchConfig(
            algorithm=f"vllm_{variant}_tilelang", grid=grid,
            block=(threads, 1, 1), execution_variant=variant)
    if variant == "dsv4_mtp_input_norm":
        return select_fused_mtp_input_rmsnorm(shape, dtype, attributes)
    selected = require_variant(variant, ("dsv4_q_kv_rmsnorm",), "H200 VECTOR")
    rows, q_hidden, kv_hidden = require_shape(
        shape, ("rows", "q_hidden", "kv_hidden"))
    return select_fused_q_kv_rmsnorm(rows, q_hidden, kv_hidden, selected)


def owns_select_kv_cache_update_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> bool:
    del shape, dtype, attributes, hardware
    return variant == "dsv4_qnorm_rope_kv_insert" or variant in CACHE_VARIANTS


def select_kv_cache_update_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig:
    """Use the vLLM 0.30 CUDA wrapper's discrete launch geometry.

    csrc/libtorch_stable/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu,
    launchFusedDeepseekV4Templated: eight warps per CTA; below
    NUM_TOKEN_CUTOFF=1024 each warp owns one padded Q/KV head slot.
    At/above the cutoff a CTA loops over the slots of one token.
    """
    if variant in CACHE_VARIANTS:
        return select_cache_launch(shape, dtype, variant, attributes, hardware)
    require_dtype(dtype, ("bf16",))
    execution_variant = require_variant(
        variant, ("dsv4_qnorm_rope_kv_insert",), "H200 KV_CACHE")
    tokens, heads = require_shape(shape, ("seq_len", "padded_query_heads"))
    if heads not in (8, 16, 32, 64, 128):
        raise ValueError("DSV4 QNorm/RoPE requires a compiled padded head count")
    blocks = -(-(tokens * (heads + 1)) // 8) if tokens < 1024 else tokens
    v41 = _validate_v41_swa_source(shape, attributes)
    if (not v41
            and attributes.get("source_component")
            != "vllm_0_30_symbolic_v4_swa_insert"):
        raise NotImplementedError(
            "V4 QNorm/RoPE insert requires its symbolic source identity")
    return LaunchConfig(
        algorithm=("dsv41_fused_rope_kv_insert" if v41 else "dsv4_fused_qnorm_rope_kv_insert"),
        grid=(blocks, 1, 1),
        block=(256, 1, 1),
        execution_variant=execution_variant,
    )


def owns_select_sparse_attn_launch(shape: Mapping[str, int],
                                   dtype: Optional[str],
                                   variant: Optional[str],
                                   attributes: Mapping[str, object],
                                   hardware) -> bool:
    """Whether the request is a DeepSeek-V4 FlashMLA sparse launch."""

    del shape, dtype, attributes, hardware
    return (variant is not None
            and variant.strip().lower() in _DSV4_SPARSE_VARIANTS)


def select_sparse_attn_launch(shape: Mapping[str, int],
                              dtype: Optional[str],
                              variant: Optional[str],
                              attributes: Mapping[str, object],
                              hardware) -> LaunchConfig:
    """Select the source-evidenced SM90 FlashMLA sparse-attention grid."""

    execution_variant = require_variant(
        variant, _DSV4_SPARSE_VARIANTS, "H200 SPARSE_ATTN")
    if ("source_component" not in attributes
            or attributes["source_component"] != "vllm_0_30_symbolic_v4_sparse"):
        raise NotImplementedError(
            "V4 sparse attention requires its exact symbolic source identity")
    algorithm, grid = dsv4_sparse_main_geometry(
        shape, dtype, execution_variant, attributes, hardware.num_compute_units)
    return LaunchConfig(
        algorithm=algorithm,
        grid=grid,
        block=(384, 1, 1),
        execution_variant=execution_variant,
    )


def select_dsv4_prefill_stage_launches(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> tuple[tuple[str, LaunchConfig], ...]:
    """Source-ordered fresh-prefill gather/index/attention submissions."""
    main = select_sparse_attn_launch(shape, dtype, variant, attributes, hardware)
    return dsv4_prefill_stage_launches(main, shape, dtype, attributes, hardware)


def select_dsv4_decode_stage_launches(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> tuple[tuple[str, LaunchConfig], ...]:
    """Ordered remap, sparse main and mandatory split-combine submissions."""
    main = select_sparse_attn_launch(shape, dtype, variant, attributes, hardware)
    return dsv4_decode_stage_launches(main, shape, dtype, attributes, hardware)


def owns_select_dsv4_decode_split_counts(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> bool:
    """Whether the request is a DeepSeek-V4 split-KV decode plan request."""

    del shape, dtype, attributes, hardware
    return variant is not None and variant.strip().lower() == (
        "dsv4_sparse_decode")


def select_dsv4_decode_split_counts(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> tuple[int, ...]:
    """Return the analytical per-request split-KV budget for DSV4 decode.

    This is NOT the FlashMLA tile scheduler.  The real plan is produced by
    the FlashMLA in-kernel planner: ``flash_mla_with_kvcache`` enters
    ``fwd_kvcache_mla_fp8``, which allocates and fills
    ``tile_scheduler_metadata`` / ``num_splits`` on the first call of each
    layer type (vLLM 0.30.0 ``deepseek_v4/nvidia/flashmla.py:225-231``;
    allocation contract ``v1/attention/backends/mla/sparse_swa.py:824-858``
    ``build_tile_scheduler``).  That planner balances chunk work across the
    SM slots with per-request split granularity; its output is a discrete
    launch observation the kernel-evaluation lane carries as
    ``flash_mla_sched_meta.num_splits``.  Without the recorded plan (the
    Serving lane has no observation), this selector derives an analytical
    even-share budget (``analytical_even_share_split_budget_v1``): each
    request may consume at most an even share of the SM slots, capped by its
    own chunk count::

        splits_r = min(chunks_r, max(1, slots // batch))

    Discrete constants and their non-duration sources:

    * 64-head pack — the FP8 decode kernel supports only h_q in {64, 128}
      (``DeepseekV4FlashMLAAttention.get_padded_num_q_heads``,
      ``flashmla.py:78-85``); the observed grid x is ``HQ // 64``.
    * SM slots ``sms // (HQ // 64)`` — observed decode grid z (132 at HQ64,
      66 at HQ128 on the 132-SM H200) and the recorded
      ``flash_mla_sched_meta.tile_scheduler_metadata_shape`` of
      ``[slots, 8]``: one tile-scheduler row per SM slot.
    * ``page_block_size = 64`` chunk granularity — recorded
      ``flash_mla_sched_meta.page_block_size``; a request's chunk count is
      ``ceil(selected_states / 64) + ceil(swa_window / 64)`` over both cache
      tiers.

    Approximation scope (measured, not proven): against the
    ``kc_v4attn_models__v030`` campaign's 5080 decode requests the rule
    reproduces the recorded per-request splits for 3841 (75.6%), overcounts
    967 (19.0%) and undercounts 272 (5.4%), worst undercount ratio 2.0x at
    batch 128 / HQ128 / ctx 786432.  The real plan is NOT slot-conserving
    (recorded totals reach 190 splits against 66 slots at batch 128 — splits
    time-multiplex a slot), so no slot-budget upper bound exists; the
    campaign agreement above is non-duration validation on this campaign's
    batch x context domain only, not a general proof.  Error direction when
    wrong: undercounting splits underestimates the split-KV combine partial
    traffic, overcounting overestimates it.
    """

    del dtype
    require_variant(variant, ("dsv4_sparse_decode",),
                    "H200 DSV4 decode split counts")
    batch, heads = require_shape(shape, ("batch", "num_query_heads"))
    if heads % 64:
        raise ValueError(
            "DSV4 split-KV decode requires num_query_heads divisible by "
            "the 64-head kernel tile")
    head_ctas = heads // 64
    sms = int(hardware.num_compute_units)
    if sms % head_ctas:
        raise ValueError(
            "DSV4 FlashMLA split-KV decode requires the SM count "
            "divisible by the head-CTA count")
    slots = sms // head_ctas
    if "source_flashmla_schedule" in attributes:
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import flashmla_v4_decode_partitions
        return flashmla_v4_decode_partitions(tuple(attributes["swa_kv_lens"]), tuple(attributes["selected_kv_lens"]), slots)[1]
    budget = max(1, slots // batch)
    selected = tuple(int(v) for v in attributes["selected_kv_lens"])
    swa = tuple(int(v) for v in attributes["swa_kv_lens"])
    if len(selected) != batch or len(swa) != batch:
        raise ValueError(
            "DSV4 decode split counts require per-request selected/SWA "
            "lengths covering every batch entry")
    return tuple(
        min(-(-states // 64) + -(-window // 64), budget)
        for states, window in zip(selected, swa, strict=True))


def select_vllm030_vector_stage(shape, dtype, variant, attrs, hardware):
    """Recover the selected launch from a normalized vLLM 0.30 source stage."""
    if variant in ("dsv32_fused_norm_rope", "dsv32_fused_q"):
        return select_target_vector_launch(shape, dtype, variant, attrs, hardware)
    if variant == "gather" and "engram_lookup_layout" in attrs:
        require_dtype(dtype, ("bf16",))
        return select_engram_lookup_launch(shape, attrs, hardware)
    if variant == "elementwise":
        if "candidate_stage" in attrs:
            from .v4_indexer_launch import select_candidate_stage_launch
            require_dtype(dtype, ("fp32",))
            return select_candidate_stage_launch(shape, attrs, hardware)
        if "engram_width" in attrs:
            require_dtype(dtype, ("bf16",))
            return select_engram_gate_launch(shape, attrs, hardware)
        if any(key in attrs for key in ("engram_query_lens", "engram_mask_stage", "engram_lookback_contexts")):
            require_dtype(dtype, ("bool",) if "engram_mask_stage" in attrs else ("int32",))
            return select_engram_hash_launch(shape, attrs, hardware)
        if "pointwise_source_operation" in attrs:
            from .torch_vector_launch import select_row_binary_launch
            require_dtype(dtype, ("bf16",))
            rows, = require_shape(attrs, ("source_rows",))
            elements, = require_shape(shape, ("element_count",))
            columns, tail = divmod(elements, rows)
            if tail:
                raise ValueError("source binary iterator must contain whole rows")
            return select_row_binary_launch({"rows": rows, "columns": columns}, attrs, hardware)
    if variant == "silu":
        if attrs["swiglu_limit"] is None:
            return select_source_vector_launch(shape, dtype, variant,
                {"model_execution_version": "vllm_0_30_0", "source_input_layout": "contiguous"}, hardware)
        from .moe_aux_launch import select_clamped_swiglu_launch
        return select_clamped_swiglu_launch({"rows": shape["tok"], "intermediate": shape["intermediate"]},
            dtype, {"model_execution_version": "vllm_0_30_0", "source_component": "vllm_0_30_dense_clamped_activation",
                "source_input_layout": "contiguous_aligned_16", "source_topk_ids": "none",
                "source_expert_map": "none", "source_clamp_limit": attrs["swiglu_limit"]}, hardware)
    raise ValueError("vector stage has no vLLM 0.30 launch contract for these operands")


def engram_lookup_spec(hardware, tokens, local_heads, input_layout):
    """Bind the target hash view or the independent foreground runner's IDs."""
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelSpec
    if (type(tokens) is not int or tokens < 1 or type(local_heads) is not int
            or local_heads < 1 or 24 % local_heads or hardware.hardware_id != "nvidia_h200"
            or input_layout not in ("pure_text_hash_slice", "runner_uniform_int64")
            or input_layout == "runner_uniform_int64" and local_heads != 24):
        raise ValueError("Engram needs real token rows, complete TP head ownership and a bound ID source")
    rows = tokens * local_heads
    shape = {"element_count": rows * 256, "dtype_bytes": 2}
    attrs = {"gather_factor": 1, "scattered": True, "index_count": rows,
        "index_bytes": 8 if input_layout == "runner_uniform_int64" else 4,
        "materialized_output": True, "engram_lookup_layout": input_layout,
        "engram_local_heads": local_heads,
        "source_component": "vllm_0_30_v41_engram_uva_lookup"}
    return KernelSpec(KernelType.VECTOR, hardware.hardware_id, shape, dtype="bf16", variant="gather",
        attributes=attrs, launch=select_engram_lookup_launch(shape, attrs, hardware))


def select_engram_lookup_launch(shape, attrs, hardware):
    """_engram_lookup_kernel persistently strides over 16-row tiles."""
    rows = attrs["index_count"]
    background = attrs["engram_lookup_layout"] == "pure_text_hash_slice"
    if (hardware.hardware_id != "nvidia_h200"
            or shape["element_count"] != rows * 256
            or "source_component" not in attrs
            or attrs["source_component"] != "vllm_0_30_v41_engram_uva_lookup"):
        raise ValueError("Engram lookup requires its H200 V4.1 UVA source and row geometry")
    grid = min((rows + 15) // 16, int(hardware.num_compute_units) // (2 if background else 1))
    # kc_v41_engram_uva__v030 H200 foreground captures bind register/shared
    # allocation only for T1 and T512. The background specialization is unobserved.
    return LaunchConfig("vllm_0_30_engram_uva_lookup", (grid, 1, 1), (128, 1, 1),
        parameters=({"registers_per_thread": 39.0, "static_shared_bytes": 0.0, "dynamic_shared_bytes": 4096.0}
            if not background and rows in (24, 512 * 24) else {}), execution_variant="gather")


def select_engram_gate_launch(shape, attributes, hardware):
    """vLLM 0.30 _fused_engram_post_wkv_kernel launches one CTA per stream row."""
    elements = shape["element_count"]
    width, streams = attributes["engram_width"], attributes["engram_streams"]
    if (hardware.hardware_id != "nvidia_h200" or min(elements, width, streams) < 1
            or elements % (width * streams) or attributes["source_component"] != "vllm_0_30_v41_engram_gate"):
        raise ValueError("Engram gate needs the H200 native source and complete stream rows")
    tile = 1 << (width - 1).bit_length()
    return LaunchConfig("vllm_0_30_engram_post_wkv", (elements // width, 1, 1),
        (256 if tile >= 2048 else 128, 1, 1), parameters={"dynamic_shared_bytes": 0.0},
        execution_variant="elementwise")


def select_engram_hash_launch(shape, attrs, hardware):
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("Engram runner requires its H200 source")
    elements = shape["element_count"]
    if "engram_lookback_contexts" in attrs:
        if ("source_component" not in attrs
                or attrs["source_component"] != "vllm_0_30_v41_engram_lookback"):
            raise NotImplementedError("Engram lookback requires its exact V4.1 source identity")
        if elements % 3 or elements < len(attrs["engram_lookback_contexts"]) * 3:
            raise ValueError("Engram lookback capacity cannot omit active requests")
        name, grid = "vllm_0_30_engram_gather_lookback", (elements // 3, 1, 1)
    elif "engram_mask_stage" in attrs:
        if ("source_component" not in attrs
                or attrs["source_component"] != "pytorch_2_13_v41_engram_mask"):
            raise NotImplementedError("Engram mask requires its exact Torch2.13 source identity")
        if attrs["engram_mask_stage"] not in ("history_sentinel", "token_sentinel", "keep_tokens") or elements * 4 >= 2**31:
            raise NotImplementedError("Engram mask needs a supported contiguous Torch2.13 iterator")
        name = "pytorch_2_13_engram_mask_" + attrs["engram_mask_stage"]
        grid = ((elements + 1023) // 1024, 1, 1)
    else:
        if ("source_component" not in attrs
                or attrs["source_component"] != "vllm_0_30_v41_ngram_hash"):
            raise NotImplementedError("Engram stateless hash requires its exact V4.1 source identity")
        rows = sum(attrs["engram_query_lens"])
        if elements != rows * 48:
            raise ValueError("Engram hash requires two tables and three n-grams with eight heads")
        name, grid = "vllm_0_30_engram_stateless_hash", ((rows + 31) // 32, 2, 1)
    return LaunchConfig(name, grid, (128, 1, 1), parameters={"dynamic_shared_bytes": 0.0},
        execution_variant="elementwise")
