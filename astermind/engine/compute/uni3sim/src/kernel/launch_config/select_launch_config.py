"""The only public dispatcher for hardware launch selection."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path
import math
from typing import Mapping, Optional, Tuple

from astermind.engine.compute.uni3sim.src.kernel.model_contract import MACA_INDUCTOR_LLAMA_ROTARY
from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import CANONICAL_HARDWARE_IDS, SM90_SOURCE_HARDWARE_IDS, canonical_hardware_id
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType
from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_workload import require_fa3_gqa_caller, require_fa3_mla_caller
from astermind.engine.compute.uni3sim.src.kernel.launch_config.collective_selection import (
    select_declared_collective,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config import (
    CollectiveSelection,
    FlashAttentionForwardPart,
    FlashAttentionSetupLaunch,
    LaunchConfig,
)


# A provider supplies the source selectors it actually implements. No
# per-(device, operator) declaration is required to expose a shared selector.
_HARDWARE_PACKAGES = {
    name: f"{__package__}.{name}" for name in CANONICAL_HARDWARE_IDS
    if (Path(__file__).parent / name / "__init__.py").is_file()
}


def _require_launch_hardware_spec(canonical_id: str, hardware, noun: str) -> None:
    """Require the HWSpec to describe the hardware the selector was asked for.

    ``noun`` names the selector in the failure text (launch, reducer, recipe,
    ...), matching the wording each caller used before this check was shared.
    """

    if canonical_hardware_id(hardware.hardware_id) != canonical_id:
        raise ValueError(
            f"{noun} hardware_id {canonical_id!r} does not match "
            f"HWSpec {hardware.hardware_id!r}")


def _require_launch_hardware(hardware_id: str) -> str:
    """Return the canonical id, or fail loud when no package selects it.

    Every public selector needs the same two steps: canonicalise the requested
    id and refuse one no hardware package owns.  The refusal is
    ``NotImplementedError`` because an unowned id is unsupported rather than a
    malformed request.
    """

    canonical_id = canonical_hardware_id(hardware_id)
    if canonical_id not in _HARDWARE_PACKAGES:
        raise NotImplementedError(
            f"no production launch selector for {canonical_id}")
    return canonical_id


def _launch_function(canonical_id: str, module_name: str, function_name: str):
    module_path = f"{_HARDWARE_PACKAGES[canonical_id]}.{module_name}"
    try:
        module = import_module(module_path)
    except ModuleNotFoundError as error:
        if error.name != module_path:
            raise
        raise NotImplementedError(f"{canonical_id} has no source module {module_name}") from error
    if function_name not in vars(module):
        raise NotImplementedError(
            f"{canonical_id} source interface {module_name}.{function_name} is not bound")
    return getattr(module, function_name)


def flash_attention_source(hardware_id):
    """Resolve the device owner of the versioned attention source and launch ABI."""
    canonical = _require_launch_hardware(hardware_id)
    return import_module(f"{_HARDWARE_PACKAGES[canonical]}.flash_attn_launch")


def validate_fa3_source_spec(spec, attributes, *, graph_replayed):
    """Dispatch the device-specific checks after KernelSpec field validation."""
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
    if not HWSpec.source_contract_supported("vllm_fa3_sm90_physical", spec.hardware_id):
        operation = "prepare" if spec.variant == "fa3_prepare_varlen" else spec.variant
        raise ValueError(f"FA3 {operation} source is not bound on {spec.hardware_id}")
    flash_attention_source(spec.hardware_id).validate_fa3_source_spec(
        spec, attributes, graph_replayed=graph_replayed)


def select_fa3_prepare_varlen_launch(hardware, batch):
    if not hardware.supports_source_contract("vllm_fa3_sm90_physical"):
        raise NotImplementedError(f"{hardware.hardware_id}: no FA3 prepare source binding")
    return flash_attention_source(hardware.hardware_id).select_fa3_prepare_varlen_launch(batch)


def select_fa3_gqa_forward_specs(hardware, shape, dtype, attributes, *, page_size,
                                  num_splits, scheduler_metadata_precomputed):
    require_fa3_gqa_caller(hardware)
    return flash_attention_source(hardware.hardware_id).select_v030_gqa_forward_specs(
        shape, dtype, attributes, hardware, page_size=page_size, num_splits=num_splits,
        scheduler_metadata_precomputed=scheduler_metadata_precomputed)


def select_fa3_mla_forward_specs(hardware, shape, dtype, variant, attributes, *, scheduler_metadata_precomputed, page_size=None):
    require_fa3_mla_caller(hardware)
    return flash_attention_source(hardware.hardware_id).select_fa3_mla_forward_specs(
        shape, dtype, variant, attributes, hardware,
        scheduler_metadata_precomputed=scheduler_metadata_precomputed, page_size=page_size)


def select_fa3_sparse_mla_forward_specs(hardware, shape, dtype, attributes, *, topk_capacity):
    if not hardware.supports_source_contract("vllm_0_30_fa3_sparse_mla"):
        raise ValueError(f"{hardware.hardware_id}: no vLLM 0.30 FA3 sparse MLA caller binding")
    return flash_attention_source(hardware.hardware_id).select_v030_sparse_mla_forward_specs(
        shape, dtype, attributes, hardware, topk_capacity=topk_capacity)


def has_analytical_gqa_launch(hardware_id, model_source, dtype, head_dim):
    """Whether the installed provider declares a whole-call GQA source ABI."""
    canonical = canonical_hardware_id(hardware_id)
    if canonical not in _HARDWARE_PACKAGES:
        return False
    provider = flash_attention_source(canonical)
    return ("ANALYTICAL_GQA_SOURCES" in vars(provider)
            and (model_source, dtype) in provider.ANALYTICAL_GQA_SOURCES
            and ("ANALYTICAL_GQA_HEAD_DIMS" not in vars(provider)
                 or head_dim in provider.ANALYTICAL_GQA_HEAD_DIMS))


def source_embedding_index_select_launch_domain(hardware, rows, hidden, vocab, elements):
    """Check the advertised embedding binding before testing physical extents."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import pytorch_2_8_embedding_gather_domain

    hardware.require_source_contract("pytorch_2_8_embedding_index_select_launch")
    return pytorch_2_8_embedding_gather_domain(
        rows, hidden, vocab, elements, hardware.hardware_id, hardware)


def tensor_iterator_build(hardware_id, runtime):
    """Read the native compiler identity declared by the installed source provider."""
    canonical = canonical_hardware_id(hardware_id)
    if canonical not in _HARDWARE_PACKAGES:
        return None
    package = import_module(_HARDWARE_PACKAGES[canonical])
    if "TENSOR_ITERATOR_BUILDS" not in vars(package) or runtime not in package.TENSOR_ITERATOR_BUILDS:
        return None
    return package.TENSOR_ITERATOR_BUILDS[runtime]


def torch213_wrapper_attributes(hardware_id, attributes):
    """Bind a wrapper whose retained source explicitly uses the Torch 2.13 iterator."""
    build = tensor_iterator_build(hardware_id, "pytorch_2_13")
    if build is None or ("tensor_iterator_source" in attributes
            and attributes["tensor_iterator_source"] not in ("pytorch_2_13", build)):
        raise NotImplementedError("Torch2.13 wrapper requires its matching hardware iterator build")
    return {**attributes, "tensor_iterator_source": build}


def moe_alignment_capacity(hardware_id, tokens, topk, experts, block_size):
    """Read the hardware package's public CUDA alignment allocation ABI."""
    canonical_id = _require_launch_hardware(hardware_id)
    if any(type(value) is not int or value <= 0
            for value in (tokens, topk, experts, block_size)):
        raise ValueError("Alignment allocation requires positive integer dimensions")
    return _launch_function(
        canonical_id, "fused_moe_launch", "moe_alignment_capacity")(
            tokens, topk, experts, block_size)


def moe_count_sort_grid(hardware_id, rows):
    """Return the linear traversal's physical XYZ shape from the source ABI.

    Even a one-block launch selects its axis through the installed CUDA source.
    """
    device = _require_launch_hardware(hardware_id)
    axis = _launch_function(device, "vector_launch", "moe_count_sort_grid_axis")()
    if type(axis) is not int or axis not in (0, 1, 2):
        raise ValueError("count-and-sort source must declare its linear grid axis")
    if type(rows) is not int or rows <= 0:
        raise ValueError("count-and-sort requires a positive routed-row extent")
    grid = [1, 1, 1]
    grid[axis] = min(-(-rows // 256), 65535)
    return tuple(grid)


def moe_count_sort_source_program(hardware_id: str) -> str:
    """Read the projected hardware package's auxiliary program identity."""
    canonical_id = _require_launch_hardware(hardware_id)
    program = _launch_function(
        canonical_id, "vector_launch", "moe_count_sort_source_program")()
    if type(program) is not str or program not in (
            "cuda_moe_count_sort_int32_unmasked",
            "metax_routed_token_histogram"):
        raise ValueError("unknown routed-token auxiliary source program")
    return program


_KERNEL_SELECTORS = {
    KernelType.GEMM: ("gemm_launch", "select_gemm_launch"),
    KernelType.FLASH_ATTN: ("flash_attn_launch", "select_flash_attn_launch"),
    KernelType.FUSED_MOE: ("fused_moe_launch", "select_fused_moe_launch"),
    KernelType.VECTOR: ("vector_launch", "select_vector_launch"),
}


def select_collective_launch(
    hardware_id: str,
    *,
    communication_library: str,
    library_version: str,
    operation: str,
    message_bytes: int,
    participant_count: int,
    dtype: str,
    reduction: str | None,
    in_place: bool,
    topology: str,
) -> CollectiveSelection:
    """Select the profiled vendor algorithm/protocol or fail loud."""

    canonical_id = canonical_hardware_id(hardware_id)
    if canonical_id not in _HARDWARE_PACKAGES:
        raise NotImplementedError(
            f"no collective launch selector for {canonical_id}")
    for name, value in (
            ("communication_library", communication_library),
            ("library_version", library_version),
            ("operation", operation),
            ("dtype", dtype),
            ("topology", topology)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"collective launch selection requires non-empty {name}")
    if isinstance(message_bytes, bool) or not isinstance(message_bytes, int):
        raise TypeError("collective message_bytes must be an integer")
    if message_bytes <= 0:
        raise ValueError("collective message_bytes must be positive")
    if (isinstance(participant_count, bool)
            or not isinstance(participant_count, int)):
        raise TypeError("collective participant_count must be an integer")
    if participant_count <= 1:
        raise ValueError("collective participant_count must exceed one")
    if reduction is not None and (
            not isinstance(reduction, str) or not reduction.strip()):
        raise ValueError("collective reduction must be non-empty or null")
    if not isinstance(in_place, bool):
        raise TypeError("collective in_place must be boolean")

    # Every hardware package declares its profiled collective library as
    # ``COLLECTIVE_RULES``; one shared engine selects from that data.
    package = import_module(_HARDWARE_PACKAGES[canonical_id])
    if canonical_id == "nvidia_h200" and "COLLECTIVE_RULES" not in vars(package):
        raise NotImplementedError(
            "H200 collective algorithm/protocol observations are not bound")
    rules = package.COLLECTIVE_RULES
    selection = select_declared_collective(
        rules,
        communication_library=communication_library,
        library_version=library_version,
        operation=operation,
        message_bytes=message_bytes,
        participant_count=participant_count,
        dtype=dtype,
        reduction=reduction,
        in_place=in_place,
        topology=topology,
    )
    if not isinstance(selection, CollectiveSelection):
        raise TypeError(
            f"{canonical_id} collective selector must return "
            "CollectiveSelection")
    if rules.hardware_id != canonical_id:
        # A projected hardware reuses another package's profiled rules; the
        # selection is still reported for the hardware that requested it.
        selection = replace(selection, hardware_id=canonical_id)
    expected_identity = (
        canonical_id,
        communication_library,
        library_version,
        operation,
        message_bytes,
        participant_count,
        topology,
    )
    actual_identity = (
        selection.hardware_id,
        selection.communication_library,
        selection.library_version,
        selection.operation,
        selection.message_bytes,
        selection.participant_count,
        selection.topology,
    )
    if actual_identity != expected_identity:
        raise ValueError(
            f"{canonical_id} collective selector changed request identity")
    return selection


def select_mhc_stage_launches(hardware_id, shape, dtype, variant, attributes, hardware):
    """Dispatch a logical mHC call to its source-backed hardware stage owner."""
    canonical_id = _require_launch_hardware(hardware_id)
    _require_launch_hardware_spec(canonical_id, hardware, "mhc_stage_launches")
    selector = _launch_function(canonical_id, "vector_launch", "select_mhc_stage_launches")
    return selector(shape, dtype, variant, attributes, hardware)


def select_dsv4_mxfp4_stage_launches(
    hardware_id: str,
    shape: Mapping[str, int],
    dtype: Optional[str],
    attributes: Mapping[str, object],
    hardware,
) -> tuple[tuple[str, LaunchConfig], ...]:
    """Select the native submissions of the declared MXFP4 MoE program."""
    canonical_id = _require_launch_hardware(hardware_id)
    _require_launch_hardware_spec(canonical_id, hardware, "dsv4_mxfp4_stage_launches")
    stages = _launch_function(
        canonical_id, "fused_moe_launch", "select_dsv4_mxfp4_stage_launches")(
            shape, dtype, attributes, hardware)
    if (not isinstance(stages, tuple) or not stages
            or any(not isinstance(name, str) or not name
                   or not isinstance(launch, LaunchConfig) for name, launch in stages)
            or len({name for name, _ in stages}) != len(stages)):
        raise ValueError("DSV4 MXFP4 stage selector returned invalid launches")
    return stages


def select_dsv4_prefill_stage_launches(
    hardware_id: str,
    shape: Mapping[str, int],
    dtype: Optional[str],
    variant: str,
    attributes: Mapping[str, object],
    hardware,
) -> tuple[tuple[str, LaunchConfig], ...]:
    """Select the source-ordered fresh-prefill submissions."""
    canonical_id = _require_launch_hardware(hardware_id)
    _require_launch_hardware_spec(canonical_id, hardware, "dsv4_prefill_stage_launches")
    stages = _launch_function(
        canonical_id, "vector_launch", "select_dsv4_prefill_stage_launches")(
            shape, dtype, variant, attributes, hardware)
    if (not isinstance(stages, tuple) or not stages
            or any(not isinstance(name, str) or not name
                   or not isinstance(launch, LaunchConfig) for name, launch in stages)
            or len({name for name, _ in stages}) != len(stages)):
        raise ValueError("DSV4 prefill stage selector returned invalid launches")
    return stages


def select_dsv4_decode_stage_launches(
    hardware_id: str,
    shape: Mapping[str, int],
    dtype: Optional[str],
    variant: str,
    attributes: Mapping[str, object],
    hardware,
) -> tuple[tuple[str, LaunchConfig], ...]:
    """Select the source-ordered decode submissions without splitting work."""
    canonical_id = _require_launch_hardware(hardware_id)
    _require_launch_hardware_spec(canonical_id, hardware, "dsv4_decode_stage_launches")
    stages = _launch_function(
        canonical_id, "vector_launch", "select_dsv4_decode_stage_launches")(
            shape, dtype, variant, attributes, hardware)
    if (not isinstance(stages, tuple) or not stages
            or any(not isinstance(name, str) or not name
                   or not isinstance(launch, LaunchConfig) for name, launch in stages)
            or len({name for name, _ in stages}) != len(stages)):
        raise ValueError("DSV4 decode stage selector returned invalid launches")
    return stages


def select_dsv4_decode_split_counts(
    hardware_id: str,
    shape: Mapping[str, int],
    dtype: Optional[str],
    variant: str,
    attributes: Mapping[str, object],
    hardware,
) -> tuple[int, ...]:
    """Route a DSV4 split-KV decode plan request to its launch owner.

    The per-request split counts are a hardware launch decision owned by the
    hardware launch package (H200 ``vector_launch``); Serving lowering and
    predictors consume this decision and never derive it themselves.
    """

    canonical_id = _require_launch_hardware(hardware_id)
    _require_launch_hardware_spec(
        canonical_id, hardware, "dsv4_decode_split_counts")
    if not isinstance(shape, Mapping):
        raise TypeError("split-count shape must be a mapping")
    if not isinstance(attributes, Mapping):
        raise TypeError("split-count attributes must be a mapping")
    selector = _launch_function(
        canonical_id, "vector_launch", "select_dsv4_decode_split_counts")
    counts = selector(shape, dtype, variant, attributes, hardware)
    if (not isinstance(counts, tuple)
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
                   for v in counts)):
        raise TypeError(
            f"{canonical_id} split-count selector must return a tuple of "
            "positive integers")
    return counts


def select_kda_verification_stage(hardware_id, shape, dtype, attributes, hardware):
    """Bind one pure K3 verification stage to the pinned vLLM 0.30 SD layout.

    In mamba_cache_mode=none each row has 1+K consecutive table columns.
    A physical cache block holds BF16 convolution history then FP32 state.
    Both leading strides derive from the same allocator block stride.
    """
    roles = {"convolution": "spec_convolution", "recurrent": "spec_recurrent", "output_norm": "output_norm"}
    fields = {"stage", "query_start_loc", "state_indices", "state_pool_slots", "spec_depth",
              "state_stride_bytes", "num_accepted_tokens", "gate_lower_bound", "source_component"}
    if (fields - attributes.keys() or attributes["stage"] not in roles
            or {"rows", "heads", "head_dim"} - shape.keys()):
        raise ValueError("K3 verification requires the complete direct-output stage and state metadata")
    if (any(key.startswith("source_") and key != "source_component" for key in attributes)
            or "model_execution_version" in attributes or "conv_kernel" in shape or "max_query_len" in shape):
        raise ValueError("K3 verification cannot override the pinned source ABI")
    depth, stride = attributes["spec_depth"], attributes["state_stride_bytes"]
    if type(depth) is not int or depth <= 0 or type(stride) is not int or stride <= 0 or stride % 4:
        raise ValueError("K3 verification requires a positive depth and FP32-aligned block stride")
    select = source_launch_function(hardware_id, "select_kda_spec_decode_recipe")
    program = select({**shape, "conv_kernel": 4, "max_query_len": depth + 1}, dtype, {
        **attributes, "model_execution_version": "vllm_0_30_0",
        "source_batch_program": "pure_spec_triton_direct_output", "source_compiler": "triton_3_7_1_cuda_sm90",
        "source_input_layout": "packed_projection_and_dense_conv_output", "source_raw_gate_layout": "contiguous_bf16",
        "source_conv_weight_layout": "channels_taps_fp32", "source_conv_state_dtype": "bf16",
        "source_recurrent_state_dtype": "fp32", "source_state_inner_layout": "heads_value_key_contiguous",
        "source_state_indices_dtype": "int32", "source_accepted_tokens_dtype": "int32", "source_query_start_dtype": "int32",
        "source_recoverssm": False, "source_checkpoint_state": "disabled", "source_graph_padding": "none",
        "source_output_copy_alias": "same_view", "source_output_norm_implementation": "forward_cuda",
        "source_output_norm_alias": "same_view", "source_configured_num_spec": depth,
        "source_state_indices_row_stride_elements": depth + 1, "source_state_indices_column_stride_elements": 1,
        "source_accepted_tokens_stride_elements": 1, "source_query_start_stride_elements": 1,
        "source_state_slot_stride_elements": stride // 4, "source_conv_slot_stride_elements": stride // 2,
        "source_conv_state_length": 3 + depth, "source_conv_state_layout": "SD",
        "source_conv_channel_stride_elements": 1, "source_conv_tap_stride_elements": 3 * shape["heads"] * shape["head_dim"],
        "source_norm_eps": 1e-5}, hardware)
    return replace(dict(program)[roles[attributes["stage"]]], execution_variant="kimi_k3_kda_decode")


def select_launch_config(
    hardware_id: str,
    kernel_type: KernelType | str,
    shape: Mapping[str, int],
    dtype: str,
    variant: str,
    attributes: Mapping[str, object],
    hardware,
) -> LaunchConfig:
    """Select one complete launch without importing any predictor module."""

    canonical_id = canonical_hardware_id(hardware_id)
    kind = KernelType.parse(kernel_type)
    if canonical_id not in _HARDWARE_PACKAGES:
        raise NotImplementedError(
            f"no production launch selector for {canonical_id}")
    if hardware is None:
        raise ValueError("launch selection requires an explicit HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "launch")
    if dtype is None or not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"{kind.value} launch selection requires dtype")
    if variant is None or not isinstance(variant, str) or not variant.strip():
        raise ValueError(f"{kind.value} launch selection requires variant")
    if not isinstance(shape, Mapping):
        raise TypeError("launch shape must be a mapping")
    if not isinstance(attributes, Mapping):
        raise TypeError("launch attributes must be a mapping")

    normalized_variant = variant.strip().lower()
    if "compiled_mm_out_runtime" in attributes or "source_compiled_mm_mode" in attributes:
        if kind is not KernelType.GEMM or normalized_variant != "gemm":
            raise ValueError("compiled mm.out requires a dense GEMM")
        return _launch_function(canonical_id, "gemm_launch", "select_compiled_mm_out_launch")(
            shape, dtype, normalized_variant, attributes, hardware=hardware)
    if (kind is KernelType.VECTOR and normalized_variant == "kimi_k3_kda_decode"
            and "source_component" in attributes and attributes["source_component"] == "vllm_0_30_kimi_k3_spec_decode"):
        return select_kda_verification_stage(canonical_id, shape, dtype, attributes, hardware)
    if ("source_rope_program" in attributes and attributes["source_rope_program"] == MACA_INDUCTOR_LLAMA_ROTARY
            and (canonical_id != "metax_c500" or kind is not KernelType.VECTOR or normalized_variant != "rotary")):
        raise ValueError("the C500 Inductor rotary source requires its C500 VECTOR/rotary provider")
    if kind is KernelType.VECTOR and normalized_variant == "gather" and "torch213_embedding_sms" in attributes:
        sms = attributes["torch213_embedding_sms"]
        if (type(sms) is not int or sms != hardware.num_compute_units
                or {"index_select_source", "torch213_copy_views", "mla_q_concat_views", "torch213_mla_cat_views", "torch213_cat_views"}
                & attributes.keys()):
            raise ValueError("Torch embedding launch requires its own gather source and device SM count")
        return source_launch_function(canonical_id, "torch213_tp1_embedding_geometry")(
            shape["rows"], shape["hidden"], shape["source_rows"], dtype, sms, standalone=True)
    if normalized_variant == "fa3_prepare_varlen":
        if kind is not KernelType.VECTOR or dtype.strip().lower() != "int32":
            raise ValueError("FA3 prepare launch requires VECTOR/INT32 source metadata")
        return select_fa3_prepare_varlen_launch(hardware, shape["batch"])
    if (kind is KernelType.VECTOR
            and normalized_variant in (
                "kv_cache", "kvcache", "paged_kv_cache")):
        raise ValueError(
            "KV cache launch selection requires KernelType.KV_CACHE with "
            "the paged_kv_cache variant")
    if (kind is KernelType.KV_CACHE
            and normalized_variant in ("kv_cache", "kvcache")):
        raise ValueError(
            "KV cache launch selection requires the canonical "
            "paged_kv_cache variant")
    if kind is KernelType.KV_CACHE and normalized_variant == (
            "paged_kv_cache"):
        module_name, function_name = "vector_launch", "select_vector_launch"
        selector = _launch_function(canonical_id, module_name, function_name)
        launch = selector(
            shape, dtype, "kv_cache", attributes, hardware=hardware)
        return replace(launch, execution_variant="paged_kv_cache")
    target_selectors = {
        KernelType.GEMM: ("gemm_launch", "select_target_gemm_launch"),
        KernelType.FLASH_ATTN: (
            "flash_attn_launch", "select_target_mla_launch"),
        KernelType.VECTOR: ("vector_launch", "select_target_vector_launch"),
        KernelType.SPARSE_ATTN_INDEXER: (
            "vector_launch", "select_sparse_attn_indexer_launch"),
        KernelType.SPARSE_ATTN: (
            "vector_launch", "select_sparse_attn_launch"),
        KernelType.KV_CACHE: (
            "vector_launch", "select_kv_cache_update_launch"),
        # The Kimi W4A16 aggregate is target-model specific even though its
        # selector lives beside the ordinary A800 FusedMoE projections.
        KernelType.FUSED_MOE: (
            "fused_moe_launch", "select_target_fused_moe_launch"),
    }
    target_variants = {
        "batched_gemm", "moe_router", "layernorm", "mla_rope",
        "mla_prefill", "mla_decode", "mla_absorbed_prefill",
        "dsa_indexer_prefill", "dsa_indexer_decode", "dsa_indexer_mixed",
        "dsa_index_reuse", "dsa_sparse_prefill", "dsa_sparse_decode",
        "mla_kv_cache", "dsa_fp8_index_cache", "routed_experts",
        "dsv4_indexer_prefill", "dsv4_indexer_decode",
        "dsv4_sparse_prefill", "dsv4_sparse_decode",
        "dsv4_compressed_state_cache", "dsv4_compressor_state_cache",
        "dsv4_qnorm_rope_kv_insert", "dsv4_q_kv_rmsnorm", "dsv4_short_context_topk", "dsv41_save_compress_norm",
        "dsv32_fused_norm_rope", "dsv32_fused_q", "dsv32_eh_norm", "dsv32_embed_eh_norm", "dsv32_embed_norm",
        "dsv4_inv_rope_fp8_quant", "dsv4_moe_route",
        "mhc_post_prenorm", "mhc_pre_norm", "mhc_pre_norm_broadcast",
        "mhc_post", "hc_head",
    }
    if normalized_variant in target_variants:
        if kind not in target_selectors:
            raise NotImplementedError(
                f"no source-backed {canonical_id} launch selector for "
                f"{kind.value}/{normalized_variant}")
        module_name, function_name = target_selectors[kind]
        try:
            selector = _launch_function(canonical_id, module_name, function_name)
        except NotImplementedError as exc:
            raise NotImplementedError(
                f"no source-backed {canonical_id} launch selector for {kind.value}/{normalized_variant}: {exc}") from exc
        launch = selector(
            shape, dtype, normalized_variant, attributes, hardware=hardware)
        if launch.execution_variant != normalized_variant:
            raise ValueError(
                "target launch selector changed the requested variant")
        return launch
    if kind not in _KERNEL_SELECTORS:
        raise ValueError(f"{kind.value} does not use compute launch geometry")
    module_name, function_name = _KERNEL_SELECTORS[kind]
    selector = _launch_function(canonical_id, module_name, function_name)
    launch = selector(
        shape, dtype, variant, attributes, hardware=hardware)
    if launch.execution_variant is None:
        raise ValueError(
            f"{canonical_id} {kind.value} selector did not declare "
            "LaunchConfig.execution_variant")
    return launch


def select_bf16_sparse_tile_recipe(hardware_id, shape, dtype, variant, attributes, hardware):
    """Prepare fixed FlashMLA source stages, or its explicitly conditional BF16 core."""
    layout = {"rows": sum(attributes["q_lens"]), "num_heads": shape["num_query_heads"],
        "qk_head_dim": shape["qk_head_dim"], "v_head_dim": shape["v_head_dim"],
        "topk": attributes["topk_capacity"]}
    tag = attributes["sparse_tile_model"]
    if tag in ("flashmla_sm90_bf16_reference", "sm90_bf16_causal_window_reference",
            "kimi_k31_single_tile_remap_bf16_core_reference"):
        _require_launch_hardware_spec(hardware_id, hardware, "BF16 sparse reference recipe")
        select_core = source_launch_function(hardware_id, "select_dsa_bf16_flashmla_core_recipe")
        return select_core(layout, dtype, torch213_wrapper_attributes(hardware_id, attributes), hardware,
            decode_only=variant == "dsa_sparse_decode")
    if tag != "flashmla_sm90_bf16_source":
        raise ValueError("unknown BF16 sparse tile model")
    layout.update(block_size=attributes["source_block_size"], block_stride_rows=attributes["source_block_stride_rows"])
    return select_workload_source_launch_recipe(hardware_id, layout, dtype, variant, attributes, hardware)


def select_workload_source_launch_recipe(hardware_id, shape, dtype, variant, attributes, hardware):
    """Select physical source stages beside an existing logical cost model.

    One logical math operation may have several native submissions. Return
    their existing LaunchConfig descriptors rather than mislabeling an
    aggregate launch. The logical spec and Roofline stay unchanged; Midlayer
    may explicitly expand a supported bound recipe into physical predictions.
    """
    canonical_id = _require_launch_hardware(hardware_id)
    if hardware is None:
        raise ValueError("source recipe requires an explicit matching HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "source recipe")
    if variant == "vllm_mtp_eager":
        return _launch_function(canonical_id, "mtp_launch", "select_mtp_eager_stage_recipe")(
            shape, dtype, attributes, hardware)
    if variant == "mla_decode":
        return _launch_function(canonical_id, "flashmla_dense_launch", "select_dense_flashmla_decode_recipe")(
            shape, dtype, attributes, hardware)
    if variant == "dspark_prepare_query":
        return _launch_function(canonical_id, "dspark_launch", "select_dspark_prepare_query_recipe")(
            shape, dtype, attributes, hardware)
    if variant == "dspark_noncausal_indices":
        return _launch_function(canonical_id, "dspark_launch", "select_dspark_noncausal_indices_recipe")(
            shape, dtype, attributes, hardware)
    if variant == "dspark_primitive":
        return _launch_function(canonical_id, "dspark_launch", "select_dspark_primitive_recipe")(
            shape, dtype, attributes, hardware)
    if variant == "marlin_routed_experts":
        return _launch_function(canonical_id, "marlin_launch", "select_marlin_prepared_expert_launch_recipe")(
            shape, dtype, attributes, hardware)
    if variant == "routed_experts":
        if attributes["routed_weight_dtype"] == "fp8":
            return _launch_function(canonical_id, "moe_fp8_launch", "select_source_fp8_moe_recipe")(
                shape, dtype, attributes, hardware)
        if attributes["routed_weight_dtype"] == "bf16":
            return _launch_function(canonical_id, "moe_source_launch", "select_source_expert_launch_recipe")(
                shape, dtype, attributes, hardware)
        raise NotImplementedError("expert source recipe requires exact BF16 or block128 FP8 weight storage")
    if variant == "dsv4_indexer_q_rope_quant":
        launch = _launch_function(canonical_id, "v4_indexer_launch", "select_v4_indexer_q_launch")(
            shape, dtype, attributes, hardware)
        return (("q_rope_quant", launch),)
    if variant == "dsv4_short_context_topk":
        return _launch_function(canonical_id, "v4_indexer_launch", "select_v4_short_context_indexer_recipe")(
            shape, dtype, attributes, hardware)
    if variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode"):
        if ((variant == "dsv4_indexer_prefill" and shape["num_decode_tokens"] != 0)
                or (variant == "dsv4_indexer_decode" and shape["num_prefill_tokens"] != 0)):
            raise ValueError("V4 source recipe phase disagrees with its actual token partition")
        return _launch_function(canonical_id, "v4_indexer_launch", "select_v4_prepared_indexer_recipe")(
            shape, dtype, attributes, hardware)
    if variant in ("dsa_indexer_decode", "dsa_indexer_prefill", "dsa_indexer_mixed"):
        decode, prefill = shape["num_decode_tokens"], shape["num_prefill_tokens"]
        if ((variant == "dsa_indexer_decode" and prefill != 0)
                or (variant == "dsa_indexer_prefill" and decode != 0)
                or (variant == "dsa_indexer_mixed" and (decode <= 0 or prefill <= 0))):
            raise ValueError("DSA source recipe phase disagrees with its actual token partition")
        return _launch_function(canonical_id, "dsa_launch", "select_dsa_prepared_indexer_recipe")(
            shape, dtype, attributes, hardware)
    if variant in ("dsa_sparse_decode", "dsa_sparse_prefill", "dsa_sparse_mixed"):
        if attributes["source_kv_cache_layout"] == "paged_bf16_rows_576":
            return _launch_function(canonical_id, "flashmla_sparse_launch", "select_dsa_bf16_flashmla_attention_recipe")(
                shape, dtype, attributes, hardware)
        return _launch_function(canonical_id, "flashmla_sparse_launch", "select_dsa_flashmla_attention_recipe")(
            shape, dtype, attributes, hardware)
    raise NotImplementedError("workload source recipe variant is not bound")


def select_bounded_dsa_indexer_recipe(hardware_id, variant, shape, attributes, hardware):
    """Source recipe for ordinary unpadded decode and chunked prefill rows."""
    decode = sum(q for q, phase in zip(attributes["q_lens"], attributes["request_phases"], strict=True)
        if phase == "decode")
    rows = sum(attributes["q_lens"])
    physical = {"batch": decode, "next_n": 1, "rows": rows,
        "num_decode_tokens": decode, "num_prefill_tokens": rows - decode,
        "num_heads": shape["num_query_heads"], "head_dim": shape["head_dim"],
        "block_size": attributes["source_block_size"], "max_model_len": attributes["source_max_model_len"],
        "topk": attributes["topk_capacity"]}
    return select_workload_source_launch_recipe(hardware_id, physical, "fp8", variant, attributes, hardware)


def dsa_cooperative_topk_cluster(hardware_id, recipe):
    """Validate the cooperative-only source-cost domain through its launch owner."""
    canonical_id = _require_launch_hardware(hardware_id)
    return _launch_function(canonical_id, "dsa_launch", "require_dsa_cooperative_topk_cluster")(recipe)


def dsa_decode_topk_source_route(hardware_id, recipe):
    """Return the launch-bound decode TopK route facts through its launch owner."""
    canonical_id = _require_launch_hardware(hardware_id)
    return _launch_function(canonical_id, "dsa_launch", "dsa_decode_topk_source_route")(recipe)


def select_flash_attn_copy_launches(
    hardware_id: str,
    shape: Mapping[str, int],
    attributes: Mapping[str, object],
    hardware,
) -> tuple[tuple[str, str, int, LaunchConfig], ...]:
    """Select backend-defined physical copies surrounding FlashAttention."""

    canonical_id = canonical_hardware_id(hardware_id)
    if canonical_id not in _HARDWARE_PACKAGES:
        raise NotImplementedError(
            f"no FlashAttention copy selector for {canonical_id}")
    if hardware is None:
        raise ValueError(
            "FlashAttention copy launch selection requires an explicit HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "launch")
    selector = _launch_function(canonical_id, "flash_attn_launch", "select_flash_attn_copy_launches")
    selections = tuple(selector(shape, attributes, hardware=hardware))
    for position, dtype, element_count, launch in selections:
        if position not in ("before", "after"):
            raise ValueError(
                "FlashAttention copy position must be 'before' or 'after'")
        if dtype not in ("bf16", "float32"):
            raise ValueError(
                f"unsupported FlashAttention copy dtype: {dtype!r}")
        if (isinstance(element_count, bool)
                or not isinstance(element_count, int)
                or element_count <= 0):
            raise ValueError(
                "FlashAttention copy element_count must be a positive integer")
        if (not isinstance(launch, LaunchConfig)
                or launch.execution_variant != "elementwise"):
            raise ValueError(
                "FlashAttention copy selector must emit elementwise launches")
    return selections


def select_flash_attn_forward_partition(
    hardware_id: str,
    shape: Mapping[str, int],
    variant: str,
    attributes: Mapping[str, object],
) -> tuple[FlashAttentionForwardPart, ...]:
    """Select the backend pathways one logical FlashAttention call runs.

    An empty result means the backend executes the call whole.
    """

    canonical_id = canonical_hardware_id(hardware_id)
    if canonical_id not in _HARDWARE_PACKAGES:
        raise NotImplementedError(
            f"no FlashAttention forward partition for {canonical_id}")
    parts = tuple(_launch_function(
        canonical_id, "flash_attn_launch",
        "select_flash_attn_forward_partition")(shape, variant, attributes))
    if any(not isinstance(part, FlashAttentionForwardPart) for part in parts):
        raise TypeError(
            "FlashAttention forward partition must emit "
            "FlashAttentionForwardPart values")
    if parts:
        covered = sorted(
            index for part in parts for index in part.request_indexes)
        if covered != list(range(len(attributes["q_lens"]))):
            raise ValueError(
                "FlashAttention forward partition must cover every request "
                "exactly once")
    return parts


def select_flash_attn_output_fill_launches(
    hardware_id: str,
    shape: Mapping[str, int],
    dtype: str,
    attributes: Mapping[str, object],
    hardware,
) -> tuple[tuple[str, int, LaunchConfig], ...]:
    """Select the backend-defined output-buffer fill around FlashAttention."""

    canonical_id = canonical_hardware_id(hardware_id)
    if canonical_id not in _HARDWARE_PACKAGES:
        raise NotImplementedError(
            f"no FlashAttention output fill selector for {canonical_id}")
    if hardware is None:
        raise ValueError(
            "FlashAttention output fill selection requires an explicit "
            "HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "launch")
    selector = _launch_function(canonical_id, "flash_attn_launch", "select_flash_attn_output_fill_launches")
    selections = tuple(selector(shape, dtype, attributes, hardware=hardware))
    for fill_dtype, element_count, launch in selections:
        if fill_dtype not in ("bf16", "fp16"):
            raise ValueError(
                "unsupported FlashAttention output fill dtype: "
                f"{fill_dtype!r}")
        if (isinstance(element_count, bool)
                or not isinstance(element_count, int)
                or element_count <= 0):
            raise ValueError(
                "FlashAttention output fill element_count must be a "
                "positive integer")
        if (not isinstance(launch, LaunchConfig)
                or launch.execution_variant != "elementwise"):
            raise ValueError(
                "FlashAttention output fill selector must emit elementwise "
                "launches")
    return selections


def select_source_flash_attn_partial_launch(hardware_id, shape, dtype, variant, attributes, hardware):
    """Ask the existing H200 fresh-prefill owner for its partial main.

    This source domain owns no general setup/copy/fill ABI. In particular,
    the one-INT32 scheduler reset remains an explicit small omission in the
    existing partial predictor, rather than an invented ATen build identity.
    """
    canonical_id = _require_launch_hardware(hardware_id)
    _require_launch_hardware_spec(canonical_id, hardware, "partial attention source")
    if (canonical_id != "nvidia_h200" or variant != "prefill" or dtype != "bf16"
            or attributes["source_component"] != "symbolic_gqa_mathematical"
            or attributes["source_model_execution_version"] != "vllm_0_30_0"
            or attributes["launch_strategy"] != "heuristic"):
        return None
    owns = _launch_function(canonical_id, "flash_attn_launch", "owns_select_flash_attn_launch")
    if not owns(shape, dtype, variant, attributes, hardware):
        return None
    return _launch_function(canonical_id, "flash_attn_launch", "select_flash_attn_launch")(
        shape, dtype, variant, attributes, hardware)


def normalize_flash_attn_execution_attributes(
    hardware_id: str,
    shape: Mapping[str, int],
    attributes: Mapping[str, object],
) -> Mapping[str, object]:
    """Return source-level attributes actually passed to the backend ABI."""

    canonical_id = canonical_hardware_id(hardware_id)
    if canonical_id not in _HARDWARE_PACKAGES:
        raise NotImplementedError(
            f"no FlashAttention execution contract for {canonical_id}")
    normalized = _launch_function(
        canonical_id, "flash_attn_launch", "normalize_flash_attn_execution_attributes")(
        shape, attributes)
    if not isinstance(normalized, Mapping):
        raise TypeError(
            "FlashAttention execution attributes must be a mapping")
    return dict(normalized)


def select_flash_attn_setup_launches(
    hardware_id: str,
    shape: Mapping[str, int],
    dtype: str,
    variant: str,
    attributes: Mapping[str, object],
    hardware,
) -> tuple[FlashAttentionSetupLaunch, ...]:
    """Select source-defined setup kernels preceding FlashAttention."""

    canonical_id = canonical_hardware_id(hardware_id)
    if canonical_id not in _HARDWARE_PACKAGES:
        raise NotImplementedError(
            f"no FlashAttention setup selector for {canonical_id}")
    if hardware is None:
        raise ValueError(
            "FlashAttention setup launch selection requires an explicit "
            "HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "launch")
    selections = tuple(_launch_function(
        canonical_id, "flash_attn_launch", "select_flash_attn_setup_launches")(
        shape, dtype, variant, attributes, hardware=hardware))
    if any(not isinstance(item, FlashAttentionSetupLaunch)
           for item in selections):
        raise TypeError(
            "FlashAttention setup selector must emit "
            "FlashAttentionSetupLaunch values")
    return selections


def select_gemm_reducer_launch(
    hardware_id: str,
    shape: Mapping[str, int],
    dtype: str,
    variant: str,
    attributes: Mapping[str, object],
    hardware,
) -> LaunchConfig | None:
    """Select the hardware-owned reducer paired with one GEMM launch."""

    canonical_id = _require_launch_hardware(hardware_id)
    if hardware is None:
        raise ValueError(
            "GEMM reducer selection requires an explicit HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "reducer")
    if dtype is None or not isinstance(dtype, str) or not dtype.strip():
        raise ValueError("GEMM reducer selection requires dtype")
    if variant is None or not isinstance(variant, str) or not variant.strip():
        raise ValueError("GEMM reducer selection requires variant")
    if not isinstance(shape, Mapping):
        raise TypeError("GEMM reducer shape must be a mapping")
    if not isinstance(attributes, Mapping):
        raise TypeError("GEMM reducer attributes must be a mapping")

    if "compiled_mm_out_runtime" in attributes or "source_compiled_mm_mode" in attributes:
        reducer = _launch_function(canonical_id, "gemm_launch", "select_compiled_mm_out_launch")(
            shape, dtype, variant, attributes, hardware=hardware, reducer=True)
    else:
        reducer = _launch_function(canonical_id, "gemm_launch", "select_gemm_reducer_launch")(
            shape, dtype, variant, attributes, hardware=hardware)
    if reducer is None:
        return None
    if not isinstance(reducer, LaunchConfig):
        raise TypeError(
            f"{canonical_id} GEMM reducer selector must return "
            "LaunchConfig or None")
    if reducer.execution_variant != "gemm_reduce":
        raise ValueError(
            f"{canonical_id} GEMM reducer selector did not declare "
            "execution_variant='gemm_reduce'")
    return reducer


def select_block_fp8_input_quant_launch(
    hardware_id: str,
    gemm_launch: LaunchConfig,
    element_count: int,
    hardware,
) -> LaunchConfig | None:
    """Return the separate activation quantiser a block-FP8 launch needs.

    vLLM 0.24 quantises the BF16 activation of a DeepGEMM 1d2d linear with a
    separate ``per_token_group_quant_8bit`` launch (source geometry in
    ``block_fp8_gemm``); the swap-AB path quantises inside its own call and
    every other GEMM launch has no quantiser.  The launch follows from the
    selected GEMM algorithm, which only a hardware package that owns
    block-FP8 selection emits.
    """

    from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
        DEEPGEMM_1D2D_ALGORITHM,
    )

    if gemm_launch.algorithm != DEEPGEMM_1D2D_ALGORITHM:
        return None
    canonical_id = canonical_hardware_id(hardware_id)
    _require_launch_hardware_spec(canonical_id, hardware, "quant")
    return per_token_group_quant_launch(element_count)


def select_vllm030_deepgemm_input_quant_launch(hardware_id, shape, hardware):
    """Select the SM90 BF16 group128 producer for the vLLM 0.30 DeepGEMM call."""
    canonical_id = _require_launch_hardware(hardware_id)
    _require_launch_hardware_spec(canonical_id, hardware, "quant")
    return _launch_function(canonical_id, "fp8_quant_launch",
                            "select_deepgemm_input_quant_launch")(shape)


def select_fused_moe_input_quant_launch(
    hardware_id: str,
    moe_launch: LaunchConfig,
    element_count: int,
    hardware,
) -> LaunchConfig | None:
    """Return the activation quantiser in front of one fused-MoE GEMM.

    Only the FP8 block-128 Triton fused MoE (a launch only a hardware package
    that owns it emits) quantises its GEMM input with a separate
    ``per_token_group_quant_8bit`` launch.
    """

    from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
        FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX,
        SGLANG_FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX,
    )

    if not moe_launch.algorithm.startswith((
            FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX,
            SGLANG_FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX)):
        return None
    canonical_id = canonical_hardware_id(hardware_id)
    _require_launch_hardware_spec(canonical_id, hardware, "quant")
    return per_token_group_quant_launch(element_count)


def per_token_group_quant_launch(element_count: int) -> LaunchConfig:
    """The vLLM 0.24 ``per_token_group_quant_8bit`` launch of one tensor."""

    from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
        PER_TOKEN_GROUP_QUANT_ALGORITHM,
        per_token_group_quant_geometry,
    )

    ctas, threads = per_token_group_quant_geometry(element_count)
    return LaunchConfig(
        algorithm=PER_TOKEN_GROUP_QUANT_ALGORITHM,
        grid=(ctas, 1, 1),
        block=(threads, 1, 1),
        tiling=None,
        parameters={},
        execution_variant="fp8_group_quant",
    )


def bf16_expert_weight_validator(hardware_id: str):
    """Select any provider constraints independent of token counts and routing.

    This is only an early rejection. All calls still resolve the complete
    recipe, launch and model binding with the actual per-step route.
    """
    canonical = _require_launch_hardware(hardware_id)
    provider = import_module(f"{_HARDWARE_PACKAGES[canonical]}.fused_moe_launch")
    if "validate_bf16_expert_weights" in vars(provider):
        return provider.validate_bf16_expert_weights
    return None


def select_fused_moe_recipe(
    hardware_id: str,
    shape: Mapping[str, int],
    hardware,
    selection_attributes: Mapping[str, object] | None = None,
) -> tuple[str, ...]:
    """Return one hardware-owned full fused-MoE kernel sequence."""

    canonical_id = _require_launch_hardware(hardware_id)
    if hardware is None:
        raise ValueError("fused-MoE recipe selection requires an explicit HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "recipe")
    if not isinstance(shape, Mapping):
        raise TypeError("fused-MoE recipe shape must be a mapping")
    selector = _launch_function(
        canonical_id, "fused_moe_launch", "select_fused_moe_recipe")
    if selection_attributes is not None and not isinstance(selection_attributes, Mapping):
        raise TypeError("fused-MoE selection attributes must be a mapping")
    recipe = selector(shape, hardware=hardware, attributes=selection_attributes)
    if not isinstance(recipe, tuple) or not recipe:
        raise TypeError("fused-MoE recipe must be a non-empty tuple")
    if any(not isinstance(item, str) or not item for item in recipe):
        raise TypeError("fused-MoE recipe entries must be non-empty strings")
    if recipe.count("w1") != 1 or recipe.count("w2") != 1:
        raise ValueError("fused-MoE recipe must contain exactly one w1 and w2")
    helper_roles = ({"logits_cast", "normalize_sum", "normalize_div",
                     "expert_ids_long", "expert_map_lookup"}
        if canonical_id in SM90_SOURCE_HARDWARE_IDS and selection_attributes is not None
        and selection_attributes["model_execution_version"] == "vllm_0_11_0" else set())
    if (canonical_id in SM90_SOURCE_HARDWARE_IDS and selection_attributes is not None
            and "source_moe_implementation" in selection_attributes
            and selection_attributes["source_moe_implementation"] == "modular_triton"):
        helper_roles.update(("expert_ids_long", "expert_map_lookup"))
    invalid = [
        item for item in recipe
        if item not in ("w1", "w2") and not item.startswith("moe_") and item not in helper_roles
    ]
    if invalid:
        raise ValueError(f"invalid fused-MoE recipe entries: {invalid}")
    return recipe


def select_fused_moe_cast_roles(
    hardware_id: str,
    shape: Mapping[str, int],
    hardware,
    selection_attributes: Mapping[str, object] | None = None,
) -> tuple[str, ...]:
    """Return the typed Cast invocations in one hardware FusedMoE recipe.

    A recipe only records that a physical ``moe_cast`` kernel occurs.  The
    source ABI determines which logical tensor it converts, and that identity
    changes both its element count and its traffic.  Keep that dispatch beside
    the hardware-owned recipe rather than inferring a role from its ordinal in
    a consumer.
    """

    canonical_id = _require_launch_hardware(hardware_id)
    if hardware is None:
        raise ValueError("fused-MoE cast-role selection requires an explicit HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "cast-role")
    if not isinstance(shape, Mapping):
        raise TypeError("fused-MoE cast-role shape must be a mapping")
    selector = _launch_function(
        canonical_id, "fused_moe_launch", "select_fused_moe_cast_roles")
    roles = selector(shape, hardware=hardware, attributes=selection_attributes)
    if not isinstance(roles, tuple):
        raise TypeError("fused-MoE cast roles must be a tuple")
    allowed_roles = {"topk_ids", "expert_tokens"}
    if any(role not in allowed_roles for role in roles):
        raise ValueError(
            "fused-MoE cast roles must be drawn from "
            f"{sorted(allowed_roles)}, got {roles!r}")
    if len(set(roles)) != len(roles):
        raise ValueError("fused-MoE cast roles cannot repeat")
    recipe = select_fused_moe_recipe(canonical_id, shape, hardware, selection_attributes)
    if recipe.count("moe_cast") != len(roles):
        raise ValueError(
            "fused-MoE recipe cast count disagrees with typed cast roles")
    return roles


def select_fused_moe_reduce_work_fractions(
    hardware_id: str,
    shape: Mapping[str, int],
    hardware,
    selection_attributes: Mapping[str, object] | None = None,
) -> tuple[float, ...]:
    """Return hardware-source-derived work shares for ``moe_reduce`` calls."""

    canonical_id = _require_launch_hardware(hardware_id)
    if hardware is None:
        raise ValueError(
            "fused-MoE reduction selection requires an explicit HWSpec")
    _require_launch_hardware_spec(canonical_id, hardware, "reduction")
    if not isinstance(shape, Mapping):
        raise TypeError("fused-MoE reduction shape must be a mapping")
    recipe = select_fused_moe_recipe(
        canonical_id, shape, hardware=hardware, selection_attributes=selection_attributes)
    expected_count = recipe.count("moe_reduce")
    if expected_count == 0:
        return ()
    selector = _launch_function(
        canonical_id, "fused_moe_launch", "select_fused_moe_reduce_work_fractions")
    fractions = selector(shape, hardware=hardware, attributes=selection_attributes)
    if not isinstance(fractions, tuple):
        raise TypeError(
            "fused-MoE reduction work fractions must be a tuple")
    if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0 < float(value) <= 1
            for value in fractions):
        raise ValueError(
            "fused-MoE reduction work fractions must be finite values in "
            "(0, 1]")
    normalized = tuple(float(value) for value in fractions)
    if normalized and not math.isclose(
            sum(normalized), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            "fused-MoE reduction work fractions must sum to one")
    if expected_count != len(normalized):
        raise ValueError(
            "fused-MoE recipe and reduction work fractions disagree: "
            f"recipe_count={expected_count}, "
            f"fraction_count={len(normalized)}")
    return normalized


_SOURCE_LAUNCH_FUNCTIONS = {
    "legacy_expert_map_elements": "moe_legacy_launch",
    "modular_expert_map_elements": "moe_source_launch",
    "select_modular_expert_map_launch": "moe_source_launch",
    "source_alignment_stages": "moe_aux_launch",
    "select_source_moe_aux_launch": "moe_aux_launch",
    "select_deepgemm_input_quant_launch": "fp8_quant_launch",
    "select_source_fp8_group_quant_launch": "moe_fp8_launch",
    "select_source_fp8_silu_quant_launch": "moe_fp8_launch",
    "select_legacy_bf16_external_aggregate_launch": "gemm_launch",
    "select_real_fp16_external_gemm_launch": "gemm_launch",
    "select_real_fp16_single_gemm_launch": "gemm_launch",
    "select_legacy_moe_aux_resources": "legacy_vector_resources",
    "select_legacy_vector_resources": "legacy_vector_resources",
    "validate_mhc_tilelang_stage": "mhc_launch",
    "source_topk_launch": "moe_aux_launch",
    "select_legacy_router_stage": "moe_router_launch",
    "validate_mtp_eager_launch": "mtp_launch",
    "legacy_compiled_row_launch": "source_vector_launch",
    "select_k3_attention_residual": "source_vector_launch",
    "torch213_integer_vector_index_geometry": "torch_vector_launch",
    "inductor_llama_rotary_launch": "vector_launch",
    "select_target_vector_launch": "vector_launch",
    "vllm024_paged_kv_launch": "vector_launch",
    "implementation_gemm_candidates": "gemm_launch",
    "partitioned_gemm_candidates": "gemm_launch",
    "ogs_dense_gemm_candidates": "gemm_launch",
    "deepgemm_grid_candidates": "gemm_launch",
    "validate_deepgemm_grid": "gemm_launch",
    "ordered_split_k_candidates": "gemm_launch",
    "mixed_split_k_candidates": "gemm_launch",
    "paired_split_k_candidates": "gemm_launch",
    "direct_store_gemm_candidates": "gemm_launch",
    "last_wave_gemm_candidates": "gemm_launch",
    "maca_wave64_gemm_candidates": "gemm_launch",
    "validate_maca_wave_launch": "gemm_launch",
    "validate_sm80_split_launch": "gemm_launch",
    "validate_sm90_linear_cluster": "gemm_launch",
    "rectangular_gemm_candidates": "gemm_launch",
    "disjoint_gemm_candidates": "gemm_launch",
    "factor_gemm_candidates": "gemm_launch",
    "general_gemm_candidates": "gemm_launch",
    "intensity_gemm_candidates": "gemm_launch",
    "static_gemm_candidates": "gemm_launch",
    "ffn_grid_gemm_candidates": "gemm_launch",
    "base_region_gemm_candidates": "gemm_launch",
    "batch_tile_gemm_candidates": "gemm_launch",
    "shifted_k_gemm_candidates": "gemm_launch",
    "fixed_grid_gemm_candidates": "gemm_launch",
    "host_gemm_candidates": "gemm_launch",
    "set_shape_gemm_candidates": "gemm_launch",
    "mc2_gemm_candidates": "gemm_launch",
    "select_resource_gemm_launches": "gemm_launch",
    "select_loop_merge_launch": "attention_aux_launch",
    "indexer_q_launch": "v4_indexer_launch",
    "select_torch213_fill_launch": "torch_vector_launch",
    "select_v41_row_topk_recipe": "v4_indexer_launch",
    "select_v41_logits_recipe": "v4_indexer_launch",
    "select_candidate_stage_launch": "v4_indexer_launch",
    "has_ordinary_mhc_tilelang_launch": "mhc_launch",
    "select_mhc_prenorm_launch": "mhc_launch",
    "select_vector_launch": "vector_launch",
    "normalize_cann_vector_launch": "vector_launch",
    "validate_vector_core_program": "vector_launch",
    "validate_cann_vector_tiling": "vector_launch",
    "validate_cann_moe_swiglu_launch": "vector_launch",
    "index_select_launch_limitation": "vector_launch",
    "can_bind_embedding_id_widen": "vector_launch",
    "can_bind_logits_cast": "vector_launch",
    "select_vllm030_vector_stage": "vector_launch",
    "select_k3_nope_launch": "vector_launch",
    "select_engram_hash_launch": "vector_launch",
    "engram_lookup_spec": "vector_launch",
    "select_engram_lookup_launch": "vector_launch",
    "select_engram_gate_launch": "vector_launch",
    "select_row_binary_launch": "torch_vector_launch",
    "select_clamped_swiglu_launch": "moe_aux_launch",
    "select_k31_prepared_kda_launches": "kda_chunk_launch",
    "select_kda_chunk_stage_launch": "kda_chunk_launch",
    "select_dsa_bf16_flashmla_core_recipe": "flashmla_sparse_launch",
    "select_packed_glm_sparse_recipe": "flashmla_sparse_launch",
    "single_group_sigmoid_topk_launch": "k3_moe_launch",
    "v3_grouped_topk_launch": "moe_aux_launch",
    "require_v3_expert_source": "moe_aux_launch",
    "select_k3_single_group_route": "k3_moe_launch",
    "select_mxfp8_marlin_source_launches": "gemm_launch",
    "select_vllm027_group_quant_launch": "fp8_quant_launch",
    "select_deepgemm_scale_alignment_launch": "fp8_quant_launch",
    "default_mxfp4_candidate_resources": "marlin_launch",
    "compiled_int4_candidate_resources": "marlin_launch",
    "select_compiled_mxfp4_expert_matrices": "marlin_launch",
    "derive_mxfp4_expert_matrices": "marlin_launch",
    "select_k3_marlin_auxiliary_launches": "marlin_launch",
    "select_kda_decode_launch": "kda_launch",
    "select_kda_spec_decode_recipe": "kda_spec_launch",
    "select_kda_output_copy_transfer": "kda_launch",
    "silu_block_issue_counts": "vector_launch",
    "vocab_parallel_embedding_geometry": "vector_launch",
    "torch213_logits_reorder_launch": "torch_vector_launch",
    "torch213_logits_index_recipe": "torch_vector_launch",
    "torch213_contiguous_cast_geometry": "torch_vector_launch",
    "pytorch_logits_cast_launch": "vector_launch",
    "pytorch_argmax_source_launch": "vector_launch",
    "pytorch_id_narrow_launch": "vector_launch",
    "_analytical_bf16_launch": "gemm_launch",
    "_ll_bf16_gate_launch": "gemm_launch",
    "torch213_tp1_embedding_geometry": "torch_vector_launch",
    "torch213_bf16_sigmoid_geometry": "torch_vector_launch",
    "torch213_bf16_scalar_mul_geometry": "torch_vector_launch",
    "torch213_model_buffer_copy_launch": "torch_vector_launch",
    "torch213_model_buffer_copy_submissions": "torch_vector_launch",
    "torch213_mla_cat_launch": "torch_vector_launch",
    "torch213_cat_launch": "torch_vector_launch",
    "concat_mla_q_launch": "flashmla_sparse_launch",
    "mla_context_gather_launch": "cache_launch",
    "k3_context_key_launch": "k3_mla_launch",
    "dense_flashmla_stage_specs": "flashmla_dense_launch",
    "dense_flashmla_bf16_recipe": "flashmla_dense_launch",
    "validate_dense_flashmla_launch": "flashmla_dense_launch",
}


def source_launch_function(hardware_id, name):
    """Resolve one closed source API through its hardware-owned package."""
    canonical = _require_launch_hardware(hardware_id)
    if name not in _SOURCE_LAUNCH_FUNCTIONS:
        raise ValueError("unknown source launch API")
    return _launch_function(canonical, _SOURCE_LAUNCH_FUNCTIONS[name], name)
