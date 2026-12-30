"""Shared lowering of one logical FusedMoE invocation into physical kernels.

Serving and Kernel Dataset Forward evaluate the same public logical FusedMoE
call.  This module is deliberately below both owners: it consumes already
validated routing/selection facts and creates only production ``KernelSpec``
objects.  It must never inspect profiler names, counters, or durations.
"""

from collections.abc import Mapping

from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import SM90_SOURCE_HARDWARE_IDS
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import (
    KernelType,
    KernelSpec,
    MOE_FILL_ROLES,
    _selected_vector_spec,
    glm_tp8_full_kernel,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import bind_unmasked_expert_sum, single_rank_bf16_router
from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import (
    moe_alignment_capacity,
    select_fused_moe_cast_roles,
    select_fused_moe_reduce_work_fractions,
    select_fused_moe_recipe,
    select_launch_config,
    source_launch_function,
)


def _expert_map_stage(hardware_id, version, shape, attributes, role):
    """Select the allocated ID count and conversion for the same rank and device as W1/W2."""
    if version == "vllm_0_11_0":
        count = source_launch_function(hardware_id, "legacy_expert_map_elements")
        return count(shape, attributes), None, "pytorch_2_8_sm90"
    if version == "vllm_0_30_0":
        count = source_launch_function(hardware_id, "modular_expert_map_elements")
        select = source_launch_function(hardware_id, "select_modular_expert_map_launch")
        elements = count(shape, attributes)
        return elements, select(elements, role), "pytorch_2_13_sm90"
    raise NotImplementedError(f"expert map source is unavailable for {version} on {hardware_id}")


def build_fused_moe_physical_specs(
    *,
    hardware_id: str,
    shape: Mapping[str, int],
    selection_shape: Mapping[str, int] | None = None,
    dtype: str,
    prediction_attributes: Mapping[str, object],
    selection_attributes: Mapping[str, object],
    hardware,
) -> tuple[KernelSpec, ...]:
    """Lower one source-defined logical FusedMoE call into KernelSpecs.

    ``prediction_attributes`` carries its routing topology, while
    ``selection_attributes`` carries only source-supported launch inputs such
    as the explicit launch policy.  Keeping both inputs separate prevents an
    evaluation observation from becoming a production launch decision.
    """

    if not isinstance(shape, Mapping):
        raise TypeError("FusedMoE physical-spec shape must be a mapping")
    if selection_shape is None:
        selection_shape = shape
    if not isinstance(selection_shape, Mapping):
        raise TypeError(
            "FusedMoE physical-spec selection_shape must be a mapping")
    if not isinstance(prediction_attributes, Mapping):
        raise TypeError(
            "FusedMoE physical-spec prediction attributes must be a mapping")
    if not isinstance(selection_attributes, Mapping):
        raise TypeError(
            "FusedMoE physical-spec selection attributes must be a mapping")

    required_prediction_attributes = {
        "tokens_per_expert",
        "local_tokens_per_expert",
        "expert_parallel_size",
        "expert_rank",
        "owned_experts",
        "expert_weight_tile_rows",
    }
    missing = required_prediction_attributes - set(prediction_attributes)
    if missing:
        raise ValueError(
            "FusedMoE physical-spec prediction attributes are incomplete: "
            f"missing={sorted(missing)}")
    if "source_moe_implementation" in prediction_attributes:
        raise ValueError("the expert implementation is selected by the deployment recipe")

    ascend018 = ("source_component" in selection_attributes
        and selection_attributes["source_component"] == "symbolic_unquantized_experts"
        and "routing_weight_dtype" in selection_attributes
        and selection_attributes["routing_weight_dtype"] == "bf16")
    expert_parallel_size = prediction_attributes["expert_parallel_size"]
    if (isinstance(expert_parallel_size, bool)
            or not isinstance(expert_parallel_size, int)
            or expert_parallel_size <= 0):
        raise ValueError(
            "FusedMoE physical-spec expert_parallel_size must be positive")
    if ascend018 and (hardware_id != "ascend_910b" or dtype != "bf16"
            or shape["experts"] % expert_parallel_size):
        raise ValueError(
            "Ascend0.18 BF16 experts require evenly partitioned expert storage")
    # The custom0.18 dispatcher already returns INT64 local-expert counts.
    # It is not the later full-range V2 ABI selected by E/H alone; its
    # public .to(int64) is an alias. Keep W1/activation/W2 shared, while
    # exposing dispatch/finalization as unbound mathematical source ports.
    recipe = (("moe_init_routing", "w1", "moe_swiglu", "w2", "moe_abs", "moe_token_unpermute")
        if ascend018 else select_fused_moe_recipe(
            hardware_id, selection_shape, hardware, selection_attributes))
    if hardware_id in SM90_SOURCE_HARDWARE_IDS and "source_router_state" in selection_attributes:
        router_state = selection_attributes["source_router_state"]
        if router_state == "prepared_topk_weights_and_ids":
            # The model's external router already owns casts and normalization.
            # Keep expert-map conversion, which belongs to aligned assignment.
            router_roles = {"logits_cast", "moe_topk", "normalize_sum", "normalize_div"}
            recipe = tuple(stage for stage in recipe if stage not in router_roles)
        elif router_state != "softmax_logits_ready":
            raise NotImplementedError(f"{hardware_id} MoE requires explicit router producer ownership")
    reduce_work_fractions = select_fused_moe_reduce_work_fractions(
        hardware_id, selection_shape, hardware, selection_attributes)
    cast_roles = (() if ascend018 else select_fused_moe_cast_roles(
        hardware_id, selection_shape, hardware, selection_attributes))
    reduce_invocations = recipe.count("moe_reduce")
    sum_invocations = recipe.count("moe_sum")
    silu_invocations = recipe.count("moe_silu")
    mul_invocations = recipe.count("moe_mul")
    fill_invocations = recipe.count("moe_fill")
    cast_invocations = recipe.count("moe_cast")
    if reduce_invocations != len(reduce_work_fractions):
        raise ValueError(
            "fused-MoE recipe and source-derived moe_reduce work fractions "
            "disagree")
    source_naive_fill = (hardware_id in SM90_SOURCE_HARDWARE_IDS
        and selection_attributes["model_execution_version"] == "vllm_0_30_0"
        and fill_invocations == 1)
    if fill_invocations not in (0, len(MOE_FILL_ROLES)) and not source_naive_fill:
        raise ValueError(
            "fused-MoE recipe must contain either zero or exactly three "
            "typed moe_fill invocations")
    if cast_invocations != len(cast_roles):
        raise ValueError(
            "fused-MoE recipe cast count disagrees with source-typed Cast "
            "roles")

    local_counts = prediction_attributes["local_tokens_per_expert"]
    if not isinstance(local_counts, tuple):
        raise TypeError(
            "FusedMoE physical-spec local_tokens_per_expert must be a tuple")
    if any(isinstance(count, bool) or not isinstance(count, int)
           or count < 0 for count in local_counts):
        raise ValueError(
            "FusedMoE physical-spec local routing counts must be "
            "non-negative integers")
    local_routed_rows = sum(local_counts)
    # An EP rank with no routed rows executes routing/finalization but has no
    # mathematical W1/W2/SwiGLU work.  Do not invent a zero-M launch.
    skip_empty_npu_projection = (
        hardware.kernel_memory_model == "npu_tile"
        and local_routed_rows == 0)
    graph_token_domain_attributes = {
        name: prediction_attributes[name]
        for name in (
            "graph_logical_tokens", "graph_model_input_tokens",
            "graph_runtime_mode", "model_input_shape",
        )
        if name in prediction_attributes
    }

    # Both CUDA wrappers size the sorted-ID allocation from W1's block-M.
    # Select W1 once, before the two helpers that consume this fact.
    prepared_sort = (hardware_id in SM90_SOURCE_HARDWARE_IDS and dtype == "bf16"
            and selection_attributes["model_execution_version"] == "vllm_0_30_0"
            and "moe_count_and_sort" in recipe
            and (single_rank_bf16_router(selection_attributes)
                 or (hardware_id == "nvidia_h200" and expert_parallel_size == 2
                     and "source_router_state" in selection_attributes
                     and selection_attributes["source_router_state"] == "prepared_topk_weights_and_ids"))
            and shape["tokens"] == selection_shape["tokens"])
    alignment_w1_launch = None
    bind_alignment = False
    if prepared_sort or (hardware_id == "nvidia_a800" and dtype == "bf16"
            and "model_execution_version" in selection_attributes
            and selection_attributes["model_execution_version"] == "vllm_0_11_0"
            and any(role in recipe for role in ("moe_align", "moe_count_and_sort"))):
        w1_launch_attributes = dict(selection_attributes)
        for name, value in prediction_attributes.items():
            if (name in w1_launch_attributes
                    and w1_launch_attributes[name] != value):
                raise ValueError(
                    f"fused-MoE launch attribute {name!r} conflicts with "
                    "its source-derived W1 invocation")
            w1_launch_attributes[name] = value
        alignment_w1_launch = select_launch_config(
            hardware_id, KernelType.FUSED_MOE, selection_shape, dtype, "w1",
            w1_launch_attributes, hardware=hardware)
        if alignment_w1_launch.tiling is None or "m" not in alignment_w1_launch.tiling.tile_shape:
            raise ValueError("CUDA expert alignment requires the selected W1 block-M")
        bind_alignment = (not prepared_sort or expert_parallel_size == 1
                          or "registers_per_thread" in alignment_w1_launch.parameters)

    fill_ordinal = 0
    cast_ordinal = 0
    reduce_ordinal = 0
    specs = []
    for variant in recipe:
        physical_shape = shape
        launch_shape = selection_shape
        stage_launch = None
        stage_dtype = dtype
        stage_selection_attributes = {}
        if variant in ("w1", "w2"):
            if skip_empty_npu_projection:
                continue
            kind = KernelType.FUSED_MOE
            attributes = dict(prediction_attributes)
        elif variant == "moe_sum":
            if sum_invocations <= 0:
                raise ValueError(
                    "fused-MoE recipe contains moe_sum without a positive "
                    "invocation count")
            kind = KernelType.VECTOR
            attributes = {"work_fraction": 1.0 / sum_invocations}
        elif variant == "moe_reduce":
            if reduce_ordinal >= len(reduce_work_fractions):
                raise ValueError(
                    "fused-MoE recipe contains more moe_reduce invocations "
                    "than its source-derived work partition")
            kind = KernelType.VECTOR
            attributes = {
                "work_fraction": reduce_work_fractions[reduce_ordinal],
            }
            reduce_ordinal += 1
        elif variant in ("moe_silu", "moe_mul"):
            invocation_count = (
                silu_invocations if variant == "moe_silu" else mul_invocations)
            if invocation_count <= 0:
                raise ValueError(
                    f"fused-MoE recipe contains {variant} without a positive "
                    "invocation count")
            kind = KernelType.VECTOR
            attributes = {"work_fraction": 1.0 / invocation_count}
        elif variant == "moe_fill":
            kind = KernelType.VECTOR
            attributes = {"fill_role": ("num_tokens_post_padded" if source_naive_fill
                else MOE_FILL_ROLES[fill_ordinal])}
            fill_ordinal += 1
        elif variant == "moe_gating_topk":
            # The public ungrouped torch_npu call omits out_flag; its installed
            # schema defaults to false and the device skips the dense store.
            kind = KernelType.VECTOR
            attributes = {"emit_router_output": False}
        elif variant in ("moe_init_routing_v2", "moe_init_routing_v3"):
            kind = KernelType.VECTOR
            attributes = ({"tokens_per_expert": prediction_attributes["tokens_per_expert"]}
                if expert_parallel_size == 1 else {})
        elif variant == "moe_cast":
            kind = KernelType.VECTOR
            attributes = {"cast_role": cast_roles[cast_ordinal]}
            cast_ordinal += 1
        elif variant == "moe_swiglu":
            if (hardware.kernel_memory_model == "npu_tile"
                    and local_routed_rows == 0):
                continue
            kind = KernelType.VECTOR
            attributes = {"routed_rows": local_routed_rows}
        elif variant == "moe_compute_expert_tokens":
            kind = KernelType.VECTOR
            attributes = {
                "tokens_per_expert": prediction_attributes[
                    "tokens_per_expert"],
            }
        elif variant in ("logits_cast", "normalize_sum", "normalize_div",
                         "expert_ids_long", "expert_map_lookup"):
            # The Torch router and expert-map helpers have their own tensor extents.
            role = variant
            kind = KernelType.VECTOR
            tokens, experts, topk = (selection_shape[name]
                for name in ("tokens", "experts", "topk"))
            stage_dtype = "fp32"
            if role == "logits_cast":
                elements = tokens * experts
                variant = "elementwise"
                attributes = {"operation": "cast_bf16_float32", "reads": 1, "writes": 1}
            elif role == "normalize_sum":
                elements = tokens
                variant = "reduce"
                attributes = {"reduction_factor": topk}
            elif role == "normalize_div":
                elements = tokens * topk
                variant = "elementwise"
                attributes = {"operation": "div", "reads": 2, "writes": 1}
            else:
                stage_dtype = "int32"
                elements, stage_launch, torch_source = _expert_map_stage(
                    hardware_id, selection_attributes["model_execution_version"], selection_shape,
                    selection_attributes, role)
                if role == "expert_ids_long":
                    variant = "elementwise"
                    attributes = {"operation": "cast_int32_int64", "reads": 1, "writes": 1,
                        "tensor_iterator_source": torch_source}
                else:
                    variant = "gather"
                    attributes = {"gather_factor": 1, "index_count": elements,
                        "index_bytes": 8, "scattered": True, "materialized_output": True}
            physical_shape = {"element_count": elements}
            launch_shape = {**selection_shape, "element_count": elements}
            # The division contract revalidates the exact broadcast geometry
            # using T/E/K; preserve these dimensions on the physical spec.
            if role == "normalize_div":
                physical_shape = launch_shape
            stage_selection_attributes["source_moe_router_stage"] = role
        elif variant == "moe_zero_output":
            # The0.30 EP-map body zeroes every routed W2 output slot,
            # including local slots subsequently overwritten by W2.
            if ("tensor_iterator_source" not in selection_attributes
                    or selection_attributes["tensor_iterator_source"] != "pytorch_2_13_sm90"):
                raise NotImplementedError(f"{hardware_id} vLLM 0.30 output zero requires explicit Torch2.13 Fill source")
            elements = selection_shape["tokens"] * selection_shape["topk"] * selection_shape["hidden"]
            kind = KernelType.VECTOR
            variant = "elementwise"
            physical_shape = {"element_count": elements}
            launch_shape = physical_shape
            attributes = {"operation": "fill", "reads": 0, "writes": 1}
        elif variant.startswith("moe_"):
            kind = KernelType.VECTOR
            if variant in ("moe_align", "moe_count_and_sort") and bind_alignment:
                block_m = int(alignment_w1_launch.tiling.tile_shape["m"])
                attributes = {
                    "alignment_block_size": block_m,
                    # A800 retains the logical shape. The prepared SM90
                    # caller supplies physical rows and separate live IDs.
                    "alignment_capacity": moe_alignment_capacity(
                        hardware_id, shape["tokens"], shape["topk"], shape["experts"], block_m),
                    "tokens_per_expert": prediction_attributes["tokens_per_expert"],
                }
                if prepared_sort and expert_parallel_size == 2:
                    if "moe_zero_output" in recipe:
                        attributes["source_moe_implementation"] = "fused_experts_impl"
                        attributes["owned_experts"] = prediction_attributes["owned_experts"]
                    elif "expert_map_lookup" in recipe:
                        attributes["source_moe_implementation"] = "modular_triton"
                    else:
                        raise ValueError("prepared EP2 alignment requires its mapping stage")
                    if "source_valid_tokens" in prediction_attributes:
                        attributes["source_valid_tokens"] = prediction_attributes["source_valid_tokens"]
            else:
                attributes = {}
        else:
            raise ValueError(f"unknown fused-MoE recipe variant: {variant!r}")

        if hardware_id in SM90_SOURCE_HARDWARE_IDS and variant == "moe_topk":
            # fused_topk consumes the FP32 producer, even when the logical
            # public call received BF16 gate logits before logits_cast.
            stage_dtype = ("fp32" if selection_attributes["model_execution_version"] == "vllm_0_11_0"
                else selection_attributes["routing_input_dtype"])
            stage_selection_attributes["routing_input_dtype"] = stage_dtype

        attributes.update(graph_token_domain_attributes)
        if graph_token_domain_attributes and physical_shape is not shape:
            attributes["model_input_shape"] = dict(physical_shape)

        if ascend018 and variant in ("moe_init_routing", "moe_abs", "moe_token_unpermute"):
            specs.append(_selected_vector_spec(hardware_id, shape, dtype=dtype, variant=variant,
                attributes={"mathematical_program": "ascend_0_18_moe_dispatch_math_v1",
                    "local_experts": len(prediction_attributes["owned_experts"]),
                    "expert_parallel_size": expert_parallel_size,
                    "routed_rows": local_routed_rows}, launch=None,
                execution_support="unsupported", unsupported_reason="launch_selector_unavailable"))
            continue

        launch_attributes = dict(selection_attributes)
        launch_attributes.update(stage_selection_attributes)
        for name, value in attributes.items():
            if (name in launch_attributes
                    and launch_attributes[name] != value):
                raise ValueError(
                    f"fused-MoE launch attribute {name!r} conflicts with "
                    "its source-derived physical invocation")
            launch_attributes[name] = value
        if stage_launch is not None:
            launch = stage_launch
        elif variant == "w1" and alignment_w1_launch is not None:
            launch = alignment_w1_launch
        else:
            launch = select_launch_config(
                hardware_id, kind, launch_shape, stage_dtype, variant,
                launch_attributes,
                hardware=hardware)
        support = ({"execution_support": "unsupported", "unsupported_reason": "typed_service_unavailable"}
            if variant == "elementwise" and attributes["operation"] == "div" else {})
        if kind is KernelType.VECTOR:
            if variant == "moe_sum":
                launch = bind_unmasked_expert_sum(launch, recipe, shape["hidden"], selection_attributes)
            specs.append(_selected_vector_spec(hardware_id, physical_shape, stage_dtype,
                launch.execution_variant, launch, attributes, **support))
        else:
            # fused_experts_impl filters the assignment before either GEMM.
            # The separate W2 clear and the modular map lookup distinguish
            # the two callers even when their Triton launch is identical.
            if (hardware_id == "nvidia_h200" and stage_dtype == "bf16" and expert_parallel_size == 2
                    and "moe_zero_output" in recipe and "registers_per_thread" in launch.parameters):
                attributes["source_moe_implementation"] = "fused_experts_impl"
            specs.append(KernelSpec(kind, hardware_id, physical_shape, dtype=stage_dtype,
                variant=launch.execution_variant, launch=launch, attributes=attributes, **support))

    if fill_ordinal != fill_invocations:
        raise AssertionError("typed moe_fill invocation count did not conserve")
    if cast_ordinal != cast_invocations:
        raise AssertionError("typed moe_cast invocation count did not conserve")
    if reduce_ordinal != reduce_invocations:
        raise AssertionError(
            "typed moe_reduce invocation count did not conserve")
    return tuple(specs)


def build_bound_fp8_expert_stage_specs(kernel, source_launches):
    """Materialize the already selected physical FP8 recipe for prediction."""
    if (kernel.kind is not KernelType.FUSED_MOE or kernel.variant != "routed_experts"
            or kernel.attributes["routed_weight_dtype"] != "fp8"
            or kernel.attributes["mathematical_program"] not in ("block_fp8_swiglu_v1", "block_fp8_replicated_ep_swiglu_v1")):
        raise ValueError("bound FP8 stages require the block-FP8 logical expert")
    expert_map = kernel.attributes["expert_parallel_size"] > 1
    if expert_map != (kernel.attributes["mathematical_program"] == "block_fp8_replicated_ep_swiglu_v1"):
        raise ValueError("bound FP8 stages disagree with the declared expert map")
    tokens, topk = kernel.shape["tokens"], kernel.shape["topk"]
    hidden, intermediate = kernel.shape["hidden"], kernel.shape["intermediate"]
    roles = tuple(role for role, _ in source_launches)
    alignment_stages = source_launch_function(kernel.hardware_id, "source_alignment_stages")
    alignment = alignment_stages(tokens, topk, kernel.shape["experts"], expert_map)
    prefix = ("input_fp8_quant", *alignment, "w1")
    suffix = ("moe_zero_output", "w2", "moe_sum") if expert_map else ("w2", "moe_sum")
    if roles not in (
        (*prefix, "moe_act_and_mul", "intermediate_fp8_quant", *suffix),
        (*prefix, "moe_silu_fp8_quant", *suffix),
    ):
        raise ValueError("bound FP8 expert stages require the complete ordered source recipe")
    main_attributes = {name: value for name, value in kernel.attributes.items()
        if name not in ("mathematical_program", "swiglu_limit")}
    specs = []
    for role, launch in source_launches:
        if role in ("w1", "w2"):
            spec = KernelSpec(KernelType.FUSED_MOE, kernel.hardware_id,
                shape=kernel.shape, dtype=kernel.dtype, variant=role,
                launch=launch, attributes=main_attributes)
        elif role in ("input_fp8_quant", "intermediate_fp8_quant", "moe_silu_fp8_quant"):
            rows, columns = ((tokens, hidden) if role == "input_fp8_quant"
                else (tokens * topk, intermediate))
            spec = KernelSpec(KernelType.VECTOR, kernel.hardware_id,
                shape={"element_count": rows * columns, "dtype_bytes": 2,
                    "rows": rows, "columns": columns, "group_size": 128},
                dtype=kernel.dtype, variant="fp8_group_quant", launch=launch,
                attributes={"group_size": 128})
        elif role in ("moe_align", "moe_align_small_batch", "moe_count_and_sort",
                "moe_act_and_mul", "moe_sum"):
            attributes = ({"work_fraction": 1.0} if role == "moe_sum" else {})
            if role in ("moe_align", "moe_align_small_batch", "moe_count_and_sort"):
                w1 = dict(source_launches)["w1"]
                attributes = {"alignment_block_size": int(w1.tiling.tile_shape["m"]),
                    "alignment_capacity": int(w1.parameters["padded_rows"]),
                    "tokens_per_expert": kernel.attributes["tokens_per_expert"]}
                if expert_map:
                    attributes["owned_experts"] = kernel.attributes["owned_experts"]
            spec = KernelSpec(KernelType.VECTOR, kernel.hardware_id,
                shape=kernel.shape, dtype=kernel.dtype, variant=role,
                launch=launch, attributes=attributes)
        elif role == "moe_zero_output":
            spec = KernelSpec(KernelType.VECTOR, kernel.hardware_id,
                {"element_count": tokens * topk * hidden}, kernel.dtype, "elementwise", launch=launch,
                attributes={"operation": "fill", "reads": 0, "writes": 1})
        elif role == "moe_fill":
            spec = KernelSpec(KernelType.VECTOR, kernel.hardware_id,
                shape=kernel.shape, dtype=kernel.dtype, variant=role,
                launch=launch, attributes={"fill_role": "num_tokens_post_padded"})
        else:
            raise NotImplementedError(f"bound FP8 expert stage is not priced: {role}")
        if (kernel.attributes["mathematical_program"] == "block_fp8_swiglu_v1"
                and "graph_runtime_mode" in kernel.attributes and kernel.attributes["graph_runtime_mode"] == "FULL"):
            spec = glm_tp8_full_kernel(spec, kernel.attributes["graph_model_input_tokens"])
        specs.append((role, spec))
    return tuple(specs)


def bound_bf16_expert_stage_specs(kernel, launches):
    """Bind each prepared BF16 submission to its own operands and selected tile."""
    tokens = kernel.shape["tokens"]
    selected = dict(launches)
    result = []
    for name, launch in launches:
        if name.startswith("chunk_"):
            _, begin, end, role = name.split("_", 3)
            begin, end = int(begin), int(end)
            if not 0 <= begin < end <= tokens:
                raise ValueError("BF16 expert submission has an invalid token interval")
            prefix = f"chunk_{begin}_{end}_"
        else:
            begin, end, role, prefix = 0, tokens, name, ""
        shape = {**kernel.shape, "tokens": end - begin}
        dtype, kind, variant = kernel.dtype, KernelType.VECTOR, role
        attrs = {}
        if role in ("w1", "w2"):
            if end - begin != tokens:
                # A whole-step histogram does not determine the histogram of
                # this slice of the ordered input tokens.
                result.append((name, launch, None))
                continue
            kind = KernelType.FUSED_MOE
            attrs = {key: kernel.attributes[key] for key in ("tokens_per_expert", "local_tokens_per_expert",
                "expert_parallel_size", "expert_rank", "owned_experts", "expert_weight_tile_rows")}
        elif role in ("moe_align", "moe_align_small_batch", "moe_count_and_sort"):
            if not prefix:
                # vLLM 0.30's source-aligned helpers take their allocation
                # capacity and block size from the selected first projection.
                first = selected["w1"]
                attrs = {"alignment_block_size": first.tiling.tile_shape["m"],
                    "alignment_capacity": int(first.parameters["padded_rows"]),
                    "tokens_per_expert": kernel.attributes["tokens_per_expert"]}
                if kernel.attributes["expert_parallel_size"] > 1:
                    attrs["owned_experts"] = kernel.attributes["owned_experts"]
        elif role == "moe_fill":
            attrs = {"fill_role": "num_tokens_post_padded"}
        elif role in ("moe_sum", "moe_reduce"):
            attrs = {"work_fraction": 1.0}
        elif role == "moe_zero_output":
            shape = {"element_count": shape["tokens"] * shape["topk"] * shape["hidden"]}
            variant, attrs = "elementwise", {"operation": "fill", "reads": 0, "writes": 1}
        elif role in ("expert_ids_long", "expert_map_lookup"):
            if prefix:
                fields = {"model_execution_version": "vllm_0_11_0", "source_moe_config": "bundled_or_default",
                    "routed_weight_dtype": "bf16", "expert_parallel_size": kernel.attributes["expert_parallel_size"],
                    "owned_experts": kernel.attributes["owned_experts"]}
                version = fields["model_execution_version"]
            else:
                if kernel.attributes["expert_parallel_size"] <= 1:
                    raise ValueError("modular expert remapping requires a local expert map")
                version, fields = "vllm_0_30_0", kernel.attributes
            elements, expected, torch_source = _expert_map_stage(kernel.hardware_id, version, shape, fields, role)
            if expected is not None and launch != expected:
                raise ValueError("BF16 expert map must bind the modular Torch source geometry")
            shape, dtype = {"element_count": elements}, "int32"
            if role == "expert_ids_long":
                variant, attrs = "elementwise", {"operation": "cast_int32_int64", "reads": 1, "writes": 1,
                    "tensor_iterator_source": torch_source}
            else:
                variant, attrs = "gather", {"gather_factor": 1, "index_count": elements, "index_bytes": 8,
                    "scattered": True, "materialized_output": True}
        elif role != "moe_act_and_mul":
            result.append((name, launch, None))
            continue
        child = KernelSpec(kind, kernel.hardware_id, shape, dtype, variant, launch=launch, attributes=attrs)
        result.append((name, launch, child))
    return tuple(result)
