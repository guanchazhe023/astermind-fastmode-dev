"""Versioned vLLM Triton expert host dispatch on SM90.

Static semantics: fused_moe.py::try_get_optimal_moe_config,
get_default_config, _prepare_expert_assignment and invoke_fused_moe_triton_kernel.
Only source configuration and tensor extents enter selection. A versioned
prepared BF16 EP resource class is modeled where its source branch matches;
other compiler register/shared-memory resources remain unbound.
"""

from dataclasses import replace

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config import moe_legacy_sm90 as legacy
from astermind.engine.compute.uni3sim.src.kernel.launch_config.vllm_moe import SOURCE_TOPK_EXPERT_COUNTS, select_moe_tile
from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    ceil_div, fused_moe_local_expert_count, require_dtype, require_shape,
)


# fused_moe_kernel first loads num_tokens_post_padded, then after its active
# block guard loads expert_ids and (on the aligned path) sorted_token_ids.
# Those second-level reads are independent; operand addresses consume them.
SOURCE_MOE_HEADER_CACHE_READ_LEVELS = 2


def _check_device(device_id, hardware, attributes):
    if hardware.hardware_id != device_id:
        raise ValueError(f"SM90 expert source requires {device_id} HWSpec")
    if "model_execution_version" not in attributes:
        raise ValueError(f"{device_id} expert recipe requires model_execution_version")


def source_moe_config(device_id, /, tokens, local_experts, intermediate):
    return select_moe_tile(device_id, "0.30.0", tokens, local_experts, intermediate)


def moe_alignment_capacity(tokens, topk, experts, block_size):
    """Sorted-ID allocation of the ordinary CUDA moe_align_block_size wrapper."""
    routed = tokens * topk
    capacity = routed + experts * (block_size - 1)
    return min(capacity, routed * block_size) if routed < experts else capacity


def projection_capacity(tokens, topk, experts, bm, variant, naive):
    """invoke_fused_moe_triton_kernel uses a different A.size(0) for W2."""
    routed = tokens * topk
    if naive:
        return routed * bm
    capacity = moe_alignment_capacity(tokens, topk, experts, bm)
    input_rows = tokens if variant == "w1" else routed
    return min(capacity, routed * bm) if input_rows < bm else capacity


def modular_expert_map_elements(device_id, /, shape, attributes):
    """All allocated block IDs are indexed, including the unused suffix."""
    tokens, experts, topk, intermediate = require_shape(
        shape, ("tokens", "experts", "topk", "intermediate"))
    local = fused_moe_local_expert_count(experts, attributes)
    if topk > experts or local == 0:
        raise ValueError("modular expert map requires valid global and local expert counts")
    block_m = source_moe_config(device_id, tokens, local, intermediate)[0]
    return ceil_div(moe_alignment_capacity(tokens, topk, experts, block_m), block_m)


def select_modular_expert_map_launch(device_id, /, elements, role):
    """PyTorch widens the INT32 block IDs before indexing the INT32 expert map."""
    if role == "expert_ids_long":
        cast = source_launch_function(device_id, "torch213_contiguous_cast_geometry")
        return replace(cast(elements, "int32", "int64"),
            execution_variant="elementwise")
    if role == "expert_map_lookup":
        index = source_launch_function(device_id, "torch213_integer_vector_index_geometry")
        return replace(index(elements, "int32"),
            execution_variant="gather")
    raise ValueError(f"unknown modular expert map stage: {role}")


def select_source_moe_recipe(device_id, /, shape, attributes, hardware):
    """Full ordinary softmax/unquantized source sequence, including routing.

    The historical shape-only recipe ABI cannot identify runtime or expert
    maps. Consumers provide these source facts here; no runtime is inferred
    from the hardware name or an observed duration.
    """
    _check_device(device_id, hardware, attributes)
    if attributes["model_execution_version"] == "vllm_0_11_0":
        return legacy.select_legacy_moe_recipe(device_id, shape, attributes, hardware)
    required = {"source_routing", "source_moe_config", "routed_weight_dtype",
                "source_batch_invariant", "source_has_expert_map"}
    if "source_moe_implementation" in attributes and attributes["source_moe_implementation"] == "modular_triton":
        required.add("source_router_state")
    missing = required.difference(attributes)
    if missing:
        raise NotImplementedError(f"{device_id} expert recipe lacks source facts: {', '.join(sorted(missing))}")
    if (attributes["model_execution_version"] != "vllm_0_30_0"
            or attributes["source_routing"] != "softmax"
            or attributes["source_moe_config"] != "bundled_or_default"
            or attributes["routed_weight_dtype"] != "bf16"
            or attributes["source_batch_invariant"] is not False):
        raise NotImplementedError("source MoE recipe is not bound")
    tokens, experts, topk = require_shape(shape, ("tokens", "experts", "topk"))
    if topk > experts:
        raise ValueError("topk exceeds global experts")
    if experts not in SOURCE_TOPK_EXPERT_COUNTS:
        raise NotImplementedError("source MoE recipe requires separate softmax/topk for this expert count")
    expert_map = attributes["source_has_expert_map"]
    align = source_launch_function(device_id, "source_alignment_stages")
    stages = align(tokens, topk, experts, expert_map)
    mapping, output_zero = (), ()
    if "source_moe_implementation" in attributes and attributes["source_moe_implementation"] == "modular_triton":
        if attributes["source_router_state"] != "prepared_topk_weights_and_ids":
            raise ValueError("modular TritonExperts consumes prepared top-k weights and IDs")
        # moe_align_block_size maps the allocated ID vector before W1. Both
        # GEMMs write zeros for nonlocal experts from inside the Triton kernel.
        if expert_map:
            mapping = ("expert_ids_long", "expert_map_lookup")
    else:
        if ("source_moe_implementation" in attributes
                and attributes["source_moe_implementation"] != "fused_experts_impl"):
            raise NotImplementedError("BF16 expert source implementation is not bound")
        # The functional recipe adds its own complete W2 buffer clear.
        if expert_map:
            output_zero = ("moe_zero_output",)
    return ("moe_topk", *stages, *mapping, "w1", "moe_act_and_mul", *output_zero, "w2", "moe_sum")


def select_source_expert_launch_recipe(device_id, /, shape, dtype, attributes, hardware):
    """Prepared versioned BF16 experts; probabilities/IDs already exist.

    The caller declares the actual Triton bundled/default backend and its
    batch-invariant flag. The model checkpoint alone cannot choose them.
    Reuse host selectors without adding another routing submission.
    """
    _check_device(device_id, hardware, attributes)
    require_dtype(dtype, ("bf16",))
    if attributes["model_execution_version"] == "vllm_0_11_0":
        required = {"source_component", "source_router_state", "source_inplace", "source_moe_chunk_size",
            "source_activation", "source_bias", "source_apply_router_weight_on_input", "source_moe_config",
            "source_batch_invariant", "source_has_expert_map", "expert_parallel_size", "source_input_layout",
            "routing_weight_dtype", "source_topk_id_dtype", "source_routing", "routing_input_dtype",
            "source_router_renormalize", "routed_weight_dtype", "work_fraction"}
        if (not required.issubset(attributes) or attributes["routing_weight_dtype"] != "fp32"
                or attributes["source_topk_id_dtype"] != "int32"):
            raise NotImplementedError("prepared0.11 experts require their complete functional BF16 source facts")
        if attributes["source_router_state"] != "prepared_topk_weights_and_ids":
            raise ValueError("prepared0.11 expert sidecar cannot repeat its external router")
        records = legacy.select_legacy_chunked_moe_recipe(device_id, shape, dtype, attributes, hardware)
        # Source intervals are physical launch facts. Encode them in unique
        # ordered roles without changing the aggregate mathematical program or
        # inventing a per-chunk histogram, which these host rules do not read.
        return tuple((f"chunk_{begin}_{end}_{role}", launch) for role, begin, end, launch in records)
    if (attributes["model_execution_version"] != "vllm_0_30_0"
            or type(attributes["expert_parallel_size"]) is not int
            or attributes["expert_parallel_size"] < 1
            or type(attributes["source_has_expert_map"]) is not bool
            or attributes["source_has_expert_map"] != (attributes["expert_parallel_size"] > 1)
            or attributes["source_input_layout"] != "contiguous_aligned_16"
            or attributes["routing_weight_dtype"] != "fp32"
            or attributes["source_topk_id_dtype"] != "int32"):
        raise NotImplementedError("prepared expert source requires exact0.30 BF16 expert-map operands")
    recipe = select_source_moe_recipe(device_id, shape, attributes, hardware)
    if recipe[0] != "moe_topk" or recipe.count("moe_topk") != 1:
        raise ValueError("prepared experts must remove exactly one external route producer")
    launches = []
    for stage in recipe[1:]:
        if stage in ("w1", "w2"):
            launch = select_source_moe_launch(device_id, shape, dtype, stage, attributes, hardware)
        elif stage in ("expert_ids_long", "expert_map_lookup"):
            launch = select_modular_expert_map_launch(device_id, modular_expert_map_elements(device_id, shape, attributes), stage)
        elif stage == "moe_zero_output":
            if ("tensor_iterator_source" not in attributes
                    or attributes["tensor_iterator_source"] != "pytorch_2_13_sm90"):
                raise NotImplementedError("prepared expert output zero requires explicit Torch2.13 Fill source")
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_launch_config
            launch = select_launch_config(device_id, "vector",
                {"element_count": shape["tokens"] * shape["topk"] * shape["hidden"]}, dtype,
                "elementwise", {**attributes, "operation": "fill", "reads": 0, "writes": 1}, hardware)
        else:
            stage_attrs = ({**attributes, "fill_role": "num_tokens_post_padded"}
                if stage == "moe_fill" else attributes)
            select_aux = source_launch_function(device_id, "select_source_moe_aux_launch")
            launch = select_aux(shape, dtype, stage, stage_attrs, hardware)
            if stage == "moe_sum":
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import bind_unmasked_expert_sum
                launch = bind_unmasked_expert_sum(launch, recipe, shape["hidden"], attributes)
        launches.append((stage, launch))
    return tuple(launches)


def source_fp8_moe_config(device_id, /, tokens, local_experts, intermediate):
    return select_moe_tile(device_id, "0.30.0", tokens, local_experts, intermediate, block_fp8=True)


def select_source_moe_launch(device_id, /, shape, dtype, variant, attributes, hardware):
    _check_device(device_id, hardware, attributes)
    if attributes["model_execution_version"] == "vllm_0_11_0":
        return legacy.select_legacy_moe_launch(device_id, shape, dtype, variant, attributes, hardware)
    require_dtype(dtype, ("bf16", "fp16"))
    v3 = attributes["model_execution_version"] == "vllm_0_27_1"
    if v3:
        source_launch_function(device_id, "require_v3_expert_source")(shape, dtype, attributes)
    if (variant not in ("w1", "w2")
            or not v3 and attributes["model_execution_version"] != "vllm_0_30_0"
            or attributes["source_moe_config"] != "bundled_or_default"):
        raise NotImplementedError(f"{device_id} expert source is not bound")
    weight_dtype = attributes["routed_weight_dtype"]
    if weight_dtype not in (dtype, "fp8"):
        raise NotImplementedError(f"{device_id} expert weight source is not bound")
    if weight_dtype == "fp8" and tuple(attributes["source_weight_block_shape"]) != (128, 128):
        raise NotImplementedError("source FP8 expert requires explicit128x128 weight scale blocks")
    if attributes["source_batch_invariant"] is not False:
        raise NotImplementedError("batch-invariant expert source is not bound")
    expert_map = attributes["source_has_expert_map"]
    if type(expert_map) is not bool:
        raise TypeError("source_has_expert_map must be a boolean")
    _, experts, topk, _, _ = require_shape(
        shape, ("tokens", "experts", "topk", "hidden", "intermediate"))
    if topk > experts:
        raise ValueError("topk cannot exceed global expert count")
    local_experts = fused_moe_local_expert_count(experts, attributes)
    if local_experts == 0:
        raise NotImplementedError("empty expert rank produces no grouped GEMM")
    if (attributes["expert_parallel_size"] > 1) != expert_map:
        raise ValueError("expert-map presence must match this source's EP program")
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import single_rank_bf16_router

    routed_w2 = (single_rank_bf16_router(attributes) or (
        weight_dtype == "fp8" and "source_apply_router_weight_on_input" in attributes
        and attributes["source_apply_router_weight_on_input"] is False))
    return _source_projection_launch(device_id, shape, variant, weight_dtype, local_experts,
        attributes["expert_parallel_size"], hardware, routed_w2=routed_w2, v3=v3)


def matches_single_rank_bf16_launch(spec, hardware):
    """Check the full vLLM 0.30 grid, tile and W2 marker against the no-map source."""
    return spec.launch == _source_projection_launch(hardware.hardware_id, spec.shape, spec.variant,
        "bf16", spec.shape["experts"], 1, hardware, routed_w2=True, v3=False)


def _source_projection_launch(device_id, shape, variant, weight_dtype, local_experts,
                              parallel_size, hardware, *, routed_w2, v3):
    tokens, experts, topk, hidden, intermediate = (
        shape[k] for k in ("tokens", "experts", "topk", "hidden", "intermediate"))
    expert_map = parallel_size > 1
    config_selector = source_fp8_moe_config if weight_dtype == "fp8" else source_moe_config
    bm, bn, bk, group_m, warps, stages = config_selector(device_id, tokens, local_experts, intermediate)
    routed = tokens * topk
    naive = not expert_map and routed * 4 <= experts
    capacity = projection_capacity(tokens, topk, experts, bm, variant, naive)
    output_width = 2 * intermediate if variant == "w1" else hidden
    parameters = {
        "group_size_m": float(group_m), "padded_rows": float(capacity),
        "mte2_tile_bytes": 0.0, "weight_tile_rows": 0.0,
        "operand_replay_a": 1.0, "operand_replay_b": 1.0,
        "num_warps": float(warps), "num_stages": float(stages),
    }
    if routed_w2:
        from astermind.engine.compute.uni3sim.src.kernel.model_contract import SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER
        parameters[SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER] = float(variant == "w2")
    if weight_dtype == "fp8":
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import source_fp8_shared_bytes
        shared = source_fp8_shared_bytes(bm, bn, bk, warps, stages, hardware.grouped_gemm_fp8_block_tile_pipelines)
        if shared is not None:
            parameters["dynamic_shared_memory_bytes"] = float(shared)
    if expert_map:
        parameters["expert_parallel_size"] = float(parallel_size)
    footprint = hardware.prepared_moe_operand_resources if weight_dtype == "bf16" and expert_map else None
    if footprint is not None:
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import prepared_expert_operand_resource
        resource = prepared_expert_operand_resource(footprint, shape, variant, local_experts=local_experts,
            parallel_size=parallel_size, group_size=group_m,
            tile=(bm, bn, bk), threads=warps * 32, stages=stages)
        if resource is not None:
            parameters.update(registers_per_thread=float(resource["registers_per_thread"]),
                static_shared_bytes=float(resource["static_shared_bytes"]),
                dynamic_shared_memory_bytes=float(resource["dynamic_shared_bytes"]))
            # Compiler memdesc operand slots can differ from source num_stages.
            stages = resource["operand_ring_slots"]
    program = ("fp8_block128_swap_ab" if bm < 64 and bn >= 64 else "fp8_block128") if weight_dtype == "fp8" else "unquantized"
    runtime = "0_27_1" if v3 else "0_30"
    return LaunchConfig(
        algorithm=f"vllm_{runtime}_sm90_{program}_{'naive' if naive else 'aligned'}_{variant}",
        grid=(ceil_div(capacity, bm) * ceil_div(output_width, bn), 1, 1),
        block=(32 * warps, 1, 1),
        tiling=TilingSpec(tile_shape={"m": bm, "n": bn, "k": bk}, pipeline_depth=stages),
        parameters=parameters, execution_variant=variant)
