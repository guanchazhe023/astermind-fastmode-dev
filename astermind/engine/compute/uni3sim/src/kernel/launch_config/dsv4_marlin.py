"""Expand the bound DSV4 Marlin aggregate into its physical submissions."""

from dataclasses import dataclass

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, LaunchProgram
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import ceil_div, require_shape


# Evidenced registers per thread of the selected small-batch MARLIN configs.
_MXFP4_SMALL_BATCH_REGISTERS = {8: 119, 16: 142}
_MXFP4_DEVICE_REG_BYTES = 255 * 1024
_MXFP4_CLAMP_THREAD_N = 64
_MXFP4_COMPILER = "vllm_0_30_nvcc121_sm90_mxfp4_default"
_KIMI_INT4_REFERENCE = "vllm_0_30_cu130_ptxas_13_0_88_sm90_uint4b8_bf16_g32"


@dataclass(frozen=True)
class MarlinExpertMatrixLaunches(LaunchProgram):
    """Compiled W13 and W2 launches within the selected MXFP4 aggregate."""

    w13: LaunchConfig
    w2: LaunchConfig

    def __post_init__(self):
        if not all(isinstance(launch, LaunchConfig) for launch in (self.w13, self.w2)):
            raise TypeError("compiled Marlin expert matrices require two LaunchConfigs")


def modular_marlin_compiler_inputs(attributes):
    """Retain both complete candidate queries and their caller-provided provenance."""
    caller = tuple((name, attributes[name]) for name in (
        "model_execution_version", "source_component", "source_thread_config", "source_has_zero_points",
        "source_weight_type", "source_scale_dtype", "source_group_size", "source_num_compute_units",
        "source_max_shared_memory_bytes", "source_expert_caller", "source_input_layout", "tensor_iterator_source",
        "source_prepared_parameters", "source_topk_id_dtype", "source_topk_weight_dtype", "source_input_quant_dtype",
        "source_has_bias", "source_apply_router_weight_on_input", "source_has_expert_map", "source_activation",
        "source_clamp_limit", "source_router_state", "source_candidate_compiler_identity"))
    candidates = attributes["source_candidate_resources"]
    tables = tuple(tuple(sorted((key, None if value is None else tuple(value)) for key, value in candidates[matrix].items()))
        for matrix in ("w1", "w2"))
    return caller, tables


def validate_modular_marlin_launches(kernel, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_workload_source_launch_recipe
    caller, tables = kernel.attributes["modular_marlin_source"]
    attrs = dict(caller)
    if (len(attrs) != len(caller) or len(tables) != 2
            or any(len(dict(table)) != len(table) for table in tables)):
        raise ValueError("Marlin requires separate W1/W2 compiler tables with unique keys")
    is_int4 = kernel.attributes["routed_weight_dtype"] == "int4"
    mapped = kernel.attributes["expert_parallel_size"] > 1
    if (attrs["source_weight_type"] != ("uint4b8" if is_int4 else "float4_e2m1f")
            or attrs["source_scale_dtype"] != ("bf16" if is_int4 else "float8_e8m0fnu")
            or attrs["source_has_expert_map"] is not mapped
            or attrs["source_activation"] != ("silu" if is_int4 else "silu_clamped")
            or attrs["source_clamp_limit"] != kernel.attributes["swiglu_limit"]
            or attrs["source_group_size"] != kernel.attributes["weight_group_size"]):
        raise ValueError("Marlin compiler source differs from the declared expert projections")
    attrs["source_candidate_resources"] = dict(zip(("w1", "w2"), map(dict, tables), strict=True))
    if attrs["source_candidate_compiler_identity"] == _KIMI_INT4_REFERENCE:
        expected = modular_marlin_caller(kernel.shape, kernel.attributes, hardware, source="kimi_int4")
        if attrs != expected:
            raise ValueError("Kimi INT4 compiler inputs differ from the pinned SM90 assembly")
    shape = {**kernel.shape, "local_experts": len(kernel.attributes["owned_experts"])}
    if attrs["source_candidate_compiler_identity"] == _MXFP4_COMPILER:
        expected = mapped_mxfp4_marlin_inputs(shape, shape["local_experts"], hardware)
        if any(attrs[key] != value for key, value in expected.items()):
            raise ValueError("Marlin inputs disagree with the declared SM90 compiler build")
    selected = select_workload_source_launch_recipe(kernel.hardware_id, shape, kernel.dtype,
        "marlin_routed_experts", attrs, hardware)
    if kernel.source_launches != selected:
        raise ValueError("Marlin ordered launches differ from the complete compiler candidate recipe")


def marlin_alignment_geometry(tokens, topk, experts, local_experts):
    """vLLM0.30 fused_marlin_moe chooses M blocking before querying a CUDA template."""
    estimated = ceil_div(tokens * local_experts, experts)
    for block_m in (8, 16, 32, 48, 64):
        if estimated * topk / local_experts / block_m < 0.9:
            break
    rows = tokens * topk
    capacity = rows + experts * (block_m - 1)
    if rows < experts:
        capacity = min(capacity, rows * block_m)
    return block_m, capacity


def marlin_alignment_launches(rows, experts):
    if rows < 1024 and experts <= 64:
        routing = (("routing_align_small", LaunchConfig(
            "vllm_0_30_sm90_marlin_align_small", (1, 1, 1),
            (256 + max(experts, 32), 1, 1), execution_variant="routed_experts")),)
    else:
        routing = (
            ("routing_count_fill", LaunchConfig(
                "vllm_0_30_sm90_marlin_align", (2, 1, 1), (1024, 1, 1),
                execution_variant="routed_experts")),
            ("routing_sort", LaunchConfig(
                "vllm_0_30_sm90_marlin_sort",
                (1, min(ceil_div(rows, 256), 65535), 1), (256, 1, 1),
                execution_variant="routed_experts")),
        )
    return routing


def dsv4_mxfp4_blocks_per_sm(block_m: int, prob_n: int, prob_m: int,
                              top_k: int, sms: int) -> int:
    if ceil_div(block_m, 16) == 1:
        registers = _MXFP4_SMALL_BATCH_REGISTERS[block_m]
        register_cap = _MXFP4_DEVICE_REG_BYTES // (registers * 128 * 4)
        allow = max(min(register_cap, 4), 1)
    else:
        allow = 2
    work = (prob_n // _MXFP4_CLAMP_THREAD_N) * prob_m * top_k * 4
    if work < sms * allow:
        allow = max(work // sms, 1)
    return allow


def dsv4_mxfp4_stage_launches(aggregate, shape, sms):
    if aggregate.algorithm != "vllm_marlin_moe_mxfp4_aggregate":
        raise ValueError("DSV4 Marlin stages require the selected MXFP4 aggregate")
    tokens, experts, topk, hidden, intermediate = require_shape(
        shape, ("tokens", "experts", "topk", "hidden", "intermediate"))
    rows = tokens * topk
    block_m = aggregate.tiling.tile_shape["m"]
    allow_w13 = dsv4_mxfp4_blocks_per_sm(
        block_m, 2 * intermediate, tokens, topk, sms)
    allow_w2 = dsv4_mxfp4_blocks_per_sm(
        block_m, hidden, rows, 1, sms)

    if aggregate.grid != (sms * (allow_w13 + allow_w2), 1, 1):
        raise ValueError("Marlin W13/W2 grids must conserve the selected aggregate grid")

    def marlin(name, allow):
        if aggregate.source_program is not None:
            if not isinstance(aggregate.source_program, MarlinExpertMatrixLaunches):
                raise ValueError("Marlin aggregate has an incompatible matrix launch program")
            return (name, aggregate.source_program.w13 if name == "w13" else aggregate.source_program.w2)
        return (name, LaunchConfig(
            aggregate.algorithm, (sms * allow, 1, 1), aggregate.block,
            tiling=aggregate.tiling, parameters=aggregate.parameters,
            execution_variant=aggregate.execution_variant))

    routing = marlin_alignment_launches(rows, experts)
    return (*routing,
        ("workspace_zero", LaunchConfig(
            "pytorch_2_13_sm90_fill_int32", (1, 1, 1), (128, 1, 1),
            execution_variant="routed_experts")),
        marlin("w13", allow_w13),
        ("activation", LaunchConfig(
            "vllm_0_30_sm90_source_moe_act_and_mul",
            (rows, 1, 1), (min(intermediate // 8, 1024), 1, 1),
            execution_variant="routed_experts")),
        marlin("w2_with_router_weight", allow_w2),
        ("topk_reduce", LaunchConfig(
            "vllm_0_30_sm90_source_moe_sum",
            (min(ceil_div(tokens * (hidden // 8), 256), 65535), 1, 1),
            (256, 1, 1), execution_variant="routed_experts")),
    )


_MXFP4_AGGREGATE_ALGORITHM = "vllm_marlin_moe_mxfp4_aggregate"


def declared_mxfp4_expert_matrices(kernel, hardware):
    """W13 and W2 that the selected EP-off MXFP4 aggregate fixes, or ``None``.

    A caller that declares ``marlin_matrix_reference`` is resolved through
    the KernelSpec entry that validates the typed child launches against the
    explicit compiler recipe. A plan without that caller declaration is
    resolved from its own facts: only
    ``vllm_marlin_moe_mxfp4_aggregate`` is selected for BF16 group32 MXFP4
    routed experts, and its launch already declares the shared M block, the
    N/K tile and the two-stage grid of the same SM90 source. The selection is
    accepted only when both children reproduce the declared aggregate tile
    and block; otherwise ``None`` keeps the caller's fail-closed condition
    instead of pricing a layout the plan does not declare.
    """
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function

    if "marlin_matrix_reference" in kernel.attributes:
        return kernel.compiled_marlin_expert_matrices(hardware)
    if (kernel.kind is not KernelType.FUSED_MOE or kernel.variant != "routed_experts"
            or kernel.launch is None or kernel.launch.algorithm != _MXFP4_AGGREGATE_ALGORITHM
            or kernel.launch.tiling is None or kernel.launch.block is None
            or kernel.attributes["expert_parallel_size"] != 1):
        return None
    w13, w2 = source_launch_function(kernel.hardware_id, "derive_mxfp4_expert_matrices")(
        kernel.shape, kernel.dtype, kernel.attributes, hardware)
    declared = {key: int(kernel.launch.tiling.tile_shape[key]) for key in ("m", "n", "k")}
    for launch in (w13, w2):
        selected = {key: int(launch.tiling.tile_shape[key]) for key in ("m", "n", "k")}
        if selected != declared or launch.block != kernel.launch.block:
            return None
    return w13, w2


def compiled_dsv4_marlin_launches(kernel, hardware):
    """Resolve the exact compiled matrix and auxiliary submissions in source order."""
    matrices = declared_mxfp4_expert_matrices(kernel, hardware)
    if matrices is None:
        raise ValueError("the selected MXFP4 aggregate does not declare compiled W13/W2")
    w13, w2 = matrices
    by_name = {"w13": w13, "w2_with_router_weight": w2}
    return tuple((stage, by_name[stage] if stage in by_name else launch) for stage, launch in
        dsv4_mxfp4_stage_launches(kernel.launch, kernel.shape, hardware.num_compute_units))


def kimi_marlin_launch_contract(expert_parallel_size):
    """The mapped modular caller and the EP-off reference have distinct device scopes."""
    return ("marlin_routed_expert_source_launch_binding" if expert_parallel_size > 1
            else "kimi_grouped_marlin_source_math")


def _marlin_group32_inputs(shape, local, hardware, *, int4):
    """Compiled vLLM 0.30 Standard MarlinExperts inputs, before activation selection."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function

    if type(local) is not int or not 0 < local <= shape["experts"]:
        raise ValueError("mapped Marlin requires a nonempty local expert shard")
    # vLLM 0.30 fused_moe/oracle/mxfp4.py rounds the CUDA Marlin operand
    # extents before repacking. Only bind shards already at those extents.
    if shape["intermediate"] % 128 or shape["hidden"] % 256:
        if int4:
            raise ValueError("full Marlin candidate sets require aligned physical intermediate and hidden widths")
        raise ValueError("MXFP4 EP requires the physical Marlin padded intermediate and hidden widths")
    block_m, _ = marlin_alignment_geometry(shape["tokens"], shape["topk"], shape["experts"], local)
    # Both (N,K) pairs (2I,H) and (H,I) satisfy every candidate's tile
    # divisibility. The modular selector independently checks both tables.
    if int4:
        weight, scale, provider = "uint4b8", "bf16", "compiled_int4_candidate_resources"
    else:
        weight, scale, provider = "float4_e2m1f", "float8_e8m0fnu", "default_mxfp4_candidate_resources"
    resources = source_launch_function(hardware.hardware_id, provider)(block_m)
    return {
        "model_execution_version": "vllm_0_30_0", "source_component": "vllm_0_30_marlin_a16_nozp_auto",
        "source_thread_config": "auto", "source_has_zero_points": False,
        "source_weight_type": weight, "source_scale_dtype": scale,
        "source_group_size": 32, "source_num_compute_units": hardware.num_compute_units,
        "source_max_shared_memory_bytes": hardware.max_smem_per_block_bytes,
        "source_expert_caller": "vllm_0_30_modular_marlin_no_lora",
        "source_input_layout": "contiguous_aligned_16", "tensor_iterator_source": "pytorch_2_13_sm90",
        "source_prepared_parameters": "contiguous_marlin_repacked_int32_and_scales",
        "source_topk_id_dtype": "int32", "source_topk_weight_dtype": "fp32",
        "source_input_quant_dtype": "none", "source_has_bias": False,
        "source_apply_router_weight_on_input": False, "source_has_expert_map": not int4,
        "source_router_state": "prepared_topk_weights_and_ids",
        "source_candidate_compiler_identity": _KIMI_INT4_REFERENCE if int4 else _MXFP4_COMPILER,
        "source_candidate_resources": {"w1": dict(resources), "w2": dict(resources)},
    }



def mapped_mxfp4_marlin_inputs(shape, local, hardware):
    return _marlin_group32_inputs(shape, local, hardware, int4=False)


def modular_marlin_caller(shape, attributes, hardware, *, source):
    """Bind the prepared EP-off Kimi INT4 caller to its own compiled tables."""
    if source != "kimi_int4":
        raise ValueError("unknown modular Marlin caller")
    hardware.require_source_contract("vllm_0_30_kimi_int4_marlin")
    local = len(attributes["owned_experts"])
    if attributes["expert_parallel_size"] != 1 or local != shape["experts"]:
        raise ValueError("Kimi INT4 static candidates require the full EP-off expert set")
    return {**_marlin_group32_inputs(shape, local, hardware, int4=True),
            "source_activation": "silu", "source_clamp_limit": None}


def mapped_kimi_marlin_launches(shape, dtype, attributes, hardware):
    """Bind the Standard MarlinExperts caller on its actual local MXFP4 shards."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_workload_source_launch_recipe

    local = len(attributes["owned_experts"])
    if (not hardware.supports_source_contract(kimi_marlin_launch_contract(attributes["expert_parallel_size"]))
            or hardware.is_specification_projection or attributes["expert_parallel_size"] <= 1
            or not local or "source_projection_scope" in attributes or "marlin_matrix_reference" in attributes):
        raise ValueError("K3 EP requires a local expert map and the mapped SM90 compiler contract")
    caller = {**mapped_mxfp4_marlin_inputs(shape, local, hardware),
        "source_activation": "situ", "source_clamp_limit": None,
        "source_situ_beta": attributes["activation_beta"], "source_situ_linear_beta": attributes["activation_linear_beta"]}
    launches = select_workload_source_launch_recipe(hardware.hardware_id, {**shape, "local_experts": local},
        dtype, "marlin_routed_experts", caller, hardware)
    # Keep mapped alignment/sum roles. The scalar SiTU body scans the full
    # T*topk arena, irrespective of how many rows the two matrices own.
    roles = {"w1": "w13", "activation": "situ_and_mul", "w2": "weighted_w2"}
    return (tuple((roles[name] if name in roles else name, launch) for name, launch in launches),
            modular_marlin_compiler_inputs(caller))


def validate_kimi_marlin_launches(kernel, hardware):
    """Validate the complete ordered modular Marlin launch sequence."""
    if kernel.attributes["expert_parallel_size"] > 1:
        stages, source = mapped_kimi_marlin_launches(kernel.shape, kernel.dtype, kernel.attributes, hardware)
        if kernel.attributes["modular_marlin_source"] != source or kernel.source_launches != stages:
            raise ValueError("K3 EP requires the complete ordered mapped Marlin launches and compiler inputs")
        return
    expected = (
        ("routing_count_fill", "vllm_0_30_sm90_marlin_align"),
        ("routing_sort", "vllm_0_30_sm90_marlin_sort"),
        ("workspace_zero", "pytorch_2_13_sm90_fill_int32"),
        ("situ_and_mul", "vllm_0_30_sm90_situ_plain"),
        ("topk_sum", "vllm_0_30_sm90_source_moe_sum"),
    )
    if "marlin_matrix_reference" in kernel.attributes:
        w13, w2 = kernel.compiled_marlin_expert_matrices(hardware)
        expected = (*expected[:-2], ("w13", w13.algorithm), expected[-2], ("weighted_w2", w2.algorithm), expected[-1])
    if (any(not isinstance(launch, LaunchConfig) for _, launch in kernel.source_launches)
            or tuple((name, launch.algorithm) for name, launch in kernel.source_launches) != expected):
        raise ValueError("K3 Marlin auxiliary source requires the complete ordered alignment, locks, SiTU and sum stages")
