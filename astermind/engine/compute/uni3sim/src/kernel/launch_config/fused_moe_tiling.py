"""Shared fused-MoE launch geometry and source-program contracts."""

from dataclasses import replace
import math
import sys
from collections.abc import Iterator
from typing import Optional


def sm90_unmasked_expert_sum(launch):
    """The caller passes only the complete W2 buffer and destination to moe_sum."""
    # Both vLLM revisions pass the full FP8 projection to this reduction.
    # Binding after a BF16 clear below is specific to the 0.30 recipe.
    if (launch.algorithm not in ("vllm_0_27_1_sm90_source_moe_sum", "vllm_0_30_sm90_source_moe_sum")
            or launch.execution_variant != "moe_sum"
            or launch.parameters or launch.source_program is not None):
        raise ValueError("unmasked expert reduction requires the vLLM 0.27.1 or 0.30 SM90 sum")
    return replace(launch, parameters={"source_unmasked_expert_sum": 1.0})


def single_rank_bf16_router(attributes):
    """The vLLM 0.30 BF16 caller supplies INT32 IDs and FP32 weights to W2."""
    return ({"model_execution_version", "expert_parallel_size", "routed_weight_dtype",
             "source_topk_id_dtype", "routing_weight_dtype", "source_apply_router_weight_on_input"}
            <= attributes.keys() and attributes["model_execution_version"] == "vllm_0_30_0"
            and attributes["expert_parallel_size"] == 1 and attributes["routed_weight_dtype"] == "bf16"
            and attributes["source_topk_id_dtype"] == "int32" and attributes["routing_weight_dtype"] == "fp32"
            and attributes["source_apply_router_weight_on_input"] is False
            and ("source_bias" not in attributes or attributes["source_bias"] == "none")
            and ("source_activation" not in attributes or attributes["source_activation"] == "silu"))


def bind_unmasked_expert_sum(launch, recipe, hidden, attributes):
    # fused_experts_impl clears W2 before local writes. TritonExperts maps
    # IDs after sorting and writes zeros inside W2 for nonlocal routes.
    cleared = recipe[-3:] == ("moe_zero_output", "w2", "moe_sum")
    mapped = recipe[-6:] == ("expert_ids_long", "expert_map_lookup", "w1", "moe_act_and_mul", "w2", "moe_sum")
    single = (recipe[-4:] == ("w1", "moe_act_and_mul", "w2", "moe_sum")
              and single_rank_bf16_router(attributes))
    if ((cleared or mapped or single) and hidden % 8 == 0
            and launch.algorithm == "vllm_0_30_sm90_source_moe_sum"):
        return sm90_unmasked_expert_sum(launch)
    return launch


def sm90_fp8_tile_program(bm, bn, bk, warps, stages, family):
    """Match the vLLM 0.30 tile to its native or previously bound BN64 program."""
    program = f"bm{bm}_bn{bn}_bk{bk}_w{warps}_s{stages}"
    if bn == 64 and (family is None or program not in family):
        return "sgl_" + program
    return program


# Both Hopper launch packages use the H200 compile facts recorded in
# microbench/nvidia_h200/references/fused_moe_tuned_config_vllm_0_24_0_h200.json.
# config_id -> (BM, BN, BK, GROUP_SIZE_M, num_warps, num_stages,
#               W1 registers, W2 registers, dynamic shared bytes,
#               resident CTAs/SM) from the reference's compile_metadata
# (Triton 3.6, sm_90, aligned-assignment specialization).
SM90_FP8_KERNEL_CONFIGS = {
    "cb47dc9924056440": (16, 128, 128, 1, 4, 3, 100, 100, 37376, 4),
    "32e1b6206e8cd459": (16, 128, 128, 16, 8, 4, 80, 76, 55296, 3),
    "0e0b351e3086258f": (16, 128, 128, 16, 4, 3, 100, 100, 37376, 4),
    "96f97a9b394c141b": (16, 128, 128, 32, 4, 3, 100, 100, 37376, 4),
    "c707ac95391bd157": (16, 128, 128, 16, 4, 4, 100, 100, 55808, 4),
    "a2b5ff407c7333d6": (32, 128, 128, 32, 4, 3, 160, 159, 41472, 3),
    "57bc196faf4fc400": (64, 128, 128, 32, 4, 4, 236, 237, 98816, 2),
    "d26bcbdc1237b406": (64, 128, 128, 16, 4, 4, 236, 237, 98816, 2),
    "12d9d4bdf00fb2ff": (16, 128, 128, 16, 4, 4, 100, 100, 55808, 4),
    "35591cb2c794b91b": (16, 128, 128, 64, 4, 4, 100, 100, 55808, 4),
    "63d65789df08a862": (16, 128, 128, 16, 4, 3, 100, 100, 37376, 4),
    "b336fde8d25c71c0": (16, 128, 128, 16, 4, 5, 100, 100, 74240, 3),
    "50e8c1da81dc66d8": (16, 128, 128, 64, 4, 3, 100, 100, 37376, 4),
    "65c0c8e5705f60f2": (16, 128, 128, 32, 4, 3, 100, 100, 37376, 4),
    "bc3c0c641b7ec1b3": (64, 128, 128, 32, 4, 4, 236, 237, 98816, 2),
    "12974297821ec13c": (64, 128, 128, 16, 4, 3, 236, 237, 74240, 2),
}

# SGLang 0.5.12, sglang_fp8_block_grouped_gemm_tile_pipeline_sm90.json,
# programs[...].production_compile.shared_memory_bytes. The TMA programs
# have a different allocation even for equal matrix tile dimensions.
_SGLANG_SHARED_BYTES = {
    "sgl_bm16_bn64_bk128_w4_s3": 30720,
    "sgl_bm16_bn64_bk128_w4_s4": 40960,
    "sgl_bm16_bn64_bk128_w4_s5": 51200,
    "sgl_bm16_bn128_bk128_w4_s3": 55296,
    "sgl_bm16_bn128_bk128_w4_s4": 73728,
    "sgl_bm32_bn128_bk128_w4_s5": 102400,
    "sgl_bm64_bn128_bk128_w4_s4": 98304,
    "sgl_tma_bm16_bn128_bk128_w4_s2": 36880,
    "sgl_tma_bm16_bn128_bk64_w4_s3": 27672,
    "sgl_tma_bm16_bn256_bk64_w4_s3": 53272,
    "sgl_tma_bm32_bn128_bk128_w4_s2": 40976,
    "sgl_tma_bm64_bn128_bk128_w4_s3": 73752,
}


def sm90_compiled_shared_bytes(program, family):
    if family is not None and program in family:
        return family[program]["dynamic_shared_memory_bytes_per_cta"]
    if program in _SGLANG_SHARED_BYTES:
        return _SGLANG_SHARED_BYTES[program]
    return None


def source_fp8_shared_bytes(bm, bn, bk, warps, stages, family):
    """Keep an identified compile footprint when its K-panel timing is absent."""
    program = sm90_fp8_tile_program(bm, bn, bk, warps, stages, family)
    shared = sm90_compiled_shared_bytes(program, family)
    if shared is not None:
        return shared
    footprints = {row[8] for row in SM90_FP8_KERNEL_CONFIGS.values()
                  if row[:3] == (bm, bn, bk) and row[4:6] == (warps, stages)}
    if not footprints:
        return None
    shared, = footprints
    return shared


def sglang_expanded_rows(tokens: int, topk: int, experts: int, tile_m: int) -> int:
    """Length of sorted_token_ids allocated by SGLang moe_align_block_size."""
    numel = tokens * topk
    if numel < experts + 1:
        return numel * tile_m
    return numel + (experts + 1) * (tile_m - 1)


def fused_moe_output_relayout_sources():
    """Source modules whose discrete output-layout facts affect prediction."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200 import moe_source_launch
    return (moe_source_launch,)


def prepared_expert_operand_resource(footprint, shape, variant, *, local_experts,
                                     parallel_size, group_size, tile, threads, stages):
    """Match a source launch to a compiled footprint without pricing the ring."""
    domain = footprint["domain"]
    if (any(shape[name] != domain[name] for name in ("experts", "topk", "hidden", "intermediate"))
            or local_experts != domain["local_experts"] or parallel_size != domain["expert_parallel_size"]
            or group_size != domain["group_size_m"]):
        return None
    classes = (domain,)
    if "qwen_ep2_compiler_classes" in footprint:
        classes += tuple(footprint["qwen_ep2_compiler_classes"]["classes"])
    for geometry in classes:
        if (geometry["minimum_tokens"] <= shape["tokens"] <= geometry["maximum_tokens"]
                and tile == tuple(geometry[k] for k in ("tile_m", "tile_n", "tile_k"))
                and threads == geometry["threads_per_cta"]
                and ("num_stages" not in geometry or geometry["num_stages"] == stages)):
            resources = footprint["resources"] if geometry is domain else geometry["resources"]
            return resources[variant]
    return None


def prepared_expert_recipe_sources(hardware):
    """Resolve the provider dependencies of the prepared BF16 recipe.

    Keep the actual dispatch aliases. Replacing a provider selection or its
    source config must invalidate prior physical children even when the
    generic selector itself is unchanged.
    """
    if hardware.hardware_id != "nvidia_h200":
        return None
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200 import (
        fused_moe_launch as expert, moe_aux_launch as aux,
        moe_source_launch as source, torch_vector_launch as torch, vector_launch as vector)
    from astermind.engine.compute.uni3sim.src.kernel.launch_config import moe_source_sm90 as sm90
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import _launch_function, source_launch_function
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.vllm_moe import bundled_moe_tiles

    selectors = (
        _launch_function, source_launch_function, sm90.select_moe_tile,
        bind_unmasked_expert_sum, sm90_unmasked_expert_sum, single_rank_bf16_router,
        sm90._source_projection_launch, sm90.projection_capacity,
        sm90.select_source_moe_recipe, sm90.select_source_moe_launch, sm90.source_moe_config,
        sm90.select_modular_expert_map_launch, sm90.modular_expert_map_elements,
        sm90.moe_alignment_capacity, sm90.source_launch_function, expert.select_fused_moe_recipe,
        expert.select_fused_moe_cast_roles, expert.select_fused_moe_reduce_work_fractions,
        expert.select_fused_moe_launch, expert.select_source_moe_recipe,
        expert.select_source_moe_launch, prepared_expert_operand_resource, vector.select_vector_launch,
        vector.select_source_moe_aux_launch, aux.select_source_moe_aux_launch,
        source.select_modular_expert_map_launch, source.modular_expert_map_elements,
        torch.torch213_contiguous_cast_geometry,
        torch.torch213_integer_vector_index_geometry, aux.source_alignment_stages,
    )
    tiles = bundled_moe_tiles(hardware.hardware_id, "0.30.0", block_fp8=False)
    return selectors, tuple(tiles.items()), tuple(aux.CU129_SUM_REGISTERS.items())


def observed_fused_moe_output_relayout_bytes(kernel, hardware):
    """Resolve optional compiled output-layout facts in the launch owner."""
    if hardware.hardware_id != "nvidia_h200":
        return None
    source, = fused_moe_output_relayout_sources()
    parameters = kernel.launch.parameters
    return source.observed_output_relayout_bytes(kernel.dtype, kernel.launch.tiling,
        kernel.launch.block_size, parameters["dynamic_shared_memory_bytes"],
        parameters["registers_per_thread"], parameters["static_shared_bytes"])


def observed_fused_moe_output_conversion_warp_instructions(kernel, hardware):
    """Resolve packed output conversion work for the same compiled class."""
    if hardware.hardware_id != "nvidia_h200":
        return None
    source, = fused_moe_output_relayout_sources()
    parameters = kernel.launch.parameters
    return source.observed_output_conversion_warp_instructions(
        kernel.dtype, kernel.launch.tiling, kernel.launch.block_size,
        parameters["dynamic_shared_memory_bytes"], parameters["registers_per_thread"],
        parameters["static_shared_bytes"])


def source_fused_moe_output_conversion_warp_instructions(kernel, hardware):
    """Resolve the source-level packed BF16 conversion lower bound."""
    if hardware.hardware_id != "nvidia_h200" or kernel.launch.algorithm not in (
            f"triton_grouped_gemm:{kernel.variant}",
            f"triton_fused_moe_{kernel.variant}",
            f"vllm_0_11_sm90_unquantized_{kernel.variant}"):
        return None
    source, = fused_moe_output_relayout_sources()
    return source.source_output_conversion_warp_instructions(
        kernel.dtype, kernel.launch.tiling)


def observed_fused_moe_operand_shared_work(kernel, hardware, *, assignment_mode):
    """Resolve static shared-memory work only for a closed physical class."""
    if hardware.hardware_id != "nvidia_h200":
        return None
    if kernel.launch.algorithm not in (
            f"triton_grouped_gemm:{kernel.variant}",
            f"triton_fused_moe_{kernel.variant}"):
        return None
    parameters = kernel.launch.parameters
    required = ("dynamic_shared_memory_bytes", "registers_per_thread",
        "static_shared_bytes", "group_size_m")
    if any(name not in parameters for name in required):
        return None
    source, = fused_moe_output_relayout_sources()
    return source.observed_operand_shared_work(kernel.dtype, kernel.variant, assignment_mode,
        kernel.launch.tiling, parameters["group_size_m"], kernel.launch.block_size,
        parameters["dynamic_shared_memory_bytes"], parameters["registers_per_thread"],
        parameters["static_shared_bytes"])


def observed_fused_moe_matrix_preparation_issue(kernel, hardware, *, assignment_mode):
    """Resolve closed post-wait, pre-matrix instruction work per physical K."""
    if hardware.hardware_id != "nvidia_h200":
        return None
    if kernel.launch.algorithm not in (
            f"triton_grouped_gemm:{kernel.variant}",
            f"triton_fused_moe_{kernel.variant}"):
        return None
    parameters = kernel.launch.parameters
    required = ("dynamic_shared_memory_bytes", "registers_per_thread",
        "static_shared_bytes", "group_size_m")
    if any(name not in parameters for name in required):
        return None
    source, = fused_moe_output_relayout_sources()
    return source.observed_matrix_preparation_issue(kernel.dtype, kernel.variant,
        assignment_mode, kernel.launch.tiling, parameters["group_size_m"],
        kernel.launch.block_size, parameters["dynamic_shared_memory_bytes"],
        parameters["registers_per_thread"], parameters["static_shared_bytes"])


def observed_fused_moe_startup_entry_issue(kernel, hardware, *, assignment_mode):
    """Resolve a source instruction floor only for a closed physical class."""
    if hardware.hardware_id != "nvidia_h200":
        return None
    if kernel.launch.algorithm not in (
            f"triton_grouped_gemm:{kernel.variant}",
            f"triton_fused_moe_{kernel.variant}",
            f"vllm_0_11_sm90_unquantized_{kernel.variant}"):
        return None
    parameters = kernel.launch.parameters
    required = ("dynamic_shared_memory_bytes", "registers_per_thread",
        "static_shared_bytes", "group_size_m")
    if any(name not in parameters for name in required):
        return None
    source, = fused_moe_output_relayout_sources()
    return source.observed_startup_entry_issue(kernel.dtype, kernel.variant, assignment_mode,
        kernel.launch.tiling, parameters["group_size_m"], kernel.launch.block_size,
        parameters["dynamic_shared_memory_bytes"], parameters["registers_per_thread"],
        parameters["static_shared_bytes"])


# CANN 8.5.1 TCubeTiling payloads.  These are discrete source-program facts,
# not duration-derived parameters.  They live in the shared launch owner so
# launch selection and the generic predictor validate the same contract
# without importing a hardware launch package into the predictor.
_CANN_GROUPED_MATMUL_K_PROGRAM_BY_BASE_M = {
    16: (120, 8, 60, 4, 1, 1, 2, 2, 1),
    32: (56, 8, 28, 4, 1, 1, 2, 2, 1),
    64: (24, 8, 12, 4, 1, 1, 2, 2, 1),
    80: (24, 8, 12, 4, 1, 1, 2, 2, 1),
    128: (8, 8, 4, 4, 1, 1, 2, 2, 1),
}

# MNBlockIdxCompute on 910B switches to diagonal traversal above this
# many M blocks of one expert, independent of the physical AIC count.
CANN_GROUPED_MATMUL_ROW_MAJOR_MAX_M_BLOCKS = 5
CANN_GROUPED_MATMUL_BF16_FRAGMENT = 16

CANN_GROUPED_MATMUL_K_PROGRAM_PARAMETER_NAMES = (
    "cann_depth_a1", "cann_depth_b1",
    "cann_step_ka", "cann_step_kb",
    "cann_step_m", "cann_step_n",
    "cann_db_l0a", "cann_db_l0b", "cann_db_l0c",
)

# Exact physical-input-row payloads supplement the original base-M table.
# Both W1/W2 and E64/H2048/I768 versus E512/H4096/I1024 agree. Uncaptured
# dynamic rows remain unbound; these tuples contain no timing information.
# Evidence: grouped_matmul_ep_input_rows_cann_8_5_1.json.
_CANN_GROUPED_MATMUL_K_PROGRAM_BY_EXACT_ROWS = {
    (48, 40): (40, 8, 20, 4, 1, 1, 2, 2, 1),
    (48, 48): (40, 8, 20, 4, 1, 1, 2, 2, 1),
    (96, 88): (16, 8, 8, 4, 1, 1, 2, 2, 1),
    (96, 96): (16, 8, 8, 4, 1, 1, 2, 2, 1),
    (112, 104): (16, 8, 8, 4, 1, 1, 2, 2, 1),
    (112, 112): (16, 8, 8, 4, 1, 1, 2, 2, 1),
}


def validate_cann_grouped_matmul_k(projection_k: int) -> None:
    """The bound CANN BF16 program has no partial Cube fragment on K."""
    if projection_k % 16:
        raise NotImplementedError(
            f"CANN GroupedMatmul K={projection_k} requires a partial BF16 Cube fragment "
            "(the bound program requires K divisible by 16)")


def cann_grouped_matmul_k_program(
        base_m: int, routed_rows: int) -> Optional[tuple[int, ...]]:
    """Return the captured K program for physical input descriptor rows."""

    if isinstance(base_m, bool) or not isinstance(base_m, int):
        raise TypeError("base_m must be an integer")
    if isinstance(routed_rows, bool) or not isinstance(routed_rows, int):
        raise TypeError("routed_rows must be an integer")
    if base_m <= 0 or routed_rows <= 0:
        raise ValueError("base_m and routed_rows must be positive")
    key = (base_m, routed_rows)
    if key in _CANN_GROUPED_MATMUL_K_PROGRAM_BY_EXACT_ROWS:
        return _CANN_GROUPED_MATMUL_K_PROGRAM_BY_EXACT_ROWS[key]
    if base_m in _CANN_GROUPED_MATMUL_K_PROGRAM_BY_BASE_M:
        return _CANN_GROUPED_MATMUL_K_PROGRAM_BY_BASE_M[base_m]
    return None


def _validate_expert_rows(tokens, experts, topk, tile_m):
    sizes = (tokens, experts, topk, tile_m)
    if any(type(value) is not int for value in sizes):
        raise TypeError("expert block bounds require integer sizes")
    if min(sizes) <= 0 or topk > experts:
        raise ValueError("expert block bounds require positive sizes and topk <= experts")


def single_m_block_expert_bounds(
        tokens: int, experts: int, topk: int, rows_per_block: int) -> tuple[int, int]:
    """Tight count of experts needing exactly one row block per column.

    Direct assignment has capacity one even when the matrix tile is wider.
    Empty experts issue no matrix work. The bounds need no routing histogram.
    """
    _validate_expert_rows(tokens, experts, topk, rows_per_block)
    routes = tokens * topk
    if tokens <= rows_per_block:
        return topk, min(experts, routes)
    # Concentrating all routes on topk experts gives zero. Each single
    # block consumes at least one route and leaves at least T-B unused
    # slots out of the T available on its expert. Both limits are tight.
    unused = experts * tokens - routes
    return 0, min(experts, routes, unused // (tokens - rows_per_block))


def _binomial_weights(tokens: int, experts: int, topk: int) -> Iterator[tuple[int, float]]:
    # Scale the mode to one. Starting at zero rows would lose the entire
    # distribution when P(X=0) underflows. Mass ratios decrease outwards.
    if topk == experts:
        yield tokens, 1.0
        return
    mode = (tokens + 1) * topk // experts
    other = experts - topk
    yield mode, 1.0
    weight = 1.0
    for i in range(mode, 0, -1):
        weight *= (i * other) / ((tokens - i + 1) * topk)
        if weight < sys.float_info.min:
            break
        yield i - 1, weight
    weight = 1.0
    for i in range(mode, tokens):
        weight *= ((tokens - i) * topk) / ((i + 1) * other)
        if weight < sys.float_info.min:
            break
        yield i + 1, weight


def uniform_expert_row_work(
        tokens: int, experts: int, topk: int, rows_per_block: int, *,
        cann_grouped: bool = False) -> dict[str, float]:
    """Conditional mean work per column for independent uniform distinct top-k.

    Under continuous iid runner logits one expert gets Binomial(T, L/E)
    rows. Expectations add despite dependence across experts. This generates
    no routing, physical launch or cost for an individual request.
    """
    _validate_expert_rows(tokens, experts, topk, rows_per_block)
    if type(cann_grouped) is not bool:
        raise TypeError("cann_grouped must be boolean")
    fragment = CANN_GROUPED_MATMUL_BF16_FRAGMENT
    if cann_grouped and rows_per_block % fragment:
        raise ValueError("BF16 grouped row blocks must contain whole Cube fragments")
    diagonal_limit = CANN_GROUPED_MATMUL_ROW_MAJOR_MAX_M_BLOCKS * rows_per_block
    mass = active = single = padding = diagonal = cube_padding = 0.0
    for rows, weight in _binomial_weights(tokens, experts, topk):
        mass += weight
        if rows:
            active += weight
            if rows <= rows_per_block:
                single += weight
            padding += weight * (-rows % rows_per_block)
            if cann_grouped:
                if rows > diagonal_limit:
                    diagonal += weight
                cube_padding += weight * (-rows % fragment)
    # Only padding is random. Direct assignment has exactly T*L blocks.
    routes = tokens * topk
    occupied = float(topk) if tokens == 1 else experts * (active / mass)
    blocks = (routes + experts * (padding / mass)) / rows_per_block
    result = dict(active_experts=occupied,
                  single_m_block_experts=occupied if tokens <= rows_per_block else experts * (single / mass),
                  row_blocks=occupied if tokens <= rows_per_block else blocks)
    if cann_grouped:
        result.update(diagonal_experts=experts * (diagonal / mass),
                      cube_rows=occupied * fragment if tokens <= fragment else routes + experts * (cube_padding / mass))
    return result


def expert_compute_block_bounds(
        tokens: int, experts: int, topk: int, tile_m: int, column_tiles: int, *,
        naive_assignment: bool) -> tuple[int, int]:
    """Bound the single-rank output tiles that reach matrix computation.

    Each token selects distinct experts. Triton skips excess blocks after
    alignment. CANN split-M distributes the same per-expert tile counts
    across persistent cores. Naive Triton assigns one row block to every
    route. Both bounds are attainable. Given counts summing to tokens *
    topk with each at most tokens, assign each expert's rows to successive
    tokens in cyclic order. Each token then gets exactly topk distinct
    experts.
    """
    _validate_expert_rows(tokens, experts, topk, tile_m)
    if type(column_tiles) is not int or type(naive_assignment) is not bool:
        raise TypeError("expert block bounds require integer sizes and a boolean assignment flag")
    if column_tiles <= 0:
        raise ValueError("expert block bounds require positive column tile counts")
    routes = tokens * topk
    if naive_assignment:
        return routes * column_tiles, routes * column_tiles

    # Fill all possible complete blocks before using any expert's tail.
    full, tail = divmod(tokens, tile_m)
    complete = full * experts
    excess = routes - complete * tile_m
    if excess > 0:
        minimum = complete + (excess + tail - 1) // tail
    else:
        minimum = (routes + tile_m - 1) // tile_m
    # Opening each expert costs one route. Each subsequent block costs
    # tile_m more routes, up to the per-expert limit of tokens rows.
    opened = min(experts, routes)
    maximum = min(opened + (routes - opened) // tile_m,
                  experts * (full + (tail != 0)))
    return minimum * column_tiles, maximum * column_tiles


def _padded_rows(projection_rows: int, tokens: int, topk: int,
                 experts: int, tile_m: int) -> int:
    maximum_sorted = tokens * topk + experts * (tile_m - 1)
    if projection_rows < tile_m:
        return min(maximum_sorted, tokens * topk * tile_m)
    return maximum_sorted


def derive_fused_moe_tiling(tokens: int, experts: int, topk: int,
                            hidden: int, intermediate: int,
                            tile_m: int, tile_n: int, tile_k: int,
                            group_size_m: int,
                            reuse_stage1_routing: bool = False) -> dict:
    """Derive both projection grids from one shared Triton configuration."""

    if tile_m <= 0 or tile_n <= 0:
        raise ValueError(
            f"tile_m={tile_m} and tile_n={tile_n} must both be positive")
    projection_specs = {
        "w1": (tokens, hidden, 2 * intermediate),
        "w2": (tokens * topk, intermediate, hidden),
    }
    result = {}
    stage1_padded = None
    for name, (rows, projection_k, projection_n) in projection_specs.items():
        if name == "w2" and reuse_stage1_routing:
            if stage1_padded is None:
                raise RuntimeError("FusedMoE W2 routing reuse lacks W1 rows")
            padded = stage1_padded
        else:
            padded = _padded_rows(rows, tokens, topk, experts, tile_m)
        if name == "w1":
            stage1_padded = padded
        result[name] = {
            "N": projection_n,
            "K": projection_k,
            "BM": tile_m,
            "BN": tile_n,
            "BK": tile_k,
            "GSM": group_size_m,
            "EM": padded,
            "grid": math.ceil(padded / tile_m) * math.ceil(projection_n / tile_n),
        }
    return result
