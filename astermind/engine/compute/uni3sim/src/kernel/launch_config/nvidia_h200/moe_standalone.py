"""Explicit H200 vLLM 0.30 BF16 fused_experts launch programs.

This implements the public default program even when the installed runner
would have used a tuned override. No tuned configuration is consulted.
The functional caller supplies contiguous BF16 tensors and gate weights,
INT32 top-k IDs, no expert map, no bias, no quantization, SiLU-and-mul,
and applies the weights on W2. Routing is outside this operation.
"""

from itertools import product

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.moe_source_sm90 import projection_capacity
from astermind.engine.compute.uni3sim.src.kernel.launch_config.vllm_moe import default_v030_bf16_moe_config
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.moe_aux_launch import (
    select_source_moe_aux_launch, source_alignment_stages,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    ceil_div, ogs_block_m, ogs_expert_config, require_expert_candidate_layout,
    standalone_expert_dimensions, triton_expert_buffers, triton_expert_compute_parameters,
)


def _dimensions(shape, dtype, version, hardware):
    if (hardware.hardware_id != "nvidia_h200" or dtype != "bf16"
            or version != "vllm_0_30_0"):
        raise NotImplementedError("requires the 0.30 H200 BF16 standalone program")
    dims = standalone_expert_dimensions(shape)
    tokens, _, topk, _, _ = dims
    if tokens * topk >= 2**31:
        raise NotImplementedError("route count exceeds the source int range")
    return dims


def _auxiliary_launches(shape, dtype, hardware, dims):
    """The source submits the same auxiliary kernels for every tile choice."""
    tokens, experts, topk, _, _ = dims
    attrs = dict(model_execution_version="vllm_0_30_0", source_has_expert_map=False,
                 source_topk_id_dtype="int32", source_input_layout="contiguous_aligned_16",
                 fill_role="num_tokens_post_padded")
    stages = source_alignment_stages(tokens, topk, experts, False)
    return {role: select_source_moe_aux_launch(shape, dtype, role, attrs, hardware)
            for role in (*stages, "moe_act_and_mul", "moe_sum")}


def _standalone_plan(dims, auxiliary, config, *, program, buffers=None):
    tokens, experts, topk, hidden, intermediate = dims
    naive = "moe_fill" in auxiliary
    bm, bn, bk, group, warps, stages_requested = config
    operand_slots = None if buffers is None else buffers[0]
    results = [(role, 0, tokens, launch) for role, launch in auxiliary.items()
               if role not in ("moe_act_and_mul", "moe_sum")]
    tile = TilingSpec(tile_shape=dict(m=bm, n=bn, k=bk), split_k=1, pipeline_depth=operand_slots)
    for role, width, after in (("w1", 2 * intermediate, "moe_act_and_mul"), ("w2", hidden, "moe_sum")):
        rows = projection_capacity(tokens, topk, experts, bm, role, naive)
        columns = ceil_div(width, bn)
        row_tiles = ceil_div(rows, bm)
        blocks = row_tiles * columns
        if max(rows, blocks) >= 2**31:
            return None
        work = triton_expert_compute_parameters(
            dims, bm, columns, row_tiles, group, naive_assignment=naive)
        params = dict(group_size_m=group, padded_rows=rows, num_warps=warps,
                      num_stages=stages_requested, **work)
        if buffers is not None:
            params["operand_shared_bytes"] = buffers[1]
        launch = LaunchConfig(
            algorithm=f"vllm_0_30_sm90_{program}_{'naive' if naive else 'aligned'}_{role}",
            grid=(blocks, 1, 1), block=(32 * warps, 1, 1), tiling=tile,
            execution_variant=role, parameters=params)
        results.extend(((role, 0, tokens, launch), (after, 0, tokens, auxiliary[after])))
    return tuple(results)


def select_default_standalone_experts(
        shape, dtype, version, hardware, *, with_operand_buffers=False, batch_invariant=False):
    """Return the ordered single-stream submissions with source-only metadata.

    batch_invariant declares VLLM_BATCH_INVARIANT at process startup,
    with no override_config. Both paths assume pointer loads without TD.
    With operand buffers, require aligned pointer loads and Triton 3.7.1
    with MMA v3 enabled. The slot count excludes other compiled storage.
    """
    if type(with_operand_buffers) is not bool:
        raise TypeError("with_operand_buffers must be boolean")
    dims = _dimensions(shape, dtype, version, hardware)
    tokens, experts, _, _, _ = dims
    auxiliary = _auxiliary_launches(shape, dtype, hardware, dims)
    config = default_v030_bf16_moe_config(tokens, experts, batch_invariant=batch_invariant)
    program = "batch_invariant" if batch_invariant else "default"
    if with_operand_buffers:
        require_expert_candidate_layout(dims, hardware)
        plan = _candidate_plan(dims, auxiliary, config, hardware, program=program)
    else:
        plan = _standalone_plan(dims, auxiliary, config, program=program)
    if plan is None:
        raise NotImplementedError("SM90 expert launch exceeds capacity or grid limits")
    return plan


def _candidate_plan(dims, auxiliary, config, hardware, *, program="candidate"):
    bm, bn, bk, _, warps, stages = config
    buffers = triton_expert_buffers(bm, bn, bk, warps, stages, hardware, mma_v3=True)
    if buffers is None:
        return None
    return _standalone_plan(dims, auxiliary, config, program=program, buffers=buffers)


def select_ogs_standalone_experts(shape, dtype, version, hardware):
    """Select a paired vLLM 0.30 candidate by the unsharded OGS row rule."""
    return _select_ogs_experts(shape, dtype, version, hardware, override=False)


def select_ogs_override_standalone_experts(shape, dtype, version, hardware):
    """Supply the shared OGS tuple through vLLM 0.30 override_config."""
    return _select_ogs_experts(shape, dtype, version, hardware, override=True)


def _select_ogs_experts(shape, dtype, version, hardware, *, override):
    dims = _dimensions(shape, dtype, version, hardware)
    require_expert_candidate_layout(dims, hardware)
    if override:
        config = ogs_expert_config(dims, hardware)
    else:
        tokens, experts, topk, _, _ = dims
        config = (ogs_block_m(tokens * topk, experts), *default_v030_bf16_moe_config(tokens, experts)[1:])
    plan = _candidate_plan(dims, _auxiliary_launches(shape, dtype, hardware, dims), config, hardware,
                           program="ogs_override" if override else "candidate")
    if plan is None:
        raise NotImplementedError("SM90 expert launch exceeds capacity or grid limits")
    return plan


def standalone_expert_candidates(shape, dtype, version, hardware):
    """Yield paired W1/W2 launch plans in vLLM's public CUDA search order.

    Uses benchmark_moe.py::get_configs_compute_bound without tuning. Assumes
    Triton 3.7.1 with MMA v3 enabled and aligned BF16 pointer loads. Input
    slots are a necessary shared memory check. Register pressure, additional
    storage, spills and the choice of a native binary remain unbound.
    """
    dims = _dimensions(shape, dtype, version, hardware)
    require_expert_candidate_layout(dims, hardware)
    auxiliary = _auxiliary_launches(shape, dtype, hardware, dims)
    for config in product((16, 32, 64, 128, 256), (32, 64, 128, 256), (64, 128, 256),
                          (1, 16, 32, 64), (4, 8), (2, 3, 4, 5)):
        plan = _candidate_plan(dims, auxiliary, config, hardware)
        if plan is not None:
            yield plan
