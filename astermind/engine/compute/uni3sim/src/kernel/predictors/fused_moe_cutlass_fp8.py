"""Hopper SM90 block-FP8 expert service for FlashInfer 0.6.18.post1.

vLLM 0.30 FlashInferCutlassExperts.apply supplies BF16 activations, FP8
weights and two FP32 block scale tensors. The ordinary fused MoE stages
are those of cutlass_fused_moe_kernels.cuh::runMoe/BlockScaleFC1/2.
Each moeGemm invokes scale_1x128_kernel and grouped_gemm_dispatch in
fp8_blockscale_gemm_kernel.cuh. The estimate assumes the default usable
DeepGEMM JIT and the minimum workspace for this call.
"""

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelCost
from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
    TRTLLM_SCALE_1X128_THREADS, trtllm_activation_multicast, trtllm_grouped_tile)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import ceil_div
from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_routing, rank_input_rows_lower_bound
from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm_block_fp8 import (
    _block_fp8_matmul_payloads, fp8_weight_scale_groups, scale_1x128_block_work)
from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap, stage_peak


def cutlass_ep_requirements(kernel, hardware, method):
    """Check the selected model without running a stage or consulting its timings."""
    counts, _ = fused_moe_routing(kernel)
    tokens = kernel.shape["tokens"]
    if sum(counts) != tokens * kernel.shape["topk"] or any(count > tokens for count in counts):
        raise ValueError("CUTLASS EP requires complete distinct top-k assignment counts")
    if method == "operator_roofline" or not hardware.supports_source_contract("bf16_fp8_expert_source_launch_binding"):
        return None
    if method == "two_step":
        if hardware.launch_latency_model is None:
            return "FlashInfer block-FP8 EP requires scheduling.launch_latency_model.submit_ns"
    elif method == "impl_aware_roofline":
        # Even a rank without local tiles reads the routing map and writes
        # the full BF16 result under this program's cold-stage contract.
        if hardware.memory_subsystem["roofline_dram_peak_bytes_per_s"] is None:
            return "FlashInfer block-FP8 EP requires memory_subsystem.roofline_dram_peak_bytes_per_s"
        return directional_l2_gap(hardware, "FlashInfer block-FP8 EP")
    else:
        raise ValueError(f"unknown CUTLASS EP method {method!r}")
    return None


def _map_count_slots(tokens, groups):
    """computeNumTokensPerBlock chooses one count per expert and token block."""
    block = 32
    while block < 1024 and ceil_div(tokens, block) * groups > block:
        block *= 2
    return ceil_div(tokens, block) * groups


def _padded_offset(row, group):
    # scheduler.cuh::compute_padded_offset, shared with scale_1x128_kernel.
    return (row + group * 31) // 32 * 32


def _grouped_matrix_reads(counts, assignments, k, n, tm, tn, sms, multicast):
    """GroupedWithOffset and SwapAB TMA boxes in logical row/column order.

    The descriptor ends at the workspace boundary, not at an expert's
    last valid row. Count the union for cold bytes and every box at L2.
    Panel starts are monotone, so only the preceding union end is needed.
    """
    groups = len(counts)
    scale_limit = _padded_offset(assignments, groups)
    ntiles = ceil_div(n, tn)
    input_end = scale_end = weight_end = 0
    input_rows = scale_rows = weight_columns = 0
    input_requests = scale_requests = weight_requests = 0
    offset = mtiles = active = 0
    for group, count in enumerate(counts):
        if not count:
            continue
        active += 1
        blocks = ceil_div(count, tm)
        mtiles += blocks
        extent = blocks * tm
        end = min(offset + extent, assignments)
        input_requests += end - offset
        input_rows += max(0, end - max(offset, input_end))
        input_end = max(input_end, end)
        start = _padded_offset(offset, group)
        end = min(start + extent, scale_limit)
        scale_requests += end - start
        scale_rows += max(0, end - max(start, scale_end))
        scale_end = max(scale_end, end)
        start = group * n
        end = min(start + ntiles * tn, groups * n)
        weight_requests += blocks * (end - start)
        weight_columns += end - max(start, weight_end)
        weight_end = end
        offset += count

    # Every persistent CTA traverses the entire offset table, even on
    # an empty rank. Count one copy per CTA, excluding warp replays.
    control = 8 * (groups + 1)
    scale_bytes = 4 * (k // 128)
    cold = (control + k * (input_rows + weight_columns)
            + scale_bytes * (scale_rows + active * (n // 128)))
    ingress = (control * sms + (ntiles // multicast) * (k * input_requests + scale_bytes * scale_requests)
               + k * weight_requests + scale_bytes * mtiles * fp8_weight_scale_groups(n, tn))
    return cold, ingress, mtiles * ntiles


def predict_cutlass_ep(kernel, hardware, *, method):
    tokens, hidden, width, topk = (kernel.shape[name] for name in ("tokens", "hidden", "intermediate", "topk"))
    counts, local = fused_moe_routing(kernel)
    rows = sum(local)
    groups = len(kernel.attributes["owned_experts"])
    rank_counts = tuple(local[i] for i in kernel.attributes["owned_experts"])
    assignments = tokens * topk
    logical = method == "operator_roofline"
    detailed = method == "two_step"
    if not hardware.supports_source_contract("bf16_fp8_expert_source_launch_binding") and not (
            logical and hardware.supports_source_contract("flashinfer_sm90_block_fp8_ep_math")):
        raise NotImplementedError("FlashInfer block-FP8 EP requires its device's source binding")
    submit = hardware.launch_latency_model["submit_ns"] * 1e-9 if detailed else 0.
    stages, resources = {}, {}
    submissions = 0

    def stage(name, reads, writes, *, operations=None, l2_reads=None, blocks=None, block_max=None):
        """Keep unique cold bytes separate from repeated load requests."""
        nonlocal submissions
        demand = {} if operations is None else dict(operations)
        demand["dram"] = reads + writes
        if detailed:
            if l2_reads is not None:
                demand["l2_cache"] = l2_reads + writes
            times = {role: amount / hardware.resource_by_role(role).capacity for role, amount in demand.items()}
        else:
            if not logical:
                demand["l2_read"] = reads if l2_reads is None else l2_reads
                demand["l2_write"] = writes
            times = stage_peak(hardware, demand, blocks=blocks, block_max=block_max).t_per_resource
        for role, duration in times.items():
            resources[role] = (resources[role] if role in resources else 0.) + duration
        # The three consecutive map kernels share one reporting group.
        previous = stages[name] if name in stages else 0.
        stages[name] = previous + max(times.values()) + submit
        submissions += 1

    def quantize(name, columns):
        # fp8_grouped_gemm_run sizes the grid for the expanded workspace,
        # then each CTA copies offsets[1:groups+1] to shared memory. Only
        # the last boundary determines how many rows enter the warp loop.
        elements = rows * columns
        boundaries = 8 * groups
        blocks = block_max = l2_reads = None
        if not logical:
            warps = TRTLLM_SCALE_1X128_THREADS // 32
            grid = min(hardware.num_compute_units, ceil_div(assignments * (columns // 128), warps))
            l2_reads = 2 * elements + grid * boundaries
            if elements:
                blocks, busiest = scale_1x128_block_work(elements // 128, grid)
                block_max = {"compute_fma": busiest}
        stage(name, 2 * elements + boundaries, elements + 4 * (elements // 128),
              operations={"compute_fma": elements}, l2_reads=l2_reads, blocks=blocks, block_max=block_max)

    def matrix(name, k, n):
        if logical:
            operands, scales = _block_fp8_matmul_payloads(1, rows, n, k)
            inputs = operands["matmul_input"] + scales["activation_scales"]
            weight = operands["weight_payload"] + scales["weight_scales"]
            stage(name, inputs + sum(c > 0 for c in rank_counts) * weight, operands["output"],
                  operations={"compute_tensor_fp8": 2 * rows * n * k})
            return

        sms = hardware.num_compute_units
        swapped = tokens < 32
        if swapped:
            tn, tm = trtllm_grouped_tile(n, tokens, groups, sms)
        else:
            tm, tn = trtllm_grouped_tile(tokens, n, groups, sms)
        multicast = trtllm_activation_multicast(tokens, n, tn, groups, sms)
        reads, ingress, tiles = _grouped_matrix_reads(rank_counts, assignments, k, n, tm, tn, sms, multicast)
        # fp8_gemm_impl.cuh promotes each FP32 accumulator with an FMA
        # per K128. SwapAB forms two scales for four accumulator lanes.
        # In normal order two math threads per M row form two products
        # each, doubled for the nonuniform weight scale specialization.
        products = tm * tn // 2 if swapped else 4 * tm * (1 if 128 % tn == 0 else 2)
        per_tile = {"compute_tensor_fp8": 2 * tm * tn * k,
                    "compute_fma": (2 * tm * tn + products) * (k // 128)}
        # Both grids have one persistent block per SM. The loop advances
        # by gridDim.x, so the busiest block owns ceil(tiles / sms) tasks.
        busiest = ceil_div(tiles, sms) if tiles else 0
        service_tiles = busiest * sms if detailed else tiles
        work = {role: ops * service_tiles for role, ops in per_tile.items()}
        block_max = {role: ops * busiest for role, ops in per_tile.items()} if tiles else None
        stage(name, reads, 2 * rows * n, operations=work, l2_reads=ingress,
              blocks=min(tiles, sms) if tiles else None, block_max=block_max)

    offsets = 8 * (groups + 1)
    if logical:
        stage("expert_maps", 4 * assignments, 8 * rows + offsets)
    elif tokens <= 256:
        # Fused radix rank writes both INT32 maps for *all* valid tokens,
        # including the nonlocal bin beyond the last local expert.
        stage("expert_maps", 4 * assignments, 8 * assignments + offsets)
    else:
        # Each local expert scans every token until its first match. Without
        # top-k slot identities, count only one ID for a successful search.
        count_bytes = 4 * _map_count_slots(tokens, groups)
        scans = groups * assignments - (topk - 1) * rows
        # Only tokens matching every local expert can omit trailing IDs.
        unique = assignments - (rows // groups) * max(0, topk - groups)
        stage("expert_maps", 4 * unique, count_bytes + 4 * rows, l2_reads=4 * scans)
        stage("expert_maps", count_bytes, count_bytes + offsets)
        stage("expert_maps", 2 * count_bytes + 4 * rows, 12 * rows)

    distinct = rank_input_rows_lower_bound(tokens, topk, counts, local)
    # Both expansion and SwiGLU read the last INT64 offset even on an
    # empty rank. Their BF16 rows use 256-thread activation blocks.
    last = 0 if logical else 8
    grid = None if logical else min(8 * hardware.num_compute_units, assignments)
    stage("expand_permuted_rows", last + 4 * rows + 2 * distinct * hidden, 2 * rows * hidden,
          l2_reads=None if logical else last * grid + 4 * rows + 2 * rows * hidden)
    quantize("input_quant", hidden)
    matrix("w13", hidden, 2 * width)
    stage("silu_mul", last + 4 * rows * width, 2 * rows * width,
          operations={"compute_fma": 3 * rows * width, "compute_sfu": rows * width},
          l2_reads=None if logical else last * grid + 4 * rows * width,
          blocks=min(grid, rows) if rows and not logical else None)
    quantize("activation_quant", width)
    matrix("w2", width, hidden)
    # finalizeMoeRoutingKernel checks every expert ID. Only local routes
    # read the inverse permutation and FP32 weight. Every token stores BF16.
    stage("finalize", 2 * rows * hidden + 4 * assignments + 8 * rows, 2 * tokens * hidden,
          operations={"compute_fma": 2 * rows * hidden}, blocks=None if logical else tokens)
    diagnostics = PredictionDiagnostics({}, (), (), (), None, tuple(stages), "partial", (
        "rank_distinct_input_rows_histogram_lower_bound",
        "cold_stage_inputs_and_outputs_without_interstage_cache_residency",
        *(("flashinfer_0_6_18_post1_sm90_default_deepgemm_jit_available",
           "grouped_tma_minimum_workspace_and_one_offset_table_read_per_CTA",
           "map_scan_early_exit_and_per_warp_metadata_replay_unresolved",
           "auxiliary_instruction_issue_and_sort_shared_memory_unpriced") if not logical else ())))
    return KernelCost(sum(stages.values()), stages, submissions * submit,
        max(stages, key=stages.__getitem__), resources, diagnostics)
