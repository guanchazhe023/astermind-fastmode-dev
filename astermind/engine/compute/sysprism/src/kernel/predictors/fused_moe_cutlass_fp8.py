"""Hopper SM90 block-FP8 expert service for FlashInfer 0.6.18.post1.

vLLM 0.30 FlashInferCutlassExperts.apply supplies BF16 activations, FP8
weights and two FP32 block scale tensors. The ordinary fused MoE stages
are those of cutlass_fused_moe_kernels.cuh::runMoe/BlockScaleFC1/2.
Each moeGemm invokes scale_1x128_kernel and grouped_gemm_dispatch in
fp8_blockscale_gemm_kernel.cuh. The estimate assumes the default usable
DeepGEMM JIT, and includes only active expert weights and assignments.
"""

from astermind.engine.compute.sysprism.src.kernel.kernel_spec import KernelCost
from astermind.engine.compute.sysprism.src.kernel.launch_config.block_fp8_gemm import trtllm_grouped_tile
from astermind.engine.compute.sysprism.src.kernel.launch_config.selection_primitives import ceil_div
from astermind.engine.compute.sysprism.src.kernel.memory_fused_moe import fused_moe_routing
from astermind.engine.compute.sysprism.src.kernel.model_contract import PredictionDiagnostics
from astermind.engine.compute.sysprism.src.kernel.predictors.gemm_block_fp8 import _block_fp8_matmul_payloads


def predict_cutlass_ep(kernel, hardware, *, method):
    tokens, hidden, width, topk = (kernel.shape[name] for name in ("tokens", "hidden", "intermediate", "topk"))
    counts, local = fused_moe_routing(kernel)
    if sum(counts) != tokens * topk or any(count > tokens for count in counts):
        raise ValueError("CUTLASS EP requires complete distinct top-k assignment counts")
    rows = sum(local)
    groups = len(kernel.attributes["owned_experts"])
    from astermind.engine.compute.sysprism.src.kernel.kernel_base import _COMPUTE_MODEL
    staged = method == "two_step"
    upper = staged and _COMPUTE_MODEL.get() == "impl_aware_roofline"
    if hardware.supports_source_contract("bf16_fp8_expert_source_launch_binding"):
        capacity = {role: hardware.resource_by_role(role).capacity for role in
                    ("dram", "l2_cache", "compute_tensor_fp8", "compute_fma", "compute_sfu")}
    else:
        # The operand-only binding uses published peaks. In particular the
        # H20 sustained DRAM resource includes a proxy efficiency.
        if method != "operator_roofline" or not hardware.supports_source_contract("flashinfer_sm90_block_fp8_ep_math"):
            raise NotImplementedError("FlashInfer block-FP8 EP requires its device's source binding")
        capacity = {"dram": hardware.roofline_dram_peak_bytes_per_s,
                    "compute_tensor_fp8": hardware.roofline_tensor_peak_for_role("compute_tensor_fp8"),
                    "compute_fma": hardware.roofline_compute_peak_for_role("compute_fma"),
                    "compute_sfu": hardware.roofline_compute_peak_for_role("compute_sfu")}
    submit = hardware.launch_latency_model["submit_ns"] * 1e-9 if staged and not upper else 0.
    stages, resources = {}, {}
    submissions = 0

    def stage(name, demand, launches=1, *, blocks=None):
        nonlocal submissions
        if upper:
            from astermind.engine.compute.sysprism.src.kernel.predictors.peak import stage_peak
            times = stage_peak(hardware, demand, blocks=blocks).t_per_resource
        else:
            times = {role: amount / capacity[role] for role, amount in demand.items()}
        for role, duration in times.items():
            resources[role] = (resources[role] if role in resources else 0.) + duration
        stages[name] = max(times.values()) + launches * submit
        submissions += launches

    def quantize(name, columns):
        # One warp per active 128-column group. Weight scales are checkpoint
        # inputs, and the two internal quantizers process only permuted rows.
        elements = rows * columns
        stage(name, {"dram": 3 * elements + 4 * (elements // 128) + 8 * (groups + 1),
                     "compute_fma": elements}, blocks=elements // 128 if elements else None)

    def matrix(name, k, n):
        # Roofline uses only useful rows and operand bytes. Keep tile
        # selection and L2 replication exclusive to the staged model.
        if staged:
            sms = int(hardware.num_compute_units)
            # getWorkspaceSize stores expected_m = original (unexpanded) tokens.
            # grouped_gemm_dispatch swaps A/B on H200 below 32 input rows.
            if tokens < 32:
                tile_n, tile_m = trtllm_grouped_tile(n, tokens, groups, sms)
            else:
                tile_m, tile_n = trtllm_grouped_tile(tokens, n, groups, sms)
            ntiles = ceil_div(n, tile_n)
            full_tiles = sum(ceil_div(count, tile_m) for count in local if count)
        bytes_hbm = bytes_l2 = 0
        for count in local:
            if not count:
                continue
            operands, scales = _block_fp8_matmul_payloads(1, count, n, k)
            bytes_hbm += sum(operands.values()) + sum(scales.values())
            if staged:
                bytes_l2 += (ntiles * (operands["matmul_input"] + scales["activation_scales"])
                    + ceil_div(count, tile_m) * (operands["weight_payload"] + scales["weight_scales"])
                    + operands["output"])
        if staged:
            # Issued tiles include padded WGMMA rows. Empty SM slots in the
            # final wave affect Standard service time but issue no instructions.
            tiles = full_tiles * ntiles
            service_tiles = tiles if upper or not tiles else ceil_div(tiles, sms) * sms
            # Each issued tile belongs to one CTA. No grouped grid or
            # last-wave schedule is required for this upper bound.
            stage(name, {"dram": bytes_hbm, "l2_cache": bytes_l2,
                         "compute_tensor_fp8": 2 * service_tiles * tile_m * tile_n * k},
                  blocks=tiles if tiles else None)
        else:
            stage(name, {"dram": bytes_hbm, "compute_tensor_fp8": 2 * rows * n * k})

    assignments = tokens * topk
    # Fused radix prologue for <=256 input rows, otherwise three kernels
    # build counts, prefix sums and the final row maps. Keep one aggregated
    # metadata byte estimate for both branches.
    stage("expert_maps", {"dram": 4 * assignments + 8 * rows + 8 * (groups + 1)},
          launches=1 if tokens <= 256 else 3)
    stage("expand_permuted_rows", {"dram": 4 * rows * hidden + 4 * rows})
    quantize("input_quant", hidden)
    matrix("w13", hidden, 2 * width)
    stage("silu_mul", {"dram": 6 * rows * width, "compute_fma": 3 * rows * width,
                       "compute_sfu": rows * width})
    quantize("activation_quant", width)
    matrix("w2", width, hidden)
    # Fused weighted scatter produces the complete BF16 partial [T,H]
    # on every rank, including ranks with no local expert assignments.
    stage("finalize", {"dram": 2 * (rows + tokens) * hidden + 4 * (assignments + rows),
                       "compute_fma": 2 * rows * hidden})
    diagnostics = PredictionDiagnostics({}, (), (), (), None, tuple(stages), "partial", (
        *(("tile_and_quantization_group_bounds_without_auxiliary_grids",) if upper else ()),
        "flashinfer_0_6_18_post1_sm90_default_deepgemm_jit_available",
        "cold_active_weights_unique_hbm_and_repeated_tile_l2_payloads",
        "grouped_gemm_tma_multicast_and_cache_replacement_unresolved",
        "auxiliary_traffic_aggregated_no_instruction_level_issue_or_sort_scratch"))
    return KernelCost(sum(stages.values()), stages, submissions * submit,
        max(stages, key=stages.__getitem__), resources, diagnostics)
