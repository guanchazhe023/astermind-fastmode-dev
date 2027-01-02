"""Source-work analytical prediction for typed device-cache writes."""

from collections import Counter
from dataclasses import replace
from math import gcd

from astermind.engine.compute.uni3sim.src.kernel.formula import PerformanceFormula
from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_base import KernelPredictor
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelSpec, is_native_v4_cache_launch
from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_c128 import dsv4_c128_stage_launches, dsv4_c128_stage_operands
from astermind.engine.compute.uni3sim.src.kernel.model_contract import PipelineTaskDemand, PipelineWorkPlan, PredictionInput
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import (
    _prepared_input,
    attach_pipeline_work_plan,
    bind_pipeline_stage_template,
    build_aggregate_gpu_input,
    build_forward_demand,
    gpu_cache_scope_dram_bytes,
    gpu_cache_scope_roofline,
    launch_wave_geometry,
    prediction_from_ns,
    roofline_ns,
    sum_serial_kernel_costs,
)
from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (
    dense_fp16_source_logical_work, dense_bf16_source_logical_work, packed_mla_quantization_work,
    _source_cta_class_pipeline, _cta_stream_model,
    forward_analytical_resource_input,
    cann_cache_issued_input, cann_cache_partition_peak, paged_kv_cache_resource_input, pim_vector_roofline,
)


def dsv4_swa_insert_tensor_objects(kernel: KernelSpec):
    """Source tensor storage of the packed V4 insert; no physical page binding."""
    if kernel.kind is not KernelType.KV_CACHE or kernel.variant != "dsv4_qnorm_rope_kv_insert":
        raise ValueError("V4 SWA insert objects require their typed KV_CACHE contract")
    rows, heads, padded = (kernel.shape[name] for name in ("seq_len", "num_query_heads", "padded_query_heads"))
    partial = ("mathematical_program" in kernel.attributes and kernel.attributes["mathematical_program"]
        == "vllm_0_30_dspark_partial_context_insert_v1")
    valid = 0 if _is_all_pad_v4_cache(kernel) else (
        kernel.attributes["valid_token_count"] if partial else rows)
    return {"program": "vllm_0_30_dspark_partial_context_insert_v1" if partial else "vllm_0_30_packed_swa_insert_objects",
        "condition": ("eager BF16 full six Q/KV rows; slots[0:S]>=0 and slots[S:6]=-1; only cache writes masked"
            if partial else "eager dict metadata, BF16 Q/KV, uint8 fp8_ds_mla cache, no DP padding, all slots nonnegative"),
        "q_input": {"dtype": "bf16", "shape": [rows, heads, 512], "read_only": True},
        "kv_input": {"dtype": "bf16", "shape": [rows, 512], "read_only": True},
        "metadata": {"positions": {"dtype": "int64", "shape": [rows]},
            "slots": {"dtype": "int64", "shape": [rows], "nonnegative": valid == rows,
                **({"valid_prefix_rows": valid, "invalid_tail_rows": [valid, rows], "invalid_tail_value": -1,
                    "actual_slot_values_bound": False} if partial else {})},
            "cos_sin": {"dtype": "fp32", "row_width": 64}},
        "q_output": {"dtype": "bf16", "shape": [rows, padded, 512], "strides_elements": [padded * 512, 512, 1],
            "fresh": True, "aliases_inputs_or_cache": False, "every_element_written": True,
            "zero_padding_heads": [heads, padded], "allocation_initialization_bytes": 0},
        "cache": {"dtype": "uint8", "existing_storage": True, "wrapper_view_allocates": False,
            "wrapper_view": "[num_blocks, -1]", "read_payload_bytes": 0,
            "write_payload_bytes": valid * kernel.shape["cache_token_bytes"],
            "block_base_bytes": "(slot // B) * S", "data_offset_bytes": "(slot % B) * 576",
            "rope_offset_bytes": "(slot % B) * 576 + 448",
            "scale_offset_bytes": "B * 576 + (slot % B) * 8", "B": "cache_block_size", "S": "cache.stride(0) in bytes",
            "nope_bytes": 448, "rope_bf16_bytes": 128, "real_scale_bytes": 7, "zero_scale_padding_bytes": 1,
            "source_prequant_rounding": "BF16 roundtrip before absmax/quantization",
            "allocated_or_zeroed_by_this_call": False, "physical_slots_or_page_stride_bound": False},
        "apply_q_norm": not ("apply_q_norm" in kernel.attributes or
            "mathematical_program" in kernel.attributes and kernel.attributes["mathematical_program"] == "v41_cache_update_v1"), "kv_mxfp8": kernel.shape["cache_token_bytes"] == 528,
        "global_tensor_temporaries": [],
        "kernel_local_arrays_are_global_temporaries": False,
        "scope": "source caller objects and conditional cache address program; not page allocation, cross-step ownership, compiler spills or runtime provider"}


def dsv4_swa_insert_source_work(kernel: KernelSpec):
    """Typed FP32 work of the declared BF16 Q/packed-SWA source branch."""
    objects = dsv4_swa_insert_tensor_objects(kernel)
    tokens, heads, dim, rope, padded = (kernel.shape[name] for name in
        ("seq_len", "num_query_heads", "head_dim", "rope_dim", "padded_query_heads"))
    if kernel.dtype != "bf16" or dim != 512 or rope != 64 or kernel.shape["cache_token_bytes"] not in (528, 584):
        raise ValueError("V4 SWA source arithmetic requires BF16/512/64 and packed528/584 records")
    values = tokens * heads * dim
    valid = 0 if _is_all_pad_v4_cache(kernel) else (
        kernel.attributes["valid_token_count"] if ("mathematical_program" in kernel.attributes
            and kernel.attributes["mathematical_program"] == "vllm_0_30_dspark_partial_context_insert_v1") else tokens)
    # All N Q and KV inputs are decoded and RoPE'd before the slot guard.
    # Only valid KV rows execute the post-RoPE BF16 roundtrip/quant/store.
    # Q warpSum adds are floating-point additions. KV fmaxf is a typed
    # comparison, and the encoded exponent has28 FP32 +127 expressions.
    q_norm = objects["apply_q_norm"]
    norm_flops = 3 * values + 2 * tokens * heads + 160 * tokens * heads if q_norm else 0
    fma = norm_flops + 3 * tokens * (heads + 1) * rope + valid * (448 + 32 + 28)
    return {"objects": objects,
        "demand": {"compute_tensor": 0, "compute_reduction": 0, "compute_fma": fma,
            "compute_alu": 0, "compute_sfu": (tokens * heads if q_norm else 0) + 64 * valid},
        "typed_actions": {"bf16_to_fp32": values + 512 * tokens + 512 * valid,
            "fp32_to_bf16": values + 576 * valid, "fp32_to_fp8": 448 * valid,
            "fp32_to_uint8": 7 * valid, "fp32_abs": 512 * valid,
            "fp32_maximum": 1084 * valid, "fp32_minimum": 476 * valid,
            "fp32_ceil": 32 * valid, "fp32_negate": 32 * valid},
        "read_write_bytes": {"read": 2 * tokens * (heads + 1) * dim + 16 * tokens + 4 * tokens * rope,
            "write": 2 * tokens * padded * dim + kernel.shape["cache_token_bytes"] * valid},
        "unpriced": ("typed conversions, abs/min/max/ceil/negate and address/control instructions",
            "Q RMS scalar lane replication beyond logical per-head mean/epsilon/rsqrt",
            "native compiler/provider, physical cache/DRAM and allocator"),
        "scope": "source scalar Q square-accumulate and full warpSum, live RoPE and all32 KV scale lanes; not compiled instruction issue"}


def dsv4_partial_state_tensor_objects(kernel: KernelSpec):
    """FP32 split views and persistent writes; no physical-page alias assertion."""
    if kernel.kind is not KernelType.KV_CACHE or kernel.variant != "dsv4_compressor_state_cache":
        raise ValueError("V4 partial state objects require their KV_CACHE producer")
    rows, record_bytes = kernel.shape["seq_len"], kernel.shape["state_bytes"]
    width = record_bytes // 8
    return {"projection_dtype": "fp32", "projection_shape": [rows, 2 * width],
        "split_views": [{"role": role, "dtype": "fp32", "shape": [rows, width],
            "strides_elements": [2 * width, 1], "offset_elements": offset, "allocates": False}
            for role, offset in (("kv", 0), ("score", width))],
        "ape_read_dtype": "fp32", "positions_dtype": "int64", "slot_dtype": "int64",
        "source_read_bytes": 12 * rows * width + 16 * rows,
        "source_write_bytes": 8 * rows * width, "score_ape_fp32_additions": rows * width,
        "writes": [{"role": "kv_state", "dtype": "fp32", "record_offset_elements": 0, "elements_per_row": width},
                   {"role": "score_state", "dtype": "fp32", "record_offset_elements": width, "elements_per_row": width}],
        "state_write_in_place": True, "allocates_state_cache": False, "returns_tensor": False,
        "global_tensor_temporaries": [], "pdl_grid_dependency_used": False,
        "physical_page_alias_or_cross_step_reuse_bound": False,
        "scope": "all-valid source payload and FP32 caller objects only; persistent page alias, reuse, history and actual provider remain unchecked"}


def dsv4_finish_partial_state_input(kernel: KernelSpec):
    """C128 store reads its fresh compressed tensor, not persistent state."""
    if kernel.kind is not KernelType.KV_CACHE or kernel.variant != "dsv4_compressed_state_cache":
        raise ValueError("V4 finish state input requires its KV_CACHE consumer")
    if kernel.attributes["finish_stage"] == "store":
        return None
    dimension = 128 if kernel.shape["state_bytes"] == 132 else 512
    ratio = kernel.shape["compress_ratio"]
    width = dimension * (2 if ratio == 4 else 1)
    work = dsv4_finish_logical_work(kernel)
    return {"dtype": "fp32", "head_dim": dimension, "compress_ratio": ratio,
        "state_record_elements": 2 * width, "state_width": width,
        "state_address_program": {
            "block_rows_source": "state_metadata.block_size", "block_rows": None if ratio == 4 else 8,
            "constructor_default": 4 if ratio == 4 else 8,
            "C4_domain": "positive multiple of 4", "C128_supported_program_requires_8": True,
            "page_index": "absolute_position // block_rows", "row_offset": "absolute_position % block_rows",
            "same_block_rows_as_save_partial": True},
        "value_columns": "(window_row // 4) * head_dim + column" if ratio == 4 else "column",
        "score_columns": "state_width + value_column", "valid_window_rows": work["valid_window_rows"],
        "payload_read_bytes": work["valid_window_rows"] * dimension * 8,
        "cache_mutated_by_finish": False, "global_cast_or_copy_before_read": False,
        "scope": "source persistent KV/score reads only; C128 store-stage compressed_kv and cache metadata are separate operands"}


def _dsv4_finish_metadata_reads(tokens, states, rows, dimension, ratio, stage):
    """Typed baseline operand roles; replicated source/native loads separate."""
    roles = []

    def read(part, role, dtype, count, condition):
        roles.append({"stage": part, "role": role, "dtype": dtype, "elements": count,
            "bytes": count * (4 if dtype == "int32" else 8), "condition": condition})

    if stage != "store":
        read("compress", "state_slots", "int64", tokens, "all valid scheduled tokens")
        read("compress", "positions", "int64", tokens, "all valid scheduled tokens")
        if ratio == 4 and dimension == 512:
            read("compress", "destination_slots", "int64", tokens, "before boundary guard")
        read("compress", "request_indices", "int32", tokens if ratio == 128 else states,
             "before boundary guard" if ratio == 128 else "completed boundaries only")
        read("compress", "state_block_table", "int32", rows, "existing valid-window row/split operand projection")
    if stage != "compress":
        if ratio == 128:
            read("store", "state_slots", "int64", tokens, "all valid scheduled tokens")
            read("store", "positions", "int64", tokens, "all valid scheduled tokens")
            read("store", "destination_slots", "int64", tokens, "before boundary guard")
        elif dimension == 128:
            read("store", "destination_slots", "int64", states, "completed boundaries only")
    return {"roles": roles, "baseline_read_bytes": sum(role["bytes"] for role in roles),
        "scope": "all-valid baseline metadata operand projection; source load replication, physical pages and observed traffic separate"}


def dsv4_finish_logical_work(kernel: KernelSpec):
    """V4 finish value arithmetic, typed program and source temporary.

    This is an active-value Roofline projection. Source vector slots and
    explicit BF16/FP8 conversions are described separately, without assigning
    compiler instructions or a throughput to them. Slot mappings are assumed
    valid as declared by the existing finish contract, not GPU observations.
    """
    if kernel.kind is not KernelType.KV_CACHE or kernel.variant != "dsv4_compressed_state_cache":
        raise ValueError("V4 finish work requires its typed cache KernelSpec")
    width = 128 if kernel.shape["state_bytes"] == 132 else 512
    ratio = kernel.shape["compress_ratio"]
    stage = kernel.attributes["finish_stage"]
    compress, store = stage in (None, "compress"), stage in (None, "store")
    ends = [list(range((old // ratio + 1) * ratio, new + 1, ratio)) for old, new in zip(
        kernel.attributes["state_old_lens"], kernel.attributes["state_new_lens"], strict=True)]
    states = sum(len(values) for values in ends)
    window = 2 * ratio if ratio == 4 else ratio
    rows = sum(min(window, end) for values in ends for end in values)
    values, outputs = rows * width, states * width
    groups = {name: {} for name in ("compute_fma", "compute_alu", "compute_reduction", "compute_sfu", "compute_tensor")}
    # Basic Roofline counts ordinary FP32 FLOPs, including scalar divisions
    # and reduction additions. Neither INT32 issue throughput nor a measured
    # block-reduction dependency service is their mathematical FLOP ceiling.
    # Comparisons/abs/ceil/sign retain typed counts without an invented rate.
    fma, sfu = (groups[name] for name in ("compute_fma", "compute_sfu"))
    typed_actions = {}

    def action(name, operation, elements):
        typed_actions[name] = {"dtype": "fp32", "operation": operation, "elements": elements}

    if compress:
        if width == 512 and ratio == 4:
            action("online_max", "maximum", values)
            fma.update({"old_new_score_subtract": 2 * values,
                        "old_new_log2e_multiply": 2 * values, "compressed_value_divide": outputs})
            fma.update({"online_sum_multiply_add": 2 * values, "online_product_rescale_multiply": values,
                        "weighted_value_multiply_add": 2 * values})
            sfu["online_old_new_exp2"] = 2 * values
        elif ratio == 128:
            action("local_max", "maximum", values)
            action("eight_lane_merge_max", "maximum", 24 * outputs)
            fma.update({"score_subtract": values, "score_log2e_multiply": values,
                        "merge_max_subtract": 8 * outputs, "merge_log2e_multiply": 8 * outputs,
                        "compressed_value_divide": outputs})
            fma.update({"local_exp_sum_add": values, "weighted_value_multiply_add": 2 * values,
                        "merge_sum_product_rescale_multiply": 16 * outputs})
            fma.update({"eight_lane_merge_sum": 24 * outputs,
                        "eight_lane_merge_product": 24 * outputs})
            sfu.update({"local_score_exp2": values, "merge_rescale_exp2": 8 * outputs})
        else:
            fma.update({"softmax_score_subtract": values, "softmax_normalize_divide": values})
            fma["weighted_value_multiply"] = values
            action("softmax_max", "maximum", values - outputs)
            fma.update({"softmax_sum": values - outputs,
                        "weighted_value_sum": values - outputs})
            sfu["softmax_exp"] = values
    if store:
        quant_values, blocks = (outputs, states) if width == 128 else (448 * states, 7 * states)
        fma.update({"norm_square": outputs, "norm_rrms_multiply": outputs, "norm_gamma_multiply": outputs,
                    "rope_multiply": 128 * states, "rope_add_subtract": 64 * states,
                    "quant_value_scale_multiply": quant_values})
        fma.update({"norm_sum": outputs - states,
                    "norm_variance_divide": states, "norm_eps_add": states})
        for name, operation, elements in (
                ("quant_absmax", "maximum", quant_values - blocks),
                ("quant_abs", "absolute", quant_values),
                ("quant_lower_clamp", "maximum", quant_values),
                ("quant_upper_clamp", "minimum", quant_values),
                ("quant_scale_minimum_max", "maximum", blocks)):
            action(name, operation, elements)
        sfu["norm_rsqrt"] = states
        if width == 128:
            fma["quant_raw_scale_multiply"] = blocks
            action("quant_exponent_ceil", "ceil", blocks)
            action("quant_inverse_exponent_negate", "negate", blocks)
            sfu.update({"quant_scale_log2": blocks, "quant_inverse_scale_exp2": blocks,
                        "quant_stored_scale_exp2": blocks})
        else:
            fma["quant_raw_scale_divide"] = blocks
    source_temporary = None
    if ratio == 128:
        written = []
        offset = 0
        for old, new, boundaries in zip(kernel.attributes["state_old_lens"], kernel.attributes["state_new_lens"], ends, strict=True):
            written.extend(offset + end - old - 1 for end in boundaries)
            offset += new - old
        source_temporary = {"role": "compressed_kv", "dtype": "fp32", "shape": [kernel.shape["seq_len"], width],
            "source_extent_bytes": 4 * kernel.shape["seq_len"] * width, "initialized_by_allocation": False,
            "written_token_rows": written, "read_token_rows": written, "producer_stage": "compress", "consumer_stage": "store",
            "source_alias": "same compressed_kv tensor argument", "actual_allocator_binding_verified": False}
    source_replication = None
    if store and width == 512:
        replicas = 32 if ratio == 128 else 8
        source_replication = {
            "norm_rsqrt_expressions": states * (256 if ratio == 128 else 1),
            # C128: pair sum, five warp sums, three eight-lane sums on
            # all width/2 threads. C4: initialized per-value sums, five
            # warp sums on width/8 threads and a two-warp final sum.
            "norm_sum_add_expressions": states * ((width // 2) * (1 + 5 + 3) if ratio == 128
                                                 else width + (width // 8) * 5 + width // 256),
            "quant_scale_threads_per_block": replicas,
            "raw_scale_divide_expressions": 7 * states * replicas,
            "quant_scale_minimum_max_expressions": 7 * states * replicas,
            "ue8m0_integer_expressions": 5 * 7 * states * replicas,
            "quant_max_expressions": 7 * states * (32 * (1 + 5) if ratio == 128 else 8 * (8 + 3)),
            "scope": "source scalar expressions, not compiler instructions or baseline replicated service"}
    return {"stage": stage, "state_dimension": width, "completed_states": states, "valid_window_rows": rows,
        "boundary_ends_by_request": ends, "window_rows_per_boundary": window,
        "state_half_selector": "window_row // 4" if ratio == 4 else "0",
        "arithmetic_groups": groups, "demand": {name: sum(counts.values()) for name, counts in groups.items()},
        "unpriced_typed_actions": typed_actions,
        "store_program": None if not store else {
            "normalization_input_dtype": "fp32", "gamma_storage_dtype": "bf16", "normalization_math_dtype": "fp32",
            "rope_math_dtype": "fp32", "rotary_position": "boundary_end_exclusive - compress_ratio",
            "quant_pre_cast": "fp32 -> bf16 -> fp32", "fp8_value_dtype": "e4m3",
            "quantized_values_per_state": 128 if width == 128 else 448,
            "quant_group_size": 128 if width == 128 else 64,
            "quantization_position": "after RoPE on all 128 values" if width == 128 else "NoPE branch only; RoPE branch stored BF16",
            "raw_scale_expression": "max(absmax, 1e-4) * (1 / 448)" if width == 128 else "max(1e-4, absmax / 448)",
            "scale_rounding": "ceil(log2(raw_scale))" if width == 128 else "((fp32_bits + 0x7fffff) >> 23) & 0xff",
            "inverse_scale_expression": "exp2(-exponent)" if width == 128 else "reinterpret_fp32((254 - ue8m0) << 23)",
            "stored_scale_expression": "exp2(exponent)" if width == 128 else "ue8m0 byte",
            "fp8_conversion": "tl.float8e4nv" if width == 128 else "_fp32x2_to_fp8e4m3x2",
            "scale_storage_dtype": "fp32" if width == 128 else "uint8_ue8m0",
            "ue8m0_bit_operations_per_block": 0 if width == 128 else 5,
            "cache_address_program": {
                "condition": "all valid completed boundaries; uint8 packed main/indexer cache",
                "slot_source": "k_cache_metadata.slot_mapping", "slot_dtype": "int64",
                "state_slot_tensor_used_for_output_address": False,
                "block_rows_source": "kv_cache.shape[1]", "block_stride_source": "kv_cache.stride(0) in bytes",
                "block_rows_symbol": "B", "block_stride_symbol": "S",
                "data_stride_bytes": 128 if width == 128 else 576, "scale_stride_bytes": 4 if width == 128 else 8,
                "page_index": "destination_slot // B", "row_offset": "destination_slot % B",
                "page_base_bytes": "(destination_slot // B) * S",
                "data_base_bytes": "page_base + (destination_slot % B) * D",
                "scale_base_bytes": "page_base + B * D + (destination_slot % B) * Q",
                "per_token_AoS_layout_assumed": False,
                "per_state_regions": ([
                    {"role": "fp8_values", "base": "data_base", "offset_bytes": 0, "bytes": 128, "dtype": "e4m3"},
                    {"role": "scale", "base": "scale_base", "offset_bytes": 0, "bytes": 4, "dtype": "fp32"}]
                    if width == 128 else [
                    {"role": "nope_values", "base": "data_base", "offset_bytes": 0, "bytes": 448, "dtype": "e4m3"},
                    {"role": "rope_values", "base": "data_base", "offset_bytes": 448, "bytes": 128, "dtype": "bf16"},
                    {"role": "scales", "base": "scale_base", "offset_bytes": 0, "bytes": 7, "dtype": "uint8_ue8m0"},
                    {"role": "scale_padding", "base": "scale_base", "offset_bytes": 7, "bytes": 1, "dtype": "uint8", "value": 0}]),
                "page_domain": "B positive; S >= B*(D+Q); byte-addressable cache with source store alignment",
                "metadata_values_or_physical_pages_bound": False}},
        "conversion_value_counts": None if not store else {
            "gamma_bf16_to_fp32": outputs, "pre_quant_fp32_to_bf16": outputs if width == 128 else 448 * states,
            "pre_quant_bf16_to_fp32": outputs if width == 128 else 448 * states,
            "fp32_to_fp8": outputs if width == 128 else 448 * states,
            "rope_fp32_to_bf16": 0 if width == 128 else states * 64},
        "metadata_reads": _dsv4_finish_metadata_reads(kernel.shape["seq_len"], states, rows, width, ratio, stage),
        "source_replication": source_replication,
        "source_temporary": source_temporary,
        "indexer_vector_domain": None if width != 128 or not compress else {
            "score_cells": states * window * width, "active_score_cells": values,
            "masked_negative_position_cells": states * window * width - values,
            "nonrotary_identity_rope_values": states * 64, "nonrotary_identity_rope_arithmetic": states * 64 * 3},
        "scope": "active-value arithmetic/byte Roofline; minimum norm/quant trees, explicit C128 merge; not native issue counts",
        "unpriced_source_work": ["FP32 maximum/minimum, absolute, ceil and sign actions; not INT32 ALU operations",
            "compiler mapping and dependency service of floating reductions and division", "BF16/FP8 typed conversions", "main UE8M0 integer bit construction",
            "normalization/quantizer lane replication", "masked indexer vector work and identity RoPE",
            "address, guards, barriers and shared-memory instructions"]}


def _v41_store_stages(index):
    """Active Triton program. Amounts are logical bytes, FP32 work or warp issue slots."""
    stages = [
        ("destination_slot", "memory:global_read", 8, ()),
        ("position", "memory:global_read", 8, ("destination_slot",)),
        ("trig", "memory:global_read", 256, ("position",)),
        ("bf16_row", "memory:global_read", 256 if index else 1024, ("position",)),
    ]
    if index:
        # indexer_k_store.py: tl.sum of 128 squares in one warp, epsilon, rsqrt
        # and gamma. One FP32 scale for the full, rotated key.
        stages += [
            ("gamma", "memory:global_read", 256, ("position",)),
            ("square_sum_mean_eps", "compute:compute_fma", 128 + 127 + 2, ("bf16_row",)),
            ("rsqrt", "compute:compute_sfu", 1, ("square_sum_mean_eps",)),
            ("norm_gamma", "compute:compute_fma", 256, ("gamma", "rsqrt")),
        ]
    # GPT-J rotates 32 pairs using six arithmetic operations per pair. The
    # main cache quantizes the independent 448 NoPE values in seven groups.
    stages.append(("rope", "compute:compute_fma", 32 * 6,
        ("norm_gamma" if index else "bf16_row", "trig")))
    values, groups = (128, 1) if index else (448, 7)
    # Lower bound for the per-group absmax tree: one warp comparison issue
    # per 32 participating values at each level; compiler shuffles unbound.
    width = values // groups
    compare_issue = sum((groups * (width >> level) + 31) // 32 for level in range(1, width.bit_length()))
    stages += [
        ("absmax", "compute:warp_issue", compare_issue, ("rope" if index else "bf16_row",)),
        ("scale_input", "compute:compute_fma", groups, ("absmax",)),
        ("scale_log2", "compute:compute_sfu", groups, ("scale_input",)),
        ("ceil_exponent", "compute:warp_issue", (groups + 31) // 32, ("scale_log2",)),
        ("inverse_scale", "compute:compute_sfu", groups, ("ceil_exponent",)),
        ("scale_values", "compute:compute_fma", values, ("inverse_scale",)),
        ("clamp_convert", "compute:warp_issue", 3 * ((values + 31) // 32), ("scale_values",)),
        ("fp8_payload", "memory:global_write", values, ("clamp_convert",)),
    ]
    if index:
        stages.extend((
            ("stored_scale", "compute:compute_sfu", 1, ("ceil_exponent",)),
            ("fp32_scale", "memory:global_write", 4, ("stored_scale",))))
    else:
        stages.extend((
            ("biased_exponent", "compute:compute_fma", 7, ("ceil_exponent",)),
            ("scale_bytes", "memory:global_write", 8, ("biased_exponent",)),
            ("bf16_rope", "memory:global_write", 128, ("rope",))))
    return tuple(stages)


def _v41_store_program(kernel):
    index = kernel.shape["state_bytes"] == 132
    stages = _v41_store_stages(index)
    live = kernel.shape["element_count"] // kernel.shape["state_bytes"]
    totals = Counter()
    for _, service, amount, _ in stages:
        totals[service] += live * amount
    # CompressedSlotMappingKernel puts -1 on incomplete C2 rows. They exit
    # before reading positions. C1 has only valid slots in this eager domain.
    totals["memory:global_read"] += (kernel.shape["seq_len"] - live) * 8
    return stages, live, totals


def _v41_store_roofline(kernel, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access import merge_intervals

    ratio = kernel.shape["compress_ratio"]
    intervals = [(old // ratio, new // ratio) for old, new in zip(kernel.attributes["state_old_lens"],
        kernel.attributes["state_new_lens"], strict=True)]
    positions = sum(end - start for start, end in merge_intervals(intervals))
    _, live, totals = _v41_store_program(kernel)
    # Gamma is one shared BF16 vector. RoPE uses the first position of
    # each completed group; different requests can read the same table row.
    reads = totals["memory:global_read"] - 256 * (live - positions)
    if kernel.shape["state_bytes"] == 132 and live:
        reads -= 256 * (live - 1)
    # Within a request every newly appended group has a distinct logical
    # cache position for subsequent attention. Cross-request page identities
    # are unavailable, so only the largest request extent is compulsory.
    writes = kernel.shape["state_bytes"] * max(end - start for start, end in intervals)
    useful = {role.removeprefix("compute:"): amount for role, amount in totals.items()
              if role.startswith("compute:") and role != "compute:warp_issue"}
    return gpu_cache_scope_roofline(kernel, hardware, build_forward_demand(0, 0, True, useful), reads, writes)


def _v41_store_input(kernel, hardware):
    stages, live, totals = _v41_store_program(kernel)
    reads, writes = totals["memory:global_read"], totals["memory:global_write"]
    rows, ratio = kernel.shape["seq_len"], kernel.shape["compress_ratio"]
    # Each key CTA reads gamma, with one cold copy shared by the launch.
    cold = reads + writes - (max(0, live - 1) * 256 if kernel.shape["state_bytes"] == 132 else 0)
    compute = {service.removeprefix("compute:"): amount for service, amount in totals.items()
        if service.startswith("compute:")}
    demand = build_forward_demand(reads + writes, cold, True, compute)
    inp = build_aggregate_gpu_input(kernel, hardware, demand, write_l2_bytes=writes, write_dram_bytes=writes,
        limitations=("Triton_CTA_per_eager_token_negative_compressed_slots_exit_at_guard",
            "source_minimum_warp_issue_for_comparisons_and_conversions_compiler_shuffle_and_registers_unbound",
            "logical_cold_payload_with_shared_gamma_sector_and_cross_request_trig_reuse_unmeasured",
            "round_robin_CTA_assignment_grouped_by_boundary_status"))
    workers = inp.active_units
    active = Counter()
    offset = 0
    for old, new in zip(kernel.attributes["state_old_lens"], kernel.attributes["state_new_lens"], strict=True):
        count = new // ratio - old // ratio
        first = offset + ratio - 1 - old % ratio
        cycle = workers // gcd(workers, ratio)
        for step in range(min(count, cycle)):
            active[(first + ratio * step) % workers] += (count - step + cycle - 1) // cycle
        offset += new - old
    tasks = []
    for sm in range(workers):
        total = (rows - sm + workers - 1) // workers
        for label, count, row_stages in (("closed", active[sm], stages),
                ("pending", total - active[sm], stages[:1])):
            if count:
                body = tuple(bind_pipeline_stage_template(name, service, amount / totals[service],
                    service.startswith("memory:"), predecessors=parents)
                    for name, service, amount, parents in row_stages)
                tasks.append(PipelineTaskDemand(f"sm{sm}_{label}", sm, body, repeat_count=count))
    plan = PipelineWorkPlan(worker_count=workers, tasks=tuple(tasks), buffers=())
    return attach_pipeline_work_plan(replace(inp, support_level="partial"), hardware, plan), cold


def has_cache_source_roofline(hardware, variant):
    """Aggregate variants only. MLA requires a validated mathematical program."""
    if (hardware.is_specification_projection
            and hardware.supports_source_contract("h200_partial_source_programs")
            and variant in ("dsa_fp8_index_cache", "dsv4_qnorm_rope_kv_insert",
                "dsv4_compressor_state_cache", "dsv4_compressed_state_cache")):
        return True
    return (hardware.supports_source_contract("aggregate_gpu_source_roofline")
        and variant in ("dsa_fp8_index_cache", "dsv4_qnorm_rope_kv_insert",
                        "dsv4_compressed_state_cache", "dsv4_compressor_state_cache"))


def _is_all_pad_v4_cache(kernel):
    return (kernel.variant in ("dsv4_qnorm_rope_kv_insert", "dsv4_compressor_state_cache", "dsv4_compressed_state_cache")
        and kernel.attributes["cache_write_semantics"] == "all_PAD_no_store")


def _k31_index_cache_programs(kernel):
    # f4c96184b890 dsa_indexer.py::_indexer_k_norm_quant_insert_kernel.
    # Nonnegative scheduled slots are validated by the traced writer.
    rows, width = kernel.shape["seq_len"], kernel.shape["key_dim"]
    norm = [("slot", "read", 32), ("key", "read", 2 * width),
            ("mean_sum_and_scale", "compute_fma", width),
            ("center_squares_variance_eps", "compute_fma", 3 * width + 1),
            ("rstd", "compute_sfu", 1), ("FP32_weight_and_bias", "read", 8 * width),
            ("affine_layernorm", "compute_fma", 3 * width),
            ("BF16_roundtrip_and_absmax", "compute_alu", 2 * width - 1),
            ("scale_floor_and_divide", "compute_fma", 2), ("log2", "compute_sfu", 1),
            ("ceil", "compute_alu", 1), ("ex2_reciprocal", "compute_sfu", 2),
            ("quantize", "compute_fma", width), ("FP8_payload", "write", width),
            ("FP32_cache_scale", "write", 32)]
    clear = (("topk_first_1024", "write", 4096), ("topk_second_1024", "write", 4096))
    return ((rows, norm), (rows, clear))


def _k31_index_cache_bytes(kernel):
    # Kimi's affine FP32 LayerNorm shares its two parameter vectors
    # across all rows. The other grid-y block initializes an INT32
    # top-k row used by the downstream indexer.
    tokens, width = kernel.shape["seq_len"], kernel.shape["key_dim"]
    read = tokens * (2 * width + 8) + 2 * 4 * width
    write = tokens * (width + kernel.shape["scale_bytes_per_token"] + 4 * kernel.attributes["topk_capacity"])
    return read, write


def target_cache_logical_work(kernel: KernelSpec):
    """Existing cache operand/arithmetic ledger without a launch or HW model."""
    if kernel.kind is not KernelType.KV_CACHE:
        raise ValueError("cache logical work requires a KV_CACHE KernelSpec")
    variant = kernel.variant
    tokens = int(kernel.shape["seq_len"])
    if (_is_all_pad_v4_cache(kernel)
            and variant in ("dsv4_compressor_state_cache", "dsv4_compressed_state_cache")):
        return {"read_bytes": 0.0, "write_bytes": 0.0,
            "demand": {role: 0.0 for role in ("compute_tensor", "compute_vector", "compute_reduction",
                "compute_fma", "compute_sfu", "compute_alu")},
            "limitations": ("all_PAD_no_store_launch_only_no_valid_cache_work",)}
    slot_bytes = float(8 * tokens)
    if (variant == "dsv4_compressed_state_cache" and kernel.shape["compress_ratio"] in (1, 2)
            and kernel.shape["state_bytes"] in (132, 584)):
        _, _, totals = _v41_store_program(kernel)
        return {"read_bytes": totals["memory:global_read"], "write_bytes": totals["memory:global_write"],
            "demand": {role.removeprefix("compute:"): amount for role, amount in totals.items()
                if role.startswith("compute:") and role != "compute:warp_issue"},
            "limitations": ("V4.1_completed_boundary_rows_only",)}
    if variant == "mla_kv_cache":
        elements = int(kernel.shape["element_count"])
        if "quantization" in kernel.attributes:
            # Same four 128-element reductions as the packed V32 writer.
            # PCP has already normalized and rotated the two BF16 operands.
            alu, reduction = packed_mla_quantization_work(tokens, 512)
            return {"read_bytes": float(2 * elements) + slot_bytes,
                "write_bytes": float(tokens * kernel.shape["cache_token_bytes"]),
                "demand": {"compute_alu": float(alu), "compute_reduction": float(reduction)},
                "limitations": ("packed_mla_valid_slots_logical_operands_only",
                    "packed_mla_native_quantization_launch_and_issue_unbound")}
        tensor_bytes = float(elements * int(kernel.shape["dtype_bytes"]))
        read_bytes = tensor_bytes + slot_bytes
        write_bytes = tensor_bytes
        flops = {
            "compute_tensor": 0.0,
            "compute_fma": 0.0,
            "compute_alu": float(elements + tokens),
            "compute_sfu": 0.0,
        }
        limitations = (
            "mla_cache_append_cta_pipeline_schedule_unavailable",
            "production_duration_calibration_not_used",
        )
    elif variant == "dsa_fp8_index_cache":
        if "fused_index_key_norm" in kernel.attributes:
            if kernel.attributes["cache_write_semantics"] != "append":
                raise NotImplementedError("K3.1 fused index projection requires live cache slots")
            # Preserve the two source tasks' arithmetic, but count distinct
            # operands instead of per-warp sectors and repeated affine loads.
            flops = Counter()
            for count, stages in _k31_index_cache_programs(kernel):
                for _, role, units in stages:
                    if role.startswith("compute_"):
                        flops[role] += count * units
            read_bytes, write_bytes = _k31_index_cache_bytes(kernel)
            return {"read_bytes": read_bytes, "write_bytes": write_bytes, "demand": dict(flops),
                "limitations": ("logical_operands_not_physical_cache_traffic",)}
        key_dim = int(kernel.shape["key_dim"])
        scale_bytes = int(kernel.shape["scale_bytes_per_token"])
        key_elements = tokens * key_dim
        scale_count = tokens * scale_bytes // 4
        read_bytes = float(2 * key_elements) + slot_bytes
        write_bytes = float(key_elements + tokens * scale_bytes)
        # The fixed CUDA source reduces one absolute maximum per quantization
        # block, derives one UE8M0 scale, then converts every BF16 key element
        # to E4M3. Count each source-level action once.
        flops = {
            "compute_tensor": 0.0,
            "compute_reduction": float(key_elements),
            "compute_fma": float(key_elements),
            "compute_alu": float(key_elements + tokens),
            "compute_sfu": float(scale_count),
        }
        limitations = (
            "fp8_quantization_warp_pipeline_schedule_unavailable",
            "production_duration_calibration_not_used",
        )
    elif variant == "dsv4_compressed_state_cache":
        # save_partial_states is a separate producer. Finish reads its FP32
        # KV/score window, softmax-weights KV, then norms/rotates/quantizes
        # the completed record. C4 overlaps two coefficient windows; C128
        # uses two source launches with a materialized FP32 scratch row.
        state_bytes = int(kernel.shape["state_bytes"])
        state_dim = 128 if state_bytes == 132 else 512
        ratio = kernel.shape["compress_ratio"]
        states = sum(new // ratio - old // ratio for old, new in zip(
            kernel.attributes["state_old_lens"], kernel.attributes["state_new_lens"], strict=True))
        window = 2 * ratio if ratio == 4 else ratio
        rows = sum(
            min(window, end)
            for old, new in zip(kernel.attributes["state_old_lens"],
                                kernel.attributes["state_new_lens"], strict=True)
            for end in range((old // ratio + 1) * ratio, new + 1, ratio))
        window_elements = rows * state_dim
        state_elements = states * state_dim
        stage = kernel.attributes["finish_stage"]
        compress = stage in (None, "compress")
        store = stage in (None, "store")
        work = dsv4_finish_logical_work(kernel)
        read_bytes = work["metadata_reads"]["baseline_read_bytes"]
        write_bytes = 0.0
        if compress:
            read_bytes += 8 * window_elements
            if ratio == 128:
                write_bytes += 4 * state_elements
        if store:
            if ratio == 128:
                read_bytes += 4 * state_elements
            read_bytes += states * (2 * state_dim + 4 * 64)
            write_bytes += states * state_bytes
        flops = {name: float(count) for name, count in work["demand"].items()}
        limitations = (
            "dsv4_finish_roofline_only",
            "fp32_state_window_reads_save_partial_producer_not_repeated",
            "all_rows_valid_slots_projection_actual_mapping_unvalidated",
            "per_boundary_operand_roles_not_observed_dram_or_cache_reuse",
            "source_value_arithmetic_and_exp2_not_compiler_padded_instruction_counts",
            "fp32_math_not_int32_alu_or_block_reduction_service_counts",
            "norm_and_quant_reduction_logical_work_warp_replication_unpriced",
            "bf16_roundtrip_and_fp8_conversion_intrinsic_work_unpriced",
            "main_cute_scale_integer_bit_construction_not_sfu_work",
            "ue8m0_integer_bit_construction_typed_service_not_instruction_priced",
            "local_smem_and_address_control_work_unpriced",
            "bf16_norm_gamma_and_fp32_rope_source_config_projection",
            "cuda_vllm_0_30_source_launch_not_executed_or_compiler_verified",
            "production_duration_calibration_not_used",
        )
        if ratio == 128 and stage is None:
            limitations += ("c128_two_launch_aggregate_work_not_one_physical_kernel",)
    elif variant == "dsv4_qnorm_rope_kv_insert":
        work = dsv4_swa_insert_source_work(kernel)
        read_bytes, write_bytes = (float(work["read_write_bytes"][access]) for access in ("read", "write"))
        flops = {role: float(value) for role, value in work["demand"].items()}
        limitations = (
            "dsv4_fused_qnorm_rope_kv_insert_roofline_only",
            "logical_unique_traffic_not_observed_dram",
            "cos_sin_traffic_upper_bound_distinct_token_positions",
            "scalar_source_operations_exclude_index_address_arithmetic",
            "production_duration_calibration_not_used",
        )
    elif variant == "dsv4_compressor_state_cache":
        # deepseek_v4/compressor.py _SAVE_PARTIAL_STATES_KERNEL: split the
        # per-token FP32 kv/score projection, add the FP32 APE table and write
        # one FP32 kv_state+score_state record per token.
        state_bytes = int(kernel.shape["state_bytes"])
        state_elements = tokens * state_bytes // 4
        input_bytes = 4 * state_elements
        # Every active row reads its score-width APE row, int64 position and
        # int64 slot. Cross-token APE reuse/invalid-slot skipping is unbound.
        ape_bytes = 2 * state_elements
        read_bytes = float(input_bytes + ape_bytes + 16 * tokens)
        write_bytes = float(tokens * state_bytes)
        flops = {
            "compute_tensor": 0.0,
            "compute_reduction": 0.0,
            "compute_fma": float(state_elements // 2),
            "compute_alu": float(tokens),
            "compute_sfu": 0.0,
        }
        limitations = (
            "dsv4_save_partial_states_pipeline_schedule_unavailable",
            "ape_row_read_per_active_token_cross_token_reuse_unmodeled",
            "slot_address_and_mask_control_integer_work_uncounted",
            "all_rows_valid_slots_projection_actual_mapping_unvalidated",
            "production_duration_calibration_not_used",
        )
    else:
        raise ValueError(
            f"unknown KV_CACHE variant: {kernel.variant!r}")
    return {"read_bytes": read_bytes, "write_bytes": write_bytes,
        "demand": flops, "limitations": limitations}


def _dsv4_c128_compress_dependency_floor_ns(kernel: KernelSpec, hardware):
    """Non-duration C128 score/value dependency bound on complete windows."""
    if (kernel.variant != "dsv4_compressed_state_cache"
            or kernel.launch is None
            or kernel.shape["compress_ratio"] != 128
            or kernel.attributes["finish_stage"] != "compress"
            or kernel.launch.algorithm != "vllm_dsv4_c128_compress_block8_cutedsl"
            or kernel.launch.block != (256, 1, 1)):
        return None
    states = sum(new // 128 - old // 128 for old, new in zip(
        kernel.attributes["state_old_lens"], kernel.attributes["state_new_lens"], strict=True))
    if states == 0 or kernel.shape["seq_len"] != states * 128:
        return None
    observed_ctas = 131072
    if kernel.launch.grid_size % 8 or kernel.launch.grid_size // 8 != kernel.shape["seq_len"]:
        raise ValueError("C128 compress launch no longer has eight CTAs per source row")
    warp_instructions_per_cta = 40214528 / observed_ctas
    l2_bytes_per_cta = 107997184 / observed_ctas
    dram_bytes_per_cta = 65917440 / observed_ctas
    latency_ns = ((l2_bytes_per_cta - dram_bytes_per_cta) * hardware.l2_latency_ns
                  + dram_bytes_per_cta * hardware.dram_latency_ns) / l2_bytes_per_cta
    resident_ctas = min(
        hardware.max_blocks_per_unit,
        hardware.max_threads_per_unit // kernel.launch.block_size,
        hardware.max_regs_per_unit // (80 * kernel.launch.block_size),
        hardware.max_smem_per_block_bytes // 7336,
    )
    if resident_ctas != 3:
        raise ValueError("C128 compress resource contract no longer admits three resident CTAs")
    issue_capacity = (hardware.resource_by_role("warp_issue").capacity
                      / hardware.num_compute_units)
    issue_ns = warp_instructions_per_cta / issue_capacity * 1e9
    waves = -(-kernel.launch.grid_size // (hardware.num_compute_units * resident_ctas))
    return waves * (2 * latency_ns + issue_ns)


def _swa_insert_input(kernel, hardware):
    """processDeepseekV4Slot with or without its compile-time Q RMSNorm.

    Below 1024 rows each warp owns a slot. In the reduced grid an eight-warp
    CTA loops over one token's slots with next-slot register prefetch. Group
    like CTAs per SM; the large-grid model pools the warp iterations per CTA.
    """
    rows, live, padded = (kernel.shape[k] for k in ("seq_len", "num_query_heads", "padded_query_heads"))
    work = dsv4_swa_insert_source_work(kernel)
    reads, writes = (work["read_write_bytes"][k] for k in ("read", "write"))
    if kernel.variant == "dsv4_qnorm_rope_kv_insert":
        source = _target_cache_source_demands(kernel, hardware)
        if (reads, writes) != (source["read_bytes"], source["write_bytes"]):
            raise ValueError("V4 SWA warp program must conserve the declared cache interface")
    # Each live Q/KV warp consumes a position and 64 FP32 trig values. Charge
    # repeated requests at L2, one cold metadata/rotary row per token at HBM.
    norm = work["objects"]["apply_q_norm"]
    issued_reads = reads + rows * live * (8 + 64 * 4)
    demand = build_forward_demand(issued_reads + writes, reads + writes, True, work["demand"])
    inp = build_aggregate_gpu_input(kernel, hardware, demand, write_l2_bytes=writes,
        write_dram_bytes=writes, limitations=(
            "584B_live_Q_zero_pad_Q_and_quantized_KV_warps",
            "round_robin_CTA_assignment_grouped_like_CTAs_large_grid_warp_prefetch_overlap_unresolved",
            "one_cold_trig_row_per_token_L2_reissue_by_warp_physical_page_and_sector_reuse_unmeasured",
            "compiler_conversion_clamp_shuffle_issue_and_register_residency_unbound"))
    blocks, workers = kernel.launch.grid_size, inp.active_units
    classes = Counter()
    if rows >= 1024:
        for sm in range(workers):
            classes[sm, live, padded-live, 1] = (rows - sm + workers - 1) // workers
    else:
        for block in range(blocks):
            start = block * 8
            slots = [lane % (padded + 1) for lane in range(start, min(start + 8, rows * (padded + 1)))]
            q = sum(slot < live for slot in slots)
            kv = slots.count(padded)
            classes[block % workers, q, len(slots) - q - kv, kv] += 1
    tasks = []
    for (sm, q, pad, kv), count in classes.items():
        stages = []
        def stage(name, resource, fraction, parents=()):
            stages.append(bind_pipeline_stage_template(name, resource, fraction,
                resource.startswith("memory:"), predecessors=parents))
        if pad:
            stage("pad_zero", "memory:global_write", 1024 * pad / writes)
        active = q + kv
        if active:
            # Position lookup precedes the indirect cos/sin read. Payload loads
            # have an independent address. Q normalization is a compile-time branch.
            stage("position", "memory:global_read", 8 * active / issued_reads)
            stage("trig", "memory:global_read", 256 * active / issued_reads, ("position",))
            stage("bf16_input", "memory:global_read", 1024 * active / issued_reads)
            if norm and q:
                # One warp owns a 512-value Q row. Thirty-two lanes each issue
                # the five reduction adds before the mean, epsilon and rsqrt.
                stage("Q_square_sum_and_mean_eps", "compute:compute_fma",
                    (2 * 512 + 160 + 2) * q / demand["compute_fma"], ("bf16_input",))
                stage("Q_rsqrt", "compute:compute_sfu", q / demand["compute_sfu"], ("Q_square_sum_and_mean_eps",))
                stage("Q_normalize", "compute:compute_fma", 512 * q / demand["compute_fma"], ("Q_rsqrt",))
            if not norm:
                stage("rope", "compute:compute_fma", 192 * active / demand["compute_fma"], ("trig", "bf16_input"))
            elif q:
                stage("Q_rope", "compute:compute_fma", 192 * q / demand["compute_fma"],
                    ("trig", "Q_normalize"))
            if norm and kv:
                stage("KV_rope", "compute:compute_fma", 192 * kv / demand["compute_fma"], ("trig", "bf16_input"))
        if q:
            stage("query_store", "memory:global_write", 1024 * q / writes, ("Q_rope" if norm else "rope",))
        if kv:
            stage("slot", "memory:global_read", 8 * kv / issued_reads)
            stage("scale_input", "compute:compute_fma", 32 * kv / demand["compute_fma"], ("KV_rope" if norm else "rope",))
            stage("quant_scale", "compute:compute_sfu", 64 * kv / demand["compute_sfu"], ("scale_input",))
            stage("scale_and_pack", "compute:compute_fma", (448+28) * kv / demand["compute_fma"], ("quant_scale",))
            stage("cache_store", "memory:global_write", 584 * kv / writes, ("slot", "scale_and_pack"))
        tasks.append(PipelineTaskDemand(f"sm{sm}_q{q}_pad{pad}_kv{kv}", sm, tuple(stages), repeat_count=count))
    plan = PipelineWorkPlan(worker_count=workers, tasks=tuple(tasks), buffers=())
    return attach_pipeline_work_plan(replace(inp, support_level="partial"), hardware, plan), reads + writes


def _target_cache_source_demands(kernel, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import target_cache_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_cache_update import target_cache_source_demands
    return target_cache_source_demands(target_cache_memory_access_program(kernel, hardware), expected_kernel=kernel)


def _target_cache_input(kernel: KernelSpec, hardware):
    work = target_cache_logical_work(kernel)
    read_bytes, write_bytes = work["read_bytes"], work["write_bytes"]
    if (_is_all_pad_v4_cache(kernel)
            and kernel.variant in ("dsv4_compressor_state_cache", "dsv4_compressed_state_cache")):
        eta, wave_efficiency, active_units = launch_wave_geometry(kernel, hardware)
        return PredictionInput(
            demand_per_resource=build_forward_demand(0.0, 0.0, True, work["demand"]),
            eta=eta, wave_efficiency=wave_efficiency, active_units=active_units,
            sm_freq_hz=hardware.nominal_sm_freq_hz, dram_freq_hz=hardware.nominal_dram_freq_hz,
            grid_size=kernel.launch.grid_size, block_size=kernel.launch.block_size,
            launch_grid=kernel.launch.grid, launch_block=kernel.launch.block,
            variant=kernel.variant, mem_model=hardware.kernel_memory_model,
            compute_demands=(), memory_paths=(), pipeline_plan=None,
            launch_task_kind="generic",
            dram_capacity_multiplier=hardware.dram_protocol_efficiency_l1cached,
            include_dispatch_overhead=True, support_level="partial",
            limitations=work["limitations"]), 0.0
    if kernel.execution_support == "supported" and not _is_all_pad_v4_cache(kernel):
        source = _target_cache_source_demands(kernel, hardware)
        read_bytes = float(source["legacy_unique_slot_read_price_bytes"] if kernel.variant in (
            "mla_kv_cache", "dsa_fp8_index_cache") else source["read_bytes"])
        write_bytes = float(source["write_bytes"])
    total_bytes = read_bytes + write_bytes
    flops, limitations = work["demand"], work["limitations"]
    demand = build_forward_demand(total_bytes, total_bytes, True, flops)
    inp = build_aggregate_gpu_input(
        kernel,
        hardware,
        demand,
        write_l2_bytes=write_bytes,
        write_dram_bytes=write_bytes,
        limitations=limitations,
    )
    return inp, total_bytes


def has_partial_state_save_schedule(kernel, hardware):
    return (kernel.variant == "dsv4_compressor_state_cache" and kernel.dtype == "fp32"
        and kernel.launch is not None and kernel.launch.algorithm == "vllm_0_30_sm90_v4_save_partial_states"
        and hardware.supports_source_contract("vllm_0_30_symbolic_v4_compressor")
        and kernel.shape["state_bytes"] in (2048, 4096, 8192)
        and kernel.launch.grid == (kernel.shape["seq_len"], 1, 1) and kernel.launch.block == (128, 1, 1))


def _v4_finish_roofline(kernel, hardware, views):
    """Real weighted pooling and normalized packed output at each native call boundary."""
    ratio, record = kernel.shape["compress_ratio"], kernel.shape["state_bytes"]
    width = 128 if record == 132 else 512
    stage = kernel.attributes["finish_stage"]
    disjoint = "disjoint_request_page_rows" in kernel.attributes
    window = 2 * ratio if ratio == 4 else ratio
    intervals = []
    rows_per_request = []
    pages = slot_bytes = 0
    histories = zip(kernel.attributes["state_old_lens"], kernel.attributes["state_new_lens"], strict=True)
    for request, (old, new) in enumerate(histories):
        first, stop = old // ratio, new // ratio
        if first == stop:
            continue
        # Boundary ends are (first+1)*ratio through stop*ratio. Consecutive
        # C4 windows overlap in positions but use different state column halves.
        intervals.append((first, stop))
        if stage != "compress":
            if record == 132:
                # The C4 indexer exposes the destination slot at each boundary as a logical selection.
                slot_bytes += 8 * (stop - first)
            else:
                role = f"r{request}.store.cache_slots" if ratio == 128 else f"r{request}.cache_slots"
                view = views[role]
                boundary_stride = ratio * view.strides_bytes[0]
                slot_bytes += view.element_bytes + (stop - first - 1) * min(view.element_bytes, boundary_stride)
        rows_per_request.append((stop - first) * window - max(0, window - (first + 1) * ratio))
        if disjoint or ratio == 128:
            page_rows = kernel.attributes["disjoint_request_page_rows"] if disjoint else 8
            first_pos = max(0, (first + 1) * ratio - window)
            pages += (stop * ratio - 1) // page_rows - first_pos // page_rows + 1
        else:
            # C4 permits different page sizes. At least one table entry
            # of each active request selects its persistent state.
            pages += 1
    counts = [stop - first for first, stop in intervals]
    states = sum(counts)
    rows = sum(rows_per_request)
    flops = special = writes = 0
    # Each token's position decides whether the operator emits a boundary.
    reads = sum(_bound_tensor_bytes(v) for role, v in views.items() if role.endswith(".positions"))
    if stage != "store" and states:
        # Page tables are request-indexed. Without physical page bindings,
        # inputs of different requests can share a prefix. An individual
        # request accesses distinct state cells, including the C4 half selector.
        required_rows = rows if disjoint else max(rows_per_request)
        reads += 4 * (states + pages) + 8 * width * required_rows
        # One unnormalized exponential and weighted value per input, two
        # sums and a final division per output. Online rescalings and CUDA
        # split reductions belong to the selected execution.
        values, outputs = rows * width, states * width
        flops += 3 * values - outputs
        special += values
        if ratio == 128:
            writes += 4 * outputs  # fresh compressed_kv[boundary_token,:]
    if stage != "compress" and states:
        distinct_trig = 0
        covered = 0
        for first, stop in sorted(intervals):
            distinct_trig += max(0, stop - max(first, covered))
            covered = max(covered, stop)
        if ratio == 128:
            reads += 4 * states * width
        reads += slot_bytes + _bound_tensor_bytes(views["gamma"]) + 256 * distinct_trig
        # The native campaign binds both state and destination page pools
        # as request-disjoint. Unbound request pages permit shared prefixes.
        writes += record * (states if disjoint else max(counts))
        # RMS, affine gamma, 32 RoPE pairs, power-of-two scale formation and
        # one rescaling per quantized value. Conversions and exponent-bit
        # selection carry no prescribed FP32 instruction sequence.
        quant_values, groups = (128, 1) if width == 128 else (448, 7)
        flops += states * (4 * width + 1 + 192 + quant_values + groups)
        special += states
    demand = build_forward_demand(0, 0, True, {"compute_fma": flops, "compute_sfu": special})
    return gpu_cache_scope_roofline(kernel, hardware, demand, reads, writes)


def _bound_tensor_bytes(view):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access import _unique_region_bytes

    size = _unique_region_bytes((view.region(),))
    if size is None:
        raise NotImplementedError("native V4 cache requires a resolved footprint for its addressable operands")
    return size


def _native_v4_cache_roofline(kernel, hardware):
    if _is_all_pad_v4_cache(kernel):
        work = target_cache_logical_work(kernel)
        return prediction_from_ns(roofline_ns(build_forward_demand(
            work["read_bytes"] + work["write_bytes"],
            work["read_bytes"] + work["write_bytes"], True, work["demand"]),
            hardware, work["read_bytes"] + work["write_bytes"]), "operator_roofline")
    # The source builder validates the actual views, allocations, stage and
    # READ_READY dependencies. LogicalSelectionViews do not carry slot or
    # position values, and initialization events do not imply cache residency.
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import target_cache_memory_access_program

    program = target_cache_memory_access_program(kernel, hardware)
    views = {view.view_id: view for view in program.views}
    if kernel.variant == "dsv4_compressed_state_cache":
        return _v4_finish_roofline(kernel, hardware, views)
    tokens, = views["positions"].shape
    reads = _bound_tensor_bytes(views["positions"]) + _bound_tensor_bytes(views["slots"])
    if kernel.variant == "dsv4_compressor_state_cache":
        width = views["ape"].shape[-1]
        # Positions and slots can repeat across requests. Without their
        # values only one phase of the APE and one output slot are proved.
        bound = "ape_phase_count" in kernel.attributes
        phases = kernel.attributes["ape_phase_count"] if bound else 1
        slots = kernel.attributes["distinct_state_slots"] if bound else 1
        reads += _bound_tensor_bytes(views["projection"]) + phases * 4 * width
        writes = slots * 8 * width
        flops, special = tokens * width, 0
    else:
        # Source writes the fresh padded Q, including positive-zero heads.
        # Position and slot values are unbound. Q and KV share the trig
        # table. A packed cache slot contains the explicit scale padding byte.
        heads = views["query"].shape[1]
        reads += _bound_tensor_bytes(views["query"]) + _bound_tensor_bytes(views["kv"]) + 256
        writes = _bound_tensor_bytes(views["query_live"]) + 584
        if "query_pad" in views:
            writes += _bound_tensor_bytes(views["query_pad"])
        flops = tokens * (heads * (3 * 512 + 1) + 192 * (heads + 1) + 448 + 7)
        special = tokens * heads
    demand = build_forward_demand(0, 0, True, {"compute_fma": flops, "compute_sfu": special})
    return gpu_cache_scope_roofline(kernel, hardware, demand, reads, writes)


def _sm90_c4_resident_ctas(kernel, hardware, *, registers, shared_bytes):
    # vLLM 0.30 H200 NSYS records for KC_V4ATTN_COMPRESSOR_C4_B128_Q1_CTX65536
    # and KC_V4ATTN_COMPRESSOR_C4_B1_Q16384_CTX0 agree on both specializations.
    threads = kernel.launch.block_size
    warp = hardware.parallel_width
    warps = threads // warp
    reg_unit = hardware.register_allocation_unit_per_warp
    allocated = -(-(registers * warp) // reg_unit) * reg_unit
    bound = min(hardware.max_blocks_per_unit, hardware.max_threads_per_unit // threads,
                hardware.max_warps_per_unit // warps, hardware.max_regs_per_unit // (warps * allocated))
    return min(bound, hardware.max_smem_per_unit_bytes // shared_bytes) if shared_bytes else bound


def _partial_state_save_input(kernel, hardware):
    # SavePartialStatesKernel writes both strided projection halves. The KV
    # copy and score+APE are independent once the signed slot guard passes.
    # For the retained 8192-byte C4 specialization, SM90 SASS has two
    # LDG.E.128 per warp for KV, score and APE and two STG.E.128 per
    # warp for each output half. That specialization has no CTA barrier.
    source = _target_cache_source_demands(kernel, hardware)
    objects = dsv4_partial_state_tensor_objects(kernel)
    rows = kernel.shape["seq_len"]
    width = objects["projection_shape"][1] // 2
    payload = 4 * width
    retained_c4_sass = width == 1024
    # The other two compiler specializations have the same source-level
    # position remainder, but no corresponding register or SASS evidence.
    phase = ("position_phase", "warp_issue", 6 * 4) if retained_c4_sass else ("position_phase", "compute_alu", 1)
    steps = (("slot", "read", 8), ("kv", "read", payload), ("save_kv", "write", payload),
             ("position", "read", 8),
             # SHF, LEA.HI, LOP3, IADD3.X, IADD3, LOP3 in the retained
             # signed INT64 remainder sequence, issued by all four warps.
             phase, ("score_and_ape", "read", 2 * payload),
             ("adjust_score", "compute_fma", width), ("save_score", "write", payload))
    # Addressing APE depends on position. The four LDG.E.128 bursts for
    # score and APE can be outstanding together. KV stores need to have
    # issued before this path in SASS, but no global completion fence.
    dependencies = {"position": (("slot",), ("save_kv",))}
    if source["read_bytes"] != rows * (3 * payload + 16) or source["write_bytes"] != 2 * rows * payload:
        raise ValueError("Partial-state save requires the all-valid caller's split FP32 projection and state rows")
    # Exact phase counts can bind repeated APE rows. Otherwise C4 main
    # keeps its four-phase cold-fetch bound. The two narrower specializations
    # project a cold read per valid token until positions are supplied.
    phases = (min(4, rows) if retained_c4_sass else
        kernel.attributes["ape_phase_count"] if "ape_phase_count" in kernel.attributes else rows)
    dram_reads = rows * (2 * payload + 16) + phases * payload
    if retained_c4_sass:
        resident = _sm90_c4_resident_ctas(kernel, hardware, registers=26, shared_bytes=0)
        scope = "four_warp_SM90_save_partial_states_1024_FP32_columns_all_valid_source_slots"
    else:
        resident = 1
        scope = "four_warp_save_partial_states_source_one_CTA_progress_compiler_occupancy_and_remainder_lowering_unbound"
    return _cta_stream_model(kernel, hardware, ((rows, steps),), (
        scope, "all_L2_APE_reads_preserved_distinct_phases_reused_only_if_bound_or_C4_main",
        "slot_guard_then_KV_copy_and_position_APE_score_branches",
        "runtime_page_divide_address_issue_invalid_slot_and_issued_sector_detail_partial"),
        compulsory_read_bytes=dram_reads, resident_ctas=resident, stage_dependencies=dependencies)


def _c4_main_finish_input(kernel, hardware):
    """SM90 SparseAttnCompressNormRopeStoreC4Kernel, two warps per token."""
    source = _target_cache_source_demands(kernel, hardware)
    states = source["states"]
    # The validated memory program retains only the first (4-row) and
    # steady (8-row) window classes. Recover counts without constructing
    # a metadata list or an arithmetic report for every boundary.
    short = (8 * states - source["rows"]) // 4
    guard = (("slot_position_destination", "read", 24),)
    skipped = kernel.launch.grid_size - states
    retire = ("cta_exit", "warp_issue", 2)
    programs = [(skipped, (*guard, retire))] if skipped else []
    for window, count in ((4, short), (8, states - short)):
        if count == 0:
            continue
        # Eight page IDs are published by the first eight threads even when
        # the first window lacks its four preceding rows. Every live row
        # reads 512 FP32 keys and scores. The retained SM90 SASS has four
        # LDG.E.128 per row, interleaved with that row's 16 MUFU.EX2.
        steps = list(guard)
        steps.extend((("request", "read", 4), ("pages", "read", 4 * window),
            ("publish_pages", "smem", 8 * 4), ("pages_barrier", "warp_issue", 2),
            ("page_broadcast", "smem", 2 * 4 * window)))
        for row in range(window):
            # Each warp owns 8 FP32 values per lane. A warp-wide max on each
            # register feeds the two rescaling factors and both accumulators.
            steps.extend(((f"keys_scores_{row}", "read", 4096),
                (f"max_{row}", "warp_issue", 16),
                (f"exp_arguments_{row}", "compute_fma", 4 * 512),
                (f"scale_pair_{row}", "compute_sfu", 2 * 512),
                (f"update_sum_product_{row}", "compute_fma", 5 * 512)))
        # Eight MUFU.RCP per participating warp implement the fast path
        # of the eight lane-owned ratios. Exceptional division is unbound.
        steps.extend((("pooled_reciprocal", "compute_sfu", 512),
                      ("divide_and_sumsq", "compute_fma", 3 * 512)))
        for level in range(5):
            steps.extend(((f"rms_shuffle_{level}", "warp_issue", 2), (f"rms_sum_{level}", "compute_fma", 64)))
        steps.extend((("publish_partial_sums", "smem", 8), ("rms_barrier", "warp_issue", 2),
            ("read_partials", "smem", 8), ("reduce_mean_eps", "compute_fma", 4),
            ("rrms", "compute_sfu", 1), ("publish_rrms", "smem", 4),
            ("rrms_barrier", "warp_issue", 2), ("warp_rrms_broadcast", "smem", 8),
            ("gamma", "read", 1024), ("normalize", "compute_fma", 2 * 512),
            ("rotary_table", "read", 256), ("rotate", "compute_fma", 192),
            ("bf16_rotary_pairs", "warp_issue", 4), ("rotary_output", "write", 128),
            # Seven eight-lane groups quantize 64 values each. Their two
            # warps execute the explicit packed BF16 conversion + shl/and.
            ("bf16_roundtrip", "warp_issue", 2 * 4 * 3),
            ("pair_and_local_absmax", "warp_issue", 2 * 8)))
        for level in range(3):
            steps.extend(((f"absmax_shuffle_{level}", "warp_issue", 2),
                          (f"absmax_{level}", "warp_issue", 2)))
        steps.extend((("scale_divide", "compute_fma", 56), ("scale_clamp", "warp_issue", 2),
            ("ue8m0_bits", "compute_alu", 5 * 56), ("rescale", "compute_fma", 448),
            ("clamp_and_pack", "warp_issue", 2 * (2 * 8 + 4)), ("fp8_payload_scales", "write", 456), retire))
        programs.append((count, steps))
    # Retained H200 SM90 C4 sparse/main launch records on short and long
    # grids both report 56 regs/thread and 44 bytes requested dynamic shared memory.
    # Charge allocation per warp. Independent CTAs can issue during a
    # preceding CTA's global-memory round trip up to the resident limit.
    resident = _sm90_c4_resident_ctas(kernel, hardware, registers=56, shared_bytes=44)
    inp, traffic = _cta_stream_model(kernel, hardware, programs, (
        "C4_main_CuTeDSL_two_warps_eight_columns_per_lane_live_boundary_classes",
        "three_CTA_barriers_preserve_shared_handoffs_64_thread_barrier_latency_unmeasured",
        "cyclic_scheduling_within_CTA_classes_actual_SM_mapping_and_issue_overlap_unmeasured",
        "source_payload_cold_traffic_page_and_gamma_residency_unmeasured",
        "source_PTX_and_named_warp_operations_partial_SASS_and_division_lowering_unbound"), resident_ctas=resident)
    if traffic != source["read_bytes"] + source["write_bytes"]:
        raise ValueError("C4 CTA classes must conserve source page, metadata, window and store bytes")
    return inp, traffic


def _c128_compress_input(kernel, hardware):
    """Eight CTA column slices per token, each pooling 128 source rows."""
    source = _target_cache_source_demands(kernel, hardware)
    active = 8 * source["states"]
    skipped = kernel.launch.grid_size - active
    guard = (("slot_position_request", "read", 20),)
    programs = [(skipped, guard)] if skipped else []
    if active:
        # 16 block-8 page IDs and two 128x64 FP32 selections per column
        # slice. Eight lane-local partitions merge max, sum and product.
        cells = 128 * 64
        steps = (*guard, ("page_indices", "read", 16*4), ("scores", "read", 4*cells),
            ("local_max", "warp_issue", cells//32), ("score_log2_argument", "compute_fma", 2*cells),
            ("weights", "compute_sfu", cells), ("weight_sum", "compute_fma", cells),
            ("values", "read", 4*cells), ("weighted_values", "compute_fma", 2*cells),
            ("merge_max", "warp_issue", 24*64//32), ("merge_argument", "compute_fma", 16*64),
            ("merge_scale", "compute_sfu", 8*64), ("rescale_and_reduce", "compute_fma", (16+48)*64),
            ("normalized_pool", "compute_fma", 64), ("scratch", "write", 64*4))
        programs.append((active, steps))
    inp, traffic = _cta_stream_model(kernel, hardware, programs, (
        "eight_CTA_column_slices_per_token_read_128_by_64_score_value_windows_on_completed_boundaries",
        "source_metadata_per_CTA_unique_at_DRAM_cold_data_and_analytical_CTA_assignment",
        "warpgroup_handoffs_and_load_overlap_unbound"), compulsory_read_bytes=source["read_bytes"])
    if traffic != source["read_bytes"] + source["write_bytes"]:
        raise ValueError("C128 compress CTA output must match its shared FP32 scratch")
    floor = _dsv4_c128_compress_dependency_floor_ns(kernel, hardware)
    if floor is not None:
        inp = replace(inp, execution_time_floor_ns=floor, limitations=inp.limitations + (
            "c128_compress_two_stage_score_value_dependency_from_ncu_non_duration_evidence",))
    return inp, traffic


def _c128_store_stages():
    """SparseAttnNormRopeStoreKernel assigns two FP32 components per thread."""
    stages = [("compressed_scratch", "read", 2048), ("square_and_pair_sum", "compute_fma", 768)]
    # 256 pair sums, then five warp and three cross-warp reduction steps.
    for level in range(8):
        stages.append((f"sum_level_{level}", "compute_fma", 256))
    stages.extend((("mean_epsilon", "compute_fma", 512), ("rrms", "compute_sfu", 256),
        ("gamma", "read", 1024), ("normalize_gamma", "compute_fma", 1024),
        ("trig", "read", 256), ("rotate", "compute_fma", 192), ("rope_output", "write", 128),
        ("local_absmax", "warp_issue", 7 * 3)))
    # Each of seven warps owns one group of 64 BF16-rounded values.
    for level in range(5):
        stages.append((f"exchange_and_max_{level}", "warp_issue", 2 * 7))
    stages.extend((("raw_scale", "compute_fma", 7 * 32), ("scale_floor", "warp_issue", 7),
        ("ue8m0_bits", "compute_alu", 5 * 7 * 32), ("rescale", "compute_fma", 448),
        ("packed_cache_values", "write", 448), ("packed_scales_and_pad", "write", 8)))
    return stages


def _c4_index_finish_stages(window):
    """Triton one-warp columnwise softmax, pooled key RMSNorm and FP8 insert."""
    width = 128
    live = window * width
    stages = [("request", "read", 4), ("page_indices", "read", 4 * window),
        ("scores", "read", 4 * live), ("column_maximum", "warp_issue", (window - 1) * width // 32),
        ("subtract_maximum", "compute_fma", live), ("exponentials", "compute_sfu", live),
        ("column_sum", "compute_fma", live - width), ("normalize_weights", "compute_fma", live),
        ("values", "read", 4 * live), ("weighted_values", "compute_fma", 2 * live - width),
        ("cache_slot", "read", 8), ("trig", "read", 256)]
    # The pooled FP32 row stays live in registers through normalization.
    # Subsequent one-warp gamma/RMS, rotary, absmax and FP8/scale stages
    # match the existing normalized index store.
    for name, service, amount, _ in _v41_store_stages(True)[4:]:
        role = {"memory:global_read": "read", "memory:global_write": "write",
                "compute:compute_fma": "compute_fma", "compute:compute_sfu": "compute_sfu",
                "compute:warp_issue": "warp_issue"}[service]
        stages.append((name, role, amount))
    return stages


def _compressed_boundary_finish_input(kernel, hardware):
    source = _target_cache_source_demands(kernel, hardware)
    states = source["states"]
    index = kernel.launch.algorithm == "vllm_dsv4_c4_indexer_norm_rope_store_triton"
    guard = (("slots_and_position", "read", 16 if index else 24),)
    skipped = kernel.launch.grid_size - states
    programs = [(skipped, guard)] if skipped else []
    if index:
        first_windows = (8 * states - source["rows"]) // 4
        for window, count in ((4, first_windows), (8, states - first_windows)):
            if count:
                programs.append((count, (*guard, *_c4_index_finish_stages(window))))
    elif states:
        programs.append((states, (*guard, *_c128_store_stages())))
    inp, traffic = _cta_stream_model(kernel, hardware, programs, (
        "source_boundary_CTA_guard_rms_rotary_and_typed_packed_cache_writes",
        "one_resident_CTA_per_projected_lane_cold_payload_compiler_conversions_and_shared_reduction_latency_unbound"))
    if traffic != source["read_bytes"] + source["write_bytes"]:
        raise ValueError("Compressed cache finish CTA stream must conserve its source read and write bytes")
    return inp, traffic


def _paged_kv_unique_bytes(kernel, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import _implicit_tile_work, paged_kv_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import logical_paged_kv_update_bytes

    # Only the validated logical payload, index and store counts are structural.
    # Resolve the current slot footprint and memory service at each invocation.
    payload, slots, writes = _implicit_tile_work(
        kernel, hardware, paged_kv_memory_access_program, logical_paged_kv_update_bytes)
    # Without slot values all writes may target the same row in each cache.
    distinct = kernel.attributes["distinct_cache_slots"] if "distinct_cache_slots" in kernel.attributes else 1
    live = kernel.attributes["valid_token_count"] if "valid_token_count" in kernel.attributes else kernel.shape["seq_len"]
    return payload + slots, (writes // live) * distinct if live else 0


def paged_kv_requires_cache_scope(kernel):
    return ("roofline_memory_scope" in kernel.attributes
        or kernel.launch is not None and kernel.launch.algorithm == "vllm_nhd_bf16_row_cache_copy")


def paged_kv_compulsory_hbm_bytes(kernel, hardware):
    return gpu_cache_scope_dram_bytes(kernel, hardware, *_paged_kv_unique_bytes(kernel, hardware))


def has_nhd_row_copy_schedule(kernel, hardware):
    """vLLM cache_kernels.cu assigns one dense K/V row to a thread block."""
    width = kernel.shape["num_kv_heads"] * kernel.shape["head_dim"]
    attrs = kernel.attributes
    return (hardware.kernel_memory_model == "gpu_mshr" and kernel.dtype == "bf16"
        and kernel.launch.grid == (kernel.shape["seq_len"], 1, 1)
        and kernel.launch.block == (min(512, width), 1, 1)
        and attrs["slot_mapping_all_valid"] and attrs["cache_head_layout"] == "nhd"
        and attrs["kv_cache_dtype"] == "auto" and attrs["cache_storage_matches_input"])


def _nhd_row_copy_input(kernel, hardware):
    if not has_nhd_row_copy_schedule(kernel, hardware):
        raise NotImplementedError("vLLM NHD row copy requires one BF16 dense row per CTA and valid INT64 slots")
    tokens = kernel.shape["seq_len"]
    row_bytes = kernel.shape["num_kv_heads"] * kernel.shape["head_dim"] * kernel.shape["dtype_bytes"]
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import paged_kv_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import logical_paged_kv_update_bytes
    payload, slots, writes = logical_paged_kv_update_bytes(paged_kv_memory_access_program(kernel, hardware))
    if (payload, slots, writes) != (2 * tokens * row_bytes, 8 * tokens, 2 * tokens * row_bytes):
        raise ValueError("NHD CTA copies must conserve the source K, V and INT64 slot bytes")
    # The broadcast slot selects both destinations. In the 'auto' storage
    # branch the two aligned copies do not read either scale. Each CTA's
    # dependency chain is distinct, sharing the device-wide memory ports.
    return _cta_stream_model(kernel, hardware, ((tokens, (
        ("slot", "read", 8), ("K", "read", row_bytes), ("K_cache", "write", row_bytes),
        ("V", "read", row_bytes), ("V_cache", "write", row_bytes))),),
        ("vllm_NHD_matching_storage_one_CTA_per_token_distinct_K_and_V_copies",
         "source_payload_only_slot_broadcast_transactions_and_native_CTAs_per_SM_unobserved"),
        disjoint_single_pass=("distinct_cache_slots" in kernel.attributes
                              and kernel.attributes["distinct_cache_slots"] == tokens))


def has_warp_quantized_append(kernel, hardware):
    """Each warp quantizes 32 lanes times four BF16 keys to one E4M3 group."""
    width = kernel.shape["key_dim"]
    return (hardware.kernel_memory_model == "gpu_mshr" and hardware.parallel_width == 32
        and width % 128 == 0 and kernel.shape["scale_bytes_per_token"] == width // 128 * 4
        and kernel.launch.block == (32, 4, 1)
        and kernel.launch.grid == (kernel.shape["seq_len"], (width + 511) // 512, 1)
        and kernel.attributes["quantization"] == "fp8_e4m3_with_ue8m0_scale"
        and kernel.attributes["cache_write_semantics"] == "append")


def _warp_quantized_append_input(kernel, hardware):
    if not has_warp_quantized_append(kernel, hardware):
        raise NotImplementedError("indexed FP8 append requires four warps/CTA, BF16 groups of 128 and one FP32 scale/group")
    tokens = kernel.shape["seq_len"]
    groups = kernel.shape["key_dim"] // 128
    full, tail = divmod(groups, 4)
    programs = []
    for count, live in ((full, 4), (int(tail > 0), tail)):
        if count == 0:
            continue
        values = 128 * live
        # Five XOR max rounds across 32 lanes follow the four-value local max.
        # Use payload work for each real quant group. Slot pages, line fill,
        # BF16-to-FP8 instruction lowering and overlap of warps remain unknown.
        steps = [("slot", "read", 8), ("K", "read", 2 * values),
            ("abs_and_local_max", "warp_issue", 8 * live)]
        steps.extend((f"shuffle_and_max_{level}", "warp_issue", 2 * live) for level in range(5))
        steps.extend((("max_floor", "warp_issue", live), ("raw_scale", "compute_fma", 32 * live),
            ("log2", "compute_sfu", 32 * live), ("ceil", "warp_issue", live),
            ("exp2", "compute_sfu", 32 * live), ("scale_values", "compute_fma", values),
            ("FP8_keys", "write", values), ("FP32_scales", "write", 4 * live)))
        programs.append((tokens * count, steps))
    source = _target_cache_source_demands(kernel, hardware)
    if source["write_bytes"] != tokens * (kernel.shape["key_dim"] + groups * 4):
        raise ValueError("FP8 append source cache extent differs from its warp quantization groups")
    return _cta_stream_model(kernel, hardware, programs,
        ("source_indexer_k_quant_and_cache_warp_reduction_and_valid_slot_store",
         "CTA_classes_projected_cyclically_cache_mapping_and_instruction_issue_unobserved"),
        compulsory_read_bytes=source["legacy_unique_slot_read_price_bytes"])


def _model(kernel: KernelSpec, hardware):
    if _is_all_pad_v4_cache(kernel):
        return _target_cache_input(kernel, hardware)
    if kernel.launch is not None and kernel.launch.algorithm == "vllm_dsv4_c128_compress_block8_cutedsl":
        return _c128_compress_input(kernel, hardware)
    if kernel.launch is not None and kernel.launch.algorithm == "vllm_nhd_bf16_row_cache_copy":
        return _nhd_row_copy_input(kernel, hardware)
    if kernel.launch is not None and kernel.launch.algorithm in (
            "vllm_indexer_k_quant_and_cache", "vllm_0_30_sm90_indexer_k_quant_and_cache"):
        if has_warp_quantized_append(kernel, hardware):
            return _warp_quantized_append_input(kernel, hardware)
    if kernel.launch is not None and kernel.launch.algorithm in (
            "vllm_dsv4_c128_norm_rope_store_cutedsl", "vllm_dsv4_c4_indexer_norm_rope_store_triton"):
        return _compressed_boundary_finish_input(kernel, hardware)
    if (kernel.launch is not None and kernel.launch.algorithm == "vllm_dsv4_c4_norm_rope_store_cutedsl"
            and hardware.supports_source_contract("vllm_0_30_symbolic_v4_compressor")):
        return _c4_main_finish_input(kernel, hardware)
    if has_partial_state_save_schedule(kernel, hardware):
        return _partial_state_save_input(kernel, hardware)
    if kernel.variant == "dsv4_compressed_state_cache" and kernel.shape["compress_ratio"] in (1, 2):
        return _v41_store_input(kernel, hardware)
    if (kernel.launch is not None and kernel.launch.algorithm in ("dsv41_fused_rope_kv_insert",
            "dsv4_fused_qnorm_rope_kv_insert") and kernel.shape["cache_token_bytes"] == 584):
        return _swa_insert_input(kernel, hardware)
    if kernel.variant == "dsa_fp8_index_cache" and "fused_index_key_norm" in kernel.attributes:
        return _source_cta_class_pipeline(kernel, hardware, _k31_index_cache_programs(kernel), (
            "K3_1_H200_no_RoPE_C1_affine_FP32_layernorm_BF16_roundtrip_UE8M0_scale_FP8_insert",
            "separate_grid_y_warp_initializes_top2048_indices_to_minus_one_once_per_row",
            "H200_cache_pages_group_all_FP8_payloads_then_FP32_scales_each_scalar_as_cold_sector",
            "warp_shuffle_address_BF16_conversion_and_div_rn_lowering_not_instruction_exact"))
    if kernel.variant == "mla_kv_cache" and "mla_append_source" in kernel.attributes:
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _cta_stream_model
        source = _target_cache_source_demands(kernel, hardware)
        rows = source["tokens"]
        payload = source["write_bytes"]
        slot_bytes = source["read_bytes"] - payload
        if source["input_elements"] != 576 * rows or payload != 1152 * rows or slot_bytes != 8 * rows:
            raise ValueError("Native MLA append requires two BF16 components and one INT64 slot per row")
        # vLLM 0.11/0.27.1/0.30 concat_and_cache_mla_kernel kAuto copy.
        # K3.1 f4c96184 adds skip_scale only on the distinct quantized branch.
        # One 512-thread CTA reads its uniform slot and copies 512+64 BF16.
        # Each warp broadcasts an 8B slot from one sector. Count these L2
        # requests independently with one packed slot entry per row in DRAM.
        steps = (("valid_cache_slot", "read", 16 * 32),
            ("latent", "read", 1024), ("cached_latent", "write", 1024),
            ("key_pe", "read", 128), ("cached_key_pe", "write", 128))
        return _cta_stream_model(kernel, hardware, ((rows, steps),), (
            "vllm_bf16_live_slots_latent512_pe64_source_copy",
            "CTA_slot_broadcast_sectors_block_address_issue_and_cache_residency_unobserved"),
            compulsory_read_bytes=payload + 32 * ((slot_bytes + 31) // 32))
    if kernel.variant == "paged_kv_cache":
        return paged_kv_cache_resource_input(kernel, hardware)
    return _target_cache_input(kernel, hardware)


def _dsv4_c128_stage_fields(kernel: KernelSpec):
    if (kernel.variant != "dsv4_compressed_state_cache"
            or kernel.shape["compress_ratio"] != 128
            or kernel.attributes["finish_stage"] is not None):
        return None
    return tuple((stage, shape, dtype, {**kernel.attributes, "finish_stage": stage})
        for stage, shape, dtype in dsv4_c128_stage_operands(kernel.shape, kernel.dtype, kernel.attributes))


def _dsv4_c128_stage_kernels(kernel: KernelSpec):
    fields = _dsv4_c128_stage_fields(kernel)
    if fields is None:
        return None
    launches = dict(dsv4_c128_stage_launches(kernel.launch))
    return tuple((stage, replace(kernel, shape=shape, dtype=dtype,
        attributes=attributes, launch=launches[stage]))
        for stage, shape, dtype, attributes in fields)


def _dsv4_c128_without_launch_stage_kernels(kernel: KernelSpec):
    fields = _dsv4_c128_stage_fields(kernel)
    if fields is None:
        return None
    return tuple((stage, replace(kernel, shape=shape, dtype=dtype,
        attributes=attributes, launch=None, execution_support="unsupported",
        unsupported_reason="launch_selector_unavailable"))
        for stage, shape, dtype, attributes in fields)


class KVCacheUpdatePredictor(KernelPredictor):
    kind = KernelType.KV_CACHE

    def analytical_without_launch(self, kernel: KernelSpec, hardware):
        if ("mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "v41_cache_update_v1"):
            return self.roofline_without_launch(kernel, hardware)
        if (kernel.variant == "dsv4_qnorm_rope_kv_insert" and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "vllm_0_30_dspark_partial_context_insert_v1"):
            return replace(self.roofline_without_launch(kernel, hardware),
                bottleneck_group="analytical_partial_context_insert")
        if ("mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "dense_bf16_source_flops_bytes_v1"):
            return self.roofline_without_launch(kernel, hardware)
        return super().analytical_without_launch(kernel, hardware)

    def resource_input(self, kernel: KernelSpec, hardware):
        if (kernel.variant == "dsv4_qnorm_rope_kv_insert" and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "vllm_0_30_dspark_partial_context_insert_v1"):
            raise NotImplementedError("DSpark partial context insert native provider and physical slot services are unbound")
        return _model(kernel, hardware)

    def _forward_input(self, kernel, hardware):
        if kernel.variant == "paged_kv_cache" and kernel.launch.algorithm != "vllm_nhd_bf16_row_cache_copy":
            return forward_analytical_resource_input(kernel, hardware)[0]
        return self.resource_input(kernel, hardware)[0]

    def cann_cache_peak(self, kernel, hardware):
        return cann_cache_partition_peak(kernel, hardware)

    def cann_cache_roofline(self, kernel, hardware):
        _, volume, _, _ = cann_cache_issued_input(kernel, hardware)
        return prediction_from_ns(roofline_ns(build_forward_demand(0, 0, True, {}), hardware, volume),
                                  "operator_roofline")

    def two_step(self, kernel: KernelSpec, hardware):
        if ("mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] in ("dense_fp16_source_flops_bytes_v1", "dense_bf16_source_flops_bytes_v1")):
            raise NotImplementedError("dense FP16 mathematical work has no native launch")
        stage_kernels = _dsv4_c128_stage_kernels(kernel)
        if stage_kernels is not None:
            formula = PerformanceFormula(hardware)
            return sum_serial_kernel_costs((stage, formula.predict_kernel(
                self.resource_input(stage_kernel, hardware)[0])) for stage, stage_kernel in stage_kernels)
        inp = _prepared_input(self._forward_input, kernel, hardware)
        return PerformanceFormula(hardware).predict_kernel(inp)

    def roofline_without_launch(self, kernel: KernelSpec, hardware):
        if ("mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "v41_cache_update_v1"):
            work = target_cache_logical_work(kernel)
            if (hardware.supports_source_contract("aggregate_gpu_source_roofline")
                    and hardware.gpu_vector_memory_only):
                return prediction_from_ns(1e9 * (work["read_bytes"] + work["write_bytes"])
                    / hardware.resource_by_role("dram").capacity, "operator_roofline")
            demand = {role: 0 for role in ("compute_tensor", "compute_vector", "compute_reduction",
                "compute_fma", "compute_sfu", "compute_alu")}
            demand.update(work["demand"])
            return prediction_from_ns(roofline_ns(demand, hardware,
                work["read_bytes"] + work["write_bytes"]), "operator_roofline")
        if (kernel.variant == "dsv4_qnorm_rope_kv_insert" and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "vllm_0_30_dspark_partial_context_insert_v1"):
            work = target_cache_logical_work(kernel)
            demand = {role: 0 for role in ("compute_tensor", "compute_vector", "compute_reduction",
                "compute_fma", "compute_sfu", "compute_alu")}
            demand.update(work["demand"])
            return prediction_from_ns(roofline_ns(demand, hardware,
                work["read_bytes"] + work["write_bytes"]), "operator_roofline")
        stage_kernels = _dsv4_c128_without_launch_stage_kernels(kernel)
        if stage_kernels is not None:
            return prediction_from_ns(1e9 * sum(self.roofline_without_launch(
                stage_kernel, hardware).t_total_s for _, stage_kernel in stage_kernels), "operator_roofline")
        mla_append = (kernel.variant == "mla_kv_cache" and "mathematical_program" in kernel.attributes
            and kernel.attributes["mathematical_program"] in (
                "bf16_mla_cache_append_v1", "vllm_0_30_fp8_ds_mla_append_v1"))
        if mla_append or has_cache_source_roofline(hardware, kernel.variant):
            work = target_cache_logical_work(kernel)
            if mla_append and "quantization" in kernel.attributes:
                source = _target_cache_source_demands(kernel, hardware)
                if any(work[key] != source[key] for key in ("read_bytes", "write_bytes")):
                    raise ValueError("Packed MLA append must conserve the split BF16 inputs and packed cache writes")
            if hardware.gpu_vector_memory_only:
                return prediction_from_ns(1e9 * (work["read_bytes"] + work["write_bytes"])
                    / hardware.resource_by_role("dram").capacity, "operator_roofline")
            missing = tuple(role for role, amount in work["demand"].items()
                if amount > 0 and role not in hardware._role_map and role not in hardware.unpriced_vector_roles)
            if missing:
                raise NotImplementedError(f"{hardware.hardware_id} {kernel.variant}: source Roofline requires {missing}")
            demand = {role: 0 for role in ("compute_tensor", "compute_vector", "compute_reduction",
                "compute_fma", "compute_sfu", "compute_alu")}
            demand.update(work["demand"])
            return prediction_from_ns(roofline_ns(demand, hardware,
                work["read_bytes"] + work["write_bytes"]), "operator_roofline")
        if ("mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] in ("dense_fp16_source_flops_bytes_v1", "dense_bf16_source_flops_bytes_v1")):
            work = {"fp16": dense_fp16_source_logical_work, "bf16": dense_bf16_source_logical_work}[kernel.dtype](kernel)
            return prediction_from_ns(roofline_ns(work["demand"], hardware, work["logical_bytes"]), "operator_roofline")
        return super().roofline_without_launch(kernel, hardware)

    def operator_roofline(self, kernel: KernelSpec, hardware):
        if hardware.kernel_memory_model == "pim_bank" and kernel.variant == "paged_kv_cache":
            return pim_vector_roofline(kernel, hardware)
        if kernel.variant == "paged_kv_cache" and hardware.kernel_memory_model == "gpu_mshr":
            if hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is not None:
                return gpu_cache_scope_roofline(kernel, hardware, build_forward_demand(0, 0, True, {}),
                    *_paged_kv_unique_bytes(kernel, hardware))
            if paged_kv_requires_cache_scope(kernel):
                compulsory = paged_kv_compulsory_hbm_bytes(kernel, hardware)
                if compulsory == 0:
                    raise NotImplementedError("paged KV has no compulsory HBM traffic or directional L2 peaks")
                bound = roofline_ns(build_forward_demand(0, 0, True, {}), hardware, compulsory)
                return replace(prediction_from_ns(bound, "operator_roofline"),
                    t_per_resource={"compulsory_hbm_floor": bound * 1e-9})
        if kernel.launch is not None and kernel.launch.algorithm == "dsv41_fused_rope_kv_insert":
            rows, heads, padded = (kernel.shape[k] for k in ("seq_len", "num_query_heads", "padded_query_heads"))
            attrs = kernel.attributes
            positions = attrs["distinct_rope_positions"] if "distinct_rope_positions" in attrs else 1
            slots = attrs["distinct_cache_slots"] if "distinct_cache_slots" in attrs else 1
            # GPT-J RoPE uses 6 FP32 operations per pair. The 448 NoPE
            # values need 7 scales; the BF16 RoPE tail needs none.
            useful = {"compute_fma": rows * (32 * 6 * (heads + 1) + 448 + 2 * 7),
                      "compute_sfu": rows * 2 * 7}
            reads = rows * (1024 * (heads + 1) + 16) + 256 * positions
            writes = rows * padded * 1024 + 584 * slots
            return gpu_cache_scope_roofline(kernel, hardware, build_forward_demand(0, 0, True, useful), reads, writes)
        if (kernel.variant == "dsv4_compressed_state_cache" and kernel.shape["compress_ratio"] in (1, 2)
                and hardware.supports_source_contract("h200_partial_source_programs")):
            return _v41_store_roofline(kernel, hardware)
        stage_kernels = _dsv4_c128_stage_kernels(kernel)
        if stage_kernels is not None:
            return prediction_from_ns(1e9 * sum(self.operator_roofline(
                stage_kernel, hardware).t_total_s for _, stage_kernel in stage_kernels), "operator_roofline")
        if (is_native_v4_cache_launch(kernel.variant, kernel.shape, kernel.launch)
                and hardware.supports_source_contract("vllm_0_30_symbolic_v4_compressor")):
            return _native_v4_cache_roofline(kernel, hardware)
        inp, compulsory = self.resource_input(kernel, hardware)
        if "mla_append_source" in kernel.attributes:
            # Valid and disjoint slots. K and PE are separate BF16 inputs,
            # joined into one 576-value cache row. One INT64 slot per token.
            tokens = kernel.shape["seq_len"]
            payload = kernel.shape["element_count"] * kernel.shape["dtype_bytes"]
            return gpu_cache_scope_roofline(kernel, hardware, inp.demand_per_resource,
                payload + 8 * tokens, payload)
        if "fused_index_key_norm" in kernel.attributes:
            read, write = _k31_index_cache_bytes(kernel)
            return gpu_cache_scope_roofline(kernel, hardware, inp.demand_per_resource, read, write)
        return prediction_from_ns(
            roofline_ns(inp.demand_per_resource, hardware, compulsory),
            "operator_roofline",
        )
