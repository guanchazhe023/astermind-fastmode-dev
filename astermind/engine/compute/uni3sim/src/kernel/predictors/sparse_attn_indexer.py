"""Source-work analytical prediction for the DSA indexer pipeline."""

import math
from dataclasses import dataclass

from astermind.engine.compute.uni3sim.src.kernel.formula import PerformanceFormula
from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.uni3sim.src.kernel.kernel_base import KernelPredictor, _COMPUTE_MODEL
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import (
    KernelType, KernelSpec, KernelCost, graph_replayed_launch,
    v41_prefill_chunks, v41_prefill_rows, v41_prefill_skip_gather,
)
from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import stage_peak
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import (
    build_aggregate_gpu_input,
    build_forward_demand,
    causal_attention_pairs,
    gpu_cache_scope_roofline,
    gpu_source_launch_timing,
    prediction_from_ns,
    roofline_ns,
    source_stage_lru_memory_ns,
    sum_serial_kernel_costs,
)


def _indexer_arithmetic(pairs, heads, dim):
    return {"qk_dot_flops": 2 * pairs * heads * dim, "relu_comparisons": pairs * heads,
        "head_weight_multiplications": pairs * heads, "head_sum_additions": pairs * (heads - 1),
        "key_scale_multiplications": pairs, "topk_selection_comparisons": None}


def _indexer_demand(tensor=0, scalar=0):
    return {"compute_tensor": tensor, "compute_vector": 0, "compute_fma": scalar,
        "compute_alu": 0, "compute_reduction": 0, "compute_sfu": 0}


def _indexer_operand(role, dtype, count, access):
    width = {"fp8": 1, "uint8": 1, "fp32": 4, "int32": 4, "int64": 8}[dtype]
    return {"role": role, "dtype": dtype, "elements": count, "bytes": width * count, "access": access}


def _v41_candidate_stages(kernel, queries, lengths, width):
    """vLLM 0.30 candidate_blocks.py operand roles between logits and row top-k."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import v41_candidate_coverage, v41_candidate_kept_scores
    attrs = kernel.attributes
    capacity = attrs["candidate_output_columns"]
    # Prefill packs request ranges and reads both starts and ends. Decode starts at zero.
    prefill = kernel.variant == "dsv4_indexer_prefill"
    rows = sum(queries)
    blocks = math.ceil(width / 8)
    output_count = rows * capacity
    keep_limit = min(blocks, capacity)
    active_scores, live_blocks, marked = v41_candidate_coverage(
        queries, lengths, kernel.shape["compress_ratio"], capacity)
    operand = _indexer_operand
    if attrs["candidate_mode"] == "write":
        block_scores, selected = rows * blocks, rows * keep_limit
        return (
            {"stage": "candidate_block_max", "demand": _indexer_demand(), "operands": [
                operand("row_context_lengths", "int32", rows * math.ceil(blocks / 128), "read"),
                *([operand("row_starts", "int32", rows * math.ceil(blocks / 128), "read")] if prefill else []),
                operand("active_scores", "fp32", active_scores, "read"),
                operand("block_scores", "fp32", block_scores, "write")]},
            {"stage": "candidate_block_topk", "demand": _indexer_demand(), "operands": [
                operand("block_scores", "fp32", block_scores, "read"),
                operand("selected_scores", "fp32", selected, "write"),
                operand("selected_block_indices", "int64", selected, "write")]},
            {"stage": "candidate_store", "demand": _indexer_demand(), "operands": [
                operand("selected_scores", "fp32", selected, "read"),
                operand("selected_block_indices", "int64", selected, "read"),
                operand("candidate_block_ids", "int32", output_count, "write")]},
        )
    kept_scores = v41_candidate_kept_scores(active_scores, live_blocks, marked)
    flag_tiles = rows * math.ceil(width / 1024)
    return (
        {"stage": "candidate_flags", "demand": _indexer_demand(), "operands": [
            operand("candidate_block_ids", "int32", output_count, "read"),
            *([operand("row_starts", "int32", rows, "read")] if prefill else []),
            operand("candidate_flags_clear", "uint8", rows * (blocks + 1), "write"),
            operand("candidate_flags_mark", "uint8", marked, "write")]},
        {"stage": "candidate_mask", "demand": _indexer_demand(), "operands": [
            operand("row_context_lengths", "int32", flag_tiles, "read"),
            *([operand("row_starts", "int32", flag_tiles, "read")] if prefill else []),
            operand("candidate_flags", "uint8", active_scores + flag_tiles, "read"),
            operand("suppressed_logits", "fp32", rows * width - kept_scores, "write")]},
    )


def sparse_indexer_roofline_work(kernel: KernelSpec):
    """Useful CP1 weighted FP8 scores and the operator's public tensor boundary.

    Each row owns its causal query and sees a prefix of completed index keys.
    Page identities across requests are unknown, so their longest context is
    the guaranteed distinct key count. A V4.1 split publishes active FP32
    logits; only the separate selector consumes this external tensor.
    """
    attrs, shape = kernel.attributes, kernel.shape
    compressed = kernel.variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode")
    if (kernel.kind is not KernelType.SPARSE_ATTN_INDEXER or attrs["context_parallel_size"] != 1
            or not compressed and (kernel.variant not in ("dsa_indexer_decode", "dsa_indexer_prefill", "dsa_indexer_mixed")
                or attrs["mathematical_program"] is None)):
        raise ValueError("indexer Roofline needs the CP1 weighted-ReLU score contract")
    ratio = shape["compress_ratio"] if compressed else 1
    heads, dim, capacity = shape["num_query_heads"], shape["head_dim"], attrs["topk_capacity"]
    def prefix_pairs(end):
        # Sum floor(i / ratio) for i in [1, end], including a partial
        # final compression group. The same expression at ratio 1 is
        # the ordinary triangular causal attention pair count.
        groups, remainder = divmod(end, ratio)
        return ratio * groups * (groups - 1) // 2 + groups * (remainder + 1)

    rows = active_rows = pairs = shortcut_pairs = excess = metadata = 0
    last_shortcut = (capacity + 1) * ratio - 1
    for q, kv, phase in zip(attrs["q_lens"], attrs["kv_lens"], attrs["request_phases"], strict=True):
        before = kv - q
        rows += q
        active_rows += max(0, kv - max(before, ratio - 1))
        pairs += prefix_pairs(kv) - prefix_pairs(before)
        shortcut_pairs += prefix_pairs(min(kv, last_shortcut)) - prefix_pairs(min(before, last_shortcut))
        # Excess above top-k on long rows is another compressed triangle.
        excess += prefix_pairs(max(0, kv - capacity * ratio)) - prefix_pairs(max(0, before - capacity * ratio))
        metadata += (8 if phase == "prefill" else 4) * q
    selected = pairs - excess
    selective_pairs = pairs - shortcut_pairs
    unique_keys = max(attrs["kv_lens"]) // ratio
    stage = attrs["v41_indexer_stage"] if "v41_indexer_stage" in attrs else None
    score = stage != "row_topk"
    arithmetic = _indexer_arithmetic(pairs if score else 0, heads, dim)
    demand = _indexer_demand(arithmetic["qk_dot_flops"], arithmetic["head_weight_multiplications"]
        + arithmetic["head_sum_additions"] + arithmetic["key_scale_multiplications"])
    reads = metadata if pairs else 0
    if score:
        reads += (active_rows * heads + unique_keys) * (dim + 4)
    if stage == "score_inputs_and_logits":
        writes = 4 * pairs
    else:
        # Full unsplit outputs define the sentinel tail. When the caller
        # already filled it, only the live selected IDs must change.
        upstream_clear = stage == "row_topk" or not compressed and attrs["skip_topk_buffer_clear"]
        writes = 4 * (selected if upstream_clear else rows * capacity)
        if stage == "row_topk":
            # The source's trivial row writes the natural IDs directly.
            reads += 4 * selective_pairs
    return {"demand": demand, "active_pairs": pairs, "scored_pairs": pairs if score else 0,
        "guaranteed_distinct_key_rows": unique_keys if score else 0,
        "unique_read_bytes_lower_bound": reads, "unique_write_bytes_lower_bound": writes}


def _has_indexer_cache_roofline(kernel, hardware):
    attrs = kernel.attributes
    v4 = kernel.variant in ("dsv4_indexer_decode", "dsv4_indexer_prefill")
    dsa = kernel.variant in ("dsa_indexer_decode", "dsa_indexer_prefill", "dsa_indexer_mixed")
    eligible = ((v4 or dsa and attrs["mathematical_program"] is not None)
        and attrs["context_parallel_size"] == 1 and hardware.kernel_memory_model == "gpu_mshr"
        and hardware.supports_source_contract("multistage_attention_indexer_unbound_source_math")
        and hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is not None)
    if not eligible and "roofline_memory_scope" in attrs:
        raise NotImplementedError("explicit indexer cache scope requires CP1 FP8 score geometry and directional L2 peaks")
    return eligible


def _indexer_cache_roofline(kernel, hardware):
    work = sparse_indexer_roofline_work(kernel)
    return gpu_cache_scope_roofline(kernel, hardware, work["demand"], work["unique_read_bytes_lower_bound"],
        work["unique_write_bytes_lower_bound"], tensor_role="compute_tensor_fp8")


def _prefill_gather_work(counts, dim):
    """CP1 request groups partition K; later query slices skip its gather."""
    copied_rows = sum(counts)
    gather = {"copied_rows_per_request": counts, "total_copied_rows": copied_rows,
        "packed_cache_row_bytes": dim + 4, "query_subchunks_repeat_gather": False,
        "values_dtype": "fp8", "scale_backing_dtype": "uint8", "scale_bytes_per_row": 4,
        "scale_consumer_view_dtype": "fp32", "scale_consumer_view_allocates": False,
        "grouping_and_peak_live_rows": None, "workspace_allocation_extent": None,
        "metadata_reads_and_integer_address_work_complete": False,
        "source_order": ["paged_cache_copy", "scores_read_contiguous_values_and_scale_view"],
        "actual_provider_bound": False}
    stage = {"stage": "prefill_gather", "demand": _indexer_demand(), "operands": [
        _indexer_operand("packed_indexer_cache_role_uses", "uint8", copied_rows * (dim + 4), "read"),
        _indexer_operand("gathered_keys", "fp8", copied_rows * dim, "write"),
        _indexer_operand("gathered_scale_bytes", "uint8", copied_rows * 4, "write")]}
    return gather, stage


def _prefill_selection_work(shortcuts, score_values, rows):
    """sampler.cu's unsplit topKPerRowJob reads no logits for rowLen<=K."""
    return {"source": "vllm_0_30_top_k_per_row_prefill",
        "shortcut_rows_per_request": shortcuts, "nontrivial_rows": rows - sum(shortcuts),
        "shortcut_score_read_values": 0, "nontrivial_useful_score_values": score_values,
        "shortcut_indices": "0..rowLen-1 followed by -1 to topk_capacity; not score-sorted",
        "shortcut_ignores_score_values_nan_and_ties": True,
        "row_bound_dtype": "int32", "row_bound_elements": 2 * rows,
        "refinement_passes_and_scratch": ({"passes": 0, "global_scratch_elements": 0,
            "declared_shared_storage_accessed": False} if score_values == 0 else None),
        "compiler_integer_instruction_cost_priced": False, "actual_provider_bound": False}


def dsa_indexer_logical_work(kernel: KernelSpec):
    """Uncompressed CP1 decode/forced-MQA useful score and selection payload.

    The declared mathematical program requires distinct valid causal top-k
    cardinality; it does not derive IDs or population from finite logits.
    Norm/RoPE owns the clear in V32's skip_topk_buffer_clear=True call.
    Score materialization precedes selection, which has no log2(K) proxy.
    This is not complete selector service, backing extent or actual traffic.
    """
    if (kernel.kind is not KernelType.SPARSE_ATTN_INDEXER or kernel.variant not in (
            "dsa_indexer_decode", "dsa_indexer_prefill", "dsa_indexer_mixed")
            or kernel.attributes["mathematical_program"] not in (
                "dsa_weighted_relu_topk_v1", "dsa_weighted_relu_force_mqa_v1", "dsa_weighted_relu_dense_mha_v1", "dsa_weighted_relu_specdecode_v1")):
        raise ValueError("DSA mathematical work requires its explicit weighted-ReLU source program")
    lengths, queries = kernel.attributes["kv_lens"], kernel.attributes["q_lens"]
    rows, capacity = sum(queries), kernel.attributes["topk_capacity"]
    pairs = causal_attention_pairs(queries, lengths)
    heads, dim = kernel.shape["num_query_heads"], kernel.shape["head_dim"]
    arithmetic = _indexer_arithmetic(pairs, heads, dim)
    selected = causal_attention_pairs(queries, lengths, capacity=capacity)
    operand, demand = _indexer_operand, _indexer_demand
    prefill = [(q, kv) for q, kv, phase in zip(queries, lengths, kernel.attributes["request_phases"], strict=True)
        if phase == "prefill"]
    prefill_rows = sum(q for q, _ in prefill)
    selection_pairs, selection, gather, gather_stage = pairs, None, None, None
    sentinel_elements = 0
    if prefill:
        # Each request owns one K group. Query subchunks only slice Q and
        # reuse that group; its unique data-copy payload needs no budget.
        gather, gather_stage = _prefill_gather_work([kv for _, kv in prefill], dim)
        shortcuts = [max(0, min(q, capacity - kv + q)) for q, kv in prefill]
        skipped_pairs = sum(short * (2 * (kv - q + 1) + short - 1) // 2
            for (q, kv), short in zip(prefill, shortcuts, strict=True))
        prefill_pairs = causal_attention_pairs(tuple(q for q, _ in prefill), tuple(kv for _, kv in prefill))
        selection_pairs -= skipped_pairs
        selection = _prefill_selection_work(shortcuts, prefill_pairs - skipped_pairs, prefill_rows)
        selected_prefill = causal_attention_pairs(tuple(q for q, _ in prefill),
            tuple(kv for _, kv in prefill), capacity=capacity)
        sentinel_elements = prefill_rows * capacity - selected_prefill
        if prefill_rows == rows and selection_pairs == 0:
            arithmetic["topk_selection_comparisons"] = 0
    stages = []
    if not kernel.attributes["skip_topk_buffer_clear"]:
        stages.append({"stage": "topk_clear", "demand": demand(), "operands": [
            operand("topk_indices", "int32", rows * capacity, "write")]})
    if gather_stage is not None:
        stages.append(gather_stage)
    score_metadata = ([operand("score_row_starts_and_ends", "int32", 2 * prefill_rows, "read")]
        if prefill_rows else [])
    if rows > prefill_rows:
        score_metadata.append(operand("score_effective_context_lengths", "int32", rows - prefill_rows, "read"))
    select_metadata = ([operand("row_starts_and_ends", "int32", 2 * prefill_rows, "read")]
        if prefill_rows else [])
    select_padding = ([operand("prefill_sentinel_padding", "int32", sentinel_elements, "write")]
        if sentinel_elements else [])
    stages.extend((
        {"stage": "scores", "demand": demand(arithmetic["qk_dot_flops"],
            arithmetic["head_weight_multiplications"] + arithmetic["head_sum_additions"]
            + arithmetic["key_scale_multiplications"]), "operands": [
                operand("prepared_q", "fp8", rows * heads * dim, "read"),
                operand("key_role_uses", "fp8", pairs * dim, "read"),
                operand("key_scale_role_uses", "fp32", pairs, "read"),
                operand("folded_weights", "fp32", rows * heads, "read"),
                *score_metadata,
                operand("active_scores", "fp32", pairs, "write")]},
        {"stage": "select_useful_payload", "demand": demand(), "operands": [
            *select_metadata,
            operand("active_scores", "fp32", selection_pairs, "read"),
            *select_padding,
            operand("selected_indices", "int32", selected, "write")]},
    ))
    for stage in stages:
        stage["read_write_bytes"] = {access: sum(op["bytes"] for op in stage["operands"] if op["access"] == access)
            for access in ("read", "write")}
    return {"active_pairs": pairs, "arithmetic": arithmetic, "stages": stages,
        "prefill_gather_chunks_bound": False if "prefill" in kernel.attributes["request_phases"] else None,
        "prefill_gather": gather, "prefill_selection": selection,
        "prefill_gather_materialization_bytes": (None if gather_stage is None else
            sum(gather_stage["read_write_bytes"].values())),
        "selection_cardinality": "declared_causal_topk_not_observed",
        "topk_clear_owned_by_caller": kernel.attributes["skip_topk_buffer_clear"],
        "logical_bytes": sum(sum(stage["read_write_bytes"].values()) for stage in stages),
        "remaining_source_services": ("selector_comparison_refinement_and_scratch_unbound",
            "prefill_chunk_partition_and_full_workspace_unbound",
            "score_backing_and_inactive_cells_unbound", "block_table_and_schedule_metadata_unbound",
            "logical_role_uses_not_observed_physical_traffic", "actual_provider_and_launch_unbound")}


def dsv4_indexer_logical_work(kernel: KernelSpec):
    """Useful mathematical/typed stages, not an implemented top-k schedule.

    vLLM 0.30 tests/kernels/test_deepseek_v4_cpu_kernels.py's independent
    _reference_paged_mqa_logits specifies ReLU(dot)*weight, sum(heads), then
    KV scale. Its CUDA attention references specify the same useful weighted
    ReLU sum, with scale prepared separately. No finite-precision/provider
    equivalence is asserted. sparse_attn_indexer.py clears the INT32 top-k
    output before computing/consuming FP32 scores. The source dispatch has
    cooperative/persistent/per-row and optional backends, not log2(K) rounds.
    CP1 prefill gather payload is known independently of query subchunking.
    Gather metadata, workspace extent, scratch and value-dependent selection
    services remain explicit gaps outside this useful byte baseline.
    """
    if kernel.kind is not KernelType.SPARSE_ATTN_INDEXER or kernel.variant not in (
            "dsv4_indexer_prefill", "dsv4_indexer_decode"):
        raise ValueError("V4 indexer work requires its sparse indexer contract")
    h, d, ratio = (kernel.shape[name] for name in ("num_query_heads", "head_dim", "compress_ratio"))
    q_lens, kv_lens = kernel.attributes["q_lens"], kernel.attributes["kv_lens"]
    row_ends = [[(kv - q + offset + 1) // ratio for offset in range(q)]
                for q, kv in zip(q_lens, kv_lens, strict=True)]
    pairs, rows = sum(sum(ends) for ends in row_ends), sum(q_lens)
    capacity = kernel.attributes["topk_capacity"]
    cp = kernel.attributes["context_parallel_size"]
    empty_prefill = (kernel.variant == "dsv4_indexer_prefill" and cp == 1
        and all(length // ratio == 0 for length in kv_lens))
    arithmetic = _indexer_arithmetic(pairs, h, d)
    selection = None
    selection_pairs = pairs
    if kernel.variant == "dsv4_indexer_prefill" and cp == 1:
        # sampler.cu's unsplit topKPerRowJob returns natural indices and -1
        # for rowLen<=topK without loading logits, including NaNs and ties.
        shortcuts = [sum(end <= capacity for end in ends) for ends in row_ends]
        selection_pairs = sum(end for ends in row_ends for end in ends if end > capacity)
        if selection_pairs == 0:
            arithmetic["topk_selection_comparisons"] = 0
        selection = _prefill_selection_work(shortcuts, selection_pairs, rows)

    demand, operand = _indexer_demand, _indexer_operand
    stages = [
        {"stage": "topk_clear", "demand": demand(), "operands": [
            operand("topk_indices", "int32", rows * capacity, "write")]},
        {"stage": "scores", "demand": demand(arithmetic["qk_dot_flops"],
            arithmetic["head_weight_multiplications"] + arithmetic["head_sum_additions"] + arithmetic["key_scale_multiplications"]),
         "operands": [operand("prepared_q", "fp8", rows * h * d, "read"),
            operand("key_role_uses", "fp8", pairs * d, "read"),
            operand("key_scale_role_uses", "fp32", pairs, "read"),
            operand("folded_weights", "fp32", rows * h, "read"),
            operand("active_scores", "fp32", pairs, "write")]},
        {"stage": "select", "demand": demand(), "operands": [
            operand("active_scores", "fp32", selection_pairs, "read"),
            operand("topk_indices", "int32", rows * capacity, "write")]},
    ]
    if empty_prefill:
        # sparse_attn_indexer.py clears the full output slice first, then
        # each zero-context query chunk fills its own slice again. No score
        # kernel, selector, Q/weights read or row-bound read occurs in CP1.
        stages = [{"stage": stage, "demand": demand(), "operands": [
            operand("topk_indices", "int32", rows * capacity, "write")]}
            for stage in ("topk_clear", "empty_prefill_topk_fill")]
        selection = {"source": "vllm_0_30_empty_prefill_group", "selector_invoked": False,
            "rows": rows, "refinement_passes_and_scratch": {"passes": 0, "global_scratch_elements": 0},
            "actual_provider_bound": False}
    if selection is not None and not empty_prefill:
        stages[-1]["operands"].insert(0, operand("row_starts_and_ends", "int32", 2 * rows, "read"))
    score_metadata = None
    if cp == 1 and kernel.variant == "dsv4_indexer_prefill" and all(kv // ratio > 0 for kv in kv_lens):
        score_metadata = {"role": "score_row_starts_and_ends", "dtype": "int32", "elements": 2 * rows,
            "bytes": 8 * rows, "scope": "unique score-input payload over all query subchunks; separate from selector reads"}
    elif cp == 1 and kernel.variant == "dsv4_indexer_decode" and all(q == 1 for q in q_lens):
        score_metadata = {"role": "score_effective_context_lengths", "dtype": "int32", "elements": rows,
            "bytes": 4 * rows, "scope": "one effective context length per unpadded single-token query; not block tables or schedule metadata"}
    if score_metadata is not None:
        stages[1]["operands"].append(operand(score_metadata["role"], "int32", score_metadata["elements"], "read"))
    prefill = kernel.variant == "dsv4_indexer_prefill"
    own_rectangles = sum(q * (kv // ratio) for q, kv in zip(q_lens, kv_lens, strict=True))
    full_rectangle = rows * sum(kv // ratio for kv in kv_lens)
    score_materialization = {
        "dtype": "fp32", "element_bytes": 4, "clean_logits": False,
        "producer": "fp8_fp4_mqa_logits" if prefill else "fp8_fp4_paged_mqa_logits",
        "consumer": "top_k_per_row_prefill" if prefill else "get_indexer_topk(topk_backend)",
        "consumer_uses_same_tensor": True, "score_cast_or_copy_before_selection": False,
        "shape_rule": "[chunk_query_rows, chunk_total_compressed_context_rows]" if prefill else "[batch * next_n, runtime_indexer_max_model_len]",
        "query_subchunks_keep_group_context_extent": True if prefill else None,
        "total_semantic_output_elements": own_rectangles if prefill and cp == 1 and len(q_lens) == 1 else None,
        "total_semantic_output_element_bounds": {"lower": own_rectangles, "upper": full_rectangle} if prefill and cp == 1 else None,
        "runtime_indexer_max_model_len": None, "selected_chunk_partition": None,
        "physical_strides_and_backing_bytes": None, "inactive_cell_store_count": None,
        "unfilled_cell_cleanup_requested": False, "allocation_elements_counted_as_traffic": False,
        "actual_allocator_binding_verified": False,
        "scope": "wrapper logical tensor shape/FP32 handoff; inactive stores, physical backing, lifetime overlap and provider remain unbound"}
    if empty_prefill:
        score_materialization = {**score_materialization, "producer": "q_slice.new_empty",
            "consumer": None, "consumer_uses_same_tensor": False,
            "total_semantic_output_elements": 0, "payload_allocation_bytes": 0,
            "scope": "empty FP32 [query_rows,0] descriptor; no score/selector and no payload allocation"}
    gather = None
    sliced = "v41_prefill_chunk" in kernel.attributes
    if sliced:
        elements = rows * kernel.attributes["v41_logits_width"]
        score_materialization.update(total_semantic_output_elements=elements,
            total_semantic_output_element_bounds={"lower": elements, "upper": elements})
    if (kernel.variant == "dsv4_indexer_prefill" and cp == 1 and not empty_prefill
            and not (sliced and v41_prefill_skip_gather(kernel.shape, kernel.attributes))):
        # _split_indexer_prefill_chunks partitions request groups; query
        # subchunks retain their group and set skip_kv_gather=True. Every
        # request's complete compressed context is copied exactly once,
        # independently of the unknown logits/query chunk budget.
        counts = [length // ratio for length in kv_lens]
        if sliced and len(counts) == 1:
            counts = [kernel.attributes["v41_logits_width"]]
        gather, gather_stage = _prefill_gather_work(counts, d)
        stages.insert(1, gather_stage)
    chunks = None
    if "v41_prefill_max_model_len" in kernel.attributes:
        chunks = v41_prefill_chunks(q_lens, kv_lens, ratio, kernel.attributes["v41_prefill_max_model_len"])
        areas = [(end - first) * width for first, end, width, _ in chunks]
        score_materialization.update(selected_chunk_partition=chunks,
            total_semantic_output_elements=sum(areas), peak_chunk_payload_bytes=4 * max(areas))
    if "candidate_mode" in kernel.attributes and not empty_prefill:
        # Scores and gather above count only active pairs and unique request
        # payloads. Candidate blocks and flags also span inactive packed columns.
        if chunks is None:
            stages[-1:-1] = _v41_candidate_stages(kernel, q_lens, kv_lens, kernel.attributes["candidate_width"])
        else:
            for first, end, width, _ in chunks:
                if not width:
                    continue
                # A query subchunk retains its group's score pitch, but only
                # owns the visible rows up to each request's local end.
                queries, lengths = v41_prefill_rows(q_lens, kv_lens, first, end)
                stages[-1:-1] = _v41_candidate_stages(kernel, queries, lengths, width)
    if "v41_indexer_stage" in kernel.attributes:
        if empty_prefill:
            raise ValueError("empty V4.1 prefill only submits sentinel fills")
        roles = ({"prefill_gather", "scores"} if kernel.attributes["v41_indexer_stage"] == "score_inputs_and_logits"
            else {"select"})
        stages = [stage for stage in stages if stage["stage"] in roles]
    aggregate = demand()
    for stage in stages:
        for role, value in stage["demand"].items():
            aggregate[role] += value
        stage["read_write_bytes"] = {
            access: sum(value["bytes"] for value in stage["operands"] if value["access"] == access)
            for access in ("read", "write")}
    read_write = {access: sum(stage["read_write_bytes"][access] for stage in stages) for access in ("read", "write")}
    return {"compressed_row_ends": row_ends, "active_pairs": pairs, "arithmetic": arithmetic,
            "stages": stages, "demand": aggregate, "read_write_bytes": read_write,
            "prefill_gather": gather,
            "prefill_selection": selection,
            "score_metadata": score_metadata,
            "score_materialization": score_materialization,
            "logical_bytes": sum(read_write.values()),
            "source_semantics": {"score_dtype": "fp32", "index_dtype": "int32", "sentinel": -1,
                "clear_and_selection_write_same_buffer": True, "q_scale_folded_into_weights": True,
                "context_parallel_size": cp,
                "key_scale_is_positive_quantization_scale": True,
                "relu_and_integer_selection_instruction_cost_priced": False,
                "selected_topk_backend": None, "actual_provider_bound": False,
                "finite_precision_equivalence_asserted": False},
            "remaining_source_services": (["workspace_entry_capacity_and_native_fill_launch"] if empty_prefill else
                (["prefill_paged_to_contiguous_gather_and_chunk_reloads"]
                                          if kernel.variant == "dsv4_indexer_prefill" and cp is None else []) + [
                "score_rectangular_allocation_stride_padding_and_inactive_rows",
                "metadata_page_tables_and_schedule_buffers"] + (
                    [] if selection is not None and selection_pairs == 0 else
                    ["selection_backend_value_dependent_refinement_and_scratch"]) + (
                    ["candidate_aten_topk_provider_rereads_and_scratch", "candidate_mask_assumes_finite_scores_and_shared_row_bounds"]
                    if "candidate_mode" in kernel.attributes else [])),
            "scope": "serial useful mathematical FLOPs/role-use bytes; not full indexer source/native acceptance or a hardware latency bound"}


def _dsa_decode_selection_actions(visible_rows, topk, stride, cluster):
    actions = {name: 0 for name in ("histogram_atomic_updates", "scatter_bin_comparisons",
        "threshold_prefix_values", "refinement_histogram_scatter_actions",
        "refinement_prefix_values", "scatter_output_atomic_updates")}
    routes = {"trivial": 0, "single_cta_histogram": 0,
        "cluster_fused": 0, "cluster_streaming_two_pass": 0}
    score_reads = tie_values = 0
    per_block = -(-stride // cluster)
    fused_capacity = (2 if cluster == 8 else 3) * 16384
    # Each causal query row of a request runs the selector over its own
    # visible score range (cooperative_topk.cu is invoked per logits row);
    # a multi-row verify window therefore expands selection work by row.
    for visible in visible_rows:
        if visible <= topk:
            routes["trivial"] += 1
            continue
        score_reads += visible
        actions["histogram_atomic_updates"] += visible
        actions["scatter_bin_comparisons"] += visible
        actions["threshold_prefix_values"] += 4096 if visible <= 16384 else 1024
        actions["refinement_histogram_scatter_actions"] += 8 * topk
        actions["refinement_prefix_values"] += 4 * 256
        actions["scatter_output_atomic_updates"] += 2 * topk
        if visible <= 16384:
            routes["single_cta_histogram"] += 1
        else:
            # cooperative_topk.cuh uses a full hist4096::kMaxTies
            # workspace for TopK <= kBlockSize (both constants are 1024).
            tie_values += max(1024, topk)
            if per_block <= fused_capacity:
                routes["cluster_fused"] += 1
            else:
                routes["cluster_streaming_two_pass"] += 1
                score_reads += visible
    return actions, routes, score_reads, tie_values


def _dsa_filtered_selection_actions(visible_rows, topk):
    """FilteredTopK source actions from persistent_topk.cuh/topk_histogram_4096.cuh.

    One CTA per row. Routes follow the source exactly: trivial fill for
    rowLen<=topk; the register-resident histogram_4096 single-pass path for
    rowLen<=32768; otherwise the coarse 8-bit histogram plus up to four
    8-bit refinement rounds over a shared-memory candidate set capped at
    16K entries. Counts are capacity bounds on source loops; shared-memory
    traffic is reported separately because the kernel services it from
    dynamic/static smem, not DRAM.
    """
    actions = {name: 0 for name in ("trivial_fill_output_writes",
        "histogram_atomic_updates", "threshold_prefix_values",
        "scatter_bin_comparisons", "refinement_score_values",
        "refinement_histogram_scatter_actions", "scatter_output_atomic_updates")}
    routes = {"trivial": 0, "filtered_short_histogram": 0, "filtered_long_refined": 0}
    score_reads = tie_values = smem_traffic = 0
    for visible in visible_rows:
        if visible <= topk:
            routes["trivial"] += 1
            actions["trivial_fill_output_writes"] += topk
            continue
        if visible <= 32768:
            # histogram_4096_topk: one RF-resident pass (load, histogram,
            # threshold scan, scatter, bounded tie sort over tie_buffer).
            routes["filtered_short_histogram"] += 1
            score_reads += visible
            actions["histogram_atomic_updates"] += visible
            actions["threshold_prefix_values"] += 4096
            actions["scatter_bin_comparisons"] += visible
            actions["scatter_output_atomic_updates"] += 2 * topk
            ties = topk  # capacity bound: min(num_equal, TopK)
            tie_values += ties
            actions["refinement_histogram_scatter_actions"] += 8 * ties
            smem_traffic += (4 * visible                      # histogram updates
                + 4 * 4096                                 # threshold scan
                + 4 * visible                              # scatter bin compares
                + 8 * 2 * ties)                            # tie buffer rw bound
        else:
            # Coarse pass + filter pass (two full score reads), then up to
            # four refinement rounds over <=16K shared candidates.
            routes["filtered_long_refined"] += 1
            candidates = min(visible - topk, 16384)
            score_reads += visible                    # coarse histogram pass
            score_reads += visible                    # filter pass
            score_reads += 4 * candidates             # refinement score[idx]
            actions["histogram_atomic_updates"] += visible
            actions["scatter_bin_comparisons"] += visible
            actions["threshold_prefix_values"] += 2560   # 8x256 cumsum + 512 scan
            actions["refinement_score_values"] += 4 * candidates
            actions["refinement_histogram_scatter_actions"] += 8 * candidates
            actions["scatter_output_atomic_updates"] += 2 * topk
            tie_values += candidates
            smem_traffic += (4 * visible               # coarse histogram updates
                + 4 * 2048                            # cumsum read/write traffic
                + 4 * visible                         # filter pass compares
                + 4 * 8 * candidates)                 # refinement buffer rw bound
    return actions, routes, score_reads, tie_values, smem_traffic


def _sm90_logits_worker_tiles(program, workers):
    """Persistent DeepGEMM SM90 FP8 logits, with four math WGs per CTA.

    The nonpaged kernel assigns Q tiles cyclically. Paged next_n=1 partitions
    the flattened 256-key splits across SMs, placing the remainder on the
    last SMs. Even the last partial split executes all four m64 WGMMA groups
    (paged out-of-range inputs select page zero). Latencies outside the SM
    pipeline remain subject to the caller's cache/memory envelope.
    """
    mode, heads, queries, contexts = program
    if mode == "prefill":
        block_q = 128 // heads
        rows, = queries
        kv, = contexts
        tiles = -(-rows // block_q)
        counts = [0] * min(tiles, workers)
        query_loads = [0] * len(counts)
        for tile in range(tiles):
            sm = tile % workers
            end = kv - rows + min((tile + 1) * block_q, rows)
            counts[sm] += -(-end // 256)
            query_loads[sm] += 1
    else:
        if mode != "decode" or any(q != 1 for q in queries):
            raise ValueError("paged SM90 logits pipeline requires next_n=1")
        block_q = 1
        splits = [-(-kv // 256) for kv in contexts]
        total = sum(splits)
        common, extra = divmod(total, workers)
        counts = [common] * (workers - extra) + [common + 1] * extra
        counts = [count for count in counts if count]
        # A worker reloads Q and weights once at each local request boundary.
        query_loads = []
        req = 0
        request_end = splits[0]
        start = 0
        for count in counts:
            end = start + count
            first = req
            while request_end < end:
                req += 1
                request_end += splits[req]
            query_loads.append(req - first + 1)
            if request_end == end and req + 1 < len(splits):
                req += 1
                request_end += splits[req]
            start = end
    return block_q, counts, query_loads


def _sm90_logits_panel(heads, block_q):
    """One complete 256-key tile, including its four math warpgroups."""
    lanes = 512 * block_q
    return {"compute_tensor_fp8": 2 * 256 * block_q * heads * 128,
            "compute_fma": lanes * (heads + 4),
            "warp_issue": lanes // 32 * (heads + 14)}


def _sm90_logits_peak_work(heads, block_q, active):
    """Count the persistent CTA assignment without pricing pipeline service."""
    # Each local arithmetic role repeats once per panel. Q reloads can
    # make a different CTA the busiest user of shared memory.
    panel = _sm90_logits_panel(heads, block_q)
    panels = sum(count for count, _ in active)
    shared = [(block_q * heads * loads + 256 * count) * (128 + 4) for count, loads in active]
    total = {role: panels * amount for role, amount in panel.items()}
    total["smem"] = sum(shared)
    if not active:
        return total, None
    most_panels = max(count for count, _ in active)
    busiest = {role: most_panels * amount for role, amount in panel.items()}
    busiest["smem"] = max(shared)
    return total, busiest


def sm90_mqa_logits_pipeline_ns(hardware, launch, *, heads, query_rows_per_tile,
        kv_panels_per_cta, query_loads_per_cta, displaced_kv=False):
    """Per-SM time for 256-key DeepGEMM FP8 MQA panels on SM90.

    The caller assigns actual Q/KV tiles to the persistent CTAs. The two
    counts for each active CTA describe its executed four-warpgroup KV
    panels and Q reloads independently of compression and packed layout.
    """
    block_q = query_rows_per_tile
    counts, query_loads = kv_panels_per_cta, query_loads_per_cta
    if (not hardware.supports_source_contract("multistage_attention_indexer_unbound_source_math")
            or launch.block != (640, 1, 1)
            or launch.grid[1:] != (1, 1) or not 0 < launch.grid_size <= hardware.num_compute_units
            or heads not in (32, 64) or (block_q not in (1, 128 // heads) and not (
                block_q == 2 and launch.algorithm.startswith("deepgemm_vllm_0_30_sm90_fp8_paged_mqa_logits_n")))
            or not 0 < len(counts) == len(query_loads) <= launch.grid_size
            or any(type(panels) is not int or type(queries) is not int or panels < 1 or queries < 1
                   for panels, queries in zip(counts, query_loads, strict=True))):
        raise ValueError("SM90 logits require active CTA Q/KV counts and 640 threads with 32/64 heads")
    sms_ns = hardware.num_compute_units * 1e9
    # Shared-memory landing is a local ingress bound; shared L2/HBM traffic
    # is evaluated independently and can use idle SMs' bandwidth.
    smem = sms_ns / hardware.resource_by_role("smem").capacity
    kv_landing = 256 * (128 + 4) * smem
    q_landing = block_q * heads * (128 + 4) * smem
    panel = _sm90_logits_panel(heads, block_q)
    mma = panel["compute_tensor_fp8"] * sms_ns / hardware.resource_by_role("compute_tensor_fp8").capacity
    # Per math thread and Q: H/2 multiplies, H/2-4 intra-lane adds, two
    # add-and-scale pairs and four shuffle-result adds. FMAX and shuffles
    # also issue warp instructions. Only the dependency on WGMMA is serial.
    reduce_math = panel["compute_fma"] * sms_ns / hardware.resource_by_role("compute_fma").capacity
    # H/2 fmax, H/2 weight mul/accumulate (optimistic fusion), two adds,
    # two scales, four shuffles, four adds and two stores per warp.
    epi_issue = panel["warp_issue"] * sms_ns / hardware.resource_by_role("warp_issue").capacity
    consumer = mma + max(reduce_math, epi_issue)
    # A one-panel paged worker reads its schedule, context and block table
    # before four producer warps can deliver their first KV pages and scales.
    # Query and KV transfers may overlap. Compare their combined ingress
    # bound to the measured indexed return before starting the consumer.
    if (launch.algorithm == f"deepgemm_vllm_0_30_sm90_fp8_paged_mqa_logits_n1_h{heads}_p64"
            and block_q == 1 and launch.grid == (132, 1, 1) and 32 <= len(counts) <= 64
            and max(counts) == max(query_loads) == 1):
        first_tile = hardware.paged_tma_displaced_tile_ns if displaced_kv else hardware.paged_tma_first_tile_ns
        if first_tile is None:
            raise ValueError(f"{hardware.hardware_id} paged FP8 logits require an independent four-warp TMA readiness control")
        return max(q_landing + kv_landing, first_tile) + consumer
    # The source releases each of three KV slots after WGMMA and before the
    # epilogue. For uniform panels the producer can overlap the next panel
    # with reduction/WGMMA; fill and drain survive on short CTA streams.
    return max(max(query_count * q_landing + count * kv_landing,
                   q_landing + kv_landing + consumer + (count - 1) * max(kv_landing, consumer))
               for query_count, count in zip(query_loads, counts, strict=True))


def _prefill_logits_tiles(queries, lengths, ratio, workers, block_q):
    # The metadata supplies global offsets into one concatenated compressed K
    # buffer. A query tile can span two requests. load_schedule rounds its
    # minimum start down to four and visits up to its largest exclusive end.
    starts, ends, offset = [], [], 0
    for rows, length in zip(queries, lengths, strict=True):
        starts.extend([offset] * rows)
        ends.extend(offset + (length - rows + i + 1) // ratio for i in range(rows))
        offset += length // ratio
    return _packed_logits_tiles(starts, ends, workers, block_q)


def _packed_logits_tiles(starts, ends, workers, block_q):
    counts, loads = [0] * workers, [0] * workers
    for tile, first in enumerate(range(0, len(starts), block_q)):
        start = starts[first] // 4 * 4
        panels = (max(ends[first:first + block_q]) - start + 255) // 256
        counts[tile % workers] += panels
        loads[tile % workers] += 1
    return counts, loads


def _prefill_topk_histogram_work(visible, role):
    """ALU operations and shared bytes for each serial histogram/sort phase."""
    final_capacity = 2048  # topKPerRowPrefill uses useTopK512Optimization=false
    scan = ((visible, 2048 * 4 + visible * 8), (2048, 2048 * 4), (visible, 0))
    candidates = min(final_capacity, visible)
    if role == "insertion":
        # Every i compares with every j. Lanes share the read of logit j.
        scan_bytes = 4 * candidates * ((candidates + 31) // 32)
        finish = ((candidates ** 2, scan_bytes + 4 * candidates),)
    elif role == "radix":
        finish = ((final_capacity, final_capacity * 16),) * 4
    else:
        raise ValueError("unknown unsplit prefill TopK specialization")
    # One digit if a row fits in scratch. Otherwise the unknown threshold
    # bin can require four digits or three digits followed by a final sort.
    if visible <= final_capacity:
        return (scan + finish,), 2 * visible * 4
    return (scan * 4, scan * 3 + finish), 8 * visible * 4


def _decode_topk_histogram_work(visible, topk):
    # Register load, shared histogram, scan, scatter and four tie passes.
    return ((visible, 4096 * 4 + 8 * visible), (4096, 4096 * 4), (visible, 8 * topk),
            *((2 * topk + 256, 8 * topk + 2 * 256 * 4),) * 4)


def _histogram_service(paths, alu, shared):
    return max(sum(max(ops / alu, size / shared) for ops, size in phases) for phases in paths)


def _prefill_topk_histogram_service(visible, role, alu, shared):
    paths, fetched = _prefill_topk_histogram_work(visible, role)
    return _histogram_service(paths, alu, shared), fetched


def _indexer_logits_tiles(queries, lengths, ratio, heads, workers, prefill):
    if prefill:
        block_q = 128 // heads
        counts, loads = _prefill_logits_tiles(queries, lengths, ratio, workers, block_q)
        return block_q, counts, loads
    live = tuple(length // ratio for length in lengths if length >= ratio)
    if not live:
        raise ValueError("scored decode requires a nonempty indexer context")
    return _sm90_logits_worker_tiles(("decode", heads, (1,) * len(live), live), workers)


def _short_cooperative_extent(launch, topk, visible_rows):
    """The register-resident histogram runs only on nontrivial short rows."""
    if (topk != 2048 or launch.cluster != (1, 8, 1) or launch.block != (1024, 1, 1)
            or not launch.algorithm.startswith("vllm_0_30_sm90_dsa_cooperative_topk_cs8_")):
        return 0
    return max((n for n in visible_rows if topk < n <= 16384), default=0)


def dsa_decode_selection_gap(kernel, hardware):
    """Check the prepared decode subset before invoking the stage predictor."""
    if hardware.shared_selection_primitives is not None and hardware.warp_integer_dependencies is not None:
        return None
    launch = next((call for role, call in kernel.source_launches if role == "decode_topk"), None)
    if launch is None:
        return None
    attrs = kernel.attributes
    visible = (kv - q + row + 1 for q, kv, phase in zip(
        attrs["q_lens"], attrs["kv_lens"], attrs["request_phases"], strict=True)
        if phase == "decode" for row in range(q))
    if not _short_cooperative_extent(launch, attrs["topk_capacity"], visible):
        return None
    if hardware.shared_selection_primitives is None:
        return (f"{hardware.hardware_id} short cooperative selector requires independent "
                "1024-thread CTA controls (shared_selection_primitives)")
    return f"{hardware.hardware_id} capacity-bound radix selection requires warp_integer_dependencies"


def _short_cooperative_row_floor_s(launch, topk, visible_rows, hardware, *, capacity_ties=False):
    """Mandatory SM90 rank-zero work for the register-resident 4096-bin selector."""
    visible = _short_cooperative_extent(launch, topk, visible_rows)
    if not visible:
        return 0.0
    primitive = hardware.shared_selection_primitives
    if primitive is None:
        raise ValueError(f"{hardware.hardware_id} short cooperative selector requires independent 1024-thread CTA controls")
    sms = hardware.num_compute_units
    clock = hardware.nominal_sm_freq_hz
    issue = hardware.resource_by_role("warp_issue").capacity / sms
    shared = hardware.resource_by_role("smem").capacity / sms
    local_port = hardware.resource_by_role("l1_cache").capacity / sms
    response = hardware.l2_latency_ns * 1e-9
    # Cluster rank zero loads the length before it can fetch scores. Bin
    # initialization can overlap those loads before the first histogram update.
    ingress = response + max(response + 4 * visible / local_port, 4096 * 4 / shared)
    # Each warp owns four scores per lane in a 128-element vector slab.
    # The final partial slab always starts at component zero.
    slabs, tail = divmod(visible, 128)
    score_groups = 4 * slabs + min(tail, 4)
    active_warps = min(32, math.ceil(visible / 128))
    next_groups = score_groups - active_warps
    full_vectors, remainder = divmod(visible, 4096)
    longest_warp = 4 * full_vectors + min(4, remainder)
    # From float-to-half conversion through the histogram atomic: at least
    # ten issued instructions and 41 encoded cycles per participating warp.
    # The next component is guarded by at least one additional branch.
    histogram = max((10 * score_groups + next_groups) / issue,
                    (41 * longest_warp + 5 * (longest_warp - 1)) / clock,
                    visible / 1024 * primitive["distributed_increment"] / clock)
    prefix = primitive["vector_prefix_4096"] / clock
    # Both compiled scatter variants reclassify the data and join the
    # conditional paths. Even a warp that writes no value must reach BSYNC.
    # Every retained value needs one reservation and either a direct index
    # write or a candidate write; assume winners pack into the fewest warps.
    reservation_groups = math.ceil(topk / 32)
    scatter = max((13 * score_groups + 15 * reservation_groups + 2 * next_groups) / issue,
                  (76 * longest_warp + 18 * (longest_warp - 1)) / clock,
                  topk / 1024 * primitive["ticket_and_index_store"] / clock,
                  topk * 4 / local_port)
    barriers = 2 * primitive["cta_barrier"] / clock
    coarse = ingress + histogram + prefix + scatter + barriers
    if not capacity_ties:
        return coarse

    # The GLM recipe already budgets four radix passes on a full tie buffer.
    # Rank zero runs them after coarse scatter. Each pass clears 256 bins,
    # classifies up to K candidates and performs two dependent SHFL.UP scans
    # separated by a CTA barrier. The SASS keeps both five-shuffle chains.
    dependency = hardware.warp_integer_dependencies
    if dependency is None:
        raise ValueError(f"{hardware.hardware_id} capacity-bound radix selection requires warp scan service")
    load_candidates = 8 * topk / shared
    clear_bins = 256 * 4 / shared
    update_bins = max(topk / 1024 * primitive["distributed_increment"] / clock,
                      2 * math.ceil(topk / 32) / issue)
    scans = 2 * dependency["inclusive_scan_cycles"] / clock
    classify = 2 * math.ceil(topk / 32) / issue
    # Six full-CTA barriers per radix pass plus the entry and counter-init
    # barriers. Across all passes each winning index is written only once.
    radix_barriers = (2 + 4 * 6) * primitive["cta_barrier"] / clock
    final_scatter = max(classify, topk / 1024 * primitive["ticket_and_index_store"] / clock,
                        topk * 4 / local_port)
    return (coarse + load_candidates + radix_barriers + 4 * (clear_bins + update_bins + scans)
            + 3 * classify + final_scatter)


def _row_topk_body(hardware, launch, role, topk, ends):
    if len(ends) != launch.grid[0]:
        raise ValueError("TopK launch must cover its declared score rows")
    # Candidate masking replaces suppressed scores with -inf. TopK still
    # scans the full causal range supplied by the caller.
    sms = hardware.num_compute_units
    alu = hardware.resource_by_role("compute_alu").capacity / sms
    shared = hardware.resource_by_role("smem").capacity / sms
    l2 = hardware.resource_by_role("l2_cache").capacity
    dram = hardware.resource_by_role("dram").capacity
    count = launch.grid[0]
    clustered = launch.cluster is not None
    cluster = launch.cluster[1] if clustered else 1
    # During the <=16K register-histogram route only cluster rank zero
    # computes; the other ranks are reserved until the cluster returns.
    workers = min(count, sms // cluster)
    worker_seconds = [0.] * workers
    total_read = total_write = unique_read = 0
    for row, visible in enumerate(ends):
        reads, writes = (4 if role == "decode_topk" else 8), 4 * topk
        unique = reads
        body = 0.
        if visible > topk:
            unique += 4 * visible
            if role == "decode_topk":
                # histogram_4096_topk: RF load, shared histogram updates,
                # inclusive scan, register scatter, optional four-pass tie handling.
                reads += 4 * visible
                body += _histogram_service((_decode_topk_histogram_work(visible, topk),), alu, shared)
            else:
                service, score_bytes = _prefill_topk_histogram_service(visible, role, alu, shared)
                body += service
                reads += score_bytes
        body += topk / alu
        worker_seconds[row % workers] += body
        total_read += reads
        unique_read += unique
        total_write += writes
    # The score producer or candidate stage just wrote the logits.
    memory_s = max((total_read + total_write) / l2,
        max(0, unique_read + total_write - hardware.l2_size_bytes) / dram)
    short_row = (_short_cooperative_row_floor_s(launch, topk, ends, hardware)
                 if role == "decode_topk" else 0.0)
    return max(max(worker_seconds), memory_s, short_row)


def _v41_logits_two_step(kernel, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
    attrs = kernel.attributes
    kernel.validate_v41_indexer_launches(hardware)
    launches = dict(kernel.source_launches)
    queries, lengths = attrs["q_lens"], attrs["kv_lens"]
    ratio, heads = kernel.shape["compress_ratio"], kernel.shape["num_query_heads"]
    compressed = tuple(kv // ratio for kv in lengths)
    rows = sum(queries)
    workers = launches["logits"].grid_size
    prefill = kernel.variant == "dsv4_indexer_prefill"
    block_q, counts, loads = _indexer_logits_tiles(queries, lengths, ratio, heads, workers, prefill)
    active = [(count, reloads) for count, reloads in zip(counts, loads, strict=True) if count]
    local_ns = (sm90_mqa_logits_pipeline_ns(hardware, launches["logits"], heads=heads,
        query_rows_per_tile=block_q, kv_panels_per_cta=tuple(count for count, _ in active),
        query_loads_per_cta=tuple(reloads for _, reloads in active)) if active else 0.)
    l2 = hardware.resource_by_role("l2_cache").capacity
    dram = hardware.resource_by_role("dram").capacity
    payload = sum(compressed) * 132
    groups, dispatch_s = {}, 0.
    replayed = graph_replayed_launch(kernel)
    def submit(role, body_ns):
        nonlocal dispatch_s
        dispatch, floor = gpu_source_launch_timing(launches[role], hardware, kernel.variant, replayed)
        groups[role] = max(dispatch + body_ns * 1e-9, floor)
        dispatch_s += dispatch
    if "cache_gather" in launches:
        # Each 8-lane team copies a packed 128B key and its FP32 scale.
        # Keep cache read and subsequent workspace write ordered.
        gather = launches["cache_gather"]
        share = min(workers, gather.grid_size) / workers
        gathered = attrs["v41_logits_width"] * 132
        copy_ns = 1e9 * (gathered / min(dram, share * l2) + gathered / (share * l2))
        submit("cache_gather", copy_ns + hardware.dram_latency_ns)
    panels = sum(counts)
    read = 132 * (block_q * heads * sum(loads) + 256 * panels)
    writes = block_q * 256 * panels * 4
    # Prefill slices use the same gathered K workspace. Retain the original
    # best-case cache bound for the keys visible to each score submission.
    cold_keys = max(0, payload - hardware.l2_size_bytes) if prefill else payload
    memory_ns = 1e9 * max((read + writes) / l2,
        (cold_keys + rows * heads * 132 + max(0, writes - hardware.l2_size_bytes)) / dram)
    submit("logits", max(local_ns, memory_ns))
    limits = ("vllm_030_pinned_SM90_MQA_logits_FP8_TMA_WGMMA_panel_pipeline",
        "cold_unique_input_and_best_case_intertile_cache_reuse_reference",
        "page_zero_duplicate_reads_and_partial_TMA_sectors_not_resolved",
        "prefill_gather_metadata_and_native_register_occupancy_unbound")
    diagnostics = PredictionDiagnostics({}, (), (), (), None, tuple(groups), "partial", limits)
    return KernelCost(sum(groups.values()), groups, dispatch_s, max(groups, key=groups.__getitem__), {}, diagnostics)


def _dsa_stage_body_ns(stage, hardware, launches, *, include_decode_shared):
    if launches is not None and _COMPUTE_MODEL.get() == "impl_aware_roofline":
        blocks = launches[stage["stage"]].grid_size
        block_max = None
        demand = dict(stage["demand"])
        if "sm90_logits_tiles" in stage:
            program = stage["sm90_logits_tiles"]
            block_q, counts, loads = _sm90_logits_worker_tiles(program, blocks)
            # The persistent assignment omits workers with no KV panel.
            blocks = len(counts)
            demand, block_max = _sm90_logits_peak_work(program[1], block_q, tuple(zip(counts, loads, strict=True)))
        if "shared_memory_bytes" in stage:
            demand["smem"] = sum(stage["shared_memory_bytes"].values())
        elif include_decode_shared and "shared_memory_service_bytes" in stage:
            demand["smem"] = stage["shared_memory_service_bytes"]
        traffic = stage["memory_traffic"]
        demand.update(l2_read=traffic["l2_read_bytes"], l2_write=traffic["l2_write_bytes"],
                      dram=traffic["hbm_read_bytes"] + traffic["hbm_write_bytes"])
        return stage_peak(hardware, demand, blocks=blocks, block_max=block_max).t_total_ns
    smem = hardware.resource_by_role("smem")
    if smem.capacity <= 0:
        raise ValueError("DSA selection shared-memory service requires positive capacity")
    fraction = 1.0
    if launches is not None:
        # grid_size already includes the CTAs in each cooperative cluster.
        # Even an ideal placement can use at most one SM per launched CTA.
        # Both short-circuit CTAs and idle persistent workers make this an
        # upper bound on parallelism, independent of unknown residency.
        sms = hardware.num_compute_units
        launch = launches[stage["stage"]]
        fraction = min(launch.grid_size, sms) / sms
    physical_scores = launches is not None and "sm90_logits_tiles" in stage
    # The local WGMMA pipeline owns FP8 math; the logical generic tensor
    # resource used for unbound work is a different precision.
    demand = _indexer_demand() if physical_scores else stage["demand"]
    ns = source_stage_lru_memory_ns(demand, hardware, stage["memory_traffic"],
        sm_fraction=fraction)
    if physical_scores:
        program = stage["sm90_logits_tiles"]
        block_q, counts, reloads = _sm90_logits_worker_tiles(program, launch.grid_size)
        ns = max(ns, sm90_mqa_logits_pipeline_ns(hardware, launch, heads=program[1],
            query_rows_per_tile=block_q, kv_panels_per_cta=counts, query_loads_per_cta=reloads,
            displaced_kv="displaced_kv" in stage and stage["displaced_kv"]))
    if "shared_memory_bytes" in stage:
        shared_bytes = sum(stage["shared_memory_bytes"].values())
    elif include_decode_shared and "shared_memory_service_bytes" in stage:
        shared_bytes = stage["shared_memory_service_bytes"]
    else:
        shared_bytes = 0
    if shared_bytes:
        if launches is not None and (smem.scope != "per_unit" or smem.num_units != hardware.num_compute_units):
            raise ValueError("DSA source shared-memory capacity must aggregate one port per SM")
        ns = max(ns, shared_bytes / (smem.capacity * fraction) * 1e9)
    return ns


def dsa_decode_source_stage_work(kernel: KernelSpec, hardware, *, launches=None):
    """Serial DeepGEMM/decode-TopK source work with bounded tie refinement."""
    if (kernel.kind is not KernelType.SPARSE_ATTN_INDEXER
            or kernel.variant != "dsa_indexer_decode"
            or kernel.attributes["mathematical_program"] not in ("dsa_weighted_relu_topk_v1",
                "dsa_weighted_relu_specdecode_v1")
            or kernel.attributes["source_cost_model"] != "vllm_0_30_bounded_stage_roofline_v1"
            or kernel.attributes["source_tie_refinement_policy"] != "capacity_bound"):
        raise ValueError("DSA decode source work requires its explicit bounded GLM program")
    spec_decode = kernel.attributes["mathematical_program"] == "dsa_weighted_relu_specdecode_v1"
    if spec_decode and (type(kernel.attributes["num_speculative_tokens"]) is not int
            or kernel.attributes["num_speculative_tokens"] < 1
            or type(kernel.attributes["decode_threshold"]) is not int
            or kernel.attributes["decode_threshold"] != kernel.attributes["num_speculative_tokens"] + 1):
        raise ValueError("DSA specdecode source work requires its explicit positive depth+1 threshold")
    rows = sum(kernel.attributes["q_lens"])
    heads, dim = kernel.shape["num_query_heads"], kernel.shape["head_dim"]
    topk = kernel.attributes["topk_capacity"]
    stride = -(-kernel.attributes["source_max_model_len"] // 256) * 256
    pairs = causal_attention_pairs(kernel.attributes["q_lens"], kernel.attributes["kv_lens"])
    arithmetic = _indexer_arithmetic(pairs, heads, dim)
    score_writes = (sum(-(-kv // 256) * 256 for kv in kernel.attributes["kv_lens"])
        if launches is not None else rows * stride)
    score = {"stage": "scores", "sm90_logits_tiles": ("decode", heads,
        kernel.attributes["q_lens"], kernel.attributes["kv_lens"]), "demand": _indexer_demand(
        arithmetic["qk_dot_flops"], arithmetic["head_weight_multiplications"]
        + arithmetic["head_sum_additions"] + arithmetic["key_scale_multiplications"]),
        "operands": [
            _indexer_operand("prepared_q", "fp8", rows * heads * dim, "read"),
            _indexer_operand("index_cache_values", "fp8", pairs * dim, "read"),
            _indexer_operand("index_cache_scales", "fp32", pairs, "read"),
            _indexer_operand("folded_weights", "fp32", rows * heads, "read"),
            _indexer_operand("score_effective_context_lengths", "int32", rows, "read"),
            _indexer_operand("score_backing", "fp32", score_writes, "write")]}
    if "packed_decode_cycle_weight_bytes_min" in kernel.attributes:
        # One new key per request can rewarm its final 256-key panel. The
        # indexed probe measures median worker service. Use the displaced
        # preparation only when fully historical panels are the majority.
        lengths = kernel.attributes["kv_lens"]
        historical_panels = sum((kv - 1) // 256 for kv in lengths)
        total_panels = sum((kv + 255) // 256 for kv in lengths)
        score["displaced_kv"] = (kernel.attributes["packed_decode_cycle_weight_bytes_min"] >= hardware.l2_size_bytes
            and 2 * historical_panels > total_panels)
    route = kernel.attributes["source_topk_route"]
    if not isinstance(route, dict) or route["route"] not in ("cooperative", "filtered_persistent"):
        raise ValueError("DSA decode source work requires its launch-bound TopK route facts")
    visible_rows = (length - q + offset + 1 for q, length in zip(
        kernel.attributes["q_lens"], kernel.attributes["kv_lens"], strict=True) for offset in range(q))
    if route["route"] == "cooperative":
        cluster = route["cluster"]
        visible_rows = tuple(visible_rows)
        actions, routes, score_reads, tie_values = _dsa_decode_selection_actions(visible_rows, topk, stride, cluster)
        selection_smem_bytes = 0
        workspace_traffic_bytes = 16 * tie_values
        tie_operands = (
            _indexer_operand("tie_workspace", "uint8", 8 * tie_values, "write"),
            _indexer_operand("tie_workspace", "uint8", 8 * tie_values, "read"))
        action_sources = {
            "histogram_atomic_updates": "cooperative_topk.cuh:tma_stream_pass/fused histogram; topk_histogram_4096.cuh:Phase1",
            "scatter_bin_comparisons": "cooperative_topk.cuh:fused/scatter pass; topk_histogram_4096.cuh:Phase3",
            "threshold_prefix_values": "cooperative_topk.cuh:find_threshold/DSMEM; topk_histogram_4096.cuh:Phase2",
            "refinement_histogram_scatter_actions": "topk_histogram_4096.cuh:tie_handle_large four rounds, two actions per active tie",
            "refinement_prefix_values": "topk_histogram_4096.cuh:tie_handle_large four 256-bin prefix scans",
            "scatter_output_atomic_updates": "cooperative_topk.cuh:counter_gt/counter_eq capacity-bounded output cohort"}
    else:
        cluster = None
        (actions, routes, score_reads, tie_values,
            selection_smem_bytes) = _dsa_filtered_selection_actions(visible_rows, topk)
        # FilteredTopKUnifiedKernel/histogram_4096_topk take no global
        # workspace argument and service every tie/refinement buffer from
        # static/dynamic shared memory; the caller's arena stays resident
        # but unaccessed, so it contributes zero traffic on this route.
        workspace_traffic_bytes = 0
        tie_operands = ()
        action_sources = {
            "trivial_fill_output_writes": "persistent_topk.cuh:FilteredTopKUnifiedKernel trivial length<=topk output fill",
            "histogram_atomic_updates": "persistent_topk.cuh:s_histogram_buf coarse updates; topk_histogram_4096.cuh:Phase1",
            "scatter_bin_comparisons": "persistent_topk.cuh:coarse/filter passes; topk_histogram_4096.cuh:Phase3",
            "threshold_prefix_values": "persistent_topk.cuh:run_cumsum; topk_histogram_4096.cuh:Phase2",
            "refinement_score_values": "persistent_topk.cuh:four refinement rounds over <=16K shared candidates",
            "refinement_histogram_scatter_actions": "persistent_topk.cuh:refinement rounds; topk_histogram_4096.cuh:tie_handle(_large)",
            "scatter_output_atomic_updates": "persistent_topk.cuh:s_counter/s_indices output cohort"}
    comparisons = sum(actions.values())
    selection_demand = _indexer_demand()
    selection_demand["compute_alu"] = comparisons
    select = {"stage": "select", "demand": selection_demand, "operands": [
            _indexer_operand("active_scores", "fp32", score_reads, "read"),
            _indexer_operand("topk_context_lengths", "int32", rows, "read"),
            *tie_operands,
            _indexer_operand("selected_indices", "int32", rows * topk, "write")]}
    if selection_smem_bytes:
        # FilteredTopK services histogram/refinement traffic from shared
        # memory (static + 128 KiB dynamic), not L2/DRAM. The helper returns
        # one total service byte figure; price it once against the smem
        # capacity, never as a read+write pair.
        select["shared_memory_service_bytes"] = selection_smem_bytes
    stages = (score, select)
    for stage in stages:
        stage["read_write_bytes"] = {access: sum(op["bytes"] for op in stage["operands"]
            if op["access"] == access) for access in ("read", "write")}
    arithmetic["topk_selection_comparisons"] = comparisons
    from astermind.engine.compute.uni3sim.src.kernel.memory_sparse_indexer import dsa_indexer_lru_traffic
    memory = dsa_indexer_lru_traffic(kernel, stages, hardware, physical_logits=launches is not None)
    stage_ns = [_dsa_stage_body_ns(stage, hardware, launches, include_decode_shared=True) for stage in stages]
    short_select_s = 0.0
    if launches is not None and route["route"] == "cooperative" and _COMPUTE_MODEL.get() == "two_step":
        short_select_s = _short_cooperative_row_floor_s(
            launches["select"], topk, visible_rows, hardware, capacity_ties=True)
        stage_ns[1] = max(stage_ns[1], 1e9 * short_select_s)
    return {"stages": stages, "predicted_stage_ns": tuple(stage_ns), "predicted_ns": sum(stage_ns),
        "memory": memory,
        "arithmetic": arithmetic, "active_pairs": pairs,
        "score_stride": stride, "score_backing_bytes": 4 * rows * stride,
        "index_cache_read_bytes": pairs * (dim + 4), "topk_routes": routes,
        "selection_actions": actions,
        "selection_action_sources": action_sources,
        "selection_tie_values_capacity_bound": tie_values,
        "selection_workspace_allocated_bytes": 1024 * 1024,
        "selection_workspace_traffic_bytes": workspace_traffic_bytes,
        "selection_shared_memory_service_bytes": selection_smem_bytes,
        "analytical_live_capacity_bytes": 4 * rows * stride + 1024 * 1024 + 4 * rows * topk,
        "capacity_scope": "per-layer score backing, fixed TopK arena and selected-index output; not allocator peak",
        "source_topk_cluster_size": cluster,
        "source_topk_route": route,
        "limitations": ("serial_source_stage_LRU_envelope_not_native_pipeline_overlap",
            *memory["limitations"],
            "L2_write_bandwidth_projected_from_shared_read_port",
            "single_unloaded_response_chain_per_stage_not_serial_request_AMAT",
            "capacity_bound_tie_refinement_not_observed_score_values",
            *(("short_rank_zero_four_radix_passes_full_tie_capacity",) if short_select_s else ()),
            "logical_role_traffic_with_full_score_backing_not_measured_dram",
            "compiler_instruction_issue_and_launch_latency_not_replayed")}


def dsa_prefill_source_stage_work(kernel: KernelSpec, hardware, *, launches=None):
    """Chunked prefill gather/logits/TopK plus the optional native decode suffix."""
    if (kernel.kind is not KernelType.SPARSE_ATTN_INDEXER
            or kernel.variant not in ("dsa_indexer_prefill", "dsa_indexer_mixed")
            or kernel.attributes["mathematical_program"] not in (
                "dsa_weighted_relu_force_mqa_v1", "dsa_weighted_relu_dense_mha_v1")
            or kernel.attributes["source_cost_model"] != "vllm_0_30_bounded_stage_roofline_v1"
            or kernel.attributes["source_tie_refinement_policy"] != "capacity_bound"
            or kernel.attributes["source_chunk_policy"] != "one_request_per_chunk_analytical"):
        raise ValueError("DSA prefill source work requires its explicit bounded chunk program")
    from dataclasses import replace
    q_lens, kv_lens = kernel.attributes["q_lens"], kernel.attributes["kv_lens"]
    phases = kernel.attributes["request_phases"]
    rows = sum(q_lens)
    decode_rows = sum(q for q, phase in zip(q_lens, phases, strict=True) if phase == "decode")
    heads, dim = kernel.shape["num_query_heads"], kernel.shape["head_dim"]
    topk = kernel.attributes["topk_capacity"]
    stages = []
    active_pairs = score_backing = index_reads = comparisons = tie_traffic = 0
    selection_actions = {name: 0 for name in ("histogram_atomic_updates", "scatter_bin_comparisons",
        "threshold_prefix_values", "insertion_sort_comparisons", "radix_sort_actions")}
    routes = {"trivial": 0, "insertion": 0, "radix": 0}
    cursor = decode_rows
    for chunk_index, chunk in enumerate(kernel.attributes["source_prefill_chunks"]):
        start, end, kv = (chunk[field] for field in ("token_start", "token_end", "kv_rows"))
        if start != cursor or not start < end <= rows or kv <= 0:
            raise ValueError("DSA source chunks must partition the actual prefill suffix")
        cursor = end
        q = end - start
        pairs = causal_attention_pairs((q,), (kv,))
        active_pairs += pairs
        arithmetic = _indexer_arithmetic(pairs, heads, dim)
        if not chunk["skip_kv_gather"]:
            _, gather = _prefill_gather_work((kv,), dim)
            gather["stage"] = f"prefill_{chunk_index}_cache_gather"
            gather["read_write_bytes"] = {access: sum(op["bytes"] for op in gather["operands"]
                if op["access"] == access) for access in ("read", "write")}
            stages.append(gather)
            index_reads += sum(gather["read_write_bytes"].values())
        block_q = 128 // heads
        padded_rows = -(-q // block_q) * block_q
        stride = -(-(kv + 256) // 256) * 256
        query_tiles = padded_rows // block_q
        cache_role_rows = kv * query_tiles
        score_writes = padded_rows * stride
        if launches is not None:
            panel_ends = tuple(-(-(kv - q + min(tile_end, q)) // 256) * 256
                for tile_end in range(block_q, padded_rows + 1, block_q))
            cache_role_rows = sum(min(kv, end) for end in panel_ends)
            score_writes = block_q * sum(panel_ends)
        index_reads += cache_role_rows * (dim + 4)
        score_backing += 4 * padded_rows * stride
        stages.append({"stage": f"prefill_{chunk_index}_scores",
            "sm90_logits_tiles": ("prefill", heads, (q,), (kv,)), "demand": _indexer_demand(
            arithmetic["qk_dot_flops"], arithmetic["head_weight_multiplications"]
            + arithmetic["head_sum_additions"] + arithmetic["key_scale_multiplications"]),
            "operands": [
                _indexer_operand("prepared_q", "fp8", q * heads * dim, "read"),
                _indexer_operand("index_cache_values", "fp8", cache_role_rows * dim, "read"),
                _indexer_operand("index_cache_scales", "fp32", cache_role_rows, "read"),
                _indexer_operand("folded_weights", "fp32", q * heads, "read"),
                _indexer_operand("score_row_starts_and_ends", "int32", 2 * q, "read"),
                _indexer_operand("score_backing", "fp32", score_writes, "write")]})
        first_select = f"prefill_{chunk_index}_select"
        selection = [(first_select, q)]
        if launches is not None:
            selection = [(first_select, launches[first_select].grid[0])]
            radix_select = first_select + "_radix"
            if radix_select in launches:
                selection.append((radix_select, launches[radix_select].grid[0]))
        begin = 0
        for stage_name, selected_rows in selection:
            end_row = begin + selected_rows
            # Visible keys on row i are kv - q + i + 1. Only rows
            # exceeding topk scan scores; their visible lengths form a
            # contiguous arithmetic progression within this submission.
            first = min(end_row, max(begin, topk - kv + q))
            active = end_row - first
            visible_sum = active * (2 * (kv - q) + first + end_row + 1) // 2
            score_reads = 8 * visible_sum
            if launches is None:
                # sampler.cu restarts the 12288-row threshold at each chunk.
                insertion = max(0, min(end_row, 12288) - first)
            else:
                insertion = active if stage_name == first_select else 0
            radix = active - insertion
            routes["trivial"] += selected_rows - active
            routes["insertion"] += insertion
            routes["radix"] += radix
            insertion_work, radix_work = insertion * topk * topk, radix * 4 * topk
            selection_actions["histogram_atomic_updates"] += 4 * visible_sum
            selection_actions["scatter_bin_comparisons"] += 4 * visible_sum
            selection_actions["threshold_prefix_values"] += 4 * 2048 * active
            selection_actions["insertion_sort_comparisons"] += insertion_work
            selection_actions["radix_sort_actions"] += radix_work
            chunk_comparisons = 8 * visible_sum + 4 * 2048 * active + insertion_work + radix_work
            comparisons += chunk_comparisons
            demand = _indexer_demand()
            demand["compute_alu"] = chunk_comparisons
            shared_scratch_bytes = 16 * topk * active
            select_stage = {"stage": stage_name, "demand": demand,
                "chunk_selection_rows": (begin, end_row),
                "operands": [
                    _indexer_operand("active_scores", "fp32", score_reads, "read"),
                    _indexer_operand("row_starts_and_ends", "int32", 2 * selected_rows, "read"),
                    _indexer_operand("selected_indices", "int32", selected_rows * topk, "write")],
                # Sort/insertion scratch is a shared-memory service (DSMEM on
                # Hopper), not an L2/DRAM traffic flow; it is priced separately
                # below against the smem resource.
                "shared_memory_bytes": {"read": shared_scratch_bytes, "write": shared_scratch_bytes},
                "read_write_bytes": {"read": score_reads * 4 + 8 * selected_rows,
                    "write": selected_rows * topk * 4}}
            stages.append(select_stage)
            begin = end_row
        if begin != q:
            raise ValueError("DSA selector launch rows must partition each prefill chunk")
    if cursor != rows:
        raise ValueError("DSA source chunks do not cover the actual prefill suffix")
    decode_work = None
    if decode_rows:
        indexes = tuple(index for index, phase in enumerate(phases) if phase == "decode")
        decode_q = tuple(q_lens[index] for index in indexes)
        decode_kv = tuple(kv_lens[index] for index in indexes)
        decode_kernel = replace(kernel, variant="dsa_indexer_decode", source_launches=None,
            shape={**dict(kernel.shape), "batch": len(indexes), "q_len": 1,
                "kv_len": max(decode_kv), "topk": min(topk, max(decode_kv))},
            attributes={**{key: value for key, value in kernel.attributes.items() if key != "source_component"},
                "q_lens": decode_q, "kv_lens": decode_kv,
                "request_phases": ("decode",) * len(indexes),
                "mathematical_program": "dsa_weighted_relu_topk_v1"})
        decode_launches = ({name: launches["decode_" + name] for name in ("scores", "select")}
            if launches is not None else None)
        decode_work = dsa_decode_source_stage_work(decode_kernel, hardware, launches=decode_launches)
        for stage in decode_work["stages"]:
            stages.append({**stage, "stage": "decode_" + stage["stage"]})
        active_pairs += decode_work["active_pairs"]
        score_backing += decode_work["score_backing_bytes"]
        index_reads += decode_work["index_cache_read_bytes"]
        comparisons += decode_work["arithmetic"]["topk_selection_comparisons"]
        tie_traffic += decode_work["selection_workspace_traffic_bytes"]
    for stage in stages:
        if "read_write_bytes" not in stage:
            stage["read_write_bytes"] = {access: sum(op["bytes"] for op in stage["operands"]
                if op["access"] == access) for access in ("read", "write")}
    from astermind.engine.compute.uni3sim.src.kernel.memory_sparse_indexer import dsa_indexer_lru_traffic
    memory = dsa_indexer_lru_traffic(kernel, stages, hardware, physical_logits=launches is not None)
    stage_ns = [_dsa_stage_body_ns(stage, hardware, launches,
        include_decode_shared=launches is not None) for stage in stages]
    gather_capacity = sum(stage["read_write_bytes"]["write"] for stage in stages
        if stage["stage"].endswith("cache_gather"))
    live_capacity = (score_backing + gather_capacity + rows * topk * 4
        + (1024 * 1024 if decode_work is not None else 0))
    return {"stages": stages, "predicted_stage_ns": stage_ns, "predicted_ns": sum(stage_ns),
        "memory": memory,
        "analytical_live_capacity_bytes": live_capacity,
        "capacity_scope": "per-layer score/gather/TopK/decode arena; not allocator peak",
        "active_pairs": active_pairs, "score_backing_bytes": score_backing,
        "index_cache_and_gather_traffic_bytes": index_reads,
        "topk_routes": routes, "selection_comparisons_capacity_bound": comparisons,
        "prefill_selection_actions": selection_actions,
        "decode_selection_actions": None if decode_work is None else decode_work["selection_actions"],
        "selection_shared_scratch_read_write_bytes": 32 * topk * (routes["insertion"] + routes["radix"]),
        "selection_shared_scratch_service_bytes": 32 * topk * (routes["insertion"] + routes["radix"]),
        "selection_workspace_traffic_bytes": tie_traffic,
        "decode_topk_routes": None if decode_work is None else decode_work["topk_routes"],
        "limitations": ("serial_source_stage_LRU_envelope_not_native_pipeline_overlap",
            *memory["limitations"],
            "L2_write_bandwidth_projected_from_shared_read_port",
            "single_unloaded_response_chain_per_stage_not_serial_request_AMAT",
            "one_request_per_chunk_analytical_not_automatic_runtime_chunk_choice",
            "four_refinement_passes_and_sort_capacity_bounds_not_observed_score_values",
            "query_tile_cache_role_traffic_not_measured_l2_or_dram",
            "decode_tie_workspace_capacity_bound_carried_from_decode_path")}


def _prepared_dsa_launches(kernel, hardware):
    """Map selected launches to the corresponding source-work records."""
    attrs = kernel.attributes
    if not 0 < attrs["source_num_sms"] <= hardware.num_compute_units:
        raise ValueError("selected DSA SM budget exceeds the supplied HWSpec")
    if kernel.variant != "dsa_indexer_prefill" and attrs["source_schedule_metadata"] != "provided_current_context":
        raise NotImplementedError("prepared DSA stage work requires caller-provided decode schedule metadata")
    launches = {}
    for role, launch in kernel.source_launches:
        if role.startswith("prefill_"):
            _, chunk, _, stage = role.split("_", 3)
            prefix = f"prefill_{chunk}_"
            if stage == "topk":
                name = prefix + "select"
                if name in launches:
                    name += "_radix"
                    expected = "vllm_0_30_sm90_dsa_prefill_topk_radix_offset12288"
                else:
                    expected = "vllm_0_30_sm90_dsa_prefill_topk_insertion"
            elif stage == "cache_gather":
                name, expected = prefix + "cache_gather", "vllm_0_30_sm90_dsa_cache_gather_y"
            elif stage == "logits":
                name, expected = prefix + "scores", "deepgemm_vllm_0_30_sm90_fp8_mqa_logits_h"
            else:
                raise ValueError(f"unsupported prepared DSA prefill stage {stage!r}")
        else:
            prefix = "" if kernel.variant == "dsa_indexer_decode" else "decode_"
            if role == "decode_logits":
                name, expected = prefix + "scores", "deepgemm_vllm_0_30_sm90_fp8_paged_mqa_logits_n1_"
            elif role == "decode_topk":
                name, expected = prefix + "select", attrs["source_topk_route"]["algorithm"]
            else:
                raise ValueError(f"unsupported prepared DSA decode stage {role!r}")
        if not launch.algorithm.startswith(expected):
            raise ValueError(f"prepared DSA launch algorithm disagrees with its role {role!r}")
        if name.endswith("scores") and launch.grid != (attrs["source_num_sms"], 1, 1):
            raise ValueError("DSA logits launch grid disagrees with its declared SM budget")
        if name in launches:
            raise ValueError("duplicate DSA source stage in prepared indexer recipe")
        launches[name] = launch
    kernel.validate_dsa_indexer_launches(hardware)
    return launches


def _prepared_dsa_two_step(kernel, hardware):
    """One device submission per pinned source launch on the caller stream."""
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import DirectionalBytes, PredictionDiagnostics
    launches = _prepared_dsa_launches(kernel, hardware)
    work = (dsa_decode_source_stage_work(kernel, hardware, launches=launches) if kernel.variant == "dsa_indexer_decode"
        else dsa_prefill_source_stage_work(kernel, hardware, launches=launches))
    names = tuple(stage["stage"] for stage in work["stages"])
    if names != tuple(launches):
        raise ValueError("DSA stage work must match every physical launch in source order")
    if _COMPUTE_MODEL.get() == "impl_aware_roofline":
        groups = {name: ns * 1e-9 for (name, _), ns in zip(
            kernel.source_launches, work["predicted_stage_ns"], strict=True)}
        diagnostics = PredictionDiagnostics({}, (), (), (), None, tuple(groups), "partial", (
            "per_stage_launch_peak_without_scheduling", "physical_logits_and_capacity_bounded_selection"))
        return KernelCost(sum(groups.values()), groups, 0.,
            max(groups, key=groups.__getitem__), {}, diagnostics)
    groups = {}
    dispatch_sum = 0.0
    replayed = graph_replayed_launch(kernel)
    for (name, launch), body_ns in zip(kernel.source_launches, work["predicted_stage_ns"], strict=True):
        dispatch, floor = gpu_source_launch_timing(launch, hardware, kernel.variant, replayed)
        groups[name] = max(dispatch + body_ns * 1e-9, floor)
        dispatch_sum += dispatch
    limits = tuple(item for item in work["limitations"]
        if item not in ("compiler_instruction_issue_and_launch_latency_not_replayed",
                        "serial_source_stage_LRU_envelope_not_native_pipeline_overlap",
                        "logical_role_traffic_with_full_score_backing_not_measured_dram"))
    # Preserve the shared LRU result across stages, including zero writeback.
    traffic = DirectionalBytes(**{
        port: sum(stage["memory_traffic"][port + "_bytes"] for stage in work["stages"])
        for port in ("l2_read", "l2_write", "hbm_read", "hbm_write")})
    diagnostics = PredictionDiagnostics({}, (), (), (), None, tuple(groups), "partial", limits + (
        "prepared_source_launches_with_LRU_stage_bodies",
        "active_SM_upper_bound_from_launched_CTAs_not_observed_occupancy",
        "SM90_logits_TMA_WGMMA_head_reduction_persistent_CTA_pipeline",
        "padded_decode_page_zero_reloads_not_resolved_in_LRU",
        "topk_instruction_issue_and_residency_unbound"), directional_bytes=traffic)
    return KernelCost(sum(groups.values()), groups, dispatch_sum,
        max(groups, key=groups.__getitem__), {}, diagnostics)


def _indexer_operation(name):
    if name[0].isdigit():
        name = name.split("_", 1)[1]  # repeated V4 chunk roles have an ordinal
    if name.startswith("prefill_"):
        return name.split("_", 3)[3]
    return name.removeprefix("decode_")


@dataclass(frozen=True)
class _IndexerSubmission:
    name: str
    launch: LaunchConfig
    operation: str
    reads: int
    writes: int
    demand: dict
    produced: int = 0
    intermediate: int = 0
    logits_tiles: tuple | None = None
    topk_rows: tuple = ()


def _indexer_work(kernel, hardware):
    """Project each selected launch onto its actual query rows and key workspace."""
    attrs = kernel.attributes
    v41 = "v41_indexer_stage" in attrs
    supplied = "source_indexer_inputs" in attrs
    if supplied:
        kernel.validate_indexer_source_inputs(hardware)
    elif v41:
        kernel.validate_v41_indexer_launches(hardware)
    else:
        _prepared_dsa_launches(kernel, hardware)
    source = attrs["source_indexer_inputs"]["attributes"] if supplied else attrs
    v4 = kernel.variant.startswith("dsv4_")
    ratio = kernel.shape["compress_ratio"] if v4 else 1
    heads, dim, capacity = kernel.shape["num_query_heads"], kernel.shape["head_dim"], attrs["topk_capacity"]
    row_bytes = dim + 4
    queries, lengths, phases = attrs["q_lens"], attrs["kv_lens"], attrs["request_phases"]
    base = source["source_topk_phase_token_start"] if "source_topk_phase_token_start" in source else 0
    stream = iter(kernel.source_launches)
    current = next(stream, None)

    def take(operation):
        nonlocal current
        if current is None or _indexer_operation(current[0]) != operation:
            raise ValueError(f"prepared indexer expected its {operation} launch")
        selected = current
        current = next(stream, None)
        return selected

    def fill(operation, rows):
        name, launch = take(operation)
        return _IndexerSubmission(name, launch, operation, 0, 4 * rows * capacity, _indexer_demand())

    if current and _indexer_operation(current[0]) == "clear_topk":
        rows = source["source_topk_clear_rows"] if "source_topk_clear_rows" in source else sum(queries)
        yield fill("clear_topk", rows)

    requests = []
    cursor = base
    for q, kv, phase in zip(queries, lengths, phases, strict=True):
        requests.append((cursor, cursor + q, kv, phase))
        cursor += q

    def consume(prefill, starts, visible, key_count, decoded, keys_ready):
        score_ready = False
        if current and _indexer_operation(current[0]) == "logits":
            name, launch = take("logits")
            if prefill:
                block_q = 128 // heads
                counts, loads = _packed_logits_tiles(starts, [start + count for start, count in
                    zip(starts, visible, strict=True)], launch.grid_size, block_q)
            else:
                # Paged SM90 SMs work independently at next_n=1/2. At next_n=4
                # each two-CTA multicast cluster shares K and splits its Q rows.
                unique_n = {q for q, _ in decoded}
                if len(unique_n) != 1:
                    raise ValueError("paged indexer needs a uniform prepared query width")
                next_n, = unique_n
                cluster = 1 if launch.cluster is None else launch.cluster[0]
                if next_n not in (1, 2, 4) or cluster != (2 if next_n == 4 else 1):
                    raise ValueError("paged indexer cluster disagrees with next_n")
                _, counts, loads = _indexer_logits_tiles(tuple(q for q, _ in decoded),
                    tuple(kv for _, kv in decoded), ratio, heads, launch.grid_size // cluster, False)
                block_q = next_n // cluster
                counts, loads = counts * cluster, loads * cluster
            active = tuple((count, load) for count, load in zip(counts, loads, strict=True) if count)
            pairs = block_q * 256 * sum(counts)
            arith = _indexer_arithmetic(pairs, heads, dim)
            demand = _indexer_demand(arith["qk_dot_flops"], arith["head_weight_multiplications"]
                + arith["head_sum_additions"] + arith["key_scale_multiplications"])
            reads = (len(visible) * heads + key_count) * row_bytes + len(visible) * (8 if prefill else 4)
            writes = 4 * pairs
            score_output = v41 and attrs["v41_indexer_stage"] == "score_inputs_and_logits"
            yield _IndexerSubmission(name, launch, "logits", reads, writes, demand,
                produced=key_count * row_bytes if keys_ready else 0, intermediate=0 if score_output else writes,
                logits_tiles=(block_q, active))
            score_ready = True
        offset = 0
        while current and _indexer_operation(current[0]) in ("topk", "insertion", "radix") and offset < len(visible):
            name, launch = take(_indexer_operation(current[0]))
            count = launch.grid[0]
            selected = tuple(visible[offset:offset + count])
            if len(selected) != count:
                raise ValueError("indexer selector grid exceeds its query chunk")
            examined = sum(end for end in selected if end > capacity)
            demand = _indexer_demand()
            demand["compute_alu"] = examined
            role = ("decode_topk" if not prefill else
                    "radix" if "radix" in launch.algorithm else "insertion")
            yield _IndexerSubmission(name, launch, role, 4 * examined + count * (8 if prefill else 4),
                4 * count * capacity, demand, produced=4 * examined if score_ready else 0, topk_rows=selected)
            offset += count
        if not (v41 and attrs["v41_indexer_stage"] == "score_inputs_and_logits") and offset != len(visible):
            raise ValueError("indexer selection launches must partition their query rows")

    if v41:
        chunks = ([{"token_start": base, "token_end": cursor, "kv_rows": attrs["v41_logits_width"],
                    "skip_kv_gather": v41_prefill_skip_gather(kernel.shape, attrs)}] if phases[0] == "prefill" else [])
    else:
        chunks = source["source_prefill_chunks"]
    initialized = bool(v41 and chunks and chunks[0]["skip_kv_gather"])
    packed = {}
    for index, chunk in enumerate(chunks):
        start, end, key_count = (chunk[field] for field in ("token_start", "token_end", "kv_rows"))
        if supplied and v4 and chunk["local_total_seq_lens"] == 0:
            yield fill("empty_chunk_fill", end - start)
            continue
        if not chunk["skip_kv_gather"] or not packed:
            # Query slices with skip_kv_gather share the first chunk's *whole*
            # concatenated key buffer. A later slice may begin in request 2.
            group_end = end
            for following in chunks[index + 1:]:
                if not following["skip_kv_gather"]:
                    break
                group_end = following["token_end"]
            packed = {}
            extent = 0
            for first, last, length, phase in requests:
                if phase == "prefill" and first < group_end and last > start:
                    packed[first] = extent
                    extent += length // ratio
            # A query slice of one request retains the whole gathered arena.
            # Its causal row ends still use just the current visible prefix.
            if v41 and len(requests) == 1 and "v41_prefill_chunk" in attrs:
                extent = key_count
            if extent != key_count:
                raise NotImplementedError("packed indexer chunk needs each request's offset in the supplied key buffer")
        if extent != key_count:
            raise ValueError("indexer subchunks must retain their gathered key extent")
        if current and _indexer_operation(current[0]) == "cache_gather":
            name, launch = take("cache_gather")
            payload = key_count * row_bytes
            yield _IndexerSubmission(name, launch, "cache_gather", payload, payload, _indexer_demand(),
                                     intermediate=payload)
            initialized = True
        starts, ends = [], []
        for first, last, length, phase in requests:
            if phase == "prefill" and first < end and last > start:
                for row in range(max(first, start), min(last, end)):
                    starts.append(packed[first])
                    ends.append((length - (last - first) + row - first + 1) // ratio)
        if len(ends) != end - start:
            raise ValueError("indexer chunk does not cover its declared query rows")
        # The first slice gathers the full pitch, while logits see only the
        # causal prefix of a split request. This also bounds reusable K bytes.
        scored_keys = sum(kv // ratio for kv in lengths) if v41 else key_count
        yield from consume(True, starts, ends, scored_keys, (), initialized)

    decoded = tuple((last - first, length) for first, last, length, phase in requests if phase == "decode")
    if decoded:
        ends = [(length - q + row + 1) // ratio for q, length in decoded for row in range(q)]
        yield from consume(False, (), ends, max(length // ratio for _, length in decoded), decoded, False)
    if current is not None:
        raise ValueError("indexer plan contains extra launches")

def _bound_indexer_roofline(kernel, hardware):
    """Sum architectural bounds for the selected launches including workspace traffic."""
    return sum_serial_kernel_costs((stage.name, gpu_cache_scope_roofline(kernel, hardware,
        stage.demand, stage.reads, stage.writes, tensor_role="compute_tensor_fp8",
        produced_read_bytes=stage.produced, intermediate_write_bytes=stage.intermediate))
        for stage in _indexer_work(kernel, hardware))


def _decode_logits_stride(kernel):
    attrs = kernel.attributes
    extent = (attrs["v41_logits_width"] if "v41_indexer_stage" in attrs
              else attrs["source_indexer_inputs"]["shape"]["max_model_len"])
    return -(-extent // 256) * 256


def _decode_topk_work(stage, topk, stride):
    """Capacity-bound histogram/refinement and scratch on the selected decode route."""
    launch = stage.launch
    if launch.cluster is not None:
        actions, _, score_reads, ties = _dsa_decode_selection_actions(stage.topk_rows, topk, stride, launch.cluster[1])
        # The cooperative multi-CTA path reads and writes global tie scratch.
        scratch, smem = 16 * ties, 0
    else:
        actions, _, score_reads, _, smem = _dsa_filtered_selection_actions(stage.topk_rows, topk)
        scratch = 0
    traffic = 4 * (score_reads + len(stage.topk_rows)) + stage.writes + scratch
    compulsory = stage.reads + stage.writes
    return sum(actions.values()), smem, traffic, compulsory


def _decode_topk_body(stage, topk, stride, hardware):
    share = min(hardware.num_compute_units, stage.launch.grid_size) / hardware.num_compute_units
    actions, smem, traffic, compulsory = _decode_topk_work(stage, topk, stride)
    return max(actions / (share * hardware.resource_by_role("compute_alu").capacity),
               smem / (share * hardware.resource_by_role("smem").capacity),
               traffic / hardware.resource_by_role("l2_cache").capacity,
               max(0, compulsory - hardware.l2_size_bytes) / hardware.resource_by_role("dram").capacity)


def _indexer_stage_peak(stage, kernel, hardware):
    """Use the caller's assigned panels, repeated loads and selector traffic."""
    blocks = stage.launch.grid_size
    block_max = None
    topk = kernel.attributes["topk_capacity"]
    if stage.operation == "cache_gather":
        demand = {"dram": stage.reads, "l2_read": stage.reads, "l2_write": stage.writes}
    elif stage.operation == "logits":
        block_q, active = stage.logits_tiles
        if active:
            # Cluster ranks are already expanded in the caller's tile map.
            blocks = len(active)
        demand, block_max = _sm90_logits_peak_work(kernel.shape["num_query_heads"], block_q, active)
        cold = stage.reads - min(stage.produced, hardware.l2_size_bytes)
        demand.update(l2_read=demand["smem"], l2_write=stage.writes,
                      dram=cold + max(0, stage.writes - hardware.l2_size_bytes))
    elif stage.operation == "decode_topk" and (max(stage.topk_rows) > 16384 or stage.launch.cluster is None):
        actions, smem, traffic, compulsory = _decode_topk_work(stage, topk, _decode_logits_stride(kernel))
        demand = {"compute_alu": actions, "smem": smem, "l2_cache": traffic,
                  "dram": max(0, compulsory - hardware.l2_size_bytes)}
    elif stage.operation in ("insertion", "radix", "decode_topk"):
        ops, shared, reads = len(stage.topk_rows) * topk, 0, stage.reads
        for visible in stage.topk_rows:
            if visible <= topk:
                continue
            if stage.operation == "decode_topk":
                paths = (_decode_topk_histogram_work(visible, topk),)
            else:
                paths, fetched = _prefill_topk_histogram_work(visible, stage.operation)
                reads += fetched - 4 * visible
            ops += max(sum(n for n, _ in path) for path in paths)
            shared += max(sum(size for _, size in path) for path in paths)
        demand = {"compute_alu": ops, "smem": shared, "l2_read": reads, "l2_write": stage.writes,
                  "dram": max(0, stage.reads + stage.writes - hardware.l2_size_bytes)}
    elif stage.operation in ("clear_topk", "empty_chunk_fill"):
        demand = {"l2_write": stage.writes, "dram": max(0, stage.writes - hardware.l2_size_bytes)}
    else:
        raise ValueError(f"unknown indexer submission {stage.operation!r}")
    return stage_peak(hardware, demand, blocks=blocks, block_max=block_max,
                      limitations=("source_panel_traffic_and_capacity_bounded_selection",))


def _caller_indexer_two_step(kernel, hardware):
    """Price the caller's packed/sliced schedule using its actual CTA assignments."""
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
    l2 = hardware.resource_by_role("l2_cache").capacity
    dram = hardware.resource_by_role("dram").capacity
    groups, submit = {}, 0.
    for stage in _indexer_work(kernel, hardware):
        launch = stage.launch
        share = min(hardware.num_compute_units, launch.grid_size) / hardware.num_compute_units
        if stage.operation == "cache_gather":
            seconds = stage.reads / min(dram, share * l2) + stage.writes / (share * l2) + hardware.dram_latency_ns * 1e-9
        elif stage.operation == "logits":
            block_q, active = stage.logits_tiles
            heads = kernel.shape["num_query_heads"]
            panels = tuple(count for count, _ in active)
            loads = tuple(load for _, load in active)
            local = (sm90_mqa_logits_pipeline_ns(hardware, launch, heads=heads, query_rows_per_tile=block_q,
                kv_panels_per_cta=panels, query_loads_per_cta=loads) * 1e-9 if active else 0.)
            read = (block_q * heads * sum(loads) + 256 * sum(panels)) * (kernel.shape["head_dim"] + 4)
            cold = stage.reads - min(stage.produced, hardware.l2_size_bytes)
            seconds = max(local, (read + stage.writes) / l2,
                          (cold + max(0, stage.writes - hardware.l2_size_bytes)) / dram)
        elif stage.operation == "decode_topk" and (max(stage.topk_rows) > 16384 or launch.cluster is None):
            seconds = _decode_topk_body(stage, kernel.attributes["topk_capacity"], _decode_logits_stride(kernel), hardware)
        elif stage.operation in ("insertion", "radix", "decode_topk"):
            seconds = _row_topk_body(hardware, launch, stage.operation,
                kernel.attributes["topk_capacity"], stage.topk_rows)
        else:
            seconds = max(stage.writes / (share * l2),
                          max(0, stage.writes - hardware.l2_size_bytes) / dram)
        dispatch, floor = gpu_source_launch_timing(launch, hardware, kernel.variant, graph_replayed_launch(kernel))
        groups[stage.name] = max(dispatch + seconds, floor)
        submit += dispatch
    diagnostics = PredictionDiagnostics({}, (), (), (), None, tuple(groups), "partial", (
        "source_CTA_logits_panels_and_selector_rows_with_cold_input_cache_projection",
        "cache_sector_reloads_and_native_selector_contention_unbound",
        "selector_refinement_capacity_bound_cluster_barriers_unpriced"))
    return KernelCost(sum(groups.values()), groups, submit, max(groups, key=groups.__getitem__), {}, diagnostics)


def _bounded_dsa_prediction(work):
    """Publish the source-conditional memory scope on the public result."""
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
    groups={stage['stage']:ns*1e-9 for stage,ns in zip(work['stages'],work['predicted_stage_ns'],strict=True)}
    diagnostics=PredictionDiagnostics({},(),(),(),None,tuple(groups),'partial',work['limitations'])
    return KernelCost(work['predicted_ns']*1e-9,groups,0.,max(groups,key=groups.__getitem__),groups,diagnostics)


def _model(kernel: KernelSpec, hardware):
    if kernel.variant == "dsa_index_reuse":
        return None, 0.0
    q_lens = tuple(kernel.attributes["q_lens"])
    kv_lens = tuple(kernel.attributes["kv_lens"])
    heads = int(kernel.shape["num_query_heads"])
    head_dim = int(kernel.shape["head_dim"])
    topk = int(kernel.shape["topk"])
    query_tokens = sum(q_lens)
    if kernel.variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode"):
        work = dsv4_indexer_logical_work(kernel)
        read_bytes, write_bytes = (float(work["read_write_bytes"][access]) for access in ("read", "write"))
        flops = work["demand"]
        limitations = (
            "dsv4_indexer_useful_math_byte_baseline_only_not_complete_source_service",
            "relu_comparisons_and_topk_integer_instruction_cost_unpriced_not_log2_estimated",
            "source_role_use_bytes_not_observed_dram_or_proven_cache_residency",
            *work["remaining_source_services"],
            "actual_provider_compiler_launch_and_finite_precision_order_unbound",
            "production_duration_calibration_not_used",
        )
    else:
        from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import sparse_indexer_memory_access_program
        from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import sparse_indexer_source_demands
        source = sparse_indexer_source_demands(
            sparse_indexer_memory_access_program(kernel, hardware), expected_kernel=kernel)
        query_tokens, heads, head_dim, pairs, _ = source["geometry"]
        read_bytes, write_bytes = float(source["read_bytes"]), float(source["write_bytes"])
        candidate_rounds = max(1, math.ceil(math.log2(topk)))
        flops = {
            "compute_tensor": float(2 * pairs * heads * head_dim),
            "compute_fma": float(pairs * heads),
            "compute_alu": float(pairs * candidate_rounds + query_tokens * topk),
            "compute_sfu": 0.0,
        }
        limitations = (
            "dsa_indexer_multi_kernel_overlap_unavailable",
            "dsa_topk_selector_schedule_unavailable",
            "sm90_source_execution_projected_on_sm80",
            "production_duration_calibration_not_used",
        )
    total_bytes = read_bytes + write_bytes
    demand = build_forward_demand(total_bytes, total_bytes, True, flops)
    inp = build_aggregate_gpu_input(
        kernel,
        hardware,
        demand,
        single_launch=False,
        write_l2_bytes=write_bytes,
        write_dram_bytes=write_bytes,
        limitations=limitations,
    )
    return inp, total_bytes


class SparseAttentionIndexerPredictor(KernelPredictor):
    kind = KernelType.SPARSE_ATTN_INDEXER

    def roofline_source_stages(self, kernel: KernelSpec, hardware):
        return _bound_indexer_roofline(kernel, hardware)

    def predict_source_stages(self, kernel: KernelSpec, hardware):
        if _COMPUTE_MODEL.get() == "impl_aware_roofline" and (
                "source_indexer_inputs" in kernel.attributes or "v41_indexer_stage" in kernel.attributes):
            return sum_serial_kernel_costs(
                (stage.name, _indexer_stage_peak(stage, kernel, hardware))
                for stage in _indexer_work(kernel, hardware))
        if "source_indexer_inputs" in kernel.attributes:
            return _caller_indexer_two_step(kernel, hardware)
        if "v41_indexer_stage" in kernel.attributes:
            if kernel.attributes["v41_indexer_stage"] == "row_topk":
                return _caller_indexer_two_step(kernel, hardware)
            return _v41_logits_two_step(kernel, hardware)
        return _prepared_dsa_two_step(kernel, hardware)

    def roofline_without_launch(self, kernel: KernelSpec, hardware):
        if _has_indexer_cache_roofline(kernel, hardware):
            return _indexer_cache_roofline(kernel, hardware)
        return self._unbound_stage_or_math_prediction(kernel, hardware)

    def _unbound_stage_or_math_prediction(self, kernel: KernelSpec, hardware):
        if kernel.variant == "projected_attention_path":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.projected_attention import source_prediction
            return source_prediction(kernel, hardware)
        if HWSpec.source_contract_supported("multistage_attention_indexer_unbound_source_math", hardware.hardware_id) and kernel.variant in (
                "dsv4_indexer_prefill", "dsv4_indexer_decode"):
            work = dsv4_indexer_logical_work(kernel)
            ns = sum(roofline_ns(stage["demand"], hardware, sum(stage["read_write_bytes"].values()))
                for stage in work["stages"])
            return prediction_from_ns(ns, "operator_roofline")
        if HWSpec.source_contract_supported("aggregate_gpu_source_roofline", hardware.hardware_id) and kernel.variant in (
                "dsv4_indexer_prefill", "dsv4_indexer_decode"):
            work = dsv4_indexer_logical_work(kernel)
            if hardware.gpu_vector_memory_only:
                # Scores retain matrix Roofline. Clear/gather/select retain
                # their bytes without inventing a scalar or selector rate.
                ns = sum(roofline_ns({role: amount if role == "compute_tensor" else 0
                    for role, amount in stage["demand"].items()}, hardware,
                    sum(stage["read_write_bytes"].values())) for stage in work["stages"])
                return prediction_from_ns(ns, "operator_roofline")
            missing = sorted({role for stage in work["stages"] for role, amount in stage["demand"].items()
                if amount > 0 and role not in hardware._role_map and role not in hardware.unpriced_vector_roles})
            if missing:
                raise NotImplementedError(f"{hardware.hardware_id} indexer source Roofline requires {tuple(missing)}; native launch and complete selection service remain separate")
            return prediction_from_ns(sum(roofline_ns(stage["demand"], hardware,
                sum(stage["read_write_bytes"].values()), tensor_role="compute_tensor_fp8")
                for stage in work["stages"]), "operator_roofline")
        if (kernel.variant in ("dsa_indexer_prefill", "dsa_indexer_mixed")
                and kernel.attributes["source_cost_model"] == "vllm_0_30_bounded_stage_roofline_v1"):
            work = dsa_prefill_source_stage_work(kernel, hardware)
            return _bounded_dsa_prediction(work)
        if (kernel.variant == "dsa_indexer_decode"
                and kernel.attributes["source_cost_model"] == "vllm_0_30_bounded_stage_roofline_v1"):
            work = dsa_decode_source_stage_work(kernel, hardware)
            return _bounded_dsa_prediction(work)
        if (kernel.variant in ("dsa_indexer_decode", "dsa_indexer_prefill", "dsa_indexer_mixed")
                and kernel.attributes["mathematical_program"] in (
                    "dsa_weighted_relu_topk_v1", "dsa_weighted_relu_force_mqa_v1", "dsa_weighted_relu_dense_mha_v1", "dsa_weighted_relu_specdecode_v1")):
            work = dsa_indexer_logical_work(kernel)
            ns = sum(roofline_ns(stage["demand"], hardware, sum(stage["read_write_bytes"].values()))
                for stage in work["stages"])
            return prediction_from_ns(ns, "operator_roofline")
        return super().roofline_without_launch(kernel, hardware)

    def resource_input(self, kernel: KernelSpec, hardware):
        if (HWSpec.source_contract_supported("multistage_attention_indexer_unbound_source_math", kernel.hardware_id) and kernel.launch is None
                and kernel.variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode")):
            raise NotImplementedError("V4 logical indexer provides stage Roofline without a native aggregate resource program")
        if (kernel.variant in ("dsa_indexer_prefill", "dsa_indexer_decode", "dsa_indexer_mixed")
                and kernel.attributes["mathematical_program"] is not None):
            raise NotImplementedError("DSA mathematical program provides useful stage Roofline only")
        inp, compulsory = _model(kernel, hardware)
        if inp is None:
            raise NotImplementedError(
                "dsa_index_reuse is a zero-work alias without resource input")
        return inp, compulsory

    def two_step(self, kernel: KernelSpec, hardware):
        if kernel.variant == "dsa_index_reuse":
            from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import sparse_indexer_memory_access_program
            from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import sparse_indexer_source_demands
            sparse_indexer_source_demands(
                sparse_indexer_memory_access_program(kernel, hardware), expected_kernel=kernel)
            return prediction_from_ns(0.0, "alias")
        inp, _ = self.resource_input(kernel, hardware)
        return PerformanceFormula(hardware).predict_kernel(inp)

    def operator_roofline(self, kernel: KernelSpec, hardware):
        if _has_indexer_cache_roofline(kernel, hardware):
            return _indexer_cache_roofline(kernel, hardware)
        if kernel.variant == "dsa_index_reuse":
            from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import sparse_indexer_memory_access_program
            from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import sparse_indexer_source_demands
            sparse_indexer_source_demands(
                sparse_indexer_memory_access_program(kernel, hardware), expected_kernel=kernel)
            return prediction_from_ns(0.0, "alias")
        if kernel.variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode"):
            work = dsv4_indexer_logical_work(kernel)
            # Clear precedes scores; scores are materialized before selection.
            # Sum stage Rooflines rather than overlapping producer/consumer
            # into one global max. Integer selection work is explicitly not
            # priced, just as predicate/index work in the argmax baseline.
            ns = sum(roofline_ns(stage["demand"], hardware, sum(stage["read_write_bytes"].values()))
                     for stage in work["stages"])
            return prediction_from_ns(ns, "operator_roofline")
        inp, compulsory = self.resource_input(kernel, hardware)
        return prediction_from_ns(
            roofline_ns(inp.demand_per_resource, hardware, compulsory),
            "operator_roofline",
        )
