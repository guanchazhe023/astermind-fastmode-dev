"""Source-work analytical prediction for DSA sparse MLA attention."""

from dataclasses import replace
from heapq import heapreplace
from types import FunctionType

from astermind.engine.compute.uni3sim.src.kernel._service_program import bind_private_input
from astermind.engine.compute.uni3sim.src.kernel.formula import PerformanceFormula
from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_base import KernelPredictor
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelSpec
from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import prepared_work_key
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import (
    _private_work,
    _untimed_work,
    build_aggregate_gpu_input,
    build_forward_demand,
    causal_attention_pairs,
    gpu_cache_scope_roofline,
    gpu_source_launch_timing,
    prediction_from_ns,
    roofline_ns,
    source_stage_roofline_ns,
    sum_serial_kernel_costs,
)


def dsa_sparse_attention_logical_work(kernel: KernelSpec):
    """BF16 latent attention: ideal math and shared-KV role payload.

    The 512 latent values serve as both the NoPE key and the value; they are
    one cache input, not two independent tensors. Logical query/KV role uses
    do not prove cross-query reuse, physical traffic or native padding work.
    """
    prefill_program = (kernel.variant in ("dsa_sparse_prefill", "dsa_sparse_mixed")
        and "mathematical_program" in kernel.attributes
        and kernel.attributes["mathematical_program"] == "bf16_latent_force_mqa_v1")
    spec_decode = (kernel.variant == "dsa_sparse_decode" and "mathematical_program" in kernel.attributes
        and kernel.attributes["mathematical_program"] == "bf16_latent_specdecode_v1")
    if (kernel.kind is not KernelType.SPARSE_ATTN or (kernel.variant != "dsa_sparse_decode" and not prefill_program)
            or kernel.dtype != "bf16" or kernel.execution_support != "unsupported" or kernel.launch is not None
            or kernel.shape["qk_head_dim"] != 576 or kernel.shape["v_head_dim"] != 512
            or (not prefill_program and not spec_decode and any(q != 1 for q in kernel.attributes["q_lens"]))):
        raise ValueError("DSA useful sparse math requires unbound BF16 576/512 single-token decode")
    tokens, heads = sum(kernel.attributes["q_lens"]), kernel.shape["num_query_heads"]
    fp8 = "mla_cache_dtype" in kernel.attributes and kernel.attributes["mla_cache_dtype"] == "fp8_ds_mla"
    if fp8:
        heads = -(-heads // 64) * 64
    selected = (causal_attention_pairs(kernel.attributes["q_lens"], kernel.attributes["kv_lens"],
        capacity=kernel.attributes["topk_capacity"]) if prefill_program or spec_decode
        else sum(kernel.attributes["selected_kv_lens"]))
    score_pairs, rows = selected * heads, tokens * heads
    payload = {"queries": 2 * tokens * heads * 576, "shared_latent_and_rope_role_uses": (656 * (heads // 64) if fp8 else 2 * 576) * selected,
        "selected_indices": 4 * selected, "output": 2 * tokens * heads * 512}
    if "loop_window_tokens" in kernel.attributes:
        payload["selected_indices"] = 0
        payload["conditional_window_span_descriptors"] = 8 * tokens
    return {"selected_pairs": selected, "score_pairs": score_pairs,
        "tensor_flops": 2 * score_pairs * (576 + 512), "scalar_flops": 4 * score_pairs - rows + (512 * selected * (heads // 64) if fp8 else 0),
        "exp_operations": score_pairs, "reciprocal_operations": rows, "max_comparisons": score_pairs - rows,
        "payload_bytes": payload, "logical_bytes": sum(payload.values()),
        "limitations": ("declared_causal_topk_cardinality_not_observed_IDs",
            "ideal_softmax_not_native_online_split_or_padded_head_work",
            "logical_role_uses_not_physical_traffic_or_cache_residency",
            "index_conversion_metadata_and_backend_scratch_unbound")}


def dsa_sparse_attention_roofline_work(kernel):
    """Useful BF16 latent-attention work and lower bounds on *unique* bytes.

    Within a request, top-k selects distinct logical tokens but its selections
    can overlap across queries. The physical global KV block IDs (including
    inter-request prefix sharing) are absent. A single largest selection is
    guaranteed, while the exact union is unknown. The separate, request-private
    packed local-window reference has a known union.
    """
    attrs = kernel.attributes
    queries, contexts = attrs["q_lens"], attrs["kv_lens"]
    heads, tokens, cap = kernel.shape["num_query_heads"], sum(queries), attrs["topk_capacity"]
    if (kernel.kind is not KernelType.SPARSE_ATTN or kernel.dtype != "bf16"
            or kernel.variant not in ("dsa_sparse_prefill", "dsa_sparse_mixed", "dsa_sparse_decode")
            or (kernel.shape["qk_head_dim"], kernel.shape["v_head_dim"]) != (576, 512)):
        raise ValueError("DSA mathematical Roofline requires a BF16 latent576/512 operator")
    if (kernel.variant == "dsa_sparse_decode" and any(q != 1 for q in queries)
            and ("mathematical_program" not in attrs or attrs["mathematical_program"] != "bf16_latent_specdecode_v1")):
        raise ValueError("DSA useful sparse math requires unbound BF16 576/512 single-token decode or explicit verification")
    # Reuse layers in q1 decode may consume a previous step's shorter selection.
    selection_contexts = attrs["reused_selection_kv_lens"] if "reused_selection_kv_lens" in attrs else contexts
    selected = causal_attention_pairs(queries, selection_contexts, capacity=cap)
    scores, query_heads = selected * heads, tokens * heads
    window = "loop_window_tokens" in attrs
    packed = "mla_cache_dtype" in attrs and attrs["mla_cache_dtype"] == "fp8_ds_mla"
    if window:
        distinct = sum(min(kv, q + cap - 1) for q, kv in zip(queries, contexts, strict=True))
        metadata = 8 * tokens  # the {first, length} ABI of the conditional window
    else:
        distinct = max(attrs["selected_kv_lens"])
        # A causal row covering every visible key has a known set. The
        # order of its supplied IDs is immaterial to mathematical attention.
        selective_queries = sum(min(q, max(0, kv - cap)) for q, kv in zip(queries, selection_contexts, strict=True))
        metadata = 4 * cap * selective_queries
    kv_bytes = distinct * (656 if packed else 2 * 576)
    demand = _attention_demand(tensor=2 * scores * (576 + 512),
        fma=4 * scores - query_heads + (512 * distinct if packed else 0),
        sfu=scores + query_heads)
    reads = 2 * query_heads * 576 + kv_bytes + metadata
    writes = query_heads * (512 * 2 + (4 if window else 0))
    return {"demand": demand, "selected_pairs": selected, "live_score_pairs": scores,
        "guaranteed_distinct_kv_rows": distinct, "unique_kv_bytes_lower_bound": kv_bytes,
        "required_selection_bytes": metadata, "unique_read_bytes_lower_bound": reads,
        "unique_write_bytes_lower_bound": writes}


def _has_dsa_cache_roofline(kernel, hardware):
    applicable = (kernel.variant in ("dsa_sparse_prefill", "dsa_sparse_decode", "dsa_sparse_mixed")
        and kernel.dtype == "bf16" and (kernel.shape["qk_head_dim"], kernel.shape["v_head_dim"]) == (576, 512)
        and (kernel.launch is not None or kernel.variant == "dsa_sparse_decode"
            or "mathematical_program" in kernel.attributes or "sparse_tile_model" in kernel.attributes
            or kernel.attributes["source_cost_model"] == "vllm_0_30_bounded_stage_roofline_v1"))
    available = (applicable and hardware.kernel_memory_model == "gpu_mshr"
        and hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is not None)
    if not available and "roofline_memory_scope" in kernel.attributes:
        raise NotImplementedError("explicit sparse attention cache scope requires latent576/512 and GPU directional L2 bounds")
    return available


def _dsa_cache_roofline(kernel, hardware):
    work = dsa_sparse_attention_roofline_work(kernel)
    return gpu_cache_scope_roofline(kernel, hardware, work["demand"],
        work["unique_read_bytes_lower_bound"], work["unique_write_bytes_lower_bound"])


def dsa_sparse_source_stage_work(kernel: KernelSpec, hardware):
    """BF16 sparse FlashMLA source tiles, index remap and public output backing."""
    if (kernel.kind is not KernelType.SPARSE_ATTN
            or kernel.variant not in ("dsa_sparse_decode", "dsa_sparse_prefill", "dsa_sparse_mixed")
            or kernel.dtype != "bf16" or kernel.attributes["source_cost_model"]
            != "vllm_0_30_bounded_stage_roofline_v1"
            or kernel.attributes["model_execution_version"] != "vllm_0_30_0"
            or kernel.attributes["source_component"] != "vllm_0_30_flashmla_sparse_bf16"
            or kernel.attributes["source_attention_backend"] != "flashmla_sparse"
            or kernel.attributes["source_kv_cache_layout"] != "paged_bf16_rows_576"
            or kernel.attributes["source_parallel_mode"] != "pcp1_dcp1"):
        raise ValueError("BF16 sparse source work requires its explicit GLM phase geometry")
    work = _bf16_sparse_stage_work(kernel, layout=kernel.attributes["source_q_input_layout"],
        build_indices=kernel.attributes["source_index_remap_state"] == "build_current_indices")
    stage_ns = tuple(source_stage_roofline_ns(stage["demand"], hardware,
        sum(stage["read_write_bytes"].values()), sum(stage["read_write_bytes"].values()))
        for stage in work["stages"])
    return {**work, "predicted_stage_ns": stage_ns, "predicted_ns": sum(stage_ns)}


def _packed_glm_main_floor_ns(partitions, splits, waves, live_ctas, hardware, *,
        first_consumer_ready_ns=0.0, output_drain_floor_cycles=0,
        first_index_address_ns=0.0, peer_scale_ready_ns=0.0):
    """Schedule one producer and two consumers through the SM90 head64 tile."""
    response = hardware.l2_latency_ns * 1e-9
    tensor, fma, sfu, l1, shared = (_bf16_sparse_sm_rate(hardware, role) for role in (
        "compute_tensor", "compute_fma", "compute_sfu", "l1_cache", "smem"))
    mechanisms = hardware.fa3_mla_mechanisms
    if mechanisms is None:
        raise NotImplementedError("H200 packed FlashMLA requires the absorbed-MLA tile service references")
    wgmma = mechanisms["wgmma_gemm_cycles"]
    clock = hardware.nominal_sm_freq_hz
    # Each resident CTA contributes a TMA Q load and an output drain.
    # Divide a directional chip port across that cohort as a reference
    # for its concurrent requests. Keep the local shared port in the path.
    resident = min(live_ctas, int(hardware.num_compute_units))
    l2_read = hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] / resident
    l2_write = hardware.memory_subsystem["roofline_l2_write_peak_bytes_per_s"] / resident
    drain_floor = output_drain_floor_cycles / clock
    q_ready = response + 64 * 576 * 2 / min(shared, l2_read)
    # Every padded row executes the V3.2 global loads and shared stores.
    # Sentinel indices redirect to the same backing row and are masked
    # after the loads, so the aggregate HBM demand still counts valid rows.
    panel_ingress = max(64 * (4 + 656) / l1, 64 * 576 * 2 / shared)
    scores = 64 * 64
    # The independent FA3 component probes match the BF16 GMMA shapes,
    # operand locations, score fragment and local 256-value O rescale.
    # The pinned head64 cubin drains the accumulator after every K16
    # instruction. Use the existing isolated single-instruction service
    # rather than the batched FA3 QK service.
    qk_steps = 576 // 16
    qk_wait_zero = wgmma[("ss_n64_kmajor", 1, 1)] / clock
    qk = max(2 * scores * 576 / tensor, qk_steps * qk_wait_zero)
    softmax = max((3 * scores + 64 * 256) / fma, (scores + 4 * 64) / sfu,
        mechanisms["softmax_step_cycles"][("16x64", 1)] / clock)
    publish_probability = (scores * 2 + 64 * 4) / shared
    pv_tensor = 2 * scores * 256 / tensor
    local_pv = max(pv_tensor, wgmma[("rs_n256_mnmajor", 4, 1)] / clock)
    remote_pv = max(pv_tensor, wgmma[("ss_n256_mnmajor", 4, 1)] / clock)
    if peer_scale_ready_ns:
        # In the C2 H64 cubin all four local RS instructions drain before
        # BAR.ARV 8. The four consumer SS instructions also drain separately.
        local_pv = max(pv_tensor, 4 * wgmma[("rs_n256_mnmajor", 1, 1)] / clock)
        remote_pv = max(pv_tensor, 4 * wgmma[("ss_n256_mnmajor", 1, 1)] / clock)
    remote_scale = 64 * 4 / shared + 64 * 256 / fma
    publish_norm = 64 / sfu + 3 * 64 * 4 / shared
    pieces = {}
    for partition in partitions:
        for request, begin, end in partition:
            key = (end - begin, splits[request] > 1)
            if key in pieces:
                continue
            panels, split = key
            producer, local_done, remote_done = 2 * response, 0.0, 0.0
            released = [0.0, 0.0]
            for panel in range(panels):
                slot = panel % 2
                producer = max(producer, released[slot]) + panel_ingress
                if panel == 0:
                    # Both the independent first shared-value response and the
                    # address readiness start at CTA entry. The outer scheduler
                    # response is charged once, ahead of both Q and K.
                    address_after_schedule = max(0.0, first_index_address_ns * 1e-9 - response)
                    producer = max(producer + address_after_schedule, first_consumer_ready_ns * 1e-9 - response)
                qk_done = max(q_ready, producer, local_done) + qk
                # WG1 must release the shared P/scale slot before WG0 can
                # overwrite it. It consumes the next tile after publication.
                probability_ready = max(qk_done, remote_done) + softmax + publish_probability
                local_done = probability_ready + local_pv
                if peer_scale_ready_ns:
                    # The receive-side timestamp includes the first shared scale
                    # read. The accumulator rescale can start after it returns.
                    remote_done = local_done + peer_scale_ready_ns * 1e-9 + 64 * 256 / fma + remote_pv
                else:
                    remote_done = probability_ready + remote_scale + remote_pv
                # Both PV halves share one SM's Tensor capacity. Their
                # independent completion estimates may overlap.
                released[slot] = max(local_done, remote_done, probability_ready + 2 * pv_tensor)
            # WG0 publishes the final row scales while WG1 finishes its
            # last PV half. Both groups must leave K before writing O there.
            output_ready = max(local_done + publish_norm, released[slot])
            output = 64 * 512 * (4 if split else 2)
            drain = max(output / min(shared, l2_write), drain_floor)
            epilogue = 64 * 512 / fma + output / shared + drain
            pieces[key] = output_ready + epilogue
    longest = max(sum(pieces[(end - begin, splits[request] > 1)]
        for request, begin, end in partition) for partition in partitions)
    return waves * (response + longest) * 1e9


def _packed_glm_combine_floor_ns(splits, bucket, grid_size, hardware, *, compiled_issue=False):
    """Critical CTA path through split prefix, LSE, partial O and output."""
    response = hardware.l2_latency_ns * 1e-9
    count = max(splits)
    if count == 1:
        return response * 1e9  # Only the split-prefix read precedes the early return.
    ingress, fma, sfu, shared = (_bf16_sparse_sm_rate(hardware, role) for role in (
        "l1_cache", "compute_fma", "compute_sfu", "smem"))
    active_sms = min(grid_size, int(hardware.num_compute_units))
    read_rate = min(ingress, hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] / active_sms)
    write_rate = min(ingress, hardware.memory_subsystem["roofline_l2_write_peak_bytes_per_s"] / active_sms)
    heads, width = 8, 512
    frequency = hardware.nominal_sm_freq_hz
    vector_offsets = (0, 0, 0, 0)
    first_offsets = vector_offsets
    group_service = recurrence = 0.0
    if compiled_issue:
        # Both compiled paths issue LSE reads first, then prefetch O during the
        # remaining LSE reduction. Offsets start at the first LSE use or FFMA.
        first_offsets = {96: (59, 63, 67, 71), 160: (63, 67, 75, 79)}[bucket]
        vector_offsets = (5, 10, 15, 20)
        if hardware.flashmla_operand_services is None:
            raise ValueError("H200 compiled FlashMLA combine requires vector return services")
        _, vector_cycles, recurrence_cycles = hardware.flashmla_operand_services
        recurrence = recurrence_cycles[grid_size] / frequency
        group_service = vector_cycles[grid_size] / frequency
    scale_response = 23 / frequency if compiled_issue else 0.0
    read_port_ready = response

    def read_ready(issue, payload):
        nonlocal read_port_ready
        read_port_ready = max(read_port_ready, issue) + payload / read_rate
        return max(read_port_ready, issue + response)

    def partial_ready(start, offsets):
        # Each of the four 128-bit warp instructions fetches 512 B per warp.
        port_and_response = max(read_ready(start + cycles / frequency, heads * 512) for cycles in offsets)
        return max(port_and_response, start + offsets[0] / frequency + group_service)

    # The serial parent supplies main's publication boundary. The prefix
    # precedes partial reads, and internal PDL acquire time remains unpriced.
    lse_ready = read_ready(response, heads * count * 4)
    first_issue = lse_ready if compiled_issue else response
    activation_ready = partial_ready(first_issue, first_offsets)
    lse_reduced = lse_ready + heads * (2 * bucket + 1) / sfu
    weights_ready = max(lse_reduced, first_issue + first_offsets[-1] / frequency) + heads * bucket * 4 / shared
    lse_stored = lse_reduced + heads * 4 / write_rate

    # A warp consumes only this split's scale and partial. The next group is
    # issued during that accumulation, and all four results must be visible
    # before the next first FFMA. There is no read after the final split.
    accumulate_time = 2 * heads * width / fma
    accumulator_ready = weights_ready
    scale_issue = weights_ready
    for split in range(count):
        start = max(accumulator_ready, activation_ready, scale_issue + scale_response)
        accumulator_ready = start + accumulate_time
        if split + 1 < count:
            # Partial O was just published by bulk stores. Its recurring vector
            # read and dependent arithmetic share this interval with port service.
            activation_ready = max(partial_ready(start, vector_offsets), start + recurrence)
            scale_issue = max(accumulator_ready, start + vector_offsets[-1] / frequency)
    output_ready = max(accumulator_ready, lse_stored) + heads * width * 2 / write_rate
    return output_ready * 1e9


def _packed_glm_metadata_floor_ns(slots, split_count, hardware):
    """Lane-zero record loop for the qualified B1, fixed-topk SM90a program."""
    if hardware.flashmla_operand_services is None:
        raise ValueError("H200 compiled FlashMLA metadata requires store release services")
    path, _, _ = hardware.flashmla_operand_services
    # The compiled loop drains the source registers of the ordinary global
    # stores before reusing them, even on empty scheduler records.
    cycles = (path["prologue"] + (split_count - 1) * path["partial"] + path["finish"]
        + (slots - split_count) * path["empty"] + (slots - 1) * 5 + path["suffix"])
    return cycles * 1e9 / hardware.nominal_sm_freq_hz


def _packed_stage_source(kernel):
    # The aggregate consumes the explicit stage launch and its resolved
    # resource demands. No query length is read from the parent at this point.
    return kernel.kind, kernel.hardware_id, kernel.variant


def _packed_stage_input(kernel, hardware, launch, demand, write, limits, extra, replayed, work_fields):
    """Keep only the input before applying this submission's dependency floor."""
    slot = None
    if work_fields is not None and type(build_aggregate_gpu_input) is FunctionType:
        slot = prepared_work_key(kernel, hardware,
            (_packed_stage_input, build_aggregate_gpu_input, work_fields, limits),
            projection=_packed_stage_source)
        if slot is not None:
            table, key = slot
            if key in table:
                table.move_to_end(key)
                source = table[key]
                return _private_work(source[0]), source
    inp = build_aggregate_gpu_input(kernel, hardware, demand, launch=launch,
        write_l2_bytes=write, write_dram_bytes=write, limitations=limits, partial=True)
    inp = replace(inp, limitations=inp.limitations + extra, graph_replayed=replayed)
    if slot is not None and _untimed_work(inp):
        table.remember(key, (_private_work(inp), {}))
    return inp, None


def _packed_glm_stage_prediction(inp, hardware, launch, body_floor_ns, main_drain_s, source=None):
    """Compose CTA work with the submission prefix and any preceding PDL drain."""
    formula = PerformanceFormula(hardware)
    if body_floor_ns != 0:
        submit_s, span_floor_s = gpu_source_launch_timing(launch, hardware, inp.variant, inp.graph_replayed)
        # The predecessor signals while its output bulk stores remain outstanding.
        # The successor may submit and read its split prefix before grid acquire.
        hidden_submit_s = min(submit_s, main_drain_s)
        hidden_prefix_ns = min(hardware.l2_latency_ns, (main_drain_s - hidden_submit_s) * 1e9, body_floor_ns)
        inp = replace(inp, include_dispatch_overhead=False,
            execution_time_floor_ns=body_floor_ns - hidden_prefix_ns)
    if source is not None:
        bind_private_input(inp, hardware, *source)
    body = formula.predict_kernel(inp)
    if body_floor_ns == 0:
        return body
    exposed_submit = submit_s - hidden_submit_s
    exposed_floor = span_floor_s - hidden_submit_s - hidden_prefix_ns * 1e-9
    total = max(exposed_submit + body.t_total_s, exposed_floor)
    bottleneck = "launch" if exposed_floor >= total or exposed_submit > body.t_total_s else body.bottleneck_group
    critical = ("launch",) if bottleneck == "launch" else body.diagnostics.critical_path
    return replace(body, t_total_s=total, t_launch_s=exposed_submit, bottleneck_group=bottleneck,
        diagnostics=replace(body.diagnostics, critical_path=critical))


def _packed_glm_sparse_prediction(kernel, hardware, *, method):
    """FlashMLA SM90 V3.2 sparse splitKV for concatenated GLM queries.

    vLLM supplies no topk_length to this FP8 call. The SM90 main issues
    64x64 QK/PV panels for the full index width even for sentinel IDs.
    Only valid IDs contribute distinct packed-KV row fetches. One SM can
    host one 231424-byte main CTA. The split scheduler assigns KV panels
    to those CTAs, with one query position per grid.y coordinate.
    """
    from astermind.engine.compute.uni3sim.src.kernel.kernel_base import _COMPUTE_MODEL, predict
    from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import current_stage_predictions, source_snapshot
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import PhysicalTransferConfig, graph_replayed_launch
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import flashmla_block_partitions

    scheduled = method == "two_step" and _COMPUTE_MODEL.get() == "two_step"

    attrs = kernel.attributes
    rows, heads, cap = sum(attrs["q_lens"]), kernel.shape["num_query_heads"], attrs["topk_capacity"]
    contexts = attrs["reused_selection_kv_lens"] if "reused_selection_kv_lens" in attrs else attrs["kv_lens"]
    valid = causal_attention_pairs(attrs["q_lens"], contexts, capacity=cap)
    native = attrs["packed_sparse_program"] == "sm90_fp8_native_decode"
    launches = dict(kernel.source_launches)
    packs, q_extent, slots = launches["attention_main"].grid
    batch = rows // q_extent
    partitions, splits = flashmla_block_partitions((cap // 64,) * batch, slots)
    padded = packs * 64
    partials = q_extent * sum(split for split in splits if split > 1)
    split_rows = q_extent * sum(split > 1 for split in splits)
    instances = q_extent * sum(splits)
    scores = rows * padded * cap
    main_read = (q_extent * slots * packs * 32 + instances * padded * 576 * 2
        + rows * cap * 4 * packs + valid * 656)
    main_write = padded * ((rows - split_rows) * (512 * 2 + 4) + partials * (512 * 4 + 4))
    limits = ("vllm_030_flashmla_sm90_v32_fp8_fixed_topk_splitkv",
        "cold_selected_packed_KV_traffic_cross_query_and_layer_reuse_unknown",
        "register_issue_barrier_latency_and_cache_hits_unmeasured")
    # The mapped peak uses the physical grid. Empty partitions still
    # read metadata. Keep the wave and handoff model in Two-Step only.
    if scheduled:
        hot_panels = max(sum(end - begin for _, begin, end in worker) for worker in partitions)
        active = max(1, sum(bool(worker) for worker in partitions) * packs)
        # The SM90 dependency ledger is flashmla_splitkv_dependencies_sm90.json.
        single_panel_split = (batch == 1 and packs == 1 and cap == 2048 and hot_panels == 1
            and (q_extent, slots, active) in ((1, 132, 32), (2, 66, 32)))
        weight_displaced = ("packed_decode_cycle_weight_bytes_min" in attrs
            and attrs["packed_decode_cycle_weight_bytes_min"] >= hardware.l2_size_bytes)
        full_first_panel = single_panel_split and q_extent == 2 and valid == rows * cap
        drain_cycles = (4716 if q_extent == 1 else 4723) if single_panel_split else 0
        # Each non-empty KV span performs QK576 and PV512. A wave of persistent
        # partitions occupies at most one CTA per SM. Empty partitions do no MMA.
        waves = -(-(active * q_extent) // int(hardware.num_compute_units))
        critical_ns = waves * hot_panels * (2 * 64 * 64 * (576 + 512)) / _bf16_sparse_sm_rate(hardware, "compute_tensor") * 1e9
    prices = current_stage_predictions(kernel, hardware, method) if scheduled else None
    predictions = []
    for role, launch in kernel.source_launches:
        if isinstance(launch, PhysicalTransferConfig):
            copy = KernelSpec(KernelType.MEMCPY, kernel.hardware_id, transfer=launch)
            result = predict(copy, hardware, method)
            if method == "two_step":
                from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
                result = replace(result, diagnostics=PredictionDiagnostics({}, (), (), (), None, ("memcpy",), "partial", limits))
            predictions.append((role, result))
            continue
        floor = 0.
        if role == "attention_main":
            read, write = main_read, main_write
            compute = _attention_demand(tensor=2 * scores * (576 + 512),
                fma=3 * scores + rows * cap * 512 + instances * padded * 512,
                alu=scores, sfu=scores + instances * padded)
            floor = critical_ns if scheduled else 0.
            if scheduled and packs == 1:
                entry_ns = peer_ns = first_ready_ns = 0.0
                if single_panel_split and q_extent == 2:
                    services = hardware.flashmla_entry_handoff
                    if services is None:
                        raise ValueError("H200 packed C2 FlashMLA requires entry and handoff services")
                    if full_first_panel:
                        preparation = "first_consumer_after_weight_stream" if weight_displaced else "first_consumer_warm"
                        first_ready_ns = services[preparation]
                    entry_ns = services["entry_to_index_address"]
                    peer_ns = services["notification"]
                floor = max(floor, _packed_glm_main_floor_ns(partitions, splits, waves,
                    active * q_extent, hardware, first_consumer_ready_ns=first_ready_ns,
                    output_drain_floor_cycles=drain_cycles, first_index_address_ns=entry_ns,
                    peer_scale_ready_ns=peer_ns))
        elif role == "attention_combine":
            read = rows * packs * 8 * 8 + partials * padded * (512 * 4 + 4)
            write = split_rows * padded * (512 * 2 + 4)
            compute = _attention_demand(fma=2 * partials * padded * 512, sfu=padded * (partials + split_rows))
            if scheduled:
                floor = _packed_glm_combine_floor_ns(splits, -(-slots // 32) * 32, launch.grid_size,
                    hardware, compiled_issue=single_panel_split)
        elif role == "schedule_metadata":
            read, write = 0, slots * 32 + (batch + 1) * 4
            compute = _attention_demand(alu=slots + batch)
            if scheduled and batch == 1 and cap == 2048 and slots in (66, 132):
                # Fixed top-k, no extra cache, and the SM90 metadata identity
                # are enforced by the packed source launch selector.
                floor = _packed_glm_metadata_floor_ns(slots, splits[0], hardware)
        elif role == "index_remap":
            read = 4 * (rows * cap + valid + rows)
            write = 4 * (valid + rows if native else rows * cap)
            compute = _attention_demand(alu=(9 if native else 6) * rows * cap)
        elif role == "index_sentinel_fill":
            read, write = 0, 4 * rows * cap
            compute = _zero_demand()
        elif role == "valid_count_zero":
            read, write = 0, 4 * rows
            compute = _zero_demand()
        elif role == "q_padding_fill":
            read, write = 0, 2 * rows * padded * 576
            compute = _zero_demand()
        elif role == "q_padding_copy":
            read = write = 2 * rows * heads * 576
            compute = _attention_demand(alu=2 * (read // 2))
        else:
            raise ValueError(f"unexpected packed GLM FlashMLA stage {role!r}")
        if method == "operator_roofline":
            predictions.append((role, gpu_cache_scope_roofline(kernel, hardware, compute, read, write)))
            continue
        demand = build_forward_demand(read + write, read + write, role != "attention_main", compute)
        if not scheduled:
            inp = build_aggregate_gpu_input(kernel, hardware, demand, launch=launch,
                write_l2_bytes=write, write_dram_bytes=write, limitations=limits)
            predictions.append((role, PerformanceFormula(hardware).predict_kernel(inp)))
            continue
        extra = ()
        if role == "attention_main" and packs == 1:
            extra += (
                "flashmla_main_two_k_buffer_source_order_l2_hit_response_reference",
                "flashmla_main_shared_probability_and_two_pv_dependencies",
                "flashmla_main_compiled_qk_wait_zero_per_instruction",
                "flashmla_main_exact_barrier_service_and_concurrent_wgmma_arbitration_unbound")
            if single_panel_split and q_extent == 2:
                extra += (
                    "flashmla_c2_scheduler_to_index_address_and_serial_local_pv_notification",)
            if drain_cycles:
                extra += ("flashmla_main_bulk_store_source_read_reference",)
            if full_first_panel:
                preparation = ("flashmla_first_panel_after_decode_weight_stream" if weight_displaced
                    else "flashmla_first_panel_reused_indexed_readiness_reference")
                extra += (preparation,)
        if role == "attention_combine":
            extra += (
                "flashmla_combine_split_prefetch_l2_response_reference",
                "flashmla_combine_lse_and_partial_output_dependencies",
                "flashmla_programmatic_grid_acquire_latency_unbound")
            if single_panel_split:
                extra += ("flashmla_combine_compiled_vector_load_issue_span",)
        if role == "schedule_metadata":
            metadata_limit = ("flashmla_metadata_compiled_record_paths_and_store_source_release" if floor
                else "flashmla_metadata_serial_record_loop_outside_qualified_scope")
            extra += (metadata_limit,)
        main_drain_s = drain_cycles / hardware.nominal_sm_freq_hz if role == "attention_combine" else 0.0
        replayed = graph_replayed_launch(kernel)
        # Distinct requests can produce identical physical stages after
        # masking. Retain their full schedules and compare the actual work
        # only after resolving every live operand, launch and dependency.
        work_fields = None
        if prices is not None:
            work_fields = (role, kernel.variant, replayed, source_snapshot(launch),
                tuple(demand.items()), write, extra)
            key = (_packed_glm_stage_prediction, *work_fields, floor, main_drain_s)
            if key in prices:
                predictions.append((role, prices[key]))
                continue
        inp, source = _packed_stage_input(kernel, hardware, launch, demand, write,
            limits, extra, replayed, work_fields)
        prediction = _packed_glm_stage_prediction(inp, hardware, launch, floor, main_drain_s, source)
        if prices is not None:
            prices[key] = prediction
        predictions.append((role, prediction))
    return sum_serial_kernel_costs(predictions)


def _packed_window_spans(q_lens, kv_lens, capacity):
    """Conditional packed request spans, in BF16 cache rows, for this step.

    Store each request's union of active causal rows in a disjoint extent.
    A ready int32 (first, length) descriptor selects each query's span. This
    is a reference addressing contract, not a native KV page allocator.
    """
    spans = []
    base = 0
    for q, kv in zip(q_lens, kv_lens, strict=True):
        before = kv - q
        first = max(0, before + 1 - capacity)
        for end in range(before + 1, kv + 1):
            begin = max(0, end - capacity)
            spans.append((base + begin - first, end - begin))
        base += kv - first
    if base >= 2**31:
        raise NotImplementedError("packed window reference requires signed INT32 cache row offsets")
    return tuple(spans), base


def _bf16_sparse_stage_work(kernel, *, layout, build_indices, paired_warpgroups=False, implicit_window=False, remap_writes_tail=False):
    spec_decode = (kernel.variant == "dsa_sparse_decode" and "mathematical_program" in kernel.attributes
        and kernel.attributes["mathematical_program"] == "bf16_latent_specdecode_v1")
    if spec_decode:
        # K draft rows are priced as real attention rows; acceptance/rollback
        # policy is a serving-level fact, not a cheaper sparse decode.
        if any(q != shape_q for q, shape_q in zip(kernel.attributes["q_lens"],
                (kernel.shape["q_len"],) * len(kernel.attributes["q_lens"]))):
            raise ValueError("BF16 sparse specdecode requires uniform verify rows")
    elif kernel.variant == "dsa_sparse_decode" and any(q != 1 for q in kernel.attributes["q_lens"]):
        raise ValueError("BF16 sparse source work requires its explicit GLM phase geometry")
    q_lens, kv_lens = kernel.attributes["q_lens"], kernel.attributes["kv_lens"]
    rows = sum(q_lens)
    heads, qk, value = (kernel.shape[name] for name in
        ("num_query_heads", "qk_head_dim", "v_head_dim"))
    topk = kernel.attributes["topk_capacity"]
    if (qk, value) != (576, 512):
        raise ValueError("BF16 sparse source work requires latent576/value512 geometry")
    padded = -(-heads // 64) * 64
    packs = padded // 64
    # selected_kv_lens is the selected cardinality per request; every causal
    # query row of the request attends its own selected set (source wrapper
    # pads and loops rows). Specdecode and ordinary decode therefore use the
    # same per-query causal count with top-k capacity; the q1 reused-topk
    # program keeps its explicit historical selected_kv_lens.
    if kernel.variant == "dsa_sparse_decode" and not spec_decode:
        selected_lengths = kernel.attributes["selected_kv_lens"]
        selected = sum(selected_lengths)
    else:
        selected = causal_attention_pairs(q_lens, kv_lens, capacity=topk)
        selected_lengths = tuple(min(topk, kv - q + offset + 1)
            for q, kv in zip(q_lens, kv_lens, strict=True) for offset in range(q))
    tiles = 0
    issued_tiles = 0
    for count in selected_lengths:
        panels = -(-count // 64)
        tiles += panels * packs
        # At the vLLM0.30 FlashMLA pin, phase1.cuh runs WG0 and WG1
        # unconditionally in its block_idx += 2 loop. Both groups issue
        # MMA and process mask slots, even if the second panel is empty.
        issued_tiles += (panels + panels % 2) * packs
    pairs = issued_tiles * 64 * 64 if paired_warpgroups else selected * padded
    index_bytes = 4 * (issued_tiles * 64 if paired_warpgroups else selected)
    count_bytes = 4 * rows * (packs if paired_warpgroups else 1)
    span_bytes = 0
    window_address_alu = 0
    if implicit_window:
        if not paired_warpgroups or build_indices:
            raise ValueError("packed causal window requires paired reference tiles without FlashMLA indices")
        spans, window_rows = _packed_window_spans(q_lens, kv_lens, topk)
        if tuple(length for _, length in spans) != tuple(selected_lengths):
            raise ValueError("packed window span lengths disagree with the active causal keys")
        span_bytes = rows * packs * 8
        window_address_alu = rows * packs + 64 * issued_tiles + 2 * selected * packs
        index_bytes = count_bytes = 0
    output_rows = rows * padded
    stages = []
    if layout not in ("contiguous_unpadded", "caller_padded_head_backing"):
        raise ValueError(f"unknown DSA sparse Q input layout: {layout!r}")
    if layout == "caller_padded_head_backing" and kernel.attributes["source_q_backing_heads"] != padded:
        raise ValueError("BF16 sparse caller backing must cover the actual padded head count")
    # The verify-window q_concat_buffer already carries the 64-head backing,
    # so the padded layout needs no extra Q padding copy stage.
    q_padding_copy = (heads < padded and layout == "contiguous_unpadded")
    if q_padding_copy:
        stages.append({"stage": "q_padding_copy", "demand": _zero_demand(),
            "read_write_bytes": {"read": rows * heads * qk * 2,
                "write": rows * heads * qk * 2}})
    if build_indices:
        if not remap_writes_tail:
            stages.append({"stage": "index_sentinel_fill", "demand": _zero_demand(),
                "read_write_bytes": {"read": 0, "write": rows * topk * 4}})
        # _remap_tiling uses one program for a power-of-two width; other
        # widths have one atomic count reservation per 128-index tile.
        groups = topk // 128 if paired_warpgroups and topk & (topk - 1) else 1
        counters = rows * groups * 4
        # Each program reads one request ID and each racing tile also
        # reads the atomic counter. Only the compacted valid prefix is written.
        read = 4 * (rows * topk + selected) + counters * (1 + (groups > 1))
        write = (selected if paired_warpgroups and not remap_writes_tail else rows * topk) * 4 + counters
        stages.append({"stage": "index_remap", "demand": _zero_demand(),
            "read_write_bytes": {"read": read, "write": write}})
    # Each consumer renormalizes its 256 output channels per panel; after
    # WG1 publishes the pair maximum WG0 rescales its half once more.
    online_rescale = issued_tiles * 64 * (value // 2) if paired_warpgroups else 0
    cross_rescale = issued_tiles // 2 * 64 * (64 + value // 2) if paired_warpgroups else 0
    final_scale = output_rows * value if paired_warpgroups else 0
    stages.extend((
        {"stage": "qk_and_max", "demand": _attention_demand(
            tensor=2 * pairs * qk, alu=pairs - output_rows + window_address_alu),
         "read_write_bytes": {"read": rows * padded * qk * 2
             + packs * selected * qk * 2 + index_bytes + count_bytes + span_bytes,
             "write": 0 if implicit_window else output_rows * 4}},
        {"stage": "softmax_and_lse", "demand": _attention_demand(
            fma=4 * pairs + online_rescale + cross_rescale + final_scale, sfu=pairs + 2 * output_rows),
         "read_write_bytes": {"read": 0, "write": output_rows * 4}},
        {"stage": "pv_and_output", "demand": _attention_demand(
            tensor=2 * pairs * value),
         "read_write_bytes": {"read": 0, "write": output_rows * value * 2}},
    ))
    return {"stages": stages, "selected_pairs": selected, "selected_lengths": selected_lengths,
        "padded_score_pairs": pairs, "padded_heads": padded,
        "selected_kv_read_bytes": packs * selected * qk * 2,
        "index_state_read_bytes": index_bytes,
        "valid_count_read_bytes": count_bytes,
        "window_span_read_bytes": span_bytes,
        **({"window_spans": spans, "window_cache_rows": window_rows} if implicit_window else {}),
        "score_and_lse_write_bytes": (1 if implicit_window else 2) * output_rows * 4,
        "output_backing_write_bytes": output_rows * value * 2,
        "analytical_live_capacity_bytes": (rows * padded * qk * 2 + (rows * 8 if implicit_window else rows * topk * 4)
            + (1 if implicit_window else 2) * output_rows * 4 + output_rows * value * 2),
        "capacity_scope": "per-layer padded Q/index/LSE/output backing; not allocator peak",
        "selected_kv_tiles": tiles, "phase1_issued_kv_tiles": issued_tiles,
        "limitations": ("serial_source_stage_roofline_not_native_tile_overlap",
            "one_shared_bf16_cache_payload_read_per_selected_row_and_head_pack",
            "cache_residency_and_paged_transaction_counts_not_observed",
            "capacity_bound_padded_heads_not_live_head_only_math")}


def _bf16_sparse_sm_rate(hardware, role):
    resource = hardware.resource_by_role(role)
    rate = resource.effective_capacity(1, sm_freq_hz=hardware.nominal_sm_freq_hz,
        dram_freq_hz=hardware.nominal_dram_freq_hz)
    return rate / hardware.num_compute_units if resource.scope == "shared" else rate


def _bf16_sparse_helper_alu(role, launch, read, topk):
    if role == "index_remap":
        width = topk if launch.grid[1] == 1 else 128
        lanes = width * launch.grid_size
        # Page division/offset, validity tests, slot MAD, prefix, reduction.
        return 7 * lanes + 2 * (lanes - launch.grid_size)
    if role == "q_padding_copy":
        # One input and one output TensorIterator offset per BF16 value.
        return 2 * (read // 2)
    if role in ("index_sentinel_fill", "valid_count_zero"):
        return 0
    raise ValueError(f"unknown BF16 sparse helper {role!r}")


def _bf16_sparse_helper_floor_ns(role, launch, read, write, hardware, topk):
    active = min(launch.grid_size, hardware.num_compute_units)
    l2 = active * _bf16_sparse_sm_rate(hardware, "l2_cache")
    alu = active * _bf16_sparse_sm_rate(hardware, "compute_alu")
    work = _bf16_sparse_helper_alu(role, launch, read, topk)
    return (read / l2 + work / alu + write / l2) * 1e9


def _bf16_sparse_phase1_floor_ns(selected_lengths, head_packs, hardware, *, implicit_window, qk_dim=576, sink=False):
    """SM90 sparse phase1.cuh, with one CTA resident per SM.

    The two 64-row BF16 KV buffers occupy 128 or 144 KiB. The 256 consumer
    threads request 216 registers/thread and the 128 producers request 72,
    also precluding two resident CTAs. Both consumers share the SM Tensor
    and scalar pipelines. Each owns half of the 512 output channels.
    """
    if qk_dim not in (512, 576) or type(sink) is not bool:
        raise ValueError("SM90 sparse phase1 requires D_QK=512/576 and explicit sink presence")
    right_width = qk_dim - 256
    sm_count = int(hardware.num_compute_units)
    active = min(sm_count, len(selected_lengths) * head_packs)

    tensor, alu, fma, sfu, ingress = (_bf16_sparse_sm_rate(hardware, role) for role in (
        "compute_tensor", "compute_alu", "compute_fma", "compute_sfu", "l2_cache"))
    q_bytes = 64 * qk_dim * 2
    panels = 64 * 64
    # Each warpgroup owns 64 rows x 256 values and all 4096 scores of
    # its own panel. The explicit cross-WG scale converts WG0 to WG1's max.
    online = panels / alu + (panels + 64) / sfu + (4 * panels + 64 * 256) / fma
    cross = 64 / sfu + (panels + 64 * 256) / fma
    half_pv = 2 * panels * 256 / tensor
    final = 64 * 512 / fma + 2 * 64 / sfu + 64 * (512 * 2 + 8) / ingress

    if implicit_window:
        # The reference wrapper emits only output and LSE. There is no
        # FlashMLA max_logits return or topk_length argument in this ABI.
        final -= 64 * 4 / ingress
    if sink:
        # phase1.cuh::store_O adds exp2(sink*log2(e) - row_max) to
        # the row denominator. PV output scaling is already in final.
        final += 64 * (4 / ingress + 1 / sfu + 3 / fma)

    def cta_seconds(selected):
        # Copy order of phase1's producer: K0L, K1R, K0R, K1L. The
        # finite half-buffer free barriers are raised by the corresponding
        # local/remote PV. Stage times are seconds from this CTA's issue.
        producer = tensor_ready = scalar_ready = 0.0
        free_0l = free_1r = free_0r = free_1l = 0.0
        q_ready = q_bytes / ingress
        if implicit_window:
            # One elected lane reads the query's ready {first,count}
            # descriptor (one cold 32-byte sector). Its loaded base and
            # the CTA's fixed BF16 row stride determine every KV address.
            producer = 32 / ingress + 1 / alu
        for start in range(0, selected, 128):
            valid0 = min(64, selected - start)
            valid1 = min(64, selected - start - valid0)
            if implicit_window:
                # Logical row predicate for both panels, plus one base+row
                # and one scaled address for each valid cache row.
                producer += (128 + 2 * (valid0 + valid1)) / alu
            else:
                producer += (128 * 4 + (4 if start == 0 else 0)) / ingress
            k0l = max(producer, free_0l) + valid0 * 256 * 2 / ingress
            k1r = max(k0l, free_1r) + valid1 * right_width * 2 / ingress
            k0r = max(k1r, free_0r) + valid0 * right_width * 2 / ingress
            producer = max(k0r, free_1l) + valid1 * 256 * 2 / ingress
            tensor_ready = max(q_ready, tensor_ready, k0l) + 2 * panels * 256 / tensor
            tensor_ready = max(tensor_ready, k1r) + 2 * panels * right_width / tensor
            qk0 = max(tensor_ready, k0r) + 2 * panels * right_width / tensor
            qk1 = max(qk0, producer) + 2 * panels * 256 / tensor
            online0 = max(qk0, scalar_ready, producer) + online
            online1 = max(online0, qk1) + online
            free_0l = max(online0, qk1) + half_pv
            # WG0 publishes its renormalized S0, WG1 publishes S1 after
            # its local PV. Each then consumes its peer's scores.
            scalar_ready = max(free_0l, online1) + cross
            free_1r = max(free_0l, online1) + half_pv
            free_0r = max(free_1r, scalar_ready) + half_pv
            free_1l = max(free_0r, scalar_ready) + half_pv
            tensor_ready = free_1l
        return max(q_ready, tensor_ready, scalar_ready) + final

    free_sms = [0.0] * active
    row_services = {}
    for selected in selected_lengths:
        if selected not in row_services:
            row_services[selected] = cta_seconds(selected)
        for _ in range(head_packs):
            heapreplace(free_sms, free_sms[0] + row_services[selected])
    return max(free_sms) * 1e9


def _bf16_sparse_tiled_prediction(kernel, hardware, *, method):
    """Price one source-shaped CTA per query/head pack and a whole 64-key MMA panel.

    Both 64-key panels in each warpgroup pair issue their dot products. KV
    payload uses valid indices only. The main kernel fuses QK, online
    normalization and PV; those internal roles pay a single launch.
    """
    from astermind.engine.compute.uni3sim.src.kernel.kernel_base import predict
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import PhysicalTransferConfig
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics

    attrs = kernel.attributes
    packed_prefill = "packed_sparse_program" in attrs and attrs["packed_sparse_program"] == "sm90_fp8_bf16_prefill"
    tile_model = None if packed_prefill else attrs["sparse_tile_model"]
    window = tile_model == "sm90_bf16_causal_window_reference"
    reference = tile_model == "flashmla_sm90_bf16_reference"
    kimi_remap = tile_model == "kimi_k31_single_tile_remap_bf16_core_reference"
    if packed_prefill:
        work = _bf16_sparse_stage_work(kernel, layout="contiguous_unpadded", build_indices=True, paired_warpgroups=True)
        scope = ("vllm_030_packed_KV_upconversion_then_BF16_sparse_prefill",
            "workspace_chunk_remap_service_priced_per_query_group")
    elif window:
        work = _bf16_sparse_stage_work(kernel, layout=attrs["source_q_input_layout"], build_indices=False,
            paired_warpgroups=True, implicit_window=True)
        scope = ("conditional_GLM_loop_packed_BF16_window_reference_provider_unverified",
            "ready_INT32_first_and_count_per_query_disjoint_request_spans",
            "reference_KV_addresses_affine_no_global_DSA_page_table_or_topk_buffer",
            "physical_window_allocator_span_preparation_and_interstep_relocation_unbound",
            "paired_warpgroup_tile_schedule_assumed_for_reference_not_FlashMLA_ABI")
    elif kimi_remap:
        work = _bf16_sparse_stage_work(kernel, layout=attrs["source_q_input_layout"], build_indices=True,
            paired_warpgroups=True, remap_writes_tail=True)
        scope = ("kimi_k31_single_tile_compaction_with_owned_tail",
            "kimi_k31_flashmla_b18ed744_sm90_d576_phase1_source_geometry",
            "FlashMLA_backend_conditional_runtime_binary_unobserved",
            "decode_remap_wait_required_cross_stream_overlap_unobserved",
            "physical_block_table_cache_residency_unobserved")
    elif reference:
        work = _bf16_sparse_stage_work(kernel, layout="contiguous_unpadded", build_indices=False, paired_warpgroups=True)
        scope = ("conditional_bf16_flashmla_core_reference_provider_unverified",
            "logical_to_physical_index_conversion_and_cache_indices_unbound")
    else:
        work = _bf16_sparse_stage_work(kernel, layout=attrs["source_q_input_layout"],
            build_indices=attrs["source_index_remap_state"] == "build_current_indices", paired_warpgroups=True)
        scope = ("vllm_030_bf16_flashmla_source_geometry",)
    limits = scope + ("selected_kv_payload_cold_per_head_pack_physical_cache_reuse_unknown",
        "per_sm_shared_ingress_share_register_issue_and_barrier_latency_analytical")
    stages = {stage["stage"]: stage for stage in work["stages"]}
    predictions = []
    for role, launch in kernel.source_launches:
        if isinstance(launch, PhysicalTransferConfig):
            copy = KernelSpec(kind=KernelType.MEMCPY, hardware_id=kernel.hardware_id, transfer=launch)
            result = predict(copy, hardware, method)
            if method == "two_step":
                diag = PredictionDiagnostics({}, (), (), (), None, ("memcpy",), "partial", scope)
                result = replace(result, diagnostics=diag)
            predictions.append((role, result))
            continue
        if role == "prefill_kv_upconvert":
            rows = sum(attrs["kv_lens"])
            read, write = rows * 656 + launch.grid_size * 4, rows * 576 * 2
            compute = _attention_demand(fma=rows * 512, alu=rows * 512)
        elif role == "attention_main":
            parts = [stages[name] for name in ("qk_and_max", "softmax_and_lse", "pv_and_output")]
            compute = {resource: sum(stage["demand"][resource] for stage in parts)
                for resource in parts[0]["demand"]}
            read = sum(stage["read_write_bytes"]["read"] for stage in parts)
            write = sum(stage["read_write_bytes"]["write"] for stage in parts)
        elif role == "valid_count_zero":
            compute, read, write = _zero_demand(), 0, sum(attrs["q_lens"]) * 4
        else:
            stage = stages[role]
            compute = stage["demand"]
            read, write = (stage["read_write_bytes"][direction] for direction in ("read", "write"))
        if method == "operator_roofline":
            # Source role-uses may revisit a physical KV row or page-table word.
            # Only distinct inputs constrain HBM under an initial cache scope.
            rows, capacity = sum(attrs["q_lens"]), attrs["topk_capacity"]
            if role == "attention_main":
                distinct_kv = work["window_cache_rows"] if window else max(work["selected_lengths"])
                metadata = (8 * rows if window else 4 * (rows + work["selected_pairs"]))
                read = 2 * 576 * (rows * work["padded_heads"] + distinct_kv) + metadata
            elif role == "index_remap":
                # Every row owns its full local indices, request ID, valid output
                # prefix and count. Physical block-table entries may alias.
                read = 4 * (rows * (capacity + 1) + int(work["selected_pairs"] > 0))
                write = 4 * (rows + (rows * capacity if kimi_remap else work["selected_pairs"]))
            if role not in ("attention_main", "prefill_kv_upconvert"):
                compute = _attention_demand(alu=_bf16_sparse_helper_alu(role, launch, read, capacity))
            predictions.append((role, gpu_cache_scope_roofline(kernel, hardware, compute, read, write)))
            continue
        demand = build_forward_demand(read + write, read + write, role != "attention_main", compute)
        inp = build_aggregate_gpu_input(kernel, hardware, demand, launch=launch,
            write_l2_bytes=write, write_dram_bytes=write, limitations=limits)
        if role == "attention_main":
            floor_ns = _bf16_sparse_phase1_floor_ns(work["selected_lengths"],
                work["padded_heads"] // 64, hardware, implicit_window=window)
            inp = replace(inp, execution_time_floor_ns=floor_ns, support_level="partial",
                limitations=inp.limitations + ("two_consumer_warpgroups_four_half_panel_release_dependencies",
                    "one_resident_cta_per_sm_ragged_query_row_schedule"))
        elif role == "prefill_kv_upconvert":
            inp = replace(inp, support_level="partial", limitations=inp.limitations +
                ("packed_KV_page_lookup_and_HBM_residency_unmeasured",))
        else:
            floor_ns = _bf16_sparse_helper_floor_ns(role, launch, read, write, hardware, attrs["topk_capacity"])
            inp = replace(inp, execution_time_floor_ns=floor_ns, support_level="partial",
                limitations=inp.limitations + ("sparse_helper_cta_geometry_and_ordered_semantic_service",))
        predictions.append((role, PerformanceFormula(hardware).predict_kernel(inp)))
    return sum_serial_kernel_costs(predictions)


def dsa_sparse_decode_source_stage_work(kernel: KernelSpec, hardware):
    return dsa_sparse_source_stage_work(kernel, hardware)


def _zero_demand():
    return {role: 0 for role in ("compute_tensor", "compute_vector", "compute_fma",
        "compute_alu", "compute_reduction", "compute_sfu")}


def _attention_demand(tensor=0, fma=0, sfu=0, alu=0):
    return {"compute_tensor": tensor, "compute_vector": 0, "compute_fma": fma,
        "compute_alu": alu, "compute_reduction": 0, "compute_sfu": sfu}


def _dsa_model(kernel: KernelSpec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import sparse_attention_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import sparse_attention_source_demands
    source = sparse_attention_source_demands(
        sparse_attention_memory_access_program(kernel, hardware), expected_kernel=kernel)
    query_tokens, heads, qk_dim, value_dim, pairs = source["geometry"]
    read_bytes, output_bytes = float(source["read_bytes"]), float(source["write_bytes"])
    tensor_flops = float(
        2 * pairs * heads * (qk_dim + value_dim))
    score_elements = float(pairs * heads)
    flops = {
        "compute_tensor": tensor_flops,
        "compute_fma": 3.0 * score_elements,
        "compute_reduction": score_elements,
        "compute_sfu": score_elements,
        "compute_alu": float(pairs * heads),
    }
    total_bytes = read_bytes + output_bytes
    demand = build_forward_demand(total_bytes, total_bytes, True, flops)
    inp = build_aggregate_gpu_input(
        kernel,
        hardware,
        demand,
        write_l2_bytes=output_bytes,
        write_dram_bytes=output_bytes,
        limitations=(
            "flashmla_sparse_tile_pipeline_schedule_unavailable",
            "selected_kv_cache_reuse_unavailable",
            "sm90_source_execution_projected_on_sm80",
            "production_duration_calibration_not_used",
        ),
    )
    return inp, total_bytes


def _dsv4_has_compressed(kernel):
    if "compressed_tier" in kernel.attributes:
        return kernel.attributes["compressed_tier"] is True
    if "compressed_tier" in kernel.shape:
        return kernel.shape["compressed_tier"] != 0
    return kernel.shape["compress_ratio"] > 1


def _dsv4_pair_counts(kernel: KernelSpec):
    """Per-row causal capacity, preserving the selected-ID evidence scope."""
    ratio = kernel.shape["compress_ratio"]
    q_lens, kv_lens = kernel.attributes["q_lens"], kernel.attributes["kv_lens"]
    if ("mathematical_program" in kernel.attributes and kernel.attributes["mathematical_program"]
            == "vllm_0_30_dspark_swa_noncausal_softmax_v1"):
        # ComputeDSparkNoncausalSWAIndicesKernel uses one block-anchored
        # trailing window plus EVERY draft query, including future rows.
        return {"compressed": 0, "swa": sum(q * live
            for q, live in zip(q_lens, kernel.attributes["swa_kv_lens"], strict=True))}
    selected = kernel.attributes["selected_kv_lens"]
    if kernel.attributes["compressed_selection"] == "all_completed_states":
        capacities = (kernel.attributes["topk_capacity"],) * len(q_lens)
    else:
        capacities = selected
    has_compressed = _dsv4_has_compressed(kernel)
    compressed = sum(min(capacity, position // ratio)
        for q, kv, capacity in zip(q_lens, kv_lens, capacities, strict=True)
        for position in range(kv - q + 1, kv + 1)) if has_compressed else 0
    swa = causal_attention_pairs(q_lens, kv_lens, capacity=kernel.shape["window_size"])
    return {"compressed": compressed, "swa": swa}


def dsv4_attention_source_inputs(kernel: KernelSpec):
    """Known V4 wrapper inputs, without inventing the FlashMLA callee work."""
    if kernel.kind is not KernelType.SPARSE_ATTN or kernel.variant not in ("dsv4_sparse_prefill", "dsv4_sparse_decode"):
        raise ValueError("V4 attention source inputs require sparse prefill or decode")
    heads = kernel.shape["num_query_heads"]
    return {"attention_sink": {"dtype": "fp32", "elements": heads, "bytes": 4 * heads, "access": "read",
            "scope": "unique per-layer/per-rank parameter input, not per-query reload count"},
        "sink_initialization": "padded heads initialized to -inf; live slots loaded from checkpoint",
        "checkpoint_content_bound": False, "numerical_callee_work_bound": False, "actual_provider_bound": False}


def dsv4_attention_roofline_work(kernel: KernelSpec):
    """Useful scaled-QK, sink softmax and PV mathematical program.

    The independent vLLM _flash_mla_eager reference concatenates one sink
    before softmax, then excludes its probability from PV. The explicit
    baseline decomposes softmax into max, shift, exp, sum and division; it
    does not select an online/native implementation or FP32 reduction order.
    Floating max comparisons are typed actions, not INT32 ALU instructions.
    """
    if (kernel.kind is not KernelType.SPARSE_ATTN or kernel.variant not in (
            "dsv4_sparse_prefill", "dsv4_sparse_decode") or kernel.dtype != "bf16"):
        raise ValueError("V4 attention math requires its BF16 sparse source program")
    counts = _dsv4_pair_counts(kernel)
    # The eager reference pads the Q/output buffers to a head pack. Without
    # a bound attention kernel, only the live TP heads require QK and PV.
    heads = (kernel.attributes["live_query_heads"] if kernel.launch is None
             and "live_query_heads" in kernel.attributes else kernel.shape["num_query_heads"])
    gather_values = (dsv4_prefill_gather_logical_work(kernel)["common_useful_fp_multiply_values"]
        if kernel.variant == "dsv4_sparse_prefill" else 0)
    return _dsv4_attention_arithmetic(kernel, counts, heads, gather_values)


def _dsv4_attention_arithmetic(kernel, counts, heads, gather_values):
    rows = sum(kernel.attributes["q_lens"]) * heads
    pairs = sum(counts.values()) * heads
    qk, value = kernel.shape["qk_head_dim"], kernel.shape["v_head_dim"]
    softmax_values = pairs + rows
    primitives = {"qk_dot_flops": 2 * pairs * qk, "qk_scale_multiply": pairs,
        "softmax_shift_subtract": softmax_values, "softmax_exp": softmax_values,
        "softmax_sum_add": pairs, "softmax_normalize_divide": softmax_values,
        "pv_dot_flops": 2 * pairs * value, "gather_dequant_multiply": gather_values}
    return {"pair_capacities": counts, "score_pairs": pairs, "softmax_rows": rows,
        "softmax_values_including_sink": softmax_values, "mathematical_primitives": primitives,
        "typed_actions": {"fp32_softmax_max_comparisons": pairs},
        "demand": {"compute_tensor": primitives["qk_dot_flops"] + primitives["pv_dot_flops"],
            "compute_vector": 0, "compute_reduction": 0,
            "compute_fma": primitives["qk_scale_multiply"] + primitives["softmax_shift_subtract"]
                + primitives["softmax_sum_add"] + primitives["softmax_normalize_divide"] + gather_values,
            "compute_sfu": primitives["softmax_exp"], "compute_alu": 0},
        "softmax_decomposition": "stable normalized exponentials with one division per output; mathematical baseline, not selected library instructions",
        "actual_provider_bound": False,
        "limitations": (("declared DSpark all-valid block-anchored window plus all query rows; physical indices unbound"
                if "mathematical_program" in kernel.attributes and kernel.attributes["mathematical_program"]
                    == "vllm_0_30_dspark_swa_noncausal_softmax_v1"
                else "per-row selected causal capacities, not checkpoint top-k IDs"),
            "live query heads" if heads < kernel.shape["num_query_heads"] else "full query-head source geometry",
            "typed max and address/selection services unpriced; no finite-precision equivalence asserted",
            "existing memory role-use projection, not observed physical traffic")}


def _dsv4_cache_scope_roofline(kernel, hardware):
    """Useful attention over distinct packed records, then a dispatched bound.

    The SWA and compressed caches are separate allocations. The physical pages
    of different requests may alias. Within a request the SWA union is known,
    while unknown top-k IDs guarantee only the largest declared row cardinality.
    QK and PV consume the same latent record. Seven scale bytes are meaningful
    on SM90; the eighth byte in its 584-byte storage is padding.
    """
    attrs, shape = kernel.attributes, kernel.shape
    queries, lengths = attrs["q_lens"], attrs["kv_lens"]
    tokens = sum(queries)
    dspark = ("mathematical_program" in attrs
        and attrs["mathematical_program"] == "vllm_0_30_dspark_swa_noncausal_softmax_v1")
    swa = (attrs["swa_kv_lens"] if dspark else tuple(q + min(kv - q, shape["window_size"] - 1)
        for q, kv in zip(queries, lengths, strict=True)))
    counts = _dsv4_pair_counts(kernel)
    compressed = attrs["selected_kv_lens"] if _dsv4_has_compressed(kernel) else (0,) * len(queries)
    if attrs["compressed_selection"] == "candidate_upper_bound" and shape["compress_ratio"] != 128:
        # C128 always enumerates its completed states. An indexer candidate
        # capacity alone cannot guarantee any valid compressed ID.
        counts["compressed"] = 0
        compressed = (0,) * len(queries)
    rows = max(swa) + max(compressed)
    padded_heads = shape["num_query_heads"]
    live_heads = attrs["live_query_heads"] if "live_query_heads" in attrs else padded_heads
    qk_dim, value_dim = shape["qk_head_dim"], shape["v_head_dim"]
    if kernel.launch is not None:
        from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import sparse_attention_memory_access_program
        from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import v4_sparse_source_demands
        source = v4_sparse_source_demands(sparse_attention_memory_access_program(kernel, hardware),
            expected_kernel=kernel)
        tokens, padded_heads, qk_dim, value_dim, _ = source["geometry"]
    q_width, v_width = 2 * qk_dim, 2 * value_dim
    math_work = _dsv4_attention_arithmetic(kernel, counts, live_heads, 0)
    useful = gpu_cache_scope_roofline(kernel, hardware, math_work["demand"],
        tokens * live_heads * q_width + rows * 583 + 4 * live_heads,
        tokens * live_heads * v_width)
    if kernel.launch is None:
        return useful

    # Required traffic of the source kernel sequence. Charge SM/L2 interfaces
    # for materialized intermediates; a consumer does not imply a DRAM miss.
    # This bound uses port ceilings with no launch/latency charges.
    rates = hardware.memory_subsystem
    read_rate, write_rate = (rates[name] for name in
        ("roofline_l2_read_peak_bytes_per_s", "roofline_l2_write_peak_bytes_per_s"))
    prefill = kernel.variant == "dsv4_sparse_prefill"
    kv_read = (sum(swa) + sum(compressed)) * q_width if prefill else rows * 583
    attention_reads = tokens * padded_heads * q_width + kv_read + 4 * padded_heads
    attention_writes = tokens * padded_heads * v_width
    dispatched_work = _dsv4_attention_arithmetic(kernel, counts, padded_heads, 0)
    body = max(roofline_ns(dispatched_work["demand"], hardware, 0) * 1e-9,
               attention_reads / read_rate, attention_writes / write_rate)
    if prefill:
        gather = dsv4_prefill_gather_logical_work(kernel)
        gather_rows = sum(gather["gathered_rows"].values())
        # Each gathered BF16 row is produced in the request's own workspace.
        # Separate chunks may reuse addresses after the prior consumer finishes.
        body += gather_rows * q_width / write_rate
        indices = gather["index_materialization"]
        if indices["fill"] is not None:
            body += indices["fill"]["write_bytes"] / write_rate
        body += 4 * (sum(counts.values()) + tokens) / write_rate
    return replace(useful, dispatched_roofline_s=max(useful.t_total_s, body))


def dsv4_attention_mathematical_work(kernel: KernelSpec):
    """Ideal sparse math and logical operand-role bytes, without native splits.

    Uses the existing useful softmax and source gather/index ledgers. No
    split/combine temporary or physical DRAM/head-pack reload is inferred.
    Retain the declared padded Q/output payloads separately from live-head
    arithmetic. Packed records use the configured 528 or 584 bytes.
    """
    work = dsv4_attention_roofline_work(kernel)
    heads, qk, value = (kernel.shape[key] for key in ("num_query_heads", "qk_head_dim", "v_head_dim"))
    tokens = sum(kernel.attributes["q_lens"])
    payload = {"query": 2 * tokens * heads * qk, "output": 2 * tokens * heads * value,
        "sink": dsv4_attention_source_inputs(kernel)["attention_sink"]["bytes"]}
    pairs = sum(work["pair_capacities"].values())
    record_bytes = kernel.shape["compressed_state_bytes"]
    if kernel.variant == "dsv4_sparse_prefill":
        gather = dsv4_prefill_gather_logical_work(kernel)
        rows = sum(gather["gathered_rows"].values())
        indices = gather["index_materialization"]
        payload.update(cache_records=rows * record_bytes, gathered_write=gather["workspace"]["write_bytes"],
            shared_kv_role_reads=2 * pairs * (qk + value),
            indices=indices["source_read_role_bytes"] + indices["source_write_role_bytes"])
    else:
        indices = dsv4_decode_attention_index_inputs(kernel)
        payload.update(cache_record_role_reads=pairs * record_bytes,
            indices=indices["source_logical_consumer_read_bytes"])
        if _dsv4_has_compressed(kernel) and kernel.shape["compress_ratio"] in (1, 2, 4):
            # V4.1 C1/C2 and V4 C4 convert all local indices to page slots.
            # The attention consumer above already owns the active reads.
            mapping = dsv4_decode_index_materialization_work(kernel)
            consumer = mapping["attention_consumer"]
            payload["indices"] += (mapping["source_read_role_bytes"] + mapping["source_write_role_bytes"]
                - consumer["indices_read_bytes"] - consumer["lengths_read_bytes"])
    return {**work, "payload_bytes": payload, "logical_bytes": sum(payload.values()),
        "native_splits_bound": False, "physical_traffic_bound": False}


def dsv4_prefill_index_materialization_work(kernel: KernelSpec):
    """The source fill, combine producer, and attention consumer are distinct.

    The allocating helper fills the aligned INT32 output with -1. Both V4
    and V4.1 FlashMLA supply arena views for live indices and lengths.
    The 256-worker/request Triton
    source reads five INT32 metadata scalars per worker before its loop.
    These are source role uses, not unique footprint or observed DRAM.
    """
    if kernel.kind is not KernelType.SPARSE_ATTN or kernel.variant != "dsv4_sparse_prefill":
        raise ValueError("V4 prefill index materialization requires sparse prefill")
    tokens = sum(kernel.attributes["q_lens"])
    requests = len(kernel.attributes["q_lens"])
    topk = kernel.attributes["topk_capacity"] if _dsv4_has_compressed(kernel) else 0
    capacity = -(-(topk + kernel.shape["window_size"]) // 128) * 128
    pairs = _dsv4_pair_counts(kernel)
    entries = pairs["compressed"] + pairs["swa"]
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import uses_v41_prefill_index_workspace
    workspace = uses_v41_prefill_index_workspace(kernel.attributes)
    fill_bytes = 0 if workspace else 4 * tokens * capacity
    metadata_bytes = requests * 256 * 5 * 4
    producer_read = 4 * pairs["compressed"] + metadata_bytes
    producer_write = 4 * (entries + tokens)
    consumer_read = 4 * (entries + tokens)
    return {
        "source": ("vllm/models/deepseek_v41/common/ops/cache_utils.py:combine_topk_swa_indices/CombineTopkSwaIndicesKernel.kernel"
            if workspace and kernel.shape["compress_ratio"] in (1, 2) else
            "vllm/models/deepseek_v4/common/ops/cache_utils.py:combine_topk_swa_indices/CombineTopkSwaIndicesKernel.kernel"),
        "combined_capacity_per_query": capacity, "active_entries": pairs,
        "fill": None if workspace else {"dtype": "int32", "value": -1, "write_bytes": fill_bytes},
        "combine": {"metadata_dtype": "int32", "workers_per_request": 256,
                    "metadata_read_role_bytes": metadata_bytes,
                    "input_topk_read_bytes": 4 * pairs["compressed"],
                    "active_indices_write_bytes": 4 * entries, "lengths_write_bytes": 4 * tokens},
        "attention_consumer": {"indices_dtype": "int32", "indices_read_bytes": 4 * entries,
                               "lengths_dtype": "int32", "lengths_read_bytes": 4 * tokens},
        "source_read_role_bytes": producer_read + consumer_read,
        "source_write_role_bytes": fill_bytes + producer_write,
        "dependencies": (() if workspace else ("fill_all_combined_indices",)) + (
            "combine_topk_and_swa", "flash_mla_reads_indices_and_lengths"),
        "indices_fill_and_active_store_alias": not workspace,
        "integer_control_and_actual_launch_services_complete": False,
        "scope": "pure-text causal all-valid index writes and reads; physical transactions and integer issue are separate",
    }


def dsv4_decode_index_materialization_work(kernel: KernelSpec):
    """C1/C2/C4 local-to-global producer and its attention consumer.

    The helper reads/stores the entire top-k width, including -1 entries.
    Only nonnegative local indices load the block table. Token validity
    changes the final length, not the index transformation or its stores.
    Short context and the explicit declared-cardinality domain have known
    counts. Unspecified scored-path masks/page reads remain symbolic; their
    existing capacity projection is separately labeled, not made exact.
    C128 builds its indices outside the per-layer wrapper and must not
    receive this per-layer charge. SWA-only layers have no local compressed
    indices and likewise reject.
    """
    ratio = kernel.shape["compress_ratio"] if kernel.kind is KernelType.SPARSE_ATTN else None
    has_compressed = (kernel.attributes["compressed_tier"]
        if "compressed_tier" in kernel.attributes else ratio is not None and ratio > 1)
    if (kernel.kind is not KernelType.SPARSE_ATTN
            or kernel.variant != "dsv4_sparse_decode"
            or ratio not in (1, 2, 4) or not has_compressed):
        raise ValueError("V4 decode index materialization requires compressed C1/C2/C4 sparse decode")
    tokens = sum(kernel.attributes["q_lens"])
    capacity = kernel.attributes["topk_capacity"]
    active = _dsv4_pair_counts(kernel)["compressed"]
    selection = kernel.attributes["compressed_selection"]
    exact_count = (active if selection in ("all_completed_states", "declared_causal_topk") else None)
    block_read_bytes = None if exact_count is None else 4 * exact_count
    full_entries = tokens * capacity
    # Candidate capacity alone does not assert the nonnegative mask count.
    # The separate declared-cardinality domain supplies that condition,
    # while retaining unknown actual IDs, page locations and physical traffic.
    producer_read = 4 * full_entries + 5 * tokens + (0 if block_read_bytes is None else block_read_bytes)
    producer_write = 4 * (full_entries + tokens)
    consumer_read = 4 * (active + tokens)
    return {
        "source": "vllm/models/deepseek_v4/common/ops/cache_utils.py:compute_global_topk_indices_and_lens/ComputeGlobalTopkIndicesAndLensKernel.kernel",
        "condition": "compressed C1/C2/C4 decode; pure text; all tokens valid; short-context, declared causal top-k cardinality, or candidate-capacity projection",
        "selection_cardinality_source": selection,
        "tokens": tokens, "topk_capacity": capacity, "nonnegative_input_entries": exact_count,
        "nonnegative_input_entry_capacity": active,
        "producer": {"local_indices_dtype": "int32", "local_indices_read_bytes": 4 * full_entries,
                     "token_to_request_dtype": "int32", "token_to_request_read_bytes": 4 * tokens,
                     "is_valid_token_dtype": "bool", "is_valid_token_read_bytes": tokens,
                     "block_table_dtype": "int32", "block_table_read_role_bytes": block_read_bytes,
                     "block_table_read_role_bytes_per_nonnegative_entry": 4,
                     "global_indices_dtype": "int32", "global_indices_write_bytes": 4 * full_entries,
                     "lengths_dtype": "int32", "lengths_write_bytes": 4 * tokens},
        "views": {"global_indices_shape": [tokens, capacity], "global_indices_strides_elements": [capacity, 1],
                  "consumer_shape": [tokens, 1, capacity], "consumer_view_allocates": False,
                  "local_and_global_indices_alias": False, "lengths_are_fresh": True,
                  "empty_allocations_are_zero_initialized": False},
        "source_program": {"slot": "block_table[request, local_index // block_size] * block_size + local_index % block_size",
                           "negative_index_output": -1, "block_table_load_mask": "offset < topk and local_index >= 0",
                           "invalid_token_masks_only_final_length": True,
                           "padded_source_lane_extent": tokens * (-(-capacity // 1024) * 1024),
                           "nonnegative_comparisons_per_padded_source_lane": 1,
                           "length": "count(local_index >= 0) if is_valid_token else 0"},
        "attention_consumer": {"indices_dtype": "int32", "indices_read_bytes": 4 * active,
                               "lengths_dtype": "int32", "lengths_read_bytes": 4 * tokens},
        "source_read_role_bytes": producer_read + consumer_read,
        "source_write_role_bytes": producer_write,
        "scored_block_table_reads_priced": selection == "declared_causal_topk",
        "consumer_index_read_scope": ("declared causal top-k cardinality; not observed IDs"
            if selection == "declared_causal_topk" else "existing causal selected-capacity projection; not observed IDs"),
        "dependencies": ["map_full_local_index_rows_and_count_lengths", "flash_mla_reads_global_indices_and_lengths"],
        "actual_selected_ids_or_page_table_bound": False, "integer_control_or_native_services_complete": False,
        "scope": "C1/C2/C4 full-width materialization with short-context/declared-cardinality role counts or an explicitly incomplete candidate projection; actual IDs/physical traffic and complete attention service remain unbound"}


def dsv4_decode_combine_work(kernel: KernelSpec, hardware):
    """No-split output ownership and the pinned combine template's math."""
    if kernel.kind is not KernelType.SPARSE_ATTN or kernel.variant != "dsv4_sparse_decode":
        raise ValueError("V4 split combine requires sparse decode")
    heads = kernel.shape["num_query_heads"]
    head_packs = heads // 64
    if head_packs <= 0 or hardware.num_compute_units % head_packs:
        raise ValueError("V4 split combine requires whole 64-head SM slots")
    slots = hardware.num_compute_units // head_packs
    lse_per_thread = -(-slots // 32)
    no_split_rows = sum(q for q, count in zip(
        kernel.attributes["q_lens"], kernel.attributes["split_counts"], strict=True) if count == 1)
    combined_rows = sum(q for q, count in zip(
        kernel.attributes["q_lens"], kernel.attributes["split_counts"], strict=True) if count > 1)
    combined_split_rows = sum(q * count for q, count in zip(
        kernel.attributes["q_lens"], kernel.attributes["split_counts"], strict=True) if count > 1)
    lanes = combined_rows * heads * 32
    return {
        "source": "FlashMLA 0eee43b csrc/kernels/smxx/decode/combine/combine.cu",
        "no_split_rows": no_split_rows,
        "combined_rows": combined_rows,
        "combined_split_rows": combined_split_rows,
        "lse_values_per_lane": lse_per_thread,
        "demand": {
            "compute_tensor": 0.0,
            "compute_vector": 0.0,
            "compute_reduction": 0.0,
            "compute_fma": float(2 * combined_split_rows * heads * kernel.shape["v_head_dim"]
                + lanes * (2 * lse_per_thread + 2)),
            "compute_sfu": float(lanes * (2 * lse_per_thread + 3)),
            "compute_alu": 0.0,
        },
        "typed_actions": {
            "fp32_max_comparisons": 2 * lanes * lse_per_thread,
            "bf16_output_conversions": combined_rows * heads * kernel.shape["v_head_dim"],
        },
        "scope": "actual split rows for output FMA and pinned split-bucket LSE expressions; no compiler instruction or dependency-latency claim",
    }


def _dsv4_no_split_partial_bytes(kernel: KernelSpec):
    rows = sum(q for q, count in zip(
        kernel.attributes["q_lens"], kernel.attributes["split_counts"], strict=True) if count == 1)
    return float(rows * kernel.shape["num_query_heads"] * (kernel.shape["v_head_dim"] * 4 + 4))


def dsv4_decode_attention_index_inputs(kernel: KernelSpec):
    """Typed index/length inputs of the two-tier decode attention call.

    This is the existing all-valid causal active-prefix projection, not a
    claim about FlashMLA's masked loads, replay or physical traffic. The C4
    local-to-global helper already charges its compressed consumer inputs;
    those bytes must not be added twice when exposing both input tiers.
    """
    if kernel.kind is not KernelType.SPARSE_ATTN or kernel.variant != "dsv4_sparse_decode":
        raise ValueError("V4 decode index inputs require sparse decode")
    tokens = sum(kernel.attributes["q_lens"])
    ratio, pairs = kernel.shape["compress_ratio"], _dsv4_pair_counts(kernel)
    operands = [{"role": "swa_indices", "dtype": "int32", "elements": pairs["swa"],
                 "bytes": 4 * pairs["swa"], "access": "read"},
                {"role": "swa_lengths", "dtype": "int32", "elements": tokens,
                 "bytes": 4 * tokens, "access": "read"}]
    has_compressed = _dsv4_has_compressed(kernel)
    if has_compressed:
        operands.extend([
            {"role": "compressed_indices", "dtype": "int32", "elements": pairs["compressed"],
             "bytes": 4 * pairs["compressed"], "access": "read"},
            {"role": "compressed_lengths", "dtype": "int32", "elements": tokens,
             "bytes": 4 * tokens, "access": "read"}])
    overlap = 4 * (pairs["compressed"] + tokens) if ratio == 4 else 0
    total = sum(operand["bytes"] for operand in operands)
    return {"operands": operands, "source_logical_consumer_read_bytes": total,
        "already_in_c4_materialization_consumer_bytes": overlap,
        "indices_shared_across_query_heads": True, "lengths_shared_across_query_heads": True,
        "selected_ids_or_actual_callee_loads_bound": False,
        "scope": ("declared DSpark all-valid block-anchored noncausal indices/length consumer payload; producer and physical indices unbound"
            if "mathematical_program" in kernel.attributes and kernel.attributes["mathematical_program"]
                == "vllm_0_30_dspark_swa_noncausal_softmax_v1" else
            "all-valid causal active-prefix input payload projection; not native loads, cache traffic or complete attention work")}


def dsv4_prefill_combine_alu_work(kernel: KernelSpec):
    """Bound the C4/C128 padded-index combine's compiled integer work."""
    if kernel.kind is not KernelType.SPARSE_ATTN or kernel.variant != "dsv4_sparse_prefill":
        raise ValueError("V4 prefill combine work requires sparse prefill")
    ratio = kernel.shape["compress_ratio"]
    if ratio not in (4, 128):
        return {"status": "unbound", "padded_topk_lanes": 0,
                "integer_instructions_per_lane": None, "compute_alu": 0.0}
    width = 1 << (kernel.attributes["topk_capacity"] - 1).bit_length()
    lanes = sum(kernel.attributes["q_lens"]) * width
    per_lane = {4: 12, 128: 6}[ratio]
    return {
        "status": "source_sass_census",
        "padded_topk_lanes": lanes,
        "integer_instructions_per_lane": per_lane,
        "compute_alu": float(lanes * per_lane),
        "evidence": "dsv4_prefill_ncu_20261122 C4/C128 combine SASS and non-duration counters",
        "scope": "compiled padded index loop only; metadata, active-entry and dependency services remain separate",
    }


def dsv4_prefill_gather_logical_work(kernel: KernelSpec):
    """Source-conditional gather work, without inventing provider selection.

    vLLM0.30 cache_utils.py::dequantize_and_gather_k_cache chooses CuTe
    when has_cutedsl(), otherwise Triton. Both materialize one BF16 row
    shared by the mathematical K/V roles. CuTe converts/multiplies512
    values then overwrites64 tail values; Triton only dequantizes448.
    Actual compiler elimination, backend availability and local services
    are separate from the common useful448 scalar multiplications.
    """
    if kernel.kind is not KernelType.SPARSE_ATTN or kernel.variant != "dsv4_sparse_prefill":
        raise ValueError("V4 prefill gather source work requires sparse prefill")
    q_lens, kv_lens = kernel.attributes["q_lens"], kernel.attributes["kv_lens"]
    ratio, window = kernel.shape["compress_ratio"], kernel.shape["window_size"]
    has_compressed = _dsv4_has_compressed(kernel)
    compressed = sum(kv // ratio for kv in kv_lens) if has_compressed else 0
    record_bytes = kernel.shape["compressed_state_bytes"]
    swa = sum(q + min(kv - q, window - 1)
              for q, kv in zip(q_lens, kv_lens, strict=True))
    rows = compressed + swa
    pairs = _dsv4_pair_counts(kernel)
    return {
        "gathered_rows": {"compressed": compressed, "swa": swa},
        "pair_capacities": pairs,
        "non_gather_scalar_fma_group": 3 * sum(pairs.values()) * kernel.shape["num_query_heads"],
        "common_useful_fp_multiply_values": rows * 448,
        "workspace": {"dtype": "bf16", "written_elements": rows * 512,
                      "write_bytes": rows * 512 * 2,
                      "score_and_value_alias_same_storage": True,
                      "separate_k_and_v_allocations": False},
        "backend_alternatives": [
            {"condition": "has_cutedsl()", "backend": "cutedsl",
             "input_record_bytes": rows * record_bytes, "scale_bytes_loaded": rows * (16 if record_bytes == 528 else 8),
             "source_multiply_dtype": "bf16", "source_multiply_values": rows * 512,
             "overwritten_tail_multiply_values": rows * 64, "scale_exp2_values": 0,
             "scale_construction": "UE8M0 integer bits into BF16x2"},
            {"condition": "not has_cutedsl()", "backend": "triton",
             "input_record_bytes": rows * (528 if record_bytes == 528 else 583),
             "scale_bytes_loaded": rows * (16 if record_bytes == 528 else 7),
             "source_multiply_dtype": "fp32", "source_multiply_values": rows * 448,
             "overwritten_tail_multiply_values": 0,
             "scale_exp2_values": rows * (16 if record_bytes == 528 else 7),
             "scale_construction": "FP32 exp2(encoded_scale-127)"}],
        "source_operation_order": (["gather_compressed"] if has_compressed else [])
            + ["gather_swa", "combine_topk_swa_indices", "flash_mla_sparse_fwd"],
        "selected_backend": None, "numerical_equivalence_asserted": False,
        "index_materialization": dsv4_prefill_index_materialization_work(kernel),
        "scope": "common useful multiply count and conditional source payloads; metadata, compiler dead-work elimination, library/provider and launch services separate",
    }


def _dsv4_model(kernel: KernelSpec, hardware):
    """DeepSeek-V4 sparse MLA over its two-tier KV layout.

    One ``flash_mla_with_kvcache`` (decode) or chunked ``flash_mla_sparse_fwd``
    (prefill) call attends, per request, the SWA window from the
    full-resolution cache and the selected states from the compressed FP8
    cache (vLLM 0.30.0 deepseek_v4/nvidia/flashmla.py): indexer top-k on C4
    layers, the full compressed range ``floor(kv_len/128)`` on C128 layers
    (sparse_mla.py:404).  Both tiers are
    MQA-shared across the padded query heads, unlike the per-head GQA
    traffic of the DSA model above. Prefill gathers each cache union into
    one BF16 workspace, then accounts for query K/V roles separately;
    physical read replication and local/cache reuse are unbound. Each cache
    row has a single packed584B payload shared by the K/V roles. Decode's
    per-query payload projection does not infer two global reads just
    because the same values participate in QK and PV.
    """

    q_lens = tuple(kernel.attributes["q_lens"])
    kv_lens = tuple(kernel.attributes["kv_lens"])
    query_tokens = sum(q_lens)
    heads = int(kernel.shape["num_query_heads"])
    qk_dim = int(kernel.shape["qk_head_dim"])
    value_dim = int(kernel.shape["v_head_dim"])
    dtype_bytes = int(kernel.shape["dtype_bytes"])
    state_bytes = int(kernel.shape["compressed_state_bytes"])
    swa_token_bytes = int(kernel.shape["swa_token_bytes"])

    # A scored top-k row is also bounded by its own causal compressed
    # prefix. The final request's selected count cannot be multiplied by
    # every prefill row: earlier rows have fewer completed states.
    pair_counts = _dsv4_pair_counts(kernel)
    selected_pairs, swa_pairs = pair_counts["compressed"], pair_counts["swa"]
    pairs = selected_pairs + swa_pairs

    query_bytes = float(query_tokens * heads * qk_dim * dtype_bytes)
    compressed_bytes = float(selected_pairs * state_bytes)
    swa_bytes = float(swa_pairs * swa_token_bytes)
    # The shared top-k index buffer carries one int32 per (token, state).
    index_bytes = float(selected_pairs * 4)
    output_bytes = float(query_tokens * heads * value_dim * dtype_bytes)
    limitations = [
        "flashmla_sparse_tile_pipeline_schedule_unavailable",
        "selected_kv_cache_reuse_unavailable",
        "production_duration_calibration_not_used",
        "per_row_causal_selected_capacity_not_observed_topk_ids",
        "shared_KV_packed_payload_not_observed_global_reload_count",
    ]
    gather_multiply_values = 0
    if kernel.variant == "dsv4_sparse_prefill":
        # flashmla.py:319-349 gathers each request's full completed-state
        # range and SWA window union once. Both write into one BF16
        # workspace[...,512], not separate K/V allocations. sparse_swa.py
        # derives the union as q + min(prefix, window-1).
        ratio = kernel.shape["compress_ratio"]
        gather_work = dsv4_prefill_gather_logical_work(kernel)
        compressed_union = gather_work["gathered_rows"]["compressed"]
        swa_union = gather_work["gathered_rows"]["swa"]
        gather_multiply_values = gather_work["common_useful_fp_multiply_values"]
        indices = gather_work["index_materialization"]
        compressed_bytes = float(compressed_union * state_bytes)
        swa_bytes = float(swa_union * state_bytes)  # one packed584B record
        gathered_request_bytes = float((compressed_union + swa_union) * qk_dim * 2)
        # QK and PV use the same read-only BF16 record in immediate source
        # order inside one CTA. The first role read may miss to DRAM; the
        # second is L2-local. No whole-workspace residency is assumed.
        gathered_reread_bytes = float((selected_pairs + swa_pairs) * (qk_dim + value_dim) * 2)
        gathered_dram_reread_bytes = gathered_reread_bytes / 2
        # Launch fact (selector + observation grid): one CTA covers one
        # (query token, 64-head pack), so the selected states, the SWA
        # window and the gathered workspace are MQA-shared only inside one
        # 64-head pack; every additional pack re-reads the same bytes.
        # A later CTA pack may re-read the same record from L2, but no
        # cross-CTA or whole-workspace residency credit is taken. Only the
        # immediate second QK/PV role read above is excluded from DRAM.
        if heads % 64:
            raise ValueError(
                "dsv4_sparse_prefill requires num_query_heads divisible "
                "by the 64-head kernel tile")
        head_packs = heads // 64
        if kernel.launch.grid[0] != query_tokens * head_packs:
            raise ValueError(
                "dsv4_sparse_prefill launch grid disagrees with the "
                "64-head CTA pack count")
        # Replace the old compressed-ID-only read with the fill/combine
        # materialization and its INT32 consumer, including length rows.
        index_bytes = float(indices["source_read_role_bytes"])
        index_write_bytes = float(indices["source_write_role_bytes"])
        l2_read_bytes = (query_bytes + index_bytes + compressed_bytes + swa_bytes
                         + head_packs * gathered_reread_bytes)
        l2_write_bytes = output_bytes + gathered_request_bytes + index_write_bytes
        dram_read_bytes = (query_bytes + index_bytes + compressed_bytes
                           + swa_bytes
                           + head_packs * gathered_dram_reread_bytes)
        dram_write_bytes = output_bytes + gathered_request_bytes + index_write_bytes
        limitations.append(
            "dsv4_prefill_immediate_qk_pv_record_reuse_l2_only")
        limitations.append("dsv4_prefill_gather_workspace_schedule_unavailable")
        limitations.append("single_bf16_workspace_write_distinct_from_score_value_role_reads")
        limitations.append("prefill_common_useful_dequant_multiplications_counted_not_compiler_lane_work")
        limitations.append("prefill_gather_583_or584_byte_source_loads_depend_on_backend_584_byte_record_footprint_projected")
        limitations.append("prefill_gather_backend_specific_exp2_conversion_dead_tail_and_helper_launch_services_unpriced")
        limitations.append("prefill_index_combine_and_consumer_source_role_bytes_not_native_transactions")
    else:
        # The split-KV decode writes one FP32 partial (value + 4-byte LSE
        # scratch per head) per (request, split) that the combine kernel
        # re-reads.  The split counts are the FlashMLA tile-scheduler plan
        # (flash_mla_sched_meta.num_splits, cumulative per request) — a
        # discrete launch fact carried by the KernelSpec contract, NOT the
        # grid z extent (the grid z is the total SM-slot count the planner
        # distributes work over, which overstates per-request splits by up
        # to two orders of magnitude at batch 32+ where the plan is one
        # split per request).
        decode_indices = dsv4_decode_attention_index_inputs(kernel)
        split_counts = tuple(kernel.attributes["split_counts"])
        split_rows = sum(
            q * s for q, s in zip(q_lens, split_counts))
        partial_bytes = float(
            2 * split_rows * heads * (value_dim * 4 + 4))
        # C4 performs a fresh full-width local-to-global transformation in
        # this layer before attention. C128 metadata is prepared elsewhere.
        if kernel.shape["compress_ratio"] == 4:
            indices = dsv4_decode_index_materialization_work(kernel)
            index_bytes = float(indices["source_read_role_bytes"]
                + decode_indices["source_logical_consumer_read_bytes"]
                - decode_indices["already_in_c4_materialization_consumer_bytes"])
            index_write_bytes = float(indices["source_write_role_bytes"])
            limitations.append("c4_decode_index_mapping_full_width_source_roles_not_native_transactions")
            if indices["nonnegative_input_entries"] is None:
                limitations.append("c4_scored_decode_page_table_reads_value_dependent_and_unpriced")
        else:
            index_bytes = float(decode_indices["source_logical_consumer_read_bytes"])
            index_write_bytes = 0.0
        limitations.append("decode_swa_and_compressed_index_length_payloads_not_native_reload_counts")
        l2_read_bytes = (query_bytes + compressed_bytes + swa_bytes
                         + index_bytes + partial_bytes)
        l2_write_bytes = output_bytes + partial_bytes + index_write_bytes
        dram_read_bytes = l2_read_bytes
        dram_write_bytes = l2_write_bytes
        limitations.append("dsv4_splitkv_combine_schedule_unavailable")
    # Both wrapper calls pass the same padded FP32 sink parameter. Its
    # unique input payload is compulsory in this logical operand account;
    # neither per-query physical reloads nor the callee's sink arithmetic
    # can be inferred from that fact.
    sink_bytes = dsv4_attention_source_inputs(kernel)["attention_sink"]["bytes"]
    l2_read_bytes += sink_bytes
    dram_read_bytes += sink_bytes
    limitations.append("attention_sink_fp32_input_role_callee_arithmetic_and_reload_count_unbound")
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import sparse_attention_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import v4_sparse_source_demands
    source = v4_sparse_source_demands(
        sparse_attention_memory_access_program(kernel, hardware), expected_kernel=kernel)
    # Current operator arithmetic and launch limits are retained. The validated
    # source supplies actual bound operand roles and their pricing projection.
    pairs = source["geometry"][4]
    l2_read_bytes = dram_read_bytes = float(source["read_bytes"])
    l2_write_bytes = dram_write_bytes = float(source["write_bytes"])
    combine_work = None
    if kernel.variant == "dsv4_sparse_decode":
        no_split_partial = _dsv4_no_split_partial_bytes(kernel)
        l2_read_bytes -= 2 * no_split_partial
        dram_read_bytes -= 2 * no_split_partial
        l2_write_bytes -= 2 * no_split_partial
        dram_write_bytes -= 2 * no_split_partial
        combine_work = dsv4_decode_combine_work(kernel, hardware)
        scheduler_read = 8 * query_tokens * (heads // 8)
        l2_read_bytes += scheduler_read
        dram_read_bytes += scheduler_read
    else:
        floor_read = 4 * kernel.shape["batch"]
        auxiliary_write = 2 * query_tokens * heads * 4
        l2_read_bytes += floor_read
        dram_read_bytes += floor_read - head_packs * gathered_dram_reread_bytes
        l2_write_bytes += 4 * kernel.shape["batch"] + auxiliary_write
        dram_write_bytes += 4 * kernel.shape["batch"] + auxiliary_write
    ratio = kernel.shape["compress_ratio"]
    if kernel.variant == "dsv4_sparse_decode" and ratio in (1, 2) and _dsv4_has_compressed(kernel):
        indices = dsv4_decode_index_materialization_work(kernel)
        active = _dsv4_pair_counts(kernel)["compressed"]
        consumer_read = 4 * (active + query_tokens)
        producer_read = indices["source_read_role_bytes"] - consumer_read
        l2_read_bytes += producer_read
        dram_read_bytes += producer_read
        l2_write_bytes += indices["source_write_role_bytes"]
        dram_write_bytes += indices["source_write_role_bytes"]
    tensor_flops = float(2 * pairs * heads * (qk_dim + value_dim))
    score_elements = float(pairs * heads)
    flops = {
        "compute_tensor": tensor_flops,
        "compute_vector": 0.0,
        "compute_fma": 3.0 * score_elements + gather_multiply_values,
        "compute_reduction": score_elements,
        "compute_sfu": score_elements,
        "compute_alu": score_elements,
    }
    if combine_work is not None:
        for role, amount in combine_work["demand"].items():
            flops[role] += amount
    elif kernel.variant == "dsv4_sparse_prefill":
        flops["compute_alu"] += dsv4_prefill_combine_alu_work(kernel)["compute_alu"]
    l2_total_bytes = l2_read_bytes + l2_write_bytes
    dram_total_bytes = dram_read_bytes + dram_write_bytes
    demand = build_forward_demand(l2_total_bytes, dram_total_bytes, True,
                                  flops)
    inp = build_aggregate_gpu_input(
        kernel,
        hardware,
        demand,
        single_launch=False,
        write_l2_bytes=l2_write_bytes,
        write_dram_bytes=dram_write_bytes,
        limitations=tuple(limitations),
    )
    return inp, dram_total_bytes


def _dsv4_decode_stage_inputs(kernel: KernelSpec, hardware):
    """Partition the existing decode work over its three ordered launches."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import dsv4_decode_stage_launches
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import sparse_attention_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import v4_sparse_source_demands

    aggregate, _ = _dsv4_model(kernel, hardware)
    source = v4_sparse_source_demands(
        sparse_attention_memory_access_program(kernel, hardware), expected_kernel=kernel)
    tokens = sum(kernel.attributes["q_lens"])
    heads = kernel.shape["num_query_heads"]
    value_dim = kernel.shape["v_head_dim"]
    split_rows = sum(q * count for q, count in zip(
        kernel.attributes["q_lens"], kernel.attributes["split_counts"], strict=True))
    partial_bytes = float(split_rows * heads * (value_dim * 4 + 4))
    output_bytes = float(tokens * heads * value_dim * 2)
    helper_read = helper_write = 0.0
    ratio = kernel.shape["compress_ratio"]
    if _dsv4_has_compressed(kernel) and ratio in (1, 2, 4):
        if ratio == 4:
            exact_pages = source["exact_c4_page_read_bytes"]
            helper_read = float(source["c4_helper_read_upper_bound_bytes"]
                - source["conditional_c4_page_read_upper_bound_bytes"]
                + (0 if exact_pages is None else exact_pages))
            helper_write = float(source["c4_helper_write_bytes"])
        else:
            indices = dsv4_decode_index_materialization_work(kernel)
            active = _dsv4_pair_counts(kernel)["compressed"]
            helper_read = float(indices["source_read_role_bytes"] - 4 * (active + tokens))
            helper_write = float(indices["source_write_role_bytes"])
    aggregate_read = float(source["read_bytes"])
    aggregate_write = float(source["write_bytes"])
    combine_work = dsv4_decode_combine_work(kernel, hardware)
    no_split_partial = _dsv4_no_split_partial_bytes(kernel)
    aggregate_read -= 2 * no_split_partial
    aggregate_write -= 2 * no_split_partial
    scheduler_read = 8 * tokens * (heads // 8)
    aggregate_read += scheduler_read
    if ratio in (1, 2) and _dsv4_has_compressed(kernel):
        aggregate_read += helper_read
        aggregate_write += helper_write
    combined_partial = partial_bytes - no_split_partial
    combined_output = output_bytes * combine_work["combined_rows"] / tokens
    main_read = aggregate_read - 2 * combined_partial - helper_read - scheduler_read
    main_write = aggregate_write - combined_output - helper_write
    if min(main_read, main_write, helper_read, helper_write) < 0:
        raise ValueError("V4 decode stage traffic partition is not conservative")
    combine_demand = combine_work["demand"]
    compute = {role: float(aggregate.demand_per_resource[role]
        - combine_demand[role]) for role in (
            "compute_tensor", "compute_vector", "compute_reduction",
            "compute_fma", "compute_sfu", "compute_alu")}
    if min(compute.values()) < 0:
        raise ValueError("V4 split combine arithmetic exceeds the aggregate")
    zero = {role: 0.0 for role in compute}
    work = {
        "compressed_index_remap": (helper_read, helper_write, zero),
        "attention_main": (main_read, main_write, compute),
        "attention_combine": (2 * combined_partial + scheduler_read,
            combined_output, combine_demand),
    }
    stages = []
    for name, launch in dsv4_decode_stage_launches(
            kernel.launch, kernel.shape, kernel.dtype, kernel.attributes, hardware):
        read, write, demand = work[name]
        total = read + write
        stage_kernel = replace(kernel, launch=launch)
        stage_demand = build_forward_demand(total, total, True, demand)
        stage_input = build_aggregate_gpu_input(
            stage_kernel, hardware, stage_demand,
            write_l2_bytes=write, write_dram_bytes=write,
            limitations=("source_ordered_decode_stage_partition",
                "split_partial_traffic_retains_existing_factor_two_projection",
                "combine_dependency_and_native_pipeline_service_unpriced"))
        if name == "attention_main":
            # The SM90 core is shared across SWA and compressed selection
            # policies. Only assign its work when the source scheduler
            # reproduces the caller's actual split counts.
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import flashmla_v4_decode_partitions
            if (kernel.shape["qk_head_dim"] == kernel.shape["v_head_dim"] == 512
                    and heads in (64, 128) and kernel.shape["q_len"] == 1
                    and kernel.shape["swa_token_bytes"] == kernel.shape["compressed_state_bytes"] == 584):
                partitions, splits = flashmla_v4_decode_partitions(
                    tuple(kernel.attributes["swa_kv_lens"]), tuple(kernel.attributes["selected_kv_lens"]),
                    launch.grid[2])
                if splits == tuple(kernel.attributes["split_counts"]):
                    floor = _v41_split_main_seconds(hardware, kernel, partitions, splits) * 1e9
                    stage_input = replace(stage_input, execution_time_floor_ns=max(floor,
                        stage_input.execution_time_floor_ns or 0.0),
                        limitations=stage_input.limitations + ("sm90_double_buffered_splitkv_main",))
        stages.append((name, stage_input))
    return tuple(stages)


def _dsv4_prefill_stage_inputs(kernel: KernelSpec, hardware):
    """Partition fresh-prefill work over its source-ordered launches."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import dsv4_prefill_stage_launches
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import sparse_attention_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import v4_sparse_source_demands

    aggregate, _ = _dsv4_model(kernel, hardware)
    source = v4_sparse_source_demands(
        sparse_attention_memory_access_program(kernel, hardware), expected_kernel=kernel)
    gather = dsv4_prefill_gather_logical_work(kernel)
    indices = gather["index_materialization"]
    record_bytes = kernel.shape["compressed_state_bytes"]
    compressed_rows = gather["gathered_rows"]["compressed"]
    swa_rows = gather["gathered_rows"]["swa"]
    combine_read = float(indices["combine"]["metadata_read_role_bytes"]
        + indices["combine"]["input_topk_read_bytes"])
    combine_write = float(indices["combine"]["active_indices_write_bytes"]
        + indices["combine"]["lengths_write_bytes"])
    fill_write = 0. if indices["fill"] is None else float(indices["fill"]["write_bytes"])
    batch = kernel.shape["batch"]
    floor_read = float(4 * batch)
    floor_write = float(4 * batch)
    auxiliary_write = float(2 * sum(kernel.attributes["q_lens"])
        * kernel.shape["num_query_heads"] * 4)
    head_packs = kernel.shape["num_query_heads"] // 64
    gathered_reread_bytes = float(sum(
        gather["pair_capacities"][role] for role in ("compressed", "swa"))
        * (kernel.shape["qk_head_dim"] + kernel.shape["v_head_dim"]) * 2)
    immediate_reread = head_packs * gathered_reread_bytes / 2
    main_read = (float(source["read_bytes"])
        - (compressed_rows + swa_rows) * record_bytes - combine_read
        - 12 * batch + floor_read - immediate_reread)
    main_write = (float(source["write_bytes"]) - gather["workspace"]["write_bytes"]
        - fill_write - combine_write + floor_write + auxiliary_write)
    if min(main_read, main_write) < 0:
        raise ValueError("V4 prefill stage traffic partition is not conservative")
    compute = {role: float(aggregate.demand_per_resource[role]) for role in (
        "compute_tensor", "compute_vector", "compute_reduction",
        "compute_fma", "compute_sfu", "compute_alu")}
    gather_math = gather["common_useful_fp_multiply_values"]
    combine_alu = dsv4_prefill_combine_alu_work(kernel)["compute_alu"]
    compute["compute_fma"] -= gather_math
    compute["compute_alu"] -= combine_alu
    if min(compute["compute_fma"], compute["compute_alu"]) < 0:
        raise ValueError("V4 prefill helper arithmetic exceeds the aggregate")
    zero = {role: 0.0 for role in compute}
    combine_demand = {**zero, "compute_alu": combine_alu}
    work = {
        "compressed_seq_floor_divide": (floor_read, floor_write, zero),
        "compressed_cache_gather": (compressed_rows * record_bytes + 4 * batch,
            compressed_rows * 1024, {**zero, "compute_fma": compressed_rows * 448.0}),
        "swa_cache_gather": (swa_rows * record_bytes + 8 * batch,
            swa_rows * 1024, {**zero, "compute_fma": swa_rows * 448.0}),
        "combined_index_sentinel_fill": (0.0, fill_write, zero),
        "combine_topk_swa_indices": (combine_read, combine_write, combine_demand),
        "attention_main": (main_read, main_write, compute),
    }
    stages = []
    for name, launch in dsv4_prefill_stage_launches(
            kernel.launch, kernel.shape, kernel.dtype, kernel.attributes, hardware):
        read, write, demand = work[name]
        l2_read = read + immediate_reread if name == "attention_main" else read
        stage_kernel = replace(kernel, launch=launch)
        stage_demand = build_forward_demand(
            l2_read + write, read + write, True, demand)
        stage_input = build_aggregate_gpu_input(
            stage_kernel, hardware, stage_demand,
            write_l2_bytes=write, write_dram_bytes=write,
            limitations=("source_ordered_prefill_stage_partition",
                "gather_workspace_residency_remains_unmodeled",
                "native_pipeline_and_dependency_service_unpriced"))
        if name == "attention_main" and kernel.shape["qk_head_dim"] == kernel.shape["v_head_dim"] == 512:
            lengths = tuple(window + extra for rows in _v41_row_populations(kernel) for window, extra in rows)
            floor = _bf16_sparse_phase1_floor_ns(lengths, kernel.shape["num_query_heads"] // 64,
                hardware, implicit_window=False, qk_dim=512, sink=True)
            stage_input = replace(stage_input, execution_time_floor_ns=max(floor,
                stage_input.execution_time_floor_ns or 0.0),
                limitations=stage_input.limitations + ("sm90_paired_warpgroup_prefill_main",))
        stages.append((name, stage_input))
    return tuple(stages)


def _v41_row_populations(kernel):
    """Live SWA and compressed entries for each bottom-right causal query."""
    ratio, window = kernel.shape["compress_ratio"], kernel.shape["window_size"]
    selected = kernel.attributes["selected_kv_lens"]
    return tuple(tuple((min(window, position), min(capacity, position // ratio))
        for position in range(kv - q + 1, kv + 1)) for q, kv, capacity in zip(
        kernel.attributes["q_lens"], kernel.attributes["kv_lens"], selected, strict=True))


def _v41_decode_panel_demand():
    # One SM90 splitKV consumer handles 64 heads x 64 keys, streams QK
    # and PV of width 512, and maintains online softmax between panels.
    panel = 64 * 64
    return _attention_demand(tensor=4 * panel * 512, alu=panel,
        sfu=panel + 256, fma=3 * panel + 64 * 512 + 4 * 256)


def _v41_split_main_seconds(hardware, kernel, partitions, splits):
    """V4 584-byte SM90 persistent splitKV, with two barrier-protected K slots."""
    heads = kernel.shape["num_query_heads"] // 64
    tensor, alu, fma, sfu, smem, ingress, issue = (_bf16_sparse_sm_rate(hardware, role)
        for role in ("compute_tensor", "compute_alu", "compute_fma", "compute_sfu", "smem", "l2_cache", "warp_issue"))
    panel = _v41_decode_panel_demand()
    contraction = panel["compute_tensor"] / tensor
    online = panel["compute_alu"] / alu + panel["compute_sfu"] / sfu + panel["compute_fma"] / fma
    # With HQ128 the two CTAs form a cluster: the producer handles half a
    # panel locally and multicasts the resulting BF16 half to its partner.
    rows = 64 // heads
    # The CUDA load remains unconditional for masked keys: block zero's
    # sentinel record feeds zeroed components. Issue counts and the two
    # local buffers retain padded rows even when their HBM lines coincide.
    producer = (4 * rows + rows * 584) / ingress + (rows * 4 / alu
        + (rows * 448 / 2) / (32 * issue) + rows * 512 * 2 * heads / smem)
    services = {}
    def piece(panels, final):
        key = (panels, final)
        if key not in services:
            q = (64 * 512 * 2 + 64 * 4) / ingress
            free = [0., 0.]
            copied = consumed = 0.
            for block in range(panels):
                slot = block % 2
                copied = max(copied, free[slot]) + producer
                consumed = max(consumed, copied, q) + contraction + online
                free[slot] = consumed
            cleanup = (64 * 512 / fma + 64 * (3 if final else 2) / sfu
                + (64 * 512 * (2 if final else 4) + 64 * 4) / ingress)
            services[key] = consumed + cleanup
        return services[key]
    # Each persistent SM slot owns exactly the request/panel spans written by
    # get_decoding_sched_meta; multiple requests on one slot execute in order.
    hot = max(sum(piece(end - start, splits[row] == 1) for row, start, end in part)
        for part in partitions) + 32 / ingress
    live = sum(kernel.attributes["selected_kv_lens"]) + sum(kernel.attributes["swa_kv_lens"])
    total_parts = sum(splits)
    # Cold 584-byte rows, compulsory query, and output/partial writes. The
    # L2/SM pipeline above separately charges issued padded loads and reuses.
    read = live * 584 + total_parts * heads * (64 * 512 * 2 + 64 * 4)
    write = heads * 64 * sum((512 * (2 if count == 1 else 4) + 4) * count for count in splits)
    memory = max((read + write) / hardware.resource_by_role("dram").capacity,
        read / (hardware.dram_read_capacity_per_clk * hardware.nominal_dram_freq_hz),
        write / (hardware.dram_write_capacity_per_clk * hardware.nominal_dram_freq_hz))
    return max(hot, memory)


def _v41_aux_programs(kernel, launch, role, row_groups, partitions, splits):
    """Worker populations and source-ordered memory, index and reduction stages."""
    from collections import Counter
    groups = Counter()
    def add(count, *stages):
        if count:
            groups[stages] += count
    batch = len(row_groups)
    if role == "compressed_seq_floor_divide":
        for ctas, live in ((batch // 1024, 1024), (1, batch % 1024)):
            if live:
                add(ctas, ("seq_lengths", "read", 4 * live), ("integral_division", "compute_alu", live),
                    ("INT32_store", "write", 4 * live))
    elif role in ("compressed_cache_gather", "swa_cache_gather"):
        lengths = tuple(kv // kernel.shape["compress_ratio"] if role == "compressed_cache_gather" else
            len(q) + min(kv - len(q), kernel.shape["window_size"] - 1)
            for kv, q in zip(kernel.attributes["kv_lens"], row_groups, strict=True))
        workers = launch.grid[1]
        for length in lengths:
            rounds, tail = divmod(length, workers * 4)
            full, partial = divmod(tail, 4)
            for ctas, rows in ((full, rounds * 4 + 4), (int(bool(partial)), rounds * 4 + partial),
                    (workers - full - int(bool(partial)), rounds * 4)):
                add(ctas, ("gather_len_and_seq", "read", 8 if role == "swa_cache_gather" else 4),
                    ("page_table", "l2_cache", 4 * rows), ("cp_async_packed_row", "read", rows * 584),
                    ("row_smem", "smem", rows * 2 * 584), ("BF16x2_scale_issue", "warp_issue", rows * 256 / 32),
                    ("workspace_BF16_row", "write", rows * 1024))
    elif role == "combine_topk_swa_indices":
        for request in row_groups:
            workers = launch.grid[1]
            for worker in range(min(workers, len(request))):
                rows = request[worker::workers]
                swa, extra = map(sum, zip(*rows))
                add(1, ("source_offsets", "read", 20), ("causal_lengths", "compute_alu", 8 * len(rows)),
                    ("local_topk", "read", 4 * extra), ("workspace_indices", "compute_alu", extra + 2 * swa),
                    ("combined_indices_and_lengths", "write", 4 * (extra + swa + len(rows))))
            add(max(workers - len(request), 0), ("source_offsets", "read", 20))
    elif role == "compressed_index_remap":
        for extra in kernel.attributes["selected_kv_lens"]:
            width = kernel.attributes["topk_capacity"]
            add(1, ("IDs_req_and_valid", "read", 4 * width + 5),
                ("bounded_IDs_and_page_offsets", "compute_alu", 4 * width),
                ("valid_page_entries", "l2_cache", 4 * extra), ("global_ID_and_valid_sum", "compute_alu", width + extra),
                ("global_IDs_and_length", "write", 4 * (width + 1)))
    elif role == "schedule_metadata":
        pieces, slots = sum(splits), len(partitions)
        # Warp reduction of per-row blocks; lane zero serially emits one
        # descriptor per SM slot, visiting one interval per nonempty piece.
        add(1, ("per_row_lengths", "read", batch * (8 if _dsv4_has_compressed(kernel) else 4)),
            ("block_ranges", "compute_alu", 5 * batch), ("warp_reduce", "compute_alu", 5 * 32),
            ("shared_block_bounds", "smem", 4 * (4 * batch + 2 * pieces)),
            ("lane0_partition_walk", "warp_issue", 5 * slots + 6 * pieces),
            ("slot_descriptors_and_split_prefix", "write", 32 * slots + 4 * (batch + 1)))
    elif role == "attention_combine":
        head_groups = kernel.shape["num_query_heads"] // 8
        bucket = -(-kernel.launch.grid[2] // 32)
        for count, requests in Counter(splits).items():
            prefix = (("split_prefix", "read", 32),)
            if count == 1:
                add(requests * head_groups, *prefix)
                continue
            lanes = 8 * 32
            # One warp per head. Load first output tile early, max/sum LSE
            # across lanes, apply the learned sink, then stream FP32 partials.
            body = [*prefix, ("LSE_and_sink", "read", 32 * (count + 1)),
                ("warp_LSE_max", "compute_alu", lanes * (bucket + 5)),
                ("LSE_exp", "compute_sfu", lanes * bucket), ("warp_LSE_sum", "compute_fma", lanes * (bucket + 5)),
                ("log_exp_sink", "compute_sfu", lanes * 3), ("partial_weights", "compute_sfu", lanes * bucket),
                ("publish_weights", "smem", 4 * lanes * bucket)]
            for split in range(count):
                body.extend(((f"partial_{split}_FP32", "read", 4 * 8 * 512),
                    (f"weighted_accumulate_{split}", "compute_fma", 2 * 8 * 512)))
            add(requests * head_groups, *body, ("final_LSE_and_BF16_output", "write", 8 * (4 + 512 * 2)))
    else:
        raise ValueError(f"unknown V4.1 sparse helper {role!r}")
    return tuple((ctas, stages) for stages, ctas in groups.items())


def _v41_sparse_prediction(kernel, hardware, *, method):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import dsv41_sparse_launch_groups

    chunks = dsv41_sparse_launch_groups(kernel, hardware)
    results = tuple(_v41_sparse_group_prediction(chunk, launches, hardware, method=method)
        for chunk, launches in chunks)
    if len(results) == 1:
        return results[0]
    # The caller can reuse the same buffers and kernel names in successive
    # chunks. Keep each physical launch as a distinct timing entry.
    total = sum_serial_kernel_costs((f"chunk/{index}", result)
        for index, result in enumerate(results))
    stages = {f"chunk/{index}/{role}": seconds for index, result in enumerate(results)
        for role, seconds in result.t_per_group.items()}
    return replace(total, t_per_group=stages, bottleneck_group=max(stages, key=stages.__getitem__))


def _v41_sparse_launch_roofline(kernel, hardware, role, row_groups, partitions, splits):
    """SM90 FlashMLA per-launch work and distinct tensor footprints.

    Workspace rows belong to each request. Cache pages can overlap across
    requests. Taking the per-tier maximum limits compulsory packed reads.
    """
    attrs, shape = kernel.attributes, kernel.shape
    batch = len(row_groups)
    rows = sum(map(len, row_groups))
    heads, dim = shape["num_query_heads"], shape["v_head_dim"]
    decode = kernel.variant == "dsv4_sparse_decode"
    query_lengths, contexts = attrs["q_lens"], attrs["kv_lens"]
    window_rows = (attrs["swa_kv_lens"] if decode else tuple(q + min(kv - q, shape["window_size"] - 1)
        for q, kv in zip(query_lengths, contexts, strict=True)))
    # Candidate capacities can include invalid IDs. The physical launch and
    # scratch geometry are fixed, but these rows do not prove cache reads.
    guaranteed = attrs["compressed_selection"] != "candidate_upper_bound" or shape["compress_ratio"] == 128
    compressed = attrs["selected_kv_lens"] if guaranteed else (0,) * batch
    demand = _zero_demand()
    if role == "compressed_seq_floor_divide":
        read = write = 4 * batch
        demand["compute_alu"] = batch
    elif role in ("compressed_cache_gather", "swa_cache_gather"):
        counts = (tuple(kv // shape["compress_ratio"] for kv in contexts)
            if role == "compressed_cache_gather" else window_rows)
        gather_rows = sum(counts)
        read = 584 * max(counts) + batch * (4 if role == "compressed_cache_gather" else 8)
        write = 2 * dim * gather_rows
        # Only the NoPE values need dequantization. The BF16 RoPE tail is copied.
        demand["compute_fma"] = 448 * gather_rows
    elif role == "combine_topk_swa_indices":
        indices = dsv4_prefill_index_materialization_work(kernel)
        operands = indices["combine"]
        # The prefix arrays are read by all 256 workers of a request.
        # Adjacent requests share start/end entries of the prefix arrays.
        read = operands["input_topk_read_bytes"] + 4 * (3 * batch + 1)
        write = operands["active_indices_write_bytes"] + operands["lengths_write_bytes"]
        demand["compute_alu"] = dsv4_prefill_combine_alu_work(kernel)["compute_alu"]
    elif role == "compressed_index_remap":
        operands = dsv4_decode_index_materialization_work(kernel)["producer"]
        read = (operands["local_indices_read_bytes"] + operands["token_to_request_read_bytes"]
            + operands["is_valid_token_read_bytes"] + 4 * int(max(compressed) > 0))
        write = operands["global_indices_write_bytes"] + operands["lengths_write_bytes"]
        demand["compute_alu"] = rows * attrs["topk_capacity"]  # local-index validity
    elif role == "schedule_metadata":
        read = batch * (8 if _dsv4_has_compressed(kernel) else 4)
        write = 32 * len(partitions) + 4 * (batch + 1)
        demand["compute_alu"] = 5 * batch + 5 * 32
    elif role == "attention_combine":
        reduction = dsv4_decode_combine_work(kernel, hardware)
        # All heads read the same split prefix. A single split is finalized
        # by main and the combine CTA returns immediately for that row.
        read = 4 * (batch + 1) + 4 * heads * (dim + 1) * reduction["combined_split_rows"]
        if reduction["combined_rows"]:
            read += 4 * heads
        write = heads * (2 * dim + 4) * reduction["combined_rows"]
        demand = reduction["demand"]
    elif role == "attention_main":
        pairs = _dsv4_pair_counts(kernel)
        if not guaranteed:
            pairs["compressed"] = 0
        read = 2 * heads * dim * rows
        if not decode or 1 in splits:
            read += 4 * heads  # sink is applied by the launch that finalizes each output
        if decode:
            panels = sum(end - begin for part in partitions for _, begin, end in part)
            head_packs = heads // 64
            demand = {resource: value * panels * head_packs
                for resource, value in _v41_decode_panel_demand().items()}
            # Each split owns its partial normalization and LSE. Only single-
            # split rows finish in main; the rest are finalized in combine.
            demand["compute_fma"] += sum(splits) * heads * dim
            demand["compute_sfu"] += sum((3 if count == 1 else 2 * count) for count in splits) * heads
            read += (584 * (max(window_rows) + max(compressed))
                + 4 * (sum(pairs.values()) + batch) + 32 * len(partitions))
            write = heads * sum((2 * dim + 4) if count == 1 else count * (4 * dim + 4) for count in splits)
        else:
            # SM90 phase1 always issues a pair of 64-key panels. Keys read
            # here are BF16 rows of per-request gathered workspace, not FP8.
            panels = sum(2 * ((window + (extra if guaranteed else 0) + 127) // 128)
                for group in row_groups for window, extra in group)
            demand = _dsv4_attention_arithmetic(kernel, pairs, heads, 0)["demand"]
            demand["compute_tensor"] = 2 * heads * 64 * panels * (shape["qk_head_dim"] + dim)
            read += 2 * dim * (sum(window_rows) + sum(compressed)) + 4 * (sum(pairs.values()) + rows)
            write = rows * heads * (2 * dim + 8)  # output, max and LSE
    else:
        raise ValueError(f"unknown V4.1 sparse launch {role!r}")
    return gpu_cache_scope_roofline(kernel, hardware, demand, read, write)


def _v41_sparse_group_prediction(kernel, launches, hardware, *, method):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelCost, graph_replayed_launch
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import flashmla_v4_decode_partitions
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
    from astermind.engine.compute.uni3sim.src.kernel.predictors.common import gpu_source_launch_timing
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import sm90_cyclic_cta_program_time
    decode = kernel.variant == "dsv4_sparse_decode"
    row_groups = _v41_row_populations(kernel)
    partitions, splits = (flashmla_v4_decode_partitions(tuple(kernel.attributes["swa_kv_lens"]),
        tuple(kernel.attributes["selected_kv_lens"]), kernel.launch.grid[2]) if decode else ((), ()))
    if method == "operator_roofline":
        return sum_serial_kernel_costs((role, _v41_sparse_launch_roofline(
            kernel, hardware, role, row_groups, partitions, splits)) for role, _ in launches)
    replay = graph_replayed_launch(kernel)
    groups, launch_total = {}, 0.
    for role, launch in launches:
        if role == "attention_main":
            if decode:
                body = _v41_split_main_seconds(hardware, kernel, partitions, splits)
            else:
                lengths = tuple(window + extra for rows in row_groups for window, extra in rows)
                body = _bf16_sparse_phase1_floor_ns(lengths, kernel.shape["num_query_heads"] // 64, hardware,
                    implicit_window=False, qk_dim=512, sink=True) * 1e-9
            submission, floor = gpu_source_launch_timing(launch, hardware, kernel.variant, replay)
            groups[role] = max(submission + body + hardware.dram_latency_ns * 1e-9, floor)
        else:
            programs = _v41_aux_programs(kernel, launch, role, row_groups, partitions, splits)
            groups[role], submission = sm90_cyclic_cta_program_time(launch, hardware, programs, kernel.variant, replay)
        launch_total += submission
    limitations = ("FlashMLA_0eee43b_SM90_persistent_double_buffer_splitKV_and_real_scheduler" if decode else
        "FlashMLA_0eee43b_SM90_BF16_two_consumer_phase1_QK512_with_sink",
        "source_SM90_584_byte_KV_with_declared_sparse_cardinality_not_observed_page_assignment",
        "cache_residency_barrier_stalls_and_compiler_services_unobserved")
    return KernelCost(sum(groups.values()), groups, launch_total, max(groups, key=groups.__getitem__), {},
        PredictionDiagnostics({}, (), (), (), None, tuple(groups), "partial", limitations))


def _model(kernel: KernelSpec, hardware):
    if kernel.variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode"):
        return _dsv4_model(kernel, hardware)
    return _dsa_model(kernel, hardware)


class SparseAttentionPredictor(KernelPredictor):
    kind = KernelType.SPARSE_ATTN

    def roofline_source_stages(self, kernel: KernelSpec, hardware):
        if "packed_sparse_program" in kernel.attributes and kernel.attributes["packed_sparse_program"] != "sm90_fp8_bf16_prefill":
            return _packed_glm_sparse_prediction(kernel, hardware, method="operator_roofline")
        if "source_flashmla_schedule" in kernel.attributes:
            return _v41_sparse_prediction(kernel, hardware, method="operator_roofline")
        return _bf16_sparse_tiled_prediction(kernel, hardware, method="operator_roofline")

    def analytical_without_launch(self, kernel: KernelSpec, hardware):
        if "packed_sparse_program" in kernel.attributes and kernel.attributes["packed_sparse_program"] != "sm90_fp8_bf16_prefill":
            return _packed_glm_sparse_prediction(kernel, hardware, method="two_step")
        if "sparse_tile_model" in kernel.attributes or "packed_sparse_program" in kernel.attributes:
            return _bf16_sparse_tiled_prediction(kernel, hardware, method="two_step")
        return self._unbound_stage_or_math_prediction(kernel, hardware)

    def roofline_without_launch(self, kernel: KernelSpec, hardware):
        if (hardware.is_specification_projection and kernel.variant.startswith("dsa_sparse_")
                and "mla_cache_dtype" in kernel.attributes and kernel.attributes["mla_cache_dtype"] == "fp8_ds_mla"):
            # The logical cache row has one 512-byte latent, 16 bytes of
            # scales and a 128-byte RoPE tail, shared by all live heads.
            return _dsa_cache_roofline(kernel, hardware)
        if _has_dsa_cache_roofline(kernel, hardware):
            return _dsa_cache_roofline(kernel, hardware)
        return self._unbound_stage_or_math_prediction(kernel, hardware)

    def _unbound_stage_or_math_prediction(self, kernel: KernelSpec, hardware):
        if kernel.variant == "projected_attention_path":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.projected_attention import source_prediction
            return source_prediction(kernel, hardware)
        if (kernel.variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode")
                and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] in ("dsv4_sparse_softmax_flops_bytes_v1",
                    "vllm_0_30_dspark_swa_noncausal_softmax_v1")):
            if (kernel.shape["compressed_state_bytes"] == 584 and hardware.kernel_memory_model == "gpu_mshr"
                    and hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is not None):
                return _dsv4_cache_scope_roofline(kernel, hardware)
            work = dsv4_attention_mathematical_work(kernel)
            if (HWSpec.source_contract_supported("aggregate_gpu_source_roofline", hardware.hardware_id)
                    and hardware.gpu_vector_memory_only):
                # Explicit user-authorized approximation: preserve QK/PV
                # matrix work and all operand-role bytes; omit vector issue.
                demand = {role: amount if role == "compute_tensor" else 0
                    for role, amount in work["demand"].items()}
                return prediction_from_ns(roofline_ns(demand, hardware,
                    work["logical_bytes"]), "operator_roofline")
            missing = tuple(role for role, amount in work["demand"].items()
                if amount > 0 and role not in hardware._role_map and role not in hardware.unpriced_vector_roles)
            if missing:
                raise NotImplementedError(f"V4 source sparse Roofline requires {missing}; native launch/splits are not required")
            return prediction_from_ns(roofline_ns(work["demand"], hardware, work["logical_bytes"]), "operator_roofline")
        if (kernel.variant in ("dsa_sparse_decode", "dsa_sparse_prefill", "dsa_sparse_mixed")
                and kernel.attributes["source_cost_model"] == "vllm_0_30_bounded_stage_roofline_v1"):
            work = dsa_sparse_source_stage_work(kernel, hardware)
            return prediction_from_ns(work["predicted_ns"], "operator_roofline")
        if (kernel.dtype == "bf16" and (kernel.variant == "dsa_sparse_decode"
                or (kernel.variant in ("dsa_sparse_prefill", "dsa_sparse_mixed")
                    and "mathematical_program" in kernel.attributes))):
            work = dsa_sparse_attention_logical_work(kernel)
            demand = {"compute_tensor": work["tensor_flops"], "compute_fma": work["scalar_flops"],
                "compute_sfu": work["exp_operations"] + work["reciprocal_operations"],
                "compute_vector": 0, "compute_reduction": 0, "compute_alu": 0}
            return prediction_from_ns(roofline_ns(demand, hardware, work["logical_bytes"]), "operator_roofline")
        return super().roofline_without_launch(kernel, hardware)

    def resource_input(self, kernel: KernelSpec, hardware):
        return _model(kernel, hardware)

    def two_step(self, kernel: KernelSpec, hardware):
        if "source_flashmla_schedule" in kernel.attributes:
            return _v41_sparse_prediction(kernel, hardware, method="two_step")
        if (kernel.variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode")
                and hardware.supports_source_contract("vllm_0_30_legacy_sparse_flashmla_unbound_pipeline")):
            raise NotImplementedError("The legacy FlashMLA launch lacks a source-bound main pipeline")
        inp, _ = self.resource_input(kernel, hardware)
        return PerformanceFormula(hardware).predict_kernel(inp)

    def operator_roofline(self, kernel: KernelSpec, hardware):
        if (kernel.variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode")
                and kernel.shape["compressed_state_bytes"] == 584 and hardware.kernel_memory_model == "gpu_mshr"
                and hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is not None):
            return _dsv4_cache_scope_roofline(kernel, hardware)
        if _has_dsa_cache_roofline(kernel, hardware):
            return _dsa_cache_roofline(kernel, hardware)
        inp, compulsory = self.resource_input(kernel, hardware)
        if kernel.variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode"):
            work = dsv4_attention_roofline_work(kernel)
            return prediction_from_ns(roofline_ns(work["demand"], hardware, compulsory), "operator_roofline")
        return prediction_from_ns(
            roofline_ns(inp.demand_per_resource, hardware, compulsory),
            "operator_roofline",
        )
