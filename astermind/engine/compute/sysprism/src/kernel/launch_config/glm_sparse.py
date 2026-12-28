"""vLLM 0.30 FlashMLA sparse caller for the SM90 packed GLM cache.

The wrapper in flashmla_sparse.py consumes an already concatenated query.
Use the device's own selectors for remapping, padding, and partitioning.
"""

from .launch_config import LaunchConfig
from .selection_primitives import ceil_div


def normalize_mla_q_concat_views(shape, dtype, attributes):
    """Validate the two strided Q halves and their joined output from cache_kernels.cu."""
    views = attributes["mla_q_concat_views"]
    if (dtype not in ("bf16", "fp16") or not isinstance(views, (tuple, list)) or len(views) != 3
            or any(not isinstance(v, (tuple, list)) or len(v) != 7
                   or any(type(i) is not int for i in v) for v in views)
            or tuple(v[2] for v in views) != (512, 64, 576)
            or shape["hidden"] != 576 or shape["rows"] != views[0][0] * views[0][1]
            or shape["element_count"] != shape["rows"] * 576
            or attributes["scattered"] or attributes["index_count"] != 0
            or attributes["gather_factor"] != 1 or not attributes["materialized_output"]
            or {"index_select_source", "materialization_source", "mathematical_program", "torch213_copy_views", "torch213_embedding_sms"} & attributes.keys()):
        raise ValueError("concat_mla_q requires two BF16/FP16 half views and a materialized output")
    for tokens, heads, width, ts, hs, inner, offset in views:
        if (tokens <= 0 or heads <= 0 or (tokens, heads) != tuple(views[0][:2])
                or inner != 2 or min(ts, hs) <= 0 or offset < 0
                or any(i % 32 for i in (ts, hs, offset))):
            raise ValueError("concat_mla_q requires sector-aligned rows and unit inner stride")
        extent = width * inner
        for stride, axis in sorted(((ts, tokens), (hs, heads))):
            if axis == 1:
                continue
            if stride < extent:
                raise ValueError("concat_mla_q view overlaps multiple live rows")
            extent += stride * (axis - 1)
    return tuple(tuple(v) for v in views)


def packed_glm_sparse_recipe(shape, dtype, variant, attrs, hardware, *,
                             require_source, geometry, remap, prefill_core, fp8_attention):
    """vLLM 0.30 packed-cache sparse calls from a prepared concatenated Q."""
    from astermind.engine.compute.sysprism.src.kernel.kernel_spec import glm_packed_local_heads, glm_packed_remap_supported, glm_sm90_decode_threshold

    program = attrs["packed_sparse_program"]
    local_heads = glm_packed_local_heads(shape, variant, attrs)
    remap_source = attrs["packed_sparse_remap"]
    rows, heads = sum(attrs["q_lens"]), shape["num_query_heads"]
    topk = attrs["topk_capacity"]
    if remap_source == "vllm_index_remap":
        remap_stream = "index_group_side_stream" if variant == "dsa_sparse_decode" else "caller_stream"
    elif glm_packed_remap_supported(program, local_heads) and remap_source in (
                "vllm_index_remap_caller", "vllm_index_group_build", "vllm_index_group_reuse"):
        remap_stream = "caller_stream" if remap_source == "vllm_index_remap_caller" else "index_group_side_stream"
    else:
        raise ValueError(f"unknown packed GLM FlashMLA remap source {remap_source} for {program}, heads={heads}")
    backend = {"model_execution_version": "vllm_0_30_0", "source_flashmla_snapshot": "vllm_0_30_cmake_pin",
        "source_kv_cache_layout": "fp8_ds_mla_656_aos", "source_dynamic_topk": False,
        "source_attn_sink": "none", "source_extra_cache": "none", "context_parallel_size": 1,
        "source_scheduler_state": "build_current_context", "source_q_layout": "bmm_transposed_nope_contiguous_rope",
        "source_index_inputs_layout": "contiguous_int32", "tensor_iterator_source": "pytorch_2_13_sm90"}
    if program == "sm90_fp8_bf16_prefill":
        if (variant != "dsa_sparse_prefill" or heads not in (32, 64)
                or remap_source not in ("vllm_index_remap", "vllm_index_remap_caller")):
            raise ValueError("packed GLM BF16 prefill requires the 32- or 64-head separate source branch")
        require_source(dtype, backend, hardware)
        kv_rows = sum(attrs["kv_lens"])
        # vLLM 0.30 cache_kernels.cu gather_and_upconvert_fp8_kv_cache
        # launches over the KV rows in the current prefill chunk.
        gather = LaunchConfig("vllm_0_30_sm90_gather_and_upconvert_fp8_kv_cache",
            (ceil_div(kv_rows, 64) + 2 * len(attrs["kv_lens"]), 1, 1), (512, 1, 1))
        core = prefill_core({"rows": rows, "num_heads": heads,
            "qk_head_dim": shape["qk_head_dim"], "v_head_dim": shape["v_head_dim"], "topk": topk},
            dtype, {**backend, "source_q_input_layout": "contiguous_unpadded",
                "source_q_backing_heads": heads}, hardware)
        indices = remap(rows, topk, backend, hardware, count_valid=True, stream="caller_stream")
        return (*indices, ("prefill_kv_upconvert", gather), *core)
    if program not in ("sm90_fp8_flattened", "sm90_fp8_native_decode"):
        raise ValueError("unknown packed GLM FlashMLA source")
    native = program == "sm90_fp8_native_decode"
    q_lens = attrs["q_lens"]
    threshold = 1 if remap_source == "vllm_index_remap" else glm_sm90_decode_threshold(local_heads)
    if native and (variant != "dsa_sparse_decode" or heads not in (32, 64) or len(set(q_lens)) != 1
            or q_lens[0] > threshold):
        raise ValueError("packed GLM native decode requires uniform queries within the declared source branch")
    layout = {"batch": len(q_lens) if native else 1, "q_len": q_lens[0] if native else rows,
        "num_heads": heads, "topk": topk, "block_size": 64}
    backend.update(source_sequence_layout="native_batch" if native else "flattened_index_group",
        source_return_valid_counts=native, source_index_remap_stream=remap_stream)
    if not attrs["packed_schedule_build"]:
        _, _, _, batch, _, parts = geometry(layout, backend, hardware)
        backend.update(source_scheduler_state="provided_current_context", source_tile_scheduler_shape=(parts, 8),
            source_num_splits_shape=(batch + 1,))
    return fp8_attention(layout, dtype, backend, hardware, prepared_query=True,
        prepared_indices=remap_source == "vllm_index_group_reuse")
