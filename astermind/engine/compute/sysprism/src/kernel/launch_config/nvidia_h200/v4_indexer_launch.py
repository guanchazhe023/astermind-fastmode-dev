"""Prepared vLLM0.30 V4 indexer programs on H200,without duration inputs.

Attention.DeepseekV4Indexer owns short-context dispatch and Q preparation;
layers.sparse_attn_indexer owns clear,prefill chunks and decode scoring.
DeepGEMM/TopK host algorithms are shared with DSA through the H200 source
owner,not a different hardware package. Projection GEMMs and compressor
are separate producers,which must join before this prepared scoring body.
Compiler resources,CP/FP4 and padded decode packing are not approximated.
"""

from astermind.engine.compute.sysprism.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.sysprism.src.kernel.launch_config.selection_primitives import ceil_div, require_dtype, require_shape
from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.dsa_launch import (
    select_dsa_decode_indexer_recipe, select_dsa_prefill_indexer_chunk_recipe)
from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.torch_vector_launch import select_torch213_fill_launch


def _source(attributes, hardware):
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("V4 indexer source requires H200 HWSpec")
    if (attributes["model_execution_version"] != "vllm_0_30_0"
            or attributes["source_component"] != "vllm_0_30_deepseek_v4_indexer"):
        raise NotImplementedError("V4 indexer requires its exact0.30 source identity")


def cutedsl_indexer_q_launch(rows, heads, *, execution_variant=None):
    """IndexerQFp8Kernel: eight lanes per 128-wide head and 128 threads per CTA."""
    if rows <= 0 or heads not in (32, 64):
        raise ValueError("CuTeDSL indexer Q requires positive rows and 32 or 64 heads")
    coarsen = 1 if rows < 512 else 4
    threads_per_token = heads // coarsen * 8
    return LaunchConfig(f"vllm_0_30_sm90_v4_indexer_q_fp8_cutedsl_coarsen{coarsen}",
        (ceil_div(rows * threads_per_token, 128), 1, 1), (128, 1, 1), execution_variant=execution_variant)


def indexer_q_launch(rows, heads, provider, *, execution_variant=None):
    if provider == "vllm_0_30_cuda_distribution_cutedsl":
        return cutedsl_indexer_q_launch(rows, heads, execution_variant=execution_variant)
    if provider != "vllm_0_30_cuda_distribution_triton":
        raise NotImplementedError("SM90 indexer Q requires a declared CuTeDSL or Triton provider")
    if rows <= 0 or heads != 64:
        raise ValueError("Triton V4 indexer Q requires positive rows and 64 heads")
    return LaunchConfig("vllm_0_30_sm90_v4_indexer_q_fp8_triton", (rows, heads, 1), (32, 1, 1),
        execution_variant=execution_variant)


def select_v4_indexer_q_launch(shape, dtype, attributes, hardware):
    """Complete fused GPT-J RoPE/quant/FP32 weight-fold,after Q projection.

    CuTeDSL is selected by the actual has_cutedsl result,never shape or an
    error-driven fallback. Its coarsening boundary is512 tokens,not heads.
    Both paths produce FP8 Q with its scale folded into FP32 weights; no
    separate Q-scale tensor or pre/post cast kernel is invented.
    """
    _source(attributes, hardware)
    require_dtype(dtype, ("bf16",))
    rows, heads, dim, rope = require_shape(shape, ("rows", "num_heads", "head_dim", "rope_dim"))
    if (heads, dim, rope) != (64, 128, 64):
        raise NotImplementedError("V4 indexer Q binds the replicated64-head128/GPT-J64 source domain")
    if (attributes["source_input_layout"] != "contiguous_aligned_16"
            or attributes["source_position_dtype"] != "int64"
            or attributes["source_rope_cache_dtype"] != "fp32"
            or attributes["source_weights_dtype"] != "bf16"
            or attributes["source_quantization"] != "fp8_e4m3fn"):
        raise NotImplementedError("V4 indexer Q requires actual contiguousBF16 Q/weights,INT64 positions andFP32 rotary cache")
    available = attributes["source_has_cutedsl"]
    if type(available) is not bool:
        raise TypeError("V4 source_has_cutedsl must be the actual runtime boolean")
    return indexer_q_launch(rows, heads,
        "vllm_0_30_cuda_distribution_cutedsl" if available else "vllm_0_30_cuda_distribution_triton")


def short_context_fill_launch(rows, *, execution_variant=None):
    # vLLM 0.30 deepseek_v4 and deepseek_v41 attention.py both launch
    # _fill_short_context_topk_indices with one eight-warp program per row.
    return LaunchConfig("vllm_dsv4_short_context_topk_triton",
        (rows, 1, 1), (256, 1, 1), execution_variant=execution_variant)


def select_v4_short_context_indexer_recipe(shape, dtype, attributes, hardware):
    """The complete candidate-fill body,with compressor already joined.

    Metadata max_seq_len and stream capture are actual caller inputs. This
    route skips Q projection/quant and scoring. Existing shared topk storage
    is fully overwritten including-1 tails; no new copy/clear is submitted.
    """
    _source(attributes, hardware)
    require_dtype(dtype, ("int32",))
    rows, topk, ratio, max_seq = require_shape(shape, ("rows", "topk", "compress_ratio", "max_seq_len"))
    if ratio != 4 or topk not in (512, 1024):
        raise NotImplementedError("V4 short-context source binds C4 Flash/Pro top-k domains")
    capture = attributes["source_stream_capturing"]
    if type(capture) is not bool:
        raise TypeError("V4 stream capture state must be an actual boolean")
    if capture or max_seq // ratio > topk:
        raise NotImplementedError("V4 source selects scoring rather than the short-context fill")
    if (attributes["source_positions_dtype"] != "int64"
            or attributes["source_topk_buffer_layout"] != "shared_contiguous_int32"
            or attributes["source_compressor_state"] != "cache_ready"):
        raise NotImplementedError("V4 short-context fill requires its real sharedbuffer,positions andcache producer")
    return (("short_context_fill", short_context_fill_launch(rows)),)


def _count(mapping, key):
    value = mapping[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"V4 indexer {key} must be a non-negative integer")
    return value


def select_v4_prepared_indexer_recipe(shape, dtype, attributes, hardware):
    """Complete mixed/prefill/decode scorer after Q quant and cache update.

    CPU chunk records come from actual metadata,not a shape-chosen planner.
    Each chunk carries its maximum K view extent,actual local row count and
    skip-gather proof. The latter controls the empty branch; it cannot be
    replaced by the allocated view extent. Empty local K chunks still
    submit their explicit redundant fill. Source decode schedule is already
    prepared by metadata ownership. Native contiguous next_n1/2/4 only.
    """
    _source(attributes, hardware)
    require_dtype(dtype, ("fp8",))
    rows, heads, dim, topk, ratio = require_shape(shape, ("rows", "num_heads", "head_dim", "topk", "compress_ratio"))
    if (heads, dim, ratio) != (64, 128, 4) or topk not in (512, 1024):
        raise NotImplementedError("V4 prepared scorer binds replicated64-head128 C4 Flash/Pro FP8 domains")
    if (attributes["source_indexer_input_stage"] != "quantized_q_weights_and_cache_ready"
            or attributes["source_parallel_mode"] != "pcp1_dcp1"
            or attributes["source_topk_buffer_layout"] != "shared_contiguous_int32"
            or attributes["source_dense_mha_metadata_layer"] != "none"
            or attributes["tensor_iterator_source"] != "pytorch_2_13_sm90"):
        raise NotImplementedError("V4 scorer requires actual prepared FP8/cache/metadata andTorch2.13 sharedoutput")
    decode_rows, prefill_rows = (_count(shape, field) for field in ("num_decode_tokens", "num_prefill_tokens"))
    if decode_rows + prefill_rows != rows:
        raise NotImplementedError("V4 scorer currently requires native rows without extra hidden-state graph padding")
    chunks = attributes["source_prefill_chunks"]
    if not isinstance(chunks, (tuple, list)):
        raise TypeError("V4 source prefill chunks must be explicit metadata records")
    fill_attrs = {"tensor_iterator_source": attributes["tensor_iterator_source"],
                  "source_input_layout": "contiguous_aligned_16"}
    def fill(count):
        return select_torch213_fill_launch({"element_count": count * topk}, "int32", fill_attrs, hardware)
    clear_fields = {"source_topk_clear_rows", "source_topk_clear_state", "source_topk_phase_token_start"}
    present = clear_fields & set(attributes)
    if present and present != clear_fields:
        raise ValueError("V4 shared clear requires its complete invocation binding")
    if present:
        clear_rows = _count(attributes, "source_topk_clear_rows")
        token_start = _count(attributes, "source_topk_phase_token_start")
        if clear_rows <= rows:
            raise ValueError("V4 shared clear must cover both actual phase slices")
        clear_state = attributes["source_topk_clear_state"]
        if clear_state == "owned_current_invocation":
            if decode_rows or not prefill_rows or token_start != clear_rows - rows:
                raise ValueError("V4 shared clear belongs to the first prefill phase")
            stages = [("clear_topk", fill(clear_rows))]
        elif clear_state == "provided_current_invocation":
            if prefill_rows or not decode_rows or token_start != 0:
                raise ValueError("V4 shared clear consumer must be the following decode phase")
            stages = []
        else:
            raise ValueError("V4 shared clear state must bind this exact invocation")
    else:
        token_start = 0
        stages = [("clear_topk", fill(rows))]
    cursor = token_start + decode_rows
    for chunk in chunks:
        start, end, kv_rows = (_count(chunk, field) for field in ("token_start", "token_end", "kv_rows"))
        local_rows = _count(chunk, "local_total_seq_lens")
        if local_rows > kv_rows:
            raise ValueError("V4 local K rows exceed the actual maximum K view extent")
        if start != cursor or not start < end <= token_start + rows:
            raise ValueError("V4 source chunks must partition the actual contiguous prefill suffix")
        cursor = end
        if local_rows == 0:
            stages.append(("empty_chunk_fill", fill(end - start)))
            continue
        chunk_shape = {"rows": end - start, "kv_rows": kv_rows, "num_heads": heads, "head_dim": dim, "topk": topk}
        chunk_attrs = {**attributes, "source_schedule_metadata": "none", "source_kv_scale_dtype": "fp32",
            "source_skip_kv_gather": chunk["skip_kv_gather"], "source_gather_input_state": chunk["gather_input_state"],
            "quant_block_size": 128}
        stages.extend(select_dsa_prefill_indexer_chunk_recipe(chunk_shape, dtype, chunk_attrs, hardware))
    if cursor != token_start + rows:
        raise ValueError("V4 source chunks do not cover all actual prefill rows")
    if decode_rows:
        if (attributes["source_decode_layout"] != "native_contiguous"
                or attributes["source_schedule_metadata"] != "provided_current_context"):
            raise NotImplementedError("V4 padded decode pack/unpack requires its complete source program")
        batch, next_n = require_shape(shape, ("batch", "next_n"))
        if batch * next_n != decode_rows:
            raise ValueError("V4 native decode rows disagree with actual batch andnext_n")
        stages.extend(select_dsa_decode_indexer_recipe(shape, dtype, attributes, hardware))
    return tuple(stages)


def select_v41_logits_recipe(shape, attributes, hardware):
    """DeepseekV41IndexerBackend on SM90 accepts 64 uncompressed tokens per kernel page."""
    from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.dsa_logits_launch import (
        select_dsa_decode_logits_launch, select_dsa_prefill_logits_launch)
    from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.dsa_launch import select_dsa_prefill_cache_gather_launch

    ratio = shape["compress_ratio"]
    heads, dim = shape["num_query_heads"], shape["head_dim"]
    if ratio not in (1, 2) or heads != 32 or dim != 128 or attributes["context_parallel_size"] != 1:
        raise ValueError("V4.1 FP8 logits require a prepared CP1 C1/C2 32-head program")
    rows = sum(attributes["q_lens"])
    sms = hardware.num_compute_units
    fields = {"model_execution_version": "vllm_0_30_0", "source_deepgemm_snapshot": "vllm_0_30_cmake_pin",
        "source_q_scale": "none_folded_into_fp32_weights", "source_input_layout": "contiguous_aligned_16",
        "clean_logits": False, "source_num_sms": sms}
    physical = {"rows": rows, "head_dim": dim, "num_heads": heads}
    width = attributes["v41_logits_width"]
    if attributes["request_phases"] == ("prefill",) * shape["batch"]:
        if width != sum(kv // ratio for kv in attributes["kv_lens"]) or width <= 0:
            raise ValueError("V4.1 prefill requires a nonempty packed gather before scoring")
        fields.update(source_kv_scale_dtype="fp32", source_schedule_metadata="none", quant_block_size=128)
        gather = select_dsa_prefill_cache_gather_launch({"rows": width, "head_dim": dim}, "uint8", fields, hardware)
        logits = select_dsa_prefill_logits_launch({**physical, "kv_rows": width}, "fp8", fields, hardware)
        return (("cache_gather", gather), ("logits", logits))
    if (attributes["q_lens"] != (1,) * rows or width < max(attributes["kv_lens"]) // ratio
            or attributes["request_phases"] != ("decode",) * rows):
        raise ValueError("V4.1 paged logits require one query per request and its configured cache extent")
    fields.update(source_context_lens_layout="contiguous_int32_2d", source_indices="none",
        source_kv_cache_layout="paged_fp8_128_plus_fp32_scale", source_block_table_inner_stride=1,
        source_schedule_shape=(sms + 1, 2))
    physical.update(batch=rows, next_n=1, block_size=64 // ratio, max_model_len=width)
    return (("logits", select_dsa_decode_logits_launch(physical, "fp8", fields, hardware)),)


def select_v41_row_topk_recipe(shape, attrs, hardware):
    from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.dsa_launch import (
        select_dsa_decode_topk_launch, select_dsa_prefill_topk_launches)
    rows = sum(attrs["q_lens"])
    extent = attrs["v41_logits_width"]
    fields = {"model_execution_version": "vllm_0_30_0", "source_logits_inner_stride": 1, "indexer_topk_backend": "auto"}
    physical = {"rows": rows, "topk": attrs["topk_capacity"]}
    if attrs["request_phases"] == ("prefill",) * shape["batch"]:
        if extent != sum(kv // shape["compress_ratio"] for kv in attrs["kv_lens"]):
            raise ValueError("V4.1 packed selection requires its actual score extent")
        launches = select_dsa_prefill_topk_launches(physical, "fp32", fields, hardware)
        return tuple(zip(("insertion", "radix")[:len(launches)], launches, strict=True))
    if attrs["q_lens"] != (1,) * rows or extent < max(attrs["kv_lens"]) // shape["compress_ratio"]:
        raise ValueError("V4.1 paged selection requires native single-token rows within its score view")
    launch = select_dsa_decode_topk_launch({**physical, "logits_stride": ceil_div(extent, 256) * 256},
        "fp32", fields, hardware)
    return (("decode_topk", launch),)


def select_candidate_stage_launch(shape, attrs, hardware):
    """candidate_blocks.py and ATen 2.13 TensorTopK.cpp / Sort.cu, FP32 scores."""
    from astermind.engine.compute.sysprism.src.kernel.launch_config import LaunchConfig
    rows, width = attrs["candidate_rows"], attrs["candidate_width"]
    blocks = ceil_div(width, 8)
    if (hardware.hardware_id != "nvidia_h200" or min(rows, width) <= 0
            or shape["element_count"] != rows * width or attrs["candidate_output_columns"] != 2048
            or blocks > 2048):
        raise NotImplementedError("candidate pricing requires a complete single chunk with <=2048 score blocks")
    stage = attrs["candidate_stage"]
    if attrs["candidate_mode"] == "write":
        if stage == "block_max":
            grid, block = (rows, ceil_div(blocks, 128), 1), (128, 1, 1)
        elif stage == "select_radix_reference":
            # ATen sbtopk::launch. Fixed single-block radix reference also
            # provides a physical scenario if the provider selects mbtopk.
            grid, block = (rows, 1, 1), (min(1024, ceil_div(blocks, 32) * 32), 1, 1)
        elif stage == "order_reference":
            # Small sorts use Bitonic (<=32) or WarpMerge (<=128). The
            # native wrapper obtains rows/CTA from cudaOccupancy; take one
            # row per CTA as a declared reference. MediumRadix is one row
            # per CTA with 32 FP32 keys/thread.
            if blocks == 1:
                raise ValueError("one selected block never submits a separate sort")
            threads = (16 if blocks <= 32 else 32 if blocks <= 1024 else
                64 if blocks <= 2048 else 128)
            grid, block = (rows, 1, 1), (threads, 1, 1)
        elif stage == "store":
            grid, block = (rows, 8, 1), (128, 1, 1)
        else:
            raise ValueError("unknown candidate writer stage")
    elif attrs["candidate_mode"] == "mask":
        if stage == "flags":
            grid = (rows, 1, 1)
        elif stage == "mask":
            grid = (rows, ceil_div(width, 1024), 1)
        else:
            raise ValueError("unknown candidate mask stage")
        block = (128, 1, 1)
    else:
        raise ValueError("candidate stage requires a producer/consumer mode")
    return LaunchConfig("v41_candidate_" + stage, grid, block,
        execution_variant="elementwise", parameters={"dynamic_shared_bytes": 0.0})
