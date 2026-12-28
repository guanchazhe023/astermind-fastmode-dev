"""DSA V3.2 sparse FP8 FlashMLA source program on H200, excluding FA3.

The FlashMLA revision is owned by vLLM0.30's
cmake/external_projects/flashmla.cmake. Its sparse_decode.cpp,
sm90/decode/sparse/{config.h,splitkv_mla.cuh} and smxx/decode/combine
fix the rules below. vLLM's flashmla_sparse.py and sparse_utils.py own
concat, index conversion and query-head padding. Compiler registers and
static shared are separately unbound. No observed duration is consumed.
"""

from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from astermind.engine.compute.sysprism.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.sysprism.src.kernel.launch_config.glm_sparse import normalize_mla_q_concat_views, packed_glm_sparse_recipe
from astermind.engine.compute.sysprism.src.kernel.launch_config.selection_primitives import ceil_div, require_dtype, require_shape


def _require_source(dtype, attributes, hardware):
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("SM90 sparse FlashMLA requires H200 HWSpec")
    require_dtype(dtype, ("bf16",))
    if (attributes["model_execution_version"] != "vllm_0_30_0"
            or attributes["source_flashmla_snapshot"] != "vllm_0_30_cmake_pin"
            or attributes["source_kv_cache_layout"] != "fp8_ds_mla_656_aos"
            or attributes["source_dynamic_topk"] is not False
            or attributes["source_attn_sink"] != "none"
            or attributes["source_extra_cache"] != "none"
            or type(attributes["context_parallel_size"]) is not int
            or attributes["context_parallel_size"] != 1):
        raise NotImplementedError("DSA FlashMLA requires its explicit0.30 SM90 V3.2 FP8 cache and CP1 source")


def _geometry(shape, attributes, hardware):
    batch, q_len, heads, topk, page = require_shape(shape, ("batch", "q_len", "num_heads", "topk", "block_size"))
    if (heads > 128 or topk >= 2**31
            or batch * q_len * heads >= 2**31 or page != 64):
        raise NotImplementedError("DSA FlashMLA source head/topk/query extent is outside the bound domain")
    layout = attributes["source_sequence_layout"]
    if layout == "flattened_index_group":
        kernel_batch, kernel_q_len = 1, batch * q_len
    elif layout == "native_batch":
        kernel_batch, kernel_q_len = batch, q_len
    else:
        raise NotImplementedError("sparse FlashMLA requires its actual batch/query source layout")
    if kernel_q_len > 65535:
        raise NotImplementedError("SM90 sparse FlashMLA query extent exceeds CUDA grid.y capacity")
    padded_heads = 64 if heads <= 64 else 128
    sms = int(hardware.num_compute_units)
    parts = max(sms // kernel_q_len // (padded_heads // 64), 1)
    return batch * q_len, heads, padded_heads, kernel_batch, kernel_q_len, parts


def _v32_shared_bytes():
    """SharedMemoryPlan sizeof, from source's dense swizzled layout extents.

    Q=64x576 BF16; union=max(two K buffers,BF16 O,FP32 OAccum stride520);
    S=64x64 BF16 aligned1024; two64-bool validity vectors; four64-float
    vectors; seven8-byte ClusterTransactionBarrier objects. The aggregate
    has1024-byte alignment. This is host layout, not a register estimate.
    """
    q = 64 * 576 * 2
    union = max(2 * q, 64 * 512 * 2, ((64 - 1) * 520 + 512) * 4)
    before_s = ceil_div(q + union, 1024) * 1024
    used = before_s + 64 * 64 * 2 + 2 * 64 + 4 * 64 * 4 + 7 * 8
    return ceil_div(used, 1024) * 1024


def select_dsa_flashmla_core_recipe(shape, dtype, attributes, hardware):
    """Complete sparse FlashMLA call: optional metadata, main and combine.

    The SM90 path always submits combine even for one partition. Its host
    sets an opt-in shared limit but launches combine with zero dynamic
    shared bytes; the static compiler allocation remains a separate fact.
    """
    _require_source(dtype, attributes, hardware)
    rows, heads, padded, batch, q_len, parts = _geometry(shape, attributes, hardware)
    del rows, heads
    scheduler = attributes["source_scheduler_state"]
    if scheduler == "build_current_context":
        shared = 4 * (batch * 5 + 1)
        if shared > 232448:
            raise NotImplementedError("FlashMLA metadata exceeds the SM90 opt-in shared-memory domain")
        setup = (("schedule_metadata", LaunchConfig("flashmla_vllm_0_30_sm90_sparse_metadata",
            (1, 1, 1), (32, 1, 1), parameters={"dynamic_shared_bytes": float(shared)})),)
    elif scheduler == "provided_current_context":
        meta = attributes["source_tile_scheduler_shape"]
        splits = attributes["source_num_splits_shape"]
        if (not isinstance(meta, (tuple, list)) or not isinstance(splits, (tuple, list))
                or any(type(value) is not int for value in (*meta, *splits))
                or tuple(meta) != (parts, 8) or tuple(splits) != (batch + 1,)):
            raise ValueError("FlashMLA scheduler tensors must match actual SM90 batch/query partition geometry")
        setup = ()
    else:
        raise NotImplementedError("FlashMLA requires explicit current-context scheduler ownership")
    main = LaunchConfig(f"flashmla_vllm_0_30_sm90_v32_sparse_fp8_h{padded}",
        (padded // 64, q_len, parts), (384, 1, 1), cluster=(padded // 64, 1, 1),
        parameters={"dynamic_shared_bytes": float(_v32_shared_bytes()),
                    "source_programmatic_stream_serialization": 0.0})
    split_bucket = ceil_div(parts, 32) * 32
    combine = LaunchConfig(f"flashmla_vllm_0_30_sm90_v32_sparse_combine_s{split_bucket}",
        (batch * q_len, 1, padded // 8), (256, 1, 1),
        parameters={"dynamic_shared_bytes": 0.0, "source_programmatic_stream_serialization": 1.0})
    return (*setup, ("attention_main", main), ("attention_combine", combine))


def concat_mla_q_launch(token_head_pairs, *, standalone=False):
    """cache_kernels.cu dispatches eight warps per CTA, one per live head."""
    return LaunchConfig("vllm_0_30_sm90_concat_mla_q_d512_r64",
        (ceil_div(token_head_pairs, 8), 1, 1), (256, 1, 1),
        execution_variant="gather" if standalone else None,
        parameters={"dynamic_shared_bytes": 0.0})


def _index_remap_recipe(rows, topk, attributes, hardware, *, count_valid, stream):
    """vLLM sparse_utils.py::_remap_tiling; distinct from the core CUDA API."""
    from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.torch_vector_launch import select_torch213_fill_launch
    if topk % 128:
        raise ValueError("vLLM sparse index remap requires a multiple of its 128-column BLOCK_N")
    setup = []
    width, threads = 128, 128
    algorithm = "vllm_0_30_sm90_sparse_index_remap_tiled"
    if count_valid:
        def fill(count):
            return select_torch213_fill_launch({"element_count": count}, "int32",
                {**attributes, "source_input_layout": "contiguous_aligned_16"}, hardware)
        setup.append(("index_sentinel_fill", fill(rows * topk)))
        if topk & (topk - 1):
            setup.append(("valid_count_zero", fill(rows)))
            algorithm = "vllm_0_30_sm90_sparse_index_remap_count_compact_tiled"
        else:
            width, threads = topk, 256
            algorithm = "vllm_0_30_sm90_sparse_index_remap_count_compact"
    remap = LaunchConfig(algorithm, (rows, topk // width, 1), (threads, 1, 1),
        parameters={"source_index_group_side_stream": float(stream == "index_group_side_stream")})
    return (*setup, ("index_remap", remap))


def select_dsa_flashmla_attention_recipe(shape, dtype, attributes, hardware, *, prepared_query=False,
                                         prepared_indices=False):
    """Prepared logical indices and Q halves through the sparse FP8 output.

    Return existing LaunchConfig/PhysicalTransferConfig stages. This does
    not attach one kernel to a complete SPARSE_ATTN KernelSpec. Concat,
    remap, optional padded Q Fill/Copy, main and combine remain separate.
    Inputs are already contiguous INT32 indices and the actual BMM-NoPE/
    contiguous-RoPE views. Metadata/setup producers outside this call are
    represented only when explicitly requested by source_scheduler_state.
    """
    from astermind.engine.compute.sysprism.src.kernel.kernel_spec import PhysicalTransferConfig
    from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.torch_vector_launch import (
        select_torch213_fill_launch, select_torch213_strided_copy_launch)
    _require_source(dtype, attributes, hardware)
    rows, heads, padded, batch, q_len, parts = _geometry(shape, attributes, hardware)
    del batch, q_len, parts
    if (attributes["source_q_layout"] != "bmm_transposed_nope_contiguous_rope"
            or attributes["source_index_inputs_layout"] != "contiguous_int32"
            or attributes["tensor_iterator_source"] != "pytorch_2_13_sm90"):
        raise NotImplementedError("DSA sparse caller requires its actual Q/index/Torch2.13 source layouts")
    count_valid = attributes["source_return_valid_counts"]
    if type(count_valid) is not bool:
        raise TypeError("sparse index remap requires the actual valid-count branch")
    remap_stream = attributes["source_index_remap_stream"]
    if remap_stream not in ("caller_stream", "index_group_side_stream"):
        raise NotImplementedError("sparse index remap requires its actual source stream ownership")
    topk, = require_shape(shape, ("topk",))
    concat = concat_mla_q_launch(rows * heads)
    remap = () if prepared_indices else _index_remap_recipe(
        rows, topk, attributes, hardware, count_valid=count_valid, stream=remap_stream)
    if heads < padded:
        elements = rows * heads * 576
        zero = select_torch213_fill_launch({"element_count": rows * padded * 576}, "bf16",
            {**attributes, "source_input_layout": "contiguous_aligned_16"}, hardware)
        if rows == 1:
            # All outer size-one dimensions disappear in TensorIterator;
            # both live views are contiguous, distinct allocations.
            copy = PhysicalTransferConfig(algorithm="stream_copy", bytes=elements * 2,
                direction="d2d", link="dram")
        else:
            maximum_offset = 2 * ((rows - 1) * padded * 576 + heads * 576 - 1)
            copy = select_torch213_strided_copy_launch({"element_count": elements}, "bf16",
                {**attributes, "source_input_layout": "strided_nocast",
                 "source_copy_flags": "same_nonnegated_real_dtype",
                 "source_maximum_offset_bytes": maximum_offset}, hardware)
        padding = (("q_padding_fill", zero), ("q_padding_copy", copy))
    else:
        padding = ()
    core = select_dsa_flashmla_core_recipe(shape, dtype, attributes, hardware)
    prefix = () if prepared_query else (("q_concat", concat),)
    return (*prefix, *remap, *padding, *core)


@lru_cache(maxsize=1)
def _balanced_dp4_flashmla_geometry():
    """Grid/block evidence only. Other launch fields retain their source provenance."""
    root = Path(__file__).resolve().parents[4]
    path = root / "microbench/nvidia_h200/references/glm53_dp4_flashmla_launch_geometry_sm90.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "732fd8c3dbd7114c7002465390449d20eec2fe90e8de7fcf3327ab52098e75c8":
        raise ValueError("GLM FlashMLA graph launch evidence hash mismatch")
    record = json.loads(data)
    if (record["schema_version"] != 1 or record["artifact_type"] != "production_kernel_launch_geometry"
            or record["hardware_id"] != "nvidia_h200" or record["duration_columns_read"] is not False
            or record["production_or_evaluation_duration_consumed"] is not False
            or record["workload"] != "glm53_fp8_tp2_dp4_ep8_full_graph_decode_4x4_q1_mtp_off"):
        raise ValueError("invalid H200 GLM FlashMLA launch evidence")
    stages = {}
    for kernel in record["kernels"]:
        role = kernel["operator"]
        if role in stages or kernel["distinct_geometry_count"] != 1:
            raise ValueError("conflicting H200 GLM FlashMLA graph launch evidence")
        geometry, = kernel["geometries"]
        stages[role] = tuple(geometry["grid"]), tuple(geometry["block"])
    if stages.keys() != {"attention_main", "attention_combine"}:
        raise ValueError("incomplete H200 GLM FlashMLA graph launch evidence")
    return stages


def select_packed_glm_sparse_recipe(shape, dtype, variant, attrs, hardware):
    recipe = packed_glm_sparse_recipe(shape, dtype, variant, attrs, hardware,
        require_source=_require_source, geometry=_geometry, remap=_index_remap_recipe,
        prefill_core=select_dsa_bf16_flashmla_core_recipe, fp8_attention=select_dsa_flashmla_attention_recipe)
    if "glm_flashmla_launch_observation" not in attrs:
        return recipe
    if (attrs["glm_flashmla_launch_observation"] is not True
            or attrs["packed_sparse_program"] != "sm90_fp8_native_decode" or tuple(attrs["q_lens"]) != (1,) * 4
            or shape["num_query_heads"] != 32 or attrs["topk_capacity"] != 2048 or hardware.num_compute_units != 132):
        raise ValueError("observed GLM FlashMLA requires the captured H200 native four-row decode")
    geometries = _balanced_dp4_flashmla_geometry()
    return tuple((role, replace(launch, grid=geometries[role][0], block=geometries[role][1]))
                 if role in geometries else (role, launch) for role, launch in recipe)


def sm90_sparse_prefill_shared_bytes(qk_dim):
    # SM90 KernelTemplate::SharedMemoryPlan. D576 aliases one probability
    # panel with the K RoPE tail. D512 allocates both panels separately.
    if qk_dim not in (512, 576):
        raise ValueError("SM90 sparse prefill shared layout requires D512 or D576")
    q_o_and_two_k = 3 * 64 * qk_dim * 2
    scores = (2 if qk_dim == 512 else 1) * 64 * 64 * 2
    validity_float_workspace_and_barriers = 128 + 32 * 8 + 64 * 8 + 2 * 64 * 4 + 10 * 8
    return ceil_div(q_o_and_two_k + scores + validity_float_workspace_and_barriers, 16) * 16


def select_dsa_bf16_flashmla_core_recipe(shape, dtype, attributes, hardware, *, decode_only=False):
    """Pinned SM90 phase1 grid: one CTA per query row and group of 64 heads."""
    from astermind.engine.compute.sysprism.src.kernel.kernel_spec import PhysicalTransferConfig
    from astermind.engine.compute.sysprism.src.kernel.launch_config.nvidia_h200.torch_vector_launch import select_torch213_strided_copy_launch
    from astermind.engine.compute.sysprism.src.kernel.launch_config import TilingSpec
    require_dtype(dtype, ("bf16",))
    rows, heads, dim, value, topk = require_shape(shape, (
        "rows", "num_heads", "qk_head_dim", "v_head_dim", "topk"))
    packs = ceil_div(heads, 64)
    window = ("sparse_tile_model" in attributes
        and attributes["sparse_tile_model"] == "sm90_bf16_causal_window_reference")
    if (hardware.hardware_id != "nvidia_h200" or packs not in (1, 2)
            or (dim, value) != (576, 512) or (topk % 128 and not window)
            or topk >= 2**31 or rows * packs >= 2**31):
        raise NotImplementedError("BF16 sparse FlashMLA requires SM90 D576/V512, up to 128 heads and aligned top-k")
    algorithm = ("sm90_bf16_d576_implicit_causal_window_reference" if window
        else "flashmla_vllm_0_30_sm90_v32_sparse_prefill_bf16_d576_topk_length")
    kimi = ("sparse_tile_model" in attributes
        and attributes["sparse_tile_model"] == "kimi_k31_single_tile_remap_bf16_core_reference")
    if kimi:
        # vLLM f4c96184, flashmla_sparse.py::_should_use_bf16_small_head_kernel.
        # Its FlashMLA pin b18ed744 uses legacy/sm90 phase1 for 64/128
        # padded heads. A small-head launch instead selects ETAP or mma.sync.
        if heads in (8, 16, 32) and rows > hardware.num_compute_units * (2 if heads == 32 else 1):
            raise NotImplementedError("Kimi K3.1 SM90 small-head sparse kernel has a different CTA program")
        algorithm = "kimi_k31_flashmla_sm90_bf16_phase1_d576_topk_length"
    main = LaunchConfig(algorithm,
        (rows * packs, 1, 1), (384, 1, 1), cluster=(1, 1, 1),
        parameters={"dynamic_shared_bytes": float(sm90_sparse_prefill_shared_bytes(dim))} if not window else {},
        tiling=TilingSpec({"heads": 64, "selected_kv": 64, "qk_head_dim": 576, "value_head_dim": 512}))
    padded = packs * 64
    layout = attributes["source_q_input_layout"]
    if layout == "caller_padded_head_backing":
        if attributes["source_q_backing_heads"] != padded:
            raise ValueError("BF16 sparse caller backing must cover the actual padded head count")
        padding = ()
    elif layout == "contiguous_unpadded":
        if heads == padded:
            padding = ()
        elif rows == 1:
            padding = (("q_padding_copy", PhysicalTransferConfig(algorithm="stream_copy",
                bytes=rows * heads * dim * 2, direction="d2d", link="dram")),)
        else:
            maximum_offset = 2 * ((rows - 1) * padded * dim + heads * dim - 1)
            padding = (("q_padding_copy", select_torch213_strided_copy_launch(
                {"element_count": rows * heads * dim}, "bf16", {**attributes,
                    "source_input_layout": "strided_nocast", "source_copy_flags": "same_nonnegated_real_dtype",
                    "source_maximum_offset_bytes": maximum_offset}, hardware)),)
    else:
        raise NotImplementedError("BF16 sparse Q requires its actual concatenated tensor/backing layout")
    if kimi:
        # K3.1 sparse_utils.py::_remap_tiling with return_valid_counts=True.
        # One 8-warp CTA compacts the row and writes its own sentinel tail.
        if topk != 2048:
            raise NotImplementedError("Kimi K3.1 sparse remap requires its 2048-index row")
        remap = LaunchConfig("kimi_k31_sparse_index_remap_count_and_pad", (rows, 1, 1), (256, 1, 1),
            parameters={"source_index_group_side_stream": float(decode_only)})
        return (("index_remap", remap), *padding, ("attention_main", main))
    return (*padding, ("attention_main", main))


def select_dsa_bf16_flashmla_attention_recipe(shape, dtype, attributes, hardware):
    """BF16 sparse wrapper from prepared concatenated Q and logical indices.

    vLLM0.30 _forward_bf16_kv uses sparse_prefill_fwd for both phases.
    The CMake-pinned SM90 phase1 kernel takes BF16 D576 KV directly;
    there is no cache quantization, decode scheduler, split or combine.
    Q already produced into the caller's padded arena needs no copy.
    The standalone tensor-Q branch uses new_empty plus a live-head copy,
    never a padding fill. Register/shared compiler facts remain unbound.
    """
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("BF16 sparse FlashMLA source requires H200 HWSpec")
    require_dtype(dtype, ("bf16",))
    if (attributes["model_execution_version"] != "vllm_0_30_0"
            or attributes["source_flashmla_snapshot"] != "vllm_0_30_cmake_pin"
            or attributes["source_component"] != "vllm_0_30_flashmla_sparse_bf16"
            or attributes["source_attention_backend"] != "flashmla_sparse"
            or attributes["source_kv_cache_layout"] != "paged_bf16_rows_576"
            or attributes["source_index_inputs_layout"] != "contiguous_int32"
            or attributes["source_metadata_layout"] != "contiguous_int32_request_ids_and_block_table"
            or attributes["source_attn_sink"] != "none"
            or attributes["source_extra_cache"] != "none"
            or attributes["source_hisparse"] is not False
            or attributes["source_parallel_mode"] != "pcp1_dcp1"
            or attributes["tensor_iterator_source"] != "pytorch_2_13_sm90"):
        raise NotImplementedError("BF16 sparse FlashMLA requires its exact source, cache and CP1 metadata")
    rows, heads, dim, value, topk, page, stride = require_shape(shape, (
        "rows", "num_heads", "qk_head_dim", "v_head_dim", "topk", "block_size", "block_stride_rows"))
    core = select_dsa_bf16_flashmla_core_recipe(shape, dtype, attributes, hardware)
    if page % 16 or stride < page:
        raise NotImplementedError("BF16 sparse FlashMLA requires a compatible paged KV stride")
    state = attributes["source_index_remap_state"]
    if state == "build_current_indices":
        stream = attributes["source_index_remap_stream"]
        if stream not in ("caller_stream", "index_group_side_stream"):
            raise NotImplementedError("BF16 sparse index remap requires actual stream ownership")
        setup = _index_remap_recipe(rows, topk, attributes, hardware, count_valid=True, stream=stream)
    elif state == "provided_current_indices_and_counts":
        if (attributes["source_physical_indices_shape"] != (rows, topk)
                or attributes["source_valid_counts_shape"] != (rows,)
                or attributes["source_index_producer_state"] != "same_current_logical_indices_ready"):
            raise ValueError("BF16 sparse index reuse requires actual current-index producer and matching buffers")
        setup = ()
    else:
        raise NotImplementedError("BF16 sparse attention requires explicit current-index remap ownership")
    return (*setup, *core)
