"""Expand bound SM90 FlashMLA main launches into DSV4 source-ordered submissions."""
from dataclasses import replace
from functools import lru_cache

from astermind.engine.compute.sysprism.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.sysprism.src.kernel.launch_config.selection_primitives import require_dtype, require_shape


def dsv4_sparse_main_geometry(shape, dtype, execution_variant, attributes, sms):
    require_dtype(dtype, ("bf16",))
    batch, q_len, heads = require_shape(
        shape, ("batch", "q_len", "num_query_heads"))
    if heads % 64:
        raise ValueError(
            "DSV4 FlashMLA sparse attention requires num_query_heads "
            "divisible by the 64-head kernel tile")
    if execution_variant == "dsv4_sparse_decode":
        head_ctas = heads // 64
        if sms % head_ctas:
            raise ValueError(
                "DSV4 FlashMLA split-KV decode requires the SM count "
                "divisible by the head-CTA count")
        grid = (head_ctas, 1, sms // head_ctas)
        algorithm = "flashmla_dsv4_splitkv_sparse_decode"
    elif execution_variant == "dsv4_sparse_prefill":
        q_lens = tuple(attributes["q_lens"])
        if (len(q_lens) != batch
                or any(isinstance(q, bool) or not isinstance(q, int) or q <= 0 for q in q_lens)
                or max(q_lens) != q_len):
            raise ValueError("V4 sparse prefill query lengths disagree with batch shape")
        # flashmla.py passes concatenated q[query_start:query_end] to the
        # sparse kernel. Varlen requests do not create batch*max_q padding.
        grid = (sum(q_lens) * (heads // 64), 1, 1)
        algorithm = "flashmla_dsv4_sparse_prefill"
    else:
        raise ValueError(
            f"unhandled H200 DSV4 sparse variant: {execution_variant!r}")
    return algorithm, grid


def _validate_bound_main(main, shape, dtype, attributes, hardware, variant):
    if not hardware.supports_source_contract("vllm_0_30_symbolic_v4_sparse"):
        raise NotImplementedError("hardware lacks a native DSV4 sparse launch binding")
    algorithm, grid = dsv4_sparse_main_geometry(
        shape, dtype, variant, attributes, hardware.num_compute_units)
    if (not isinstance(main, LaunchConfig) or main.algorithm != algorithm or main.grid != grid
            or main.block != (384, 1, 1) or main.execution_variant not in (None, variant)):
        raise ValueError(f"{variant} stages require the bound FlashMLA main launch geometry")


def uses_v41_prefill_index_workspace(attributes):
    """A caller-supplied V4.1 output skips sentinel fill; schedule metadata is independent."""
    return "source_prefill_index_workspace" in attributes or "source_flashmla_schedule" in attributes


def dsv4_prefill_stage_launches(main, shape, dtype, attributes, hardware):
    """Expand the supplied sparse-prefill main with native gather/index launches."""
    variant = "dsv4_sparse_prefill"
    _validate_bound_main(main, shape, dtype, attributes, hardware, variant)
    requests = shape["batch"]
    ratio = shape["compress_ratio"]
    window = shape["window_size"]
    q_lens = attributes["q_lens"]
    kv_lens = attributes["kv_lens"]
    has_compressed = (attributes["compressed_tier"]
        if "compressed_tier" in attributes else ratio > 1)
    compressed_rows = sum(length // ratio for length in kv_lens) if has_compressed else 0
    gathered_rows = sum(q + min(kv - q, window - 1)
        for q, kv in zip(q_lens, kv_lens, strict=True))
    if "source_flashmla_schedule" in attributes:
        # CuTe uses out.shape[1] - offset, the maximum workspace width in
        # this source chunk. Each request owns its own CTA y-grid.
        compressed_rows = max(kv // ratio for kv in kv_lens) if has_compressed else 0
        gathered_rows = max(q + min(kv - q, window - 1) for q, kv in zip(q_lens, kv_lens, strict=True))
    total_rows = compressed_rows + gathered_rows
    worker_cap = -(-8192 // requests)
    stages = []
    if has_compressed:
        stages.append(("compressed_seq_floor_divide", LaunchConfig(
            "pytorch_2_13_sm90_int32_floor_divide_scalar_v4",
            (-(-requests // (128 * 8)), 1, 1), (128, 1, 1),
            execution_variant=variant)))
        stages.append(("compressed_cache_gather", LaunchConfig(
            "vllm_0_30_sm90_v4_dequant_gather_cutedsl",
            (requests, max(1, min(-(-total_rows // 4), worker_cap)), 1),
            (128, 1, 1), execution_variant=variant)))
    stages.append(("swa_cache_gather", LaunchConfig(
        "vllm_0_30_sm90_v4_dequant_gather_cutedsl",
        (requests, max(1, min(-(-gathered_rows // 4), worker_cap)), 1),
        (128, 1, 1), execution_variant=variant)))
    capacity = attributes["topk_capacity"] if has_compressed else 0
    combined = -(-(capacity + window) // 128) * 128
    # V4.1 supplies the two output arena views to combine_topk_swa_indices;
    # only its allocating branch issues torch.full. Consumers use topk_length.
    if not uses_v41_prefill_index_workspace(attributes):
        stages.append(("combined_index_sentinel_fill", LaunchConfig(
            "pytorch_2_13_sm90_fill_int32",
            (-(-(sum(q_lens) * combined) // (128 * 8)), 1, 1), (128, 1, 1),
            execution_variant=variant)))
    stages.append(("combine_topk_swa_indices", LaunchConfig(
        "vllm_0_30_sm90_v4_combine_topk_swa_indices_triton",
        (requests, 256, 1), (128, 1, 1), execution_variant=variant)))
    stages.append(("attention_main", main))
    return tuple(stages)


@lru_cache(maxsize=512)
def flashmla_v4_decode_partitions(swa, selected, slots):
    """SM90 sparse_decode.cpp and get_decoding_sched_meta.cu at 0eee43b.

    A record identifies a request plus the half-open interval of its 64-key
    panels assigned to a persistent worker. SWA (base) precedes compressed
    (extra). Empty SM partitions remain observable by the main kernel.
    """
    if not swa or len(swa) != len(selected) or min(swa) <= 0 or min(selected) < 0 or slots < 1:
        raise ValueError("invalid FlashMLA V4 split scheduler inputs")
    blocks = tuple(-(-base // 64) + -(-extra // 64) for base, extra in zip(swa, selected, strict=True))
    return flashmla_block_partitions(blocks, slots)


@lru_cache(maxsize=512)
def flashmla_block_partitions(blocks, slots):
    """Partition positive KV block counts as in FlashMLA get_decoding_sched_meta.cu.

    The pinned V4 sparse and v0.27.1 dense hosts both pass five units of
    overhead per request. Each partition retains its request and block range.
    """
    if not blocks or min(blocks) < 1 or slots < 1:
        raise ValueError("FlashMLA scheduling requires positive block and partition counts")
    overhead = 5
    target = -(-(sum(blocks) + overhead * len(blocks)) // slots) + overhead
    partitions = []
    splits = [0] * len(blocks)
    row = begin = 0
    for _ in range(slots):
        remaining = target
        pieces = []
        while row < len(blocks) and remaining > overhead:
            end = min(blocks[row], begin + remaining - overhead)
            pieces.append((row, begin, end))
            splits[row] += 1
            remaining -= overhead + end - begin
            begin = end
            if end == blocks[row]:
                row += 1
                begin = 0
        partitions.append(tuple(pieces))
    if row != len(blocks) or begin:
        raise ValueError("FlashMLA partition coverage disagrees with SM count")
    return tuple(partitions), tuple(splits)


def dsv4_decode_stage_launches(main, shape, dtype, attributes, hardware):
    """Expand the supplied split-KV main with native remap and combine launches."""
    variant = "dsv4_sparse_decode"
    _validate_bound_main(main, shape, dtype, attributes, hardware, variant)
    rows = sum(attributes["q_lens"])
    heads = shape["num_query_heads"]
    ratio = shape["compress_ratio"]
    has_compressed = (attributes["compressed_tier"]
        if "compressed_tier" in attributes else ratio > 1)
    stages = []
    if has_compressed and ratio in (1, 2, 4):
        stages.append(("compressed_index_remap", LaunchConfig(
            "vllm_0_30_sm90_v4_global_topk_indices_and_lens_triton",
            (rows, 1, 1), (128, 1, 1), execution_variant=variant)))
    if "source_flashmla_schedule" in attributes and attributes["source_flashmla_schedule"] == "build_current_context":
        stages.append(("schedule_metadata", LaunchConfig("flashmla_vllm_0_30_sm90_sparse_metadata",
            (1, 1, 1), (32, 1, 1), parameters={"dynamic_shared_bytes": float(4 * (5 * rows + 1))}, execution_variant=variant)))
    stages.append(("attention_main", main))
    slots = main.grid[2]
    split_bucket = -(-slots // 32) * 32
    stages.append(("attention_combine", LaunchConfig(
        f"flashmla_vllm_0_30_sm90_v4_sparse_combine_s{split_bucket}",
        (rows, 1, heads // 8), (256, 1, 1), execution_variant=variant)))
    return tuple(stages)


def dsv41_sparse_launch_groups(kernel, hardware):
    """Resolve every source chunk and its ordered launch geometry."""
    attrs = kernel.attributes
    if "source_flashmla_schedule" not in attrs:
        raise ValueError("V4.1 sparse launch groups require the declared FlashMLA schedule")
    if kernel.variant == "dsv4_sparse_decode":
        launches = dsv4_decode_stage_launches(kernel.launch, kernel.shape, kernel.dtype, attrs, hardware)
        _, splits = flashmla_v4_decode_partitions(tuple(attrs["swa_kv_lens"]),
            tuple(attrs["selected_kv_lens"]), kernel.launch.grid[2])
        if splits != attrs["split_counts"]:
            raise ValueError("V4.1 split counts differ from the pinned FlashMLA current-context scheduler")
        return ((kernel, launches),)
    if kernel.variant != "dsv4_sparse_prefill":
        raise ValueError(f"unknown V4.1 sparse launch group {kernel.variant!r}")
    sizes = attrs["source_flashmla_chunk_sizes"]
    if len(sizes) == 1:
        launches = dsv4_prefill_stage_launches(kernel.launch, kernel.shape, kernel.dtype, attrs, hardware)
        return ((kernel, launches),)
    _validate_bound_main(kernel.launch, kernel.shape, kernel.dtype, attrs, hardware, kernel.variant)
    groups, start = [], 0
    for size in sizes:
        end = start + size
        chunk_attrs = {**attrs, "source_flashmla_chunk_sizes": (size,)}
        for field in ("q_lens", "kv_lens", "selected_kv_lens", "swa_kv_lens"):
            chunk_attrs[field] = attrs[field][start:end]
        shape = dict(kernel.shape, batch=size, q_len=max(chunk_attrs["q_lens"]),
            kv_len=max(chunk_attrs["kv_lens"]), topk=max(chunk_attrs["selected_kv_lens"]))
        _, grid = dsv4_sparse_main_geometry(shape, kernel.dtype, kernel.variant, chunk_attrs, hardware.num_compute_units)
        main = replace(kernel.launch, grid=grid)
        child = replace(kernel, shape=shape, attributes=chunk_attrs, launch=main)
        groups.append((child, dsv4_prefill_stage_launches(main, shape, kernel.dtype, chunk_attrs, hardware)))
        start = end
    return tuple(groups)
