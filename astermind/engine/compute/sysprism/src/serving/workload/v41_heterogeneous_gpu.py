"""BW1100 aggregate work estimate for the fixed V4.1 Flash heterogeneous scenario.

Dimensions and precision follow DeepseekV41Attention, SymbolicV41Engram,
DeepseekV4MLP, and the fixed full-arena handoff. Each matrix body takes the
larger of compute and compulsory HBM service. Vector work uses logical HBM
traffic, as in the original BW1100 scenario. FP8 checkpoint linears assume
native FP8 arithmetic; grouped wo_a uses BF16. This is not a BW1100 launch
trace. Internal tiling, dispatch startup, and cache-miss latency are unknown.
"""

from functools import lru_cache
from math import isfinite


def pd_handoff_bytes(model, *, rows, max_context):
    """Full logical rank replica and sampled INT64 token per request."""
    if (model.model_type != "deepseek_v41" or model.is_dspark_draft
            or any(type(value) is not int or value < 1 for value in (rows, max_context))):
        raise ValueError("handoff requires V4.1 target, positive request count and context")
    capacity = ((max_context + 127) // 128) * 128
    return rows * (int(capacity * model.kv_bytes_per_token_per_tensor_parallel_rank(8)) + 8)


@lru_cache(maxsize=256)
def _visible(rows, context, ratio, limit, prefill):
    """Causal cells in a batch of equal-length sequences, divided by ratio."""
    if not prefill:
        return rows * min(context // ratio, limit)
    # floor(t/ratio), saturated once t >= limit*ratio. Split into full
    # constant-height runs and the trailing partial run, for t=1..context.
    end = min(context + 1, ratio * limit)
    runs, remainder = divmod(end, ratio)
    triangular = ratio * runs * (runs - 1) // 2 + runs * remainder
    return rows * (triangular + (context + 1 - end) * limit)


def estimate_gpu_stage(model, gpu, *, phase, rows, context, pcie_bytes_s):
    """One TP8 prefill group or one active TP1 decode DP lane.

    rows counts requests; context includes the current query token.
    Decode includes local weighted merge and shared MLP, excluding routed
    experts and their network/dispatch pack. Per-layer shared MLP time can
    overlap the offloaded experts in the integrating schedule.
    """
    if model.model_type != "deepseek_v41" or model.is_dspark_draft or gpu.hardware_id != "hygon_bw1100":
        raise ValueError("requires V4.1 target and the BW1100 scenario")
    if not gpu.gpu_vector_memory_only:
        raise ValueError("BW1100 estimate requires the explicit memory-only vector scenario")
    if phase not in ("decode", "prefill") or any(type(x) is not int or x <= 0 for x in (rows, context)):
        raise ValueError("invalid GPU phase, request count or active context")
    if (context > model.max_position_embeddings or type(pcie_bytes_s) not in (float, int)
            or not isfinite(pcie_bytes_s) or pcie_bytes_s <= 0):
        raise ValueError("requires supported context and finite positive one-direction PCIe bandwidth")
    prefill = phase == "prefill"
    tp, tokens = (8, rows * context) if prefill else (1, rows)
    bw = gpu.resource_by_role("dram").capacity
    bf16 = gpu.resource_by_role("compute_tensor").capacity
    fp8 = gpu.resource_by_role("compute_tensor_fp8").capacity
    wire = gpu.interconnect["roce_bw_bytes_s"]
    peers = gpu.interconnect["roce_devices_per_nic"]
    h, d, q = model.hidden_size, model.head_dim, model.q_lora_rank
    heads, groups = model.num_attention_heads // tp, model.o_groups // tp
    source = model.v41_semantics
    record = model.dsv4_cache_record_bytes
    streams = model.hc_mult
    topk, experts = model.num_experts_per_tok, model.num_experts
    routed_width = model.moe_intermediate_size // tp
    shared_width = ((model.moe_intermediate_size // 128 + tp - 1) // tp) * 128
    engram_heads = source.engram_n_heads * (source.engram_max_ngram_size - 1)
    engram_width = engram_heads * source.engram_head_dim
    host_table_bytes = tokens * (engram_heads // tp) * (source.engram_head_dim + source.engram_head_dim // 32)

    def linear(n, k, width, *, quant=True, copies=1, output_bytes=2):
        # UE8M0 (one byte per 32 weights). Explicit BF16→FP8 activation
        # quantization materializes one FP8 byte + one scale per 32 values.
        # copies are independent output groups; their inputs are disjoint.
        weight = k * width * (1 + 1 / 32 if quant else 2)
        activation = n * (k * (1 + 1 / 32 if quant else 2) + output_bytes * width)
        quant_time = n * k * (2 + 1 + 1 / 32) / bw if quant else 0
        return copies * (quant_time + max(2 * n * k * width / (fp8 if quant else bf16), (weight + activation) / bw))

    def collective(full_bytes, steps):
        # All-gather has one ring traversal and all-reduce has two. Each
        # egress NIC serves two participants of the alternating physical ring.
        return steps * (tp - 1) / tp * peers * full_bytes / wire

    shared = (linear(tokens, h, 2 * shared_width)
              + tokens * 6 * shared_width / bw + linear(tokens, shared_width, h))
    merge = tokens * ((topk + 1) * 2 * h + 4 * topk + 6 * h) / bw
    projection = (linear(tokens, h, q + d) + linear(tokens, q, heads * d)
                  + linear(tokens, heads * d // groups, model.o_lora_rank, copies=groups, quant=False)
                  + linear(tokens, groups * model.o_lora_rank, h))
    router = linear(tokens, h, experts, quant=False, output_bytes=4) + tokens * (4 * experts + 8 * topk) / bw
    # Per sublayer delayed mHC reads/writes a BF16 residual and BF16 hidden.
    # Source FP32 projection weights are read once per sublayer call. Sinkhorn
    # and fused vector arithmetic have no separate compute price on BW1100.
    mhc = 2 * (tokens * (4 * streams * h + 4 * h) + 4 * streams * h * streams * (streams + 2)) / bw
    kv_norm_rope = tokens * (4 * (q + d) + 8 * heads * d + record) / bw
    ar = collective(tokens * h * 2, 2)
    boundary = tokens * h * 4 / bw + ar + linear(rows, h, model.vocab_size // tp, quant=False)
    boundary += collective(rows * model.vocab_size * 2, 1) + rows * model.vocab_size * 10 / bw
    # Uniform routes across an 8192-token prompt exercise all experts.
    # For a smaller optional group use the mean number of distinct experts,
    # assuming independent tokens' uniform top-k without replacement.
    active_experts = experts * (1 - (1 - topk / experts) ** tokens)
    routed = 0.0
    if prefill:
        weight = 3 * h * routed_width * active_experts * (0.5 + 1 / 32)
        work = 6 * tokens * topk * h * routed_width
        activation = tokens * topk * (4 * h + 12 * routed_width)
        routed = max(work / bf16, (weight + activation) / bw)
    engram = (host_table_bytes / pcie_bytes_s + collective(tokens * engram_width * 2, 1)
              + linear(tokens, engram_width, (streams + 1) * h)
              + tokens * (2 * engram_width // tp + (6 * streams + 2) * h) / bw)
    if prefill and tokens > 1:
        engram += tokens * engram_width * 4 / bw
    layers = []
    for layer, ratio in enumerate(model.compress_ratios[:model.num_hidden_layers]):
        cells = _visible(rows, context, 1, model.window_size, prefill)
        if ratio:
            cells += _visible(rows, context, ratio, model.index_topk, prefill)
        # Optimistic prefill KV reuse across queries. Decode reads the selected
        # shared MQA records once per query, independently of query head count.
        cache_reads = min(cells, rows * (context + (context // ratio if ratio else 0))) if prefill else cells
        attention = max(4 * cells * heads * d / bf16, (record * cache_reads + tokens * 4 * heads * d) / bw)
        if layer in source.kv_source_layer_ids:
            width = (2 if ratio == 2 else 1) * d
            attention += linear(tokens, h, width, quant=False, output_bytes=4)
            finished = rows * (context // ratio if prefill else int(context % ratio == 0))
            if finished:
                attention += linear(finished, d, model.index_head_dim, quant=False)
            partial = 4 * width * tokens * 2 if ratio == 2 else 0
            attention += (4 * width * tokens + finished * (record + 132) + partial) / bw
        if layer in source.index_source_layer_ids:
            ih, idim = model.index_n_heads, model.index_head_dim
            attention += linear(tokens, h, ih, quant=False, output_bytes=4)
            if context // ratio > model.index_topk:
                attention += linear(tokens, q, ih * idim)
                limit = source.candidate_topk_blocks * source.candidate_block_size if layer > source.candidate_source_layer_id else context
                scores = _visible(rows, context, ratio, limit, prefill)
                index_reads = rows * (context // ratio) if prefill else scores
                attention += max(2 * scores * ih * idim / fp8, (132 * index_reads + 8 * scores) / bw)
        layers.append(projection + kv_norm_rope + attention + 2 * ar + mhc + router + shared + routed
                      + merge + (engram if layer in source.engram_layer_ids else 0))
    return {"duration_s": boundary + sum(layers), "layer_durations_s": tuple(layers),
            "boundary_s": boundary, "shared_expert_s_per_layer": shared, "weighted_merge_s_per_layer": merge,
            "engram_host_bytes_per_rank": len(source.engram_layer_ids) * host_table_bytes,
            "engram_pcie_s": len(source.engram_layer_ids) * host_table_bytes / pcie_bytes_s}
