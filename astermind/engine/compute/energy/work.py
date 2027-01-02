"""Price uncovered operations, retaining the predictor's own memory traffic."""
from math import isfinite

from .pricing import _memory_terms, _rates


def _prediction_bytes(prediction):
    """One authoritative source per call. Never add stage totals to path totals."""
    diag = getattr(prediction, "diagnostics", None)
    direct = getattr(diag, "directional_bytes", None)
    if direct is not None:
        return direct.l2_read, direct.l2_write, direct.hbm_read, direct.hbm_write
    paths = getattr(diag, "memory", ())
    if not paths:
        return None
    # The fused expert and sparse attention predictions already concatenate
    # the service paths of every stage. Sum repeated nodes, not critical times.
    values = {}
    for path in paths:
        if path.access_kind not in ("read", "write"):
            return None
        for node in path.nodes:
            if node.resource_role in ("l2_cache", "dram"):
                key = node.resource_role, path.access_kind
                if not isfinite(node.bytes) or node.bytes < 0:
                    raise ValueError("Invalid memory demand in prediction diagnostics")
                values[key] = values.get(key, 0) + node.bytes
    # A missing direction in partial diagnostics is not proof of zero bytes.
    if len(values) != 4:
        return None
    return tuple(values[role, direction] for role in ("l2_cache", "dram")
                 for direction in ("read", "write"))


def logical_proxy(spec, prediction=None):
    s, a, v = spec.shape, spec.attributes, spec.variant
    card = spec.hardware_id
    rates = _rates(card)
    flops = 0
    if v in ("gemm", "batched_gemm", "gemv") and all(k in s for k in ("m","n","k")):
        b, m, n, k = s.get("b", 1), s["m"], s["n"], s["k"]
        fp8 = "fp8" in str(a.get("weight_dtype")) or "fp8" in getattr(spec.launch, "algorithm", "")
        read = b * (2 * m * k + k * n * (1 if fp8 else 2))
        write = b * m * n * (4 if a.get("output_dtype") == "fp32" else 2)
        flops = 2 * b * m * n * k
    elif v == "routed_experts" and "local_tokens_per_expert" in a and "intermediate" in s:
        counts = a["local_tokens_per_expert"]
        if counts is None:
            return None
        h, width = s["hidden"], s["intermediate"]
        visits = sum(counts)
        active = sum(n > 0 for n in counts)
        weight_bytes = 1 if "fp8" in str(a.get("routed_weight_dtype")) else 2
        # Gate, up and down projections. Intermediate is local to the TP rank.
        read = 3 * active * h * width * weight_bytes + 2 * visits * (h + width)
        write = 2 * visits * (2 * width + h)
        flops = 6 * visits * h * width
    elif v in ("dsa_indexer_decode", "dsa_sparse_decode") and s["q_len"] == 1:
        heads, rows = s["num_query_heads"], s["batch"]
        if v == "dsa_indexer_decode":
            count = sum(a["kv_lens"])
            read = (heads * rows + count) * s["head_dim"]
            write = 4 * sum(min(k, s["topk"]) for k in a["kv_lens"])
            flops = 2 * heads * count * s["head_dim"]
        else:
            count = sum(a["selected_kv_lens"])
            read = (heads * rows + count) * s["qk_head_dim"] * 2 + 4 * count
            write = rows * heads * s["v_head_dim"] * 2
            flops = 2 * count * heads * (s["qk_head_dim"] + s["v_head_dim"])
    elif v == "dsa_indexer_prefill":
        heads, dim = s["num_query_heads"], s["head_dim"]
        rows = sum(a["q_lens"])
        count = sum(t * k - t * (t-1)//2 for t, k in zip(a["q_lens"], a["kv_lens"], strict=True))
        read = (rows * heads + sum(a["kv_lens"])) * dim
        write = 4 * (count + rows * s["topk"])
        flops = 2 * count * heads * dim
    elif v in ("gather", "vllm_logits_row_select") and "element_count" in s:
        write = s["element_count"] * s["dtype_bytes"]
        read = write + (s["rows"] * 4 if v == "vllm_logits_row_select" else
                        a.get("index_count", 0) * a.get("index_bytes", 0))
    elif v == "vllm_logits_fp32_cast":
        read, write = s["element_count"] * s["dtype_bytes"], s["element_count"] * 4
    elif v == "vllm_plain_greedy_sample" and a.get("stage") == "output_int32":
        read, write = s["rows"] * 8, s["rows"] * 4
    elif v == "vocab_parallel_embedding" and "element_count" in s:
        read = s["element_count"] * 2 + s["rows"] * s.get("input_id_bytes", 4)
        write = s["element_count"] * 2
    elif v == "dsv32_fused_norm_rope":
        read = write = 2 * s["rows"] * (s["q_hidden"] + s["kv_hidden"] + s["rope_dim"] + s["index_dim"])
    elif v == "dsv32_fused_q":
        read = write = 2 * s["rows"] * (s["q_heads"] * s["rope_dim"] + s["index_heads"] * s["index_dim"])
    elif v == "dsv32_moe_route":
        read = 4 * s["rows"] * s["experts"]
        write = 8 * s["rows"] * s["topk"]
    elif spec.kind.value == "FLASH_ATTN" and "head_dim" in s:
        q = a.get("q_lens") or (s["q_len"],) * s["batch"]
        kv = a.get("kv_lens") or (s["kv_len"],) * s["batch"]
        heads, dim = s["num_query_heads"], s["head_dim"]
        write = 2 * sum(q) * heads * dim
        read = write + 4 * sum(kv) * s["num_kv_heads"] * dim
        flops = 4 * heads * dim * sum(t * k - (t * (t-1)//2 if a.get("causal") else 0)
                                      for t,k in zip(q, kv, strict=True))
    else:
        return None
    # Compute and memory can have different coverage. The existing logical
    # FLOPs still use the card's BF16 proxy for FP8. Do not charge SMEM twice.
    compute = flops * rates["mma_fp16" if spec.dtype == "fp16" else "mma_bf16"]
    traffic = _prediction_bytes(prediction)
    if traffic is not None:
        terms = _memory_terms(rates, *traffic, 0)
        return dict(logical_compute_j=compute, logical_calls=int(bool(flops)),
                    memory_j=sum(terms.values()), diagnostic_memory_calls=1,
                    diagnostic_l2_read_bytes=traffic[0], diagnostic_l2_write_bytes=traffic[1],
                    diagnostic_hbm_read_bytes=traffic[2], diagnostic_hbm_write_bytes=traffic[3])
    terms = _memory_terms(rates, read, write, read, write, 0)
    return dict(logical_compute_j=compute, logical_memory_j=sum(terms.values()),
                logical_calls=1, logical_memory_calls=1)
