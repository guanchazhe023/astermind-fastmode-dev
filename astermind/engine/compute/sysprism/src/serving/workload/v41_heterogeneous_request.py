"""Bounded V4.1-Flash estimate using the fixed TP8-prefill/DP8-decode slide schedule."""

import math

from .v41_heterogeneous_experts import make_expert_estimator
from .v41_heterogeneous_gpu import estimate_gpu_stage, pd_handoff_bytes


def estimate_request(model, gpu, fpga, *, concurrency, cards, microbatches,
                     prompt_tokens, output_tokens, pcie_bytes_s, round_strata, seed=0):
    """Use every GPU context length and a midpoint route draw per FPGA stratum."""
    if concurrency not in (1, 4, 16, 32) or cards not in (8, 16) or microbatches not in (1, 2, 3):
        raise ValueError("unsupported slide 41 setting")
    rounds = output_tokens - 1
    if not (1 <= round_strata <= rounds and prompt_tokens >= 1
            and prompt_tokens + rounds <= model.max_position_embeddings):
        raise ValueError("invalid round strata or request length")
    lanes = min(8, concurrency)
    rows = concurrency // lanes  # All supported settings have equal active DP lane sizes.
    pref = estimate_gpu_stage(model, gpu, phase="prefill", rows=rows, context=prompt_tokens,
                              pcie_bytes_s=pcie_bytes_s)
    prefill_s = lanes * pref["duration_s"]
    handoff_bytes = lanes * pd_handoff_bytes(model, rows=rows, max_context=prompt_tokens + rounds)
    pd_s = handoff_bytes / gpu.interconnect["roce_bw_bytes_s"]
    experts = make_expert_estimator(model, gpu, fpga, concurrency=concurrency,
                                    microbatches=microbatches, cards=cards, seed=seed)
    decode_s = 0.0
    gpu_s = 0.0
    for stratum in range(round_strata):
        start = stratum * rounds // round_strata
        stop = (stratum + 1) * rounds // round_strata
        index = (start + stop - 1) // 2
        # GPU shared expert and the departed routed-expert rows join before the layer ends.
        routed = experts.layer_seconds(index)
        if len(routed) != model.num_hidden_layers:
            raise ValueError("incomplete routed-expert layer coverage")
        for step in range(start, stop):
            stage = estimate_gpu_stage(model, gpu, phase="decode", rows=rows,
                                       context=prompt_tokens + step + 1, pcie_bytes_s=pcie_bytes_s)
            shared = stage["shared_expert_s_per_layer"]
            incremental_s = sum(max(0.0, duration - shared) for duration in routed)
            gpu_s += stage["duration_s"]
            decode_s += stage["duration_s"] + incremental_s
    total_s = prefill_s + pd_s + decode_s
    if not all(math.isfinite(x) and x > 0 for x in (prefill_s, pd_s, decode_s)):
        raise ValueError("invalid stage time")
    return dict(concurrency=concurrency, fpga_cards=cards, microbatches=microbatches,
                microbatches_nonempty=min(concurrency, microbatches),
                prompt_tokens_per_request=prompt_tokens, output_tokens_per_request=output_tokens,
                round_strata=round_strata, decode_rounds=rounds, pcie_bytes_s=pcie_bytes_s,
                prefill_s=prefill_s, handoff_bytes=handoff_bytes, pd_s=pd_s,
                decode_gpu_s=gpu_s, decode_s=decode_s, batch_s=total_s,
                output_tokens_per_s=concurrency * output_tokens / total_s)
