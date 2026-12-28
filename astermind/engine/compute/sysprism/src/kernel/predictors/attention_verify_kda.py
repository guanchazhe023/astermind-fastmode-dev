"""SGLang 0.5.19 projected-input KDA decode and linear-chain verification source accounting.

This explicitly selects the non-fused Triton fallback, BF16 inputs/history,
FP32 recurrent state, equal Q/K/V head widths, bounded gate -5 and in-kernel QK L2 norm.
Source operand bytes and mathematical work do not bind a native provider,
compiler issue rate, cache residency or measured duration.
"""

_ROOT = "sglang/v0.5.19/python/sglang/"
_BACKEND = _ROOT + "srt/layers/attention/linear/kda_backend.py"
_CONV = _ROOT + "kernels/ops/mamba/causal_conv1d_triton.py"
_RECURRENT = _ROOT + "kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py"
_NORM = _ROOT + "kernels/ops/attention/fla/fused_norm_gate.py"
_POOL = _ROOT + "srt/mem_cache/memory_pool.py"
_RESOURCES = ("compute_tensor", "compute_vector", "compute_reduction",
              "compute_fma", "compute_sfu", "compute_alu")
_STAGES = ("convolution", "layout_views", "recurrent", "output_norm")
_LIMITATIONS = (
    "Explicit generic Triton ordinary decode or target_verify linear chain; fused K3, CuTeDSL, tree, ragged verify and ReplaySSM are disabled.",
    "BF16 contiguous projected QKV/gates/history/norm weights; FP32 recurrent state, conv weights, A_log and dt_bias; no observed runtime/backend or native accuracy claim.",
    "Source operand-role bytes include repeated program loads, not measured physical HBM transactions; compiler/local/shared traffic is unbound.",
    "Mathematical FP32 operations and ideal transcendental counts reuse the existing owner; conversion, address/control and compiled issue costs are unpriced.",
    "Output projection and subsequent acceptance/rollback/commit are outside projected-input to normalized-attention-output scope.",
)


def verify_kda_stages():
    """Ordered source stages; layout_views performs no device submission."""
    return _STAGES


def verify_kda_work(stage, context, *, hardware_id, batch=1, heads=64, tokens=4, dim=128, checkpoint=True):
    """Source-role bytes for uniform, fully active KDA decode or chain verification."""
    from astermind.engine.compute.sysprism.src.kernel.predictors.vector import kda_bounded_scalar_work

    if stage not in _STAGES:
        raise ValueError("unknown KDA source stage")
    if (any(type(x) is not int or x <= 0 for x in (batch, heads, tokens, context, dim))
            or max(batch, heads) > 65535 or context < tokens or 2 * dim > 65536
            or (checkpoint and (tokens - 1) * heads * dim**2 >= 2**31)):
        # cu_seqlens covers the local chain, output norm caps one row at 64 KiB,
        # and the intermediate-state step offset uses a signed i32 product.
        raise ValueError("invalid KDA source lengths or CUDA grid")
    if (checkpoint and tokens < 2) or (not checkpoint and tokens != 1):
        raise ValueError("decode must have one token and verify must have an ordered candidate chain")
    operands = []

    def operand(role, dtype, elements, access):
        width = 4 if dtype in ("fp32", "int32") else 2
        operands.append({"role": role, "dtype": dtype, "elements": elements,
                         "bytes": width * elements, "access": access})

    bk = 1 << (dim - 1).bit_length()
    bv = min(bk, 32)
    partitions = -(-dim // bv)
    norm_rows = 32 if dim <= 512 else 1
    row_values = heads * dim
    channels = 3 * row_values
    values = batch * tokens * row_values
    head_rows = batch * tokens * heads
    programs = batch * partitions * heads
    demand = (dict.fromkeys(_RESOURCES, 0) if stage == "layout_views" else
              kda_bounded_scalar_work(stage, batch * tokens, heads, dim))
    flags = {}
    aliases = ()
    if stage == "convolution":
        # After the shift, min(T,3) rows come from x and max(0,3-T) from history.
        operand("packed_qkv_for_final_history", "bf16", batch * min(tokens, 3) * channels, "read")
        operand("packed_qkv_for_dot", "bf16", batch * tokens * channels, "read")
        operand("committed_conv_history", "bf16", batch * (3 + max(0, 3 - tokens)) * channels, "read")
        operand("conv_weight", "fp32", batch * 4 * channels, "read")
        channel_tiles = -(-channels // 256)
        if channel_tiles > 65535:
            raise ValueError("KDA conv channel tiles exceed CUDA grid Y")
        operand("conv_state_indices", "int32", batch * channel_tiles, "read")
        if checkpoint:
            operand("intermediate_state_indices", "int32", batch * channel_tiles, "read")
        operand("updated_committed_conv_history", "bf16", batch * 3 * channels, "write")
        if checkpoint:
            operand("intermediate_conv_windows", "bf16", batch * tokens * 3 * channels, "write")
        operand("post_conv_qkv", "bf16", batch * tokens * channels, "write")
        source = [_BACKEND + ":980-1003", _CONV + ":579-991,995-1214"]
        launch = {"grid": (batch, channel_tiles), "block_n": 256,
                  "triton_default_warps_not_assigned": True}
        flags = {"SAVE_INTERMEDIATE": checkpoint, "IS_SPEC_DECODING": False,
                 "HAS_EAGLE_TREE_CUSTOM_ATTN_MASK": False,
                 "SILU_ACTIVATION": True, "HAS_BIAS": False,
                 "IS_CONTINUOUS_BATCHING": True, "state_len": 3}
        aliases = (("committed_conv_history", "updated_committed_conv_history"),)
    elif stage == "layout_views":
        # Contiguous [B*T,C] -> [B,T,C] -> [B,C,T] is non-overlapping
        # dense. empty_like preserves that transpose's strides; transposing
        # its output back and splitting/unflattening QKV are views. The
        # executable wrappers have no input_guard/contiguous decorator.
        source = [_BACKEND + ":958-1022", _CONV + ":1083-1092"]
        launch = None
        flags = {"input_projected_qkv_contiguous": True,
                 "conv_output_preserves_input_strides": True,
                 "required_device_materializations": 0}
    elif stage == "recurrent":
        operand("post_conv_qkv", "bf16", (2 * partitions + 1) * values, "read")
        operand("raw_gate", "bf16", partitions * values, "read")
        operand("raw_beta", "bf16", partitions * head_rows, "read")
        operand("A_log", "fp32", partitions * head_rows, "read")
        operand("dt_bias", "fp32", partitions * values, "read")
        operand("state_indices", "int32", programs, "read")
        if checkpoint:
            operand("intermediate_state_indices", "int32", programs, "read")
        else:
            operand("final_state_indices", "int32", programs, "read")
        operand("cu_seqlens", "int32", 2 * programs, "read")
        operand("committed_recurrent_state", "fp32", batch * row_values * dim, "read")
        state_output = "intermediate_recurrent_states" if checkpoint else "updated_committed_recurrent_state"
        operand(state_output, "fp32", values * dim, "write")
        if not checkpoint:
            aliases = (("committed_recurrent_state", state_output),)
        operand("recurrent_output", "bf16", values, "write")
        source = [_ROOT + "srt/layers/attention/linear/kernels/kda_triton.py:130-217",
                  _RECURRENT + ":95-348,390-519"]
        launch = {"grid": (partitions, batch, heads), "bk": bk, "bv": bv,
                  "num_warps": 1, "num_stages": 3, "ordered_token_loop": tokens}
        flags = {"IS_KDA": True, "USE_INITIAL_STATE": True,
                 "USE_QK_L2NORM_IN_KERNEL": True, "IS_VARLEN": True,
                 "USE_LOWER_BOUND": True, "DISABLE_STATE_UPDATE": checkpoint,
                 "CACHE_INTERMEDIATE_STATES": checkpoint, "CACHE_RING": False,
                 "HAS_EAGLE_TREE_CUSTOM_ATTN_MASK": False}
    elif stage == "output_norm":
        operand("recurrent_output", "bf16", values, "read")
        operand("output_gate", "bf16", values, "read")
        operand("norm_weight", "bf16", -(-head_rows // norm_rows) * dim, "read")
        operand("normalized_attention_output", "bf16", values, "write")
        operand("rstd", "fp32", head_rows, "write")
        source = [_ROOT + "srt/models/kimi_k3.py:1642-1644,1859-1902",
                  _NORM + ":26-110,186-265,281-322"]
        launch = {"grid": (-(-head_rows // norm_rows),), "bt": norm_rows, "bd": bk, "num_warps": 4}
        flags = {"IS_RMS_NORM": True, "ACTIVATION": "sigmoid",
                 "HAS_WEIGHT": True, "HAS_BIAS": False,
                 "HAS_RESIDUAL": False, "STORE_RESIDUAL_OUT": False}
        aliases = (("recurrent_output", "normalized_attention_output"),)
    else:
        raise AssertionError("non-exhaustive KDA stage dispatch")
    return {"stage": stage, "demand": demand, "operands": operands,
            "source": source, "limitations": list(_LIMITATIONS),
            "source_launch": launch, "source_flags": flags,
            "in_place_roles": aliases, "tensor_dtype": "bf16",
            "arithmetic_dtype": "fp32", "query_tokens": tokens,
            "fixed_source_constants": {"conv_width": 4, "gate_lower_bound": -5.0,
                "qk_l2_epsilon": 1e-6, "output_norm_epsilon": 1e-5,
                "query_scale": dim ** -0.5}}


def verify_kda_state(*, batch=1, heads=64, tokens=4, dim=128):
    """Active state of one layer across all requests, excluding pool padding/reserve.

    Per-token post-state snapshots and dense conv windows are distinct
    physical buffers. SSM snapshots live in per-request scratch.
    KDA explicitly disables the pool's overlapping conv-window deduplication.
    External prepared inputs/parameters are not state or operator workspace.
    """
    if (any(type(x) is not int or x <= 0 for x in (batch, heads, tokens, dim))
            or max(batch, heads) > 65535 or tokens < 2):
        raise ValueError("invalid checkpoint KDA geometry")
    values = batch * heads * dim
    channels = 3 * values
    components = {
        "committed_fp32_recurrent_state": values * dim * 4,
        "committed_bf16_conv_history": 3 * channels * 2,
        "intermediate_fp32_recurrent_states": tokens * values * dim * 4,
        "intermediate_bf16_conv_windows": tokens * 3 * channels * 2,
    }
    persistent = (components["committed_fp32_recurrent_state"]
                  + components["committed_bf16_conv_history"])
    workspace = (components["intermediate_fp32_recurrent_states"]
                 + components["intermediate_bf16_conv_windows"])
    # Target-verify holds post-conv QKV until recurrence returns. Norm then
    # aliases recurrence output and allocates rstd after conv's local dies.
    transient_components = {"post_conv_qkv": tokens * channels * 2,
                            "recurrent_output": tokens * values * 2,
                            "norm_rstd": tokens * batch * heads * 4}
    transient_peak = max(transient_components["post_conv_qkv"]
                         + transient_components["recurrent_output"],
                         transient_components["recurrent_output"]
                         + transient_components["norm_rstd"])
    return {"base_persistent_bytes": persistent, "verify_workspace_bytes": workspace,
            "components": components, "total_live_bytes": persistent + workspace,
            "transient_buffer_components": transient_components,
            "transient_buffer_peak_bytes": transient_peak,
            "peak_including_operator_temporaries_bytes": persistent + workspace + transient_peak,
            "source": [_POOL + ":117-132,738-750,779-826", _BACKEND + ":980-1077"],
            "limitations": [*_LIMITATIONS,
                "Active slot extents exclude null slots, spare pool capacity, metadata, parameters and prepared input storage; not a whole-model capacity claim.",
                "Committed SSM is read-only during verify; committed conv history is speculatively mutated and resolved by later acceptance/rollback.",
                "total_live_bytes sums persistent and verification-state buffers; the separately reported phase peak includes source operator temporaries, not allocator/runtime reserve."]}
