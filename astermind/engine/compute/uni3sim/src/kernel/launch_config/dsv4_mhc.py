"""Complete vLLM 0.30 TileLang/DeepGEMM mHC calls on SM90.

The unique DeepGEMM revision is owned by cmake/external_projects/deepgemm.cmake.
Its SM90 TF32 hc-prenorm host fixes BM64/BN32/BK64, 128 math+128 TMA threads,
12 stages and reserves the whole SM90 per-CTA shared capacity. The reserve
deliberately exceeds the arrays' used bytes; it must not be replaced by the
staging-size calculation. No SM100 or SM80 resource/selection fact is used.

TileLang fallback is an actual source program, selected only when its normal
DeepGEMM support predicate is false. Broadcast forbids that fallback even
when VLLM_USE_DEEP_GEMM=False. Small post/pre bypasses prenorm dispatch and
uses the source's fused tile/split rule, including its 32-token boundary.
All compiler registers/static and TileLang dynamic shared remain unbound.
"""

from dataclasses import replace

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import ceil_div, require_dtype, require_positive_integer, require_shape, require_variant


def mhc_fused_source_config(tokens, hidden, hc_mult):
    """The source's unconditional host rule for small post/pre calls."""
    if tokens > 32 or hidden % 128:
        return None
    tile_n, splits = (2 if tokens < 16 else 6), 8
    while tile_n > 1 and hc_mult * (hc_mult + 2) % tile_n:
        tile_n -= 1
    while splits > 1 and hidden % (splits * 128):
        splits //= 2
    return tile_n, splits


def compute_mhc_prenorm_splits(tokens, input_size, sms):
    """compute_num_split(64,K,ceil(T/64)) with the actual queried SM count."""
    return max(min(sms // ceil_div(tokens, 64), ceil_div(input_size, 64) // 4), 1)


def _tilelang_prenorm(tokens, input_size):
    # HcPrenormGemmTileLangKernel.dispatch defaults tile12/512threads/split1.
    if tokens >= 1024:
        grid, threads, tile, block_m = (ceil_div(tokens, 2), 2, 1), 512, 12, 2
    elif tokens < 128 and input_size % 1024 == 0:
        grid, threads, tile, block_m = (tokens, 6, 1), 1024, 4, 1
    else:
        grid, threads, tile, block_m = (tokens, 2, 1), 512, 12, 1
    if input_size % threads:
        raise NotImplementedError("mHC TileLang prenorm requires complete source thread slices")
    return LaunchConfig(f"vllm_0_30_sm90_mhc_tilelang_prenorm_m{block_m}_n{tile}", grid, (threads, 1, 1),
        parameters={"source_n_splits": 1.0, "source_tile_n": float(tile), "source_block_m": float(block_m)})


def select_mhc_prenorm_launch(tokens, hidden, hc_mult, broadcast, attributes, hardware):
    k = hidden if broadcast else hc_mult * hidden
    # Unlike the old broadcast-only wrapper, V4.1's delayed implementation
    # also admits the TileLang provider for the narrow initial projection.
    deepgemm = broadcast and "delayed_pre_mix" not in attributes
    if not deepgemm:
        enabled = attributes["source_use_deep_gemm"]
        if type(enabled) is not bool:
            raise TypeError("mHC source_use_deep_gemm must be an actual boolean")
        if enabled:
            present = attributes["source_has_deep_gemm"]
            if type(present) is not bool:
                raise TypeError("mHC source_has_deep_gemm must be an actual runtime boolean")
            # SM90 satisfies the source's platform support predicate.
            deepgemm = present
    if not deepgemm:
        return _tilelang_prenorm(tokens, k), 1
    if (attributes["source_has_deep_gemm"] is not True
            or attributes["source_deepgemm_prenorm_available"] is not True
            or attributes["source_deepgemm_snapshot"] != "vllm_0_30_cmake_pin"):
        raise NotImplementedError("mHC selected DeepGEMM requires the actual pinned prenorm symbol with no fallback")
    sms = require_positive_integer(attributes, "source_split_device0_sms")
    if sms > hardware.num_compute_units:
        raise ValueError(f"mHC queried device0 SM count exceeds {hardware.hardware_id.removeprefix('nvidia_').upper()} HWSpec")
    splits = compute_mhc_prenorm_splits(tokens, k, sms)
    if "delayed_pre_mix" in attributes:
        # vLLM 0.30 mhc/warmup.py::compute_mhc_pre_num_splits. Both the
        # projection buffers and the delayed TileLang epilogue use this bucket.
        splits = 1 if splits == 1 else 4 if splits <= 4 else 16
    # SM90ArchSpec::smem_capacity is 227 KiB in the pinned source. The host
    # overrides its computed205KB staging size with this full reserve.
    shared_capacity = 227 * 1024
    block_m, block_n, block_k, stages = 64, 32, 64, 12
    used_shared = stages * (block_m * block_k * 2 + block_n * block_k * 4) + block_m * 128 + stages * 16
    if used_shared > shared_capacity:
        raise AssertionError("pinned mHC SM90 staging must fit its source capacity")
    launch = LaunchConfig("vllm_0_30_sm90_deepgemm_tf32_hc_prenorm", (splits * ceil_div(tokens, 64), 1, 1),
        (256, 1, 1), parameters={"dynamic_shared_bytes": float(shared_capacity),
            "source_n_splits": float(splits), "source_shape_n": 24.0, "source_shape_k": float(k),
            "source_block_m": 64.0, "source_block_n": 32.0, "source_block_k": 64.0,
            "source_num_stages": 12.0, "source_swizzle_cd_bytes": 128.0})
    return launch, splits


def has_ordinary_mhc_tilelang_launch(kernel, hardware, select_target_vector_launch):
    """Match an ordinary per-token TileLang program against its device selector."""

    if (not hardware.supports_source_contract("vllm_0_30_symbolic_mhc")
            or kernel.execution_support != "supported" or kernel.dtype != "bf16" or kernel.launch is None
            or kernel.variant not in ("hc_head", "mhc_post", "mhc_post_prenorm", "mhc_pre_norm", "mhc_pre_norm_broadcast")
            or "delayed_pre_mix" in kernel.attributes or "v41_tilelang_stage" in kernel.attributes):
        return False
    shape = kernel.attributes["model_input_shape"] if "model_input_shape" in kernel.attributes else kernel.shape
    elements, hidden, streams = require_shape(shape, ("element_count", "hidden", "hc_mult"))
    if streams != 4 or hidden % 128 or elements % (streams * hidden):
        return False
    if kernel.variant == "mhc_post_prenorm":
        config = mhc_fused_source_config(elements // (streams * hidden), hidden, streams)
        if (shape["tile_n"], shape["n_splits"]) != config:
            return False
    return kernel.launch == select_target_vector_launch(shape, kernel.dtype, kernel.variant, {}, hardware)


def validate_mhc_tilelang_stage(shape, variant, attributes, launch, select_target_vector_launch, *, device_name):
    """Replay the admitted SM90 mHC host selector on a standalone spec."""

    if "model_input_shape" in attributes:
        shape = attributes["model_input_shape"]
    elements, hidden, streams = require_shape(shape, ("element_count", "hidden", "hc_mult"))
    if (streams != 4 or elements % (hidden * streams) or launch is None
            or variant == "mhc_pre_norm" and "v41_tilelang_stage" in attributes and "delayed_pre_mix" not in attributes):
        raise ValueError("SM90 TileLang mHC requires four complete streams and its source phase")
    if variant in ("mhc_prenorm", "mhc_prenorm_broadcast"):
        narrow = variant == "mhc_prenorm_broadcast"
        if ("v41_delayed_projection" in attributes) != narrow or shape["n_splits"] != 1:
            raise ValueError("V4.1 TileLang prenorm requires single-partial source dispatch")
        expected = replace(_tilelang_prenorm(elements // (hidden * streams), hidden if narrow else hidden * streams),
            execution_variant=variant)
    else:
        expected = select_target_vector_launch(shape, "bf16", variant, {}, None)
    if launch != expected:
        raise ValueError(f"SM90 TileLang mHC requires its actual {device_name} stage launch")


def select_mhc_source_recipe(shape, dtype, variant, attributes, hardware):
    """Return every submission for current V4 mHC, after prepared inputs.

    Supported roles: pre_broadcast,pre,post_pre,post,head. BF16 gamma is
    already contiguous when present; precomputed broadcast weights are
    caller-owned. Float gamma casts, delayed-pre/aux and other backends are
    explicit gaps rather than extra inferred kernels or missing stages.
    """
    require_dtype(dtype, ("bf16",))
    if (attributes["model_execution_version"] != "vllm_0_30_0"
            or attributes["source_component"] != "vllm_0_30_mhc_tilelang"
            or attributes["source_input_layout"] != "contiguous_bf16_and_fp32_weights_coefficients"
            or attributes["source_mhc_api"] != "current"):
        raise NotImplementedError("mHC requires its exact 0.30 current TileLang source and prepared layouts")
    if variant not in ("pre_broadcast", "pre", "post_pre", "post", "head"):
        raise NotImplementedError("mHC source operation is not bound")
    tokens, hidden, hc_mult = require_shape(shape, ("rows", "hidden", "hc_mult"))
    if hc_mult != 4 or hidden % 128:
        raise NotImplementedError("mHC source binds V4's four streams and 128-aligned hidden width")
    if max(tokens, hidden, tokens * hidden * hc_mult) >= 2**31:
        raise NotImplementedError("mHC source requires bounded signed-int tensor extents")
    if variant in ("post", "head"):
        return ((variant, LaunchConfig("vllm_0_30_sm90_mhc_tilelang_" + variant,
            (tokens, 1, 1), (128, 1, 1))),)
    iters = require_positive_integer(attributes, "sinkhorn_iters")
    weight = attributes["source_norm_weight"]
    if weight not in ("none", "contiguous_bf16"):
        raise NotImplementedError("mHC source gamma conversion/materialization requires its own program")
    if variant == "pre_broadcast" and (weight != "contiguous_bf16"
            or attributes["source_broadcast_weight"] != "precomputed_contiguous_fp32"):
        raise NotImplementedError("broadcast mHC requires actual fused norm and precomputed summed projection")
    config = mhc_fused_source_config(tokens, hidden, hc_mult) if variant == "post_pre" else None
    if config is not None:
        tile_n, splits = config
        main = LaunchConfig("vllm_0_30_sm90_mhc_tilelang_fused_post_prenorm",
            (tokens, 24 // tile_n, splits), (128, 1, 1), parameters={
                "source_tile_n": float(tile_n), "source_n_splits": float(splits)})
        stages = (("fused_post_prenorm", main),)
    else:
        main, splits = select_mhc_prenorm_launch(tokens, hidden, hc_mult, variant == "pre_broadcast", attributes, hardware)
        post = (("post", LaunchConfig("vllm_0_30_sm90_mhc_tilelang_post", (tokens, 1, 1), (128, 1, 1))),) if variant == "post_pre" else ()
        stages = (*post, ("prenorm", main))
    epilogue = "broadcast_norm" if variant == "pre_broadcast" else "pre_norm" if weight == "contiguous_bf16" else "pre_reduce"
    finish = LaunchConfig("vllm_0_30_sm90_mhc_tilelang_" + epilogue, (tokens, 1, 1), (96, 1, 1),
        parameters={"source_n_splits": float(splits), "source_sinkhorn_iters": float(iters)})
    return (*stages, (epilogue, finish))


def select_mhc_stage_launches(shape, dtype, variant, attributes, hardware, select_target_vector_launch):
    """Select source stages; unbound external prenorm calls remain None."""
    require_dtype(dtype, ("bf16",))
    require_variant(variant, ("mhc_pre", "mhc_post_pre", "mhc_post", "hc_head"), "mHC")
    elements, hidden, hc_mult = require_shape(shape, ("element_count", "hidden", "hc_mult"))
    if elements % (hidden * hc_mult):
        raise ValueError("mHC elements must contain complete stream rows")
    tokens = elements // (hidden * hc_mult)
    if "source_use_deep_gemm" in attributes and type(attributes["source_use_deep_gemm"]) is not bool:
        raise TypeError("mHC source_use_deep_gemm must be an explicit boolean")

    def selected(stage, extra):
        stage_shape = {**shape, **extra}
        launch = select_target_vector_launch(stage_shape, dtype, stage, {}, hardware)
        return stage, stage_shape, launch

    def prenorm(broadcast):
        # _hc_prenorm_gemm_outputs ORs supported() with !fallback. The
        # broadcast call forbids fallback even with the env flag disabled.
        # True/absent flag cannot establish installed-library support.
        env_declared_disabled = ("source_use_deep_gemm" in attributes
                                 and attributes["source_use_deep_gemm"] is False)
        delayed = "delayed_pre_mix" in attributes
        stage = "mhc_prenorm_broadcast" if broadcast else "mhc_prenorm"
        if ((broadcast and not delayed or not env_declared_disabled)
                and "source_deepgemm_snapshot" not in attributes):
            if delayed:
                raise NotImplementedError("delayed mHC needs a pinned DeepGEMM symbol or explicit TileLang")
            # Legacy mathematical requests can still describe the split
            # tensors. They do not establish a physical launch.
            splits = compute_mhc_prenorm_splits(tokens, hidden * (1 if broadcast else hc_mult),
                int(hardware.num_compute_units))
            return (stage, {**shape, "n_splits": splits}, None), splits
        launch, splits = select_mhc_prenorm_launch(tokens, hidden, hc_mult, broadcast, attributes, hardware)
        return (stage, {**shape, "n_splits": splits},
                replace(launch, execution_variant=stage)), splits

    if variant == "mhc_pre":
        broadcast = attributes["source_mhc_broadcast"] if "source_mhc_broadcast" in attributes else True
        if type(broadcast) is not bool:
            raise TypeError("mHC pre broadcast branch must be a boolean")
        projection, splits = prenorm(broadcast)
        norm_stage = "mhc_pre_norm_broadcast" if broadcast and "delayed_pre_mix" not in attributes else "mhc_pre_norm"
        return (projection, selected(norm_stage, {
            "n_splits": splits, "sinkhorn_iters": attributes["sinkhorn_iters"]}))
    if variant == "mhc_post_pre":
        config = mhc_fused_source_config(tokens, hidden, hc_mult)
        if config is None:
            projection, splits = prenorm(False)
            prefix = (selected("mhc_post", {}), projection)
        else:
            tile_n, splits = config
            prefix = (selected("mhc_post_prenorm", {"tile_n": tile_n, "n_splits": splits}),)
        return (*prefix, selected("mhc_pre_norm", {
            "n_splits": splits, "sinkhorn_iters": attributes["sinkhorn_iters"]}))
    if variant in ("mhc_post", "hc_head"):
        return (selected(variant, {}),)
    raise AssertionError(f"unhandled logical mHC variant {variant!r}")
