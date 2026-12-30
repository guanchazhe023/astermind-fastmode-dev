"""Canonical static workload identity for FlashAttention launch facts."""

import json
from typing import Mapping

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    FA3_PREPARE_BATCHES_PER_CTA as FA3_PREPARE_MAX_BATCHES_1CTA,
    ceil_div, fa3_combine_grid, fa3_decode_dynamic_splits, fa3_prepare_splits,
    select_wave_splits, wave_slots_covered,
    require_boolean,
    require_dtype,
    require_non_empty_string,
    require_shape,
    require_variant,
)


DENSE_FLASHMLA_BF16_PREFIX = "flashmla_vllm_0_27_1_sm90_dense_"
DENSE_FLASHMLA_030_PREFIX = "flashmla_vllm_0_30_sm90_dense_"
DENSE_FLASHMLA_PREFIXES = (DENSE_FLASHMLA_BF16_PREFIX, DENSE_FLASHMLA_030_PREFIX)


FA3_SOURCE_REVISION = "803020a8fa15407871341d41eba4919ade2ee1ee"
FA3_MLA_PREFILL_027_SOURCE_REVISION = "28e862d21806bc3580207aa0ad4e2759151e9827"

# vLLM0.30 AttentionConfig default; an explicit caller scenario, not a rate.
FA3_GQA_DEFAULT_GRAPH_SPLITS_030 = 32
FA3_GQA_PREFILL_030_SOURCE_REVISION = "506341a143fcabd4bb79052a7605ada727d6b3f5"
FA3_PREFILL_ALGORITHM = "vllm_fa3_sm90_mla_prefill"
FA3_PREFILL_SPLIT_ALGORITHM = "vllm_fa3_sm90_mla_prefill_split_partial"
FA3_PREFILL_COMBINE_ALGORITHM = "vllm_fa3_sm90_mla_prefill_combine_partial"
FA3_DECODE_ALGORITHM = "vllm_fa3_sm90_mla_decode"
FA3_COMBINE_ALGORITHM = "vllm_fa3_sm90_combine"
FA3_GQA_PREFILL_030_ALGORITHM = "vllm_030_fa3_sm90_gqa_prefill_partial"
FA3_GQA_OBSERVED_030_ALGORITHM = "vllm_030_fa3_sm90_gqa_observed_partial"
FA3_GQA_OBSERVED_SPLIT_030_ALGORITHM = "vllm_030_fa3_sm90_gqa_observed_split_partial"
FA3_GQA_COMBINE_030_ALGORITHM = "vllm_030_fa3_sm90_gqa_combine_partial"
FA3_GQA_TMA_030_ALGORITHM = "vllm_030_fa3_sm90_gqa_tma_partial"
FA3_GQA_TMA_SPLIT_030_ALGORITHM = "vllm_030_fa3_sm90_gqa_tma_split_partial"
FA3_GQA_TMA_COMBINE_030_ALGORITHM = "vllm_030_fa3_sm90_gqa_tma_combine_partial"
FA3_SPARSE_MLA_030_ALGORITHM = "vllm_030_fa3_sm90_sparse_mla_partial"
FA3_SPARSE_MLA_COMBINE_030_ALGORITHM = "vllm_030_fa3_sm90_sparse_mla_combine_partial"
# SGLang's absorbed-MLA extend (flashinfer BatchMLAPagedAttentionWrapper,
# backend "auto" -> "fa3" on sm90): flashinfer 0.6.11
# include/flashinfer/attention/mla_hopper.cuh BatchMLAPageAttentionHopper.
FLASHINFER_MLA_PREFILL_ALGORITHM = "flashinfer_mla_hopper_sm90_paged"


def require_fa3_gqa_caller(hardware):
    """Require a device bound to the versioned FA3 caller."""
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
    if not HWSpec.source_contract_supported("vllm_0_30_fa3_gqa_caller", hardware.hardware_id):
        raise ValueError(f"{hardware.hardware_id}: no vLLM 0.30 FA3 GQA caller binding")


def require_fa3_mla_caller(hardware):
    """Resolve the MLA caller independently of the GQA source domain."""
    if not hardware.supports_source_contract("vllm_fa3_mla_caller"):
        raise ValueError(f"{hardware.hardware_id}: no FA3 MLA caller binding")


# Keep model version, source revision and the default provider together.
# The 0.24 revision also occurs in explicit physical kernel calls.
_FA3_MLA_CALLERS = {
    "vllm_0_27_1": (FA3_MLA_PREFILL_027_SOURCE_REVISION, "vllm_0_27_1_default_hopper_flash_attn3"),
    "vllm_0_30_0": (FA3_GQA_PREFILL_030_SOURCE_REVISION, "vllm_0_30_default_hopper_flash_attn3"),
}


def require_fa3_mla_paged_tma(hardware, kernel):
    """Check a supplied main or combine against the same eager source call."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_fa3_mla_forward_specs

    shape, attrs = kernel.shape, kernel.attributes
    combine = kernel.variant == "combine"
    if (kernel.hardware_id != hardware.hardware_id or kernel.variant not in ("mla_decode", "combine")
            or any(name in attrs for name in ("attention_backend", "graph_model_input_tokens", "source_program"))
            or combine and (shape["head_dim"], shape["num_kv_heads"]) != (512, 1)
            or not combine and ((shape["qk_head_dim"], shape["v_head_dim"], shape["kv_lora_rank"]) != (576, 512, 512)
                or attrs["full_cuda_graphs"] or attrs["max_cudagraph_capture_size"])):
        raise ValueError("FA3 MLA paged TMA requires its eager BF16 latent call")
    main_shape = {name: shape[name] for name in ("batch", "q_len", "kv_len", "num_query_heads")}
    operands = {name: attrs[name] for name in ("causal", "kv_layout", "kv_dist", "q_lens", "kv_lens")}
    parts = select_fa3_mla_forward_specs(hardware, dict(main_shape, qk_head_dim=576, v_head_dim=512, kv_lora_rank=512),
        kernel.dtype, "mla_decode", dict(operands, full_cuda_graphs=False, max_cudagraph_capture_size=0),
        scheduler_metadata_precomputed=True, page_size=kernel.launch.tiling.tile_shape["kv_page"])
    if parts[int(combine)].launch != kernel.launch:
        raise ValueError("FA3 MLA paged TMA geometry differs from the eager caller")


def require_fa3_mla_source_revision(hardware, revision):
    require_fa3_mla_caller(hardware)
    if revision != FA3_SOURCE_REVISION and not any(revision == r for r, _ in _FA3_MLA_CALLERS.values()):
        raise ValueError("FA3 MLA caller source revision does not match its hardware program")


def has_fa3_mla_model_source(hardware, version):
    return hardware.supports_source_contract("vllm_fa3_mla_caller") and version in _FA3_MLA_CALLERS


def _fa3_mla_caller(hardware, version):
    if not has_fa3_mla_model_source(hardware, version):
        raise ValueError(f"{hardware.hardware_id}: no FA3 MLA caller source for version {version!r}")
    return _FA3_MLA_CALLERS[version]


def fa3_mla_source_revision_for_model(hardware, version):
    return _fa3_mla_caller(hardware, version)[0]


def fa3_mla_model_backend_source(hardware, version):
    return _fa3_mla_caller(hardware, version)[1]


def fa3_dynamic_split_vector(batch, split_bound):
    """The SM90 prepare kernel writes split counts only in its one-CTA path."""
    return batch <= FA3_PREPARE_MAX_BATCHES_1CTA and (split_bound is None or split_bound > 1)


def validate_sm90_fa3_prepare(batch, attributes):
    """Check the source packet layout after normalizing its typed fields."""
    if "source_program" not in attributes:
        return
    split_bound = attributes["num_splits_static"]
    if attributes["source_program"] == "vllm_0_30_fa3_mla_q1_prepare":
        if (split_bound is None or attributes["head_swizzle"]
                or attributes["use_dynamic_split"] != fa3_dynamic_split_vector(batch, split_bound)):
            raise ValueError("FA3 MLA Q1 requires eager split metadata without head swizzle")
    elif attributes["source_program"] == "vllm_0_30_fa3_full_aot_prepare":
        dynamic = fa3_dynamic_split_vector(batch, split_bound)
        if attributes["use_dynamic_split"] != dynamic or not attributes["head_swizzle"]:
            if split_bound == 1 and attributes["use_dynamic_split"]:
                raise ValueError("FA3 FULL AOT dynamic split vector requires a static bound above one")
            raise ValueError("FA3 FULL AOT prepare requires exact dynamic-layout flag and head swizzle")
    elif attributes["source_program"] == "vllm_0_30_fa3_dense_prepare_sm90":
        if batch > 62 or (split_bound is not None and attributes["use_dynamic_split"] != (split_bound > 1)):
            raise ValueError("FA3 dense prepare requires 1 or 2 warps and consistent split metadata")
    else:
        raise ValueError("unsupported FA3 prepare source program")


def validate_sm90_fa3_attention(spec, attributes, *, causal_prefill_lse):
    """Static source ABI shared by the two SM90 FlashAttention packages."""
    variant, dtype, launch = spec.variant, spec.dtype, spec.launch
    supported = spec.execution_support == "supported" and launch is not None
    if "source_program" in attributes and attributes["source_program"] == "vllm_0_30_fa3_gqa_full_decode":
        if (variant not in ("decode", "combine") or dtype not in ("bf16", "fp16")
                or spec.shape["q_len"] != 1 or spec.shape["head_dim"] not in range(8, 257, 8)
                or attributes["causal"] is not True or attributes["kv_layout"] != "paged_varlen"
                or attributes["kv_dist"] != "uniform" or attributes["graph_runtime_mode"] != "FULL"
                or "mathematical_program" in attributes):
            raise ValueError("FA3 FULL decode requires its complete BF16/FP16 causal paged-varlen source domain")
        if supported:
            expected = (FA3_GQA_DEFAULT_GRAPH_SPLITS_030
                        if spec.shape["batch"] <= FA3_PREPARE_MAX_BATCHES_1CTA else 1)
            if variant == "combine":
                algorithms = (FA3_GQA_COMBINE_030_ALGORITHM, FA3_GQA_TMA_COMBINE_030_ALGORITHM) if expected > 1 else ()
            elif expected > 1:
                algorithms = (FA3_GQA_OBSERVED_SPLIT_030_ALGORITHM, FA3_GQA_TMA_SPLIT_030_ALGORITHM)
            else:
                algorithms = (FA3_GQA_OBSERVED_030_ALGORITHM, FA3_GQA_TMA_030_ALGORITHM)
            if (launch.algorithm not in algorithms or launch.tiling is None or launch.tiling.num_kv_splits != expected):
                raise ValueError("FA3 FULL decode requires the captured split bound and matching source launch")
    if "source_program" in attributes and attributes["source_program"] == "vllm_0_30_fa3_sparse_mla":
        if variant == "mla_decode" and (
                spec.shape["q_len"] != 1 or spec.shape["qk_head_dim"] < spec.shape["v_head_dim"]
                or spec.shape["v_head_dim"] != spec.shape["kv_lora_rank"]
                or attributes["causal"] is not True or attributes["full_cuda_graphs"] is not False
                or attributes["max_cudagraph_capture_size"] != 0
                or any(name in attributes for name in ("attention_backend", "mathematical_program",
                    "graph_logical_tokens", "graph_model_input_tokens", "graph_runtime_mode"))):
            raise ValueError("sparse FA3 source requires its unpadded BF16/FP16 Q1 absorbed-MLA domain")
        if variant == "combine" and (
                spec.shape["q_len"] != 1 or spec.shape["num_kv_heads"] != 1 or attributes["kv_layout"] != "mla"
                or attributes["causal"] is not True or attributes["kv_dist"] not in ("uniform", "explicit")
                or any(name in attributes for name in ("mathematical_program", "model_input_q_lens",
                    "model_input_kv_lens", "graph_runtime_mode"))):
            raise ValueError("sparse FA3 combine requires its unpadded BF16/FP16 Q1 source domain")
        if (not supported or dtype not in ("bf16", "fp16") or variant not in ("mla_decode", "combine")
                or launch.algorithm != (FA3_SPARSE_MLA_030_ALGORITHM if variant == "mla_decode"
                                        else FA3_SPARSE_MLA_COMBINE_030_ALGORITHM)
                or launch.tiling is None or "kv_page" not in launch.tiling.tile_shape
                or launch.tiling.tile_shape["kv_page"] != 1
                or "kv_capacity" not in launch.tiling.tile_shape
                or launch.tiling.tile_shape["kv_capacity"] < spec.shape["kv_len"]
                or launch.source_program is not None):
            raise ValueError("sparse FA3 source requires its SM90 page1 library launch")
    if "roofline_memory_scope" in attributes:
        if variant == "mla_decode" and (
                not supported or dtype != "bf16" or launch.algorithm != FA3_SPARSE_MLA_030_ALGORITHM):
            raise ValueError("sparse MLA main Roofline cache scope requires a supported SM90 Page1 launch")
        if variant in ("combine", "split_combine") and (
                not supported or dtype not in ("bf16", "fp16", "float16")
                or launch.algorithm not in (FA3_COMBINE_ALGORITHM, FA3_PREFILL_COMBINE_ALGORITHM,
                    FA3_GQA_COMBINE_030_ALGORITHM, FA3_GQA_TMA_COMBINE_030_ALGORITHM,
                    FA3_SPARSE_MLA_COMBINE_030_ALGORITHM)):
            raise ValueError("FA3 combine Roofline cache scope requires a supported SM90 source launch")
    if "return_softmax_lse" in attributes:
        if variant == "combine" and (not supported or dtype != "bf16"
                or attributes["causal"] and not causal_prefill_lse
                or launch.algorithm != FA3_PREFILL_COMBINE_ALGORITHM
                or launch.tiling is None or launch.tiling.num_kv_splits <= 1
                or launch.block != (256, 1, 1)
                or dict(launch.tiling.tile_shape) != {"rows": 8, "value_head": 128}
                or launch.tiling.pipeline_depth != 4):
            raise ValueError("final split-prefill LSE requires its BF16 SM90 FA3 source combine")
        if (variant == "mla_prefill" and attributes["return_softmax_lse"]
                and "mathematical_program" not in attributes
                and (launch is None or launch.algorithm != FA3_PREFILL_ALGORITHM)):
            raise ValueError("explicit MLA LSE output requires the SM90 FA3 analytical source contract")


# hopper/flash_api.cpp: splits above 1 require num_splits <= 256 and the
# heuristic's max_splits argument is 128.
_HEURISTIC_MAX_SPLITS = 128
# hopper/heuristics.h num_splits_heuristic: 50 MiB L2 assumption.
_HEURISTIC_L2_BYTES = 50 * 1024 * 1024
_ELEMENT_BYTES = 2


def fa3_num_splits_heuristic(total_mblocks: int, num_sms: int,
                             num_n_blocks: int, num_m_blocks: int,
                             size_one_kv_head: int, is_causal_or_local: bool,
                             max_splits: int) -> int:
    """hopper/heuristics.h ``num_splits_heuristic`` verbatim."""

    if wave_slots_covered(total_mblocks, num_sms):
        if (size_one_kv_head > _HEURISTIC_L2_BYTES
                and num_m_blocks >= num_sms * 2
                and not is_causal_or_local):
            return min(ceil_div(size_one_kv_head, _HEURISTIC_L2_BYTES),
                       max_splits)
        return 1
    if num_n_blocks <= 4:
        return 1
    max_splits = min(max_splits, num_sms, num_n_blocks)
    return select_wave_splits(total_mblocks, num_sms, num_n_blocks,
                              range(1, max_splits + 1), distinct_lengths=False)


def fa3_varlen_num_splits(*, batch: int, max_seqlen_q: int, max_seqlen_k: int,
                       num_heads: int, num_heads_k: int, head_dim: int,
                       head_dim_v: int, block_m: int, block_n: int,
                       causal: bool, num_sms: int) -> int:
    """``get_num_splits`` for a varlen call (dynamic-split upper bound)."""

    qhead_per_khead = num_heads // num_heads_k
    num_n_blocks = ceil_div(max_seqlen_k, block_n)
    num_m_blocks = ceil_div(max_seqlen_q * qhead_per_khead, block_m)
    size_one_kv_head = max_seqlen_k * (head_dim + head_dim_v) * _ELEMENT_BYTES
    # Varlen sets num_splits_dynamic_ptr before the heuristic, which then
    # pretends batch = 1 (flash_api.cpp get_num_splits).
    total_mblocks = num_heads_k * num_m_blocks
    splits = fa3_num_splits_heuristic(
        total_mblocks, num_sms, num_n_blocks, num_m_blocks,
        size_one_kv_head, causal, _HEURISTIC_MAX_SPLITS)
    if batch > FA3_PREPARE_MAX_BATCHES_1CTA:
        return 1
    return splits


def fa3_source_parameters(splits: int, paged: bool) -> Mapping[str, float]:
    return {
        "unpadded_flops": 0.0,
        "mma_smem_bytes_per_flop": 0.0,
        "split_scratch_dram_bytes_per_element": 4.0 if splits > 1 else 0.0,
        "page_table_bytes_per_kv_panel": (
            4.0 if paged and splits > 1 else 0.0),
    }


def v030_gqa_template_width(width: int) -> int:
    # flash_api.cpp checks 16-byte alignment for FP16/BF16, then dispatches
    # to the first compiled head template that spans the logical channels.
    if type(width) is not int or width not in range(8, 257, 8):
        raise ValueError("FA3 requires an 8-aligned head width in [8, 256]")
    return next(bucket for bucket in (64, 96, 128, 192, 256) if width <= bucket)


def v030_gqa_source_tile(head_dim: int, packed_q: int, causal: bool,
                          paged_non_tma: bool) -> tuple[int, int]:
    """Pinned tile_size_fwd_sm90 for the owned equal-QK/V nonlocal calls."""
    # heuristics.h tests the actual params.d before template dispatch.
    one_wg = packed_q <= 64 and head_dim in (64, 128)
    head_dim = v030_gqa_template_width(head_dim)
    if head_dim == 64:
        return ((64, 192) if one_wg
                else (192, 128 if causal else (160 if paged_non_tma else 192)))
    if head_dim == 96:
        return 192, (128 if paged_non_tma else 144)
    if head_dim == 128:
        return (64 if one_wg else 128,
                128 if causal or paged_non_tma else (176 if one_wg else 160))
    if head_dim == 192:
        return 128, 96
    if head_dim == 256:
        # Use_one_mma_wg is disabled at D256 in the launch template.
        return 128, 80
    raise ValueError("FA3 equal-head source tile is outside the owned domain")


def v030_gqa_source_causal(causal: bool, q_len: int, head_dim: int,
                            paged: bool) -> bool:
    # flash_api.cpp keeps the causal template for paged D96/D128 Q1; the
    # attention mask itself is still equivalent to noncausal for one query.
    return causal and (q_len > 1 or paged and 64 < head_dim <= 128)


def v030_gqa_dynamic_splits(q_lens, kv_lens, *, ratio: int, kv_heads: int,
                             block_m: int, block_n: int, split_cap: int,
                             num_sms: int, allow_source_padding=False) -> tuple[int, ...]:
    """Pinned flash_prepare_scheduler.cu, without duration-derived inputs.

    ``split_cap`` may be the largest observed dynamic split: capping at that
    value leaves every smaller per-request split unchanged. The compiler's
    Split flag is a separate fact, including launches whose dynamic split is
    one but which still materialize partial O/LSE and run combine.
    """

    if type(allow_source_padding) is not bool:
        raise ValueError("FA3 padding source flag must be boolean")
    return fa3_prepare_splits(
        q_lens, kv_lens, split_cap, num_sms, block_m=block_m, block_n=block_n,
        ratio=ratio, kv_heads=kv_heads, domain="padded_gqa" if allow_source_padding else "gqa")


def v030_gqa_scheduler_geometry(shape, hardware, *, causal, paged, page_size, num_splits):
    """Use the same source heuristic for V2 metadata and the main launch."""
    batch, q_len, kv_len, heads, kv_heads, d = require_shape(
        shape, ("batch", "q_len", "kv_len", "num_query_heads",
                "num_kv_heads", "head_dim"))
    if d not in range(8, 257, 8) or heads < kv_heads or heads % kv_heads:
        raise NotImplementedError("FA3 source GQA requires an 8-aligned SM90 head width up to 256 and integral GQA")
    if type(num_splits) is not int or not 0 <= num_splits <= 256:
        raise ValueError("FA3 requested splits must be in 0..256")
    if (paged and (type(page_size) is not int or page_size < 16 or page_size % 16)
            or not paged and page_size is not None):
        raise NotImplementedError("FA3 source GQA requires an explicit aligned page ABI")
    if type(causal) is not bool or type(paged) is not bool:
        raise TypeError("FA3 causal and paged flags must be boolean")
    ratio = heads // kv_heads
    causal = v030_gqa_source_causal(causal, q_len, d, paged)
    paged_tma = False
    if paged:
        # flash_api.cpp:get_pagedkv_tma first queries the nonpaged tile,
        # then enables TMA only for a page multiple of N and packed Q>M.
        # Larger pages that keep cp.async reuse the existing program. TMA
        # calls retain their own tile, explicit page extent and algorithm.
        tma_m, tma_n = v030_gqa_source_tile(d, q_len * ratio, causal, False)
        paged_tma = page_size % tma_n == 0 and q_len * ratio > tma_m
    bm, bn = v030_gqa_source_tile(d, q_len * ratio, causal, paged and not paged_tma)
    static_splits = (num_splits if num_splits else fa3_varlen_num_splits(
        batch=batch, max_seqlen_q=q_len, max_seqlen_k=kv_len,
        num_heads=heads, num_heads_k=kv_heads, head_dim=d, head_dim_v=d,
        block_m=bm, block_n=bn, causal=causal,
        num_sms=int(hardware.num_compute_units)))
    if batch > FA3_PREPARE_MAX_BATCHES_1CTA:
        static_splits = 1
    return bm, bn, paged_tma, static_splits


def validate_v030_gqa_observed_launch(kernel, hardware) -> tuple[int, int]:
    """Validate the source-domain and discrete facts of a GQA observation.

    The existing canonical records retain actual grid/block and template
    flags. They select no empirical service rate. The D64/D128 observations
    and source-only D96/D192/D256 calls share the pinned PackGQA varlen program.
    """

    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
    require_fa3_gqa_caller(hardware)
    shape, attributes, launch = kernel.shape, kernel.attributes, kernel.launch
    batch, q_len, kv_len, query_heads, kv_heads, head_dim = require_shape(
        shape, ("batch", "q_len", "kv_len", "num_query_heads",
                "num_kv_heads", "head_dim"))
    full = ("source_program" in attributes and attributes["source_program"] == "vllm_0_30_fa3_gqa_full_decode")
    q_lens = tuple(attributes["model_input_q_lens"] if full else attributes["q_lens"])
    kv_lens = tuple(attributes["model_input_kv_lens"] if full else attributes["kv_lens"])
    mla_context = (launch is not None and launch.algorithm == FA3_PREFILL_COMBINE_ALGORITHM
                   and not attributes["causal"] and not full)
    if (kernel.hardware_id != hardware.hardware_id
            or kernel.dtype not in ("bf16", "fp16")
            or head_dim not in range(8, 257, 8) or query_heads % kv_heads
            or len(q_lens) != batch or len(kv_lens) != batch
            or max(q_lens) != q_len or max(kv_lens) != kv_len
            or any(q < (0 if full else 1) or k < (1 if mla_context else q) or q == 0 and k != 0
                   for q, k in zip(q_lens, kv_lens, strict=True))
            or attributes["kv_layout"] not in (
                "contiguous", "paged", "paged_varlen", "chunked_prefill")
            or launch is None or launch.tiling is None):
        raise ValueError("FA3 GQA observed source domain differs")
    tma = launch.algorithm in (FA3_GQA_TMA_030_ALGORITHM,
                               FA3_GQA_TMA_SPLIT_030_ALGORITHM,
                               FA3_GQA_TMA_COMBINE_030_ALGORITHM)
    paged = attributes["kv_layout"] in ("paged", "paged_varlen", "chunked_prefill")
    causal = v030_gqa_source_causal(attributes["causal"], q_len, head_dim, paged)
    if tma:
        if not paged or "kv_page" not in launch.tiling.tile_shape:
            raise ValueError("FA3 paged TMA requires its explicit page size")
        page_size = launch.tiling.tile_shape["kv_page"]
        tma_m, tma_n = v030_gqa_source_tile(
            head_dim, q_len * (query_heads // kv_heads), causal, False)
        if (int(page_size) != page_size or page_size < 16 or page_size % 16
                or page_size % tma_n or q_len * (query_heads // kv_heads) <= tma_m):
            raise ValueError("FA3 paged TMA page size or packed query differs from source")
        if launch.parameters != fa3_source_parameters(launch.tiling.num_kv_splits, False):
            raise ValueError("FA3 paged TMA parameters differ from source")
    if launch.algorithm in (FA3_GQA_COMBINE_030_ALGORITHM, FA3_GQA_TMA_COMBINE_030_ALGORITHM,
                            FA3_PREFILL_COMBINE_ALGORITHM):
        if launch.algorithm == FA3_PREFILL_COMBINE_ALGORITHM:
            expected_grid = fa3_combine_grid(batch, q_len, sum(q_lens), query_heads, 8, 1)
            if (kernel.dtype != "bf16" or head_dim != 128 or query_heads != kv_heads
                    or attributes["kv_layout"] != "contiguous"
                    or attributes["causal"] and (q_lens != kv_lens
                        or not HWSpec.source_contract_supported("vllm_fa3_causal_prefill_lse", kernel.hardware_id))
                    or launch.tiling.num_kv_splits <= 1
                    or launch.grid != expected_grid or launch.tiling.pipeline_depth != 4
                    or launch.parameters != fa3_source_parameters(launch.tiling.num_kv_splits, False)):
                raise ValueError("FA3 split-prefill combine differs from its expanded MLA source")
        tile = launch.tiling.tile_shape
        if (kernel.variant != "combine"
                or tile != {"rows": 16 if head_dim <= 64 else 8,
                            "value_head": (64 if head_dim <= 64 else 128),
                            **({"kv_page": page_size} if tma else {})}
                or launch.block != (256, 1, 1)
                or launch.grid[1] != ceil_div(head_dim, (64 if head_dim <= 64 else 128))):
            raise ValueError("FA3 GQA combine template differs from source")
        # Combine records only its own tile. Its scheduler consumes the
        # sibling main's dynamic splits, including the expanded MLA case.
        if launch.algorithm == FA3_PREFILL_COMBINE_ALGORITHM:
            return 128, 128
        return v030_gqa_source_tile(head_dim, q_len * (query_heads // kv_heads), causal, paged and not tma)
    if launch.algorithm not in (
            FA3_GQA_OBSERVED_030_ALGORITHM, FA3_GQA_OBSERVED_SPLIT_030_ALGORITHM,
            FA3_GQA_TMA_030_ALGORITHM, FA3_GQA_TMA_SPLIT_030_ALGORITHM):
        raise ValueError("FA3 GQA observation has an unrecognized program")
    tile = launch.tiling.tile_shape
    expected = v030_gqa_source_tile(
        head_dim, q_len * (query_heads // kv_heads), causal, paged and not tma)
    if tma and q_len * (query_heads // kv_heads) <= expected[0]:
        raise ValueError("FA3 paged TMA requires more than one packed M tile")
    expected_threads = (expected[0] // 64 + 1) * 128
    if (set(tile) != ({"q", "kv", "head_dim", "kv_page"} if tma else {"q", "kv", "head_dim"})
            or tuple(tile[name] for name in ("q", "kv")) != expected
            or tile["head_dim"] != v030_gqa_template_width(head_dim)
            or launch.block != (expected_threads, 1, 1)
            or launch.grid != (int(hardware.num_compute_units), 1, 1)
            or launch.tiling.pipeline_depth != 2
            or not tma and launch.parameters != fa3_source_parameters(
                launch.tiling.num_kv_splits, paged)):
        raise ValueError("FA3 GQA tile or persistent launch differs from source")
    return expected


def v030_gqa_observed_schedule(kernel, hardware):
    """Bind the source main tile and per-request splits of either stage."""
    bm, bn = validate_v030_gqa_observed_launch(kernel, hardware)
    attrs, shape = kernel.attributes, kernel.shape
    full = "source_program" in attrs and attrs["source_program"] == "vllm_0_30_fa3_gqa_full_decode"
    q_lens, kv_lens = (attrs["model_input_q_lens"], attrs["model_input_kv_lens"]) if full else (
        attrs["q_lens"], attrs["kv_lens"])
    domain = ("mla" if kernel.launch.algorithm == FA3_PREFILL_COMBINE_ALGORITHM
              else "padded_gqa" if full else "gqa")
    splits = fa3_prepare_splits(q_lens, kv_lens, kernel.launch.tiling.num_kv_splits,
        int(hardware.num_compute_units), block_m=bm, block_n=bn,
        ratio=shape["num_query_heads"] // shape["num_kv_heads"], kv_heads=shape["num_kv_heads"],
        domain=domain)
    return bm, bn, splits


def require_v030_gqa_fresh_prefill_domain(shape, dtype, attributes, hardware):
    """Validate the pinned FA3 BF16 D128 fresh varlen GQA domain.

    The source fixes the tile and persistent grid.  Only equal-length fresh
    requests are bound; decode, mixed requests, split-KV and the separate
    0.24 MLA source remain outside this domain.
    """

    batch, q_len, kv_len, query_heads, kv_heads, head_dim = require_shape(
        shape, ("batch", "q_len", "kv_len", "num_query_heads",
                "num_kv_heads", "head_dim"))
    if (dtype != "bf16" or q_len != kv_len
            or head_dim != 128 or kv_heads > query_heads
            or query_heads % kv_heads != 0
            or attributes["causal"] is not True
            or attributes["kv_layout"] not in ("paged", "paged_varlen")
            or tuple(attributes["q_lens"]) != (q_len,) * batch
            or tuple(attributes["kv_lens"]) != (kv_len,) * batch
            or attributes["num_kv_splits"] != 1):
        raise NotImplementedError("vLLM 0.30 FA3 GQA fresh prefill domain is unbound")
    ratio = query_heads // kv_heads
    if q_len * ratio <= 64:
        raise NotImplementedError("vLLM 0.30 FA3 one-MMA-warpgroup domain is unbound")
    # The v0.30 pinned heuristics.h selects split-KV before dispatch.  A
    # split call needs its separate combine program, which is not bound here.
    if fa3_varlen_num_splits(
            batch=1, max_seqlen_q=q_len, max_seqlen_k=kv_len,
            num_heads=query_heads, num_heads_k=kv_heads,
            head_dim=128, head_dim_v=128, block_m=128, block_n=128,
            causal=True, num_sms=int(hardware.num_compute_units)) != 1:
        raise NotImplementedError("vLLM 0.30 FA3 split GQA prefill is unbound")


def validate_v030_gqa_fresh_prefill_launch_contract(
        shape, dtype, variant, attributes, hardware, launch):
    """Check supplied source facts; prediction does not choose a launch."""

    if not isinstance(launch, LaunchConfig) or launch.tiling is None:
        raise ValueError("vLLM 0.30 FA3 GQA requires a source launch with tiling")
    require_v030_gqa_fresh_prefill_domain(
        shape, dtype,
        {**attributes, "num_kv_splits": launch.tiling.num_kv_splits},
        hardware)
    source_tile = TilingSpec(
        tile_shape={"q": 128, "kv": 128,
                    "qk_head": 128, "value_head": 128},
        pipeline_depth=2, num_kv_splits=1)
    if (variant != "prefill"
            or launch.algorithm != FA3_GQA_PREFILL_030_ALGORITHM
            or launch.execution_variant != "prefill"
            or launch.grid != (int(hardware.num_compute_units), 1, 1)
            or launch.block != (384, 1, 1)
            or launch.cluster != (1, 1, 1)
            or launch.tiling != source_tile
            or launch.parameters != fa3_source_parameters(1, True)
            or launch.source_program is not None):
        raise ValueError("vLLM 0.30 FA3 GQA launch disagrees with source contract")


def validate_fa3_gqa_prefill_launch(kernel, hardware):
    """Validate a supplied fresh-prefill launch without selecting a new one."""
    if not hardware.supports_source_contract("vllm_0_30_fa3_gqa_fresh_prefill"):
        raise ValueError(f"{hardware.hardware_id}: no vLLM 0.30 FA3 GQA fresh-prefill source binding")
    validate_v030_gqa_fresh_prefill_launch_contract(
        kernel.shape, kernel.dtype, kernel.variant, kernel.attributes, hardware, kernel.launch)


def dense_flashmla_stage(algorithm):
    """Identify only the two source revisions with checked SM90 dense recipes."""
    if algorithm.startswith(DENSE_FLASHMLA_030_PREFIX):
        return "0_30", algorithm.removeprefix(DENSE_FLASHMLA_030_PREFIX)
    if algorithm.startswith(DENSE_FLASHMLA_BF16_PREFIX):
        return "0_27_1", algorithm.removeprefix(DENSE_FLASHMLA_BF16_PREFIX)
    raise ValueError("unknown dense FlashMLA source revision")


def dense_flashmla_work_tiles(packed_rows, sms):
    """Query tiles and KV partitions in the SM90 dense FlashMLA scheduler."""
    tiles = ceil_div(packed_rows, 64)
    return tiles, max(sms // tiles, 1)


def flash_attn_workload_key(
        shape: Mapping[str, int], dtype: str, variant: str,
        attributes: Mapping[str, object]) -> str:
    """Serialize the complete static FlashAttention launch-selection input."""

    required_attributes = {
        "is_decode", "causal", "kv_layout", "kv_dist", "q_lens",
        "kv_lens",
    }
    missing_attributes = required_attributes - set(attributes)
    if missing_attributes:
        raise ValueError(
            "FLASH_ATTN launch workload is missing attributes: "
            f"{sorted(missing_attributes)}")
    batch, q_len, kv_len, head_dim, query_heads, kv_heads = require_shape(
        shape, (
            "batch", "q_len", "kv_len", "head_dim",
            "num_query_heads", "num_kv_heads"))
    normalized_dtype = require_dtype(dtype, ("bf16",))
    execution_variant = require_variant(
        variant, ("prefill", "decode"), "FLASH_ATTN")
    is_decode = require_boolean(attributes, "is_decode")
    if is_decode != (execution_variant == "decode"):
        raise ValueError("FLASH_ATTN is_decode conflicts with variant")
    causal = require_boolean(attributes, "causal")
    kv_layout = require_non_empty_string(attributes, "kv_layout")
    kv_dist = require_non_empty_string(attributes, "kv_dist")

    lengths = {}
    for name, maximum in (("q_lens", q_len), ("kv_lens", kv_len)):
        values = attributes[name]
        if not isinstance(values, (list, tuple)):
            raise TypeError(f"FLASH_ATTN {name} must be a list or tuple")
        if len(values) != batch:
            raise ValueError(
                f"FLASH_ATTN {name} length must equal batch: "
                f"expected={batch}, actual={len(values)}")
        if any(isinstance(value, bool) or not isinstance(value, int)
               for value in values):
            raise TypeError(f"FLASH_ATTN {name} must contain integers")
        if any(value <= 0 or value > maximum for value in values):
            raise ValueError(
                f"FLASH_ATTN {name} must be positive and at most {maximum}")
        if max(values) != maximum:
            raise ValueError(
                f"FLASH_ATTN {name} maximum must equal shape maximum "
                f"{maximum}")
        lengths[name] = tuple(values)
    if any(query > key_value for query, key_value in zip(
            lengths["q_lens"], lengths["kv_lens"])):
        raise ValueError("FLASH_ATTN requires every q_lens value <= kv_lens")

    return json.dumps([
        normalized_dtype,
        execution_variant,
        batch,
        q_len,
        kv_len,
        head_dim,
        query_heads,
        kv_heads,
        causal,
        kv_layout,
        kv_dist,
        list(lengths["q_lens"]),
        list(lengths["kv_lens"]),
    ], separators=(",", ":"))


def validate_flash_attn_workload_key(key: str) -> None:
    """Reject non-canonical or malformed serialized workload identities."""

    if not isinstance(key, str) or not key:
        raise TypeError("FLASH_ATTN workload key must be a non-empty string")
    values = json.loads(key)
    if not isinstance(values, list) or len(values) != 13:
        raise ValueError(
            "FLASH_ATTN workload key must contain exactly 13 fields")
    (dtype, variant, batch, q_len, kv_len, head_dim, query_heads,
     kv_heads, causal, kv_layout, kv_dist, q_lens, kv_lens) = values
    rebuilt = flash_attn_workload_key(
        {
            "batch": batch,
            "q_len": q_len,
            "kv_len": kv_len,
            "head_dim": head_dim,
            "num_query_heads": query_heads,
            "num_kv_heads": kv_heads,
        },
        dtype,
        variant,
        {
            "is_decode": variant == "decode",
            "causal": causal,
            "kv_layout": kv_layout,
            "kv_dist": kv_dist,
            "q_lens": q_lens,
            "kv_lens": kv_lens,
        },
    )
    if rebuilt != key:
        raise ValueError("FLASH_ATTN workload key is not canonical")
