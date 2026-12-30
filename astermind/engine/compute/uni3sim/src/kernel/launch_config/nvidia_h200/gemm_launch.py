"""NVIDIA H200 launch selection for observed dense and FP8 block GEMMs.

vLLM 0.24.0 prices a DeepSeek-V3 FP8 linear (128x128 e4m3 weight blocks,
dynamic 1x128 activation groups, BF16 output) through
``FlashInferFp8DeepGEMMDynamicBlockScaledKernel``
(``vllm/model_executor/kernels/linear/scaled_mm/flashinfer.py``), which
dispatches on the token count M with ``torch.cond(M < 32, ...)``:

* ``M < 32``: FlashInfer ``fp8_blockscale_gemm`` (TensorRT-LLM
  ``CutlassFp8BlockScaleGemmRunner::gemm`` with BF16 input): one
  ``scale_1x128_kernel<<<num_sms * 8, 256>>>`` activation quantisation
  followed by ``deep_gemm::fp8_gemm_kernel_swapAB`` whose configuration comes
  from ``deep_gemm::jit::get_best_gemm_config(N, M, K, 1, num_sms, false,
  true)`` (``flashinfer/data/csrc/nv_internal/tensorrt_llm/deep_gemm/
  jit_utils.cuh``);
* ``M >= 32``: ``per_token_group_quant_fp8`` (a separate kernel, outside this
  selector) and DeepGEMM ``fp8_gemm_nt`` -> ``sm90_fp8_gemm_1d2d_impl`` whose
  configuration comes from ``get_best_config<SM90ArchSpec>`` (DeepGEMM
  ``891d57b4`` ``csrc/jit_kernels/heuristics/sm90.hpp``, the commit pinned by
  vLLM 0.24.0 ``cmake/external_projects/deepgemm.cmake``).

vLLM 0.27.1 selects the same pair under its ordinary SM90 defaults.
FlashInfer 0.6.16.post3 retains the swap-AB threshold and configuration.
DeepGEMM e21c821f retains 891d57b4's common.hpp and sm90.hpp heuristics.
The separate quantizer follows its own versioned source contract.

Both heuristics are reproduced here as static source facts; nothing is
fitted.  ``owns_select_gemm_launch`` declares this module's request domain
(a GEMM whose lowering declares block-FP8 ``weight_quantization``); the
dispatcher also routes ordinary injected BF16/FP16 GEMMs to the observed
H200 cuBLASLt table. Analytical ordinary GEMMs remain projected.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import math
from typing import Mapping, Optional

import numpy as np

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
    block_fp8_cluster_parameters,
    trtllm_activation_multicast,
    trtllm_grouped_tile,
    BLOCK_FP8_WEIGHT_QUANTIZATION,
    DEEPGEMM_1D2D_ALGORITHM,
    DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM,
    TRTLLM_SWAP_AB_ALGORITHM,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_launch_selection import (
    ObservedGridLaunchSelection,
    load_gemm_launch_selection,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_workload import (
    analytical_cublas_tiling,
    sm90_ll_bf16_gate_launch as _ll_bf16_gate_launch,
    unquantized_gemm_parameters,
    gemm_launch_selection_key,
    cublaslt_main_block_threads,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import GpuCtaRasterProgram, gemm_raster_fits
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    bounded_power_of_two,
    UnboundGemmLaunch,
    ceil_div,
    launch_strategy,
    require_dtype,
    require_non_negative_integer,
    require_shape,
    require_variant,
    require_sha256,
)
from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    SM90_DEEPGEMM_BF16,
    SM90_LINEAR_CLUSTER_GEMM,
    SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
    SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.tiling_spec import NvjetGemmSymbol, parse_nvjet_gemm_symbol


def cublaslt_narrow_tensor_instruction_parameters(runtime_name: str) -> dict[str, float]:
    """Bind only instruction shapes observed in retained NVJet source entries.

    The vertical 64/128/256-by-8 entries use HGMMA.64x8x16.F32. The
    horizontal 64-by-32 and 64-by-64 entries are independently exported by
    nvjet_instruction_counter_retry_20261107 and use N32/N64 respectively;
    their dynamic counts also match the complete physical tile work.
    Cluster size and split-K change ownership, not these mathematical cores.
    Other token widths/layouts remain unbound; a tile width alone does not
    generally certify an instruction width.
    """
    symbol = parse_nvjet_gemm_symbol(runtime_name)
    if (symbol is None or symbol.types != "hsh" or symbol.tile_k != 64
            or symbol.layout != "TNT" or symbol.cooperative is not None):
        return {}
    if (symbol.tile_m == 8 and symbol.tile_n in (64, 128, 256)
            and symbol.raster == "v"):
        instruction_n = 8
    elif (symbol.tile_m in (32, 64) and symbol.tile_n == 64
            and symbol.raster == "h"):
        instruction_n = symbol.tile_m
    else:
        return {}
    return {"tensor_instruction_m": 64.0, "tensor_instruction_n": float(instruction_n),
        "tensor_instruction_k": 16.0}


def cublaslt_uniform_split_k_parameters(
        runtime_name: str, *, split_k: int) -> dict[str, float]:
    """Bind retained 64/128/256-by-8 cores' equal, rounded-up K slices.

    All three exported producer loops use the same uniform C0 slice bound;
    duration-free driver arguments and the 128-by-8 HGMMA count agree on
    S * ceil(K_tiles / S), including zero-filled Tensor work. Instruction
    geometry alone does not certify the partition policy of other cores.
    """
    if type(split_k) is not int or split_k <= 0:
        raise ValueError("uniform split-K binding requires a positive split count")
    symbol = parse_nvjet_gemm_symbol(runtime_name)
    if (split_k == 1 or symbol is None or not symbol.split_k or symbol.types != "hsh"
            or symbol.tile_m != 8 or symbol.tile_n not in (64, 128, 256)
            or symbol.tile_k != 64
            or symbol.layout != "TNT" or symbol.raster != "v"
            or symbol.cooperative is not None):
        return {}
    return {"uniform_split_k_tiles": 1.0}


def cublaslt_bf16_cooperative_output_parameters(
        runtime_name: str, dtype: str, grid: tuple[int, int, int],
        block: tuple[int, int, int], registers: int,
        dynamic_smem: int, static_smem: int) -> dict[str, float]:
    """Identify the CUDA 12.9 BF16 F2FP/STSM/TMA output programs."""
    signatures = {
        "nvjet_tst_192x192_64x4_2x1_v_bz_coopB_TNN": 213204,
        "nvjet_tst_128x192_64x5_2x1_v_bz_coopB_TNN": 221420,
        "nvjet_tst_192x128_64x5_1x2_h_bz_coopB_TNT": 221420,
        "nvjet_tst_320x128_64x3_1x2_h_bz_coopB_TNT": 188636,
        "nvjet_tst_256x128_64x4_1x2_h_bz_coopA_TNT": 213188,
    }
    if (runtime_name in signatures and dynamic_smem == signatures[runtime_name]
            and dtype == "bf16" and grid[0] == 2 and grid[2] == 1
            and block == (384, 1, 1) and registers == 168 and static_smem == 0):
        return {"bf16_cooperative_tma_output": 1.0}
    return {}


def cublaslt_two_cta_cooperative_raster(
        symbol: NvjetGemmSymbol, num_sms: int) -> GpuCtaRasterProgram:
    """Recover the logical job bands for a source-bound SM90 program.

    cuBLASLt 12.9.1.4 host 0x36c1040 uses the public tile and cluster
    dimensions and C round() on a positive quotient. The same choice of
    divisor sets the finalized raster flag named 'v' or 'h' at 0x3761011.
    A 2x1 or 1x2 cluster uses the full device SM count (0x36ba6a0).
    The result describes job IDs independently of which CTA claims each ID.
    """
    cluster_ctas = symbol.cluster_m_tiles * symbol.cluster_n_tiles
    if (symbol.types not in ("tst", "hsh") or symbol.cooperative is None or symbol.split_k
            or cluster_ctas != 2 or type(num_sms) is not int or num_sms <= 0):
        raise ValueError("SM90 cooperative band width requires a 16-bit two-CTA cluster and positive SM count")
    along_m = symbol.raster == "v"
    divisor = symbol.tile_n if along_m else symbol.tile_m
    area = symbol.tile_m * symbol.tile_n * num_sms // cluster_ctas
    width = math.floor(math.sqrt(area) / divisor + 0.5)
    if width <= 0:
        raise ValueError("SM90 cooperative width requires the secondary meta-parameter branch")
    return GpuCtaRasterProgram(
        "cluster_m_group" if along_m else "cluster_n_group", 0, True, 1, width)


def cublaslt_fp16_cooperative_raster(
        runtime_name: str, *, grid: tuple[int, int, int], block: tuple[int, int, int],
        registers: int, dynamic_smem: int, static_smem: int, rows: int, columns: int,
        num_sms: int) -> GpuCtaRasterProgram | None:
    """Bind the cuBLASLt 12.9 FP16 programs with verified logical job bands."""
    signatures = {
        "nvjet_hsh_192x192_64x4_2x1_v_bz_coopB_TNN": 213204,
        "nvjet_hsh_192x128_64x5_1x2_h_bz_coopB_TNT": 221420,
        "nvjet_hsh_320x128_64x3_1x2_h_bz_coopB_TNT": 188636,
        "nvjet_hsh_256x128_64x4_1x2_h_bz_coopA_TNT": 213188,
    }
    if (runtime_name not in signatures or dynamic_smem != signatures[runtime_name]
            or block != (384, 1, 1) or registers != 168 or static_smem != 0):
        return None
    symbol = parse_nvjet_gemm_symbol(runtime_name)
    clusters = (ceil_div(rows, symbol.tile_m * symbol.cluster_m_tiles)
                * ceil_div(columns, symbol.tile_n * symbol.cluster_n_tiles))
    if grid != (2, min(clusters, num_sms // 2), 1):
        return None
    return cublaslt_two_cta_cooperative_raster(symbol, num_sms)


def cublaslt_bf16_narrow_tma_output_parameters(
        runtime_name: str, dtype: str, grid: tuple[int, int, int],
        block: tuple[int, int, int], registers: int, dynamic_smem: int,
        static_smem: int, rows: int, columns: int) -> dict[str, float]:
    """Match a one-output-tile-per-rank, non-split BF16 NVJet launch."""
    signatures = {
        ("nvjet_tst_64x8_64x16_4x1_v_bz_TNT", 164308): 8,
        ("nvjet_tst_64x16_64x16_4x1_v_bz_TNT", 180692): 16,
    }
    key = runtime_name, dynamic_smem
    if (key not in signatures or dtype != "bf16" or block != (384, 1, 1)
            or registers != 168 or static_smem != 0 or columns % 256):
        return {}
    clusters = ceil_div(rows, signatures[key]) * (columns // 256)
    if grid != (4, clusters, 1):
        return {}
    return {"bf16_narrow_tma_output": 1.0}


def cublaslt_bf16_small_m_split_k_source_parameters(
        runtime_name: str, dtype: str, grid: tuple[int, int, int],
        block: tuple[int, int, int], registers: int,
        dynamic_smem: int, static_smem: int) -> dict[str, float]:
    """Bind the retained CUDA 12.9 BF16 uniform-panel split-K programs."""
    if dtype != "bf16" or block != (384, 1, 1) or registers != 168 or static_smem != 0:
        return {}
    signature = (runtime_name, grid[0], grid[2], dynamic_smem)
    if signature == ("nvjet_tst_64x8_64x16_4x1_v_bz_splitK_TNT", 4, 1, 164292):
        return {"cublaslt_bf16_64x8_split_k_source": 1.0}
    if signature in (
            ("nvjet_tst_64x8_64x16_4x2_h_bz_splitK_TNT", 8, 1, 164292),
            ("nvjet_tst_64x8_64x16_2x4_h_bz_splitK_TNT", 8, 1, 164292),
            ("nvjet_tst_64x16_64x16_2x4_h_bz_splitK_TNT", 8, 1, 180676)):
        return {"cublaslt_bf16_cluster8_split_k_source": 1.0}
    return {}


def cublaslt_fp32_partial_reducer_source_parameters(
        *, element_count: int, split_k: int,
        grid: tuple[int, int, int], block: tuple[int, int, int]) -> dict[str, float]:
    """Read/issue lower bounds for the retained SM90 FP32-partial reducer.

    A warp owns 32 contiguous output columns; threadIdx.y selects one of
    sixteen rows. Row loops advance by grid.y*16. Four 32-byte sectors
    carry each warp's FP32 partial. The issue bound counts only loads,
    zero-initialized additions, alpha multiplication, pack and store;
    parameter/address/control work remains explicitly unpriced.
    """
    for name, value in (("element_count", element_count), ("split_k", split_k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"SM90 reducer {name} must be a positive integer")
    if split_k <= 1 or block != (32, 16, 1):
        raise ValueError("SM90 reducer requires split-K and block=(32,16,1)")
    if len(grid) != 3 or any(type(v) is not int or v <= 0 for v in grid) or grid[2] != 1:
        raise ValueError("SM90 reducer requires a positive 2D grid")
    columns = 32 * grid[0]
    if element_count % columns:
        raise ValueError("SM90 reducer requires complete source rows")
    rows = element_count // columns
    if grid[1] > ceil_div(rows, 16):
        raise ValueError("SM90 reducer grid contains wholly idle row CTAs")
    row_iterations = ceil_div(rows, grid[1] * 16)
    return {
        SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER: float(4 * split_k * row_iterations),
        SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER: float(min(rows, 16)),
        "warp_instructions_lower_bound": float((element_count // 32) * (2 * split_k + 3)),
    }

# vLLM ``_dynamic_flashinfer_deepgemm_blockscale_gemm_impl``: M < 32 -> swapAB.
_SWAP_AB_M_THRESHOLD = 32
# FlashInfer eligibility (``should_use_flashinfer_for_blockscale_fp8_gemm``).
_N_MULTIPLE = 64
_K_MULTIPLE = 128
_BLOCK_K = 128
# Shared-memory capacity constant hard-coded by both heuristics.
_SM90_SMEM_CAPACITY = 232448
_TMA_THREADS = 128


def select_mxfp8_marlin_source_launches(shape, hardware):
    """vLLM 0.30 marlin.cu, generated BF16/FE4M3/FE8M0 group_blocks=2 kernels."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import MXFP8_MARLIN_SOURCE_ALGORITHM
    b, rows, n, k = require_shape(shape, ("b", "m", "n", "k"))
    if b != 1 or hardware.hardware_id != "nvidia_h200" or k % 32:
        raise ValueError("H200 W8A16 Marlin requires a single group32 projection")
    sms = int(hardware.num_compute_units)
    result = []
    available = hardware.max_smem_per_block_bytes
    while rows:
        # The host caps each M chunk and launches the trailing short chunk separately.
        count = min(rows // 64, 128 if n <= 4096 else 16)
        m = count * 64 if count else rows
        tm = min(64, ceil_div(m, 16) * 16)
        configs = ((128, 128, 256), (64, 128, 128), (128, 64, 128)) if tm == 16 else (
            (64, 256, 256), (64, 128, 128), (128, 64, 128))

        def fits(tk, tn, limit):
            b_shared = 4 * tk * tn
            reduce_shared = tm * (tn + 8) * 2
            shared = (max(b_shared, reduce_shared, min(b_shared, reduce_shared) + 2 * tn)
                + 4 * tm * tk * 2 + 4 * (tk // 32) * tn * 2)
            return k % tk == 0 and n % tn == 0 and shared <= limit

        for tk, tn, threads in configs:
            if fits(tk, tn, available - 512):
                break
        else:
            raise NotImplementedError("no generated SM90 MXFP8 W8A16 tile fits the physical shard")
        if (n // tn) * ceil_div(m, tm) * 4 <= sms and fits(128, 64, available):
            tk, tn, threads = 128, 64, 128
        launch = LaunchConfig(algorithm=MXFP8_MARLIN_SOURCE_ALGORITHM,
            grid=(sms, 1, 1), block=(threads, 1, 1),
            tiling=TilingSpec(tile_shape={"m": 8 if m <= 8 else tm, "n": tn, "k": tk},
                pipeline_depth=4, split_k=1),
            parameters={"compulsory_traffic": 0.0, "weight_tile_rows": 0.0, "mte2_tile_bytes": 0.0,
                "aiv_mixed": 0.0, "n_major_traffic": 0.0, "split_k_partial_bytes_per_element": 0.0,
                "split_k_partial_dram_bytes_per_element": 0.0}, execution_variant="gemm")
        result.append((m, launch))
        rows -= m
    return tuple(result)


@dataclass(frozen=True)
class Fp8BlockGemmConfig:
    """One source-derived FP8 block-scaled GEMM launch (problem coordinates).

    ``tile_m``/``tile_n`` are the token/output-channel extents of one tile in
    GEMM coordinates (for swap-AB the kernel's BLOCK_N covers tokens and its
    BLOCK_M covers output channels).  ``multicast_on_a`` is the DeepGEMM
    ``kIsTMAMulticastOnA`` flag (activation multicast across the cluster).
    """

    algorithm: str
    tile_m: int
    tile_n: int
    stages: int
    cluster: int
    multicast_on_a: bool
    math_threads: int
    smem_bytes: int
    swizzle_cd: int


def _trtllm_swap_ab_smem(stages: int, k: int, block_m: int, block_n: int) -> int:
    smem_d = block_n * block_m * 2
    smem_a_per_stage = block_m * _BLOCK_K
    smem_scales_a = ceil_div(k, _BLOCK_K) * 4
    smem_b_per_stage = block_n * _BLOCK_K
    smem_scales_b = ceil_div(block_n * 4, 128) * 128
    smem_barrier = stages * 8 * 2
    return (smem_d + stages * smem_a_per_stage + stages * smem_scales_b
            + stages * smem_b_per_stage + ceil_div(smem_scales_a, 8) * 8
            + smem_barrier)


def trtllm_swap_ab_config(m: int, n: int, k: int,
                          num_sms: int) -> Fp8BlockGemmConfig:
    """``get_best_gemm_config(N, M, K, 1, num_sms, false, swap_ab=true)``."""
    shape_m, shape_n = n, m
    best_m, best_n = trtllm_grouped_tile(shape_m, shape_n, 1, num_sms)
    candidates = (6, 5, 4) if 128 % best_n else (8, 7, 6, 5, 4)
    stages = smem = None
    for candidate in candidates:
        size = _trtllm_swap_ab_smem(candidate, k, best_m, best_n)
        if size <= _SM90_SMEM_CAPACITY:
            stages, smem = candidate, size
            break
    if stages is None:
        raise ValueError(
            f"TRT-LLM swap-AB FP8 GEMM has no legal stage count for K={k}")
    multicast = trtllm_activation_multicast(m, n, best_m, 1, num_sms)
    return Fp8BlockGemmConfig(
        algorithm=TRTLLM_SWAP_AB_ALGORITHM,
        tile_m=best_n, tile_n=best_m, stages=stages, cluster=multicast,
        multicast_on_a=False,
        math_threads=(best_m // 64) * 128, smem_bytes=smem,
        swizzle_cd=0)


def _swizzle_mode(block_bytes: int) -> int:
    for mode in (128, 64, 32, 16):
        if block_bytes % mode == 0:
            return mode
    raise AssertionError("DeepGEMM swizzle mode is unreachable")


def _align(value: int, alignment: int) -> int:
    return ceil_div(value, alignment) * alignment


def _deepgemm_pipeline(block_m, block_n, *, scales_per_stage, extra_scales):
    # SM90ArchSpec::get_pipeline_config. FP8 K128 and BF16 K64 both
    # load a 128-byte row per operand and reserve one BF16 output tile.
    extra = _align(block_m * block_n * 2, 1024) + 16 * 8 * 2 + extra_scales
    per_stage = (block_m + block_n) * 128 + scales_per_stage
    stages = min((_SM90_SMEM_CAPACITY - extra) // per_stage, 16)
    return extra + stages * per_stage, stages


def _deepgemm_1d2d_pipeline(k: int, block_m: int, block_n: int):
    smem_sfa_per_stage = _align(block_m * 4, 128)
    use_uniform_sfb = 1 if _BLOCK_K % block_n == 0 else 2
    smem_extra_sfb = _align(ceil_div(k, _BLOCK_K) * 4 * use_uniform_sfb, 8)
    return _deepgemm_pipeline(block_m, block_n, scales_per_stage=smem_sfa_per_stage,
                              extra_scales=smem_extra_sfb)


def deepgemm_1d2d_config(m: int, n: int, k: int,
                         num_sms: int) -> Fp8BlockGemmConfig:
    """``get_best_config<SM90ArchSpec>`` for a Normal K-major 1D2D GEMM."""

    block_m_candidates = [64, 128]
    if m <= 16:
        block_m_candidates.append(16)
    if m <= 32:
        block_m_candidates.append(32)
    block_m_candidates.append(256)  # BF16 output supports 256
    block_n_candidates = list(range(16, 193, 16))
    candidates = []
    for cluster_m in (1, 2):
        for cluster_n in (1, 2):
            if cluster_m * cluster_n > 2:
                continue
            if num_sms % (cluster_m * cluster_n):
                continue
            for block_m in block_m_candidates:
                for block_n in block_n_candidates:
                    if (block_n > _BLOCK_K
                            and block_n % (block_n - _BLOCK_K) != 0
                            and _BLOCK_K % (block_n - _BLOCK_K) != 0):
                        continue
                    if block_m > 128 and block_n > 128:
                        continue
                    # K-major FP8 A/B swizzle is 128 B for every candidate.
                    _, stages = _deepgemm_1d2d_pipeline(k, block_m, block_n)
                    if stages < 3 or (
                            block_m * block_n < 128 * 192 and stages < 4):
                        continue
                    candidates.append((block_m, block_n, cluster_m, cluster_n))
    if not candidates:
        raise ValueError("DeepGEMM SM90 1D2D has no layout candidate")

    l2_bandwidth_per_cycle = int(min(64.0 * num_sms, 8e6 / 1.3e3))
    l1_bandwidth_per_cycle = 128 * num_sms

    def num_cycles(layout):
        block_m, block_n, cluster_m, cluster_n = layout
        num_blocks = ceil_div(m, block_m) * ceil_div(n, block_n)
        num_waves = ceil_div(num_blocks, num_sms)
        bytes_l2_ab = k * (block_m // cluster_n + block_n // cluster_m)
        bytes_l1_ab = k * (block_m + block_n)
        bytes_l1_tc = k * (max(64, block_m) + block_n) + block_m * block_n * 2
        bytes_cd = block_m * block_n * 2
        l2_cycles = ((bytes_l2_ab + bytes_cd) * num_blocks
                     // l2_bandwidth_per_cycle)
        l1_cycles = ((bytes_l1_ab + bytes_l1_tc + bytes_cd) * num_blocks
                     // l1_bandwidth_per_cycle)
        # C++: int64 / float, float wave efficiency, truncated to int64.
        efficiency = np.float32(num_blocks) / np.float32(num_waves * num_sms)
        cycles = int(np.float32(max(l1_cycles, l2_cycles)) / efficiency)
        if cluster_m * cluster_n > 1 and num_waves <= 1:
            return np.iinfo(np.int64).max
        return cycles

    best = candidates[0]
    best_cycles = num_cycles(best)
    for layout in candidates[1:]:
        cycles = num_cycles(layout)
        if cycles < best_cycles:
            best, best_cycles = layout, cycles
    block_m, block_n, cluster_m, cluster_n = best
    smem, stages = _deepgemm_1d2d_pipeline(k, block_m, block_n)
    return Fp8BlockGemmConfig(
        algorithm=DEEPGEMM_1D2D_ALGORITHM,
        tile_m=block_m, tile_n=block_n, stages=stages,
        cluster=cluster_m * cluster_n, multicast_on_a=cluster_n > 1,
        math_threads=128 if block_m <= 64 else 256,
        smem_bytes=smem, swizzle_cd=_swizzle_mode(block_n * 2))


def select_block_fp8_gemm_config(
        m: int, n: int, k: int, num_sms: int) -> Fp8BlockGemmConfig:
    """Return the vLLM 0.24 kernel configuration for one block-FP8 linear."""

    if n % _N_MULTIPLE or k % _K_MULTIPLE:
        raise NotImplementedError(
            "vLLM 0.24 FlashInfer/DeepGEMM block-FP8 linear requires "
            f"N % {_N_MULTIPLE} == 0 and K % {_K_MULTIPLE} == 0, got "
            f"N={n}, K={k}")
    if m < _SWAP_AB_M_THRESHOLD:
        return trtllm_swap_ab_config(m, n, k, num_sms)
    return deepgemm_1d2d_config(m, n, k, num_sms)


def owns_select_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> bool:
    """Own block-FP8 linears and ordinary injected dense observations."""

    if "bf16_gemm_model" in attributes:
        return True
    if "weight_quantization" not in attributes:
        return (variant in ("gemm", "gemv")
                and launch_strategy(attributes) == "observed")
    if attributes["weight_quantization"] not in (
            BLOCK_FP8_WEIGHT_QUANTIZATION, "mxfp8_e4m3_group32_ue8m0"):
        raise ValueError(
            "unsupported weight_quantization "
            f"{attributes['weight_quantization']!r}")
    return True


def _require_block_fp8_output_storage(attributes):
    if ("output_dtype" in attributes
            and attributes["output_dtype"] not in (None, "bf16")):
        raise ValueError("known packed block-FP8 GEMM launch requires BF16 output storage")


def _require_real_fp16_runtime(shape, dtype, variant, attributes, hardware):
    # KernelSpec already checks hardware_id before its no-HWSpec geometry
    # replay. The exact source profile, dtype and shape checks below still
    # apply; None does not choose another device or relax program scope.
    if hardware is not None:
        if hardware.hardware_id != "nvidia_h200":
            raise ValueError("real FP16 GemmEx geometry requires H200 HWSpec")
        if hardware.num_compute_units != 132:
            raise NotImplementedError("real FP16 GemmEx binds the 132-SM H200")
    require_dtype(dtype, ("fp16",))
    require_variant(variant, ("gemm", "gemv"), "real FP16 single-kernel GemmEx")
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    if variant == "gemv" and m != 1:
        raise ValueError("real FP16 gemv requires one logical input row")
    required = {"model_execution_version", "source_gemm_runtime", "launch_strategy"}
    if not required.issubset(attributes):
        raise ValueError("real FP16 GemmEx requires explicit source_launch_inputs runtime facts")
    if (attributes["model_execution_version"] != "vllm_0_30_0"
            or attributes["source_gemm_runtime"] != "vllm_0_30_torch_2_13_cu130_cublas13_1_1_fp16_unquantized"
            or attributes["launch_strategy"] != "observed"
            or "weight_quantization" in attributes):
        raise NotImplementedError("real FP16 GemmEx source/runtime identity is not bound")
    return b, m, n, k


def select_real_fp16_single_gemm_launch(shape, dtype, variant, attributes, hardware):
    """Observed GemmEx13.1.1 -> LtHSH geometry, nominal-math partial only.

    The explicit source runtime marker binds the ordinary unquantized
    FP16 F.linear caller and its contiguous MK/NK -> MN public interface.
    It is prebound by the consumer, never guessed from the environment.
    Internal CTA/K mapping and workspace meaning remain unobserved.
    """
    b, m, n, k = _require_real_fp16_runtime(shape, dtype, variant, attributes, hardware)
    if b == 1 and k == 5120 and n == 51200 and m in (1, 4):
        grid, cluster, dynamic = (4, 25, 1), (4, 1, 1), 216220
    elif (b, m, n, k) == (1, 1, 151936, 5120):
        grid, cluster, dynamic = (2, 66, 1), (2, 1, 1), 217268
    else:
        raise NotImplementedError("real FP16 GemmEx single-call geometry is unobserved or external-reducer semantics are unbound")
    parameters = dict.fromkeys(("compulsory_traffic", "weight_tile_rows", "mte2_tile_bytes", "aiv_mixed",
        "n_major_traffic", "split_k_partial_bytes_per_element", "split_k_partial_dram_bytes_per_element"), 0.0)
    parameters.update(registers_per_thread=168.0, dynamic_shared_bytes=float(dynamic))
    return LaunchConfig("h200_vllm030_torch213_fp16_observed_gemm", grid, (384, 1, 1),
        cluster=cluster, parameters=parameters, execution_variant="gemm")


def select_real_fp16_external_gemm_launch(shape, dtype, variant, attributes, hardware, *, reducer=False):
    """Six exact observed launches with an explicit aggregate reduction model.

    Configured 2/5/10 FP32 contributors are a lightweight model assumption
    (the selected API configuration requests these split counts, compute32F), not an observation of
    effective K partitions, buffer layout or binary instructions. Consumers
    must label the estimate partial and retain both physical launches.
    """
    b, m, n, k = _require_real_fp16_runtime(shape, dtype, variant, attributes, hardware)
    if b != 1 or m not in (1, 4):
        raise NotImplementedError("real FP16 external aggregate shape is unobserved")
    if (n, k) == (10240, 5120):
        main_grid, dynamic, reducer_grid, modeled_splits = (4, 28, 1), 221444, (320, 1, 1), 2
    elif (n, k) == (5120, 8192):
        main_grid, dynamic, reducer_grid, modeled_splits = (4, 25, 1), 219348, (160, 1, 1), 5
    elif (n, k) == (5120, 25600):
        main_grid, dynamic, reducer_grid, modeled_splits = (4, 30, 1), 216204, (160, 1, 1), 10
    else:
        raise NotImplementedError("real FP16 external aggregate shape is unobserved")
    model = {"modeled_split_k": float(modeled_splits), "modeled_partial_bytes_per_element": 4.0,
             "split_k_count_observed": 0.0}
    if reducer:
        return LaunchConfig("h200_vllm030_torch213_fp16_external_aggregate_reduce",
            reducer_grid, (32, 16, 1), parameters={**model, "registers_per_thread": 32.0},
            execution_variant="gemm_reduce")
    parameters = dict.fromkeys(("compulsory_traffic", "weight_tile_rows", "mte2_tile_bytes", "aiv_mixed",
        "n_major_traffic", "split_k_partial_bytes_per_element", "split_k_partial_dram_bytes_per_element"), 0.0)
    parameters.update(model, registers_per_thread=168.0, dynamic_shared_bytes=float(dynamic))
    return LaunchConfig("h200_vllm030_torch213_fp16_external_aggregate_gemm", main_grid, (384, 1, 1),
        cluster=(4, 1, 1), parameters=parameters, execution_variant="gemm")


def select_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig:
    """Select an observed dense launch or the vLLM 0.24 block-FP8 launch.

    Outside ``owns_select_gemm_launch`` this selector has no rule and fails.
    """

    if "compiled_mm_out_runtime" in attributes or "source_compiled_mm_mode" in attributes:
        return select_compiled_mm_out_launch(shape, dtype, variant, attributes, hardware)
    if (variant == "gemm" and dtype in ("bf16", "fp16") and "bf16_gemm_model" not in attributes
            and ("launch_strategy" not in attributes or launch_strategy(attributes) == "heuristic")
            and set(attributes) <= {"launch_strategy", "weight_dtype", "weight_group_size", "has_bias",
                                    "trans_a", "trans_b", "epilogue", "a_layout", "b_layout", "c_layout"}
            and all(name not in attributes or attributes[name] == value
                    for name, value in (("weight_dtype", dtype), ("weight_group_size", 0),
                        ("has_bias", False), ("trans_a", False), ("trans_b", True), ("epilogue", "none"),
                        ("a_layout", "row_major"), ("b_layout", "row_major"), ("c_layout", "row_major")))):
        b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
        # Ordinary GEMM shares one B operand across all activation rows.
        # Only batched_gemm has an independent batch grid axis.
        return _analytical_dense_launch(1, b * m, n, k, variant, hardware=hardware, dtype=dtype)
    if "bf16_gemm_model" in attributes:
        if (attributes["bf16_gemm_model"] != "tiled_reference"
                or launch_strategy(attributes) != "heuristic"
                or dtype != "bf16" or variant not in ("gemm", "gemv", "batched_gemm")
                or attributes["weight_dtype"] != "bf16"
                or attributes["weight_group_size"] != 0
                or attributes["has_bias"] is not False
                or "weight_quantization" in attributes
                or ("output_dtype" in attributes and attributes["output_dtype"] not in (None, "bf16", "fp32"))):
            raise ValueError("tiled BF16 reference requires an analytical unbiased BF16 projection")
        b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
        if "output_dtype" in attributes and attributes["output_dtype"] == "fp32":
            if b != 1 or variant != "gemm" or "trans_b" not in attributes or attributes["trans_b"] is not True:
                raise ValueError("mixed reference requires a single BF16 GEMM with stored [N,K] weight")
            if "gate_linear_source" in attributes:
                if attributes["gate_linear_source"] != "vllm_0_30_cuda_cutedsl":
                    raise ValueError("unsupported GateLinear source")
                if m <= 16:
                    return _ll_bf16_gate_launch(m, n, k)
            return _analytical_dense_launch(b, m, n, k, variant, fp32_output=True)
        if variant == "batched_gemm":
            return select_target_gemm_launch(shape, dtype, variant, attributes, hardware)
        if b != 1:
            raise ValueError("ordinary tiled BF16 reference requires b=1")
        return _analytical_dense_launch(b, m, n, k, "gemm")
    if not owns_select_gemm_launch(
            shape, dtype, variant, attributes, hardware):
        raise ValueError(
            "H200 GEMM selector owns block-FP8 or injected ordinary linears")
    if "source_gemm_runtime" in attributes:
        if (shape["n"], shape["k"]) in ((10240, 5120), (5120, 8192), (5120, 25600)):
            return select_real_fp16_external_gemm_launch(shape, dtype, variant, attributes, hardware)
        return select_real_fp16_single_gemm_launch(shape, dtype, variant, attributes, hardware)
    if "weight_quantization" not in attributes:
        return _select_dense_observed_launch(shape, dtype, variant, attributes)
    _require_block_fp8_output_storage(attributes)
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    require_variant(variant, ("gemm",), "H200 block-FP8 GEMM")
    require_dtype(dtype, ("bf16",))
    if b != 1:
        raise ValueError("H200 block-FP8 linear is a single (b=1) GEMM")
    if hardware.max_smem_per_block_bytes < _SM90_SMEM_CAPACITY:
        raise ValueError(
            "H200 block-FP8 heuristics assume 232448 B opt-in shared memory")
    num_sms = int(hardware.num_compute_units)
    if attributes["weight_quantization"] == "mxfp8_e4m3_group32_ue8m0":
        if (n, k) != (1792, 5120) or m not in (1, 512):
            raise NotImplementedError(
                "MXFP8 Marlin is bound only to the observed K5120/N1792 M1/M512 domain")
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import MXFP8_MARLIN_ALGORITHM
        tile_m, tile_n, threads = (8, 64, 128) if m == 1 else (64, 256, 256)
        return LaunchConfig(
            algorithm=MXFP8_MARLIN_ALGORITHM,
            grid=(num_sms, 1, 1), block=(threads, 1, 1),
            tiling=TilingSpec(tile_shape={"m": tile_m, "n": tile_n, "k": 64},
                pipeline_depth=4, split_k=1),
            parameters={
                "compulsory_traffic": 0.0, "weight_tile_rows": 0.0,
                "mte2_tile_bytes": 0.0, "aiv_mixed": 0.0, "n_major_traffic": 0.0,
                "split_k_partial_bytes_per_element": 0.0,
                "split_k_partial_dram_bytes_per_element": 0.0,
            }, execution_variant="gemm")
    if "fp8_linear_runner" in attributes:
        if attributes["fp8_linear_runner"] != "sglang_deepgemm":
            raise ValueError(
                f"unknown fp8_linear_runner {attributes['fp8_linear_runner']!r}")
        # SGLang deepgemm_w8a8_block_fp8_linear_with_fallback: DeepGEMM
        # 1d2d at every M (no FlashInfer swap-AB branch).
        if n % _N_MULTIPLE or k % _K_MULTIPLE:
            raise NotImplementedError(
                "SGLang DeepGEMM block-FP8 linear requires N % 64 == 0 and "
                "K % 128 == 0 (else Triton fallback, not derived)")
        config = deepgemm_1d2d_config(m, n, k, num_sms)
    else:
        config = select_block_fp8_gemm_config(m, n, k, num_sms)
    return LaunchConfig(
        algorithm=config.algorithm,
        grid=(num_sms, 1, 1),
        block=(_TMA_THREADS + config.math_threads, 1, 1),
        cluster=(config.cluster, 1, 1),
        tiling=TilingSpec(
            tile_shape={"m": config.tile_m, "n": config.tile_n,
                        "k": _BLOCK_K},
            pipeline_depth=config.stages,
            split_k=1,
        ),
        parameters={
            **block_fp8_cluster_parameters(config),
            "compulsory_traffic": 0.0,
            "weight_tile_rows": 0.0,
            "mte2_tile_bytes": 0.0,
            "aiv_mixed": 0.0,
            "n_major_traffic": 0.0,
            "split_k_partial_bytes_per_element": 0.0,
            "split_k_partial_dram_bytes_per_element": 0.0,
        },
        execution_variant="gemm",
    )


def owns_select_target_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> bool:
    """Whether this package selects the target-model GEMM.

    The MLA absorbed projections are strided-batched GEMMs (``torch.bmm``
    over the local heads, ``vllm/model_executor/layers/attention/
    mla_attention.py`` ``forward_mqa`` / ``_v_up_proj``); the MoE router is
    owned where vLLM dispatches its dedicated DSV3 router kernel.
    """

    if variant == "batched_gemm":
        weight_dtype = attributes["weight_dtype"]
        if weight_dtype == "bf16":
            if attributes["weight_group_size"] != 0:
                raise ValueError(
                    "H200 BF16 batched GEMM requires unquantized weights")
            return True
        # DeepSeek-V4 wo_a FP8 einsum (deepseek_v4/nvidia/ops/o_proj.py).
        if weight_dtype == "fp8":
            _require_block_fp8_output_storage(attributes)
            if attributes["weight_group_size"] != 128:
                raise ValueError(
                    "H200 FP8 batched GEMM requires 128x128 block scales")
            return True
        raise ValueError(
            "H200 batched GEMM owns only BF16 and block-scaled FP8 "
            f"weights, got {weight_dtype!r}")
    if variant == "moe_router":
        return (_uses_dsv3_router_gemm(shape, attributes)
                or _observed_sglang_router_launch(shape, attributes)
                is not None)
    return False


# vLLM 0.24 ``GateLinear`` (vllm/model_executor/layers/fused_moe/router/
# gate_linear.py): tier 1 is ``ops.dsv3_router_gemm`` on Hopper when
# (hidden, experts) is an instantiated DSV3 shape, the router weight is BF16
# without bias, and the token count is at most ``_dsv3_max_batch`` (16 on
# Hopper).  Larger token counts take tier 3 (cuBLAS ``torch.mm`` with an FP32
# output), which this package does not own.
DSV3_ROUTER_SHAPES = frozenset({(7168, 256), (6144, 256), (7168, 384)})
DSV3_ROUTER_MAX_TOKENS_HOPPER = 16
# csrc/libtorch_stable/moe/dsv3_router_gemm_float_out.cu
# ``invokeRouterGemmFloatOutput``: gridDim = kNumExperts, blockDim = 128;
# each CTA reduces one expert column over the hidden dimension with SIMT FP32
# FMAs (VPT = 16 B / sizeof(bf16) = 8 elements per thread per K iteration)
# for every token of the batch, then a warp shuffle + shared-memory reduction.
DSV3_ROUTER_GEMM_ALGORITHM = "vllm_dsv3_router_gemm_float_out"
_DSV3_ROUTER_BLOCK_THREADS = 128


def _uses_dsv3_router_gemm(
        shape: Mapping[str, int], attributes: Mapping[str, object]) -> bool:
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    return ((k, n) in DSV3_ROUTER_SHAPES
            and b * m <= DSV3_ROUTER_MAX_TOKENS_HOPPER
            and attributes["weight_dtype"] == "bf16"
            and attributes["weight_group_size"] == 0)


# SGLang v0.5.19 ``MoEGate.forward`` (python/sglang/srt/models/
# deepseek_v2.py:540-563) runs the DSV3 router kernel only for <= 16 tokens
# on SM >= 90; every larger CUDA batch calls ``linear_bf16_fp32``
# (python/sglang/kernels/ops/attention/dsv4/gemm.py:144), whose default
# ``SGLANG_OPT_BF16_FP32_GEMM_ALGO="cublas"`` (srt/environ.py:1392) is
# ``torch.mm(x, W.t(), out_dtype=torch.float32)`` -- the call the H200
# grid-block-only launch selection observed.  The workload builder declares
# this runner on SGLang router nodes only, so no vLLM request can reach it.
SGLANG_ROUTER_LINEAR_RUNNER = "sglang_linear_bf16_fp32_cublas"
OBSERVED_GRID_ROUTER_ALGORITHM = "cublaslt_observed_grid:moe_router"
OBSERVED_GRID_REDUCER_ALGORITHM = "observed_gemm_aux:gemm_reduce"
# The observation's cuBLAS/CUDA revision (manifest ``software_revision``).
_OBSERVED_ROUTER_SOFTWARE_REVISION = "cuda_12.9"


@lru_cache(maxsize=1)
def _compiled_mm_out_domains() -> dict[str | tuple[str, tuple[int, ...], str], frozenset[tuple[int, int, int]]]:
    """Exact H200 mm.out calls that reproduced the existing dry-launch table."""
    root = Path(__file__).resolve().parents[4]
    scope = json.loads((root / "configs/hardware/nvidia_h200/compiled_mm.json").read_bytes())
    fields = {"hardware_id", "call", "geometry", "blas_profile", "verified_m_intervals", "keys_sha256",
              "canonical_csv_sha256", "dispatch_evidence", "dispatch_sha256", "serving_evidence", "serving_sha256",
              "piecewise_shapes_m_n_k", "piecewise_keys_sha256", "piecewise_evidence", "piecewise_sha256",
              "tp1_graph_programs", "tp1_uncaptured"}
    if (set(scope) != fields or scope["hardware_id"] != "nvidia_h200"
            or scope["call"] != "torch_2.13.0+cu129_inductor_extern_kernels.mm.out"
            or scope["geometry"] != "bf16_A[M,K]_stride(K,1)_B[K,N]_stride(1,K)_out[M,N]_stride(N,1)_offset0"):
        raise ValueError("H200 compiled mm.out call contract differs")
    if scope["blas_profile"] != {"preferred_backend": "Cublas", "cublas_workspace_bytes": 33554432,
            "cublaslt_workspace_bytes": 1048576, "bf16_reduced_precision_reduction": True,
            "CUBLAS_WORKSPACE_CONFIG": None, "CUBLASLT_WORKSPACE_SIZE": None,
            "TORCH_BLAS_PREFER_CUBLASLT_OVERRIDE": None}:
        raise ValueError("compiled mm.out requires its observed default BLAS settings")
    for source in ("dispatch", "serving", "piecewise"):
        path = Path(scope[f"{source}_evidence"])
        if path.parts[:2] != ("serving", "nvidia_h200") or ".." in path.parts or path.name != "evidence.zip":
            raise ValueError("expected a scoped H200 evidence archive")
        require_sha256(scope[f"{source}_sha256"], source)
    manifest = json.loads((root / "launch_data/nvidia_h200/gemm_launch_selection.manifest.json").read_bytes())
    if require_sha256(scope["canonical_csv_sha256"], "canonical CSV") != manifest["csv_sha256"]:
        raise ValueError("compiled mm.out verification belongs to another canonical launch table")
    def interval_keys(intervals, recorded_digest):
        if not isinstance(intervals, list) or not intervals:
            raise ValueError("expected nonempty verified mm.out physical intervals")
        keys = set()
        for interval in intervals:
            if (not isinstance(interval, dict) or set(interval) != {"first_m", "last_m", "n", "k"}
                    or any(type(v) is not int or v <= 0 for v in interval.values())
                    or interval["first_m"] > interval["last_m"]):
                raise ValueError("invalid verified mm.out physical interval")
            for m in range(interval["first_m"], interval["last_m"] + 1):
                key = (m, interval["n"], interval["k"])
                if key in keys:
                    raise ValueError("overlapping mm.out intervals")
                keys.add(key)
        digest = sha256(json.dumps(sorted(keys), separators=(",", ":")).encode()).hexdigest()
        if digest != recorded_digest:
            raise ValueError("compiled mm.out physical key domain differs from its recorded digest")
        return frozenset(keys)

    keys = interval_keys(scope["verified_m_intervals"], scope["keys_sha256"])
    # The uncaptured single-rank backbone: a separate standalone dispatch scan
    # whose rows also reproduce the formal ShareGPT prefill launches.
    uncaptured = scope["tp1_uncaptured"]
    if (not isinstance(uncaptured, dict)
            or set(uncaptured) != {"verified_m_intervals", "keys_sha256", "dispatch_evidence", "dispatch_sha256"}):
        raise ValueError("invalid uncaptured TP1 mm.out record")
    path = Path(uncaptured["dispatch_evidence"])
    if path.parts[:2] != ("serving", "nvidia_h200") or ".." in path.parts or path.name != "evidence.zip":
        raise ValueError("expected a scoped H200 evidence archive")
    require_sha256(uncaptured["dispatch_sha256"], "uncaptured TP1 dispatch")
    tp1_none = interval_keys(uncaptured["verified_m_intervals"], uncaptured["keys_sha256"])
    graph_keys = scope["piecewise_shapes_m_n_k"]
    if (not isinstance(graph_keys, list) or not graph_keys or any(
            not isinstance(key, list) or len(key) != 3 or any(type(v) is not int or v <= 0 for v in key)
            for key in graph_keys)):
        raise ValueError("invalid captured mm.out key")
    captured = frozenset(map(tuple, graph_keys))
    if (len(captured) != len(graph_keys) or sha256(json.dumps(sorted(captured), separators=(",", ":")).encode()).hexdigest()
            != scope["piecewise_keys_sha256"]):
        raise ValueError("captured mm.out physical key domain differs from its recorded digest")
    domains = {"NONE": keys, "PIECEWISE": captured, "TP1_NONE": tp1_none}
    tp1 = scope["tp1_graph_programs"]
    if set(tp1) != {"capture_sizes", "models"}:
        raise ValueError("invalid TP1 graph configuration")
    sizes = tp1["capture_sizes"]
    if (not isinstance(sizes, list) or not sizes or any(type(v) is not int or v <= 0 for v in sizes)
            or sizes != sorted(set(sizes))):
        raise ValueError("invalid TP1 CUDA graph buckets")
    models = tp1["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("expected captured TP1 model configurations")
    for model in models:
        if set(model) != {"model_config_sha256", "aot_cache_key", "evidence", "evidence_sha256", "FULL", "PIECEWISE"}:
            raise ValueError("invalid TP1 captured FFN record")
        identity = require_sha256(model["model_config_sha256"], "TP1 model configuration")
        require_sha256(model["aot_cache_key"], "captured Inductor program")
        source = Path(model["evidence"])
        if (source.parts[:2] != ("serving", "nvidia_h200") or ".." in source.parts
                or source.name != "evidence.zip"):
            raise ValueError("invalid TP1 captured FFN evidence path")
        require_sha256(model["evidence_sha256"], "TP1 CUDA graph program")
        for mode in ("FULL", "PIECEWISE"):
            domain = (identity, tuple(sizes), mode)
            if domain in domains:
                raise ValueError("duplicate TP1 captured model")
            record = model[mode]
            if set(record) != {"projections", "keys_sha256"} or not isinstance(record["projections"], list):
                raise ValueError("invalid TP1 captured FFN projections")
            shapes = set()
            for projection in record["projections"]:
                if (set(projection) != {"n", "k", "rows"}
                        or any(type(projection[key]) is not int or projection[key] <= 0 for key in ("n", "k"))):
                    raise ValueError("invalid TP1 projection")
                rows = projection["rows"]
                if (not isinstance(rows, list) or not rows or any(type(m) is not int or m not in sizes for m in rows)
                        or rows != sorted(set(rows))):
                    raise ValueError("invalid TP1 projection buckets")
                keys = {(m, projection["n"], projection["k"]) for m in rows}
                if shapes.intersection(keys):
                    raise ValueError("duplicate TP1 projection shape")
                shapes.update(keys)
            digest = sha256(json.dumps(sorted(shapes), separators=(",", ":")).encode()).hexdigest()
            if digest != record["keys_sha256"]:
                raise ValueError("TP1 graph projection keys differ from their recorded digest")
            domains[domain] = frozenset(shapes)
    return domains


def _compiled_mm_out_observed(shape, dtype, variant, attributes, hardware):
    """Qualify an actual Inductor call before consulting any launch observation."""
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    abi = {"compiled_mm_out_runtime": "torch_2.13.0+cu129", "model_source_profile": "cuda_eager_inplace",
           "source_model_execution_version": "vllm_0_30_0", "vllm_model_runner": "v2",
           "a_layout": "row_major", "b_layout": "row_major", "c_layout": "row_major",
           "trans_a": False, "trans_b": True, "epilogue": "none", "has_bias": False,
           "weight_dtype": "bf16", "weight_group_size": 0, "source_compiled_mm_packed_k": k}
    if (hardware is None or hardware.hardware_id != "nvidia_h200" or hardware.is_specification_projection
            or b != 1 or dtype != "bf16" or variant != "gemm"
            or any(name not in attributes or type(attributes[name]) is not type(value)
                   or attributes[name] != value for name, value in abi.items())
            or {"weight_quantization", "source_gemm_runtime"}.intersection(attributes)
            or "output_dtype" in attributes and attributes["output_dtype"] not in (None, "bf16")
            or "beta" in attributes and (type(attributes["beta"]) not in (int, float) or attributes["beta"] != 0)):
        raise ValueError("H200 compiled mm.out requires the V2 Torch 2.13 packed BF16 projection ABI")
    fields = {"source_compiled_mm_mode", "source_compiled_mm_mixed", "source_compiled_mm_role",
              "source_compiled_mm_tp", "source_compiled_mm_model_sha256", "source_compiled_mm_capture_sizes",
              "source_compiled_mm_decode_len", "source_compiled_mm_eager_ops", "launch_strategy"}
    if not fields.issubset(attributes):
        raise ValueError(f"compiled mm.out missing source facts: {sorted(fields.difference(attributes))}")
    mode = attributes["source_compiled_mm_mode"]
    mixed = attributes["source_compiled_mm_mixed"]
    role = attributes["source_compiled_mm_role"]
    tp = attributes["source_compiled_mm_tp"]
    identity = require_sha256(attributes["source_compiled_mm_model_sha256"], "compiled mm.out model")
    sizes = attributes["source_compiled_mm_capture_sizes"]
    decode = attributes["source_compiled_mm_decode_len"]
    eager = attributes["source_compiled_mm_eager_ops"]
    if (mode not in ("NONE", "FULL", "PIECEWISE") or type(mixed) is not bool
            or type(tp) is not int or tp < 1 or type(decode) is not int or decode < 1
            or type(sizes) is not tuple or not sizes or any(type(v) is not int or v <= 0 for v in sizes)
            or sizes != tuple(sorted(set(sizes))) or mode != "NONE" and m not in sizes
            or type(eager) is not tuple or not eager or any(type(v) is not str or not v for v in eager)
            or len(set(eager)) != len(eager)
            or "graph_runtime_mode" in attributes and attributes["graph_runtime_mode"] != mode
            or "graph_model_input_tokens" in attributes and attributes["graph_model_input_tokens"] != m):
        raise ValueError("compiled mm.out requires the current graph mode and physical capture rows")
    policy = launch_strategy(attributes)
    if (policy == "heuristic" and "bf16_gemm_model" not in attributes
            or "bf16_gemm_model" in attributes and attributes["bf16_gemm_model"] != "tiled_reference"):
        raise ValueError("compiled mm.out requires the explicitly declared BF16 tiled reference")
    if tp not in (1, 2) or (role not in ("gate-up", "down")
            and not (tp == 1 and mode == "NONE" and role in ("qkv", "o-proj"))):
        raise NotImplementedError(f"H200 compiled mm.out has no source for TP{tp} {mode} {role}")
    # TP1 graph programs are pinned to both the model and the complete
    # capture plan. The dynamic dispatch scans have independent evidence.
    domain = None
    if tp == 1:
        if mode == "NONE":
            domain = "TP1_NONE"
        elif decode == 1 and set(eager) == {"flash_attn", "kv_update"}:
            domain = (identity, sizes, mode)
    elif mixed and mode in ("NONE", "PIECEWISE"):
        domain = mode
    if domain is not None:
        domains = _compiled_mm_out_domains()
        if domain in domains and (m, n, k) in domains[domain]:
            return True
    if policy == "observed":
        raise NotImplementedError(f"unverified H200 compiled mm.out TP{tp} {mode} {role} at {(m, n, k)}")
    return False


def select_compiled_mm_out_launch(shape, dtype, variant, attributes, hardware, *, reducer=False):
    """Use the same verified call for the main and any separate FP32 reduction."""
    if _compiled_mm_out_observed(shape, dtype, variant, attributes, hardware):
        if reducer:
            return _dense_observed_reducer(shape, dtype, variant, attributes)
        return _select_dense_observed_launch(shape, dtype, variant, attributes)
    # The declared mixed profile explicitly uses a single tiled main outside
    # the verified domain. A strictly observed request already failed above.
    return None if reducer else _analytical_dense_launch(1, shape["m"], shape["n"], shape["k"], variant)


@lru_cache(maxsize=1)
def _observed_launch_lut():
    return load_gemm_launch_selection(
        "nvidia_h200", software_revision=_OBSERVED_ROUTER_SOFTWARE_REVISION)


H200_DENSE_OBSERVED_ALGORITHM = "h200_cublaslt129_injected_gemm"


def _h200_v6_beta_text(beta) -> str:
    """Project one schema-normalized beta onto its v6 typed-key text.

    The producer stores an omitted beta as "" and the capture runner
    normalizes numeric 0 to ""; only those spellings are the ordinary
    identity.  Integer-valued betas project through ``str(int)`` so the
    typed key stores a canonical decimal (``1``, never ``1.0``).  A
    non-zero, non-integer, or non-numeric beta is a distinct typed fact
    and must not alias the beta=0 row.
    """

    if beta is None or beta == "" or beta == "0" or beta == 0:
        return ""
    if isinstance(beta, bool):
        # The KernelSpec boundary rejects bool; a direct selector caller
        # that bypassed the boundary must not silently treat False as the
        # ordinary identity (False == 0 in Python).
        raise ValueError("H200 v6 typed beta must not be bool")
    if isinstance(beta, int):
        return str(beta)
    if isinstance(beta, float):
        if not math.isfinite(beta) or beta < 0:
            raise ValueError(
                "H200 v6 typed beta must be a non-negative finite number")
        if beta.is_integer():
            return str(int(beta))
        return format(beta, "g")
    # A string that survived the boundary (e.g. a direct caller passing a
    # decimal string) parses through the same canonical-decimal rule.
    try:
        value = float(beta)
    except (TypeError, ValueError):
        raise ValueError(
            f"H200 v6 typed beta is not a non-negative finite number: "
            f"{beta!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            "H200 v6 typed beta must be a non-negative finite number")
    if value.is_integer():
        return str(int(value))
    return format(value, "g")


def _h200_v6_output_dtype_text(out_dtype, dtype_name: str) -> str:
    """Project one schema-normalized output_dtype onto its v6 typed-key text.

    None or "" is the homogeneous-output ordinary identity.  An explicit
    output_dtype equal to the input dtype is the same homogeneous fact and
    projects to "" so a typed row cannot be requested under two spellings.
    """

    if out_dtype is None or out_dtype == "":
        return ""
    out_text = str(out_dtype)
    if out_text == dtype_name:
        return ""
    return out_text


def _h200_v6_key_suffix_from_public(shape, attributes, dtype_name) -> tuple:
    """Project the canonical public KernelSpec GEMM fields onto the v6 suffix.

    The public contract reuses the existing KernelSpec fields: ``shape.b``
    for batch count, the three ``*_batch_stride_elements`` attributes for
    strided calls, ``output_dtype`` for mixed-output, and a schema-defined
    ``beta`` attribute whose ordinary value is 0.  No parallel public
    ``batch`` or ``strides`` payload is introduced.  The private v6 suffix
    is formed from these canonical fields; unknown keys fail closed at the
    attribute layer, not here.

    ``beta`` and ``output_dtype`` are schema-normalized at the KernelSpec
    boundary: an absent ``beta`` means the ordinary value 0 and an absent
    ``output_dtype`` means the homogeneous output.  The projection encodes
    that schema contract directly (the boundary is the single source of
    truth for the default) so a direct selector caller that bypassed the
    boundary still resolves to the ordinary identity rather than being
    rejected mid-projection.  ``dtype_name`` is the canonical input dtype
    so an explicit output_dtype equal to the input dtype projects to the
    homogeneous ("") suffix.
    """
    if "beta" in attributes:
        beta = attributes["beta"]
    else:
        beta = 0
    beta_text = _h200_v6_beta_text(beta)
    if "output_dtype" in attributes:
        out_dtype = attributes["output_dtype"]
    else:
        out_dtype = None
    out_dtype_text = _h200_v6_output_dtype_text(out_dtype, dtype_name)
    batch_value = int(shape["b"])
    if batch_value > 1:
        stride_a = attributes["a_batch_stride_elements"]
        stride_b = attributes["b_batch_stride_elements"]
        stride_c = attributes["c_batch_stride_elements"]
        stride_values = (int(stride_a), int(stride_b), int(stride_c))
    else:
        stride_values = (None, None, None)
    return (beta_text, out_dtype_text, batch_value, *stride_values)


def _dense_observed_row(shape, dtype, variant, attributes):
    dtype_name = require_dtype(dtype, ("bf16", "fp16"))
    key = gemm_launch_selection_key(shape, dtype_name, variant, attributes)
    # Typed-call rows must not silently alias an ordinary v5 row: a typed
    # identity (beta/output dtype/batch/strides) requires an exact v6 row;
    # a missing typed row is an explicit observability gap.  Ordinary calls
    # keep the published 13-field key.
    lut = _observed_launch_lut()
    # A typed fact is any non-ordinary value of the canonical public fields:
    # beta (ordinary 0), output_dtype (ordinary None), or a batched call
    # (shape.b > 1).  Ordinary calls carry beta=0, output_dtype=None, b=1.
    # The membership test encodes the schema contract directly: the
    # KernelSpec boundary always populates these fields, and a direct
    # selector caller that omitted them resolves to the schema default
    # (beta 0, output_dtype None) rather than inventing a parallel source.
    if "beta" in attributes:
        beta = attributes["beta"]
    else:
        beta = 0
    if "output_dtype" in attributes:
        out_dtype = attributes["output_dtype"]
    else:
        out_dtype = None
    batch = int(shape["b"])
    beta_is_typed = (_h200_v6_beta_text(beta) != "")
    out_dtype_is_typed = (
        _h200_v6_output_dtype_text(out_dtype, dtype_name) != "")
    typed_requested = beta_is_typed or out_dtype_is_typed or batch > 1
    if typed_requested:
        # A typed request must fully characterize its typed identity: a
        # non-ordinary beta must state its output_dtype (None means the
        # caller did not state it, not the homogeneous identity), and a
        # batched call must state its strides.  An output_dtype-only
        # request is complete because None already means homogeneous
        # output per the schema boundary; an output_dtype equal to the
        # input dtype is likewise the homogeneous fact and completes a
        # beta-only request.
        missing_typed = []
        if batch > 1:
            for name in ("a_batch_stride_elements",
                         "b_batch_stride_elements",
                         "c_batch_stride_elements"):
                if name not in attributes or attributes[name] is None:
                    missing_typed.append(name)
        if missing_typed:
            raise NotImplementedError(
                f"partial typed identity without full v6 typed key fields: "
                f"{missing_typed}")
        # The typed request is fully characterised; form the v6 suffix.
        suffix = _h200_v6_key_suffix_from_public(shape, attributes, dtype_name)
        typed_key = (*key, *suffix)
        if typed_key in lut:
            return _require_tiled_grid(lut[typed_key], typed_key)
        # Every typed fact is ordinary (beta 0, output dtype None,
        # batch 1, strides None) but the caller explicitly supplied them;
        # fall through to the ordinary alias below rather than treating this
        # as a typed miss.
        if suffix == ("", "", 1, None, None, None):
            ordinary_key = key
            if ordinary_key not in lut:
                ordinary_key = typed_key
            if ordinary_key in lut:
                return _require_tiled_grid(lut[ordinary_key], ordinary_key)
        raise NotImplementedError(
            f"uncharacterized NVIDIA H200 typed GEMM launch key "
            f"(beta={suffix[0]!r}, output_dtype={suffix[1]!r}, "
            f"batch={suffix[2]}, strides={suffix[3:]}) "
            f"for typed request {typed_key}")
    # A v6 LUT keys every ordinary call by its 19-field typed identity
    # (beta "", output dtype "", batch 1, strides null); the plain
    # 13-field request matches that alias when its typed facts are all
    # ordinary.  The M=1 output-head call is labelled "gemv" by the
    # serving stack but captured under the "gemm" variant because
    # cuBLASLt receives the same physical GEMM descriptor; the selector
    # resolves the alias only when the physical shape (b=1, m=1) and
    # all other key fields are identical.
    gemm_key = key
    if variant == "gemv" and int(shape["m"]) == 1 and batch == 1:
        gemm_key = (dtype_name, "gemm", *key[2:])
    for lookup_key in (key, gemm_key, (*key, "", "", 1, None, None, None),
                       (*gemm_key, "", "", 1, None, None, None)):
        if lookup_key in lut:
            return _require_tiled_grid(lut[lookup_key], lookup_key)
    raise NotImplementedError(f"uncharacterized NVIDIA H200 GEMM launch key {key}")


def _require_tiled_grid(row, key):
    if row.observed_grid is None:
        raise NotImplementedError("H200 dense GEMM requires an observed launch row")
    return row


def select_legacy_bf16_external_aggregate_launch(shape, dtype, variant, attributes, hardware, *, reducer=False):
    """Replay the CUDA 12.9 launch with its configured FP32 split count."""
    if hardware is not None:
        if hardware.hardware_id != "nvidia_h200" or hardware.num_compute_units != 132:
            raise ValueError("legacy BF16 aggregate requires the132-SM H200 source profile")
    require_dtype(dtype, ("bf16",))
    require_variant(variant, ("gemm", "gemv"), "legacy BF16 aggregate")
    if "weight_quantization" in attributes or "source_gemm_runtime" in attributes:
        raise ValueError("legacy BF16 aggregate cannot borrow a quantized or Torch13 runtime")
    if attributes["launch_strategy"] != "observed":
        raise NotImplementedError("legacy BF16 aggregate requires the published injected source")
    row = _dense_observed_row(shape, dtype, variant, attributes)
    model = _legacy_bf16_external_aggregate_parameters(shape, dtype, attributes, row)
    if model is None:
        raise NotImplementedError("legacy BF16 aggregate is confined to released published source shapes")
    if reducer:
        return select_gemm_reducer_launch(shape, dtype, variant, attributes, hardware)
    return _select_dense_observed_launch(shape, dtype, variant, attributes)




def _legacy_bf16_external_aggregate_parameters(shape, dtype, attributes, row):
    """Configured split count as an explicit lightweight model, not K mapping."""
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    if dtype != "bf16" or b != 1:
        return None
    if "beta" in attributes and attributes["beta"] not in (None, "", "0", 0):
        return None
    if "output_dtype" in attributes and attributes["output_dtype"] not in (None, "bf16"):
        return None
    if row.observed_grid is not None and row.observed_grid.observability == "tiled_grid":
        if row.reduction != "fp32_external":
            return None
        # The rank-zero cuBLASLt algorithm specifies the number of splits.
        # The captured main and reducer identify FP32 partials, but their
        # active K intervals and buffer strides are absent from the trace.
        if (type(row.split_k) is not int or row.split_k <= 1 or row.observed_grid.partial_dtype != "fp32"
                or row.observed_grid.reducer_grid is None or row.observed_grid.reducer_block is None):
            raise ValueError("H200 external BF16 requires the configured splits and paired FP32 reducer")
        return {"modeled_split_k": float(row.split_k), "modeled_partial_bytes_per_element": 4.0,
                "split_k_count_observed": 0.0}
    if (m, n, k) == (12, 4608, 7168):
        modeled_splits = 3
    elif k == 7168 and n == 20480 and m in (1, 2, 4, 6, 8):
        modeled_splits = 2
    elif (m, n, k) in ((1, 2560, 4096), (1, 4096, 4096)):
        modeled_splits = 2
    elif (m, n, k) in ((1, 5120, 8192), (1, 2560, 9728), (1, 5120, 25600)):
        modeled_splits = 5
    elif (m, n, k) in ((1, 4096, 12288), (1, 4096, 14336)):
        modeled_splits = 3
    else:
        return None
    if (row.reduction != "fp32_external" or row.observed_grid is None
            or row.observed_grid.observability != "grid_block_only"):
        raise ValueError("legacy BF16 aggregate requires its published grid-only FP32 external row")
    return {"modeled_split_k": float(modeled_splits),
            "modeled_partial_bytes_per_element": 4.0,
            "split_k_count_observed": 0.0}


def _select_dense_observed_launch(shape, dtype, variant, attributes):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import CUDA129_EXTERNAL_BF16

    row = _dense_observed_row(shape, dtype, variant, attributes)
    observation = row.observed_grid
    partial_bytes = 4.0 if row.reduction == "fp32_external" else 0.0
    if row.reduction not in ("none", "fp32_external"):
        raise NotImplementedError("H200 dense reducer kind is unsupported")
    model = _legacy_bf16_external_aggregate_parameters(shape, dtype, attributes, row)
    if observation.observability == "tiled_grid" and model is None:
        tiling = TilingSpec(
            tile_shape={"m": row.tile_m, "n": row.tile_n, "k": row.tile_k},
            pipeline_depth=row.pipeline_depth, split_k=row.split_k)
    else:
        # Grid-only rows and aggregate split-K predictions have no bound
        # per-CTA execution schedule. The LUT retains its discrete facts.
        tiling = None
    return LaunchConfig(
        algorithm=H200_DENSE_OBSERVED_ALGORITHM if model is None else CUDA129_EXTERNAL_BF16.identity,
        grid=observation.grid, block=(observation.block_threads, 1, 1),
        tiling=tiling,
        parameters={
            "compulsory_traffic": 0.0, "weight_tile_rows": 0.0,
            "mte2_tile_bytes": 0.0, "aiv_mixed": 0.0, "n_major_traffic": 0.0,
            "split_k_partial_bytes_per_element": partial_bytes,
            "split_k_partial_dram_bytes_per_element": 0.0,
            **({} if model is None else model),
        },
        execution_variant="gemm",
    )


def _observed_sglang_router_launch(
        shape: Mapping[str, int], attributes: Mapping[str, object],
        ) -> ObservedGridLaunchSelection | None:
    """Return the observed launch of an SGLang cuBLAS router GEMM, if any.

    A request outside the observed rows keeps the projected analytical
    launch (``cublas_analytical_gemm:moe_router``), whose name states that no
    launch was observed.
    """

    if "router_linear_runner" not in attributes:
        return None
    if attributes["router_linear_runner"] != SGLANG_ROUTER_LINEAR_RUNNER:
        raise ValueError(
            "unknown router_linear_runner "
            f"{attributes['router_linear_runner']!r}")
    if _uses_dsv3_router_gemm(shape, attributes):
        return None
    if (attributes["weight_dtype"] != "bf16"
            or attributes["weight_group_size"] != 0):
        raise ValueError("SGLang cuBLAS router requires unquantized BF16")
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    key = ("bf16", "gemm", 1, b * m, n, k, "row_major", "row_major",
           "row_major", False, True, "none", False)
    lut = _observed_launch_lut()
    # The canonical v5 artifact stores router rows under the plain 13-field
    # key with output_dtype="fp32" recorded in the launch fields.  A v6
    # artifact stores them under the 19-field typed key with
    # output_dtype_key="fp32".  Try the v6 key first, then fall back to the
    # v5 13-field key so both eras remain loadable.
    v6_router_key = (*key, "", "fp32", 1, None, None, None)
    if v6_router_key in lut:
        selection = lut[v6_router_key].observed_grid
    elif key in lut:
        selection = lut[key].observed_grid
    else:
        return None
    if selection is None or selection.output_dtype != "fp32":
        raise ValueError(
            "H200 router launch row must be an FP32-output observed grid")
    return selection


def _select_observed_router_launch(
        selection: ObservedGridLaunchSelection) -> LaunchConfig:
    return LaunchConfig(
        algorithm=OBSERVED_GRID_ROUTER_ALGORITHM,
        grid=selection.grid,
        block=(selection.block_threads, 1, 1),
        # Neither the tile nor the split count is observed.
        tiling=None,
        parameters={
            "compulsory_traffic": 0.0,
            "weight_tile_rows": 0.0,
            "mte2_tile_bytes": 0.0,
            "aiv_mixed": 0.0,
            "n_major_traffic": 0.0,
            "split_k_partial_bytes_per_element": 4.0,
            "split_k_partial_dram_bytes_per_element": 0.0,
            "split_k_count_observed": 0.0,
        },
        execution_variant="moe_router",
    )


def owns_select_gemm_reducer_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> bool:
    """Own reducers for observed dense linears and SGLang routers."""

    return ((variant in ("gemm", "gemv")
             and "weight_quantization" not in attributes
             and (launch_strategy(attributes) == "observed" or "compiled_mm_out_runtime" in attributes))
            or (variant == "moe_router"
                and _observed_sglang_router_launch(shape, attributes) is not None))


def _dense_observed_reducer(shape, dtype, variant, attributes):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import CUDA129_EXTERNAL_BF16_REDUCER

    row = _dense_observed_row(shape, dtype, variant, attributes)
    if row.reduction == "none":
        return None
    observation = row.observed_grid
    if row.reduction != "fp32_external" or observation.reducer_grid is None:
        raise ValueError("H200 dense launch lost its FP32 reducer")
    model = _legacy_bf16_external_aggregate_parameters(shape, dtype, attributes, row)
    return LaunchConfig(
        algorithm=("logical_gemm_aux:gemm_reduce" if model is None
                   else CUDA129_EXTERNAL_BF16_REDUCER.identity),
        grid=(*observation.reducer_grid, 1),
        block=(*observation.reducer_block, 1),
        parameters={"split_k_partial_bytes_per_element": 4.0,
                    "split_k_partial_dram_bytes_per_element": 0.0,
                    **({} if model is None else model)},
        execution_variant="gemm_reduce")


def select_gemm_reducer_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig | None:
    """Return the observed ``cublasLt::splitKreduce_kernel`` launch."""
    if "compiled_mm_out_runtime" in attributes or "source_compiled_mm_mode" in attributes:
        return select_compiled_mm_out_launch(shape, dtype, variant, attributes, hardware, reducer=True)
    if "source_gemm_runtime" in attributes:
        if (shape["n"], shape["k"]) in ((10240, 5120), (5120, 8192), (5120, 25600)):
            return select_real_fp16_external_gemm_launch(shape, dtype, variant, attributes, hardware, reducer=True)
        select_real_fp16_single_gemm_launch(shape, dtype, variant, attributes, hardware)
        return None
    if variant in ("gemm", "gemv"):
        if launch_strategy(attributes) == "heuristic":
            return None
        return _dense_observed_reducer(shape, dtype, variant, attributes)
    selection = (
        _observed_sglang_router_launch(shape, attributes)
        if variant == "moe_router" else None)
    if selection is None:
        raise ValueError(
            "H200 reducer selector only owns observed SGLang router launches")
    return LaunchConfig(
        algorithm=OBSERVED_GRID_REDUCER_ALGORITHM,
        grid=(*selection.reducer_grid, 1),
        block=(*selection.reducer_block, 1),
        tiling=None,
        parameters={
            "split_k_partial_bytes_per_element": 4.0,
            "split_k_partial_dram_bytes_per_element": 0.0,
            "split_k_count_observed": 0.0,
        },
        execution_variant="gemm_reduce",
    )


def _select_dsv3_router_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str]) -> LaunchConfig:
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    require_dtype(dtype, ("bf16", "fp32"))
    if k % (8 * _DSV3_ROUTER_BLOCK_THREADS):
        raise ValueError("dsv3_router_gemm needs whole K iterations")
    return LaunchConfig(
        algorithm=DSV3_ROUTER_GEMM_ALGORITHM,
        grid=(n, 1, 1),
        block=(_DSV3_ROUTER_BLOCK_THREADS, 1, 1),
        tiling=None,
        parameters={
            "compulsory_traffic": 0.0,
            "weight_tile_rows": 0.0,
            "mte2_tile_bytes": 0.0,
            "aiv_mixed": 0.0,
            "n_major_traffic": 0.0,
            "split_k_partial_bytes_per_element": 0.0,
            "split_k_partial_dram_bytes_per_element": 0.0,
        },
        execution_variant="moe_router",
    )


def select_target_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig:
    """Select one strided-batched BF16 GEMM launch.

    A strided-batched GEMM is ``b`` independent problems, each with its own A
    and B operand: an output tile can never span two batch problems, so the
    launch holds the tiles of one (m, n) problem once per batch (cuBLAS puts
    the batch index on a grid axis).  The per-problem tile is the analytical
    cuBLAS tiler the projected package uses for one GEMM, applied to the
    per-batch rows ``m`` instead of the folded ``b * m``.
    """

    if not owns_select_target_gemm_launch(
            shape, dtype, variant, attributes, hardware):
        raise ValueError(
            "H200 target GEMM selector only owns strided-batched GEMMs and "
            "the vLLM DSV3 router GEMM")
    if variant == "moe_router":
        observed = _observed_sglang_router_launch(shape, attributes)
        if observed is not None:
            require_dtype(dtype, ("bf16", "fp32"))
            return _select_observed_router_launch(observed)
        return _select_dsv3_router_gemm_launch(shape, dtype)
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    require_variant(variant, ("batched_gemm",), "H200 batched GEMM")
    if launch_strategy(attributes) != "heuristic":
        raise NotImplementedError(
            f"H200 batched GEMM has no captured launch selection for {dtype} {dict(shape)}")
    if attributes["weight_dtype"] == "fp8":
        # DeepSeek-V4 wo_a einsum (deepseek_v4/nvidia/ops/o_proj.py
        # deep_gemm_fp8_o_proj, SM90 recipe (1, 128, 128)): one DeepGEMM
        # SM90 block-scaled problem per o_group, configured by the same
        # source heuristic as the dense block-FP8 linear; the activation
        # quantisation is the separate fused_inv_rope_fp8_quant kernel.
        require_dtype(dtype, ("bf16",))
        if (attributes["batch_layout"] != "einsum_bhr_hdr_bhd"
                or attributes["c_batch_stride_elements"] != n):
            raise ValueError("H200 FP8 einsum requires token-major bhr,hdr->bhd output with group stride n")
        if hardware.max_smem_per_block_bytes < _SM90_SMEM_CAPACITY:
            raise ValueError(
                "H200 FP8 einsum heuristics assume 232448 B opt-in shared "
                "memory")
        config = select_block_fp8_gemm_config(
            m, n, k, int(hardware.num_compute_units))
        return LaunchConfig(
            algorithm=DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM,
            grid=(int(hardware.num_compute_units), 1, 1),
            block=(_TMA_THREADS + config.math_threads, 1, 1),
            cluster=(config.cluster, 1, 1),
            tiling=TilingSpec(
                tile_shape={"m": config.tile_m, "n": config.tile_n,
                            "k": _BLOCK_K},
                pipeline_depth=config.stages,
                split_k=1,
            ),
            parameters={
                **block_fp8_cluster_parameters(config),
                "compulsory_traffic": 0.0,
                "weight_tile_rows": 0.0,
                "mte2_tile_bytes": 0.0,
                "aiv_mixed": 0.0,
                "n_major_traffic": 0.0,
                "split_k_partial_bytes_per_element": 0.0,
                "split_k_partial_dram_bytes_per_element": 0.0,
            },
            execution_variant="batched_gemm",
            source_program=GpuCtaRasterProgram("none", 0, False, 1),
        )
    require_dtype(dtype, ("bf16",))
    return _analytical_dense_launch(b, m, n, k, "batched_gemm")


def _analytical_bf16_launch(b, m, n, k, variant, *, fp32_output=False):
    """Reconstruct the explicitly declared BF16 reference for ABI validation."""
    return _analytical_dense_launch(b, m, n, k, variant, fp32_output=fp32_output)


def _analytical_dense_launch(b, m, n, k, variant, *, fp32_output=False, hardware=None, dtype="bf16"):
    """Frozen analytical tile program; no vendor geometry or split claim.

    Ordinary and strided-batched references share the existing static tiler.
    Every problem keeps its real rows and a separate batch grid axis.
    """
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import H200_BF16_BATCHED_TILED, H200_BF16_TILED

    implementation = H200_BF16_BATCHED_TILED if variant == "batched_gemm" else H200_BF16_TILED
    if dtype == "fp16" and not fp32_output and variant == "gemm":
        algorithm = "cublas_analytical_gemm"
    elif dtype == "bf16":
        algorithm = implementation.launch_algorithms[1 if fp32_output else 0]
    else:
        raise ValueError("unsupported dense reference precision or output")
    tile_m, tile_n, tile_k, depth = analytical_cublas_tiling(m, n, k, hardware=hardware)
    return LaunchConfig(
        algorithm=algorithm,
        grid=(ceil_div(m, tile_m) * ceil_div(n, tile_n), b, 1),
        block=(cublaslt_main_block_threads(tile_m, tile_n), 1, 1),
        tiling=TilingSpec(
            tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
            pipeline_depth=depth,
            split_k=1,
        ),
        parameters=unquantized_gemm_parameters(),
        execution_variant=variant,
        # No vendor raster map was captured: the traffic model rasters each
        # batch problem's tile grid directly.
        source_program=GpuCtaRasterProgram("none", 0, False, 1,
            dense_operand_dtype=None if fp32_output else dtype),
    )


def select_resource_gemm_launches(rows, n, k, dtype, hardware, workspace):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.resource_gemm import gpu_gemm_launches

    if dtype not in ("bf16", "fp16"):
        raise NotImplementedError("unsupported dense matrix precision on nvidia_h200")
    return gpu_gemm_launches(rows, n, k, dtype, hardware, workspace,
        vector="resource_warp_dot")


_H200_SMS = 132
_SM90_SMS_PER_GPC = 18


def _deepgemm_device_pipeline(k, tm, tn, math_threads, *, whole_k):
    """Keep the host reservation even when specializing a shorter pipeline."""
    if type(whole_k) is not bool:
        raise TypeError("whole_k must be boolean")
    shared, limit = _deepgemm_pipeline(tm, tn, scales_per_stage=0, extra_scales=0)
    # SM90ArchSpec::get_layout_candidates requires four stages for small tiles.
    minimum = 4 if tm * tn < 128 * 192 else 3
    for stages in range(limit, minimum - 1, -1):
        # sm90_bf16_gemm_impl merges K64 loads under one barrier only
        # for a single math warpgroup. The last few slots may be unused.
        merge = stages // 5 if stages >= 10 and math_threads == 128 else 1
        tk = 64 * merge
        if k % tk == 0:
            return shared, tk, stages // merge
        if not whole_k:
            raise UnboundGemmLaunch(f"SM90 DeepGEMM pricing requires complete K{tk} panels")
    raise UnboundGemmLaunch("SM90 DeepGEMM requires whole K64 atoms and a legal pipeline")


def _deepgemm_grid(rows, n, k, *, whole_k=False):
    """Normal NT on unit clusters with an independent tile proposal."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import _grid_columns, _matrix_parameters

    require_shape(dict(rows=rows, n=n, k=k), ("rows", "n", "k"))
    # Whole WGMMA rows, with the same column proposal as grid_columns.
    tm = bounded_power_of_two(rows, 64, 128)
    tn = _grid_columns(rows, n, tm, _H200_SMS)
    if n < 32 or n % 8 or max(rows, n, k) >= 2**31:
        raise UnboundGemmLaunch("SM90 DeepGEMM requires N >= 32, aligned BF16 rows and signed dimensions")
    math_threads = 128 if tm == 64 else 256
    shared, tk, slots = _deepgemm_device_pipeline(k, tm, tn, math_threads, whole_k=whole_k)
    mt, nt = ceil_div(rows, tm), ceil_div(n, tn)
    if not gemm_raster_fits(mt, nt, k // tk, 1) or mt * nt + _H200_SMS >= 2**32:
        raise UnboundGemmLaunch("SM90 DeepGEMM exceeds raster keys or uint32 persistent work indices")
    # Scheduler::get_swizzled_block_idx groups M when multicast-on-A
    # is false. The source visits 8 first and keeps it on equal usage.
    group = min((8, 16), key=lambda size: size * tm + ceil_div(_H200_SMS, size) * tn)
    raster = GpuCtaRasterProgram("cluster_m_group", 0, False, 1, group,
                                 dense_operand_dtype="bf16", cluster_x_axis="m")
    parameters = _matrix_parameters(1)
    parameters.update(operand_transport_tma=1, cluster_output_m_tiles=1, cluster_output_n_tiles=1,
                      tensor_instruction_m=64, tensor_instruction_n=tn, tensor_instruction_k=16)
    launch = LaunchConfig(SM90_DEEPGEMM_BF16, (_H200_SMS, 1, 1), (_TMA_THREADS + math_threads, 1, 1),
        tiling=TilingSpec(tile_shape=dict(m=tm, n=tn, k=tk), pipeline_depth=slots, split_k=1),
        cluster=(1, 1, 1), parameters=parameters, execution_variant="gemm", source_program=raster)
    return launch, shared


def validate_deepgemm_grid(shape, launch):
    # The constrained maximum equals the original maximum on its entire
    # supported domain. Both strategies therefore share one physical check.
    expected, _ = _deepgemm_grid(shape["b"] * shape["m"], shape["n"], shape["k"], whole_k=True)
    if launch != expected:
        raise ValueError("SM90 DeepGEMM requires the declared grid, merged K loop and M bands")


def deepgemm_grid_candidates(rows, n, k, dtype, hardware, workspace, *, whole_k=False):
    """One persistent grid, no external workspace, split or multicast."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import warp_registers

    require_non_negative_integer(dict(workspace=workspace), "workspace")
    if (dtype != "bf16" or hardware.hardware_id != "nvidia_h200"
            or hardware.num_compute_units != _H200_SMS or hardware.parallel_width != 32):
        raise NotImplementedError("DeepGEMM grid requires BF16 on a 132-SM H200")
    try:
        launch, shared = _deepgemm_grid(rows, n, k, whole_k=whole_k)
    except UnboundGemmLaunch as error:
        raise NotImplementedError(str(error)) from error
    # CUDA 13.0.88 sm_90a, dynamic dimensions, four column widths at
    # each height plus three shorter pipelines. All use 1024 static bytes and no stack.
    threads = launch.block_size
    registers = warp_registers(hardware, 32 * (248 if threads == 256 else 168))
    if (shared > hardware.max_smem_per_block_bytes or shared + 1024 > hardware.max_smem_per_unit_bytes
            or registers * (threads // 32) > hardware.max_regs_per_unit
            or threads > hardware.max_threads_per_unit or threads // 32 > hardware.max_warps_per_unit
            or hardware.max_blocks_per_unit < 1
            or 2 * (rows * (k + n) + n * k) > hardware.resource_by_role("dram").size_bytes):
        raise NotImplementedError("DeepGEMM grid exceeds H200 execution or storage capacity")
    yield (launch,)


def _sm90_cluster_raster(rows, n, dtype, x, y, cx, cy, *, row_major=False, rasters=None):
    # CUTLASS 4.5.0 PersistentTileSchedulerSm90, max_swizzle_size=1.
    # Compare padded CTA counts. Physical Y wins a tie in either layout.
    extent_x, extent_y = (rows, n) if row_major else (n, rows)
    clusters_x, clusters_y = ceil_div(extent_x, x * cx), ceil_div(extent_y, y * cy)
    along_y = clusters_y * cy <= clusters_x * cx
    along_m = along_y != row_major
    group = clusters_y if along_y else clusters_x
    key = along_m, group, dtype, row_major
    if rasters is not None and key in rasters:
        return rasters[key]
    raster = GpuCtaRasterProgram("cluster_m_group" if along_m else "cluster_n_group",
        0, False, 1, group, dense_operand_dtype=dtype, cluster_x_axis="m" if row_major else "n")
    if rasters is not None:
        rasters[key] = raster
    return raster


def _sm90_warpgroup_registers(hardware, *, heavy):
    """CUTLASS SM90 setmaxnreg for one load and two math warpgroups."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import warp_registers

    load, math = (24, 240) if heavy else (40, 232)
    return 4 * warp_registers(hardware, load * 32) + 8 * warp_registers(hardware, math * 32)


def _sm90_cooperative_tiles(rows, n, dtype, hardware):
    """CUTLASS 4.5.0 cooperative family on B @ A.T (column-major output).

    Level 131: WGMMA 64x128x16, multipliers 2x1x4, 4x1x4, 2x2x4
    and two-CTA clusters. The 1x1x4 variant cannot use cooperative MMA.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import GpuMatrixTile

    # sm90_gemm_tma_warpspecialized_cooperative.hpp: one producer
    # and two consumer warpgroups. All three tiles use <208 accumulators/thread.
    registers = _sm90_warpgroup_registers(hardware, heavy=False)
    # CUTLASS 4.5.0 sm90_common.inl fixes the builder's capacity at
    # compile time. ranked_gpu_launches checks the runtime limits.
    builder_capacity = 227 * 1024
    # Void-C epilogue: two 128x32 output stages. SW128 alignment rounds
    # the fusion storage and the pipeline area up to 1 KiB each.
    output = 2 * 128 * 32 * 2
    epilogue = output + 2 * 1024
    for x, y in ((128, 128), (256, 128), (128, 256)):
        # StageCountAutoCarveout budgets two 64-bit barriers per panel.
        # They fit in the aligned pipeline area of the final SharedStorage.
        # FP32 partials double the output buffer at the same depth for all three tiles.
        panel = (x + y) * 64 * 2
        depth = (builder_capacity - epilogue) // (panel + 16)
        for cx, cy in ((1, 2), (2, 1)):
            raster = _sm90_cluster_raster(rows, n, dtype, x, y, cx, cy)
            yield GpuMatrixTile(y, x, 64, depth, 12, registers,
                panel * depth + epilogue, raster, cy, cx, output)


def _sm90_direct_shapes(capacity, additional):
    """Keep the original Pingpong and cooperative layouts first on ties."""
    # Two K64 panels must fit even before reserving the epilogue.
    stop = capacity // (2 * 128) + 1
    if not additional:
        for x in range(128, stop, 64):
            for y in range(8, 128 * 128 // x + 1, 8):
                yield x, y, False
        return

    for y in range(8, 257, 8):
        yield 64, y, False
    # Native cooperative MMA partitions X in two. With an odd
    # number of X strips, split Y evenly between the two groups.
    # Keep the first 128 accumulators/lane family together, then
    # admit the larger register allocations in the same axis order.
    for low, high in ((64, 128), (128, 240)):
        for x in range(128, stop, 64):
            step = 32 if x % 128 else 8
            first = low * 256 // (x * step) + 1
            last = high * 256 // (x * step)
            for y in range(first * step, (last + 1) * step, step):
                yield x, y, True

    # The two groups can also own odd multiples of eight columns.
    # Append these shapes after the original pairs of 16-column strips.
    for x in range(192, stop, 128):
        for y in range(16, 240 * 256 // x + 1, 32):
            if x * y > 128 * 128:
                yield x, y, True


def _sm90_alternating_tile(x, y):
    """Large BF16 Pingpong layout on the X64, Y8 instruction lattice."""
    # CUTLASS 4.5.0 cooperative MMA requires X >= 128. Odd X strips
    # would require two equal groups of Y columns, each a multiple of 8.
    return 128 * 128 < x * y <= 240 * 128 and (x == 64 or x % 128 != 0 and y % 16 != 0)


def _sm90_alternating_shapes(capacity):
    """Larger Pingpong tiles that cannot use two cooperative groups."""
    for x in range(64, capacity // (2 * 128) + 1, 128):
        for y in range(8, 240 * 128 // x + 1, 8):
            if _sm90_alternating_tile(x, y):
                yield x, y, False


_SM90_MMA_WIDTHS = (256, 192, 128, 96, 64, 32, 16, 8)
# CUTLASS 4.5.0 cute/arch/mma_sm90.hpp, CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED.
_SM90_EXTENDED_MMA_WIDTHS = range(256, 0, -8)


def _sm90_fp16_issue_units(hardware, *, wgmma_window=False):
    """Integer work units proportional to reciprocal FP16 issue capacity.

    The independent shared-operand WGMMA probe covers N8 through N64.
    Wider instructions have only the optimistic hardware peak bound.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import matrix_issue_units

    profile = hardware.gemm_tensor_instruction_service
    if (profile is None or profile["instruction_m"] != 64 or profile["instruction_k"] != 16
            or set(profile["instruction_rates"]) != {8, 16, 32, 64}):
        raise NotImplementedError("SM90 FP16 partitioned search requires the m64k16 issue profile")
    peak = hardware.resource_by_role("compute_tensor").capacity / (
        hardware.num_compute_units * hardware.nominal_sm_freq_hz)
    rates = profile["instruction_rates"]
    capacities = {w: rates[w] if w in rates else peak for w in _SM90_MMA_WIDTHS}
    if wgmma_window:
        # CUTLASS 4.5.0 sm90_mma_tma_gmma_ss_warpspecialized.hpp
        # commits four K16 steps per panel and has K_PIPE_MMAS = 1.
        # Assume a release build without compiler-inserted drains.
        windows = profile["window_rates"]
        for width in rates:
            for chains in (1, 2, 4):
                for groups in (1, 2):
                    capacities[width, chains, groups] = windows[width, chains, groups, 1]
    _, units = matrix_issue_units(peak, capacities)
    return units


def _sm90_direct_instruction_n(x, y, *, cooperative, extended_wgmma=False):
    """CUTLASS ss_op_selector over the columns owned by one group."""
    columns = y // 2 if cooperative and x % 128 else y
    widths = _SM90_EXTENDED_MMA_WIDTHS if extended_wgmma else _SM90_MMA_WIDTHS
    return next(w for w in widths if columns % w == 0)


def _sm90_direct_stages(x, y):
    # Two BF16 or FP16 panels and two 64-bit barriers per stage.
    return (_SM90_SMEM_CAPACITY - 128) // (2 * 64 * (x + y) + 16)


def _sm90_multicast_fits(x, y, cx, cy):
    # Divide each TMA box across its multicast peers.
    return cx * cy <= 8 and x % cy == y % cx == 0 and x // cy <= 256 and y // cx <= 256


def _sm90_direct_tiles(rows, n, dtype, hardware, *, additional, issue_units=None, row_major=False,
                       extended_wgmma=False, alternating=False):
    """CUTLASS 4.5.0 direct writes with K-major INTER for physical B.

    Pingpong accumulates one tile per group. Cooperative MMA uses two
    groups. Both switch register allocation at 208 FP32 values per lane.
    This is a capacity bound. Compiler spills are not priced.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import GpuMatrixTile

    regular = _sm90_warpgroup_registers(hardware, heavy=False)
    heavy = _sm90_warpgroup_registers(hardware, heavy=True)
    capacity = _SM90_SMEM_CAPACITY
    # Many tile sizes have the same immutable grouping within this request.
    rasters = {}
    shapes = (_sm90_alternating_shapes(capacity) if alternating
              else _sm90_direct_shapes(capacity, additional))
    for x, y, cooperative in shapes:
        groups = 2 if cooperative else 1
        registers = heavy if x * y >= 128 * groups * 208 else regular
        panel = 2 * 64 * (x + y)
        stages = _sm90_direct_stages(x, y)
        if stages < 2:
            continue
        # Barriers per stage, producer ordering, Pingpong consumer
        # ordering if needed, scheduler byte and empty epilogue slot.
        pipeline = 16 * stages + (32 if cooperative else 64)
        shared = _align(pipeline + 1, 128) + 128 + panel * stages
        if shared + 1024 > hardware.max_smem_per_unit_bytes:
            continue
        width = _sm90_direct_instruction_n(x, y, cooperative=cooperative, extended_wgmma=extended_wgmma)
        # Pingpong alternates whole tiles. Cooperative consumers each
        # own half a tile. Outside the measured windows keep the width
        # envelope (hardware peak for widths above 64), never interpolate.
        chains, remainder = divmod(x * y, 64 * width * groups)
        if remainder:
            raise ValueError("SM90 output requires whole WGMMA accumulator fragments")
        window = width, chains, groups
        work_per_mac = 1
        if issue_units is not None:
            work_per_mac = issue_units[window] if window in issue_units else issue_units[width]
        # TMA multicast divides the non-contiguous extent among
        # peers on the opposite axis. Each box fits 256 elements.
        for cx in (1, 2, 4, 8):
            for cy in (1, 2, 4, 8):
                if not _sm90_multicast_fits(x, y, cx, cy):
                    continue
                raster = _sm90_cluster_raster(rows, n, dtype, x, y, cx, cy,
                                              row_major=row_major, rasters=rasters)
                tm, tn, cm, cn = (x, y, cx, cy) if row_major else (y, x, cy, cx)
                yield GpuMatrixTile(tm, tn, 64, stages, 12, registers, shared, raster, cm, cn,
                    algorithm="sm90_cooperative_direct_reference" if cooperative else None,
                    tensor_instruction=(64, width, 16), work_per_mac=work_per_mac,
                    operand_elements_per_k=groups * chains * (64 + width), consumer_warps=4 * groups)


def _sm90_pingpong_tiles(rows, n, dtype, hardware):
    yield from _sm90_direct_tiles(rows, n, dtype, hardware, additional=False)


def _sm90_direct_candidates(rows, n, k, dtype, hardware, workspace, *, extended,
                            strided_reduction=False, input_line=False, operand_bound=False, wgmma_window=False,
                            extended_wgmma=False, wave_splits=False, alternating=False, panel_budget=False,
                            whole_grid=False, ogs_tile=False, ogs_consumers=False, grid_columns=False, grid_shape=False,
                            multicast_after_wave=False):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import ranked_gpu_launches

    if any(type(v) is not int for v in (rows, n, k, workspace)):
        raise TypeError("SM90 dimensions and workspace must be integers")
    if min(rows, n, k) <= 0 or workspace < 0:
        raise ValueError("SM90 requires positive dimensions and nonnegative workspace")
    if (hardware.hardware_id != "nvidia_h200" or hardware.parallel_width != 32
            or hardware.num_compute_units != _H200_SMS or dtype not in ("fp16", "bf16")):
        raise NotImplementedError("SM90 direct output requires FP16 or BF16 on a 132-SM H200")
    if n % 8 or k % 64 or max(rows, n, k) >= 2**31:
        raise NotImplementedError("SM90 direct output requires aligned N8, K64 and signed int dimensions")
    available = hardware.resource_by_role("dram").size_bytes - 2 * (rows * (k + n) + n * k)
    if available < 0:
        raise NotImplementedError("packed SM90 operands exceed device memory")

    if wgmma_window and (not extended or dtype != "fp16"):
        raise NotImplementedError("WGMMA window requires partitioned FP16 on H200")
    if extended_wgmma and (not extended or dtype != "bf16" or not operand_bound):
        raise NotImplementedError("extended WGMMA requires partitioned BF16 operand ranking on H200")
    if type(alternating) is not bool:
        raise TypeError("alternating must be boolean")
    if alternating and not (extended_wgmma and wave_splits):
        raise NotImplementedError("alternating WGMMA requires extended BF16 instructions and wave splits")
    issue_units = (_sm90_fp16_issue_units(hardware, wgmma_window=wgmma_window)
                   if extended and dtype == "fp16" else None)
    # D and its transpose occupy the same packed output. Keep the
    # transposed problem first on ties, including across split counts.
    choices = (False, True) if extended else (False,)
    # The FP16 table includes widths at the nominal peak. BF16 uses
    # unscaled MACs and the same 16-bit shared operand width.
    peak_unit = min(issue_units.values()) if issue_units is not None else 1
    def tiles():
        for row_major in choices:
            for additional in choices:
                yield from _sm90_direct_tiles(rows, n, dtype, hardware, additional=additional,
                                              issue_units=issue_units, row_major=row_major,
                                              extended_wgmma=extended_wgmma)
        # Preserve both original orientations ahead of new layouts on ties.
        if alternating:
            for row_major in choices:
                yield from _sm90_direct_tiles(rows, n, dtype, hardware, additional=False,
                                              row_major=row_major, extended_wgmma=True, alternating=True)

    # tile_scheduler_params.h estimates up to 18 SMs per GH100 GPC.
    yield from ranked_gpu_launches(rows, n, k, hardware, min(workspace, available),
        "sm90_pingpong_reference", tiles(), uniform_split_k=True, units_per_partition=_SM90_SMS_PER_GPC,
        strided_reduction=strided_reduction, input_line=input_line,
        operand_peak_unit=peak_unit if operand_bound else None, wave_splits=wave_splits,
        panel_budget=panel_budget, whole_grid=whole_grid, ogs_tile=ogs_tile, grid_columns=grid_columns,
        grid_shape=grid_shape, ogs_consumers=ogs_consumers, multicast_after_wave=multicast_after_wave)


def pingpong_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Original Pingpong search with uniform K slices and a flat FP32 reducer."""
    yield from _sm90_direct_candidates(rows, n, k, dtype, hardware, workspace, extended=False)


def ogs_dense_gemm_candidates(rows, n, k, dtype, hardware, workspace, *, masked=False, auto=False,
                              constrain_workspace=False):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import ogs_dense_candidates

    return ogs_dense_candidates(rows, n, k, dtype, hardware, workspace, mma_v3=True, masked=masked,
                                auto=auto, constrain_workspace=constrain_workspace)


def partitioned_gemm_candidates(rows, n, k, dtype, hardware, workspace, *, strided_reduction=False, input_line=False,
                                operand_bound=False, wgmma_window=False, extended_wgmma=False, wave_splits=False,
                                alternating=False, panel_budget=False, whole_grid=False,
                                ogs_tile=False, ogs_consumers=False, grid_columns=False, grid_shape=False,
                                linear_cluster=False, multicast_after_wave=False):
    """Add narrow Pingpong and cooperative direct writes to the same search."""
    if type(linear_cluster) is not bool:
        raise TypeError("linear_cluster must be boolean")
    if linear_cluster and (not (panel_budget or whole_grid) or not operand_bound
                           or wgmma_window != (dtype == "fp16") or extended_wgmma != (dtype == "bf16")):
        raise ValueError("linear clusters require the standard panel budget or whole grid layouts")
    plans = _sm90_direct_candidates(
        rows, n, k, dtype, hardware, workspace, extended=True,
        strided_reduction=strided_reduction, input_line=input_line,
        operand_bound=operand_bound, wgmma_window=wgmma_window, extended_wgmma=extended_wgmma,
        wave_splits=wave_splits, alternating=alternating,
        panel_budget=panel_budget, whole_grid=whole_grid, ogs_tile=ogs_tile, grid_columns=grid_columns,
        grid_shape=grid_shape, ogs_consumers=ogs_consumers, multicast_after_wave=multicast_after_wave)
    if not linear_cluster:
        yield from plans
        return
    for plan in plans:
        main = plan[0]
        width = math.prod(main.cluster)
        grid = (width, main.grid_size // width, 1)
        # Rank r addresses (r % cx, r // cx) in the original matrix
        # orientation, including the multicast and empty-barrier masks.
        if main.grid != grid or main.cluster != (width, 1, 1):
            yield (replace(main, algorithm=SM90_LINEAR_CLUSTER_GEMM[main.algorithm],
                           cluster=(width, 1, 1), grid=grid), *plan[1:])
        yield plan


def validate_sm90_linear_cluster(shape, dtype, launch):
    """Check the adapted scheduler against the logical cluster and physical grid."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import complete_cluster_slots

    raster = launch.source_program
    if (not isinstance(raster, GpuCtaRasterProgram) or raster.cluster_x_axis is None
            or raster.dense_operand_dtype != dtype or launch.block != (384, 1, 1)
            or launch.tiling is None or "tensor_instruction_n" not in launch.parameters):
        raise ValueError("linear cluster needs an oriented SM90 matrix program")
    rows, n, k = shape["b"] * shape["m"], shape["n"], shape["k"]
    tile = launch.tiling.tile_shape
    x, y = raster.physical_xy(tile["m"], tile["n"])
    cm, cn = (int(launch.parameters["cluster_output_" + axis + "_tiles"]) for axis in "mn")
    cx, cy = raster.physical_xy(cm, cn)
    size = cx * cy
    # The rank adapter preserves the consumer policy. Some large BF16
    # tiles need one group per output because two groups cannot split it.
    alternating = dtype == "bf16" and _sm90_alternating_tile(x, y)
    cooperative = x * y > 128 * 128 and not alternating
    family = "sm90_cooperative_direct_reference" if cooperative else "sm90_pingpong_reference"
    if (size not in (1, 2, 4, 8) or n % 8 or k % 64 or tile["k"] != 64
            or max(rows, n, k) >= 2**31 or x % 64 or y % 8 or not _sm90_multicast_fits(x, y, cx, cy)
            or cooperative and (x == 64 or x * y > 256 * 240 or x % 128 and y % 16)
            or launch.algorithm != SM90_LINEAR_CLUSTER_GEMM[family]):
        raise ValueError("linear cluster requires a supported direct tile and whole TMA boxes")
    width = _sm90_direct_instruction_n(x, y, cooperative=cooperative, extended_wgmma=dtype == "bf16")
    instruction = tuple(launch.parameters["tensor_instruction_" + axis] for axis in "mnk")
    stages = _sm90_direct_stages(x, y)
    if instruction != (64, width, 16) or stages < 2 or launch.tiling.pipeline_depth != stages:
        raise ValueError("linear cluster requires the direct WGMMA instruction and stage count")
    splits = launch.tiling.split_k
    expected = _sm90_cluster_raster(rows, n, dtype, x, y, cx, cy, row_major=raster.cluster_x_axis == "m")
    jobs = ceil_div(rows, tile["m"] * cm) * ceil_div(n, tile["n"] * cn)
    slots = complete_cluster_slots(_H200_SMS, size, _SM90_SMS_PER_GPC)
    if (launch.grid != (size, min(jobs * splits, slots), 1)
            or raster != replace(expected, k_slices=splits, uniform_split_k_tiles=splits > 1)):
        raise ValueError("linear cluster grid and traversal must cover the original persistent jobs")
    if (launch.parameters["split_k_partial_bytes_per_element"] != (4 if splits > 1 else 0)
            or splits > 1 and k // 64 - (splits - 1) * ceil_div(k // 64, splits) < 2):
        raise ValueError("linear cluster requires whole FP32 planes and a valid last K slice")


def implementation_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import ranked_gpu_launches

    if dtype not in ("fp16", "bf16") or hardware.parallel_width != 32 or n % 8:
        raise NotImplementedError("SM90 TMA reference requires packed 16-bit operands, aligned rows and warp32")
    yield from ranked_gpu_launches(rows, n, k, hardware, workspace, "sm90_cooperative_reference",
                                  _sm90_cooperative_tiles(rows, n, dtype, hardware))
