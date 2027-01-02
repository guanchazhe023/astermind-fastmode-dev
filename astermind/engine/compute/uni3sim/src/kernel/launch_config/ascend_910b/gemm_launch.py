"""Huawei 910B GEMM launch selection from exact CANN launch facts."""

import hashlib
import json
import math
import re
import struct
from dataclasses import replace
from functools import lru_cache
from itertools import chain, product
from typing import Mapping, Optional

from astermind.engine.compute.uni3sim.src.kernel.launch_config import (
    CannGemmLaunchProgram,
    CannGemmTilePipelineProgram,
    LaunchConfig,
    TilingSpec,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.ascend_910b.gemm_factors import MULTICORE_L1_RESERVE_BYTES
from astermind.engine.compute.uni3sim.src.kernel.launch_config.cann_gemm_schedule import (
    cann_gemm_guards_single_m_tile,
    derive_cann_matmul_v3_l2_region_schedule,
    find_cann_matmul_v3_l2_region_schedule,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_workload import gemm_launch_selection_key
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import can_shift_cann_k_group
from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_launch_selection import (
    GemmLaunchSelection,
    load_gemm_launch_selection,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    UnboundGemmLaunch, host_float32, launch_strategy, require_dtype, require_shape,
    require_variant)


MATMUL_V2_KERNEL_PATTERN = re.compile(
    r"MatMulV2_ND_ND_FP16_FP16_false_true_all_([0-9]+)")
MATMUL_V3_KERNEL_NAME = (
    "MatMulV3_ND_ND_ND_ND_BF16_BF16_BF16_BF16_high_performance")
MATMUL_V3_KERNEL_PATTERN = re.compile(
    re.escape(MATMUL_V3_KERNEL_NAME) + r"_([0-9]+)")
MATMUL_V2_TILING_PAYLOAD_SIZE_BYTES = 160
MATMUL_V2_TILING_FIELD_COUNT = 38
MATMUL_V2_TILING_PREFIX_SIZE_BYTES = 152
MATMUL_V2_TILING_OPAQUE_TAIL_SIZE_BYTES = 8
MATMUL_V2_KERNEL_TILING_KEY_COUNT = 441
MATMUL_V2_KERNEL_TILING_KEYS_SHA256 = (
    "85a1cd131480205c4cbb489800047b385269a9b80f5ba5b558072eee9503b2d7")
MATMUL_V3_TILING_PAYLOAD_SIZE_BYTES = 288
MATMUL_V3_TCUBE_TILING_SIZE_BYTES = 200
MATMUL_V3_LEGACY_EXTENSION_FIELD_COUNT = 17
MATMUL_V3_TILING_DECODED_SIZE_BYTES = 268
MATMUL_V3_TILING_OPAQUE_TAIL_SIZE_BYTES = 20
MATMUL_V3_SUPPORTED_TILING_KEY = 65536
MATMUL_V3_KERNEL_TILING_KEY_COUNT = 20
MATMUL_V3_KERNEL_TILING_KEYS_SHA256 = (
    "1fc2464b7a7493a6fff4eb865c8e837f6b7ef4a2676be6b0c6ed4ba285b3ae35")
if (MATMUL_V3_TILING_DECODED_SIZE_BYTES
        + MATMUL_V3_TILING_OPAQUE_TAIL_SIZE_BYTES
        != MATMUL_V3_TILING_PAYLOAD_SIZE_BYTES):
    raise RuntimeError("pinned MatMulV3 tiling payload layout is inconsistent")
GEMM_EXACT_SEMANTIC_KEY_COUNT = 140544
GEMM_EXACT_PHYSICAL_OPERATION_COUNT = 140544
GEMM_EXACT_DOMAIN_SHA256 = (
    "8a935c5226fc5b719fac1ab0e8dd78df130b9deeaa0725c9c936e5eeb9d14bee")
_CUBE_EXTENT = 16
_BF16_BYTES = 2
_FP32_ACCUMULATOR_BYTES = 4
_L0A_BYTES = 65_536
_L0B_BYTES = 65_536
_L0C_BYTES = 131_072
_OPERAND_BUFFER_DEPTH = 2
_K_STRIP_BYTES = 512
_ASW_BASE_M = 128
_ASW_BASE_N = 256
# Ascend C v8.5.0 GetMultiCoreScenario compares unpadded output elements.
_MULTICORE_ELEMENTS_PER_AIC = 26214
# CANN 8.5.1's legacy MatMul tiler emits two AL0/BL0 operand buffers.  The
# source's L0C capacity guard independently reduces only CL0 to one buffer
# when a second accumulator tile does not fit.
_MATMUL_V2_AL0_BL0_PIPELINE_DEPTH = 2
_PREFERRED_OUTPUT_EXTENT = 256
_MAX_K_TILE = 128
# MatmulV3BaseTiling::GetWorkspaceSize reserves RPC_WORKSIZE MiB in
# addition to the FP32 partials, including for the deterministic path.
_MATMUL_V3_RPC_BYTES = 20 * 1024**2
_MATMUL_V3_ND2NZ_ON_THE_FLY_LIMIT = 65535
_DETERMINISTIC_SPLIT_K_THRESHOLD = 27392
_DETERMINISTIC_SPLIT_K_BASE = 128
_DETERMINISTIC_SPLIT_K_STEP_M = 3
_DETERMINISTIC_SPLIT_K_STEP_N = 1
_DETERMINISTIC_SPLIT_K_DEPTH_A1 = 9
_DETERMINISTIC_SPLIT_K_DEPTH_B1 = 6
_DETERMINISTIC_SPLIT_K_L2_NUMERATOR = 7
_DETERMINISTIC_SPLIT_K_L2_DENOMINATOR = 10
_DETERMINISTIC_SPLIT_K_SINGLE_CORE_N_MINIMUM = 512
# CANN 8.5.1's deterministic split-K kernel selects NBuffer33 only on its
# non-L2-split MK path when the logical M extent stays within two 128-row base
# tiles.  The L2-split implementation constructs ordinary MK/NK MatmulImpl
# objects even for the same small M geometry.  NBuffer33 owns three A1, two
# B1 and two L0A/L0B credits; those credits must therefore not be inferred
# from M alone.
_DETERMINISTIC_SPLIT_K_NBUFFER33_MAX_ROWS = 2 * _DETERMINISTIC_SPLIT_K_BASE
_LEGACY_V2_NARROW_DYNAMIC_SUPPORTED_K = frozenset(
    (1024, 2048, 11008, 13824, 14336))
_LEGACY_V2_NARROW_DYNAMIC_SOURCE_IDENTITY = (
    "cann_8.5.1:MatMulV2_ND_ND_FP16_FP16_false_true_all:small_m_dynamic_m")
_DETERMINISTIC_SPLIT_K_SOURCE_IDENTITY = (
    "cann_8.5.1:MatMulV3_ND_ND_ND_ND_BF16_BF16_BF16_BF16_high_performance:"
    "key65584_deterministic_split_k")

# CANN 8.5.1 legacy key-65632 launch-only captures.  These are discrete
# source-program facts: no duration or accuracy result participates.  The
# single-core Split-K kernel assigns one complete output macro block to every
# AIC, serially replays the listed K chunk, and hands the final FP32 workspace
# stripe to its two paired AIVs.  Effective M is the flattened B*M extent.
_SINGLE_CORE_SPLIT_K_PROGRAMS = {
    256: (22, 128, 768, 512, 8, 8, 1, 1),
    512: (22, 256, 768, 512, 8, 8, 2, 1),
    2048: (24, 256, 2816, 512, 8, 8, 2, 1),
    4096: (24, 512, 2816, 384, 9, 6, 3, 1),
    8192: (24, 1024, 2816, 384, 9, 6, 3, 1),
    16384: (24, 2048, 2816, 384, 9, 6, 3, 1),
    32768: (24, 4096, 2816, 384, 9, 6, 3, 1),
}


def derive_cann_gemm_operand_pipeline_depth(
        tile_m: int, tile_n: int, tile_k: int) -> int:
    """Return the common legal A/B ping-pong depth for one Cube macro tile.

    This is deliberately a GEMM tile property, not a MatMulV2/V3 selector
    property.  Both operands reside in independent L0A/L0B banks; every
    retained macro tile must support the two-slot ping-pong program used by
    the analytical Forward.  The source-defined legacy V2 tiler proves that
    program directly, while V3 and analytically selected tiles derive the
    same conservative depth from the published bank capacities.  Do not
    promote spare capacity beyond two slots without a source scheduling
    contract.
    """

    for name, value in (("tile_m", tile_m), ("tile_n", tile_n),
                        ("tile_k", tile_k)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"910B GEMM {name} must be an integer")
        if value <= 0:
            raise ValueError(f"910B GEMM {name} must be positive")
    a_tile_bytes = tile_m * tile_k * _BF16_BYTES
    b_tile_bytes = tile_k * tile_n * _BF16_BYTES
    bank_depth = min(_L0A_BYTES // a_tile_bytes, _L0B_BYTES // b_tile_bytes)
    if bank_depth < _OPERAND_BUFFER_DEPTH:
        raise ValueError(
            "910B GEMM macro tile cannot sustain the required two-slot "
            "L0A/L0B operand program")
    return _OPERAND_BUFFER_DEPTH


def derive_cann_matmul_v3_asw_macro_tile(
        n: int, base_k: int, l1_size_bytes: int) -> tuple[int, int, int]:
    """Derive CANN ASW's macro-tile orientation from its L1 fit rule.

    The two legal orientations have the same output and operand-buffer
    footprint.  CANN selects the M-major orientation when one complete
    N-by-baseK BF16 slab fits strictly below half of per-AIC L1; otherwise it
    retains the N-major orientation.  This is a capacity decision shared by
    analytical and observed-launch projection, not a kernel-name dispatch.
    """

    for name, value in (
            ("n", n), ("base_k", base_k),
            ("l1_size_bytes", l1_size_bytes)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"910B GEMM ASW {name} must be an integer")
        if value <= 0:
            raise ValueError(f"910B GEMM ASW {name} must be positive")
    complete_n_slab_bytes = n * base_k * _BF16_BYTES
    if complete_n_slab_bytes < l1_size_bytes // 2:
        return _ASW_BASE_N, _ASW_BASE_M, base_k
    return _ASW_BASE_M, _ASW_BASE_N, base_k


def _bind_deterministic_split_k_source(
        program: CannGemmTilePipelineProgram, rows: int, n: int, k: int,
        hardware, *, packed: bool) -> CannGemmTilePipelineProgram:
    """Attach the exact static CANN source identity when its geometry closes.

    The retained source references describe the un-packed ND deterministic
    split-K body. Packed inputs have an additional conversion path and remain
    unbound here. The row domain is the independently published aligned-row
    domain, so smaller logical rows keep the generic analytical program.
    """

    if packed:
        return program
    source = hardware.aic_deterministic_split_k_source_queue_service
    barrier = hardware.aic_deterministic_split_k_collective_barrier_service
    if source is None or barrier is None:
        return program
    if rows not in source["completion_ns_by_aligned_a_rows"]:
        return program
    if (n != source["physical_n"] or k != source["physical_k"]
            or source["dtype"] != "bf16"
            or source["active_aic_groups"] != 24
            or source["n_slabs"] != 2
            or source["n_tiles_per_slab"] * program.base_n
            != program.single_core_n
            or source["k_chunks"]
            != (k + source["k_chunk"] - 1) // source["k_chunk"]
            or source["k_tail"] != k % source["k_chunk"]
            or source["k_chunk"] != program.single_core_k
            or source["a_descriptor_columns"] != program.single_core_k
            or source["b_descriptor_rows"] != program.base_n
            or source["b_descriptor_columns"] != program.single_core_k
            or source["b_source_row_stride"] != k
            or source["a1_buffer_slots"] != program.a1_buffer_slots
            or source["b1_buffer_slots"] != program.b1_buffer_slots
            or source["l0a_buffer_slots"] != program.l0a_buffer_slots
            or source["l0b_buffer_slots"] != program.l0b_buffer_slots
            or source["traversal_order"] != program.traversal_order
            or barrier["dtype"] != "bf16"
            or barrier["active_aic_groups"] != program.aic_workers
            or barrier["active_aiv_workers"] != program.aiv_workers
            or barrier["n_slabs"] != source["n_slabs"]
            or barrier["scheduler_policy"] != program.scheduler_policy):
        return program
    return replace(
        program,
        source_identity=_DETERMINISTIC_SPLIT_K_SOURCE_IDENTITY,
        source_provenance=(
            f"{source['reference_path']}@sha256:{source['reference_sha256']}"),
    )


_MATMUL_V2_BASE_TILING_KEYS = (
    98304, 98305, 98312, 98313, 98324, 98325, 98336, 98337, 98344,
    98345, 98356, 98357, 98370, 98371, 98378, 98379, 98384, 98385,
    98386, 98387, 98388, 98389, 98432, 98433, 98440, 98441, 98452,
    98453, 98464, 98465, 98472, 98473, 98484, 98485, 98498, 98499,
    98506, 98507, 98512, 98513, 98514, 98515, 98516, 98517, 98816,
    98817, 98824, 98825, 98836, 98837, 98848, 98849, 98856, 98857,
    98868, 98869, 98882, 98883, 98890, 98891, 98896, 98897, 98898,
    98899, 98900, 98901, 98944, 98945, 98952, 98953, 98964, 98965,
    98976, 98977, 98984, 98985, 98996, 98997, 99010, 99011, 99018,
    99019, 99024, 99025, 99026, 99027, 99028, 99029,
)
_MATMUL_V2_TILING_KEY_OFFSETS = (0, 1048576, 2097152, 3145728, 16777216)
MATMUL_V2_KERNEL_TILING_KEYS = frozenset(
    {base + offset
     for base in _MATMUL_V2_BASE_TILING_KEYS
     for offset in _MATMUL_V2_TILING_KEY_OFFSETS}
    | {360489})
_matmul_v2_tiling_keys_payload = json.dumps(
    sorted(MATMUL_V2_KERNEL_TILING_KEYS),
    separators=(",", ":"), ensure_ascii=True).encode("utf-8")
if (len(MATMUL_V2_KERNEL_TILING_KEYS) != MATMUL_V2_KERNEL_TILING_KEY_COUNT
        or hashlib.sha256(_matmul_v2_tiling_keys_payload).hexdigest()
        != MATMUL_V2_KERNEL_TILING_KEYS_SHA256):
    raise RuntimeError("pinned MatMulV2 kernel tiling-key set is inconsistent")
del _matmul_v2_tiling_keys_payload

MATMUL_V3_KERNEL_TILING_KEYS = frozenset({
    0, 2, 32, 48, 96, 4098, 8240, 65536, 65537, 65538, 65568,
    65584, 65600, 65616, 65632, 69634, 73730, 73776, 131074, 1114112,
})
_matmul_v3_tiling_keys_payload = json.dumps(
    sorted(MATMUL_V3_KERNEL_TILING_KEYS),
    separators=(",", ":"), ensure_ascii=True).encode("utf-8")
if (len(MATMUL_V3_KERNEL_TILING_KEYS) != MATMUL_V3_KERNEL_TILING_KEY_COUNT
        or hashlib.sha256(_matmul_v3_tiling_keys_payload).hexdigest()
        != MATMUL_V3_KERNEL_TILING_KEYS_SHA256):
    raise RuntimeError("pinned MatMulV3 kernel tiling-key set is inconsistent")
del _matmul_v3_tiling_keys_payload


def matmul_v2_tiling_abi_provenance():
    """Return the pinned CANN sources that define this payload projection."""

    return {
        "abi": "cann_8.5.1_matmul_v2_tiling_data",
        "cann_version": "8.5.1",
        "decoded_prefix": {
            "encoding": "little_endian_signed_int32",
            "field_count": MATMUL_V2_TILING_FIELD_COUNT,
            "size_bytes": MATMUL_V2_TILING_PREFIX_SIZE_BYTES,
        },
        "opaque_tail_size_bytes": MATMUL_V2_TILING_OPAQUE_TAIL_SIZE_BYTES,
        "kernel_tiling_key_count": MATMUL_V2_KERNEL_TILING_KEY_COUNT,
        "kernel_tiling_keys_sha256": MATMUL_V2_KERNEL_TILING_KEYS_SHA256,
        "source_artifacts": [
            {"path": "/usr/local/Ascend/cann-8.5.1/opp/version.info",
             "sha256": "49437edb9a235b28a87d07d2a2ad189022b6d246dc7c4cbcd013d2b7ecaf838b"},
            {"path": ("/usr/local/Ascend/cann-8.5.1/python/site-packages/"
                      "tbe/common/utils/op_tiling.py"),
             "sha256": "60ce20a9d26ecb7a7bb761362d7670466a748376099ddda0d5790e0d49956d31"},
            {"path": ("/usr/local/Ascend/cann-8.5.1/python/site-packages/"
                      "tbe/dsl/unify_schedule/gemm_tiling_util.py"),
             "sha256": "05e033838e714b2648f75f09ae193b73206c825712a55fa5d70c9b7ff1029b39"},
            {"path": ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/"
                      "ai_core/tbe/impl/ops_legacy/dynamic/"
                      "batch_matmul_v2.py"),
             "sha256": "fc2725710d154cdf6cae28cb42ea9838c4efa6ad3a086826fc19e4181d8961e6"},
            {"path": ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/"
                      "ai_core/tbe/kernel/ascend910b/ops_legacy/mat_mul/"
                      "MatMulV2_ND_ND_FP16_FP16_false_true_all.json"),
             "sha256": "95885de8b6e57ae6b828581f001dc90fa84b9a1341d1cd4a9fdccf81d92197f0"},
            {"path": ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/"
                      "ai_core/tbe/kernel/ascend910b/ops_legacy/mat_mul/"
                      "MatMulV2_ND_ND_FP16_FP16_false_true_all.o"),
             "sha256": "87bed199882fee1f7b890bce46fd78059c0d465344757e1227bc2c25071b5d0b"},
        ],
    }


_MATMUL_V3_SOURCE_ARTIFACTS = (
    ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/"
     "kernel/ascend910b/ops_nn/mat_mul_v3/"
     "MatMulV3_ND_ND_ND_ND_BF16_BF16_BF16_BF16_high_performance.json",
     "0d252989ae68724145b139d747dc49d9416d8a929cf422d0790531a7904008a7"),
    ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/"
     "kernel/ascend910b/ops_nn/mat_mul_v3/"
     "MatMulV3_ND_ND_ND_ND_BF16_BF16_BF16_BF16_high_performance.o",
     "53f6b25ef79582e2e49f80ec9d68df1ef58f05856d4b9ba04d0fd2ce39d883b9"),
    ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/impl/"
     "ops_nn/ascendc/mat_mul_v3/arch35/mat_mul_tiling_data.h",
     "f4ea1cc98a05dc5f4b313b3beb41c131fa440a314affd7fa713aa9f2ae88780a"),
    ("/usr/local/Ascend/cann-8.5.1/aarch64-linux/ascendc/include/"
     "highlevel_api/kernel_tiling/kernel_tiling.h",
     "0f50fe7d81d4e01f80b62c19d816ad28151ac1502f708b70454efc8599ddaf44"),
    ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/impl/"
     "ops_nn/ascendc/mat_mul_v3/arch35/mat_mul_tiling_key.h",
     "9ccbd8a9548310b5b4551e25128f0641b531c38ec3292f81dea4329454b0cf46"),
    ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/impl/"
     "ops_nn/dynamic/mat_mul_v3.py",
     "89a51f41fbe3d02720172e0d5a2225b21f6409f36fd80001591244dd7040d32c"),
    ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/impl/"
     "ops_transformer/ascendc/3rd/mat_mul_v3/op_host/op_tiling/arch35/"
     "matmul_v3_asw_full_load_tiling.cpp",
     "15a2e1ebf77c79e730dc2c4ef18bb49ed1681eca3b62d987b0dc413646bb88ad"),
    ("/usr/local/Ascend/cann-8.5.1/opp/built-in/op_impl/ai_core/tbe/impl/"
     "ops_transformer/ascendc/3rd/mat_mul_v3/op_host/op_tiling/arch35/"
     "matmul_v3_base_tiling_advanced.h",
     "74b677d7476fbfe499bd981a1e5343363af2653b6b56d438680165e8cced5eba"),
)


def matmul_tiling_abi_provenance():
    """Return the exact family-aware ABI identity emitted by runner v5."""

    v2 = matmul_v2_tiling_abi_provenance()
    v2_family = {
        "kernel_name": "MatMulV2_ND_ND_FP16_FP16_false_true_all",
        "kernel_symbol_prefix": "MatMulV2_ND_ND_FP16_FP16_false_true_all_",
        "tiling_payload_size_bytes": MATMUL_V2_TILING_PAYLOAD_SIZE_BYTES,
        "kernel_tiling_key_count": MATMUL_V2_KERNEL_TILING_KEY_COUNT,
        "kernel_tiling_keys_sha256": MATMUL_V2_KERNEL_TILING_KEYS_SHA256,
        "kernel_tiling_keys_canonicalization": (
            "numeric_sort_compact_json_no_trailing_newline"),
        "decoded_prefix": v2["decoded_prefix"],
        "opaque_tail_size_bytes": MATMUL_V2_TILING_OPAQUE_TAIL_SIZE_BYTES,
        "source_artifacts": v2["source_artifacts"],
    }
    version_artifact = v2["source_artifacts"][0]
    v3_artifacts = [
        {"path": path, "sha256": sha256}
        for path, sha256 in _MATMUL_V3_SOURCE_ARTIFACTS
    ]
    v3_family = {
        "kernel_name": MATMUL_V3_KERNEL_NAME,
        "kernel_symbol_prefix": MATMUL_V3_KERNEL_NAME + "_",
        "tiling_payload_size_bytes": MATMUL_V3_TILING_PAYLOAD_SIZE_BYTES,
        "kernel_tiling_key_count": MATMUL_V3_KERNEL_TILING_KEY_COUNT,
        "kernel_tiling_keys_sha256": MATMUL_V3_KERNEL_TILING_KEYS_SHA256,
        "kernel_tiling_keys_canonicalization": (
            "numeric_sort_compact_json_no_trailing_newline"),
        "decoded_prefix": {
            "encoding": "little_endian_signed_int32",
            "size_bytes": MATMUL_V3_TILING_DECODED_SIZE_BYTES,
            "tcube_tiling_size_bytes": 200,
            "tcube_projected_field_count": 15,
            "legacy_extension_offset_bytes": 200,
            "legacy_extension_field_count": 17,
        },
        "opaque_tail_size_bytes": MATMUL_V3_TILING_OPAQUE_TAIL_SIZE_BYTES,
        "source_artifacts": [version_artifact, *v3_artifacts],
    }
    return {
        "abi": "cann_8.5.1_matmul_tiling_families",
        "cann_version": "8.5.1",
        "kernel_families": {
            "matmul_v2": v2_family,
            "matmul_v3": v3_family,
        },
        "source_artifacts": [*v2["source_artifacts"], *v3_artifacts],
    }


def _positive_abi_integer(value, context):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be an integer")
    if value <= 0:
        raise ValueError(f"{context} must be positive")
    return value


def _nonnegative_abi_integer(value, context):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be an integer")
    if value < 0:
        raise ValueError(f"{context} must be non-negative")
    return value


def decode_matmul_v2_tiling_payload(
        payload: bytes, shape: Mapping[str, int], block_dim: int,
        kernel_symbol: str):
    """Project only source-defined tile and split fields from a payload."""

    if not isinstance(payload, bytes):
        raise TypeError("Ascend GEMM tiling payload must be bytes")
    if len(payload) != MATMUL_V2_TILING_PAYLOAD_SIZE_BYTES:
        raise ValueError(
            "Ascend GEMM tiling payload must contain exactly "
            f"{MATMUL_V2_TILING_PAYLOAD_SIZE_BYTES} bytes")
    match = MATMUL_V2_KERNEL_PATTERN.fullmatch(kernel_symbol)
    if match is None:
        raise ValueError(
            "Ascend GEMM requires an evidence-backed MatMulV2 kernel")
    tiling_key = _positive_abi_integer(
        int(match.group(1)), "Ascend GEMM tiling key")
    if tiling_key not in MATMUL_V2_KERNEL_TILING_KEYS:
        raise ValueError(
            "Ascend GEMM tiling key is absent from the pinned 441-kernel JSON")
    block_dim = _positive_abi_integer(block_dim, "Ascend GEMM block_dim")
    k = _positive_abi_integer(shape["k"], "Ascend GEMM shape.k")
    m = _positive_abi_integer(shape["m"], "Ascend GEMM shape.m")
    n = _positive_abi_integer(shape["n"], "Ascend GEMM shape.n")
    words = struct.unpack_from(
        f"<{MATMUL_V2_TILING_FIELD_COUNT}i", payload)
    if words[:3] != (k, m, n):
        raise ValueError(
            "Ascend GEMM tiling payload K/M/N differs from its workload")
    aligned_extents = tuple(
        (dimension + 15) // 16 for dimension in (k, m, n))
    if words[3:6] != aligned_extents:
        raise ValueError(
            "Ascend GEMM tiling payload aligned K/M/N extents changed")
    if words[6] != 1:
        raise ValueError("Ascend GEMM batch_single_core changed")
    for index, name in (
            (7, "m_single_core"), (8, "n_single_core"),
            (9, "batch_dim"), (10, "n_dim"), (11, "m_dim"),
            (12, "k_dim"), (13, "m_al1"), (14, "n_bl1"),
            (15, "cub_n1"), (16, "m_l0"), (17, "k_l0"),
            (18, "n_ub_l0_time"), (21, "kal1_factor"),
            (22, "kbl1_factor"), (23, "kal1_16"), (24, "kbl1_16")):
        _positive_abi_integer(words[index], f"Ascend GEMM tiling {name}")
    for index, name in (
            (33, "al1_db"), (34, "bl1_db"), (35, "l0c_db"),
            (36, "l2_cache_flag"), (37, "close_k_shift")):
        _nonnegative_abi_integer(
            words[index], f"Ascend GEMM tiling {name}")
    if words[9] * words[10] * words[11] * words[12] != block_dim:
        raise ValueError(
            "Ascend GEMM tiling block dimensions do not reproduce block_dim")
    if words[30] != 0:
        raise ValueError("Ascend GEMM tiling payload unexpectedly enables bias")
    if words[32] != 1:
        raise ValueError("Ascend GEMM tiling payload is not BF16")
    tile_m = words[16] * _CUBE_EXTENT
    tile_n = words[15] * words[18] * _CUBE_EXTENT
    tile_k = words[17] * _CUBE_EXTENT
    worker_grid_n = words[10]
    worker_grid_m = words[11]
    worker_grid_k = words[12]
    worker_m = words[7] * words[13] * tile_m
    worker_n = words[8] * words[14] * tile_n
    a_k_schedule_span = words[21] * words[23] * _CUBE_EXTENT
    b_k_schedule_span = words[22] * words[24] * _CUBE_EXTENT
    single_core_k = _align_up(
        math.ceil(k / worker_grid_k), _CUBE_EXTENT)
    for extent, grid, dimension, name in (
            (worker_m, worker_grid_m, m, "M"),
            (worker_n, worker_grid_n, n, "N"),
            (a_k_schedule_span, worker_grid_k, k, "A K schedule"),
            (b_k_schedule_span, worker_grid_k, k, "B K schedule")):
        if extent * grid < dimension or extent * (grid - 1) >= dimension:
            raise ValueError(
                f"Ascend GEMM single-core {name} extent does not match grid")
    if words[23] % words[17] or words[24] % words[17]:
        raise ValueError("Ascend GEMM L1 K extent is not base-K aligned")
    # The legacy MatMulV2 payload carries the generic CANN bitfield, but its
    # A/B requests still traverse and allocate in the shared L2.  This is
    # visible directly in msprof's request/hit/miss counters: replaying both
    # operands through one LRU reproduces the counters, while interpreting
    # bits 1/2 as physical bypass does not.  Normalize the execution behavior
    # here so the predictor never needs to branch on the source ABI.
    raw_l2_cache_flag = words[36]
    source_program = CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1",
        aic_workers=block_dim,
        worker_grid_m=worker_grid_m,
        worker_grid_n=worker_grid_n,
        worker_grid_k=worker_grid_k,
        single_core_m=worker_m,
        single_core_n=worker_n,
        single_core_k=single_core_k,
        base_m=tile_m,
        base_n=tile_n,
        base_k=tile_k,
        depth_a1=words[33] + 1,
        depth_b1=words[34] + 1,
        a_l1_k_tiles=words[23] // words[17],
        b_l1_k_tiles=words[24] // words[17],
        step_m=words[13],
        step_n=words[14],
        m_l2_regions=1,
        n_l2_regions=1,
        m_l2_block=worker_grid_m,
        n_l2_block=worker_grid_n,
        traversal_order="persistent_n_then_m",
        a_uses_l2=True,
        b_uses_l2=True,
        split_k=worker_grid_k,
        # With close_k_shift disabled, 99026 shifts the final outer A1
        # group and its inner B1 loads to the last complete span.
        shift_inwards_outer_k=(
            tiling_key == 99026 and words[37] == 0 and worker_grid_k == 1
            and m % _CUBE_EXTENT == n % _CUBE_EXTENT == 0
            and can_shift_cann_k_group(k, tile_k, words[23] // words[17], words[24] // words[17])),
    )
    return {
        "tiling": {
            "m": tile_m,
            "n": tile_n,
            "k": tile_k,
            "pipeline_depth": _MATMUL_V2_AL0_BL0_PIPELINE_DEPTH,
            "split_k": words[12],
            "tiling_key": tiling_key,
        },
        "source_program": source_program,
        "raw_l2_cache_flag": raw_l2_cache_flag,
        "opaque_tail_hex": payload[
            MATMUL_V2_TILING_PREFIX_SIZE_BYTES:].hex(),
    }


def _matmul_kernel_family(kernel_symbol):
    if not isinstance(kernel_symbol, str):
        raise TypeError("Ascend GEMM kernel symbol must be a string")
    v2_match = MATMUL_V2_KERNEL_PATTERN.fullmatch(kernel_symbol)
    if v2_match is not None:
        if int(v2_match.group(1)) not in MATMUL_V2_KERNEL_TILING_KEYS:
            raise ValueError(
                "Ascend GEMM kernel is absent from the pinned MatMul symbol set")
        return "matmul_v2"
    v3_match = MATMUL_V3_KERNEL_PATTERN.fullmatch(kernel_symbol)
    if v3_match is not None:
        if int(v3_match.group(1)) not in MATMUL_V3_KERNEL_TILING_KEYS:
            raise ValueError(
                "Ascend GEMM kernel is absent from the pinned MatMul symbol set")
        return "matmul_v3"
    raise ValueError("Ascend GEMM kernel is outside the pinned MatMul families")


def decode_matmul_v3_tiling_payload(
        payload: bytes, shape: Mapping[str, int], block_dim: int,
        kernel_symbol: str):
    """Decode the source-defined MatMulV3 key-65536 TCubeTiling prefix."""

    if not isinstance(payload, bytes):
        raise TypeError("Ascend GEMM tiling payload must be bytes")
    if len(payload) != MATMUL_V3_TILING_PAYLOAD_SIZE_BYTES:
        raise ValueError(
            "Ascend MatMulV3 tiling payload must contain exactly "
            f"{MATMUL_V3_TILING_PAYLOAD_SIZE_BYTES} bytes")
    match = MATMUL_V3_KERNEL_PATTERN.fullmatch(kernel_symbol)
    if match is None:
        raise ValueError(
            "Ascend GEMM requires an evidence-backed MatMulV3 kernel")
    tiling_key = int(match.group(1))
    if tiling_key not in MATMUL_V3_KERNEL_TILING_KEYS:
        raise ValueError(
            "Ascend GEMM tiling key is absent from the pinned MatMulV3 JSON")
    if tiling_key != MATMUL_V3_SUPPORTED_TILING_KEY:
        raise NotImplementedError(
            "Ascend MatMulV3 tiling decode is source-backed only for key 65536")
    block_dim = _positive_abi_integer(block_dim, "Ascend GEMM block_dim")
    m = _positive_abi_integer(shape["m"], "Ascend GEMM shape.m")
    n = _positive_abi_integer(shape["n"], "Ascend GEMM shape.n")
    k = _positive_abi_integer(shape["k"], "Ascend GEMM shape.k")
    fields = struct.unpack_from("<15i", payload)
    (used_core, payload_m, payload_n, ka, kb, single_core_m, single_core_n,
     single_core_k, base_m, base_n, base_k, depth_a1, depth_b1, step_m,
     step_n) = fields
    if (payload_m, payload_n, ka, kb) != (m, n, k, k):
        raise ValueError(
            "Ascend MatMulV3 tiling payload M/N/Ka/Kb differs from its workload")
    if used_core != block_dim:
        raise ValueError(
            "Ascend MatMulV3 tiling usedCore differs from block_dim")
    for name, value in (
            ("singleCoreM", single_core_m), ("singleCoreN", single_core_n),
            ("singleCoreK", single_core_k), ("baseM", base_m),
            ("baseN", base_n), ("baseK", base_k),
            ("depthA1", depth_a1), ("depthB1", depth_b1),
            ("stepM", step_m), ("stepN", step_n)):
        _positive_abi_integer(value, f"Ascend MatMulV3 tiling {name}")
    if single_core_k != k:
        raise ValueError(
            "Ascend MatMulV3 singleCoreK must equal workload K for split_k=1")
    pipeline_depth = derive_cann_gemm_operand_pipeline_depth(
        base_m, base_n, base_k)
    if depth_a1 % (step_m * pipeline_depth):
        raise ValueError("Ascend MatMulV3 A1 depth is not program-aligned")
    if depth_b1 % (step_n * pipeline_depth):
        raise ValueError("Ascend MatMulV3 B1 depth is not program-aligned")
    extension = struct.unpack_from(
        f"<{MATMUL_V3_LEGACY_EXTENSION_FIELD_COUNT}i", payload,
        MATMUL_V3_TCUBE_TILING_SIZE_BYTES)
    (m_l2_regions, n_l2_regions, m_l2_block, n_l2_block, cal_order,
     trans_a, trans_b, nd2nz_a, nd2nz_b, is_nz_a, is_nz_b, is_hf32,
     l2_cache_flag, base_an, base_ad, base_bn, base_bd) = extension
    del nd2nz_a, nd2nz_b, is_nz_a, is_nz_b
    if (trans_a, trans_b, is_hf32, base_an, base_ad, base_bn, base_bd) != (
            0, 0, 0, 0, 0, 0, 0):
        raise ValueError("Ascend MatMulV3 payload execution flags changed")
    if cal_order not in (0, 1):
        raise ValueError("Ascend MatMulV3 calOrder is unsupported")
    all_l2_enabled = bool(l2_cache_flag & 0x01)
    source_program = CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1",
        aic_workers=used_core,
        worker_grid_m=1,
        worker_grid_n=used_core,
        worker_grid_k=1,
        single_core_m=single_core_m,
        single_core_n=single_core_n,
        single_core_k=single_core_k,
        base_m=base_m,
        base_n=base_n,
        base_k=base_k,
        depth_a1=pipeline_depth,
        depth_b1=pipeline_depth,
        a_l1_k_tiles=depth_a1 // (step_m * pipeline_depth),
        b_l1_k_tiles=depth_b1 // (step_n * pipeline_depth),
        step_m=step_m,
        step_n=step_n,
        m_l2_regions=m_l2_regions,
        n_l2_regions=n_l2_regions,
        m_l2_block=m_l2_block,
        n_l2_block=n_l2_block,
        traversal_order=(
            "m_then_n_snake" if cal_order == 0 else "n_then_m_snake"),
        a_uses_l2=(all_l2_enabled or not bool(l2_cache_flag & 0x02)),
        b_uses_l2=(all_l2_enabled or not bool(l2_cache_flag & 0x04)),
        split_k=1,
    )
    return {
        "tiling": {
            "m": base_m,
            "n": base_n,
            "k": base_k,
            "pipeline_depth": pipeline_depth,
            "split_k": 1,
            "tiling_key": tiling_key,
        },
        "source_program": source_program,
        "raw_l2_cache_flag": l2_cache_flag,
        "opaque_tail_hex": payload[
            MATMUL_V3_TILING_DECODED_SIZE_BYTES:].hex(),
    }


def decode_matmul_tiling_payload(
        payload: bytes, shape: Mapping[str, int], block_dim: int,
        kernel_symbol: str):
    family = _matmul_kernel_family(kernel_symbol)
    if family == "matmul_v2":
        return family, decode_matmul_v2_tiling_payload(
            payload, shape, block_dim, kernel_symbol)
    if family == "matmul_v3":
        return family, decode_matmul_v3_tiling_payload(
            payload, shape, block_dim, kernel_symbol)
    raise AssertionError(f"unhandled Ascend MatMul family {family}")


def launch_from_cann_gemm_observation(
        payload: bytes, shape: Mapping[str, int], block_dim: int,
        kernel_symbol: str, kernel_family: str, execution_variant: str,
        hardware) -> LaunchConfig:
    """Normalize one duration-free CANN payload into the predictor contract.

    Kernel Dataset observations and Serving launch selection deliberately meet
    at ``CannGemmLaunchProgram``.  This entry point consumes the former's raw
    launch payload and then delegates to the same launch builder used by the
    latter; an unsupported payload ABI remains fail-closed.
    """

    family = _matmul_kernel_family(kernel_symbol)
    if kernel_family != family:
        raise ValueError(
            "duration-free CANN GEMM family disagrees with its kernel symbol")
    try:
        _, decoded = decode_matmul_tiling_payload(
            payload, shape, block_dim, kernel_symbol)
    except NotImplementedError:
        if family != "matmul_v3":
            raise
        match = MATMUL_V3_KERNEL_PATTERN.fullmatch(kernel_symbol)
        if match is None:
            raise ValueError("observed MatMulV3 symbol is malformed")
        tiling_key = int(match.group(1))
        rows = shape["b"] * shape["m"]
        if tiling_key == 65584:
            source_program = _deterministic_split_k_program(
                rows, shape["n"], shape["k"], hardware)
            algorithm = "cann_matmul_v3_deterministic_split_k"
            split_k = block_dim
            partial_bytes = _FP32_ACCUMULATOR_BYTES
        elif tiling_key == 65632:
            source_program = _single_core_split_k_program(
                rows, shape["n"], shape["k"], hardware)
            algorithm = "cann_matmul_v3_single_core_split_k"
            split_k = 1
            partial_bytes = 0
        else:
            raise
        if source_program is None or source_program.aic_workers != block_dim:
            raise ValueError(
                "observed MatMulV3 split program disagrees with fixed CANN "
                "source semantics")
        return LaunchConfig(
            algorithm=algorithm,
            grid=(source_program.aic_workers, 1, 1),
            block=(1, 1, 1),
            tiling=TilingSpec(
                tile_shape={
                    "m": source_program.base_m,
                    "n": source_program.base_n,
                    "k": source_program.base_k,
                },
                pipeline_depth=_OPERAND_BUFFER_DEPTH,
                split_k=split_k),
            parameters=_parameters(
                aiv_mixed=True, partial_bytes=partial_bytes),
            execution_variant=execution_variant,
            source_program=source_program,
        )
    if family not in ("matmul_v2", "matmul_v3"):
        raise AssertionError("validated CANN MatMul family disappeared")
    program = decoded["source_program"]
    if not isinstance(program, CannGemmLaunchProgram):
        raise TypeError(
            "duration-free CANN GEMM observation must normalize to "
            "CannGemmLaunchProgram")
    tiling = decoded["tiling"]
    if (tiling["m"], tiling["n"], tiling["k"]) != (
            program.base_m, program.base_n, program.base_k):
        raise ValueError(
            "duration-free CANN GEMM payload tile differs from its program")
    if program.aic_workers != block_dim:
        raise ValueError(
            "duration-free CANN GEMM program disagrees with observed blockDim")
    return _launch_from_program(program, execution_variant, hardware)


def _sha256(value, context):
    if (not isinstance(value, str)
            or re.fullmatch(r"[0-9a-f]{64}", value) is None):
        raise ValueError(f"910B GEMM {context} must be lowercase SHA256 hex")
    return value


def _nonnegative_integer(mapping, name, context):
    value = mapping[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"910B GEMM {context}.{name} must be an integer")
    if value < 0:
        raise ValueError(f"910B GEMM {context}.{name} must be non-negative")
    return value




@lru_cache(maxsize=1)
def _launch_facts() -> Mapping[tuple[object, ...], GemmLaunchSelection]:
    entries = load_gemm_launch_selection(
        "ascend_910b", software_revision="cann_8.5.1")
    if len(entries) != GEMM_EXACT_SEMANTIC_KEY_COUNT:
        raise ValueError("910B GEMM exact-domain counts changed")
    return entries


def _parameters(*, aiv_mixed: bool = False, partial_bytes: int = 0):
    return {
        "compulsory_traffic": 0.0,
        "mte2_tile_bytes": 0.0,
        "weight_tile_rows": 0.0,
        "aiv_mixed": float(aiv_mixed),
        "n_major_traffic": 0.0,
        "split_k_partial_bytes_per_element": float(partial_bytes),
        "split_k_partial_dram_bytes_per_element": float(partial_bytes),
    }




def _launch_from_source_program(
        compact_entry: GemmLaunchSelection,
        execution_variant: str, hardware, *, packed_stride=None) -> LaunchConfig:
    """Build the common predictor launch from one decoded CANN program."""

    source = compact_entry.source_program
    if source is None:
        raise ValueError("910B GEMM launch selection lacks source program")
    program = CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1",
        **source._asdict(), split_k=compact_entry.split_k,
        packed_nd_source_stride_elements=packed_stride)
    compact_tile = (
        compact_entry.tile_m, compact_entry.tile_n, compact_entry.tile_k)
    if None in compact_tile:
        raise ValueError("910B GEMM launch selection requires a complete tile")
    if compact_tile != (program.base_m, program.base_n, program.base_k):
        raise ValueError("910B GEMM compact tile differs from launch program")
    if compact_entry.reduction != "none" and compact_entry.split_k == 1:
        raise ValueError("910B GEMM compact and source programs disagree on split-K")
    return _launch_from_program(program, execution_variant, hardware)


def _launch_from_program(program, execution_variant, hardware):
    if program.aic_workers > int(hardware.num_compute_units):
        raise ValueError("910B GEMM launch program exceeds available AICs")
    grid = (program.aic_workers, 1, 1)
    if program.worker_grid_k != 1 or program.split_k != 1:
        raise NotImplementedError(
            "910B GEMM exact split-K launch programs are unsupported")
    return LaunchConfig(
        algorithm="cann_matmul",
        grid=grid,
        block=(1, 1, 1),
        tiling=TilingSpec(
            tile_shape={
                "m": program.base_m,
                "n": program.base_n,
                "k": program.base_k,
            },
            pipeline_depth=_MATMUL_V2_AL0_BL0_PIPELINE_DEPTH,
            split_k=program.split_k,
        ),
        parameters=_parameters(),
        execution_variant=execution_variant,
        source_program=program,
    )


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _deterministic_split_k_program(
        rows: int, n: int, k: int,
        hardware, *, packed: bool = False) -> CannGemmTilePipelineProgram | None:
    """Derive CANN's small-M deterministic split-K source program.

    CANN first tries its single-core-split-K schedule for K above 27392.  In
    the small-M domain that schedule is rejected when the full-AIC N split
    would leave less than 512 columns per worker.  The subsequent
    deterministic multi-core schedule splits K across AICs, sizes its N slab
    from 70% of L2, and hands two FP32 workspace buffers to the paired AIVs.
    These are literal source rules and hardware capacities; no launch lookup,
    kernel identity, duration, or accuracy metric participates.
    """

    aic_workers = int(hardware.num_compute_units)
    if (k < _DETERMINISTIC_SPLIT_K_THRESHOLD
            or rows > _DETERMINISTIC_SPLIT_K_BASE
            or k % _DETERMINISTIC_SPLIT_K_BASE
            or n % _CUBE_EXTENT):
        return None
    # GetMoreArgs and GetMoreMultiCoreSplitKArgs leave both packed
    # operands marked for explicit ND-to-NZ conversion above this limit.
    # The split program has neither that vector work nor its workspace.
    if packed and k > _MATMUL_V3_ND2NZ_ON_THE_FLY_LIMIT:
        return None
    single_core_candidate_n = _align_up(
        math.ceil(n / aic_workers), 256 // _BF16_BYTES)
    if (single_core_candidate_n
            >= _DETERMINISTIC_SPLIT_K_SINGLE_CORE_N_MINIMUM):
        return None

    base_m = _DETERMINISTIC_SPLIT_K_BASE
    base_n = _DETERMINISTIC_SPLIT_K_BASE
    base_k = _DETERMINISTIC_SPLIT_K_BASE
    single_core_m = _DETERMINISTIC_SPLIT_K_STEP_M * base_m
    single_core_k = (
        _DETERMINISTIC_SPLIT_K_DEPTH_A1
        // _DETERMINISTIC_SPLIT_K_STEP_M * base_k)
    l2_budget = (
        int(hardware.l2_size_bytes)
        * _DETERMINISTIC_SPLIT_K_L2_NUMERATOR
        // _DETERMINISTIC_SPLIT_K_L2_DENOMINATOR)
    effective_m = min(single_core_m, rows)
    n_l2_numerator = (
        l2_budget // aic_workers
        - single_core_k * effective_m * _BF16_BYTES)
    n_l2_denominator = (
        single_core_k * _BF16_BYTES
        + effective_m * _FP32_ACCUMULATOR_BYTES)
    if n_l2_numerator <= 0:
        return None
    n_l2_split = n_l2_numerator // n_l2_denominator
    if n_l2_split <= 0:
        return None
    # The packed reference follows ops-nn 9f8a66e
    # DoDeterministicMultiCoreSplitKTiling. Only a partitioned N uses
    # BLOCK (128) alignment. Keep the legacy descriptor projection at 16.
    alignment = base_n if packed else _CUBE_EXTENT
    if n > n_l2_split:
        n_count = math.ceil(n / _align_up(n_l2_split, alignment))
        single_core_n = _align_up(math.ceil(n / n_count), alignment)
    else:
        n_count, single_core_n = 1, n
    if packed and single_core_n % base_n:
        # An unsplit, partial base tile cannot use this pipeline ABI.
        return None
    used_core_num = min(math.ceil(k / single_core_k), aic_workers)
    # ``Mc2MatMulKernelDeterministicSplitK`` selects the L2-split body when
    # its source traversal axis has more than one macro slab.  That body uses
    # ordinary ``MatmulImpl`` instances; only the non-L2-split MK body may
    # construct ``NBuffer33MatmulPolicy``, and then only for M <= 256.  The
    # cache-slab count and the source M bound are physical program facts, so
    # this does not encode a workload, key, or accuracy-specific dispatch.
    if (n_count == 1
            and rows <= _DETERMINISTIC_SPLIT_K_NBUFFER33_MAX_ROWS):
        scheduler_policy = "n_buffer_33"
        traversal_order = "n_then_m"
        a1_buffer_slots, b1_buffer_slots = 3, 2
        l0a_buffer_slots, l0b_buffer_slots = 2, 2
    else:
        # ``Mc2MatMulMultiCoreSplitKDivideL2cache`` uses the ordinary
        # ``MatmulImpl`` source queue.  CANN's fixed template parameters close
        # the physical credits as depthA1/(stepM*stepKa)=1, depthB1/
        # (stepN*stepKb)=2 and ping-pong L0A/L0B.  iterateOrder=1 selects the
        # source's N-then-M traversal.
        scheduler_policy = "l2_split_matmul"
        traversal_order = "n_then_m"
        a1_buffer_slots, b1_buffer_slots = 1, 2
        l0a_buffer_slots, l0b_buffer_slots = 2, 2
    program = CannGemmTilePipelineProgram(
        program_kind="cann_gemm_deterministic_split_k_v1",
        aic_workers=used_core_num,
        aiv_workers=2 * used_core_num,
        single_core_m=single_core_m,
        single_core_n=single_core_n,
        single_core_k=single_core_k,
        base_m=base_m,
        base_n=base_n,
        base_k=base_k,
        depth_a1=_DETERMINISTIC_SPLIT_K_DEPTH_A1,
        depth_b1=_DETERMINISTIC_SPLIT_K_DEPTH_B1,
        step_m=_DETERMINISTIC_SPLIT_K_STEP_M,
        step_n=_DETERMINISTIC_SPLIT_K_STEP_N,
        workspace_buffer_count=2,
        partial_element_bytes=_FP32_ACCUMULATOR_BYTES,
        scheduler_policy=scheduler_policy,
        traversal_order=traversal_order,
        a1_buffer_slots=a1_buffer_slots,
        b1_buffer_slots=b1_buffer_slots,
        l0a_buffer_slots=l0a_buffer_slots,
        l0b_buffer_slots=l0b_buffer_slots,
    )
    return _bind_deterministic_split_k_source(
        program, rows, n, k, hardware, packed=packed)


def _single_core_split_k_program(
        rows: int, n: int, k: int,
        hardware) -> CannGemmTilePipelineProgram | None:
    """Return the source-captured legacy key-65632 worker program."""

    if n != 8192 or k != 28672 or rows not in _SINGLE_CORE_SPLIT_K_PROGRAMS:
        return None
    program = _single_core_pipeline(
        rows, n, hardware, *_SINGLE_CORE_SPLIT_K_PROGRAMS[rows])
    return _attach_key65632_source_provenance(program, rows, n, k, hardware)


def _attach_key65632_source_provenance(
        program: CannGemmTilePipelineProgram, rows: int, n: int, k: int,
        hardware) -> CannGemmTilePipelineProgram:
    """Attach provenance only to exact captured key-65632 geometries."""

    source_service = getattr(
        hardware, "aic_matmul_v3_single_core_split_k_source_service", None)
    if (source_service is None or n != source_service["n"]
            or k != source_service["k"]
            or rows not in source_service["captures"]):
        return program
    capture = source_service["captures"][rows]
    if (capture["usedCoreNum"] != program.aic_workers
            or capture["singleCoreM"] != program.single_core_m
            or capture["singleCoreN"] != program.single_core_n
            or capture["singleCoreK"] != program.single_core_k
            or capture["baseM"] != program.base_m
            or capture["baseN"] != program.base_n
            or capture["baseK"] != program.base_k
            or capture["depthA1"] != program.depth_a1
            or capture["depthB1"] != program.depth_b1
            or capture["stepM"] != program.step_m
            or capture["stepN"] != program.step_n):
        raise ValueError(
            "CANN key-65632 source capture disagrees with the launch program")
    return replace(
        program,
        source_identity=source_service["source_identity"],
        source_provenance=(
            f"{source_service['reference_path']}@sha256:"
            f"{source_service['reference_sha256']}"),
    )


def _single_core_pipeline(
        rows, n, hardware, aic_workers, single_core_m, single_core_n,
        single_core_k, depth_a1, depth_b1, step_m, step_n):
    """Bind one output rectangle per AIC and one shared FP32 plane."""
    if aic_workers > int(hardware.num_compute_units):
        raise ValueError(
            "CANN single-core split-K launch exceeds available AICs")
    output_groups = (
        math.ceil(rows / single_core_m)
        * math.ceil(n / single_core_n))
    if output_groups != aic_workers:
        raise ValueError(
            "CANN single-core split-K program must assign one output block "
            "to every AIC")
    return CannGemmTilePipelineProgram(
        program_kind="cann_gemm_single_core_split_k_v1",
        aic_workers=aic_workers,
        aiv_workers=2 * aic_workers,
        single_core_m=single_core_m,
        single_core_n=single_core_n,
        single_core_k=single_core_k,
        base_m=_DETERMINISTIC_SPLIT_K_BASE,
        base_n=_DETERMINISTIC_SPLIT_K_BASE,
        base_k=_DETERMINISTIC_SPLIT_K_BASE,
        depth_a1=depth_a1,
        depth_b1=depth_b1,
        step_m=step_m,
        step_n=step_n,
        workspace_buffer_count=1,
        partial_element_bytes=_FP32_ACCUMULATOR_BYTES,
        # The fixed CANN source traverses N inside K inside each inner-M
        # stripe.  Its 2x4 path allocates two A1 slots while the 3x3 path
        # allocates three; B1 and L0 are ping-pong in both paths.
        scheduler_policy="single_core_split_k",
        traversal_order="n_then_m",
        a1_buffer_slots=3 if step_m == 3 else 2,
        b1_buffer_slots=2,
        l0a_buffer_slots=2,
        l0b_buffer_slots=2,
    )


def _single_core_partition(rows: int, n: int, units: int, step_m: int):
    """CANN DoSingleCoreSplitKTiling for one wave of output rectangles."""
    def factor_at_least(count):
        # CalTileFactor rounds N up to a divisor of the AIC count.
        return next(d for d in range(count, units + 1) if units % d == 0)

    def partition(m_count, n_count):
        m_span = min(rows, _align_up(math.ceil(rows / m_count), 16))
        n_span = _align_up(math.ceil(n / n_count), 128)
        workers = math.ceil(rows / m_span) * math.ceil(n / n_span)
        return workers, m_span, n_span

    m_count = math.ceil(rows / (step_m * 128))
    n_count = factor_at_least(math.ceil(n / 3072))
    if m_count * n_count >= units:
        m_count = units // n_count
        initial = partition(m_count, n_count)
        if initial[0] == units:
            return initial

    # Aligned spans can leave idle cores. Keep the first partition that
    # attains each higher nonempty count, stopping at a narrow N stripe.
    best = None
    n_count = max(units // m_count, 1)
    n_span = n
    while n_count <= units and n_span >= 1024:
        n_count = factor_at_least(n_count)
        candidate = partition(units // n_count, n_count)
        workers, _, n_span = candidate
        if best is None or workers > best[0]:
            best = candidate
        if workers == units:
            break
        n_count += 1
    return best


def _single_core_layout(rows: int, n: int, units: int) -> tuple[int, int, int, int] | None:
    """Return None only when the ordinary MKN host check rejects split-K."""
    # SetBasicBlockOfMK33 followed by SetBasicBlockOf24 for bias-free ND.
    step_m = 3
    if math.ceil(rows / 384) * math.ceil(n / 3072) < units:
        step_m = 2
    if min(rows, n) < 384:
        step_m = 1
    partition = _single_core_partition(rows, n, units, step_m)
    if partition is None:
        return None
    workers, core_m, core_n = partition
    if core_n < 512:
        return None

    # Preserve the host tiler's float32 edge checks, including idle AICs.
    fill = host_float32(host_float32(rows * n) / host_float32(core_m * core_n * units))
    if fill < host_float32(0.7) or (896 <= n <= 2048 and (core_n <= 640 or fill < host_float32(0.85))):
        return None
    if 256 < core_m <= 384:
        # SetBasicBlockOfMK33 also resets usedCoreNum to all AICs.
        workers, step_m = units, 3
    return workers, core_m, core_n, step_m


def _single_core_program(rows, n, k, layout, hardware, workspace):
    """Check the selected GM-to-L1 layout against the existing pipeline ABI."""
    workers, core_m, core_n, step_m = layout
    if (core_m % 128 or core_n % 128
            or math.ceil(rows / core_m) * math.ceil(n / core_n) != workers):
        return None
    # GetWorkspaceSize reserves one global aligned FP32 matrix plus RPC.
    if rows * n * _FP32_ACCUMULATOR_BYTES + _MATMUL_V3_RPC_BYTES > workspace:
        return None
    depth_a, depth_b, core_k = (9, 6, 384) if step_m == 3 else (8, 8, 512)
    tile_elements = 128 * 128
    if (hardware.resource_by_role("compute_vector").total_units < 2 * workers
            or hardware.resource_by_role("l1_cache").size_bytes < 2 * tile_elements * (depth_a + depth_b)
            or hardware.resource_by_role("l0a_buffer").size_bytes < 4 * tile_elements
            or hardware.resource_by_role("l0b_buffer").size_bytes < 4 * tile_elements
            or hardware.resource_by_role("l0c_buffer").size_bytes < 8 * tile_elements):
        return None
    program = _single_core_pipeline(
        rows, n, hardware, workers, core_m, core_n, core_k,
        depth_a, depth_b, step_m, 1)
    return _attach_key65632_source_provenance(
        program, rows, n, k, hardware)


def _compact_rectangular_grid(
        m_tiles: int, n_tiles: int,
        compute_units: int) -> tuple[int, int]:
    """Return the non-empty rectangular worker count and padded tile slots."""

    if m_tiles <= 0 or n_tiles <= 0 or compute_units <= 0:
        raise ValueError("910B GEMM rectangular grid inputs must be positive")
    m_groups = min(m_tiles, compute_units)
    worker_m_tiles = math.ceil(m_tiles / m_groups)
    maximum_n_groups = max(1, compute_units // m_groups)
    worker_n_tiles = math.ceil(n_tiles / maximum_n_groups)
    n_groups = math.ceil(n_tiles / worker_n_tiles)
    worker_count = m_groups * n_groups
    padded_tiles = (
        worker_count * worker_m_tiles * worker_n_tiles
        - m_tiles * n_tiles)
    return worker_count, padded_tiles


def _persistent_worker_grid(
        m_tiles: int, n_tiles: int,
        compute_units: int) -> tuple[int, int]:
    """Pack a rectangular persistent-worker grid onto available AICs.

    CANN minimizes the number of output base tiles owned by the slowest
    worker, then favors M parallelism.  Remaining ties prefer the rectangle
    with the least shifted-tail overlap before using more workers.  This
    source-level packing rule reproduces the retained MatMulV2 dry launches
    without referring to a kernel symbol, tiling key, or duration.
    """

    if m_tiles <= 0 or n_tiles <= 0 or compute_units <= 0:
        raise ValueError("910B GEMM worker-grid inputs must be positive")
    candidates = []
    for worker_grid_m in range(1, min(m_tiles, compute_units) + 1):
        maximum_worker_grid_n = min(
            n_tiles, compute_units // worker_grid_m)
        for worker_grid_n in range(1, maximum_worker_grid_n + 1):
            worker_m_tiles = math.ceil(m_tiles / worker_grid_m)
            worker_n_tiles = math.ceil(n_tiles / worker_grid_n)
            tiles_per_worker = worker_m_tiles * worker_n_tiles
            workers = worker_grid_m * worker_grid_n
            padded_tiles = workers * tiles_per_worker - m_tiles * n_tiles
            candidates.append((
                tiles_per_worker,
                -worker_grid_m,
                padded_tiles,
                -workers,
                worker_grid_m,
                worker_grid_n,
            ))
    _, _, _, _, worker_grid_m, worker_grid_n = min(candidates)
    return worker_grid_m, worker_grid_n


def derive_cann_persistent_launch_program(
        rows: int, n: int, k: int,
        tile_m: int, tile_n: int, tile_k: int,
        hardware) -> CannGemmLaunchProgram:
    """Derive the common non-split CANN persistent GEMM program.

    The compact tile comes from the versioned duration-free launch selection.
    Worker packing follows the source tiler's rectangular partition, while L1
    spans use exact dry-launch layouts where present and conservative physical
    capacity elsewhere.
    """

    for name, value in (
            ("rows", rows), ("n", n), ("k", k),
            ("tile_m", tile_m), ("tile_n", tile_n),
            ("tile_k", tile_k)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"910B GEMM program {name} must be an integer")
        if value <= 0:
            raise ValueError(f"910B GEMM program {name} must be positive")
    if k % tile_k:
        raise UnboundGemmLaunch(f"910B GEMM program K must be base-tile aligned (K={k}, tile_k={tile_k})")

    compute_units = int(hardware.num_compute_units)
    m_tiles = math.ceil(rows / tile_m)
    n_tiles = math.ceil(n / tile_n)
    worker_grid_m, worker_grid_n = _persistent_worker_grid(
        m_tiles, n_tiles, compute_units)
    workers = worker_grid_m * worker_grid_n
    worker_m_tiles = math.ceil(m_tiles / worker_grid_m)
    worker_n_tiles = math.ceil(n_tiles / worker_grid_n)

    k_tiles = k // tile_k
    l1_size_bytes = int(
        hardware.resource_by_role("l1_cache").size_bytes)
    a_base_bytes = tile_m * tile_k * _BF16_BYTES
    b_base_bytes = tile_k * tile_n * _BF16_BYTES
    narrow_one_m_tile = rows <= tile_m and tile_m == _CUBE_EXTENT
    a_full_l1_bytes = tile_m * k * _BF16_BYTES
    a_is_fully_resident = (
        narrow_one_m_tile
        and tile_k == 64
        and a_full_l1_bytes <= l1_size_bytes // 2)
    if a_is_fully_resident:
        # MatMulV2's full-A program owns one half of L1 with a single A
        # buffer.  The remaining B stream is a four-base-K ping-pong window.
        # This follows the source payload's AL1/BL1 shapes, not a workload
        # duration or a kernel identifier.
        depth_a1 = 1
        depth_b1 = _OPERAND_BUFFER_DEPTH
        a_l1_k_tiles = k_tiles
        b_l1_k_tiles = min(k_tiles, 256 // tile_k)
    elif narrow_one_m_tile:
        # When the complete padded 16-row A slab no longer fits in one L1
        # half, legacy MatMulV2 switches both operands to the common 512-K
        # ping-pong window.  The program field is the physical one-base-M
        # tile, rather than B/M/N source or a shape threshold.
        depth_a1 = _OPERAND_BUFFER_DEPTH
        depth_b1 = _OPERAND_BUFFER_DEPTH
        a_l1_k_tiles = min(k_tiles, 512 // tile_k)
        b_l1_k_tiles = min(k_tiles, 512 // tile_k)
    else:
        depth_a1 = _OPERAND_BUFFER_DEPTH
        depth_b1 = _OPERAND_BUFFER_DEPTH
        a_span_limit = 512 if tile_m < tile_n else 256
        a_l1_k_tiles = min(
            k_tiles,
            a_span_limit // tile_k,
            l1_size_bytes // (2 * depth_a1 * a_base_bytes),
        )
        b_l1_k_tiles = min(
            k_tiles,
            256 // tile_k,
            l1_size_bytes // (2 * depth_b1 * b_base_bytes),
        )

    if a_l1_k_tiles <= 0 or b_l1_k_tiles <= 0:
        raise ValueError("910B GEMM program cannot retain one L1 K tile")
    if (depth_a1 * a_l1_k_tiles * a_base_bytes
            + depth_b1 * b_l1_k_tiles * b_base_bytes > l1_size_bytes):
        raise ValueError("910B GEMM program exceeds physical L1 capacity")

    return CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1",
        aic_workers=workers,
        worker_grid_m=worker_grid_m,
        worker_grid_n=worker_grid_n,
        worker_grid_k=1,
        single_core_m=worker_m_tiles * tile_m,
        single_core_n=worker_n_tiles * tile_n,
        single_core_k=k,
        base_m=tile_m,
        base_n=tile_n,
        base_k=tile_k,
        depth_a1=depth_a1,
        depth_b1=depth_b1,
        a_l1_k_tiles=a_l1_k_tiles,
        b_l1_k_tiles=b_l1_k_tiles,
        step_m=1,
        step_n=1,
        m_l2_regions=1,
        n_l2_regions=1,
        m_l2_block=worker_grid_m,
        n_l2_block=worker_grid_n,
        traversal_order="persistent_n_then_m",
        a_uses_l2=True,
        b_uses_l2=True,
        split_k=1,
    )


def _analytical_macro_tile(
        m: int, n: int, k: int, compute_units: int,
        l1_size_bytes: int) -> tuple[int, int, int]:
    """Derive one legal 910B Cube macro tile without a per-shape lookup.

    The 16x16x16 Cube instruction is only the inner compute primitive.  The
    scheduling tile is chosen from the CANN/910B static storage constraints:
    two BF16 operand buffers must fit L0A/L0B and the FP32 accumulator must fit
    L0C.  Narrow-M work also caps N so that independent output tiles can occupy
    all AICs.  No launch table or duration is consulted.
    """

    aligned_m = _align_up(m, _CUBE_EXTENT)
    aligned_n = _align_up(n, _CUBE_EXTENT)
    tile_m = min(
        aligned_m,
        _L0C_BYTES
        // (_PREFERRED_OUTPUT_EXTENT * _FP32_ACCUMULATOR_BYTES),
    )
    tile_m = max(_CUBE_EXTENT, tile_m)
    tile_n = min(aligned_n, _PREFERRED_OUTPUT_EXTENT)
    if aligned_m == _CUBE_EXTENT:
        tile_n = min(
            tile_n,
            _align_up(math.ceil(n / compute_units), _CUBE_EXTENT),
        )
    m_tiles = math.ceil(aligned_m / tile_m)
    # When no more than two 128-row tiles cover M, the source-captured legacy
    # program keeps two FP32 accumulators in L0C.  That halves the legal N
    # extent to 128 and doubles the legal K extent to 128.  CANN tries the
    # maximum N tile and one 16-column trim, accepting the first layout that
    # leaves at most two of the 24 AICs idle.  Independent dry launches and
    # duration-free instruction/traffic counters cover both the one- and
    # two-M-tile domains, as well as the third-M-tile boundary.  In particular,
    # M=256/N=28672/K=8192 retains this program despite an operand footprint
    # larger than L2, so L2 capacity is not a selector condition.
    double_l0c = (
        tile_m == _ASW_BASE_M
        and m_tiles <= 2)
    if double_l0c:
        tile_n = min(
            tile_n,
            _L0C_BYTES
            // (2 * tile_m * _FP32_ACCUMULATOR_BYTES))
        minimum_active_workers = max(1, compute_units - 2)
        for candidate_n in (tile_n, tile_n - _CUBE_EXTENT):
            if candidate_n < _CUBE_EXTENT:
                continue
            candidate_workers, _ = _compact_rectangular_grid(
                m_tiles, math.ceil(aligned_n / candidate_n), compute_units)
            if candidate_workers >= minimum_active_workers:
                tile_n = candidate_n
                break
    while tile_m * tile_n * _FP32_ACCUMULATOR_BYTES > _L0C_BYTES:
        if tile_n >= tile_m and tile_n > _CUBE_EXTENT:
            tile_n -= _CUBE_EXTENT
        elif tile_m > _CUBE_EXTENT:
            tile_m -= _CUBE_EXTENT
        else:
            raise ValueError("910B GEMM cannot fit one Cube output tile in L0C")

    aligned_k = _align_up(k, _CUBE_EXTENT)
    tile_k = None
    for candidate in (_MAX_K_TILE, 64, 32, _CUBE_EXTENT):
        if candidate > aligned_k:
            continue
        a_bytes = (
            _OPERAND_BUFFER_DEPTH * tile_m * candidate * _BF16_BYTES)
        b_bytes = (
            _OPERAND_BUFFER_DEPTH * tile_n * candidate * _BF16_BYTES)
        if a_bytes <= _L0A_BYTES and b_bytes <= _L0B_BYTES:
            tile_k = candidate
            break
    if tile_k is None:
        raise ValueError("910B GEMM cannot fit one Cube operand tile in L0A/L0B")
    # CANN chooses the legal L0 base-K from the nominal one-output-tile
    # worker first.  If a padded 16-row A slab cannot occupy one L1 half, the
    # same source program subsequently assigns two narrower N base tiles to
    # each persistent worker.  Keeping that order is essential: reselecting
    # base-K after shrinking N would fabricate a different program.
    if (aligned_m == _CUBE_EXTENT and tile_k == 64
            and tile_m * aligned_k * _BF16_BYTES > l1_size_bytes // 2):
        tile_n = min(
            tile_n,
            _align_up(math.ceil(n / (2 * compute_units)), _CUBE_EXTENT),
        )
    if ((tile_m, tile_n) == (_ASW_BASE_M, _ASW_BASE_N)
            and aligned_m >= _ASW_BASE_N):
        tile_m, tile_n, tile_k = derive_cann_matmul_v3_asw_macro_tile(
            n, tile_k, l1_size_bytes)
    return tile_m, tile_n, tile_k


def derive_cann_matmul_v3_launch_program(
        shape: Mapping[str, int], block_dim: int,
        hardware) -> CannGemmLaunchProgram:
    """Project the source-defined MatMulV3 region schedule into one program."""

    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    block_dim = _positive_abi_integer(
        block_dim, "Ascend MatMulV3 block_dim")
    if block_dim > int(hardware.num_compute_units):
        raise ValueError("Ascend MatMulV3 block_dim exceeds available AICs")
    tile_m, tile_n, tile_k = _analytical_macro_tile(
        b * m, n, k, int(hardware.num_compute_units),
        int(hardware.resource_by_role("l1_cache").size_bytes))
    schedule = derive_cann_matmul_v3_l2_region_schedule(
        b * m, n, k, tile_m, tile_n, int(hardware.num_compute_units), int(hardware.l2_size_bytes))
    return _asw_region_program(k, block_dim, hardware, tile_m, tile_n, tile_k, schedule)


def _asw_region_program(k, block_dim, hardware, tile_m, tile_n, tile_k, schedule):
    if (tile_m, tile_n, tile_k) not in {
            (_ASW_BASE_M, _ASW_BASE_N, 64),
            (_ASW_BASE_N, _ASW_BASE_M, 64)}:
        raise ValueError(
            "Ascend MatMulV3 region program requires an ASW base tile")
    pipeline_depth = derive_cann_gemm_operand_pipeline_depth(
        tile_m, tile_n, tile_k)
    k_tiles = math.ceil(k / tile_k)
    l1_size_bytes = int(
        hardware.resource_by_role("l1_cache").size_bytes)
    a_l1_k_tiles = min(
        k_tiles,
        l1_size_bytes // (
            2 * pipeline_depth * tile_m * tile_k * _BF16_BYTES),
    )
    b_l1_k_tiles = min(
        k_tiles,
        l1_size_bytes // (
            2 * pipeline_depth * tile_k * tile_n * _BF16_BYTES),
    )
    if a_l1_k_tiles <= 0 or b_l1_k_tiles <= 0:
        raise ValueError("Ascend MatMulV3 cannot retain one L1 K tile")
    return _region_program(k, block_dim, tile_m, tile_n, tile_k, schedule,
                           pipeline_depth, a_l1_k_tiles, b_l1_k_tiles)


def _region_program(k, block_dim, tile_m, tile_n, tile_k, schedule,
                    pipeline_depth, a_l1_k_tiles, b_l1_k_tiles):
    m_regions, n_regions, m_block, n_block = schedule
    return CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1",
        aic_workers=block_dim,
        worker_grid_m=1,
        worker_grid_n=block_dim,
        worker_grid_k=1,
        single_core_m=tile_m,
        single_core_n=tile_n,
        single_core_k=k,
        base_m=tile_m,
        base_n=tile_n,
        base_k=tile_k,
        depth_a1=pipeline_depth,
        depth_b1=pipeline_depth,
        a_l1_k_tiles=a_l1_k_tiles,
        b_l1_k_tiles=b_l1_k_tiles,
        step_m=1,
        step_n=1,
        m_l2_regions=m_regions,
        n_l2_regions=n_regions,
        m_l2_block=m_block,
        n_l2_block=n_block,
        traversal_order="m_then_n_snake",
        a_uses_l2=True,
        b_uses_l2=True,
        split_k=1,
    )


def _packed_nd_source_stride(shape, dtype, attributes):
    """Qualify the actual dense source views before their layout leaves selection."""

    if (dtype != "bf16" or shape["b"] != 1
            or "source_nd2nz_packed_stride_elements" not in attributes
            or attributes["a_layout"] != "row_major" or attributes["b_layout"] != "row_major"
            or attributes["trans_a"] is not False or attributes["trans_b"] is not True):
        return None
    stride = attributes["source_nd2nz_packed_stride_elements"]
    if type(stride) is not int or stride != shape["k"]:
        raise ValueError("declared packed ND source stride must equal the full matrix K")
    return stride


def select_gemm_launch(shape: Mapping[str, int], dtype: Optional[str],
                       variant: Optional[str], attributes: Mapping[str, object],
                            hardware) -> LaunchConfig:
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    require_dtype(dtype, ("bf16",))
    execution_variant = require_variant(variant, ("gemm", "gemv"), "GEMM")
    policy = launch_strategy(attributes)
    exact_entry = None
    physical_attributes = {
        "a_layout", "b_layout", "c_layout", "trans_a", "trans_b",
        "epilogue", "has_bias",
    }
    if physical_attributes <= set(attributes):
        workload_key = gemm_launch_selection_key(
            shape, dtype, execution_variant, attributes)
        entries = _launch_facts()
        if workload_key in entries:
            exact_entry = entries[workload_key]
    if exact_entry is not None and exact_entry.source_program is not None:
        return _launch_from_source_program(
            exact_entry, execution_variant, hardware,
            packed_stride=_packed_nd_source_stride(shape, dtype, attributes))
    if policy == "heuristic":
        if execution_variant == "gemm":
            source_program = _single_core_split_k_program(
                b * m, n, k, hardware)
            if source_program is None:
                source_program = _deterministic_split_k_program(
                    b * m, n, k, hardware)
        elif execution_variant == "gemv":
            source_program = None
        else:
            raise AssertionError("validated GEMM execution variant disappeared")
        if source_program is not None:
            if (source_program.program_kind
                    == "cann_gemm_single_core_split_k_v1"):
                algorithm = "cann_matmul_v3_single_core_split_k"
                split_k = 1
                partial_bytes = 0
            elif (source_program.program_kind
                  == "cann_gemm_deterministic_split_k_v1"):
                algorithm = "cann_matmul_v3_deterministic_split_k"
                split_k = source_program.aic_workers
                partial_bytes = source_program.partial_element_bytes
            else:
                raise AssertionError(
                    "validated CANN GEMM program kind disappeared")
            return LaunchConfig(
                algorithm=algorithm,
                grid=(source_program.aic_workers, 1, 1),
                block=(1, 1, 1),
                tiling=TilingSpec(
                    tile_shape={
                        "m": source_program.base_m,
                        "n": source_program.base_n,
                        "k": source_program.base_k,
                    },
                    pipeline_depth=_OPERAND_BUFFER_DEPTH,
                    split_k=split_k),
                parameters=_parameters(
                    aiv_mixed=True,
                    partial_bytes=partial_bytes),
                execution_variant=execution_variant,
                source_program=source_program,
            )
        if exact_entry is not None:
            tile_m, tile_n, tile_k = (
                exact_entry.tile_m, exact_entry.tile_n, exact_entry.tile_k)
            if tile_m is None or tile_n is None or tile_k is None:
                raise ValueError(
                    "910B GEMM launch selection requires a complete tile")
            if exact_entry.split_k != 1 or exact_entry.reduction != "none":
                raise ValueError(
                    "910B GEMM persistent program requires non-split launch")
            source_program = derive_cann_persistent_launch_program(
                b * m, n, k, tile_m, tile_n, tile_k, hardware)
            return LaunchConfig(
                algorithm="cann_injected_matmul",
                grid=(source_program.aic_workers, 1, 1),
                block=(1, 1, 1),
                tiling=TilingSpec(
                    tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
                    pipeline_depth=_MATMUL_V2_AL0_BL0_PIPELINE_DEPTH,
                    split_k=1),
                parameters=_parameters(),
                execution_variant=execution_variant,
                source_program=source_program,
            )
        tile_m, tile_n, tile_k = _analytical_macro_tile(
            b * m, n, k, int(hardware.num_compute_units),
            int(hardware.resource_by_role("l1_cache").size_bytes))
        m_tiles = math.ceil((b * m) / tile_m)
        n_tiles = math.ceil(n / tile_n)
        if (tile_m == _ASW_BASE_M and tile_k == _MAX_K_TILE
                and m_tiles == 2):
            grid, _ = _compact_rectangular_grid(
                m_tiles, n_tiles, int(hardware.num_compute_units))
        else:
            grid = min(
                int(hardware.num_compute_units), m_tiles * n_tiles)
        source_program = None
        if execution_variant == "gemm":
            source_program = derive_cann_persistent_launch_program(
                b * m, n, k, tile_m, tile_n, tile_k, hardware)
            grid = source_program.aic_workers
        return LaunchConfig(
            algorithm=(
                "cann_matmul" if source_program is not None
                else "cann_matmul_v3"),
            grid=(grid, 1, 1),
            block=(1, 1, 1),
            tiling=TilingSpec(
                tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
                pipeline_depth=derive_cann_gemm_operand_pipeline_depth(
                    tile_m, tile_n, tile_k),
                split_k=1),
            parameters=_parameters(),
            execution_variant=execution_variant,
            source_program=source_program,
        )
    if policy != "observed":
        raise AssertionError(f"unhandled launch policy: {policy!r}")
    if exact_entry is None:
        raise KeyError(
            "uncharacterized Ascend 910B GEMM launch key "
            f"{gemm_launch_selection_key(shape, dtype, execution_variant, attributes)}")
    entry = exact_entry
    tile_m, tile_n, tile_k = entry.tile_m, entry.tile_n, entry.tile_k
    if tile_m is None or tile_n is None or tile_k is None:
        raise ValueError("910B GEMM launch selection requires a complete tile")
    if entry.split_k != 1 or entry.reduction != "none":
        raise ValueError("910B GEMM persistent program requires non-split launch")
    source_program = derive_cann_persistent_launch_program(
        b * m, n, k, tile_m, tile_n, tile_k, hardware)
    return LaunchConfig(
        algorithm="cann_injected_matmul",
        grid=(source_program.aic_workers, 1, 1),
        block=(1, 1, 1),
        tiling=TilingSpec(
            tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
            pipeline_depth=_MATMUL_V2_AL0_BL0_PIPELINE_DEPTH,
            split_k=1),
        parameters=_parameters(),
        execution_variant=execution_variant,
        source_program=source_program,
    )


def select_gemm_reducer_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig | None:
    """Reject unproven Ascend split-K reducer lifecycles."""

    del hardware
    require_shape(shape, ("b", "m", "n", "k"))
    require_dtype(dtype, ("bf16",))
    execution_variant = require_variant(variant, ("gemm", "gemv"), "GEMM")
    policy = launch_strategy(attributes)
    if policy == "heuristic":
        return None
    if policy != "observed":
        raise AssertionError(f"unhandled launch policy: {policy!r}")
    workload_key = gemm_launch_selection_key(
        shape, dtype, execution_variant, attributes)
    entries = _launch_facts()
    if workload_key not in entries:
        raise KeyError(
            f"uncharacterized Ascend 910B GEMM launch key {workload_key}")
    return None


def select_resource_gemm_launches(rows, n, k, dtype, hardware, workspace):
    """Construct a Cube schedule without a compact launch or dry-run layout."""
    return next(_ranked_cube_launches(rows, n, k, dtype, hardware, workspace))


def _packed_mixed_launch(rows, n, k, hardware, workspace):
    # Only the formula branch of CANN 8.5.1. Its two internal logical FP32
    # workspace slabs and AIV reduction belong to one mixed launch.
    split = _deterministic_split_k_program(rows, n, k, hardware, packed=True)
    if split is not None and (_MATMUL_V3_RPC_BYTES + split.workspace_buffer_count * split.aic_workers
            * split.single_core_m * split.single_core_n * split.partial_element_bytes <= workspace):
        return LaunchConfig("cann_matmul_v3_deterministic_split_k", (split.aic_workers, 1, 1),
            (1, 1, 1), TilingSpec(tile_shape=dict(m=split.base_m, n=split.base_n, k=split.base_k),
            pipeline_depth=_OPERAND_BUFFER_DEPTH, split_k=split.aic_workers),
            parameters=_parameters(aiv_mixed=True, partial_bytes=split.partial_element_bytes),
            execution_variant="gemm", source_program=split)
    return None


def _ranked_cube_launches(rows, n, k, dtype, hardware, workspace):
    """Keep the mixed split exclusive. Otherwise expose every ranked rectangle."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.resource_gemm import tile_rank

    if dtype != "bf16":
        raise NotImplementedError("resource Cube GEMM requires BF16")
    mixed = _packed_mixed_launch(rows, n, k, hardware, workspace)
    if mixed is not None:
        yield (mixed,)
        return

    units = hardware.num_compute_units
    l1 = hardware.resource_by_role("l1_cache").size_bytes
    candidates = []
    # Binary expansions of Cube tiles, one accumulator, ping-pong operands.
    # Rectangular persistent ownership follows the source worker partition.
    for tm in (16, 32, 64, 128, 256):
        for tn in (16, 32, 64, 128, 256):
            if tm * tn * _FP32_ACCUMULATOR_BYTES > _L0C_BYTES:
                continue
            tk = math.gcd(k, _MAX_K_TILE)
            depth_bytes = _OPERAND_BUFFER_DEPTH * _BF16_BYTES
            while tk >= _CUBE_EXTENT and (depth_bytes * tm * tk > _L0A_BYTES
                    or depth_bytes * tn * tk > _L0B_BYTES or depth_bytes * (tm + tn) * tk > l1):
                tk //= 2
            if tk < _CUBE_EXTENT:
                continue
            mt, nt = math.ceil(rows / tm), math.ceil(n / tn)
            wm, wn = _persistent_worker_grid(mt, nt, units)
            cm, cn = math.ceil(mt / wm), math.ceil(nt / wn)
            candidates.append((tile_rank(rows, n, k, tm, tn, cm * cn, 1), tm, tn, tk, wm, wn, cm, cn))
    if not candidates:
        raise NotImplementedError("no Cube tile fits L0 and L1")
    # Preserve the original minimum including its lexicographic tie break.
    # Normal prediction stops at the first program. Only a caller inspecting
    # the alternatives constructs the rest of the worker layouts.
    for _, tm, tn, tk, wm, wn, cm, cn in sorted(candidates):
        span = min(k // tk, l1 // (depth_bytes * (tm + tn) * tk))
        yield (_rectangular_cube_launch(k, tm, tn, tk, wm, wn, cm, cn, span, span, _OPERAND_BUFFER_DEPTH),)


def _rectangular_cube_launch(k, tm, tn, tk, wm, wn, cm, cn, a_steps, b_steps, depth_a):
    program = CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1", aic_workers=wm * wn,
        worker_grid_m=wm, worker_grid_n=wn, worker_grid_k=1,
        single_core_m=cm * tm, single_core_n=cn * tn, single_core_k=k,
        base_m=tm, base_n=tn, base_k=tk,
        depth_a1=depth_a, depth_b1=_OPERAND_BUFFER_DEPTH,
        a_l1_k_tiles=a_steps, b_l1_k_tiles=b_steps, step_m=1, step_n=1,
        m_l2_regions=1, n_l2_regions=1, m_l2_block=wm, n_l2_block=wn,
        traversal_order="persistent_n_then_m", a_uses_l2=True, b_uses_l2=True, split_k=1)
    return LaunchConfig("resource_cube_tiled", (wm * wn, 1, 1), (1, 1, 1),
        TilingSpec(tile_shape=dict(m=tm, n=tn, k=tk), pipeline_depth=_OPERAND_BUFFER_DEPTH, split_k=1),
        parameters=_parameters(), execution_variant="gemm", source_program=program)


def _legacy_v2_narrow_programs(rows: int, n: int, k: int, hardware):
    """Derive the source-backed narrow-M MatMulV2 program.

    CANN 8.5.1 keeps the dynamic M loop on a 16-row static control shape for
    the two small-N source programs documented by the independent MatMulV2
    control reference.  That reference binds the 96-column program to 22
    active AICs and the 112-column program to 23 active AICs.  The retained
    launch cells establish the corresponding width mapping, N=4096 to 96 and
    N=5120 to 112.  Do not cross those widths or infer another N partition
    from the fact that both tiles fit the same local buffers.  Two output
    tiles are assigned to each worker.  The source rule retains one whole row
    tile in the 16-row static-control increments through 64 rows, where the
    physical L0 bounds remain explicit.  Its K panel and L1 descriptor
    extents are derived from the fixed 64/256-element source geometry.  This
    is an appended candidate only.  It never changes the default
    resource-first ordering.
    """

    if hardware.hardware_id != "ascend_910b":
        return None
    if (rows < 16 or rows > 64 or rows % 16 or k % 64):
        return
    if hardware.num_compute_units < 24:
        return
    tile_m, tile_k = rows, 64
    # The source reference publishes two complete narrow programs, including
    # their active-worker populations.  Keep the width-to-N binding explicit
    # so a physically legal cross-width rectangle cannot masquerade as a
    # source-backed program.
    source_width = {4096: (96, 22), 5120: (112, 23)}.get(n)
    if source_width is None:
        return
    tile_n, worker_grid_n = source_width
    if (2 * tile_m * tile_k * _BF16_BYTES > _L0A_BYTES
            or 2 * tile_n * tile_k * _BF16_BYTES > _L0B_BYTES
            or tile_m * tile_n * _FP32_ACCUMULATOR_BYTES > _L0C_BYTES):
        return
    l1_k_tiles = 256 // tile_k
    l1_bytes = (
        _OPERAND_BUFFER_DEPTH * _BF16_BYTES * tile_m * tile_k
        * l1_k_tiles
        + _OPERAND_BUFFER_DEPTH * _BF16_BYTES * tile_n * tile_k
        * l1_k_tiles)
    if l1_bytes > hardware.resource_by_role("l1_cache").size_bytes:
        return
    program = CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1",
        aic_workers=worker_grid_n,
        worker_grid_m=1,
        worker_grid_n=worker_grid_n,
        worker_grid_k=1,
        single_core_m=tile_m,
        single_core_n=2 * tile_n,
        single_core_k=k,
        base_m=tile_m,
        base_n=tile_n,
        base_k=tile_k,
        depth_a1=_OPERAND_BUFFER_DEPTH,
        depth_b1=_OPERAND_BUFFER_DEPTH,
        a_l1_k_tiles=l1_k_tiles,
        b_l1_k_tiles=l1_k_tiles,
        step_m=1,
        step_n=1,
        m_l2_regions=1,
        n_l2_regions=1,
        m_l2_block=1,
        n_l2_block=worker_grid_n,
        traversal_order="persistent_n_then_m",
        a_uses_l2=True,
        b_uses_l2=True,
        split_k=1,
    )
    yield LaunchConfig(
        algorithm="cann_matmul",
        grid=(worker_grid_n, 1, 1),
        block=(1, 1, 1),
        tiling=TilingSpec(
            tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
            pipeline_depth=_OPERAND_BUFFER_DEPTH,
            split_k=1),
        parameters=_parameters(),
        execution_variant="gemm",
        source_program=program,
    )


def _legacy_v2_narrow_dynamic_m_programs(
        rows: int, n: int, k: int, hardware):
    """Derive the source-backed key-98513 dynamic-M program.

    The independent CANN 8.5.1 small-M control keeps a physical M16
    descriptor while the logical tail has fewer than 16 rows.  Its two
    published N variants use 96 or 112 columns, 22 or 23 AICs, and two
    A1/B1 slots with a 512-K descriptor window.  This is a separate source
    family from the full-A 99011 program.  Keep the candidate appended and
    retain the physical M16 checks even for a short logical request.
    """

    if hardware.hardware_id != "ascend_910b":
        return
    if (not 1 <= rows < _CUBE_EXTENT
            or k not in _LEGACY_V2_NARROW_DYNAMIC_SUPPORTED_K):
        return
    source_service = hardware.aic_matmul_v2_small_m_base_k_control_service
    if source_service is None:
        return
    if (hardware.num_compute_units != 24
            or source_service["dtype"] != "bf16"
            or source_service["base_tile_m"] != _CUBE_EXTENT
            or source_service["base_tile_k"] != 64
            or source_service["output_tiles_per_worker"] != 2
            or source_service["a1_descriptor_k"] != 512
            or source_service["b1_descriptor_k"] != 512
            or source_service["operand_buffer_depth"] != _OPERAND_BUFFER_DEPTH
            or set(source_service["active_aic_workers_by_base_n"]) != {96, 112}):
        return
    workers_by_tile_n = source_service["active_aic_workers_by_base_n"]
    source_width = {
        4096: (96, workers_by_tile_n[96]),
        5120: (112, workers_by_tile_n[112]),
    }.get(n)
    if source_width is None:
        return
    tile_m = source_service["base_tile_m"]
    tile_k = source_service["base_tile_k"]
    buffer_depth = source_service["operand_buffer_depth"]
    tile_n, worker_grid_n = source_width
    if (2 * tile_m * tile_k * _BF16_BYTES > _L0A_BYTES
            or 2 * tile_n * tile_k * _BF16_BYTES > _L0B_BYTES
            or tile_m * tile_n * _FP32_ACCUMULATOR_BYTES > _L0C_BYTES):
        return
    l1_k_tiles = source_service["a1_descriptor_k"] // tile_k
    l1_bytes = (
        buffer_depth * _BF16_BYTES * tile_m * tile_k
        * l1_k_tiles
        + buffer_depth * _BF16_BYTES * tile_n * tile_k
        * l1_k_tiles)
    if l1_bytes > hardware.resource_by_role("l1_cache").size_bytes:
        return
    program = CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1",
        aic_workers=worker_grid_n,
        worker_grid_m=1,
        worker_grid_n=worker_grid_n,
        worker_grid_k=1,
        single_core_m=tile_m,
        single_core_n=2 * tile_n,
        single_core_k=k,
        base_m=tile_m,
        base_n=tile_n,
        base_k=tile_k,
        depth_a1=source_service["operand_buffer_depth"],
        depth_b1=source_service["operand_buffer_depth"],
        a_l1_k_tiles=l1_k_tiles,
        b_l1_k_tiles=l1_k_tiles,
        step_m=1,
        step_n=1,
        m_l2_regions=1,
        n_l2_regions=1,
        m_l2_block=1,
        n_l2_block=worker_grid_n,
        traversal_order="persistent_n_then_m",
        a_uses_l2=True,
        b_uses_l2=True,
        split_k=1,
        source_identity=_LEGACY_V2_NARROW_DYNAMIC_SOURCE_IDENTITY,
        source_provenance=(
            f"{source_service['reference_path']}@sha256:"
            f"{source_service['reference_sha256']}"),
    )
    yield LaunchConfig(
        algorithm="cann_matmul",
        grid=(worker_grid_n, 1, 1),
        block=(1, 1, 1),
        tiling=TilingSpec(
            tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
            pipeline_depth=_OPERAND_BUFFER_DEPTH,
            split_k=1),
        parameters=_parameters(),
        execution_variant="gemm",
        source_program=program,
    )


def _legacy_v2_full_a_programs(rows: int, n: int, k: int, hardware):
    """Derive the source-backed MatMulV2 full-A narrow-M program.

    The CANN 8.5.1 key-99011 source keeps one complete A K-span in A1 and
    streams 256-element B K slabs through two B1 slots.  The retained source
    payloads use one 16-aligned M block through 64 rows.  For an N extent that
    fits one tile per AIC, the source width is the 24-AIC quotient rounded to
    a 16-element fragment.  Larger N extents retain the 256-column base and
    use the same persistent worker packing as the common host tiler.

    This is an appended source-family candidate.  It is admitted only when
    the full A slab and the two B1 windows fit the physical L1 budget.  No
    duration or kernel-name lookup participates in the derivation.
    """

    if hardware.hardware_id != "ascend_910b":
        return
    if (rows < 16 or rows > 64 or rows % 16
            or n < 4096 or n >= 65536 or n % 128
            or k < 1024 or k % 64):
        return
    units = int(hardware.num_compute_units)
    if units != 24:
        return
    tile_m, tile_k = rows, 64
    l1_size = int(hardware.resource_by_role("l1_cache").size_bytes)
    full_a_bytes = rows * k * _BF16_BYTES
    if full_a_bytes > l1_size // 2:
        return

    n_tiles_at_256 = math.ceil(n / _PREFERRED_OUTPUT_EXTENT)
    if n_tiles_at_256 <= units:
        tile_n = min(
            _PREFERRED_OUTPUT_EXTENT,
            _align_up(math.ceil(n / units), _CUBE_EXTENT),
        )
        worker_grid_n = math.ceil(n / tile_n)
        if worker_grid_n > units:
            return
    else:
        tile_n = _PREFERRED_OUTPUT_EXTENT
        _, worker_grid_n = _persistent_worker_grid(
            1, n_tiles_at_256, units)
    worker_n_tiles = math.ceil(n_tiles_at_256 / worker_grid_n)
    l1_k_tiles = k // tile_k
    b_l1_k_tiles = min(l1_k_tiles, 256 // tile_k)
    if b_l1_k_tiles <= 0:
        return
    if (2 * tile_m * tile_k * _BF16_BYTES > _L0A_BYTES
            or 2 * tile_n * tile_k * _BF16_BYTES > _L0B_BYTES
            or tile_m * tile_n * _FP32_ACCUMULATOR_BYTES > _L0C_BYTES):
        return
    b_window_bytes = (
        _OPERAND_BUFFER_DEPTH * b_l1_k_tiles * tile_k * tile_n
        * _BF16_BYTES)
    if full_a_bytes + b_window_bytes > l1_size:
        return
    source_identity = None
    source_provenance = None
    source_service = hardware.aic_matmul_v2_full_a_n_tile_reuse_service
    # The retained source case has a physical M16 A1 slab for a logical M1
    # request.  Bind metadata only to the exact static physical geometry that
    # the published candidate already represents.  This does not reopen the
    # rejected full-A dynamic-M proposal.
    if source_service is not None and (
            rows == source_service["a1_rows"]
            and n == 28672
            and k == source_service["a1_columns"]
            and tile_m == source_service["base_tile_m"]
            and tile_n == source_service["base_tile_n"]
            and tile_k == source_service["base_tile_k"]
            and source_service["worker_grid_m"] == 1
            and worker_grid_n == source_service["worker_grid_n"]
            and worker_grid_n == source_service["active_aic_groups"]
            and worker_n_tiles == source_service["worker_local_n"]
            and source_service["a1_buffer_depth"] == 1
            and source_service["a1_descriptors_per_worker"] == 1
            and source_service["b1_rows"] == tile_n
            and source_service["b1_columns"] == 256
            and l1_k_tiles == source_service["a1_columns"] // tile_k
            and b_l1_k_tiles == source_service["b1_columns"] // tile_k
            and source_service["b1_descriptors_per_output_tile"]
            == k // source_service["b1_columns"]
            and source_service["b1_descriptors_per_worker"]
            == worker_n_tiles * source_service["b1_descriptors_per_output_tile"]
            and _OPERAND_BUFFER_DEPTH == source_service["b1_buffer_depth"]):
        source_identity = source_service["source_identity"]
        source_provenance = (
            f"{source_service['reference_path']}@sha256:"
            f"{source_service['reference_sha256']}")
    program = CannGemmLaunchProgram(
        program_kind="cann_gemm_launch_v1",
        aic_workers=worker_grid_n,
        worker_grid_m=1,
        worker_grid_n=worker_grid_n,
        worker_grid_k=1,
        single_core_m=tile_m,
        single_core_n=worker_n_tiles * tile_n,
        single_core_k=k,
        base_m=tile_m,
        base_n=tile_n,
        base_k=tile_k,
        depth_a1=1,
        depth_b1=_OPERAND_BUFFER_DEPTH,
        a_l1_k_tiles=l1_k_tiles,
        b_l1_k_tiles=b_l1_k_tiles,
        step_m=1,
        step_n=1,
        m_l2_regions=1,
        n_l2_regions=1,
        m_l2_block=1,
        n_l2_block=worker_grid_n,
        traversal_order="persistent_n_then_m",
        a_uses_l2=True,
        b_uses_l2=True,
        split_k=1,
        source_identity=source_identity,
        source_provenance=source_provenance,
    )
    yield LaunchConfig(
        algorithm="cann_matmul",
        grid=(worker_grid_n, 1, 1),
        block=(1, 1, 1),
        tiling=TilingSpec(
            tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
            pipeline_depth=_OPERAND_BUFFER_DEPTH,
            split_k=1),
        parameters=_parameters(),
        execution_variant="gemm",
        source_program=program,
    )



def _basic_block_shape(m, n):
    """SetBaseBlockTiling for packed ND, B transposed, 24 AICs."""
    large = (24 // 2) * 256
    if min(m, n) >= large:
        m_cost = math.ceil(m / 256) * n + math.ceil(n / 128) * m
        n_cost = math.ceil(m / 128) * n + math.ceil(n / 256) * m
        wide_m = m_cost < n_cost
    else:
        wide_m = m > n
    return (256, 128) if wide_m else (128, 256)


def _small_basic_choices(m, n, units):
    """CalcBase candidates before the final DoSmallShapeTiling clamp."""
    # CALC_MN_BASIC lists the K extent in bytes. CalcBase compares the
    # total panel width per wave before the final clamp on the N axis.
    for tm, tn, k_bytes in ((64, 64, 512), (128, 128, 256), (128, 256, 128)):
        mt, nt = math.ceil(m / tm), math.ceil(n / tn)
        if mt < nt:
            tn = min(tn, _align_up(max(n // max(units // mt, 1), 1), _CUBE_EXTENT))
        else:
            tm = min(tm, _align_up(max(m // max(units // nt, 1), 1), _CUBE_EXTENT))
        tm = _align_up(min(m, tm), _CUBE_EXTENT)
        tn = _align_up(min(n, tn), _CUBE_EXTENT)
        waves = math.ceil(math.ceil(m / tm) * math.ceil(n / tn) / units)
        yield waves * (tm + tn), tm, tn, k_bytes // _BF16_BYTES


def _small_basic_tile(m, n, units):
    """DoSmallShapeTiling for B_TRANS, aligned K and 128 KiB L0C."""
    _, tm, tn, tk = min(_small_basic_choices(m, n, units), key=lambda choice: choice[0])
    return tm, min(tn, 128) if m < 256 else tn, tk


def _has_910b_cube_buffers(hardware):
    return (hardware.resource_by_role("l1_cache").size_bytes == 512 * 1024
            and hardware.resource_by_role("l0a_buffer").size_bytes == _L0A_BYTES
            and hardware.resource_by_role("l0b_buffer").size_bytes == _L0B_BYTES
            and hardware.resource_by_role("l0c_buffer").size_bytes == _L0C_BYTES)


def _nested_l1_windows(k, tm, tn, tk, cm, cn, l1, *, shared, disjoint=False):
    """Yield panel counts for A, B and A buffer depth. B always uses two slots."""
    # Work in 512-byte K strips. B must divide each full A window.
    strip_bytes = _K_STRIP_BYTES
    strip = strip_bytes // _BF16_BYTES
    panels = strip // tk
    strips = k // strip
    # A full-K window implies reuse across local N tiles. Only one
    # local M tile can stay resident in the space reserved for A.
    max_a = strips - int((shared or disjoint) and cm > 1 and cn > 1)
    if shared:
        # Both operands have two slots. Reserve B first.
        capacity = l1 // (_OPERAND_BUFFER_DEPTH * strip_bytes)
        for b in range(min(max_a, capacity // (tm + tn)), 0, -1):
            limit = min(max_a, (capacity - b * tn) // tm)
            for multiple in range(limit // b, 0, -1):
                yield multiple * b * panels, b * panels, _OPERAND_BUFFER_DEPTH
        return
    half = l1 // 2
    a_limit = min(max_a, half // (2 * tm * strip_bytes))
    b_limit = min(strips, half // (2 * tn * strip_bytes))
    if cm == 1:
        # One M tile per worker permits retaining A across all its N tiles.
        room = (l1 - tm * k * _BF16_BYTES) // (2 * tn * strip_bytes)
        for b in range(min(room, b_limit), 0, -1):
            if strips % b == 0:
                yield strips * panels, b * panels, 1
    for b in range(min(a_limit, b_limit), 0, -1):
        for multiple in range(a_limit // b, 0, -1):
            yield multiple * b * panels, b * panels, 2


def _disjoint_axis(extent, tile, units, *, guarded=False):
    """Return (workers, tiles per worker) with one owner per valid element."""
    count = math.ceil(extent / tile)
    if guarded:
        # A guard clips the last worker instead of shifting it inward.
        # A fixed span determines the number of nonempty workers uniquely.
        span = math.ceil(count / units)
        return ((math.ceil(count / span), span),)
    if count * tile != _align_up(extent, _CUBE_EXTENT):
        # With two or more workers the inward shift would duplicate stores.
        return ((1, count),)
    return tuple((w, count // w) for w in range(1, min(count, units) + 1) if count % w == 0)


def _disjoint_grids(m_axis, n_axis, tm, tn, units):
    """Keep all minimum-work grids. Prefer a smaller local operand footprint."""
    grids = [(cm * cn, cm * tm + cn * tn, wm, wn, cm, cn)
             for wm, cm in m_axis for wn, cn in n_axis if wm * wn <= units]
    busiest = min(grids)[0]
    return [(wm, wn, cm, cn) for jobs, _, wm, wn, cm, cn in sorted(grids) if jobs == busiest]


def _aligned_cube_rectangles(rows, n, k, units, l1, *, disjoint=False, preferred=None, column_tile=None):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import best_first
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.resource_gemm import tile_rank

    if rows <= _ASW_BASE_M:
        # Stable ties retain the public initial shapes before the small-M lattice.
        initial = ((m, width, panel) for _, m, width, panel in _small_basic_choices(rows, n, units))
        lattice = product(range(_CUBE_EXTENT, _align_up(rows, _CUBE_EXTENT) + 1, _CUBE_EXTENT),
                          range(_CUBE_EXTENT, _PREFERRED_OUTPUT_EXTENT + 1, _CUBE_EXTENT),
                          (256, 128, 64))
        prefix = tuple(tile for tile in (column_tile, preferred) if tile is not None)
        shapes = dict.fromkeys(chain(prefix, initial, lattice))
    else:
        # Each side needs at least one double-buffered strip in L1.
        limit = l1 // (_OPERAND_BUFFER_DEPTH * _K_STRIP_BYTES)
        shapes = ((tm, tn, tk)
                  for tm in range(_CUBE_EXTENT, min(_align_up(rows, _CUBE_EXTENT), limit) + 1, _CUBE_EXTENT)
                  for tn in range(_CUBE_EXTENT, min(n, limit - tm) + 1, _CUBE_EXTENT)
                  for tk in (256, 128, 64, 32, 16))
    choices = []
    grids = {}
    if disjoint:
        m_axes, n_axes = {}, {}
    for tm, tn, tk in shapes:
        stride = _OPERAND_BUFFER_DEPTH * _BF16_BYTES * tk
        if (tm * stride > _L0A_BYTES or tn * stride > _L0B_BYTES
                or tm * tn * _FP32_ACCUMULATOR_BYTES > _L0C_BYTES):
            continue
        mt, nt = math.ceil(rows / tm), math.ceil(n / tn)
        if disjoint:
            if tm not in m_axes:
                m_axes[tm] = _disjoint_axis(rows, tm, units)
            # The only guarded row shape is one 16-row tile on one worker.
            guarded = mt == 1 and cann_gemm_guards_single_m_tile(rows, n, k, tm, tm, 1)
            if (tn, guarded) not in n_axes:
                n_axes[tn, guarded] = _disjoint_axis(n, tn, units, guarded=guarded)
            if (tm, tn) not in grids:
                grids[tm, tn] = _disjoint_grids(m_axes[tm], n_axes[tn, guarded], tm, tn, units)
            partitions = grids[tm, tn]
        else:
            if (mt, nt) not in grids:
                wm, wn = _persistent_worker_grid(mt, nt, units)
                grids[mt, nt] = [(wm, wn, math.ceil(mt / wm), math.ceil(nt / wn))]
            partitions = grids[mt, nt]
        waves = math.ceil(mt * nt / units)
        for wm, wn, cm, cn in partitions:
            rectangle = tm, tn, tk, wm, wn, cm, cn
            if (tm, tn, tk) in (column_tile, preferred):
                # Yield the source proposals in order. Ordinary requests
                # never need the remaining search.
                yield rectangle
                continue
            score = tile_rank(rows, n, k, tm, tn, cm * cn, 1)[0]
            rank = score, waves * (tm + tn)
            if preferred is not None:
                rank = ((tm, tn) != preferred[:2], *rank)
            choices.append((rank, rectangle))
    if not choices:
        raise NotImplementedError("no aligned Cube rectangles fit the local buffers")
    for _, rectangle in best_first(choices):
        yield rectangle


def aligned_cube_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Enumerate small-M packed A @ B.T references with nested L1 windows.

    This independent search leaves normal requests on their existing paths.
    Rank rectangles by work times traffic, then CalcBase's wave cost.
    Within a rectangle prefer resident A, then longer B and A windows.
    """
    yield from _cube_search(rows, n, k, dtype, hardware, workspace, small_only=True)


def rectangular_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Use the small-M search or a persistent rectangle with two shared L1 pairs.

    Large matrices use one BF16 program without ASW or a separate workspace.
    The buffer constraint describes a reference, independent of library dispatch.
    """
    yield from _cube_search(rows, n, k, dtype, hardware, workspace, small_only=False)


def disjoint_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Use one writer per output for persistent Cube rectangles, or a mixed split."""
    yield from _cube_search(rows, n, k, dtype, hardware, workspace, small_only=False, disjoint=True)


def factor_gemm_candidates(rows, n, k, dtype, hardware, workspace, *, multicore=False):
    """Prefer Ascend C small-matrix L0 tiles before repacking the persistent grid."""
    if rows > _ASW_BASE_M:
        yield from implementation_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    else:
        yield from _cube_search(rows, n, k, dtype, hardware, workspace, small_only=True,
                                factors=True, multicore=multicore)


def _strip_panel(limit):
    """Largest whole BF16 panel dividing one 512-byte strip."""
    panel = _K_STRIP_BYTES // _BF16_BYTES
    while panel > limit:
        panel //= 2
    return panel


def _repack_cube_grid(rows, n, tm, tn, local_m, local_n, units):
    # A persistent program cannot cut an L0 tile at a worker boundary.
    # Round each span up once, then launch only the nonempty rectangles.
    cm = min(math.ceil(local_m / tm), math.ceil(rows / tm))
    cn = min(math.ceil(local_n / tn), math.ceil(n / tn))
    wm, wn = math.ceil(rows / (cm * tm)), math.ceil(n / (cn * tn))
    if wm * wn > units or tm > _align_up(rows, _CUBE_EXTENT) or tn > n:
        raise NotImplementedError("Cube factor rectangle exceeds the worker or operand extent")
    return wm, wn, cm, cn


def _factor_windows(rows, n, k, units, l1):
    from .gemm_factors import large_cube_factor_proposal

    local_m, local_n, tm, tn, depth = large_cube_factor_proposal(rows, n, k, units)
    tk = _strip_panel(depth)
    wm, wn, cm, cn = _repack_cube_grid(rows, n, tm, tn, local_m, local_n, units)
    if _OPERAND_BUFFER_DEPTH * _K_STRIP_BYTES * (tm + tn) > l1:
        raise NotImplementedError("Cube factor tile exceeds double-buffered L1 strip capacity")
    for a, b, slots in _nested_l1_windows(k, tm, tn, tk, cm, cn, l1, shared=True):
        yield (_rectangular_cube_launch(k, tm, tn, tk, wm, wn, cm, cn, a, b, slots),)


def general_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Try the generic two-axis partition before ordinary large-M rectangles.

    Keep mixed pipelines first. Retain the prior region and binary-tile
    programs and the aligned lattice for explicit candidate inspection.
    """
    if rows <= _ASW_BASE_M:
        yield from factor_gemm_candidates(rows, n, k, dtype, hardware, workspace, multicore=True)
        return
    units, l1, workspace = _cube_resources(rows, n, k, dtype, hardware, workspace,
                                           small_only=False, strict_buffers=True)
    args = rows, n, k, dtype, hardware, workspace
    factors = _factor_windows(rows, n, k, units, l1)
    proposal = next(factors)
    prior = implementation_gemm_candidates(*args)
    first = next(prior)
    if isinstance(first[0].source_program, CannGemmTilePipelineProgram):
        yield first
    else:
        prior = chain((first,), prior)
    seen = set()
    for candidate in chain((proposal,), factors, prior):
        program = candidate[0].source_program
        if program not in seen:
            seen.add(program)
            yield candidate
    # The lattice has no internal duplicates. Retain only the short prefix.
    for candidate in rectangular_gemm_candidates(*args):
        if candidate[0].source_program not in seen:
            yield candidate


def _aligned_l1_steps(steps, tk, k):
    """Align non-full BF16 loads when the panel divides the transfer unit."""
    panel = tk * _BF16_BYTES
    if steps * tk < k:
        alignment = _K_STRIP_BYTES if steps * panel > _K_STRIP_BYTES else 256
        if steps * panel > alignment and alignment % panel == 0:
            steps -= steps % (alignment // panel)
    return steps


def _multicore_panel_counts(tm, tn, tk, k, l1):
    """CalcL1Tiling with the Ascend C 8.5.0 default 910B buffer pool."""
    # MatmulApiTilingBase() reserves 256 bytes of physical L1. Only
    # the initial B depth adds them back, before checking both operands.
    pool = l1 - MULTICORE_L1_RESERVE_BYTES
    a_bytes, b_bytes = tm * tk * _BF16_BYTES, tn * tk * _BF16_BYTES
    a, b = (pool // 2) // a_bytes, (l1 // 2) // b_bytes
    if a * a_bytes + b * b_bytes > pool:
        if tm <= tn:
            a //= 2
        else:
            b //= 2

    return (_aligned_l1_steps(a // _OPERAND_BUFFER_DEPTH, tk, k),
            _aligned_l1_steps(b // _OPERAND_BUFFER_DEPTH, tk, k))


def _multicore_steps(tm, tn, tk, k, cm, cn, l1):
    a, b = _multicore_panel_counts(tm, tn, tk, k, l1)
    if min(a, b) <= 0 or b * tk > k:
        raise NotImplementedError("Cube column partition requires nested finite K windows")
    a, b = _nested_steps(a, b)
    if a < b:
        # The persistent program places A on the outside. A larger B
        # window cannot be substituted without changing the traversal.
        return None
    # Clip at the operand boundary. Full-A reuse across N requires
    # that the worker holds a single M tile.
    limit = k // tk - int(cm > 1 and cn > 1)
    a = min(a, limit) // b * b
    size = _OPERAND_BUFFER_DEPTH * (a * tm + b * tn) * tk * _BF16_BYTES
    if not a or size > l1 - MULTICORE_L1_RESERVE_BYTES:
        raise NotImplementedError("Cube multicore window exceeds local capacity")
    return a, b


def _multicore_grid(rows, n, k, tm, tn, axes, units):
    """Project Ascend C GetSingleShape onto whole BF16 ND output tiles."""
    wm, wn = axes
    # NeedOutputAlign sees unpadded spans. Compare the three areas in
    # wide integers, including when the source's int32 products overflow.
    m_span, n_span = math.ceil(rows / wm), math.ceil(n / wn)
    need_align = 2 * m_span * n_span > k * (m_span + n_span)
    # AlignSingleShape recomputes the spans from C0-rounded dimensions.
    # N is already aligned. With A normal and B transposed, only output
    # traffic can request the extra DATA_COPY_ALIGN_SIZE (256 bytes).
    m_span = math.ceil(_align_up(rows, _CUBE_EXTENT) / wm)
    if need_align and wn > 1:
        aligned = _align_up(n_span, 256 // _BF16_BYTES)
        if aligned < math.ceil(n / (wn - 1)):
            n_span = aligned
    return _repack_cube_grid(rows, n, tm, tn, m_span, n_span, units)


def intensity_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Project the 910B SPLIT_MN and direct small-column tilers onto whole tiles."""
    from .gemm_factors import unique_cube_partition

    units, l1, workspace = _cube_resources(rows, n, k, dtype, hardware, workspace,
                                           small_only=False, strict_buffers=True)
    args = rows, n, k, dtype, hardware, workspace
    split_mn = rows >= 128 and rows * n > _MULTICORE_ELEMENTS_PER_AIC * units
    # The public split-MN branch includes M=128. Use the same widened
    # arithmetic as the large-M search for its generic alternatives.
    if split_mn and rows == 128:
        prior = _cube_search(*args, small_only=True, factors=True, multicore=True, widened=True)
    else:
        prior = general_gemm_candidates(*args)
    first = next(prior)
    if isinstance(first[0].source_program, CannGemmTilePipelineProgram):
        yield first
        yield from prior
        return
    if split_mn:
        axes = unique_cube_partition(rows, n, units)
        tile = (128, 256, 64)
    else:
        axes = (1, units)
        tile = _small_column_tile(rows, n, k, units)
    if axes is None or tile is None:
        yield first
        yield from prior
        return
    tm, tn, tk = tile
    wm, wn, cm, cn = _multicore_grid(rows, n, k, tm, tn, axes, units)
    steps = _multicore_steps(tm, tn, tk, k, cm, cn, l1)
    if steps is None:
        yield first
        yield from prior
        return
    a, b = steps
    proposal = _rectangular_cube_launch(k, tm, tn, tk, wm, wn, cm, cn, a, b, _OPERAND_BUFFER_DEPTH)
    yield from _prioritize_cube_program(proposal, first, prior)


def _prioritize_cube_program(proposal, first, prior):
    yield (proposal,)
    for candidate in chain((first,), prior):
        if candidate[0].source_program != proposal.source_program:
            yield candidate


def static_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Keep the intensity partition and try compile-time inner-product windows."""
    from .gemm_factors import static_cube_windows

    prior = intensity_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    first = next(prior)
    launch, = first
    if launch.algorithm == "resource_cube_tiled":
        p = launch.source_program
        tm, tn, tk = p.base_m, p.base_n, p.base_k
        m, width = p.single_core_m, p.single_core_n
        steps = static_cube_windows(m, width, k, tm, tn, tk,
                                    hardware.resource_by_role("l1_cache").size_bytes)
        if steps is not None:
            proposal = _rectangular_cube_launch(
                k, tm, tn, tk, p.worker_grid_m, p.worker_grid_n, m // tm, width // tn, *steps)
            yield from _prioritize_cube_program(proposal, first, prior)
            return
    yield first
    yield from prior


def _ffn_grid(rows, n, tm, tn, units):
    from .gemm_factors import ffn_worker_span

    # Binary candidates can clip a tile wider than the aligned output.
    # They remain valid in the original search but cannot be repacked.
    if tm > _align_up(rows, _CUBE_EXTENT) or tn > n:
        return None
    spans = ffn_worker_span(rows, n, tm, tn, units)
    if spans is None:
        return None
    return _repack_cube_grid(rows, n, tm, tn, *spans, units)


def _ffn_rectangle(k, p, grid):
    # A full K window can hold one tile across the other axis.
    if grid is None:
        return None
    wm, wn, cm, cn = grid
    if cm > 1 and cn > 1 and p.a_l1_k_tiles * p.base_k >= k:
        return None
    return _rectangular_cube_launch(k, p.base_m, p.base_n, p.base_k, wm, wn, cm, cn,
                                    p.a_l1_k_tiles, p.b_l1_k_tiles, p.depth_a1)


def ffn_grid_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Transfer the device-side FFN split to a persistent packed GEMM."""
    prior = static_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    first = next(prior)
    launch, = first
    if launch.algorithm == "resource_cube_tiled":
        p = launch.source_program
        grid = _ffn_grid(rows, n, p.base_m, p.base_n, hardware.num_compute_units)
        proposal = _ffn_rectangle(k, p, grid)
        if proposal is not None:
            yield from _prioritize_cube_program(proposal, first, prior)
            return
    yield first
    yield from prior


def _with_tied_ffn_grids(prior, rows, n, k, units):
    """Append alternative partitions with equal work on the busiest core."""
    grids = {}
    present = set()
    alternatives = {}
    for calls in prior:
        yield calls
        # The ordinary first-choice path stops before any grid search.
        launch, = calls
        if launch.algorithm != "resource_cube_tiled":
            continue
        p = launch.source_program
        tile = p.base_m, p.base_n
        if tile not in grids:
            grids[tile] = _ffn_grid(rows, n, *tile, units)
        grid = grids[tile]
        if grid is None:
            continue
        wm, wn, cm, cn = grid
        span_m, span_n = cm * p.base_m, cn * p.base_n
        if span_m * span_n != p.single_core_m * p.single_core_n:
            continue
        if (wm, wn, span_m, span_n) == (p.worker_grid_m, p.worker_grid_n, p.single_core_m, p.single_core_n):
            # Only the FFN projection of this tile can reappear below.
            present.add(p)
            continue
        proposal = _ffn_rectangle(k, p, grid)
        if proposal is not None:
            alternatives[proposal.source_program] = proposal
    for program, launch in alternatives.items():
        if program not in present:
            yield (launch,)


def base_region_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Prioritize the independent MatMulV3 BASE branch where representable."""
    _, _, workspace = _cube_resources(rows, n, k, dtype, hardware, workspace,
                                      small_only=False, strict_buffers=True)
    prior = ffn_grid_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    first = next(prior)
    program = _packed_v3_program(rows, n, k, hardware, workspace, base_only=True)
    if program is not None:
        yield from _prioritize_cube_program(_region_launch(program), first, prior)
        return
    yield first
    yield from prior


def _nested_steps(a, b):
    """Fit whole shorter transfers into each longer transfer."""
    return (a - a % b, b) if a >= b else (a, b - b % a)


def _batch_cube_launch(rows, n, k, units, l1, *, full_load=True):
    """Project BatchMatMulV3 common and full-A tiles to a persistent grid."""
    from .gemm_factors import batch_cube_tile

    if rows > _ASW_BASE_M or k >= _DETERMINISTIC_SPLIT_K_THRESHOLD:
        return None
    tm, tn, tk = batch_cube_tile(rows, n, units)
    if tn > n or k % tk:
        return None
    # DoCommonTiling splits L1 equally. Depth is a multiple of four
    # panels, with a minimum of one panel per slot.
    def steps(axis):
        depth = l1 // 2 // (_BF16_BYTES * axis * tk)
        return max(1, depth // 4 * 2)

    a, b = _nested_steps(steps(tm), steps(tn))
    slots = _OPERAND_BUFFER_DEPTH
    if full_load and 2 * tm * k * _BF16_BYTES <= l1 and n * k * _BF16_BYTES >= l1 * units:
        # AL1FullLoadTiling. M is one tile and K is panel aligned.
        # A fits half of L1, so the double-buffered B window still fits.
        a, slots = k // tk, 1
    if a % b or a * tk > k or (a * slots * tm + 2 * b * tn) * tk * _BF16_BYTES > l1:
        return None
    nt = math.ceil(n / tn)
    wm, wn = _persistent_worker_grid(1, nt, units)
    return _rectangular_cube_launch(k, tm, tn, tk, wm, wn, 1, math.ceil(nt / wn), a, b, slots)


def batch_tile_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Try the one-region BatchMatMulV3 tile on small persistent products."""
    prior = base_region_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    first = next(prior)
    units = hardware.num_compute_units
    proposal = None
    if first[0].algorithm == "resource_cube_tiled":
        proposal = _batch_cube_launch(rows, n, k, units, hardware.resource_by_role("l1_cache").size_bytes)
    ordered = (chain((first,), prior) if proposal is None
               else _prioritize_cube_program(proposal, first, prior))
    yield from _with_tied_ffn_grids(ordered, rows, n, k, units)


def _with_shifted_k(prior, rows, n, k):
    for calls in prior:
        launch, = calls
        if (launch.algorithm == "resource_cube_tiled"
                and rows % _CUBE_EXTENT == n % _CUBE_EXTENT == 0):
            p = launch.source_program
            if (p.split_k == 1 and p.single_core_k == k and not p.shift_inwards_outer_k
                    and can_shift_cann_k_group(k, p.base_k, p.a_l1_k_tiles, p.b_l1_k_tiles)):
                # The repeat is issued in full. The B L0 prefix is masked
                # before accumulation, leaving the logical operand K intact.
                yield (replace(launch, source_program=replace(p, shift_inwards_outer_k=True)),)
        yield calls


def shifted_k_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Offer inward-shifted K groups before their clipped counterparts."""
    prior = batch_tile_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    yield from _with_shifted_k(prior, rows, n, k)


def _intact_multicore_steps(tm, tn, tk, k, l1):
    """Keep both host windows intact, with A outside B in the persistent traversal."""
    if k % tk:
        return None
    stride = _OPERAND_BUFFER_DEPTH * tk * _BF16_BYTES
    if (tm * stride > _L0A_BYTES or tn * stride > _L0B_BYTES
            or tm * tn * _FP32_ACCUMULATOR_BYTES > _L0C_BYTES):
        return None
    a, b = _multicore_panel_counts(tm, tn, tk, k, l1)
    if min(a, b) < 1:
        return None
    a, b = _nested_steps(a, b)
    if a < b or a * tk > k or (a * tm + b * tn) * stride > l1 - MULTICORE_L1_RESERVE_BYTES:
        return None
    return a, b


def _fixed_tile_grids(rows, n, k, units, l1):
    """Run SPLIT_MN on the generic factor tile's two fixed output axes."""
    from .gemm_factors import cube_partitions, large_cube_factor_proposal, unique_cube_partition

    if rows <= _ASW_BASE_M or rows * n <= _MULTICORE_ELEMENTS_PER_AIC * units:
        return
    _, _, tm, tn, _ = large_cube_factor_proposal(rows, n, k, units)
    tk = 64
    steps = _intact_multicore_steps(tm, tn, tk, k, l1)
    if steps is None:
        return
    a, b = steps
    winner = unique_cube_partition(rows, n, units, tile=(tm, tn))
    for pair in cube_partitions(units):
        wm, wn, cm, cn = _multicore_grid(rows, n, k, tm, tn, pair, units)
        if a * tk == k and cm > 1 and cn > 1:
            continue
        yield pair == winner, _rectangular_cube_launch(
            k, tm, tn, tk, wm, wn, cm, cn, a, b, _OPERAND_BUFFER_DEPTH)


def fixed_grid_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Promote only a strict winner. Append other distinct full-core projections."""
    prior = batch_tile_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    first = next(prior)
    if isinstance(first[0].source_program, CannGemmTilePipelineProgram):
        yield first
        yield from _with_shifted_k(prior, rows, n, k)
        return
    grids = _fixed_tile_grids(rows, n, k, hardware.num_compute_units,
                              hardware.resource_by_role("l1_cache").size_bytes)
    remaining = {}
    winner = None
    for best, launch in grids:
        remaining[launch.source_program] = launch
        if best:
            winner = launch
    if winner is not None:
        del remaining[winner.source_program]
        ordered = _prioritize_cube_program(winner, first, prior)
    else:
        ordered = chain((first,), prior)
    for calls in _with_shifted_k(ordered, rows, n, k):
        yield calls
        program = calls[0].source_program
        if program in remaining:
            del remaining[program]
    yield from _with_shifted_k(((v,) for v in remaining.values()), rows, n, k)


def _generic_host_launch(rows, n, k, units):
    """Apply the ordinary host factors before redistributing the final spans."""
    from .gemm_factors import host_cube_factors

    factors = host_cube_factors(rows, n, k, units)
    if factors is None:
        return None
    wm, wn, tm, tn, tk, steps = factors
    local_m = math.ceil(_align_up(rows, _CUBE_EXTENT) / wm)
    local_n = math.ceil(n / wn)
    grid = _repack_cube_grid(rows, n, tm, tn, local_m, local_n, units)
    return _rectangular_cube_launch(k, tm, tn, tk, *grid, *steps)


def _small_host_launch(rows, n, k, units, l1):
    """Ascend C v8.5.0 Process, default GM operands and no SetFixSplit.

    Use the direct small-column or unique SPLIT_MN partition where defined.
    Only OTHERS reaches the generic tiler. Its final GetSingleShape uses
    the updated core counts without extra ND output alignment.
    """
    from .gemm_factors import unique_cube_partition

    if rows > _ASW_BASE_M or k >= _DETERMINISTIC_SPLIT_K_THRESHOLD:
        return None
    limit = _MULTICORE_ELEMENTS_PER_AIC * units
    if rows * n < limit:
        tile = _small_column_tile(rows, n, k, units, whole_strips=False)
        if tile is None:
            return None
        axes = 1, units
    elif rows >= _ASW_BASE_M and rows * n > limit:
        axes = unique_cube_partition(rows, n, units)
        if axes is None:
            return None
        tile = (128, 256, 64)
    else:
        return _generic_host_launch(rows, n, k, units)

    tm, tn, tk = tile
    steps = _intact_multicore_steps(tm, tn, tk, k, l1)
    if steps is None:
        return None
    grid = _multicore_grid(rows, n, k, tm, tn, axes, units)
    return _rectangular_cube_launch(k, tm, tn, tk, *grid, *steps, _OPERAND_BUFFER_DEPTH)


def host_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Try intact K panels with the persistent schedule's shifted or guarded N tail."""
    prior = fixed_grid_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    first = next(prior)
    if first[0].algorithm == "resource_cube_tiled":
        proposal = _small_host_launch(rows, n, k, hardware.num_compute_units,
                                      hardware.resource_by_role("l1_cache").size_bytes)
        if proposal is not None:
            yield from _prioritize_cube_program(proposal, first, prior)
            return
    yield first
    yield from prior


def _small_cube_override(prior, rows, n, k, units, propose):
    first = next(prior)
    if (rows <= _ASW_BASE_M and k < _DETERMINISTIC_SPLIT_K_THRESHOLD
            and first[0].algorithm == "resource_cube_tiled"):
        proposal = propose(rows, n, k, units)
        if proposal is not None:
            yield from _prioritize_cube_program(proposal, first, prior)
            return
    yield first
    yield from prior


def set_shape_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Try the MatMulV3 initialization before library-specific overrides."""
    prior = host_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    # MultiCoreMatmulTiling::SetShape sets singleM/N, leaving singleCoreM/N
    # unset. This forces OTHERS without reducing the available core count.
    yield from _small_cube_override(prior, rows, n, k, hardware.num_compute_units, _generic_host_launch)


def _mc2_local_tiling(rows, n, k, units):
    """AllGatherMatmul local rank, after the aligned small-M host checks.

    The two-rank 910B path disables L2 subdivision. The outer operator
    launches all AICs. Only usedCoreNum of them process local output.
    """
    # DoL2CacheTiling computes operand bytes in uint32 even on two ranks.
    # B is largest in this domain (M <= 128, N and K >= 256).
    if n * k * _BF16_BYTES >= 2**32:
        raise NotImplementedError("MC2 B size exceeds unsigned L2 tiling arithmetic")
    tm, tn, tk = _ASW_BASE_M, _ASW_BASE_N, 64
    # GetCubeTiling uses rankTileNum=1 for the local matrix.
    # The 0.9f branch on 24 cores covers at most 21 column tiles. Thus
    # a redistributed column never reaches the L0C or tail-rebalance caps.
    if math.ceil(n / tn) <= units * 0.9:
        width = n // units if rows < tm else math.ceil(n / units)
        tm, tn = _align_up(rows, _CUBE_EXTENT), _align_up(width, _CUBE_EXTENT)
        elements = _L0A_BYTES // (_OPERAND_BUFFER_DEPTH * _BF16_BYTES)
        limit = min(k, elements // max(tm, tn))
        alignment = 64 if limit > 64 else _CUBE_EXTENT
        tk = limit // alignment * alignment

    # UpdateDepth shortens both equal eight-panel depths by two at
    # a time. MC2 reserves 32 bytes and each window has two slots.
    panel = (tm + tn) * tk * _BF16_BYTES
    steps = min(4, (512 * 1024 - 32) // (_OPERAND_BUFFER_DEPTH * panel))
    return tm, tn, tk, min(units, math.ceil(n / tn)), steps


def _mc2_cube_launch(rows, n, k, units):
    """Transfer just the host factors to a standalone ND persistent program."""
    # No local tile can exceed the default width in this domain. Leave
    # larger inputs to the prior search without running MC2 arithmetic.
    if n > units * _ASW_BASE_N:
        return None
    tm, tn, tk, workers, steps = _mc2_local_tiling(rows, n, k, units)
    # Multi-block local workers rotate contiguous blocks and wait for
    # writeback. The standalone schedule cannot represent that ordering.
    if (workers * tn < n or tm > _align_up(rows, _CUBE_EXTENT)
            or k % tk or not steps or steps * tk > k):
        return None
    return _rectangular_cube_launch(k, tm, tn, tk, 1, workers, 1, 1, steps, steps, _OPERAND_BUFFER_DEPTH)


def mc2_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Transfer the MC2 local matrix tile only, without collective operations."""
    prior = set_shape_gemm_candidates(rows, n, k, dtype, hardware, workspace)
    yield from _small_cube_override(prior, rows, n, k, hardware.num_compute_units, _mc2_cube_launch)


def _small_column_tile(rows, n, k, units, *, whole_strips=True):
    """Ascend C v8.5.0 SPLIT_SMALL_MN, direct N partition on a 24-AIC 910B."""
    # GetMultiCoreScenario and the first branch of CalcMultiCoreBlockDimsSmallShape.
    # All other branches are outside this projection, including the bandwidth table.
    if rows > 128 or rows * n >= _MULTICORE_ELEMENTS_PER_AIC * units or n < 128 * units:
        return None
    tm = _align_up(rows, _CUBE_EXTENT)
    tn = min(256, _align_up(n // units, _CUBE_EXTENT))
    # UpdateBaseBlock takes a floor quotient before aligning N. The final
    # K cap allows two L0 panels. Strip-based searches further require
    # whole panels per 512-byte strip (e.g. a source K80 becomes K64).
    elements = _L0A_BYTES // (_OPERAND_BUFFER_DEPTH * _BF16_BYTES)
    limit = min(k, elements // max(tm, tn))
    tk = _strip_panel(limit) if whole_strips else limit // _CUBE_EXTENT * _CUBE_EXTENT
    return tm, tn, tk


def _cube_resources(rows, n, k, dtype, hardware, workspace, *, small_only, strict_buffers):
    if any(type(x) is not int for x in (rows, n, k, workspace)):
        raise TypeError("Cube dimensions and workspace must be integers")
    if min(rows, n, k) <= 0 or workspace < 0:
        raise ValueError("Cube dimensions must be positive and workspace nonnegative")
    units = hardware.num_compute_units
    if hardware.hardware_id != "ascend_910b" or units != 24 or dtype != "bf16":
        raise NotImplementedError("aligned Cube search requires BF16 on a 24-AIC 910B")
    shared = rows > _ASW_BASE_M
    if small_only and shared:
        raise NotImplementedError("aligned Cube search requires small M")
    if n < 256 or n % 128 or k % 256:
        raise NotImplementedError("aligned Cube search requires aligned N and K")
    # Direct use of this search bypasses the request adapter's memory check.
    data_bytes = _BF16_BYTES * (rows * (k + n) + n * k)
    available = hardware.resource_by_role("dram").size_bytes - data_bytes
    if available < 0:
        raise NotImplementedError("packed Cube operands exceed device memory")
    l1 = hardware.resource_by_role("l1_cache").size_bytes
    if (shared or strict_buffers) and not _has_910b_cube_buffers(hardware):
        raise NotImplementedError("rectangular Cube search requires 910B local buffer capacities")
    return units, l1, min(workspace, available)


def _cube_search(rows, n, k, dtype, hardware, workspace, *, small_only, disjoint=False,
                 factors=False, multicore=False, widened=False):
    units, l1, workspace = _cube_resources(rows, n, k, dtype, hardware, workspace,
                                           small_only=small_only, strict_buffers=disjoint or factors)
    shared = rows > _ASW_BASE_M
    if not shared:
        mixed = _packed_mixed_launch(rows, n, k, hardware, workspace)
        if mixed is not None:
            yield (mixed,)
            return
        if k >= _DETERMINISTIC_SPLIT_K_THRESHOLD:
            raise NotImplementedError("long K requires a supported mixed split and workspace")

    column_tile = _small_column_tile(rows, n, k, units) if multicore else None
    preferred = None
    if factors:
        from .gemm_factors import small_cube_factor_tile

        # The direct column partition is independent of the generic
        # factor proposal. Admit the latter to the search only if its
        # own panel and L1 footprint can implement the strip program.
        x, y, h = small_cube_factor_tile(rows, n, k, units, widened=widened)
        if _K_STRIP_BYTES % (h * _BF16_BYTES):
            if column_tile is None:
                raise NotImplementedError("Cube factor K panel must divide a 512-byte strip")
        elif _OPERAND_BUFFER_DEPTH * _K_STRIP_BYTES * (x + y) > l1:
            if column_tile is None:
                raise NotImplementedError("Cube factor tile exceeds double-buffered L1 strip capacity")
        else:
            preferred = x, y, h

    first = column_tile if column_tile is not None else preferred
    emitted = False
    rectangles = _aligned_cube_rectangles(rows, n, k, units, l1, disjoint=disjoint,
                                          preferred=preferred, column_tile=column_tile)
    for tm, tn, tk, wm, wn, cm, cn in rectangles:
        if not emitted and first is not None and (tm, tn, tk) != first:
            raise NotImplementedError("the proposed Cube factor tile has no legal window")
        # Wide factor tiles can require more than half of L1 on one side.
        combined = shared or (factors and _OPERAND_BUFFER_DEPTH * _K_STRIP_BYTES * max(tm, tn) > l1 // 2)
        for a, b, depth in _nested_l1_windows(k, tm, tn, tk, cm, cn, l1, shared=combined, disjoint=disjoint):
            emitted = True
            yield (_rectangular_cube_launch(k, tm, tn, tk, wm, wn, cm, cn, a, b, depth),)
    if not emitted:
        raise NotImplementedError("no aligned Cube windows fit the local buffers")


def _basic_l1_steps(span, tk, k, l1):
    """CalL1Tiling and UpdateL1TilingStepK for one BF16 operand."""
    steps = l1 // (2 * _OPERAND_BUFFER_DEPTH * span * tk * _BF16_BYTES)
    return _aligned_l1_steps(steps, tk, k)


def _basic_step_k_reduced(m, n, k):
    """OptimizeBasicKernelStepK checks element alignment only in alignFlag."""
    if m % 16384 == 0 or n % 16384 == 0 or m * n <= 32768 * 24:
        return False
    return (
        (m % 256 == n % 256 == k % 256 == 0 and min(m, n) >= 768 and k & (k - 1) != 0)
        or (10368 <= m <= 18000 and 1280 <= n <= 5120 and 1280 <= k <= 5120)
        or (1280 <= min(m, n) and max(m, n) <= 5120 and 13788 <= k <= 19304)
        or (320000 <= m <= 380000 and 960 <= n <= 3500 and 1280 <= k <= 3328))


def _packed_v3_program(m, n, k, hardware, workspace, *, base_only=False):
    """Packed BF16 ND A @ B.T, no bias, 24-core MatMulV3 without overrides.

    ops-nn 9f8a66e, matmul_v3_base_tiling.cpp. In ALL mode a rejected
    short-K split leaves the basic tiling in place. An accepted split
    outside the pipeline ABI cannot use that tiling. The constructor
    with external tiling storage defaults to BASE and stops at L2 tiling.
    """
    if type(base_only) is not bool:
        raise TypeError("base_only must be boolean")
    units = hardware.num_compute_units
    if (m < 128 or not 128 <= n <= units * 3072 or n % 128
            or not 1024 <= k <= _MATMUL_V3_ND2NZ_ON_THE_FLY_LIMIT or k % 128
            or workspace < _MATMUL_V3_RPC_BYTES or hardware.l2_size_bytes != 192 * 1024**2):
        return None
    # GetMoreArgs calls GetNd2nzB even for a 256-byte aligned K. The
    # vector layout conversion and its B workspace are not in this ABI.
    if k == 16384 and 4096 <= m <= 4480 and n >= 7168:
        return None
    if k >= _DETERMINISTIC_SPLIT_K_THRESHOLD:
        if base_only:
            return None
        layout = _single_core_layout(m, n, units)
        if layout is None:
            return None
        return _single_core_program(m, n, k, layout, hardware, workspace)
    # At 128 rows the long-K host partition above overwrites GetV2Tiling
    # with a full base-M stripe. The short-K path still needs that opaque
    # incremental tiling, and smaller M cannot fill the pipeline's base M.
    if m == 128 or not _has_910b_cube_buffers(hardware):
        return None
    tm, tn = _basic_block_shape(m, n)
    tk = 64
    # DoBasicTiling retiles narrow outputs even with enough initial blocks.
    if min(m, n) < 256 or (_align_up(m, 128) // tm) * (_align_up(n, 256) // tn) < units:
        tm, tn, tk = _small_basic_tile(m, n, units)
    # GetMoreArgs checks a 256-byte stride (128 BF16 elements). The
    # pipeline also requires whole panels of the selected base K.
    if k % tk:
        return None

    # CalL1Tiling precedes OptimizeLoadBalanceBasicKernel. Each half of
    # L1 holds two buffers. The larger step must span whole smaller steps.
    l1 = hardware.resource_by_role("l1_cache").size_bytes
    a_steps, b_steps = _nested_steps(_basic_l1_steps(tm, tk, k, l1), _basic_l1_steps(tn, tk, k, l1))
    if max(a_steps, b_steps) * tk > k:
        return None
    mt, nt = math.ceil(m / tm), math.ceil(n / tn)
    balance = tm * tn == 32768 and tk == 64
    if balance and mt * nt < 4 * units:
        mt = _align_up(mt * nt, units) // nt
        tm = _align_up(math.ceil(m / mt), _CUBE_EXTENT)
    elif balance and m <= 672:
        tm = _align_up(math.ceil(m / mt), _CUBE_EXTENT)
    mt = math.ceil(m / tm)
    if mt * nt < units:
        return None

    schedule = find_cann_matmul_v3_l2_region_schedule(
        m, n, k, tm, tn, units, hardware.l2_size_bytes, transpose_b=True)
    # CalcTile runs only above the capacity limit. A single full region
    # therefore denotes no cache split, as does an empty search.
    cache_split = schedule is not None and schedule[:2] != (1, 1)
    if (k == 1536 and min(m, n) == 384 and max(m, n) >= 49152
            and m % 128 == 0 and 4 * m * n <= hardware.l2_size_bytes * 0.65):
        # The special MKN and NKM kernels bypass the ordinary edge checks.
        return None
    # IsSupportSingleCoreSplitK checks both uncached large products and
    # transposed weights with a power-of-two K stride prone to conflicts.
    split_work = (not cache_split and m * k >= 5 * 384**2 and n >= 1024
                  and m >= 384 and m * n >= 1024 * 384 * units)
    stride_conflict = k % 16384 == 0 and 1280 <= min(m, n) and max(m, n) <= 8192
    if not base_only and (split_work or stride_conflict):
        layout = _single_core_layout(m, n, units)
        if layout is not None:
            return _single_core_program(m, n, k, layout, hardware, workspace)
    if base_only and not cache_split:
        # BASE preserves the matrix extents initialized by DoL2CacheTiling
        # both below the L2 threshold and when CalcTile finds no split.
        schedule = 1, 1, mt, nt
    elif not cache_split:
        # DoL2CacheTiling in ALL mode prescribes this block even if the
        # conflict-constrained search has no legal split.
        mb, nb = min(4, mt), min(units // 4, nt)
        schedule = math.ceil(mt / mb), math.ceil(nt / nb), mb, nb
    if tm * tn == 32768 and tk == 64 and _basic_step_k_reduced(m, n, k):
        a_steps = b_steps = 4
    return _region_program(k, units, tm, tn, tk, schedule,
                           _OPERAND_BUFFER_DEPTH, a_steps, b_steps)


def _region_launch(program):
    return LaunchConfig("cube_asw_reference", (program.aic_workers, 1, 1), (1, 1, 1),
        TilingSpec(tile_shape=dict(m=program.base_m, n=program.base_n, k=program.base_k),
                   pipeline_depth=_OPERAND_BUFFER_DEPTH, split_k=1),
        parameters=_parameters(), execution_variant="gemm", source_program=program)


def partitioned_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Use aligned L1 windows for one base M tile and ASW programs beyond it."""
    candidates = aligned_cube_gemm_candidates if rows <= _ASW_BASE_M else implementation_gemm_candidates
    yield from candidates(rows, n, k, dtype, hardware, workspace)


def implementation_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Add CANN single-core split-K and ASW to the independent Cube programs.

    Prefer source-defined partitions before the original ASW capacity
    reference and the rectangular program. V2/V3 dispatch is unknown.
    """
    if hardware.num_compute_units != 24:
        raise NotImplementedError("the ASW region program is bound to 24 AICs")
    rectangles = _ranked_cube_launches(rows, n, k, dtype, hardware, workspace)
    base = next(rectangles)
    if isinstance(base[0].source_program, CannGemmTilePipelineProgram):
        yield base
        return
    selected = _packed_v3_program(rows, n, k, hardware, workspace)
    if isinstance(selected, CannGemmTilePipelineProgram):
        # K chunks are accumulated within each AIC. Paired vector cores
        # convert the result in the same submission, with no external split.
        yield (LaunchConfig("cann_matmul_v3_single_core_split_k", (selected.aic_workers, 1, 1),
            (1, 1, 1), TilingSpec(tile_shape=dict(m=selected.base_m, n=selected.base_n, k=selected.base_k),
            pipeline_depth=_OPERAND_BUFFER_DEPTH, split_k=1), parameters=_parameters(aiv_mixed=True),
            execution_variant="gemm", source_program=selected),)
    elif selected is not None:
        yield (_region_launch(selected),)
    units = hardware.num_compute_units
    l1 = hardware.resource_by_role("l1_cache").size_bytes
    tm, tn, tk = derive_cann_matmul_v3_asw_macro_tile(n, 64, l1)
    if (k % tk == 0 and rows >= tm and n >= tn
            and math.ceil(rows / tm) * math.ceil(n / tn) >= units
            and 2 * _OPERAND_BUFFER_DEPTH * max(tm, tn) * tk * _BF16_BYTES <= l1):
        # Total work can fill the machine even if the last region is too
        # narrow for the source conflict bound on one of its two axes.
        schedule = find_cann_matmul_v3_l2_region_schedule(
            rows, n, k, tm, tn, units, hardware.l2_size_bytes)
        if schedule is not None:
            program = _asw_region_program(k, units, hardware, tm, tn, tk, schedule)
            if program != selected:
                yield (_region_launch(program),)
    yield base
    yield from rectangles
    # Keep the source-backed legacy MatMulV2 narrow-M program available after
    # the general Cube candidates.  The program is deliberately not promoted
    # because its source family is narrower than the generic implementation
    # domain and no independent dispatch rule establishes it as the default.
    for narrow in _legacy_v2_narrow_programs(rows, n, k, hardware):
        yield (narrow,)
    # The key-98513 source family keeps the same N bindings for a dynamic
    # M tail, but uses the physical M16 control shape and a 512-K descriptor
    # window. It is separate from the full-A family and remains appended.
    for narrow_dynamic in _legacy_v2_narrow_dynamic_m_programs(
            rows, n, k, hardware):
        yield (narrow_dynamic,)
    # Keep the source-backed full-A key-99011 family available after the
    # general Cube candidates.  Full-A residency is admitted only from the
    # physical L1 fit rule above, never from observed duration or error.
    for full_a in _legacy_v2_full_a_programs(rows, n, k, hardware):
        yield (full_a,)
