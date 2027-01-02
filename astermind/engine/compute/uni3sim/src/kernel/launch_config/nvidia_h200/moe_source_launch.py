"""Versioned vLLM expert source bindings for H200."""

from astermind.engine.compute.uni3sim.src.kernel.launch_config import moe_source_sm90 as sm90
from astermind.engine.compute.uni3sim.src.kernel.launch_config.moe_source_sm90 import moe_alignment_capacity


_DEVICE = "nvidia_h200"


def source_moe_config(tokens, local_experts, intermediate):
    return sm90.source_moe_config(_DEVICE, tokens, local_experts, intermediate)


def modular_expert_map_elements(shape, attributes):
    return sm90.modular_expert_map_elements(_DEVICE, shape, attributes)


def select_modular_expert_map_launch(elements, role):
    return sm90.select_modular_expert_map_launch(_DEVICE, elements, role)


def select_source_moe_recipe(shape, attributes, hardware):
    return sm90.select_source_moe_recipe(_DEVICE, shape, attributes, hardware)


def select_source_expert_launch_recipe(shape, dtype, attributes, hardware):
    return sm90.select_source_expert_launch_recipe(_DEVICE, shape, dtype, attributes, hardware)


def source_fp8_moe_config(tokens, local_experts, intermediate):
    return sm90.source_fp8_moe_config(_DEVICE, tokens, local_experts, intermediate)


def select_source_moe_launch(shape, dtype, variant, attributes, hardware):
    return sm90.select_source_moe_launch(_DEVICE, shape, dtype, variant, attributes, hardware)


# Device-specific compiled program evidence stays with its measured target.
def observed_operand_shared_work(dtype, variant, assignment_mode, tiling, group_m,
                                 threads, shared_bytes, registers_per_thread,
                                 static_shared_bytes):
    """Compiled one-panel HMMA shared work; no duration or service rate.

    Tuples hold per-K read/write, prologue write, full-tile output read bound
    and output write bytes per CTA. Evidence: triton_operand_shared_work_sm90.json.
    """
    if assignment_mode not in ("naive", "aligned"):
        raise ValueError("shared work requires a known source assignment mode")
    if dtype != "bf16" or tiling.pipeline_depth != 1:
        return None
    observed = {
        ('w1', 'aligned', 16, 128, 128, 1, 128, 36864, 97, 0): (49152, 36864, 36864, 4096, 4096),
        ('w1', 'aligned', 16, 256, 128, 1, 256, 69632, 98, 0): (98304, 69632, 69632, 8192, 8192),
        ('w1', 'aligned', 16, 64, 128, 16, 128, 20480, 63, 0): (32768, 20480, 20480, 2048, 2048),
        ('w1', 'aligned', 16, 64, 256, 1, 128, 40960, 96, 0): (65536, 40960, 40960, 2048, 2048),
        ('w1', 'naive', 16, 64, 128, 16, 128, 20480, 64, 0): (32768, 20480, 20480, 2048, 2048),
        ('w2', 'aligned', 16, 128, 128, 1, 128, 36864, 99, 0): (49152, 36864, 36864, 4096, 4096),
        ('w2', 'aligned', 16, 256, 128, 1, 256, 69632, 100, 0): (98304, 69632, 69632, 8192, 8192),
        ('w2', 'aligned', 16, 64, 128, 16, 128, 20480, 64, 0): (32768, 20480, 20480, 2048, 2048),
        ('w2', 'aligned', 16, 64, 256, 1, 128, 40960, 94, 0): (65536, 40960, 40960, 2048, 2048),
    }
    tile = tiling.tile_shape
    key = (variant, assignment_mode, tile["m"], tile["n"], tile["k"], group_m,
           threads, shared_bytes, registers_per_thread, static_shared_bytes)
    return observed[key] if key in observed else None


def observed_matrix_preparation_issue(dtype, variant, assignment_mode, tiling, group_m,
                                      threads, shared_bytes, registers_per_thread,
                                      static_shared_bytes):
    """Unpredicated post-wait issue before first HGMMA per physical K tile.

    Evidence: triton_matrix_preparation_issue_sm90.json. No latency or rate.
    """
    if assignment_mode not in ("naive", "aligned"):
        raise ValueError("matrix preparation requires a known assignment mode")
    if dtype != "bf16":
        return None
    observed = {
        ('w1', 'aligned', 128, 128, 64, 1, 256, 98304, 116, 0): (43, 2),
        ('w1', 'aligned', 128, 128, 64, 16, 256, 98304, 116, 0): (43, 2),
        ('w1', 'aligned', 128, 256, 64, 16, 256, 196608, 210, 0): (47, 2),
        ('w1', 'aligned', 128, 256, 64, 32, 256, 196608, 210, 0): (47, 2),
        ('w1', 'aligned', 64, 128, 128, 1, 256, 196608, 80, 0): (31, 2),
        ('w1', 'aligned', 64, 128, 64, 1, 128, 73728, 120, 0): (29, 2),
        ('w1', 'aligned', 64, 128, 64, 1, 256, 73728, 64, 0): (25, 2),
        ('w2', 'aligned', 128, 128, 64, 1, 256, 98304, 116, 0): (43, 2),
        ('w2', 'aligned', 128, 128, 64, 16, 256, 98304, 116, 0): (43, 2),
        ('w2', 'aligned', 128, 256, 64, 1, 256, 196608, 214, 0): (47, 2),
        ('w2', 'aligned', 128, 256, 64, 16, 256, 196608, 214, 0): (47, 2),
        ('w2', 'aligned', 128, 256, 64, 32, 256, 196608, 214, 0): (47, 2),
        ('w2', 'aligned', 64, 128, 128, 1, 256, 196608, 94, 0): (41, 2),
        ('w2', 'aligned', 64, 128, 64, 1, 128, 73728, 122, 0): (25, 2),
        ('w2', 'aligned', 64, 128, 64, 1, 256, 73728, 64, 0): (26, 2),
    }
    tile = tiling.tile_shape
    if (tiling.pipeline_depth is None
            or shared_bytes != tiling.pipeline_depth * 2 * (tile["m"]+tile["n"]) * tile["k"]):
        return None
    key = (variant, assignment_mode, tile["m"], tile["n"], tile["k"], group_m,
           threads, shared_bytes, registers_per_thread, static_shared_bytes)
    return observed[key] if key in observed else None


def observed_startup_entry_issue(dtype, variant, assignment_mode, tiling, group_m, threads,
                                  shared_bytes, registers_per_thread,
                                  static_shared_bytes):
    """Conservative compiled entry issue before first LDGSTS, never time.

    Complete program-mode/physical signatures must bind one unique count.
    Predicated instructions are omitted; verified straight-line callees count on every call edge.
    Evidence: references/triton_startup_caller_issue_sm90.json.
    """
    if assignment_mode not in ("naive", "aligned"):
        raise ValueError("startup issue requires a known source assignment mode")
    if dtype != "bf16":
        return None
    observed = {
        ('w1', 'aligned', 16, 64, 64, 1, 128, 40960, 54, 0): 255,
        ('w1', 'aligned', 16, 64, 128, 1, 128, 40960, 64, 0): 352,
        ('w1', 'aligned', 16, 64, 128, 1, 128, 61440, 64, 0): 346,
        ('w1', 'aligned', 16, 64, 128, 16, 128, 20480, 63, 0): 351,
        ('w1', 'aligned', 16, 64, 256, 1, 128, 40960, 96, 0): 493,
        ('w1', 'aligned', 16, 64, 256, 16, 128, 81920, 106, 0): 541,
        ('w1', 'aligned', 16, 128, 64, 1, 128, 55296, 75, 0): 356,
        ('w1', 'aligned', 16, 128, 128, 1, 128, 36864, 97, 0): 561,
        ('w1', 'aligned', 16, 128, 128, 1, 128, 147456, 98, 0): 536,
        ('w1', 'aligned', 16, 128, 128, 1, 256, 73728, 64, 0): 363,
        ('w1', 'aligned', 16, 128, 128, 16, 256, 73728, 64, 0): 363,
        ('w1', 'aligned', 16, 128, 128, 64, 128, 73728, 98, 0): 529,
        ('w1', 'aligned', 16, 128, 128, 64, 256, 73728, 64, 0): 365,
        ('w1', 'aligned', 16, 256, 128, 1, 256, 69632, 98, 0): 552,
        ('w1', 'aligned', 32, 64, 128, 1, 128, 49152, 71, 0): 360,
        ('w1', 'aligned', 32, 64, 128, 1, 128, 98304, 72, 0): 450,
        ('w1', 'aligned', 32, 128, 64, 1, 128, 40960, 99, 0): 360,
        ('w1', 'aligned', 32, 128, 128, 64, 128, 81920, 128, 0): 552,
        ('w1', 'aligned', 64, 128, 64, 1, 128, 73728, 120, 0): 376,
        ('w1', 'aligned', 64, 128, 64, 1, 256, 73728, 64, 0): 303,
        ('w1', 'aligned', 64, 128, 128, 1, 256, 196608, 80, 0): 344,
        ('w1', 'aligned', 128, 128, 64, 1, 256, 98304, 116, 0): 312,
        ('w1', 'aligned', 128, 128, 64, 16, 256, 98304, 116, 0): 313,
        ('w1', 'aligned', 128, 256, 64, 16, 256, 196608, 210, 0): 419,
        ('w1', 'aligned', 128, 256, 64, 32, 256, 196608, 210, 0): 419,
        ('w1', 'naive', 16, 32, 64, 1, 128, 18432, 39, 0): 195,
        ('w1', 'naive', 16, 64, 64, 1, 128, 30720, 54, 0): 243,
        ('w1', 'naive', 16, 64, 64, 1, 128, 40960, 54, 0): 252,
        ('w1', 'naive', 16, 64, 128, 1, 128, 61440, 64, 0): 357,
        ('w1', 'naive', 16, 64, 128, 16, 128, 20480, 64, 0): 354,
        ('w1', 'naive', 16, 128, 64, 1, 128, 36864, 78, 0): 362,
        ('w1', 'naive', 16, 128, 64, 1, 128, 55296, 78, 0): 340,
        ('w1', 'naive', 16, 128, 128, 16, 128, 147456, 95, 0): 533,
        ('w2', 'aligned', 16, 64, 64, 1, 128, 40960, 56, 0): 263,
        ('w2', 'aligned', 16, 64, 128, 1, 128, 40960, 72, 0): 364,
        ('w2', 'aligned', 16, 64, 128, 1, 128, 61440, 72, 0): 361,
        ('w2', 'aligned', 16, 64, 128, 16, 128, 20480, 64, 0): 361,
        ('w2', 'aligned', 16, 64, 256, 1, 128, 40960, 94, 0): 534,
        ('w2', 'aligned', 16, 64, 256, 16, 128, 81920, 108, 0): 557,
        ('w2', 'aligned', 16, 128, 64, 1, 128, 55296, 77, 0): 363,
        ('w2', 'aligned', 16, 128, 128, 1, 128, 36864, 99, 0): 567,
        ('w2', 'aligned', 16, 128, 128, 1, 128, 147456, 100, 0): 582,
        ('w2', 'aligned', 16, 128, 128, 1, 256, 73728, 64, 0): 370,
        ('w2', 'aligned', 16, 128, 128, 16, 256, 73728, 64, 0): 371,
        ('w2', 'aligned', 16, 128, 128, 64, 128, 73728, 100, 0): 552,
        ('w2', 'aligned', 16, 128, 128, 64, 256, 73728, 64, 0): 371,
        ('w2', 'aligned', 16, 256, 128, 1, 256, 69632, 100, 0): 557,
        ('w2', 'aligned', 32, 64, 128, 1, 128, 49152, 80, 0): 372,
        ('w2', 'aligned', 32, 64, 128, 1, 128, 98304, 80, 0): 472,
        ('w2', 'aligned', 32, 128, 64, 1, 128, 40960, 102, 0): 372,
        ('w2', 'aligned', 32, 128, 128, 64, 128, 81920, 135, 0): 565,
        ('w2', 'aligned', 64, 128, 64, 1, 128, 73728, 122, 0): 395,
        ('w2', 'aligned', 64, 128, 64, 1, 256, 73728, 64, 0): 294,
        ('w2', 'aligned', 64, 128, 128, 1, 256, 196608, 94, 0): 358,
        ('w2', 'aligned', 128, 128, 64, 1, 256, 98304, 116, 0): 326,
        ('w2', 'aligned', 128, 128, 64, 16, 256, 98304, 116, 0): 327,
        ('w2', 'aligned', 128, 256, 64, 1, 256, 196608, 214, 0): 414,
        ('w2', 'aligned', 128, 256, 64, 16, 256, 196608, 214, 0): 415,
        ('w2', 'aligned', 128, 256, 64, 32, 256, 196608, 214, 0): 415,
        ('w2', 'naive', 16, 32, 64, 1, 128, 18432, 39, 0): 198,
        ('w2', 'naive', 16, 64, 64, 1, 128, 30720, 54, 0): 245,
        ('w2', 'naive', 16, 64, 64, 1, 128, 40960, 54, 0): 254,
        ('w2', 'naive', 16, 64, 128, 1, 128, 61440, 64, 0): 360,
        ('w2', 'naive', 16, 128, 128, 16, 128, 147456, 96, 0): 571,

    }
    tile = tiling.tile_shape
    signature = (variant, assignment_mode, tile["m"], tile["n"], tile["k"], group_m, threads,
        shared_bytes, registers_per_thread, static_shared_bytes)
    return observed[signature] if signature in observed else None


def observed_operand_pipeline_depth(shape, dtype, tiling, group_m, threads, shared_bytes,
                                    *, registers_per_thread=None, static_shared_bytes=None):
    """Bind a static instruction ring or matching bundled source stages."""
    if dtype != "bf16":
        return None
    # Compiled HMMA rings differ from newer bundled stage directives.
    # Discrete evidence: references/triton_bf16_bm{16,32}_operand_ring_sm90.json.
    observed_rings = {
        (16, 32, 64, 1, 128, 18432, 39, 0): 3,
        (16, 64, 128, 1, 128, 61440, 64, 0): 3,
        (16, 64, 64, 1, 128, 40960, 54, 0): 4,
        (16, 64, 64, 1, 128, 30720, 54, 0): 3,
        (16, 128, 64, 1, 128, 55296, 78, 0): 3,
        (16, 128, 64, 1, 128, 55296, 77, 0): 3,
        (16, 128, 64, 1, 128, 36864, 78, 0): 2,
        (16, 128, 64, 1, 128, 36864, 77, 0): 2,
        (16, 64, 128, 16, 128, 20480, 63, 0): 1,
        (16, 64, 128, 16, 128, 20480, 64, 0): 1,
        (16, 64, 128, 1, 128, 61440, 72, 0): 3,
        (16, 128, 128, 1, 128, 36864, 97, 0): 1,
        (16, 128, 128, 1, 128, 36864, 99, 0): 1,
        (16, 256, 128, 1, 256, 69632, 98, 0): 1,
        (16, 256, 128, 1, 256, 69632, 100, 0): 1,
        (16, 64, 256, 1, 128, 40960, 96, 0): 1,
        (16, 64, 256, 1, 128, 40960, 94, 0): 1,
        (16, 64, 128, 1, 128, 40960, 64, 0): 2,
        (16, 64, 128, 1, 128, 40960, 72, 0): 2,
        (16, 128, 128, 64, 256, 73728, 64, 0): 2,
        (32, 256, 128, 16, 128, 73728, 233, 0): 1,
        (32, 256, 128, 16, 128, 73728, 237, 0): 1,
        (32, 64, 128, 1, 128, 49152, 71, 0): 2,
        (32, 64, 128, 1, 128, 49152, 80, 0): 2,
        (16, 64, 64, 1, 128, 40960, 56, 0): 4,
        (16, 64, 256, 16, 128, 81920, 106, 0): 2,
        (16, 64, 256, 16, 128, 81920, 108, 0): 2,
        (16, 128, 64, 1, 128, 55296, 75, 0): 3,
        (16, 128, 128, 1, 128, 147456, 98, 0): 4,
        (16, 128, 128, 1, 128, 147456, 100, 0): 4,
        (16, 128, 128, 1, 256, 73728, 64, 0): 2,
        (16, 128, 128, 16, 128, 147456, 95, 0): 4,
        (16, 128, 128, 16, 128, 147456, 96, 0): 4,
        (16, 128, 128, 16, 256, 73728, 64, 0): 2,
        (16, 128, 128, 64, 128, 73728, 98, 0): 2,
        (16, 128, 128, 64, 128, 73728, 100, 0): 2,
        (32, 64, 128, 1, 128, 98304, 72, 0): 4,
        (32, 64, 128, 1, 128, 98304, 80, 0): 4,
        (32, 128, 64, 1, 128, 40960, 99, 0): 2,
        (32, 128, 64, 1, 128, 40960, 102, 0): 2,
        (32, 128, 128, 64, 128, 81920, 128, 0): 2,
        (32, 128, 128, 64, 128, 81920, 135, 0): 2,
    }
    signature = (*tuple(tiling.tile_shape[name] for name in ("m", "n", "k")),
        group_m, threads, shared_bytes, registers_per_thread, static_shared_bytes)
    if signature in observed_rings:
        return observed_rings[signature]
    bm, bn, bk, source_group, warps, stages = source_moe_config(
        shape["tokens"], shape["experts"], shape["intermediate"])
    if (tuple(tiling.tile_shape[name] for name in ("m", "n", "k")) != (bm, bn, bk)
            or group_m != source_group or threads != warps * 32
            or shared_bytes != stages * (bm + bn) * bk * 2):
        return None
    return stages


def observed_output_relayout_bytes(dtype, tiling, threads, shared_bytes,
                                   registers_per_thread, static_shared_bytes):
    """Return full-tile shared write+read bytes for compiled SS output layout.

    Static evidence: triton_bf16_output_shared_relayout_sm90.json. Predicate
    masks apply to global stores after this complete shared redistribution.
    """
    tm, tn, tk = (tiling.tile_shape[name] for name in ("m", "n", "k"))
    signature = (tm, tn, tk, threads, shared_bytes, registers_per_thread, static_shared_bytes)
    supported = {
        (128, 128, 64, 256, 98304, 116, 0),
        (128, 256, 64, 256, 196608, 210, 0),
        (128, 256, 64, 256, 196608, 214, 0),
    }
    if dtype != "bf16" or signature not in supported:
        return None
    return 2 * tm * tn * 2


def source_output_conversion_warp_instructions(dtype, tiling):
    """Return the packed BF16 output-conversion issue lower bound per CTA."""
    if dtype != "bf16":
        return None
    tm, tn, _ = (tiling.tile_shape[name] for name in ("m", "n", "k"))
    if tm * tn % 64:
        raise ValueError("BF16 output tile does not fill packed warp instructions")
    return tm * tn // 64


def observed_output_conversion_warp_instructions(dtype, tiling, threads, shared_bytes,
                                                 registers_per_thread, static_shared_bytes):
    """Return packed FP32-to-BF16 warp instructions before shared relayout."""
    if observed_output_relayout_bytes(dtype, tiling, threads, shared_bytes,
                                      registers_per_thread, static_shared_bytes) is None:
        return None
    return source_output_conversion_warp_instructions(dtype, tiling)
