"""Shared CANN Fused Infer Attention tile and vector work counts."""

from dataclasses import dataclass
import math


_FP32_VECTOR_BUFFER_ELEMENTS = 8192
_FP32_BLOCK_ELEMENTS = 8
_FP32_REPEAT_ELEMENTS = 64


def _align(value, alignment):
    if value <= 0 or alignment <= 0:
        raise ValueError("910B FlashAttention alignment inputs must be positive")
    return ((value + alignment - 1) // alignment) * alignment


def fia_mmad_score_elements(rows, kv_columns, *, is_mla):
    """Score matrix extent used by the CANN decode QK and PV MMADs."""
    # Regular BF16 FIA passes valid KV columns as QK.n and PV.k. Both
    # execute the final 16-element Cube fractal even for a shorter tail.
    cube_columns = kv_columns if is_mla else _align(kv_columns, 16)
    return _align(rows, 16) * cube_columns


def _vector_row_chunks(rows, columns, *, softmax_with_brc):
    """Return source-defined row chunks fitting the 32-KiB FP32 buffer."""

    rows_per_chunk = _FP32_VECTOR_BUFFER_ELEMENTS // columns
    if not softmax_with_brc:
        rows_per_chunk = (
            rows_per_chunk // _FP32_BLOCK_ELEMENTS * _FP32_BLOCK_ELEMENTS)
    if rows_per_chunk <= 0:
        raise ValueError(
            "910B FlashAttention Vector row chunk has no buffer capacity")
    rows_per_chunk = min(rows_per_chunk, rows)
    full_chunks, tail_rows = divmod(rows, rows_per_chunk)
    chunks = [rows_per_chunk] * full_chunks
    if tail_rows:
        chunks.append(tail_rows)
    if not chunks or sum(chunks) != rows:
        raise AssertionError(
            "910B FlashAttention Vector row chunks do not conserve rows")
    return tuple(chunks)


def regular_fia_exp_elements(rows, score_columns, *, softmax_with_brc):
    """Two FP32 Exp calls in the v220 non-basic ND update."""
    # The score mask uses the padded matrix. The running-max delta uses
    # reduceSize (a 32-byte FP32 block per row) or srcM on the M1 path.
    state_columns = _FP32_BLOCK_ELEMENTS if softmax_with_brc else 1
    return rows * (score_columns + state_columns)


def _row_div_intrinsic_count(rows, actual_columns):
    """Return the literal ``vector_common.h::RowDivs`` Div call count."""

    full_repeats, tail_columns = divmod(
        actual_columns, _FP32_REPEAT_ELEMENTS)
    return min(full_repeats, rows) + int(tail_columns > 0)


def _brcb_physical_operations(rows):
    """Return elements written by the source Brcb repeat geometry."""

    if rows <= 0:
        raise ValueError("Brcb rows must be positive")
    return math.ceil(rows / 8) * 8 * 8


@dataclass(frozen=True)
class _GqaOutputWork:
    vec1_stat_operations: int
    vec1_stat_bytes: int
    vec2_generic: int
    vec2_div: int
    vec2_div_invocations: int
    vec2_write_bytes: int
    vec2_queue_lifetimes: int


def regular_fia_output_work(rows, head_dim, output_columns, *, first, last,
                            split, softmax_with_brc):
    """CANN FiaBlockVecNonQuant's statistics publication and Vec2 output."""
    padded = rows * output_columns
    actual = rows * head_dim
    # Every output chunk casts to BF16 or copies its FP32 accumulator
    # into VECOUT before the MTE3 store.
    generic = padded
    if not first:
        generic += actual + padded  # RowMuls(previous), then Add(current).
    output_chunks = _vector_row_chunks(
        rows, output_columns, softmax_with_brc=softmax_with_brc)
    if not softmax_with_brc:
        # The update broadcasts exp, and the final division broadcasts sum.
        broadcasts = int(not first) + int(last)
        generic += broadcasts * sum(
            _brcb_physical_operations(chunk) for chunk in output_chunks)
    stats = last and split
    if last:
        writes = actual * (4 if split else 2)
    else:
        writes = padded * 4
    return _GqaOutputWork(
        vec1_stat_operations=(2 * _brcb_physical_operations(rows)
                              if stats and not softmax_with_brc else 0),
        vec1_stat_bytes=2 * rows * _FP32_BLOCK_ELEMENTS * 4 if stats else 0,
        vec2_generic=generic,
        vec2_div=actual if last else 0,
        vec2_div_invocations=sum(_row_div_intrinsic_count(chunk, head_dim)
                                 for chunk in output_chunks) if last else 0,
        vec2_write_bytes=writes,
        vec2_queue_lifetimes=len(output_chunks) * (2 + int(not first)),
    )
