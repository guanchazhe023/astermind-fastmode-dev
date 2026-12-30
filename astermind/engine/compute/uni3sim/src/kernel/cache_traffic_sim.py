"""
Python wrapper for the C LRU simulation library (lru_sim.so).

Provides the validated combined GEMM/MoE simulations used by predictors.
Typical performance: ~100M cache ops/s on single core.
"""

from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import has_prediction_preparation, runtime_lru_cache, RuntimeCache
from astermind.engine.compute.uni3sim.src.kernel.launch_config.cann_gemm_schedule import cann_gemm_k_panel_loads
from contextvars import ContextVar
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import can_shift_cann_k_group, gemm_raster_shape
import ctypes
import dataclasses
import functools
import os
import numpy as np

# Load shared library
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_lib_path = os.path.join(_project_root, "build", "lru_sim.so")
_lib = ctypes.CDLL(_lib_path)


_lib.simulate_lru_trace.restype = None
_lib.simulate_lru_trace.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),  # physical object keys [access_count]
    ctypes.POINTER(ctypes.c_int32),   # object sizes [access_count]
    ctypes.c_int32,                   # access_count
    ctypes.c_int64,                   # capacity_bytes
    ctypes.POINTER(ctypes.c_int64),   # out[requested_bytes, miss_bytes]
]

_lib.simulate_lru_trace_accounted.restype = None
_lib.simulate_lru_trace_accounted.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),  # physical object keys [access_count]
    ctypes.POINTER(ctypes.c_int32),   # object sizes [access_count]
    ctypes.POINTER(ctypes.c_uint8),   # accesses included in returned traffic
    ctypes.c_int32,                   # access_count
    ctypes.c_int64,                   # capacity_bytes
    ctypes.POINTER(ctypes.c_int64),   # out[requested_bytes, miss_bytes]
]

_lib.simulate_lru_trace_stateful.restype = None
_lib.simulate_lru_trace_stateful.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),  # physical object keys [access_count]
    ctypes.POINTER(ctypes.c_int32),   # object sizes [access_count]
    ctypes.POINTER(ctypes.c_uint8),   # 0=read, 1=write
    ctypes.POINTER(ctypes.c_uint8),   # accesses included in returned traffic
    ctypes.c_int32,                   # access_count
    ctypes.c_int64,                   # capacity_bytes
    ctypes.c_int64,                   # anonymous initial dirty occupancy
    ctypes.POINTER(ctypes.c_int64),   # out[request, miss, writeback, dirty, anonymous]
]

_lib.simulate_lru_trace_stateful_dual_accounted.restype = None
_lib.simulate_lru_trace_stateful_dual_accounted.argtypes = [
    ctypes.POINTER(ctypes.c_uint64),  # physical object keys [access_count]
    ctypes.POINTER(ctypes.c_int32),   # object sizes [access_count]
    ctypes.POINTER(ctypes.c_uint8),   # 0=read, 1=write
    ctypes.POINTER(ctypes.c_uint8),   # first accounting mask
    ctypes.POINTER(ctypes.c_uint8),   # second accounting mask
    ctypes.c_int32,                   # access_count
    ctypes.c_int64,                   # capacity_bytes
    ctypes.c_int64,                   # anonymous initial dirty occupancy
    ctypes.POINTER(ctypes.c_int64),   # out[first req, first miss, second req, second miss, dirty, anonymous]
]

_lib.simulate_cann_gemm_persistent_panel_loads.restype = None
_lib.simulate_cann_gemm_persistent_panel_loads.argtypes = [
    ctypes.c_int32,  # aic_workers
    ctypes.c_int32,  # worker_grid_m
    ctypes.c_int32,  # worker_grid_n
    ctypes.c_int32,  # worker_grid_k
    ctypes.c_int32,  # single_core_m
    ctypes.c_int32,  # single_core_n
    ctypes.c_int32,  # single_core_k
    ctypes.c_int32,  # base_m
    ctypes.c_int32,  # base_n
    ctypes.c_int32,  # base_k
    ctypes.c_int32,  # a_l1_k_tiles
    ctypes.c_int32,  # b_l1_k_tiles
    ctypes.c_int32,  # step_m
    ctypes.c_int32,  # step_n
    ctypes.c_int64,  # rows
    ctypes.c_int64,  # n
    ctypes.c_int64,  # k
    ctypes.c_int32,  # element bytes
    ctypes.c_int64,  # L2 replacement capacity
    ctypes.c_int64,  # anonymous initial dirty occupancy
    ctypes.POINTER(ctypes.c_int32),  # (K start, load A, load B) rows
    ctypes.c_int32,  # number of panel load rows
    ctypes.POINTER(ctypes.c_int64),
]


_lib.simulate_lru_object_loops.restype = None
_lib.simulate_lru_object_loops.argtypes = [
    ctypes.POINTER(ctypes.c_int64), ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int64, ctypes.c_int32, ctypes.POINTER(ctypes.c_int64)]


def _object_loop_slots(counts, capacity_bytes):
    """Bound live objects by packing the smallest declared extents first."""
    slots = 0
    for size in sorted(counts):
        available = counts[size]
        fit = capacity_bytes // size
        if fit < available:
            # A miss inserts before byte eviction, possibly displacing
            # several smaller dirty objects. Reserve that transient slot.
            return slots + fit + 1
        capacity_bytes -= available * size
        slots += available
    return slots


@functools.lru_cache(maxsize=1)
def _object_stream_encoder():
    from astermind.engine.compute.uni3sim.src.kernel._numeric import _library
    library = _library("service_ops", python_api=True)
    make = library.midlayer_object_streams
    make.argtypes = (ctypes.py_object,)
    make.restype = ctypes.py_object
    return make(library)


@runtime_lru_cache(maxsize=128)
def simulate_lru_object_loops(groups, capacity_bytes, stage_count):
    """Replay bounded repeated source-object streams in the shared dirty LRU.

    ``groups`` is an immutable tuple of (repetitions, stage, streams). Each
    stream declares base key, per-iteration key step, object count, full/tail
    object bytes, full/tail requested bytes, and read0/write1. Requested bytes
    can select part of an object, preserving score-row padding and aliases.
    This is an internal loop encoding, not a native transaction assertion.
    Returns per-stage read request/missed-request, write request/writeback,
    and full-object read-fill bytes, then terminal dirty bytes. A partial
    read miss fills the entire resident object; partial writes are rejected
    without a sector-valid/read-for-ownership contract. Traffic is cached;
    no predicted duration is cached.
    """
    if type(groups) is not tuple or not groups:
        raise TypeError("compact LRU groups must be a nonempty tuple")
    if type(capacity_bytes) is not int or not 0 < capacity_bytes <= (1 << 63) - 1:
        raise ValueError("compact LRU capacity must be a positive int64")
    if type(stage_count) is not int or not 0 < stage_count < ((1 << 31) - 1) // 5:
        raise ValueError("compact LRU stage count must be positive")
    packed = _object_stream_encoder()(groups, stage_count) if has_prediction_preparation() else None
    if packed is None:
        program, counts, definitions = _encode_object_loops(groups, stage_count)
    else:
        # Adjacent or overlapping ranges of one size have the same union
        # for alias validation. Retain the original key count (including
        # aliases) for the exact same allocation and ABI checks.
        data, extents = packed
        program = np.require(np.frombuffer(data, dtype=np.int64), requirements="A")
        counts, definitions = {}, []
        for base, end, size, keys in extents:
            definitions.extend(((base, 1, size), (end, -1, size)))
            counts[size] = (counts[size] if size in counts else 0) + keys
    active_sizes = {}
    for _, direction, size in sorted(definitions, key=lambda item: (item[0], item[1])):
        if direction == 1:
            if active_sizes and size not in active_sizes:
                raise ValueError("one LRU object key cannot change byte size")
            active_sizes[size] = (active_sizes[size] if size in active_sizes else 0) + 1
        else:
            active_sizes[size] -= 1
            if active_sizes[size] == 0:
                del active_sizes[size]
    # Preserve the accepted program domain even with a tighter allocation.
    if min(sum(counts.values()), capacity_bytes // min(counts) + 1) >= (1 << 29) or len(groups) >= (1 << 31):
        raise ValueError("compact LRU residency/program exceeds C ABI")
    slots = _object_loop_slots(counts, capacity_bytes)
    output = np.zeros(stage_count * 5 + 1,dtype=np.int64)
    _lib.simulate_lru_object_loops(program.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        len(groups),stage_count,capacity_bytes,slots,
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
    return tuple(tuple(int(v) for v in output[i*5:i*5+5]) for i in range(stage_count)),int(output[-1])


def _encode_object_loops(groups, stage_count):
    """Validate and encode the full source, including standalone calls."""
    encoded, counts = [], {}
    definitions = []
    total_requested = total_physical = 0
    for group in groups:
        if type(group) is not tuple or len(group) != 3:
            raise TypeError("compact LRU group requires repetitions/stage/streams")
        repeats, stage, streams = group
        if type(repeats) is not int or not 0 < repeats < (1 << 63) or type(stage) is not int or not 0 <= stage < stage_count:
            raise ValueError("compact LRU repetitions/stage invalid")
        if type(streams) is not tuple or not streams:
            raise TypeError("compact LRU streams must be a nonempty tuple")
        encoded.extend((repeats, stage, len(streams)))
        for stream in streams:
            if type(stream) is not tuple or len(stream) != 8 or any(type(v) is not int for v in stream):
                raise TypeError("compact LRU stream requires eight integer fields")
            base, step, count, size, tail_size, request, tail_request, kind = stream
            if any(not 0 <= value < (1 << 63) for value in stream):
                raise ValueError("compact LRU stream field exceeds int64 ABI")
            if base < 0 or step < 0 or count <= 0 or kind not in (0, 1):
                raise ValueError("compact LRU keys/count/kind invalid")
            if not 0 < tail_size <= size < (1 << 31) or not 0 < request <= size or not 0 < tail_request <= tail_size:
                raise ValueError("compact LRU object/request byte extents invalid")
            if kind == 1 and (request != size or tail_request != tail_size):
                raise ValueError("compact LRU partial writes require sector-valid ownership")
            if step and step < count:
                raise ValueError("compact LRU iterations cannot overlap changed tail objects")
            end = base + (repeats - 1) * step + count
            if end >= (1 << 63):
                raise ValueError("compact LRU key exceeds int64 ABI")
            # Each occupied key must have one stable physical-object extent.
            # Uniform-size streams may overlap freely. Source adapters split
            # differently sized tail objects into their own final stream;
            # partial requested bytes can still select a shared full object.
            if tail_size != size:
                raise ValueError("split a differently sized tail object into its own stream")
            definitions.extend(((base,1,size),(end,-1,size)))
            total_requested += repeats * ((count - 1) * request + tail_request)
            total_physical += repeats * ((count - 1) * size + tail_size)
            if total_physical >= (1 << 63):
                raise ValueError("compact LRU physical service exceeds int64 ABI")
            if total_requested >= (1 << 63):
                raise ValueError("compact LRU requested traffic exceeds int64 ABI")
            # Different streams may alias. Counting them separately can
            # only overestimate the number of distinct objects of this size.
            keys = count * (repeats if step else 1)
            counts[size] = (counts[size] if size in counts else 0) + keys
            encoded.extend(stream)
    return np.ascontiguousarray(encoded, dtype=np.int64), counts, definitions


def simulate_lru_trace(access_keys, access_sizes,
                       capacity_bytes: int) -> tuple[int, int]:
    """Replay one ordered physical-object stream through the shared LRU.

    A key identifies one physical cache object and therefore must always have
    the same byte size.  Hardware launch adapters own event construction;
    this cache solver is intentionally unaware of GEMM variants and callers.
    """

    keys = np.asarray(access_keys)
    sizes = np.asarray(access_sizes)
    if keys.ndim != 1 or sizes.ndim != 1 or keys.shape != sizes.shape:
        raise TypeError("LRU keys and sizes must be equal-length 1-D arrays")
    if keys.size == 0:
        raise ValueError("LRU access trace cannot be empty")
    if keys.dtype.kind not in "iu" or sizes.dtype.kind not in "iu":
        raise TypeError("LRU keys and sizes must contain integers")
    if np.any(keys < 0):
        raise ValueError("LRU access keys must be non-negative")
    if np.any(sizes <= 0):
        raise ValueError("LRU access sizes must be positive")
    if (isinstance(capacity_bytes, bool)
            or not isinstance(capacity_bytes, int)):
        raise TypeError("LRU capacity must be an integer")
    if capacity_bytes <= 0:
        raise ValueError("LRU capacity must be positive")
    if keys.size > np.iinfo(np.int32).max:
        raise ValueError("LRU access trace exceeds the C ABI length")
    if np.any(sizes > np.iinfo(np.int32).max):
        raise ValueError("LRU access size exceeds the C ABI range")

    object_sizes = {}
    for key, size in zip(keys.tolist(), sizes.tolist()):
        if key in object_sizes and object_sizes[key] != size:
            raise ValueError("one LRU object key cannot change byte size")
        object_sizes[key] = size

    return _replay_lru_trace(keys, sizes, capacity_bytes)


def _replay_lru_trace(keys, sizes, capacity_bytes):
    """Replay validated objects with a single invariant size per key."""
    keys = np.ascontiguousarray(keys, dtype=np.uint64)
    sizes = np.ascontiguousarray(sizes, dtype=np.int32)
    output = np.zeros(2, dtype=np.int64)
    _lib.simulate_lru_trace(
        keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(keys.size),
        ctypes.c_int64(capacity_bytes),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return int(output[0]), int(output[1])


def simulate_lru_trace_accounted(
        access_keys, access_sizes, accounted_accesses,
        capacity_bytes: int) -> tuple[int, int]:
    """Replay every access while reporting traffic for a selected subset.

    All entries allocate and update LRU recency.  ``accounted_accesses`` only
    controls which requests and misses enter the returned byte totals.  This
    lets a write-allocate stream evict read operands without misclassifying
    the writes as DRAM reads.
    """

    keys = np.asarray(access_keys)
    sizes = np.asarray(access_sizes)
    accounted = np.asarray(accounted_accesses)
    if (keys.ndim != 1 or sizes.ndim != 1 or accounted.ndim != 1
            or keys.shape != sizes.shape or keys.shape != accounted.shape):
        raise TypeError(
            "LRU keys, sizes, and accounting mask must be equal-length "
            "1-D arrays")
    if keys.size == 0:
        raise ValueError("LRU access trace cannot be empty")
    if keys.dtype.kind not in "iu" or sizes.dtype.kind not in "iu":
        raise TypeError("LRU keys and sizes must contain integers")
    if accounted.dtype.kind not in "biu":
        raise TypeError("LRU accounting mask must contain booleans")
    if np.any(keys < 0):
        raise ValueError("LRU access keys must be non-negative")
    if np.any(sizes <= 0):
        raise ValueError("LRU access sizes must be positive")
    if np.any((accounted != 0) & (accounted != 1)):
        raise ValueError("LRU accounting mask must contain only 0 or 1")
    if (isinstance(capacity_bytes, bool)
            or not isinstance(capacity_bytes, int)):
        raise TypeError("LRU capacity must be an integer")
    if capacity_bytes <= 0:
        raise ValueError("LRU capacity must be positive")
    if keys.size > np.iinfo(np.int32).max:
        raise ValueError("LRU access trace exceeds the C ABI length")
    if np.any(sizes > np.iinfo(np.int32).max):
        raise ValueError("LRU access size exceeds the C ABI range")

    object_sizes = {}
    for key, size in zip(keys.tolist(), sizes.tolist()):
        if key in object_sizes and object_sizes[key] != size:
            raise ValueError("one LRU object key cannot change byte size")
        object_sizes[key] = size

    keys = np.ascontiguousarray(keys, dtype=np.uint64)
    sizes = np.ascontiguousarray(sizes, dtype=np.int32)
    accounted = np.ascontiguousarray(accounted, dtype=np.uint8)
    output = np.zeros(2, dtype=np.int64)
    _lib.simulate_lru_trace_accounted(
        keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        accounted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int32(keys.size),
        ctypes.c_int64(capacity_bytes),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return int(output[0]), int(output[1])


def simulate_lru_trace_stateful(
        access_keys, access_sizes, access_kinds, accounted_accesses,
        capacity_bytes: int, initial_dirty_bytes: int,
        ) -> tuple[int, int, int, int, int]:
    """Replay an ordered read/write stream through a dirty write-back LRU.

    Initial dirty occupancy represents older anonymous cache content at the
    LRU tail. It can be displaced but never hit by this trace. Returned
    values are selected request bytes, selected read-miss bytes, all dirty
    victim bytes, all dirty bytes still resident after replay, and the
    anonymous portion of those resident dirty bytes.
    """

    keys = np.asarray(access_keys)
    sizes = np.asarray(access_sizes)
    kinds = np.asarray(access_kinds)
    accounted = np.asarray(accounted_accesses)
    if (keys.ndim != 1 or sizes.ndim != 1 or kinds.ndim != 1
            or accounted.ndim != 1 or keys.shape != sizes.shape
            or keys.shape != kinds.shape or keys.shape != accounted.shape):
        raise TypeError(
            "stateful LRU inputs must be equal-length 1-D arrays")
    if keys.size == 0:
        raise ValueError("LRU access trace cannot be empty")
    if (keys.dtype.kind not in "iu" or sizes.dtype.kind not in "iu"
            or kinds.dtype.kind not in "biu"
            or accounted.dtype.kind not in "biu"):
        raise TypeError("stateful LRU inputs must contain integers")
    if np.any(keys < 0):
        raise ValueError("LRU access keys must be non-negative")
    if np.any(sizes <= 0):
        raise ValueError("LRU access sizes must be positive")
    if np.any((kinds != 0) & (kinds != 1)):
        raise ValueError("LRU access kind must be 0 (read) or 1 (write)")
    if np.any((accounted != 0) & (accounted != 1)):
        raise ValueError("LRU accounting mask must contain only 0 or 1")
    for name, value in (
            ("capacity", capacity_bytes),
            ("initial dirty occupancy", initial_dirty_bytes)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"LRU {name} must be an integer")
    if capacity_bytes <= 0:
        raise ValueError("LRU capacity must be positive")
    if not 0 <= initial_dirty_bytes <= capacity_bytes:
        raise ValueError("LRU initial dirty occupancy must fit in capacity")
    if keys.size > np.iinfo(np.int32).max:
        raise ValueError("LRU access trace exceeds the C ABI length")
    if np.any(sizes > np.iinfo(np.int32).max):
        raise ValueError("LRU access size exceeds the C ABI range")

    object_sizes = {}
    for key, size in zip(keys.tolist(), sizes.tolist()):
        if key in object_sizes and object_sizes[key] != size:
            raise ValueError("one LRU object key cannot change byte size")
        object_sizes[key] = size

    keys = np.ascontiguousarray(keys, dtype=np.uint64)
    sizes = np.ascontiguousarray(sizes, dtype=np.int32)
    kinds = np.ascontiguousarray(kinds, dtype=np.uint8)
    accounted = np.ascontiguousarray(accounted, dtype=np.uint8)
    output = np.zeros(5, dtype=np.int64)
    _lib.simulate_lru_trace_stateful(
        keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        kinds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        accounted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int32(keys.size),
        ctypes.c_int64(capacity_bytes),
        ctypes.c_int64(initial_dirty_bytes),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return tuple(int(value) for value in output)


def simulate_lru_trace_stateful_dual_accounted(
        access_keys, access_sizes, access_kinds,
        first_accounted_accesses, second_accounted_accesses,
        capacity_bytes: int, initial_dirty_bytes: int,
        ) -> tuple[int, int, int, int, int, int, int]:
    """Replay one dirty LRU trace while pricing two exact access subsets.

    Both accounting masks observe the same cache state.  The returned values
    are first request/miss bytes, second request/miss bytes, then the shared
    dirty-victim, terminal-dirty, and terminal-anonymous-dirty byte counts.
    """

    keys = np.asarray(access_keys)
    sizes = np.asarray(access_sizes)
    kinds = np.asarray(access_kinds)
    first_accounted = np.asarray(first_accounted_accesses)
    second_accounted = np.asarray(second_accounted_accesses)
    if (keys.ndim != 1 or sizes.ndim != 1 or kinds.ndim != 1
            or first_accounted.ndim != 1 or second_accounted.ndim != 1
            or keys.shape != sizes.shape or keys.shape != kinds.shape
            or keys.shape != first_accounted.shape
            or keys.shape != second_accounted.shape):
        raise TypeError(
            "dual stateful LRU inputs must be equal-length 1-D arrays")
    if keys.size == 0:
        raise ValueError("LRU access trace cannot be empty")
    if (keys.dtype.kind not in "iu" or sizes.dtype.kind not in "iu"
            or kinds.dtype.kind not in "biu"
            or first_accounted.dtype.kind not in "biu"
            or second_accounted.dtype.kind not in "biu"):
        raise TypeError("dual stateful LRU inputs must contain integers")
    if np.any(keys < 0):
        raise ValueError("LRU access keys must be non-negative")
    if np.any(sizes <= 0):
        raise ValueError("LRU access sizes must be positive")
    if np.any((kinds != 0) & (kinds != 1)):
        raise ValueError("LRU access kind must be 0 (read) or 1 (write)")
    if np.any((first_accounted != 0) & (first_accounted != 1)):
        raise ValueError("first LRU accounting mask must contain only 0 or 1")
    if np.any((second_accounted != 0) & (second_accounted != 1)):
        raise ValueError("second LRU accounting mask must contain only 0 or 1")
    for name, value in (
            ("capacity", capacity_bytes),
            ("initial dirty occupancy", initial_dirty_bytes)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"LRU {name} must be an integer")
    if capacity_bytes <= 0:
        raise ValueError("LRU capacity must be positive")
    if not 0 <= initial_dirty_bytes <= capacity_bytes:
        raise ValueError("LRU initial dirty occupancy must fit in capacity")
    if keys.size > np.iinfo(np.int32).max:
        raise ValueError("LRU access trace exceeds the C ABI length")
    if np.any(sizes > np.iinfo(np.int32).max):
        raise ValueError("LRU access size exceeds the C ABI range")

    object_sizes = {}
    for key, size in zip(keys.tolist(), sizes.tolist()):
        if key in object_sizes and object_sizes[key] != size:
            raise ValueError("one LRU object key cannot change byte size")
        object_sizes[key] = size

    keys = np.ascontiguousarray(keys, dtype=np.uint64)
    sizes = np.ascontiguousarray(sizes, dtype=np.int32)
    kinds = np.ascontiguousarray(kinds, dtype=np.uint8)
    first_accounted = np.ascontiguousarray(first_accounted, dtype=np.uint8)
    second_accounted = np.ascontiguousarray(second_accounted, dtype=np.uint8)
    output = np.zeros(7, dtype=np.int64)
    _lib.simulate_lru_trace_stateful_dual_accounted(
        keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        kinds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        first_accounted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        second_accounted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int32(keys.size),
        ctypes.c_int64(capacity_bytes),
        ctypes.c_int64(initial_dirty_bytes),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return tuple(int(value) for value in output)


@functools.lru_cache(maxsize=512)
def _simulate_cann_gemm_persistent_stateful_dual_accounted_validated(
        aic_workers, worker_grid_m, worker_grid_n, worker_grid_k,
        single_core_m, single_core_n, single_core_k, base_m, base_n, base_k,
        a_l1_k_tiles, b_l1_k_tiles, step_m, step_n, rows, n, k,
        element_bytes, capacity_bytes, initial_dirty_bytes, shift_inwards_outer_k):
    """Memoize the pure native replay after public contract validation."""
    output = np.zeros(7, dtype=np.int64)
    panels = np.asarray(list(cann_gemm_k_panel_loads(
        single_core_k, base_k, a_l1_k_tiles * base_k,
        b_l1_k_tiles * base_k, shift_inwards_outer_k)), dtype=np.int32)
    _lib.simulate_cann_gemm_persistent_panel_loads(
        ctypes.c_int32(aic_workers),
        ctypes.c_int32(worker_grid_m),
        ctypes.c_int32(worker_grid_n),
        ctypes.c_int32(worker_grid_k),
        ctypes.c_int32(single_core_m),
        ctypes.c_int32(single_core_n),
        ctypes.c_int32(single_core_k),
        ctypes.c_int32(base_m),
        ctypes.c_int32(base_n),
        ctypes.c_int32(base_k),
        ctypes.c_int32(a_l1_k_tiles),
        ctypes.c_int32(b_l1_k_tiles),
        ctypes.c_int32(step_m),
        ctypes.c_int32(step_n),
        ctypes.c_int64(rows),
        ctypes.c_int64(n),
        ctypes.c_int64(k),
        ctypes.c_int32(element_bytes),
        ctypes.c_int64(capacity_bytes),
        ctypes.c_int64(initial_dirty_bytes),
        panels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(len(panels)),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return tuple(int(value) for value in output)


def simulate_cann_gemm_persistent_stateful_dual_accounted(
        *, aic_workers: int, worker_grid_m: int, worker_grid_n: int,
        worker_grid_k: int, single_core_m: int, single_core_n: int,
        single_core_k: int, base_m: int, base_n: int, base_k: int,
        a_l1_k_tiles: int, b_l1_k_tiles: int, step_m: int, step_n: int,
        rows: int, n: int, k: int, element_bytes: int,
        capacity_bytes: int, initial_dirty_bytes: int, shift_inwards_outer_k: bool = False,
        ) -> tuple[int, int, int, int, int, int, int]:
    """Replay a typed CANN persistent GEMM program without Python events.

    The native implementation preserves the descriptor and output-cache access
    ordering of ``cann_gemm_persistent_descriptor_trace`` while deriving each
    event directly from its source-defined launch program.
    """

    values = {
        "aic workers": aic_workers,
        "worker M grid": worker_grid_m,
        "worker N grid": worker_grid_n,
        "worker K grid": worker_grid_k,
        "single-core M": single_core_m,
        "single-core N": single_core_n,
        "single-core K": single_core_k,
        "base M": base_m,
        "base N": base_n,
        "base K": base_k,
        "A L1 K tiles": a_l1_k_tiles,
        "B L1 K tiles": b_l1_k_tiles,
        "M step": step_m,
        "N step": step_n,
        "rows": rows,
        "N": n,
        "K": k,
        "element bytes": element_bytes,
        "capacity": capacity_bytes,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"CANN persistent {name} must be an integer")
        if value <= 0:
            raise ValueError(f"CANN persistent {name} must be positive")
    if (isinstance(initial_dirty_bytes, bool)
            or not isinstance(initial_dirty_bytes, int)):
        raise TypeError("CANN persistent initial dirty occupancy must be an integer")
    if not 0 <= initial_dirty_bytes <= capacity_bytes:
        raise ValueError(
            "CANN persistent initial dirty occupancy must fit in capacity")
    if type(shift_inwards_outer_k) is not bool:
        raise TypeError("CANN shifted K tail selection must be boolean")
    if shift_inwards_outer_k and (
            worker_grid_k != 1 or k != single_core_k
            or rows % 16 or n % 16 or k % 16 or element_bytes != 2
            or not can_shift_cann_k_group(k, base_k, a_l1_k_tiles, b_l1_k_tiles)):
        raise ValueError("CANN shifted K tail requires aligned dense nested A/B panels")
    int32_values = (
        aic_workers, worker_grid_m, worker_grid_n, worker_grid_k,
        single_core_m, single_core_n, single_core_k,
        base_m, base_n, base_k, a_l1_k_tiles, b_l1_k_tiles,
        step_m, step_n, element_bytes,
    )
    if any(value > np.iinfo(np.int32).max for value in int32_values):
        raise ValueError("CANN persistent program exceeds the C ABI range")
    return _simulate_cann_gemm_persistent_stateful_dual_accounted_validated(
        aic_workers, worker_grid_m, worker_grid_n, worker_grid_k,
        single_core_m, single_core_n, single_core_k, base_m, base_n, base_k,
        a_l1_k_tiles, b_l1_k_tiles, step_m, step_n, rows, n, k,
        element_bytes, capacity_bytes, initial_dirty_bytes, shift_inwards_outer_k,
    )


# ─── Combined swizzle search for GEMM ───

_lib.simulate_gemm_swizzle_search.restype = None
_lib.simulate_gemm_swizzle_search.argtypes = [
    ctypes.c_int32,                   # grid_x
    ctypes.c_int32,                   # grid_y
    ctypes.c_int32,                   # conv (0=M, 1=N)
    ctypes.c_int32,                   # W
    ctypes.c_int32,                   # mt
    ctypes.c_int32,                   # nt
    ctypes.c_int32,                   # max_sw
    ctypes.c_int32,                   # k_steps
    ctypes.c_int32,                   # a_tile_bytes
    ctypes.c_int32,                   # b_tile_bytes
    ctypes.c_int32,                   # c_tile_bytes
    ctypes.c_int32,                   # wave_size
    ctypes.c_int64,                   # l2_capacity_bytes
    ctypes.POINTER(ctypes.c_int64),  # out[2]
]


def simulate_gemm_swizzle_search(grid_x: int, grid_y: int,
                                  conv: str, W: int,
                                  mt: int, nt: int, max_sw: int,
                                  k_steps: int,
                                  a_tile_bytes: int, b_tile_bytes: int,
                                  c_tile_bytes: int,
                                  wave_size: int,
                                  l2_capacity: int) -> tuple:
    """Combined swizzle search + LRU simulation for GEMM.

    Tries all swizzle values 0..max_sw, builds schedule in C, runs LRU sim,
    and returns (best_l2, best_dram). Raises if no valid schedule exists.
    """
    if conv == "M":
        conv_int = 0
    elif conv == "N":
        conv_int = 1
    else:
        raise ValueError(f"Unknown swizzle convention: {conv}")

    out = np.zeros(2, dtype=np.int64)
    _lib.simulate_gemm_swizzle_search(
        ctypes.c_int32(grid_x),
        ctypes.c_int32(grid_y),
        ctypes.c_int32(conv_int),
        ctypes.c_int32(W),
        ctypes.c_int32(mt),
        ctypes.c_int32(nt),
        ctypes.c_int32(max_sw),
        ctypes.c_int32(k_steps),
        ctypes.c_int32(a_tile_bytes),
        ctypes.c_int32(b_tile_bytes),
        ctypes.c_int32(c_tile_bytes),
        ctypes.c_int32(wave_size),
        ctypes.c_int64(l2_capacity),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if out[1] == np.iinfo(np.int64).max:
        raise ValueError(
            "simulate_gemm_swizzle_search: no valid swizzle for "
            f"grid=({grid_x},{grid_y}) mt={mt} nt={nt}")
    return int(out[0]), int(out[1])


_lib.simulate_gemm_lru.restype = None
_lib.simulate_gemm_lru.argtypes = [
    ctypes.POINTER(ctypes.c_int32),  # schedule_mn [n_ctas, 2]
    ctypes.c_int32,                   # n_ctas
    ctypes.c_int32,                   # k_steps
    ctypes.c_int32,                   # a_tile_bytes
    ctypes.c_int32,                   # b_tile_bytes
    ctypes.c_int32,                   # c_tile_bytes
    ctypes.c_int32,                   # wave_size
    ctypes.c_int64,                   # l2_capacity_bytes
    ctypes.POINTER(ctypes.c_int64),  # out[2]
]

_lib.simulate_gemm_n_major_operand_lru.restype = ctypes.c_int64
_lib.simulate_gemm_n_major_operand_lru.argtypes = [
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
]


def _simulate_gemm_schedule(schedule: np.ndarray, k_steps: int,
                            a_tile_bytes: int, b_tile_bytes: int,
                            c_tile_bytes: int, wave_size: int,
                            l2_capacity: int) -> tuple[int, int]:
    """Run the validated C LRU engine for one explicit logical schedule."""

    if (not isinstance(schedule, np.ndarray) or schedule.ndim != 2
            or schedule.shape[1] != 2 or schedule.shape[0] <= 0):
        raise TypeError(
            "GEMM schedule must be a non-empty NumPy array with shape [N, 2]")
    schedule = np.ascontiguousarray(schedule, dtype=np.int32)
    output = np.zeros(2, dtype=np.int64)
    _lib.simulate_gemm_lru(
        schedule.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(schedule.shape[0]),
        ctypes.c_int32(k_steps),
        ctypes.c_int32(a_tile_bytes),
        ctypes.c_int32(b_tile_bytes),
        ctypes.c_int32(c_tile_bytes),
        ctypes.c_int32(wave_size),
        ctypes.c_int64(l2_capacity),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return int(output[0]), int(output[1])


_lib.simulate_gemm_lru_tails.restype = None
_lib.simulate_gemm_lru_tails.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int64),
]


@dataclasses.dataclass(frozen=True)
class GemmSourceOrderTraffic:
    """Per-stream traffic from one shared-L2 GEMM replay."""

    l2_bytes: int
    dram_bytes: int
    a_l2_bytes: int
    a_dram_bytes: int
    b_l2_bytes: int
    b_dram_bytes: int
    output_l2_bytes: int
    dirty_writeback_bytes: int = 0
    predecessor_dirty_writeback_bytes: int = 0


def simulate_gemm_source_order_traffic(
        schedule_mn, m: int, n: int, k: int, tile_m: int, tile_n: int,
        tile_k: int, element_bytes: int, wave_size: int,
        l2_capacity: int,
        residency_profile: tuple[tuple[int, float], ...] = (),
        ) -> GemmSourceOrderTraffic:
    """Replay one explicit GEMM order and preserve operand miss identity.

    The replacement decision behind this replay is the shared miss core; the
    order and the tile extents are this family's launch facts.
    """

    schedule = np.ascontiguousarray(schedule_mn, dtype=np.int32)
    if schedule.ndim != 2 or schedule.shape[1] != 2 or schedule.shape[0] <= 0:
        raise TypeError("GEMM source order must have shape [N, 2]")
    values = (m, n, k, tile_m, tile_n, tile_k, element_bytes, wave_size,
              l2_capacity)
    if any(isinstance(value, bool) or not isinstance(value, int)
           for value in values):
        raise TypeError("GEMM source-order LRU inputs must be integers")
    if any(value <= 0 for value in values):
        raise ValueError("GEMM source-order LRU inputs must be positive")
    occupancy, fraction = _residency_profile_arrays(residency_profile)
    output = np.zeros(7, dtype=np.int64)
    _lib.simulate_gemm_lru_tails(
        schedule.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(schedule.shape[0]),
        ctypes.c_int32(m), ctypes.c_int32(n), ctypes.c_int32(k),
        ctypes.c_int32(tile_m), ctypes.c_int32(tile_n),
        ctypes.c_int32(tile_k), ctypes.c_int32(element_bytes),
        ctypes.c_int32(wave_size), ctypes.c_int64(l2_capacity),
        occupancy.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        fraction.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(occupancy.size),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return GemmSourceOrderTraffic(*(int(value) for value in output))


def simulate_gemm_source_order(
        schedule_mn, m: int, n: int, k: int, tile_m: int, tile_n: int,
        tile_k: int, element_bytes: int, wave_size: int,
        l2_capacity: int) -> tuple[int, int]:
    """Replay one explicit GEMM output-tile order with exact edge tiles."""

    traffic = simulate_gemm_source_order_traffic(
        schedule_mn, m, n, k, tile_m, tile_n, tile_k, element_bytes,
        wave_size, l2_capacity)
    return traffic.l2_bytes, traffic.dram_bytes


@runtime_lru_cache(maxsize=512)
def _simulate_gemm_n_major_cached(
        mt: int, nt: int, k_steps: int, a_tile_bytes: int,
        b_tile_bytes: int, c_tile_bytes: int, wave_size: int,
        l2_capacity: int):
    """Replay one validated source schedule for its exact physical inputs."""

    # The established generic key encoding stores M/N/K tile identities in
    # 16-bit fields.  Preserve its collision behavior outside that addressable
    # range instead of making the compact native N-major path subtly differ.
    if mt > 1 << 16 or nt > 1 << 16 or k_steps > 1 << 16:
        schedule = np.empty((mt * nt, 2), dtype=np.int32)
        schedule[:, 0] = np.tile(np.arange(mt, dtype=np.int32), nt)
        schedule[:, 1] = np.repeat(np.arange(nt, dtype=np.int32), mt)
        l2, dram = _simulate_gemm_schedule(
            schedule, k_steps, a_tile_bytes, b_tile_bytes, c_tile_bytes,
            wave_size, l2_capacity)
        # A wrapped key cannot establish a unique operand identity.
        return l2, dram, None
    output = np.zeros(2, dtype=np.int64)
    a_dram = _lib.simulate_gemm_n_major_operand_lru(
        ctypes.c_int32(mt), ctypes.c_int32(nt), ctypes.c_int32(k_steps),
        ctypes.c_int32(a_tile_bytes), ctypes.c_int32(b_tile_bytes),
        ctypes.c_int32(c_tile_bytes), ctypes.c_int32(wave_size),
        ctypes.c_int64(l2_capacity),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    l2, dram = map(int, output)
    loads = mt * nt * k_steps
    b_dram = dram - mt * nt * c_tile_bytes - a_dram
    reads = ((loads * a_tile_bytes, a_dram), (loads * b_tile_bytes, b_dram))
    if any(not 0 <= miss <= requested for requested, miss in reads):
        raise ValueError("invalid N-major matrix operand misses")
    return l2, dram, reads


def simulate_gemm_n_major(mt: int, nt: int, k_steps: int,
                          a_tile_bytes: int, b_tile_bytes: int,
                          c_tile_bytes: int, wave_size: int,
                          l2_capacity: int) -> tuple[int, int]:
    """Return the aggregate bytes, including stores, for the N-major schedule."""
    return simulate_gemm_n_major_traffic(mt, nt, k_steps, a_tile_bytes,
        b_tile_bytes, c_tile_bytes, wave_size, l2_capacity)[:2]


def simulate_gemm_n_major_traffic(mt: int, nt: int, k_steps: int,
                                  a_tile_bytes: int, b_tile_bytes: int,
                                  c_tile_bytes: int, wave_size: int,
                                  l2_capacity: int):
    """Simulate the logical N-major tile schedule used by MetaX mcBLAS.

    mcBLAS launch grids encode implementation work distribution, including
    padding and persistent workgroups, rather than a CUTLASS-style bijection
    from ``grid.(x, y)`` to output tiles. Keep that measured grid for launch
    resources while simulating traffic over the complete logical tile set.
    """

    values = {
        "mt": mt,
        "nt": nt,
        "k_steps": k_steps,
        "a_tile_bytes": a_tile_bytes,
        "b_tile_bytes": b_tile_bytes,
        "c_tile_bytes": c_tile_bytes,
        "wave_size": wave_size,
        "l2_capacity": l2_capacity,
    }
    invalid_types = {
        name: value for name, value in values.items()
        if isinstance(value, bool) or not isinstance(value, int)
    }
    if invalid_types:
        raise TypeError(
            f"GEMM N-major simulation inputs must be integers: {invalid_types}")
    invalid_values = {
        name: value for name, value in values.items() if value <= 0
    }
    if invalid_values:
        raise ValueError(
            f"GEMM N-major simulation inputs must be positive: {invalid_values}")

    return _simulate_gemm_n_major_cached(
        mt, nt, k_steps, a_tile_bytes, b_tile_bytes, c_tile_bytes,
        wave_size, l2_capacity)


def simulate_gemm_launch_order(grid_x: int, grid_y: int, convention: str,
                               width: int, mt: int, nt: int, k_steps: int,
                               a_tile_bytes: int, b_tile_bytes: int,
                               c_tile_bytes: int, wave_size: int,
                               l2_capacity: int) -> tuple[int, int]:
    """Simulate the logical tile order encoded by a 2-D launch grid.

    CUDA/MACA enumerate ``blockIdx.x`` before ``blockIdx.y``.  ``convention``
    and ``width`` describe the exact reversible mapping from those axes to the
    logical M/N tile coordinates.  Unlike the legacy swizzle search, this uses
    the observed launch order instead of choosing an order that minimizes DRAM
    traffic.
    """

    values = {
        "grid_x": grid_x,
        "grid_y": grid_y,
        "width": width,
        "mt": mt,
        "nt": nt,
        "k_steps": k_steps,
        "a_tile_bytes": a_tile_bytes,
        "b_tile_bytes": b_tile_bytes,
        "c_tile_bytes": c_tile_bytes,
        "wave_size": wave_size,
        "l2_capacity": l2_capacity,
    }
    invalid_types = {
        name: value for name, value in values.items()
        if isinstance(value, bool) or not isinstance(value, int)
    }
    if invalid_types:
        raise TypeError(
            f"GEMM launch-order inputs must be integers: {invalid_types}")
    invalid_values = {
        name: value for name, value in values.items() if value <= 0
    }
    if invalid_values:
        raise ValueError(
            f"GEMM launch-order inputs must be positive: {invalid_values}")
    if convention not in ("M", "N"):
        raise ValueError(
            f"GEMM launch-order convention must be 'M' or 'N': "
            f"{convention!r}")

    schedule = np.empty((grid_x * grid_y, 2), dtype=np.int32)
    count = 0
    for grid_y_index in range(grid_y):
        for grid_x_index in range(grid_x):
            if convention == "M":
                m_index = grid_x_index // width
                n_index = grid_y_index * width + grid_x_index % width
            elif convention == "N":
                n_index = grid_x_index // width
                m_index = grid_y_index * width + grid_x_index % width
            else:
                raise AssertionError(
                    f"unvalidated GEMM launch convention: {convention!r}")
            if m_index < mt and n_index < nt:
                schedule[count] = (m_index, n_index)
                count += 1
    if count != mt * nt:
        raise ValueError(
            "GEMM launch grid does not map bijectively to logical tiles: "
            f"grid=({grid_x}, {grid_y}), convention={convention}, "
            f"width={width}, tiles=({mt}, {nt}), mapped={count}")
    return _simulate_gemm_schedule(
        schedule[:count], k_steps, a_tile_bytes, b_tile_bytes, c_tile_bytes,
        wave_size, l2_capacity)


_lib.gemm_swizzle_best_schedule.restype = ctypes.c_int32
_lib.gemm_swizzle_best_schedule.argtypes = [
    ctypes.c_int32, ctypes.c_int32,   # grid_x, grid_y
    ctypes.c_int32, ctypes.c_int32,   # conv, W
    ctypes.c_int32, ctypes.c_int32,   # mt, nt
    ctypes.c_int32,                    # max_sw
    ctypes.c_int32,                    # k_steps
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,  # a/b/c tile bytes
    ctypes.c_int32,                    # wave_size
    ctypes.c_int64,                    # l2_capacity_bytes
    ctypes.POINTER(ctypes.c_int32),   # out_sched [mt*nt, 2]
]


def gemm_swizzle_best_schedule(grid_x: int, grid_y: int, conv: str, W: int,
                               mt: int, nt: int, max_sw: int, k_steps: int,
                               a_tile_bytes: int, b_tile_bytes: int,
                               c_tile_bytes: int, wave_size: int,
                               l2_capacity: int) -> np.ndarray:
    """Return the best-swizzle CTA schedule [n_ctas, 2] chosen by the GEMM
    traffic predictor's swizzle search, so the stack-distance hit curve can be
    computed on exactly that schedule. Raises if no valid swizzle exists."""
    if conv == "M":
        conv_int = 0
    elif conv == "N":
        conv_int = 1
    else:
        raise ValueError(f"Unknown swizzle convention: {conv}")
    out_sched = np.zeros((mt * nt, 2), dtype=np.int32)
    count = _lib.gemm_swizzle_best_schedule(
        ctypes.c_int32(grid_x), ctypes.c_int32(grid_y),
        ctypes.c_int32(conv_int), ctypes.c_int32(W),
        ctypes.c_int32(mt), ctypes.c_int32(nt),
        ctypes.c_int32(max_sw), ctypes.c_int32(k_steps),
        ctypes.c_int32(a_tile_bytes), ctypes.c_int32(b_tile_bytes),
        ctypes.c_int32(c_tile_bytes), ctypes.c_int32(wave_size),
        ctypes.c_int64(l2_capacity),
        out_sched.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if count < 0:
        raise ValueError(
            f"gemm_swizzle_best_schedule: no valid swizzle for "
            f"grid=({grid_x},{grid_y}) mt={mt} nt={nt}")
    return out_sched[:count]


_lib.simulate_moe_full.restype = None
_lib.simulate_moe_full.argtypes = [
    ctypes.c_int32,                   # mt
    ctypes.c_int32,                   # nt
    ctypes.c_int32,                   # gsm
    ctypes.c_int32,                   # k_steps
    ctypes.c_int32,                   # a_tile_bytes
    ctypes.c_int32,                   # b_tile_bytes
    ctypes.c_int32,                   # c_tile_bytes
    ctypes.c_int32,                   # wave_size
    ctypes.c_int64,                   # l2_capacity_bytes
    ctypes.POINTER(ctypes.c_int32),  # tok_per_expert
    ctypes.c_int32,                   # E
    ctypes.c_int32,                   # BM
    ctypes.c_int32,                   # EM
    ctypes.POINTER(ctypes.c_int64),  # out[2]
]

_lib.simulate_moe_ab.restype = None
_lib.simulate_moe_ab.argtypes = [
    ctypes.c_int32,                   # mt
    ctypes.c_int32,                   # nt
    ctypes.c_int32,                   # gsm
    ctypes.c_int32,                   # k_steps
    ctypes.c_int32,                   # a_tile_bytes
    ctypes.c_int32,                   # b_tile_bytes
    ctypes.c_int32,                   # wave_size
    ctypes.c_int64,                   # l2_capacity_bytes
    ctypes.c_int64,                   # near_bytes
    ctypes.POINTER(ctypes.c_int32),  # tok_per_expert
    ctypes.c_int32,                   # E
    ctypes.c_int32,                   # BM
    ctypes.POINTER(ctypes.c_int64),  # out[6]
]


_moe_full_cache: dict = RuntimeCache()


def simulate_moe_full(mt: int, nt: int, gsm: int,
                      k_steps: int,
                      a_tile_bytes: int, b_tile_bytes: int, c_tile_bytes: int,
                      wave_size: int, l2_capacity: int,
                      tok_per_expert: list, E: int,
                      BM: int, EM: int) -> tuple:
    """Combined MoE schedule build + expert assignment + LRU simulation.

    Returns (l2_total, dram_total).

    Memoized: the underlying C sim is a pure function of these arguments, so
    identical inputs return an identical (l2_total, dram_total). Datasets can
    contain many fused_moe_kernel instances with the SAME tiling geometry (e.g.
    the C500 mcProfiler records ~3× more fused_moe_kernel copies per op than
    A800's NCU → 68% of MoE sim calls were exact duplicates), and each such call
    re-ran the full grid×k-step LRU walk. Caching cuts that redundant work with
    bit-identical results. Key includes every argument (tok_per_expert as a
    tuple), so it never collides across shapes or hardware (l2_capacity /
    wave_size carry the HW dependence).
    """
    scalar_values = {
        "mt": mt,
        "nt": nt,
        "gsm": gsm,
        "k_steps": k_steps,
        "a_tile_bytes": a_tile_bytes,
        "b_tile_bytes": b_tile_bytes,
        "c_tile_bytes": c_tile_bytes,
        "wave_size": wave_size,
        "l2_capacity": l2_capacity,
        "E": E,
        "BM": BM,
        "EM": EM,
    }
    invalid_types = {
        name: value for name, value in scalar_values.items()
        if isinstance(value, bool) or not isinstance(value, (int, np.integer))
    }
    if invalid_types:
        raise TypeError(
            "MoE LRU scalar inputs must be integers: "
            f"{invalid_types}")
    invalid_values = {
        name: value for name, value in scalar_values.items() if value <= 0
    }
    if invalid_values:
        raise ValueError(
            "MoE LRU scalar inputs must be positive: "
            f"{invalid_values}")
    if not isinstance(tok_per_expert, (list, tuple, np.ndarray)):
        raise TypeError(
            "MoE tokens_per_expert must be a list, tuple, or array")
    counts = tuple(tok_per_expert)
    if len(counts) != E:
        raise ValueError(
            "MoE tokens_per_expert must contain one count per expert")
    invalid_counts = [
        value for value in counts
        if isinstance(value, bool) or not isinstance(value, (int, np.integer))
    ]
    if invalid_counts:
        raise TypeError(
            "MoE tokens_per_expert values must be integers: "
            f"{invalid_counts[:3]}")
    if any(value < 0 for value in counts):
        raise ValueError("MoE tokens_per_expert cannot contain negatives")
    populated_m_tiles = sum(
        (int(value) + BM - 1) // BM for value in counts if value > 0)
    if populated_m_tiles <= 0:
        raise ValueError("MoE routing must contain a populated M tile")
    if populated_m_tiles > mt:
        raise ValueError(
            "MoE populated M tiles exceed the launch geometry")
    if (EM + BM - 1) // BM != mt:
        raise ValueError(
            "MoE padded rows disagree with the launch M-tile geometry")
    if a_tile_bytes % BM or c_tile_bytes % BM:
        raise ValueError("MoE A/C tile bytes must be divisible by BM")

    normalized_counts = tuple(int(value) for value in counts)
    key = (mt, nt, gsm, k_steps, a_tile_bytes, b_tile_bytes, c_tile_bytes,
           wave_size, l2_capacity, normalized_counts, E, BM, EM)
    if key in _moe_full_cache:
        return _moe_full_cache[key]

    tok_arr = np.array(normalized_counts, dtype=np.int32)
    tok_arr = np.ascontiguousarray(tok_arr)
    out = np.zeros(2, dtype=np.int64)

    _lib.simulate_moe_full(
        ctypes.c_int32(mt),
        ctypes.c_int32(nt),
        ctypes.c_int32(gsm),
        ctypes.c_int32(k_steps),
        ctypes.c_int32(a_tile_bytes),
        ctypes.c_int32(b_tile_bytes),
        ctypes.c_int32(c_tile_bytes),
        ctypes.c_int32(wave_size),
        ctypes.c_int64(l2_capacity),
        tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(E),
        ctypes.c_int32(BM),
        ctypes.c_int32(EM),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    result = (int(out[0]), int(out[1]))
    _moe_full_cache[key] = result
    return result


def moe_operand_latency_classes(mt, nt, gsm, k_steps,
                                a_tile_bytes, b_tile_bytes,
                                tok_per_expert, E, BM,
                                l2_capacity, near_bytes, wave_size):
    """Reuse-distance latency classification for MoE A/B operand streams.

    Grouped-GEMM streams two operands per k-step with distinct physical roles:
      - A (activation): indirect-addressed (sorted_token_ids pointer-chase), a
        dependency chain whose L2 latency is EXPOSED on the critical path.
      - B (weight): prefetchable, latency HIDDEN, bandwidth-bound only.

    Runs the exact triton grouped-GEMM CTA schedule through TWO nested LRU
    caches (full = l2_capacity, near = near_bytes = L2/2) and classifies every
    operand access by where it is served:
      near : hit in near cache               -> tau_local
      far  : miss near but hit full          -> tau_remote
      miss : miss full (evicted/first touch) -> DRAM (tau_local + tau_dram_extra)

    near/full nesting is exact for LRU (near-resident ⊂ full-resident).
    near_bytes is a hardware quantity (L2 size / 2 = near-half capacity), not a
    fitted parameter. Returns {'A': (near, far, miss), 'B': (near, far, miss)}.

    Delegates to the compiled C simulator (O(1)/access, handles arbitrarily
    large grids — no size cap needed).
    """
    import numpy as _np
    tok_arr = _np.ascontiguousarray(_np.array(tok_per_expert, dtype=_np.int32))
    out = _np.zeros(6, dtype=_np.int64)
    _lib.simulate_moe_ab(
        ctypes.c_int32(mt), ctypes.c_int32(nt), ctypes.c_int32(gsm),
        ctypes.c_int32(k_steps),
        ctypes.c_int32(a_tile_bytes), ctypes.c_int32(b_tile_bytes),
        ctypes.c_int32(wave_size),
        ctypes.c_int64(int(l2_capacity)), ctypes.c_int64(int(near_bytes)),
        tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(E), ctypes.c_int32(BM),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return {'A': (int(out[0]), int(out[1]), int(out[2])),
            'B': (int(out[3]), int(out[4]), int(out[5]))}


_lib.simulate_cann_grouped_moe_operands.restype = None
_lib.simulate_cann_grouped_moe_operands.argtypes = [
    ctypes.c_int32,                   # projection_k
    ctypes.c_int32,                   # projection_n
    ctypes.c_int32,                   # tile_m
    ctypes.c_int32,                   # tile_n
    ctypes.c_int32,                   # tile_k
    ctypes.c_int32,                   # element_bytes
    ctypes.c_int32,                   # worker_count
    ctypes.c_int64,                   # l2_capacity_bytes
    ctypes.c_int32,                   # B cache bypass policy
    ctypes.POINTER(ctypes.c_int32),  # tokens_per_expert
    ctypes.c_int32,                   # expert_count
    ctypes.POINTER(ctypes.c_int64),   # residency profile occupancy
    ctypes.POINTER(ctypes.c_double),  # residency profile DRAM fraction
    ctypes.c_int32,                   # residency profile point count
    ctypes.POINTER(ctypes.c_int64),  # out[worker_count * (8 + 2 * tile_m) + 2]
]


_cann_grouped_moe_cache: dict = RuntimeCache()


def simulate_cann_grouped_moe_operands(
        projection_k: int, projection_n: int,
        tile_m: int, tile_n: int, tile_k: int, element_bytes: int,
        worker_count: int, l2_capacity: int,
        tokens_per_expert, *, b_l2_cache_disabled: bool = False,
        bypass_single_m_expert_weights: bool = False,
        residency_profile: tuple[tuple[int, float], ...] = ()) -> dict:
    """Classify source-ordered CANN GroupedMatmul A/B L2 residency.

    The result reports full-tile hit/miss counts and a compact per-AIC tile
    shape histogram plus total operand bytes at the L2 ingress and downstream
    DRAM interface.  Joint hit/hit, hit/miss, miss/hit and miss/miss pair
    counts preserve the exact source order needed by pair-level services.
    Tail operands and output writes participate in replacement but are
    deliberately excluded from the exact full-tile timing counts.  When the
    version-bound source disables B's L2 allocation, B still traverses the
    ingress interface but every B descriptor is a DRAM miss and it does not
    evict A or output objects. The single-M policy applies this rule only
    to experts with at most one M tile.
    """

    scalar_values = {
        "projection_k": projection_k,
        "projection_n": projection_n,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "element_bytes": element_bytes,
        "worker_count": worker_count,
        "l2_capacity": l2_capacity,
    }
    invalid_types = {
        name: value for name, value in scalar_values.items()
        if isinstance(value, bool) or not isinstance(value, (int, np.integer))
    }
    if invalid_types:
        raise TypeError(
            "CANN GroupedMatmul LRU scalar inputs must be integers: "
            f"{invalid_types}")
    invalid_values = {
        name: value for name, value in scalar_values.items() if value <= 0
    }
    if invalid_values:
        raise ValueError(
            "CANN GroupedMatmul LRU scalar inputs must be positive: "
            f"{invalid_values}")
    if (not isinstance(b_l2_cache_disabled, bool)
            or not isinstance(bypass_single_m_expert_weights, bool)):
        raise TypeError(
            "CANN GroupedMatmul B cache policy must be a boolean")
    if b_l2_cache_disabled and bypass_single_m_expert_weights:
        raise ValueError("CANN GroupedMatmul B bypass policies are exclusive")
    b_cache_policy = (
        2 if bypass_single_m_expert_weights else int(b_l2_cache_disabled))
    if not isinstance(tokens_per_expert, (list, tuple, np.ndarray)):
        raise TypeError(
            "CANN GroupedMatmul tokens_per_expert must be a sequence")
    counts = tuple(tokens_per_expert)
    if not counts:
        raise ValueError(
            "CANN GroupedMatmul tokens_per_expert cannot be empty")
    if any(isinstance(value, bool)
           or not isinstance(value, (int, np.integer)) for value in counts):
        raise TypeError(
            "CANN GroupedMatmul tokens_per_expert values must be integers")
    if any(value < 0 for value in counts):
        raise ValueError(
            "CANN GroupedMatmul tokens_per_expert cannot contain negatives")
    if not any(counts):
        raise ValueError(
            "CANN GroupedMatmul routing must contain a populated expert")
    normalized_counts = tuple(int(value) for value in counts)
    key = tuple(int(value) for value in scalar_values.values()) + (
        b_cache_policy, normalized_counts, residency_profile)
    if key in _cann_grouped_moe_cache:
        return _cann_grouped_moe_cache[key]
    occupancy, fraction = _residency_profile_arrays(residency_profile)
    count_array = np.ascontiguousarray(
        np.array(normalized_counts, dtype=np.int32))
    tile_class_stride = 2 * tile_m
    legacy_values = worker_count * 8
    class_values = worker_count * tile_class_stride
    output = np.zeros(legacy_values + class_values + 2, dtype=np.int64)
    _lib.simulate_cann_grouped_moe_operands(
        ctypes.c_int32(projection_k),
        ctypes.c_int32(projection_n),
        ctypes.c_int32(tile_m),
        ctypes.c_int32(tile_n),
        ctypes.c_int32(tile_k),
        ctypes.c_int32(element_bytes),
        ctypes.c_int32(worker_count),
        ctypes.c_int64(l2_capacity),
        ctypes.c_int32(b_cache_policy),
        count_array.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(len(normalized_counts)),
        occupancy.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        fraction.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(occupancy.size),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    tail_n = projection_n - ((projection_n - 1) // tile_n) * tile_n
    # The native histogram is contiguous in worker, N class and M extent.
    # nonzero visits populated entries in that same order, including tails.
    histogram = output[legacy_values:-2].reshape(worker_count, 2, tile_m)
    if tail_n == tile_n:
        histogram = histogram[:, :1]
    workers, widths, heights = histogram.nonzero()
    counts = histogram[workers, widths, heights].tolist()
    tile_classes = [[] for _ in range(worker_count)]
    for worker, n_class, m_index, count in zip(
            workers.tolist(), widths.tolist(), heights.tolist(), counts, strict=True):
        tile_classes[worker].append((m_index + 1, tile_n if n_class == 0 else tail_n, count))
    counters = output[:legacy_values].reshape(worker_count, 8).T.tolist()
    result = {
        "a_hits_by_worker": tuple(counters[0]),
        "a_misses_by_worker": tuple(counters[1]),
        "b_hits_by_worker": tuple(counters[2]),
        "b_misses_by_worker": tuple(counters[3]),
        "pair_hit_hit_by_worker": tuple(counters[4]),
        "pair_hit_miss_by_worker": tuple(counters[5]),
        "pair_miss_hit_by_worker": tuple(counters[6]),
        "pair_miss_miss_by_worker": tuple(counters[7]),
        "tile_classes_by_worker": tuple(map(tuple, tile_classes)),
        "l2_read_bytes": int(output[legacy_values + class_values]),
        "dram_read_bytes": int(output[legacy_values + class_values + 1]),
    }
    _cann_grouped_moe_cache[key] = result
    return result


_lib.simulate_gemm_tile_program_window.restype = None
_lib.simulate_gemm_tile_program_window.argtypes = [
    ctypes.POINTER(ctypes.c_int32),   # schedule [n_ctas, 3] = (m, n, k slice)
    ctypes.c_int32,                   # n_ctas
    ctypes.c_int32,                   # m extent
    ctypes.c_int32,                   # n extent
    ctypes.c_int32,                   # k extent
    ctypes.c_int32,                   # tile m
    ctypes.c_int32,                   # tile n
    ctypes.c_int32,                   # tile k
    ctypes.c_int32,                   # A element bytes
    ctypes.c_int32,                   # B element bytes
    ctypes.c_int32,                   # C element bytes
    ctypes.c_int32,                   # K split
    ctypes.c_int32,                   # uniform rounded K-slice boundaries
    ctypes.c_int32,                   # accumulate in place
    ctypes.c_int32,                   # resident CTA wave width
    ctypes.c_int64,                   # replacement capacity
    ctypes.POINTER(ctypes.c_int64),   # residency profile occupancy
    ctypes.POINTER(ctypes.c_double),  # residency profile DRAM fraction
    ctypes.c_int32,                   # residency profile point count
    ctypes.POINTER(ctypes.c_int64),   # per-operand totals, output refill, retained dirty bytes
]


@dataclasses.dataclass(frozen=True)
class TileProgramTraffic:
    """Per-operand traffic from one dense tile program replay."""

    a_l2_bytes: int
    a_dram_bytes: int
    b_l2_bytes: int
    b_dram_bytes: int
    output_l2_bytes: int
    output_dram_bytes: int

    @property
    def l2_bytes(self) -> int:
        return self.a_l2_bytes + self.b_l2_bytes + self.output_l2_bytes

    @property
    def dram_bytes(self) -> int:
        return self.a_dram_bytes + self.b_dram_bytes + self.output_dram_bytes


@dataclasses.dataclass(frozen=True)
class GemmTileTraffic(TileProgramTraffic):
    """Output refills and dirty bytes retained when the last CTA retires."""

    output_read_miss_bytes: int
    resident_dirty_bytes: int


@dataclasses.dataclass(frozen=True)
class RasterLineTraffic:
    """Client ingress, home-to-client counters and post-coalescing lookup load."""

    issued_a: int
    issued_b: int
    stores: int
    miss_a: int
    miss_b: int
    writeback: int
    dirty: int
    hit_01: int
    hit_10: int
    miss_01: int
    miss_10: int
    merged_01: int
    merged_10: int
    fills: int
    resident_copies: int
    copy_hits: int
    resident: int
    remote_stores: int
    joined_01: int
    joined_10: int
    stage_bytes: np.ndarray = dataclasses.field(repr=False, compare=False)


def simulate_raster_lines(panels, phases, groups, capacity, line, extents, *,
                          fifo, scramble, replicate, coalesce=False, weight_offset_lines=0):
    """Replay cold panels in their original order, keeping only discrete bytes."""
    if (len(extents) != 3 or any(type(x) is not int or x <= 0 for x in
                                (phases, groups, capacity, line, *extents))
            or any(type(x) is not bool for x in (fifo, scramble, replicate, coalesce))
            or type(weight_offset_lines) is not int or weight_offset_lines < 0
            or (weight_offset_lines and groups <= 2)
            or extents[1] // line + weight_offset_lines >= 2**31
            or any(x % line or x // line >= 2**31 for x in extents)
            or capacity % (line * groups) or capacity // (line * groups) > 2**29
            or phases * groups >= 2**31 or ((replicate or coalesce) and groups != 2)
            or (coalesce and replicate)):
        raise ValueError("invalid line replay geometry or policy")
    rectangles = np.ascontiguousarray(panels)
    if (rectangles.dtype != np.int64 or rectangles.ndim != 2 or rectangles.shape[1] != 7
            or not 0 < len(rectangles) < 2**31
            or max(extents) * len(rectangles) >= 2**63):
        raise ValueError("expected bounded integer panel rectangles")
    address_limits = [x // line for x in extents]
    if weight_offset_lines:
        # Reserve a gap in B's key space without accessing or allocating it.
        # The native mapping hashes the operand-relative index. Its bound
        # includes the gap, while the physical byte checks below exclude it.
        weights = rectangles[:, 0] == 1
        starts = rectangles[weights, 1]
        if np.any(starts < 0) or np.any(starts >= address_limits[1]):
            raise ValueError("out-of-bounds weight panel")
        rectangles = rectangles.copy()
        rectangles[weights, 1] += weight_offset_lines
        address_limits[1] += weight_offset_lines
    # The native entry point operates in whole lines. Convert its counters
    # once here so all downstream checks and prices use bytes.
    entry = _lib.simulate_raster_line_requests
    array = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    entry.argtypes = [array, *([ctypes.c_int32] * 8), *([ctypes.c_int64] * 3), array, array]
    entry.restype = ctypes.c_int
    totals = np.zeros(len(dataclasses.fields(RasterLineTraffic)) - 1, dtype=np.int64)
    loads = np.zeros((phases, groups), dtype=np.int64)
    if entry(rectangles, len(rectangles), phases, groups, capacity // (line * groups),
             fifo, scramble, replicate, coalesce, *address_limits, totals, loads):
        raise ValueError("out-of-bounds line replay or unordered phases")
    loads *= line
    loads.flags.writeable = False
    t = RasterLineTraffic(*(int(x) * line for x in totals), loads)
    if (t.stores != extents[2] or t.writeback + t.dirty != t.stores
            or not extents[0] <= t.miss_a <= t.issued_a or not extents[1] <= t.miss_b <= t.issued_b
            or t.issued_a + t.issued_b != loads.sum() + t.joined_01 + t.joined_10
            or t.resident > capacity or (not coalesce and (t.joined_01 or t.joined_10))
            or (coalesce and (t.merged_01 != t.hit_01 or t.merged_10 != t.hit_10))
            or t.miss_a + t.miss_b + t.hit_01 + t.hit_10 + t.copy_hits > loads.sum()
            or t.miss_01 + t.miss_10 > t.miss_a + t.miss_b
            or t.merged_01 > t.hit_01 or t.merged_10 > t.hit_10
            or t.fills != (t.hit_01 + t.hit_10 if replicate else 0)
            or t.resident_copies > t.fills):
        raise ValueError("line replay failed traffic conservation")
    return t


def _single_m_tile_traffic(schedule, m, n, k, tile_m, tile_n, tile_k,
                           a_bytes, b_bytes, c_bytes, wave_size, capacity) -> GemmTileTraffic | None:
    """Exact cold LRU distances for an unsplit, increasing N raster.

    Each B panel and each C tile is touched once. All CTAs in a wave
    alternate the same A panel with their own B panels. Require an adjacent
    A/B pair and the entire output (separately) to fit. Otherwise use the
    general replay in simulate_gemm_tile_program_window.
    """
    count = len(schedule)
    panels, tail_k = divmod(k, tile_k)
    if (tail_k or count != (n - 1) // tile_n + 1
            or max(tile_k * (m * a_bytes + tile_n * b_bytes), m * n * c_bytes) > capacity):
        return None
    # Stay inside the native replay's slot bound, signed dimensions, object
    # sizes and exactly rounded byte totals. Its object bound also implies
    # that the N and K tile indexes fit the native key encoding.
    a_total = m * k * a_bytes
    b_total = n * k * b_bytes
    c_total = m * n * c_bytes
    if ((count + 1) * panels + count > 4_000_000
            or max(tile_m, n, k + tile_k - 1, count + wave_size - 1,
                   m * tile_k * a_bytes, tile_n * tile_k * b_bytes,
                   m * tile_n * c_bytes) >= 1 << 31
            or capacity >= 1 << 63 or max(count * a_total, b_total, c_total) >= 1 << 52
            or schedule[:, ::2].any()
            or not np.array_equal(schedule[:, 1], np.arange(count, dtype=np.int32))):
        return None

    a_dram = a_total
    dirty = c_total
    preceding_waves = (count - 1) // wave_size
    if preceding_waves:
        width = wave_size * tile_n
        last = n - preceding_waves * width
        # From the last use of A[j] to its next wave's first use, include
        # all A, the preceding wave's output, its final B tile at j and
        # one wave of B for every other K panel. A short final wave removes
        # (width - last) columns from each of the j earlier panels.
        distance = (a_total + width * m * c_bytes
                    + (tile_n + (panels - 1) * width) * tile_k * b_bytes)
        if distance > capacity:
            decrement = (width - last) * tile_k * b_bytes
            misses = panels if not decrement else min(
                panels, (distance - capacity + decrement - 1) // decrement)
            a_dram += (preceding_waves - 1) * a_total + misses * m * tile_k * a_bytes

        # All last-wave writes survive. For older C tiles, the more recent
        # distinct suffix includes A just once, plus B and C for each later
        # column. The oldest retained wave may have only a suffix of C left.
        column_bytes = k * b_bytes + m * c_bytes
        room = max(0, capacity - a_total - last * column_bytes)
        waves, remaining = divmod(room, width * column_bytes)
        output_tile = tile_n * m * c_bytes
        dirty = min(c_total, (last + waves * width) * m * c_bytes
                    + min(wave_size, remaining // output_tile) * output_tile)
    return GemmTileTraffic(count * a_total, a_dram, b_total, b_total,
                           c_total, c_total, 0, dirty)


# Only predict_cache_scenario sets this, within a fresh prediction scope.
_RASTER_STUDY = ContextVar("gemm_raster_study", default=None)


def simulate_gemm_tile_program(
        schedule_mnz, *, m_extent: int, n_extent: int, k_extent: int,
        tile_m: int, tile_n: int, tile_k: int,
        a_element_bytes: int, b_element_bytes: int, c_element_bytes: int,
        split_k: int, accumulate_in_place: bool, wave_size: int,
        capacity_bytes: int,
        residency_profile: tuple[tuple[int, float], ...] = (),
        uniform_split_k_tiles: bool = False,
        long_first_split_k_tiles: bool = False,
        ) -> GemmTileTraffic:
    """Price one dense tile program through the shared L2-to-DRAM miss core.

    ``schedule_mnz`` is the CTA-to-tile schedule the hardware launch package
    derives from its own raster facts, in dispatch order.  Every remaining
    input is either a retained launch fact or a hardware numeric parameter;
    the solver behind this call is shared with every other family.
    """

    values = {
        "m extent": m_extent,
        "n extent": n_extent,
        "k extent": k_extent,
        "tile m": tile_m,
        "tile n": tile_n,
        "tile k": tile_k,
        "A element bytes": a_element_bytes,
        "B element bytes": b_element_bytes,
        "C element bytes": c_element_bytes,
        "K split": split_k,
        "wave width": wave_size,
        "capacity": capacity_bytes,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"tile program {name} must be an integer")
        if value <= 0:
            raise ValueError(f"tile program {name} must be positive")
        if int(value) >= (2**63 if name == "capacity" else 2**31):
            raise ValueError(f"tile program {name} exceeds the native integer range")
    # Validate before allocating a schedule, narrowing to int32, or using
    # the single-row fast path. Partial and reordered traversals are legal.
    count = len(schedule_mnz)
    if not count:
        raise TypeError("tile program schedule must have shape [N, 3]")
    m, n, k = int(m_extent), int(n_extent), int(k_extent)
    tm, tn, tk = int(tile_m), int(tile_n), int(tile_k)
    mt, nt = gemm_raster_shape(m, n, k, tm, tn, tk, int(split_k), entries=count)
    if (count + int(wave_size) >= 2**31
            or max(min(m, tm) * min(k, tk) * int(a_element_bytes),
                   min(n, tn) * min(k, tk) * int(b_element_bytes),
                   min(m, tm) * min(n, tn) * int(c_element_bytes)) >= 2**31):
        raise ValueError("tile program wave or object size exceeds the native integer range")
    schedule = np.asarray(schedule_mnz)
    if schedule.shape != (count, 3) or schedule.dtype.kind not in "iu":
        raise TypeError("tile program schedule must have integer shape [N, 3]")
    if schedule.min() < 0 or any(int(a) >= b for a, b in zip(schedule.max(axis=0), (mt, nt, int(split_k)))):
        raise ValueError("tile program schedule coordinate is outside the GEMM raster")
    schedule = np.ascontiguousarray(schedule, dtype=np.int32)
    if not isinstance(accumulate_in_place, bool):
        raise TypeError("tile program accumulation mode must be a boolean")
    if not isinstance(uniform_split_k_tiles, bool):
        raise TypeError("tile program uniform K slices must be a boolean")
    if not isinstance(long_first_split_k_tiles, bool):
        raise TypeError("tile program long-first K slices must be a boolean")
    if long_first_split_k_tiles and (uniform_split_k_tiles or split_k == 1):
        raise ValueError("long-first K slices require a nonuniform split program")
    # Keep the original proportional and uniform native selectors at 0/1.
    slice_policy = 2 if long_first_split_k_tiles else int(uniform_split_k_tiles)
    occupancy, fraction = _residency_profile_arrays(residency_profile)
    study = _RASTER_STUDY.get()
    if study is not None:
        if occupancy.size or split_k != 1 or accumulate_in_place:
            raise NotImplementedError("cache study needs a single unsplit raster without a residency curve")
        return study.replay(schedule, m_extent, n_extent, k_extent, tile_m, tile_n, tile_k,
                            a_element_bytes, b_element_bytes, c_element_bytes, wave_size, capacity_bytes)
    if (not occupancy.size and all(type(value) is int for value in values.values())
            and split_k == 1 and m_extent <= tile_m):
        traffic = _single_m_tile_traffic(
            schedule, m_extent, n_extent, k_extent, tile_m, tile_n, tile_k,
            a_element_bytes, b_element_bytes, c_element_bytes, wave_size, capacity_bytes)
        if traffic is not None:
            return traffic
    output = np.zeros(8, dtype=np.int64)
    _lib.simulate_gemm_tile_program_window(
        schedule.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(schedule.shape[0]),
        ctypes.c_int32(int(m_extent)), ctypes.c_int32(int(n_extent)),
        ctypes.c_int32(int(k_extent)),
        ctypes.c_int32(int(tile_m)), ctypes.c_int32(int(tile_n)),
        ctypes.c_int32(int(tile_k)),
        ctypes.c_int32(int(a_element_bytes)),
        ctypes.c_int32(int(b_element_bytes)),
        ctypes.c_int32(int(c_element_bytes)),
        ctypes.c_int32(int(split_k)),
        ctypes.c_int32(slice_policy),
        ctypes.c_int32(1 if accumulate_in_place else 0),
        ctypes.c_int32(int(wave_size)),
        ctypes.c_int64(int(capacity_bytes)),
        occupancy.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        fraction.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(occupancy.size),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return GemmTileTraffic(*(int(value) for value in output))


def _residency_profile_arrays(residency_profile):
    """Validate one hardware residency profile and return its C arrays."""

    if not isinstance(residency_profile, tuple):
        raise TypeError("residency profile must be a tuple of points")
    occupancy = []
    fraction = []
    for point in residency_profile:
        if not isinstance(point, tuple) or len(point) != 2:
            raise TypeError(
                "residency profile points must be (occupancy, fraction)")
        bytes_value, served = point
        if (isinstance(bytes_value, bool)
                or not isinstance(bytes_value, (int, np.integer))):
            raise TypeError("residency profile occupancy must be an integer")
        if bytes_value <= 0:
            raise ValueError("residency profile occupancy must be positive")
        if isinstance(served, bool) or not isinstance(
                served, (int, float, np.floating)):
            raise TypeError("residency profile fraction must be a number")
        if not 0.0 <= float(served) <= 1.0:
            raise ValueError("residency profile fraction must be in [0, 1]")
        if occupancy and bytes_value <= occupancy[-1]:
            raise ValueError("residency profile occupancy must ascend")
        if fraction and float(served) < fraction[-1]:
            raise ValueError(
                "residency profile fraction must be non-decreasing")
        occupancy.append(int(bytes_value))
        fraction.append(float(served))
    return (
        np.ascontiguousarray(occupancy, dtype=np.int64),
        np.ascontiguousarray(fraction, dtype=np.float64),
    )


_lib.simulate_moe_tile_program.restype = None
_lib.simulate_moe_tile_program.argtypes = [
    ctypes.c_int32,                   # M tiles
    ctypes.c_int32,                   # N tiles
    ctypes.c_int32,                   # group size over M
    ctypes.c_int32,                   # K extent
    ctypes.c_int32,                   # K block
    ctypes.c_int32,                   # N extent
    ctypes.c_int32,                   # N block
    ctypes.c_int32,                   # element bytes
    ctypes.c_int32,                   # C bytes per routed row
    ctypes.c_int32,                   # M block rows
    ctypes.c_int32,                   # resident CTA wave width
    ctypes.POINTER(ctypes.c_int32),   # tokens per expert
    ctypes.c_int32,                   # expert count
    ctypes.c_int64,                   # replacement capacity
    ctypes.POINTER(ctypes.c_int64),   # residency profile occupancy
    ctypes.POINTER(ctypes.c_double),  # residency profile DRAM fraction
    ctypes.c_int32,                   # residency profile point count
    ctypes.POINTER(ctypes.c_int64),   # out[6]
]

_moe_tile_program_cache: dict = RuntimeCache()


def _single_tile_expert_traffic(geometry, rows):
    """Cold LRU for one M tile per populated expert in grouped CTA order.

    Every B panel and C tile is unique. Between consecutive uses of A the
    swizzle visits each expert in its group once. If one such round fits,
    only a wave boundary can evict A. Require a full group per wave so
    consecutive uses cannot skip an entire intervening wave.
    """
    (m_tiles, n_tiles, group, k, block_k, n, block_n, size, c_row, block_m,
     wave, capacity) = geometry
    panels, tail_k = divmod(k, block_k)
    if (group > min(len(rows), wave) or tail_k or n != n_tiles * block_n
            or len(rows) > m_tiles):
        return None
    largest = max(rows)
    unit = block_k * size
    b_panel = block_n * unit
    if largest > block_m or max(group * (largest * unit + b_panel), largest * c_row) > capacity:
        return None
    programs = len(rows) * n_tiles
    total_rows = sum(rows)
    a_bytes = total_rows * k * size
    b_bytes = len(rows) * k * n * size
    c_bytes = total_rows * n_tiles * c_row
    # Respect the native replay's object bound, key fields, signed launch
    # dimensions and exact integer byte sums before skipping the traversal.
    if ((len(rows) + programs) * panels + programs > 4_000_000
            or len(rows) >= 1 << 18 or n_tiles >= 1 << 20
            or max(m_tiles * n_tiles + wave, k + block_k - 1, n, block_m + largest - 1,
                   largest * unit, b_panel, largest * c_row) >= 1 << 31
            or capacity >= 1 << 63 or max(a_bytes * n_tiles, b_bytes, c_bytes) >= 1 << 52):
        return None

    a_dram = a_bytes
    group_programs = group * n_tiles
    if wave < programs and wave % group_programs:
        from itertools import accumulate
        prefix = tuple(accumulate(rows, initial=0))

        def panel_bytes(start, end):
            # B is unique per program. A is unique per participating expert.
            # Only the last column of the first group and the first column
            # of the last group can leave experts outside this interval.
            first = start // group_programs * group
            limit = min(first + group, len(rows))
            left = first + max(0, start - (limit * n_tiles - (limit - first)))
            last = (end - 1) // group_programs * group
            right = min(last + group, len(rows), last + end - last * n_tiles)
            return (end - start) * b_panel + (prefix[right] - prefix[left]) * unit

        def written_rows(position):
            first = position // group_programs * group
            limit = min(first + group, len(rows))
            columns, tail = divmod(position - first * n_tiles, limit - first)
            return (prefix[first] * n_tiles + columns * (prefix[limit] - prefix[first])
                    + prefix[first + tail] - prefix[first])

        for boundary in range(wave, programs, wave):
            group_index, offset = divmod(boundary, group_programs)
            if not offset:
                continue
            end = min(boundary + wave, programs)
            if group == 1:
                expert = group_index
                first, start = divmod(boundary - wave, n_tiles)
                stop = (end - 1) // n_tiles + 1
                before = wave * b_panel + (prefix[expert + 1] - prefix[first]) * unit
                after = (end - boundary) * b_panel + (prefix[stop] - prefix[expert]) * unit
                output_rows = ((prefix[expert] - prefix[first]) * n_tiles
                               + offset * rows[expert] - start * rows[first])
                crossing_bytes = rows[expert] * unit
                round_bytes = crossing_bytes + b_panel
            else:
                first = group_index * group
                width = min(group, len(rows) - first)
                # Only experts appearing on both sides can incur a reload.
                left = max(0, offset - (n_tiles - 1) * width)
                right = min(offset, width)
                if left == right:
                    continue
                crossing_bytes = (prefix[first + right] - prefix[first + left]) * unit
                round_bytes = (prefix[first + width] - prefix[first]) * unit + width * b_panel
                before = panel_bytes(boundary - wave, boundary)
                after = panel_bytes(boundary, end)
                output_rows = written_rows(boundary) - written_rows(boundary - wave)
            # For panel j, count one round of A and B at j, the first
            # wave's remaining K panels and writes, then the next wave's
            # first j panels. These are all distinct. The distance is
            # affine in j, so count misses from its larger endpoint.
            excess = (round_bytes + output_rows * c_row
                      + (panels - 1) * max(before, after) - capacity)
            if excess > 0:
                delta = abs(before - after)
                misses = panels if not delta else min(panels, (excess + delta - 1) // delta)
                a_dram += misses * crossing_bytes
    return TileProgramTraffic(a_bytes * n_tiles, a_dram, b_bytes, b_bytes, c_bytes, c_bytes)


def simulate_moe_tile_program(
        *, m_tiles: int, n_tiles: int, group_size_m: int, k_extent: int,
        block_k: int, n_extent: int, block_n: int, element_bytes: int,
        c_row_bytes: int,
        block_m: int, wave_size: int, tokens_per_expert,
        capacity_bytes: int,
        residency_profile: tuple[tuple[int, float], ...] = (),
        ) -> TileProgramTraffic:
    """Price one grouped MoE tile program through the shared miss core.

    Geometry and routing are launch facts; capacity and replacement grading
    are hardware numeric parameters.  The solver is the one every other
    family uses.
    """

    values = {
        "M tiles": m_tiles,
        "N tiles": n_tiles,
        "group size": group_size_m,
        "K extent": k_extent,
        "K block": block_k,
        "N extent": n_extent,
        "N block": block_n,
        "element bytes": element_bytes,
        "C row bytes": c_row_bytes,
        "M block": block_m,
        "wave width": wave_size,
        "capacity": capacity_bytes,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"MoE tile program {name} must be an integer")
        if value <= 0:
            raise ValueError(f"MoE tile program {name} must be positive")
    if not isinstance(tokens_per_expert, (list, tuple, np.ndarray)):
        raise TypeError("MoE tokens_per_expert must be a sequence")
    counts = tuple(int(value) for value in tokens_per_expert)
    if not counts:
        raise ValueError("MoE tokens_per_expert cannot be empty")
    if any(value < 0 for value in counts):
        raise ValueError("MoE tokens_per_expert cannot contain negatives")
    if not any(counts):
        raise ValueError("MoE routing must contain a populated expert")
    # An expert with no routed token contributes no M tile, so it produces
    # neither an access nor a resident object: the replay walks only the
    # populated tiles, and an expert index reaches the stream solely as the
    # distinct label separating one expert's weight objects from another's.
    # Dropping the empty experts therefore leaves the access sequence, the
    # object identities, and the resident-object bound unchanged, while
    # collapsing every routing that differs only in which experts stayed
    # empty onto one physical program.
    populated_counts = tuple(value for value in counts if value)
    key = (tuple(int(value) for value in values.values()), populated_counts,
           residency_profile)
    if key in _moe_tile_program_cache:
        return _moe_tile_program_cache[key]
    if type(residency_profile) is tuple and not residency_profile:
        result = _single_tile_expert_traffic(key[0], populated_counts)
        if result is not None:
            _moe_tile_program_cache[key] = result
            return result
    counts = populated_counts
    occupancy, fraction = _residency_profile_arrays(residency_profile)
    count_array = np.ascontiguousarray(np.array(counts, dtype=np.int32))
    output = np.zeros(6, dtype=np.int64)
    _lib.simulate_moe_tile_program(
        ctypes.c_int32(int(m_tiles)), ctypes.c_int32(int(n_tiles)),
        ctypes.c_int32(int(group_size_m)), ctypes.c_int32(int(k_extent)),
        ctypes.c_int32(int(block_k)),
        ctypes.c_int32(int(n_extent)), ctypes.c_int32(int(block_n)),
        ctypes.c_int32(int(element_bytes)),
        ctypes.c_int32(int(c_row_bytes)), ctypes.c_int32(int(block_m)),
        ctypes.c_int32(int(wave_size)),
        count_array.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(len(counts)),
        ctypes.c_int64(int(capacity_bytes)),
        occupancy.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        fraction.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(occupancy.size),
        output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    result = TileProgramTraffic(*(int(value) for value in output))
    _moe_tile_program_cache[key] = result
    return result


def simulate_attention_prefill_residency(
        *, batch: int, query_heads: int, kv_heads: int, head_dim: int,
        element_bytes: int, query_tile: int, kv_panel: int,
        query_lengths, kv_lengths, wave_size: int, capacity_bytes: int,
        query_tile_is_slowest: bool = True, reverse_query_tiles: bool = False,
) -> tuple[int, int]:
    """Replay one causal attention prefill program through the shared core.

    The launch retains the dispatch order its grid states -- ``(query_heads,
    batch, query_tiles)`` with x fastest, so the query tile is the *slowest*
    dimension -- and causal masking states which K/V panels each query tile
    reads.  That is the whole access sequence; the replacement decision
    behind it is the same core the dense and grouped families use.

    The order is what makes this program different from a dense GEMM, and the
    two MACA prefill programs order it differently.  ``query_tile_is_slowest``
    selects which: the grid the launch states is ``(query_heads, batch,
    query_tiles)`` for one and ``(query_heads, query_tiles, batch)`` for the
    other, x fastest in both.  Two query tiles of one request are therefore
    ``query_heads * batch`` programs apart in the first and only
    ``query_heads`` apart in the second, and every intervening program's K/V
    panels sit between one tile's reference to a panel and the next tile's.
    Whether the panel survives that distance is a capacity question, and it is
    why the same geometry retains under one order and not the other.

    Returns the read path's ``(l2_request_bytes, dram_bytes)``; the caller
    owns the write side.
    """

    values = {
        "batch": batch, "query heads": query_heads, "kv heads": kv_heads,
        "head dimension": head_dim, "element bytes": element_bytes,
        "query tile": query_tile, "K/V panel": kv_panel,
        "wave width": wave_size, "capacity": capacity_bytes,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"attention prefill {name} must be an integer")
        if value <= 0:
            raise ValueError(f"attention prefill {name} must be positive")
    if not isinstance(query_tile_is_slowest, bool) or not isinstance(reverse_query_tiles, bool):
        raise TypeError("attention prefill grid order and reverse_query_tiles must be boolean")
    if query_heads % kv_heads != 0:
        raise ValueError(
            "attention prefill query heads must be a multiple of kv heads")
    q_lengths = tuple(query_lengths)
    k_lengths = tuple(kv_lengths)
    if len(q_lengths) != batch or len(k_lengths) != batch:
        raise ValueError("attention prefill request lengths must cover every batch entry")
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in q_lengths + k_lengths):
        raise TypeError("attention prefill request lengths must be integers")
    if any(value <= 0 for value in q_lengths + k_lengths):
        raise ValueError("attention prefill request lengths must be positive")
    if any(q > k for q, k in zip(q_lengths, k_lengths, strict=True)):
        raise ValueError("attention prefill query length cannot exceed its K/V length")

    # Compute bounds in Python integers before narrowing to the trace ABI.
    query_heads, kv_heads = int(query_heads), int(kv_heads)
    longest = int(max(q_lengths))
    query_tile, kv_panel = min(int(query_tile), longest), int(kv_panel)
    row_bytes = int(head_dim) * int(element_bytes)
    panel_bytes = 2 * kv_panel * row_bytes
    limit = np.iinfo(np.int32).max
    if max(panel_bytes, query_tile * row_bytes) > limit:
        raise ValueError("LRU access size exceeds the C ABI range")
    if int(capacity_bytes) > np.iinfo(np.int64).max:
        raise ValueError("LRU capacity exceeds the C ABI range")
    query_tiles = -(-longest // query_tile)
    max_panels = -(-int(max(k_lengths)) // kv_panel)
    if max(query_tiles, max_panels, int(batch)) * query_heads > limit:
        raise ValueError("LRU access trace exceeds the C ABI length")

    # Physical order includes empty query tiles. They occupy wave slots but
    # make no requests. Evaluate bottom-right causal reach once per tile.
    q = np.asarray(q_lengths, dtype=np.int64)[:, None]
    k = np.asarray(k_lengths, dtype=np.int64)[:, None]
    tiles = np.arange(query_tiles, dtype=np.int64)
    if reverse_query_tiles:
        tiles = tiles[::-1]
    start = tiles * query_tile
    rows = np.clip(q - start, 0, query_tile)
    attended = k - q + np.minimum(start + query_tile, q)
    panels = np.where(rows > 0, -(-attended // kv_panel), 0)
    entries = np.broadcast_to(np.arange(int(batch))[:, None], rows.shape)
    order = "F" if query_tile_is_slowest else "C"
    rows, panels, entries = (a.ravel(order=order) for a in (rows, panels, entries))
    count = (int(np.count_nonzero(rows)) + int(panels.sum())) * query_heads
    if count > limit:
        raise ValueError("LRU access trace exceeds the C ABI length")

    # Q objects occur once and use the program ordinal. K/V keys are
    # disjoint (request, KV head, panel) indices with fixed panel size.
    # This proves size consistency without a second per-access dictionary.
    programs = rows.size * query_heads
    keys = np.empty(count, dtype=np.uint64)
    sizes = np.full(count, panel_bytes, dtype=np.int32)
    group = query_heads // kv_heads
    width = min(int(wave_size), programs)
    steps = np.arange(max_panels, dtype=np.int64)[:, None]
    cursor = 0
    for first in range(0, programs, width):
        positions = np.arange(first, min(first + width, programs), dtype=np.int64)
        positions = positions[rows[positions // query_heads] > 0]
        if not positions.size:
            continue
        tile, head = divmod(positions, query_heads)
        end = cursor + positions.size
        keys[cursor:end] = positions
        sizes[cursor:end] = rows[tile] * row_bytes
        # Preserve every repeated head read. At each panel the participating
        # programs issue in grid order, dropping out at their causal limit.
        reach = panels[tile]
        base = programs + (entries[tile] * kv_heads + head // group) * max_panels
        step = steps[:reach.max()]
        wave_keys = (base + step)[step < reach]
        cursor = end + wave_keys.size
        keys[end:cursor] = wave_keys
    if cursor != count:
        raise AssertionError("attention prefill trace lost a physical access")
    return _replay_lru_trace(keys, sizes, int(capacity_bytes))
