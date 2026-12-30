import ctypes
import functools
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import warnings


def _build(flags=()):
    source = Path(__file__).with_name("profiled_routing.c")
    with tempfile.TemporaryDirectory(prefix="midlayer-profiled-routing-") as directory:
        output = Path(directory) / "profiled_routing.so"
        compiler = os.environ["CC"] if "CC" in os.environ else "cc"
        result = subprocess.run((compiler, "-O3", "-std=c99", "-shared", "-fPIC",
            str(source), *flags, "-o", str(output)), capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("native expert routing build failed: " + result.stderr)
        return ctypes.CDLL(str(output))


@functools.lru_cache(maxsize=1)
def _library():
    library = _build()
    function = library.midlayer_profiled_weighted_counts
    function.argtypes = (ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64))
    function.restype = ctypes.c_int
    return function


def sample(weights, ratios, topk):
    if type(topk) is not int or topk < 1:
        raise ValueError("native profiled routing requires positive integer top-k")
    if (not isinstance(weights, tuple) or not isinstance(ratios, tuple)
            or not weights or len(ratios) % topk or len(weights) < topk
            or any(type(weight) is not float or not math.isfinite(weight) or weight < 0
                for weight in weights)
            or any(type(ratio) is not float or not 0.0 <= ratio < 1.0 for ratio in ratios)):
        raise TypeError("native profiled routing requires validated float weights and ratios")
    function = _library()
    native_weights = (ctypes.c_double * len(weights))(*weights)
    native_ratios = (ctypes.c_double * len(ratios))(*ratios)
    counts = (ctypes.c_uint64 * len(weights))()
    status = function(native_weights, len(weights), len(ratios) // topk,
        topk, native_ratios, counts)
    if status == -2:
        raise ValueError("profiled MoE routing exhausted positive expert weights")
    if status != 0:
        raise RuntimeError("native profiled MoE routing could not allocate its index state")
    result = tuple(counts)
    if sum(result) != len(ratios):
        raise RuntimeError("native profiled MoE routing did not conserve its input assignments")
    return result


@functools.lru_cache(maxsize=1)
def _uniform_cdll():
    """Optional batch implementation using the active Python environment's OpenSSL."""
    include = Path(sys.prefix) / "include"
    crypto = Path(sys.prefix) / "lib" / "libcrypto.so"
    compiler = os.environ["CC"] if "CC" in os.environ else "cc"
    if (not (include / "openssl/evp.h").is_file() or not crypto.is_file()
            or shutil.which(compiler) is None):
        warnings.warn("Native uniform routing unavailable, using the Python sampler",
                      RuntimeWarning, stacklevel=2)
        return None
    return _build(("-DMIDLAYER_UNIFORM_ROUTES", "-I", str(include), str(crypto)))


@functools.lru_cache(maxsize=1)
def _uniform_library():
    library = _uniform_cdll()
    if library is None:
        return None
    function = library.midlayer_uniform_counts
    function.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64))
    function.restype = ctypes.c_int
    return function


def uniform_counts(prefix, offset, tokens, experts, topk):
    """Return None if this environment only supports the Python sampler."""
    if (type(prefix) is not bytes or not prefix
            or any(type(n) is not int for n in (offset, tokens, experts, topk))
            or not 0 < tokens < 2**64 or not 0 <= offset <= 2**64 - tokens
            or not 1 <= topk <= experts < 2**32):
        raise ValueError("uniform routing requires a valid prefix, token range and expert dimensions")
    function = _uniform_library()
    if function is None:
        return None
    counts = (ctypes.c_uint64 * experts)()
    if function(prefix, len(prefix), offset, tokens, experts, topk, counts):
        raise RuntimeError("native uniform expert routing failed")
    result = tuple(counts)
    if sum(result) != tokens * topk or max(result) > tokens:
        raise RuntimeError("native uniform expert routing produced invalid assignments")
    return result


@functools.lru_cache(maxsize=1)
def _uniform_histogram_library():
    library = _uniform_cdll()
    if library is None:
        return None
    function = library.midlayer_uniform_histograms
    function.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64))
    function.restype = ctypes.c_int
    return function


def uniform_histograms(prefix, offset, row_tokens, experts, topk):
    """Return one exact uniform histogram per contiguous request row."""
    if (type(prefix) is not bytes or not prefix
            or type(offset) is not int or offset < 0
            or not isinstance(row_tokens, tuple) or not row_tokens
            or any(type(n) is not int or n < 0 for n in row_tokens)
            or type(experts) is not int or type(topk) is not int
            or not 1 <= topk <= experts < 2**32):
        raise ValueError("uniform routing requires valid row dimensions")
    total = sum(row_tokens)
    if not total or total - 1 > 2**64 - 1 - offset:
        raise ValueError("uniform routing requires a valid token range")
    function = _uniform_histogram_library()
    if function is None:
        return None
    rows = (ctypes.c_uint64 * len(row_tokens))(*row_tokens)
    values = (ctypes.c_uint64 * (len(row_tokens) * experts))()
    if function(prefix, len(prefix), offset, rows, len(row_tokens), experts, topk, values):
        raise RuntimeError("native uniform expert routing histograms failed")
    result = tuple(
        tuple(values[row * experts + expert] for expert in range(experts))
        for row in range(len(row_tokens)))
    for counts, tokens in zip(result, row_tokens, strict=True):
        if sum(counts) != tokens * topk or (counts and max(counts) > tokens):
            raise RuntimeError("native uniform expert routing histogram is invalid")
    return result
