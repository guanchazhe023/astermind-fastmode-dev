"""Optional native backend for per-Cell binary dependency instructions."""
from array import array
from ctypes import (CDLL, POINTER, c_char_p, c_double, c_int32, c_int64, c_size_t,
                    c_uint32, c_void_p, cast, create_string_buffer)
from functools import lru_cache
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "build" / "fast_operators.so"


@lru_cache(maxsize=1)
def _crypto_library():
    try:
        import _hashlib
        lib = CDLL(_hashlib.__file__)
        if hasattr(lib, "SHA256"):
            return lib
    except (AttributeError, ImportError, OSError):
        pass
    # Some isolated scheduler environments link Python statically.
    return CDLL("libcrypto.so.3")


@lru_cache(maxsize=1)
def _block_encoder():
    try:
        encode = CDLL(str(LIBRARY)).astermind_token_blocks_v1
        digest = _crypto_library().SHA256
    except (AttributeError, ImportError, OSError):
        return None
    encode.argtypes = (c_char_p, c_size_t, c_uint32, c_uint32, c_uint32, c_char_p,
                       c_void_p, c_size_t, c_void_p, c_size_t, c_void_p)
    encode.restype = c_int32
    return encode, digest


def token_blocks(label, first, width, count, parent):
    """Encode whole blocks inside one symbolic run, or defer to Python."""
    if (type(parent) is not bytes or len(parent) != 32 or first < 0 or
            not 0 < count <= 65536 or not 0 < width <= 65536 or first + width*count >= 2**32):
        return None
    functions = _block_encoder()
    if functions is None:
        return None
    text = label.encode()
    capacity = 32 + width*(len(text)+18)
    if capacity > 2**20:
        return None
    encode, digest = functions
    buffer = create_string_buffer(32*count)
    if encode(text, len(text), first, width, count, parent, buffer, len(buffer),
              create_string_buffer(capacity), capacity, digest):
        data = buffer.raw
        return [data[i:i+32] for i in range(0, len(data), 32)]
    return None


@lru_cache(maxsize=1)
def _routing_backend():
    """Optional standard EVP context copy, using the same SHA-256 algorithm."""
    try:
        lib = _crypto_library()
        sample = CDLL(str(LIBRARY)).astermind_routing_v2
        names = ("EVP_MD_CTX_new", "EVP_MD_CTX_free", "EVP_sha256", "EVP_DigestInit_ex",
                 "EVP_DigestUpdate", "EVP_MD_CTX_copy_ex", "EVP_DigestFinal_ex")
        ops = (c_void_p * len(names))(*(cast(getattr(lib, name), c_void_p) for name in names))
    except (AttributeError, OSError):
        return None
    sample.argtypes = (c_char_p, c_size_t, c_uint32, c_uint32, c_uint32,
                       POINTER(c_uint32), c_size_t, c_void_p)
    sample.restype = c_int32
    return sample, ops, lib


@lru_cache(maxsize=1)
def _active_groups():
    try:
        sample = CDLL(str(LIBRARY)).astermind_active_groups_v1
    except (AttributeError, OSError):
        return None
    sample.argtypes = (c_char_p, c_size_t, POINTER(c_uint32), c_size_t,
                       c_uint32, c_uint32, POINTER(c_uint32), c_void_p)
    sample.restype = c_int32
    return sample


def group_sampler(width, token_counts, experts, topk):
    """Bind an immutable group layout. All step-specific labels remain inputs."""
    groups = len(token_counts)
    if (type(width) is not int or not 0 < width <= 1024 or not 1 < groups <= 256
            or type(experts) is not int or type(topk) is not int or not 0 < topk <= experts <= 4096
            or any(type(n) is not int or not 0 < n <= 2**24 for n in token_counts)):
        return None
    backend = _routing_backend()
    sample = _active_groups()
    if not backend or not sample:
        return None
    vector = c_uint32 * groups
    tokens = vector(*token_counts)

    def active(labels):
        if type(labels) is not bytes or len(labels) != width * groups:
            return None
        result = vector()
        if sample(labels, len(labels), tokens, groups, experts, topk, result, backend[1]):
            return result[:]
        return None
    return active


@lru_cache(maxsize=1)
def _uniform_router():
    try:
        sample = CDLL(str(LIBRARY)).astermind_uniform_counts_v1
        digest = _crypto_library().SHA256
    except (AttributeError, ImportError, OSError):
        return None
    sample.argtypes = (c_char_p, c_size_t, c_uint32, c_uint32, c_uint32,
                       POINTER(c_uint32), c_size_t, c_void_p)
    sample.restype = c_int32
    return sample, digest


def uniform_counts(prefix, tokens, experts, topk):
    """Exact histogram for a validated uniform stream, or Python fallback."""
    if (type(prefix) is not bytes or len(prefix) > 1024 or
            not 0 <= tokens <= 2**24 or not 0 < topk <= experts <= 4096):
        return None
    result = array("I", [0]) * experts
    if result.itemsize != 4:
        return None
    data = (c_uint32 * experts).from_buffer(result)
    backend = _routing_backend()
    if backend and backend[0](prefix, len(prefix), tokens, experts, topk, data, experts, backend[1]):
        return tuple(result)
    native = _uniform_router()
    if not native:
        return None
    sample, digest = native
    if sample(prefix, len(prefix), tokens, experts, topk, data, experts, digest):
        return tuple(result)
    return None


@lru_cache(maxsize=1)
def _active_router():
    try:
        sample = CDLL(str(LIBRARY)).astermind_uniform_active_v1
        digest = _crypto_library().SHA256
    except (AttributeError, ImportError, OSError):
        return None
    sample.argtypes = c_char_p, c_size_t, c_uint32, c_uint32, c_uint32, c_void_p
    sample.restype = c_int32
    return sample, digest


def uniform_active(prefix, tokens, experts, topk):
    """Exact active-expert count; no assumption that every expert is used."""
    if (type(prefix) is not bytes or len(prefix) > 1024
            or not 0 < tokens <= 2**24 or not 0 < topk <= experts <= 4096):
        return None
    backend = _routing_backend()
    if backend:
        active = backend[0](prefix, len(prefix), tokens, experts, topk, None, experts, backend[1])
        if active:
            return active
    native = _active_router()
    if not native:
        return None
    sample, digest = native
    return sample(prefix, len(prefix), tokens, experts, topk, digest) or None


@lru_cache(maxsize=1)
def _native():
    if not LIBRARY.is_file():
        return None
    solve = CDLL(str(LIBRARY)).astermind_dag_v1
    solve.argtypes = (POINTER(c_int32), c_size_t, POINTER(c_double), c_size_t, POINTER(c_double))
    solve.restype = c_double
    return solve


@lru_cache(maxsize=1)
def _tick_solver():
    try:
        solve = CDLL(str(LIBRARY)).astermind_tick_dag_v1
    except (AttributeError, OSError):
        return None
    solve.argtypes = (POINTER(c_int32), c_size_t, POINTER(c_int64), c_size_t, POINTER(c_int64))
    solve.restype = c_int64
    return solve


class NativeDAG:
    """One worker executes one step at a time. No cost or end-time lookup."""
    scalar = c_double

    def __init__(self, function, tape):
        self.function = function
        self.length = len(tape)
        words = array("i", (v for op in tape for v in op))
        if words.itemsize != 4:
            raise RuntimeError("Fast DAG requires 32-bit instruction words")
        self.code = (c_int32 * len(words)).from_buffer(words)
        self.scratch = (self.scalar * (self.length + 1))()

    def solve(self, prices):
        vector = prices if not isinstance(prices, tuple) else pack(prices)
        finish = self.function(self.code, self.length, vector, len(vector), self.scratch)
        if finish < 0:
            raise ValueError("invalid operator graph or service")
        return finish


class TickServices(tuple):
    """Ordinary clock services plus the actual writes to an immutable seed.

    A local ISL chain can replay just the changed slots into an integer
    buffer. All other consumers see the same full tuple as before.
    """
    def __new__(cls, base, updates):
        changes = tuple((tuple(indices), value) for indices, value in updates)
        values = list(base)
        for indices, value in changes:
            for index in indices:
                values[index] = value
        if not isinstance(base, tuple):
            return tuple(values)
        item = super().__new__(cls, values)
        item.base, item.changes = base, changes
        return item

    def __reduce__(self):
        return tuple, (tuple(self),)


class TickDAG(NativeDAG):
    scalar = c_int64

    def solve(self, prices):
        try:
            costs = prices if isinstance(prices, array) and prices.typecode == "q" else array("q", prices)
            vector = (c_int64 * len(costs)).from_buffer(costs)
        except (OverflowError, TypeError):
            return None
        end = self.function(self.code, self.length, vector, len(vector), self.scratch)
        return end if end >= 0 else None


def compile_ticks(tape):
    function = _tick_solver() if tape else None
    return TickDAG(function, tape) if function else None


def compile_local(tape):
    function = _native() if tape else None
    return NativeDAG(function, tape) if function else None


def pack(prices):
    # ctypes holds the backing buffer alive. Bulk conversion avoids invoking
    # a separate ctypes constructor for every service in the graph.
    return (c_double * len(prices)).from_buffer(array("d", prices))
