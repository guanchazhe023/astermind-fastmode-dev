"""Optional exact accelerators for the GLM replay, isolated from the dev tree."""

import ctypes
import os
import subprocess
import tempfile
import warnings
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def native_sampler():
    """Compile once per worker. Missing compiler or OpenSSL uses native dev Python."""
    try:
        with tempfile.TemporaryDirectory(prefix="glm53-moe-") as directory:
            lib = Path(directory) / "uniform.so"
            source = Path(__file__).with_name("uniform_moe.c")
            subprocess.run(
                [os.environ.get("CC", "cc"), "-std=c99", "-O3", "-shared", "-fPIC",
                 str(source), "-o", str(lib), "-lcrypto"],
                capture_output=True, check=True,
            )
            sample = ctypes.CDLL(str(lib)).glm53_counts
            sample.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
                               ctypes.POINTER(ctypes.c_uint64))
            sample.restype = ctypes.c_int
            return sample
    except (OSError, subprocess.CalledProcessError, AttributeError) as exc:
        warnings.warn(f"GLM uniform sampler unavailable, using dev Python ({exc})", RuntimeWarning)
        return None


def uniform_counts(prefix, tokens):
    """The replay contract fixes GLM-5.3 to 256 experts and top-8, DP=EP=1."""
    if not 0 < tokens < 2**32:
        raise ValueError("invalid uniform routing token count")
    sample = native_sampler()
    if sample is None:
        return None
    counts = (ctypes.c_uint64 * 256)()
    if not sample(prefix, len(prefix), tokens, counts):
        raise RuntimeError("GLM uniform sampling failed")
    result = tuple(counts)
    if sum(result) != 8 * tokens or max(result) > tokens:
        raise RuntimeError("invalid GLM uniform expert counts")
    return result


class ExpertCache:
    """One fixed hardware/model/two_step worker. Retain four complete inputs per variant."""

    variants = frozenset(("fp8_group_quant", "moe_fill", "moe_act_and_mul", "moe_sum"))

    def __init__(self):
        self.entries = {}
        self.hits = 0

    def predict(self, spec, evaluate):
        if spec.variant not in self.variants:
            return evaluate(spec)
        entries = self.entries.setdefault(spec.variant, [])
        for previous, cost in entries:
            if previous == spec:
                self.hits += 1
                return cost
        cost = evaluate(spec)
        entries.insert(0, (spec, cost))
        del entries[4:]
        return cost
