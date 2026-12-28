"""Opt-in replacement for the validated byte-LRU loop ABI in the child process.

All stream generation, extents, alias validation, overflow checks and kernel
timing stay in SysPrism. A dual run can compare all stage counters to C.
"""

import ctypes as c
import os
from collections import Counter
from pathlib import Path


class ReplayLoops:
    def __init__(self, native, path, compare):
        self.native = native
        self.check = compare
        self.stats = Counter()
        self.fn = c.CDLL(str(Path(path).resolve(strict=True))).interval_lru
        self.fn.argtypes = native.simulate_lru_object_loops.argtypes
        self.fn.restype = c.c_int

    def __getattr__(self, name):
        return getattr(self.native, name)

    def simulate_lru_object_loops(self, program, groups, stages, capacity, slots, target):
        args = (program, groups, stages, capacity, slots)
        code = self.fn(*args, target)
        if code:
            raise RuntimeError(f"bad LRU loop program: {code}")
        self.stats["programs"] += 1
        self.stats["groups"] += groups
        self.stats["stages"] += stages
        if self.check:
            n = 5 * stages + 1
            expected = (c.c_int64 * n)()
            self.native.simulate_lru_object_loops(*args, expected)
            if list(expected) != target[:n]:
                raise RuntimeError(f"LRU oracle mismatch {list(expected)} vs {target[:n]}")
            self.stats["checked"] += 1


def install():
    path = os.environ.get("SYSPRISM_INTERVAL_LRU")
    if not path:
        return None
    from src.kernel import cache_traffic_sim as sim

    if isinstance(sim._lib, ReplayLoops):
        raise TypeError("LRU acceleration already installed")
    sim._lib = ReplayLoops(sim._lib, path, os.environ.get("SYSPRISM_LRU_CHECK") == "1")
    return sim._lib
