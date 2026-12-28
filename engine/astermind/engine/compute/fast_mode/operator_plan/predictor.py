"""Compute an operator estimate for every logical step, including span interiors."""

import ctypes as C
import json
from collections import Counter
from pathlib import Path

from astermind.engine.clock import Time

T = C.c_int64
ps = 10**6
Input = T * 5
Result = T * 186


def duration(x):
    return Time.from_ticks(x * ps)


root = Path(__file__).resolve().parent


class Surface:
    dp = 1
    tp = 8
    pp = 2
    method = "F"
    active = True

    def __init__(self):
        self.counts = Counter()
        self.dll = lib = C.CDLL(str(root / "plan.so"))
        lib.init_bank.argtypes = [C.c_char_p, C.c_char_p]
        assert (
            lib.init_bank(bytes(root / "scalars.txt"), bytes(root / "policy.model"))
            == 428
        )
        lib.policy_rows.argtypes = [C.POINTER(C.c_int32), C.c_int]
        self.fn = lib.estimate
        P = C.POINTER(T)
        I = C.c_int
        self.fn.argtypes = [P, I, P, T, T, P, C.POINTER(I), I, I, I, I, C.c_char_p]
        m = json.loads((root / "glm-5.3.json").read_bytes())
        self.dense = m["first_k_dense_replace"]
        self.depth = m["num_hidden_layers"]
        self.split = 38
        assert (
            m["hidden_size"] == 6144
            and len(m["indexer_types"]) == self.depth
            and m["vocab_size"] == 154880
        )
        assert set(m["indexer_types"]) == {"full", "shared"}
        self.flags = (I * self.depth)(*[int(x == "full") for x in m["indexer_types"]])
        self.expand = 0
        self.trace = None

    def price(self, buf, n, wire, sched, stop, out, override):
        assert n == 1 and not override
        return self.fn(
            buf,
            n,
            wire,
            sched,
            stop,
            out,
            self.flags,
            self.dense,
            self.split,
            self.depth,
            self.expand,
            self.trace,
        )


def rows(surface, values):
    n = len(values)
    array = (C.c_int32 * (4 * n))(
        *(
            v
            for r in values
            for v in (r.replica, int(r.phase == "decode"), r.query, r.history)
        )
    )
    assert surface.dll.policy_rows(array, n) == n
