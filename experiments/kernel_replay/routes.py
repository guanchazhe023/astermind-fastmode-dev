"""Optional exact native path for the unweighted 256x8 expert sampler."""

import os
from ctypes import CDLL, POINTER, c_char_p, c_int
from functools import lru_cache
from pathlib import Path

from src.serving.workload import runtime_inputs as ri


@lru_cache(maxsize=1)
def sampler():
    name = os.environ.get("SYSPRISM_EXPERT_DRAWS")
    if not name:
        return None
    fn = CDLL(str(Path(name).resolve(strict=True))).expert_draws
    fn.argtypes = [c_char_p, c_int, POINTER(c_int)]
    fn.restype = c_int
    return fn


def draw(rt, width, gid):
    fn = sampler()
    if fn and (
        rt.distribution == ri._UNIFORM_ROUTING_DISTRIBUTION
        and rt.hot_expert_count is None
        and rt.hot_expert_weight is None
        and rt.algorithm == ri._SEEDED_ROUTING_ALGORITHM
    ):
        key = f"midlayer:{rt.algorithm}:{rt.source_id}:{rt.root_seed}:{gid}:{rt.distribution}:None:None:".encode()
        out = (c_int * 256)()
        if fn(key, width, out):
            raise RuntimeError("expert sampling failed")
        return tuple(out)
    return ri.seeded_expert_token_counts(
        width,
        256,
        8,
        source_id=rt.source_id,
        root_seed=rt.root_seed,
        moe_invocation_id=gid,
        distribution=rt.distribution,
        hot_expert_count=rt.hot_expert_count,
        hot_expert_weight=rt.hot_expert_weight,
    )
