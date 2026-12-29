"""Batch exact seed-dependent histogram draws. No predicted batch times."""

import ctypes as c
import json
from math import fsum

from routes import sampler, ri


class Draws:
    def __init__(self, recipe, fn):
        rt = recipe.rt
        self.fn = fn
        self.prefix = f"midlayer:{rt.algorithm}:{rt.source_id}:{rt.root_seed}:".encode()
        self.suffix = f":{rt.distribution}:None:None:".encode()
        self.recipe = recipe
        self.w = recipe.width
        self.shared = getattr(recipe.device, "batch_experts", False)
        self.n = 1 if self.shared else len(recipe.moe)
        if self.shared and recipe.moe[0][0].rank != 0:
            raise ValueError("shared expert sampling requires the first TP group")
        self.buf = (c.c_int * (self.n * 259))()
        parts, self.kinds, tiles = [], [], set()
        for call, n, flag in recipe.moe:
            fields = dict(
                schema_version=1,
                step_id="prefill-0:vllm:@seq@",
                block_class="main_decoder",
                tokens=self.w,
                num_experts=256,
                topk=8,
                model_config_sha256=recipe.model,
                pool_name="prefill-0",
                tensor_parallel_size=recipe.device.tp,
                expert_parallel_size=1,
                expert_rank_group=(call.rank,),
                expert_placement_strategy="linear",
            )
            parts.append(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode().split(b"@seq@"))
            launch = dict(call.source_launches)
            tiles.update(launch[k].tiling.tile_shape["m"] for k in ("w1", "w2"))
            algo = launch["w1"].algorithm
            if "_naive_" in algo and "moe_align" not in launch:
                self.kinds.append("naive")
            elif "_aligned_" in algo and "moe_align" in launch:
                self.kinds.append("aligned")
            else:
                self.kinds.append("other")
        if len(tiles) != 1:
            raise ValueError("inconsistent expert tile")
        self.tile = tiles.pop()
        self.heads, self.tails = [(c.c_char_p * self.n)(*x) for x in zip(*parts[: self.n], strict=True)]

    def sample(self, seq):
        if self.fn(
            self.heads,
            self.tails,
            self.n,
            str(seq).encode(),
            self.prefix,
            self.suffix,
            self.w,
            self.tile,
            self.buf,
        ):
            raise ValueError("native expert histogram failed")
        return self.buf

    def total(self, buf):
        r = self.recipe
        terms = []
        for j, (call, mult, flag) in enumerate(r.moe):
            i = 0 if self.shared else 259 * j
            if self.kinds[j] == "naive":
                key = flag, buf[i]
            elif self.kinds[j] == "aligned":
                key = flag, buf[i], buf[i + 1], max(buf[i + 2], (self.w + 3) // 4)
            else:
                key = None
            price = r.experts.get(key)
            if price is None:
                price = r.expert(call, flag, tuple(buf[i + 3 : i + 259]))
            else:
                r.hits += 1
            terms.append(mult * price)
        return fsum(terms)


def create(r):
    rt = r.rt
    if (
        not getattr(r.device, "project", False)
        or r.width == 1
        or r.mode == "delta"
        or rt.distribution != ri._UNIFORM_ROUTING_DISTRIBUTION
        or rt.algorithm != ri._SEEDED_ROUTING_ALGORITHM
        or rt.hot_expert_count is not None
        or rt.hot_expert_weight is not None
    ):
        return None
    lib = sampler()
    if lib is None:
        return None
    import os

    fn = getattr(c.CDLL(os.environ["SYSPRISM_EXPERT_DRAWS"]), "expert_stats", None)
    if not fn:
        return None
    pp = c.POINTER(c.c_char_p)
    fn.argtypes = (pp, pp, c.c_int, c.c_char_p, c.c_char_p, c.c_char_p, c.c_int, c.c_int, c.POINTER(c.c_int))
    fn.restype = c.c_int
    return Draws(r, fn)
