"""Native GLM device projection. Each instance owns one homogeneous deployment."""

from dataclasses import dataclass, replace
from functools import lru_cache
from device import Device, a, case_config, ServingExecutionContext


@dataclass(frozen=True)
class Layout:
    tp: int = 8
    pp: int = 2
    dp: int = 1
    ep: int = 1
    block_size: int = 16
    block_count: int = 109941

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in vars(self).values()):
            raise ValueError("positive integer parallelism and cache geometry required")
        if self.tp not in (1, 2, 4, 8, 16) or self.pp > 21:
            raise ValueError("GLM FP8 shared K must retain 128-wide groups and each stage a full indexer")
        if self.ep not in (1, self.tp * self.dp) or 256 % self.ep:
            raise ValueError("expected shared EP over TP x DP, dividing 256 experts")

    @property
    @lru_cache(maxsize=128)
    def cuts(self):
        return a.pipeline_layer_ranges_for_model(a.load_model_config(a.MODEL), self.pp)

    def check_rows(self, rows):
        if not rows:
            raise ValueError("empty batch")
        pages = [0] * self.dp
        tokens = [0] * self.dp
        counts = [0] * self.dp
        for phase, q, h, d, lg in rows:
            if not (
                all(type(v) is int for v in (q, h, d, lg))
                and 0 <= d < self.dp
                and q > 0
                and h >= 0
                and lg in (0, 1)
                and h + q <= 262144
                and (phase == "prefill" or phase == "decode" and q == 1 and h and lg)
            ):
                raise ValueError("invalid scheduled row")
            tokens[d] += q
            counts[d] += 1
            pages[d] += (q + h + self.block_size - 1) // self.block_size
        if max(pages) >= self.block_count or max(tokens) > 8192 or max(counts) > 64:
            raise ValueError("batch exceeds replica capacity")


class Native(Device):
    def __init__(self, layout, subset=None):
        d = self.layout = layout
        self.pp, self.tp = d.pp, d.tp
        self.geometry = dict(block_size=d.block_size, block_count=d.block_count)
        self.original = [b - i for i, b in d.cuts]
        cfg = a.config("nvidia_h200", d.tp, d.pp, d.dp, d.ep, seed=20261225)
        cfg["graph_mode"] = "NONE"
        if d.dp > 1 or d.ep > 1:
            cfg["prediction"]["communication"] = "communication_roofline"
        loader = case_config._load_case_model
        self.stages = self.original
        if subset:
            types, dense, self.stages = subset
            if sum(self.stages) != len(types) or len(self.stages) != d.pp:
                raise ValueError("invalid donor partition")
            cfg["deployment"]["pipeline_layer_partition"] = self.stages

            def small(name):
                real = loader(name)
                x = replace(
                    real, num_hidden_layers=len(types), num_dense_layers=dense, indexer_types=tuple(types)
                )
                x.__dict__["expert_routing_assumption_semantics_sha256"] = (
                    real.expert_routing_assumption_semantics_sha256
                )
                return x

            case_config._load_case_model = small
        try:
            plan = self.plan = a.prepare(cfg)
        finally:
            case_config._load_case_model = loader
        self.size = sum(self.stages)
        self.ctx = ServingExecutionContext(
            plan.model,
            plan.deployment,
            plan.hardware,
            a.LAUNCH,
            a.METHOD,
            plan.runtime,
            operator_program=plan.program,
            materialize_timeline_details=True,
        )
