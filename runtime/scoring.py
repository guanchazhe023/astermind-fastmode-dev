"""W41 regular aware placement. Inspect only live state at each arrival."""

from time import perf_counter

import partial19
from k3_policy import Candidate, SelectionPolicy, local_prefix


class ScoredPlacement:
    def __init__(self, sim, rows):
        self.sim = sim
        self.rows = rows
        self.policy = SelectionPolicy(
            {"forwarding": 0.0, "load": 0.9, "energy": 0.0, "continuity": 0.1}, None
        )
        self.calls = self.candidates = self.prefix_wins = 0
        self.seconds = 0.0

    def __call__(self, request):
        if request.cell is not None:
            raise ValueError("Cell placement must be determined at arrival")
        start = perf_counter()
        sim = self.sim
        row = self.rows[request.id]
        offers = []
        for cfg in sim.config.cells:
            cell = sim.cells[cfg.id]
            if (
                cell._closed
                or request.input_tokens + request.output_tokens > cfg.max_model_len
            ):
                continue
            route = sim.network.route(
                request.user_device, cfg.ingress_device, request.input_bytes
            )
            delay = (
                route["latency_ns"] + 8 * request.input_bytes / route["bandwidth_gbps"]
            ) * 1e-9
            hit = local_prefix(cell, row, self.rows)
            if not hit and row["parent"]:
                hit = partial19.available(cell, row, self.rows)
            load = sim._case_study_load[cfg.id]
            if cell._inflight is not None and any(
                r.phase == "prefill" for r in cell._inflight[0].schedule.requests
            ):
                load += cfg.max_requests
            offers.append(Candidate(cfg.id, delay, load, cfg.max_requests, None, hit))
        winner, eligible = self.policy.select(offers, request.input_tokens, audit=False)
        if winner is None:
            raise ValueError("No eligible Cell")
        self.calls += 1
        self.candidates += eligible
        self.prefix_wins += int(
            any(c.cell_id == winner and c.local_prefix_tokens for c in offers)
        )
        self.seconds += perf_counter() - start
        return sim._cell_configs[winner]
