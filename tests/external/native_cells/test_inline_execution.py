"""Run with the pinned CPU SDK interpreter in a dedicated test process."""
import os
from unittest import TestCase

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from examples.native.compute_comm_matrix import scene


class InlineExecutionTests(TestCase):
    def test_session_migration_and_process_ownership(self):
        from astermind.engine.compute.offline.summary import FastSummary
        raw = scene("DS06-move", compute_mode="fast_mode")
        raw.update(timeline_granularity="request", output_delivery="first_then_rest")
        for cell in raw["cells"]:
            cell.update(scheduler_adapter="vllm_0_30", enable_chunked_prefill=True)
        raw["requests"][1].pop("prefix_hit_tokens")
        def run(overrides):
            cfg = SimulationConfig.model_validate(dict(raw, **overrides))
            with Simulation(cfg) as sim:
                summary = FastSummary.for_offline(sim)
                r = sim.run()
                pids = {cell["scheduler_runtime"]["worker_pid"] for cell in r["cells"].values()}
                self.assertEqual(pids, {os.getpid()})
                self.assertEqual(sim.cell_init_workers, 1)
                self.assertEqual(len({id(c.backend._control_plane) for c in sim.cells.values()}), 2)
                self.assertEqual(summary.hit_tokens["context1"], 32)
                self.assertEqual(r["status"], "completed")
                return {key: r[key] for key in ("requests", "compute_completions", "session_kv",
                                                "migrations", "decisions", "request_state_events")}
        self.assertEqual(run({}), run(dict(cell_execution="in_process", fast_cell_lookahead=False)))
