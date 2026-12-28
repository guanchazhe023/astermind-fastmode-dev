"""Measure the stock jiateng network and device stack with its original options."""

import time

start = time.perf_counter()
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from astermind.builder.config import SimulationConfig
from astermind.engine.compute.cell_compute import DetailCompute
from astermind.engine.compute.request_worker import LocalBackend
from astermind.engine.simulation import Simulation


def run(cfg, mode, out):
    if os.environ.get("ASTERMIND_SYSPRISM_REPLAY"):
        raise RuntimeError("unset ASTERMIND_SYSPRISM_REPLAY")
    if mode == "detail":
        cfg.update(compute_mode="detail_mode", detail_prediction_method="midlayer")
    if mode == "reuse":
        cfg.update(fast_decode_reuse_window=128)
    with open(out + ".cfg", "x") as f:
        json.dump(cfg, f, indent=1)
    spec = SimulationConfig.model_validate(cfg)
    hist = []
    ticks = {}
    clock = time.perf_counter
    real_plan = LocalBackend.plan_cell_batch
    real_finish = LocalBackend.complete_step
    real_predict = DetailCompute.predict

    def plan(self, now):
        t = clock()
        self._quote_time = None
        step, spec = real_plan(self, now)
        edge = clock()
        if step is not None:
            hist.append(
                {
                    "seq": len(hist),
                    "at": now.ticks,
                    "entry": t,
                    "plan_s": edge - t,
                    "quote_s": self._quote_time,
                    "rows": [
                        [
                            r.phase,
                            r.scheduled_tokens,
                            r.computed_tokens,
                            r.data_parallel_rank,
                            step.generated_tokens.get(r.request_id, 0),
                        ]
                        for r in step.schedule.requests
                    ],
                    "ids": [r.request_id for r in step.schedule.requests],
                    "step_id": step.schedule.step_id,
                }
            )
        return step, spec

    def forecast(self, step):
        a = clock()
        result = real_predict(self, step)
        ticks[step.schedule.step_id] = clock() - a
        return result

    def finish(self, step, end):
        t = clock()
        real_finish(self, step, end)
        edge = clock()
        b = hist[-1]
        assert b["step_id"] == step.schedule.step_id
        b.update(
            quote_s=ticks.pop(step.schedule.step_id, None),
            feedback_s=edge - t,
            done=end.ticks,
            duration=end.ticks - b["at"],
            elapsed=edge - b["entry"],
        )

    with ExitStack() as stack:
        for cls, k, fn in [
            (LocalBackend, "plan_cell_batch", plan),
            (LocalBackend, "complete_step", finish),
            (DetailCompute, "predict", forecast),
        ]:
            stack.enter_context(patch.object(cls, k, fn))
        sim = stack.enter_context(Simulation(spec, share_cpu_imports=False))
        period = {}
        old = type(sim.host).run

        def host(*a, **kw):
            t = clock()
            value = old(*a, **kw)
            period["s"] = clock() - t
            return value

        stack.enter_context(patch.object(type(sim.host), "run", host))
        t = clock()
        result = sim.run()
        z = clock()
        r = {"init": t - start, "wall": z - t, "loop": period["s"], "state": sim.state, "result": result}
        with open(out + ".json", "x") as f:
            json.dump(r, f, default=str)
        with open(out + ".rows", "x") as f:
            for row in hist:
                print(json.dumps(row), file=f)
        n = result["measurement"]["request_execution"]["batches"]
        if (
            n != len(hist)
            or len(result["requests"]) != len(cfg["requests"])
            or not all(q["status"] == "completed" for q in result["requests"].values())
        ):
            raise RuntimeError("check built-in control")
        print(
            mode,
            n,
            sum(r["quote_s"] is not None for r in hist),
            period["s"] / n * 1000,
            z - start,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("mode", choices=("detail", "fast", "reuse"))
    p.add_argument("output")
    a = p.parse_args()
    run(json.loads(a.input.read_bytes()), a.mode, a.output)
