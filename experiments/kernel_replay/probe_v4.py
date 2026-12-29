"""Run the upstream H200 DS-V4-Pro case, with the actual kernel method required."""

from dataclasses import replace
import json
from pathlib import Path

from adapter import (
    _prepare_execution,
    metadata_collection_scope,
    ScheduledRequest,
    ScheduleStep,
    METHOD,
    LAUNCH,
)
from device import ServingExecutionContext, split_network
from identity import check, REV


def main():
    check(Path.cwd())
    split_network()
    case = Path("configs/evaluation/experiments/large_models/deepseek-v4-pro__nvidia_h200__tp8.json")
    cfg = json.loads(case.read_bytes())
    cfg["prediction"].update(compute=METHOD, launch=LAUNCH)
    with metadata_collection_scope():
        p = _prepare_execution(cfg, None)
        policy = p.sources["prediction"]
        if (policy["compute"], policy["launch"]) != ("two_step", "heuristic"):
            raise ValueError(policy)
        ctx = ServingExecutionContext(
            p.model,
            p.deployment,
            p.hardware,
            LAUNCH,
            METHOD,
            p.runtime,
            operator_program=p.program,
            materialize_timeline_details=True,
        )
        (pool,) = ctx.deployment.worker_pools
        for index, (phase, q, h) in enumerate((("prefill", 128, 0), ("decode", 1, 128))):
            rid = f"r{index}"
            print(
                json.dumps(dict(source=REV, phase=phase, model=p.model.model_id, method=METHOD)), flush=True
            )
            req = ScheduledRequest(
                rid,
                phase,
                q if not h else 0,
                1 if h else 0,
                computed_tokens=h,
                raw_model_output_tokens=1,
                data_parallel_rank=0,
                kv_block_ids=((1,),),
                kv_block_size_tokens=256,
                kv_block_count=4096,
            )
            step = ScheduleStep(f"{pool}:vllm:{index}", pool, (req,))
            state = ctx._runtime_by_pool[pool]
            ctx._runtime_by_pool[pool] = replace(state, v4_source_prompt_lengths_by_request={rid: 128})
            try:
                z = ctx.execute_step(step, embedding_token_ids=(42,) * q)
            finally:
                ctx._runtime_by_pool[pool] = state
            if (
                len(z.physical_kernel_plan.calls) != len(z.predictions)
                or not z.execution_timeline.duration_s > 0
            ):
                raise ValueError("incomplete physical prediction")
            print(
                json.dumps(
                    dict(phase=phase, physical=len(z.predictions), seconds=z.execution_timeline.duration_s)
                )
            )


if __name__ == "__main__":
    main()
