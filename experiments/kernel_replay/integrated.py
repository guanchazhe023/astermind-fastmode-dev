"""Bridge validated TP8 request replay to the shared system simulator."""
import json
import os
from pathlib import Path


def validate_layout(spec, pp, prefix):
    for c in spec.cells:
        p = c.parallel
        if ((p.tp, p.pp, p.dp, p.sp, p.ep) != (8, pp, 1, 1, 1)
                or pp not in (1, 2, 4)
                or c.model != "configs/model/glm-5.3.json" or c.hardware_id != "nvidia_h200"
                or c.scheduler_adapter != "vllm_0_30" or c.native_expert_parallel
                or c.deployment != "colocated" or c.hardware != "configs/hardware/nvidia_h200.yaml"
                or c.memory_policy_file or c.host_launch_profile or c.watermark
                or c.expert_routing_seed != 20261225 or c.prefix_caching != prefix
                or c.max_model_len > 262144 or not c.max_batched_tokens
                or c.max_batched_tokens > 8192 or c.max_requests > 64
                or Path(c.id).name != c.id):
            raise ValueError(f"unsupported TP8 replay configuration for {c.id}")
    if pp > 1 and spec.fast_isl_scope != "cell":
        raise ValueError("Projected PP requires a dedicated Cell network")


def prepare(spec, folder, *, trace=False, burst=True):
    cell = spec.cells[0]
    pp = cell.parallel.pp
    validate_layout(spec, pp, cell.prefix_caching)
    if spec.output_delivery != "first_then_rest":
        raise ValueError("TP8 request replay requires first_then_rest")
    if not os.environ.get("SYSPRISM_SRC"):
        raise ValueError("Set SYSPRISM_SRC to the pinned 5a4509d4 export")
    # Keep all service inputs private to this simulation. Only immutable
    # templates are shared. Each Cell owns its own clock and scheduler.
    options = dict(mode="project", pp=pp, scheduler="burst" if burst and not spec.energy.enabled else "native",
                   residency="frontier" if cell.prefix_caching else "native",
                   catalog=os.getenv("SYSPRISM_CATALOG") or "",
                   local_single=bool(os.getenv("SYSPRISM_LENGTH_PRICES")),
                   prefix_caching=cell.prefix_caching, dev=os.environ["SYSPRISM_SRC"],
                   max_span=64, cells=len(spec.cells), prefix=str(folder/"run"),
                   local_gbps=int(os.getenv("SYSPRISM_LOCAL_GBPS", "900")), across=True,
                   requests=len(spec.requests), expert_scope="batch", no_trace=not trace,
                   summary=not trace, interior_step=True, count_outputs=False, shares=None,
                   delivery=spec.output_delivery, repeat=False, fresh_wire=False)
    path = folder / "run.options"
    path.write_text(json.dumps(options))
    return str(path)
