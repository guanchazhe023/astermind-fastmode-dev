"""Detail observations for offline kernel tables. No online training or batch labels."""
from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path

from src.kernel.kernel_spec import KernelKind
from src.serving.schedule.schedule_step import BackendStep, ScheduleStep, ScheduledRequest

from .runtime import VLLMSchedulerConfig, create_midlayer_runtime, prepare_scheduled_step


def deployment_key(config):
    def digest(filename):
        if not filename:
            return None
        return hashlib.sha256((Path(config.root) / filename).read_bytes()).hexdigest()

    return dict(model_sha256=digest(config.model_file), hardware_sha256=digest(config.hardware_file),
                hardware_id=config.hardware_id, tp=config.tensor_parallel_size,
                pp=config.pipeline_parallel_size, dp=config.data_parallel_size,
                sp=config.sequence_parallel_size, expert_parallel=config.enable_expert_parallel,
                scheduler=config.scheduler_adapter, execution=config.execution_mode,
                kv_block=config.kv_block_size_tokens, max_model_len=config.max_model_len,
                max_batched_tokens=config.max_batched_tokens, deployment=config.deployment,
                memory_sha256=digest(config.memory_policy_file),
                host_launch_sha256=digest(config.host_launch_profile_file),
                method="midlayer")


_ATTRIBUTES = ("mathematical_program", "operation", "graph_runtime_mode", "output_dtype",
               "weight_dtype", "weight_group_size", "routed_weight_dtype", "expert_parallel_size",
               "causal", "indexer_type", "kv_layout", "topk_capacity", "batch_layout",
               "num_splits_static", "beta")
_TRANSFER = ("algorithm", "direction", "link", "topology", "tier", "operation", "bytes_semantics",
             "reduction", "backend", "backend_config_sha256", "implementation")


def describe(spec):
    """Physical properties independent of the request ID, layer ID and clock."""
    a = spec.attributes
    launch = spec.launch
    algorithm = getattr(launch, "algorithm", None)
    fixed = tuple((name, a[name]) for name in _ATTRIBUTES if name in a)
    varying = dict(spec.shape)
    if spec.transfer is not None:
        t = spec.transfer
        fixed += tuple((name, getattr(t, name, None)) for name in _TRANSFER)
        fixed += (("participants", len(t.participants)),)
        varying["bytes"] = t.bytes
    elif spec.kind in (KernelKind.FUSED_MOE, KernelKind.UNFUSED_MOE):
        counts = a.get("local_tokens_per_expert")
        if counts is None:
            counts = a.get("tokens_per_expert", ())
        varying.update(local_rows=sum(counts), active=sum(x > 0 for x in counts),
                       max_rows=max(counts, default=0))
    elif spec.kind in (KernelKind.EAGER_ATTN, KernelKind.FLASH_ATTN, KernelKind.SPARSE_ATTN,
                       KernelKind.SPARSE_ATTN_INDEXER):
        for field in ("q_lens", "kv_lens", "selected_kv_lens", "swa_kv_lens", "split_counts"):
            seq = a.get(field)
            if seq and isinstance(seq, (tuple, list)) and isinstance(seq[0], int):
                varying[field] = sum(seq)
    return (spec.kind.value, spec.hardware_id, spec.variant, spec.dtype, algorithm,
            getattr(launch, "execution_variant", None), fixed), tuple(sorted(varying.items()))


def create_collector(config):
    """An unmodified, scheduler-free Detail engine. Shares no state with replay."""
    cfg = replace(config, compute_mode="midlayer", kernelplan_templates=False, kernel_lut=False,
                  kernel_table_file=None, isolated_isl_table_file=None, isolated_isl_contract=None)
    return create_midlayer_runtime(cfg, with_scheduler=False)[1]


def sample_requests(rows):
    """Optionally give the full prompt after (new tokens, history, rank).

    A partial prompt emits no output. Three columns preserve the original
    final-chunk / one-step Decode interpretation.
    """
    requests, lengths = [], []
    for i, row in enumerate(rows):
        q, k, rank = row[:3]
        prompt = row[3] if len(row) == 4 else (q + k if q else min(k, 128))
        lengths.append(prompt)
        requests.append(ScheduledRequest(
            f"r{i}", "prefill" if q else "decode", q, int(q == 0),
            computed_tokens=k, data_parallel_rank=rank,
            raw_model_output_tokens=int(not q or q + k == prompt)))
    return tuple(requests), tuple(lengths)


def sample_plan(execution, rows, number):
    """Use the native scheduled input and launch contracts for offline measurements."""
    requests, lengths = sample_requests(rows)
    schedule = ScheduleStep(f"main:vllm:{number}", "main", requests)
    step = BackendStep(schedule, generated_tokens={r.request_id: r.raw_model_output_tokens for r in requests},
                       embedding_token_ids=(VLLMSchedulerConfig.dummy_token_id,) * schedule.token_count,
                       embedding_token_source="vllm_length_only_simulation")
    return prepare_scheduled_step(execution, step, lengths, table_source=True)


def capture(execution, rows, number, owners):
    """Collect the same physical inputs as the graph compiler."""
    return capture_plan(execution, sample_plan(execution, rows, number), rows, owners)


def capture_plan(execution, plan, rows, owners):
    """Use the very same lowered plan for a graph and its price observations."""
    from .cell_compute import predict_device_plan
    placement = {("main", rank): owner for rank, owner in enumerate(owners)}
    results, external, _ = predict_device_plan(plan, execution, placement)
    counts = Counter()
    for call in plan.calls:
        spec = call.kernel_spec
        key, shape = describe(spec)
        if call.call_id in external:
            timing = None
        else:
            prediction = results[call.call_id]
            timing = (prediction.t_total_s, prediction.t_launch_s, prediction.bottleneck_group,
                      tuple(prediction.t_per_group.items()), tuple(prediction.t_per_resource.items()))
        counts[key, shape, timing] += 1
    return dict(rows=rows, calls=len(plan.calls), isl=len(external),
                observations=[(k, p, t, count) for (k, p, t), count in counts.items()])
