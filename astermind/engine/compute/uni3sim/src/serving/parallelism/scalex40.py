"""ScaleX40 replicated expert parallelism on the Serving scheduler and device calendar."""

from dataclasses import replace
from hashlib import sha256
from time import perf_counter

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelSpec, KernelType, PhysicalTransferConfig
from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import collective_endpoint_bytes
from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import dsv4_marlin_moe_source_work
from astermind.engine.compute.uni3sim.src.serving.deployment.scalex40 import ScaleX40PD
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.execution_timeline import ExecutionResourceCalendar, build_earliest_ready_timeline
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.flash_expert_offload import flash_unicast, lower_flash_experts
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.kernel_predict import predict_physical_kernel_plan
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.physical_kernel_plan import KernelCall, PhysicalKernelPlan
from astermind.engine.compute.uni3sim.src.serving.metrics.serving_metrics import compute_serving_metrics
from astermind.engine.compute.uni3sim.src.serving.request_gen.request_stream import RequestStream
from astermind.engine.compute.uni3sim.src.serving.schedule.analytical_pd import run_analytical_pd
from astermind.engine.compute.uni3sim.src.serving.schedule.multi_pool_engine import HandoffTransfer
from astermind.engine.compute.uni3sim.src.serving.workload.flash_expert_offload import FlashExpertOffload, project_flash_routes
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import DEEPSEEK_V4_FLASH_CONFIG_SHA256

from .analytical import AnalyticalParallelPredictor, _layer, expert_reductions


def _execute(calls, hardware, calendar, now, delays=None):
    plan = PhysicalKernelPlan(calls)
    prices = predict_physical_kernel_plan(plan, hardware, "operator_roofline")
    return build_earliest_ready_timeline(plan, prices, origin_time_s=now, propagation_s=delays,
                                         shared_resource_calendar=calendar)


def _handoff(pd, model, requests, hardware, calendar, now, index):
    """Pack one message per destination. All request slices share its completion."""
    gpu = pd.decode.gpu.hardware_id
    manifest = pd.handoff(model, requests[0].input_tokens, len(requests))
    calls = []
    for copy in manifest["copies"]:
        src = len(pd.decode.slots) + copy["prefill_rank"]
        dst = copy["decode_rank"]
        name = f"kv:{index}:{dst}"
        if pd.link == "roce":
            options = dict(ports=(copy["source"], copy["destination"]), rate=pd.rate)
        else:
            options = dict(scale_up=replace(pd.decode.ring, latency_ns=0))
        resource = f"kv:{src}:{dst}"
        spec = flash_unicast(gpu, copy["bytes"], src, dst, resource, pd.link, **options)
        calls.append(KernelCall(name, spec, "prefill", src, resource, (name,)))
    timeline = _execute(calls, hardware, calendar, now)
    intervals = {i.call_id: i for i in timeline.intervals}
    # Each packed unicast holds both ports until its last byte leaves.
    # Propagation delays the receiver event without holding either port.
    results = {r.request_id: [] for r in requests}
    propagation = pd.delay_ns * 1e-9
    for call, copy in zip(calls, manifest["copies"], strict=True):
        interval = intervals[call.call_id]
        start, end = now + interval.start_time_s, now + interval.end_time_s
        ready = end + propagation
        copy.update(start_s=start, end_s=end, ready_s=ready, resources=interval.reserved_resource_ids)
        for key, transfers in results.items():
            transfers.append(HandoffTransfer(f"{call.call_id}:{key}", ready - start, call.resource,
                pd.link, interval.reserved_resource_ids, manifest["bytes_per_request_per_replica"],
                reserved_interval=(start, ready)))
    manifest.update(request_ids=tuple(results), sampled_token_ids=tuple(r.output_token_ids[0] for r in requests),
                    release_s=now, end_s=max(c["ready_s"] for c in manifest["copies"]),
                    critical_path=(*timeline.critical_path_contributions, ("propagation", propagation)))
    return manifest, {key: tuple(items) for key, items in results.items()}


def _expert_exchange(domain, ranks, payload, parents, pool, name):
    # Unique pool fabric and globally distinct GPU ranks. A same-node copy
    # shares the exact same HSL endpoints as both instances' reductions.
    link = domain.ring
    t = PhysicalTransferConfig(algorithm="ring", operation="all_reduce", direction="collective",
        link=link.link, scale_up=link, topology="ring", participants=ranks, ring_order=ranks, bytes=payload,
        bytes_semantics="per_rank_input", reduction="sum", resource_id=f"{pool}:ring",
        backend="communication_roofline")
    spec = KernelSpec(KernelType.COMMUNICATION, domain.gpu.hardware_id, transfer=t)
    return KernelCall(name, spec, pool, ranks[0], t.resource_id, (name,), parents)


def _program(engine, domain, ranks, step, prompt, offload, routes, gpu_count):
    """Expand every replicated dense call, selected expert shard and EP barrier."""
    scheduled = step.schedule
    pool = scheduled.pool_name
    rows = scheduled.requests
    width = len(ranks)
    ordinals = tuple(routes[r.request_id][0] for r in rows)
    runtime = engine._runtime(rows[0].scheduled_tokens, prompt, rows[0].computed_tokens,
                              scheduled_ids=step.embedding_token_ids, sequences=len(rows))
    source = engine.source_calls(replace(scheduled, pool_name="main"), runtime)
    calls, delays, layers = [], {}, []
    parents = ()
    for seq, logical in enumerate(source):
        name = f"{scheduled.step_id}:op-{seq}"
        routed = logical.kernel_spec.kind is KernelType.FUSED_MOE
        if routed:
            layer = _layer(logical.call_id)
            spec, selections = project_flash_routes(logical.kernel_spec, engine.model, layer=layer,
                rows=rows, ordinals=ordinals, token_ids=step.embedding_token_ids, seed=engine.seed)
            for row, selected in zip(rows, selections, strict=True):
                routes[row.request_id][1].update(repr((row.computed_tokens, layer, selected)).encode())
            logical = replace(logical, kernel_spec=spec)
            counts = spec.attributes["tokens_per_expert"]
            work = dsv4_marlin_moe_source_work(spec)["mathematical_primitives"]
            info = dict(layer=layer, assignments_by_expert=tuple((i, n) for i, n in enumerate(counts) if n),
                        useful_matrix_flops=work["useful_w13_tensor_flops"] + work["useful_w2_tensor_flops"],
                        ep_bytes_per_direction=0)
            begin = len(calls)
        if routed and offload is not None:
            transfers = expert_reductions(spec)
            expanded, parents, lags, meta = lower_flash_experts(
                offload, spec, prefix=name, parents=parents, first_fpga_rank=gpu_count)
            calls.extend(expanded)
            delays.update(lags)
            info.update(meta)
        else:
            specs, transfers = engine._derive_project_specs(logical, 1, width)
            if routed:
                shards = ((ranks[s.attributes["expert_rank"]], s) for s in specs)
            else:
                replicated, = specs
                shards = ((rank, replicated) for rank in ranks)
            # Idle EP ranks skip expert math but still join the collective
            # after their own preceding work has completed.
            outputs = list(parents) if routed and len(parents) == width else []
            for rank, kernel in shards:
                key = f"{name}:rank-{rank}"
                deps = (parents[rank - ranks[0]],) if len(parents) == width else parents
                calls.append(KernelCall(key, kernel, pool, rank, "compute", (logical.call_id,), deps))
                if routed and len(parents) == width:
                    outputs[rank - ranks[0]] = key
                else:
                    outputs.append(key)
            parents = tuple(outputs)
        if routed:
            if not parents:
                raise ValueError("missing Flash expert output")
            layers.append((begin, len(calls), info))
        for axis, op, payload in transfers:
            if axis == "tensor" or width == 1:
                continue
            if not routed or axis != "expert" or op != "all_reduce":
                raise NotImplementedError("expected replicated Flash with expert reduction")
            reduction = _expert_exchange(domain, ranks, payload, parents, pool, name+":ep")
            endpoints = collective_endpoint_bytes(reduction.kernel_spec.transfer, remote=False)
            info["ep_bytes_per_direction"] = sum(v for (_, direction), v in endpoints.items() if direction == "tx")
            calls.append(reduction)
            parents = (reduction.call_id,)
    if [info["layer"] for _, _, info in layers] != list(range(engine.model.num_hidden_layers)):
        raise ValueError("every layer requires one routed expert program")
    return calls, delays, layers


def _phase(engine, domain, ranks, step, prompt, offload, routes, hardware, calendar, now, gpu_count):
    start = perf_counter()
    calls, delays, layers = _program(engine, domain, ranks, step, prompt, offload, routes, gpu_count)
    timeline = _execute(calls, hardware, calendar, now, delays)
    spans = {i.call_id: i for i in timeline.intervals}
    for begin, stop, info in layers:
        group = [spans[c.call_id] for c in calls[begin:stop]]
        info["start_s"] = min(i.start_time_s for i in group)
        info["end_s"] = max(i.end_time_s for i in group)
        info["seconds"] = info["end_s"] - info["start_s"]
    rows = step.schedule.requests
    return dict(step_id=step.schedule.step_id, pool=step.schedule.pool_name, gpu_count=len(ranks),
                start_s=now, end_s=now + timeline.duration_s, predicted_seconds=timeline.duration_s,
                request_ids=tuple(r.request_id for r in rows),
                query_lengths=tuple(r.scheduled_tokens for r in rows),
                kv_lengths=tuple(r.computed_tokens + r.scheduled_tokens for r in rows),
                port_intervals={a.activity_id: a.intervals for a in timeline.reserved_resource_activity
                                if a.activity_id.startswith(("communication:roce:nic:tray", "communication:endpoint:", "io:peer:"))},
                physical_calls=len(calls), expert_device="gpu" if offload is None else "fpga",
                expert_layers=[info for _, _, info in layers], critical_path=timeline.critical_path_contributions,
                critical_path_unique=timeline.critical_path_unique, simulation_wall_seconds=perf_counter()-start)


def predict_pd(model, pd, requests, *, batch_size, concurrency, seed, reserve_bytes, offload=None):
    """Execute one open or closed cohort of full requests, holding no step prices."""
    start = perf_counter()
    if (not isinstance(pd, ScaleX40PD) or model.config_sha256 != DEEPSEEK_V4_FLASH_CONFIG_SHA256
            or not isinstance(requests, RequestStream) or not requests.requests):
        raise ValueError("expected a ScaleX40 PD deployment and a nonempty Flash request stream")
    if type(batch_size) is not int or batch_size < 1 or (concurrency is not None and (
            type(concurrency) is not int or not 1 <= concurrency <= len(requests))):
        raise ValueError("expected positive batch_size and a feasible client population")
    gpu = pd.decode.gpu
    hardware = {gpu.hardware_id: gpu}
    if offload is not None:
        if (not isinstance(offload, FlashExpertOffload) or offload.model is not model
                or offload.gpu is not gpu or offload.network != pd.expert_network):
            raise ValueError("decode experts must match the model, GPU and Scale-Out ports")
        hardware[offload.fpga.hardware_id] = offload.fpga
    first = requests.requests[0]
    if first.arrival_time_s != 0:
        raise ValueError("the first arrival must be at time zero")
    prompt, outputs = first.input_tokens, first.output_tokens
    for request in requests:
        request.validate_token_identity(model.vocab_size, require_complete=True)
        if (request.prefix_hit_tokens or request.private_prefix is not None or request.cache_namespace is not None
                or request.input_tokens != prompt or request.output_tokens != outputs or outputs < 2
                or prompt + outputs - 1 > model.max_position_embeddings
                or concurrency is not None and request.arrival_time_s):
            raise ValueError("expected equal-length cold Flash requests with at least two outputs")
    slots = min(batch_size, len(requests) if concurrency is None else concurrency)
    d = len(pd.decode.slots)
    domains = dict(prefill=pd.prefill, decode=pd.decode)
    ranks = dict(prefill=tuple(range(d, d+len(pd.prefill.slots))), decode=tuple(range(d)))
    engines = {role: AnalyticalParallelPredictor(model, gpu, scale_up=domain.ring, gpus_per_node=40,
               memory_reserve_bytes=reserve_bytes, seed=seed) for role, domain in domains.items()}
    capacity = {role: engines[role]._capacity(1, 1, len(ranks[role]), prompt if role == "prefill" else prompt+outputs-1,
                prompt, batch_size=slots, decode_only=role == "decode", remote_experts=role == "decode" and offload is not None)
                for role in domains}
    result = dict(capacity=capacity, reserved_slots_per_instance=slots, world_size=sum(map(len, ranks.values())),
                  instances=dict(prefill=1, decode=1), phases=[], kv_handoffs=[])
    if offload is not None:
        result["fpga"] = offload.capacity(batch_size=slots)
    rejected = [role for role, c in capacity.items() if c["max_bytes_per_gpu"] > c["available_bytes_per_gpu"]]
    if offload is not None and not result["fpga"]["projected_fits"]:
        rejected.append("fpga")
    if rejected:
        return dict(result, status="capacity_exceeded", rejected_pools=rejected, predicted_e2e_seconds=None,
                    simulation_wall_seconds=perf_counter()-start)
    calendar = ExecutionResourceCalendar()
    routes = {r.request_id: (i, sha256()) for i, r in enumerate(requests)}

    def step_duration(pool, step, now):
        phase = _phase(engines[pool], domains[pool], ranks[pool], step, prompt, offload if pool == "decode" else None,
                       routes, hardware, calendar, now, result["world_size"])
        result["phases"].append(phase)
        return phase["predicted_seconds"]

    def handoff(batch, now):
        manifest, transfers = _handoff(pd, model, batch, hardware, calendar, now, len(result["kv_handoffs"]))
        result["kv_handoffs"].append(manifest)
        return transfers

    trace, issued = run_analytical_pd(requests, batch_size=slots, concurrency=concurrency,
                                      step_duration=step_duration, handoff=handoff)
    metrics = compute_serving_metrics(issued, trace)
    result["request_latencies_s"] = {key: item.latency_s for key, item in metrics.requests.items()}
    result["transfer_bytes"] = sum(t.byte_count for t in trace.transfers)
    result.update(status="analytical_supported", predicted_e2e_seconds=max(e.end_time_s for e in trace.entries),
                  requests_per_second=metrics.request_throughput_per_s,
                  output_tokens_per_second=metrics.output_token_throughput_per_s,
                  routing_sha256={key: value.hexdigest() for key, (_, value) in routes.items()},
                  arrivals={r.request_id: r.arrival_time_s for r in issued},
                  simulation_wall_seconds=perf_counter()-start)
    return result
