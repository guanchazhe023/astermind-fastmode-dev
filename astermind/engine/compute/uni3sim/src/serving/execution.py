"""Run-local Serving workload construction, lowering, and prediction."""

from dataclasses import dataclass, replace
from collections import OrderedDict
import time
import gc
from contextlib import contextmanager
from functools import partial
from threading import RLock
from typing import Callable, Mapping
from types import MappingProxyType

from astermind.engine.compute.uni3sim.src.serving._reuse import (
    _BYPASS_REUSE, StepReuse, check_serving_options, observe_step, reject_removed_serving_options,
)
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import DeploymentPlan
from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import gqa_embedding_source, is_gqa_dp_expert_layout
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.execution_timeline import (
    ExecutionResourceCalendar,
    ExecutionTimeline,
    _common_id_prefix,
    _normalize_id,
    _cached_plan_structure_key,
    _plan_schedule_context,
    _translate_segment_ids,
    build_execution_timeline,
    build_plan_structure_runtime_graph_segments,
    build_runtime_graph_segments,
    with_earliest_ready_resource_order,
    call_host_lanes,
    iter_call_occurrences,
)
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.kernel_predict import (
    KernelCostMemo,
    SourceStageRecipes,
    predict_physical_kernel_plan,
)
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.physical_kernel_plan import KernelCall, PhysicalKernelPlan
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.operator_program import CompiledOperatorProgram, compile_operator_program
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.lower_operator_graph import (
    KernelLoweringMemo,
    _CompiledMMBatch,
    lower_operator_graph,
)
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_events import (
    KVCacheEvent,
)
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import ScheduleStep
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import ModelConfig
from astermind.engine.compute.uni3sim.src.serving.workload.symbolic_model_graph import symbolic_forward
from astermind.engine.compute.uni3sim.src.serving.workload.graph_padding import VLLMDenseGraphInputs, vllm_v2_worker_inputs, vllm_v2_worker_requests
from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import RuntimeInputs, V32PaddedMTPInputs, V4NextNDPInputs, DSparkSourceInputs
from astermind.engine.compute.uni3sim.src.serving.workload.step_operator_graph import StepOperatorGraph, OperatorType
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import graph_replayed_launch
from astermind.engine.compute.uni3sim.src.serving.host_timing import (
    HostLaunchProfile,
    HostRuntimePrepareProfile,
    RuntimePrepareEvent,
    RuntimeGraphSegmentDescriptor,
)
from astermind.engine.compute.uni3sim.src.serving.runtime_prepare import (
    runtime_prepare_events,
    runtime_prepare_source_signature,
    WORKER_REQUEST_STATE_MECHANISMS,
)


_SOURCE_CAPTURE_NORMALIZATION_SOURCE = tuple((function, function.__code__)
    for function in (_normalize_id, _translate_segment_ids, call_host_lanes))


_METADATA_COLLECTION_LOCK = RLock()
_METADATA_COLLECTION_USERS = 0
_METADATA_COLLECTION_WAS_ENABLED = False


def _reset_forked_metadata_collection():
    """Discard the parent's open scopes before a forked worker takes tasks."""
    global _METADATA_COLLECTION_LOCK, _METADATA_COLLECTION_USERS, _METADATA_COLLECTION_WAS_ENABLED
    # A streaming window may still be open (or locked by another thread)
    # in the parent. Its exit cannot release any state in this child.
    _METADATA_COLLECTION_LOCK = RLock()
    restore = _METADATA_COLLECTION_USERS and _METADATA_COLLECTION_WAS_ENABLED
    _METADATA_COLLECTION_USERS = 0
    _METADATA_COLLECTION_WAS_ENABLED = False
    if restore:
        gc.enable()


@contextmanager
def metadata_collection_scope():
    """Defer cyclic scans while building a batch of transient metadata.

    CPython reference counting still releases tensor handles at their exact
    source lifetime boundaries. Automatic cycle collection resumes on scope
    exit, including exceptions; nested/threaded steps share the outer scope.
    """
    global _METADATA_COLLECTION_USERS, _METADATA_COLLECTION_WAS_ENABLED
    with _METADATA_COLLECTION_LOCK:
        if _METADATA_COLLECTION_USERS == 0:
            _METADATA_COLLECTION_WAS_ENABLED = gc.isenabled()
            if _METADATA_COLLECTION_WAS_ENABLED:
                gc.disable()
        _METADATA_COLLECTION_USERS += 1
    try:
        yield
    finally:
        with _METADATA_COLLECTION_LOCK:
            _METADATA_COLLECTION_USERS -= 1
            if _METADATA_COLLECTION_USERS == 0 and _METADATA_COLLECTION_WAS_ENABLED:
                gc.enable()


@dataclass(frozen=True)
class ServingExecutionComponents:
    workload: object
    physical_kernel_plan: object
    predictions: Mapping[str, object]
    execution_timeline: object
    source_activation_memory: Mapping[str, object] | None = None
    source_state_summary: Mapping[str, object] | None = None
    graph_execution: Mapping[str, object] | None = None


def model_worker_duration_s(timeline, plan, schedule, events, *, async_dma):
    """Model output becomes visible independently of the D2H tail."""
    if not async_dma or not any(event.ready_event for event in events):
        return timeline.duration_s
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelSpec, KernelType
    # All validated offloads have physical transfers. Other DMA and
    # communication at these same positions still count as model work.
    positions = (plan._transfer_positions() if type(plan) is PhysicalKernelPlan
                 and "kind" not in vars(KernelSpec) else None)
    calls = plan.calls if positions is None else map(plan.calls.__getitem__, positions)
    offload = KernelType.KV_OFFLOAD
    copies = {call.call_id for call in calls if call.kernel_spec.kind is offload}
    pending = timeline._device_intervals if type(timeline) is ExecutionTimeline and not _BYPASS_REUSE.get() else None
    if pending is None:
        ends = [interval.end_time_s for interval in timeline.intervals
                if interval.call_id not in copies]
    else:
        # A simultaneous load or an independent earlier copy can break
        # the suffix. Only a complete ordered match excludes the whole tail.
        size = len(pending.counts) - len(copies)
        if copies and size > 0 and positions is not None:
            names = pending.issued_order(plan)
            if names is not None and copies == set(names[size:]):
                end = pending.prefix_end(size)
                if end is not None:
                    if schedule.is_transfer_only:
                        raise RuntimeError("asynchronous DMA lost its model completion boundary")
                    return max(timeline.worker_host_wall_s, end)
        ends = [end for (name, _), end in zip(pending.counts, pending.end_offsets(), strict=True)
                if name not in copies]
    if bool(ends) == schedule.is_transfer_only:
        raise RuntimeError("asynchronous DMA lost its model completion boundary")
    return max(timeline.worker_host_wall_s, max(ends, default=0.0))


def bind_model_source_input_frames(runtime_inputs, frames):
    """Freeze explicit step scenarios at the common Serving boundary."""
    if frames is None:
        return None
    if (not isinstance(frames, Mapping) or not frames
            or any(not isinstance(step_id, str) or not step_id for step_id in frames)):
        raise ValueError("per-step source binding requires nonempty named explicit frames")
    if runtime_inputs.symbolic_forward_source == "vllm_0_30_v4_dspark":
        valid = all(isinstance(state, DSparkSourceInputs) for state in frames.values())
    elif runtime_inputs.v4_nextn_num_speculative_tokens:
        valid = all(isinstance(state, (V32PaddedMTPInputs, V4NextNDPInputs)) for state in frames.values())
    elif runtime_inputs.mtp_draft_sampling_source in ("vllm_0_30_legacy_full_logits_greedy",
            "vllm_0_27_1_eager_full_logits_greedy"):
        valid = all(isinstance(state, V32PaddedMTPInputs) for state in frames.values())
    elif (runtime_inputs.symbolic_forward_source == "cuda_eager_inplace"
            and runtime_inputs.model_execution_version == "vllm_0_30_0"):
        # None explicitly declares an eager step; it does not reuse a tail
        # from an earlier captured step or skip a missing frame key.
        valid = (any(isinstance(state, VLLMDenseGraphInputs) for state in frames.values())
            and all(isinstance(state, VLLMDenseGraphInputs)
                and (runtime_inputs.graph_execution.enabled or state.scheduled_token_ids is not None)
                or state is None and runtime_inputs.graph_execution.enabled for state in frames.values()))
    else:
        valid = False
    if not valid:
        raise ValueError("per-step source binding requires matching padded MTP or captured dense source and typed explicit frames")
    return MappingProxyType(dict(frames))


def execute_heterogeneous_flash_request(model, backend, *, input_ids, output_tokens, fpga_cards=8, root_seed=0,
        fpga_hardware_id=None):
    """Drive a live virtual PD request with the existing real CPU Scheduler.

    The supplied colocated 0.30 Scheduler is a length/control-plane driver,
    not the physical TP8/DP8 PD allocator. Its declared dummy feedback is
    retained. Event progression uses a fixed clock because no durations are
    supplied; callers must not interpret it as zero latency or measured QPS.
    This function owns and closes the supplied backend, including on failure.
    """
    from contextlib import closing
    from astermind.engine.compute.uni3sim.src.serving.request_gen.request_stream import RequestSpec
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_heterogeneous_moe import DEFAULT_FLASH_FPGA_HARDWARE_ID
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_heterogeneous_request import FlashHeterogeneousRequest

    if fpga_hardware_id is None:
        fpga_hardware_id = DEFAULT_FLASH_FPGA_HARDWARE_ID

    with closing(backend):
        runtime = backend.runtime_info
        if (runtime["version"] != "0.30.0" or runtime["model_executed"] is not False
                or runtime["weights_loaded"] is not False or runtime["runtime_acceptance"] is not False
                or backend.config.role != "colocated" or backend.config.max_requests != 1
                or backend.config.scheduler_pipeline_depth != 1):
            raise ValueError("heterogeneous functional request requires the explicit CPU 0.30 single-request logical driver")
        program = FlashHeterogeneousRequest(model, input_ids=input_ids, output_tokens=output_tokens,
            fpga_cards=fpga_cards, root_seed=root_seed, fpga_hardware_id=fpga_hardware_id)
        backend.add_request(RequestSpec(0.0, "one", len(input_ids), output_tokens))
        steps, emitted, finished = [], 0, []
        while backend.has_work():
            if len(steps) >= output_tokens:
                raise RuntimeError("Scheduler exceeded the non-MTP single-request step bound")
            step = backend.plan_step(0.0)
            if step is None or len(step.schedule.requests) != 1:
                raise RuntimeError("real Scheduler did not produce the single admitted request")
            request, = step.schedule.requests
            if (request.request_id != "one" or step.embedding_token_source != "vllm_length_only_simulation"
                    or request.mtp_proposer_mode != "disabled" or step.generated_tokens["one"] != 1):
                raise ValueError("functional heterogeneous scope requires explicit length-only non-MTP feedback")
            if not steps:
                if (request.phase != "prefill" or request.computed_tokens != 0
                        or request.scheduled_tokens != len(input_ids) or step.embedding_token_ids != input_ids):
                    raise ValueError("Scheduler prompt IDs or query extent disagree with the virtual request")
                program.prefill()
            else:
                if (request.phase != "decode" or request.scheduled_tokens != 1
                        or request.computed_tokens != len(input_ids) + emitted - 1):
                    raise ValueError("Scheduler decode is not the consecutive live cache/token step")
                if program.decode_state is None:
                    program.handoff()
                program.decode()
            if program.emitted_tokens != emitted + 1:
                raise RuntimeError("virtual model output and Scheduler emission counts disagree")
            backend.complete_step(step, 0.0)
            emitted += step.generated_tokens["one"]
            finished.extend(step.finished_request_ids)
            steps.append(step)
        if emitted != output_tokens or finished != ["one"]:
            raise RuntimeError("real Scheduler did not finish the complete requested output length")
        return program, tuple(steps), runtime


def _record_split_workspace(plan, workspace):
    """Record the largest external split buffer on each device, in call order."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_gpu_split_gemm import split_k_workspace_bytes

    # All submissions in a group reference the exact same current spec.
    # Zero external storage needs no device projection. Nonzero buffers
    # live through their reducer and must reach every submitting device.
    specs = plan._issued_kernel_specs() if type(plan) is PhysicalKernelPlan else None
    sizes = None
    if specs is not None:
        sizes = {id(spec): split_k_workspace_bytes(spec) for spec in specs}
        if not any(sizes.values()):
            return
    for call in plan.calls:
        size = split_k_workspace_bytes(call.kernel_spec) if sizes is None else sizes[id(call.kernel_spec)]
        if size:
            device = f"{call.pool_name}/{call.rank}"
            if device not in workspace or workspace[device] < size:
                workspace[device] = size


def _runtime_graph_mode(
    schedule: ScheduleStep,
    graph_execution,
) -> str:
    return graph_execution.resolve_step(schedule).runtime_mode


_RUNTIME_PREPARE_EVENTS_CACHE_LIMIT = 8192
_SOURCE_CAPTURE_SEGMENTS_CACHE_LIMIT = 256


def _source_capture_host_segments(plan, regions, *, sync_before_replay, schedule_prefix=None):
    """Map executed source boundaries to existing Host replay descriptors."""
    # Repeats retain actual source node IDs for every layer. Map these to
    # template-call occurrence keys, which are the timeline's execution ABI;
    # never infer later capture boundaries from only the first layer.
    if schedule_prefix is None:
        context = None
        calls = {call.call_id: call for call in plan.calls}
        occurrences = iter_call_occurrences(plan)
    else:
        # The summary timeline consumes this exact normalized dependency
        # order and submitting lanes. Always map the current source nodes.
        _, context = _plan_schedule_context(plan, plan.topological_order(), schedule_prefix)
        calls = {call.call_id[len(schedule_prefix):]: call for call in plan.calls}
    source_maps = {}
    for repeat in plan.block_repeats:
        if not repeat.trace_node_ids:
            raise NotImplementedError("source capture Host timing requires every repeated source occurrence")
        sources = dict(repeat.trace_node_ids)
        for name in repeat.call_ids:
            source_maps[name] = sources

    owners, members = {}, {}
    for pool, rank, identifier, nodes in regions:
        key = (pool, rank, identifier)
        if key in members or not nodes:
            raise ValueError("source capture Host regions require unique nonempty source segments")
        target = []
        members[key] = target
        lane = (pool, rank)
        if lane not in owners:
            owners[lane] = {}
        local = owners[lane]
        # Every source node must add one new owner, including within a
        # single segment. Count before and after the native dictionary update.
        if type(nodes) is not tuple:
            nodes = tuple(nodes)
        expected = len(local) + len(nodes)
        local.update(dict.fromkeys(nodes, target))
        if len(local) != expected:
            raise ValueError("source capture Host regions overlap on a source node")
    full = True
    if context is not None and plan.block_repeats and all(len(call.source_node_ids) == 1 for call in plan.calls):
        # Bind each template once. Repeated layers keep distinct source
        # slots, and collectives still submit independently on each lane.
        slots, eager = {}, {}
        for name, call in calls.items():
            nodes = call.source_node_ids
            if call.call_id in source_maps:
                nodes = source_maps[call.call_id][nodes[0]]
            lanes = tuple(owners[lane] if lane in owners else eager for lane in context.lanes_by_call_id[name])
            slots[name] = nodes, lanes
        for entry in context.logical_schedule:
            occurrence_key = entry[0]
            call_id, index = occurrence_key
            nodes, lanes = slots[call_id]
            node = nodes[index]  # -1 for the sole node of a non-repeated call.
            for local in lanes:
                if node in local:
                    local[node].append(occurrence_key)
                else:
                    full = False
    else:
        if context is not None:
            occurrences = (entry[0] for entry in context.logical_schedule)
        for occurrence_key in occurrences:
            call_id, occurrence = occurrence_key
            call = calls[call_id]
            nodes = call.source_node_ids
            if call.call_id in source_maps:
                sources = source_maps[call.call_id]
                nodes = tuple(sources[node][occurrence] for node in nodes)
            submitting = call_host_lanes(call) if context is None else context.lanes_by_call_id[call_id]
            for lane in submitting:
                if lane not in owners:
                    full = False
                    continue
                local = owners[lane]
                first = nodes[0]
                target = local[first] if first in local else None
                # Each region owns a distinct list, even before its first submission.
                for node in nodes[1:]:
                    if (local[node] if node in local else None) is not target:
                        raise NotImplementedError("lowered fusion crosses a source capture/eager boundary")
                if target is not None:
                    target.append(occurrence_key)
                else:
                    full = False
    if not members or not all(members.values()):
        raise ValueError("source capture Host segment lost every lowered call occurrence")
    descriptors = tuple(RuntimeGraphSegmentDescriptor(identifier, pool, rank, calls, sync_before_replay)
        for (pool, rank, identifier), calls in members.items())
    # FULL/PIECEWISE here describes whole-step Host coverage; the source
    # capture's FULL mode and user GraphExecutionConfig remain unchanged.
    return descriptors, "FULL" if full else "PIECEWISE"


def _lookup_host_mapping(cache, key):
    # These entries are optional. Compare the current source tuple once,
    # then refresh recency with the stored key object. A fresh tuple can
    # contain thousands of distinct but equal names on every decode.
    entry = cache.get(key)
    if entry is None:
        return None
    stored_key, mapping = entry
    cache.move_to_end(stored_key)
    return mapping


def _cached_source_capture_host_segments(cache, plan, regions, *, sync_before_replay,
        normalize_prefix=None):
    """Reuse exact source-to-Host boundaries within one execution context.

    The schedule structure alone omits the source IDs of fused calls and
    repeated layers. Both those identities and the actual capture regions
    participate, so changing a later layer or rank still executes validation.
    No prediction, allocation, or per-step timing is retained here.
    Summary callers can request the timeline's normalized identifier space;
    its prefix and current normalization implementation also enter the key.
    """
    if not isinstance(sync_before_replay, bool):
        raise TypeError("runtime Graph segment sync_before_replay must be a bool")
    if normalize_prefix is not None and type(normalize_prefix) is not str:
        raise TypeError("source capture normalization prefix must be a string")
    bypass = _BYPASS_REUSE.get()
    normalization_source = None
    if normalize_prefix is not None:
        from astermind.engine.compute.uni3sim.src.serving.kernel_lowering import execution_timeline as timeline
        normalize, translate = timeline._normalize_id, timeline._translate_segment_ids
        if (bypass or call_host_lanes is not timeline.call_host_lanes
                or any(function is not original or function.__code__ is not code
                or function.__defaults__ is not None or function.__kwdefaults__ is not None
                for function, (original, code) in zip((normalize, translate, call_host_lanes),
                    _SOURCE_CAPTURE_NORMALIZATION_SOURCE, strict=True))
                or type(plan) is not PhysicalKernelPlan
                or any(type(call) is not KernelCall or type(call.call_id) is not str for call in plan.calls)):
            segments, mode = _source_capture_host_segments(plan, regions,
                sync_before_replay=sync_before_replay)
            return translate(segments, lambda call_id: normalize(call_id, normalize_prefix)), mode
        normalization_source = _SOURCE_CAPTURE_NORMALIZATION_SOURCE
    elif bypass:
        return _source_capture_host_segments(plan, regions, sync_before_replay=sync_before_replay)
    share_order = normalize_prefix is not None and normalize_prefix == _common_id_prefix(plan)
    key = (
        _source_capture_host_segments, iter_call_occurrences, call_host_lanes,
        normalization_source, normalize_prefix,
        _cached_plan_structure_key(plan, plan.topological_order(), normalize_prefix if share_order else ""),
        tuple((call.call_id, call.source_node_ids) for call in plan.calls),
        tuple((repeat.block_id, repeat.trace_node_ids) for repeat in plan.block_repeats),
        regions, sync_before_replay,
    )
    result = _lookup_host_mapping(cache, key)
    if result is not None:
        return result
    result = _source_capture_host_segments(plan, regions, sync_before_replay=sync_before_replay,
        schedule_prefix=normalize_prefix if share_order else None)
    if normalize_prefix is not None and not share_order:
        segments, mode = result
        result = (translate(segments,
            lambda call_id: normalize(call_id, normalize_prefix)), mode)
    cache[key] = key, result
    if len(cache) > _SOURCE_CAPTURE_SEGMENTS_CACHE_LIMIT:
        cache.popitem(last=False)
    return result


def _runtime_prepare_options(builder):
    """Only the source mapper declares all of its event inputs."""
    if type(builder) is not partial or builder.func is not runtime_prepare_events or builder.args:
        return None
    options = builder.keywords
    if ("enabled_mechanisms" not in options or not options.keys() <= {
            "enabled_mechanisms", "ascend_compilation_mode", "vllm030_compiled_pieces"}):
        return None
    enabled = options["enabled_mechanisms"]
    if (type(enabled) is not tuple or any(type(name) is not str for name in enabled)
            or ("ascend_compilation_mode" in options and options["ascend_compilation_mode"] is not None
                and type(options["ascend_compilation_mode"]) is not str)
            or ("vllm030_compiled_pieces" in options and type(options["vllm030_compiled_pieces"]) is not bool)):
        return None
    # partial.keywords is mutable even when each option itself is immutable.
    return tuple(options.items())


def _runtime_prepare_namespace(prefix):
    # Host rules can match a source anchor inside the common call prefix.
    # Only the ordinal in a scheduler-issued step ID is interchangeable.
    parts = prefix.split(":", 3)
    if (len(parts) == 4 and parts[1] in ("vllm", "sglang")
            and parts[2].isascii() and parts[2].isdecimal()):
        return parts[0], parts[1], parts[3]
    return prefix


def _cached_runtime_prepare_events(
    cache: OrderedDict,
    builder,
    physical_kernel_plan,
    materialize_timeline_details: bool,
    worker_request_state=None,
    worker_state_mechanisms=(),
):
    """Return prepare events for one plan, cached per normalized structure.

    The source mapper depends on its options, prefix-normalized scheduling topology
    and the explicitly consumed source fields (stage, dtype and TP/source
    program identity), plus enabled worker-state source counts. All enter
    this owner-specific cache key. Other callbacks run on each step with a
    fresh token. The summary timeline consumes the normalized form directly; the detailed
    timeline gets keys remapped to the current step's identifier prefix.
    Returns ``(events, normalized_events, events_token)`` with exactly one
    of the two event forms populated."""

    prefix = _common_id_prefix(physical_kernel_plan)
    options = None if _BYPASS_REUSE.get() else _runtime_prepare_options(builder)
    structure_key = None
    if options is not None:
        if not materialize_timeline_details and type(physical_kernel_plan) is PhysicalKernelPlan:
            # Share this plan's exact normalized topology with capture and
            # timeline preparation, including first-use and mixed steps.
            physical_kernel_plan._ensure_schedule_structure_token()
        structure_key = (options, _runtime_prepare_namespace(prefix),
            _cached_plan_structure_key(physical_kernel_plan, physical_kernel_plan.topological_order(), prefix),
            runtime_prepare_source_signature(physical_kernel_plan, prefix),
            worker_request_state if worker_state_mechanisms else None, worker_state_mechanisms)
    cached = _lookup_host_mapping(cache, structure_key) if structure_key is not None else None
    if cached is None:
        raw_events = (builder(physical_kernel_plan, worker_request_state=worker_request_state)
            if worker_state_mechanisms else builder(physical_kernel_plan))
        cached = (
            prefix,
            raw_events,
            {
                (
                    pool_name,
                    rank,
                    _normalize_id(call_id, prefix),
                    occurrence_index,
                ): mechanisms
                for (pool_name, rank, call_id, occurrence_index),
                mechanisms in raw_events.items()
            },
        )
        if structure_key is not None:
            cache[structure_key] = structure_key, cached
            while len(cache) > _RUNTIME_PREPARE_EVENTS_CACHE_LIMIT:
                cache.popitem(last=False)
    building_prefix, cached_events, normalized_events = cached
    if not materialize_timeline_details:
        return None, normalized_events, cached
    if building_prefix == prefix:
        return cached_events, None, None
    return (
        {
            (
                pool_name,
                rank,
                (
                    prefix + call_id[len(building_prefix):]
                    if call_id.startswith(building_prefix)
                    else call_id
                ),
                occurrence_index,
            ): mechanisms
            for (pool_name, rank, call_id, occurrence_index),
            mechanisms in cached_events.items()
        },
        None,
        None,
    )


class ServingExecutionContext:
    """Own all exact run-local reuse state for one Serving execution."""

    @check_serving_options
    def __init__(
        self,
        model: ModelConfig,
        deployment: DeploymentPlan,
        hardware_by_id: Mapping[str, object],
        launch: str,
        compute: str,
        runtime_inputs: RuntimeInputs,
        *,
        cache_policy=None,
        trace_memory_accesses: bool = False,
        host_launch_profiles: Mapping[str, HostLaunchProfile] | None = None,
        host_runtime_prepare_profiles: Mapping[
            str, HostRuntimePrepareProfile] | None = None,
        runtime_prepare_event_builder: Callable[
            [object], Mapping[
                tuple[str, int, str, int], tuple[RuntimePrepareEvent, ...]
            ]
        ] | None = None,
        materialize_timeline_details: bool = True,
        model_source_inputs_by_step: Mapping[str, V32PaddedMTPInputs | VLLMDenseGraphInputs | DSparkSourceInputs | None] | None = None,
        collect_source_state: bool = False,
        operator_program: CompiledOperatorProgram | None = None,
        step_request_bound: int | None = None,
        memory_backend=None,
        _glm_draft_fits_pools: frozenset[str] = frozenset(),
        _glm_bounded_query_pools: frozenset[str] = frozenset(),
        _glm_single_ingress_pools: frozenset[str] = frozenset(),
        _glm_full_prompt_pools: frozenset[str] = frozenset(),
        _v3_query_tokens: Mapping[str, int] | None = None,
    ) -> None:
        if not isinstance(model, ModelConfig):
            raise TypeError("Serving execution model must be ModelConfig")
        if not isinstance(deployment, DeploymentPlan):
            raise TypeError(
                "Serving execution deployment must be DeploymentPlan")
        if not isinstance(hardware_by_id, Mapping) or not hardware_by_id:
            raise TypeError(
                "Serving execution hardware_by_id must be a non-empty mapping")
        if not isinstance(runtime_inputs, RuntimeInputs):
            raise TypeError(
                "Serving execution runtime_inputs must be RuntimeInputs")
        if step_request_bound is not None and (type(step_request_bound) is not int or step_request_bound < 1):
            raise ValueError("step_request_bound must be a positive integer")
        if (type(_glm_draft_fits_pools) is not frozenset
                or any(type(pool) is not str or pool not in deployment.worker_pools for pool in _glm_draft_fits_pools)):
            raise ValueError("GLM draft context bounds require declared worker pools")
        if (type(_glm_bounded_query_pools) is not frozenset
                or not _glm_bounded_query_pools <= _glm_draft_fits_pools
                or any(deployment.worker_pools[name].role not in ("prefill", "decode", "colocated")
                       for name in _glm_bounded_query_pools)):
            raise ValueError("GLM query bounds require a supported pool with room for all drafts")
        if (type(_glm_single_ingress_pools) is not frozenset
                or not _glm_single_ingress_pools <= _glm_bounded_query_pools
                or _glm_single_ingress_pools and (model.model_type != "glm_moe_dsa"
                    or step_request_bound is None or step_request_bound > len(_glm_single_ingress_pools)
                    or any(deployment.worker_pools[name].role not in ("prefill", "colocated")
                           for name in _glm_single_ingress_pools))):
            raise ValueError("GLM single-request declarations require enough bounded ingress pools")
        if (type(_glm_full_prompt_pools) is not frozenset
                or not _glm_full_prompt_pools <= _glm_bounded_query_pools
                or any(deployment.worker_pools[name].role not in ("prefill", "colocated")
                       for name in _glm_full_prompt_pools)):
            raise ValueError("GLM full-prompt declarations require bounded ingress pools")
        self._glm_single_ingress_pools = _glm_single_ingress_pools
        if _v3_query_tokens is not None:
            if not isinstance(_v3_query_tokens, Mapping):
                raise TypeError("V3 query widths require a pool mapping")
            for name, width in _v3_query_tokens.items():
                if (model.model_type != "deepseek_v3" or deployment.mode not in ("pd_disagg", "colocated")
                        or name not in deployment.worker_pools or type(width) is not int or width < 1
                        or deployment.worker_pools[name].role not in (
                            ("decode",) if width == 1 else ("prefill", "colocated"))):
                    raise ValueError("V3 query width disagrees with the deployment")
        self._step_request_bound = step_request_bound
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import bind_ordinary_forward_source
        from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.lower_operator_graph import bind_operator_references
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import source_devices
        runtime_inputs = bind_ordinary_forward_source(model, deployment.source, runtime_inputs)
        runtime_inputs = bind_operator_references(runtime_inputs, model, deployment, launch_strategy=launch)
        self._source_devices = source_devices(hardware_by_id)
        if runtime_inputs.symbolic_forward_source is None and not runtime_inputs.gqa_programs_by_pool:
            raise ValueError("Serving requires a bound virtual model source and its declared runtime inputs")
        self._initialize_workload_state(model, deployment, hardware_by_id, launch,
            compute, trace_memory_accesses, materialize_timeline_details, memory_backend=memory_backend)
        if memory_backend is not None:
            if (deployment.mode != "colocated" or len(deployment.worker_pools) != 1
                    or runtime_inputs.graph_execution.enabled):
                raise NotImplementedError("HBFrame Serving requires one colocated pool with Graph disabled")
            if compute not in ("two_step", "impl_aware_roofline", "operator_roofline"):
                raise NotImplementedError("HBFrame Serving supports Forward and Roofline pricing")
            memory_backend.validate_deployment(deployment, model=model)
        self._traced_device_source = False
        if cache_policy is not None and (cache_policy not in ("A", "B0", "B", "C", "D")
                or compute not in ("two_step", "impl_aware_roofline") or memory_backend is not None
                or not any(hw.kernel_memory_model == "gpu_mshr" for hw in self.hardware_by_id.values())):
            raise ValueError("cache policy requires analytical GPU Midlayer execution")
        self.cache_policy = cache_policy
        self.runtime_inputs = runtime_inputs
        if operator_program is None:
            operator_program = compile_operator_program(model, deployment)
        elif (type(operator_program) is not CompiledOperatorProgram or operator_program.model is not model
                or operator_program.deployment is not deployment):
            raise ValueError("kernel program must belong to this model and deployment")
        self.operator_program = operator_program
        self._runtime_by_pool = {name: runtime_inputs.for_pool(name) for name in operator_program.pools}
        from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import is_v4_declared_initial_colocated_source_scope
        self._v4_declared_initial_colocated = is_v4_declared_initial_colocated_source_scope(
            deployment, model, runtime_inputs)
        self.model_source_inputs_by_step = bind_model_source_input_frames(runtime_inputs, model_source_inputs_by_step)
        self._source_workspace_capacity_by_pool = {}
        self._dspark_request_progress = {}
        self._v4_nextn_source_completions = {}
        self._v4_nextn_cache_write_records = {}
        self._v4_native_page_sources = {}
        self._v4_host_page_sources = {}
        self._v4_initial_native_arenas = {}
        self._v4_initial_projection = None
        self._v4_native_source_backends = {}
        self._v4_target_pd_imports = {}
        self._v4_native_bound_source_steps = {}
        self._v4_native_prefix_source_proofs = {}
        self._v4_adopted_prefix_facts = {}
        self._v4_nextn_p_windows_in_transfer = {}
        self._v4_nextn_p_capture_admissions = {}
        self._v4_last_completed_epoch_by_pool = {}
        if type(collect_source_state) is not bool:
            raise TypeError("source state collection must be boolean")
        self.collect_source_state = collect_source_state
        if host_launch_profiles is None:
            self.host_launch_profiles = None
        else:
            self.host_launch_profiles = dict(host_launch_profiles)
        if host_runtime_prepare_profiles is None:
            self.host_runtime_prepare_profiles = None
        else:
            self.host_runtime_prepare_profiles = dict(
                host_runtime_prepare_profiles)
        if ((self.host_runtime_prepare_profiles is None)
                != (runtime_prepare_event_builder is None)):
            raise ValueError(
                "runtime prepare profiles and event builder must be supplied together")
        self.runtime_prepare_event_builder = runtime_prepare_event_builder
        self._runtime_prepare_events_cache: OrderedDict = OrderedDict()
        self._source_capture_segments_cache: OrderedDict = OrderedDict()
        self._source_capture_ports = {}
        self._graph_input_buffers = {}
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import SourceProgramCache
        self._source_program_cache = SourceProgramCache(hbm_slot_input=(
            memory_backend is not None and model.model_type in ("qwen3", "llama") and not model.num_experts))
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import compile_decoder_frames, compile_eager_programs
        # Declaration creates many short-lived handles, just like issuance.
        # Keep their reference-counted release order, without repeatedly
        # scanning already linked branches while declaring the next one.
        with metadata_collection_scope():
            sources = {name: runtime.source for name, runtime in self._runtime_by_pool.items()}
            self._source_program_cache.decoders = compile_decoder_frames(operator_program.source, sources)
            compile_eager_programs(operator_program.source, sources, self._source_program_cache,
                self._source_devices, step_request_bound=step_request_bound,
                glm_draft_fits_pools=_glm_draft_fits_pools,
                glm_bounded_query_pools=_glm_bounded_query_pools,
                glm_single_ingress_pools=_glm_single_ingress_pools,
                glm_full_prompt_pools=_glm_full_prompt_pools,
                v3_query_tokens=_v3_query_tokens)
        self._recorded_source_program_bound = False

    def _initialize_workload_state(self, model, deployment, hardware_by_id, launch,
            compute, trace_memory_accesses, materialize_timeline_details, *, memory_backend):
        if (not isinstance(model, ModelConfig) or not isinstance(deployment, DeploymentPlan)
                or not isinstance(hardware_by_id, Mapping) or not hardware_by_id):
            raise TypeError("workload execution requires ModelConfig, DeploymentPlan and nonempty hardware mapping")
        if type(materialize_timeline_details) is not bool:
            raise TypeError("timeline detail materialization flag must be boolean")
        self.model, self.deployment = model, deployment
        self.symbolic_model_graph = symbolic_forward(model)
        self.memory_backend = memory_backend
        self.hardware_by_id = dict(hardware_by_id)
        self.launch, self.compute = launch, compute
        self.cache_policy = None
        self.device_caches = {}
        self._record_cache_prefix = False
        self._split_workspace = {}
        if type(trace_memory_accesses) is not bool:
            raise TypeError("trace_memory_accesses must be boolean")
        self.trace_memory_accesses = trace_memory_accesses
        self.materialize_timeline_details = materialize_timeline_details
        self._device_resource_order = "source"
        self._resource_order_wall_time_s = 0.0
        self._executed_workloads = 0
        self._step_reuse = StepReuse()
        self._phase_wall_time_s = dict.fromkeys(("workload_construction", "kernel_lowering",
            "kernel_cost", "timeline_construction"), 0.0)
        self._lowering_memo = KernelLoweringMemo()
        self._cost_memo = KernelCostMemo(stage_recipes=SourceStageRecipes())

    @property
    def recorded_source_program_bound(self):
        """Whether the latest step actually bound the recorded model graph."""
        return self._recorded_source_program_bound

    @classmethod
    @check_serving_options
    def for_traced_device_sources(cls, model, deployment, hardware_by_id, *,
            launch="heuristic", compute="operator_roofline",
            materialize_timeline_details=False,
            device_resource_order="source"):
        """Explicit actual-source factory; no ordinary runtime source is inferred.

        It shares source-body programs, workload execution, exact lowering
        recipes and the timeline with ordinary Serving. The builder owns its
        live source bindings; this entry does not bind an ordinary prefix.
        """
        if device_resource_order not in ("source", "earliest_ready"):
            raise ValueError("device resource order must be source or earliest_ready")
        context = object.__new__(cls)
        context._initialize_workload_state(model, deployment, hardware_by_id, launch,
            compute, False, materialize_timeline_details, memory_backend=None)
        context._traced_device_source = True
        context._device_resource_order = device_resource_order
        context.runtime_inputs = None
        context.model_source_inputs_by_step = None
        context.collect_source_state = False
        context.host_launch_profiles = None
        context.host_runtime_prepare_profiles = None
        context.runtime_prepare_event_builder = None
        return context

    def _prepare_dspark_progress(self, schedule, state, token_ids):
        """Validate logical request progress before source construction/memos.

        This ledger binds declared token scenarios, not native cache pointers.
        It stores scalar/ID facts only and advances after a successful step.
        """
        from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import DSparkFirstProposalInputs
        from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import BackendStep
        if not isinstance(state, DSparkFirstProposalInputs):
            if any((schedule.pool_name, request.request_id) in self._dspark_request_progress
                    for request in schedule.requests):
                raise ValueError("DSpark logical request cannot lose its explicit source state")
            return None
        BackendStep(schedule, generated_tokens={request.request_id: (request.raw_model_output_tokens if state.delivered_token_count is None else state.delivered_token_count) for request in schedule.requests}, embedding_token_ids=token_ids,
            embedding_token_source="vllm_explicit_request_token_ids", model_source_inputs=state)
        if state.request_ids != tuple(request.request_id for request in schedule.requests):
            raise ValueError("DSpark logical progress request identity disagrees with schedule")
        key = (schedule.pool_name, state.request_ids[0])
        identity = (state.source_id, state.draft_model.config_sha256)
        if state.is_verification:
            if key not in self._dspark_request_progress:
                raise ValueError("DSpark verification has no successfully completed predecessor")
            previous = self._dspark_request_progress[key]
            if (previous["finished"] or previous["identity"] != identity
                    or previous["step_id"] != state.predecessor_step_id or schedule.step_id == state.predecessor_step_id
                    or previous["retained_kv_tokens"] != state.previous_retained_kv_tokens
                    or previous["anchor_token_ids"] != state.previous_anchor_token_ids
                    or previous["draft_token_ids"] != state.previous_draft_token_ids):
                raise ValueError("DSpark predecessor/cache identity, live length or proposal transcript changed")
            completion = previous["completion_time_s"]
            retained_tokens = previous["retained_token_ids"] + token_ids[:state.accepted_drafts + 1]
            emitted = (*previous["emitted_token_ids"],
                *(ids[0] for ids in state.previous_draft_token_ids[:state.accepted_drafts]), state.anchor_token_ids[0])
        else:
            if key in self._dspark_request_progress:
                raise ValueError("DSpark first proposal cannot reset an existing logical request")
            completion = 0.0
            retained_tokens = token_ids
            emitted = state.anchor_token_ids
        if state.delivered_token_count is not None:
            raw_count=1 if state.accepted_drafts is None else state.accepted_drafts+1
            emitted=emitted[:len(emitted)-raw_count+state.delivered_token_count]
        if len(retained_tokens) != state.retained_kv_tokens:
            raise ValueError("DSpark retained token history does not conserve live KV length")
        return key, state, identity, completion, retained_tokens, emitted

    def _commit_dspark_progress(self, prepared, step_id, result, origin_time_s):
        if prepared is None:
            return result
        key, state, identity, previous_completion, retained_tokens, emitted = prepared
        completion = origin_time_s + result.execution_timeline.duration_s
        if completion < previous_completion:
            raise RuntimeError("DSpark request completion precedes its required prior step")
        receipt = {
            "request_id": key[1], "pool_name": key[0], "step_id": step_id,
            "predecessor_step_id": state.predecessor_step_id,
            "source_id": state.source_id, "scope": "declared_logical_request_progress",
            "retained_kv_tokens": state.retained_kv_tokens,
            "target_input_rows": len(state.target_positions),
            "accepted_drafts": state.accepted_drafts,
            "rejected_drafts": None if state.accepted_drafts is None else 5 - state.accepted_drafts,
            "sampled_valid_count": 1 if state.accepted_drafts is None else state.accepted_drafts + 1,
            "emitted_token_ids": emitted, "retained_token_ids": retained_tokens,
            "delivered_token_count": (1 if state.accepted_drafts is None else state.accepted_drafts+1)
                if state.delivered_token_count is None else state.delivered_token_count,
            "next_anchor_token_ids": state.anchor_token_ids,
            "next_draft_token_ids": state.draft_token_ids,
            "request_finished": state.finish_request,
            "completion_time_s": completion,
            "native_cross_step_cache_alias_bound": False,
            "checkpoint_logits_numerically_computed": False,
            "normal_capacity_accepted": False,
        }
        summary = {} if result.source_state_summary is None else dict(result.source_state_summary)
        if "dspark_progress" in summary:
            raise ValueError("DSpark progress receipt cannot overwrite an existing source receipt")
        summary["dspark_progress"] = receipt
        result = replace(result, source_state_summary=summary)
        self._dspark_request_progress[key] = {
            "identity": identity, "step_id": step_id,
            "retained_kv_tokens": state.retained_kv_tokens,
            "anchor_token_ids": state.anchor_token_ids, "draft_token_ids": state.draft_token_ids,
            "retained_token_ids": retained_tokens, "emitted_token_ids": emitted,
            "completion_time_s": completion, "finished": state.finish_request,
        }
        return result


    def _independent_decode_workspace_capacities(self, schedule):
        """Certify unchanged *represented* V32 workspace for one decode.

        The complete current source requests only its fixed q_concat arena
        during ordinary q1 decode. Indexer FP8 gather is prefill-only; native
        selector/library scratch remains explicitly unbound. This reads real
        completed-Forward capacities and never initializes or advances state.
        """
        from astermind.engine.compute.uni3sim.src.serving.workload import traced_models, traced_forward
        runtime, model = self.runtime_inputs, self.model
        if (type(self) is not ServingExecutionContext or type(schedule) is not ScheduleStep
                or type(model) is not ModelConfig or type(runtime) is not RuntimeInputs
                or model.model_type != "glm_moe_dsa" or model.compute_dtype != "bf16"
                or model.weight_dtype not in ("bf16", "fp8")
                or runtime.serving_framework != "vllm" or runtime.model_execution_version != "vllm_0_30_0"
                or runtime.symbolic_forward_source != {
                    "bf16": "vllm_0_30_v32_bf16_sync_explicit_allreduce",
                    "fp8": "vllm_0_30_v32_fp8_sync_explicit_allreduce"}[model.weight_dtype]
                or runtime.graph_execution.enabled
                or runtime.mtp_draft_sampling_source is not None or runtime.mtp_proposer_execution_source is not None
                or runtime.model_source_inputs is not None or self.model_source_inputs_by_step is not None
                or runtime.symbolic_workspace_initial_capacity_bytes is None
                or runtime.glm_indexer_selection_source != "declared_causal_topk"
                or runtime.glm_prefill_attention_source not in (None, "force_sparse_mqa")
                or runtime.target_sampling_source not in (None, "vllm_0_30_plain_greedy_bf16",
                    "vllm_0_30_plain_sampler_bf16")
                or self.deployment.mode != "colocated" or len(self.deployment.worker_pools) != 1
                or schedule.pool_name not in self.deployment.worker_pools
                or not schedule.requests
                or any(request.phase != "decode" or request.scheduled_tokens != 1
                    or request.mtp_proposer_mode != "disabled"
                    or any((request.mtp_proposed_tokens, request.mtp_verified_tokens, request.mtp_accepted_tokens,
                        request.mtp_proposer_tokens, request.mtp_next_proposed_tokens)) for request in schedule.requests)):
            return None
        pool = self.deployment.worker_pools[schedule.pool_name]
        parallel = pool.parallel_plan.config
        if (pool.hardware_id != "nvidia_h200" or len(pool.ranks) != 8 or len(set(pool.ranks)) != 8
                or parallel.tensor_parallel_size != 8 or parallel.expert_parallel_size != 1
                or any(value != 1 for value in (parallel.pipeline_parallel_size, parallel.sequence_parallel_size,
                    parallel.context_parallel_size, parallel.data_parallel_size))):
            return None
        batch_limit, model_limit = runtime.symbolic_source_max_batched_tokens, runtime.symbolic_source_max_model_len
        if (type(batch_limit) is not int or type(model_limit) is not int
                or batch_limit <= 0 or batch_limit != model_limit
                or not len(schedule.requests) <= batch_limit <= model.max_position_embeddings
                or any(request.computed_tokens + 1 > model_limit for request in schedule.requests)
                or schedule.pool_name not in self._source_workspace_capacity_by_pool
                or "bf16" not in traced_forward.DTYPE_BYTES
                or type(traced_forward.DTYPE_BYTES["bf16"]) is not int or traced_forward.DTYPE_BYTES["bf16"] != 2
                or not traced_models._DENSE_METADATA_SOURCE_CONTRACT.unchanged()):
            return None
        capacities = self._source_workspace_capacity_by_pool[schedule.pool_name]
        # DeepseekV32Attention.__init__ uses BF16[B,64,kv_lora+rope].
        # ForwardWorkspace rounds each requested port to its 256-byte lane
        # alignment, and grows only when that total exceeds current capacity.
        needed = 2 * batch_limit * 64 * (model.kv_lora_rank + model.qk_rope_head_dim)
        needed = -(-needed // 256) * 256
        if (type(capacities) is not tuple or len(capacities) != 8
                or any(type(capacity) is not int or capacity < needed for capacity in capacities)):
            return None
        return capacities

    def _independent_glm_loop_workspace_capacities(self, pool_name):
        """Certify the represented workspace lane stays fixed for all loop steps."""
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _DENSE_METADATA_SOURCE_CONTRACT
        runtime, model = self.runtime_inputs, self.model
        if runtime.glm_loop is None or pool_name not in self._source_workspace_capacity_by_pool:
            return None
        # Both loop passes reuse the BF16 concat lane. The only alternative
        # request on that lane is the first-pass prefill indexer FP8 gather.
        concat = 2 * runtime.symbolic_source_max_batched_tokens * 64 * (model.kv_lora_rank + model.qk_rope_head_dim)
        gather_rows = 40 * runtime.symbolic_source_max_model_len
        gather = sum(-(-gather_rows * width // 256) * 256 for width in (model.index_head_dim, 4))
        required = max(-(-concat // 256) * 256, gather)
        capacities = self._source_workspace_capacity_by_pool[pool_name]
        if (not _DENSE_METADATA_SOURCE_CONTRACT.unchanged()
                or len(capacities) != len(self.deployment.worker_pools[pool_name].ranks)
                or any(capacity < required for capacity in capacities)):
            return None
        return capacities

    def _add_side_stream_fork_node_boundary(self, physical_kernel_plan, predictions):
        """Charge SGLang's per-layer side-stream fork on every graph node.

        Under graph capture SGLang runs ``kv_a_layernorm`` on ``alt_stream``
        forked from and joined back to the main stream once per MLA layer
        (v0.5.19 ``forward_mla.py:316-335``; ``alt_stream`` exists on CUDA,
        ``deepseek_v2.py:2666-2674``).  A replayed graph with that topology
        spaces every dependent node by the hardware's measured side-stream
        fork boundary on top of the pure-chain node the kernel prices assume.
        """

        # The graph retains the fork and join dependencies in all modes.
        # Both bounds omit the measured launch spacing on their nodes.
        if (self.compute in ("operator_roofline", "impl_aware_roofline")
                or self.runtime_inputs is None or self.runtime_inputs.serving_framework != "sglang"):
            return predictions
        replayed = [
            call for call in physical_kernel_plan.calls
            if graph_replayed_launch(call.kernel_spec)]
        if not replayed:
            return predictions
        if self.model.model_type != "deepseek_v3" or not self.model.q_lora_rank:
            raise NotImplementedError(
                "SGLang graph node boundary is source-backed only for the "
                "DeepSeek-V3 MLA alt-stream fork")
        adjusted = dict(predictions)
        for call in replayed:
            increment_s = self.hardware_by_id[
                call.kernel_spec.hardware_id
            ].side_stream_fork_graph_node_increment_s()
            prediction = adjusted[call.call_id]
            adjusted[call.call_id] = replace(
                prediction,
                t_total_s=prediction.t_total_s + increment_s,
                t_launch_s=prediction.t_launch_s + increment_s,
            )
        return adjusted

    def prepare_v4_nextn_pd_window(self, source_pool, destination_pool, request_id, *, seed_token_id):
        """Expose only a hidden suffix actually produced by this run's P source."""
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import (
            _pin_deepseek_v4_pd_transfer_lane,
            prepare_deepseek_v4_nextn_pd_window,
        )
        sources = self._source_program_cache.v4_nextn_sources
        if (not self.runtime_inputs.v4_nextn_num_speculative_tokens or source_pool not in sources
                or source_pool not in self.deployment.worker_pools
                or destination_pool not in self.deployment.worker_pools):
            raise ValueError("PD NextN capture requires actual run-owned P source and deployed endpoints")
        _, source = sources[source_pool]
        if request_id not in {
                request.request_id for request in source.mtp_target_step.requests}:
            raise ValueError(
                "PD NextN capture request is not in the actual P source batch")
        destination_key = destination_pool, request_id
        cached_tail_tokens = (self._v4_adopted_prefix_facts[destination_key].actual_hit_tokens
            if destination_key in self._v4_adopted_prefix_facts else 0)
        window = prepare_deepseek_v4_nextn_pd_window(source, self.model,
            self.deployment.worker_pools[source_pool], self.deployment.worker_pools[destination_pool],
            request_id, seed_token_id=seed_token_id, cached_tail_tokens=cached_tail_tokens)
        key = (source_pool, request_id)
        if key in self._v4_nextn_p_windows_in_transfer:
            raise ValueError("P hidden suffix cannot enter transport twice")
        _pin_deepseek_v4_pd_transfer_lane(source, window)
        self._v4_nextn_p_windows_in_transfer[key] = window
        return window

    def can_admit_v4_nextn_pd_prefill(self, pool_name, request_id):
        """Count actual capture lanes, including completed P packets awaiting D."""
        pool = self.deployment.worker_pools[pool_name]
        stride = self.runtime_inputs.v4_source_max_model_len
        arena = self.runtime_inputs.v4_nextn_cache_capacity_tokens
        if (pool.role != "prefill" or type(request_id) is not str or not request_id
                or type(stride) is not int or stride <= 0 or type(arena) is not int
                or arena <= 0 or arena % stride):
            raise ValueError("V4 P admission requires its actual whole capture-lane geometry")
        admissions = self._v4_nextn_p_capture_admissions
        if (pool_name, request_id) in admissions:
            raise ValueError("V4 P request already owns a source capture lane")
        owned = 0
        for (owner, key), needs_transfer in admissions.items():
            if (type(owner) is not str or type(key) is not str or not key
                    or type(needs_transfer) is not bool):
                raise ValueError("V4 P capture admission lost its actual owner")
            owned += owner == pool_name
        if owned > arena // stride:
            raise ValueError("V4 P admissions exceed the physical capture-lane backing")
        return owned < arena // stride

    def reserve_v4_nextn_pd_prefill_lane(self, pool_name, request):
        """Bind a successful native admission to its source capture lifetime."""
        if not self.can_admit_v4_nextn_pd_prefill(pool_name, request.request_id):
            raise ValueError("V4 P native admission has no free source capture lane")
        self._v4_nextn_p_capture_admissions[(pool_name, request.request_id)] = request.output_tokens > 1

    def try_reserve_v4_nextn_pd_receive(self, window, *, reservation_time_s):
        """Reserve actual rows across in-flight/resident/consuming packets."""
        from math import isfinite
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _PDHiddenReceiveBinding
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _V4PDNextNWindow
        if (type(window) is not _V4PDNextNWindow or window.model != self.model
                or type(reservation_time_s) not in (int, float) or not isfinite(reservation_time_s) or reservation_time_s < 0
                or self.deployment.worker_pools[window.destination_pool].role != "decode"):
            raise ValueError("PD hidden receive needs its actual P packet and destination")
        capacity = self.runtime_inputs.v4_source_max_batched_tokens
        rows = window.token_end-window.token_start
        if type(capacity) is not int or not 0 < rows <= capacity:
            raise ValueError("one whole PD packet does not fit the configured receive backing")
        key = window.destination_pool, window.request_id
        cache = self._source_program_cache
        pool = self.deployment.worker_pools[window.destination_pool]
        config = self.model.config_sha256, capacity, self.model.hc_mult*self.model.hidden_size, pool.ranks
        if window.destination_pool in cache.v4_nextn_receive_configs:
            if cache.v4_nextn_receive_configs[window.destination_pool] != config:
                raise ValueError("PD receive backing cannot change dtype/shape/ranks within its run")
        else:
            from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import ForwardTrace
            for rank in pool.ranks:
                owner = ForwardTrace(rank=rank, namespace=f"{pool.name}:PD-receive-owner:rank-{rank}")
                hidden = owner.tensor("adapter.pd_hidden_receive.hidden_states", (capacity, config[2]), "bf16", persistent=True)
                ids = owner.tensor("adapter.pd_hidden_receive.shifted_input_ids", (capacity,), "int32", persistent=True)
                cache.v4_nextn_receive_backings[(pool.name, rank)] = (owner, hidden, ids)
            cache.v4_nextn_receive_configs[window.destination_pool] = config
        receives = cache.v4_nextn_pd_receives
        if key in receives:
            raise ValueError("PD hidden packet cannot reserve its receive storage twice")
        occupied = []
        for (owner, request_id), binding in receives.items():
            if owner != window.destination_pool:
                continue
            if (type(binding) is not _PDHiddenReceiveBinding or binding.pool_name != owner
                    or binding.request_id != request_id or binding.capacity_rows != capacity
                    or binding.model_sha256 != self.model.config_sha256
                    or type(binding.window) is not _V4PDNextNWindow
                    or binding.window.model != self.model or binding.window.destination_pool != owner
                    or binding.window.request_id != request_id
                    or sum(count for _, count in binding.row_spans) != binding.window.token_end-binding.window.token_start):
                raise ValueError("PD hidden receive ledger changed its actual pool/shape/window identity")
            occupied.extend((start, start+count) for start, count in binding.row_spans)
        occupied.sort()
        previous_end = 0
        for start, end in occupied:
            if start < previous_end or end > capacity:
                raise ValueError("PD hidden receive ledger overlaps its physical backing")
            previous_end = end
        cursor, remaining, spans = 0, rows, []
        for start, end in (*occupied, (capacity, capacity)):
            take = min(remaining, start-cursor)
            if take:
                spans.append((cursor, take))
                remaining -= take
            cursor = end
            if not remaining:
                break
        if remaining:
            return None
        self._source_program_cache.v4_nextn_receive_serial += 1
        binding = _PDHiddenReceiveBinding(window.destination_pool, window.request_id, self.model.config_sha256,
            self._source_program_cache.v4_nextn_receive_serial, capacity, tuple(spans), window,
            "in_flight", float(reservation_time_s), backing_views=tuple((rank,
                cache.v4_nextn_receive_backings[(pool.name,rank)][1].view,
                cache.v4_nextn_receive_backings[(pool.name,rank)][2].view) for rank in pool.ranks))
        receives[key] = binding
        return binding

    def bind_v4_nextn_pd_window(self, window, *, transport_ready_time_s):
        """Bind an explicitly completed hidden transport to its D admission."""
        from math import isfinite
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import (
            _V4PDNextNWindow,
            _release_deepseek_v4_pd_transfer_lane,
        )
        if (not isinstance(window, _V4PDNextNWindow) or window.model != self.model
                or type(transport_ready_time_s) not in (int, float)
                or not isfinite(transport_ready_time_s) or transport_ready_time_s < 0):
            raise ValueError("PD NextN binding requires its actual source window and finite completed transport clock")
        source_key = (window.source_pool, window.request_id)
        if (source_key not in self._v4_nextn_p_windows_in_transfer
                or self._v4_nextn_p_windows_in_transfer[source_key] is not window):
            raise ValueError("PD NextN binding cannot substitute another P source revision")
        key = (window.destination_pool, window.request_id)
        if key in self._source_program_cache.v4_nextn_pd_windows:
            raise ValueError("PD NextN transport cannot bind its D admission twice")
        sources = self._source_program_cache.v4_nextn_sources
        if window.source_pool not in sources:
            raise ValueError("PD NextN transport lost its pinned P source owner")
        _, current = sources[window.source_pool]
        # The actual wire has finished. D needs immutable provenance/layout,
        # not live aliases retaining P's entire historical source graph.
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _PDHiddenReceiveBinding
        from astermind.engine.compute.uni3sim.src.kernel.memory_access import TensorView
        receives = self._source_program_cache.v4_nextn_pd_receives
        if key not in receives:
            raise ValueError("PD hidden wire completed without actual receiver storage reserved")
        binding = receives[key]
        if (type(binding) is not _PDHiddenReceiveBinding or binding.window is not window
                or binding.phase != "in_flight" or transport_ready_time_s < binding.reserved_time_s):
            raise ValueError("PD hidden completion changed its actual reserved receive lease")
        if (source_key not in self._v4_nextn_p_capture_admissions
                or self._v4_nextn_p_capture_admissions[source_key] is not True):
            raise ValueError("PD hidden completion lost its actual P capture admission")
        transferred = replace(window,
            hidden_ports=tuple(tuple(port if type(port) is TensorView else port.view for port in ports) for ports in window.hidden_ports),
            seed_ports=())
        _release_deepseek_v4_pd_transfer_lane(current, window)
        receives[key] = replace(binding, window=transferred, phase="resident", ready_time_s=float(transport_ready_time_s))
        self._source_program_cache.v4_nextn_pd_windows[key] = (transferred, float(transport_ready_time_s))
        del self._v4_nextn_p_windows_in_transfer[source_key]
        del self._v4_nextn_p_capture_admissions[source_key]
        if current.mtp_target_step.step_id == window.source_step_id:
            step = current.mtp_target_step
            all_finished = set(step.finished_request_ids) == {
                request.request_id for request in step.requests}
            same_step_in_transfer = any(
                candidate.source_pool == window.source_pool
                and candidate.source_step_id == window.source_step_id
                for candidate in self._v4_nextn_p_windows_in_transfer.values())
            if all_finished and not same_step_in_transfer:
                del sources[window.source_pool]

    def pending_v4_nextn_bootstrap_completions(self, schedule, *, completion_time_s):
        """Validate physical finish without consuming retryable source state."""
        from math import isfinite
        if (not isinstance(schedule, ScheduleStep) or type(completion_time_s) not in (int, float)
                or not isfinite(completion_time_s) or completion_time_s < 0):
            raise ValueError("V4 bootstrap finalization requires its actual schedule and finite completion clock")
        if schedule.step_id not in self._v4_nextn_source_completions:
            raise ValueError("V4 finalization has no successfully executed pending source step")
        actual_schedule, ids, ready_s = self._v4_nextn_source_completions[schedule.step_id]
        if (actual_schedule is not schedule or completion_time_s < ready_s
                or not set(ids) <= {request.request_id for request in schedule.requests}):
            raise ValueError("V4 tail bootstrap cannot publish before its actual source finishes")
        return ids

    def pending_v4_native_write_ranges(self, schedule, *, completion_time_s):
        """Request only pages touched by genuine, physically completed writes."""
        self.pending_v4_nextn_bootstrap_completions(schedule, completion_time_s=completion_time_s)
        writes = self._v4_nextn_cache_write_records[schedule.step_id]
        result = []
        for request in schedule.requests:
            intervals = tuple(interval for write in writes if write.request_id == request.request_id
                for interval in write.token_intervals)
            if intervals:
                result.append((request.request_id, min(start for start, _ in intervals),
                    max(end for _, end in intervals)))
        return tuple(result)

    def _v4_native_cache_component(self, name):
        parts = name.split(".")
        if (len(parts) < 4 or parts[:2] != ["model", "layers"] or parts[3] != "attn"
                or not parts[2].isascii() or not parts[2].isdecimal()):
            raise ValueError("V4 native cache source has an unknown layer owner")
        layer = int(parts[2])
        if not 0 <= layer <= self.model.num_hidden_layers or str(layer) != parts[2]:
            raise ValueError("V4 native cache source layer lies outside its exact model")
        tail = layer == self.model.num_hidden_layers
        suffix = tuple(parts[4:])
        if suffix == ("swa_cache",):
            return suffix, 1, tail
        if tail:
            raise ValueError("ordinary NextN native owner may contain only SWA")
        ratio = max(1, self.model.compress_ratios[layer])
        if self.model.model_type == "deepseek_v41":
            source = self.model.v41_semantics
            if (layer in source.kv_source_layer_ids
                    and suffix in ((), ("indexer", "k_cache"))):
                return suffix, ratio, False
            if ratio == 2 and layer in source.kv_source_layer_ids and suffix == ("compressor", "state_cache"):
                return suffix, ratio, False
            raise ValueError("V4.1 native cache source role differs from its actual layer geometry")
        if (suffix in ((), ("compressor", "state_cache")) and ratio in (4, 128)
                or suffix in (("indexer", "k_cache"), ("indexer", "compressor", "state_cache")) and ratio == 4):
            return suffix, ratio, False
        raise ValueError("V4 native cache source role differs from its actual layer geometry")

    def _v4_native_owner_ranks(self, pool, layer):
        if pool.role != "colocated":
            return pool.ranks
        # Native NextN owns one additional SWA layer on the last target
        # stage. Its index is just past the target layer assignment table.
        _, _, nextn = self._v4_native_cache_component(layer)
        stages = pool.parallel_plan.layer_to_pipeline_stage
        stage = stages[-1] if nextn else stages[int(layer.split(".")[2])]
        return pool.physical_ranks_for_pipeline_stage(stage)

    @staticmethod
    def _merge_v4_source_intervals(intervals):
        merged = []
        for start, end in sorted(intervals):
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError("V4 source coverage requires valid immutable logical intervals")
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return tuple(merged)

    def bind_v4_declared_initial_cache(self, backend, receipt):
        """Bind time-zero values to actual native pages and shared arenas.

        No ForwardTrace writer, model step, ACK or DMA is invented. The
        source ports are typed views of the native planner's existing KV
        arena, and later lookup still checks each observed page generation.
        """
        import hashlib
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend,V4NativePrefixGroupFacts
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import DeclaredNativeInitialPage
        from astermind.engine.compute.uni3sim.src.kernel.memory_access import MemoryAllocation,TensorView,AddressLevel,region_end
        if (not isinstance(backend,VLLMBackend) or receipt['source']!='declared_initial_kv_state'
                or receipt['model_forward_executed'] is not False
                or receipt['admitted_requests']!=0 or receipt['generated_output_tokens']!=0
                or receipt['v4_model_sha256']!=self.model.config_sha256
                or receipt['pool']!=backend.config.pool_name):
            raise ValueError('V4 initial source requires its actual zero-work native declaration')
        backend._validate_v4_initial_source_receipt(receipt)
        pool=self.deployment.worker_pools[receipt['pool']]
        if (pool.name in self._v4_native_source_backends
                and self._v4_native_source_backends[pool.name] is not backend):
            raise ValueError('V4 initial state cannot replace another native cache arena')
        snapshots=tuple((first,V4NativePrefixGroupFacts(**facts),events)
            for first,facts,events in receipt['v4_native_pages'])
        storage=receipt['v4_native_storage']
        if (type(storage) is not tuple or tuple(row[0] for row in storage)!=tuple(range(len(pool.ranks)))
                or tuple(row[1] for row in storage)!=tuple(backend.runtime_info['shared_cache_arena_bytes_by_rank'])):
            raise ValueError('V4 initial source arena differs from actual native capacity placement')
        staged={};arenas=dict(self._v4_initial_native_arenas)
        pending_origins = {}
        for local_rank,size,layers in storage:
            rank=pool.ranks[local_rank];key=pool.name,rank
            allocation_id=f'{pool.name}:native-KV-arena:rank-{rank}'
            if key not in arenas:
                arenas[key]=MemoryAllocation(allocation_id,f'rank:{rank}','dram',size,
                    AddressLevel.OBJECT,None,None,'declared_initial_native_arena_time0',None)
            arena=arenas[key]
            if arena.size_bytes!=size:raise ValueError('V4 initial native arena cannot grow outside its real allocator')
            layouts={row[0]:row[1:] for row in layers}
            if len(layouts)!=len(layers):raise ValueError('V4 initial storage duplicates a native owner')
            owned = {layer for _, facts, _ in snapshots for layer in facts.layer_names
                     if rank in self._v4_native_owner_ranks(pool, layer)}
            if set(layouts) != owned:
                raise ValueError("V4 initial storage must cover the exact stage-local cache owners")
            for first,facts,events in snapshots:
                if first!=0 or len(events)!=len(facts.block_ids):
                    raise ValueError('V4 initial snapshot lost its exact logical page indices/generations')
                for index,(block_id,null,event) in enumerate(zip(facts.block_ids,facts.null_mask,events,strict=True)):
                    if null:
                        if event!=0:raise ValueError('V4 null initial page cannot carry allocated storage')
                        continue
                    logical=first+index;lo=logical*facts.block_size_tokens
                    for layer in facts.layer_names:
                        if layer not in owned:
                            continue
                        component=self._v4_native_cache_component(layer)
                        hi=min((logical+1)*facts.block_size_tokens,receipt['input_tokens'])
                        if component[2]:hi=min(hi,receipt['v4_nextn_initialized_end'])
                        frequency=component[1] if component[0] in ((),('indexer','k_cache')) else 1
                        if frequency>1:hi=hi//frequency*frequency
                        if lo>=hi:continue
                        offset,stride,page_bytes,block_tokens,actual_frequency,dtype,width=layouts[layer]
                        if block_tokens!=facts.block_size_tokens or actual_frequency!=frequency or dtype not in ('uint8','fp32'):
                            raise ValueError(f'V4 initial page layout differs from its native component: {layer}, '
                                f'layout={(block_tokens,actual_frequency,dtype)}, expected={(facts.block_size_tokens,frequency)}')
                        element_bytes=1 if dtype=='uint8' else 4
                        physical_offset=offset+block_id*stride
                        view=TensorView(f'{allocation_id}:epoch-{receipt["v4_initial_epoch"]}:block-{block_id}:gen-{event}:{layer}',
                            allocation_id,physical_offset,(block_tokens//frequency,width),
                            (width*element_bytes,element_bytes),dtype,element_bytes)
                        if region_end(view.region())>physical_offset+page_bytes:
                            raise ValueError('V4 initial typed rows exceed the native padded page')
                        declared=DeclaredNativeInitialPage(self.model.config_sha256,pool.name,receipt['request_id'],
                            receipt['v4_initial_epoch'],rank,layer,facts.group_index,logical,block_id,event,
                            block_tokens,frequency,lo,hi,arena,view)
                        page_key=pool.name,block_id
                        prior=staged[page_key] if page_key in staged else self._v4_native_page_sources[page_key] if page_key in self._v4_native_page_sources else None
                        if prior is None or prior['allocation_event']!=event:
                            entry={'allocation_event':event,'group_index':facts.group_index,'logical_page':logical,
                                'block_tokens':block_tokens,'layer_names':facts.layer_names,'coverage':{},
                                'producer_chains':{},'source_origins':{},'hash_hex':facts.block_hash_hex[index],
                                'hash_num_tokens':facts.block_hash_num_tokens[index]}
                        else:
                            if (prior['group_index']!=facts.group_index or prior['logical_page']!=logical
                                    or prior['block_tokens']!=block_tokens or prior['layer_names']!=facts.layer_names
                                    or prior['hash_hex'] is not None and prior['hash_hex']!=facts.block_hash_hex[index]):
                                raise ValueError('V4 initial native page changed identity without allocation')
                            entry = prior if page_key in staged else {
                                **prior, 'coverage': dict(prior['coverage']), 'producer_chains': dict(prior['producer_chains']),
                                'source_origins': dict(prior['source_origins'])}
                        staged[page_key]=entry
                        # Collect owner witnesses in native rank/layer order.
                        # Sealing the same growing tuple at every TP lane would
                        # re-hash all preceding owners of this page.
                        identity = page_key, component
                        if identity not in pending_origins:
                            origins = list(entry['source_origins'][component]) if component in entry['source_origins'] else []
                            pending_origins[identity] = origins, {(old.rank, old.layer_name)
                                for _, _, old in origins if type(old) is DeclaredNativeInitialPage}
                        origins, owners = pending_origins[identity]
                        if (rank, layer) not in owners:
                            owners.add((rank, layer))
                            origins.append((lo, hi, declared))
        for (page_key, component), (values, _) in pending_origins.items():
            entry = staged[page_key]
            origins = tuple(values)
            entry['source_origins'][component] = origins
            entry['coverage'][component] = self._merge_v4_source_intervals(tuple((a, b) for a, b, _ in origins))
            entry['producer_chains'][component] = hashlib.sha256(
                repr(('declared_initial_kv_state', origins)).encode()).hexdigest()
        host = {}
        for group, logical, gpu, cpu in receipt["initial_host_rows"]:
            entry = staged[pool.name, gpu]
            if (entry["group_index"] != group or entry["logical_page"] != logical
                    or entry["hash_hex"] is None or (pool.name, cpu) in host
                    or (pool.name, cpu) in self._v4_host_page_sources):
                raise ValueError("declared V4 Host page lost its physical source or logical identity")
            host[pool.name, cpu] = entry
        self._v4_host_page_sources.update(host)
        self._v4_initial_native_arenas=arenas
        self._v4_native_page_sources.update(staged)
        self._v4_native_source_backends[pool.name]=backend
        backend._consume_v4_initial_source_receipt(receipt)
        return len(staged)

    def bind_completed_v4_native_cache_writes(self, schedule, snapshots, *, completion_time_s, backend=None):
        """Join actual completed output ranges to native page/event identities.

        Every physical rank/layer in a cache component must supply identical
        accepted write coverage. Only then may that shared coverage be stored
        once per page/component. Producer digests fold actual immutable output
        ports and prior completed lineage; the latest writer is never claimed
        to have written all earlier rows. No durations or values are cached.
        """
        import hashlib
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import V4NativePrefixGroupFacts
        if backend is not None:
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            if not isinstance(backend, VLLMBackend) or backend.config.pool_name != schedule.pool_name:
                raise ValueError("V4 source page binding requires its actual pool backend")
            if schedule.pool_name in self._v4_native_source_backends:
                if self._v4_native_source_backends[schedule.pool_name] is not backend:
                    raise ValueError("V4 source pages cannot move between native backend arenas")
            else:
                if any(pool == schedule.pool_name for pool, _ in self._v4_native_page_sources):
                    raise ValueError("metadata-only source pages cannot authorize actual native admission")
                self._v4_native_source_backends[schedule.pool_name] = backend
        ranges = self.pending_v4_native_write_ranges(schedule, completion_time_s=completion_time_s)
        if type(snapshots) is not dict or set(snapshots) != {key for key, _, _ in ranges}:
            raise ValueError("V4 native source binding must cover exactly the actual written requests")
        signature = hashlib.sha256(repr((snapshots, completion_time_s)).encode()).hexdigest()
        if schedule.step_id in self._v4_native_bound_source_steps:
            if self._v4_native_bound_source_steps[schedule.step_id] != signature:
                raise ValueError("V4 source binding retry changed its native page observations")
            return
        pool = self.deployment.worker_pools[schedule.pool_name]
        writes = self._v4_nextn_cache_write_records[schedule.step_id]
        staged = {}
        # One binding has a fixed pool. Equal ordered layer groups share
        # just their immutable (rank, layer) names across requests.
        owners_by_layers = {}
        for request_id, token_start, token_end in ranges:
            request_writes = tuple(write for write in writes if write.request_id == request_id)
            by_owner = {}
            for write in request_writes:
                if (write.source_step_id != schedule.step_id or write.pool_name != pool.name
                        or write.rank not in pool.ranks):
                    raise ValueError("V4 write record changed its actual source revision or physical owner")
                owner = (write.rank, write.layer_name)
                if owner not in by_owner:
                    by_owner[owner] = []
                by_owner[owner].append(write)
            native_groups = snapshots[request_id]
            if type(native_groups) is not tuple or not native_groups:
                raise ValueError("V4 native cache snapshots require all actual groups")
            native_layers = set()
            for group_index, (first, facts, generations) in enumerate(native_groups):
                circular = (("model_type" in vars(self.model) and self.model.model_type == "deepseek_v41")
                    and bool(facts.layer_names)
                    and all(name.endswith(".compressor.state_cache") for name in facts.layer_names)
                    and facts.block_size_tokens == 8)
                if (type(facts) is not V4NativePrefixGroupFacts or facts.group_index != group_index
                        or type(first) is not int or first < 0
                        or type(facts.block_size_tokens) is not int or facts.block_size_tokens <= 0
                        or first != (0 if circular else token_start // facts.block_size_tokens)
                        or type(generations) is not tuple or not facts.layer_names
                        or len(set(facts.layer_names)) != len(facts.layer_names)
                        or native_layers.intersection(facts.layer_names)):
                    raise ValueError("V4 native source snapshot lost its actual group/layer/page indexing")
                native_layers.update(facts.layer_names)
                lengths = {len(value) for value in (facts.block_ids, facts.null_mask, facts.block_hash_hex,
                    facts.block_hash_num_tokens, facts.ref_counts, generations)}
                expected_end = (token_end + facts.block_size_tokens - 1) // facts.block_size_tokens
                if lengths != ({len(facts.block_ids)} if circular else {expected_end - first}):
                    raise ValueError(
                        f"V4 native source snapshot has inconsistent actual page fields: group={group_index}, "
                        f"circular={circular}, lengths={lengths}, first={first}, expected_end={expected_end}")
                components = {}
                for layer in facts.layer_names:
                    component = self._v4_native_cache_component(layer)
                    suffix, ratio, _ = component
                    expected_block = (32 if "model_type" in vars(self.model)
                        and self.model.model_type == "deepseek_v41" and suffix == ("swa_cache",) else
                        64 if suffix == ("swa_cache",) else
                        (4 if ratio == 4 else 8) if suffix[-1:] == ("state_cache",) else None)
                    if (expected_block is not None and facts.block_size_tokens != expected_block
                            or expected_block is None and facts.block_size_tokens % ratio):
                        raise ValueError("V4 native page geometry differs from its source cache component")
                    if component not in components:
                        components[component] = []
                    components[component].append(layer)
                for component, layers in components.items():
                    layer_order = tuple(layers)
                    if layer_order not in owners_by_layers:
                        owners_by_layers[layer_order] = tuple(
                            (rank, layer) for layer in layer_order for rank in self._v4_native_owner_ranks(pool, layer))
                    owners = owners_by_layers[layer_order]
                    owner_intervals = tuple(self._merge_v4_source_intervals(
                        tuple(interval for write in by_owner[owner] for interval in write.token_intervals))
                        if owner in by_owner else () for owner in owners)
                    intervals = owner_intervals[0]
                    if any(actual != intervals for actual in owner_intervals):
                        raise ValueError("V4 source cache coverage differs across its actual ranks/layers")
                    if not intervals:
                        continue
                    if circular and len(generations) != 1:
                        raise ValueError("V4.1 circular writes require one live compressor block per request")
                    # A merged range need not be the original write. Share
                    # it only when the complete ordered spans already match.
                    producer_ports = tuple((owner, write.writer_id, write.output_view,
                        intervals if write.token_intervals == intervals else write.token_intervals,
                        write.source_slot_delta) for owner in owners for write in by_owner[owner])
                    producer = hashlib.sha256(repr((schedule.step_id, pool.name, request_id,
                        self.model.config_sha256, component, producer_ports, completion_time_s)).encode()).hexdigest()
                    # Shared immutable witness: actual old output ports retain
                    # no ForwardTensor/trace. Page-local segments keep only the
                    # origins still contributing their currently valid rows.
                    origin = (schedule.step_id, pool.name, request_id, component,
                        producer_ports, float(completion_time_s), producer)
                    for start, end in intervals:
                        if circular:
                            # CircularBufferSpec reuses one physical block.
                            # Absolute positions older than this window have
                            # lost their slots, including in earlier writes.
                            oldest = max(0, token_end - facts.block_size_tokens)
                            start = max(start, oldest)
                            if start >= end:
                                continue
                        logical_start = first if circular else start // facts.block_size_tokens
                        logical_end = (first + 1 if circular else
                            (end + facts.block_size_tokens - 1) // facts.block_size_tokens)
                        for logical in range(logical_start, logical_end):
                            index = logical - first
                            if not 0 <= index < len(generations):
                                raise ValueError("V4 source write lies outside its actual native snapshot")
                            block_id, generation = facts.block_ids[index], generations[index]
                            if facts.null_mask[index]:
                                raise ValueError("actual V4 source write targets a native null page")
                            if (type(block_id) is not int or block_id < 0 or type(generation) is not int
                                    or generation < 1 or facts.ref_counts[index] < 1):
                                raise ValueError("V4 source write lacks a live observed native allocation event")
                            key = (pool.name, block_id)
                            previous = (staged[key] if key in staged else self._v4_native_page_sources[key]
                                if key in self._v4_native_page_sources else None)
                            if previous is None or previous["allocation_event"] != generation:
                                entry = {"allocation_event": generation, "group_index": group_index,
                                    "logical_page": logical, "block_tokens": facts.block_size_tokens,
                                    "layer_names": facts.layer_names, "coverage": {}, "producer_chains": {},
                                    "source_origins": {},
                                    "hash_hex": facts.block_hash_hex[index],
                                    "hash_num_tokens": facts.block_hash_num_tokens[index]}
                            else:
                                if (previous["group_index"] != group_index or previous["logical_page"] != logical
                                        or previous["block_tokens"] != facts.block_size_tokens
                                        or previous["layer_names"] != facts.layer_names
                                        or previous["hash_hex"] is not None
                                        and previous["hash_hex"] != facts.block_hash_hex[index]):
                                    raise ValueError("V4 native page changed identity without a new observed allocation")
                                entry = {**previous, "coverage": dict(previous["coverage"]),
                                    "producer_chains": dict(previous["producer_chains"]),
                                    "source_origins": dict(previous["source_origins"]),
                                    "hash_hex": facts.block_hash_hex[index],
                                    "hash_num_tokens": facts.block_hash_num_tokens[index]}
                            clipped = ((start, end) if circular else
                                (max(start, logical * facts.block_size_tokens),
                                min(end, (logical + 1) * facts.block_size_tokens)))
                            prior_chain = (entry["producer_chains"][component]
                                if component in entry["producer_chains"] else None)
                            entry["producer_chains"][component] = hashlib.sha256(repr((prior_chain,
                                producer, clipped, group_index, logical, block_id, generation)).encode()).hexdigest()
                            previous_origins = (entry["source_origins"][component]
                                if component in entry["source_origins"] else ())
                            remaining = []
                            lo, hi = clipped
                            for a, b, prior_origin in previous_origins:
                                if circular:
                                    a, b = max(a, oldest), min(b, token_end)
                                    if a >= b:
                                        continue
                                if b <= lo or a >= hi:
                                    remaining.append((a, b, prior_origin))
                                else:
                                    if a < lo:
                                        remaining.append((a, lo, prior_origin))
                                    if b > hi:
                                        remaining.append((hi, b, prior_origin))
                            remaining.append((lo, hi, origin))
                            if circular:
                                prior = tuple((a, b) for a, b, _ in remaining)
                            else:
                                prior = entry["coverage"][component] if component in entry["coverage"] else ()
                                prior = (*prior, clipped)
                            entry["coverage"][component] = self._merge_v4_source_intervals(prior)
                            entry["source_origins"][component] = tuple(sorted(remaining, key=lambda item: item[0]))
                            staged[key] = entry
            if not {write.layer_name for write in request_writes} <= native_layers:
                raise ValueError("V4 actual source cache write has no native physical group")
        self._v4_native_page_sources.update(staged)
        self._v4_native_bound_source_steps[schedule.step_id] = signature

    def stage_v4_target_pd_import(self, source_backend, destination_backend, request_id,
            context_tokens, workload, transfers):
        """Keep actual scheduled target-wire lanes until their completion event.

        This declares no initialized destination state. It retains original
        wire nodes and physical reservations; only completion may bind pages.
        """
        from dataclasses import asdict
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
        from astermind.engine.compute.uni3sim.src.serving.schedule.multi_pool_engine import HandoffTransfer
        if (not isinstance(source_backend, VLLMBackend)
                or not isinstance(destination_backend, VLLMBackend)
                or type(context_tokens) is not int or context_tokens <= 0
                or type(request_id) is not str or not request_id
                or not isinstance(workload, StepOperatorGraph)
                or type(transfers) is not tuple
                or any(type(item) is not HandoffTransfer for item in transfers)):
            raise ValueError("V4 target import requires actual native endpoints and scheduled physical wire lanes")
        source, destination = source_backend.config.pool_name, destination_backend.config.pool_name
        if (source not in self._v4_native_source_backends
                or self._v4_native_source_backends[source] is not source_backend
                or self.deployment.worker_pools[source].role != "prefill"
                or self.deployment.worker_pools[destination].role != "decode"):
            raise ValueError("V4 target transport source is not this run's completed native P arena")
        key = destination, request_id
        if key in self._v4_target_pd_imports:
            raise ValueError("V4 target import cannot be scheduled twice")
        nodes = tuple(node for node in workload.nodes
            if "rank_mapping" in node.attributes and node.attributes["rank_mapping"] == "replicated_dsv4_cache")
        expected_start = (self._v4_adopted_prefix_facts[key].actual_hit_tokens
            if key in self._v4_adopted_prefix_facts else 0)
        groups = self.model.dsv4_pd_packed_cache_groups(context_tokens, token_start=expected_start)
        projection = tuple(asdict(group) for group in groups)
        by_id = {transfer.transfer_id: transfer for transfer in transfers}
        p, d = self.deployment.worker_pools[source], self.deployment.worker_pools[destination]
        routes = tuple(route for route in self.deployment.routes
            if route.payload == "kv" and route.source_pool == source and route.destination_pool == destination)
        if len(routes) != 1:
            raise ValueError("V4 target import requires its one actual deployed KV route")
        pairs = tuple(zip(p.ranks, d.ranks, strict=True))
        if (len(nodes) != len(pairs) or len(by_id) != len(transfers)
                or {(node.attributes["source_rank"], node.attributes["destination_rank"]) for node in nodes} != set(pairs)
                or len({node.node_id for node in nodes}) != len(nodes)):
            raise ValueError("V4 target import lost its complete physical rank-to-rank lanes")
        lanes = []
        for node in nodes:
            attrs = node.attributes
            if (node.kind is not OperatorType.PD_KV_TRANSFER or node.pool_name != source
                    or node.rank != attrs["source_rank"] or node.shape or node.dtype is not None or node.variant is not None):
                raise ValueError("V4 target import requires its actual PD transfer node kind/pool/rank/shape")
            from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.lower_operator_graph import bind_inter_pool_transport, pd_transfer_node_nic_ids
            attrs = bind_inter_pool_transport(node, self.deployment).attributes
            source_rank, destination_rank = attrs["source_rank"], attrs["destination_rank"]
            route = self.deployment.route_for_pair(routes[0], source_rank, destination_rank)
            expected_route = {"direction": "point_to_point", "link": route.link,
                "participants": (source_rank, destination_rank), "operation": "send_recv",
                "bytes_semantics": "payload", "reduction": None,
                "resource_id": route.physical_resource_id(d.logical_rank_for_physical_rank(destination_rank))}
            expected_nics = pd_transfer_node_nic_ids(self.deployment, route, source_rank, destination_rank)
            declared_nics = tuple(attrs["participant_nic_ids"]) if "participant_nic_ids" in attrs else ()
            if declared_nics != expected_nics or any(attrs[name] != value for name, value in expected_route.items()):
                raise ValueError("V4 target import physical lane disagrees with actual deployment transport")
            if (node.node_id not in by_id or attrs["destination_pool"] != destination
                    or attrs["token_start"] != expected_start or attrs["token_end"] != context_tokens
                    or attrs["cache_groups"] != projection
                    or attrs["bytes"] != sum(group.payload_bytes for group in groups)
                    or attrs["cache_wire_semantics"] != "packed_logical_states_v1"):
                raise ValueError("V4 target import wire differs from the model's complete packed target snapshot")
            transfer = by_id[node.node_id]
            # Reuse the existing transport lowering/resource owner. This is
            # static endpoint derivation only; no prediction or new timing.
            from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.lower_operator_graph import bind_communication_call, pd_transfer_spec
            from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.execution_timeline import call_reserved_resource_ids
            expected_spec = pd_transfer_spec(node, self.deployment, self.hardware_by_id)
            expected_call = bind_communication_call(
                KernelCall(node.node_id, expected_spec, source, node.rank, "communication", (node.node_id,)),
                self.deployment, self.hardware_by_id)
            if (transfer.reserved_interval is None or transfer.transfer_byte_count != attrs["bytes"]
                    or transfer.transfer_resource_id != attrs["resource_id"]
                    or transfer.transfer_link != attrs["link"]
                    or transfer.transfer_reserved_resource_ids != call_reserved_resource_ids(expected_call)):
                raise ValueError("V4 target import lacks its actual physical transfer reservation")
            lanes.append((node, transfer))
        source_pages = source_backend.snapshot_v4_native_cache(request_id, 0, context_tokens)
        destination_pages = destination_backend.snapshot_v4_native_cache(request_id, 0, context_tokens)
        self._v4_target_pd_imports[key] = (source_backend, destination_backend,
            context_tokens, groups, tuple(lanes), source_pages, destination_pages)

    def bind_completed_v4_target_pd_import(self, destination_backend, request_id, *, completion_time_s):
        """Join completed P target bytes to D pages without inventing a writer.

        Every original P output port stays unchanged. An explicit transport
        witness maps its source owner to the D logical consumer; mixed native
        groups gain target coverage only, never unwritten NextN coverage.
        """
        import hashlib
        from math import isfinite
        destination = destination_backend.config.pool_name
        key = destination, request_id
        if key not in self._v4_target_pd_imports:
            raise ValueError("V4 target completion has no actual scheduled import")
        (source_backend, registered_destination, context, groups, lanes,
            scheduled_source_pages, scheduled_destination_pages) = self._v4_target_pd_imports[key]
        if (registered_destination is not destination_backend
                or type(completion_time_s) not in (int, float)
                or not isfinite(completion_time_s)
                or completion_time_s < max(transfer.reserved_interval[1] for _, transfer in lanes)):
            raise ValueError("V4 target import cannot bind before every actual physical lane completes")
        source = source_backend.config.pool_name
        if self._v4_native_source_backends[source] is not source_backend:
            raise ValueError("V4 target source native arena changed during transport")
        if (destination in self._v4_native_source_backends
                and self._v4_native_source_backends[destination] is not destination_backend):
            raise ValueError("V4 target destination belongs to another native arena")
        source_pages = source_backend.snapshot_v4_native_cache(request_id, 0, context)
        destination_pages = destination_backend.snapshot_v4_native_cache(request_id, 0, context)
        # These are logical wire intervals, derived by the model owner. No
        # allocation padding, future compressed record or NextN state is sent.
        suffixes = {"swa_window_cache": ".swa_cache", "compressed_kv_cache_r4": "",
            "compressed_kv_cache_r128": "", "indexer_k_cache": ".indexer.k_cache",
            "compressor_state_cache_r4": ".compressor.state_cache",
            "compressor_state_cache_r128": ".compressor.state_cache",
            "indexer_compressor_state_cache": ".indexer.compressor.state_cache"}
        from astermind.engine.compute.uni3sim.src.serving.workload.model_config import dsv4_packed_cache_transfer_interval
        def group_intervals(selected):
            result = {}
            for group in selected:
                span = dsv4_packed_cache_transfer_interval(group, context)
                for layer in group.layer_indices:
                    result[f"model.layers.{layer}.attn" + suffixes[group.kind]] = span
            return result
        wire = group_intervals(groups)
        complete_target = group_intervals(self.model.dsv4_pd_packed_cache_groups(context, token_start=0))
        source_by_layer = {layer: (first, facts, events)
            for first, facts, events in source_pages for layer in facts.layer_names}
        scheduled_source_by_layer = {layer: (first, facts, events)
            for first, facts, events in scheduled_source_pages for layer in facts.layer_names}
        scheduled_destination = {facts.group_index: (first, facts, events)
            for first, facts, events in scheduled_destination_pages}
        route = tuple((node.attributes["source_rank"], node.attributes["destination_rank"],
            node.node_id, transfer.reserved_interval, transfer.transfer_byte_count)
            for node, transfer in lanes)
        staged = {}
        transport_witnesses = {}
        imported_layers = set()
        received_coverage = {layer: [] for layer in wire}
        for first, facts, events in destination_pages:
            target_layers = tuple(layer for layer in facts.layer_names if layer in wire)
            imported_layers.update(target_layers)
            components = {self._v4_native_cache_component(layer) for layer in target_layers}
            for offset, (block_id, null, event) in enumerate(zip(facts.block_ids,
                    facts.null_mask, events, strict=True)):
                if null:
                    continue
                logical = first + offset
                prior_first, prior_facts, prior_events = scheduled_destination[facts.group_index]
                prior_index = logical - prior_first
                if (prior_facts.layer_names != facts.layer_names or prior_facts.block_size_tokens != facts.block_size_tokens
                        or not 0 <= prior_index < len(prior_events) or prior_facts.null_mask[prior_index]
                        or prior_facts.block_ids[prior_index] != block_id or prior_events[prior_index] != event):
                    raise ValueError("V4 target destination allocation changed during its actual transfer")
                start, end = logical * facts.block_size_tokens, (logical + 1) * facts.block_size_tokens
                for layer in target_layers:
                    lo, hi = max(start, wire[layer][0]), min(end, wire[layer][1])
                    if lo < hi:
                        received_coverage[layer].append((lo, hi))
                entry_key = destination, block_id
                old = self._v4_native_page_sources[entry_key] if entry_key in self._v4_native_page_sources else None
                if old is not None and old["allocation_event"] == event:
                    if (old["group_index"] != facts.group_index or old["logical_page"] != logical
                            or old["block_tokens"] != facts.block_size_tokens or old["layer_names"] != facts.layer_names
                            or old["hash_hex"] is not None and old["hash_hex"] != facts.block_hash_hex[offset]):
                        raise ValueError("V4 imported destination page changed identity without allocation")
                    entry = {**old, "coverage": dict(old["coverage"]),
                        "producer_chains": dict(old["producer_chains"]), "source_origins": dict(old["source_origins"])}
                else:
                    entry = {"allocation_event": event, "group_index": facts.group_index,
                        "logical_page": logical, "block_tokens": facts.block_size_tokens,
                        "layer_names": facts.layer_names, "coverage": {}, "producer_chains": {}, "source_origins": {}}
                if type(event) is not int or event < 1 or facts.ref_counts[offset] < 1:
                    raise ValueError("V4 imported target page lacks its observed live native allocation")
                entry.update(hash_hex=facts.block_hash_hex[offset], hash_num_tokens=facts.block_hash_num_tokens[offset])
                for component in components:
                    layers = tuple(layer for layer in target_layers if self._v4_native_cache_component(layer) == component)
                    originals = {}
                    required = None
                    for layer in layers:
                        lo, hi = max(start, wire[layer][0]), min(end, wire[layer][1])
                        if lo >= hi:
                            continue
                        if required is not None and required != (lo, hi):
                            raise ValueError("V4 packed component layers disagree on transferred coverage")
                        required = lo, hi
                        if layer not in source_by_layer:
                            raise ValueError("V4 target wire has no actual source native layer")
                        src_first, src_facts, src_events = source_by_layer[layer]
                        if src_facts.block_size_tokens != facts.block_size_tokens:
                            raise ValueError("V4 target import cannot silently re-page source provenance")
                        index = logical - src_first
                        old_first, old_facts, old_events = scheduled_source_by_layer[layer]
                        old_index = logical - old_first
                        if (old_facts.layer_names != src_facts.layer_names
                                or old_facts.block_size_tokens != src_facts.block_size_tokens
                                or not 0 <= old_index < len(old_events) or old_facts.null_mask[old_index]
                                or not 0 <= index < len(src_events)
                                or old_facts.block_ids[old_index] != src_facts.block_ids[index]
                                or old_events[old_index] != src_events[index]):
                            raise ValueError("V4 target source allocation changed during its actual transfer")
                        if (not 0 <= index < len(src_events) or src_facts.null_mask[index]
                                or src_facts.ref_counts[index] < 1):
                            raise ValueError("V4 target wire refers to unowned source pages")
                        src_key = source, src_facts.block_ids[index]
                        if src_key not in self._v4_native_page_sources:
                            raise ValueError("V4 target bytes have no completed source page witness")
                        previous = self._v4_native_page_sources[src_key]
                        if (previous["allocation_event"] != src_events[index]
                                or previous["group_index"] != src_facts.group_index
                                or previous["logical_page"] != logical
                                or previous["layer_names"] != src_facts.layer_names
                                or previous["hash_hex"] is not None and previous["hash_hex"] != src_facts.block_hash_hex[index]
                                or component not in previous["coverage"]
                                or not any(a <= lo and b >= hi for a, b in previous["coverage"][component])):
                            raise ValueError("V4 target wire exceeds its genuinely completed source coverage")
                        for source_rank, destination_rank, transfer_id, interval, count in route:
                            coverage = []
                            for a, b, original in previous["source_origins"][component]:
                                a, b = max(a, lo), min(b, hi)
                                if a >= b:
                                    continue
                                ports = tuple(port for port in original[4] if port[0] == (source_rank, layer))
                                if not ports:
                                    continue
                                clipped = self._merge_v4_source_intervals(tuple((max(a, x), min(b, y))
                                    for _, _, _, spans, _ in ports for x, y in spans if max(a, x) < min(b, y)))
                                coverage.extend(clipped)
                                # Deduplicate the shared original witness across
                                # all ranks/layers; do not multiply retained page
                                # metadata by the joint batch's model width.
                                originals[(id(original), a, b)] = original
                            if self._merge_v4_source_intervals(tuple(coverage)) != ((lo, hi),):
                                raise ValueError("V4 target wire lost an actual source rank/layer's original output ports")
                    if required is not None:
                        origins = []
                        source_ranks = {item[0] for item in route}
                        for (_, a, b), original in originals.items():
                            ports = tuple(port for port in original[4]
                                if port[0][0] in source_ranks and port[0][1] in layers)
                            origin_key = id(original)
                            if origin_key not in transport_witnesses:
                                transport = ("completed_pd_target_transport", route, original)
                                digest = hashlib.sha256(repr((route, original[6])).encode()).hexdigest()
                                transport_witnesses[origin_key] = transport, digest
                            transport, digest = transport_witnesses[origin_key]
                            imported = (route[0][2], source, request_id, component, ports,
                                float(completion_time_s), digest, transport)
                            origins.append((a, b, imported))
                        prior = entry["coverage"][component] if component in entry["coverage"] else ()
                        entry["coverage"][component] = self._merge_v4_source_intervals((*prior, required))
                        prior_origins = entry["source_origins"][component] if component in entry["source_origins"] else ()
                        entry["source_origins"][component] = (*prior_origins, *origins)
                        entry["producer_chains"][component] = hashlib.sha256(repr((
                            tuple((a, b, origin[6]) for a, b, origin in entry["source_origins"][component]),
                            route)).encode()).hexdigest()
                if entry["coverage"]:
                    staged[entry_key] = entry
        if imported_layers != set(wire):
            raise ValueError("V4 target destination omits a transferred target layer")
        for layer, (start, end) in wire.items():
            expected = ((start, end),) if start < end else ()
            if self._merge_v4_source_intervals(tuple(received_coverage[layer])) != expected:
                raise ValueError("V4 target destination lacks actually owned pages for its complete wire coverage")
        self._v4_native_source_backends[destination] = destination_backend
        self._v4_native_page_sources.update(staged)
        selections = []
        for first, facts, events in destination_pages:
            for offset, (block_id, null, event) in enumerate(zip(facts.block_ids, facts.null_mask, events, strict=True)):
                if null:
                    continue
                logical = first + offset
                start, end = logical * facts.block_size_tokens, (logical + 1) * facts.block_size_tokens
                for layer in facts.layer_names:
                    if layer in complete_target:
                        lo, hi = max(start, complete_target[layer][0]), min(end, complete_target[layer][1])
                        if lo < hi:
                            selections.append((facts.group_index, logical, block_id, event,
                                facts.block_hash_hex[offset], lo, hi, (layer,)))
        digest = hashlib.sha256(repr((self.model.config_sha256, source, destination,
            request_id, route, tuple((item[:7], item[7]) for item in selections))).encode()).hexdigest()
        prepared = self._v4_native_input_from_selected_pages(destination, request_id, context, digest, tuple(selections))
        inputs = self._source_program_cache.v4_native_cache_inputs
        if key in inputs:
            from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _V4NativeCachePrefixInput
            old = inputs[key]
            tail = f"model.layers.{self.model.num_hidden_layers}.attn.swa_cache"
            if (old.computed_tokens != context or any(layer != tail for _, layer, _, _ in old.owner_pages)):
                raise ValueError("V4 target import cannot replace another live logical cache input")
            actual_pages = {(facts.group_index, first + index): (block_id, events[index])
                for first, facts, events in destination_pages
                for index, block_id in enumerate(facts.block_ids) if not facts.null_mask[index]}
            for _, _, _, pages in old.owner_pages:
                for page in pages:
                    if (page[0], page[1]) not in actual_pages or actual_pages[(page[0], page[1])] != page[2:4]:
                        raise ValueError("V4 target arrival lost its pinned warm tail page ownership")
            prepared = _V4NativeCachePrefixInput(self.model.config_sha256, destination, request_id,
                context, digest, (*prepared.owner_pages, *old.owner_pages),
                fragment_transport_required=(*prepared.fragment_transport_required, *old.fragment_transport_required))
        inputs[key] = prepared
        del self._v4_target_pd_imports[key]
        return len(staged)

    def complete_v4_page_copies(self, backend, events, receipt, *, notified_at_s):
        """Propagate immutable producer witnesses only at all-rank completion."""
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_events import KVCacheAction
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import _native_hbm_page_id
        pool = backend.config.pool_name
        if (pool not in self._v4_native_source_backends or self._v4_native_source_backends[pool] is not backend
                or type(receipt) is not tuple or len(receipt) != len(events) or not events):
            raise ValueError("V4 completed copies require the producing backend and its physical page pairs")
        load = events[0].action is KVCacheAction.LOAD
        source = self._v4_host_page_sources if load else self._v4_native_page_sources
        target = self._v4_native_page_sources if load else self._v4_host_page_sources
        staged = {}
        for event, (gpu, cpu, generation) in zip(events, receipt, strict=True):
            if (event.action not in (KVCacheAction.STORE, KVCacheAction.LOAD) or event.action is not events[0].action
                    or any(type(n) is not int or n < 1 for n in (gpu, cpu, generation))
                    or event.group_index is None
                    or event.hbm_physical_page_ids != (_native_hbm_page_id(event.group_index, gpu),)):
                raise ValueError("V4 copy lost its actual native row or generation")
            key = (pool, cpu if load else gpu)
            if key not in source:
                raise ValueError("V4 copy lacks a completed source page")
            entry = source[key]
            if (entry["group_index"] != event.group_index
                    or entry["logical_page"] * entry["block_tokens"] != event.token_start
                    or event.token_end - event.token_start != entry["block_tokens"]
                    or not load and entry["allocation_event"] != generation):
                raise ValueError("V4 copy source changed its group, position or generation")
            destination = pool, gpu if load else cpu
            if destination in staged:
                raise ValueError("V4 copy repeats a physical destination")
            if load:
                from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import DeclaredNativeInitialPage
                transfer = (cpu, gpu, generation, event.ready_event, notified_at_s)
                origins = {component: tuple((lo, hi,
                    replace(origin, completed_host_load=transfer) if type(origin) is DeclaredNativeInitialPage else origin)
                    for lo, hi, origin in fragments) for component, fragments in entry["source_origins"].items()}
                entry = {**entry, "allocation_event": generation, "source_origins": origins}
            staged[destination] = entry
        target.update(staged)

    def validate_v4_native_prefix_source(self, facts, allocation_events):
        """Require completed source coverage for every actual native hit page."""
        import hashlib
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import V4NativePrefixFacts, V4NativePrefixGroupFacts
        if (type(facts) is not V4NativePrefixFacts or facts.pool_name not in self.deployment.worker_pools
                or type(facts.actual_hit_tokens) is not int
                or not 0 <= facts.actual_hit_tokens <= facts.candidate_hit_tokens < facts.prompt_tokens
                or type(allocation_events) is not tuple or len(allocation_events) != len(facts.groups)):
            raise ValueError("V4 prefix source proof requires its actual native lookup and allocation identities")
        pool = self.deployment.worker_pools[facts.pool_name]
        suffixes = {"swa_window_cache": ".swa_cache", "compressed_kv_cache": "",
            "indexer_k_cache": ".indexer.k_cache", "compressor_state_cache": ".compressor.state_cache",
            "indexer_compressor_state_cache": ".indexer.compressor.state_cache"}
        expected_layers = {f"model.layers.{layer}.attn" + suffixes[kind]
            for layer in range(self.model.num_hidden_layers)
            for kind, _, _ in self.model.dsv4_layer_cache_components(layer)}
        if pool.role == "decode":
            expected_layers.add(f"model.layers.{self.model.num_hidden_layers}.attn.swa_cache")
        actual_layers = set()
        witness = []
        staged = {}
        for group_index, (group, events) in enumerate(zip(facts.groups, allocation_events, strict=True)):
            circular = (("model_type" in vars(self.model) and self.model.model_type == "deepseek_v41")
                and all(name.endswith(".compressor.state_cache") for name in group.layer_names))
            if (type(group) is not V4NativePrefixGroupFacts or group.group_index != group_index
                    or actual_layers.intersection(group.layer_names) or not group.layer_names
                    or type(events) is not tuple or group.block_size_tokens <= 0
                    or not circular and len(group.block_ids) * group.block_size_tokens < facts.actual_hit_tokens
                    or len({len(value) for value in (group.block_ids, group.null_mask, group.block_hash_hex,
                        group.block_hash_num_tokens, group.ref_counts, events)}) != 1):
                raise ValueError("V4 prefix proof lost its complete native group/page geometry")
            actual_layers.update(group.layer_names)
            components = {self._v4_native_cache_component(layer) for layer in group.layer_names}
            for logical, (block_id, is_null, block_hash, hash_tokens, event) in enumerate(zip(
                    group.block_ids, group.null_mask, group.block_hash_hex,
                    group.block_hash_num_tokens, events, strict=True)):
                if is_null:
                    if event != 0 or block_hash is not None or hash_tokens is not None:
                        raise ValueError("native null page cannot supply reusable initialized source state")
                    continue
                end = (logical + 1) * group.block_size_tokens
                start = logical * group.block_size_tokens
                if (type(event) is not int or event < 1 or block_hash is None
                        or not circular and (hash_tokens != end or end > facts.actual_hit_tokens)):
                    raise ValueError("V4 hit page lacks a full native hash and observed allocation identity")
                key = (pool.name, block_id)
                if key not in self._v4_native_page_sources:
                    raise ValueError("V4 native hit has no completed source page producer")
                entry = self._v4_native_page_sources[key]
                if (entry["allocation_event"] != event or entry["group_index"] != group_index
                        or entry["logical_page"] != logical or entry["block_tokens"] != group.block_size_tokens
                        or entry["layer_names"] != group.layer_names
                        or entry["hash_hex"] is not None and entry["hash_hex"] != block_hash):
                    raise ValueError(
                        "V4 native hit reuses a different source page allocation/hash: "
                        f"key={key}, event={event}/{entry['allocation_event']}, group={group_index}/{entry['group_index']}, "
                        f"logical={logical}/{entry['logical_page']}, block={group.block_size_tokens}/{entry['block_tokens']}, "
                        f"layers={group.layer_names}/{entry['layer_names']}, hash={block_hash}/{entry['hash_hex']}")
                for component in components:
                    if (component not in entry["coverage"] or component not in entry["producer_chains"]
                            or component not in entry["source_origins"]
                            or not any(lo <= start and hi >= end for lo, hi in entry["coverage"][component])):
                        raise ValueError("V4 native hash advertises an incompletely source-written page")
                    if self._merge_v4_source_intervals(tuple((lo, hi)
                            for lo, hi, _ in entry["source_origins"][component])) != entry["coverage"][component]:
                        raise ValueError("V4 cached source coverage lost its original producer/port witnesses")
                witness.append((group_index, logical, block_id, event, block_hash,
                    tuple((component, entry["producer_chains"][component]) for component in sorted(components))))
                staged[key] = {**entry, "hash_hex": block_hash, "hash_num_tokens": hash_tokens}
        if actual_layers != expected_layers:
            raise ValueError("V4 prefix source proof does not cover its complete target/tail native cache")
        digest = hashlib.sha256(repr((self.model.config_sha256, pool.name, facts.request_id,
            facts.actual_hit_tokens, tuple(witness))).encode()).hexdigest()
        self._v4_native_page_sources.update(staged)
        self._v4_native_prefix_source_proofs[(pool.name, facts.request_id)] = (facts, allocation_events, digest)
        return digest

    def _v4_native_input_from_selected_pages(self, pool_name, request_id, computed_tokens, digest, selections):
        """Project exact selected native regions using their unchanged source ports."""
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _V4NativeCachePrefixInput
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import DeclaredNativeInitialPage
        pool = self.deployment.worker_pools[pool_name]
        by_owner = {}
        for group_index, logical, block_id, event, block_hash, lo, hi, layers in selections:
            entry = self._v4_native_page_sources[(pool_name, block_id)]
            if entry["allocation_event"] != event or entry["group_index"] != group_index or entry["logical_page"] != logical:
                raise ValueError("V4 external input lost its selected actual native page allocation")
            # A component shares one ordered set of sources across many
            # layers and ranks. Route each fragment once, keeping the required
            # owners independent of which sources actually arrived.
            selected = {}
            for layer in layers:
                component = self._v4_native_cache_component(layer)
                if component not in selected:
                    selected[component] = {}
                for rank in self._v4_native_owner_ranks(pool, layer):
                    selected[component][rank, layer] = [], []
            for component, owners in selected.items():
                suffix, ratio, _ = component
                frequency = ratio if suffix in ((), ("indexer", "k_cache")) else 1
                for a, b, origin in entry["source_origins"][component]:
                    if type(origin) is DeclaredNativeInitialPage:
                        owner = origin.rank, origin.layer_name
                        if owner not in owners:
                            continue
                        start, end = max(lo, a), min(hi, b)
                        if start < end:
                            fragments, fragment_requirements = owners[owner]
                            fragments.append(origin if (start, end) == (origin.token_start, origin.token_end)
                                else replace(origin, token_start=start, token_end=end))
                            fragment_requirements.append(False)
                        continue
                    if type(origin) is not tuple or len(origin) not in (7, 8):
                        raise ValueError("V4 external input has an unknown completed source origin")
                    transport = origin[7] if len(origin) == 8 else None
                    for owner, writer, port, spans, old_delta in origin[4]:
                        if transport is not None:
                            if transport[0] != "completed_pd_target_transport":
                                raise ValueError("V4 external input has an unknown transport origin")
                            mapped = tuple(dst for src, dst, _, _, _ in transport[1] if src == owner[0])
                            if len(mapped) != 1:
                                raise ValueError("V4 external target input lost its physical source-to-destination mapping")
                            owner = mapped[0], owner[1]
                        if owner not in owners:
                            continue
                        fragments, fragment_requirements = owners[owner]
                        for old_start, old_end in spans:
                            start, end = max(lo, a, old_start), min(hi, b, old_end)
                            if start < end:
                                fragment = (start, end, origin[0], origin[1], origin[2], writer, port,
                                    origin[5], origin[6], old_delta)
                                fragments.append(fragment if transport is None else (*fragment, transport))
                                fragment_requirements.append(transport is not None)
                for owner, (fragments, fragment_requirements) in owners.items():
                    if self._merge_v4_source_intervals(tuple((f.token_start,f.token_end)
                            if type(f) is DeclaredNativeInitialPage else (f[0],f[1]) for f in fragments)) != ((lo, hi),):
                        raise ValueError("V4 external native input lacks a selected rank/layer's complete original ports")
                    if owner not in by_owner:
                        by_owner[owner] = frequency, [], []
                    elif by_owner[owner][0] != frequency:
                        raise ValueError("V4 external native input changed its cache record frequency")
                    by_owner[owner][1].append((group_index, logical, block_id, event, block_hash, lo, hi, tuple(fragments)))
                    by_owner[owner][2].append(tuple(fragment_requirements))
        ordered = tuple(sorted(by_owner.items()))
        return _V4NativeCachePrefixInput(self.model.config_sha256, pool_name, request_id,
            computed_tokens, digest, tuple((rank, layer, frequency, tuple(pages))
                for (rank, layer), (frequency, pages, _) in ordered),
            fragment_transport_required=tuple(tuple(masks) for _, (_, _, masks) in ordered))

    def _v4_initial_prefix_input(self, facts, digest, selections):
        """Share a single immutable declaration across matching native admissions."""
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import DeclaredNativeInitialPage
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _V4NativeCachePrefixInput

        pool = self.deployment.worker_pools[facts.pool_name]
        # The native lookup, proof and admission credential are per request.
        # Keep the actual source tuples, not just physical block numbers:
        # a write can change an origin without reallocating its page.
        sources = []
        for group, logical, block, event, *_ in selections:
            entry = self._v4_native_page_sources[pool.name, block]
            if (entry["allocation_event"], entry["group_index"], entry["logical_page"]) != (event, group, logical):
                raise ValueError("V4 external input lost its selected actual native page allocation")
            sources.append(tuple(entry["source_origins"].items()))
        key = self.model.config_sha256, pool.name, pool.ranks, selections, tuple(sources)
        cached = self._v4_initial_projection
        if cached is not None and cached[0] == key:
            return _V4NativeCachePrefixInput(self.model.config_sha256, pool.name, facts.request_id,
                facts.actual_hit_tokens, digest, cached[1], fragment_transport_required=cached[2])
        result = self._v4_native_input_from_selected_pages(pool.name, facts.request_id,
            facts.actual_hit_tokens, digest, selections)
        if all(type(origin) is DeclaredNativeInitialPage
                for page in sources for _, origins in page for _, _, origin in origins):
            self._v4_initial_projection = key, result.owner_pages, result.fragment_transport_required
        return result

    def adopt_v4_admitted_prefix_input(self, facts, *, backend, admission_credential):
        """Prepare a logical cache input only after matching native P admission.

        The source program consumes this run-owned object; callers cannot
        supply arbitrary initialized buffers or rename an old writer/port.
        The actual pool backend must provide its one-shot successful native
        admission receipt; a lookup/source proof alone never authorizes this.
        """
        key = (facts.pool_name, facts.request_id)
        prepared = self._source_program_cache.v4_native_cache_inputs
        if (facts.pool_name not in self._v4_native_source_backends
                or self._v4_native_source_backends[facts.pool_name] is not backend):
            raise ValueError("V4 prefix source pages belong to a different/unbound native backend")
        if backend._v4_admitted_prefix_credential(facts) is not admission_credential:
            raise ValueError("V4 prefix requires its successful native admission credential")
        if key in prepared:
            raise ValueError("V4 native admission credential cannot be consumed twice")
        if key not in self._v4_native_prefix_source_proofs:
            raise ValueError("V4 native admission has no completed source prefix proof")
        verified, events, digest = self._v4_native_prefix_source_proofs[key]
        role = self.deployment.worker_pools[facts.pool_name].role
        colocated = role == "colocated" and self._v4_declared_initial_colocated
        if verified != facts or role not in ("colocated" if colocated else "prefill",):
            raise ValueError("V4 native admission differs from its verified source cache prefix")
        if facts.actual_hit_tokens == 0:
            backend._consume_v4_admitted_prefix_credential(facts, admission_credential)
            del self._v4_native_prefix_source_proofs[key]
            return None
        selections = []
        for group in facts.groups:
            for logical, (block_id, is_null) in enumerate(zip(group.block_ids, group.null_mask, strict=True)):
                if not is_null:
                    lo, hi = logical * group.block_size_tokens, (logical + 1) * group.block_size_tokens
                    selections.append((group.group_index, logical, block_id, events[group.group_index][logical],
                        group.block_hash_hex[logical], lo, hi, group.layer_names))
        if colocated and self._v4_initial_native_arenas and not _BYPASS_REUSE.get():
            result = self._v4_initial_prefix_input(facts, digest, tuple(selections))
        else:
            result = self._v4_native_input_from_selected_pages(facts.pool_name, facts.request_id,
                facts.actual_hit_tokens, digest, tuple(selections))
        backend._consume_v4_admitted_prefix_credential(facts, admission_credential)
        prepared[key] = result
        self._v4_adopted_prefix_facts[key] = facts
        del self._v4_native_prefix_source_proofs[key]
        return result

    def adopt_v4_reserved_prefix_tail_input(self, facts, *, backend):
        """Keep only genuinely source-written D tail rows still needed at handoff."""
        from astermind.engine.compute.uni3sim.src.serving.workload.model_config import dsv4_retained_window_start
        key = facts.pool_name, facts.request_id
        if (facts.pool_name not in self._v4_native_source_backends
                or self._v4_native_source_backends[facts.pool_name] is not backend
                or self.deployment.worker_pools[facts.pool_name].role != "decode"
                or key not in self._v4_native_prefix_source_proofs):
            raise ValueError("V4 warm tail requires this run's completed D source proof and native arena")
        verified, events, digest = self._v4_native_prefix_source_proofs[key]
        if verified != facts or facts.actual_hit_tokens <= 0:
            raise ValueError("V4 warm tail differs from its real positive native prefix source proof")
        owned = backend._v4_reserved_prefix_source(facts)
        by_group = {group.group_index: (first, group, actual_events) for first, group, actual_events in owned}
        start = dsv4_retained_window_start(facts.prompt_tokens, self.model.window_size, 64)
        end = facts.actual_hit_tokens
        tail = f"model.layers.{self.model.num_hidden_layers}.attn.swa_cache"
        selections = []
        for group in facts.groups:
            if tail not in group.layer_names:
                continue
            first, actual, actual_events = by_group[group.group_index]
            for logical, (block_id, null) in enumerate(zip(group.block_ids, group.null_mask, strict=True)):
                lo, hi = max(start, logical * group.block_size_tokens), min(end, (logical + 1) * group.block_size_tokens)
                if lo >= hi:
                    continue
                index = logical - first
                if (null or not 0 <= index < len(actual_events) or actual.null_mask[index]
                        or actual.block_ids[index] != block_id or actual_events[index] != events[group.group_index][logical]):
                    raise ValueError("V4 warm tail lacks its actually pinned source-written prefix rows")
                selections.append((group.group_index, logical, block_id, actual_events[index],
                    group.block_hash_hex[logical], lo, hi, (tail,)))
        expected = ((start, end),) if start < end else ()
        if self._merge_v4_source_intervals(tuple((row[5], row[6]) for row in selections)) != expected:
            raise ValueError("V4 warm tail native reservation omits required retained prefix history")
        prepared = (self._v4_native_input_from_selected_pages(facts.pool_name, facts.request_id,
            facts.prompt_tokens, digest, tuple(selections)) if selections else None)
        if key in self._source_program_cache.v4_native_cache_inputs:
            raise ValueError("V4 warm tail reservation source cannot be adopted twice")
        backend._consume_v4_reserved_prefix_source(facts)
        if prepared is not None:
            self._source_program_cache.v4_native_cache_inputs[key] = prepared
        self._v4_adopted_prefix_facts[key] = facts
        del self._v4_native_prefix_source_proofs[key]
        return prepared

    def ack_v4_nextn_source_completion(self, schedule, *, completion_time_s):
        """Retire source state only after native publication succeeded."""
        self.pending_v4_nextn_bootstrap_completions(schedule, completion_time_s=completion_time_s)
        pool = self.deployment.worker_pools[schedule.pool_name]
        sources = self._source_program_cache.v4_nextn_sources
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _PDHiddenReceiveBinding
        receives = self._source_program_cache.v4_nextn_pd_receives
        release_keys = tuple((pool.name, request_id)
            for request_id in self._v4_nextn_source_completions[schedule.step_id][1])
        if len(set(release_keys)) != len(release_keys):
            raise ValueError("PD hidden consumer cannot release a receive lease twice")
        for key in release_keys:
            if (key not in receives or type(receives[key]) is not _PDHiddenReceiveBinding
                    or receives[key].phase != "consuming" or receives[key].pool_name != key[0]
                    or receives[key].request_id != key[1]
                    or receives[key].model_sha256 != self.model.config_sha256
                    or receives[key].consumer_step_id != schedule.step_id):
                raise ValueError("PD hidden receive storage cannot release before its real consumer completes")
        terminal_capture_keys = tuple((pool.name, request_id) for request_id in schedule.finished_request_ids
            if pool.role == "prefill" and (pool.name, request_id) in self._v4_nextn_p_capture_admissions
            and self._v4_nextn_p_capture_admissions[(pool.name, request_id)] is False)
        if pool.name in sources:
            _, current = sources[pool.name]
            if current.mtp_target_step.step_id != schedule.step_id:
                raise ValueError("V4 ACK source revision disagrees with its completed schedule")
            from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import (
                retire_deepseek_v4_source_epoch,
            )
            self._v4_last_completed_epoch_by_pool[pool.name] = (
                retire_deepseek_v4_source_epoch(current, schedule.step_id,
                    completion_time_s=completion_time_s))
            if release_keys:
                lease_ids = tuple(receives[key].lease_id for key in release_keys)
                for trace in current.traces:
                    trace.retire_completed_pd_receive_inputs(lease_ids)
        if (pool.role != "prefill" and pool.parallel_plan.config.data_parallel_size == 1 and pool.name in sources
                and set(schedule.finished_request_ids) == {request.request_id for request in schedule.requests}
                and sources[pool.name][1].mtp_target_step.step_id == schedule.step_id):
            del sources[pool.name]
        for key in release_keys:
            del receives[key]
        for key in terminal_capture_keys:
            del self._v4_nextn_p_capture_admissions[key]
        del self._v4_nextn_source_completions[schedule.step_id]
        del self._v4_nextn_cache_write_records[schedule.step_id]
        if schedule.step_id in self._v4_native_bound_source_steps:
            del self._v4_native_bound_source_steps[schedule.step_id]
        for request in schedule.requests:
            key = (pool.name, request.request_id)
            if key in self._source_program_cache.v4_native_cache_inputs:
                del self._source_program_cache.v4_native_cache_inputs[key]
                del self._v4_adopted_prefix_facts[key]

    @metadata_collection_scope()
    @observe_step
    def execute_step(
        self,
        schedule: ScheduleStep,
        *,
        kv_cache_events: tuple[KVCacheEvent, ...] = (),
        origin_time_s: float = 0.0,
        device_floor_s: float = 0.0,
        shared_resource_calendar: ExecutionResourceCalendar | None = None,
        runtime_prepare_events: Mapping[
            tuple[str, int, str, int], tuple[RuntimePrepareEvent, ...]] | None = None,
        embedding_token_ids: tuple[int, ...] | None = None,
        model_source_inputs: object | None = None,
        source_launch_inputs: Mapping[str, object] | None = None,
        require_timeline_details: bool = False,
        timeline_origin_provider: Callable[[], tuple[float, float]] | None = None,
        worker_request_state=None,
    ) -> ServingExecutionComponents:
        if self.runtime_inputs is None:
            raise ValueError("schedule execution requires explicit RuntimeInputs; use the actual traced-source builder")
        if self._step_request_bound is not None and len(schedule.requests) > self._step_request_bound:
            raise ValueError("scheduled batch exceeds the declared request bound")
        if schedule.pool_name in self._glm_single_ingress_pools and len(schedule.requests) > 1:
            raise ValueError("scheduled batch exceeds the declared ingress request bound")
        pending_v4_bootstrap_ids = ()
        if self.runtime_inputs.v4_nextn_num_speculative_tokens:
            pending = self._source_program_cache.v4_nextn_pd_windows
            for request in schedule.requests:
                key = (schedule.pool_name, request.request_id)
                if key in pending:
                    device_floor_s = max(device_floor_s, pending[key][1])
                    pending_v4_bootstrap_ids += (request.request_id,)
        if worker_request_state is not None:
            from astermind.engine.compute.uni3sim.src.serving.host_timing import WorkerRequestState
            if not isinstance(worker_request_state, WorkerRequestState):
                raise TypeError("step worker state requires typed source counts")
            if worker_request_state.cached_requests + worker_request_state.admitted_requests != len(schedule.requests):
                raise ValueError("step worker state must cover its exact scheduled requests")
        if timeline_origin_provider is not None:
            if not callable(timeline_origin_provider):
                raise TypeError("timeline origin provider must be callable")
            if (isinstance(origin_time_s, bool) or isinstance(device_floor_s, bool)
                    or origin_time_s != 0.0 or device_floor_s != 0.0
                    or shared_resource_calendar is not None or schedule.is_transfer_only):
                raise ValueError("deferred timeline origins require an independent compute step")
        # A receipt belongs only to a successfully completed current step.
        self._recorded_source_program_bound = False
        if not schedule.is_transfer_only and self.runtime_inputs.dense_source_input_policy is not None:
            pool = self.deployment.worker_pools[schedule.pool_name]
            parallel = pool.parallel_plan.config
            if (self.runtime_inputs.dense_source_input_policy != "declared_zero_tp2"
                    or self.deployment.mode != "colocated" or len(self.deployment.worker_pools) != 1
                    or pool.hardware_id != "nvidia_h200" or parallel.tensor_parallel_size != 2
                    or not parallel.is_rank_local or parallel.pipeline_parallel_size != 1
                    or self.model.model_type not in ("qwen3", "llama", "qwen3_moe")
                    or self.model.compute_dtype != self.model.weight_dtype or self.model.compute_dtype != "bf16"
                    or self.model_source_inputs_by_step is not None
                    or self.runtime_inputs.model_source_inputs is not None):
                raise ValueError("declared zero inputs require the ordinary H200 BF16 TP2 source without competing frames")
            # Preserve explicit backend frames and known IDs. Only absent
            # content receives the selected synthetic approximation.
            if model_source_inputs is None:
                if embedding_token_ids is None:
                    embedding_token_ids = (self.runtime_inputs.embedding_token_ids
                        if self.runtime_inputs.embedding_token_ids is not None else (0,) * schedule.token_count)
                shape = self.runtime_inputs.graph_execution.resolve_step(schedule)
                if shape.runtime_mode != "NONE":
                    full = shape.runtime_mode == "FULL"
                    max_requests, max_model_len = self.runtime_inputs.dense_source_capture_limits
                    source_id = "declared-synthetic-canonical-lengths-zero-ids-and-tail-v2"
                    model_source_inputs = VLLMDenseGraphInputs(tuple(request.request_id for request in schedule.requests),
                        "declared_synthetic", source_id, (0,) * shape.padding_tokens,
                        max_requests if full else None, max_model_len if full else None,
                        source_id if full else None, scheduled_token_ids=embedding_token_ids)
        if schedule.is_transfer_only:
            if source_launch_inputs is not None:
                raise ValueError("transfer-only steps cannot bind compute source launches")
            if embedding_token_ids is not None or model_source_inputs is not None:
                raise ValueError("transfer-only steps cannot bind model inputs")
            return self.execute_workload(
                self.operator_program.source.bind_transfers(schedule, self.runtime_inputs.source, kv_cache_events),
                origin_time_s=origin_time_s,
                shared_resource_calendar=shared_resource_calendar,
                runtime_graph_mode="NONE",
                require_timeline_details=True)
        # Reset before validation so failures never expose a preceding bind.
        # Token ownership is per scheduled step, unlike the run's immutable
        # execution/source settings. Never retain a preceding step's IDs.
        if self.model_source_inputs_by_step is not None:
            if model_source_inputs is not None:
                raise ValueError("model-source frames require one owner, not both backend transport and execution mapping")
            if schedule.step_id not in self.model_source_inputs_by_step:
                raise ValueError("scheduled step is absent from explicitly bound model-source inputs")
            model_source_inputs = self.model_source_inputs_by_step[schedule.step_id]
        if self.runtime_inputs.vllm_model_runner == "v2":
            if embedding_token_ids is None:
                embedding_token_ids = self.runtime_inputs.embedding_token_ids
            if model_source_inputs is None:
                model_source_inputs = self.runtime_inputs.model_source_inputs
            if (isinstance(model_source_inputs, VLLMDenseGraphInputs)
                    and model_source_inputs.request_ids != tuple(r.request_id for r in schedule.requests)):
                # A caller can supply an already prepared worker frame. Compare
                # its IDs to Scheduler-order backend IDs on their original axis.
                worker_requests = vllm_v2_worker_requests(schedule.requests)
                if model_source_inputs.request_ids != tuple(r.request_id for r in worker_requests):
                    raise ValueError("V2 frame must declare Scheduler or worker request order")
                model_source_inputs = model_source_inputs.in_request_order(schedule.requests)
        if isinstance(model_source_inputs, VLLMDenseGraphInputs) and model_source_inputs.scheduled_token_ids is not None:
            declared_ids = model_source_inputs.scheduled_token_ids
            if (self.runtime_inputs.symbolic_forward_source != "cuda_eager_inplace"
                    or self.runtime_inputs.model_execution_version != "vllm_0_30_0"
                    or model_source_inputs.request_ids != tuple(request.request_id for request in schedule.requests)
                    or len(declared_ids) != schedule.token_count
                    or any(token >= self.model.vocab_size for token in declared_ids)):
                raise ValueError("scheduled source IDs must match the current versioned target request order, rows and vocabulary")
            if embedding_token_ids is not None and embedding_token_ids != declared_ids:
                raise ValueError("scheduled source IDs conflict with known backend input IDs")
            embedding_token_ids = declared_ids
            if not self.runtime_inputs.graph_execution.enabled:
                if (model_source_inputs.retained_padding_token_ids
                        or model_source_inputs.fa3_full_capture_id is not None):
                    raise ValueError("eager source IDs cannot silently consume captured padding or capture identity")
                model_source_inputs = None
        framed_mtp = (self.runtime_inputs.mtp_draft_sampling_source == "vllm_0_30_legacy_full_logits_greedy"
            or (self.runtime_inputs.mtp_draft_sampling_source == "vllm_0_27_1_eager_full_logits_greedy"
                and isinstance(self.runtime_inputs.model_source_inputs, V32PaddedMTPInputs)))
        pd_prefill_target_only = (framed_mtp and not self.runtime_inputs.glm_pd_draft_kv
            and self.deployment.mode == "pd_disagg"
            and self.deployment.worker_pools[schedule.pool_name].role == "prefill"
            and self.runtime_inputs.symbolic_forward_source in (
                "vllm_0_30_v32_bf16_sync_explicit_allreduce", "vllm_0_30_v32_fp8_sync_explicit_allreduce")
            and all(r.mtp_proposer_mode == "disabled" and r.mtp_proposed_tokens == 0
                and r.mtp_verified_tokens == 0 and r.mtp_proposer_tokens == 0 for r in schedule.requests))
        # GPUModelRunner._input_fits_in_drafter is a step-wide guard in
        # vLLM 0.30. At the context boundary a whole GLM batch can have
        # neither pending proposals to verify nor a new drafter pass.
        at_draft_limit = (framed_mtp and self.deployment.mode in ("colocated", "pd_disagg")
            and (self.deployment.worker_pools[schedule.pool_name].role in ("decode", "colocated")
                 or self.runtime_inputs.glm_pd_draft_kv)
            and self.runtime_inputs.symbolic_forward_source in (
                "vllm_0_30_v32_bf16_sync_explicit_allreduce", "vllm_0_30_v32_fp8_sync_explicit_allreduce")
            and model_source_inputs is None and embedding_token_ids is not None
            and self.runtime_inputs.glm_draft_exceeds_context(schedule.requests)
            and all(r.raw_model_output_tokens in (0, 1)
                and r.mtp_proposer_mode == r.mtp_acceptance_source_kind == r.mtp_acceptance_source_id == "disabled"
                and not any((r.mtp_proposed_tokens, r.mtp_verified_tokens, r.mtp_padding_tokens,
                    r.mtp_accepted_tokens, r.mtp_proposer_tokens, r.mtp_next_proposed_tokens))
                for r in schedule.requests))
        target_only = pd_prefill_target_only or at_draft_limit
        if framed_mtp and not target_only:
            if not isinstance(model_source_inputs, V32PaddedMTPInputs) or embedding_token_ids is None:
                raise ValueError("padded MTP execution requires explicit per-step source state and current target token IDs")
            proposer_depths = {request.mtp_proposer_tokens for request in schedule.requests
                if request.mtp_proposer_mode == "padded"}
            verify_only = (proposer_depths == {0}
                and any(request.mtp_verified_tokens for request in schedule.requests)
                and all(request.mtp_next_proposed_tokens == 0 for request in schedule.requests))
            if (model_source_inputs.request_ids != tuple(request.request_id for request in schedule.requests)
                    or len(model_source_inputs.draft_input_token_ids[0]) != schedule.token_count
                    or any(len(ids) != len(schedule.requests) for ids in model_source_inputs.draft_input_token_ids[1:])
                    or (proposer_depths != {len(model_source_inputs.draft_input_token_ids)} and not verify_only)):
                raise ValueError("padded MTP per-step source state disagrees with scheduled requests, padded rows or draft depth")
        step_inputs = {}
        if (self.runtime_inputs.v4_nextn_num_speculative_tokens
                or self._v4_declared_initial_colocated):
            pool = self.deployment.worker_pools[schedule.pool_name]
            for request in schedule.requests:
                key = (pool.name, request.request_id)
                if (key in self._source_program_cache.v4_native_cache_inputs
                        and max(origin_time_s, device_floor_s)
                            < self._source_program_cache.v4_native_cache_inputs[key].ready_time_s):
                    raise ValueError("V4 native prefix cannot execute before its completed source data is ready")
            if pool.role == "prefill":
                if model_source_inputs is not None or any(request.mtp_proposer_tokens
                        or request.mtp_verified_tokens for request in schedule.requests):
                    raise ValueError("V4 PD prefill requires actual target-only source inputs")
            elif pool.parallel_plan.config.data_parallel_size > 1:
                if (not isinstance(model_source_inputs, V4NextNDPInputs) or embedding_token_ids is None
                        or len(model_source_inputs.source_inputs_by_replica) != pool.parallel_plan.config.data_parallel_size):
                    raise ValueError("V4 ordinary DP MTP requires the native frame of every physical replica")
            elif any(request.mtp_proposer_tokens for request in schedule.requests):
                if not isinstance(model_source_inputs, V32PaddedMTPInputs) or embedding_token_ids is None:
                    raise ValueError("V4 ordinary MTP requires the current native padded frame and target IDs")
                if (model_source_inputs.request_ids != tuple(request.request_id for request in schedule.requests)
                        or len(model_source_inputs.draft_input_token_ids[0]) != schedule.token_count
                        or any(request.mtp_proposer_tokens != len(model_source_inputs.draft_input_token_ids)
                            for request in schedule.requests)):
                    raise ValueError("V4 ordinary MTP frame disagrees with its actual target batch")
        if framed_mtp and not target_only:
            step_inputs.update(symbolic_source_prompt_lengths=None,
                symbolic_source_prompt_lengths_by_request=None)
        if target_only:
            if model_source_inputs is not None:
                raise ValueError("target-only execution cannot consume a drafter frame")
            # The packed target retains its index workspace both at the length
            # guard and on a prefill pool that never instantiates a drafter.
            keep_index_groups = self.runtime_inputs.uses_glm_packed_index_groups()
            step_inputs.update(mtp_draft_sampling_source=None, model_source_inputs=None,
                target_sampling_source="vllm_0_30_plain_greedy_bf16",
                symbolic_source_max_requests=self.runtime_inputs.symbolic_source_max_requests if keep_index_groups else None,
                glm_target_num_speculative_tokens=(0 if pd_prefill_target_only
                    else self.runtime_inputs.glm_target_num_speculative_tokens))
        if embedding_token_ids is not None:
            step_inputs["embedding_token_ids"] = embedding_token_ids
        if model_source_inputs is not None or self.runtime_inputs.model_source_inputs is not None:
            step_inputs["model_source_inputs"] = model_source_inputs
        runtime = self._runtime_by_pool[schedule.pool_name]
        if step_inputs:
            runtime = replace(runtime, **step_inputs)
        next_buffer = None
        pool = self.deployment.worker_pools[schedule.pool_name]
        parallel = pool.parallel_plan.config
        # Only fused vocab lookup needs the previous IDs to determine which
        # shard reads each row. Mask/gather processes the whole physical bucket.
        if (runtime.graph_execution.device_version == "vllm_0_30_0" and runtime.graph_execution.enabled
                and runtime.attention_kv_layout == "paged_varlen"
                and (parallel.context_parallel_size == 1 or is_gqa_dp_expert_layout(parallel))
                and gqa_embedding_source(pool.hardware_id, runtime.model_execution_version,
                                         parallel.tensor_parallel_size) == "vocab_embedding"):
            # Active PCP partitions have their own padding, but an idle
            # participant in shared expert dispatch still reads the V1 buffer.
            from astermind.engine.compute.uni3sim.src.serving.workload.graph_padding import bind_vllm030_worker_buffer
            previous = self._graph_input_buffers[pool.name] if pool.name in self._graph_input_buffers else None
            replicas = parallel.data_parallel_size
            if replicas > 1:
                from astermind.engine.compute.uni3sim.src.serving.workload.graph_padding import bind_vllm030_replica_buffers
                runtime, next_buffer = bind_vllm030_replica_buffers(schedule, runtime, previous, replicas)
            else:
                runtime, next_buffer = bind_vllm030_worker_buffer(schedule, runtime, previous)
        if runtime.symbolic_forward_source == "cuda_eager_inplace" and runtime.target_sampling_source is None:
            raise NotImplementedError("static model-only source cannot execute complete Serving step; an explicit sampler is required")
        if schedule.pool_name in self._source_workspace_capacity_by_pool:
            runtime = replace(runtime, symbolic_workspace_initial_capacity_bytes=
                self._source_workspace_capacity_by_pool[schedule.pool_name])
        elif (runtime.symbolic_forward_source in (
                "vllm_0_30_v32_bf16_sync_explicit_allreduce", "vllm_0_30_v32_fp8_sync_explicit_allreduce")
                and runtime.symbolic_workspace_initial_capacity_bytes is not None
                and len(self.deployment.worker_pools) > 1):
            from astermind.engine.compute.uni3sim.src.serving.workload.traced_glm_mtp import _workspace_entry
            runtime = replace(runtime, symbolic_workspace_initial_capacity_bytes=_workspace_entry(
                self.deployment, schedule.pool_name, runtime.symbolic_workspace_initial_capacity_bytes))
        dspark_progress = self._prepare_dspark_progress(schedule, runtime.model_source_inputs, embedding_token_ids)
        if dspark_progress is not None and timeline_origin_provider is not None:
            raise ValueError("source progress cannot defer its predecessor clock")
        if dspark_progress is not None:
            device_floor_s = max(device_floor_s, dspark_progress[3])
        source_storage, source_graph, source_capture_active = None, None, False
        source_memory_context = None
        source_state_summary = None
        graph_receipt = None
        source_capture_mode = "NONE"
        glm_full_shape = runtime.glm_tp8_decode_capture(schedule) if runtime.uses_glm_tp8_full_decode() else None
        glm_full_nodes = set() if glm_full_shape is not None else None
        compiled_mm = runtime.uses_compiled_mm_out
        captured_mm_nodes = set()
        captured_mm_rows = set()
        source_capture_regions = []
        recorded_source_program_bound = False

        hbm_kv_slots = None
        self._source_program_cache.requires_source_memory = (
            self.trace_memory_accesses or self.memory_backend is not None or self.collect_source_state)
        if self._source_program_cache.hbm_slot_input:
            from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import dense_hbm_kv_slots
            hbm_kv_slots = dense_hbm_kv_slots(schedule)

        parameter_namespaces = {}

        def observe_source(source, graph):
            nonlocal source_storage, source_graph, source_capture_active, source_capture_mode
            nonlocal recorded_source_program_bound, source_memory_context, source_state_summary, graph_receipt
            from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import symbolic_forward_storage_report
            from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import ForwardTrace, recorded_source_graph
            if source_storage is not None:
                raise RuntimeError("symbolic step executed its forward more than once")
            # Only bind() installs a recorded graph on these concrete sources.
            # A cache lookup can still return a program whose bind is rejected;
            # wrappers and freshly executed unbound sources are not receipts.
            recorded_source_program_bound = recorded_source_graph(source) is graph
            source_storage = symbolic_forward_storage_report(source, graph,
                source_profile=runtime.symbolic_forward_source)
            if self.cache_policy is not None:
                traces = (source,) if isinstance(source, ForwardTrace) else source.traces
                for trace in traces:
                    if trace.namespace:
                        parameter_namespaces[trace.rank] = trace.namespace + ":"
            if (runtime.symbolic_forward_source == 'vllm_0_30_v4_dspark'
                    or runtime.v4_nextn_num_speculative_tokens or self._v4_declared_initial_colocated):
                source_storage['scope']='retained_source_history_known_storage_envelope_not_current_step_or_normal_worker_peak'
                source_storage['limitations']=(*source_storage['limitations'],'retained_history_not_a_per_step_activation_measurement')
            source_graph = graph
            if self.collect_source_state:
                from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import source_forward_state_summary
                source_state_summary = source_forward_state_summary(source, graph)
            if self.memory_backend is not None:
                from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.memory_bindings import snapshot_hbm_trace_memory
                memory_step, memory_inputs, memory_slots = (vllm_v2_worker_inputs(schedule, runtime, hbm_kv_slots)
                    if runtime.vllm_model_runner == "v2" else (schedule, runtime, hbm_kv_slots))
                source_memory_context = snapshot_hbm_trace_memory(source, graph,
                    schedule=memory_step, input_ids=memory_inputs.embedding_token_ids,
                    kv_read_slots=None if memory_slots is None else memory_slots[0])
            elif self.trace_memory_accesses or runtime.symbolic_forward_source == "vllm_0_30_v4_dspark":
                # DSpark typed roles require current writer and view evidence at lowering
                # even when the caller did not request detailed memory recording.
                from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.memory_bindings import _snapshot_execution_memory
                if (runtime.symbolic_forward_source == "vllm_0_30_v4_dspark"
                        or runtime.v4_nextn_num_speculative_tokens or self._v4_declared_initial_colocated):
                    # The proposer retains its complete source history. Snapshot
                    # its real writer chronology, then select only this round.
                    # Old producers remain readiness facts, never priced calls.
                    from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.memory_bindings import TraceMemoryContext
                    history = _snapshot_execution_memory(source, source.graph)
                    source_memory_context = TraceMemoryContext(tuple(history._by_node[node.node_id]
                        for node in graph.nodes))
                else:
                    source_memory_context = _snapshot_execution_memory(source, graph)
            if runtime.graph_execution.enabled:
                from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import source_capture_activation_peak
                traces = (source,) if isinstance(source, ForwardTrace) else source.traces
                if self.host_launch_profiles is not None or compiled_mm or glm_full_nodes is not None:
                    source_orders = source.operator_order_by_rank
                for trace in traces:
                    captured_regions = []
                    for capture in trace.source_captures:
                        if glm_full_nodes is not None:
                            if (capture["runtime_mode"], capture["logical_tokens"], capture["model_input_tokens"]) != (
                                    glm_full_shape.runtime_mode, glm_full_shape.logical_tokens, glm_full_shape.model_input_tokens):
                                raise ValueError("GLM TP8 source capture disagrees with its dispatched decode bucket")
                            start = capture["node_start"]
                            glm_full_nodes.update(source_orders[trace.rank][start:start + len(capture["model_node_ids"])])
                        source_capture_active = True
                        if source_capture_mode != "NONE" and source_capture_mode != capture["runtime_mode"]:
                            if not pool.parallel_plan.config.independent_expert_axis:
                                raise RuntimeError("source ranks disagree on capture runtime mode")
                        source_capture_mode = capture["runtime_mode"]
                        if capture["end_event"] is None:
                            raise RuntimeError("source capture lost its actual forward boundary")
                        key = (schedule.pool_name, trace.rank, capture["key"])
                        if capture["source_stage"] is None:
                            named_ports = {**capture["inputs"], "hidden_states": capture["output"]}
                        else:
                            named_ports = {**{"input:" + role: port for role, port in capture["inputs"].items()},
                                **{"output:" + role: port for role, port in capture["outputs"].items()}}
                        ports = {role: {name: value for name, value in port.items() if name != "allocation_id"}
                            for role, port in named_ports.items()}
                        replay = key in self._source_capture_ports
                        if replay and self._source_capture_ports[key] != ports:
                            raise RuntimeError("source capture changed static input/output identity or typed extent")
                        self._source_capture_ports[key] = ports
                        backing_bytes = {}
                        for port in named_ports.values():
                            identity = port["allocation_id"]
                            if identity in backing_bytes and backing_bytes[identity] != port["bytes"]:
                                raise RuntimeError("captured aliases disagree on their backing capacity")
                            backing_bytes[identity] = port["bytes"]
                        if self.host_launch_profiles is not None or compiled_mm:
                            from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import _source_capture_segments
                            start = capture["node_start"]
                            local_nodes = capture["model_node_ids"]
                            canonical_nodes = source_orders[trace.rank][start:start + len(local_nodes)]
                            regions = _source_capture_segments(graph, trace.rank, local_nodes, canonical_nodes,
                                capture["source_segments"], include_pools=self.host_launch_profiles is not None)
                            for index, (segment_pool, segment_nodes) in enumerate(regions):
                                if compiled_mm:
                                    captured_mm_nodes.update(segment_nodes)
                                    captured_mm_rows.add(capture["model_input_tokens"])
                                if self.host_launch_profiles is None:
                                    continue
                                source_capture_regions.append((segment_pool, trace.rank,
                                    f"{capture['key']}:source-segment-{index}", segment_nodes))
                        peak, live = source_capture_activation_peak(trace, capture)
                        captured_regions.append({
                            **capture, "logical_replay": replay, "static_ports": ports,
                            "configured_capture_sizes": runtime.graph_execution.capture_sizes,
                            "configured_capture_sizes_unit": "model_input_token_rows",
                            "static_port_bytes": sum(backing_bytes.values()),
                            "known_capture_activation_peak_bytes": peak,
                            "capture_peak_live_allocation_ids": live,
                            "capture_peak_scope": "source_region_including_eager_regions_not_graph_allocator_pool",
                            "scope": "same_source_forward_not_compiler_pool_reservation_or_GPU_replay"})
                    if len(captured_regions) == 1:
                        source_storage["ranks"][str(trace.rank)]["source_capture"] = captured_regions[0]
                    elif captured_regions:
                        source_storage["ranks"][str(trace.rank)]["source_captures"] = tuple(captured_regions)

            from astermind.engine.compute.uni3sim.src.serving.workload.graph_padding import graph_execution_receipt
            from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import is_qwen3_moe_dp_sp_source_scope
            layout = pool.parallel_plan.config
            workers = self.operator_program.pools[pool.name].ranks
            independent = (layout.independent_expert_axis and layout.data_parallel_size > 1
                and self.model.attention_layout == "standard_gqa")
            glm_dp = (layout.data_parallel_size > 1 and not layout.independent_expert_axis
                and runtime.symbolic_forward_source == "vllm_0_30_v32_fp8_sync_explicit_allreduce"
                and not runtime.glm_target_num_speculative_tokens and runtime.mtp_draft_sampling_source is None)
            gqa_dp = (layout.data_parallel_size > 1 and not independent
                and is_qwen3_moe_dp_sp_source_scope(pool, self.model))
            dp_scope = source.source_scope if glm_dp or gqa_dp else None
            context_rows = (glm_dp and "source_context_query_rows" in dp_scope
                or layout.context_parallel_size > 1 and self.model.attention_layout == "standard_gqa")
            if glm_dp and not context_rows and dp_scope["source_data_parallel_rank_by_worker"] != {
                    rank: worker.coordinates.data for rank, worker in workers.items()}:
                raise RuntimeError("GLM DP dispatch disagrees with compiled data groups")
            eagle_state = None
            if runtime.serving_framework == "sglang":
                from astermind.engine.compute.uni3sim.src.serving.workload.traced_sglang import SGLangEagleChainState
                if isinstance(runtime.model_source_inputs, SGLangEagleChainState):
                    eagle_state = runtime.model_source_inputs
            graph_receipt = graph_execution_receipt(
                runtime.graph_execution, schedule, source_storage["ranks"], dp_scope=dp_scope,
                independent_layouts=workers if independent else None,
                eagle_state=eagle_state, context_layouts=workers if context_rows else None)
            if independent:
                source_capture_mode = graph_receipt["runtime_mode"]

        started = time.perf_counter()
        # The builder receives only a receipt sink. Process the trace outside
        # the forward so no callback captures the physical execution context.
        receipts = []
        workload = self.operator_program.source.bind_step(schedule, kv_cache_events=kv_cache_events,
            runtime_inputs=runtime.source, devices=self._source_devices,
            trace_observer=lambda source, graph: receipts.append((source, graph)),
            hbm_kv_slots=hbm_kv_slots,
            # Run-owned request and proposer histories survive template eviction.
            source_program_cache=self._source_program_cache)
        if len(receipts) != 1:
            raise RuntimeError("symbolic step requires exactly one forward receipt")
        observe_source(*receipts.pop())
        if source_graph is not workload or source_storage is None:
            raise RuntimeError("symbolic step lost the storage facts of its actual forward graph")
        self._phase_wall_time_s["workload_construction"] += (
            time.perf_counter() - started)
        execute_workload = self.execute_workload
        if (self.launch == "observed" and self.model.model_type == "glm_moe_dsa"
                and graph_receipt["runtime_mode"] == "FULL"
                and graph_receipt["logical_tokens_by_replica"] == (4,) * 4
                and graph_receipt["model_input_tokens_by_replica"] == (4,) * 4
                and all(r.phase == "decode" and r.scheduled_tokens == 1 for r in schedule.requests)):
            # Use the validated receipt. Four padded rows with fewer live
            # requests do not match the FlashMLA observation.
            execute_workload = partial(self._execute_workload, observed_decode=True)
        elif glm_full_nodes is not None:
            if not glm_full_nodes or source_capture_mode != "FULL":
                raise ValueError("GLM TP8 FULL requires its captured source decoder")
            execute_workload = partial(self._execute_workload,
                glm_full_capture=(glm_full_shape.model_input_tokens, frozenset(glm_full_nodes)))
        elif compiled_mm:
            if source_capture_active:
                if len(captured_mm_rows) != 1 or source_capture_mode not in ("FULL", "PIECEWISE"):
                    raise ValueError("compiled mm.out source segments disagree on physical graph rows")
                physical_rows, = captured_mm_rows
            else:
                physical_rows = schedule.token_count
            execute_workload = partial(self._execute_workload, compiled_mm_batch=_CompiledMMBatch(
                schedule.pool_name, physical_rows, frozenset(captured_mm_nodes) if source_capture_active else None,
                any(request.input_tokens for request in schedule.requests)
                and any(request.output_tokens for request in schedule.requests)))
        # Synchronous retained V4 steps have no shared clock until completion.
        # Check prefix readiness on the actual schedule above, then accumulate
        # intervals relative to the step as for a cold, isolated device.
        relative_clock = (self._v4_declared_initial_colocated and shared_resource_calendar is None
            and timeline_origin_provider is None and self.host_launch_profiles is None
            and device_floor_s <= origin_time_s)
        components = execute_workload(
            workload,
            origin_time_s=0.0 if relative_clock else origin_time_s,
            device_floor_s=0.0 if relative_clock else device_floor_s,
            shared_resource_calendar=shared_resource_calendar,
            runtime_graph_mode=(source_capture_mode
                if runtime.graph_execution.enabled
                else _runtime_graph_mode(schedule, runtime.graph_execution)),
            runtime_prepare_events=runtime_prepare_events,
            recorded_source_bound=recorded_source_program_bound,
            source_memory_context=source_memory_context,
            parameter_namespaces=parameter_namespaces,
            source_launch_inputs=source_launch_inputs,
            source_capture_regions=(tuple(source_capture_regions)
                if source_capture_active and self.host_launch_profiles is not None else None),
            require_timeline_details=require_timeline_details,
            timeline_origin_provider=timeline_origin_provider,
            worker_request_state=worker_request_state,
        )
        if relative_clock:
            components = replace(components, execution_timeline=replace(
                components.execution_timeline, origin_time_s=origin_time_s))
        if runtime.symbolic_workspace_initial_capacity_bytes is not None:
            # The synchronous source has no surviving external arena aliases
            # at a forward return. Rebind its manager's final capacity on the
            # next trace; keep only scalar state, not an old graph or tensor.
            pool = self.deployment.worker_pools[schedule.pool_name]
            capacities = tuple(source_storage["ranks"][str(rank)]["source_workspace_capacity_bytes"]["worker.workspace"]
                for rank in pool.ranks)
            if any(final < initial for initial, final in zip(
                    runtime.symbolic_workspace_initial_capacity_bytes, capacities, strict=True)):
                raise RuntimeError("source workspace capacity cannot shrink across forward calls")
            self._source_workspace_capacity_by_pool[schedule.pool_name] = capacities
        if next_buffer is not None:
            self._graph_input_buffers[schedule.pool_name] = next_buffer
        result = (components if source_storage is None else
            replace(components, graph_execution=graph_receipt, source_activation_memory={**source_storage,
                **({"host_capture_timing": {"source_runtime_mode": source_capture_mode,
                    "step_host_coverage_mode": components.execution_timeline.runtime_graph_mode,
                    "scope": "source capture regions replay; every uncovered call remains eager; not compiler/provider acceptance"}}
                    if source_capture_active and self.host_launch_profiles is not None else {})}))
        if source_state_summary is not None:
            result = replace(result, source_state_summary=source_state_summary)
        result = self._commit_dspark_progress(dspark_progress, schedule.step_id, result, origin_time_s)
        if (runtime.v4_nextn_num_speculative_tokens
                or self._v4_declared_initial_colocated and not schedule.is_transfer_only):
            if schedule.step_id in self._v4_nextn_source_completions:
                raise ValueError("V4 bootstrap source step cannot complete twice")
            timeline = result.execution_timeline
            receives = self._source_program_cache.v4_nextn_pd_receives
            if len(set(pending_v4_bootstrap_ids)) != len(pending_v4_bootstrap_ids):
                raise ValueError("PD bootstrap execution selected one receive packet twice")
            for request_id in pending_v4_bootstrap_ids:
                key = schedule.pool_name, request_id
                if key not in receives or receives[key].phase != "resident":
                    raise ValueError("PD bootstrap execution lost its actually received packet")
            from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import capture_deepseek_v4_cache_writes
            source = self._source_program_cache.v4_nextn_sources[schedule.pool_name][1]
            writes = capture_deepseek_v4_cache_writes(source, workload)
            duration = model_worker_duration_s(timeline, result.physical_kernel_plan,
                schedule, kv_cache_events, async_dma=True)
            self._v4_nextn_source_completions[schedule.step_id] = (
                schedule, pending_v4_bootstrap_ids, timeline.origin_time_s + duration)
            self._v4_nextn_cache_write_records[schedule.step_id] = writes
            for request_id in pending_v4_bootstrap_ids:
                key = schedule.pool_name, request_id
                receives[key] = replace(receives[key], phase="consuming", consumer_step_id=schedule.step_id)
        self._recorded_source_program_bound = recorded_source_program_bound
        return result

    @metadata_collection_scope()
    def execute_source_workload(self, source_builder, *, retire_source=None,
            shared_resource_calendar: ExecutionResourceCalendar | None = None,
            require_timeline_details: bool = False) -> ServingExecutionComponents:
        """Construct a real source graph under the common run-local executor.

        The factory returns its actual graph and placement; dynamic source
        inputs are consumed afresh. No runtime/provider identity is inferred.
        """
        if not callable(source_builder):
            raise TypeError("traced-source execution requires a callable source builder")
        if not self._traced_device_source:
            raise ValueError("source builder execution requires the explicit actual-source factory")
        if retire_source is not None and not callable(retire_source):
            raise TypeError("source retirement must be an explicit callable")
        started = time.perf_counter()
        built = source_builder()
        primary_error = None
        try:
            if (type(built) is not tuple or len(built) != 2
                    or not isinstance(built[0], StepOperatorGraph) or not isinstance(built[1], DeploymentPlan)):
                raise TypeError("source builder must return its StepOperatorGraph and DeploymentPlan")
            workload, deployment = built
            self._phase_wall_time_s["workload_construction"] += time.perf_counter() - started
            return self.execute_workload(workload, shared_resource_calendar=shared_resource_calendar,
                require_timeline_details=require_timeline_details, traced_deployment=deployment)
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            if retire_source is not None:
                try:
                    retire_source()
                except BaseException as cleanup_error:
                    if primary_error is not None:
                        raise primary_error from cleanup_error
                    raise

    def execute_workload(
        self,
        workload: StepOperatorGraph,
        *,
        origin_time_s: float = 0.0,
        device_floor_s: float = 0.0,
        shared_resource_calendar: ExecutionResourceCalendar | None = None,
        runtime_graph_mode: str | None = None,
        runtime_graph_segments: tuple[
            RuntimeGraphSegmentDescriptor, ...
        ] | None = None,
        runtime_prepare_events: Mapping[
            tuple[str, int, str, int], tuple[RuntimePrepareEvent, ...]] | None = None,
        source_capture_regions: tuple | None = None,
        require_timeline_details: bool = False,
        recorded_source_bound: bool = False,
        source_memory_context=None,
        parameter_namespaces=None,
        traced_deployment: DeploymentPlan | None = None,
        source_launch_inputs: Mapping[str, object] | None = None,
        timeline_origin_provider: Callable[[], tuple[float, float]] | None = None,
        worker_request_state=None,
    ) -> ServingExecutionComponents:
        return self._execute_workload(workload, origin_time_s=origin_time_s, device_floor_s=device_floor_s,
            shared_resource_calendar=shared_resource_calendar, runtime_graph_mode=runtime_graph_mode,
            runtime_graph_segments=runtime_graph_segments, runtime_prepare_events=runtime_prepare_events,
            source_capture_regions=source_capture_regions, require_timeline_details=require_timeline_details,
            recorded_source_bound=recorded_source_bound, source_memory_context=source_memory_context,
            parameter_namespaces=parameter_namespaces,
            traced_deployment=traced_deployment, source_launch_inputs=source_launch_inputs,
            timeline_origin_provider=timeline_origin_provider, worker_request_state=worker_request_state)

    @metadata_collection_scope()
    def _execute_workload(
        self,
        workload: StepOperatorGraph,
        *,
        origin_time_s: float = 0.0,
        device_floor_s: float = 0.0,
        shared_resource_calendar: ExecutionResourceCalendar | None = None,
        runtime_graph_mode: str | None = None,
        runtime_graph_segments: tuple[
            RuntimeGraphSegmentDescriptor, ...
        ] | None = None,
        runtime_prepare_events: Mapping[
            tuple[str, int, str, int], tuple[RuntimePrepareEvent, ...]] | None = None,
        source_capture_regions: tuple | None = None,
        require_timeline_details: bool = False,
        recorded_source_bound: bool = False,
        source_memory_context=None,
        parameter_namespaces=None,
        observed_decode: bool = False,
        compiled_mm_batch: _CompiledMMBatch | None = None,
        glm_full_capture: tuple[int, frozenset[str]] | None = None,
        traced_deployment: DeploymentPlan | None = None,
        source_launch_inputs: Mapping[str, object] | None = None,
        timeline_origin_provider: Callable[[], tuple[float, float]] | None = None,
        worker_request_state=None,
    ) -> ServingExecutionComponents:
        if type(recorded_source_bound) is not bool:
            raise TypeError("recorded source binding flag must be boolean")
        if timeline_origin_provider is not None:
            if not callable(timeline_origin_provider):
                raise TypeError("timeline origin provider must be callable")
            if (isinstance(origin_time_s, bool) or isinstance(device_floor_s, bool)
                    or origin_time_s != 0.0 or device_floor_s != 0.0 or shared_resource_calendar is not None):
                raise ValueError("deferred timeline origins cannot override a supplied clock")
        if not isinstance(require_timeline_details, bool):
            raise TypeError("require_timeline_details must be boolean")
        materialize_details = self.materialize_timeline_details or require_timeline_details
        if traced_deployment is not None and (not self._traced_device_source
                or not isinstance(traced_deployment, DeploymentPlan)):
            raise ValueError("placement override requires the explicit actual-source factory")
        deployment = self.deployment if traced_deployment is None else traced_deployment
        if shared_resource_calendar is not None and not isinstance(shared_resource_calendar, ExecutionResourceCalendar):
            raise TypeError("shared resource calendar must be ExecutionResourceCalendar")
        if self._device_resource_order == "earliest_ready":
            if (origin_time_s != 0.0 or device_floor_s != 0.0
                    or self.host_launch_profiles is not None or self.host_runtime_prepare_profiles is not None
                    or self.runtime_prepare_event_builder is not None or runtime_prepare_events is not None
                    or runtime_graph_mode is not None or runtime_graph_segments is not None
                    or source_capture_regions is not None
                    or shared_resource_calendar is not None and shared_resource_calendar.reservations):
                raise ValueError("earliest_ready requires time-zero device-only execution with an empty calendar")
        if not isinstance(workload, StepOperatorGraph):
            raise TypeError(
                "Serving execution workload must be StepOperatorGraph")
        if source_capture_regions is not None and (self.host_launch_profiles is None or runtime_graph_segments is not None
                or runtime_graph_mode not in ("FULL", "PIECEWISE")):
            raise ValueError("source capture Host regions require their own explicit captured-mode Host segment binding")
        started = time.perf_counter()
        # Compression is only an output representation. Lowering checks the
        # actual per-layer physical contracts, routing, ports and recurrence
        # before folding. Expanded plans use the same source binding path.
        # An unrecorded FP32 router exports each cast, raw weight and row
        # sum in the injected-launch artifact. Preserve that call sequence.
        # A recorded body has its own occurrence-to-port mapping.
        explicit_router = (not recorded_source_bound and self.launch == "observed"
            and self.model.num_experts and any(node.kind is OperatorType.VECTOR
                and node.variant == "moe_topk" and node.dtype == "fp32" for node in workload.nodes))
        # Inter-pool handoffs keep their existing expanded occurrence order
        # even in summaries. Sorting folded edges can reorder independent
        # calls such as Q/K norms. The same body is reusable in both outputs.
        explicit_handoff = (bool(deployment.routes) or "_terminal_kv" in workload.__dict__
            or bool(deployment.io_topology) or (deployment.communication is not None and
                any(len(set(pool.node_ids)) > 1 or any(item.link == "infiniband" for item in pool.pipeline_p2p)
                    for pool in deployment.worker_pools.values())))
        # A compiled runtime Norm declaration still has the expanded call
        # order required by explicit source launch inputs.
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _retained_full_owner
        owner = _retained_full_owner(workload)
        explicit_norm = owner is not None and "_runtime_norm_inputs" in vars(owner)
        physical_kernel_plan = lower_operator_graph(
            workload,
            deployment,
            self.hardware_by_id,
            self._lowering_memo,
            launch_strategy=self.launch, model=self.model, runtime_inputs=self.runtime_inputs,
            runtime_graph_mode=runtime_graph_mode, recorded_source_bound=recorded_source_bound,
            glm_full_capture=glm_full_capture, observed_decode=observed_decode,
            compiled_mm_batch=compiled_mm_batch,
            source_launch_inputs=source_launch_inputs,
            source_memory_context=source_memory_context,
            compact_source_layers=(self.cache_policy is None and glm_full_capture is None and source_memory_context is None and self.memory_backend is None
                and source_launch_inputs is None and not materialize_details
                and self.runtime_inputs is not None and not explicit_router
                and not explicit_handoff and not explicit_norm),
        )
        if glm_full_capture is not None:
            from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import glm_tp8_full_kernel
            model_input_tokens, glm_full_nodes = glm_full_capture
            updates = {}
            for call in physical_kernel_plan.calls:
                captured = glm_full_nodes.intersection(call.source_node_ids)
                if captured:
                    if len(captured) != len(call.source_node_ids):
                        raise ValueError("a physical call crosses the GLM CUDA graph boundary")
                    updates[call.call_id] = glm_tp8_full_kernel(call.kernel_spec, model_input_tokens)
            if not updates:
                raise ValueError("GLM TP8 FULL source has no physical model calls")
            # Lowering already established the unpadded source launches.
            # Construct a distinct captured plan so its immutable transfer context
            # and its source-bound calls never reuse an eager schedule identity.
            physical_kernel_plan = replace(physical_kernel_plan, calls=tuple(
                replace(call, kernel_spec=updates[call.call_id]) if call.call_id in updates else call
                for call in physical_kernel_plan.calls))
        if source_memory_context is not None and (self.trace_memory_accesses or self.memory_backend is not None):
            from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.memory_bindings import bind_hbm_trace_memory, bind_trace_memory
            binder = bind_trace_memory if self.memory_backend is None else bind_hbm_trace_memory
            physical_kernel_plan = binder(physical_kernel_plan, source_memory_context)
        if hasattr(self.memory_backend, "serving_events") and self.memory_backend.serving_events is not None:
            from astermind.engine.compute.uni3sim.src.serving.schedule.hbframe import bind_hbframe_issue_order
            physical_kernel_plan = bind_hbframe_issue_order(physical_kernel_plan)
        self._phase_wall_time_s["kernel_lowering"] += (
            time.perf_counter() - started)
        started = time.perf_counter()
        predictions = predict_physical_kernel_plan(
            physical_kernel_plan,
            self.hardware_by_id,
            self.compute,
            self._cost_memo,
            **({"residency": (self._device_cache, workload, parameter_namespaces)}
                if self.cache_policy else {}),
            **({"memory_backend": self.memory_backend} if self.memory_backend is not None else {}),
        )
        predictions = self._add_side_stream_fork_node_boundary(
            physical_kernel_plan, predictions)
        if (deployment.communication is not None and self.host_launch_profiles is not None
                and any("io_stream" in price.t_per_resource for price in predictions.values())):
            # The fractional solver consumes actual occurrence IDs for both
            # Host submission and capacity tracking, including Graph replay.
            materialize_details = True
        self._phase_wall_time_s["kernel_cost"] += (
            time.perf_counter() - started)
        started_order = time.perf_counter()
        schedule_plan = physical_kernel_plan
        if self._device_resource_order == "earliest_ready":
            schedule_plan = with_earliest_ready_resource_order(physical_kernel_plan, predictions)
        order_wall_s = time.perf_counter() - started_order
        self._resource_order_wall_time_s += order_wall_s
        self._phase_wall_time_s["timeline_construction"] += order_wall_s
        normalized_runtime_prepare_events = None
        runtime_prepare_events_token = None
        if self.runtime_prepare_event_builder is not None:
            if runtime_prepare_events is not None:
                raise ValueError(
                    "explicit runtime prepare events conflict with context builder")
            if runtime_graph_mode is None:
                raise ValueError(
                    "runtime prepare builder requires an explicit runtime Graph mode")
            # Source occurrence rules are authored against the eager program;
            # the execution timeline discards events on occurrences captured
            # by a runtime Graph segment and charges the eager remainder.
            state_mechanisms = ()
            if self.host_runtime_prepare_profiles is not None:
                hardware_ids = {call.kernel_spec.hardware_id for call in physical_kernel_plan.calls}
                if len(hardware_ids) != 1:
                    raise ValueError("runtime prepare builder requires one plan hardware")
                profile = self.host_runtime_prepare_profiles[next(iter(hardware_ids))]
                state_mechanisms = tuple(sorted(name for name, _ in profile.service_time_s_by_mechanism
                    if name in WORKER_REQUEST_STATE_MECHANISMS))
            (
                runtime_prepare_events,
                normalized_runtime_prepare_events,
                runtime_prepare_events_token,
            ) = _cached_runtime_prepare_events(
                self._runtime_prepare_events_cache,
                self.runtime_prepare_event_builder,
                physical_kernel_plan,
                materialize_details,
                worker_request_state,
                state_mechanisms,
            )
        started = time.perf_counter()
        plan_structure_runtime_graph_segments = None
        if self.host_launch_profiles is not None:
            if runtime_graph_mode is None:
                raise ValueError(
                    "Host launch timing requires an explicit runtime Graph mode")
            if runtime_graph_segments is None:
                piecewise_eager_kinds = (
                    self.runtime_inputs.graph_execution
                    .piecewise_eager_operator_types
                )
                plan_hardware_ids = {
                    call.kernel_spec.hardware_id
                    for call in physical_kernel_plan.calls
                }
                if len(plan_hardware_ids) != 1:
                    raise ValueError(
                        "runtime Graph segment production requires one hardware")
                host_profile = self.host_launch_profiles[
                    next(iter(plan_hardware_ids))]
                sync_before_replay = (
                    host_profile.runtime_name == "CANN"
                    and host_profile.framework_name == "torch_npu")
                if source_capture_regions is not None:
                    source_prefix = (_common_id_prefix(physical_kernel_plan)
                        if not materialize_details else None)
                    runtime_graph_segments, runtime_graph_mode = _cached_source_capture_host_segments(
                        self._source_capture_segments_cache, physical_kernel_plan, source_capture_regions,
                        sync_before_replay=sync_before_replay, normalize_prefix=source_prefix)
                    if source_prefix is not None:
                        # The source cache validated every rank, source
                        # boundary and repeated occurrence in its exact
                        # key. Consume its normalized result directly.
                        plan_structure_runtime_graph_segments = runtime_graph_segments, source_prefix
                        runtime_graph_segments = None
                elif materialize_details:
                    runtime_graph_segments = build_runtime_graph_segments(
                        workload,
                        physical_kernel_plan,
                        runtime_graph_mode,
                        piecewise_eager_kinds,
                        sync_before_replay=sync_before_replay,
                    )
                else:
                    # The summary builder works in the plan-structure
                    # identifier space, so take the segments there directly
                    # instead of translating them into plan space and back.
                    segments, prefix = (
                        build_plan_structure_runtime_graph_segments(
                            workload,
                            physical_kernel_plan,
                            runtime_graph_mode,
                            piecewise_eager_kinds,
                            sync_before_replay=sync_before_replay,
                        ))
                    if prefix is None:
                        runtime_graph_segments = segments
                    else:
                        plan_structure_runtime_graph_segments = (
                            segments, prefix)
        if timeline_origin_provider is not None:
            # Workload, launch and prices are independent of the EngineCore
            # clock. A CPU worker may prepare them early, then wait here for
            # the FIFO owner to supply the actual Host start and Device floor.
            wait_started = time.perf_counter()
            origins = timeline_origin_provider()
            started += time.perf_counter() - wait_started
            if type(origins) is not tuple or len(origins) != 2:
                raise TypeError("timeline origin provider must return a Host/Device pair")
            origin_time_s, device_floor_s = origins
        launch_profiles = self.host_launch_profiles
        prepare_profiles = self.host_runtime_prepare_profiles
        if launch_profiles is not None and len(launch_profiles) > 1:
            # SimulationConfig covers the deployment. The timeline consumes
            # exactly the hardware participating in this concrete plan.
            devices = {call.kernel_spec.hardware_id for call in schedule_plan.calls}
            launch_profiles = {hw: launch_profiles[hw] for hw in devices}
            if prepare_profiles is not None:
                prepare_profiles = {hw: prepare_profiles[hw] for hw in devices}
        execution_timeline = build_execution_timeline(
            schedule_plan,
            predictions,
            origin_time_s=origin_time_s,
            device_floor_s=device_floor_s,
            shared_resource_calendar=shared_resource_calendar,
            host_launch_profiles=launch_profiles,
            host_runtime_prepare_profiles=prepare_profiles,
            runtime_prepare_events=runtime_prepare_events,
            runtime_graph_mode=(
                runtime_graph_mode
                if self.host_launch_profiles is not None else None),
            runtime_graph_segments=runtime_graph_segments,
            materialize_timeline_details=materialize_details,
            normalized_runtime_prepare_events=(
                normalized_runtime_prepare_events),
            runtime_prepare_events_token=runtime_prepare_events_token,
            plan_structure_runtime_graph_segments=(
                plan_structure_runtime_graph_segments),
        )
        self._phase_wall_time_s["timeline_construction"] += (
            time.perf_counter() - started)
        if self.compute in ("two_step", "impl_aware_roofline"):
            _record_split_workspace(physical_kernel_plan, self._split_workspace)
        self._executed_workloads += 1
        return ServingExecutionComponents(
            workload,
            physical_kernel_plan,
            predictions,
            execution_timeline,
        )

    def _device_cache(self, device, hardware):
        if device not in self.device_caches:
            from astermind.engine.compute.uni3sim.src.kernel.cache_state import DeviceLRU
            self.device_caches[device] = DeviceLRU(
                int(hardware.l2_replacement_capacity_bytes), self.cache_policy,
                partitions=hardware.l2_partition_count, record_prefix=self._record_cache_prefix)
        return self.device_caches[device]

    def _begin_independent_step(self):
        """Isolate one speculative submission in a parallel execution worker."""
        self._record_cache_prefix = True
        self.device_caches = {}
        self._split_workspace = {}

    def _accept_independent_step(self, caches, workspace):
        """Commit the whole step in order, or leave every device unchanged."""
        updated = {}
        for key, state in caches.items():
            previous = self.device_caches[key] if key in self.device_caches else None
            current = state.after(previous)
            if current is None:
                return False
            updated[key] = current
        self.device_caches.update(updated)
        for device, size in workspace.items():
            if device not in self._split_workspace or self._split_workspace[device] < size:
                self._split_workspace[device] = size
        return True

    def cache_stats(self) -> dict[str, object]:
        return {
            "step_reuse": self._step_reuse.snapshot(),
            "kernel_lowering": self._memo_stats(self._lowering_memo),
            "kernel_cost": self._memo_stats(self._cost_memo),
            **({"split_k_largest_buffer_bytes": dict(self._split_workspace)} if self._split_workspace else {}),
            **({"device_l2": {f"{pool}/{rank}": dict(policy=cache.policy, pools=cache.groups,
                initial_state="cold", tracked_read_hits_bytes=cache.hit_bytes,
                tracked_read_misses_bytes=cache.miss_bytes,
                dense_raster_l2_read_bytes=cache.raster_l2_reads,
                dense_raster_dram_read_bytes=cache.raster_dram_reads,
                cross_partition_bytes=cache.cross_bytes if cache.groups > 1 else None,
                scope="whole tensor reuse between dense calls, aggregate pressure for other paths")
                for (pool, rank), cache in self.device_caches.items()}} if self.device_caches else {}),
        }

    def performance_stats(self) -> dict[str, object]:
        result = {
            "executed_workloads": self._executed_workloads,
            "phase_wall_time_s": dict(self._phase_wall_time_s),
            "parallel_worker_count": 0,
            "parallel_step_count": 0,
            "parallel_execution_wall_time_s": 0.0,
            "parallel_worker_aggregate_phase_s": {
                name: 0.0 for name in self._phase_wall_time_s
            },
        }
        if self._traced_device_source:
            result["resource_ordering_wall_time_s"] = self._resource_order_wall_time_s
            if self._lowering_memo is not None:
                result["compiled_source_lowering"] = {
                    "physical_class_hits": self._lowering_memo.module_contract_hits,
                    "physical_class_misses": self._lowering_memo.module_contract_misses,
                    "call_recipe_hits": self._lowering_memo.call_template_hits,
                    "call_recipe_misses": self._lowering_memo.call_template_misses,
                    "layer_template_hits": self._lowering_memo.layer_template_hits,
                    "layer_template_misses": self._lowering_memo.layer_template_misses}
        return result

    @staticmethod
    def _memo_stats(memo: object) -> dict[str, int]:
        result = {
            "entries": memo.entry_count,
            "hits": memo.hit_count,
            "misses": memo.miss_count,
        }
        if hasattr(memo, "layer_template_hits"):
            result.update(
                layer_template_hits=memo.layer_template_hits,
                layer_template_misses=memo.layer_template_misses,
            )
        return result
