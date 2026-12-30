"""Composition root for no-GPU serving simulation."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import InitVar, KW_ONLY, asdict, dataclass, field, replace
from functools import cached_property, partial
import math
import multiprocessing
from multiprocessing.pool import ThreadPool
import os
import sys
import time
from typing import Callable, Mapping, Optional, Tuple

from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import memory_prediction_source_scope
from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE, StepReuse, _Step
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import (
    worker_role_operator_group,
    worker_role_phase,
)
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import (
    DeploymentPlan,
    pd_kv_transfer_rank_pairs,
)
from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import (
    is_validated_standalone_af_ep2_scope,
)
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.operator_program import CompiledOperatorProgram, compile_operator_program
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.execution_timeline import (
    call_reserved_resource_ids,
    experiment_cache_scope,
    ExecutionResourceCalendar,
    ExecutionTimeline,
)
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.kv_offload_completion import (
    build_kv_cache_transfer_completions,
)
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_events import KVCacheAction, KVCacheEvent
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_lifecycle_replay import KVLifecycleReplay
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_tier_manager import (
    KVCacheTierManager,
    KVCachePhysicalTransferCompletion,
    KVCacheTransferCompletion,
)
from astermind.engine.compute.uni3sim.src.serving.metrics.serving_metrics import ServingMetrics, compute_serving_metrics
from astermind.engine.compute.uni3sim.src.serving.execution import (
    ServingExecutionContext, bind_model_source_input_frames, metadata_collection_scope,
    _reset_forked_metadata_collection, check_serving_options,
)
from astermind.engine.compute.uni3sim.src.serving.request_gen.request_stream import (
    RequestSpec,
    RequestStream,
    request_stream_sha256,
)
from astermind.engine.compute.uni3sim.src.serving.request_gen.closed_loop import ClosedLoopClients, WarmupClients
from astermind.engine.compute.uni3sim.src.serving.schedule.backend_protocol import (
    BackendConfig,
    SchedulerBackend,
    TailBatchSchedulerBackend,
    backend_config_sha256,
    backend_phase,
    resolve_private_prefix,
    scheduler_effective_prefix_hit_tokens,
)
from astermind.engine.compute.uni3sim.src.serving.schedule.multi_pool_engine import (
    HandoffDispatch,
    HandoffTransfer,
    LeastQueuedTokensRouter,
    run_multi_pool_schedule,
)
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import BackendStep, ScheduledRequest
from astermind.engine.compute.uni3sim.src.serving.schedule.single_pool_engine import run_single_pool_schedule
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_trace import (
    ScheduleTrace,
    ScheduleTraceEntry,
    TransferTraceEntry,
)
from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import is_v4_ordinary_nextn_pd_source_scope, is_v4_declared_initial_colocated_source_scope
from astermind.engine.compute.uni3sim.src.serving.workload.kv_transfer_workload import build_pd_kv_transfer_workload, validate_pd_kv_layout, build_pd_v4_nextn_hidden_transfer_workload
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import is_non_mtp_async_terminal_placeholder
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
    ModelConfig,
    is_validated_qwen3_moe_ep2_model_scope,
)
from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import (
    KIMI_HYBRID_FORWARD_SOURCES, KIMI_K31_PRO_FORWARD_SOURCE, RuntimeInputs, V32PaddedMTPInputs,
)
from astermind.engine.compute.uni3sim.src.serving.workload.graph_padding import VLLMDenseGraphInputs
from astermind.engine.compute.uni3sim.src.serving.workload.step_operator_graph import StepOperatorGraph
from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import SourceActivationMemoryAccumulator
from astermind.engine.compute.uni3sim.src.serving.host_timing import (
    HostLaunchProfile,
    HostRequestPathProfile,
    HostRuntimePrepareProfile,
    RuntimePrepareEvent,
    validate_serving_timing_mode,
)


_METADATA_COLLECTION_WINDOW_STEPS = 128
H200_A3B_NON_GRAPH_DELAY_MS = 55.25
H200_A3B_GRAPH_LIMIT = 512


@contextmanager
def _streaming_metadata_scope(retain_full_steps):
    """Release transient execution and callback frames before scanning cycles."""
    if retain_full_steps or _BYPASS_REUSE.get():
        yield
    else:
        with metadata_collection_scope():
            yield


class _StreamingCollectionWindow(ExitStack):
    """Defer transient graph scans through a bounded batch of streaming callbacks."""

    def __init__(self, config, *, memory_backend=None):
        super().__init__()
        self.steps = 0
        self.declarations = False
        self.transient_source = (config.step_retention == "streaming_aggregate"
            and not config.trace_memory_accesses and not config.collect_source_state and memory_backend is None)
        self.transient_summary = self.transient_source and not config.record_execution_timeline

    def begin_declarations(self):
        """Include the live source tables in the first bounded streaming batch."""
        self.enter_context(metadata_collection_scope())
        self.declarations = True

    def observe(self, schedule, *, bound_decode, bound_source, completed_steps, lifecycle,
                native_stream=False):
        # A bound mixed or prefill step can release its temporary graph
        # after the streaming callback. Native KV keeps the submission and
        # transfer receipts. Leave replay and external consumers unchanged.
        transient = self.transient_summary and lifecycle is None and completed_steps > 0
        native = (type(lifecycle) is _BoundKVLifecycle and lifecycle._native_backend is not None
            and lifecycle.native_copy_consumer is None)
        if self.transient_source and bound_source and (completed_steps > 0 or self.declarations):
            transient = lifecycle is None or native
        # After the first completion a synchronous host connector can
        # keep its receipts without retaining a cold step's graph. A
        # source miss therefore need not force a scan of every live pool.
        host_stream = native_stream and self.transient_source and completed_steps > 0 and native
        if schedule.is_transfer_only:
            # A native copy can continue an active batch. It keeps its own
            # receipts, executes in full and counts towards the same limit.
            eligible = self.steps > 0 and completed_steps > 0 and native and (self.declarations or host_stream)
        else:
            eligible = bound_decode or transient or host_stream
        eligible = eligible and not _BYPASS_REUSE.get()
        if eligible:
            if not self.steps and not self.declarations:
                self.enter_context(metadata_collection_scope())
            self.steps += 1
        if not eligible or self.steps >= _METADATA_COLLECTION_WINDOW_STEPS:
            self.finish_batch()

    def finish_batch(self):
        """Let the parent resume collection before workers inherit its pending scans."""
        self.close()
        self.steps = 0
        self.declarations = False


def _validate_observation_backend(backend, timing_mode):
    from astermind.engine.compute.uni3sim.src.serving.backend.sglang import SGLangBackend
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend

    if isinstance(backend, VLLMBackend):
        return
    if isinstance(backend, SGLangBackend) and timing_mode == "device_only":
        return
    raise NotImplementedError("finite observations require a native CPU Scheduler with compatible timing")


@contextmanager
def _managed_backend(backend, *, censored_observation=False):
    """Close one backend without replacing a primary simulation failure."""

    if censored_observation:
        from astermind.engine.compute.uni3sim.src.serving.backend.sglang import SGLangBackend
        # The in-process RadixCache bridge owns no worker RPC. Its enclosing
        # SDK lifetime destroys the Scheduler and distributed state on exit.
        censored_observation = not isinstance(backend, SGLangBackend)
    try:
        yield backend
    except BaseException as primary_error:
        primary_traceback = primary_error.__traceback__
        try:
            if censored_observation:
                backend.abort_observation()
            else:
                backend.close()
        except BaseException:
            # Raising the primary error while handling the close failure keeps
            # both tracebacks, with the simulation failure as the final error.
            raise primary_error.with_traceback(primary_traceback)
        raise
    else:
        if censored_observation:
            backend.abort_observation()
        else:
            backend.close()
from astermind.engine.compute.uni3sim.src.serving.workload.step_operator_graph import OperatorType


def _expert_invocations(workload):
    """Collect logical MoE IDs once, even when several ranks execute them."""
    invocation_ids = set()
    for node in workload.nodes:
        if node.kind is not OperatorType.FUSED_MOE:
            continue
        if "routing_provenance" not in node.attributes:
            raise ValueError(
                f"FUSED_MOE node {node.node_id!r} lacks routing provenance")
        provenance = node.attributes["routing_provenance"]
        if not isinstance(provenance, Mapping):
            raise TypeError(
                "FUSED_MOE routing provenance must be a mapping")
        if "moe_invocation_id" not in provenance:
            raise ValueError(
                "FUSED_MOE routing provenance lacks moe_invocation_id")
        invocation_id = provenance["moe_invocation_id"]
        if not isinstance(invocation_id, str) or not invocation_id:
            raise ValueError(
                "FUSED_MOE routing invocation ID must be non-empty")
        invocation_ids.add(invocation_id)
    return invocation_ids


def _replayed_invocations(runtime_inputs, workload):
    if runtime_inputs.expert_routing.source_kind == "replay_observation":
        return tuple(sorted(_expert_invocations(workload)))
    return ()


def host_request_path_profile(
    config: "SimulationConfig",
) -> HostRequestPathProfile | None:
    """Resolve the single Host front end that admits this deployment's requests.

    A client request enters exactly one Host process tree, so the per-request
    admission and delivery costs belong to one profile.  A deployment that
    spans distinct Hosts has no single front end and is therefore out of this
    mechanism's domain.
    """

    profiles = config.host_request_path_profiles
    if profiles is None:
        return None
    distinct = {profile.hardware_id: profile for profile in profiles.values()}
    if len(distinct) != 1:
        raise NotImplementedError(
            "the per-request Host request path needs one ingress Host; this "
            f"deployment spans {sorted(distinct)}")
    return next(iter(distinct.values()))


def _first_token_delivery_s(config: "SimulationConfig"):
    """Host cost of putting one produced token on the client connection.

    Returned as a callable of the number of outputs the producing step
    carries, because the runtime walks the delivery path once per output of
    that step rather than once per step.

    ``host_request_path_profiles`` is a schema-declared optional field whose
    two states are both validated in :meth:`SimulationConfig.__post_init__`:
    when present it must cover the deployment hardware exactly, and
    ``device_only`` rejects it outright.  Absent therefore means one specific,
    checked thing -- this run models no Host request path, which is the
    engine-visible boundary the device-only and launch-only timing modes are
    defined at, and the domain a hardware without a published profile falls
    back to.  Zero is that boundary's exact value, not a stand-in for a
    missing measurement: a profile that exists always charges a positive,
    measured service time.
    """

    profile = host_request_path_profile(config)
    if profile is None:
        return 0.0
    return profile.first_token_delivery_service_time_s


def scheduler_visible_requests(
    requests: RequestStream,
    profile: HostRequestPathProfile | None,
) -> RequestStream:
    """Delay Scheduler visibility by the measured per-request Host admission cost.

    The canonical arrival stream keeps the client submission times that the
    latency metrics are measured against; only the copy handed to the Scheduler
    carries the Host admission delay, which is what the real runtime does by
    reaching ``Scheduler.add_request`` after the entrypoint, tokenizer, input
    processor and IPC hop have run.
    """

    if not isinstance(requests, RequestStream):
        raise TypeError("Scheduler visibility requires a RequestStream")
    if profile is None:
        return requests
    return RequestStream(
        replace(
            request,
            arrival_time_s=(
                request.arrival_time_s
                + profile.admission_service_time_s(request.input_tokens)),
        )
        for request in requests
    )


def _open_loop_requests(config: "SimulationConfig"):
    """Close issue before charging admission, even when the first request is late."""
    requests = config.issued_requests()
    return scheduler_visible_requests(requests, host_request_path_profile(config)) if requests else ()


def validate_case_timing(mode, deployment, requests):
    """Report known timeline gaps before starting any Scheduler.

    A P-only completion never needs a transport. For a real KV handoff the
    legacy bilateral service model lacks the no-Host counterfactual calendar.
    Explicit communication models bind both clocks to the same physical ports.
    """
    validate_serving_timing_mode(mode)
    if (mode != "device_only" and deployment.communication is None
            and any(r.output_tokens > 1 for r in requests)):
        for route in deployment.routes:
            if (route.payload == "kv" and route.link == "infiniband"
                    and route.backend == "communication_roofline"):
                raise NotImplementedError(
                    f"timing.mode={mode} cannot price bilateral InfiniBand KV transfer "
                    f"{route.source_pool} -> {route.destination_pool}: the shared bandwidth "
                    "calendar requires device_only timing")


def _closed_loop_clients(
        config: "SimulationConfig") -> ClosedLoopClients | None:
    """Build the closed-loop arrival process for one configured run."""

    if config.closed_loop_client_count is None:
        return None
    profile = host_request_path_profile(config)
    if profile is None:
        arrival_transform = None
    else:
        def arrival_transform(request):
            return replace(
                request,
                arrival_time_s=(
                    request.arrival_time_s
                    + profile.admission_service_time_s(request.input_tokens)))
    clients = config.closed_loop_controller
    if clients is None:
        clients = ClosedLoopClients(config.requests, config.closed_loop_client_count,
            successor_policy=config.closed_loop_successor_policy)
    if config.observation_drain or arrival_transform is not None:
        clients.bind_ingress(issue_end_time_s=config.observation_end_time_s if config.observation_drain else None,
                             arrival_transform=arrival_transform)
    return clients


def _execution_request_bound(config: "SimulationConfig", backends) -> int | None:
    """Restrict branch preparation, never the scheduler or runner capacity."""
    count = config.closed_loop_client_count
    controller = config.closed_loop_controller
    # These clients issue at most one request per outstanding slot. Warmup
    # drains before measurement. Subclasses can fan out on completion.
    if (type(count) is not int or _BYPASS_REUSE.get()
            or controller is not None and type(controller) not in (ClosedLoopClients, WarmupClients)):
        return config.step_request_bound
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend, _NativeVLLMControlPlane
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLMSchedulerProcess, VLLM030SchedulerProcess
    # Native synchronous completion retires the old request before admission
    # of its successor. Other backends may still schedule a finished row.
    if all(type(backend) is VLLMBackend and backend.config.scheduler_pipeline_depth == 1
           and type(backend._control_plane) in (_NativeVLLMControlPlane, VLLMSchedulerProcess, VLLM030SchedulerProcess)
           for backend in backends):
        return count
    return config.step_request_bound


def _canonical_request_stream(config):
    """The driver can only issue the supplied rows, with changed arrival times."""
    controller = config.closed_loop_controller
    return (type(config.requests) is RequestStream and (controller is None or (
        type(controller) is ClosedLoopClients and controller._arrival_transform is None
        and controller._canonical is config.requests.requests)))


def _ordinary_admission(config, backends):
    if (config.observation_end_time_s is not None or config.timing_mode != "device_only"
            or config.runtime_prepare_event_builder is not None):
        return False

    # Instance overrides can interpose callbacks even on the native types.
    def overridden(owner):
        fields = vars(owner)
        return any(key in fields and callable(method) for cls in type(owner).__mro__
                   for key, method in vars(cls).items())

    clients = config.closed_loop_controller
    if clients is not None and overridden(clients):
        return False
    return not any(overridden(backend) or overridden(backend._control_plane) for backend in backends)


def _v3_query_tokens(config, backends):
    """Bound fresh prefill work and transferred decode without changing scheduling."""
    if (config.model.model_type != "deepseek_v3" or config.deployment.mode not in ("pd_disagg", "colocated")
            or _BYPASS_REUSE.get() or not _canonical_request_stream(config)
            or config.model_source_inputs_by_step is not None or config.runtime_inputs.model_source_inputs is not None):
        return {}
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
    for backend in backends:
        if (type(backend) is not VLLMBackend or backend._accepted_request_ids
                or type(backend._control_plane) is not VLLM030SchedulerProcess
                or backend._control_plane.backend_config != backend.config):
            return {}
    if not _ordinary_admission(config, backends) or any(
            type(row) is not RequestSpec or type(row.input_tokens) is not int or type(row.output_tokens) is not int
            or row.prefix_hit_tokens or row.prefix_hbm_ratio is not None or row.private_prefix is not None
            or row.prompt_token_ids is not None for row in config.requests):
        return {}
    # A transfer and a waiting destination both belong to an outstanding
    # client. Its next request arrives only after the synchronous terminal
    # update frees the old pages. No connector can retain retired blocks.
    outstanding = _execution_request_bound(config, backends)
    queries = {}
    for backend in backends:
        worker, pool = backend._control_plane, backend.config
        if not worker._v3_query_control():
            return {}
        limit = worker.scheduler_config.max_model_len
        budget = pool.max_batched_tokens
        if pool.role == "prefill":
            # Full chunks run alone. The final chunk also consumes the
            # entire budget and retires at the first sample.
            if 1 < budget < limit and all(budget <= row.input_tokens < limit
                    and row.input_tokens % budget == 0 for row in config.requests):
                queries[pool.pool_name] = budget
            continue
        block = pool.kv_block_size_tokens
        pages = (limit + block - 1) // block
        if (outstanding is None or outstanding * pages >= pool.num_kv_blocks
                or any(row.input_tokens + max(1, row.output_tokens) > limit for row in config.requests)):
            continue  # One null page, no preemption or replay.
        if pool.role == "decode":
            # The transferred prompt and first sample leave one pending token.
            queries[pool.pool_name] = 1
        elif pool.role == "colocated" and budget > 1 and all(
                row.input_tokens >= budget for row in config.requests):
            # A fresh prompt takes the whole remaining budget. It can
            # follow running requests but cannot precede another prompt.
            queries[pool.pool_name] = budget
    return queries


def _glm_draft_fits_pools(config: "SimulationConfig", backends) -> frozenset[str]:
    """Prove the synchronous runner has room for every request's next proposal."""
    runtime = config.runtime_inputs
    if (config.model.model_type != "glm_moe_dsa" or _BYPASS_REUSE.get()
            or runtime.mtp_draft_sampling_source != "vllm_0_30_legacy_full_logits_greedy"
            or config.model_source_inputs_by_step is not None or runtime.model_source_inputs is not None
            or not _canonical_request_stream(config)):
        return frozenset()
    # Before completion at least one output slot remains. Verification can
    # schedule K extra rows, including padded anchors, and the runner needs
    # another K slots after that. Recomputing a prefix does not extend it.
    boundary = 0
    for row in config.requests:
        if type(row) is not RequestSpec or type(row.input_tokens) is not int or type(row.output_tokens) is not int:
            return frozenset()
        boundary = max(boundary, row.input_tokens + max(1, row.output_tokens) - 1)
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
    depth = runtime.glm_target_num_speculative_tokens
    fits = set()
    for backend in backends:
        # A request admitted outside this stream can also reach a downstream
        # decode pool. In that case the bound is unsafe for the entire run.
        if type(backend) is not VLLMBackend or backend._accepted_request_ids:
            return frozenset()
        if backend.config.scheduler_pipeline_depth != 1:
            continue
        worker = backend._control_plane
        if type(worker) is not VLLM030SchedulerProcess:
            continue
        scheduler = worker.scheduler_config
        if (scheduler.emit_glm_mtp_source_inputs and not scheduler.async_scheduling
                and scheduler.mtp_num_speculative_tokens == depth
                and boundary + 2 * depth <= worker.glm_draft_context_limit):
            fits.add(backend.config.pool_name)
    return frozenset(fits)


def _glm_bounded_query_pools(config, backends, draft_pools):
    """Restrict eager controls only for a bounded, native request stream."""
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
    if not draft_pools or any(row.prefix_hit_tokens or row.private_prefix is not None for row in config.requests):
        return frozenset()
    bounded = set()
    for backend in backends:
        if type(backend) is not VLLMBackend or type(backend._control_plane) is not VLLM030SchedulerProcess:
            return frozenset()
        pool = backend.config
        if pool.pool_name not in draft_pools:
            continue
        if pool.role != "colocated" and not config.runtime_inputs.glm_pd_draft_kv:
            continue
        worker = backend._control_plane
        if not worker.glm_aligned_queries or worker.backend_config != pool:
            continue
        limit, block = worker.scheduler_config.max_model_len, pool.kv_block_size_tokens
        if pool.role != "decode":
            # First admission only has whole-page prompts and prefix hits.
            # A dedicated P pool always retires on its first sample.
            if any(row.input_tokens >= limit or row.input_tokens % block for row in config.requests):
                continue
        if pool.role != "prefill":
            # Count all requests at maximum extent, even transfers and
            # completed rows still pinned for offload. In the sole full-KV
            # group this rules out preemption and partial prompt replay.
            pages = (limit + block - 1) // block
            if len(config.requests) * pages >= pool.num_kv_blocks:
                continue  # One block is the native null page.
            depth = worker.scheduler_config.mtp_num_speculative_tokens
            # Leave room for K verification rows and the terminal sample.
            # A prompt requesting no outputs still takes a physical sample.
            if any(row.input_tokens + max(1, row.output_tokens) + depth > limit for row in config.requests):
                continue
        bounded.add(pool.pool_name)
    return frozenset(bounded)


def _glm_full_prompt_pools(config, backends, candidates):
    """Prove the first prompt consumes the entire native scheduling budget."""
    if not candidates or any(row.prefix_hbm_ratio is not None for row in config.requests):
        return frozenset()
    return frozenset(name for name in candidates
        if backends[name].config.role in ("prefill", "colocated")
        and all(row.input_tokens >= backends[name].config.max_batched_tokens for row in config.requests)
        and backends[name]._control_plane._glm_full_prompt_control())


def _glm_single_ingress_pools(config, ingress, bounded_queries, request_bound):
    """Bound ordinary, synchronously routed input batches, including refills.

    Before each admission at most request_bound - 1 other requests exist.
    Every waiting or running prompt reserves positive work in the router
    until its last input chunk. A colocated decode keeps one token reserved
    until completion. With all ingress pools eligible, the least-loaded
    choice must therefore be idle. Downstream transfers can still fan in.
    """
    if (request_bound is None or not 1 < request_bound <= len(ingress)
            or not bounded_queries.issuperset(ingress)
            or not _canonical_request_stream(config)
            or any(row.prefix_hbm_ratio is not None for row in config.requests)):
        return frozenset()
    return frozenset(ingress)


@dataclass(frozen=True)
class SimulationConfig:
    model: ModelConfig
    deployment: DeploymentPlan
    requests: RequestStream
    launch: str
    compute: str
    runtime_inputs: RuntimeInputs
    _: KW_ONLY
    # Independent operators retain their internal tile reuse. Device L2 replay is opt-in.
    cache_policy: str | None = None
    trace_memory_accesses: bool = False
    step_retention: str = "full"
    execution_workers: int = 0
    timing_mode: str = "device_only"
    host_launch_profiles: Mapping[str, HostLaunchProfile] | None = None
    host_runtime_prepare_profiles: Mapping[
        str, HostRuntimePrepareProfile] | None = None
    host_request_path_profiles: Mapping[
        str, HostRequestPathProfile] | None = None
    runtime_prepare_event_builder: Callable[
        [object], Mapping[
            tuple[str, int, str, int], tuple[RuntimePrepareEvent, ...]
        ]
    ] | None = None
    closed_loop_client_count: int | None = None
    closed_loop_controller: ClosedLoopClients | None = field(default=None, kw_only=True)
    model_source_inputs_by_step: Mapping[str, V32PaddedMTPInputs | VLLMDenseGraphInputs | None] | None = None
    collect_source_state: bool = False
    record_execution_timeline: bool = False
    vllm_executor_backend: str | None = None
    closed_loop_successor_policy: str = "per_client"
    observation_end_time_s: float | None = None
    observation_drain: bool = field(default=False, kw_only=True)

    @property
    def step_request_bound(self) -> int | None:
        """Static bound for branch selection only, never a runner buffer size.

        A finite stream cannot contribute more distinct requests than it
        contains. External controllers can generate additional requests.
        """
        if self.closed_loop_controller is not None:
            return None
        return len(self.requests)

    def issued_requests(self) -> RequestStream | tuple[()]:
        """Client issue times, independent of Host visibility and native admission."""
        if self.closed_loop_controller is not None:
            if self.observation_end_time_s is None:
                return self.closed_loop_controller.effective_request_stream()
            issued = tuple(r for r in self.closed_loop_controller.issued_requests()
                           if r.arrival_time_s <= self.observation_end_time_s)
        elif self.closed_loop_client_count is not None:
            raise ValueError("issued requests need the run's closed-loop controller")
        elif self.observation_end_time_s is None:
            return self.requests
        else:
            issued = tuple(r for r in self.requests if r.arrival_time_s <= self.observation_end_time_s)
        return RequestStream(issued) if issued else ()

    initial_host_backup: bool | None = field(default=None, kw_only=True)
    prepared_program: InitVar[CompiledOperatorProgram | None] = None

    @cached_property
    def operator_program(self):
        return compile_operator_program(self.model, self.deployment)

    def __post_init__(self, prepared_program) -> None:
        if prepared_program is not None:
            if (not isinstance(prepared_program, CompiledOperatorProgram) or prepared_program.model is not self.model
                    or prepared_program.deployment is not self.deployment):
                raise ValueError("compiled program disagrees with the model or deployment")
            object.__setattr__(self, "operator_program", prepared_program)
        if self.initial_host_backup is not None and type(self.initial_host_backup) is not bool:
            raise TypeError("initial_host_backup must be a boolean")
        if type(self.observation_drain) is not bool or self.observation_drain and self.observation_end_time_s is None:
            raise ValueError("observation_drain requires a boolean and a deadline when enabled")
        if type(self.trace_memory_accesses) is not bool:
            raise TypeError("trace_memory_accesses must be boolean")
        if not isinstance(self.model, ModelConfig):
            raise TypeError("SimulationConfig model must be ModelConfig")
        if not isinstance(self.deployment, DeploymentPlan):
            raise TypeError("SimulationConfig deployment must be DeploymentPlan")
        if not isinstance(self.requests, RequestStream):
            raise TypeError("SimulationConfig requests must be RequestStream")
        if self.observation_end_time_s is not None:
            value = self.observation_end_time_s
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("observation end must be finite and positive")
            if self.step_retention != "streaming_aggregate":
                raise NotImplementedError("finite observations require streaming retention")
        if self.closed_loop_controller is not None:
            if not isinstance(self.closed_loop_controller, ClosedLoopClients) or self.closed_loop_client_count is None:
                raise ValueError("explicit closed-loop controller requires a declared client population")
            if self.closed_loop_controller.client_count != self.closed_loop_client_count:
                raise ValueError("closed-loop controller population disagrees with configuration")
            if self.observation_drain and self.closed_loop_controller.requires_observation_end:
                raise ValueError("recycling clients own their drain and observation boundary")
            if (self.closed_loop_controller.requires_observation_end
                    and self.observation_end_time_s is None):
                raise ValueError("recycling clients require an explicit simulation-time cutoff")
        if self.closed_loop_successor_policy not in ("per_client", "next_request"):
            raise ValueError("closed-loop successor policy must be per_client or next_request")
        if self.closed_loop_client_count is None and self.closed_loop_successor_policy != "per_client":
            raise ValueError("closed-loop successor policy requires a client count")
        if self.closed_loop_client_count is not None:
            if (isinstance(self.closed_loop_client_count, bool)
                    or not isinstance(self.closed_loop_client_count, int)
                    or self.closed_loop_client_count < 1):
                raise ValueError(
                    "closed-loop client count must be a positive integer")
        if not isinstance(self.runtime_inputs, RuntimeInputs):
            raise TypeError(
                "SimulationConfig runtime_inputs must be RuntimeInputs")
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import bind_ordinary_forward_source
        from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.lower_operator_graph import bind_operator_references
        bound = bind_ordinary_forward_source(self.model, self.deployment.source, self.runtime_inputs)
        object.__setattr__(self, "runtime_inputs", bind_operator_references(
            bound, self.model, self.deployment, launch_strategy=self.launch))
        prompt_lengths = self.runtime_inputs.symbolic_source_prompt_lengths_by_request
        if prompt_lengths is not None:
            expected = {request.request_id: request.input_tokens
                for request in self.requests}
            if dict(prompt_lengths) != expected:
                raise ValueError("source prompt lengths by request must exactly match the request stream")
        object.__setattr__(self, "model_source_inputs_by_step",
            bind_model_source_input_frames(self.runtime_inputs, self.model_source_inputs_by_step))
        self.runtime_inputs.expert_routing.assert_request_stream_sha256(
            request_stream_sha256(self.requests))
        if self.launch not in ("observed", "heuristic"):
            raise ValueError(f"unknown launch: {self.launch!r}")
        if self.cache_policy is not None and (self.cache_policy not in ("A", "B0", "B", "C", "D")
                or self.compute not in ("two_step", "impl_aware_roofline")):
            raise ValueError("invalid cache policy for method")
        if self.compute not in (
                "two_step", "impl_aware_roofline", "operator_roofline", "roofline_span_floor", "pipeweave"):
            raise ValueError(
                f"unsupported Serving compute model: "
                f"{self.compute!r}")
        if self.step_retention not in ("full", "streaming_aggregate"):
            raise ValueError(
                f"unknown Serving step retention: {self.step_retention!r}")
        if (isinstance(self.execution_workers, bool)
                or not isinstance(self.execution_workers, int)
                or self.execution_workers < 0):
            raise ValueError(
                "Serving execution_workers must be a non-negative integer")
        if type(self.collect_source_state) is not bool:
            raise TypeError("collect_source_state must be boolean")
        if not isinstance(self.record_execution_timeline, bool):
            raise TypeError("record_execution_timeline must be boolean")
        if self.vllm_executor_backend not in (None, "uni", "mp"):
            raise ValueError("vLLM executor backend must be 'uni', 'mp' or absent")
        validate_serving_timing_mode(self.timing_mode)
        hardware_ids = {
            pool.hardware_id for pool in self.deployment.worker_pools.values()
        }
        if self.vllm_executor_backend is not None:
            h200_v030 = (hardware_ids == {"nvidia_h200"}
                and self.runtime_inputs.model_execution_version == "vllm_0_30_0")
            c500_v024 = (hardware_ids == {"metax_c500"}
                and self.runtime_inputs.model_execution_version == "vllm_0_24_0")
            if hardware_ids != {"ascend_910b"} and not (h200_v030 or c500_v024):
                raise ValueError(
                    "explicit vLLM executor backend supports 910B, C500 vLLM0.24, or H200 vLLM0.30")
            if (self.vllm_executor_backend == "uni"
                    and any(len(pool.ranks) != 1
                        for pool in self.deployment.worker_pools.values())):
                raise ValueError("UniProcExecutor requires one rank per worker pool")
        requires_host_profiles = self.timing_mode != "device_only"
        if not requires_host_profiles:
            if (self.host_launch_profiles is not None
                    or self.host_runtime_prepare_profiles is not None
                    or self.host_request_path_profiles is not None
                    or self.runtime_prepare_event_builder is not None):
                raise ValueError(
                    "device_only cannot consume Host timing profiles")
        if requires_host_profiles:
            if (not isinstance(self.host_launch_profiles, Mapping)
                    or set(self.host_launch_profiles) != hardware_ids):
                raise ValueError(
                    "Host timing modes require exactly one profile per "
                    f"deployment hardware: {sorted(hardware_ids)}")
            for hardware_id, profile in self.host_launch_profiles.items():
                if (not isinstance(profile, HostLaunchProfile)
                        or profile.hardware_id != hardware_id):
                    raise ValueError(
                        "Host launch profile mapping disagrees with hardware ID")
        if ((self.host_runtime_prepare_profiles is None)
                != (self.runtime_prepare_event_builder is None)):
            raise ValueError(
                "runtime prepare profiles and event builder must be supplied together")
        if self.host_runtime_prepare_profiles is not None:
            if not requires_host_profiles:
                raise AssertionError("device_only runtime prepare profiles escaped")
            if (not isinstance(self.host_runtime_prepare_profiles, Mapping)
                    or set(self.host_runtime_prepare_profiles) != hardware_ids):
                raise ValueError(
                    "runtime prepare profiles must cover deployment hardware exactly")
            for hardware_id, profile in self.host_runtime_prepare_profiles.items():
                if (not isinstance(profile, HostRuntimePrepareProfile)
                        or profile.hardware_id != hardware_id):
                    raise ValueError(
                        "runtime prepare profile mapping disagrees with hardware ID")
        if self.host_request_path_profiles is not None:
            if not requires_host_profiles:
                raise AssertionError("device_only request path profiles escaped")
            if (not isinstance(self.host_request_path_profiles, Mapping)
                    or set(self.host_request_path_profiles) != hardware_ids):
                raise ValueError(
                    "Host request path profiles must cover deployment "
                    "hardware exactly")
            for hardware_id, profile in self.host_request_path_profiles.items():
                if (not isinstance(profile, HostRequestPathProfile)
                        or profile.hardware_id != hardware_id):
                    raise ValueError(
                        "Host request path profile mapping disagrees with "
                        "hardware ID")


# The former mode was the first positional field after today's keyword-only
# boundary. Include self when checking old positional construction.
SimulationConfig.__init__ = check_serving_options(
    SimulationConfig.__init__, retired_mode_position=1 + len(SimulationConfig.__match_args__))


def validate_standalone_af_ep2_scope(config: SimulationConfig) -> None:
    """Pin the independently exercised standalone AF + EP2 run contract."""

    if not isinstance(config, SimulationConfig):
        raise TypeError(
            "standalone AF+EP2 validation requires SimulationConfig")
    if not is_validated_standalone_af_ep2_scope(
            config.deployment, config.model):
        raise NotImplementedError(
            "standalone AF+EP2 requires the exact two-layer BF16 Qwen3MoE "
            "fixture on one nvidia_a800, Attention ranks 0/1 with TP=2, "
            "FFN ranks 2/3 with TP=EP=2, no KV tier, and bidirectional "
            "NVLink analytical Roofline activation routes")
    if (config.launch != "heuristic"
            or config.compute not in ("two_step", "impl_aware_roofline", "operator_roofline")):
        raise NotImplementedError(
            "standalone AF+EP2 requires heuristic launch and the "
            "two_step, impl_aware_roofline or operator_roofline prediction method")
    if config.runtime_inputs.expert_routing.source_kind != (
            "explicit_assumption"):
        raise NotImplementedError(
            "standalone AF+EP2 requires seeded-assumption expert routing")
    if (config.runtime_inputs.attention_kv_layout != "paged_varlen"
            or config.runtime_inputs.attention_kv_distribution != "uniform"):
        raise NotImplementedError(
            "standalone AF+EP2 requires paged-varlen uniformly distributed "
            "Attention KV")


def _validate_standalone_af_ep2_backend_scope(
    config: SimulationConfig,
    backends: Mapping[str, SchedulerBackend],
) -> None:
    """Bind the AF+EP2 slice to its pinned Scheduler and KV geometry."""

    from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import (
        VLLMSchedulerRuntimeInfo,
    )

    attention_pools = tuple(
        pool for pool in config.deployment.worker_pools.values()
        if worker_role_operator_group(pool.role) == "attention"
        and worker_role_phase(pool.role) == "colocated"
    )
    if len(attention_pools) != 1:
        raise AssertionError(
            "standalone AF+EP2 config validation lost its Attention pool")
    pool = attention_pools[0]
    backend = backends[pool.name]
    virtual = (config.runtime_inputs.symbolic_forward_source == "cuda_eager_inplace"
        and config.runtime_inputs.model_execution_version == "vllm_0_30_0")
    if not isinstance(backend, VLLMBackend):
        raise NotImplementedError(
            "standalone AF+EP2 requires the pinned vLLM Scheduler backend")
    if not backend.has_runtime_info:
        raise ValueError("standalone AF+EP2 requires a native Scheduler/KV capacity receipt")
    runtime = backend.runtime_info
    if virtual:
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
        if (not isinstance(backend._control_plane, VLLM030SchedulerProcess)
                or runtime["version"] != "0.30.0" or runtime["model_executed"] or runtime["weights_loaded"]
                or runtime["gpu_worker_processes_started"] != 0
                or runtime["native_allocation"]["num_kv_blocks"] != backend.config.num_kv_blocks):
            raise ValueError("virtual AF EP2 requires its guarded real CPU0.30 Scheduler and native allocation")
        return
    if not isinstance(runtime, VLLMSchedulerRuntimeInfo):
        raise TypeError(
            "standalone AF+EP2 requires pinned vLLM runtime provenance")
    if runtime.mtp_num_speculative_tokens:
        raise NotImplementedError("standalone AF expert placement does not supply a draft model")


def _validated_glm4_moe_mtp_model_scope(model: ModelConfig) -> bool:
    return (
        model.architecture == "Glm4MoeForCausalLM"
        and model.model_type == "glm4_moe"
        and model.mtp_architecture == "glm4_moe_mtp"
        and model.num_mtp_layers == 1
        and not model.mtp_layer_uses_moe(0)
        and model.num_hidden_layers == 2
        and model.num_experts == 2
        and model.num_experts_per_tok == 1
        and model.num_dense_layers == 1
        and model.num_shared_experts == 1
        and model.routed_scaling_factor == 1.0
        and model.hidden_size == 64
        and model.intermediate_size == 128
        and model.moe_intermediate_size == 64
        and model.num_attention_heads == 1
        and model.num_key_value_heads == 1
        and model.head_dim == 64
        and model.vocab_size == 64
        and model.max_position_embeddings == 128
        and model.attention_layout == "standard_gqa"
        and not model.attention_bias
        and not model.mlp_bias
        and not model.qk_norm
        and not model.tie_word_embeddings
        and model.compute_dtype == "bf16"
        and model.weight_dtype == "bf16"
        and model.weight_group_size == 0
        and model.quantized_weight_targets == ()
        and model.quantized_weight_ignore == ()
        and model.kv_bytes_per_token_per_parallel_rank(1, 1) == 512
    )


def validate_standalone_af_mtp_scope(config: SimulationConfig) -> None:
    """Check the AF execution contract independently of request arrivals and eviction."""
    from astermind.engine.compute.uni3sim.src.serving.deployment.af_disagg import activation_pair

    if not isinstance(config, SimulationConfig):
        raise TypeError("standalone AF MTP validation requires SimulationConfig")
    deployment = config.deployment
    if deployment.mode != "af_disagg" or len(deployment.worker_pools) != 2:
        raise NotImplementedError("standalone AF MTP requires one Attention/FFN pair")
    attention, = (pool for pool in deployment.worker_pools.values()
                  if worker_role_operator_group(pool.role) == "attention")
    pair = activation_pair(deployment, attention.name)
    model = config.model
    if (model.mtp_architecture != "glm4_moe_mtp" or model.num_mtp_layers != 1
            or model.mtp_layer_uses_moe(0)
            or config.runtime_inputs.symbolic_forward_source != "vllm_0_11_glm4_sync"
            or config.runtime_inputs.mtp_draft_sampling_source != "vllm_0_11_eager_full_logits_greedy"):
        raise NotImplementedError("standalone AF MTP requires the GLM4 target and dense padded drafter")
    if any(pool.hardware_id != "nvidia_a800" or len(pool.ranks) != 1 or not pool.parallel_plan.config.is_rank_local
           or pool.parallel_plan.config.enable_expert_parallel for pool in pair.worker_pools.values()):
        raise NotImplementedError("the GLM4 AF drafter requires a single A800 rank per operator group")
    if (config.runtime_inputs.attention_kv_layout != "paged_varlen"
            or config.runtime_inputs.attention_kv_distribution != "uniform"):
        raise NotImplementedError("standalone AF MTP requires uniform paged-varlen KV")
    if (config.launch != "heuristic"
            or config.compute not in ("two_step", "impl_aware_roofline", "operator_roofline")):
        raise NotImplementedError("standalone AF MTP requires heuristic launch and two_step, impl_aware_roofline or operator_roofline")
    if config.runtime_inputs.expert_routing.source_kind != "explicit_assumption":
        raise NotImplementedError("standalone AF MTP requires seeded-assumption expert routing")


def _validate_af_mtp_replay_reads(
    step: BackendStep,
    events: tuple[KVCacheEvent, ...],
    pending_loads: defaultdict[str, set[int]],
) -> None:
    """Every evicted full page is needed on the owner's next attention read."""
    rows = {row.request_id: row for row in step.schedule.requests}
    loads: defaultdict[str, set[int]] = defaultdict(set)
    for event in events:
        if event.request_id not in rows:
            raise ValueError("AF MTP replay transfers require an active Attention owner")
        if event.action is KVCacheAction.LOAD:
            loads[event.request_id].add(event.token_start)
        elif event.action is not KVCacheAction.EVICT:
            raise ValueError("AF MTP replay supports only EVICT and LOAD")
    for request_id in rows:
        if loads[request_id] != pending_loads[request_id]:
            raise ValueError("AF MTP must reload evicted pages before the next Attention read")
        del pending_loads[request_id]
    for event in events:
        if event.action is KVCacheAction.EVICT:
            row = rows[event.request_id]
            committed = row.computed_tokens + row.scheduled_tokens - row.mtp_rejected_tokens
            if event.token_end > committed or event.request_id in step.finished_request_ids:
                raise ValueError("AF MTP replay can evict only committed KV of a continuing request")
            pending_loads[event.request_id].add(event.token_start)


def validate_pd_af_mtp_scope(
    config: SimulationConfig,
    *,
    fixed_accepted_tokens: int = 1,
) -> None:
    """Validate the exact 1P x 1D PD+AF fixed-count MTP slice."""

    if not isinstance(config, SimulationConfig):
        raise TypeError("PD+AF MTP validation requires SimulationConfig")
    if (isinstance(fixed_accepted_tokens, bool)
            or not isinstance(fixed_accepted_tokens, int)):
        raise TypeError("PD+AF MTP fixed acceptance must be an integer")
    if fixed_accepted_tokens not in (0, 1, 2):
        raise NotImplementedError(
            "PD+AF MTP currently supports fixed acceptance zero, one, or two")
    deployment = config.deployment
    expected_pools = {
        "prefill-attention": ("prefill", "attention", (0,)),
        "prefill-ffn": ("prefill", "ffn", (1,)),
        "decode-attention": ("decode", "attention", (2,)),
        "decode-ffn": ("decode", "ffn", (3,)),
    }
    pool_scope = (
        deployment.mode == "pd_af_disagg"
        and set(deployment.worker_pools) == set(expected_pools)
        and all(
            worker_role_phase(deployment.worker_pools[name].role) == phase
            and worker_role_operator_group(
                deployment.worker_pools[name].role) == operator_group
            and deployment.worker_pools[name].hardware_id == "nvidia_a800"
            and deployment.worker_pools[name].ranks == ranks
            for name, (phase, operator_group, ranks)
            in expected_pools.items()
        )
    )
    parallel_scope = all(
        pool.parallel_plan.config.tensor_parallel_size == 1
        and pool.parallel_plan.config.pipeline_parallel_size == 1
        and not pool.parallel_plan.config.enable_expert_parallel
        and pool.parallel_plan.config.is_rank_local
        for pool in deployment.worker_pools.values()
    )
    expected_routes = {
        ("prefill-attention", "prefill-ffn", "activation"):
            "nvlink:prefill-attention--prefill-ffn",
        ("prefill-ffn", "prefill-attention", "activation"):
            "nvlink:prefill-attention--prefill-ffn",
        ("decode-attention", "decode-ffn", "activation"):
            "nvlink:decode-attention--decode-ffn",
        ("decode-ffn", "decode-attention", "activation"):
            "nvlink:decode-attention--decode-ffn",
        ("prefill-attention", "decode-attention", "kv"):
            "nvlink:decode-attention--prefill-attention",
    }
    route_scope = (
        {
            (route.source_pool, route.destination_pool, route.payload)
            for route in deployment.routes
        } == set(expected_routes)
        and len(deployment.routes) == len(expected_routes)
        and all(
            route.algorithm == "send_recv"
            and route.link == "nvlink"
            and route.topology == "point_to_point"
            and route.resource_id == expected_routes[
                (route.source_pool, route.destination_pool, route.payload)]
            for route in deployment.routes
        )
    )
    request_shapes = tuple(
        (
            request.arrival_time_s,
            request.input_tokens,
            request.output_tokens,
            request.prefix_hit_tokens,
        )
        for request in config.requests
    )
    request_scope = (
        request_shapes == ((0.0, 16, 5, 0),)
        or (
            request_shapes == ((0.0, 17, 5, 16),)
            and fixed_accepted_tokens == 1
        )
    )
    if not all((
            _validated_glm4_moe_mtp_model_scope(config.model),
            pool_scope,
            parallel_scope,
            route_scope,
            request_scope,
    )):
        raise NotImplementedError(
            "PD+AF MTP currently requires one 16->5 request without Prefix "
            "or one block-aligned 17->5 request with Prefix=16 and fixed "
            "acceptance one, "
            "one nvidia_a800 P Attention/FFN pair on ranks 0/1, one D pair "
            "on ranks 2/3, BF16 GLM4-MoE with two target layers and one "
            "dense MTP layer, TP=PP=EP=SP=CP=DP=1, and five NVLink "
            "analytical Roofline activation/KV routes")
    if (config.launch != "heuristic"
            or config.compute not in ("two_step", "impl_aware_roofline", "operator_roofline")):
        raise NotImplementedError(
            "PD+AF MTP currently requires heuristic launch and the "
            "two_step, impl_aware_roofline or operator_roofline prediction method")
    if config.runtime_inputs.expert_routing.source_kind != "explicit_assumption":
        raise NotImplementedError(
            "PD+AF MTP currently requires seeded-assumption expert routing")
    if (config.runtime_inputs.attention_kv_layout != "paged_varlen"
            or config.runtime_inputs.attention_kv_distribution != "uniform"):
        raise NotImplementedError(
            "PD+AF MTP currently requires paged_varlen attention with "
            "uniform KV distribution")


def _validate_standalone_af_mtp_step(step: BackendStep, runtime) -> None:
    """Check per-row feedback, including trimmed proposals and recompute resumes."""
    depth = runtime.mtp_num_speculative_tokens
    for request in step.schedule.requests:
        accepted = min(runtime.mtp_fixed_accepted_tokens, request.mtp_verified_tokens)
        if (request.mtp_acceptance_source_kind != "explicit_assumption"
                or request.mtp_acceptance_source_id != runtime.mtp_acceptance_source_id
                or request.mtp_proposer_tokens != depth
                or request.mtp_proposed_tokens > depth
                or request.mtp_next_proposed_tokens not in (0, depth)
                or request.mtp_padding_tokens or request.mtp_accepted_tokens != accepted
                or request.resumed_from_preemption and request.mtp_verified_tokens):
            raise ValueError("standalone AF MTP feedback disagrees with the native fixed-count drafter")


def _validate_pd_af_mtp_step(
    step: BackendStep,
    *,
    fixed_accepted_tokens: int,
) -> None:
    if (step.schedule.preempted_request_ids
            or any(
                request.resumed_from_preemption
                for request in step.schedule.requests)):
        raise NotImplementedError(
            "PD+AF MTP does not support preemption or resume")
    for request in step.schedule.requests:
        if (request.phase != "decode"
                or request.input_tokens != 0
                or request.trace_prefix_hit_tokens != 0
                or request.scheduler_prefix_hit_tokens != 0
                or request.mtp_acceptance_source_kind
                != "explicit_assumption"
                or request.mtp_proposer_tokens != 2
                or request.mtp_next_proposed_tokens not in (0, 2)
                or request.mtp_proposed_tokens not in (0, 2)
                or request.mtp_verified_tokens not in (0, 2)
                or request.mtp_accepted_tokens
                != (
                    fixed_accepted_tokens
                    if request.mtp_verified_tokens else 0
                )):
            raise NotImplementedError(
                "PD+AF MTP decode steps require fresh seeded decode state, "
                "two speculative tokens, and the configured fixed "
                "acceptance")


def _validate_pd_af_mtp_run(
    config: SimulationConfig,
    simulation_steps: Tuple["SimulationStep", ...],
    *,
    fixed_accepted_tokens: int,
) -> None:
    validate_pd_af_mtp_scope(
        config,
        fixed_accepted_tokens=fixed_accepted_tokens,
    )
    prefill_steps = tuple(
        step for step in simulation_steps
        if step.backend_step.schedule.pool_name == "prefill-attention"
    )
    decode_steps = tuple(
        step for step in simulation_steps
        if step.backend_step.schedule.pool_name == "decode-attention"
    )
    if fixed_accepted_tokens == 0:
        expected_emitted_tokens = (1, 1, 1, 1)
        expected_mtp_rounds = (
            (0, 0, 0, 2),
            (2, 2, 0, 2),
            (2, 2, 0, 2),
            (2, 2, 0, 0),
        )
    elif fixed_accepted_tokens == 1:
        expected_emitted_tokens = (1, 2, 1)
        expected_mtp_rounds = (
            (0, 0, 0, 2),
            (2, 2, 1, 2),
            (2, 2, 1, 0),
        )
    elif fixed_accepted_tokens == 2:
        expected_emitted_tokens = (1, 3)
        expected_mtp_rounds = (
            (0, 0, 0, 2),
            (2, 2, 2, 0),
        )
    else:
        raise AssertionError("validated unknown PD+AF MTP fixed acceptance")
    if (len(prefill_steps) != 1
            or len(decode_steps) != len(expected_emitted_tokens)):
        raise RuntimeError(
            "PD+AF MTP step count disagrees with the pinned fixed-count "
            "reference")
    request_id = config.requests.requests[0].request_id
    prompt_tokens = config.requests.requests[0].input_tokens
    prefix_tokens = config.requests.requests[0].prefix_hit_tokens
    prefill_request, = prefill_steps[0].backend_step.schedule.requests
    if (prefill_request.request_id != request_id
            or prefill_request.computed_tokens != prefix_tokens
            or prefill_request.input_tokens != prompt_tokens - prefix_tokens
            or prefill_request.trace_prefix_hit_tokens != prefix_tokens
            or prefill_request.scheduler_prefix_hit_tokens != prefix_tokens
            or prefill_request.prefix_replay_tokens != 0
            or prefill_request.mtp_acceptance_source_kind != "disabled"
            or prefill_steps[0].backend_step.generated_tokens[request_id] != 1):
        raise RuntimeError(
            "PD+AF MTP prefill must preserve the validated Prefix workload "
            "and emit one terminal seed without draft state")
    decode_requests = tuple(
        request
        for step in decode_steps
        for request in step.backend_step.schedule.requests
    )
    if len(decode_requests) != len(expected_emitted_tokens) or any(
            request.request_id != request_id for request in decode_requests):
        raise RuntimeError(
            "PD+AF MTP decode trace must contain one request in every "
            "reference step")
    if tuple(
            step.backend_step.generated_tokens[request_id]
            for step in decode_steps) != expected_emitted_tokens:
        raise RuntimeError(
            "PD+AF MTP decode emitted-token sequence disagrees with the "
            "pinned fixed-count reference")
    if tuple(
            (
                request.mtp_proposed_tokens,
                request.mtp_verified_tokens,
                request.mtp_accepted_tokens,
                request.mtp_next_proposed_tokens,
            )
            for request in decode_requests) != expected_mtp_rounds:
        raise RuntimeError(
            "PD+AF MTP decode proposal/verification sequence disagrees with "
            "the pinned fixed-count reference")
    first_decode = decode_requests[0]
    if (first_decode.computed_tokens != prompt_tokens
            or first_decode.raw_model_output_tokens != 1):
        raise RuntimeError(
            "PD+AF MTP decode admission must start from full prompt KV, one "
            "terminal seed, and empty draft state")


@dataclass(frozen=True)
class SimulationResult:
    schedule_trace: ScheduleTrace
    metrics: ServingMetrics
    steps: Tuple["SimulationStep", ...] = ()
    transfers: Tuple["SimulationTransfer", ...] = ()
    kv_offload: Optional["SimulationKVOffload"] = None
    execution_cache_stats: Mapping[str, object] | None = None
    execution_performance_stats: Mapping[str, object] | None = None
    # Requests at the arrival times the metrics were computed against.
    # Differs from the canonical stream only for closed-loop arrivals, where
    # each successor is stamped at its client's completion instant; ``None``
    # means the canonical stream was used.
    metrics_requests: RequestStream | None = None
    source_activation_memory: Mapping[str, object] | None = None
    pd_kv_lifecycle: tuple[dict, ...] = ()
    kv_offload_by_pool: Mapping[str, "SimulationKVOffload"] | None = None
    glm_loop_state: Mapping[str, object] | None = None
    # A single pool pair may use local and remote lanes with different profiles.
    transfer_deployment: DeploymentPlan | None = None


@dataclass(frozen=True)
class StreamingStepTiming:
    """Lightweight per-step timing retained without the execution IR."""

    step_id: str
    predicted_device_time_s: float
    launch_cpu_time_s: float
    launch_critical_path_s: float
    host_device_overlap_s: float
    eager_dispatch_count: int
    graph_replay_count: int
    launch_kinds: Tuple[str, ...]


@dataclass(frozen=True)
class StreamingSimulationResult:
    """Aggregate-only result whose heavy per-step IR was consumed in flight."""

    schedule_trace: ScheduleTrace
    metrics: ServingMetrics | None
    num_steps: int
    num_kernel_calls: int
    step_timings: Tuple[StreamingStepTiming, ...]
    execution_cache_stats: Mapping[str, object]
    execution_performance_stats: Mapping[str, object]
    num_simulation_transfers: int = 0
    source_activation_memory: Mapping[str, object] | None = None
    pd_kv_lifecycle: tuple[dict, ...] = ()
    kv_offload: Optional["SimulationKVOffload"] = None
    recorded_transfers: Tuple["SimulationTransfer", ...] = ()
    kv_offload_by_pool: Mapping[str, "SimulationKVOffload"] | None = None
    glm_loop_state: Mapping[str, object] | None = None
    graph_execution_by_step: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.metrics is None) != (self.schedule_trace.observation_end_time_s is not None):
            raise ValueError("finite observations must omit complete-cohort metrics")
        if not isinstance(self.recorded_transfers, tuple) or any(
                not isinstance(item, SimulationTransfer) for item in self.recorded_transfers):
            raise TypeError("recorded_transfers must be a tuple of SimulationTransfer")
        if self.recorded_transfers and len(self.recorded_transfers) != self.num_simulation_transfers:
            raise ValueError("recorded transfer count disagrees with simulation")
        for name in ("num_steps", "num_kernel_calls"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, int)):
                raise TypeError(
                    f"streaming simulation {name} must be an integer")
            if value < 0 or (value == 0 and self.schedule_trace.observation_end_time_s is None):
                raise ValueError(
                    f"streaming simulation {name} must be positive")
        transfer_count = self.num_simulation_transfers
        if (isinstance(transfer_count, bool)
                or not isinstance(transfer_count, int)):
            raise TypeError(
                "streaming simulation num_simulation_transfers must be an integer")
        if transfer_count < 0:
            raise ValueError(
                "streaming simulation transfer count must be non-negative")
        if (self.kv_offload is not None
                and not isinstance(self.kv_offload, SimulationKVOffload)):
            raise TypeError("streaming KV offload must be SimulationKVOffload or null")
        if self.num_steps != len(self.schedule_trace.entries):
            raise ValueError(
                "streaming simulation step count disagrees with trace")
        if transfer_count != len(self.schedule_trace.transfers):
            raise ValueError(
                "streaming simulation transfer count disagrees with trace")
        if any(
                not isinstance(timing, StreamingStepTiming)
                for timing in self.step_timings):
            raise TypeError(
                "streaming simulation step timings must be canonical")
        timing_ids = tuple(timing.step_id for timing in self.step_timings)
        if len(timing_ids) != len(set(timing_ids)):
            raise ValueError(
                "streaming simulation step timing IDs must be unique")
        timing_mode = self.schedule_trace.entries[0].timing_mode if self.schedule_trace.entries else "device_only"
        if timing_mode == "device_only":
            if timing_ids:
                raise ValueError(
                    "device-only streaming simulation cannot retain Host "
                    "step timings")
        elif set(timing_ids) != {
                entry.backend_step.schedule.step_id
                for entry in self.schedule_trace.entries}:
            raise ValueError(
                "Host streaming step timings must cover the schedule trace")
        if not isinstance(self.execution_cache_stats, Mapping):
            raise TypeError(
                "streaming simulation cache stats must be a mapping")


@dataclass(frozen=True)
class SimulationStep:
    backend_step: BackendStep
    workload: object
    physical_kernel_plan: object
    predictions: Mapping[str, object]
    execution_timeline: object
    source_activation_memory: Mapping[str, object] | None = None
    source_state_summary: Mapping[str, object] | None = None
    graph_execution: Mapping[str, object] | None = None

    def worker_duration_s(self, *, async_dma: bool) -> float:
        """Elapsed time until model output, excluding asynchronous DMA tails."""
        from astermind.engine.compute.uni3sim.src.serving.execution import model_worker_duration_s
        return model_worker_duration_s(self.execution_timeline, self.physical_kernel_plan,
            self.backend_step.schedule, self.backend_step.kv_cache_events, async_dma=async_dma)


def _finish_streaming_step(pending, backend_step, virtual_time_s, *, async_dma):
    """Report the worker interval submitted for this exact schedule, excluding DMA tails."""
    step_id = backend_step.schedule.step_id
    if step_id not in pending:
        raise RuntimeError("streaming simulation completed without a pending step")
    step, duration_s = pending.pop(step_id)
    if step.backend_step.schedule is not backend_step.schedule:
        raise RuntimeError("streaming simulation completed a different step")
    if _BYPASS_REUSE.get():
        duration_s = step.worker_duration_s(async_dma=async_dma)
    return step, ScheduleTraceEntry(step.backend_step, virtual_time_s - duration_s, virtual_time_s)


def _apply_tail_worker_limit(requested_workers, cpu_count, memory_worker_limit):
    """Worker cap shared by the parallel tail and adaptive grant paths.

    Automatic execution uses the available CPU count. Explicit requests and
    adaptive grants retain the CPU and memory headroom bounds, and the caller
    bounds the result by the pending step count.
    """
    limit = cpu_count if requested_workers == 0 else requested_workers
    return min(limit, cpu_count, memory_worker_limit)


def _validate_tail_worker_grant(grant):
    if isinstance(grant, bool) or not isinstance(grant, int) or grant < 1:
        raise ValueError("adaptive tail worker grant must be a positive integer")
    return grant


def _state_audit_snapshot(step):
    if not isinstance(step, SimulationStep):
        raise TypeError("state audit requires SimulationStep")
    if step.source_state_summary is None:
        raise ValueError("state audit requires source state for every step")
    summary = step.source_state_summary
    if not isinstance(summary, Mapping) or not isinstance(summary["ranks"], Mapping):
        raise TypeError("state audit source summary has an invalid rank mapping")
    occurrences = {}
    for repeat in step.physical_kernel_plan.block_repeats:
        for call_id in repeat.call_ids:
            occurrences[call_id] = repeat.repeat_count
    calls = []
    for call in step.physical_kernel_plan.calls:
        count = occurrences[call.call_id] if call.call_id in occurrences else 1
        transfer = call.kernel_spec.transfer
        operation = (None if transfer is None else
            transfer.operation if transfer.operation is not None else "not_declared")
        calls.append((call.call_id, call.pool_name, str(call.rank),
            call.kernel_spec.kind.value, count, operation,
            0 if transfer is None else transfer.bytes))
    return {
        "schema_version": "serving_state_audit_step_v1",
        "step_id": step.backend_step.schedule.step_id,
        "pool_name": step.backend_step.schedule.pool_name,
        "source_state_summary": summary,
        "calls": tuple(calls),
    }


@dataclass(frozen=True)
class _ParallelStepExecution:
    duration_s: float
    execution_contract_digest: object
    logical_kernel_call_count: int
    compact: bool
    cache_deltas: Mapping[str, tuple[int, int, int]]
    phase_wall_time_s: Mapping[str, float]
    source_activation_memory: Mapping[str, object] | None = None
    step_timing: StreamingStepTiming | None = None
    state_audit_snapshot: Mapping[str, object] | None = None
    worker_host_wall_s: float = 0.0
    step_reuse: _Step | None = None
    replayed_invocations: tuple[str, ...] = ()
    graph_execution: Mapping[str, object] | None = None
    device_caches: Mapping = field(default_factory=dict)
    split_workspace: Mapping = field(default_factory=dict)


_POOL_EXECUTE = None
_PARALLEL_TAIL_BATCH_SIZE = 1024
_PARALLEL_WORKER_MAX_TASKS = 4


def _transfer_free_decode_step(step):
    schedule = step.schedule
    return (bool(schedule.requests) and not schedule.preempted_request_ids
        and all(request.phase == "decode" and request.scheduled_tokens == 1
            and not request.trace_prefix_hit_tokens and not request.resumed_from_preemption
            for request in schedule.requests)
        and all(event.action not in (KVCacheAction.LOAD, KVCacheAction.EVICT, KVCacheAction.STORE)
            for event in step.kv_cache_events))


def _fixed_source_segment_fits(cache, steps):
    """Keep every actual q1 source class resident before any preparation."""
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import SourceProgramCache
    return (type(cache) is SourceProgramCache and type(cache.max_entries) is int
        and cache.max_entries > 0 and len({tuple(request.scheduled_tokens
            for request in step.schedule.requests) for step in steps}) <= cache.max_entries)


def _fixed_source_program_key(cache, graph):
    """Find the actual source owner's unique existing key, without deriving it."""
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _GLMDecodeSourceBinding
    binding = graph.__dict__["_glm_decode_binding"] if "_glm_decode_binding" in graph.__dict__ else None
    program = binding.owner(graph) if type(binding) is _GLMDecodeSourceBinding else None
    if program is None:
        raise RuntimeError("fixed-source preparation lost its owned decode program")
    keys = tuple(key for key, value in cache.programs.items() if value is program)
    if len(keys) != 1:
        raise RuntimeError("fixed-source preparation requires one actual source cache key")
    return keys[0], program


def _restore_fixed_source_program_order(cache, steps, programs_by_shape):
    """Replay every real lookup, preserving the next segment's LRU victims."""
    for step in steps:
        shape = tuple(request.scheduled_tokens for request in step.schedule.requests)
        if shape not in programs_by_shape:
            raise RuntimeError("fixed-source segment lost a prepared shape")
        key, program = programs_by_shape[shape]
        if cache.lookup(key) is not program:
            raise RuntimeError("fixed-source segment lost its actual prepared program")


@metadata_collection_scope()
def _parallel_execute_step(backend_step: BackendStep, *, execution, projector,
        allow_capture_history=False, allow_invariant_decode_workspace=False,
        allow_invariant_glm_loop_workspace=False, timeline_origin_provider=None) -> _ParallelStepExecution:
    if execution is None or projector is None:
        raise RuntimeError("parallel Serving execution worker is not initialized")
    if any(type(value) is not bool for value in (allow_capture_history,
            allow_invariant_decode_workspace, allow_invariant_glm_loop_workspace)):
        raise TypeError("parallel source-history permissions must be boolean")
    workspace_capacities = None
    if execution.runtime_inputs.symbolic_workspace_initial_capacity_bytes is not None:
        if allow_invariant_glm_loop_workspace:
            workspace_capacities = execution._independent_glm_loop_workspace_capacities(backend_step.schedule.pool_name)
        elif allow_invariant_decode_workspace:
            workspace_capacities = execution._independent_decode_workspace_capacities(backend_step.schedule)
        if workspace_capacities is None:
            raise RuntimeError("source workspace history requires sequential cross-step execution")
    if (not allow_capture_history
            and execution.runtime_inputs.symbolic_forward_source is not None
            and execution.runtime_inputs.graph_execution.enabled):
        raise RuntimeError("source capture history requires sequential cross-step execution")
    if execution.cache_policy is not None:
        execution._begin_independent_step()
    cache_before = execution.cache_stats()
    performance_before = execution.performance_stats()
    components = execution.execute_step(
        backend_step.schedule,
        kv_cache_events=backend_step.kv_cache_events,
        embedding_token_ids=backend_step.embedding_token_ids,
        model_source_inputs=backend_step.model_source_inputs,
        worker_request_state=backend_step.worker_request_state,
        timeline_origin_provider=timeline_origin_provider,
    )
    if workspace_capacities is not None:
        pool = execution.deployment.worker_pools[backend_step.schedule.pool_name]
        actual = tuple(components.source_activation_memory["ranks"][str(rank)][
            "source_workspace_capacity_bytes"]["worker.workspace"] for rank in pool.ranks)
        if actual != workspace_capacities:
            raise RuntimeError("independent Forward changed its actual source workspace history")
    simulation_step = SimulationStep(
        backend_step,
        components.workload,
        components.physical_kernel_plan,
        components.predictions,
        components.execution_timeline,
        components.source_activation_memory,
        components.source_state_summary,
        components.graph_execution,
    )
    execution_contract_digest = projector(simulation_step)
    cache_after = execution.cache_stats()
    performance_after = execution.performance_stats()
    cache_deltas = {}
    for name in ("kernel_lowering", "kernel_cost"):
        before = cache_before[name]
        after = cache_after[name]
        cache_deltas[name] = (
            after["entries"] - before["entries"],
            after["hits"] - before["hits"],
            after["misses"] - before["misses"],
        )
    phase_before = performance_before["phase_wall_time_s"]
    phase_after = performance_after["phase_wall_time_s"]
    return _ParallelStepExecution(
        components.execution_timeline.duration_s,
        execution_contract_digest,
        components.physical_kernel_plan.logical_call_count,
        bool(components.physical_kernel_plan.block_repeats),
        cache_deltas,
        {
            name: phase_after[name] - phase_before[name]
            for name in phase_after
        },
        components.source_activation_memory,
        (None if execution.host_launch_profiles is None else StreamingStepTiming(
            backend_step.schedule.step_id,
            components.execution_timeline.predicted_device_time_s,
            components.execution_timeline.launch_cpu_time_s,
            components.execution_timeline.launch_critical_path_s,
            components.execution_timeline.host_device_overlap_s,
            components.execution_timeline.eager_dispatch_count,
            components.execution_timeline.graph_replay_count,
            components.execution_timeline.launch_kinds,
        )),
        _state_audit_snapshot(simulation_step) if execution.collect_source_state else None,
        worker_host_wall_s=components.execution_timeline.worker_host_wall_s,
        graph_execution=components.graph_execution,
        step_reuse=execution._step_reuse.last,
        replayed_invocations=_replayed_invocations(execution.runtime_inputs, components.workload),
        device_caches=execution.device_caches,
        split_workspace=execution._split_workspace,
    )


def _parallel_execute_fixed_decode_step(backend_step):
    return _execute_in_pool(backend_step, allow_invariant_decode_workspace=True)


def _single_worker_tail_executor(initial_execution, projector, *, allow_capture_history=False):
    """Bind a thread-local executor with bounded caches, without forking.

    Recycle after four steps, a stricter bound than the process pool's four
    chunks. Cache resets affect CPU implementation cost, never model work.
    """
    execution = initial_execution
    completed = 0

    def execute(backend_step):
        nonlocal execution, completed
        if completed == _PARALLEL_WORKER_MAX_TASKS:
            execution = ServingExecutionContext(
                initial_execution.model, initial_execution.deployment,
                initial_execution.hardware_by_id, initial_execution.launch,
                initial_execution.compute, initial_execution.runtime_inputs,
                cache_policy=initial_execution.cache_policy,
                operator_program=initial_execution.operator_program,
                trace_memory_accesses=initial_execution.trace_memory_accesses,
                host_launch_profiles=initial_execution.host_launch_profiles,
                host_runtime_prepare_profiles=initial_execution.host_runtime_prepare_profiles,
                runtime_prepare_event_builder=initial_execution.runtime_prepare_event_builder,
                model_source_inputs_by_step=initial_execution.model_source_inputs_by_step,
                collect_source_state=initial_execution.collect_source_state,
                materialize_timeline_details=initial_execution.materialize_timeline_details)
            completed = 0
        result = _parallel_execute_step(backend_step, execution=execution, projector=projector,
            allow_capture_history=allow_capture_history)
        completed += 1
        return result

    scope = copy_context()
    return lambda backend_step: scope.run(execute, backend_step)


def _initialize_execution_worker(execution, projector, scope):
    """Bind the owning run in this child, including on process replacement.

    Recycled workers can be forked by a pool management thread. Its current
    context need not contain the caller's experiment or test reuse scope.
    """
    global _POOL_EXECUTE
    _reset_forked_metadata_collection()
    _POOL_EXECUTE = partial(scope.run, _parallel_execute_step,
        execution=execution, projector=projector)


def _execute_in_pool(backend_step, **options):
    if _POOL_EXECUTE is None:
        raise RuntimeError("parallel Serving execution worker is not initialized")
    return _POOL_EXECUTE(backend_step, **options)


def _tail_execution_pool(worker_count, execution, projector, *, loop=False):
    if worker_count == 1 and not loop:
        return ThreadPool(1)
    return multiprocessing.get_context("fork").Pool(
        worker_count, initializer=_initialize_execution_worker,
        initargs=(execution, projector, copy_context()),
        maxtasksperchild=None if loop else _PARALLEL_WORKER_MAX_TASKS)


def _causal_execute_step(backend_step):
    started = time.perf_counter()
    result = _execute_in_pool(backend_step, allow_capture_history=True)
    return started, time.perf_counter(), result


def _source_ordered_causal_execute_step(backend_step, origin_receiver):
    """Prepare independently, then consume the FIFO owner's actual clock."""
    started = time.perf_counter()
    try:
        result = _execute_in_pool(backend_step, allow_capture_history=True,
            timeline_origin_provider=origin_receiver.recv)
        return started, time.perf_counter(), result
    finally:
        origin_receiver.close()


def _resolve_causal_cpu_result(pending, workers):
    """Fail closed if a Pool replaces a worker with an unreturned task."""
    while True:
        try:
            return pending.get(timeout=0.1)
        except multiprocessing.TimeoutError:
            if pending.ready():
                return pending.get()
            if any(worker.exitcode is not None for worker in workers):
                raise RuntimeError("causal CPU execution worker exited before returning its result")


def _independent_runtime_prepare_builder(builder):
    """Recognize the source-owned pure mapper and its immutable configuration."""
    from astermind.engine.compute.uni3sim.src.serving.runtime_prepare import runtime_prepare_events
    if builder is None:
        return True
    if (type(builder) is not partial or builder.func is not runtime_prepare_events
            or builder.args or set(builder.keywords) not in (
                {"enabled_mechanisms"},
                {"enabled_mechanisms", "ascend_compilation_mode"})):
        return False
    if ("ascend_compilation_mode" in builder.keywords
            and builder.keywords["ascend_compilation_mode"] not in (
                "NONE", "FULL", "FULL_DECODE_ONLY", "PIECEWISE")):
        return False
    mechanisms = builder.keywords["enabled_mechanisms"]
    return (type(mechanisms) is tuple and bool(mechanisms)
        and all(type(value) is str for value in mechanisms))


@dataclass(frozen=True)
class SimulationTransfer:
    request_id: str
    source_engine_id: str
    destination_engine_id: str
    workload: object
    physical_kernel_plan: object
    predictions: Mapping[str, object]
    execution_timeline: object


@dataclass(frozen=True)
class SimulationKVCacheTransfer:
    step_id: str
    event: KVCacheEvent
    completion: KVCacheTransferCompletion
    notified_at_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id:
            raise ValueError("KV cache transfer step_id must be non-empty")
        if not isinstance(self.event, KVCacheEvent):
            raise TypeError("KV cache transfer event must be a KVCacheEvent")
        if not isinstance(self.completion, KVCacheTransferCompletion):
            raise TypeError(
                "KV cache transfer completion must be canonical")
        if self.notified_at_s is not None and (
                type(self.notified_at_s) not in (float, int) or not math.isfinite(self.notified_at_s)
                or self.notified_at_s < self.completion.end_time_s):
            raise ValueError("KV transfer notification must follow physical completion")
        if self.event.action not in (
                KVCacheAction.LOAD, KVCacheAction.EVICT,
                KVCacheAction.STORE):
            raise ValueError("KV cache transfer requires load, evict or store")
        if (self.event.ready_event != self.completion.ready_event
                or self.event.action is not self.completion.action
                or self.event.bytes != self.completion.bytes
                or self.event.source_tier != self.completion.source_tier
                or self.event.destination_tier
                != self.completion.destination_tier):
            raise ValueError(
                "KV cache transfer completion disagrees with its intent")


@dataclass(frozen=True)
class SimulationKVOffload:
    transfers: Tuple[SimulationKVCacheTransfer, ...]
    final_tier_state: Mapping[str, object]
    lifecycle_replay: Optional[Mapping[str, object]] = None
    mode: str = "modeled_host_kv_serial"
    validation_status: str = "modeled_request_private_full_blocks"
    observation_end_time_s: float | None = None
    pending_transfers: Tuple[SimulationKVCacheTransfer, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.transfers, (list, tuple)):
            raise TypeError("KV offload transfers must be a list or tuple")
        object.__setattr__(self, "transfers", tuple(self.transfers))
        if (any(not isinstance(item, SimulationKVCacheTransfer)
                for item in self.transfers)
                or (not self.transfers
                    and self.mode not in ("fixed_prefix_tier_replay", "native_simple_cpu"))):
            raise ValueError(
                "KV offload requires canonical transfer completions")
        if not isinstance(self.final_tier_state, Mapping):
            raise TypeError("KV offload final tier state must be a mapping")
        if (self.lifecycle_replay is not None
                and not isinstance(self.lifecycle_replay, Mapping)):
            raise TypeError(
                "KV offload lifecycle replay must be a mapping or null")
        if self.mode not in ("modeled_host_kv_serial", "fixed_prefix_tier_replay", "native_simple_cpu"):
            raise ValueError(f"unknown KV offload mode: {self.mode!r}")
        if self.validation_status not in (
                "modeled_request_private_full_blocks",
                "modeled_shared_prefix_full_blocks"):
            raise ValueError(
                "unknown KV offload validation status: "
                f"{self.validation_status!r}")
        if self.final_tier_state["validation_status"] != self.validation_status:
            raise ValueError("KV offload validation status disagrees with tier state")
        if self.observation_end_time_s is not None and (
                type(self.observation_end_time_s) not in (int, float)
                or not math.isfinite(self.observation_end_time_s) or self.observation_end_time_s <= 0
                or self.mode != "native_simple_cpu"):
            raise ValueError("bounded Host receipt requires a positive native observation frontier")
        if (not isinstance(self.pending_transfers, tuple)
                or any(not isinstance(item, SimulationKVCacheTransfer) for item in self.pending_transfers)
                or self.pending_transfers and self.observation_end_time_s is None):
            raise ValueError("pending Host transfers require a bounded native receipt")
        if self.observation_end_time_s is not None:
            if any(item.completion.end_time_s > self.observation_end_time_s + 1e-15
                   or item.notified_at_s is not None and item.notified_at_s > self.observation_end_time_s
                   for item in self.transfers):
                raise ValueError("completed Host transfers exceed observation frontier")
            # A worker event covers all its copies. A physically finished
            # page may still await another page/rank in the same group.
            if any(item.notified_at_s is not None for item in self.pending_transfers):
                raise ValueError("pending Host transfers already notified")


def _is_validated_host_kv_independent_preemption_scope(
    config: SimulationConfig,
    backend_config: BackendConfig,
    replay: Optional[KVLifecycleReplay],
) -> bool:
    """Recognize the one source-aligned Host-KV/preemption coexistence gate."""

    if replay is None:
        return False
    model = config.model
    deployment = config.deployment
    if (deployment.mode != "colocated"
            or len(deployment.worker_pools) != 1):
        return False
    pool = next(iter(deployment.worker_pools.values()))
    parallelism = pool.parallel_plan.config
    requests = config.requests.requests
    if (pool.hardware_id != "nvidia_a800"
            or len(pool.ranks) != 1
            or parallelism.tensor_parallel_size != 1
            or parallelism.expert_parallel_size != 1
            or parallelism.pipeline_parallel_size != 1
            or not parallelism.is_rank_local
            or parallelism.enable_expert_parallel
            or backend_config.pool_name != pool.name
            or backend_config.role != "colocated"
            or backend_config.max_batched_tokens != 32
            or backend_config.max_requests != 2
            or backend_config.num_kv_blocks != 3
            or backend_config.kv_block_size_tokens != 16
            or backend_config.kv_bytes_per_token != 256):
        return False
    if (model.model_type != "qwen3"
            or model.attention_layout != "standard_gqa"
            or model.compute_dtype != "bf16"
            or model.weight_dtype != "bf16"
            or model.hidden_size != 64
            or model.intermediate_size != 128
            or model.num_attention_heads != 1
            or model.num_key_value_heads != 1
            or model.num_hidden_layers != 1
            or model.head_dim != 64
            or model.vocab_size != 64
            or model.num_experts != 0
            or model.num_mtp_layers != 0
            or model.mtp_architecture != "none"):
        return False
    if (len(requests) != 2
            or any(
                request.arrival_time_s != 0.0
                or request.input_tokens != 16
                or request.output_tokens != 2
                or request.prefix_hit_tokens != 0
                for request in requests)):
        return False
    hbm_tier = next(
        tier for tier in replay.cache_config.tiers if tier.name == "hbm")
    host_tier = next(
        tier for tier in replay.cache_config.tiers if tier.name == "host")
    block_bytes = 16 * 256
    if (replay.cache_config.bytes_per_token != 256
            or replay.cache_config.offload_policy != "lru"
            or hbm_tier.block_size_tokens != 16
            or hbm_tier.capacity_bytes != 3 * block_bytes
            or host_tier.block_size_tokens != 16
            or host_tier.capacity_bytes != block_bytes
            or host_tier.link != "pcie"):
        return False
    if len(replay.steps) != 3:
        return False
    event_actions = tuple(
        tuple(event.action for event in step.events)
        for step in replay.steps
    )
    if event_actions != (
            (KVCacheAction.EVICT,),
            (KVCacheAction.LOAD,),
            ()):
        return False
    transfer_request_ids = {
        event.request_id
        for step in replay.steps
        for event in step.events
    }
    return (
        len(transfer_request_ids) == 1
        and transfer_request_ids < {
            request.request_id for request in requests
        }
    )


class _BoundKVLifecycle:
    """Apply one Scheduler pool's bound KV lifecycle exactly once."""

    def __init__(
        self,
        manager: KVCacheTierManager,
        replay: Optional[KVLifecycleReplay],
        cursor: object,
        *,
        owner_pool_name: str,
        owner_ranks: tuple[int, ...],
        allow_independent_preemption: bool,
        defer_native_completion: bool = False,
        native_backend=None,
    ) -> None:
        if not isinstance(manager, KVCacheTierManager):
            raise TypeError(
                "bound KV lifecycle requires a KVCacheTierManager")
        if replay is not None and not isinstance(replay, KVLifecycleReplay):
            raise TypeError(
                "bound KV lifecycle replay must be KVLifecycleReplay or null")
        if (replay is None) != (cursor is None):
            raise ValueError(
                "bound KV lifecycle replay and cursor must be supplied together")
        if not isinstance(allow_independent_preemption, bool):
            raise TypeError(
                "allow_independent_preemption must be boolean")
        if not isinstance(owner_pool_name, str) or not owner_pool_name:
            raise ValueError(
                "bound KV lifecycle owner_pool_name must be non-empty")
        if (not isinstance(owner_ranks, (list, tuple))
                or not owner_ranks
                or any(
                    isinstance(rank, bool) or not isinstance(rank, int)
                    or rank < 0
                    for rank in owner_ranks)):
            raise ValueError(
                "bound KV lifecycle owner_ranks must be non-negative "
                "integers")
        owner_ranks = tuple(owner_ranks)
        if (owner_ranks != tuple(sorted(owner_ranks))
                or len(owner_ranks) != len(set(owner_ranks))):
            raise ValueError(
                "bound KV lifecycle owner_ranks must be unique and ascending")
        if type(defer_native_completion) is not bool or defer_native_completion and replay is not None:
            raise ValueError("native completion deferral requires a boolean without replay")
        if (allow_independent_preemption and replay is None
                and not defer_native_completion):
            raise ValueError(
                "native independent preemption requires deferred completion")
        self._defer_native_completion = defer_native_completion
        self._native_backend = native_backend
        self.native_copy_consumer = None
        if native_backend is not None and not defer_native_completion:
            raise ValueError("native transfer feedback requires deferred completion")
        self._pending_native_steps = {}
        self._completed_native_steps = set()
        self._native_recompute_request_ids = set()
        self._manager = manager
        self._replay = replay
        self._cursor = cursor
        self._owner_pool_name = owner_pool_name
        self._owner_ranks = owner_ranks
        self._allow_independent_preemption = allow_independent_preemption
        self._replay_transfer_request_ids = frozenset(
            event.request_id
            for step in replay.steps
            for event in step.events
        ) if replay is not None else frozenset()
        self._transfers = []
        self._saw_transfer_intent = False
        if (manager.fixed_prefix_hbm_percent is not None
                and replay is not None):
            raise ValueError("fixed prefix tiers cannot combine with lifecycle replay")

    def _fixed_prefix_events(
        self, backend_step: BackendStep,
    ) -> BackendStep:
        percent = self._manager.fixed_prefix_hbm_percent
        if percent is None:
            return backend_step
        block_tokens = self._manager.block_size_tokens
        placements = {}
        for request in backend_step.schedule.requests:
            if not request.trace_prefix_hit_tokens:
                continue
            hbm_blocks, host_blocks = self._manager.fixed_prefix_block_counts(
                request.scheduler_prefix_hit_tokens)
            placements[request.request_id] = (
                hbm_blocks * block_tokens,
                (hbm_blocks + host_blocks) * block_tokens)
        if not placements:
            return backend_step
        if any(event.action in (KVCacheAction.LOAD, KVCacheAction.EVICT,
                                KVCacheAction.STORE)
               for event in backend_step.kv_cache_events):
            raise ValueError("fixed prefix tiers cannot combine with native KV transfers")
        transformed = []
        for event in backend_step.kv_cache_events:
            if (event.request_id not in placements
                    or event.action not in (KVCacheAction.ALLOCATE, KVCacheAction.HIT)):
                transformed.append(event)
                continue
            host_start, host_end = placements[event.request_id]
            boundaries = sorted({event.token_start, event.token_end,
                max(event.token_start, min(host_start, event.token_end)),
                max(event.token_start, min(host_end, event.token_end))})
            for start, end in zip(boundaries, boundaries[1:]):
                tier = "host" if host_start <= start < host_end else "hbm"
                transformed.append(replace(event, tier=tier, token_start=start,
                    token_end=end, bytes=(end - start) * self._manager.config.bytes_per_token))
        loads = []
        for request_id, (host_start, host_end) in placements.items():
            if host_start < host_end:
                loads.append(KVCacheEvent(
                    request_id, KVCacheAction.LOAD, "host", host_start,
                    host_end, (host_end - host_start)
                    * self._manager.config.bytes_per_token,
                    source_tier="host", destination_tier="hbm",
                    ready_event=(f"fixed-prefix:{backend_step.schedule.step_id}:"
                        f"{request_id}:{host_start}-{host_end}")))
        if not loads:
            return replace(backend_step, kv_cache_events=tuple(transformed))
        first_release = next((index for index, event in enumerate(transformed)
            if event.action is KVCacheAction.RELEASE), len(transformed))
        return replace(backend_step, kv_cache_events=tuple(
            transformed[:first_release] + loads + transformed[first_release:]))

    def prepare_step(
        self,
        backend_step: BackendStep,
    ) -> tuple[BackendStep, Tuple[KVCacheEvent, ...]]:
        if not isinstance(backend_step, BackendStep):
            raise TypeError("KV lifecycle step must be a BackendStep")
        if self._native_backend is None and set(backend_step.schedule.preempted_request_ids).intersection(
                request.request_id for request in backend_step.schedule.requests):
            raise NotImplementedError(
                "modeled Host KV lifecycle does not support folded native preemption/resume")
        backend_step = self._fixed_prefix_events(backend_step)
        if self._cursor is None:
            replay_events = ()
        else:
            replay_events = self._cursor.events_for_step(backend_step)
        if (self._cursor is not None
                and any(
                    event.action in (
                        KVCacheAction.LOAD, KVCacheAction.EVICT,
                        KVCacheAction.STORE)
                    for event in backend_step.kv_cache_events)):
            raise ValueError(
                "KV lifecycle replay cannot be combined with native "
                "backend LOAD/EVICT events")
        if replay_events:
            preempted_request_ids = frozenset(
                backend_step.schedule.preempted_request_ids)
            preemption_release_events = tuple(
                event for event in backend_step.kv_cache_events
                if (event.action is KVCacheAction.RELEASE
                    and event.request_id in preempted_request_ids))
            completion_release_events = tuple(
                event for event in backend_step.kv_cache_events
                if (event.action is KVCacheAction.RELEASE
                    and event.request_id not in preempted_request_ids))
            prefix_events = tuple(
                event for event in backend_step.kv_cache_events
                if event.action is not KVCacheAction.RELEASE)
            backend_step = replace(backend_step, kv_cache_events=preemption_release_events
                + prefix_events
                + replay_events
                + completion_release_events)
        transfer_events = tuple(
            event for event in backend_step.kv_cache_events
            if event.action in (KVCacheAction.LOAD, KVCacheAction.EVICT,
                                KVCacheAction.STORE)
        )
        preempted_or_resumed_request_ids = frozenset(
            backend_step.schedule.preempted_request_ids
        ) | frozenset(
            request.request_id
            for request in backend_step.schedule.requests
            if request.resumed_from_preemption
        )
        resumed_request_ids = frozenset(
            request.request_id
            for request in backend_step.schedule.requests
            if request.resumed_from_preemption)
        recovered_request_ids = frozenset(
            request.request_id
            for request in backend_step.schedule.requests
            if (request.request_id in self._native_recompute_request_ids
                and request.recomputed_tokens == 0
                and not request.resumed_from_preemption))
        # The first ordinary row after native replay proves recovery reached
        # the old high-water mark. Retire the marker before applying any new
        # resident growth published in that same step.
        self._native_recompute_request_ids.difference_update(
            recovered_request_ids)
        recompute_allocation_request_ids = (
            frozenset(self._native_recompute_request_ids)
            | resumed_request_ids)
        if (self._allow_independent_preemption
                and self._replay is not None
                and any(
                    request.mtp_acceptance_source_kind != "disabled"
                    for request in backend_step.schedule.requests)):
            raise NotImplementedError(
                "the validated Host KV/preemption slice requires MTP "
                "to remain disabled")
        if preempted_or_resumed_request_ids:
            if not self._allow_independent_preemption:
                raise NotImplementedError(
                    "modeled Host KV lifecycle preemption or resume is "
                    "outside the validated independent-request scope")
            unsafe_current_transfer_request_ids = frozenset(
                event.request_id for event in transfer_events
                if not (
                    event.request_id in resumed_request_ids
                    and event.action is KVCacheAction.LOAD
                    and event.source_request_id is None)
                and not (
                    backend_step.schedule.is_transfer_only
                    and event.request_id in
                        backend_step.schedule.preempted_request_ids
                    and event.action is KVCacheAction.STORE))
            pending_transfer_request_ids = frozenset(
                event.request_id
                for _, completions, _ in self._pending_native_steps.values()
                for event, _ in completions)
            overlap = preempted_or_resumed_request_ids & (
                self._replay_transfer_request_ids
                | unsafe_current_transfer_request_ids
                | pending_transfer_request_ids)
            if overlap and self._native_backend is None:
                raise NotImplementedError(
                    "modeled Host KV lifecycle cannot preempt or resume a "
                    "request with a current or pending LOAD/EVICT/STORE: "
                    f"{sorted(overlap)!r}")
        preempted_request_ids = frozenset(
            backend_step.schedule.preempted_request_ids)
        for event in backend_step.kv_cache_events:
            if event.tier == "host" and event.action is KVCacheAction.RELEASE:
                self._manager.apply_capacity_event(event)
            elif (self._native_backend is not None and event.tier == "host"
                    and event.action is KVCacheAction.ALLOCATE):
                self._manager.place_native_host_prefix(event)
        preemption_release_events = tuple(
            event for event in backend_step.kv_cache_events
            if (event.action is KVCacheAction.RELEASE
                and event.tier == "hbm"
                and event.request_id in preempted_request_ids))
        released_preempted_request_ids = frozenset(
            event.request_id for event in preemption_release_events)
        if (preempted_request_ids
                and released_preempted_request_ids != preempted_request_ids):
            raise ValueError(
                "Host KV/preemption requires one pre-step RELEASE range for "
                "every preempted request")
        transfer_only_preemption = (
            self._native_backend is None and backend_step.schedule.is_transfer_only
            and bool(preempted_request_ids))
        if not transfer_only_preemption:
            for event in preemption_release_events:
                if self._native_backend is not None:
                    self._manager.release_native_hbm(event)
                else:
                    self._manager.apply_capacity_event(event)
        # Native SimpleCPU may publish the replacement HBM allocation in an
        # asynchronous capacity step before the resumed request has a model
        # row.  The validated preemption RELEASE is the causal start of that
        # recompute lifecycle; do not wait for resumed_from_preemption.
        if not transfer_only_preemption:
            self._native_recompute_request_ids.update(
                preempted_request_ids)
        # Native sliding-window releases occur inside allocate_slots, before
        # replacement allocations. The connector can still pin those physical
        # rows in the free queue, independently of the retired table entries.
        if self._native_backend is not None:
            for event in backend_step.kv_cache_events:
                if (event.group_index is not None and event.tier == "hbm"
                        and event.action is KVCacheAction.RELEASE and event not in preemption_release_events):
                    self._manager.release_native_hbm(event)
        lifecycle_phase = 0
        for event in backend_step.kv_cache_events:
            if event.action in (KVCacheAction.HIT, KVCacheAction.MISS):
                continue
            if event in preemption_release_events or (event.action is KVCacheAction.RELEASE
                    and event.tier == "hbm" and event.group_index is not None and self._native_backend is not None):
                continue
            if event.tier == "host" and (event.action is KVCacheAction.RELEASE
                    or self._native_backend is not None and event.action is KVCacheAction.ALLOCATE):
                continue
            if event.action in (
                    KVCacheAction.ALLOCATE, KVCacheAction.LOAD):
                event_phase = 0
            elif event.action in (KVCacheAction.EVICT, KVCacheAction.STORE):
                event_phase = 1
            elif event.action is KVCacheAction.RELEASE:
                event_phase = 2
            else:
                raise RuntimeError(
                    f"unknown KV lifecycle action: {event.action.value!r}")
            if event_phase < lifecycle_phase:
                raise ValueError(
                    "KV lifecycle events must preserve pre-step allocate/load, "
                    "post-compute evict, then release phase order")
            lifecycle_phase = event_phase
            if event.action is KVCacheAction.ALLOCATE:
                if (event.request_id in recompute_allocation_request_ids
                        or self._native_backend is not None and event.tier == "hbm"):
                    self._manager.apply_recompute_allocation(event)
                else:
                    self._manager.apply_capacity_event(event)
            elif event.action in (
                    KVCacheAction.LOAD, KVCacheAction.EVICT,
                    KVCacheAction.STORE):
                if (event.action is KVCacheAction.STORE and self._native_backend is not None
                        and (self._native_backend.uses_lazy_store
                             or event.group_index is not None and not self._manager.native_store_has_owner(event))):
                    self._manager.register_native_idle_store(event, pool_name=self._owner_pool_name,
                                                            ranks=self._owner_ranks)
                else:
                    self._manager.register_transfer_intent(event, pool_name=self._owner_pool_name,
                                                          ranks=self._owner_ranks)
            elif event.action is KVCacheAction.RELEASE:
                pass
            else:
                raise RuntimeError(
                    f"unknown KV lifecycle action: {event.action.value!r}")
        self._native_recompute_request_ids.update(resumed_request_ids)
        self._native_recompute_request_ids.difference_update(
            backend_step.schedule.finished_request_ids)
        return backend_step, transfer_events

    def complete_step(
        self,
        backend_step: BackendStep,
        transfer_events: Tuple[KVCacheEvent, ...],
        workload: object,
        physical_kernel_plan: object,
        predictions: Mapping[str, object],
        execution_timeline: object,
    ) -> None:
        indexed_completions = build_kv_cache_transfer_completions(
            transfer_events, workload, physical_kernel_plan, predictions, execution_timeline,
            expected_pool_name=self._owner_pool_name,
            expected_ranks=self._owner_ranks, native_strides=self._manager.native_strides)
        completions = tuple(zip(transfer_events, indexed_completions, strict=True))
        if self._defer_native_completion:
            step_id = backend_step.schedule.step_id
            if step_id in self._pending_native_steps:
                raise RuntimeError("native Host step completion was priced twice")
            # Keep submission order for an observation before the first poll.
            self._pending_native_steps[step_id] = (backend_step, completions, None)
            return
        self._commit_transfer_completions(backend_step.schedule.step_id, completions)
        self._commit_step_releases(backend_step)

    def _commit_transfer_completions(self, step_id, completions, *, notified_at_s=None):
        for event, completion in sorted(
                completions,
                key=lambda item: (
                    item[1].end_time_s,
                    item[1].start_time_s,
                    item[1].ready_event,
                )):
            completed_event = self._manager.complete_transfer(completion)
            if completed_event != event:
                raise RuntimeError(
                    "KV lifecycle manager completed a different transfer intent")
            self._transfers.append(SimulationKVCacheTransfer(
                step_id,
                event,
                completion,
                notified_at_s,
            ))
            self._saw_transfer_intent = True

    def _commit_step_releases(self, backend_step):
        transfer_only_preemptions = (
            frozenset(backend_step.schedule.preempted_request_ids)
            if self._native_backend is None and backend_step.schedule.is_transfer_only else frozenset())
        for event in backend_step.kv_cache_events:
            if (event.action is KVCacheAction.RELEASE
                    and event.tier != "host"
                    and not (self._native_backend is not None and event.group_index is not None)
                    and (event.request_id not in
                        backend_step.schedule.preempted_request_ids
                        or event.request_id in transfer_only_preemptions)):
                self._manager.apply_capacity_event(event)
        # Transfer-only preemption releases are deliberately post-STORE.
        # Only their completed executor step may enable recompute allocation.
        self._native_recompute_request_ids.update(
            transfer_only_preemptions)

    @staticmethod
    def _worker_groups(completions, pending):
        if pending is not None and not _BYPASS_REUSE.get():
            return pending
        # One worker event per direction and native decision. Notifications
        # cover every page of every receiver on every participating rank.
        groups = defaultdict(list)
        for item in completions:
            groups[item[0].action].append(item)
        return tuple((max(row[1].end_time_s for row in group), tuple(group))
                     for group in groups.values())

    @property
    def _worker_busy(self):
        # vLLM 0.30 polls both copy streams in get_finished(). A busy
        # worker can report those events with its next FIFO output.
        # An idle worker can poll in a no-forward round at the DMA frontier.
        return self._native_backend is not None and any(
            step_id not in self._completed_native_steps for step_id in self._pending_native_steps)

    @property
    def next_event_time_s(self):
        if self._worker_busy:
            return None
        return min((end for _, rows, pending in self._pending_native_steps.values()
                    for end, _ in self._worker_groups(rows, pending)), default=None)

    def advance(self, time_s):
        self.advance_native_frontier(time_s)

    def before_plan(self, time_s):
        self.advance(time_s)

    def after_plan(self, step, time_s):
        # SimpleCPUOffloadWorker.handle_preemptions flushes both streams
        # before a worker can touch recycled blocks.
        if step is not None and step.schedule.preempted_request_ids:
            return max((end for _, rows, pending in self._pending_native_steps.values()
                        for end, _ in self._worker_groups(rows, pending)), default=time_s)
        return time_s

    def advance_native_frontier(self, frontier_s, *, completed_step_id=None):
        """Retire each DMA event and each executor step independently."""
        if not self._defer_native_completion:
            raise ValueError("native frontier requires deferred completion binding")
        if type(frontier_s) not in (int, float) or not math.isfinite(frontier_s) or frontier_s < 0:
            raise ValueError("native Host frontier must be finite and nonnegative")
        if completed_step_id is not None:
            if (completed_step_id not in self._pending_native_steps
                    or completed_step_id in self._completed_native_steps):
                raise RuntimeError("native Host completion lacks a priced step")
            self._completed_native_steps.add(completed_step_id)
        # A completed FIFO output is itself a worker poll even if the
        # scheduler already submitted a successor. Its future copies must
        # still wait for their own physical boundaries.
        if completed_step_id is None and self._worker_busy:
            return
        for step_id, (step, completions, pending) in tuple(self._pending_native_steps.items()):
            groups = self._worker_groups(completions, pending)
            if pending and groups is pending and all(end > frontier_s for end, _ in pending):
                continue
            future = []
            for end, group in groups:
                if end > frontier_s:
                    future.append((end, group))
                    continue
                self._commit_transfer_completions(step_id, group, notified_at_s=frontier_s)
                if self._native_backend is not None:
                    events = tuple(event for event, _ in group)
                    receipt = self._native_backend.complete_kv_transfers(
                        tuple(event.ready_event for event in events), time_s=frontier_s)
                    if self.native_copy_consumer is not None:
                        self.native_copy_consumer(self._native_backend, events, receipt, notified_at_s=frontier_s)
                    self.apply_completed_simple_cpu_releases(
                        self._native_backend.take_modeled_simple_cpu_releases())
            if not future and step_id in self._completed_native_steps:
                self._commit_step_releases(step)
                del self._pending_native_steps[step_id]
                self._completed_native_steps.remove(step_id)
            elif completions:
                # These are the same in-flight copies. A later worker poll
                # only needs each direction's last physical completion time.
                # Drop retired groups immediately and keep the original poll
                # order for preemption checks and bounded observations.
                remaining = (future[0][1] if len(future) == 1 else
                             tuple(item for _, group in future for item in group))
                immutable = not _BYPASS_REUSE.get() and all(
                    type(event) is KVCacheEvent and type(completion) is KVCacheTransferCompletion
                    and all(type(item) is KVCachePhysicalTransferCompletion
                            and type(item.end_time_s) in (int, float) for item in completion.physical_transfers)
                    for event, completion in remaining)
                self._pending_native_steps[step_id] = (step, remaining, tuple(future) if immutable else None)

    def prepare_independent_decode_step(self, backend_step):
        """Apply the actual ordered capacity events of a transfer-free step.

        The actual request metadata must show that prefix admission has
        already completed. Transfers, preemption and replay keep their
        ordinary sequential completion boundary.
        """
        if (self._cursor is not None or self._manager.fixed_prefix_hbm_percent is None
                or not _transfer_free_decode_step(backend_step)):
            raise ValueError("independent fixed-tier step requires actual transfer-free decode")
        prepared, transfers = self.prepare_step(backend_step)
        if transfers:
            raise RuntimeError("independent decode introduced a transfer intent")
        for event in prepared.kv_cache_events:
            if event.action is KVCacheAction.RELEASE and event.tier != "host":
                self._manager.apply_capacity_event(event)
        return prepared

    def apply_completed_simple_cpu_releases(
        self, events: tuple[KVCacheEvent, ...],
    ) -> None:
        for event in events:
            if event.action is not KVCacheAction.RELEASE or event.tier != "hbm":
                raise ValueError("completed SimpleCPU release must retire HBM")
            self._manager.apply_capacity_event(event)

    def finish(self, *, native_connector: bool = False,
               observation_end_time_s: float | None = None) -> SimulationKVOffload:
        if self._cursor is not None:
            self._cursor.assert_exhausted()
        if (not native_connector and not self._saw_transfer_intent
                and self._manager.fixed_prefix_hbm_percent is None):
            raise NotImplementedError(
                "modeled Host KV offload requires explicit framework "
                "load/evict lifecycle intents")
        if observation_end_time_s is not None:
            if not native_connector or not self._defer_native_completion:
                raise ValueError("bounded Host state requires a native deferred lifecycle")
            self.advance_native_frontier(observation_end_time_s)
        else:
            if self._pending_native_steps:
                raise RuntimeError("complete Host run still has pending native steps")
            self._manager.assert_quiescent()
        final_tier_state = self._manager.manifest()
        pending = tuple(SimulationKVCacheTransfer(step_id, event, completion)
            for step_id, (_, completions, _) in self._pending_native_steps.items()
            for event, completion in completions)
        return SimulationKVOffload(
            tuple(self._transfers),
            final_tier_state,
            None if self._replay is None else self._replay.manifest(),
            mode=("native_simple_cpu" if native_connector else "fixed_prefix_tier_replay"
                if self._manager.fixed_prefix_hbm_percent is not None
                else "modeled_host_kv_serial"),
            validation_status=final_tier_state["validation_status"],
            observation_end_time_s=observation_end_time_s, pending_transfers=pending,
        )



def _validate_dp_backend_placement(backend, pool, model, *, vllm_model_runner=None):
    import re

    from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLMSchedulerRuntimeInfo
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_model, pipeline_layer_ranges_for_plan

    config = pool.parallel_plan.config
    size = config.data_parallel_size
    if isinstance(backend, VLLMBackend):
        if backend.data_parallel_size != size:
            raise ValueError("native DP Scheduler replica count disagrees with physical deployment")
        # Legacy/injected single-replica control planes do not expose the
        # native0.30 receipt. They retain their existing validation path.
        if size == 1 and not backend.has_runtime_info:
            if vllm_model_runner is not None:
                raise ValueError("ordinary V2 model runner requires a native 0.30 Scheduler receipt")
            return
        info = backend.runtime_info
        if isinstance(info, VLLMSchedulerRuntimeInfo):
            if vllm_model_runner is not None:
                raise ValueError("ordinary V2 model runner requires a native 0.30 Scheduler receipt")
            if (info.version != "0.11.0" or info.backend_role != backend.config.role
                    or backend_phase(info.backend_role) != worker_role_phase(pool.role)
                    or worker_role_operator_group(info.backend_role) != worker_role_operator_group(pool.role)
                    or info.model_config_sha256 != model.config_sha256
                    or info.effective_tensor_parallel_size != config.tensor_parallel_size
                    or info.effective_pipeline_parallel_size != config.pipeline_parallel_size
                    or info.effective_expert_parallel != config.enable_expert_parallel):
                raise ValueError("native 0.11 Scheduler model, role or parallelism disagrees with physical deployment")
            if ((info.max_num_batched_tokens, info.max_num_seqs, info.num_kv_blocks, info.kv_block_size_tokens)
                    != (backend.config.max_batched_tokens, backend.config.max_requests,
                        backend.config.num_kv_blocks, backend.config.kv_block_size_tokens)):
                raise ValueError("native 0.11 Scheduler batch or KV limits disagree with backend capacity")
            # 0.11 allocates each stage using the model's PP partition. The
            # Scheduler tensor list describes only the largest KV stage.
            ranges = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
            if (ranges != pipeline_layer_ranges_for_model(model, config.pipeline_parallel_size)
                    or not 0 <= info.scheduler_pipeline_stage_rank < len(ranges)
                    or ranges[info.scheduler_pipeline_stage_rank] != (
                        info.scheduler_pipeline_stage_layer_start, info.scheduler_pipeline_stage_layer_end)):
                raise ValueError("native 0.11 Scheduler KV layer ownership disagrees with physical deployment")
            return
        if size == 1 and (not isinstance(info, dict) or "version" not in info or info["version"] != "0.30.0"):
            if vllm_model_runner is not None:
                raise ValueError("ordinary V2 model runner requires a native 0.30 Scheduler receipt")
            return
        if "sync_tp8_decode_reference_sha256" in info and pool.hardware_id != "nvidia_h200":
            raise ValueError("synchronous TP8 decode Host timing requires an H200 pool")
        replicas = info["replicas"] if size > 1 else (info,)
        for replica in replicas:
            runner = replica["ordinary_vllm_model_runner"] if "ordinary_vllm_model_runner" in replica else None
            # RuntimeInputs uses None for the legacy Forward. The Scheduler
            # may now explicitly pin V1 instead of using SDK auto-selection.
            if runner != vllm_model_runner and not (runner == "v1" and vllm_model_runner is None):
                raise ValueError("ordinary V2 model runner must agree between the native Scheduler and workload")
        expected_ranges = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
        expected_partition = tuple(end - first for first, end in expected_ranges)
        if (len(replicas) != size or info["model_config_sha256"] != model.config_sha256
                or any(replica["model_config_sha256"] != model.config_sha256
                    or replica["effective_tensor_parallel_size"] != config.tensor_parallel_size
                    or replica["effective_pipeline_parallel_size"] != config.pipeline_parallel_size
                    for replica in replicas)):
            raise ValueError("native Scheduler model or TP/PP geometry disagrees with physical deployment")
        if config.pipeline_parallel_size == 1:
            return
        for replica in replicas:
            fields = ("effective_pipeline_layer_ranges", "effective_pipeline_layer_partition",
                "native_worker_cache_owners_by_rank", "mtp_num_speculative_tokens")
            if any(field not in replica for field in fields):
                raise ValueError("native Scheduler is missing actual PP layer ownership")
            if (tuple(tuple(bounds) for bounds in replica["effective_pipeline_layer_ranges"]) != expected_ranges
                    or tuple(replica["effective_pipeline_layer_partition"]) != expected_partition):
                raise ValueError("native Scheduler actual PP layer ownership disagrees with physical deployment")
            owners = replica["native_worker_cache_owners_by_rank"]
            if len(owners) != config.tensor_parallel_size * config.pipeline_parallel_size:
                raise ValueError("native Scheduler cache owners must cover every local TP/PP rank")
            for rank, names in enumerate(owners):
                stage = rank // config.tensor_parallel_size
                first, end = expected_ranges[stage]
                expected_layers = set(range(first, end))
                if stage == config.pipeline_parallel_size - 1 and replica["mtp_num_speculative_tokens"]:
                    if model.model_type == 'deepseek_v4' and replica['speculative_method'] == 'dspark':
                        if (replica['mtp_num_speculative_tokens'] != 5
                                or tuple(replica['dspark_draft_layer_indices']) != tuple(range(model.num_hidden_layers,model.num_hidden_layers+3))):
                            raise ValueError('native DSpark Scheduler must retain all three final-stage cache owners')
                        expected_layers.update(replica['dspark_draft_layer_indices'])
                    elif model.model_type == 'deepseek_v4' and replica['speculative_method'] != 'mtp':
                        raise ValueError('native V4 Scheduler requires ordinary MTP or DSpark')
                    else:
                        expected_layers.update(range(model.num_hidden_layers, model.num_hidden_layers + model.num_mtp_layers))
                if model.model_type == "deepseek_v41":
                    from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import v41_worker_cache_names
                    expected_names = v41_worker_cache_names(model, first, end)
                    if (replica["mtp_num_speculative_tokens"] or len(names) != len(expected_names)
                            or set(names) != expected_names):
                        raise ValueError("native Scheduler V4.1 cache components disagree with PP ownership")
                    continue
                layers = set()
                for name in names:
                    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
                    if match is None:
                        raise ValueError("native Scheduler cache owner has no source decoder layer")
                    layers.add(int(match[1]))
                if layers != expected_layers:
                    raise ValueError("native Scheduler actual cache layer owners disagree with physical PP deployment")
    elif size != 1:
        raise NotImplementedError("coordinated DP requires actual per-replica native Scheduler/cache owners")

def validate_workload_emission_parallelism(
    deployment: DeploymentPlan,
    model: ModelConfig,
    *,
    runtime_inputs: RuntimeInputs | None = None,
    program: CompiledOperatorProgram | None = None,
) -> None:
    """Validate the actual rank program and any declared executor inputs."""
    if program is None:
        program = compile_operator_program(model, deployment)
    elif program.deployment is not deployment or program.model is not model:
        raise ValueError("emission requires the current model and deployment")
    if runtime_inputs is not None:
        program.validate_runtime(runtime_inputs)


def _attribute_parallel_phase_wall_time(
        performance_stats, parallel_phase_wall_time_s,
        parallel_execution_wall_time_s) -> None:
    """Share the parallel execution's wall time across its phases.

    Each phase takes the execution wall time in proportion to its own
    measured phase time.  A run that reports no phase time at all cannot be
    attributed, so it fails loud rather than dividing by zero.
    """

    aggregate_phase_s = sum(parallel_phase_wall_time_s.values())
    if aggregate_phase_s <= 0:
        raise RuntimeError(
            "parallel execution reported no phase time")
    for name, value in parallel_phase_wall_time_s.items():
        performance_stats["phase_wall_time_s"][name] += (
            parallel_execution_wall_time_s * value / aggregate_phase_s)


def _new_parallel_accumulators():
    """Create the per-run accumulators the parallel executor fills in.

    The cache-delta accumulator keeps entries, hits and misses for each
    active kernel cache and the phase accumulator one wall-time slot per
    pipeline phase; the step-id map collects each step's parallel results.
    """

    results_by_step_id = {}
    cache_deltas = {
        name: [0, 0, 0]
        for name in ("kernel_lowering", "kernel_cost")
    }
    phase_wall_time_s = {
        name: 0.0
        for name in (
            "workload_construction", "kernel_lowering",
            "kernel_cost", "timeline_construction")
    }
    return results_by_step_id, cache_deltas, phase_wall_time_s


def _with_in_step_transfer_trace(
    schedule_trace: ScheduleTrace,
    simulation_steps: Tuple[SimulationStep, ...],
) -> ScheduleTrace:
    """Project transfer KernelCalls onto the global scheduler time axis."""

    entries_by_step_id = {
        entry.backend_step.schedule.step_id: entry
        for entry in schedule_trace.entries
    }
    if len(entries_by_step_id) != len(schedule_trace.entries):
        raise RuntimeError("schedule trace contains duplicate step IDs")
    transfers = list(schedule_trace.transfers)
    for simulation_step in simulation_steps:
        step_id = simulation_step.backend_step.schedule.step_id
        if step_id not in entries_by_step_id:
            raise RuntimeError(
                f"simulation step {step_id!r} has no schedule trace entry")
        schedule_entry = entries_by_step_id[step_id]
        calls_by_id = {
            call.call_id: call for call in simulation_step.physical_kernel_plan.calls
        }
        intervals_by_id = {
            interval.call_id: interval
            for interval in simulation_step.execution_timeline.intervals
        }
        repeated_trace_node_ids = {
            template_node_id
            for repeat in simulation_step.workload.block_repeats
            for template_node_id, _ in repeat.trace_node_ids
        }

        def append_activation_transfer(node, transfer_id, interval_times):
            calls = tuple(
                call for call in simulation_step.physical_kernel_plan.calls
                if node.node_id in call.source_node_ids
            )
            if len(calls) != 1:
                raise RuntimeError(
                    f"activation transfer {node.node_id!r} lacks one kernel call")
            call = calls[0]
            resource_id = node.attributes["resource_id"]
            if call.resource != resource_id:
                raise RuntimeError(
                    f"activation transfer {node.node_id!r} resource disagrees "
                    "with its kernel resource")
            start_time_s, end_time_s = interval_times
            transfers.append(TransferTraceEntry(
                transfer_id=transfer_id,
                request_ids=tuple(
                    request.request_id
                    for request in simulation_step.backend_step.schedule.requests
                ),
                payload="activation",
                source_pool_id=node.pool_name,
                destination_pool_id=node.attributes["destination_pool"],
                resource_id=resource_id,
                link=node.attributes["link"],
                reserved_resource_ids=call_reserved_resource_ids(call),
                byte_count=node.attributes["bytes"],
                start_time_s=(
                    schedule_entry.start_time_s
                    + schedule_entry.scheduler_plan_cpu_s
                    + schedule_entry.device_queue_wait_s
                    + start_time_s),
                end_time_s=(
                    schedule_entry.start_time_s
                    + schedule_entry.scheduler_plan_cpu_s
                    + schedule_entry.device_queue_wait_s
                    + end_time_s),
            ))

        for node in simulation_step.workload.nodes:
            if node.kind is not OperatorType.AF_ACTIVATION_TRANSFER:
                continue
            if node.node_id in repeated_trace_node_ids:
                continue
            if node.node_id not in calls_by_id or node.node_id not in intervals_by_id:
                raise RuntimeError(
                    f"activation transfer {node.node_id!r} lacks a kernel interval")
            call = calls_by_id[node.node_id]
            interval = intervals_by_id[node.node_id]
            resource_id = node.attributes["resource_id"]
            if (call.resource != resource_id
                    or interval.resource != resource_id):
                raise RuntimeError(
                    f"activation transfer {node.node_id!r} resource disagrees "
                    "with its kernel resource")
            append_activation_transfer(
                node,
                node.node_id,
                (interval.start_time_s, interval.end_time_s),
            )
        timeline_repeats_by_id = {
            repeat.block_id: repeat
            for repeat in simulation_step.execution_timeline.block_repeats
        }
        for workload_repeat in simulation_step.workload.block_repeats:
            if not workload_repeat.trace_node_ids:
                continue
            if workload_repeat.block_id not in timeline_repeats_by_id:
                raise RuntimeError(
                    "activation transfer repeat lacks timeline metadata")
            timeline_repeat = timeline_repeats_by_id[
                workload_repeat.block_id]
            intervals_by_call_id = dict(timeline_repeat.call_intervals)
            for template_node_id, logical_node_ids in (
                    workload_repeat.trace_node_ids):
                node = simulation_step.workload.node(template_node_id)
                calls = tuple(
                    call for call in simulation_step.physical_kernel_plan.calls
                    if template_node_id in call.source_node_ids
                )
                if len(calls) != 1:
                    raise RuntimeError(
                        "repeated activation transfer must lower to one call")
                call_id = calls[0].call_id
                if call_id not in intervals_by_call_id:
                    raise RuntimeError(
                        "repeated activation transfer lacks occurrence times")
                occurrence_intervals = intervals_by_call_id[call_id]
                if len(logical_node_ids) != len(occurrence_intervals):
                    raise RuntimeError(
                        "activation transfer identities and intervals disagree")
                for transfer_id, interval_times in zip(
                        logical_node_ids, occurrence_intervals, strict=True):
                    append_activation_transfer(
                        node, transfer_id, interval_times)
    simulation_steps_by_id = {
        step.backend_step.schedule.step_id: step
        for step in simulation_steps
    }
    if set(simulation_steps_by_id) != set(entries_by_step_id):
        raise RuntimeError(
            "simulation steps and schedule trace entries disagree")
    effective_entries = tuple(
        ScheduleTraceEntry(
            simulation_steps_by_id[
                entry.backend_step.schedule.step_id].backend_step,
            entry.start_time_s,
            entry.end_time_s,
            entry.timing_mode,
            entry.scheduler_plan_cpu_s,
            entry.scheduler_update_cpu_s,
            entry.execution_wall_s,
            entry.device_queue_wait_s,
            entry.completion_queue_wait_s,
        )
        for entry in schedule_trace.entries
    )
    return ScheduleTrace(
        effective_entries,
        schedule_trace.route_decisions,
        sorted(
            transfers,
            key=lambda transfer: (
                transfer.start_time_s,
                transfer.transfer_id,
            ),
        ),
        admissions=schedule_trace.admissions,
    )


def _emit_weight_placements(config, consumer, v4_weight_storage_profile):
    """Emit the same optional startup inventory for either simulation root."""
    if v4_weight_storage_profile is not None and consumer is None:
        raise ValueError("weight storage profile requires a placement consumer")
    if consumer is not None:
        if not callable(consumer):
            raise TypeError("weight placement consumer must be callable")
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.model_residency import deployment_weight_placements
        consumer(deployment_weight_placements(config.model, config.deployment,
            v4_weight_storage_profile=v4_weight_storage_profile,
            model_execution_version=config.runtime_inputs.model_execution_version))


def _h200_a3b_non_graph_delay_enabled(config, pool, scheduler_depth):
    model = config.model
    parallelism = pool.parallel_plan.config
    graph = config.runtime_inputs.graph_execution
    return (
        pool.hardware_id == "nvidia_h200"
        and config.compute == "two_step"
        and is_validated_qwen3_moe_ep2_model_scope(model)
        and (model.num_hidden_layers, model.hidden_size, model.moe_intermediate_size,
             model.num_experts, model.num_experts_per_tok) == (48, 2048, 768, 128, 8)
        and parallelism.is_rank_local
        and parallelism.tensor_parallel_size == parallelism.expert_parallel_size == 2
        and parallelism.pipeline_parallel_size == 1
        and len(set(pool.node_ids)) <= 1
        and config.runtime_inputs.model_execution_version == "vllm_0_30_0"
        and config.runtime_inputs.vllm_model_runner == "v2"
        and config.vllm_executor_backend == "mp"
        and scheduler_depth == 2
        and config.timing_mode == "device_plus_launch_plus_scheduler"
        and graph.configured_mode == "FULL_AND_PIECEWISE"
        and graph.capture_sizes[-1] == H200_A3B_GRAPH_LIMIT
    )


def _apply_h200_a3b_non_graph_delay(schedule, duration_s, worker_host_s, affected_steps):
    if affected_steps is None or schedule.token_count <= H200_A3B_GRAPH_LIMIT:
        return duration_s, worker_host_s
    # User-authorized default for the measured A3B scope. Apply the cumulative
    # arrival wait once to both release times on the same batch timeline.
    affected_steps.append({"step_id": schedule.step_id, "scheduled_tokens": schedule.token_count})
    delay_s = H200_A3B_NON_GRAPH_DELAY_MS / 1000
    return duration_s + delay_s, worker_host_s + delay_s


class Simulation:
    """Single-use composition root that owns and closes its backend."""

    def __init__(
        self,
        config: SimulationConfig,
        backend: SchedulerBackend,
        hardware_by_id: Mapping[str, object],
        kv_cache_tier_manager: Optional[KVCacheTierManager] = None,
        kv_lifecycle_replay: Optional[KVLifecycleReplay] = None,
        scheduler_runtime_sha256: Optional[str] = None,
        progress_callback: Optional[Callable[[BackendStep, float], None]] = None,
        streaming_step_consumer: Optional[
            Callable[[SimulationStep, ScheduleTraceEntry], None]
        ] = None,
        streaming_step_projector: Optional[Callable[[SimulationStep], object]] = None,
        streaming_prehashed_step_consumer: Optional[Callable[..., None]] = None,
        weight_placement_consumer: Optional[Callable[[tuple[dict, ...]], None]] = None,
        v4_weight_storage_profile: Optional[str] = None,
        adaptive_tail_workers: Optional[Callable[[], int]] = None,
        *, memory_backend=None, streaming_inflight_step_consumer=None,
    ) -> None:
        if memory_backend is not None and (kv_cache_tier_manager is not None or kv_lifecycle_replay is not None):
            raise NotImplementedError("HBFrame Serving does not support Midlayer Host KV offload")
        self.streaming_inflight_step_consumer = streaming_inflight_step_consumer
        self.memory_backend = memory_backend
        self.config = config
        self.backend = backend
        self.hardware_by_id = dict(hardware_by_id)
        self._adaptive_tail_workers = adaptive_tail_workers
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
        self._modeled_simple_cpu = isinstance(backend, VLLMBackend) and backend.uses_simple_cpu
        if self._modeled_simple_cpu and (kv_cache_tier_manager is None or kv_lifecycle_replay is not None):
            raise ValueError("native SimpleCPU requires its own Host tier manager without lifecycle replay")
        self._v4_retained_source = is_v4_declared_initial_colocated_source_scope(
            config.deployment, config.model, config.runtime_inputs)
        self._v4_offload = self._v4_retained_source and self._modeled_simple_cpu
        self._v4_declared_initial = (self._v4_retained_source
            and kv_cache_tier_manager is None and kv_lifecycle_replay is None
            and isinstance(backend, VLLMBackend)
            and any(backend.uses_pd_prefix(request) for request in config.requests))
        if (not self._modeled_simple_cpu and (kv_cache_tier_manager is not None or kv_lifecycle_replay is not None)
                and any(request.prompt_token_ids is not None for request in config.requests)):
            raise NotImplementedError("token identity replay does not support external KV tiers/lifecycle")
        self.kv_cache_tier_manager = kv_cache_tier_manager
        self.kv_lifecycle_replay = kv_lifecycle_replay
        self.scheduler_runtime_sha256 = scheduler_runtime_sha256
        self.progress_callback = progress_callback
        self.streaming_step_consumer = streaming_step_consumer
        self.streaming_step_projector = streaming_step_projector
        self.streaming_prehashed_step_consumer = (
            streaming_prehashed_step_consumer)
        self._has_run = False
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("Simulation progress callback must be callable")
        if (streaming_step_consumer is not None
                and not callable(streaming_step_consumer)):
            raise TypeError(
                "Simulation streaming step consumer must be callable")
        if (config.step_retention == "full"
                and streaming_step_consumer is not None):
            raise ValueError(
                "full step retention cannot use a streaming step consumer")
        if (config.step_retention == "streaming_aggregate"
                and streaming_step_consumer is None):
            raise ValueError(
                "streaming aggregate retention requires a step consumer")
        if ((streaming_step_projector is None)
                != (streaming_prehashed_step_consumer is None)):
            raise ValueError(
                "parallel streaming projection and consumption must be "
                "configured together")
        if (config.deployment.mode != "colocated"
                or len(config.deployment.worker_pools) != 1):
            raise ValueError(
                "Simulation requires exactly one colocated scheduler pool; "
                "use MultiSimulation for routed or multi-pool deployments")
        pool_name = next(iter(config.deployment.worker_pools))
        _validate_dp_backend_placement(backend, config.deployment.worker_pools[pool_name], config.model,
            vllm_model_runner=config.runtime_inputs.vllm_model_runner)
        if backend.config.pool_name != pool_name:
            raise ValueError(
                "backend pool does not match the single deployment pool")
        config.runtime_inputs.expert_routing.assert_scheduler_config(
            pool_name=pool_name,
            scheduler_config_sha256=backend_config_sha256(backend.config),
        )
        pool = config.deployment.worker_pools[pool_name]
        self._h200_a3b_delay_steps = None
        if (isinstance(backend, VLLMBackend) and memory_backend is None
                and _h200_a3b_non_graph_delay_enabled(
                    config, pool, backend.config.scheduler_pipeline_depth)):
            self._h200_a3b_delay_steps = []
        if (backend_phase(backend.config.role) != worker_role_phase(pool.role)
                or worker_role_operator_group(backend.config.role)
                != worker_role_operator_group(pool.role)):
            raise ValueError(
                f"backend {pool_name!r} role {backend.config.role!r} "
                f"does not match deployment role {pool.role!r}")
        if (kv_cache_tier_manager is not None
                and not isinstance(
                    kv_cache_tier_manager, KVCacheTierManager)):
            raise TypeError(
                "Simulation KV cache tier manager must be "
                "KVCacheTierManager or null")
        if (kv_lifecycle_replay is not None
                and not isinstance(kv_lifecycle_replay, KVLifecycleReplay)):
            raise TypeError(
                "Simulation KV lifecycle replay must be "
                "KVLifecycleReplay or null")
        if (kv_lifecycle_replay is not None
                and kv_cache_tier_manager is None):
            raise ValueError(
                "KV lifecycle replay requires a tier lifecycle manager")
        if (kv_lifecycle_replay is None
                and scheduler_runtime_sha256 is not None):
            raise ValueError(
                "Scheduler runtime SHA256 is only valid with a KV "
                "lifecycle replay")
        if (kv_lifecycle_replay is not None
                and scheduler_runtime_sha256 is None):
            raise ValueError(
                "KV lifecycle replay requires a Scheduler runtime SHA256")
        if kv_cache_tier_manager is not None:
            if pool.kv_cache is None:
                raise ValueError(
                    "KV cache tier manager requires a deployment cache plan")
            if kv_cache_tier_manager.config != pool.kv_cache:
                raise ValueError(
                    "KV cache tier manager config disagrees with deployment")
        if kv_lifecycle_replay is None:
            kv_lifecycle_cursor = None
        else:
            kv_lifecycle_cursor = kv_lifecycle_replay.bind(
                config.model,
                config.deployment,
                config.requests,
                backend.config,
                scheduler_runtime_sha256,
            )
        if kv_cache_tier_manager is None:
            self._kv_lifecycle = None
        else:
            self._kv_lifecycle = _BoundKVLifecycle(
                kv_cache_tier_manager,
                kv_lifecycle_replay,
                kv_lifecycle_cursor,
                owner_pool_name=pool.name,
                owner_ranks=tuple(sorted(pool.ranks)),
                allow_independent_preemption=(self._modeled_simple_cpu or
                    _is_validated_host_kv_independent_preemption_scope(
                        config, backend.config, kv_lifecycle_replay)),
                defer_native_completion=self._modeled_simple_cpu,
                native_backend=backend if self._modeled_simple_cpu else None,
            )
        validate_workload_emission_parallelism(
            config.deployment,
            config.model,
            runtime_inputs=config.runtime_inputs,
            program=config.operator_program,
        )
        config.operator_program.validate_device_bindings(self.hardware_by_id, config.compute,
            config.runtime_inputs, launch_strategy=config.launch)
        if self._modeled_simple_cpu:
            backend.bind_simple_cpu(pool, kv_cache_tier_manager)
        _emit_weight_placements(config, weight_placement_consumer, v4_weight_storage_profile)

    def _async_output_release(self) -> str:
        """HWSpec-declared release semantics for this pool's async outputs."""

        pool_name = self.backend.config.pool_name
        worker_pools = self.config.deployment.worker_pools
        if pool_name not in worker_pools:
            raise KeyError(
                f"deployment has no worker pool named {pool_name!r}")
        hardware_id = worker_pools[pool_name].hardware_id
        if hardware_id not in self.hardware_by_id:
            raise KeyError(f"no HWSpec for hardware {hardware_id!r}")
        release = self.hardware_by_id[hardware_id].async_output_release
        if release is None:
            raise ValueError(
                "Serving requires features.async_output_release in the HWSpec "
                f"of {hardware_id!r}")
        return release

    @property
    def h200_a3b_non_graph_wait(self) -> dict | None:
        if self._h200_a3b_delay_steps is None:
            return None
        return {
            "step_delay_ms": H200_A3B_NON_GRAPH_DELAY_MS,
            "graph_token_limit": H200_A3B_GRAPH_LIMIT,
            "affected_steps": [dict(step) for step in self._h200_a3b_delay_steps],
            "source": "Median cumulative collective wait in 11 H200 A3B Serving batches",
        }

    @experiment_cache_scope()
    def run(self) -> SimulationResult | StreamingSimulationResult:
        if self._has_run:
            raise RuntimeError("Simulation instances are single-use")
        self._has_run = True
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend, _NativeVLLMControlPlane
        bounded = self.config.observation_end_time_s is not None
        if bounded:
            _validate_observation_backend(self.backend, self.config.timing_mode)
            if not callable(self.streaming_inflight_step_consumer):
                raise ValueError("finite observations require an explicit inflight resource consumer")
            if (self._kv_lifecycle is not None or self.memory_backend is not None
                    or self.streaming_step_projector is not None or self.config.runtime_inputs.glm_loop is not None):
                raise NotImplementedError("finite single-pool observations require individual native steps")
        elif self.streaming_inflight_step_consumer is not None:
            raise ValueError("inflight consumer requires an observation end")
        pool = self.config.deployment.worker_pools[self.backend.config.pool_name]
        if (pool.parallel_plan.config.pipeline_parallel_size > 1
                and self.backend.config.scheduler_pipeline_depth > 1):
            raise NotImplementedError("native pipeline batch progression requires MultiSimulation")
        loop_state = None
        if self.config.runtime_inputs.glm_loop is not None:
            from astermind.engine.compute.uni3sim.src.serving.workload.glm_loop import GLMLoopWindowState
            runtime = self.config.runtime_inputs
            backend = self.backend.config
            if (backend.scheduler_pipeline_depth != 1
                    or backend.max_requests != runtime.symbolic_source_max_requests
                    or backend.max_batched_tokens != runtime.symbolic_source_max_batched_tokens
                    or self._kv_lifecycle is not None or self.config.closed_loop_client_count is not None
                    or any(request.prefix_hit_tokens != 0 for request in self.config.requests)):
                raise ValueError("GLM loop requires matching limits, synchronous request-private caches and open-loop arrivals")
            loop_state = GLMLoopWindowState(runtime.glm_loop, max_requests=backend.max_requests,
                max_batched_tokens=backend.max_batched_tokens)
        source_memory = SourceActivationMemoryAccumulator(rank_pools={str(rank): pool.name
            for pool in self.config.deployment.worker_pools.values() for rank in pool.ranks})
        retain_full_steps = self.config.step_retention == "full"
        simulation_steps = []
        replayed_invocations = set()
        pending_streaming_steps = {}
        streamed_step_count = 0
        streamed_kernel_call_count = 0
        streamed_step_timings = []
        graph_execution_by_step = {}
        (parallel_results_by_step_id, parallel_cache_deltas,
         parallel_phase_wall_time_s) = _new_parallel_accumulators()
        parallel_worker_count = 0
        self._adaptive_tail_grants = []
        self._adaptive_tail_pool = None
        parallel_step_count = 0
        parallel_execution_wall_time_s = 0.0
        execution = ServingExecutionContext(
            self.config.model,
            self.config.deployment,
            self.hardware_by_id,
            self.config.launch,
            self.config.compute,
            self.config.runtime_inputs,
            cache_policy=self.config.cache_policy,
            operator_program=self.config.operator_program,
            step_request_bound=_execution_request_bound(self.config, (self.backend,)),
            _glm_draft_fits_pools=_glm_draft_fits_pools(self.config, (self.backend,)),
            _v3_query_tokens=(_v3_query_tokens(self.config, (self.backend,))
                if self.progress_callback is None and self._kv_lifecycle is None and self.memory_backend is None
                and self.streaming_step_projector is None and self._adaptive_tail_workers is None else {}),
            trace_memory_accesses=self.config.trace_memory_accesses,
            host_launch_profiles=self.config.host_launch_profiles,
            host_runtime_prepare_profiles=self.config.host_runtime_prepare_profiles,
            runtime_prepare_event_builder=self.config.runtime_prepare_event_builder,
            materialize_timeline_details=(retain_full_steps or self.config.record_execution_timeline),
            model_source_inputs_by_step=self.config.model_source_inputs_by_step,
            collect_source_state=self.config.collect_source_state,
            memory_backend=self.memory_backend,
        )
        collection_window = _StreamingCollectionWindow(self.config, memory_backend=self.memory_backend)

        if self._v4_offload:
            self._kv_lifecycle.native_copy_consumer = execution.complete_v4_page_copies
        dma_calendar = ExecutionResourceCalendar() if self._modeled_simple_cpu else None
        external_events = (self.memory_backend.serving_events
            if hasattr(self.memory_backend, "serving_events") else None)

        @metadata_collection_scope()
        def step_duration(backend_step, *, origin_time_s=0.0,
                          device_floor_s=0.0, return_worker_service=False):
            if self._kv_lifecycle is None:
                if any(
                        event.action in (
                            KVCacheAction.LOAD, KVCacheAction.EVICT,
                            KVCacheAction.STORE)
                        for event in backend_step.kv_cache_events):
                    raise ValueError(
                        "KV load/evict events require a tier lifecycle manager")
                transfer_events = ()
            else:
                backend_step, transfer_events = (
                    self._kv_lifecycle.prepare_step(backend_step))
            if self._v4_offload:
                for row in backend_step.schedule.requests:
                    if row.content_prefix_hit_tokens:
                        facts, generations = self.backend.scheduled_v4_prefix(
                            backend_step.schedule.step_id, row.request_id)
                        if facts.actual_hit_tokens != row.content_prefix_hit_tokens:
                            raise ValueError("V4 receiver prefix differs from its actual scheduled boundary")
                        execution.validate_v4_native_prefix_source(facts, generations)
                        execution.adopt_v4_admitted_prefix_input(facts, backend=self.backend,
                            admission_credential=self.backend._v4_admitted_prefix_credential(facts))
            components = execution.execute_step(
                backend_step.schedule,
                origin_time_s=origin_time_s,
                device_floor_s=device_floor_s,
                shared_resource_calendar=dma_calendar,
                kv_cache_events=backend_step.kv_cache_events,
                embedding_token_ids=backend_step.embedding_token_ids,
                model_source_inputs=backend_step.model_source_inputs,
                worker_request_state=backend_step.worker_request_state,
                require_timeline_details=bool(transfer_events),
            )
            # Bound decode programs can share the collection window even
            # when the caller requests detailed timing for each callback.
            cached_decode = (not retain_full_steps
                and self._kv_lifecycle is None
                and execution.recorded_source_program_bound
                and backend_step.schedule.token_count > 0
                and all(request.phase == "decode" and request.scheduled_tokens == 1
                    and request.mtp_proposer_mode == "disabled" for request in backend_step.schedule.requests)
                and self.config.runtime_inputs.graph_execution.resolve(
                    backend_step.schedule.token_count, uniform_decode=True).runtime_mode == "FULL")
            collection_window.observe(backend_step.schedule, bound_decode=cached_decode,
                bound_source=execution._step_reuse.last.step_operator_graph[0],
                completed_steps=streamed_step_count, lifecycle=self._kv_lifecycle)
            workload = components.workload
            replayed_invocations.update(_replayed_invocations(self.config.runtime_inputs, workload))
            physical_kernel_plan = components.physical_kernel_plan
            predictions = components.predictions
            execution_timeline = components.execution_timeline
            simulation_step = SimulationStep(
                backend_step=backend_step,
                workload=workload,
                physical_kernel_plan=physical_kernel_plan,
                predictions=predictions,
                execution_timeline=execution_timeline,
                source_activation_memory=components.source_activation_memory,
                source_state_summary=components.source_state_summary,
                graph_execution=components.graph_execution,
            )
            if components.source_activation_memory is not None:
                source_memory.consume_step(backend_step.schedule,
                    self.config.deployment.worker_pools[backend_step.schedule.pool_name], components.source_activation_memory)
            project_immediately = (not retain_full_steps and self._kv_lifecycle is None
                and not self.config.collect_source_state
                and self.config.timing_mode == "device_only"
                and self.streaming_step_projector is not None)
            if retain_full_steps:
                simulation_steps.append(simulation_step)
            elif not project_immediately:
                step_id = backend_step.schedule.step_id
                if step_id in pending_streaming_steps:
                    raise RuntimeError(
                        "streaming simulation received a duplicate pending step")
            if self._kv_lifecycle is not None:
                self._kv_lifecycle.complete_step(
                    backend_step,
                    transfer_events,
                    workload,
                    physical_kernel_plan,
                    predictions,
                    execution_timeline,
                )
            if project_immediately:
                step_id = backend_step.schedule.step_id
                if step_id in parallel_results_by_step_id:
                    raise RuntimeError("streaming projection received a duplicate pending step")
                # Project the complete immutable execution contract now. The
                # consumer still binds its actual virtual completion interval
                # later, exactly like the existing parallel-tail protocol.
                # Keeping the full IR alive until that callback is unnecessary.
                parallel_results_by_step_id[step_id] = _ParallelStepExecution(
                    execution_timeline.duration_s,
                    self.streaming_step_projector(simulation_step),
                    physical_kernel_plan.logical_call_count, bool(physical_kernel_plan.block_repeats),
                    {}, {}, None, graph_execution=simulation_step.graph_execution)
            duration = simulation_step.worker_duration_s(async_dma=self._modeled_simple_cpu)
            if not retain_full_steps and not project_immediately:
                pending_streaming_steps[step_id] = (simulation_step, duration)
            if return_worker_service:
                return duration, execution_timeline.worker_host_wall_s
            return duration

        @_streaming_metadata_scope(retain_full_steps)
        def on_step_complete(backend_step, virtual_time_s):
            nonlocal streamed_step_count, streamed_kernel_call_count
            if (self.config.runtime_inputs.v4_nextn_num_speculative_tokens
                    or self._v4_retained_source and not (self._v4_declared_initial or self._v4_offload)):
                execution.ack_v4_nextn_source_completion(
                    backend_step.schedule, completion_time_s=virtual_time_s)
            if loop_state is not None:
                loop_state.complete(backend_step.schedule)
            if external_events is not None:
                external_events.finish_step(backend_step, virtual_time_s)
            if self._modeled_simple_cpu:
                if self._kv_lifecycle is None:
                    raise RuntimeError("modeled SimpleCPU lost its tier lifecycle")
                self._kv_lifecycle.advance_native_frontier(virtual_time_s,
                    completed_step_id=backend_step.schedule.step_id)
                self._kv_lifecycle.apply_completed_simple_cpu_releases(
                    self.backend.take_modeled_simple_cpu_releases())
            step_id = backend_step.schedule.step_id
            if step_id in parallel_results_by_step_id:
                parallel_result = parallel_results_by_step_id.pop(step_id)
                # Immediate projections already ran on the parent executor.
                if parallel_result.step_reuse is not None:
                    execution._step_reuse.record(parallel_result.step_reuse)
                    replayed_invocations.update(parallel_result.replayed_invocations)
                if parallel_result.source_activation_memory is not None:
                    source_memory.consume_step(backend_step.schedule,
                        self.config.deployment.worker_pools[backend_step.schedule.pool_name], parallel_result.source_activation_memory)
                entry = ScheduleTraceEntry(
                    backend_step,
                    virtual_time_s - parallel_result.duration_s,
                    virtual_time_s,
                )
                completion_time_s = virtual_time_s
                arguments = (
                    backend_step,
                    entry,
                    parallel_result.execution_contract_digest,
                    parallel_result.logical_kernel_call_count,
                    parallel_result.compact,
                )
                if parallel_result.state_audit_snapshot is None:
                    self.streaming_prehashed_step_consumer(*arguments)
                else:
                    self.streaming_prehashed_step_consumer(
                        *arguments, parallel_result.state_audit_snapshot)
                if self.config.runtime_inputs.graph_execution.device_version is not None:
                    graph_execution_by_step[step_id] = parallel_result.graph_execution
                if parallel_result.step_timing is not None:
                    streamed_step_timings.append(parallel_result.step_timing)
                streamed_step_count += 1
                streamed_kernel_call_count += (
                    parallel_result.logical_kernel_call_count)
                if self.progress_callback is not None:
                    self.progress_callback(backend_step, completion_time_s)
                return
            if not retain_full_steps:
                pending_streaming_step, entry = _finish_streaming_step(
                    pending_streaming_steps, backend_step, virtual_time_s, async_dma=self._modeled_simple_cpu)
                completion_time_s = virtual_time_s
                self.streaming_step_consumer(
                    pending_streaming_step, entry)
                if self.config.runtime_inputs.graph_execution.device_version is not None:
                    graph_execution_by_step[step_id] = pending_streaming_step.graph_execution
                if self.config.timing_mode != "device_only":
                    timeline = pending_streaming_step.execution_timeline
                    streamed_step_timings.append(StreamingStepTiming(
                        step_id,
                        timeline.predicted_device_time_s,
                        timeline.launch_cpu_time_s,
                        timeline.launch_critical_path_s,
                        timeline.host_device_overlap_s,
                        timeline.eager_dispatch_count,
                        timeline.graph_replay_count,
                        timeline.launch_kinds,
                    ))
                streamed_step_count += 1
                streamed_kernel_call_count += (
                    pending_streaming_step.physical_kernel_plan.logical_call_count)
            completion_time_s = virtual_time_s
            if self.progress_callback is not None:
                self.progress_callback(backend_step, completion_time_s)

        def normalize_capture_history(backend_step, result):
            if not self.config.runtime_inputs.graph_execution.enabled:
                return result
            report = result.source_activation_memory
            if not isinstance(report, Mapping) or not isinstance(report["ranks"], Mapping):
                raise TypeError("parallel capture history requires per-rank source memory")
            ranks = {}
            changed = False
            for rank, facts in report["ranks"].items():
                if "source_captures" in facts:
                    raise NotImplementedError("parallel capture history requires one capture per rank")
                if "source_capture" not in facts:
                    ranks[rank] = facts
                    continue
                capture = facts["source_capture"]
                key = (backend_step.schedule.pool_name, int(rank), capture["key"])
                static_ports = capture["static_ports"]
                replay = key in execution._source_capture_ports
                if replay and execution._source_capture_ports[key] != static_ports:
                    raise RuntimeError("parallel source capture changed static input/output identity or typed extent")
                if not replay:
                    execution._source_capture_ports[key] = static_ports
                updated = {**capture, "logical_replay": replay}
                changed = changed or updated != capture
                ranks[rank] = {**facts, "source_capture": updated}
            if not changed:
                return result
            receipt = result.graph_execution
            if receipt is not None:
                receipt = {**receipt, "regions": [
                    {**region, "replay": ranks[str(region["rank"])]["source_capture"]["logical_replay"]}
                    for region in receipt["regions"]]}
            return replace(result, graph_execution=receipt, source_activation_memory={**report, "ranks": ranks})

        def execute_fixed_source_segment(remaining):
            """Execute one actual transfer-free decode segment completely."""
            nonlocal parallel_worker_count, parallel_step_count, parallel_execution_wall_time_s
            if not remaining:
                return
            independent = all(_transfer_free_decode_step(step) for step in remaining)
            available_bytes = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            memory_worker_limit = max(
                1, (available_bytes - 64 * 1024 ** 3) // (2 * 1024 ** 3))
            workers = min(
                _apply_tail_worker_limit(
                    self.config.execution_workers,
                    len(os.sched_getaffinity(0)),
                    memory_worker_limit,
                ),
                len(remaining),
            )
            if (_BYPASS_REUSE.get() or not independent or workers < 2
                    or not _fixed_source_segment_fits(execution._source_program_cache, remaining)
                    or (self.config.runtime_inputs.symbolic_workspace_initial_capacity_bytes is not None
                        and execution._independent_decode_workspace_capacities(remaining[0].schedule) is None)):
                for step in remaining:
                    yield step, step_duration(step)
                return
            if self._kv_lifecycle is None:
                raise RuntimeError("fixed-source tail lost its actual KV lifecycle")
            self._kv_lifecycle._manager.assert_quiescent()
            # Actual ALLOCATE/RELEASE events retain native order and capacity
            # validation. There are no outstanding transfers at this boundary.
            remaining = tuple(self._kv_lifecycle.prepare_independent_decode_step(step) for step in remaining)
            # Source-program IDs name the first actual occurrence of a shape.
            # Warm precisely those real occurrences before forking so every
            # worker inherits the same complete program and source namespace
            # that sequential execution would have used. No price files or
            # summaries are read, and all this preparation remains timed.
            programs_by_shape = {}
            # Preparation is timed as workload execution. Only the actual worker
            # result below contributes to scheduled step counts.
            scheduled_reuse, execution._step_reuse = execution._step_reuse, StepReuse()
            try:
                for step in remaining:
                    shape = tuple(request.scheduled_tokens for request in step.schedule.requests)
                    if shape in programs_by_shape:
                        continue
                    capacities = (execution._independent_decode_workspace_capacities(step.schedule)
                        if execution.runtime_inputs.symbolic_workspace_initial_capacity_bytes is not None else None)
                    components = execution.execute_step(step.schedule, kv_cache_events=step.kv_cache_events,
                        embedding_token_ids=step.embedding_token_ids, model_source_inputs=step.model_source_inputs,
                        worker_request_state=step.worker_request_state)
                    programs_by_shape[shape] = _fixed_source_program_key(
                        execution._source_program_cache, components.workload)
                    if (capacities is not None
                            and execution._independent_decode_workspace_capacities(step.schedule) != capacities):
                        raise RuntimeError("source preparation changed certified decode workspace")
            finally:
                execution._step_reuse = scheduled_reuse
            # First-occurrence warming establishes the real namespace. Every
            # actual lookup must also reach the parent cache in step order:
            # otherwise a later segment can evict a different namespace.
            _restore_fixed_source_program_order(execution._source_program_cache, remaining, programs_by_shape)
            parallel_worker_count = workers
            collection_window.finish_batch()
            with multiprocessing.get_context("fork").Pool(workers,
                    initializer=_initialize_execution_worker,
                    initargs=(execution, self.streaming_step_projector, copy_context())) as cpu_workers:
                original_workers = tuple(cpu_workers._pool)
                batch_size = (min(_PARALLEL_TAIL_BATCH_SIZE, 2 * workers)
                    if self.config.collect_source_state else _PARALLEL_TAIL_BATCH_SIZE)
                for offset in range(0, len(remaining), batch_size):
                    batch = remaining[offset:offset + batch_size]
                    started = time.perf_counter()
                    pending = cpu_workers.map_async(_parallel_execute_fixed_decode_step, batch,
                        chunksize=max(1, len(batch) // (workers * 4)))
                    results = _resolve_causal_cpu_result(pending, original_workers)
                    parallel_execution_wall_time_s += time.perf_counter() - started
                    for step, result in zip(batch, results, strict=True):
                        step_id = step.schedule.step_id
                        if step_id in parallel_results_by_step_id:
                            raise RuntimeError("fixed-source tail produced a duplicate step")
                        parallel_results_by_step_id[step_id] = result
                        parallel_step_count += 1
                        for name, delta in result.cache_deltas.items():
                            totals = parallel_cache_deltas[name]
                            for index, value in enumerate(delta):
                                totals[index] += value
                        for name, value in result.phase_wall_time_s.items():
                            parallel_phase_wall_time_s[name] += value
                        yield step, result.duration_s

        def drain_fixed_source_tail(backend):
            """Replay native steps in order, retaining real prefix/transfer barriers.

            Once all arrivals are injected, device-only native decisions do
            not consume predicted durations. Transfers and prefills still run
            in the parent; independent decode on either side uses its own
            actually established KV state and source workspace capacity.
            """
            segment = []
            has_more = backend.has_work()
            while has_more:
                steps, has_more = backend.drain_steps(_PARALLEL_TAIL_BATCH_SIZE)
                if not steps and has_more:
                    raise RuntimeError("fixed-source tail control plane made no progress")
                for step in steps:
                    if _transfer_free_decode_step(step):
                        segment.append(step)
                    else:
                        yield from execute_fixed_source_segment(segment)
                        segment = []
                        yield step, step_duration(step)
            yield from execute_fixed_source_segment(segment)

        def drain_tail(backend):
            nonlocal parallel_worker_count, parallel_step_count
            nonlocal parallel_execution_wall_time_s
            # Only enter parallel loop execution after real completed work
            # establishes the invariant workspace. The past and this tail's
            # lifecycle stay owned by the single ordered Scheduler consumer.
            loop_workspace = (execution._independent_glm_loop_workspace_capacities(backend.config.pool_name)
                if loop_parallel_tail else None)
            if loop_parallel_tail and loop_workspace is None:
                while backend.has_work():
                    step = backend.plan_step(0.0)
                    if step is None:
                        raise RuntimeError("GLM loop tail has no planned work")
                    duration = step_duration(step)
                    backend.complete_step(step, 0.0)
                    yield step, duration
                return
            if isinstance(backend, TailBatchSchedulerBackend):
                backend_steps, has_more = backend.drain_steps(
                    _PARALLEL_TAIL_BATCH_SIZE)
            else:
                backend_steps = []
                while backend.has_work():
                    backend_step = backend.plan_step(0.0)
                    if backend_step is None:
                        raise RuntimeError(
                            "backend has work but plan_step returned no step")
                    backend.complete_step(backend_step, 0.0)
                    backend_steps.append(backend_step)
                backend_steps = tuple(backend_steps)
                has_more = False
            if not backend_steps:
                if has_more:
                    raise RuntimeError(
                        "backend tail batch made no progress while work "
                        "remains")
                return
            if self.config.timing_mode != "device_only" and not hasattr(backend, "scheduler_update_cpu_s"):
                raise NotImplementedError("Host parallel tail requires profiled update CPU")
            available_bytes = (
                os.sysconf("SC_AVPHYS_PAGES")
                * os.sysconf("SC_PAGE_SIZE"))
            memory_worker_limit = max(
                1,
                (available_bytes - 64 * 1024 ** 3) // (2 * 1024 ** 3),
            )
            requested_workers = self.config.execution_workers
            # The K3.1 branch already requires an explicit worker count.
            # Free-page counts exclude reclaimable cache and are unsuitable
            # for overriding that request during this isolated CPU replay.
            parallel_worker_limit = (requested_workers if kimi_k31_parallel_tail
                else _apply_tail_worker_limit(requested_workers, os.cpu_count() or 1, memory_worker_limit))
            self._adaptive_tail_pool = None

            def apply_adaptive_tail_grant():
                """Consume one grant per batch boundary, preserving all caps.

                A malformed grant fails closed instead of being silently
                ignored; the step count bound is applied by each caller on
                the returned value.
                """
                nonlocal parallel_worker_limit
                if self._adaptive_tail_workers is None:
                    return parallel_worker_limit
                grant = self._adaptive_tail_workers()
                if grant is None:
                    return parallel_worker_limit
                parallel_worker_limit = _apply_tail_worker_limit(
                    _validate_tail_worker_grant(grant),
                    os.cpu_count() or 1, memory_worker_limit)
                return parallel_worker_limit

            parallel_worker_count = min(
                apply_adaptive_tail_grant(),
                len(backend_steps),
            )
            parallel_execution = execution if loop_parallel_tail else ServingExecutionContext(
                self.config.model,
                self.config.deployment,
                self.hardware_by_id,
                self.config.launch,
                self.config.compute,
                self.config.runtime_inputs,
                cache_policy=self.config.cache_policy,
                operator_program=self.config.operator_program,
                trace_memory_accesses=self.config.trace_memory_accesses,
                host_launch_profiles=self.config.host_launch_profiles,
                host_runtime_prepare_profiles=self.config.host_runtime_prepare_profiles,
                runtime_prepare_event_builder=self.config.runtime_prepare_event_builder,
                collect_source_state=self.config.collect_source_state,
                materialize_timeline_details=self.config.record_execution_timeline,
                model_source_inputs_by_step=self.config.model_source_inputs_by_step,
            )
            allow_capture_history = (
                self.config.runtime_inputs.graph_execution.enabled)

            def make_execute_tail_step(worker_count):
                if worker_count == 1 and not loop_parallel_tail:
                    return _single_worker_tail_executor(
                        parallel_execution, self.streaming_step_projector,
                        allow_capture_history=allow_capture_history)
                return partial(
                    _execute_in_pool,
                    allow_capture_history=allow_capture_history,
                    allow_invariant_glm_loop_workspace=loop_parallel_tail,
                )

            pool = None
            pool_workers = 0
            current_execute_tail_step = None

            def ensure_pool(worker_count):
                nonlocal pool, pool_workers, current_execute_tail_step
                if pool is not None and pool_workers == worker_count:
                    return pool
                if pool is not None:
                    pool.close()
                    pool.join()
                    pool = None
                    self._adaptive_tail_pool = None
                pool_workers = worker_count
                current_execute_tail_step = make_execute_tail_step(worker_count)
                if worker_count > 1 or loop_parallel_tail:
                    collection_window.finish_batch()
                pool = _tail_execution_pool(worker_count, parallel_execution,
                    self.streaming_step_projector, loop=loop_parallel_tail)
                self._adaptive_tail_pool = pool
                return pool

            def submit_batch(steps):
                applied_worker_count = min(
                    apply_adaptive_tail_grant(), len(steps))
                if applied_worker_count not in self._adaptive_tail_grants:
                    self._adaptive_tail_grants.append(applied_worker_count)
                pool = ensure_pool(applied_worker_count)
                chunk_size = max(
                    1,
                    len(steps)
                    // (applied_worker_count * 4),
                )
                completed_at = []
                completed_results = []
                failed_with = []
                started_at = time.perf_counter()

                def record_completion(results):
                    completed_at.append(time.perf_counter())
                    completed_results.append(results)

                def record_failure(error):
                    failed_with.append(error)

                pending = pool.map_async(
                    current_execute_tail_step,
                    steps,
                    chunksize=chunk_size,
                    callback=record_completion,
                    error_callback=record_failure,
                )
                return (
                    applied_worker_count,
                    pending,
                    started_at,
                    completed_at,
                    completed_results,
                    failed_with,
                )

            try:
                pending_batch = submit_batch(backend_steps)
                while backend_steps:
                    next_backend_steps = ()
                    next_has_more = False
                    if has_more:
                        next_backend_steps, next_has_more = (
                            backend.drain_steps(
                                _PARALLEL_TAIL_BATCH_SIZE))
                        if not next_backend_steps and next_has_more:
                            raise RuntimeError(
                                "backend tail batch made no progress "
                                "while work remains")
                    (
                        batch_worker_count,
                        pending,
                        batch_started,
                        completed_at,
                        completed_results,
                        failed_with,
                    ) = pending_batch
                    if batch_worker_count != pool_workers:
                        raise RuntimeError(
                            "tail batch applied worker count disagrees "
                            "with the live pool size")
                    pending.wait()
                    if failed_with:
                        if len(failed_with) != 1:
                            raise RuntimeError(
                                "parallel batch failure callback did not "
                                "run exactly once")
                        raise failed_with[0]
                    if len(completed_at) != 1:
                        raise RuntimeError(
                            "parallel batch completion callback did not "
                            "run exactly once")
                    if len(completed_results) != 1:
                        raise RuntimeError(
                            "parallel batch result callback did not run "
                            "exactly once")
                    parallel_results = completed_results[0]
                    parallel_execution_wall_time_s += (
                        completed_at[0] - batch_started)
                    parallel_step_count += len(backend_steps)
                    if next_backend_steps:
                        next_pending_batch = submit_batch(next_backend_steps)
                    else:
                        next_pending_batch = None
                    for backend_step, result in zip(
                            backend_steps,
                            parallel_results,
                            strict=True):
                        if (execution.cache_policy is not None
                                and not execution._accept_independent_step(
                                    result.device_caches, result.split_workspace)):
                            # A resident operand changed a read. Discard this
                            # projection and execute the actual step in order.
                            parallel_step_count -= 1
                            yield (backend_step, step_duration(backend_step),
                                   backend.scheduler_update_cpu_s(backend_step, self.config.timing_mode))
                            continue
                        result = normalize_capture_history(backend_step, result)
                        step_id = backend_step.schedule.step_id
                        if step_id in parallel_results_by_step_id:
                            raise RuntimeError(
                                "parallel execution produced duplicate "
                                f"step {step_id!r}")
                        parallel_results_by_step_id[step_id] = result
                        for name, delta in result.cache_deltas.items():
                            totals = parallel_cache_deltas[name]
                            for index, value in enumerate(delta):
                                totals[index] += value
                        for name, value in result.phase_wall_time_s.items():
                            parallel_phase_wall_time_s[name] += value
                        if self.config.timing_mode == "device_plus_launch_plus_scheduler":
                            yield (backend_step, result.duration_s,
                                backend.scheduler_update_cpu_s(backend_step, self.config.timing_mode))
                        else:
                            yield backend_step, result.duration_s
                    if next_pending_batch is None:
                        break
                    backend_steps = next_backend_steps
                    has_more = next_has_more
                    pending_batch = next_pending_batch
            finally:
                # Always terminate the temporary worker pool after its results are consumed.
                if pool is not None:
                    pool.terminate()
                    pool.join()
                    pool = None
                    self._adaptive_tail_pool = None

        pool = next(iter(self.config.deployment.worker_pools.values()))
        graph_parallel_execution = (
            self.memory_backend is None and not retain_full_steps
            and self._kv_lifecycle is None
            and self.config.deployment.mode == "colocated"
            and len(self.config.deployment.worker_pools) == 1
            and pool.parallel_plan.config.pipeline_parallel_size == 1
            and ((self.config.model.model_type == "qwen3_moe"
                and self.config.model.num_experts > 0
                and len(pool.ranks) == 2
                and pool.parallel_plan.config.tensor_parallel_size == 2
                and pool.parallel_plan.config.enable_expert_parallel)
                or (self.config.model.model_type in ("qwen3", "llama")
                and len(pool.ranks) == pool.parallel_plan.config.tensor_parallel_size
                and len(pool.ranks) in (1, 2)
                and not pool.parallel_plan.config.enable_expert_parallel))
            and self.config.runtime_inputs.symbolic_forward_source in (
                "cuda_eager_inplace", "vllm_ascend_eager")
            and self.config.runtime_inputs.model_execution_version in (
                "vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_30_0")
            and self.config.runtime_inputs.graph_execution.enabled
            and self.config.runtime_inputs.symbolic_workspace_initial_capacity_bytes is None
            and self.config.closed_loop_client_count is None
            and self.config.execution_workers != 1
            and self.backend.config.scheduler_pipeline_depth == 2
            and self.config.timing_mode == "device_plus_launch_plus_scheduler"
            and self.streaming_step_projector is not None
            and sum(
                request.output_tokens for request in self.config.requests)
            >= 512
        )
        #0.30 keeps its genuine online Scheduler. The older tail-drain
        # protocol cannot consume its state; only the existing causal,
        # two-pending-plan producer below may run its pure CPU work early.
        graph_parallel_tail = (graph_parallel_execution
            and self.config.runtime_inputs.model_execution_version != "vllm_0_30_0")
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLMSchedulerProcess, VLLM030SchedulerProcess
        loop_parallel_tail = (
            loop_state is not None and not retain_full_steps
            and self.config.execution_workers != 1
            and self.config.timing_mode == "device_only" and not self.config.record_execution_timeline
            and type(self.backend) is VLLMBackend and type(self.backend._control_plane) is VLLM030SchedulerProcess
            and self.streaming_step_projector is not None and self.streaming_prehashed_step_consumer is not None)
        # After the last arrival, eager length-only K3.1 steps require no
        # dynamic timing feedback to the native depth-one Scheduler. Keep its
        # ordered allocations and completions, then price the independent
        # metadata frames using the existing streaming tail executor.
        kimi_k31_parallel_tail = (
            not retain_full_steps
            and self.config.model.is_kimi_k31_pro
            and self.config.runtime_inputs.symbolic_forward_source == KIMI_K31_PRO_FORWARD_SOURCE
            and self.config.timing_mode == "device_only"
            and self.config.closed_loop_client_count is None
            and self.config.model_source_inputs_by_step is None
            and self.config.execution_workers > 1
            and self._kv_lifecycle is None
            and type(self.backend) is VLLMBackend
            and type(self.backend._control_plane) is VLLM030SchedulerProcess
            and self.backend.config.scheduler_pipeline_depth == 1
            and self.streaming_step_projector is not None
            and self.streaming_prehashed_step_consumer is not None)
        use_parallel_tail = (graph_parallel_tail
            or loop_parallel_tail or kimi_k31_parallel_tail)
        fixed_source_parallel_tail = (
            self.memory_backend is None and not retain_full_steps
            and self.config.deployment.mode == "colocated"
            and len(self.config.deployment.worker_pools) == 1
            and pool.hardware_id == "nvidia_h200" and len(pool.ranks) == 8
            and pool.parallel_plan.config.tensor_parallel_size == 8
            and pool.parallel_plan.config.expert_parallel_size == 1
            and all(value == 1 for value in (pool.parallel_plan.config.pipeline_parallel_size,
                pool.parallel_plan.config.context_parallel_size, pool.parallel_plan.config.sequence_parallel_size,
                pool.parallel_plan.config.data_parallel_size))
            and self.config.model.model_type in ("glm_moe_dsa", "kimi_k2")
            and self.config.runtime_inputs.model_execution_version == "vllm_0_30_0"
            and self.config.runtime_inputs.symbolic_forward_source in (
                "vllm_0_30_v32_bf16_sync_explicit_allreduce",
                "vllm_0_30_v32_fp8_sync_explicit_allreduce", "vllm_0_30_k2_6_int4_sync_explicit_allreduce")
            and not self.config.runtime_inputs.graph_execution.enabled
            and self.config.runtime_inputs.model_source_inputs is None
            and self.config.runtime_inputs.mtp_draft_sampling_source is None
            and self.config.runtime_inputs.mtp_proposer_execution_source is None
            and self.config.runtime_inputs.target_sampling_source == "vllm_0_30_plain_greedy_bf16"
            and self.config.model_source_inputs_by_step is None
            and self.config.closed_loop_client_count is None
            and self.config.timing_mode == "device_only"
            and self.config.execution_workers != 1
            and self.backend.config.scheduler_pipeline_depth == 1
            and type(self.backend) is VLLMBackend
            and type(self.backend._control_plane) is VLLM030SchedulerProcess
            and self._kv_lifecycle is not None
            and self._kv_lifecycle._cursor is None
            and self._kv_lifecycle._manager.fixed_prefix_hbm_percent is not None
            and self.streaming_step_projector is not None
            and self.streaming_prehashed_step_consumer is not None
            and len(os.sched_getaffinity(0)) >= 2)
        causal_execution = (graph_parallel_execution
            # A sharded V1/V2 embedding reads the preceding input-buffer
            # tail. Independent execution contexts cannot own that state.
            and not (self.config.runtime_inputs.graph_execution.device_version == "vllm_0_30_0"
                     and pool.parallel_plan.config.tensor_parallel_size > 1)
            and self._async_output_release() == "self"
            and _independent_runtime_prepare_builder(self.config.runtime_prepare_event_builder)
            and self.config.model_source_inputs_by_step is None
            and self.streaming_prehashed_step_consumer is not None
            and type(self.backend) is VLLMBackend
            and (type(self.backend._control_plane) is VLLMSchedulerProcess
                or (type(self.backend._control_plane) is VLLM030SchedulerProcess
                    and pool.hardware_id == "nvidia_h200"
                    and self.config.launch == "heuristic"
                    and self.config.runtime_inputs.model_execution_version == "vllm_0_30_0"
                    and self.config.runtime_inputs.symbolic_forward_source == "cuda_eager_inplace"
                    and self.config.runtime_inputs.target_sampling_source == "vllm_0_30_plain_greedy_bf16"
                    and self.config.runtime_inputs.model_source_inputs is None
                    and self.config.runtime_inputs.mtp_draft_sampling_source is None
                    and self.backend._control_plane.scheduler_config.mtp_num_speculative_tokens == 0)
                or (type(self.backend._control_plane) is _NativeVLLMControlPlane
                    and self.backend._in_process_baseline_libraries is not None))
            and self.backend._control_plane.scheduler_config.scheduler_host_profile is not None
            and len(os.sched_getaffinity(0)) >= 2
            and os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") >= 72 * 1024 ** 3)
        if self.config.compute == "impl_aware_roofline":
            causal_execution = use_parallel_tail = fixed_source_parallel_tail = False
        elif execution.cache_policy is not None:
            # Only the graph tail consumes whole steps in source order with
            # an independent worker context and a verified LRU transition.
            causal_execution = fixed_source_parallel_tail = False
            use_parallel_tail = graph_parallel_tail and not _BYPASS_REUSE.get()
        cpu_pending = {}
        cpu_execution_intervals = []
        cpu_pool = None
        cpu_workers = ()
        cpu_clock_pipes = {}

        def close_cpu_clock_pipes():
            for sender, receiver in cpu_clock_pipes.values():
                sender.close()
                receiver.close()
            cpu_clock_pipes.clear()

        def submit_cpu_step(backend_step):
            step_id = backend_step.schedule.step_id
            if cpu_pool is None or step_id in cpu_pending or step_id in parallel_results_by_step_id:
                raise RuntimeError("causal CPU submission has no pool or duplicates a step")
            if len(cpu_pending) >= 2:
                raise RuntimeError("causal CPU execution exceeded its Scheduler slots")
            if source_ordered_parallel:
                receiver, sender = multiprocessing.get_context("fork").Pipe(duplex=False)
                cpu_clock_pipes[step_id] = sender, receiver
                cpu_pending[step_id] = cpu_pool.apply_async(
                    _source_ordered_causal_execute_step, (backend_step, receiver))
            else:
                cpu_pending[step_id] = cpu_pool.apply_async(_causal_execute_step, (backend_step,))

        def resolve_cpu_step(backend_step):
            nonlocal parallel_step_count
            step_id = backend_step.schedule.step_id
            if step_id not in cpu_pending:
                raise RuntimeError("causal CPU resolution has no submitted step")
            try:
                started, finished, result = _resolve_causal_cpu_result(
                    cpu_pending.pop(step_id), cpu_workers)
            finally:
                if step_id in cpu_clock_pipes:
                    sender, receiver = cpu_clock_pipes.pop(step_id)
                    sender.close()
                    receiver.close()
            cpu_execution_intervals.append((started, finished))
            result = normalize_capture_history(backend_step, result)
            parallel_results_by_step_id[step_id] = result
            parallel_step_count += 1
            for name, delta in result.cache_deltas.items():
                totals = parallel_cache_deltas[name]
                for index, value in enumerate(delta):
                    totals[index] += value
            for name, value in result.phase_wall_time_s.items():
                parallel_phase_wall_time_s[name] += value
            return result.duration_s

        closed_loop_clients = _closed_loop_clients(self.config)
        if closed_loop_clients is None:
            engine_requests = _open_loop_requests(self.config)
        else:
            initial_kv_receipts = []
            initial_cache_plan = closed_loop_clients.initial_cache_requests(
                (self.backend.config.pool_name,))
            retained_initial_ids = []
            for pool_name, request, retain in initial_cache_plan:
                from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
                if not isinstance(self.backend, VLLMBackend) or pool_name != self.backend.config.pool_name:
                    raise NotImplementedError('initial KV state requires its native vLLM pool')
                receipt = self.backend.initialize_prefix_cache(request, retain=retain)
                if self._v4_declared_initial or self._v4_offload:
                    execution.bind_v4_declared_initial_cache(self.backend, receipt)
                initial_kv_receipts.append(receipt)
                if retain:
                    retained_initial_ids.append(request.request_id)
                initial_host_events = tuple(KVCacheEvent(**event)
                    for event in receipt['initial_host_capacity_events'])
                if initial_host_events:
                    if self._kv_lifecycle is None:
                        raise ValueError('initial Host pages require the bound KV tier owner')
                    self._kv_lifecycle._manager.initialize_capacity(initial_host_events)
            if retained_initial_ids:
                self.backend.release_initial_prefix_cache_pins(
                    tuple(retained_initial_ids))
            closed_loop_clients.acknowledge_initial_cache(tuple(initial_kv_receipts))
            initial = closed_loop_clients.initial_requests()
            engine_requests = RequestStream(initial) if initial else ()
        async_output_release = self._async_output_release()
        # WorkerProc.worker_busy_loop and UniProcExecutor both run
        # one Host call at a time. UniProc collective_rpc(non_block=True)
        # calls run_method on the EngineCore thread before returning a future;
        # only the output event wait is asynchronous. Retiming the per-call
        # DAG separates Host return from the step's own Device completion.
        source_async_worker = (
            self.backend.config.scheduler_pipeline_depth > 1
            and self.config.timing_mode != "device_only"
            and async_output_release == "self"
            and ({pool.hardware_id for pool in
                 self.config.deployment.worker_pools.values()}
                 == {"ascend_910b"} or self.config.vllm_executor_backend is not None))

        source_ordered_parallel = (source_async_worker and causal_execution
            and pool.hardware_id == "nvidia_h200"
            and self.config.vllm_executor_backend == "mp")
        if source_async_worker:
            if self.config.vllm_executor_backend is None:
                raise ValueError("910B async Host timing requires explicit vLLM executor backend")
            # Only the FIFO owner determines absolute origins. Multiproc CPU
            # workers prepare graph/prices early and wait before the timeline;
            # UniProc must return its Host service before another plan exists.
            causal_execution = source_ordered_parallel
            use_parallel_tail = False

        from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import DSparkFirstProposalInputs
        source_request_progress = isinstance(
            self.config.runtime_inputs.model_source_inputs, DSparkFirstProposalInputs)
        if source_request_progress:
            if (self.backend.config.scheduler_pipeline_depth != 1
                    or self.config.timing_mode != "device_only"
                    or self.config.execution_workers not in (0, 1)):
                raise NotImplementedError(
                    "DSpark sequential source requires synchronous device-only execution and one state owner")
            # A predecessor ledger uses absolute completion times. The engine
            # already owns the actual start/floor; pass them through its
            # existing callback so a step returns elapsed time only once.
            causal_execution = False
            use_parallel_tail = False
            fixed_source_parallel_tail = False

        # Plain V2 sampling constructs one AsyncOutput per UniProc call.
        # Its return releases the EngineCore thread; the sampled IDs are read
        # later when that same thread resolves the oldest output Future.
        output_submit_s = 0.0
        read_output = None
        if (source_async_worker and self.config.vllm_executor_backend == "uni"
                and self.backend.config.scheduler_pipeline_depth == 2
                and self.config.timing_mode == "device_plus_launch_plus_scheduler"
                and self.config.host_runtime_prepare_profiles is not None
                and pool.hardware_id == "nvidia_h200" and len(pool.ranks) == 1
                and self.config.model.compute_dtype == "bf16" and not self.config.model.num_experts
                and self.config.runtime_inputs.model_source_inputs is None
                and self.config.runtime_inputs.model_execution_version == "vllm_0_30_0"
                and self.config.runtime_inputs.vllm_model_runner == "v2"
                and self.config.runtime_inputs.target_sampling_source == "vllm_0_30_plain_greedy_bf16"
                and self.config.runtime_inputs.mtp_draft_sampling_source is None
                and self.config.runtime_inputs.mtp_proposer_execution_source is None):
            profile = self.config.host_runtime_prepare_profiles[pool.hardware_id]
            if any(name == "vllm030_v2_output_construct"
                   for name, _ in profile.service_time_s_by_mechanism):
                output_submit_s = profile.service_time_s("vllm030_v2_output_construct")
                fixed_s = profile.service_time_s("vllm030_v2_output_read_fixed")
                row_s = profile.service_time_s("vllm030_v2_output_read_row")

                def read_output(backend_step):
                    return fixed_s + len(backend_step.schedule.requests) * row_s

        def execute_async_worker_step(backend_step, origin_time_s,
                                      device_floor_s):
            if source_ordered_parallel:
                step_id = backend_step.schedule.step_id
                if step_id not in cpu_clock_pipes:
                    raise RuntimeError("source-ordered CPU step has no origin pipe")
                sender, _receiver = cpu_clock_pipes[step_id]
                sender.send((origin_time_s, device_floor_s))
                duration_s = resolve_cpu_step(backend_step)
                worker_host_s = parallel_results_by_step_id[step_id].worker_host_wall_s
            else:
                duration_s, worker_host_s = step_duration(
                    backend_step, origin_time_s=origin_time_s,
                    device_floor_s=device_floor_s,
                    return_worker_service=True)
            return _apply_h200_a3b_non_graph_delay(
                backend_step.schedule, duration_s, worker_host_s + output_submit_s, self._h200_a3b_delay_steps)

        def execute_timed_worker_step(backend_step, origin_time_s, device_floor_s):
            return step_duration(backend_step, origin_time_s=origin_time_s,
                device_floor_s=device_floor_s, return_worker_service=True)

        def execute_hbframe_worker_step(backend_step, origin_time_s, device_floor_s):
            external_events.start_execution(max(origin_time_s, device_floor_s))
            return step_duration(backend_step, origin_time_s=origin_time_s,
                device_floor_s=device_floor_s, return_worker_service=True)

        def admit_v4_declared_initial(pool_name, request, now):
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            if not isinstance(self.backend, VLLMBackend) or pool_name != self.backend.config.pool_name:
                raise ValueError("V4 initial admission requires its actual colocated native backend")
            observed, events = self.backend.query_v4_native_prefix_with_allocation_events(request, None)
            if observed.actual_hit_tokens:
                execution.validate_v4_native_prefix_source(observed, events)
            final, admitted = self.backend.try_add_request_with_v4_native_prefix(request, None)
            if admitted and final.actual_hit_tokens:
                if final != observed:
                    raise ValueError("V4 colocated admission changed its verified native prefix")
                execution.adopt_v4_admitted_prefix_input(final, backend=self.backend,
                    admission_credential=self.backend._v4_admitted_prefix_credential(final))
            return admitted

        def before_v4_declared_initial_complete(backend_step, virtual_time_s):
            if backend_step.schedule.is_transfer_only:
                return
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            if not isinstance(self.backend, VLLMBackend):
                raise ValueError("V4 source finalization requires its actual native backend")
            execution.pending_v4_nextn_bootstrap_completions(
                backend_step.schedule, completion_time_s=virtual_time_s)
            native_ranges = execution.pending_v4_native_write_ranges(
                backend_step.schedule, completion_time_s=virtual_time_s)
            snapshots = {request_id: self.backend.snapshot_v4_native_cache(request_id, start, end)
                for request_id, start, end in native_ranges}
            execution.bind_completed_v4_native_cache_writes(backend_step.schedule, snapshots,
                completion_time_s=virtual_time_s, backend=self.backend)
            execution.ack_v4_nextn_source_completion(
                backend_step.schedule, completion_time_s=virtual_time_s)

        with ExitStack() as backend_lifecycle:
            backend_lifecycle.enter_context(
                _managed_backend(self.backend, censored_observation=bounded and not self.config.observation_drain))
            backend_lifecycle.enter_context(collection_window)
            # The Kernel source recipe is immutable for this synchronous run.
            # Check it at entry and exit instead of rescanning it per step;
            # nested plan scopes still validate every operand boundary.
            backend_lifecycle.enter_context(memory_prediction_source_scope())
            if causal_execution:
                # The native Scheduler exposes at most two legal pending
                # plans. Keep these bounded run-owned caches warm; per-task
                # tail-worker recycling would rebuild them every four steps.
                cpu_pool = backend_lifecycle.enter_context(
                    multiprocessing.get_context("fork").Pool(2,
                        initializer=_initialize_execution_worker,
                        initargs=(execution, self.streaming_step_projector, copy_context())))
                cpu_workers = tuple(cpu_pool._pool)
                backend_lifecycle.callback(close_cpu_clock_pipes)
                parallel_worker_count = 2
            schedule_trace = run_single_pool_schedule(
                self.backend,
                engine_requests,
                resolve_cpu_step if causal_execution else step_duration,
                self.backend.config.scheduler_pipeline_depth,
                async_output_release=async_output_release,
                observation_end_time_s=self.config.observation_end_time_s,
                drain_issued=self.config.observation_drain,
                on_step_complete=on_step_complete,
                tail_drain=(drain_fixed_source_tail if fixed_source_parallel_tail else
                    drain_tail if use_parallel_tail and not causal_execution else None),
                timing_mode=self.config.timing_mode,
                closed_loop=closed_loop_clients,
                submit_step_duration=submit_cpu_step if causal_execution else None,
                step_execution_at=(
                    execute_timed_worker_step if self._modeled_simple_cpu or self._v4_declared_initial else
                    execute_hbframe_worker_step if external_events is not None else
                    execute_async_worker_step if (source_async_worker or source_request_progress) else None),
                engine_core_polls_input_between_steps=isinstance(self.backend, VLLMBackend),
                engine_core_worker_call_is_synchronous=(
                    source_async_worker
                    and self.config.vllm_executor_backend == "uni"),
                check_output_future_on_worker_return=(
                    source_async_worker and self.backend.config.scheduler_pipeline_depth == 2
                    and self.config.vllm_executor_backend == "uni"
                    and self.config.runtime_inputs.model_execution_version == "vllm_0_18_0"
                    and pool.hardware_id == "ascend_910b"),
                output_materialization_service=read_output,
                before_step_complete=(before_v4_declared_initial_complete
                    if self._v4_declared_initial or self._v4_offload else None),
                admit_request=(admit_v4_declared_initial
                    if self._v4_declared_initial else None),
                external_events=self._kv_lifecycle if self._modeled_simple_cpu else external_events,
            )
            if cpu_pending:
                raise RuntimeError("causal CPU execution ended with unresolved steps")
            loop_report = None
            if loop_state is not None:
                loop_report = loop_state.finish()
                native_queues = self.backend.request_queue_snapshot()
                if any(native_queues.values()):
                    raise RuntimeError("GLM loop Scheduler retained queue state after completion")
                loop_report["final_native_queues"] = native_queues
                loop_report["final_native_kv"] = self.backend.released_kv_snapshot()
        # Actual worker occupancy includes execution, projection and metadata
        # scope exit. Queueing, IPC, pool lifecycle and parent Scheduler work
        # remain in the enclosing Simulation wall clock. Overlap is counted once.
        interval_end = -math.inf
        for started, finished in sorted(cpu_execution_intervals):
            parallel_execution_wall_time_s += max(0.0, finished - max(started, interval_end))
            interval_end = max(interval_end, finished)
        if bounded:
            for entry in schedule_trace.pending_entries:
                step_id = entry.backend_step.schedule.step_id
                pending_step, _ = pending_streaming_steps.pop(step_id)
                self.streaming_inflight_step_consumer(pending_step, entry)
        metrics_requests = (
            self.config.requests if closed_loop_clients is None or bounded
            else closed_loop_clients.effective_request_stream())
        if not retain_full_steps:
            if pending_streaming_steps:
                raise RuntimeError(
                    "streaming simulation ended with pending steps")
            if schedule_trace.transfers:
                raise NotImplementedError(
                    "streaming aggregate retention does not support trace "
                    "transfers")
            self.config.runtime_inputs.expert_routing.assert_replay_consumed(tuple(sorted(replayed_invocations)))
            cache_stats = execution.cache_stats()
            performance_stats = execution.performance_stats()
            if parallel_step_count:
                for name, totals in parallel_cache_deltas.items():
                    parent = cache_stats[name]
                    parent["entries"] += totals[0]
                    parent["hits"] += totals[1]
                    parent["misses"] += totals[2]
                _attribute_parallel_phase_wall_time(
                    performance_stats, parallel_phase_wall_time_s,
                    parallel_execution_wall_time_s)
                performance_stats["executed_workloads"] += parallel_step_count
            performance_stats["parallel_worker_count"] = parallel_worker_count
            performance_stats["parallel_step_count"] = parallel_step_count
            performance_stats["parallel_execution_wall_time_s"] = (
                parallel_execution_wall_time_s)
            performance_stats["parallel_worker_aggregate_phase_s"] = dict(
                parallel_phase_wall_time_s)
            if self._kv_lifecycle is not None:
                kv_offload = self._kv_lifecycle.finish(native_connector=self._modeled_simple_cpu)
            else:
                kv_offload = None
            return StreamingSimulationResult(
                schedule_trace=schedule_trace,
                metrics=None if bounded else compute_serving_metrics(
                    metrics_requests, schedule_trace,
                    _first_token_delivery_s(self.config)),
                num_steps=streamed_step_count,
                num_kernel_calls=streamed_kernel_call_count,
                step_timings=tuple(streamed_step_timings),
                graph_execution_by_step=graph_execution_by_step,
                execution_cache_stats=cache_stats,
                execution_performance_stats=performance_stats,
                source_activation_memory=source_memory.manifest(total_steps=streamed_step_count + len(schedule_trace.pending_entries)),
                kv_offload=kv_offload,
                glm_loop_state=loop_report,
            )
        schedule_trace = _with_in_step_transfer_trace(
            schedule_trace, tuple(simulation_steps))
        if self._kv_lifecycle is not None:
            kv_offload = self._kv_lifecycle.finish(native_connector=self._modeled_simple_cpu)
        else:
            kv_offload = None
        self.config.runtime_inputs.expert_routing.assert_replay_consumed(tuple(sorted(replayed_invocations)))
        return SimulationResult(
            transfer_deployment=self.config.deployment,
            schedule_trace=schedule_trace,
            metrics=compute_serving_metrics(
                metrics_requests, schedule_trace,
                _first_token_delivery_s(self.config)),
            steps=tuple(simulation_steps),
            source_activation_memory=source_memory.manifest(total_steps=len(simulation_steps)),
            transfers=(),
            kv_offload=kv_offload,
            glm_loop_state=loop_report,
            execution_cache_stats=execution.cache_stats(),
            execution_performance_stats=execution.performance_stats(),
            metrics_requests=(
                metrics_requests if closed_loop_clients is not None
                else None),
        )


def _is_discarded_async_terminal_step(
    backend_step: BackendStep,
    scheduled: ScheduledRequest,
    scheduler_pipeline_depth: int,
) -> bool:
    """Recognize vLLM's already-submitted terminal async tail.

    AsyncScheduler may submit one extra decode while the preceding terminal
    token is still an unresolved output placeholder.  vLLM executes that
    physical step but discards its sample after the earlier future removes
    the request.  The backend records this narrowly as one raw model output,
    zero emitted logical tokens, and no second finish event.
    """

    return (
        scheduler_pipeline_depth > 1
        and is_non_mtp_async_terminal_placeholder(scheduled)
        and backend_step.generated_tokens[scheduled.request_id] == 0
        and scheduled.request_id not in backend_step.finished_request_ids
    )


class MultiSimulation:
    """Single-use composition root owning all scheduler backends."""

    def _execution_hardware_for_pool(self, pool_name):
        if pool_name not in self.config.deployment.worker_pools:
            raise ValueError(f"unknown execution hardware pool: {pool_name!r}")
        resolved = dict(self.hardware_by_id)
        if pool_name in self.hardware_by_pool:
            hardware = self.hardware_by_pool[pool_name]
            resolved[hardware.hardware_id] = hardware
        return resolved

    def __init__(
        self,
        config: SimulationConfig,
        backends: Mapping[str, SchedulerBackend],
        hardware_by_id: Mapping[str, object],
        *,
        hardware_by_pool: Mapping[str, object] | None = None,
        kv_cache_tier_manager: Optional[KVCacheTierManager] = None,
        kv_cache_tier_managers: Mapping[str, KVCacheTierManager] | None = None,
        kv_lifecycle_replay: Optional[KVLifecycleReplay] = None,
        scheduler_runtime_sha256: Optional[str] = None,
        enable_pd_af_mtp: bool = False,
        pd_af_mtp_fixed_accepted_tokens: int | None = None,
        progress_callback: Optional[Callable[[BackendStep, float], None]] = None,
        streaming_step_consumer: Optional[
            Callable[[SimulationStep, ScheduleTraceEntry], None]
        ] = None,
        streaming_step_projector: Optional[
            Callable[[SimulationStep], object]
        ] = None,
        streaming_prehashed_step_consumer: Optional[Callable[..., None]] = None,
        weight_placement_consumer: Optional[Callable[[tuple[dict, ...]], None]] = None,
        v4_weight_storage_profile: Optional[str] = None,
        streaming_inflight_step_consumer: Optional[Callable[[SimulationStep, ScheduleTraceEntry], None]] = None,
        queue_observation_consumer: Optional[Callable[[dict], None]] = None,
    ) -> None:
        self.config = config
        self._v4_nextn_pd = is_v4_ordinary_nextn_pd_source_scope(config.deployment, config.model, config.runtime_inputs)
        if self._v4_nextn_pd and any(request.prompt_token_ids is None or request.prefix_hit_tokens
                for request in config.requests):
            raise ValueError('V4 paired native admission requires explicit token identities and actual native prefix lookup')
        self.queue_observation_consumer = queue_observation_consumer
        if queue_observation_consumer is not None:
            if not callable(queue_observation_consumer):
                raise TypeError("queue observation consumer must be callable")
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            if any(not isinstance(backend, VLLMBackend) for backend in backends.values()):
                raise NotImplementedError("native queue observation requires actual vLLM backends")
        self.streaming_inflight_step_consumer = streaming_inflight_step_consumer
        if config.observation_end_time_s is not None:
            if streaming_inflight_step_consumer is None or not callable(streaming_inflight_step_consumer):
                raise ValueError("finite observations require an explicit inflight resource consumer")
            if kv_cache_tier_manager is not None or streaming_step_projector is not None:
                raise NotImplementedError("finite observations do not yet support offload or projected parallel step results")
            for backend in backends.values():
                _validate_observation_backend(backend, config.timing_mode)
        elif streaming_inflight_step_consumer is not None:
            raise ValueError("inflight consumer requires an observation end")
        if kv_cache_tier_managers is not None and not isinstance(kv_cache_tier_managers, Mapping):
            raise TypeError("per-pool Host tiers require a mapping of actual pool names to managers")
        if kv_cache_tier_managers is not None and (
                kv_cache_tier_manager is not None or kv_lifecycle_replay is not None
                or scheduler_runtime_sha256 is not None):
            raise ValueError("per-pool native Host tiers cannot combine with a shared manager or replay")
        self._kv_lifecycles: dict[str, _BoundKVLifecycle] = {}
        self.backends = dict(backends)
        self.hardware_by_id = dict(hardware_by_id)
        if hardware_by_pool is not None and not isinstance(hardware_by_pool, Mapping):
            raise TypeError("per-pool hardware overrides require a mapping")
        self.hardware_by_pool = {} if hardware_by_pool is None else dict(hardware_by_pool)
        for name, hardware in self.hardware_by_pool.items():
            if name not in self.config.deployment.worker_pools:
                raise ValueError(f"unknown hardware override pool: {name!r}")
            pool = self.config.deployment.worker_pools[name]
            if hardware.hardware_id != pool.hardware_id:
                raise ValueError("per-pool hardware override changes deployment hardware identity")
            if hardware.sensitivity_parameter is None:
                raise ValueError("per-pool hardware overrides require an explicit sensitivity scenario")
        self.kv_cache_tier_manager = kv_cache_tier_manager
        self.kv_lifecycle_replay = kv_lifecycle_replay
        self.scheduler_runtime_sha256 = scheduler_runtime_sha256
        self.progress_callback = progress_callback
        self.streaming_step_consumer = streaming_step_consumer
        self.streaming_step_projector = streaming_step_projector
        self.streaming_prehashed_step_consumer = (
            streaming_prehashed_step_consumer)
        self._has_run = False
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError(
                "MultiSimulation progress callback must be callable")
        if config.step_retention not in ("full", "streaming_aggregate"):
            raise ValueError(
                "MultiSimulation step retention must be full or "
                "streaming_aggregate")
        if (config.step_retention == "streaming_aggregate"
                and streaming_step_consumer is None):
            raise ValueError(
                "streaming aggregate retention requires a step consumer")
        if (config.step_retention == "full"
                and streaming_step_consumer is not None):
            raise ValueError(
                "full step retention cannot use a streaming step consumer")
        if ((streaming_step_projector is None)
                != (streaming_prehashed_step_consumer is None)):
            raise ValueError(
                "parallel streaming projection and consumption must be "
                "configured together")
        if (kv_cache_tier_manager is not None
                and not isinstance(
                    kv_cache_tier_manager, KVCacheTierManager)):
            raise TypeError(
                "MultiSimulation KV cache tier manager must be "
                "KVCacheTierManager or null")
        if (kv_lifecycle_replay is not None
                and not isinstance(kv_lifecycle_replay, KVLifecycleReplay)):
            raise TypeError(
                "MultiSimulation KV lifecycle replay must be "
                "KVLifecycleReplay or null")
        if (kv_lifecycle_replay is not None
                and kv_cache_tier_manager is None):
            raise ValueError(
                "KV lifecycle replay requires a tier lifecycle manager")
        if (kv_lifecycle_replay is None
                and scheduler_runtime_sha256 is not None):
            raise ValueError(
                "Scheduler runtime SHA256 is only valid with a KV "
                "lifecycle replay")
        if (kv_lifecycle_replay is not None
                and scheduler_runtime_sha256 is None):
            raise ValueError(
                "KV lifecycle replay requires a Scheduler runtime SHA256")
        if not isinstance(enable_pd_af_mtp, bool):
            raise TypeError("PD+AF MTP enable flag must be boolean")
        if (pd_af_mtp_fixed_accepted_tokens is not None
                and (
                    isinstance(pd_af_mtp_fixed_accepted_tokens, bool)
                    or not isinstance(
                        pd_af_mtp_fixed_accepted_tokens, int
                    )
                )):
            raise TypeError("PD+AF MTP fixed acceptance must be an integer")
        if (enable_pd_af_mtp
                and pd_af_mtp_fixed_accepted_tokens not in (0, 1, 2)):
            raise NotImplementedError(
                "PD+AF MTP requires fixed acceptance zero, one, or two")
        if (not enable_pd_af_mtp
                and pd_af_mtp_fixed_accepted_tokens is not None):
            raise ValueError(
                "PD+AF MTP fixed acceptance requires PD+AF MTP")
        if kv_cache_tier_manager is not None and enable_pd_af_mtp:
            raise NotImplementedError(
                "PD+AF Host KV lifecycle is not implemented")
        self._enable_pd_af_mtp = enable_pd_af_mtp
        self._pd_af_mtp_fixed_accepted_tokens = (
            pd_af_mtp_fixed_accepted_tokens)
        standalone_af_ep_enabled = (
            config.deployment.mode == "af_disagg"
            and config.runtime_inputs.symbolic_forward_source != "cuda_eager_inplace"
            and any(
                pool.parallel_plan.config.enable_expert_parallel
                for pool in config.deployment.worker_pools.values()
            )
        )
        if standalone_af_ep_enabled:
            validate_standalone_af_ep2_scope(config)
        if enable_pd_af_mtp:
            validate_pd_af_mtp_scope(
                config,
                fixed_accepted_tokens=pd_af_mtp_fixed_accepted_tokens,
            )
        if not self.backends:
            raise ValueError("MultiSimulation requires at least one backend")
        if config.runtime_inputs.expert_routing.source_kind == (
                "replay_observation"):
            raise NotImplementedError(
                "expert routing replay v1 binds exactly one Scheduler pool")
        scheduler_engine_ids = {
            pool_name
            for pool_name, pool in config.deployment.worker_pools.items()
            if worker_role_operator_group(pool.role) != "ffn"
        }
        supplied_engine_ids = set(self.backends)
        if supplied_engine_ids != scheduler_engine_ids:
            missing = sorted(scheduler_engine_ids - supplied_engine_ids)
            unexpected = sorted(supplied_engine_ids - scheduler_engine_ids)
            raise ValueError(
                "backends must cover every deployment scheduler engine "
                f"exactly once: missing={missing}, unexpected={unexpected}")
        for pool_name, backend in self.backends.items():
            if backend.config.pool_name != pool_name:
                raise ValueError(
                    f"backend mapping key {pool_name!r} does not match its config")
            pool = config.deployment.worker_pools[pool_name]
            _validate_dp_backend_placement(backend, pool, config.model,
                vllm_model_runner=config.runtime_inputs.vllm_model_runner)
            if (backend_phase(backend.config.role)
                    != worker_role_phase(pool.role)
                    or worker_role_operator_group(backend.config.role)
                    != worker_role_operator_group(pool.role)):
                raise ValueError(
                    f"backend {pool_name!r} role {backend.config.role!r} "
                    f"does not match deployment role {pool.role!r}")
        if standalone_af_ep_enabled:
            _validate_standalone_af_ep2_backend_scope(config, self.backends)
        self._af_drafter = None
        if config.deployment.mode == "af_disagg" and config.runtime_inputs.mtp_draft_sampling_source is not None:
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLMSchedulerRuntimeInfo

            validate_standalone_af_mtp_scope(config)
            backend, = self.backends.values()
            if not isinstance(backend, VLLMBackend) or not backend.has_runtime_info:
                raise ValueError("standalone AF MTP needs its native Scheduler receipt")
            runtime = backend.runtime_info
            if (not isinstance(runtime, VLLMSchedulerRuntimeInfo) or runtime.version != "0.11.0"
                    or runtime.mtp_acceptance_policy != "fixed_count"
                    or runtime.mtp_draft_model_type != config.model.mtp_architecture
                    or runtime.mtp_num_speculative_tokens <= 0
                    or not runtime.mtp_padded_drafter_batch):
                raise ValueError("standalone AF MTP needs a matching native fixed-count drafter")
            self._af_drafter = runtime
        if kv_cache_tier_manager is None:
            self._kv_lifecycle = None
        else:
            if (config.deployment.mode != "af_disagg"
                    or len(config.deployment.worker_pools) != 2):
                raise NotImplementedError(
                    "MultiSimulation Host KV lifecycle currently supports "
                    "only standalone AF")
            attention_pools = tuple(
                pool for pool in config.deployment.worker_pools.values()
                if worker_role_operator_group(pool.role) == "attention"
                and worker_role_phase(pool.role) == "colocated"
            )
            ffn_pools = tuple(
                pool for pool in config.deployment.worker_pools.values()
                if worker_role_operator_group(pool.role) == "ffn"
                and worker_role_phase(pool.role) == "colocated"
            )
            if len(attention_pools) != 1 or len(ffn_pools) != 1:
                raise NotImplementedError(
                    "standalone AF Host KV lifecycle requires exactly one "
                    "Attention owner and one FFN worker pool")
            attention_pool = attention_pools[0]
            ffn_pool = ffn_pools[0]
            if set(self.backends) != {attention_pool.name}:
                raise NotImplementedError(
                    "standalone AF Host KV lifecycle requires exactly one "
                    "Attention Scheduler backend")
            if len(attention_pool.ranks) != 1 or len(ffn_pool.ranks) != 1:
                raise NotImplementedError(
                    "standalone AF Host KV lifecycle requires one physical "
                    "rank per worker pool")
            if self._af_drafter is not None:
                from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import vllm_scheduler_runtime_sha256

                if kv_lifecycle_replay is None:
                    raise NotImplementedError("AF MTP Host KV requires a hash-bound lifecycle replay")
                if scheduler_runtime_sha256 != vllm_scheduler_runtime_sha256(self._af_drafter):
                    raise ValueError("AF MTP replay must bind the actual native Scheduler runtime")
            if ffn_pool.kv_cache is not None:
                raise ValueError(
                    "standalone AF Host KV lifecycle requires the FFN pool "
                    "to have no KV cache")
            if attention_pool.kv_cache is None:
                raise ValueError(
                    "standalone AF Host KV lifecycle requires an Attention "
                    "cache plan")
            if kv_cache_tier_manager.config != attention_pool.kv_cache:
                raise ValueError(
                    "KV cache tier manager config disagrees with the AF "
                    "Attention pool")
            if kv_lifecycle_replay is None:
                cursor = None
            else:
                if kv_lifecycle_replay.context.pool_name != attention_pool.name:
                    raise ValueError(
                        "AF KV lifecycle replay must bind the Attention pool")
                cursor = kv_lifecycle_replay.bind(
                    config.model,
                    config.deployment,
                    config.requests,
                    self.backends[attention_pool.name].config,
                    scheduler_runtime_sha256,
                )
            self._kv_lifecycle = _BoundKVLifecycle(
                kv_cache_tier_manager,
                kv_lifecycle_replay,
                cursor,
                owner_pool_name=attention_pool.name,
                owner_ranks=attention_pool.ranks,
                allow_independent_preemption=False,
            )
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend

        native_pools = {name for name, backend in self.backends.items()
                        if isinstance(backend, VLLMBackend) and backend.uses_simple_cpu}
        managers = {} if kv_cache_tier_managers is None else kv_cache_tier_managers
        if set(managers) != native_pools:
            raise ValueError(f"Host managers must cover exactly the native connector pools "
                             f"{sorted(native_pools)}, got {sorted(managers)}")
        if managers:
            if self._kv_lifecycle is not None:
                raise ValueError("a native connector and lifecycle replay cannot own the same Attention cache")
            if len({id(manager) for manager in managers.values()}) != len(managers):
                raise ValueError("independent native Host pools cannot share a tier manager")
            for name, manager in managers.items():
                pool = config.deployment.worker_pools[name]
                backend = self.backends[name]
                backend.bind_simple_cpu(pool, manager)
                self._kv_lifecycles[name] = _BoundKVLifecycle(
                    manager, None, None, owner_pool_name=name,
                    owner_ranks=tuple(sorted(pool.ranks)), allow_independent_preemption=True,
                    defer_native_completion=True, native_backend=backend)
        if enable_pd_af_mtp:
            scheduler_configs = tuple(
                backend.config for backend in self.backends.values())
            if (len(scheduler_configs) != 2
                    or any(
                        scheduler.max_batched_tokens != 128
                        or scheduler.max_requests != 1
                        or scheduler.num_kv_blocks != 8
                        or scheduler.kv_block_size_tokens != 16
                        for scheduler in scheduler_configs)):
                raise NotImplementedError(
                    "PD+AF MTP requires exactly two Attention Schedulers "
                    "with batch=128, max_requests=1, and eight 16-token KV "
                    "blocks each")
        for route in config.deployment.routes:
            if route.payload != "activation":
                continue
            source_pool = config.deployment.worker_pools[route.source_pool]
            destination_pool = config.deployment.worker_pools[
                route.destination_pool]
            if source_pool.hardware_id != destination_pool.hardware_id:
                raise NotImplementedError(
                    "cross-hardware AF activation transfer requires a "
                    "bilateral endpoint/link predictor contract")
        phases = {
            pool_name: backend_phase(backend.config.role)
            for pool_name, backend in self.backends.items()
        }
        runtime = config.runtime_inputs
        self._glm_pd_draft_receiver = (config.deployment.mode == "pd_disagg"
            and runtime.mtp_draft_sampling_source == "vllm_0_30_legacy_full_logits_greedy"
            and runtime.glm_pool_has_draft("decode"))
        if runtime.glm_pd_draft_kv or self._glm_pd_draft_receiver:
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend

            if not self._glm_pd_draft_receiver or not all(
                    isinstance(backend, VLLMBackend) for backend in self.backends.values()):
                raise ValueError("GLM PD draft history requires native P/D reservations and a decode drafter")
            if runtime.glm_pd_draft_kv and (
                    len({backend.config.kv_block_size_tokens for backend in self.backends.values()}) != 1
                    or (config.closed_loop_controller is None and any(
                        r.private_prefix is None and r.prompt_token_ids is None for r in config.requests))):
                raise ValueError("GLM draft KV handoff requires compatible native P/D pages and scoped requests")
            for backend in self.backends.values():
                if runtime.glm_pool_has_draft(backend.config.role):
                    backend.validate_glm_pd_draft_endpoint(config.model, cache_dtype=runtime.attention_cache_dtype)
        if config.deployment.mode in ("pd_disagg", "pd_af_disagg"):
            unexpected = sorted(
                pool_name for pool_name, phase in phases.items()
                if phase not in ("prefill", "decode")
            )
            if unexpected:
                raise ValueError(
                    "PD MultiSimulation contains non-P/D scheduler "
                    f"backends: {unexpected}")
            self._ingress_stage = "ingress_to_prefill"
            self._ingress_engine_ids = tuple(sorted(
                pool_name for pool_name, phase in phases.items()
                if phase == "prefill"
            ))
            self._decode_engine_ids = tuple(sorted(
                pool_name for pool_name, phase in phases.items()
                if phase == "decode"
            ))
            if not self._ingress_engine_ids or not self._decode_engine_ids:
                raise ValueError(
                    "PD MultiSimulation requires prefill and decode backends")
            for source in self._ingress_engine_ids:
                destinations = self._decode_destinations(source)
                if not destinations:
                    raise ValueError(
                        f"prefill engine {source!r} has no KV route to decode")
                for destination in destinations:
                    source_pool = config.deployment.worker_pools[source]
                    destination_pool = config.deployment.worker_pools[destination]
                    for source_dp in range(source_pool.parallel_plan.config.data_parallel_size):
                        for destination_dp in range(destination_pool.parallel_plan.config.data_parallel_size):
                            pd_kv_transfer_rank_pairs(source_pool, destination_pool, config.model.num_key_value_heads,
                                source_data_parallel_rank=source_dp, destination_data_parallel_rank=destination_dp,
                                attention_layout=config.model.attention_layout)
                    layout = validate_pd_kv_layout(source_pool, destination_pool, config.model.attention_layout)
                    source_size = self.backends[source].config.kv_block_size_tokens
                    destination_size = self.backends[destination].config.kv_block_size_tokens
                    if source_size != destination_size and (config.model.attention_layout not in (
                            "standard_gqa", "mla", "dsa_mla") or config.runtime_inputs.attention_cache_dtype == "fp8_ds_mla"):
                        raise NotImplementedError("PD reblocking requires a uniform token-addressable cache")
                    if layout is not None:
                        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
                        for name in (source, destination):
                            backend = self.backends[name]
                            if isinstance(backend, VLLMBackend):
                                info = backend.runtime_info
                                if not isinstance(info, Mapping) or info["version"] != "0.30.0":
                                    raise NotImplementedError("declared PD layouts require the prepared0.30 cache-capability contract")
                                if any(layout not in capabilities for capabilities in info["supported_layouts_by_rank"]):
                                    raise ValueError("PD layout is outside an endpoint's declared per-rank cache capabilities")
        elif config.deployment.mode in ("colocated", "af_disagg"):
            unexpected = sorted(
                pool_name for pool_name, phase in phases.items()
                if phase != "colocated"
            )
            if unexpected:
                raise ValueError(
                    "colocated MultiSimulation contains non-colocated "
                    f"scheduler backends: {unexpected}")
            self._ingress_stage = "ingress_to_colocated"
            self._ingress_engine_ids = tuple(sorted(
                pool_name for pool_name, phase in phases.items()
                if phase == "colocated"
            ))
            self._decode_engine_ids = ()
            if not self._ingress_engine_ids:
                raise ValueError(
                    "colocated MultiSimulation requires colocated backends")
        else:
            raise ValueError(
                f"unsupported MultiSimulation mode: "
                f"{config.deployment.mode!r}")
        validate_workload_emission_parallelism(
            config.deployment,
            config.model,
            runtime_inputs=config.runtime_inputs,
            program=config.operator_program,
        )
        config.operator_program.validate_device_bindings(self.hardware_by_id, config.compute,
            config.runtime_inputs, launch_strategy=config.launch)
        _emit_weight_placements(config, weight_placement_consumer, v4_weight_storage_profile)

    def _decode_destinations(self, source_engine_id: str) -> Tuple[str, ...]:
        destinations = []
        for destination in self._decode_engine_ids:
            matches = [
                route for route in self.config.deployment.routes
                if route.payload == "kv"
                and route.source_pool == source_engine_id
                and route.destination_pool == destination
            ]
            if len(matches) > 1:
                raise ValueError(
                    "duplicate KV routes from "
                    f"{source_engine_id!r} to {destination!r}")
            if matches:
                destinations.append(destination)
        return tuple(destinations)

    def run(self) -> SimulationResult | StreamingSimulationResult:
        # If streaming metadata is still live in the last batch, let the
        # run-local plans and their owners expire before cycling its objects.
        with _StreamingCollectionWindow(self.config) as collection_window, experiment_cache_scope():
            return self._run_pools(collection_window)

    def _can_batch_glm_declarations(self, draft_pools):
        """Only span admission for the bounded native GLM scheduler and ordinary clients."""
        return bool(draft_pools) and draft_pools == self.backends.keys() and self._ordinary_admission()

    def _ordinary_admission(self):
        return (self.progress_callback is None and self.queue_observation_consumer is None
            and self._kv_lifecycle is None
            and all(owner.native_copy_consumer is None for owner in self._kv_lifecycles.values())
            and _ordinary_admission(self.config, self.backends.values()))

    def _can_batch_native_host_steps(self):
        """Only extend the window for ordinary, synchronous native host pools."""
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess

        return (self._kv_lifecycles.keys() == self.backends.keys()
            and _canonical_request_stream(self.config)
            and all(type(backend) is VLLMBackend and backend.config.scheduler_pipeline_depth == 1
                and type(backend._control_plane) is VLLM030SchedulerProcess
                and not backend._control_plane.scheduler_config.async_scheduling
                and self._kv_lifecycles[name]._native_backend is backend
                for name, backend in self.backends.items())
            and self._ordinary_admission())

    def _v3_query_tokens(self):
        if (self.progress_callback is not None or self.queue_observation_consumer is not None
                or self._kv_lifecycle is not None or self._kv_lifecycles):
            return {}
        return _v3_query_tokens(self.config, self.backends.values())

    def _run_pools(self, collection_window):
        if self._has_run:
            raise RuntimeError("MultiSimulation instances are single-use")
        self._has_run = True
        source_memory = SourceActivationMemoryAccumulator(rank_pools={str(rank): pool.name
            for pool in self.config.deployment.worker_pools.values() for rank in pool.ranks})
        retain_full_steps = self.config.step_retention == "full"
        simulation_steps = []
        pending_streaming_steps = {}
        streamed_step_count = 0
        streamed_kernel_call_count = 0
        streamed_step_timings = []
        graph_execution_by_step = {}
        simulation_transfers = []
        pd_kv_lifecycle = []
        requests_by_id = {
            request.request_id: request for request in self.config.requests
        }
        router = LeastQueuedTokensRouter(
            self.config.deployment.deployment_id,
            self.backends,
            self.config.deployment.router,
        )
        resource_calendar = ExecutionResourceCalendar()
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
        pipeline_batch_pools = frozenset(
            name for name, backend in self.backends.items()
            if (isinstance(backend, VLLMBackend)
                and backend.config.scheduler_pipeline_depth == 2
                and self.config.deployment.worker_pools[name].parallel_plan.config.pipeline_parallel_size == 2))
        if pipeline_batch_pools:
            if self.config.deployment.mode != "colocated" or len(self.backends) != 1:
                raise NotImplementedError("native GLM PP2 batching requires one colocated pool")
            pool_name, = pipeline_batch_pools
            pool = self.config.deployment.worker_pools[pool_name]
            runtime_info = self.backends[pool_name].runtime_info
            if (self.config.timing_mode != "device_only" or pool.hardware_id != "nvidia_h200"
                    or pool.parallel_plan.config.tensor_parallel_size != 4
                    or "effective_native_pp_batch_queue_depth" not in runtime_info
                    or runtime_info["effective_native_pp_batch_queue_depth"] != 2):
                raise NotImplementedError("native GLM PP2 batches require one colocated H200 TP4 pool with device-only timing")
        # Retain the actual routing decision for completion. A source can
        # have several D neighbors with independent pinned cache pages.
        handoff_destinations = {}
        pending_handoffs = {}
        v4_hidden_windows = {}
        v4_paired_admissions = {}
        controlled_preload_pins = {}
        released_route_assignments = set()
        draft_pools = _glm_draft_fits_pools(self.config, self.backends.values())
        request_bound = _execution_request_bound(self.config, self.backends.values())
        bounded_queries = frozenset()
        single_ingress = frozenset()
        full_prompts = frozenset()
        if collection_window.transient_source and self._can_batch_glm_declarations(draft_pools):
            bounded_queries = _glm_bounded_query_pools(self.config, self.backends.values(), draft_pools)
            single_ingress = _glm_single_ingress_pools(
                self.config, self._ingress_engine_ids, bounded_queries, request_bound)
            if request_bound != 1:
                full_prompts = _glm_full_prompt_pools(self.config, self.backends, bounded_queries)
            collection_window.begin_declarations()
        execution = ServingExecutionContext(
            self.config.model,
            self.config.deployment,
            self.hardware_by_id,
            self.config.launch,
            self.config.compute,
            self.config.runtime_inputs,
            cache_policy=self.config.cache_policy,
            operator_program=self.config.operator_program,
            step_request_bound=request_bound,
            _glm_draft_fits_pools=draft_pools,
            _glm_bounded_query_pools=bounded_queries,
            _glm_single_ingress_pools=single_ingress,
            _glm_full_prompt_pools=full_prompts,
            _v3_query_tokens=self._v3_query_tokens(),
            trace_memory_accesses=self.config.trace_memory_accesses,
            host_launch_profiles=self.config.host_launch_profiles,
            host_runtime_prepare_profiles=self.config.host_runtime_prepare_profiles,
            runtime_prepare_event_builder=self.config.runtime_prepare_event_builder,
            materialize_timeline_details=(retain_full_steps or self.config.record_execution_timeline),
            model_source_inputs_by_step=self.config.model_source_inputs_by_step,
            collect_source_state=self.config.collect_source_state,
        )
        if (collection_window.declarations
                and execution._source_program_cache.mtp_programs.keys() != draft_pools):
            collection_window.finish_batch()

        def request_placement(pool_name, request_id):
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            pool = self.config.deployment.worker_pools[pool_name]
            size = pool.parallel_plan.config.data_parallel_size
            if size == 1:
                return 0, pool.ranks
            backend = self.backends[pool_name]
            if not isinstance(backend, VLLMBackend) or backend.data_parallel_size != size:
                raise ValueError("request placement requires this pool's actual DP Scheduler owners")
            replica = backend.request_data_parallel_rank(request_id)
            width = pool.parallel_plan.config.worker_count // size
            return replica, pool.ranks[replica * width:(replica + 1) * width]

        af_replay_loads: defaultdict[str, set[int]] = defaultdict(set)

        @_streaming_metadata_scope(retain_full_steps)
        def step_duration(pool_name, backend_step, start_time_s):
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            backend = self.backends[pool_name]
            if isinstance(backend, VLLMBackend) and backend.config.is_prefill_only:
                for request_id in backend_step.finished_request_ids:
                    preload = (self.config.closed_loop_controller is not None
                        and self.config.closed_loop_controller.retain_prefill_prefix(request_id))
                    if requests_by_id[request_id].output_tokens > 1 or preload:
                        blocks = backend.retain_pd_kv(request_id)
                        if preload:controlled_preload_pins[request_id]=pool_name
                        pd_kv_lifecycle.append({"action": "retain_controlled_preload" if preload else "retain_source", "pool": pool_name,
                            "ranks": request_placement(pool_name, request_id)[1],
                            "data_parallel_rank": request_placement(pool_name, request_id)[0], "request_id": request_id, "time_s": start_time_s, "block_groups": blocks})
            if backend_step.schedule.pool_name != pool_name:
                raise ValueError("backend step pool does not match scheduler pool")
            step_uses_mtp = any(
                scheduled.mtp_acceptance_source_kind != "disabled"
                for scheduled in backend_step.schedule.requests
            )
            if (step_uses_mtp
                    and self.config.deployment.mode != "colocated"):
                pool_phase = backend_phase(self.backends[pool_name].config.role)
                operator_group = worker_role_operator_group(
                    self.backends[pool_name].config.role)
                pd_mtp = (
                    self.config.deployment.mode == "pd_disagg"
                    and (pool_phase == "decode" or pool_phase == "prefill"
                         and self.config.runtime_inputs.glm_pd_draft_kv)
                    and isinstance(backend, VLLMBackend)
                )
                pd_af_mtp = (
                    self.config.deployment.mode == "pd_af_disagg"
                    and pool_phase == "decode"
                    and operator_group == "attention"
                    and len(self._ingress_engine_ids) == 1
                    and len(self._decode_engine_ids) == 1
                    and self.backends[pool_name].config.max_requests == 1
                    and self._enable_pd_af_mtp
                )
                if self._af_drafter is not None:
                    _validate_standalone_af_mtp_step(backend_step, self._af_drafter)
                if pd_af_mtp:
                    _validate_pd_af_mtp_step(
                        backend_step,
                        fixed_accepted_tokens=(
                            self._pd_af_mtp_fixed_accepted_tokens),
                    )
                if not pd_mtp and not pd_af_mtp and self._af_drafter is None:
                    raise NotImplementedError(
                        "non-colocated MTP requires a native Decode Scheduler, "
                        "a bound P draft handoff or a validated AF proposal contract")
            lifecycle = (self._kv_lifecycles[pool_name]
                if pool_name in self._kv_lifecycles else self._kv_lifecycle)
            if lifecycle is None:
                if any(
                        event.action in (
                            KVCacheAction.LOAD, KVCacheAction.EVICT,
                            KVCacheAction.STORE)
                        for event in backend_step.kv_cache_events):
                    raise ValueError(
                        "KV load/evict events require a tier lifecycle manager")
                transfer_events = ()
            else:
                backend_step, transfer_events = (
                    lifecycle.prepare_step(backend_step))
                if self._af_drafter is not None and self.kv_lifecycle_replay is not None:
                    _validate_af_mtp_replay_reads(backend_step, transfer_events, af_replay_loads)
            if self.hardware_by_pool:
                execution.hardware_by_id = self._execution_hardware_for_pool(pool_name)
            batch = (resource_calendar.ordered_device_batch(
                pool_name, self.config.deployment.worker_pools[pool_name].ranks)
                if pool_name in pipeline_batch_pools else nullcontext())
            with batch:
                components = execution.execute_step(
                    backend_step.schedule,
                    kv_cache_events=backend_step.kv_cache_events,
                    embedding_token_ids=backend_step.embedding_token_ids,
                    model_source_inputs=backend_step.model_source_inputs,
                    worker_request_state=backend_step.worker_request_state,
                    require_timeline_details=bool(transfer_events),
                    origin_time_s=start_time_s,
                    shared_resource_calendar=resource_calendar,
                )
            # A successful source binding may also be inside a wrapper
            # with its own fresh work, including a terminal DMA wave.
            from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.physical_kernel_plan import PhysicalKernelPlan
            bound_decode = (not retain_full_steps
                and (execution.recorded_source_program_bound
                    or execution._step_reuse.last.step_operator_graph[0]
                    or type(components.physical_kernel_plan) is PhysicalKernelPlan
                    and components.physical_kernel_plan.terminal_extension() is not None)
                and backend_step.schedule.token_count > 0
                and all(row.phase == "decode" for row in backend_step.schedule.requests))
            bound_source = execution._step_reuse.last.step_operator_graph[0]
            collection_window.observe(backend_step.schedule, bound_decode=bound_decode,
                bound_source=bound_source, completed_steps=streamed_step_count, lifecycle=lifecycle,
                native_stream=(collection_window.transient_source and lifecycle is not None
                    and not bound_decode and not bound_source and not _BYPASS_REUSE.get()
                    and self._can_batch_native_host_steps()))
            workload = components.workload
            physical_kernel_plan = components.physical_kernel_plan
            predictions = components.predictions
            execution_timeline = components.execution_timeline
            simulation_step = SimulationStep(
                backend_step=backend_step,
                workload=workload,
                physical_kernel_plan=physical_kernel_plan,
                predictions=predictions,
                execution_timeline=execution_timeline,
                source_activation_memory=components.source_activation_memory,
                source_state_summary=components.source_state_summary,
                graph_execution=components.graph_execution,
            )
            if components.source_activation_memory is not None:
                source_memory.consume_step(backend_step.schedule,
                    self.config.deployment.worker_pools[backend_step.schedule.pool_name], components.source_activation_memory)
            if retain_full_steps:
                simulation_steps.append(simulation_step)
            else:
                step_id = backend_step.schedule.step_id
                if step_id in pending_streaming_steps:
                    raise RuntimeError(
                        "streaming simulation received a duplicate pending "
                        "step")
            if lifecycle is not None:
                lifecycle.complete_step(
                    backend_step,
                    transfer_events,
                    workload,
                    physical_kernel_plan,
                    predictions,
                    execution_timeline,
                )
            duration = simulation_step.worker_duration_s(async_dma=pool_name in self._kv_lifecycles)
            if not retain_full_steps:
                pending_streaming_steps[step_id] = (simulation_step, duration)
            return duration

        def before_step_complete(backend_step, virtual_time_s):
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            ids = execution.pending_v4_nextn_bootstrap_completions(backend_step.schedule,
                completion_time_s=virtual_time_s)
            backend = self.backends[backend_step.schedule.pool_name]
            if not isinstance(backend, VLLMBackend):
                raise ValueError("V4 source finalization requires its actual native backend")
            native_ranges = execution.pending_v4_native_write_ranges(backend_step.schedule,
                completion_time_s=virtual_time_s)
            snapshots = {request_id: backend.snapshot_v4_native_cache(request_id, start, end)
                for request_id, start, end in native_ranges}
            execution.bind_completed_v4_native_cache_writes(backend_step.schedule, snapshots,
                completion_time_s=virtual_time_s, backend=backend)
            for request_id in ids:
                backend.complete_v4_pd_tail_bootstrap(request_id)
                pd_kv_lifecycle.append({"action": "publish_tail_after_source", "pool": backend.config.pool_name,
                    "request_id": request_id, "time_s": virtual_time_s,
                    "step_id": backend_step.schedule.step_id})
            execution.ack_v4_nextn_source_completion(backend_step.schedule,
                completion_time_s=virtual_time_s)

        @_streaming_metadata_scope(retain_full_steps)
        def on_step_complete(backend_step, virtual_time_s):
            nonlocal streamed_step_count, streamed_kernel_call_count
            name = backend_step.schedule.pool_name
            if name in self._kv_lifecycles:
                self._kv_lifecycles[name].advance_native_frontier(virtual_time_s,
                    completed_step_id=backend_step.schedule.step_id)
                self._kv_lifecycles[name].apply_completed_simple_cpu_releases(
                    self.backends[name].take_modeled_simple_cpu_releases())
            step_id = backend_step.schedule.step_id
            if not retain_full_steps:
                pending_streaming_step, entry = _finish_streaming_step(
                    pending_streaming_steps, backend_step, virtual_time_s, async_dma=name in self._kv_lifecycles)
                self.streaming_step_consumer(
                    pending_streaming_step, entry)
                if (collection_window.declarations and not streamed_step_count
                        and not self._can_batch_glm_declarations(draft_pools)):
                    collection_window.finish_batch()
                if (self.config.runtime_inputs.graphs_by_pool
                        or self.config.runtime_inputs.graph_execution.device_version is not None):
                    graph_execution_by_step[step_id] = pending_streaming_step.graph_execution
                if self.config.timing_mode != "device_only":
                    timeline = pending_streaming_step.execution_timeline
                    streamed_step_timings.append(StreamingStepTiming(
                        step_id,
                        timeline.predicted_device_time_s,
                        timeline.launch_cpu_time_s,
                        timeline.launch_critical_path_s,
                        timeline.host_device_overlap_s,
                        timeline.eager_dispatch_count,
                        timeline.graph_replay_count,
                        timeline.launch_kinds,
                    ))
                streamed_step_count += 1
                streamed_kernel_call_count += (
                    pending_streaming_step.physical_kernel_plan.logical_call_count)
            if self.progress_callback is not None:
                self.progress_callback(backend_step, virtual_time_s)

        def route_request(request, now):
            if request.request_id not in requests_by_id:
                controller = self.config.closed_loop_controller
                if controller is None:
                    raise ValueError('dynamic ingress requires an explicit closed-loop controller')
                canonical = controller.canonical_request(request.request_id)
                if request != canonical:
                    raise ValueError('dynamic ingress disagrees with the controller-issued request')
            else:
                canonical = requests_by_id[request.request_id]
            if (request.input_tokens != canonical.input_tokens or request.output_tokens != canonical.output_tokens
                    or request.prefix_hit_tokens != canonical.prefix_hit_tokens):
                raise ValueError("ingress changed the bound request lengths or prefix contract")
            requests_by_id[request.request_id] = request
            candidates=self._ingress_engine_ids
            if self.config.closed_loop_controller is not None:
                candidates=self.config.closed_loop_controller.prefill_candidates(request.request_id,candidates)
                if not candidates or not set(candidates)<=set(self._ingress_engine_ids):
                    raise ValueError("client ingress candidates must be deployed P instances")
            placements = {}
            if request.prefix_hbm_ratio is not None:
                for name in candidates:
                    cfg = self.backends[name].config
                    host = name in self._kv_lifecycles
                    bound = resolve_private_prefix(request, cfg.kv_block_size_tokens,
                        hbm_ratio=request.prefix_hbm_ratio, host_enabled=host,
                        initial_host_backup=self.config.initial_host_backup)
                    hit = scheduler_effective_prefix_hit_tokens(bound, cfg.kv_block_size_tokens)
                    prefix = bound.private_prefix
                    host_tokens = hit if prefix.initial_host_backup else hit - prefix.hbm_tokens
                    if host:
                        tiers = self.config.deployment.worker_pools[name].kv_cache
                        budget = next(t.capacity_bytes for t in tiers.tiers if t.name == "host")
                        if (host_tokens + cfg.kv_block_size_tokens) * tiers.bytes_per_token > budget:
                            continue
                    if hit // cfg.kv_block_size_tokens < cfg.num_kv_blocks:
                        placements[name] = bound
                if not placements:
                    raise ValueError(f"{request.request_id}: private prefix exceeds usable Host or HBM capacity "
                                     f"on all ingress pools {candidates}")
                candidates = tuple(placements)
            # Selection observes the existing backlog. Only the selected
            # Scheduler determines the reusable pages for this reservation.
            decision = router.route(
                request.request_id,
                self._ingress_stage,
                candidates,
                request.input_tokens,
                now,
            )
            if placements:
                request = placements[decision.selected_engine_id]
                requests_by_id[request.request_id] = request
            if request.prefix_hit_tokens:
                engine = decision.selected_engine_id
                block = self.backends[engine].config.kv_block_size_tokens
                hits = scheduler_effective_prefix_hit_tokens(request, block)
                router.set_request_tokens(request.request_id, self._ingress_stage,
                                          request.input_tokens - hits, engine)
            return decision

        def admit_v4_request(pool_name, request, now):
            """Admit actual P work together with its pinned native D destination."""
            from astermind.engine.compute.uni3sim.src.serving.schedule.multi_pool_engine import try_admit_v4_native_pd_pair
            backend = self.backends[pool_name]
            phase = backend_phase(backend.config.role)
            if phase == "decode":
                if request.request_id not in v4_paired_admissions:
                    raise ValueError("V4 D admission has no actually reserved paired P request")
                p_name, d_name, admission = v4_paired_admissions[request.request_id]
                if d_name != pool_name or not admission.admitted:
                    raise ValueError("V4 D admission differs from its actual paired native reservation")
                # Native import and the physical target/hidden completion
                # callback have already run before this causal engine hook.
                backend.add_request(request)
                del v4_paired_admissions[request.request_id]
                return True
            if phase != "prefill":
                raise ValueError("V4 paired source admission requires actual P/D pool roles")
            if request.request_id in v4_paired_admissions:
                raise ValueError("V4 P request cannot receive another paired native admission")
            if not execution.can_admit_v4_nextn_pd_prefill(pool_name, request.request_id):
                return False
            if request.output_tokens <= 1:
                # A request ending at P needs no fabricated D work/reservation.
                observed, events = backend.query_v4_native_prefix_with_allocation_events(request, None)
                if observed.actual_hit_tokens:
                    execution.validate_v4_native_prefix_source(observed, events)
                final, admitted = backend.try_add_request_with_v4_native_prefix(request, None)
                if admitted and final.actual_hit_tokens:
                    if final != observed:
                        raise ValueError("V4 terminal P admission changed its verified native prefix")
                    execution.adopt_v4_admitted_prefix_input(final, backend=backend,
                        admission_credential=backend._v4_admitted_prefix_credential(final))
                if admitted:
                    execution.reserve_v4_nextn_pd_prefill_lane(pool_name, request)
                return admitted
            d_name, = self._decode_destinations(pool_name)
            destination = self.backends[d_name]

            def validate_sources(actual_request, prefix):
                for owner, facts in ((backend, prefix.source_capped), (destination, prefix.destination_capped)):
                    if facts.actual_hit_tokens:
                        observed, events = owner.query_v4_native_prefix_with_allocation_events(
                            actual_request, facts.requested_cap_tokens)
                        if observed != facts:
                            raise ValueError("V4 paired native lookup changed before completed source validation")
                        execution.validate_v4_native_prefix_source(observed, events)

            admission = try_admit_v4_native_pd_pair(backend, destination, request, validate_sources)
            pd_kv_lifecycle.append({"action": "paired_native_admission", "request_id": request.request_id,
                "time_s": now, "admitted": admission.admitted,
                "destination_reservation_cancelled": admission.destination_reservation_cancelled,
                "common_hit_tokens": admission.prefix.common_hit_tokens,
                "P": asdict(admission.source_final), "D": asdict(admission.destination_final)})
            if not admission.admitted:
                return False
            execution.reserve_v4_nextn_pd_prefill_lane(pool_name, request)
            if admission.prefix.common_hit_tokens:
                execution.adopt_v4_admitted_prefix_input(admission.source_final, backend=backend,
                    admission_credential=backend._v4_admitted_prefix_credential(admission.source_final))
                execution.adopt_v4_reserved_prefix_tail_input(admission.destination_final, backend=destination)
            v4_paired_admissions[request.request_id] = pool_name, d_name, admission
            return True

        # Closed-loop requests can acquire content identities lazily at
        # issue time. The admission hook tests the materialized request.
        bind_private = any(r.prefix_hbm_ratio is not None for r in self.config.requests)
        scoped_pd = bool(self._decode_engine_ids) and (
            self.config.closed_loop_controller is not None or any(
                r.private_prefix is not None or r.prompt_token_ids is not None for r in self.config.requests))

        def admit_pd_request(pool_name, request, now):
            backend = self.backends[pool_name]
            if not backend.config.is_decode_only and request.prefix_hbm_ratio is not None:
                request = requests_by_id[request.request_id]
            if (backend.config.is_decode_only and isinstance(backend, VLLMBackend)
                    and backend.uses_pd_prefix(request)):
                _, _, ready = backend.pd_destination_prefix(request.request_id)
                if not ready:
                    return False
                request = replace(request, arrival_time_s=now)
                pd_kv_lifecycle.append({"action": "admit_destination", "request_id": request.request_id,
                    "pool": pool_name, "time_s": now})
            backend.add_request(request)
            return True

        def dispatch_pending_handoffs(now):
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            handoffs = []
            # FIFO by real P completion. Keep the source's native blocks held
            # while D is full; neither a copy nor a route assignment exists yet.
            for request_id, (pool_name, original) in tuple(pending_handoffs.items()):
                destinations = self._decode_destinations(pool_name)
                destination_request = replace(original, arrival_time_s=now, prefix_hit_tokens=0,
                    private_prefix=(replace(original.private_prefix, hbm_tokens=0, initial_host_backup=False)
                                    if original.private_prefix is not None else None))
                if (self.config.runtime_inputs.glm_pd_draft_kv
                        and destination_request.private_prefix is None and destination_request.prompt_token_ids is None):
                    raise ValueError("GLM draft KV handoff requires a scoped prefix at both endpoints")
                capacity_snapshot, rejected = (), ()
                receive_binding = None
                if self._v4_nextn_pd:
                    destination_name, = destinations
                    destination_backend = self.backends[destination_name]
                    if request_id not in v4_paired_admissions:
                        raise ValueError("V4 handoff has no actually pinned paired D destination")
                    admitted_p, admitted_d, admission = v4_paired_admissions[request_id]
                    if admitted_p != pool_name or admitted_d != destination_name or not admission.admitted:
                        raise ValueError("V4 handoff changed its admitted native endpoint identities")
                    facts, blocks = admission.destination_final, admission.destination_block_ids
                    if blocks is None:
                        raise ValueError("V4 paired success omitted its actual native D block reservation")
                    actual = destination_backend.snapshot_v4_native_cache(request_id, 0, original.input_tokens)
                    if tuple(group.block_ids for _, group, _ in actual) != blocks:
                        raise ValueError("V4 handoff lost its pinned actual native D block groups")
                    receive_binding = execution.try_reserve_v4_nextn_pd_receive(v4_hidden_windows[request_id],
                        reservation_time_s=now)
                    if receive_binding is None:
                        # This existing FIFO waits only for actual receive
                        # backing. No route/transfer has committed; P stays pinned.
                        break
                    decision = router.route(request_id, "prefill_to_decode", destinations,
                        1, now, source_engine_id=pool_name)
                    pd_kv_lifecycle.append({"action": "use_pinned_native_prefix_destination", "request_id": request_id,
                        "time_s": now, "facts": asdict(facts)})
                elif all(isinstance(self.backends[name], VLLMBackend) for name in destinations):
                    from astermind.engine.compute.uni3sim.src.serving.schedule.multi_pool_engine import reserve_pd_handoff_destination
                    admission = reserve_pd_handoff_destination(router, self.backends,
                        destinations, destination_request, pool_name, now)
                    if admission is None:
                        if self.config.timing_mode != "device_only":
                            raise NotImplementedError(
                                "PD destination KV backpressure currently requires device_only; "
                                "Host completion wakeup is not bound")
                        break
                    decision, blocks, capacity_snapshot, rejected = admission
                    destination_backend = self.backends[decision.selected_engine_id]
                else:
                    # Non-native backends retain their existing strict path;
                    # only actual native adapters expose atomic KV attempts.
                    decision = router.route(request_id, "prefill_to_decode", destinations,
                        1, now, source_engine_id=pool_name)
                    destination_backend = self.backends[decision.selected_engine_id]
                    if isinstance(destination_backend, VLLMBackend):
                        blocks = destination_backend.reserve_pd_destination(destination_request)
                scoped = (not self._v4_nextn_pd and isinstance(destination_backend, VLLMBackend)
                          and destination_backend.uses_pd_prefix(destination_request))
                local_hits = (destination_backend.pd_destination_prefix(request_id)[:2]
                              if scoped else (0, 0))
                hbm_tokens, host_tokens = local_hits
                prefix_end = sum(local_hits)
                if decision.selected_engine_id in self._kv_lifecycles:
                    lifecycle = self._kv_lifecycles[decision.selected_engine_id]
                    if len(blocks) != 1:
                        raise ValueError("PD Host reservation requires the bound single complete worker group")
                    block_tokens = destination_backend.config.kv_block_size_tokens
                    if block_tokens != lifecycle._manager.block_size_tokens:
                        raise ValueError(
                            "PD Host reservation block size disagrees with "
                            "the cache tier manager")
                    physical_page_id_groups = (
                        destination_backend
                        .pd_destination_physical_hbm_page_ids(blocks))
                    # A native LOAD reserves its own destinations when D's
                    # worker submits it. All other slots already belong to D.
                    for left, right in ((0, hbm_tokens // block_tokens),
                                        (prefix_end // block_tokens, len(blocks[0]))):
                        if right > left:
                            lifecycle._manager.apply_capacity_event(KVCacheEvent(
                                request_id, KVCacheAction.ALLOCATE, "hbm",
                                left * block_tokens, right * block_tokens,
                                (right - left) * lifecycle._manager.block_bytes,
                                hbm_physical_page_ids=physical_page_id_groups[0][left:right]))
                if isinstance(destination_backend, VLLMBackend):
                    pd_kv_lifecycle.append({"action": "reserve_destination", "pool": decision.selected_engine_id,
                        "ranks": request_placement(decision.selected_engine_id, request_id)[1],
                        "data_parallel_rank": request_placement(decision.selected_engine_id, request_id)[0],
                        "request_id": request_id, "time_s": now, "block_groups": blocks})
                    pd_kv_lifecycle[-1].update({"capacity_routing_snapshot": capacity_snapshot,
                        "capacity_rejected_destinations": rejected})
                    if scoped:
                        pd_kv_lifecycle[-1].update({"hbm_tokens": hbm_tokens, "host_tokens": host_tokens,
                            "wire_token_start": prefix_end, "wire_token_end": original.input_tokens})
                transfer_workload = None if prefix_end == original.input_tokens else build_pd_kv_transfer_workload(
                    request_id,
                    original.input_tokens,
                    self.config.model,
                    self.config.deployment.source,
                    pool_name,
                    decision.selected_engine_id,
                    cache_dtype=(self.config.model.compute_dtype if self.config.model.attention_layout == "standard_gqa"
                                 else self.config.runtime_inputs.attention_cache_dtype),
                    token_start=(admission.prefix.common_hit_tokens if self._v4_nextn_pd else prefix_end),
                    page_tokens=destination_backend.config.kv_block_size_tokens if scoped else None,
                    source_page_tokens=self.backends[pool_name].config.kv_block_size_tokens if scoped else None,
                    include_draft=self.config.runtime_inputs.glm_pd_draft_kv,
                    source_data_parallel_rank=request_placement(pool_name, request_id)[0],
                    destination_data_parallel_rank=request_placement(decision.selected_engine_id, request_id)[0],
                )
                if self._v4_nextn_pd:
                    hidden = build_pd_v4_nextn_hidden_transfer_workload(v4_hidden_windows[request_id], self.config.deployment.source,
                        receive_binding=receive_binding)
                    transfer_workload = StepOperatorGraph((*transfer_workload.nodes, *hidden.nodes))
                physical_transfers = []
                for transfer_node in (() if transfer_workload is None else transfer_workload.nodes):
                    lane_workload = StepOperatorGraph((transfer_node,))
                    # PD KV movement is issued outside model Graph capture.
                    # Keep its Host submission contract explicit so Host
                    # timing does not try to infer a Graph mode from a
                    # model ScheduleStep that does not exist here.
                    if self.hardware_by_pool:
                        # This sensitivity contract perturbs local GPU pools;
                        # shared P-to-D network transport retains its baseline.
                        execution.hardware_by_id = dict(self.hardware_by_id)
                    transfer_components = execution.execute_workload(
                        lane_workload,
                        origin_time_s=decision.dispatch_time_s,
                        shared_resource_calendar=resource_calendar,
                        runtime_graph_mode="NONE",
                        # The handoff consumes the physical interval even
                        # when model-step history is retained as summaries.
                        require_timeline_details=True,
                    )
                    transfer_plan = transfer_components.physical_kernel_plan
                    transfer_predictions = transfer_components.predictions
                    transfer_timeline = (
                        transfer_components.execution_timeline)
                    if len(transfer_plan.calls) != 1:
                        raise RuntimeError(
                            "each PD KV lane must lower to exactly one call")
                    transfer_call = transfer_plan.calls[0]
                    if len(transfer_timeline.intervals) != 1:
                        raise RuntimeError(
                            "each PD KV lane requires one physical interval")
                    transfer_interval, = transfer_timeline.intervals
                    if (transfer_interval.call_id != transfer_call.call_id
                            or not math.isclose(transfer_interval.end_time_s,
                                transfer_timeline.duration_s,
                                rel_tol=1e-12, abs_tol=1e-15)):
                        raise RuntimeError(
                            "PD KV lane interval disagrees with its timeline")
                    transfer_reserved_resources = (
                        call_reserved_resource_ids(transfer_call))
                    simulation_transfers.append(SimulationTransfer(
                        request_id=request_id,
                        source_engine_id=pool_name,
                        destination_engine_id=(
                            decision.selected_engine_id),
                        workload=lane_workload,
                        physical_kernel_plan=transfer_plan,
                        predictions=transfer_predictions,
                        execution_timeline=transfer_timeline,
                    ))
                    physical_transfers.append(HandoffTransfer(
                        transfer_id=transfer_node.node_id,
                        transfer_duration_s=(transfer_interval.end_time_s
                            - transfer_interval.start_time_s),
                        transfer_submission_s=max((
                            event.end_time_s for event in transfer_timeline.host_intervals), default=0.0),
                        reserved_interval=(
                            decision.dispatch_time_s + transfer_interval.start_time_s,
                            decision.dispatch_time_s + transfer_interval.end_time_s),
                        transfer_resource_id=(
                            transfer_node.attributes["resource_id"]),
                        transfer_link=transfer_node.attributes["link"],
                        transfer_reserved_resource_ids=(
                            transfer_reserved_resources),
                        transfer_byte_count=(
                            transfer_node.attributes["bytes"]),
                        bandwidth_segments=tuple(
                            (decision.dispatch_time_s + start, decision.dispatch_time_s + end, count)
                            for start, end, count in transfer_interval.bandwidth_segments),
                    ))
                if self._v4_nextn_pd:
                    execution.stage_v4_target_pd_import(self.backends[pool_name], destination_backend,
                        request_id, original.input_tokens, transfer_workload, tuple(physical_transfers))
                handoffs.append(HandoffDispatch(
                    decision=decision,
                    request=destination_request,
                    transfers=tuple(physical_transfers), local_tokens=prefix_end,
                ))
                handoff_destinations[request_id] = decision.selected_engine_id
                del pending_handoffs[request_id]
            return tuple(handoffs)

        def on_completion(pool_name, backend_step, now):
            pool_phase = backend_phase(self.backends[pool_name].config.role)
            finished = set(backend_step.finished_request_ids)
            if pool_phase == "prefill":
                assignment_stage = "ingress_to_prefill"
            elif pool_phase == "decode":
                assignment_stage = "prefill_to_decode"
            elif pool_phase == "colocated":
                assignment_stage = "ingress_to_colocated"
            else:
                raise ValueError(f"unknown backend phase: {pool_phase!r}")
            for scheduled in backend_step.schedule.requests:
                assignment_key = (assignment_stage, scheduled.request_id)
                if assignment_key in released_route_assignments:
                    if not _is_discarded_async_terminal_step(
                            backend_step,
                            scheduled,
                            self.backends[pool_name].config.scheduler_pipeline_depth,
                    ):
                        raise RuntimeError(
                            "a released route assignment received additional "
                            f"logical work: {assignment_key!r}")
                    continue
                original = requests_by_id[scheduled.request_id]
                if pool_phase == "decode":
                    # A resumed vLLM request replays evicted context as a
                    # prefill-shaped row without returning to the P instance.
                    decode_recompute = (
                        scheduled.phase == "prefill"
                        and (
                            scheduled.resumed_from_preemption
                            or scheduled.recomputed_tokens > 0
                        )
                    )
                    if scheduled.phase != "decode" and not decode_recompute:
                        raise RuntimeError(
                            "decode backend attempted work that is neither "
                            "decode nor preemption recompute")
                    remaining = (
                        0 if scheduled.request_id in finished else 1)
                elif scheduled.phase == "prefill":
                    computed_end = min(
                        original.input_tokens,
                        scheduled.computed_tokens + scheduled.input_tokens,
                    )
                    remaining_prompt = original.input_tokens - computed_end
                    if pool_phase == "prefill":
                        remaining = remaining_prompt
                    elif pool_phase == "colocated":
                        if remaining_prompt:
                            remaining = remaining_prompt
                        elif scheduled.request_id in finished:
                            remaining = 0
                        else:
                            remaining = 1
                    else:
                        raise RuntimeError(
                            "unexpected prefill work on a decode backend")
                elif scheduled.phase == "decode":
                    if pool_phase != "colocated":
                        raise RuntimeError(
                            "non-colocated backend attempted decode work")
                    remaining = (
                        0 if scheduled.request_id in finished else 1)
                else:
                    raise ValueError(
                        f"unknown scheduled phase: {scheduled.phase!r}")
                router.set_request_tokens(
                    scheduled.request_id,
                    assignment_stage,
                    remaining,
                    pool_name,
                )
                if remaining == 0:
                    released_route_assignments.add(assignment_key)
            if pool_phase == "prefill" and finished:
                scheduled_by_id = {scheduled.request_id: scheduled for scheduled in backend_step.schedule.requests}
                for request_id in backend_step.finished_request_ids:
                    if request_id in handoff_destinations or request_id in pending_handoffs:
                        raise RuntimeError(f"request {request_id!r} was handed off more than once")
                    original = requests_by_id[request_id]
                    produced = backend_step.generated_tokens[request_id]
                    if produced < original.output_tokens:
                        if produced != 1:
                            raise NotImplementedError(
                                "current vLLM-compatible PD handoff requires the "
                                "prefill engine to produce exactly one first token")
                        scheduled = scheduled_by_id[request_id]
                        if scheduled.raw_model_output_tokens != 1:
                            raise RuntimeError(
                                "PD prefill handoff requires exactly one raw "
                                f"terminal seed for {request_id!r}")
                        if self.config.runtime_inputs.glm_pd_draft_kv:
                            # P runs its drafter for the input KV, then terminates.
                            # D receives the seed and both caches, never P's
                            # speculative candidates or sampled acceptance.
                            if (scheduled.mtp_accepted_tokens or scheduled.mtp_next_proposed_tokens
                                    or scheduled.mtp_verified_tokens != scheduled.mtp_padding_tokens
                                    or scheduled.mtp_proposer_tokens not in (
                                        0, self.config.runtime_inputs.glm_target_num_speculative_tokens)):
                                raise RuntimeError("GLM PD may transfer draft KV but no unverified token outputs")
                        elif (scheduled.mtp_proposer_mode != "disabled"
                                or scheduled.mtp_acceptance_source_kind != "disabled"
                                or scheduled.mtp_acceptance_source_id != "disabled"
                                or any((
                                    scheduled.mtp_proposed_tokens,
                                    scheduled.mtp_verified_tokens,
                                    scheduled.mtp_accepted_tokens,
                                    scheduled.mtp_rejected_tokens,
                                    scheduled.mtp_proposer_tokens,
                                    scheduled.mtp_next_proposed_tokens,
                                ))):
                            raise RuntimeError(
                                "PD prefill handoff cannot carry, verify, accept, "
                                f"or retain MTP draft state for {request_id!r}")
                        if self._v4_nextn_pd:
                            v4_hidden_windows[request_id] = execution.prepare_v4_nextn_pd_window(
                                pool_name, self._decode_destinations(pool_name)[0], request_id,
                                seed_token_id=(original.output_token_ids[0] if original.output_token_ids is not None
                                    else self.backends[pool_name].model_feedback_token_id))
                        pending_handoffs[request_id] = (pool_name, original)
            return dispatch_pending_handoffs(now)

        closed_loop_clients = _closed_loop_clients(self.config)
        if closed_loop_clients is None:
            engine_requests = _open_loop_requests(self.config)
        else:
            initial_kv_receipts = []
            initial_cache_plan = closed_loop_clients.initial_cache_requests(
                self._ingress_engine_ids)
            retained_initial_ids = defaultdict(list)
            for pool_name, request, retain in initial_cache_plan:
                backend = self.backends[pool_name]
                from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
                if not isinstance(backend, VLLMBackend):
                    raise NotImplementedError('initial KV state requires a native vLLM backend')
                receipt = backend.initialize_prefix_cache(request, retain=retain)
                if self._v4_nextn_pd:
                    execution.bind_v4_declared_initial_cache(backend,receipt)
                    destination_receipts=[]
                    for destination in self._decode_destinations(pool_name):
                        target=self.backends[destination]
                        declared=target.initialize_prefix_cache(request,retain=retain)
                        execution.bind_v4_declared_initial_cache(target,declared)
                        destination_receipts.append(declared)
                    receipt={**receipt,'v4_destination_initial_states':tuple(destination_receipts)}
                initial_kv_receipts.append(receipt)
                if retain:
                    retained_initial_ids[pool_name].append(request.request_id)
                initial_host_events = tuple(KVCacheEvent(**event)
                    for event in receipt['initial_host_capacity_events'])
                if initial_host_events:
                    if pool_name not in self._kv_lifecycles:
                        raise ValueError('initial Host pages require the bound KV tier owner')
                    self._kv_lifecycles[pool_name]._manager.initialize_capacity(initial_host_events)
            for pool_name, request_ids in retained_initial_ids.items():
                self.backends[pool_name].release_initial_prefix_cache_pins(
                    tuple(request_ids))
            closed_loop_clients.acknowledge_initial_cache(tuple(initial_kv_receipts))
            engine_requests = tuple(closed_loop_clients.initial_requests())
        def transfer_completed(source, request_id, now):
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm import VLLMBackend
            backend = self.backends[source]
            if self._v4_nextn_pd:
                destination = handoff_destinations[request_id]
                self.backends[destination].complete_v4_pd_prefix_import(request_id)
                execution.bind_completed_v4_target_pd_import(self.backends[destination], request_id,
                    completion_time_s=now)
                execution.bind_v4_nextn_pd_window(v4_hidden_windows.pop(request_id), transport_ready_time_s=now)
            if isinstance(backend, VLLMBackend):
                runtime = self.config.runtime_inputs
                if self._glm_pd_draft_receiver:
                    destination = handoff_destinations[request_id]
                    gaps = self.backends[destination].complete_pd_draft_kv(
                        backend if runtime.glm_pd_draft_kv else None, request_id, requests_by_id[request_id].input_tokens)
                blocks = backend.release_pd_kv(request_id, time_s=now)
                if source in self._kv_lifecycles:
                    self._kv_lifecycles[source].apply_completed_simple_cpu_releases(
                        backend.take_modeled_simple_cpu_releases())
                pd_kv_lifecycle.append({"action": "release_source", "pool": source,
                    "ranks": request_placement(source, request_id)[1],
                    "data_parallel_rank": request_placement(source, request_id)[0], "request_id": request_id, "time_s": now, "blocks": blocks})
                if self._glm_pd_draft_receiver:
                    key = "draft_missing_intervals" if runtime.glm_pd_draft_kv else "destination_draft_missing_intervals"
                    pd_kv_lifecycle[-1][key] = gaps

        observed_lifecycle_events = 0
        def observe_queues(now):
            nonlocal observed_lifecycle_events
            observed_started = time.perf_counter()
            snapshot = {"time_s": now,
                "boundary": "after causal event batch before the next Scheduler plan; native planning state, not SM activity",
                "pools": {name: backend.request_queue_snapshot() for name, backend in self.backends.items()},
                "capacity_wait_handoffs": tuple(sorted(pending_handoffs)),
                "pd_kv_lifecycle_delta": tuple(pd_kv_lifecycle[observed_lifecycle_events:])}
            snapshot["native_snapshot_wall_s"] = time.perf_counter() - observed_started
            self.queue_observation_consumer(snapshot)
            observed_lifecycle_events = len(pd_kv_lifecycle)

        with ExitStack() as backend_lifecycle:
            # An inflight consumer must observe the incoming collection policy.
            if self.config.observation_end_time_s is not None:
                backend_lifecycle.enter_context(collection_window)
            for backend in self.backends.values():
                backend_lifecycle.enter_context(_managed_backend(backend,
                    censored_observation=self.config.observation_end_time_s is not None and not self.config.observation_drain))
            if collection_window.declarations:
                def close_interrupted_batch(exc_type, exc, tb):
                    if exc_type is not None or not streamed_step_count:
                        collection_window.finish_batch()

                backend_lifecycle.push(close_interrupted_batch)
            # All pools in this synchronous run use the same checked source
            # snapshot. Per-call operand and binding checks remain in predict.
            backend_lifecycle.enter_context(memory_prediction_source_scope())
            schedule_trace = run_multi_pool_schedule(
                self.backends,
                engine_requests,
                route_request,
                step_duration,
                {
                    pool_name: backend.config.scheduler_pipeline_depth
                    for pool_name, backend in self.backends.items()
                },
                on_completion=on_completion,
                reserve_transfer=resource_calendar.reserve_many,
                on_step_complete=on_step_complete,
                before_step_complete=(before_step_complete
                    if self.config.runtime_inputs.v4_nextn_num_speculative_tokens else None),
                timing_mode=self.config.timing_mode,
                closed_loop=closed_loop_clients,
                on_transfer_complete=transfer_completed,
                has_pending_handoffs=lambda: bool(pending_handoffs),
                observation_end_time_s=self.config.observation_end_time_s,
                drain_issued=self.config.observation_drain,
                on_queue_observation=observe_queues if self.queue_observation_consumer is not None else None,
                admit_request=(admit_v4_request if self._v4_nextn_pd else
                               admit_pd_request if scoped_pd or bind_private else None),
                overlapping_pipeline_pools=pipeline_batch_pools,
                external_events=self._kv_lifecycles,
                retry_handoffs=dispatch_pending_handoffs,
            )
            for request_id,pool_name in controlled_preload_pins.items():
                self.backends[pool_name].release_pd_kv(request_id)
                pd_kv_lifecycle.append({'action':'release_controlled_preload_at_window_end','pool':pool_name,
                    'request_id':request_id,'time_s':schedule_trace.end_time_s})
        bounded = self.config.observation_end_time_s is not None
        if bounded:
            for entry in schedule_trace.pending_entries:
                step_id = entry.backend_step.schedule.step_id
                pending_step, _ = pending_streaming_steps.pop(step_id)
                self.streaming_inflight_step_consumer(pending_step, entry)
        draining = not bounded or self.config.observation_drain
        if pending_handoffs and draining:
            raise RuntimeError("PD destination KV capacity never became available for pending handoffs: "
                + repr(tuple(pending_handoffs)))
        metrics_requests = (self.config.requests if closed_loop_clients is None or bounded
                            else closed_loop_clients.effective_request_stream())
        if draining:
            router.assert_drained()
        if not retain_full_steps:
            if pending_streaming_steps:
                raise RuntimeError(
                    "streaming simulation ended with pending steps")
            cache_stats = execution.cache_stats()
            performance_stats = execution.performance_stats()
            if self._kv_lifecycle is not None:
                kv_offload = self._kv_lifecycle.finish()
            else:
                kv_offload = None
            return StreamingSimulationResult(
                schedule_trace=schedule_trace,
                metrics=(None if bounded else compute_serving_metrics(
                    metrics_requests, schedule_trace,
                    _first_token_delivery_s(self.config))),
                num_steps=streamed_step_count,
                num_kernel_calls=streamed_kernel_call_count,
                num_simulation_transfers=len(simulation_transfers),
                pd_kv_lifecycle=tuple(pd_kv_lifecycle),
                recorded_transfers=(tuple(simulation_transfers) if self.config.record_execution_timeline else ()),
                step_timings=tuple(streamed_step_timings),
                graph_execution_by_step=graph_execution_by_step,
                execution_cache_stats=cache_stats,
                execution_performance_stats=performance_stats,
                source_activation_memory=source_memory.manifest(total_steps=streamed_step_count + len(schedule_trace.pending_entries)),
                kv_offload=kv_offload,
                kv_offload_by_pool={name: lifecycle.finish(native_connector=True,
                    observation_end_time_s=None if draining else schedule_trace.observation_end_time_s)
                    for name, lifecycle in self._kv_lifecycles.items()},
            )
        schedule_trace = _with_in_step_transfer_trace(
            schedule_trace, tuple(simulation_steps))
        if self._enable_pd_af_mtp:
            _validate_pd_af_mtp_run(
                self.config,
                tuple(simulation_steps),
                fixed_accepted_tokens=(
                    self._pd_af_mtp_fixed_accepted_tokens),
            )
        if self._kv_lifecycle is None:
            kv_offload = None
        else:
            kv_offload = self._kv_lifecycle.finish()
        return SimulationResult(
            transfer_deployment=self.config.deployment,
            schedule_trace=schedule_trace,
            metrics=compute_serving_metrics(
                metrics_requests, schedule_trace,
                _first_token_delivery_s(self.config)),
            steps=tuple(simulation_steps),
            source_activation_memory=source_memory.manifest(total_steps=len(simulation_steps)),
            transfers=tuple(simulation_transfers),
            pd_kv_lifecycle=tuple(pd_kv_lifecycle),
            kv_offload=kv_offload,
            kv_offload_by_pool={name: lifecycle.finish(native_connector=True,
                    observation_end_time_s=schedule_trace.observation_end_time_s)
                    for name, lifecycle in self._kv_lifecycles.items()},
            execution_cache_stats=execution.cache_stats(),
            execution_performance_stats=execution.performance_stats(),
            metrics_requests=(
                metrics_requests if closed_loop_clients is not None
                else None),
        )
