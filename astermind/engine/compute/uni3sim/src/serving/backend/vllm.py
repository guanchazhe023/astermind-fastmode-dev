"""No-GPU adapter for the real vLLM v1 Scheduler control plane.

The native construction path instantiates ``vllm.v1.core.sched.Scheduler``
directly.  It supplies the KV capacity instead of starting a worker profiler,
and feeds fabricated ``ModelRunnerOutput`` objects back after the virtual
execution time has elapsed.  No model runner, weights, CUDA context, KV tensor,
or sampler is created.

All vLLM imports are lazy so the rest of Midlayer remains usable in an
environment that does not install vLLM.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import IntEnum
from itertools import islice, repeat
import math
import os
from pathlib import Path
import time
from types import FunctionType
from typing import Any

from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE, check_serving_options
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import (
    worker_role_operator_group,
)
from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import mla_model_source, validate_v4_nextn
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_events import (
    KVCacheAction,
    KVCacheEvent,
    kv_cache_event_manifest,
)
from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import Ascend018CacheBlockSize
from astermind.engine.compute.uni3sim.src.serving.backend.vllm_hbframe import VLLMHBFrameState, VLLMHBFrameTiers
from astermind.engine.compute.uni3sim.src.serving.backend.vllm_prefix import (
    NativeBlockObserver, _native_group_reader, _native_page_matcher, _same_page_prefix,
)
from astermind.engine.compute.uni3sim.src.serving.backend.mtp_acceptance_replay import (
    COLOCATED_MTP_REPLAY_ADAPTER_CONTRACT,
    MTPAcceptanceReplay,
    MTPAcceptanceSchedulerContext,
    PD_DECODE_MTP_REPLAY_ADAPTER_CONTRACT,
    closed_loop_admission_contract_sha256 as _closed_loop_admission_contract_sha256,
    mtp_acceptance_replay_manifest,
    mtp_acceptance_step_from_backend_step,
    normalize_mtp_acceptance_replay_manifest,
    pd_decode_admission_contract_sha256,
)
from astermind.engine.compute.uni3sim.src.serving.backend.mtp_acceptance_assumption import (
    MTPAcceptanceAssumption,
    normalize_mtp_acceptance_assumption_manifest,
)
from astermind.engine.compute.uni3sim.src.serving.request_gen.request_stream import (
    RequestSpec,
    RequestStream,
    TieredInitialHistory,
    request_stream_sha256,
)
from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_model, pipeline_layer_ranges
from astermind.engine.compute.uni3sim.src.serving.schedule.backend_protocol import (
    BackendConfig,
    scheduler_effective_prefix_hit_tokens,
)
from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import (
    BackendStep, ScheduleStep, _ScheduledRequestBatch, _check_scheduled_blocks,
    is_non_mtp_async_terminal_placeholder,
)
from astermind.engine.compute.uni3sim.src.serving.host_timing import (
    EngineCoreHostRoundProfile,
    SchedulerHostProfile,
)
from fractions import Fraction

from astermind.engine.compute.uni3sim.src.serving.workload.source_checks_native import source_checks
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
    GLM_BLOCK_FP8_CONFIG_SHA256S,
    KIMI_K2_7_CODE_CONFIG_SHA256,
    ModelConfig,
    validate_named_target_identity,
    is_dense_parallel_model_scope,
    is_validated_qwen3_moe_ep2_model_scope,
)


# The native Scheduler supplies decisions only. It has no independently
# measured Forward timing service, so local process elapsed time is excluded
# from virtual time rather than sampled at simulation runtime.
_VIRTUAL_SCHEDULER_CPU_S = 0.0

VLLM_ASYNC_TERMINAL_GUARD_MODEL_VERSIONS = {
    "vllm_0_18_0_running_max_tokens_guard": "vllm_0_18_0",
    "vllm_0_24_0_running_max_tokens_guard": "vllm_0_24_0",
}


def validate_k3_native_mtp_contract(model, *, speculative_method, depth):
    """Reject an unbound native MTP path for public K3/K3.1 checkpoints."""
    if not isinstance(model, ModelConfig):
        raise TypeError("K3 native MTP validation requires the canonical ModelConfig")
    if type(depth) is not int or depth < 0:
        raise ValueError("K3 native MTP depth must be a non-negative integer")
    if not isinstance(speculative_method, str) or not speculative_method:
        raise ValueError("K3 native MTP method must be an explicit string")
    if model.kimi_k3_semantics is not None and depth > 0 and speculative_method == "mtp":
        raise NotImplementedError(
            "K3/K3.1 native MTP is unsupported: no verified native MTP "
            "weight/config/provider contract exists; use the explicit ngram "
            "or EAGLE3 proposal contract")
    return True


@dataclass(frozen=True)
class V4NativePrefixGroupFacts:
    """One genuine vLLM cache group's prefix-hit ownership."""

    group_index: int
    layer_names: tuple[str, ...]
    block_size_tokens: int
    is_eagle_group: bool
    block_ids: tuple[int, ...]
    null_mask: tuple[bool, ...]
    block_hash_hex: tuple[str | None, ...]
    block_hash_num_tokens: tuple[int | None, ...]
    ref_counts: tuple[int, ...]


@dataclass(frozen=True)
class V4NativePrefixFacts:
    """Read-only receipt from an exact native V4 fixed-point lookup."""

    pool_name: str
    request_id: str
    prompt_tokens: int
    candidate_hit_tokens: int
    requested_cap_tokens: int | None
    actual_hit_tokens: int
    uncached_shared_prefix_tokens: int
    cap_requeried: bool
    groups: tuple[V4NativePrefixGroupFacts, ...]


@dataclass(frozen=True)
class _VLLM030RequestRows:
    """Source projection of GPU RequestState rows, not a GPU state receipt.

    GPUModelRunner.finish_requests sorts removals; RequestState.add_request
    pops the free stack. Admission order comes from scheduled_new_reqs, not
    the model batch's independently ordered num_scheduled_tokens mapping.
    """
    capacity: int
    residents: tuple[tuple[str, int], ...]
    free_indices: tuple[int, ...]

    @classmethod
    def empty(cls, capacity):
        if type(capacity) is not int or capacity<1:
            raise ValueError('native request rows require a positive capacity')
        return cls(capacity,(),tuple(range(capacity)))

    def advance(self, *, finished_ids, new_ids):
        if (type(finished_ids) is not tuple or type(new_ids) is not tuple
                or len(set(finished_ids))!=len(finished_ids) or len(set(new_ids))!=len(new_ids)
                or any(type(key) is not str or not key for key in (*finished_ids,*new_ids))):
            raise ValueError('native request rows require distinct explicit finished/new request IDs')
        residents=dict(self.residents);free=list(self.free_indices)
        for key in sorted(finished_ids):
            if key in residents:
                free.append(residents[key]);del residents[key]
        for key in new_ids:
            # add_requests also removes a streaming request before re-adding.
            if key in residents:
                free.append(residents[key]);del residents[key]
            if not free:
                raise ValueError('native request row capacity exhausted before admission')
            residents[key]=free.pop()
        return type(self)(self.capacity,tuple(residents.items()),tuple(free))


class _LengthOnlyTokenIds(Sequence[int]):
    """Mutable constant-token sequence for the no-model Scheduler adapter."""

    __slots__ = ("_length", "_token_id")

    def __init__(self, token_id: int, length: int) -> None:
        self._token_id = _vllm_integer(token_id, "length-only token ID")
        self._length = _vllm_integer(length, "length-only token count")
        if self._length < 0:
            raise ValueError("vLLM length-only token count cannot be negative")

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, item):
        if isinstance(item, slice):
            selected = range(self._length)[item]
            return [self._token_id] * len(selected)
        index = item
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError("length-only token index out of range")
        return self._token_id

    def __iter__(self):
        return repeat(self._token_id, self._length)

    def __contains__(self, item) -> bool:
        return self._length > 0 and item == self._token_id

    def __eq__(self, other) -> bool:
        if isinstance(other, _LengthOnlyTokenIds):
            return (self._token_id, self._length) == (
                other._token_id, other._length)
        if isinstance(other, Sequence):
            return len(other) == self._length and all(
                token_id == self._token_id for token_id in other)
        return False

    def copy(self) -> "_LengthOnlyTokenIds":
        return _LengthOnlyTokenIds(self._token_id, self._length)

    def append(self, token_id: int) -> None:
        if token_id != self._token_id:
            raise ValueError(
                "length-only vLLM request received a non-dummy token")
        self._length += 1

    def extend(self, token_ids: Iterable[int]) -> None:
        appended = tuple(token_ids)
        if any(token_id != self._token_id for token_id in appended):
            raise ValueError(
                "length-only vLLM request received a non-dummy token")
        self._length += len(appended)

    def index(self, token_id: int, start: int = 0, stop: int | None = None) -> int:
        if token_id != self._token_id:
            raise ValueError(f"{token_id!r} is not in length-only token IDs")
        normalized_start, normalized_stop, _ = slice(
            start, stop, 1).indices(self._length)
        if normalized_start >= normalized_stop:
            raise ValueError(f"{token_id!r} is not in length-only token IDs")
        return normalized_start


def _vllm_integer(value: Any, field: str) -> int:
    if type(value) is not int and (isinstance(value, bool) or not isinstance(value, int)):
        raise TypeError(f"vLLM {field} must be an integer")
    return value


def _native_hbm_page_id(group_index: int, block_id: int) -> str:
    if (isinstance(group_index, bool) or not isinstance(group_index, int)
            or group_index < 0):
        raise ValueError(
            "native HBM page group index must be a non-negative integer")
    if (isinstance(block_id, bool) or not isinstance(block_id, int)
            or block_id < 0):
        raise ValueError(
            "native HBM block ID must be a non-negative integer")
    return f"vllm-group-{group_index}:gpu-block-{block_id}"


def _native_token_reader(view_type):
    """Bind the sequence sliced by vLLM 0.11/0.30 ConstantList.__getitem__."""
    methods = vars(view_type)
    if "__getitem__" not in methods or type(methods["__getitem__"]) is not FunctionType:
        return None
    getter = methods["__getitem__"]
    code = getter.__code__

    # Check the method at binding time too. A transformed slice can use
    # the same attribute name. Compare with this interpreter's direct read.
    def direct(view, key):
        return view._x[key]

    if (code.co_argcount != 2 or code.co_kwonlyargcount
            or code.co_names != direct.__code__.co_names or code.co_code != direct.__code__.co_code):
        return None

    def read(view):
        if (type(view) is view_type and "__getitem__" in methods
                and methods["__getitem__"] is getter and getter.__code__ is code):
            # The native method returns self._x[item]. Read _x only once,
            # including when its contents require the regular slice below.
            return view._x
        return view

    return read


@dataclass(frozen=True, slots=True)
class _AsyncTranscript:
    """Validated declarations only. The native prefix is read on every query."""

    prompt: tuple[int, ...]
    output: tuple[int, ...]
    read_native: Callable[[Sequence[int]], Sequence[int]] | None = field(
        default=None, repr=False, compare=False)

    def __post_init__(self):
        for ids in (self.prompt, self.output):
            if not isinstance(ids, tuple) or any(type(token) is not int or token < 0 for token in ids):
                raise ValueError("explicit async token transcript requires nonnegative integer IDs")

    def resolve(self, token_ids, num_tokens, start, end):
        prompt_end = len(self.prompt)
        checks = source_checks() if self.prompt else None
        if (checks is not None and self.read_native is not None and not _BYPASS_REUSE.get()
                and start >= prompt_end and end <= prompt_end + len(self.output)):
            # Compare the complete live prompt and all resolved output IDs.
            # Never retain the mutable list or a successful match across steps.
            token_ids = self.read_native(token_ids)
            if (type(token_ids) is list and len(token_ids) == num_tokens
                    and checks.same_prefix(token_ids, self.prompt, self.output)):
                return self.output[start - prompt_end:end - prompt_end]
        # Keep the normal slice and value comparisons for a changed reader
        # or equal IDs held in distinct objects.
        resolved = token_ids[:] if checks is not None else tuple(token_ids)
        same_prompt = checks is not None and checks.same_prefix(resolved, self.prompt)
        if (len(resolved) != num_tokens or end > prompt_end + len(self.output)
                or (not same_prompt and self.prompt[:num_tokens] != tuple(resolved[:prompt_end]))
                or self.output[:max(0, num_tokens - prompt_end)] != tuple(resolved[prompt_end:])):
            raise ValueError("explicit async token transcript disagrees with the resolved native prefix or scheduled rows")
        if start >= prompt_end:
            return self.output[start - prompt_end:end - prompt_end]
        if end <= prompt_end:
            return self.prompt[start:end]
        return self.prompt[start:] + self.output[:end - prompt_end]


def _scheduled_ordinary_token_ids(
    token_ids: Sequence[int], *, computed_tokens: int, rows: int,
    num_tokens: int, pending_outputs: int, allow_pending_outputs: bool,
    declared_token_ids: tuple[int, ...] | _AsyncTranscript | None = None,
) -> tuple[int, ...] | None:
    """Keep native async output placeholders unknown, never replace IDs."""
    if len(token_ids) != num_tokens:
        raise RuntimeError("native token prefix length disagrees with num_tokens")
    if type(rows) is int and rows == 1 and 0 <= computed_tokens <= num_tokens:
        if computed_tokens < num_tokens:
            return (_vllm_integer(token_ids[computed_tokens], "scheduled length-only input token ID"),)
        # No resolved prefix remains. Validate the placeholder below without
        # requesting an empty slice from the native read-only token view.
    else:
        ordinary = tuple(_vllm_integer(token_id, "scheduled length-only input token ID")
            for token_id in token_ids[computed_tokens:computed_tokens + rows])
        if len(ordinary) == rows:
            return ordinary
    # vLLM0.11/0.30 AsyncScheduler schedules num_tokens + output placeholders,
    # while Request.all_token_ids contains only the resolved contiguous prefix.
    # The pre-schedule placeholder count, not the increment for this step,
    # bounds the missing input suffix. Existing IDs remain validated above.
    if (allow_pending_outputs and pending_outputs > 0
            and computed_tokens >= 0 and rows > 0
            and computed_tokens + rows <= num_tokens + pending_outputs):
        if declared_token_ids is not None:
            transcript = (declared_token_ids if isinstance(declared_token_ids, _AsyncTranscript)
                          else _AsyncTranscript((), declared_token_ids))
            return transcript.resolve(token_ids, num_tokens, computed_tokens, computed_tokens + rows)
        return None
    raise RuntimeError("native scheduled token prefix does not cover the declared query")


def _vllm_request_id(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError("vLLM request ID must be a non-empty string")
    return value


def _validate_mtp_replay_submitted_requests(
    context: MTPAcceptanceSchedulerContext,
    accepted_requests: RequestStream,
) -> None:
    """Bind a replay contract to requests actually admitted by Scheduler."""

    if not isinstance(context, MTPAcceptanceSchedulerContext):
        raise TypeError(
            "MTP replay submitted-request validation requires a Scheduler "
            "context")
    if not isinstance(accepted_requests, RequestStream):
        raise TypeError(
            "MTP replay submitted-request validation requires a RequestStream")
    if context.adapter_contract == COLOCATED_MTP_REPLAY_ADAPTER_CONTRACT:
        actual_identity = request_stream_sha256(accepted_requests)
        expected_identity = context.request_stream_sha256
        identity_name = "request stream"
    elif context.adapter_contract == PD_DECODE_MTP_REPLAY_ADAPTER_CONTRACT:
        actual_identity = pd_decode_admission_contract_sha256(
            accepted_requests)
        expected_identity = context.decode_admission_contract_sha256
        identity_name = "decode admission contract"
    else:
        raise RuntimeError("unknown MTP replay adapter contract")
    if actual_identity != expected_identity:
        raise RuntimeError(
            f"MTP acceptance replay {identity_name} hash disagrees with the "
            "requests actually submitted to the Scheduler: "
            f"expected={expected_identity}, actual={actual_identity}")


def _validate_fixed_count_mtp_submitted_requests(
    expected_request_stream_sha256: str,
    accepted_requests: RequestStream,
) -> None:
    """Bind a hash-scoped fixed-count MTP run to submitted requests."""

    if (not isinstance(expected_request_stream_sha256, str)
            or len(expected_request_stream_sha256) != 64
            or any(character not in "0123456789abcdef"
                   for character in expected_request_stream_sha256)):
        raise ValueError(
            "fixed-count MTP request stream identity must be a SHA256")
    if not isinstance(accepted_requests, RequestStream):
        raise TypeError(
            "fixed-count MTP request validation requires a RequestStream")
    actual_identity = request_stream_sha256(accepted_requests)
    if actual_identity != expected_request_stream_sha256:
        raise RuntimeError(
            "fixed-count MTP request stream hash disagrees with the requests "
            "actually submitted to the Scheduler: "
            f"expected={expected_request_stream_sha256}, "
            f"actual={actual_identity}")


def _validate_routed_mtp_submitted_requests(config, scheduler, accepted, declared, partitions):
    """Require an exhaustive router partition and the corresponding native admissions.

    The original hash protects the entire input even on an idle replica.
    Closed-loop submission can reorder/stamp arrivals and supply deferred
    prompt identities. All fields already declared must still agree.
    """
    assumption = scheduler.mtp_acceptance_assumption
    decode = config.role == "decode"
    expected_decode = pd_decode_admission_contract_sha256(declared, allow_empty=True) if decode else None
    if (config.role not in ("colocated", "prefill", "decode") or scheduler.scheduler_version != "0.30.0"
            or scheduler.mtp_acceptance_policy != "maximum_entropy" or scheduler.data_parallel_size != 1
            or scheduler.decode_admission_contract_sha256 != expected_decode or assumption is None
            or decode and scheduler.closed_loop_admission_contract_sha256 is not None):
        raise ValueError("routed MTP requires a matching phase and maximum-entropy admission contract")
    if request_stream_sha256(declared) != assumption.request_stream_sha256:
        raise RuntimeError("routed MTP request stream hash disagrees with the assumption")
    closed = scheduler.closed_loop_admission_contract_sha256
    if closed is not None and closed != _closed_loop_admission_contract_sha256(declared):
        raise RuntimeError("routed MTP closed-loop admissions disagree with the original contract")
    required = {r.request_id for r in declared if not decode or r.output_tokens > 1}
    if (not isinstance(partitions, dict) or len(partitions) < 2 or config.pool_name not in partitions
            or any(not isinstance(name, str) or not name or not isinstance(ids, set)
                   for name, ids in partitions.items())
            or sum(map(len, partitions.values())) != len(required)
            or set().union(*partitions.values()) != required):
        raise RuntimeError("routed MTP admissions must cover every declared request exactly once")
    assigned = partitions[config.pool_name]
    if assigned != {r.request_id for r in accepted} or len(accepted) != len(assigned):
        raise RuntimeError("routed MTP request IDs disagree with native admissions")
    if not assigned:
        return
    expected = RequestStream(r for r in declared if r.request_id in assigned)
    actual = RequestStream(accepted)
    if decode:
        if pd_decode_admission_contract_sha256(actual) != pd_decode_admission_contract_sha256(expected):
            raise RuntimeError("routed MTP decode seed contract disagrees with native admissions")
        original = {r.request_id: r for r in expected}
        for row in actual:
            seed = original[row.request_id]
            if (row.prefix_hit_tokens or row.output_token_ids != seed.output_token_ids
                    or seed.prompt_token_ids is not None and (row.prompt_token_ids, row.cache_namespace)
                    != (seed.prompt_token_ids, seed.cache_namespace)):
                raise RuntimeError("routed MTP decode identity disagrees with the P request")
        return
    if closed is None:
        if request_stream_sha256(actual) != request_stream_sha256(expected):
            raise RuntimeError("routed MTP request hash disagrees with native admissions")
        return
    original = {r.request_id: r for r in expected}
    for request in actual:
        seed = original[request.request_id]
        if (seed.prompt_token_ids is None and seed.private_prefix is None and request.cache_namespace is not None
                and request.output_token_ids is None):
            request = replace(request, prompt_token_ids=None, cache_namespace=None)
        if replace(request, arrival_time_s=seed.arrival_time_s) != seed:
            raise RuntimeError("routed MTP closed-loop request disagrees with its declared fields")


def _admission_order_diagnostic(accepted_requests: RequestStream) -> str:
    """Summarize the actual Scheduler admission order for hash mismatches."""

    request_ids = tuple(
        request.request_id for request in accepted_requests)
    return (
        f"count={len(request_ids)}, "
        f"ids={request_ids!r}")


def _validate_assumption_mtp_submitted_requests(
    assumption: MTPAcceptanceAssumption,
    decode_admission_contract_sha256: str | None,
    accepted_requests: RequestStream,
    closed_loop_admission_contract_sha256: str | None = None,
) -> None:
    """Bind a maximum-entropy policy to actual Scheduler admissions."""

    if not isinstance(assumption, MTPAcceptanceAssumption):
        raise TypeError(
            "maximum-entropy MTP submitted-request validation requires an "
            "assumption")
    if not isinstance(accepted_requests, RequestStream):
        raise TypeError(
            "maximum-entropy MTP request validation requires RequestStream")
    if (decode_admission_contract_sha256 is not None
            and closed_loop_admission_contract_sha256 is not None):
        raise ValueError(
            "maximum-entropy MTP cannot bind both a decode admission "
            "contract and a closed-loop admission contract")
    if closed_loop_admission_contract_sha256 is not None:
        expected_identity = closed_loop_admission_contract_sha256
        actual_identity = _closed_loop_admission_contract_sha256(
            accepted_requests)
        identity_name = "closed-loop admission contract"
    elif decode_admission_contract_sha256 is None:
        expected_identity = assumption.request_stream_sha256
        actual_identity = request_stream_sha256(accepted_requests)
        identity_name = "request stream"
    else:
        expected_identity = decode_admission_contract_sha256
        actual_identity = pd_decode_admission_contract_sha256(
            accepted_requests)
        identity_name = "decode admission contract"
    if actual_identity != expected_identity:
        raise RuntimeError(
            f"maximum-entropy MTP {identity_name} hash disagrees with the "
            "requests actually submitted to the Scheduler: "
            f"expected={expected_identity}, actual={actual_identity}; "
            f"divergence={_admission_order_diagnostic(accepted_requests)}")


@dataclass(frozen=True)
class VLLMSchedulerConfig:
    """Inputs needed to construct vLLM's CPU scheduler without a worker."""

    model: str
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    enable_expert_parallel: bool = False
    dtype: str = "bfloat16"
    kv_cache_dtype: str = field(default="auto", kw_only=True)
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.9
    trust_remote_code: bool = False
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = False
    prefix_cache_mode: str = "trace"
    hbframe_tiers: VLLMHBFrameTiers | None = field(default=None, kw_only=True)
    async_scheduling: bool = False
    vllm_model_runner: str | None = field(default=None, kw_only=True)
    dummy_token_id: int = 42
    mtp_num_speculative_tokens: int = 0
    mtp_acceptance_policy: str = "disabled"
    mtp_fixed_accepted_tokens: int = 0
    mtp_acceptance_source_id: str = "disabled"
    mtp_acceptance_replay: MTPAcceptanceReplay | None = None
    mtp_draft_token_ids_by_step: Mapping[str, Mapping[str, tuple[int, ...]]] | None = None
    dspark_draft_model: str | None = None
    dspark_source_inputs_by_step: Mapping[str, object] | None = None
    mtp_acceptance_assumption: MTPAcceptanceAssumption | None = None
    request_stream_sha256: str | None = None
    decode_admission_contract_sha256: str | None = None
    closed_loop_admission_contract_sha256: str | None = None
    scheduler_host_profile: SchedulerHostProfile | None = None
    engine_core_host_round_profile: EngineCoreHostRoundProfile | None = None
    scheduler_version: str = "0.11.0"
    context_parallel_size: int = 1
    decode_context_parallel_size: int = 1
    data_parallel_size: int = 1
    pipeline_layer_partition: tuple[int, ...] | None = None
    simple_cpu_offload_bytes_per_rank: int | None = None
    simple_cpu_policy: str = field(default="eager", kw_only=True)
    async_terminal_guard_source: str | None = None
    ascend_018_cache_block_size: Ascend018CacheBlockSize | None = field(default=None, kw_only=True)
    speculative_method: str = "mtp"
    emit_glm_mtp_source_inputs: bool = False
    emit_v4_mtp_source_inputs: bool = False

    @property
    def supports_native_token_prefix(self) -> bool:
        """Native hashing capability. The allocator checks the actual page geometry."""
        return (self.prefix_cache_mode == "token_ids" and self.enable_prefix_caching
                and self.scheduler_version in ("0.11.0", "0.30.0")
                and not (self.async_scheduling and self.mtp_num_speculative_tokens)
                and (self.scheduler_version != "0.30.0" or not self.mtp_num_speculative_tokens
                     or self.emit_glm_mtp_source_inputs or self.emit_v4_mtp_source_inputs))

    def supports_glm_pd_draft_kv(self, model, *, destination: bool = False) -> bool:
        """vLLM 0.30 whole-model GLM draft history at a PD endpoint.

        Only packed endpoints exchange draft pages. A BF16 decoder can
        track missing draft rows even without native prefix hashing.
        """
        from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_glm_mtp_tensor_model_scope, load_model_config

        packed = (self.kv_cache_dtype == "fp8_ds_mla" and self.vllm_model_runner == "v1"
            and self.prefix_cache_mode == "token_ids" and self.enable_prefix_caching)
        bf16 = (self.kv_cache_dtype == "auto" and self.dtype == "bfloat16" and self.vllm_model_runner is None)
        return (model.config_sha256 == load_model_config(self.model).config_sha256
            and model.attention_layout == "dsa_mla" and model.index_share_for_mtp_iteration
            and model.mtp_architecture == "glm_moe_dsa_mtp" and model.num_mtp_layers == 1
            and self.scheduler_version == "0.30.0" and (packed or destination and bf16)
            and is_glm_mtp_tensor_model_scope(model, self.tensor_parallel_size, expert_parallel=self.enable_expert_parallel)
            and self.pipeline_parallel_size <= model.num_hidden_layers
            and self.data_parallel_size == self.context_parallel_size == self.decode_context_parallel_size == 1
            and self.emit_glm_mtp_source_inputs and self.speculative_method == "mtp"
            and self.mtp_num_speculative_tokens > 0 and not self.async_scheduling)

    @property
    def uses_direct_allocation(self) -> bool:
        """A single native scheduler owns these ranks without replica or PCP remapping."""
        return (self.data_parallel_size == self.context_parallel_size == 1
            and not (self.enable_expert_parallel and self.tensor_parallel_size == 1))

    @property
    def uses_glm53_dp_mtp(self) -> bool:
        """Request-keyed draft acceptance on coordinated native schedulers."""
        v1 = self.vllm_model_runner == "v1" and self.prefix_cache_mode == "token_ids"
        legacy = (self.vllm_model_runner is None and not self.enable_prefix_caching
            and self.enable_expert_parallel and self.closed_loop_admission_contract_sha256 is not None)
        return (self.scheduler_version == "0.30.0" and self.pipeline_parallel_size == 1
            and self.context_parallel_size == self.decode_context_parallel_size == 1
            and (v1 or legacy) and not self.async_scheduling and self.kv_cache_dtype == "fp8_ds_mla"
            and self.data_parallel_size > 1
            and self.emit_glm_mtp_source_inputs and self.speculative_method == "mtp"
            and self.mtp_num_speculative_tokens == 5 and self.mtp_acceptance_policy == "maximum_entropy"
            and isinstance(self.mtp_acceptance_assumption, MTPAcceptanceAssumption)
            and self.mtp_acceptance_assumption.sampling_key == "request_output_prefix_v1")

    @property
    def uses_glm_fp8_pp_batch_queue(self) -> bool:
        if (self.scheduler_version != "0.30.0" or self.vllm_model_runner is not None
                or (self.tensor_parallel_size, self.pipeline_parallel_size) != (4, 2)
                or (self.context_parallel_size, self.decode_context_parallel_size, self.data_parallel_size) != (1, 1, 1)
                or self.pipeline_layer_partition not in (None, (38, 40))
                or self.enable_expert_parallel or self.mtp_num_speculative_tokens
                or self.enable_prefix_caching or self.async_scheduling
                or self.kv_cache_dtype != "fp8_ds_mla" or self.dtype != "bfloat16"):
            return False
        from astermind.engine.compute.uni3sim.src.serving.workload.model_config import GLM_MOE_DSA_5_3_CONFIG_SHA256, load_model_config
        return load_model_config(self.model).config_sha256 == GLM_MOE_DSA_5_3_CONFIG_SHA256

    @property
    def uses_v4_nextn_dp(self) -> bool:
        """Native owner configuration for ordinary depth-one closed-loop NextN."""
        return (self.emit_v4_mtp_source_inputs and self.scheduler_version == "0.30.0"
            and self.speculative_method == "mtp" and self.mtp_num_speculative_tokens == 1
            and self.mtp_acceptance_policy == "maximum_entropy"
            and self.mtp_acceptance_assumption is not None
            and self.mtp_acceptance_assumption.sampling_key == "request_output_prefix_v1"
            and self.kv_cache_dtype == "fp8_ds_mla" and not self.enable_prefix_caching
            and not self.async_scheduling and self.vllm_model_runner is None
            and self.context_parallel_size == self.decode_context_parallel_size == self.pipeline_parallel_size == 1
            and self.enable_expert_parallel
            and self.data_parallel_size > 1)

    def matches_source_receipt(self, receipt: Mapping[str, object]) -> bool:
        requested = asdict(self)
        # Older source receipts predate the explicit ordinary runner option.
        if self.vllm_model_runner is None and "vllm_model_runner" not in receipt:
            del requested["vllm_model_runner"]
        # Older receipts could only represent Eager (or no connector).
        if self.simple_cpu_policy == "eager" and "simple_cpu_policy" not in receipt:
            del requested["simple_cpu_policy"]
        if (self.scheduler_host_profile is not None and self.scheduler_host_profile.sync_tp8_decode is None
                and "scheduler_host_profile" in receipt and isinstance(receipt["scheduler_host_profile"], Mapping)
                and "sync_tp8_decode" not in receipt["scheduler_host_profile"]):
            del requested["scheduler_host_profile"]["sync_tp8_decode"]
        if (self.scheduler_host_profile is not None and self.scheduler_host_profile.sync_token_return is None
                and "scheduler_host_profile" in receipt and isinstance(receipt["scheduler_host_profile"], Mapping)
                and "sync_token_return" not in receipt["scheduler_host_profile"]):
            del requested["scheduler_host_profile"]["sync_token_return"]
        if (self.scheduler_host_profile is not None and self.scheduler_host_profile.sync_tp8_worker_arrivals is None
                and "scheduler_host_profile" in receipt and isinstance(receipt["scheduler_host_profile"], Mapping)
                and "sync_tp8_worker_arrivals" not in receipt["scheduler_host_profile"]):
            del requested["scheduler_host_profile"]["sync_tp8_worker_arrivals"]
        if self.decode_context_parallel_size == 1 and "decode_context_parallel_size" not in receipt:
            del requested["decode_context_parallel_size"]
        return receipt == requested

    def __post_init__(self) -> None:
        if self.vllm_model_runner == "v1":
            if (self.scheduler_version != "0.30.0" or self.dtype != "bfloat16"
                    or self.kv_cache_dtype != "fp8_ds_mla" or self.prefix_cache_mode != "token_ids"
                    or self.async_scheduling or self.speculative_method != "mtp"
                    or self.mtp_num_speculative_tokens and not self.emit_glm_mtp_source_inputs):
                raise ValueError("explicit V1 Scheduler requires synchronous vLLM 0.30 GLM FP8 prefix caching")
        elif self.vllm_model_runner is not None and (
                self.vllm_model_runner != "v2" or self.scheduler_version != "0.30.0"
                or self.dtype != "bfloat16" or self.mtp_num_speculative_tokens != 0
                or self.speculative_method != "mtp"):
            raise ValueError("ordinary V2 Scheduler requires vLLM 0.30 BF16 without speculative decoding")
        refresh = self.ascend_018_cache_block_size
        if refresh is not None and (not isinstance(refresh, Ascend018CacheBlockSize)
                or self.scheduler_version != "0.11.0"
                or (refresh.enable_prefix_caching, refresh.enable_chunked_prefill) !=
                    (self.enable_prefix_caching, self.enable_chunked_prefill)):
            raise ValueError("Ascend cache block source disagrees with the native Scheduler settings")
        if self.kv_cache_dtype not in ("auto", "fp8_ds_mla"):
            raise ValueError("cache dtype must be auto or native fp8_ds_mla")
        if self.kv_cache_dtype == "fp8_ds_mla":
            from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig as ServingParallelConfig
            from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
                is_deepseek_v4_parallel_model_scope, load_model_config,
            )
            model = load_model_config(self.model)
            if self.vllm_model_runner == "v1" and model.model_type != "glm_moe_dsa":
                raise ValueError("explicit V1 Scheduler requires a GLM DSA model")
            if model.model_type == "deepseek_v4" and self.context_parallel_size > 1 and self.data_parallel_size > 1:
                raise NotImplementedError("vLLM0.30 CUDA rejects PCP combined with data parallelism")
            parallel = ServingParallelConfig(tensor_parallel_size=self.tensor_parallel_size,
                pipeline_parallel_size=self.pipeline_parallel_size,
                context_parallel_size=self.context_parallel_size,
                data_parallel_size=self.data_parallel_size,
                enable_expert_parallel=self.enable_expert_parallel)
            if model.attention_layout == "dsa_mla":
                # Query heads are partitioned. Every worker keeps the full
                # latent state, scales and rotary coordinates of its layers.
                # EP and native prefix hashing do not change that storage.
                supported = (self.decode_context_parallel_size == 1
                    and (self.context_parallel_size == 1 or (model.model_type == "glm_moe_dsa"
                        and model.index_head_dim == 128))
                    and (model.kv_lora_rank, model.qk_rope_head_dim) == (512, 64)
                    and model.num_attention_heads % self.tensor_parallel_size == 0
                    and self.pipeline_parallel_size <= model.num_hidden_layers)
            elif model.attention_layout == "dsv4_sparse_mla":
                # Each scheduler owns the local replica's packed pages.
                # Its DP count does not describe the physical expert group:
                # an independent EP axis is external to the scheduler.
                supported = (self.decode_context_parallel_size == 1
                    and is_deepseek_v4_parallel_model_scope(model, self.tensor_parallel_size,
                        self.pipeline_parallel_size, expert_parallel=self.enable_expert_parallel))
            else:
                supported = False
            if self.scheduler_version != "0.30.0" or not supported:
                raise NotImplementedError(
                    "FP8 MLA cache needs native vLLM 0.30 with 512+64 DSA pages on DCP1 "
                    "or a supported packed V4 cache projection, "
                    f"got {self.scheduler_version}, {model.attention_layout}, {parallel}")
        if type(self.emit_glm_mtp_source_inputs) is not bool:
            raise TypeError("GLM MTP source export requires a boolean")
        if self.emit_glm_mtp_source_inputs and (
                self.scheduler_version != "0.30.0" or self.speculative_method != "mtp"
                or self.mtp_num_speculative_tokens < 1 or self.prefix_cache_mode not in ("trace", "token_ids")):
            raise ValueError("GLM MTP native source export requires explicit0.30 MTP and declared token feedback")
        if type(self.emit_v4_mtp_source_inputs) is not bool:
            raise TypeError("V4 NextN source export requires a boolean")
        if self.emit_v4_mtp_source_inputs:
            from astermind.engine.compute.uni3sim.src.serving.workload.model_config import load_model_config, DEEPSEEK_V4_FLASH_CONFIG_SHA256
            source_model = load_model_config(self.model)
            if (self.emit_glm_mtp_source_inputs or self.scheduler_version != "0.30.0"
                    or self.speculative_method != "mtp" or self.mtp_num_speculative_tokens < 1
                    or source_model.config_sha256 != DEEPSEEK_V4_FLASH_CONFIG_SHA256):
                raise ValueError("V4 NextN source export requires its explicit Flash0.30 ordinary MTP model")
            if self.prefix_cache_mode not in ("trace", "token_ids"):
                raise ValueError("V4 NextN source requires its explicit trace or real-token cache identity")
            # Cache configuration is not model-history proof. Initial D
            # admission checks actual completed import state below; the
            # source executor additionally requires its produced P window.
        if self.speculative_method not in ("mtp", "dspark", "ngram", "eagle3"):
            raise ValueError("Scheduler speculative method must be mtp, dspark, ngram or eagle3")
        eagle_vocab_size = None
        if self.speculative_method in ("ngram", "eagle3"):
            from astermind.engine.compute.uni3sim.src.serving.workload.model_config import load_model_config
            target = load_model_config(self.model)
            if (self.scheduler_version != "0.30.0" or self.pipeline_parallel_size != 1
                    or self.context_parallel_size != 1 or self.data_parallel_size != 1 or self.async_scheduling
                    or self.enable_prefix_caching or not 1 <= self.mtp_num_speculative_tokens <= 127
                    or self.mtp_acceptance_policy != "token_prefix" or self.vllm_model_runner is not None
                    or target.kimi_k3_semantics is None):
                raise NotImplementedError(f"K3 {self.speculative_method} requires 0.30 synchronous PP1, private pages and token feedback within the 128-row MLA limit")
            if self.speculative_method == "eagle3":
                if target.is_kimi_k31_pro:
                    raise NotImplementedError("Kimi K3 EAGLE3 has no paired K3.1 Pro draft weights")
                if not self.mtp_draft_token_ids_by_step:
                    raise ValueError("K3 EAGLE3 requires an independent draft token transcript")
                eagle_vocab_size = target.vocab_size
        if self.speculative_method == "dspark":
            if (not isinstance(self.dspark_draft_model, str) or not self.dspark_draft_model
                    or self.scheduler_version != "0.30.0" or self.mtp_num_speculative_tokens != 5
                    or self.mtp_acceptance_policy != "fixed_count" or self.async_scheduling
                    or self.context_parallel_size != 1 or self.enable_prefix_caching):
                raise NotImplementedError("DSpark Scheduler requires an explicit draft, native0.30 CP1 sync depth5 fixed-count source")
        elif self.dspark_draft_model is not None:
            raise ValueError("DSpark draft path requires the explicit dspark speculative method")
        if self.hbframe_tiers is not None:
            if not isinstance(self.hbframe_tiers, VLLMHBFrameTiers):
                raise TypeError("invalid vLLM HBFrame tier configuration")
            if (self.scheduler_version != "0.30.0" or self.async_scheduling
                    or self.mtp_num_speculative_tokens or self.enable_expert_parallel
                    or self.pipeline_parallel_size != 1 or self.context_parallel_size != 1
                    or self.data_parallel_size != 1 or self.simple_cpu_offload_bytes_per_rank is not None
                    or (self.enable_prefix_caching and self.prefix_cache_mode != "token_ids")):
                raise NotImplementedError("HBFrame vLLM tiers require synchronous 0.30 PP/CP/DP1 without MTP, EP or a CPU connector")
        if self.prefix_cache_mode not in ("trace", "token_ids", "trace_no_hit"):
            raise ValueError("prefix_cache_mode must be trace, token_ids or trace_no_hit")
        if self.prefix_cache_mode == "trace_no_hit" and (
                not self.enable_prefix_caching or self.scheduler_version != "0.30.0"
                or (not self.async_scheduling and self.vllm_model_runner != "v2")
                or self.tensor_parallel_size not in (1, 2)
                or self.pipeline_parallel_size != 1 or (self.enable_expert_parallel and self.tensor_parallel_size != 2)
                or self.mtp_num_speculative_tokens):
            raise NotImplementedError(
                "trace_no_hit requires 0.30 ordinary TP1/TP2 async or V2 prefix caching")
        if self.prefix_cache_mode == "token_ids":
            if not self.enable_prefix_caching:
                raise ValueError("token_ids mode requires enable_prefix_caching")
            # Native APC hashes blocks independently of the cache dtype
            # and of whether a Host connector is installed. Speculative
            # recovery also needs an explicit source for draft history.
            if self.async_scheduling and self.mtp_num_speculative_tokens:
                raise NotImplementedError("async speculative prefix caching requires resolved draft identities")
            if not self.supports_native_token_prefix:
                raise NotImplementedError("vLLM 0.30 speculative prefix caching requires draft source inputs")
        elif (self.scheduler_version == "0.30.0" and self.enable_prefix_caching
              and self.prefix_cache_mode == "trace"):
            raise ValueError("vLLM 0.30 prefix caching requires token_ids or trace_no_hit")
        if self.simple_cpu_policy not in ("eager", "lazy"):
            raise ValueError("SimpleCPU policy must be eager or lazy")
        if self.simple_cpu_policy == "lazy" and self.simple_cpu_offload_bytes_per_rank is None:
            raise ValueError("lazy offload requires a SimpleCPU Host budget")
        if self.simple_cpu_offload_bytes_per_rank is not None:
            if (type(self.simple_cpu_offload_bytes_per_rank) is not int
                    or self.simple_cpu_offload_bytes_per_rank <= 0):
                raise ValueError("SimpleCPU Host capacity per rank must be a positive integer")
            if self.scheduler_version != "0.30.0" or self.prefix_cache_mode != "token_ids":
                raise NotImplementedError(
                    "SimpleCPU requires the native vLLM 0.30 token_ids cache, "
                    f"got {self.scheduler_version} {self.prefix_cache_mode}")
            # Projected CP/DCP caches do not have native worker block IDs.
            # Coordinated DP joins independent schedulers, each with its own
            # connector, page IDs and completion queue. Split replicas can
            # each bind a normal per-pool manager.
            if (self.context_parallel_size, self.decode_context_parallel_size, self.data_parallel_size) != (1, 1, 1):
                raise NotImplementedError(
                    "SimpleCPU requires one native cache and DMA completion domain per pool, "
                    f"got CP={self.context_parallel_size}, DCP={self.decode_context_parallel_size}, "
                    f"DP={self.data_parallel_size}")
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("vLLM model path must be a non-empty string")
        for name in (
                "tensor_parallel_size", "pipeline_parallel_size", "context_parallel_size",
                "decode_context_parallel_size", "data_parallel_size",
                "dummy_token_id", "mtp_num_speculative_tokens",
                "mtp_fixed_accepted_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"vLLM {name} must be an integer")
        if min(self.tensor_parallel_size, self.pipeline_parallel_size, self.context_parallel_size,
                self.decode_context_parallel_size, self.data_parallel_size) < 1:
            raise ValueError("vLLM parallel sizes must be positive")
        if self.decode_context_parallel_size > 1 and (
                self.scheduler_version != "0.30.0" or self.pipeline_parallel_size != 1):
            raise NotImplementedError("DCP source projection requires vLLM0.30 PP1")
        if self.context_parallel_size > 1 and (self.scheduler_version != "0.30.0"
                or self.mtp_num_speculative_tokens):
            raise NotImplementedError("PCP CPU cache projection requires vLLM0.30 and MTP-off")
        if self.data_parallel_size > 1 and not (self.uses_glm53_dp_mtp or self.uses_v4_nextn_dp) and (self.scheduler_version != "0.30.0"
                or self.mtp_num_speculative_tokens and (self.context_parallel_size != 1
                    or self.mtp_num_speculative_tokens != (5 if self.speculative_method == "dspark" else 2)
                    or self.mtp_acceptance_policy != "fixed_count")):
            raise NotImplementedError("coordinated GLM DP requires vLLM0.30 MTP whole-shard TP/CP1 depth2 fixed-count")
        if self.pipeline_layer_partition is not None and self.scheduler_version != "0.30.0":
            raise NotImplementedError("explicit pipeline partition requires the vLLM0.30 cache/source contract")
        if self.pipeline_layer_partition is not None and (not isinstance(self.pipeline_layer_partition, tuple)
                or len(self.pipeline_layer_partition) != self.pipeline_parallel_size
                or any(type(layers) is not int or layers < 1 for layers in self.pipeline_layer_partition)):
            raise ValueError("vLLM pipeline_layer_partition requires one positive integer per PP stage")
        if self.dummy_token_id < 0:
            raise ValueError("vLLM dummy_token_id cannot be negative")
        if min(
                self.mtp_num_speculative_tokens,
                self.mtp_fixed_accepted_tokens) < 0:
            raise ValueError("vLLM MTP token counts cannot be negative")
        # Numerical first-proposal frames opt into a narrower contract than
        # the existing CPU Scheduler/cache projection with a paired draft.
        if self.dspark_source_inputs_by_step is not None:
            from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import DSparkFirstProposalInputs
            if (type(self.dspark_draft_model) is not str or not self.dspark_draft_model
                    or not isinstance(self.dspark_source_inputs_by_step,Mapping) or not self.dspark_source_inputs_by_step
                    or self.scheduler_version!="0.30.0" or self.tensor_parallel_size!=8 or self.pipeline_parallel_size!=1
                    or self.enable_expert_parallel or self.async_scheduling or self.enable_prefix_caching
                    or self.enable_chunked_prefill or self.mtp_num_speculative_tokens!=5
                    or self.mtp_acceptance_policy!="fixed_count" or self.dtype!="bfloat16"):
                raise NotImplementedError("DSpark Scheduler requires paired0.30 eagerTP8 K5 fixed-count source and explicit frames")
            frames=dict(self.dspark_source_inputs_by_step)
            if any(type(key)is not str or not key or not isinstance(value,DSparkFirstProposalInputs)
                    or value.source_id!=self.mtp_acceptance_source_id for key,value in frames.items()):
                raise ValueError("DSpark Scheduler frames must be explicit typed states with matching source identity")
            from astermind.engine.compute.uni3sim.src.serving.workload.model_config import load_model_config
            target=load_model_config(self.model)
            draft=load_model_config(self.dspark_draft_model)
            if (draft.model_id!=target.model_id+"-DSpark" or draft.dspark_block_size!=5
                    or any(value.draft_model.config_sha256!=draft.config_sha256
                        or value.draft_model.model_id!=draft.model_id for value in frames.values())):
                raise ValueError("DSpark source frames must bind the actual paired draft config identity")
            object.__setattr__(self,"dspark_source_inputs_by_step",frames)
        if self.mtp_draft_token_ids_by_step is not None:
            if (self.prefix_cache_mode != "token_ids" and self.speculative_method != "eagle3"
                    or not self.mtp_num_speculative_tokens):
                raise ValueError("explicit MTP draft IDs require token_ids mode and MTP or private K3 EAGLE3")
            if not isinstance(self.mtp_draft_token_ids_by_step, Mapping):
                raise TypeError("MTP draft frames must be a step/request mapping")
            frames = {}
            for step_id, rows in self.mtp_draft_token_ids_by_step.items():
                if not isinstance(step_id, str) or not step_id or not isinstance(rows, Mapping):
                    raise ValueError("MTP draft frames require nonempty step IDs and request mappings")
                if eagle_vocab_size is not None and not rows:
                    raise ValueError("K3 EAGLE3 requires candidates for every proposer step")
                frame = {}
                for request_id, tokens in rows.items():
                    if not isinstance(request_id, str) or not request_id:
                        raise ValueError("MTP draft frames require nonempty request IDs")
                    if (not isinstance(tokens, tuple) or len(tokens) != self.mtp_num_speculative_tokens
                            or any(type(token) is not int or token < 0 for token in tokens)):
                        raise ValueError("MTP draft IDs must be nonnegative integer tuples covering proposer depth")
                    if eagle_vocab_size is not None and any(token >= eagle_vocab_size for token in tokens):
                        raise ValueError("K3 EAGLE3 candidate outside the target vocabulary")
                    frame[request_id] = tokens
                frames[step_id] = frame
            # Plain copied dictionaries preserve multiprocessing spawn/pickle.
            object.__setattr__(self, "mtp_draft_token_ids_by_step", frames)
        if self.max_model_len is not None:
            if isinstance(self.max_model_len, bool) or not isinstance(
                    self.max_model_len, int):
                raise TypeError("vLLM max_model_len must be an integer or null")
            if self.max_model_len < 1:
                raise ValueError("vLLM max_model_len must be positive")
        if (self.scheduler_host_profile is not None
                and not isinstance(self.scheduler_host_profile,
                                   SchedulerHostProfile)):
            raise TypeError("vLLM Scheduler Host profile is invalid")
        if self.scheduler_host_profile is not None and self.scheduler_host_profile.sync_tp8_decode is not None:
            validate_sync_tp8_timing(version=self.scheduler_version, runner=self.vllm_model_runner,
                tp=self.tensor_parallel_size, pp=self.pipeline_parallel_size, cp=self.context_parallel_size,
                dp=self.data_parallel_size, asynchronous=self.async_scheduling, ep=self.enable_expert_parallel,
                draft_depth=self.mtp_num_speculative_tokens, engine=self.engine_core_host_round_profile)
        if (self.engine_core_host_round_profile is not None
                and not isinstance(self.engine_core_host_round_profile,
                                   EngineCoreHostRoundProfile)):
            raise TypeError(
                "vLLM EngineCore host-round profile is invalid")
        if (isinstance(self.gpu_memory_utilization, bool)
                or not isinstance(self.gpu_memory_utilization, (int, float))
                or not math.isfinite(self.gpu_memory_utilization)
                or not 0 < self.gpu_memory_utilization <= 1):
            raise ValueError(
                "vLLM gpu_memory_utilization must be finite and in (0, 1]")
        if not isinstance(self.dtype, str):
            raise TypeError("vLLM dtype must be a string")
        if self.dtype not in ("bfloat16", "float16"):
            raise ValueError(
                "vLLM dtype must be 'bfloat16' or 'float16', got "
                f"{self.dtype!r}")
        for name in (
                "trust_remote_code", "enable_chunked_prefill",
                "enable_prefix_caching", "enable_expert_parallel",
                "async_scheduling"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"vLLM {name} must be boolean")
        if self.scheduler_version not in ("0.11.0", "0.30.0"):
            raise ValueError("vLLM scheduler_version must be 0.11.0 or 0.30.0")
        if self.async_terminal_guard_source is not None:
            if self.async_terminal_guard_source not in VLLM_ASYNC_TERMINAL_GUARD_MODEL_VERSIONS:
                raise ValueError("unknown vLLM async terminal guard source")
            if (self.scheduler_version != "0.11.0"
                    or not self.async_scheduling
                    or self.mtp_num_speculative_tokens != 0):
                raise NotImplementedError(
                    "vLLM terminal guard bridge requires native 0.11 "
                    "async scheduling without speculative tokens")
        if self.scheduler_version == "0.11.0" and not self.enable_chunked_prefill:
            raise ValueError(
                "the pinned vLLM 0.11 Scheduler contract requires chunked "
                "prefill; enable_chunked_prefill must be true")
        if not isinstance(self.mtp_acceptance_policy, str):
            raise TypeError("vLLM MTP acceptance policy must be a string")
        if not isinstance(self.mtp_acceptance_source_id, str):
            raise TypeError("vLLM MTP acceptance source ID must be a string")
        if (self.mtp_acceptance_replay is not None
                and not isinstance(
                    self.mtp_acceptance_replay, MTPAcceptanceReplay)):
            raise TypeError(
                "vLLM MTP acceptance replay must be MTPAcceptanceReplay or null")
        if (self.mtp_acceptance_assumption is not None
                and not isinstance(
                    self.mtp_acceptance_assumption,
                    MTPAcceptanceAssumption)):
            raise TypeError(
                "vLLM MTP acceptance assumption must be "
                "MTPAcceptanceAssumption or null")
        if (self.request_stream_sha256 is not None
                and (not isinstance(self.request_stream_sha256, str)
                     or len(self.request_stream_sha256) != 64
                     or any(character not in "0123456789abcdef"
                            for character in self.request_stream_sha256))):
            raise ValueError(
                "vLLM request stream SHA256 must be a lowercase SHA256 or null")
        if (self.decode_admission_contract_sha256 is not None
                and (not isinstance(
                    self.decode_admission_contract_sha256, str)
                     or len(self.decode_admission_contract_sha256) != 64
                     or any(character not in "0123456789abcdef"
                            for character
                            in self.decode_admission_contract_sha256))):
            raise ValueError(
                "vLLM decode admission contract SHA256 must be a lowercase "
                "SHA256 or null")
        if (self.closed_loop_admission_contract_sha256 is not None
                and (not isinstance(
                    self.closed_loop_admission_contract_sha256, str)
                     or len(self.closed_loop_admission_contract_sha256) != 64
                     or any(character not in "0123456789abcdef"
                            for character
                            in self.closed_loop_admission_contract_sha256))):
            raise ValueError(
                "vLLM closed-loop admission contract SHA256 must be a "
                "lowercase SHA256 or null")
        if (self.closed_loop_admission_contract_sha256 is not None
                and self.decode_admission_contract_sha256 is not None):
            raise ValueError(
                "vLLM closed-loop admission contract cannot coexist with a "
                "decode admission contract")
        if (self.closed_loop_admission_contract_sha256 is not None
                and self.mtp_acceptance_policy != "maximum_entropy"):
            raise ValueError(
                "vLLM closed-loop admission contract requires the "
                "maximum-entropy MTP acceptance policy")
        if self.mtp_num_speculative_tokens == 0:
            if self.mtp_acceptance_policy != "disabled":
                raise ValueError(
                    "disabled vLLM MTP requires acceptance policy 'disabled'")
            if self.mtp_fixed_accepted_tokens != 0:
                raise ValueError(
                    "disabled vLLM MTP cannot accept speculative tokens")
            if self.mtp_acceptance_source_id != "disabled":
                raise ValueError(
                    "disabled vLLM MTP requires source ID 'disabled'")
            if self.mtp_acceptance_replay is not None:
                raise ValueError(
                    "disabled vLLM MTP cannot carry an acceptance replay")
            if self.mtp_acceptance_assumption is not None:
                raise ValueError(
                    "disabled vLLM MTP cannot carry an acceptance assumption")
            if self.request_stream_sha256 is not None:
                raise ValueError(
                    "disabled vLLM MTP cannot carry a request stream hash")
            if self.decode_admission_contract_sha256 is not None:
                raise ValueError(
                    "disabled vLLM MTP cannot carry a decode admission hash")
        elif self.mtp_acceptance_policy == "token_prefix":
            if (self.speculative_method not in ("ngram", "eagle3") or self.mtp_fixed_accepted_tokens
                    or self.mtp_acceptance_assumption is not None or self.mtp_acceptance_replay is not None
                    or not self.mtp_acceptance_source_id or self.mtp_acceptance_source_id == "disabled"
                    or self.request_stream_sha256 is None):
                raise ValueError(f"{self.speculative_method} acceptance requires one declared token transcript")
        elif self.mtp_acceptance_policy == "fixed_count":
            if (self.mtp_fixed_accepted_tokens
                    > self.mtp_num_speculative_tokens):
                raise ValueError(
                    "fixed MTP accepted tokens cannot exceed proposals")
            if (not self.mtp_acceptance_source_id
                    or self.mtp_acceptance_source_id == "disabled"):
                raise ValueError(
                    "fixed MTP acceptance requires a provenance source ID")
            if self.mtp_acceptance_replay is not None:
                raise ValueError(
                    "fixed-count MTP cannot carry an acceptance replay")
            if self.mtp_acceptance_assumption is not None:
                raise ValueError(
                    "fixed-count MTP cannot carry an acceptance assumption")
            if self.decode_admission_contract_sha256 is not None:
                raise ValueError(
                    "fixed-count MTP cannot carry a decode admission hash")
        elif self.mtp_acceptance_policy == "maximum_entropy":
            if self.mtp_fixed_accepted_tokens != 0:
                raise ValueError(
                    "maximum-entropy MTP cannot carry fixed accepted tokens")
            if self.mtp_acceptance_replay is not None:
                raise ValueError(
                    "maximum-entropy MTP cannot carry an acceptance replay")
            if self.mtp_acceptance_assumption is None:
                raise ValueError(
                    "maximum-entropy MTP requires an acceptance assumption")
            assumption = self.mtp_acceptance_assumption
            if self.mtp_acceptance_source_id != assumption.source_id:
                raise ValueError(
                    "maximum-entropy MTP source ID disagrees with the "
                    "assumption")
            if self.mtp_num_speculative_tokens != assumption.proposal_depth:
                raise ValueError(
                    "maximum-entropy MTP proposal depth disagrees with the "
                    "assumption")
            if self.request_stream_sha256 != assumption.request_stream_sha256:
                raise ValueError(
                    "maximum-entropy MTP request stream hash disagrees with "
                    "the assumption")
        elif self.mtp_acceptance_policy == "replay":
            if self.mtp_fixed_accepted_tokens != 0:
                raise ValueError(
                    "replayed MTP cannot carry fixed accepted tokens")
            if self.mtp_acceptance_replay is None:
                raise ValueError(
                    "replayed MTP requires an acceptance replay artifact")
            if self.mtp_acceptance_assumption is not None:
                raise ValueError(
                    "replayed MTP cannot carry an acceptance assumption")
            if self.request_stream_sha256 is None:
                raise ValueError(
                    "replayed MTP requires the actual request stream SHA256")
            replay = self.mtp_acceptance_replay
            if self.mtp_acceptance_source_id != replay.artifact_id:
                raise ValueError(
                    "replayed MTP source ID must equal the artifact ID")
            if (self.mtp_num_speculative_tokens
                    != replay.scheduler_context.num_speculative_tokens):
                raise ValueError(
                    "replayed MTP proposal depth disagrees with the artifact")
            if (self.request_stream_sha256
                    != replay.scheduler_context.ingress_identity_sha256):
                raise ValueError(
                    "replayed MTP request stream hash disagrees with the "
                    "artifact")
            if replay.schema_version == 1:
                if self.decode_admission_contract_sha256 is not None:
                    raise ValueError(
                        "colocated MTP replay cannot carry a decode admission "
                        "hash")
            elif replay.schema_version == 2:
                if (self.decode_admission_contract_sha256
                        != replay.scheduler_context.
                        decode_admission_contract_sha256):
                    raise ValueError(
                        "replayed MTP decode admission hash disagrees with "
                        "the artifact")
            else:
                raise AssertionError("unknown MTP replay schema version")
        else:
            raise ValueError(
                "enabled vLLM MTP requires fixed_count, maximum_entropy, or "
                "replay acceptance")


def validate_sync_tp8_timing(*, version, runner, tp, pp, cp, dp, asynchronous, ep, draft_depth, engine):
    """The measured synchronous executor uses V1, including explicitly pinned V1."""
    if (version != "0.30.0" or runner not in (None, "v1") or tp != 8 or pp != 1 or cp != 1 or dp != 1
            or asynchronous or ep or draft_depth or engine is not None):
        raise ValueError("synchronous TP8 decode timing requires ordinary V1 TP8, depth one, and one transport owner")


def _validate_vllm030_host_profiles(scheduler_profile, engine_profile=None):
    """Only native-version service may pace the real 0.30 control plane."""
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030_SOURCE_COMMIT
    for role, profile in (("Scheduler", scheduler_profile), ("EngineCore", engine_profile)):
        if profile is None:
            continue
        # Timing proxies do not change the separately pinned native Scheduler.
        if (role == "Scheduler" and isinstance(profile, SchedulerHostProfile)
                and profile.shared_cpu_timing_target == "0.30.0"):
            prefix = f"vllm={profile.vllm_version};independent_cpu_mechanism=true;source_files_sha256="
            identity = profile.source_identity
            digest = identity[len(prefix):] if identity.startswith(prefix) else ""
            if (profile.vllm_version not in ("0.11.0", "0.30.0")
                    or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise NotImplementedError("shared CPU timing requires explicit independent source-file evidence")
            continue
        if profile.vllm_version != "0.30.0":
            raise NotImplementedError(f"0.30 {role} Host service requires an exact0.30 profile")
        fields = profile.source_identity.split(";")
        # The existing Scheduler fitter emits one recorded commit this way.
        canonical_scheduler_source = (role == "Scheduler" and profile.source_identity
            == f"vllm=0.30.0;source_identities={VLLM030_SOURCE_COMMIT}")
        explicit_pinned_source = (
            {field for field in fields if field.startswith("source_commit=")}
                == {f"source_commit={VLLM030_SOURCE_COMMIT}"}
            and all(field == "source_identities=vllm=0.30.0" for field in fields if field.startswith("source_identities="))
            and all(field == "vllm=0.30.0" for field in fields if field.startswith("vllm=")))
        if ((not explicit_pinned_source and not canonical_scheduler_source)
                or any("substitute=" in field for field in fields)):
            raise NotImplementedError(f"0.30 {role} Host service requires its pinned source commit without version substitution")


def _validate_vllm030_dtype_scope(model, scheduler_config, role):
    """Bind native cache dtype to the declared unquantized model source."""
    expected = {"bf16": "bfloat16", "fp16": "float16"}
    if model.compute_dtype not in expected or scheduler_config.dtype != expected[model.compute_dtype]:
        raise ValueError("0.30 Scheduler dtype disagrees with source model compute dtype")
    if model.compute_dtype == "fp16":
        if (role not in ("colocated", "prefill", "decode")
                or scheduler_config.enable_expert_parallel or scheduler_config.mtp_num_speculative_tokens
                or not is_dense_parallel_model_scope(model, scheduler_config.tensor_parallel_size,
                    scheduler_config.pipeline_parallel_size)):
            raise NotImplementedError("0.30 FP16 control plane requires ordinary eager dense Qwen3 TP/PP source")


@dataclass(frozen=True)
class _SchedulerModelView:
    """The text-model fields consumed by the pinned vLLM Scheduler.

    This is deliberately not a second model schema.  Values come from the
    canonical Serving ``ModelConfig`` and expose only the control-plane view
    used by vLLM 0.11.  In particular, constructing this view does not invoke
    vLLM's model registry, tokenizer, model loader, or accelerator platform.
    """

    max_model_len: int
    vocab_size: int
    dtype: Any
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    skip_tokenizer_init: bool = True

    def get_vocab_size(self) -> int:
        return self.vocab_size


@dataclass(frozen=True)
class _SchedulerDraftHFConfig:
    model_type: str
    num_nextn_predict_layers: int


@dataclass(frozen=True)
class _SchedulerDraftModelConfig:
    hf_config: _SchedulerDraftHFConfig
    max_model_len: int


@dataclass(frozen=True)
class _SchedulerSpeculativeConfig:
    method: str
    num_speculative_tokens: int
    draft_model_config: _SchedulerDraftModelConfig
    disable_padded_drafter_batch: bool = False

    def use_eagle(self) -> bool:
        return self.method == "mtp"


@dataclass(frozen=True)
class _SchedulerOnlyVllmConfig:
    """Pinned vLLM Scheduler dependency bundle without ``EngineArgs``."""

    model_config: _SchedulerModelView
    cache_config: Any
    parallel_config: Any
    scheduler_config: Any
    structured_outputs_config: Any
    kv_geometry_representative_pipeline_stage_rank: int
    kv_geometry_representative_layer_start: int
    kv_geometry_representative_layer_end: int
    lora_config: None = None
    speculative_config: _SchedulerSpeculativeConfig | None = None
    kv_transfer_config: None = None
    kv_events_config: None = None


def mtp_scenario_manifest(config: VLLMSchedulerConfig) -> dict[str, object]:
    """Return the canonical, replayable MTP scenario declaration."""

    if not isinstance(config, VLLMSchedulerConfig):
        raise TypeError("MTP scenario requires VLLMSchedulerConfig")
    if config.mtp_acceptance_policy == "disabled":
        validation_status = "disabled"
    elif config.mtp_acceptance_policy in ("fixed_count", "maximum_entropy", "token_prefix"):
        validation_status = "projected_explicit_assumption"
    elif config.mtp_acceptance_policy == "replay":
        validation_status = "replayed_external_observation"
    else:
        raise AssertionError(
            "validated MTP config has an unknown acceptance policy: "
            f"{config.mtp_acceptance_policy!r}")
    manifest = {
        "num_speculative_tokens": config.mtp_num_speculative_tokens,
        "acceptance_policy": config.mtp_acceptance_policy,
        "fixed_accepted_tokens": config.mtp_fixed_accepted_tokens,
        "acceptance_source_id": config.mtp_acceptance_source_id,
        "acceptance_replay": (
            None
            if config.mtp_acceptance_replay is None
            else mtp_acceptance_replay_manifest(
                config.mtp_acceptance_replay)
        ),
        "validation_status": validation_status,
    }
    if config.mtp_acceptance_policy == "maximum_entropy":
        if config.mtp_acceptance_assumption is None:
            raise AssertionError(
                "validated maximum-entropy MTP assumption disappeared")
        manifest["acceptance_assumption"] = (
            config.mtp_acceptance_assumption.manifest())
    return manifest


def normalize_mtp_scenario_manifest(value: Any) -> dict[str, object]:
    """Validate an external MTP scenario at its owner boundary."""

    if not isinstance(value, Mapping):
        raise TypeError("MTP scenario must be a mapping")
    raw = dict(value)
    common_fields = {
        "num_speculative_tokens",
        "acceptance_policy",
        "fixed_accepted_tokens",
        "acceptance_source_id",
        "acceptance_replay",
        "validation_status",
    }
    if "acceptance_policy" not in raw:
        raise ValueError("MTP scenario is missing acceptance_policy")
    policy = raw["acceptance_policy"]
    fields = set(common_fields)
    if policy == "maximum_entropy":
        fields.add("acceptance_assumption")
    if set(raw) != fields:
        raise ValueError(
            "MTP scenario fields must be exactly "
            f"{sorted(fields)}, got {sorted(raw)}")
    if policy == "replay":
        replay_manifest = normalize_mtp_acceptance_replay_manifest(
            raw["acceptance_replay"])
        normalized = {
            "num_speculative_tokens": raw["num_speculative_tokens"],
            "acceptance_policy": policy,
            "fixed_accepted_tokens": raw["fixed_accepted_tokens"],
            "acceptance_source_id": raw["acceptance_source_id"],
            "acceptance_replay": replay_manifest,
            "validation_status": "replayed_external_observation",
        }
        if (isinstance(raw["num_speculative_tokens"], bool)
                or not isinstance(raw["num_speculative_tokens"], int)
                or raw["num_speculative_tokens"] <= 0):
            raise ValueError(
                "replayed MTP num_speculative_tokens must be positive")
        if (isinstance(raw["fixed_accepted_tokens"], bool)
                or not isinstance(raw["fixed_accepted_tokens"], int)
                or raw["fixed_accepted_tokens"] != 0):
            raise ValueError(
                "replayed MTP fixed_accepted_tokens must be integer zero")
        if raw["acceptance_source_id"] != replay_manifest["artifact_id"]:
            raise ValueError(
                "replayed MTP source ID must equal the artifact ID")
        if (raw["num_speculative_tokens"]
                != replay_manifest["num_speculative_tokens"]):
            raise ValueError(
                "replayed MTP depth disagrees with the replay manifest")
    elif policy in ("disabled", "fixed_count"):
        if raw["acceptance_replay"] is not None:
            raise ValueError(
                "disabled or fixed-count MTP cannot carry acceptance replay")
        config = VLLMSchedulerConfig(
            "mtp-scenario-contract",
            mtp_num_speculative_tokens=raw["num_speculative_tokens"],
            mtp_acceptance_policy=policy,
            mtp_fixed_accepted_tokens=raw["fixed_accepted_tokens"],
            mtp_acceptance_source_id=raw["acceptance_source_id"],
        )
        normalized = mtp_scenario_manifest(config)
    elif policy == "maximum_entropy":
        if raw["acceptance_replay"] is not None:
            raise ValueError(
                "maximum-entropy MTP cannot carry acceptance replay")
        assumption_manifest = (
            normalize_mtp_acceptance_assumption_manifest(
                raw["acceptance_assumption"]))
        assumption = MTPAcceptanceAssumption(
            assumption_manifest["source_id"],
            assumption_manifest["proposal_depth"],
            assumption_manifest["mean_acceptance_rate"],
            assumption_manifest["root_seed"],
            assumption_manifest["request_stream_sha256"],
            (assumption_manifest["sampling_key"] if "sampling_key" in assumption_manifest
             else "step_stream_v1"),
        )
        config = VLLMSchedulerConfig(
            "mtp-scenario-contract",
            mtp_num_speculative_tokens=raw["num_speculative_tokens"],
            mtp_acceptance_policy=policy,
            mtp_fixed_accepted_tokens=raw["fixed_accepted_tokens"],
            mtp_acceptance_source_id=raw["acceptance_source_id"],
            mtp_acceptance_assumption=assumption,
            request_stream_sha256=assumption.request_stream_sha256,
        )
        normalized = mtp_scenario_manifest(config)
    else:
        raise ValueError(f"unknown MTP acceptance policy: {policy!r}")
    comparable = dict(raw)
    if policy == "maximum_entropy":
        comparable["acceptance_assumption"] = assumption_manifest
    if comparable != normalized:
        raise ValueError(
            "MTP scenario validation status disagrees with its policy: "
            f"expected={normalized['validation_status']!r}, "
            f"actual={raw['validation_status']!r}")
    return normalized



def _bind_vllm030_source_cache_projection(backend, scheduler_config, budgets, layouts):
    import hashlib
    import json
    cp, tp = scheduler_config.context_parallel_size, scheduler_config.tensor_parallel_size
    pp = scheduler_config.pipeline_parallel_size
    original = asdict(scheduler_config)
    digest = hashlib.sha256(json.dumps(original, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()
    info = backend._control_plane.runtime_info
    native_arenas = tuple(info["shared_cache_arena_bytes_by_rank"])
    if len(native_arenas) != tp * pp:
        raise ValueError("source cache projection requires the complete genuine CP1 worker allocation")
    workers = tuple(stage * tp + lane for stage in range(pp) for _ in range(cp) for lane in range(tp))
    # CP1 only annotates the source identity. Only PCP replication needs
    # to project native strides. Multi-group caches may have no common row.
    if cp > 1:
        if "physical_pool_row_bytes_by_rank" not in info:
            raise ValueError("PCP replication requires a native CP1 worker stride receipt")
        native_rows = info["physical_pool_row_bytes_by_rank"]
        if native_rows is not None:
            if (not isinstance(native_rows, (tuple, list)) or len(native_rows) != tp * pp
                    or any(type(n) is not int or n <= 0 for n in native_rows)):
                raise ValueError("PCP replication requires a positive stride per CP1 worker")
            info["physical_pool_row_bytes_by_rank"] = tuple(native_rows[i] for i in workers)
    info.update(source_scheduler_config=original, source_scheduler_config_sha256=digest,
        source_context_parallel_size=cp, effective_context_parallel_size=1,
        source_expert_parallel_size=tp * cp if scheduler_config.enable_expert_parallel else 1,
        source_sequence_parallel_size=1,
        source_model_sequence_parallel=False, source_moe_sequence_parallel=False,
        context_parallel_projection=("single_native_cp1_scheduler_with_full_cache_on_each_source_pcp_rank"
            if cp > 1 else "native_cp1_cache_control_plane"),
        native_allocation_scope=("genuine_cp1_receipt; physical_pcp_replicas_are_source_projection"
            if cp > 1 else "genuine_cp1_dp1_cache_control_plane_receipt"),
        physical_available_memory_by_rank=budgets, native_shared_cache_arena_bytes_by_rank=native_arenas,
        supported_layouts_by_rank=layouts,
        shared_cache_arena_bytes_by_rank=tuple(native_arenas[i] for i in workers),
        physical_cache_replicas=tuple({"physical_local_rank": (stage * cp + c) * tp + lane,
            "pipeline_parallel_rank": stage, "context_parallel_rank": c, "tensor_parallel_rank": lane,
            "native_worker_index": stage * tp + lane, "allocated_tensor_bytes": native_arenas[stage * tp + lane],
            "cache_content_scope": "source_stage_cache_not_runtime_model_observed"}
            for stage in range(pp) for c in range(cp) for lane in range(tp)))

def _validated_request_queue_snapshot(value) -> dict:
    fields = {"waiting_request_ids", "running_request_ids", "deferred_request_ids",
        "pending_step_ids", "P_retained_request_ids", "D_reserved_request_ids"}
    if type(value) is not dict or set(value) != fields:
        raise ValueError("native queue snapshot has invalid fields")
    for name, identifiers in value.items():
        if (type(identifiers) is not tuple
                or any(not isinstance(identifier, str) or not identifier for identifier in identifiers)
                or len(identifiers) != len(set(identifiers))):
            raise ValueError(f"native queue snapshot has invalid {name}")
    request_queues = (value["waiting_request_ids"], value["running_request_ids"], value["deferred_request_ids"])
    flattened = tuple(identifier for queue in request_queues for identifier in queue)
    if len(flattened) != len(set(flattened)):
        raise ValueError("native waiting, running and deferred queues overlap")
    return value


def _dp_replica_scheduler_configs(config: VLLMSchedulerConfig, nextn_requests: RequestStream | None):
    local = replace(config, data_parallel_size=1,
        enable_expert_parallel=config.enable_expert_parallel and config.tensor_parallel_size > 1)
    if not config.uses_v4_nextn_dp:
        if nextn_requests is not None:
            raise ValueError("a partitioned admission stream requires ordinary DP NextN")
        return (local,) * config.data_parallel_size
    if (not isinstance(nextn_requests, RequestStream) or len(nextn_requests) < config.data_parallel_size
            or request_stream_sha256(nextn_requests) != config.request_stream_sha256
            or _closed_loop_admission_contract_sha256(nextn_requests) != config.closed_loop_admission_contract_sha256
            or any(request.prompt_token_ids is None or request.output_tokens < 2 for request in nextn_requests)):
        raise ValueError("DP NextN requires its complete hash-bound closed-loop admission stream and a request on every replica")
    replicas = []
    for rank in range(config.data_parallel_size):
        owned = RequestStream(nextn_requests.requests[rank::config.data_parallel_size])
        identity = request_stream_sha256(owned)
        replicas.append(replace(local, request_stream_sha256=identity,
            mtp_acceptance_assumption=replace(config.mtp_acceptance_assumption, request_stream_sha256=identity),
            closed_loop_admission_contract_sha256=_closed_loop_admission_contract_sha256(owned)))
    return tuple(replicas)


def _uses_pd_prefix(request, prefix_cache_mode):
    """A private placement or a native prompt identity uses full worker pages."""
    return (request.private_prefix is not None or request.cache_namespace is not None
            or request.prompt_token_ids is not None and prefix_cache_mode == "token_ids")


def _native_attention_lanes(physical_budgets, physical_layouts, width):
    """One native block table per lane, limited by its smallest physical copy."""
    if len(physical_layouts) != len(physical_budgets) or len(physical_budgets) % width:
        raise ValueError("capacity plan requires one physical layout per rank")
    layouts = physical_layouts[::width]
    if any(layout != layouts[i // width] for i, layout in enumerate(physical_layouts)):
        raise ValueError("copies sharing a native attention lane need identical layout capabilities")
    budgets = tuple(min(physical_budgets[i:i + width]) for i in range(0, len(physical_budgets), width))
    return budgets, layouts


def _expert_cache_replicas(tp, coordinates, backing):
    return tuple(dict(physical_local_rank=rank, data_parallel_rank=c.data,
        context_parallel_rank=c.context, tensor_parallel_rank=c.tensor,
        pipeline_parallel_rank=c.pipeline, expert_parallel_rank=c.expert,
        native_worker_index=c.pipeline * tp + c.tensor, allocated_tensor_bytes=size)
        for rank, (c, size) in enumerate(zip(coordinates, backing, strict=True)))


def _validate_simple_cpu_replicas(pool, info, rows, blocks):
    """Equal-width TP shards still need distinct native owners before DMA."""
    from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates

    required = {"native_allocation", "physical_cache_replicas", "independent_expert_axis",
                "source_expert_parallel_size", "shared_cache_arena_bytes_by_rank"}
    if missing := required.difference(info):
        raise ValueError(f"SimpleCPU cache replicas for {pool.name!r} lack {sorted(missing)}")
    parallel = pool.parallel_plan.config
    tp = parallel.tensor_parallel_size
    native = info["native_allocation"]
    if not isinstance(native, Mapping) or not {"worker_allocated_tensor_bytes", "num_kv_blocks"} <= native.keys():
        raise ValueError(f"SimpleCPU cache replicas for {pool.name!r} lack native allocation details")
    arenas = tuple(native["worker_allocated_tensor_bytes"])
    backing = tuple(size * blocks for size in rows)
    coordinates = (rank_coordinates(parallel, i) for i in range(len(pool.ranks)))
    expected = _expert_cache_replicas(tp, coordinates, backing)
    replicas = tuple(info["physical_cache_replicas"])
    if (info["independent_expert_axis"] is not True
            or type(info["source_expert_parallel_size"]) is not int
            or info["source_expert_parallel_size"] != parallel.expert_parallel_size
            or native["num_kv_blocks"] != blocks or len(arenas) != tp * parallel.pipeline_parallel_size
            or tuple(info["shared_cache_arena_bytes_by_rank"]) != backing
            or replicas != expected or any(type(value) is not int for row in replicas for value in row.values())
            or any(arenas[row["native_worker_index"]] != row["allocated_tensor_bytes"] for row in expected)):
        raise ValueError(f"SimpleCPU cache replicas for {pool.name!r} disagree with native worker ownership")


def _replicated_worker_rows(native_rows, width):
    """Independent EP is the innermost axis of each physical attention lane."""
    return tuple(size for size in native_rows for _ in range(width))


def _project_expert_cache(backend, *, width, tp, budgets, layouts, coordinates, backing):
    """Keep native receipts intact and expose the physical copies of each arena."""
    if any(type(size) is not int or not 0 <= size <= limit
           for size, limit in zip(backing, budgets, strict=True)):
        raise ValueError("native cache allocation exceeds an independent EP copy's physical budget")
    replicas = _expert_cache_replicas(tp, coordinates, backing)
    projection = dict(independent_expert_axis=True, source_expert_parallel_size=width,
        supported_layouts_by_rank=layouts, physical_available_memory_by_rank=budgets,
        shared_cache_arena_bytes_by_rank=backing,
        native_allocation_scope="one native attention block table per DP replica, copied over independent EP",
        physical_cache_replicas=replicas)
    info = backend.runtime_info
    if "physical_pool_row_bytes_by_rank" in info and info["physical_pool_row_bytes_by_rank"] is not None:
        projection["physical_pool_row_bytes_by_rank"] = _replicated_worker_rows(
            info["physical_pool_row_bytes_by_rank"], width)
    # The SDK subprocess reports a null budget when the connector is off.
    if ("simple_cpu_offload_bytes_per_rank" in info
            and info["simple_cpu_offload_bytes_per_rank"] is not None):
        # Each EP copy has its own Host allocation, even though all copies
        # use the same Scheduler block IDs. Keep narrower PP stages' extra rows.
        projection["simple_cpu_worker_blocks_by_rank"] = _replicated_worker_rows(
            info["simple_cpu_worker_blocks_by_rank"], width)
    backend._cache_projection = projection
    return backend


class VLLMBackend:
    """Framework-independent facade over a vLLM scheduler control plane.

    ``from_model`` is the production constructor.  Direct construction remains
    useful for a version-specific bridge supplied by an embedding application;
    that bridge must already implement the normalized control-plane methods.
    """

    def __init__(self, config: BackendConfig, control_plane: Any) -> None:
        self.config = config
        self._control_plane = control_plane
        self._accepted_request_ids: set[str] = set()
        self._routed_mtp_stream: RequestStream | None = None
        self._mtp_partitions: dict[str, set[str]] = {}
        self._v4_admission_revision = 0
        self._v4_admission_credentials = {}
        self._v4_scheduled_receivers = set()
        self._v4_reserved_prefix_sources = {}
        self._v4_initial_source_receipts = {}
        self._in_process_baseline_libraries = None
        self._in_process_model_directory = None
        self._kv_observations = None
        self._cache_projection = None

    @staticmethod
    def bind_colocated_mtp_replicas(replicas, requests: RequestStream) -> None:
        VLLMBackend.bind_mtp_replicas(replicas, requests, role="colocated")

    @staticmethod
    def bind_mtp_replicas(replicas, requests: RequestStream, *, role: str) -> None:
        """Bind immutable input before the router dynamically selects replicas.

        Sampling keeps the original stream identity. Each process checks its
        actual admissions against the corresponding ordered input subsequence
        at drain. The parent also requires a disjoint, exhaustive partition.
        """
        replicas = tuple(replicas)
        digest = request_stream_sha256(requests)
        if len(replicas) < 2 or len({backend.config.pool_name for backend in replicas}) != len(replicas):
            raise ValueError("replicated MTP requires distinct Scheduler pools")
        if role not in ("colocated", "prefill", "decode"):
            raise ValueError("replicated MTP needs an explicit Scheduler phase")
        decode = pd_decode_admission_contract_sha256(requests, allow_empty=True) if role == "decode" else None
        first = replicas[0]._control_plane.scheduler_config
        for backend in replicas:
            cfg = backend._control_plane.scheduler_config
            if (backend.config.role != role or backend._accepted_request_ids
                    or backend._routed_mtp_stream is not None or cfg.scheduler_version != "0.30.0"
                    or cfg.mtp_acceptance_policy != "maximum_entropy" or cfg.data_parallel_size != 1
                    or cfg.mtp_acceptance_assumption is None
                    or cfg.mtp_acceptance_assumption != first.mtp_acceptance_assumption
                    or cfg.closed_loop_admission_contract_sha256 != first.closed_loop_admission_contract_sha256
                    or cfg.mtp_acceptance_assumption.request_stream_sha256 != digest
                    or cfg.decode_admission_contract_sha256 != decode
                    or decode is not None and cfg.closed_loop_admission_contract_sha256 is not None
                    or cfg.closed_loop_admission_contract_sha256 is not None
                    and cfg.closed_loop_admission_contract_sha256 != _closed_loop_admission_contract_sha256(requests)):
                raise ValueError("replicated MTP requires matching, unstarted per-phase Scheduler contracts")
        assignments = {backend.config.pool_name: backend._accepted_request_ids for backend in replicas}
        for backend in replicas:
            backend._routed_mtp_stream = requests
            backend._mtp_partitions = assignments

    @classmethod
    def from_data_parallel_replicas(cls, replicas: tuple["VLLMBackend", ...], *, pool_name: str,
            source_scheduler_config: VLLMSchedulerConfig | None = None,
            dp_mtp_requests: RequestStream | None = None,
            nextn_requests: RequestStream | None = None) -> "VLLMBackend":
        """Join actual independent native Schedulers into one synchronous DP step.

        This composes the control plane only. Expert sharing, physical rank
        ownership and DP/SP model computation still come from the deployment
        and source forward; they are not replaced by independent expert copies.
        """
        control = _DataParallelControlPlane(replicas, pool_name=pool_name,
            source_scheduler_config=source_scheduler_config, dp_mtp_requests=dp_mtp_requests,
            nextn_requests=nextn_requests)
        if dp_mtp_requests is not None and control.scheduler_config.vllm_model_runner == "v1":
            cls.bind_mtp_replicas(replicas, dp_mtp_requests, role=control.backend_config.role)
        return cls(control.backend_config, control)

    @property
    def data_parallel_size(self) -> int:
        return len(self._control_plane.replicas) if isinstance(self._control_plane, _DataParallelControlPlane) else 1

    def request_data_parallel_rank(self, request_id: str) -> int:
        if isinstance(self._control_plane, _DataParallelControlPlane):
            return self._control_plane.request_data_parallel_rank(request_id)
        # A single replica has one physical placement even before decode
        # admission; reserve_pd_destination binds its pages before handoff.
        return 0

    @classmethod
    def from_model(
        cls,
        config: BackendConfig,
        scheduler_config: VLLMSchedulerConfig,
        *,
        in_process: bool = False,
    ) -> "VLLMBackend":
        if type(in_process) is not bool:
            raise TypeError("vLLM in_process must be boolean")
        _vllm011_scheduler_model(config, scheduler_config)
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import (
            VLLMSchedulerProcess,
        )

        if not in_process:
            control_plane = VLLMSchedulerProcess(config, scheduler_config)
            return cls(config, control_plane)
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import (
            _WORKER_ENVIRONMENT_FLAG,
            _install_cpu_device_guard,
            _runtime_info,
            _verify_no_accelerator_access,
            vllm_scheduler_source_identity,
        )
        source_identity = vllm_scheduler_source_identity(installed=True)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["VLLM_NO_USAGE_STATS"] = "1"
        os.environ["VLLM_USE_V1"] = "1"
        os.environ["VLLM_CPU_KVCACHE_SPACE"] = "1"
        os.environ[_WORKER_ENVIRONMENT_FLAG] = "1"
        import tempfile
        configured_path = Path(scheduler_config.model).resolve()
        temporary_model_directory = None
        if configured_path.is_file():
            if configured_path.suffix != ".json":
                raise ValueError("vLLM scheduler model config file must use .json")
            temporary_model_directory = tempfile.TemporaryDirectory(
                prefix="midlayer-vllm-model-config-")
            model_path = Path(temporary_model_directory.name)
            (model_path / "config.json").write_bytes(configured_path.read_bytes())
        else:
            model_path = configured_path
        if not model_path.is_dir() or not (model_path / "config.json").is_file():
            raise ValueError("vLLM scheduler model must be a JSON config file or local config directory")
        scheduler_config = replace(scheduler_config, model=str(model_path))
        try:
            baseline_libraries = _install_cpu_device_guard()
            control_plane = _NativeVLLMControlPlane(config, scheduler_config)
            _verify_no_accelerator_access(baseline_libraries)
            control_plane.runtime_info = _runtime_info(
                source_identity, scheduler_config,
                config, control_plane.vllm_config, control_plane.scheduler)
        except BaseException:
            if temporary_model_directory is not None:
                temporary_model_directory.cleanup()
            raise
        backend = cls(config, control_plane)
        backend._in_process_baseline_libraries = baseline_libraries
        backend._in_process_model_directory = temporary_model_directory
        return backend

    @classmethod
    def from_vllm030_scheduler(
        cls,
        config: BackendConfig,
        scheduler_config: VLLMSchedulerConfig,
        scheduler: Any,
        *,
        source_root: Path,
        worker_kv_configs: tuple[Any, ...],
        hbframe_state: VLLMHBFrameState | None = None,
    ) -> "VLLMBackend":
        """Bind a prepared real 0.30 CPU Scheduler to the simulation protocol.

        The caller owns process isolation, device guards and cache allocation.
        This entry verifies source/config/cache geometry, but cannot establish
        available-KV provenance, H200 workers or model/sampler execution. Model
        feedback remains the explicit length-only simulation used by this owner.
        """
        if not isinstance(config, BackendConfig) or not isinstance(scheduler_config, VLLMSchedulerConfig):
            raise TypeError("0.30 bridge requires BackendConfig and VLLMSchedulerConfig")
        if scheduler_config.scheduler_version != "0.30.0":
            raise ValueError("0.30 bridge requires explicit scheduler_version=0.30.0")
        if scheduler_config.context_parallel_size != 1 or scheduler_config.data_parallel_size != 1:
            raise NotImplementedError("prepared native CPU bridge requires CP1/DP1; PCP uses its explicit cache projection")
        ordinary_async = (scheduler_config.async_scheduling
            and worker_role_operator_group(config.role) != "ffn" and config.scheduler_pipeline_depth == 2
            and scheduler_config.pipeline_parallel_size == 1
            and scheduler_config.mtp_num_speculative_tokens == 0)
        expects_pp_queue = scheduler_config.uses_glm_fp8_pp_batch_queue
        sync_pp_queue = (expects_pp_queue and config.role == "colocated"
            and config.scheduler_pipeline_depth == 2)
        if ((config.role not in ("colocated", "prefill", "decode")
                and worker_role_operator_group(config.role) != "attention")
                or (not (ordinary_async or sync_pp_queue) and config.scheduler_pipeline_depth != 1)
                or (expects_pp_queue and not sync_pp_queue)
                or (scheduler_config.async_scheduling and not ordinary_async)
                or (scheduler_config.prefix_cache_mode == "trace_no_hit" and config.role != "colocated")
                or scheduler_config.dtype not in ("bfloat16", "float16")):
            raise NotImplementedError(
                "0.30 prepared bridge requires a supported synchronous scope, "
                "the GLM FP8 PP2 queue, or non-speculative PP1 async depth2")
        _validate_vllm030_host_profiles(scheduler_config.scheduler_host_profile,
            scheduler_config.engine_core_host_round_profile)
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import vllm030_source_identity
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import (
            normalize_vllm030_model_allocation,
            vllm030_uses_plain_mla_cache,
            vllm030_supports_expert_parallel_cache,
            vllm030_worker_cache_specs,
            validate_vllm030_cache_placement,
        )
        from astermind.engine.compute.uni3sim.src.serving.workload.model_config import load_model_config
        identity = vllm030_source_identity(source_root)
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler
        from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec, KVCacheConfig, UniformTypeKVCacheSpecs
        from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config

        expected_scheduler_type = AsyncScheduler if ordinary_async else Scheduler
        if (hbframe_state is None) != (scheduler_config.hbframe_tiers is None):
            raise ValueError("0.30 prepared bridge requires its declared HBFrame tier state")
        if hbframe_state is None:
            if type(scheduler) is not expected_scheduler_type:
                raise TypeError("0.30 bridge requires the matching real upstream Scheduler class")
        elif (not isinstance(hbframe_state, VLLMHBFrameState) or hbframe_state.scheduler is not scheduler
                or type(scheduler).__bases__ != (expected_scheduler_type,)):
            raise TypeError("0.30 bridge requires its bound HBFrame Scheduler hooks")
        if scheduler.get_num_unfinished_requests() != 0:
            raise ValueError("0.30 prepared bridge requires an unused Scheduler")
        native = scheduler.vllm_config
        if (sync_pp_queue or ordinary_async) and native.max_concurrent_batches != config.scheduler_pipeline_depth:
            raise ValueError("Scheduler depth must match the native EngineCore batch queue")
        if native.device_config.device_type != "cpu":
            raise NotImplementedError("0.30 prepared bridge currently requires a guarded CPU process")
        model = load_model_config(scheduler_config.model)
        effective_dtype = str(native.model_config.dtype)
        expected_dtype = {"bfloat16": "torch.bfloat16", "float16": "torch.float16"}[scheduler_config.dtype]
        if effective_dtype != expected_dtype:
            raise ValueError("native model dtype disagrees with requested Scheduler dtype")
        if scheduler_config.dtype == "float16" and not native.model_config.enforce_eager:
            raise NotImplementedError("FP16 native source requires explicit eager ModelConfig")
        _validate_vllm030_dtype_scope(model, scheduler_config, config.role)
        if scheduler_config.prefix_cache_mode == "trace_no_hit" and not ((model.model_type in ("qwen3", "llama") and not model.num_experts
                and not scheduler_config.enable_expert_parallel)
                or (scheduler_config.tensor_parallel_size == 2 and scheduler_config.enable_expert_parallel
                    and is_validated_qwen3_moe_ep2_model_scope(model))):
            raise NotImplementedError("0.30 trace_no_hit requires ordinary dense Qwen3/Llama or validated Qwen3MoE TP=EP2")
        # Full GQA and replicated MLA use the same native page reservation.
        # The allocator verifies worker placement and the speculative source
        # check below verifies any additional draft storage.
        uniform_pd_source = (model.attention_layout in ("standard_gqa", "mla", "dsa_mla")
            and model.num_attention_heads % scheduler_config.tensor_parallel_size == 0)
        dsv4_pd_source = (model.model_type == "deepseek_v4"
            and scheduler_config.tensor_parallel_size == 8
            and scheduler_config.pipeline_parallel_size == 1
            and scheduler_config.context_parallel_size == 1
            and scheduler_config.data_parallel_size == 1
            and not scheduler_config.enable_expert_parallel
            and (scheduler_config.mtp_num_speculative_tokens == 0
                or (config.role == "decode" and model.model_id == "deepseek-ai/DeepSeek-V4-Flash"
                    and model.mtp_architecture == "deepseek_mtp" and model.num_mtp_layers == 1
                    and scheduler_config.speculative_method == "mtp"
                    and scheduler_config.mtp_num_speculative_tokens == 5)))
        if config.role in ("prefill", "decode") and not (uniform_pd_source or dsv4_pd_source):
            raise NotImplementedError(f"0.30 PD lacks a source cache mapping for {model.attention_layout}")
        if worker_role_operator_group(config.role) == "attention" and scheduler_config.enable_expert_parallel:
            raise ValueError("AF expert ownership belongs to the FFN pool")
        if load_model_config(native.model_config.model).config_sha256 != model.config_sha256:
            raise ValueError("0.30 bridge requires matching accurate source model configs")
        if scheduler_config.enable_expert_parallel and not vllm030_supports_expert_parallel_cache(
                model, scheduler_config.tensor_parallel_size):
            raise NotImplementedError("0.30 prepared bridge needs a supported stage-local expert cache layout")
        if scheduler_config.mtp_num_speculative_tokens:
            validate_k3_native_mtp_contract(
                model, speculative_method=scheduler_config.speculative_method,
                depth=scheduler_config.mtp_num_speculative_tokens)
            from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import (
                validate_vllm030_dspark_config,
                validate_vllm030_glm_mtp_config,
                validate_vllm030_v4_mtp_config,
            )
            if scheduler_config.speculative_method == "dspark":
                validate_vllm030_dspark_config(native, model)
                draft = load_model_config(scheduler_config.dspark_draft_model)
                if load_model_config(native.speculative_config.draft_model_config.model).config_sha256 != draft.config_sha256:
                    raise ValueError("DSpark native draft differs from its declared checkpoint")
            elif scheduler_config.speculative_method in ("ngram", "eagle3"):
                if model.kimi_k3_semantics is None or native.speculative_config.method != scheduler_config.speculative_method:
                    raise ValueError("native Scheduler lost the K3 speculative target or method")
            elif model.model_type == "deepseek_v4":
                validate_vllm030_v4_mtp_config(native, model)
            else:
                validate_vllm030_glm_mtp_config(native, model)
            legal_role = (config.role == "colocated"
                or config.role in ("prefill", "decode") and scheduler_config.supports_glm_pd_draft_kv(
                    model, destination=config.role == "decode")
                or (scheduler_config.speculative_method == "mtp" and config.role == "decode"
                    and scheduler_config.pipeline_parallel_size == 1))
            if (not legal_role or scheduler_config.pipeline_parallel_size > model.num_hidden_layers
                    or (scheduler_config.speculative_method == "dspark" and scheduler_config.mtp_num_speculative_tokens != 5)
                    or scheduler_config.mtp_acceptance_policy not in ("fixed_count", "maximum_entropy", "token_prefix")
                    or native.speculative_config.num_speculative_tokens != scheduler_config.mtp_num_speculative_tokens):
                raise NotImplementedError("0.30 MTP bridge requires GLM sequential placement or V4 Flash TP8 PD decode/PP1 and explicit acceptance")
        elif native.speculative_config is not None:
            raise ValueError("0.30 native Scheduler unexpectedly enables speculation")
        if (native.parallel_config.pipeline_parallel_size != scheduler_config.pipeline_parallel_size
                or native.parallel_config.tensor_parallel_size != scheduler_config.tensor_parallel_size
                or native.parallel_config.enable_expert_parallel != scheduler_config.enable_expert_parallel):
            raise ValueError("0.30 native Scheduler mode disagrees with bridge scope")
        expected_cpu_bytes = scheduler_config.simple_cpu_offload_bytes_per_rank
        native_transfer = native.kv_transfer_config
        if expected_cpu_bytes is None:
            if native_transfer is not None:
                raise ValueError("0.30 bridge requires native KV transfer to be disabled")
        else:
            from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import vllm030_simple_cpu_scheduler_budget
            scheduler_bytes = vllm030_simple_cpu_scheduler_budget(worker_kv_configs, expected_cpu_bytes)
            if (native_transfer is None
                    or native_transfer.kv_connector != "SimpleCPUOffloadConnector"
                    or native_transfer.kv_role != "kv_both"
                    or native_transfer.kv_buffer_device != "cpu"
                    or native_transfer.kv_load_failure_policy != "fail"
                    or native_transfer.kv_connector_extra_config != {
                        "cpu_bytes_to_use": scheduler_bytes * native.parallel_config.world_size,
                        "cpu_bytes_to_use_per_rank": scheduler_bytes,
                        "lazy_offload": scheduler_config.simple_cpu_policy == "lazy",
                        "kv_offload_backend": "cpu",
                    }):
                raise ValueError("0.30 native SimpleCPU offload disagrees with bridge declaration")
        for actual, expected, name in (
                (scheduler.max_num_scheduled_tokens, config.max_batched_tokens, "scheduled batch tokens"),
                (native.scheduler_config.max_num_seqs, config.max_requests, "request limit"),
                (native.model_config.max_model_len, scheduler_config.max_model_len, "model length"),
                (native.scheduler_config.enable_chunked_prefill, scheduler_config.enable_chunked_prefill, "chunked prefill"),
                (native.scheduler_config.async_scheduling, scheduler_config.async_scheduling, "async scheduling"),
                (native.cache_config.enable_prefix_caching, scheduler_config.enable_prefix_caching, "prefix caching"),
                (native.cache_config.gpu_memory_utilization, scheduler_config.gpu_memory_utilization, "memory utilization"),
                (scheduler.block_size, config.kv_block_size_tokens, "block size"),
                (scheduler.kv_cache_config.num_blocks, config.num_kv_blocks, "block count")):
            if actual != expected:
                raise ValueError(f"0.30 effective {name} disagrees with bridge declaration")
        if native.cache_config.num_gpu_blocks_override is not None:
            raise ValueError("0.30 bridge rejects debug block overrides")
        if scheduler_config.pipeline_parallel_size > 1:
            from vllm.distributed.utils import get_pp_indices
            expected_ranges = (pipeline_layer_ranges(model.num_hidden_layers, scheduler_config.pipeline_parallel_size,
                scheduler_config.pipeline_layer_partition) if scheduler_config.pipeline_layer_partition is not None else
                pipeline_layer_ranges_for_model(model, scheduler_config.pipeline_parallel_size))
            actual_ranges = tuple(get_pp_indices(model.num_hidden_layers, stage, scheduler_config.pipeline_parallel_size)
                for stage in range(scheduler_config.pipeline_parallel_size))
            if actual_ranges != expected_ranges:
                raise ValueError("native PP stage cache ownership disagrees with its declared source partition")
        rank_specs = vllm030_worker_cache_specs(native, model)
        expected_specs = rank_specs[0]
        if (not isinstance(worker_kv_configs, tuple)
                or len(worker_kv_configs) != len(rank_specs)
                or any(not isinstance(worker, KVCacheConfig) for worker in worker_kv_configs)):
            raise TypeError("0.30 bridge requires the complete native worker cache configurations")
        physical_blocks = config.num_kv_blocks if hbframe_state is None else worker_kv_configs[0].num_blocks
        arena_bytes_by_rank = []
        for rank, (worker, expected) in enumerate(zip(worker_kv_configs, rank_specs, strict=True)):
            if worker.num_blocks != physical_blocks:
                raise ValueError("0.30 native worker block count disagrees with bridge")
            arena_bytes_by_rank.append(validate_vllm030_cache_placement(native, worker,
                model=model if model.model_type == "deepseek_v4" else None))
            tp = scheduler_config.tensor_parallel_size
            if worker.kv_cache_groups != worker_kv_configs[rank // tp * tp].kv_cache_groups:
                raise ValueError("0.30 PP1 worker cache groups disagree across TP ranks")
            actual_specs = {}
            for group in worker.kv_cache_groups:
                if not group.layer_names:
                    members = {}
                elif isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs):
                    members = group.kv_cache_spec.kv_cache_specs
                else:
                    members = {name: group.kv_cache_spec for name in group.layer_names}
                if set(members) != set(group.layer_names) or set(actual_specs).intersection(members):
                    raise ValueError("0.30 cache group has inconsistent or duplicate owners: "
                        f"rank={rank}, layers={group.layer_names}, members={tuple(members)}")
                actual_specs.update(members)
            if actual_specs != expected:
                raise ValueError("0.30 native worker cache specs disagree with the complete source-projected cache map")
        physical_cache = (scheduler.kv_cache_config if hbframe_state is None else
                          replace(scheduler.kv_cache_config, num_blocks=physical_blocks))
        if physical_cache != generate_scheduler_kv_cache_config(list(worker_kv_configs)):
            raise ValueError("0.30 Scheduler cache representative disagrees with native worker configs")
        allocation = normalize_vllm030_model_allocation(
            native, model, worker_kv_configs, physical_cache,
            source_root=source_root)
        page_bytes = max(sum(spec.page_size_bytes for spec in specs.values()) for specs in rank_specs)
        pool_row_bytes_by_rank = None
        if model.model_type in ("deepseek_v4", "deepseek_v41"):
            if config.kv_bytes_per_token != model.v4_scheduler_reporting_bytes_per_token(
                    scheduler_config.tensor_parallel_size):
                raise ValueError("0.30 V4 bridge nominal KV reporting bytes disagree with model geometry")
            # All groups alias the same physical pool. A live block in any
            # group reserves the complete pool row, including padding.
            if any(arena % allocation.num_kv_blocks for arena in arena_bytes_by_rank):
                raise ValueError("0.30 V4 arena does not have integral physical pool rows")
            pool_row_bytes_by_rank = tuple(arena // allocation.num_kv_blocks for arena in arena_bytes_by_rank)
            tp = scheduler_config.tensor_parallel_size
            if any(size != pool_row_bytes_by_rank[rank // tp * tp]
                    for rank, size in enumerate(pool_row_bytes_by_rank)):
                raise ValueError("0.30 V4 physical pool rows disagree across TP ranks")
            # Scheduler block IDs are shared by all stages. The aggregate
            # capacity ledger has no rank axis: use a conservative maximum
            # stage row, while retaining every actual worker arena/row below.
            row_bytes = max(pool_row_bytes_by_rank)
        elif model.kimi_k3_semantics is None and page_bytes != config.kv_bytes_per_token * config.kv_block_size_tokens:
            raise ValueError("0.30 bridge KV bytes disagree with source cache geometry")
        # Upstream deliberately reduces each uniform worker group to its first
        # spec for Scheduler block management. Traffic must retain the full
        # worker group page, including all main and indexer states.
        geometry = tuple((group.kv_cache_spec.block_size,
                          row_bytes if model.model_type in ("deepseek_v4", "deepseek_v41") else
                          sum(expected_specs[name].page_size_bytes for name in group.layer_names)
                          if type(group.kv_cache_spec) in (FullAttentionSpec, MLAAttentionSpec) else group.kv_cache_spec.page_size_bytes)
                         for group in worker_kv_configs[0].kv_cache_groups)
        single_group = all(len(worker.kv_cache_groups) == 1 for worker in worker_kv_configs)
        if single_group:
            if (len(geometry) != 1 or any(len(worker.kv_cache_groups) != 1
                    or worker.kv_cache_groups[0].kv_cache_spec.block_size != geometry[0][0] for worker in worker_kv_configs)
                    or any(arena % allocation.num_kv_blocks for arena in arena_bytes_by_rank)):
                raise ValueError("0.30 single-group cache requires a common lifecycle and integral pool rows")
            pool_row_bytes_by_rank = tuple(arena // allocation.num_kv_blocks for arena in arena_bytes_by_rank)
            # The native pool has common block IDs but PP workers can have
            # different row widths. Its rank-free capacity ledger reports a
            # maximum-stage physical row; the receipt keeps actual arenas.
            geometry = ((geometry[0][0], max(pool_row_bytes_by_rank)),)
        if scheduler_config.enable_prefix_caching and model.kimi_k3_semantics is not None:
            if any(arena % allocation.num_kv_blocks for arena in arena_bytes_by_rank):
                raise ValueError("K3 aligned cache needs integral physical pool rows")
            pool_row_bytes_by_rank = tuple(arena // allocation.num_kv_blocks for arena in arena_bytes_by_rank)
            geometry = tuple((unit, max(pool_row_bytes_by_rank)) for unit, _ in geometry)
        if expected_cpu_bytes is not None:
            connector = scheduler.connector.scheduler_manager
            if (pool_row_bytes_by_rank is None or connector is None
                    or tuple(connector.group_block_sizes) != tuple(tokens for tokens, _ in geometry)
                    or connector.block_size != scheduler.block_size
                    or connector.hash_block_size != scheduler.hash_block_size
                    or any(width != max(pool_row_bytes_by_rank) for _, width in geometry)):
                raise ValueError("SimpleCPU group sizes or physical rows disagree with the native allocator")
            # vLLM 0.30 generate_scheduler_kv_cache_config selects worker 0.
            # simple_kv_offload/{manager,worker}.py size the CPU buffers
            # independently. Every ID chosen by that manager must exist on
            # *every* worker, including wider PP stages. Extra rows on a
            # narrower stage are not addressable through the shared pool.
            host_blocks = scheduler.connector.scheduler_manager.num_cpu_blocks
            worker_blocks = tuple(expected_cpu_bytes // size for size in pool_row_bytes_by_rank)
            if (host_blocks < 2 or config.num_kv_blocks < 2
                    or host_blocks != min(worker_blocks)):
                raise ValueError(
                    "SimpleCPU requires a null page and usable pages in both native pools, "
                    f"got HBM={config.num_kv_blocks}, Host={host_blocks}, "
                    f"Host budget={expected_cpu_bytes}, worker pages={worker_blocks}, "
                    f"worker page bytes={pool_row_bytes_by_rank}")
        k3_cache_groups = None
        if model.kimi_k3_semantics is not None:
            from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import (
                hybrid_cache_groups, k3_eagle_mla_owner, vllm030_kimi_k3_cache_storage_manifest,
            )
            storage = vllm030_kimi_k3_cache_storage_manifest(native, model, worker_kv_configs)
            k3_cache_groups = hybrid_cache_groups(model, storage["workers"],
                group_tokens=tuple(tokens for tokens, _ in geometry),
                max_model_len=scheduler_config.max_model_len, num_blocks=allocation.num_kv_blocks,
                aligned=scheduler_config.enable_prefix_caching, spec_depth=scheduler_config.mtp_num_speculative_tokens,
                eagle3=scheduler_config.speculative_method == "eagle3")
            pool_row_bytes_by_rank = tuple(arena // allocation.num_kv_blocks for arena in arena_bytes_by_rank)
        control_plane = _NativeVLLMControlPlane(
            config, scheduler_config, prepared_scheduler=scheduler,
            prepared_kv_geometry=geometry, prepared_model=model, prepared_k3_cache_groups=k3_cache_groups,
            hbframe_state=hbframe_state)
        if (control_plane._prepared_k3 and not model.is_kimi_k31_pro
                and not scheduler_config.enable_prefix_caching and scheduler_config.pipeline_parallel_size == 1
                and scheduler_config.data_parallel_size == scheduler_config.context_parallel_size == 1
                and storage["resolved_layout"] == "BLHNC"):
            # The K3 fused append returns one packed query and writes a
            # block-major cache. Keep the manager page size for FA3.
            owners = tuple(f"language_model.model.layers.{i}.self_attn"
                for i, kind in enumerate(model.kimi_k3_semantics.layer_attention_types) if kind == "mla_nope")
            if scheduler_config.speculative_method == "eagle3":
                owners += (k3_eagle_mla_owner(model),)
            page_bytes = geometry[control_plane._k3_mla_group][0] * 576 * 2
            stride = page_bytes * len(owners)
            for worker in storage["workers"]:
                pages = {p["owner"]: p for p in worker["layers"] if p["spec_type"] == "MLAAttentionSpec"}
                if set(pages) != set(owners) or any(
                        (pages[name]["block0_offset_bytes"], pages[name]["block_stride_bytes"],
                         pages[name]["page_size_bytes"], pages[name]["dtype"]) != (i * page_bytes, stride, page_bytes, "bfloat16")
                        for i, name in enumerate(owners)):
                    raise NotImplementedError("K3 private MLA requires uniform block-major BF16 layer pages")
            control_plane._k3_mla_stride = stride
        if scheduler_config.speculative_method == "eagle3" and control_plane._k3_mla_stride is None:
            raise NotImplementedError("K3 EAGLE3 requires the validated BLHNC target and draft MLA pages")
        if scheduler_config.speculative_method in ("ngram", "eagle3"):
            layouts = {(page["conv_state_layout"], page["block_stride_bytes"])
                       for worker in storage["workers"] for page in worker["layers"] if "states" in page}
            if len(layouts) != 1 or next(iter(layouts))[0] != "SD":
                raise NotImplementedError("K3 speculation requires uniform SD convolution state pages")
            control_plane._k3_state_stride = next(iter(layouts))[1]
        if model.model_type in ("deepseek_v4", "deepseek_v41"):
            control_plane._v4_native_worker_cache_configs = worker_kv_configs
        if scheduler_config.speculative_method == "dspark":
            draft = load_model_config(scheduler_config.dspark_draft_model)
            final_worker = worker_kv_configs[-scheduler_config.tensor_parallel_size]
            memberships = {name: index for index, group in enumerate(final_worker.kv_cache_groups) for name in group.layer_names}
            first_memberships = {name: index for index, group in enumerate(worker_kv_configs[0].kv_cache_groups) for name in group.layer_names}
            control_plane._dspark_cache_metadata = (
                draft, tuple(group.kv_cache_spec.block_size for group in final_worker.kv_cache_groups),
                first_memberships['model.layers.0.attn.swa_cache'],
                tuple(memberships[f'model.layers.{layer}.attn.swa_cache'] for layer in draft.dspark_layer_indices))
        control_plane.runtime_info = {
            **identity, "platform": "guarded CPU, not H200 runtime", "model_config_sha256": model.config_sha256,
            **({'k3_source_capacities':control_plane._k3_source_capacities()} if model.kimi_k3_semantics is not None else {}),
            "source_model_type": model.model_type,
            "requested_dtype": scheduler_config.dtype,
            "effective_dtype": str(native.model_config.dtype).removeprefix("torch."),
            "capacity_source": "caller-prepared native allocation; capacity provenance unverified",
            "cache_specs_source": "Midlayer source projection, not constructed model layers",
            "cache_geometry_source": "complete worker groups; Scheduler representative does not carry aggregate traffic",
            "kv_reporting_bytes_semantics": "maximum_stage_rate; every stage's actual arena remains in native receipt",
            "scheduler_cache_representative_pipeline_rank": 0,
            "cache_placement_source_validated": True,
            "native_allocation": asdict(allocation),
            "kv_group_geometry": geometry,
            "native_hash_block_tokens": scheduler.hash_block_size if scheduler_config.enable_prefix_caching else None,
            "native_group_specs": tuple(dict(
                spec=type(group.kv_cache_spec).__name__, owners=tuple(group.layer_names),
                tokens=manager.block_size, stable=manager.has_positionally_stable_blocks,
                prefix_cacheable=group.kv_cache_spec.prefix_cacheable)
                for group, manager in zip(scheduler.kv_cache_config.kv_cache_groups,
                    scheduler.kv_cache_manager.coordinator.single_type_managers, strict=True)),
            "kv_capacity_event_bytes_semantics": ("maximum_stage_physical_pool_row; aggregate ledger, not per-rank usage"
                if control_plane._prepared_v4 or single_group or scheduler_config.enable_prefix_caching else "worker_group_page_bytes"),
            "physical_pool_row_bytes_by_rank": pool_row_bytes_by_rank,
            "shared_cache_arena_bytes_by_rank": tuple(arena_bytes_by_rank),
            "model_feedback_source": ("explicit output transcript when provided, otherwise the scheduler feedback ID"
                if control_plane._prepared_v4 or scheduler_config.prefix_cache_mode == "token_ids"
                or scheduler_config.mtp_acceptance_policy == "token_prefix"
                else "synthetic length-only simulator token feedback; not model sampling"),
            "requested_dtype": scheduler_config.dtype,
            "cache_dtype": native.cache_config.cache_dtype,
            "effective_chunked_prefill": native.scheduler_config.enable_chunked_prefill,
            "requested_prefix_caching": scheduler_config.enable_prefix_caching,
            "effective_prefix_caching": native.cache_config.enable_prefix_caching,
            "prefix_cache_mode": scheduler_config.prefix_cache_mode,
            "effective_tensor_parallel_size": native.parallel_config.tensor_parallel_size,
            "effective_pipeline_parallel_size": native.parallel_config.pipeline_parallel_size,
            "effective_expert_parallel": native.parallel_config.enable_expert_parallel,
            "effective_sequence_parallel_moe": native.parallel_config.use_sequence_parallel_moe,
            "effective_max_num_batched_tokens": native.scheduler_config.max_num_batched_tokens,
            "effective_max_num_scheduled_tokens": scheduler.max_num_scheduled_tokens,
            "effective_cache_block_size": native.cache_config.block_size,
            "normal_capacity_accepted": False, "runtime_acceptance": False,
            "mtp_scenario": mtp_scenario_manifest(scheduler_config),
            "speculative_method": "disabled" if native.speculative_config is None else native.speculative_config.method,
            "mtp_num_speculative_tokens": 0 if native.speculative_config is None else native.speculative_config.num_speculative_tokens,
            "mtp_draft_architecture": (None if native.speculative_config is None or scheduler_config.speculative_method == "ngram" else
                native.speculative_config.draft_model_config.hf_config.architectures[0]),
        }
        if expected_cpu_bytes is not None:
            control_plane.runtime_info.update(
                kv_connector=native_transfer.kv_connector,
                simple_cpu_offload_bytes_per_rank=expected_cpu_bytes,
                simple_cpu_scheduler_bytes=scheduler_bytes,
                simple_cpu_worker_blocks_by_rank=worker_blocks,
                simple_cpu_blocks_per_rank=host_blocks)
        if scheduler_config.scheduler_host_profile is not None and scheduler_config.scheduler_host_profile.sync_tp8_decode is not None:
            if config.role != "colocated" or config.scheduler_pipeline_depth != 1:
                raise ValueError("synchronous TP8 decode timing requires a colocated depth-one executor")
            control_plane.runtime_info["sync_tp8_decode_reference_sha256"] = (
                scheduler_config.scheduler_host_profile.sync_tp8_decode.reference_sha256)
            if scheduler_config.scheduler_host_profile.sync_token_return is not None:
                control_plane.runtime_info["sync_token_return_reference_sha256"] = (
                    scheduler_config.scheduler_host_profile.sync_token_return.reference_sha256)
        if scheduler_config.vllm_model_runner is not None:
            if scheduler.use_v2_model_runner is not (scheduler_config.vllm_model_runner == "v2"):
                raise ValueError("native Scheduler disagrees with the explicitly selected model runner")
            control_plane.runtime_info["ordinary_vllm_model_runner"] = scheduler_config.vllm_model_runner
        if model.kimi_k3_semantics is not None:
            control_plane.runtime_info["k3_native_cache_storage"] = storage
            if scheduler_config.speculative_method == "ngram":
                # NgramProposer and GPUModelRunner keep CPU proposal and
                # pinned transfer buffers separately from device storage.
                depth = native.speculative_config.num_speculative_tokens
                capacity = native.scheduler_config.max_num_seqs
                control_plane.runtime_info["k3_verification"] = dict(
                    verification_depth=depth, state_columns=depth + 1, draft_weight_bytes=0,
                    cpu_ngram_buffer_bytes_per_rank=capacity * (depth + 1) * 4,
                    pinned_draft_id_bytes_per_rank=capacity * depth * 8)
            elif scheduler_config.speculative_method == "eagle3":
                depth = native.speculative_config.num_speculative_tokens
                owner = k3_eagle_mla_owner(model)
                page, = (p for p in storage["workers"][0]["layers"] if p["owner"] == owner)
                control_plane.runtime_info["k3_verification"] = dict(
                    verification_depth=depth, state_columns=depth + 1,
                    draft_mla_owner=owner, draft_mla_group=page["group_index"],
                    draft_mla_page_bytes=page["page_size_bytes"],
                    draft_mla_offset_bytes=page["block0_offset_bytes"],
                    draft_mla_stride_bytes=page["block_stride_bytes"],
                    pinned_draft_id_bytes_per_rank=native.scheduler_config.max_num_seqs * depth * 8)
        if scheduler_config.speculative_method == 'dspark':
            _,sizes,target_group,draft_groups=control_plane._dspark_cache_metadata
            control_plane.runtime_info.update(dspark_draft_config_sha256=draft.config_sha256,
                dspark_cache_geometry={'block_sizes':sizes,'target_swa_group':target_group,'draft_layer_groups':draft_groups},
                dspark_draft_layer_indices=draft.dspark_layer_indices,
                dspark_new_drafting_slots=native.speculative_config.max_num_new_slots_for_drafting,
                dspark_target_verification_rows=1+scheduler_config.mtp_num_speculative_tokens,
                dspark_query_rows=draft.dspark_block_size)
        if sync_pp_queue:
            control_plane.runtime_info["effective_native_pp_batch_queue_depth"] = native.max_concurrent_batches
        if scheduler_config.pipeline_parallel_size > 1:
            control_plane.runtime_info.update(
                effective_pipeline_layer_partition=tuple(end - first for first, end in actual_ranges),
                effective_pipeline_layer_ranges=actual_ranges,
                native_worker_cache_owners_by_rank=tuple(tuple(specs) for specs in rank_specs))
        return cls(config, control_plane)

    @classmethod
    def from_vllm030_capacity_plan(
        cls, capacity_plan, scheduler_config: VLLMSchedulerConfig, *,
        python_executable: Path, source_root: Path, max_batched_tokens: int, max_requests: int,
        supported_layouts_by_rank: tuple[tuple[str, ...], ...],
        prepared_process=None, dp_mtp_requests: RequestStream | None = None,
    ) -> "VLLMBackend":
        """Bind an analytical normal-capacity plan to its real 0.30 process.

        Reconcile actual returned allocation facts with the planner before
        admitting any request. This does not upgrade policy/reserve provenance
        or CPU control-plane execution to H200 runtime acceptance.
        """
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_capacity import KVCapacityPlan
        from astermind.engine.compute.uni3sim.src.serving.workload.model_config import load_model_config

        if not isinstance(capacity_plan, KVCapacityPlan) or not isinstance(scheduler_config, VLLMSchedulerConfig):
            raise TypeError("0.30 analytical backend requires a capacity plan and Scheduler config")
        if (capacity_plan.source_mode != "analytical" or capacity_plan.native_allocation is None
                or capacity_plan.native_allocation.version != "0.30.0"
                or scheduler_config.scheduler_version != "0.30.0"):
            raise ValueError("0.30 analytical backend requires native0.30 analytical facts, not debug capacity")
        model = load_model_config(scheduler_config.model)
        if prepared_process is not None and not scheduler_config.uses_direct_allocation:
            raise ValueError("allocator Scheduler handoff requires one native instance without DP or CP projection")
        # Local EP cache capabilities were checked on each native TP/PP
        # allocation. The coordinator needs the actual source group width.
        expected_ep = (scheduler_config.tensor_parallel_size * scheduler_config.context_parallel_size * scheduler_config.data_parallel_size
            if scheduler_config.enable_expert_parallel else 1)
        width = capacity_plan.cache_replication_width
        if capacity_plan.independent_expert_axis:
            if scheduler_config.enable_expert_parallel:
                raise ValueError("orthogonal EP shares native attention lanes and cannot also enable native EP")
            expected_ep = capacity_plan.expert_parallel_size
        if (capacity_plan.model_config_sha256 != model.config_sha256
                or capacity_plan.tensor_parallel_size != scheduler_config.tensor_parallel_size
                or capacity_plan.pipeline_parallel_size != scheduler_config.pipeline_parallel_size
                or capacity_plan.pipeline_layer_partition != scheduler_config.pipeline_layer_partition
                or capacity_plan.context_parallel_size != scheduler_config.context_parallel_size
                or capacity_plan.data_parallel_size != scheduler_config.data_parallel_size
                or capacity_plan.expert_parallel_size != expected_ep
                or (capacity_plan.worker_role not in ("colocated", "prefill", "decode")
                    and worker_role_operator_group(capacity_plan.worker_role) != "attention")
                or scheduler_config.enable_expert_parallel and model.num_experts <= 0):
            raise ValueError("0.30 analytical backend model/parallelism disagrees with capacity plan")
        rows = capacity_plan.rank_budgets
        physical_layouts = supported_layouts_by_rank
        physical_budgets = tuple(row.available_kv_bytes for row in rows)
        native_budgets, supported_layouts_by_rank = _native_attention_lanes(
            physical_budgets, physical_layouts, width)

        def projected(backend):
            if not capacity_plan.independent_expert_axis:
                return backend
            from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import RankCoordinates
            coordinates = tuple(RankCoordinates(row.data_parallel_rank, row.pipeline_parallel_rank,
                row.context_parallel_rank, row.tensor_parallel_rank, row.expert_parallel_rank) for row in rows)
            return _project_expert_cache(backend, width=width, tp=capacity_plan.tensor_parallel_size,
                budgets=physical_budgets, layouts=physical_layouts, coordinates=coordinates,
                backing=tuple(capacity_plan.native_backing_bytes(row) for row in rows))

        if capacity_plan.data_parallel_size > 1:
            local_rank_count = (capacity_plan.tensor_parallel_size * capacity_plan.pipeline_parallel_size
                * capacity_plan.context_parallel_size)
            if len(supported_layouts_by_rank) != local_rank_count * capacity_plan.data_parallel_size:
                raise ValueError("coordinated normal capacity requires complete ordered DP layouts")
            replicas = []
            local_configs = _dp_scheduler_configs(scheduler_config, dp_mtp_requests)
            try:
                for replica, receipt in enumerate(capacity_plan.native_allocations):
                    start, end = replica * local_rank_count, (replica + 1) * local_rank_count
                    local_settings = local_configs[replica]
                    budgets = native_budgets[start:end]
                    layouts = supported_layouts_by_rank[start:end]
                    backend = cls.from_vllm030_byte_budget(local_settings,
                        python_executable=python_executable, source_root=source_root,
                        pool_name=f"{capacity_plan.pool_name}:dp{replica}", role=capacity_plan.worker_role,
                        max_batched_tokens=max_batched_tokens, max_requests=max_requests,
                        kv_block_size_tokens=capacity_plan.kv_block_size_tokens,
                        available_memory_by_rank=budgets, supported_layouts_by_rank=layouts)
                    replicas.append(backend)
                    if (backend.config.max_batched_tokens != max_batched_tokens or backend.config.max_requests != max_requests
                            or backend.runtime_info["native_allocation"] != asdict(receipt)):
                        raise ValueError("DP native allocator receipt disagrees with its bound analytical rank budgets")
                    # The coordinator requires the original local source
                    # declaration as well as the genuine native receipt.
                    # Already bound PCP children retain their raw/replicated
                    # arena distinction; unbound CP1 children use the same
                    # normalization as the ordinary byte-budget DP entry.
                    if "source_scheduler_config" not in backend.runtime_info:
                        _bind_vllm030_source_cache_projection(backend, local_settings, budgets, layouts)
                return projected(cls.from_data_parallel_replicas(tuple(replicas), pool_name=capacity_plan.pool_name,
                    source_scheduler_config=scheduler_config, dp_mtp_requests=dp_mtp_requests))
            except BaseException as primary_error:
                cleanup_errors = []
                for backend in replicas:
                    try:
                        if dp_mtp_requests is not None:
                            backend.abort_observation()
                        else:
                            backend.close()
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
                if cleanup_errors:
                    raise primary_error from cleanup_errors[0]
                raise
        arguments = dict(python_executable=python_executable, source_root=source_root,
            pool_name=capacity_plan.pool_name, max_batched_tokens=max_batched_tokens, max_requests=max_requests,
            role=capacity_plan.worker_role, kv_block_size_tokens=capacity_plan.kv_block_size_tokens,
            available_memory_by_rank=native_budgets,
            supported_layouts_by_rank=supported_layouts_by_rank)
        if prepared_process is None:
            backend = cls.from_vllm030_byte_budget(scheduler_config, **arguments)
        else:
            from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
            if type(prepared_process) is not VLLM030SchedulerProcess:
                raise TypeError("allocator handoff requires its actual native Scheduler process")
            prepared_process.claim_initial_state(scheduler_config, **arguments)
            backend = cls._from_native_control(prepared_process, scheduler_config,
                arguments["available_memory_by_rank"], supported_layouts_by_rank)
        if (backend.config.max_batched_tokens != max_batched_tokens or backend.config.max_requests != max_requests
                or backend.runtime_info["native_allocation"] != asdict(capacity_plan.native_allocation)):
            backend.close()
            raise ValueError("0.30 effective allocation or limits disagree with analytical capacity plan")
        return projected(backend)

    @classmethod
    def from_vllm030_byte_budget(
        cls, scheduler_config: VLLMSchedulerConfig, *, python_executable: Path,
        source_root: Path, pool_name: str, max_batched_tokens: int, max_requests: int,
        kv_block_size_tokens: int, available_memory_by_rank: tuple[int, ...],
        supported_layouts_by_rank: tuple[tuple[str, ...], ...], role: str = "colocated",
        dp_mtp_requests: RequestStream | None = None,
        nextn_requests: RequestStream | None = None,
    ) -> "VLLMBackend":
        """Start isolated 0.30 control-plane simulation on declared KV budgets.

        This is distinct from the normal-capacity ``from_model`` path. It
        records upstream CPU rewrites and explicit synthetic model feedback;
        the inputs do not establish H200 memory, provider or model execution.
        """
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
        if dp_mtp_requests is not None and not scheduler_config.uses_glm53_dp_mtp:
            raise ValueError("declared DP MTP requests require the packed GLM-5.3 parent source")
        if nextn_requests is not None and not scheduler_config.uses_v4_nextn_dp:
            raise ValueError("a partitioned admission stream requires ordinary DP NextN")
        if scheduler_config.data_parallel_size > 1:
            from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
                is_glm53_fp8_dp_mtp_model_scope, is_glm_fp8_data_parallel_model_scope, load_model_config)
            from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
            model = load_model_config(scheduler_config.model)
            dp, cp, tp = scheduler_config.data_parallel_size, scheduler_config.context_parallel_size, scheduler_config.tensor_parallel_size
            target_parallel = ParallelConfig(tensor_parallel_size=tp, pipeline_parallel_size=scheduler_config.pipeline_parallel_size,
                data_parallel_size=dp, context_parallel_size=cp, enable_expert_parallel=scheduler_config.enable_expert_parallel)
            if scheduler_config.uses_glm53_dp_mtp and (
                    role != "colocated" or not is_glm53_fp8_dp_mtp_model_scope(model, target_parallel)):
                raise NotImplementedError("packed GLM-5.3 DP MTP requires a colocated source with compatible expert shards")
            fp8_target = (not scheduler_config.mtp_num_speculative_tokens and role == "colocated"
                and is_glm_fp8_data_parallel_model_scope(model, target_parallel))
            width = cp * tp * scheduler_config.pipeline_parallel_size
            if (not isinstance(available_memory_by_rank, tuple) or len(available_memory_by_rank) != dp * width
                    or not isinstance(supported_layouts_by_rank, tuple) or len(supported_layouts_by_rank) != dp * width):
                raise ValueError("PCP DP requires complete ordered DP x CP x TP budgets and layouts")
            children = {}
            local_configs = _dp_scheduler_configs(scheduler_config, dp_mtp_requests, nextn_requests)

            def start_replica(replica):
                start, end = replica * width, (replica + 1) * width
                local_settings = local_configs[replica]
                child = cls.from_vllm030_byte_budget(local_settings,
                    python_executable=python_executable, source_root=source_root, pool_name=f"{pool_name}:dp{replica}",
                    max_batched_tokens=max_batched_tokens, max_requests=max_requests, kv_block_size_tokens=kv_block_size_tokens,
                    available_memory_by_rank=available_memory_by_rank[start:end],
                    supported_layouts_by_rank=supported_layouts_by_rank[start:end], role=role)
                children[replica] = child
                if "source_scheduler_config" not in child.runtime_info:
                    _bind_vllm030_source_cache_projection(child, local_settings,
                        available_memory_by_rank[start:end], supported_layouts_by_rank[start:end])

            try:
                if (fp8_target and scheduler_config.kv_cache_dtype == "fp8_ds_mla"
                        or scheduler_config.uses_glm53_dp_mtp):
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=dp) as startup:
                        tuple(startup.map(start_replica, range(dp)))
                else:
                    for replica in range(dp):
                        start_replica(replica)
                return cls.from_data_parallel_replicas(tuple(children[replica] for replica in range(dp)), pool_name=pool_name,
                    source_scheduler_config=scheduler_config, dp_mtp_requests=dp_mtp_requests, nextn_requests=nextn_requests)
            except BaseException as primary_error:
                cleanup_errors = []
                for child in children.values():
                    try:
                        if scheduler_config.uses_glm53_dp_mtp:
                            child.abort_observation()
                        else:
                            child.close()
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
                if cleanup_errors:
                    raise primary_error from cleanup_errors[0]
                raise
        if scheduler_config.context_parallel_size > 1 or (
                scheduler_config.enable_expert_parallel and scheduler_config.tensor_parallel_size == 1):
            cp, tp = scheduler_config.context_parallel_size, scheduler_config.tensor_parallel_size
            pp = scheduler_config.pipeline_parallel_size
            if (not isinstance(available_memory_by_rank, tuple) or len(available_memory_by_rank) != tp * cp * pp
                    or any(type(value) is not int or value <= 0 for value in available_memory_by_rank)
                    or not isinstance(supported_layouts_by_rank, tuple) or len(supported_layouts_by_rank) != tp * cp * pp
                    or any(layouts != supported_layouts_by_rank[0] for layouts in supported_layouts_by_rank)):
                raise ValueError("PCP CPU projection requires every physical rank's positive budget and equal cache layouts")
            projected = replace(scheduler_config, context_parallel_size=1,
                enable_expert_parallel=scheduler_config.enable_expert_parallel and tp > 1)
            backend = cls.from_vllm030_byte_budget(projected, python_executable=python_executable,
                source_root=source_root, pool_name=pool_name, max_batched_tokens=max_batched_tokens,
                max_requests=max_requests, kv_block_size_tokens=kv_block_size_tokens, role=role,
                available_memory_by_rank=tuple(min(available_memory_by_rank[(stage * cp + c) * tp + lane] for c in range(cp))
                    for stage in range(pp) for lane in range(tp)), supported_layouts_by_rank=supported_layouts_by_rank[:tp * pp])
            try:
                _bind_vllm030_source_cache_projection(backend, scheduler_config,
                    available_memory_by_rank, supported_layouts_by_rank)
            except BaseException as primary_error:
                try:
                    backend.close()
                except BaseException as cleanup_error:
                    raise primary_error from cleanup_error
                raise
            return backend
        control = VLLM030SchedulerProcess(
            scheduler_config, python_executable=python_executable, source_root=source_root,
            pool_name=pool_name, max_batched_tokens=max_batched_tokens,
            role=role,
            max_requests=max_requests, kv_block_size_tokens=kv_block_size_tokens,
            available_memory_by_rank=available_memory_by_rank,
            supported_layouts_by_rank=supported_layouts_by_rank)
        return cls._from_native_control(control, scheduler_config, available_memory_by_rank, supported_layouts_by_rank)

    @classmethod
    def _from_native_control(cls, control, scheduler_config, available_memory_by_rank, supported_layouts_by_rank):
        """Apply the same source bindings to a new or an untouched allocator Scheduler."""
        backend = cls(control.backend_config, control)
        try:
            from astermind.engine.compute.uni3sim.src.serving.workload.model_config import load_model_config
            model = load_model_config(scheduler_config.model)
            if (model.model_type == "glm_moe_dsa" and model.weight_dtype == "bf16"
                    and not scheduler_config.mtp_num_speculative_tokens):
                _bind_vllm030_source_cache_projection(backend, scheduler_config,
                    available_memory_by_rank, supported_layouts_by_rank)
        except BaseException as primary_error:
            try:
                backend.close()
            except BaseException as cleanup_error:
                raise primary_error from cleanup_error
            raise
        return backend

    @property
    def runtime_info(self) -> Any:
        if not hasattr(self._control_plane, "runtime_info"):
            raise RuntimeError(
                "vLLM runtime provenance is available only for from_model")
        info = self._control_plane.runtime_info
        if self._cache_projection is not None:
            return {**info, **self._cache_projection}
        return info

    @property
    def model_feedback_token_id(self) -> int:
        """The declared synthetic feedback ID, never a sampled model value."""
        return self._control_plane.scheduler_config.dummy_token_id

    def add_request(self, request: RequestSpec) -> None:
        if request.request_id in self._accepted_request_ids:
            raise ValueError(
                f"duplicate vLLM request ID {request.request_id!r}")
        self._invalidate_v4_admission_credentials()
        self._control_plane.add_request(request)
        self._accepted_request_ids.add(request.request_id)

    def _idle_dspark_source_inputs(self,draft):
        """Native allocator geometry without a fabricated scheduled request."""
        from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import DSparkReplicaInputs
        info=self.runtime_info
        if (type(info) is not dict or 'dspark_cache_geometry' not in info
                or any(key not in info for key in ('speculative_method','dspark_draft_config_sha256'))
                or info['speculative_method']!='dspark' or info['dspark_draft_config_sha256']!=draft.config_sha256):
            raise ValueError('DSpark idle source requires its genuine native Scheduler/cache owner')
        geometry=info['dspark_cache_geometry']
        if type(geometry) is not dict or set(geometry)!={'block_sizes','target_swa_group','draft_layer_groups'}:
            raise ValueError('DSpark idle native geometry must retain its complete original group contract')
        sizes=tuple(geometry['block_sizes'])
        return DSparkReplicaInputs((),(),(),tuple(() for _ in sizes),sizes,geometry['target_swa_group'],tuple(geometry['draft_layer_groups']),
            self.config.num_kv_blocks,self.config.max_requests,
            'retained_request_state' if self._accepted_request_ids else 'never_admitted_constructor')

    def add_requests(self, requests: tuple[RequestSpec, ...]) -> None:
        if not isinstance(requests, tuple) or any(
                not isinstance(request, RequestSpec) for request in requests):
            raise TypeError(
                "vLLM bulk admission requires a tuple of RequestSpec objects")
        request_ids = tuple(request.request_id for request in requests)
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("duplicate vLLM request ID in admission batch")
        duplicate_ids = self._accepted_request_ids.intersection(request_ids)
        if duplicate_ids:
            raise ValueError(
                f"duplicate vLLM request IDs: {sorted(duplicate_ids)!r}")
        self._invalidate_v4_admission_credentials()
        self._control_plane.add_requests(requests)
        self._accepted_request_ids.update(request_ids)

    def retain_pd_kv(self, request_id: str):
        self._invalidate_v4_admission_credentials()
        return self._control_plane.retain_pd_kv(request_id)

    def initialize_prefix_cache(self, request: RequestSpec, *, retain: bool = False):
        """Import an explicit initial KV state without executing a request."""
        result=self._control_plane.initialize_prefix_cache(request,retain=retain)
        if 'v4_native_pages' in result:
            import hashlib
            if request.request_id in self._v4_initial_source_receipts:
                raise ValueError('V4 initial native source receipt cannot be registered twice')
            self._v4_initial_source_receipts[request.request_id]=hashlib.sha256(repr(result).encode()).hexdigest()
        return result

    def _validate_v4_initial_source_receipt(self, receipt):
        import hashlib
        key=receipt['request_id']
        if (key not in self._v4_initial_source_receipts
                or self._v4_initial_source_receipts[key]!=hashlib.sha256(repr(receipt).encode()).hexdigest()):
            raise ValueError('V4 initial source requires the unchanged actual native import receipt')

    def _consume_v4_initial_source_receipt(self, receipt):
        self._validate_v4_initial_source_receipt(receipt)
        del self._v4_initial_source_receipts[receipt['request_id']]

    def release_initial_prefix_cache_pins(
        self,
        request_ids: tuple[str, ...],
    ) -> None:
        """Release temporary initial-import owners into native LRU."""
        self._control_plane.release_initial_prefix_cache_pins(request_ids)

    def enable_kv_observation(self) -> list[dict]:
        """Opt into a physical occupancy and Scheduler decision journal."""
        if self._kv_observations is not None or self._accepted_request_ids:
            raise ValueError("enable native KV observations once before admission")
        self._kv_observations = []
        self._observe_kv(0., "initial")
        return self._kv_observations

    def _observe_in_reply(self):
        # Only join adjacent operations on the native synchronous pipe. Injected
        # controls and the reuse bypass retain separate calls at both boundaries.
        if self._kv_observations is None or type(self) is not VLLMBackend or _BYPASS_REUSE.get():
            return False
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLM030SchedulerProcess
        return type(self._control_plane) is VLLM030SchedulerProcess

    def _observe_kv(self, time_s, kind, *, state=None, **facts):
        if self._kv_observations is not None:
            if state is None:
                state = self._control_plane.collect_native_kv_state()
            self._kv_observations.append(dict(time_s=time_s, kind=kind, **facts, **state))

    def release_pd_kv(self, request_id: str, *, time_s=None):
        self._invalidate_v4_admission_credentials()
        blocks = self._control_plane.release_pd_kv(request_id)
        self._observe_kv(time_s, "release_source", request_id=request_id)
        return blocks

    def reserve_pd_destination(self, request: RequestSpec):
        self._invalidate_v4_admission_credentials()
        return self._control_plane.reserve_pd_destination(request)

    def uses_pd_prefix(self, request: RequestSpec) -> bool:
        if self.data_parallel_size > 1:
            return self._control_plane.replicas[0].uses_pd_prefix(request)
        return _uses_pd_prefix(request, self._control_plane.scheduler_config.prefix_cache_mode)

    def pd_destination_prefix(self, request_id: str) -> tuple[int, int, bool]:
        """Return native HBM/Host hits and whether all prefix dependencies retired."""
        return self._control_plane.pd_destination_prefix(request_id)

    def validate_glm_pd_draft_endpoint(self, model, *, cache_dtype: str = "fp8_ds_mla") -> None:
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import glm_mla_cache_bytes_per_token

        cfg = self._control_plane.scheduler_config
        info = self.runtime_info
        if (not cfg.supports_glm_pd_draft_kv(model, destination=self.config.is_decode_only)
                or cache_dtype != ("bf16" if cfg.kv_cache_dtype == "auto" else cfg.kv_cache_dtype)):
            raise ValueError(f"{self.config.pool_name}: GLM PD draft KV requires matching synchronous "
                f"MTP workers, dtype={cache_dtype}, TP={cfg.tensor_parallel_size}, PP={cfg.pipeline_parallel_size}")
        ranges = (pipeline_layer_ranges_for_model(model, cfg.pipeline_parallel_size)
            if cfg.pipeline_layer_partition is None else pipeline_layer_ranges(
                model.num_hidden_layers, cfg.pipeline_parallel_size, cfg.pipeline_layer_partition))
        if cfg.pipeline_parallel_size > 1 and tuple(tuple(row) for row in info["effective_pipeline_layer_ranges"]) != ranges:
            raise ValueError(f"{self.config.pool_name}: GLM draft KV stage ownership disagrees with {ranges}")
        block = self.config.kv_block_size_tokens
        sizes = tuple(block * glm_mla_cache_bytes_per_token(model,
            cache_dtype=cfg.kv_cache_dtype, include_draft=True, layer_start=first, layer_end=end)
            for first, end in ranges for _ in range(cfg.tensor_parallel_size))
        if self._cache_projection is not None:
            sizes = _replicated_worker_rows(sizes, info["source_expert_parallel_size"])
        if (info["model_config_sha256"] != model.config_sha256
                or info["effective_expert_parallel"] != cfg.enable_expert_parallel
                or info["effective_dtype"] != cfg.dtype
                or info["effective_prefix_caching"] != cfg.enable_prefix_caching
                or info["mtp_num_speculative_tokens"] != cfg.mtp_num_speculative_tokens
                or info["cache_dtype"] != cfg.kv_cache_dtype
                or tuple(info["physical_pool_row_bytes_by_rank"]) != sizes
                or self.config.kv_bytes_per_token * block != max(sizes)
                or tuple(info["kv_group_geometry"]) != ((block, max(sizes)),)):
            raise ValueError(f"{self.config.pool_name}: GLM PD native target and draft page sizes disagree "
                f"with TP={cfg.tensor_parallel_size}, layers={ranges}, block_tokens={block}")

    def complete_pd_draft_kv(self, source, request_id: str, prompt_tokens: int):
        """Import validity for the pages that crossed the fabric, before P unpins them."""
        local, host, _ = self.pd_destination_prefix(request_id)
        start = local + host
        if type(prompt_tokens) is not int or not 0 <= start <= prompt_tokens:
            raise ValueError("destination prefix exceeds the incoming prompt")
        if source is None:
            # D has its own target+draft pages. The imported target interval
            # carries no corresponding draft state when P ran the target alone.
            gaps = ((start, prompt_tokens),) if start < prompt_tokens else ()
        else:
            if self._control_plane.scheduler_config.kv_cache_dtype != "fp8_ds_mla":
                raise ValueError("only packed GLM PD endpoints can transfer draft KV")
            gaps = source._control_plane.export_pd_draft_gaps(request_id, start, prompt_tokens)
        self._control_plane.complete_pd_draft_kv(request_id, gaps)
        return gaps

    def try_reserve_pd_destination(self, request: RequestSpec):
        """Return native block groups, or None while destination KV is full."""
        self._invalidate_v4_admission_credentials()
        blocks = self._control_plane.try_reserve_pd_destination(request)
        self._observe_kv(request.arrival_time_s, "wait_destination" if blocks is None
                         else "reserve_destination", request_id=request.request_id)
        return blocks

    @staticmethod
    def pd_destination_physical_hbm_page_ids(
        block_groups: tuple[tuple[int, ...], ...],
    ) -> tuple[tuple[str, ...], ...]:
        """Bind one native PD reservation to stable per-group GPU page IDs."""

        if (not isinstance(block_groups, (list, tuple))
                or not block_groups):
            raise TypeError(
                "native PD reservation must contain block groups")
        page_id_groups = []
        for group_index, group in enumerate(block_groups):
            if not isinstance(group, (list, tuple)) or not group:
                raise TypeError(
                    "native PD reservation groups must contain block IDs")
            block_ids = tuple(
                _vllm_integer(block_id, "PD destination block ID")
                for block_id in group)
            if len(block_ids) != len(set(block_ids)):
                raise ValueError(
                    "native PD reservation repeats a block ID within a group")
            page_id_groups.append(tuple(
                _native_hbm_page_id(group_index, block_id)
                for block_id in block_ids))
        return tuple(page_id_groups)

    def query_v4_native_prefix(
        self, request: RequestSpec, max_hit_tokens: int | None = None,
    ) -> V4NativePrefixFacts:
        return self._control_plane.query_v4_native_prefix(
            request, max_hit_tokens)

    def snapshot_v4_native_cache(self, request_id: str, token_start: int, token_end: int):
        """Read actual sparse native pages and observed allocation-event identities."""
        return self._control_plane.snapshot_v4_native_cache(request_id, token_start, token_end)

    def query_v4_native_prefix_with_allocation_events(self, request: RequestSpec, max_hit_tokens=None):
        return self._control_plane.query_v4_native_prefix_with_allocation_events(request, max_hit_tokens)

    def try_add_request_with_v4_native_prefix(
        self, request: RequestSpec, max_hit_tokens: int | None,
    ) -> tuple[V4NativePrefixFacts, bool]:
        if request.request_id in self._accepted_request_ids:
            raise ValueError(
                f"duplicate vLLM request ID {request.request_id!r}")
        self._invalidate_v4_admission_credentials()
        facts, admitted = (
            self._control_plane.try_add_request_with_v4_native_prefix(
                request, max_hit_tokens))
        if (type(admitted) is not bool or type(facts) is not V4NativePrefixFacts
                or facts.pool_name != self.config.pool_name or facts.request_id != request.request_id):
            raise ValueError("V4 native admission returned mismatching facts/status")
        if admitted:
            self._accepted_request_ids.add(request.request_id)
            # This witnesses actual prefix adoption plus the next owned slot,
            # not allocation of the full future sequence or initialized data.
            owned = self.snapshot_v4_native_cache(request.request_id,
                facts.actual_hit_tokens, facts.actual_hit_tokens + 1)
            self._v4_admission_credentials[request.request_id] = (
                object(), facts, self._v4_admission_revision, owned)
        return facts, admitted

    def scheduled_v4_prefix(self, step_id, request_id):
        """Issue a receipt for a real, already scheduled SimpleCPU receiver."""
        key = step_id, request_id
        if key in self._v4_scheduled_receivers:
            raise ValueError("V4 scheduled prefix was already issued for this model row")
        facts, events = self._control_plane.scheduled_v4_prefix(step_id, request_id)
        if (type(facts) is not V4NativePrefixFacts or facts.pool_name != self.config.pool_name
                or facts.request_id != request_id or request_id not in self._accepted_request_ids
                or request_id in self._v4_admission_credentials):
            raise ValueError("V4 scheduled prefix returned mismatching admission facts")
        owned = self.snapshot_v4_native_cache(request_id, facts.actual_hit_tokens, facts.actual_hit_tokens + 1)
        self._v4_admission_credentials[request_id] = (object(), facts, self._v4_admission_revision, owned)
        self._v4_scheduled_receivers.add(key)
        return facts, events

    def _invalidate_v4_admission_credentials(self):
        self._v4_admission_revision += 1
        self._v4_admission_credentials.clear()
        self._v4_scheduled_receivers.clear()
        self._v4_reserved_prefix_sources.clear()

    def _v4_admitted_prefix_credential(self, facts):
        """Read an opaque one-shot receipt issued only by successful admission."""
        if facts.request_id not in self._v4_admission_credentials:
            raise ValueError("V4 prefix has no current successful native admission credential")
        token, admitted, revision, owned = self._v4_admission_credentials[facts.request_id]
        if admitted != facts or revision != self._v4_admission_revision:
            raise ValueError("V4 native admission credential facts/revision changed")
        if self.snapshot_v4_native_cache(facts.request_id,
                facts.actual_hit_tokens, facts.actual_hit_tokens + 1) != owned:
            raise ValueError("V4 native admission lost its actually owned allocation")
        return token

    def _consume_v4_admitted_prefix_credential(self, facts, credential):
        if self._v4_admitted_prefix_credential(facts) is not credential:
            raise ValueError("V4 native admission credential belongs to another admission/backend")
        del self._v4_admission_credentials[facts.request_id]

    def try_reserve_pd_destination_with_v4_native_prefix(
        self, request: RequestSpec, max_hit_tokens: int | None,
    ) -> tuple[V4NativePrefixFacts, tuple[tuple[int, ...], ...] | None]:
        self._invalidate_v4_admission_credentials()
        facts, blocks = self._control_plane.try_reserve_pd_destination_with_v4_native_prefix(request, max_hit_tokens)
        if (type(facts) is not V4NativePrefixFacts or facts.pool_name != self.config.pool_name
                or facts.request_id != request.request_id):
            raise ValueError("V4 destination reservation returned mismatching native prefix facts")
        if blocks is not None and facts.actual_hit_tokens:
            owned = self.snapshot_v4_native_cache(request.request_id, 0, facts.actual_hit_tokens)
            self._v4_reserved_prefix_sources[request.request_id] = (facts, self._v4_admission_revision, owned)
        return facts, blocks

    def _v4_reserved_prefix_source(self, facts):
        """Return pinned prefix ownership only after real D reservation success."""
        if facts.request_id not in self._v4_reserved_prefix_sources:
            raise ValueError("V4 tail input has no successful current native D reservation")
        reserved, revision, owned = self._v4_reserved_prefix_sources[facts.request_id]
        if reserved != facts or revision != self._v4_admission_revision:
            raise ValueError("V4 tail input changed its actually reserved D prefix facts/revision")
        if self.snapshot_v4_native_cache(facts.request_id, 0, facts.actual_hit_tokens) != owned:
            raise ValueError("V4 tail input lost its actually pinned D prefix allocation")
        return owned

    def _consume_v4_reserved_prefix_source(self, facts):
        self._v4_reserved_prefix_source(facts)
        del self._v4_reserved_prefix_sources[facts.request_id]

    def complete_v4_pd_prefix_import(self, request_id: str) -> None:
        self._invalidate_v4_admission_credentials()
        self._control_plane.complete_v4_pd_prefix_import(request_id)

    def cancel_v4_pd_prefix_reservation(self, request_id: str) -> tuple[tuple[int, ...], ...]:
        self._invalidate_v4_admission_credentials()
        return self._control_plane.cancel_v4_pd_prefix_reservation(request_id)

    def complete_v4_pd_tail_bootstrap(self, request_id: str) -> None:
        self._invalidate_v4_admission_credentials()
        self._control_plane.complete_v4_pd_tail_bootstrap(request_id)

    def plan_step(self, virtual_time_s: float):
        self._invalidate_v4_admission_credentials()
        if self._observe_in_reply():
            step, state = self._control_plane._plan_with_kv_state(virtual_time_s)
        else:
            step, state = self._control_plane.plan_step(virtual_time_s), None
        self._observe_kv(virtual_time_s, "schedule", state=state,
                         step_id=step.schedule.step_id if step else None)
        return step

    def plan_step_if_work(self, virtual_time_s: float) -> tuple[bool, BackendStep | None]:
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import VLLMSchedulerProcess, VLLM030SchedulerProcess

        # An outstanding admission receipt must expire *before* schedule(),
        # and remain usable if the scheduler is idle. Keep those calls split.
        if (type(self) is not VLLMBackend or _BYPASS_REUSE.get()
                or type(self._control_plane) not in (VLLMSchedulerProcess, VLLM030SchedulerProcess)
                or self._v4_admission_credentials or self._v4_reserved_prefix_sources):
            if not self.has_work():
                return False, None
            return True, self.plan_step(virtual_time_s)
        active, step = self._control_plane.plan_step_if_work(virtual_time_s)
        if active:
            self._invalidate_v4_admission_credentials()
            self._observe_kv(virtual_time_s, "schedule", step_id=step.schedule.step_id if step else None)
        return active, step

    def hbframe_update_state(self, state):
        return self._control_plane.hbframe_update_state(state)

    def hbframe_complete_transfer(self, uid):
        return self._control_plane.hbframe_complete_transfer(uid)

    def take_hbframe_schedule(self):
        return self._control_plane.take_hbframe_schedule()

    @property
    def has_runtime_info(self) -> bool:
        """Injected control planes may have no native runtime receipt."""
        return hasattr(self._control_plane, "runtime_info")

    @property
    def uses_simple_cpu(self) -> bool:
        info = self.runtime_info if self.has_runtime_info else None
        installed = (isinstance(info, Mapping) and "kv_connector" in info
                     and info["kv_connector"] == "SimpleCPUOffloadConnector")
        if (hasattr(self._control_plane, "scheduler_config")
                and isinstance(self._control_plane.scheduler_config, VLLMSchedulerConfig)):
            requested = self._control_plane.scheduler_config.simple_cpu_offload_bytes_per_rank
            if (installed != (requested is not None) or installed and (
                    "simple_cpu_offload_bytes_per_rank" not in info
                    or type(info["simple_cpu_offload_bytes_per_rank"]) is not int
                    or requested != info["simple_cpu_offload_bytes_per_rank"])):
                raise ValueError("native SimpleCPU receipt disagrees with requested connector or native allocation budget")
        return installed

    def bind_simple_cpu(self, pool, manager) -> None:
        """Check the simulator's mirror against the native allocator before admission."""
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_tier_manager import KVCacheTierManager

        if not isinstance(manager, KVCacheTierManager):
            raise TypeError("native SimpleCPU requires a KVCacheTierManager")
        if (not self.uses_simple_cpu or pool.kv_cache != manager.config
                or manager.fixed_prefix_hbm_percent is not None):
            raise ValueError("native SimpleCPU requires its exact Host tier plan without replay placement")
        info = self.runtime_info
        tiers = {tier.name: tier for tier in manager.config.tiers}
        block_bytes = manager.block_bytes
        parallel = pool.parallel_plan.config
        tp = parallel.tensor_parallel_size
        pp = parallel.pipeline_parallel_size
        lanes = tp * (parallel.expert_parallel_size if parallel.independent_expert_axis else 1)
        ranks = lanes * pp
        geometry = info["kv_group_geometry"]
        host_blocks = info["simple_cpu_blocks_per_rank"]
        host_budget = info["simple_cpu_offload_bytes_per_rank"]
        rows = tuple(info["physical_pool_row_bytes_by_rank"])
        unit = self.config.kv_block_size_tokens
        groups = manager.config.group_tokens
        expected_geometry = tuple((n, block_bytes) for n in (groups or (unit,)))
        if (pool.name != self.config.pool_name or pool.role != self.config.role
                or parallel.data_parallel_size != 1 or parallel.context_parallel_size != 1 or len(pool.ranks) != ranks
                or (tp, pp) != (info["effective_tensor_parallel_size"], info["effective_pipeline_parallel_size"])
                or (parallel.enable_expert_parallel and not parallel.independent_expert_axis) != info["effective_expert_parallel"]
                or tuple(map(tuple, geometry)) != expected_geometry
                or groups and manager.config.pool_row_bytes_by_rank != rows
                or unit != manager.block_size_tokens or self.config.kv_bytes_per_token != manager.config.bytes_per_token
                or len(rows) != ranks or any(type(size) is not int or size <= 0 or not groups and size % unit for size in rows)
                or max(rows) != block_bytes or any(size != rows[i // lanes * lanes] for i, size in enumerate(rows))
                or self.config.num_kv_blocks < 2 or type(host_blocks) is not int or host_blocks < 2
                or host_blocks != host_budget // block_bytes
                or not groups and host_blocks != host_budget // rows[0]
                or tiers["hbm"].capacity_bytes != self.config.num_kv_blocks * block_bytes
                or tiers["host"].capacity_bytes != host_blocks * block_bytes):
            raise ValueError(f"SimpleCPU tier plan for {pool.name!r} disagrees with the native allocation "
                             f"of {ranks} ranks, {geometry} pages, {self.config.num_kv_blocks} HBM "
                             f"and {host_blocks} Host blocks per rank")
        if pp > 1:
            from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
            stages = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=pool.parallel_plan.num_layers)
            if stages != tuple(tuple(pair) for pair in info["effective_pipeline_layer_ranges"]):
                raise ValueError(f"SimpleCPU layer ownership for {pool.name!r} disagrees with native PP stages")
        if parallel.independent_expert_axis:
            _validate_simple_cpu_replicas(pool, info, rows, self.config.num_kv_blocks)
        manager.require_physical_hbm_page_ids(native_strides={
            rank: size if groups else size // unit for rank, size in zip(pool.ranks, rows, strict=True)})
        self.enable_modeled_simple_cpu_offload()

    @property
    def uses_lazy_store(self):
        return self._control_plane.scheduler_config.simple_cpu_policy == "lazy"

    def enable_modeled_simple_cpu_offload(self) -> None:
        if not hasattr(self._control_plane, "enable_modeled_simple_cpu_offload"):
            raise NotImplementedError("this vLLM backend has no modeled SimpleCPU connector")
        self._control_plane.enable_modeled_simple_cpu_offload()

    def take_modeled_simple_cpu_releases(self) -> tuple[KVCacheEvent, ...]:
        return self._control_plane.take_modeled_simple_cpu_releases()

    def complete_kv_transfers(self, ready_events: tuple[str, ...], *, time_s=None):
        """Deliver an all-rank DMA completion independently of a model output."""
        if self._observe_in_reply():
            receipt, state = self._control_plane._transfers_with_kv_state(ready_events)
        else:
            receipt = self._control_plane.complete_kv_transfers(ready_events)
            state = None
        self._observe_kv(time_s, "transfer_complete", state=state, ready_events=ready_events)
        return receipt

    def drain_steps(
        self,
        max_steps: int,
    ) -> tuple[tuple[BackendStep, ...], bool]:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("vLLM tail batch size must be an integer")
        if max_steps < 1:
            raise ValueError("vLLM tail batch size must be positive")
        if hasattr(self._control_plane, "drain_steps"):
            self._invalidate_v4_admission_credentials()
            result = self._control_plane.drain_steps(max_steps)
            if (not isinstance(result, tuple) or len(result) != 2
                    or not isinstance(result[0], tuple)
                    or any(not isinstance(step, BackendStep)
                           for step in result[0])
                    or not isinstance(result[1], bool)):
                raise TypeError(
                    "vLLM control plane returned an invalid tail batch")
            if not result[0] and result[1]:
                raise RuntimeError(
                    "vLLM tail batch made no progress while work remains")
            return result

        steps = []
        while len(steps) < max_steps and self.has_work():
            step = self.plan_step(0.0)
            if step is None:
                raise RuntimeError(
                    "vLLM tail has work but plan_step returned no step")
            self.complete_step(step, 0.0)
            steps.append(step)
        return tuple(steps), self.has_work()

    def complete_step(self, step: BackendStep, virtual_time_s: float) -> float:
        self._invalidate_v4_admission_credentials()
        if self._observe_in_reply():
            result, state = self._control_plane._complete_with_kv_state(step, virtual_time_s)
        else:
            result = self._control_plane.complete_step(
                step, virtual_time_s, execute_model=False,
                execute_transfers=False, sample_tokens=False)
            state = None
        self._observe_kv(virtual_time_s, "update", state=state, step_id=step.schedule.step_id)
        return result

    def scheduler_update_cpu_s(self, step: BackendStep, timing_mode: str) -> float:
        if timing_mode not in ("device_only", "device_plus_launch", "device_plus_launch_plus_scheduler"):
            raise ValueError(f"unsupported Serving timing mode: {timing_mode!r}")
        if timing_mode != "device_plus_launch_plus_scheduler":
            return 0.0
        if isinstance(self._control_plane, _DataParallelControlPlane):
            return self._control_plane.scheduler_update_cpu_s(step, timing_mode)
        profile = self._control_plane.scheduler_config.scheduler_host_profile
        if profile is None:
            return _VIRTUAL_SCHEDULER_CPU_S
        return profile.service_time_s(step.schedule, "update")

    def measure_scheduler_service(
        self,
        *,
        sample_count: int,
        requests_per_batch: int,
        prompt_tokens: int,
        output_tokens: int,
        include_step_records: bool = False,
    ) -> dict[str, tuple[int, ...]]:
        """Measure native Scheduler calls in its isolated CPU process.

        This is an independent control-plane microbenchmark hook.  It is not
        used by Forward: returned wall-clock samples are for an external
        profile runner to reduce and version before any service value can
        enter the simulation contract.
        """

        if not hasattr(self._control_plane, "measure_scheduler_service"):
            raise RuntimeError(
                "Scheduler service measurement requires the native vLLM "
                "control-plane process")
        if type(include_step_records) is not bool:
            raise TypeError("include_step_records must be boolean")
        arguments = dict(sample_count=sample_count, requests_per_batch=requests_per_batch,
            prompt_tokens=prompt_tokens, output_tokens=output_tokens)
        expected = {"schedule_ns", "update_ns"}
        counts = {"scheduled_request_count", "prefill_request_count", "decode_request_count"}
        if include_step_records:
            arguments["include_step_records"] = True
            expected.update(counts | {"schedule_start_ns", "schedule_end_ns",
                "scheduler_update_start_ns", "scheduler_update_end_ns"})
        self._invalidate_v4_admission_credentials()
        result = self._control_plane.measure_scheduler_service(**arguments)
        if (not isinstance(result, dict) or set(result) != expected):
            raise TypeError("vLLM Scheduler service measurement is malformed")
        for name, samples in result.items():
            if (not isinstance(samples, tuple)
                    or len(samples) != sample_count
                    or any(isinstance(value, bool)
                           or not isinstance(value, int)
                           or value < (0 if name in counts else 1) for value in samples)):
                raise TypeError(
                    f"vLLM Scheduler service {name} samples are invalid")
        if include_step_records:
            for index in range(sample_count):
                if (result["scheduled_request_count"][index] < 1
                        or result["scheduled_request_count"][index] != result["prefill_request_count"][index] + result["decode_request_count"][index]
                        or result["schedule_end_ns"][index] - result["schedule_start_ns"][index] != result["schedule_ns"][index]
                        or result["scheduler_update_end_ns"][index] - result["scheduler_update_start_ns"][index] != result["update_ns"][index]
                        or result["schedule_end_ns"][index] > result["scheduler_update_start_ns"][index]):
                    raise ValueError("Scheduler measurement records disagree with native timings or request counts")
        return result

    def has_work(self) -> bool:
        result = self._control_plane.has_work()
        if not isinstance(result, bool):
            raise TypeError("vLLM control_plane.has_work() must return boolean")
        return result

    def _require_cpu_observation_process(self) -> None:
        from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import (
            VLLMSchedulerProcess, VLLMSchedulerRuntimeInfo,
        )
        if not isinstance(self._control_plane, VLLMSchedulerProcess):
            raise NotImplementedError("native observation requires an isolated CPU Scheduler process")
        info = self._control_plane.runtime_info
        if isinstance(info, VLLMSchedulerRuntimeInfo):
            # The pinned0.11 RPC receipt predates the0.30 mapping receipt.
            # Its CPU tripwire is verified by the process before READY.
            if info.version != "0.11.0" or info.device_guard != "python_tripwire+cuda_state+procfs":
                raise NotImplementedError("native observation requires verified CPU device guards")
        elif isinstance(info, Mapping):
            if info["gpu_worker_processes_started"] != 0:
                raise NotImplementedError("native observation requires an isolated CPU Scheduler process")
        else:
            raise TypeError("unknown native Scheduler observation receipt")

    def request_queue_snapshot(self) -> dict:
        """Read native queue membership, independently of client concurrency."""
        self._require_cpu_observation_process()
        return self._control_plane.request_queue_snapshot()

    def released_kv_snapshot(self) -> dict:
        """Verify the isolated Scheduler has returned all request-owned KV blocks."""
        self._require_cpu_observation_process()
        return self._control_plane.released_kv_snapshot()

    def close(self) -> None:
        self._invalidate_v4_admission_credentials()
        try:
            if self._routed_mtp_stream is not None:
                self._control_plane.close(routed_mtp=(self._routed_mtp_stream, self._mtp_partitions))
            elif hasattr(self._control_plane, "close"):
                self._control_plane.close()
            if self._in_process_baseline_libraries is not None:
                from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import _verify_no_accelerator_access
                _verify_no_accelerator_access(self._in_process_baseline_libraries)
        finally:
            if self._in_process_model_directory is not None:
                self._in_process_model_directory.cleanup()

    def abort_observation(self) -> None:
        """Cancel an explicitly finite CPU observation with unfinished work."""
        if not isinstance(self._control_plane, _DataParallelControlPlane):
            self._require_cpu_observation_process()
        self._invalidate_v4_admission_credentials()
        self._control_plane.abort_observation()



def _dp_scheduler_configs(parent: VLLMSchedulerConfig, requests: RequestStream | None,
        nextn_requests: RequestStream | None = None):
    if nextn_requests is not None and not parent.uses_v4_nextn_dp:
        raise ValueError("a partitioned admission stream requires ordinary DP NextN")
    if parent.uses_v4_nextn_dp:
        if requests is not None:
            raise ValueError("a DP MTP admission stream requires the packed GLM-5.3 source")
        return _dp_replica_scheduler_configs(parent, nextn_requests)
    if not parent.uses_glm53_dp_mtp:
        if requests is not None:
            raise ValueError("a DP MTP admission stream requires the packed GLM-5.3 source")
        return _dp_replica_scheduler_configs(parent, None)
    if parent.vllm_model_runner == "v1":
        # Replica-local admission is checked against the original request
        # identities by bind_mtp_replicas. An idle rank owns no fake tokens.
        if (not isinstance(requests, RequestStream) or request_stream_sha256(requests) != parent.request_stream_sha256
                or parent.closed_loop_admission_contract_sha256 is not None
                and _closed_loop_admission_contract_sha256(requests) != parent.closed_loop_admission_contract_sha256):
            raise ValueError("DP MTP needs the original hash-bound request stream")
        return _dp_replica_scheduler_configs(parent, None)
    if (not isinstance(requests, RequestStream) or len(requests) < parent.data_parallel_size
            or request_stream_sha256(requests) != parent.request_stream_sha256
            or _closed_loop_admission_contract_sha256(requests) != parent.closed_loop_admission_contract_sha256
            or any(row.prompt_token_ids is None or row.output_tokens < 2 for row in requests)):
        raise ValueError("GLM-5.3 DP MTP requires its complete exact prompt stream and at least one request per replica")
    replicas = []
    for replica in range(parent.data_parallel_size):
        owned = RequestStream(requests.requests[replica::parent.data_parallel_size])
        identity = request_stream_sha256(owned)
        replicas.append(replace(parent, data_parallel_size=1, enable_expert_parallel=parent.tensor_parallel_size > 1,
            request_stream_sha256=identity,
            mtp_acceptance_assumption=replace(parent.mtp_acceptance_assumption, request_stream_sha256=identity),
            closed_loop_admission_contract_sha256=_closed_loop_admission_contract_sha256(owned)))
    return tuple(replicas)


def _merge_glm_dp_mtp_inputs(schedule, steps):
    """Repack native per-request draft spans for the aggregate V32 contract."""
    from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import V32PaddedMTPInputs, vllm_0_30_source_model_inputs
    frames = tuple(step.model_source_inputs for step in steps)
    if any(not isinstance(frame, V32PaddedMTPInputs) or frame.prompt_lengths is None for frame in frames):
        raise ValueError("GLM DP MTP requires each native replica's padded frame and prompt lengths")
    first = frames[0]
    depth = len(first.draft_input_token_ids)
    if depth != 5:
        raise ValueError("GLM-5.3 DP MTP requires exactly five native passes")
    requests, drafts = {}, {}
    for step, frame in zip(steps, frames, strict=True):
        rows = step.schedule.requests
        if (frame.request_ids != tuple(row.request_id for row in rows)
                or tuple(map(len, frame.draft_input_token_ids)) != (step.schedule.token_count, *((len(rows),) * (depth - 1)))
                or replace(first, request_ids=frame.request_ids, draft_input_token_ids=frame.draft_input_token_ids,
                    prompt_lengths=frame.prompt_lengths, discarded_rows=frame.discarded_rows) != frame):
            raise ValueError("GLM DP MTP replica frames disagree on source identity, pass extents or request owner")
        requests.update(zip(frame.request_ids, zip(frame.prompt_lengths, frame.discarded_rows, strict=True), strict=True))
        packed, _, _ = vllm_0_30_source_model_inputs(step.schedule, embedding_token_ids=None,
            prompt_lengths=frame.prompt_lengths, num_speculative_tokens=depth)
        cursor = 0
        for index, row in enumerate(packed.requests):
            end = cursor + row.scheduled_tokens
            drafts[row.request_id] = (frame.draft_input_token_ids[0][cursor:end],
                *(values[index:index + 1] for values in frame.draft_input_token_ids[1:]))
            cursor = end
    ids = tuple(row.request_id for row in schedule.requests)
    prompts, discarded = zip(*(requests[key] for key in ids), strict=True)
    packed, _, _ = vllm_0_30_source_model_inputs(schedule, embedding_token_ids=None,
        prompt_lengths=prompts, num_speculative_tokens=depth)
    merged = tuple(tuple(token for row in packed.requests for token in drafts[row.request_id][index])
        for index in range(depth))
    return replace(first, request_ids=ids, draft_input_token_ids=merged, discarded_rows=discarded, prompt_lengths=prompts)


class _DataParallelControlPlane:
    """One process-local coordinator over disjoint native DP cache managers.

    A group step is published only after every ready replica has submitted its
    actual schedule. Empty replicas contribute no request or fabricated token.
    Model execution may then synchronize their shared expert ranks explicitly.
    """
    def __init__(self, replicas, *, pool_name, source_scheduler_config=None,
            dp_mtp_requests=None, nextn_requests=None):
        if (not isinstance(replicas, tuple) or len(replicas) < 2
                or any(not isinstance(backend, VLLMBackend) or backend.data_parallel_size != 1 for backend in replicas)
                or len({id(backend) for backend in replicas}) != len(replicas)
                or not isinstance(pool_name, str) or not pool_name):
            raise ValueError("DP coordination requires distinct single-replica vLLM backends and one pool identity")
        first = replicas[0].config
        if first.scheduler_pipeline_depth != 1 or any(replace(backend.config, pool_name=first.pool_name, num_kv_blocks=first.num_kv_blocks) != first
                for backend in replicas):
            raise ValueError("synchronous DP Schedulers require matching per-replica limits and pipeline depth one")
        infos = tuple(backend.runtime_info for backend in replicas)
        if any(info["version"] != "0.30.0" or info["source_identity"] != infos[0]["source_identity"] for info in infos):
            raise ValueError("DP native Schedulers require the same explicit vLLM0.30 source")
        geometry = ("model_config_sha256", "effective_tensor_parallel_size", "effective_pipeline_parallel_size", "effective_expert_parallel")
        if any(tuple(info[key] for key in geometry) != tuple(infos[0][key] for key in geometry) for info in infos):
            raise ValueError("DP native Schedulers require the same model and local TP/PP/cache geometry")
        if source_scheduler_config is None and all("source_scheduler_config" in info for info in infos):
            source_scheduler_config = replace(VLLMSchedulerConfig(**infos[0]["source_scheduler_config"]),
                data_parallel_size=len(replicas))
        if source_scheduler_config is not None:
            if (not isinstance(source_scheduler_config, VLLMSchedulerConfig)
                    or source_scheduler_config.data_parallel_size != len(replicas)):
                raise ValueError("DP source config must cover the actual native replicas")
            replica_configs = _dp_scheduler_configs(source_scheduler_config, dp_mtp_requests, nextn_requests)
            if (any("source_scheduler_config" not in info or not config.matches_source_receipt(
                        info["source_scheduler_config"]) for config, info in zip(replica_configs, infos, strict=True))
                    or any(info["effective_sequence_parallel_moe"] is not False for info in infos)):
                raise ValueError("PCP DP source config disagrees with its actual Scheduler projections")
            if any("source_model_type" not in info or not isinstance(info["source_model_type"], str)
                    or not info["source_model_type"] or info["source_model_type"] != infos[0]["source_model_type"]
                    for info in infos):
                raise ValueError("DP source model family must be bound and agree across native replicas")
        self._source_scheduler_config = source_scheduler_config
        self._source_model_type = (None if source_scheduler_config is None else
            infos[0]["source_model_type"])
        self.replicas, self.pool_name = replicas, pool_name
        self.backend_config = replace(first, pool_name=pool_name, max_batched_tokens=first.max_batched_tokens * len(replicas),
            max_requests=first.max_requests * len(replicas), num_kv_blocks=min(backend.config.num_kv_blocks for backend in replicas))
        if (dp_mtp_requests is not None or nextn_requests is not None) and source_scheduler_config is None:
            raise ValueError("DP MTP admissions require an explicit source configuration")
        self._planned_admissions = (None if dp_mtp_requests is None else
            {row.request_id: (row, index % len(replicas)) for index, row in enumerate(dp_mtp_requests)})
        self._owners, self._admitted, self._next_replica = {}, set(), 0
        self._nextn_requests = None if nextn_requests is None else {
            request.request_id: (request, index % len(replicas))
            for index, request in enumerate(nextn_requests)}
        self._pending, self._step_index, self._closed = None, 0, False

    @property
    def uses_glm53_mtp(self):
        return self._planned_admissions is not None

    @property
    def scheduler_config(self):
        if self._source_scheduler_config is None:
            raise NotImplementedError("DP Scheduler settings require a declared shared source configuration")
        return self._source_scheduler_config

    @property
    def runtime_info(self):
        infos = tuple(backend.runtime_info for backend in self.replicas)
        result = {"version": "0.30.0", "source_identity": infos[0]["source_identity"],
            "model_config_sha256": infos[0]["model_config_sha256"],
            "platform": "coordinated real CPU Schedulers; no GPU model workers",
            "data_parallel_size": len(self.replicas), "replicas": infos,
            "num_kv_blocks_semantics": "minimum_per_replica; each native Scheduler retains its actual independent capacity",
            "request_data_parallel_ranks": dict(self._owners),
            "supported_layouts_by_rank": tuple(layout for info in infos for layout in info["supported_layouts_by_rank"]),
            "model_feedback_source": "explicit request transcripts or synthetic length-only feedback from each native replica",
            "control_plane_scope": "per-DP native Scheduler and KV managers; model TP/EP/SP collectives belong to source forward",
            "normal_capacity_accepted": False, "runtime_acceptance": False,
            "gpu_worker_processes_started": 0, "weights_loaded": False, "model_executed": False}
        if self._source_scheduler_config is not None:
            import hashlib
            import json
            original = asdict(self._source_scheduler_config)
            digest = hashlib.sha256(json.dumps(original, sort_keys=True, separators=(",", ":"),
                allow_nan=False).encode("utf-8")).hexdigest()
            width = (self._source_scheduler_config.tensor_parallel_size * self._source_scheduler_config.context_parallel_size
                * self._source_scheduler_config.pipeline_parallel_size)
            moe_sp = (self._source_scheduler_config.enable_expert_parallel
                and self._source_scheduler_config.tensor_parallel_size > 1
                and (self._source_model_type not in ("deepseek_v4", "kimi_linear") or self._source_scheduler_config.pipeline_parallel_size == 1))
            result.update(source_scheduler_config=original, source_scheduler_config_sha256=digest,
                source_context_parallel_size=self._source_scheduler_config.context_parallel_size,
                effective_context_parallel_size=1,
                source_expert_parallel_size=(self._source_scheduler_config.tensor_parallel_size
                    * self._source_scheduler_config.context_parallel_size * self._source_scheduler_config.data_parallel_size
                    if self._source_scheduler_config.enable_expert_parallel else 1),
                source_sequence_parallel_size=(self._source_scheduler_config.tensor_parallel_size if moe_sp else 1),
                source_model_sequence_parallel=(self._source_scheduler_config.pipeline_parallel_size == 1
                    and moe_sp and self._source_model_type in ("glm_moe_dsa", "deepseek_v3", "deepseek_v4", "kimi_k2", "kimi_linear")),
                source_moe_sequence_parallel=moe_sp,
                effective_sequence_parallel_moe=infos[0]["effective_sequence_parallel_moe"],
                effective_expert_parallel=infos[0]["effective_expert_parallel"],
                effective_expert_parallel_size_per_data_parallel_rank=(self._source_scheduler_config.tensor_parallel_size
                    if infos[0]["effective_expert_parallel"] else 1),
                native_allocation_scope=("per_dp_genuine_cp1_receipts; physical_pcp_replicas_are_source_projection"
                    if self._source_scheduler_config.context_parallel_size > 1 else "per_dp_genuine_cp1_receipts; no_context_replication"),
                native_allocations_by_data_parallel_rank=tuple(info["native_allocation"] for info in infos),
                physical_cache_replicas=tuple({**record, "data_parallel_rank": dp,
                    "physical_local_rank": dp * width + record["physical_local_rank"]}
                    for dp, info in enumerate(infos) for record in info["physical_cache_replicas"]))
            if (self._source_scheduler_config.enable_expert_parallel and self._source_scheduler_config.tensor_parallel_size == 1
                    and self._source_scheduler_config.context_parallel_size > 1):
                result["source_expert_exchange_scope"] = (
                    "analytical_global_expert_dependency_projection; native_modular_provider_not_accepted")
        return result

    def _select_replica(self, request_id):
        if request_id not in self._owners:
            if self._planned_admissions is not None:
                self._owners[request_id] = self._planned_admissions[request_id][1]
            elif self._nextn_requests is not None:
                self._owners[request_id] = self._nextn_requests[request_id][1]
            else:
                self._owners[request_id] = self._next_replica
                self._next_replica = (self._next_replica + 1) % len(self.replicas)
        return self._owners[request_id]

    def request_data_parallel_rank(self, request_id):
        if request_id not in self._owners:
            raise ValueError("request has no selected DP replica")
        return self._owners[request_id]

    def add_request(self, request):
        self.add_requests((request,))

    def add_requests(self, requests):
        if (not isinstance(requests, tuple) or any(not isinstance(request, RequestSpec) for request in requests)
                or len({request.request_id for request in requests}) != len(requests)
                or self._admitted.intersection(request.request_id for request in requests)):
            raise ValueError("DP admission requires distinct fresh request identities")
        if self._planned_admissions is not None:
            for request in requests:
                if request.request_id not in self._planned_admissions:
                    raise ValueError("GLM DP MTP request is absent from its declared admission stream")
                expected, _ = self._planned_admissions[request.request_id]
                if replace(request, arrival_time_s=expected.arrival_time_s) != expected:
                    raise ValueError("GLM DP MTP request changed its declared token inputs or contract")
        if self._nextn_requests is not None:
            for request in requests:
                if request.request_id not in self._nextn_requests:
                    raise ValueError("DP NextN admission is absent from the declared request stream")
                expected, _ = self._nextn_requests[request.request_id]
                if replace(request, arrival_time_s=expected.arrival_time_s) != expected:
                    raise ValueError("DP NextN admitted token inputs or request contract differ from their declared owner")
        selected = tuple(self._select_replica(request.request_id) for request in requests)
        for index, backend in enumerate(self.replicas):
            batch = tuple(request for request, owner in zip(requests, selected, strict=True) if owner == index)
            if batch:
                backend.add_requests(batch)
        self._admitted.update(request.request_id for request in requests)

    def retain_pd_kv(self, request_id):
        return self.replicas[self.request_data_parallel_rank(request_id)].retain_pd_kv(request_id)

    def release_pd_kv(self, request_id):
        return self.replicas[self.request_data_parallel_rank(request_id)].release_pd_kv(request_id)

    def reserve_pd_destination(self, request):
        blocks = self.try_reserve_pd_destination(request)
        if blocks is None:
            raise ValueError("insufficient destination KV capacity for PD handoff")
        return blocks

    def try_reserve_pd_destination(self, request):
        # An unsuccessful attempt cannot claim an owner or advance the
        # round-robin cursor. A later retry may find another replica free.
        rid = request.request_id
        if rid in self._owners:
            raise ValueError("duplicate DP destination reservation")
        if self._planned_admissions is not None or self._nextn_requests is not None:
            plan = self._planned_admissions if self._planned_admissions is not None else self._nextn_requests
            candidates = (plan[rid][1],)
        else:
            candidates = tuple((self._next_replica + i) % len(self.replicas) for i in range(len(self.replicas)))
        for index in candidates:
            blocks = self.replicas[index].try_reserve_pd_destination(request)
            if blocks is not None:
                self._owners[rid] = index
                self._next_replica = (index + 1) % len(self.replicas)
                return blocks
        return None

    def pd_destination_prefix(self, request_id):
        return self.replicas[self.request_data_parallel_rank(request_id)].pd_destination_prefix(request_id)

    def plan_step(self, virtual_time_s):
        if self._pending is not None:
            raise RuntimeError("synchronous DP step must complete before planning another")
        parts = tuple((index, step) for index, backend in enumerate(self.replicas)
            if (step := backend.plan_step(virtual_time_s)) is not None)
        if not parts:
            return None
        steps = tuple(step for _, step in parts)
        layouts = tuple(step.schedule.attention_kv_layout for step in steps)
        if len(set(layouts)) != 1:
            raise ValueError("DP native Scheduler attention layout must agree across active replicas")
        mtp = (self._source_scheduler_config is not None
            and (self._source_model_type == "glm_moe_dsa" and self._source_scheduler_config.mtp_num_speculative_tokens == 2
                or self._source_model_type == "deepseek_v4" and self._source_scheduler_config.speculative_method == "dspark"
                    and self._source_scheduler_config.mtp_num_speculative_tokens == 5)
            and self._source_scheduler_config.context_parallel_size == 1
            and self._source_scheduler_config.mtp_acceptance_policy == "fixed_count")
        k3 = (self._source_scheduler_config is not None and self._source_model_type == "kimi_linear"
            and self._source_scheduler_config.mtp_num_speculative_tokens == 0)
        dspark = self._source_scheduler_config is not None and self._source_scheduler_config.speculative_method == "dspark"
        nextn = self._source_scheduler_config is not None and self._source_scheduler_config.uses_v4_nextn_dp
        if k3:
            from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import K3SourceInputs, K3DataParallelSourceInputs
            if any(not isinstance(step.model_source_inputs, K3SourceInputs) for step in steps):
                raise ValueError("coordinated K3 requires each active Scheduler's actual typed hybrid state")
        if dspark:
            from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import DSparkSourceInputs
            if any(not isinstance(step.model_source_inputs, DSparkSourceInputs) or len(step.model_source_inputs.replicas) != 1
                    for step in steps):
                raise ValueError("DSpark DP requires each actual Scheduler's source frame")
        glm53_mtp = self._planned_admissions is not None
        if (not (k3 or dspark or glm53_mtp or nextn) and any(step.model_source_inputs is not None for step in steps)
                or len({step.embedding_token_source for step in steps}) != 1
                or not (mtp or glm53_mtp or nextn) and any(request.mtp_proposer_mode != "disabled" for step in steps for request in step.schedule.requests)):
            raise NotImplementedError("DP coordination requires ordinary eager or explicit BF16 whole-shard TP GLM MTP Scheduler steps")
        sources = tuple(step.embedding_token_ids is not None for step in steps)
        if len(set(sources)) != 1:
            raise ValueError("DP step token transcript availability must agree across active replicas")
        if (k3 or glm53_mtp) and not sources[0]:
            raise ValueError("coordinated source frames require actual or explicitly synthetic Scheduler token IDs")
        if k3:
            states = {owner: step.model_source_inputs for owner, step in parts}
            capacities=tuple(backend.runtime_info['k3_source_capacities'] for backend in self.replicas)
            source_state = K3DataParallelSourceInputs(tuple(states[owner] if owner in states else None
                for owner in range(len(self.replicas))),tuple(value[0] for value in capacities),tuple(value[1] for value in capacities))
        elif dspark:
            draft = steps[0].model_source_inputs.draft_model
            if any(step.model_source_inputs.draft_model.config_sha256 != draft.config_sha256 for step in steps):
                raise ValueError("DSpark DP draft identities disagree across physical replicas")
            states = {owner: step.model_source_inputs.replicas[0] for owner, step in parts}
            idle={}
            for owner,backend in enumerate(self.replicas):
                if owner not in states:
                    idle[owner]=backend._idle_dspark_source_inputs(draft)
            source_state = DSparkSourceInputs(draft, tuple(states[owner] if owner in states else idle[owner]
                for owner in range(len(self.replicas))))
        elif nextn:
            from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import V4NextNDPInputs
            frames = [None] * len(self.replicas)
            for owner, step in parts:
                frames[owner] = step.model_source_inputs
            source_state = V4NextNDPInputs(tuple(frames))
        else:
            source_state = None
        separator = ":" if nextn else "-"
        schedule = ScheduleStep(f"{self.pool_name}:dp-step{separator}{self._step_index}", self.pool_name,
            tuple(replace(request, data_parallel_rank=index) for index, step in parts for request in step.schedule.requests),
            finished_request_ids=tuple(value for step in steps for value in step.schedule.finished_request_ids),
            preempted_request_ids=tuple(value for step in steps for value in step.schedule.preempted_request_ids),
            attention_kv_layout=layouts[0])
        if glm53_mtp:
            source_state = _merge_glm_dp_mtp_inputs(schedule, steps)
        aggregate = BackendStep(schedule,
            kv_cache_events=tuple(event for step in steps for event in step.kv_cache_events),
            generated_tokens={request_id: tokens for step in steps for request_id, tokens in step.generated_tokens.items()},
            scheduler_plan_cpu_s=sum(step.scheduler_plan_cpu_s for step in steps),
            engine_submit_host_s=sum(step.engine_submit_host_s for step in steps),
            engine_wake_host_s=sum(step.engine_wake_host_s for step in steps),
            embedding_token_ids=tuple(token for step in steps for token in step.embedding_token_ids) if sources[0] else None,
            embedding_token_source=steps[0].embedding_token_source, model_source_inputs=source_state)
        self._pending = aggregate, parts
        self._step_index += 1
        return aggregate

    def complete_step(self, step, virtual_time_s, *, execute_model, execute_transfers, sample_tokens):
        if any(type(flag) is not bool for flag in (execute_model, execute_transfers, sample_tokens)):
            raise TypeError("DP completion execution flags must be explicit booleans")
        if execute_model or execute_transfers or sample_tokens:
            raise NotImplementedError("DP coordinator only drives native CPU Scheduler feedback")
        if self._pending is None or self._pending[0] is not step:
            raise ValueError("DP completion requires the exact current group step")
        services = tuple(self.replicas[index].complete_step(local, virtual_time_s) for index, local in self._pending[1])
        self._pending = None
        return sum(services)

    def scheduler_update_cpu_s(self, step, timing_mode):
        # complete_step charges the local updates, including uneven replica sizes.
        if self._pending is None or self._pending[0] is not step:
            raise ValueError("DP update timing requires the exact current group step")
        return sum(self.replicas[index].scheduler_update_cpu_s(local, timing_mode)
                   for index, local in self._pending[1])

    def has_work(self):
        return self._pending is not None or any(backend.has_work() for backend in self.replicas)

    def abort_observation(self):
        self._close_replicas(abort=True)

    def close(self):
        self._close_replicas(abort=False)

    def _close_replicas(self, *, abort):
        if self._closed:
            return
        self._closed = True
        errors = []
        for backend in self.replicas:
            try:
                if abort:
                    backend.abort_observation()
                else:
                    backend.close()
            except Exception as error:
                errors.append(error)
        pending = self._pending is not None
        self._pending = None
        if errors:
            raise errors[0]
        if not abort and pending:
            raise RuntimeError("cannot close DP Schedulers with a pending group step")
        if (not abort and self._planned_admissions is not None
                and self._admitted != self._planned_admissions.keys()):
            raise RuntimeError("GLM DP MTP closed before admitting its declared request stream")
        if not abort and self._nextn_requests is not None and self._admitted != self._nextn_requests.keys():
            raise RuntimeError("DP NextN closed before admitting the declared request stream")

_EMPTY_NATIVE_PREEMPTION_PROGRESS = object()
# Only the checked, unallocated queue suffix issues these immutable values.
# The two sides of schedule() establish their evidence independently.
_WAITING_PROGRESS = (0, (), 0)
_UNALLOCATED_GROUP = ((),)
_REMEMBER_PAGES = NativeBlockObserver.remember
_REMEMBER_CODE = _REMEMBER_PAGES.__code__
_CHECK_INTEGER = _vllm_integer
_CHECK_INTEGER_CODE = _vllm_integer.__code__
# On plain Python records with 1 to 256 page slots the extra class and
# binding checks amortize at about 16 rows. This only selects a CPU walk.
_MIN_CHECKED_PAGE_ROWS = 16


def _glm_mtp_first_pass_input_ids(schedule, embedding_ids, *, depth,
                                dummy_token_id, drafter_executes,
                                next_token_ids_by_request, prompt_lengths):
    """Emit the first draft frame in the target's source-declared packed order."""
    from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import vllm_0_30_source_model_inputs
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_sampling import _mtp_retained_last_rows
    packed, packed_ids, _ = vllm_0_30_source_model_inputs(
        schedule, embedding_token_ids=embedding_ids,
        prompt_lengths=prompt_lengths,
        num_speculative_tokens=depth)
    if not drafter_executes:
        return packed_ids
    first = list(packed_ids[1:]) + [dummy_token_id]
    if (set(next_token_ids_by_request) != {row.request_id for row in packed.requests}
            or any(type(token) is not int or token < 0 for token in next_token_ids_by_request.values())):
        raise ValueError("GLM padded first frame requires every actual sampled or backup next token")
    for row, index in zip(packed.requests, _mtp_retained_last_rows(packed.requests), strict=True):
        first[index] = next_token_ids_by_request[row.request_id]
    return tuple(first)

def _v4_mtp_first_pass_input_ids(
        schedule, embedding_ids, *, depth, dummy_token_id, drafter_executes,
        discarded_last_known_token_ids=None):
    """Emit the first draft frame in the target's source-declared packed order."""
    from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import vllm_0_30_source_model_inputs
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_sampling import _mtp_retained_last_rows
    packed, packed_ids, _ = vllm_0_30_source_model_inputs(
        schedule, embedding_token_ids=embedding_ids, prompt_lengths=None,
        num_speculative_tokens=depth)
    if not drafter_executes:
        return packed_ids
    first = list(packed_ids[1:]) + [dummy_token_id]
    if discarded_last_known_token_ids is None:
        replacement_by_id = {
            request.request_id: dummy_token_id for request in schedule.requests}
    else:
        if (type(discarded_last_known_token_ids) is not tuple
                or len(discarded_last_known_token_ids) != len(schedule.requests)
                or any(token is not None and (
                    type(token) is not int or token < 0)
                    for token in discarded_last_known_token_ids)):
            raise ValueError(
                "MTP discarded anchors must be an optional token per request")
        replacement_by_id = dict(zip(
            (request.request_id for request in schedule.requests),
            (dummy_token_id if token is None else token
                for token in discarded_last_known_token_ids), strict=True))
    for request, index in zip(
            packed.requests, _mtp_retained_last_rows(packed.requests),
            strict=True):
        first[index] = replacement_by_id[request.request_id]
    return tuple(first)


def _simple_cpu_page_positions(gpu_ids, request_blocks):
    """Index just the pages in one native transfer, in request order."""
    positions = {page: [] for page in gpu_ids}
    for request_id, groups in request_blocks:
        for group_index, group in enumerate(groups):
            for index, page in enumerate(group):
                if page in positions:
                    positions[page].append((request_id, group_index, index))
    return positions


class _NativeVLLMControlPlane:
    _request_status_type = None
    _native_request_type = None
    _read_native_tokens = None
    # Only 0.30 publishes a shared immutable empty allocation.
    _empty_kv_blocks = None
    _checked_empty_groups = None
    _match_live_pages = None
    _bind_native_group = None

    def __init__(self, config: BackendConfig, scheduler_config: VLLMSchedulerConfig,
                 *, prepared_scheduler: Any = None,
                 prepared_kv_geometry: tuple[tuple[int, int], ...] | None = None,
                 prepared_model: Any = None, prepared_k3_cache_groups: Any = None,
                 hbframe_state: VLLMHBFrameState | None = None) -> None:
        self._hbframe_state = hbframe_state
        self.config = config
        self.scheduler_config = scheduler_config
        self.scheduler_host_profile = scheduler_config.scheduler_host_profile
        self.engine_core_host_round_profile = (
            scheduler_config.engine_core_host_round_profile)
        self._scheduler_host_uncovered_reported: set[str] = set()
        if prepared_scheduler is None:
            self.scheduler, self.vllm_config, dsv4_capacity_context = (
                _construct_native_scheduler(config, scheduler_config))
        else:
            if scheduler_config.scheduler_version != "0.30.0":
                raise ValueError("prepared Scheduler requires explicit 0.30 bridge")
            self.scheduler = prepared_scheduler
            self.vllm_config = prepared_scheduler.vllm_config
            dsv4_capacity_context = None
        from vllm.v1.request import RequestStatus

        if RequestStatus.__bases__ == (IntEnum,):
            self._request_status_type = RequestStatus
        if scheduler_config.async_scheduling and scheduler_config.prefix_cache_mode == "token_ids":
            from vllm.v1.utils import ConstantList

            self._read_native_tokens = _native_token_reader(ConstantList)
        if self.vllm_config.cache_config.enable_prefix_caching:
            from vllm.v1.core.kv_cache_utils import init_none_hash
            if scheduler_config.scheduler_version == "0.30.0":
                from vllm.utils.hashing import get_hash_fn_by_name
            elif scheduler_config.scheduler_version == "0.11.0":
                from vllm.utils import get_hash_fn_by_name
            else:
                raise ValueError("unsupported vLLM prefix hash API version")
            init_none_hash(get_hash_fn_by_name(self.vllm_config.cache_config.prefix_caching_hash_algo))
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            MLAAttentionSpec,
        )
        kv_groups = self.scheduler.kv_cache_config.kv_cache_groups
        self._prepared_v4 = (prepared_model is not None
            and prepared_model.model_type in ("deepseek_v4", "deepseek_v41"))
        self._prepared_k3 = prepared_model is not None and prepared_model.kimi_k3_semantics is not None
        self._k3_committed = {}
        self._ngram_drafts = {}
        if scheduler_config.speculative_method == "eagle3":
            # LLMBaseProposer.input_ids is initialized once, including cells
            # that a later rejected, padded verification may leave untouched.
            self._eagle_input_ids = [0] * config.max_batched_tokens
        self._k3_kda_group_by_layer = {}
        self._k3_mla_group = None
        self._k3_mla_stride = None
        if self._prepared_k3:
            from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_kimi_k3_parallel_model_scope
            if not is_kimi_k3_parallel_model_scope(prepared_model, scheduler_config.tensor_parallel_size,
                    scheduler_config.pipeline_parallel_size, expert_parallel=scheduler_config.enable_expert_parallel):
                raise NotImplementedError("ordinary K3 Scheduler source requires whole TP/stage-local EP and nonempty PP")
            if prepared_k3_cache_groups is None:
                raise ValueError("K3 requires the native worker cache groups for all pipeline stages")
            self._k3_kda_group_by_layer, self._k3_mla_group = prepared_k3_cache_groups
            self._k3_layer_count = prepared_model.num_hidden_layers
            self.attention_kv_layout = "mla"
        if self._prepared_k3:
            self._dsv4_groups = None
            self._dsv4_model = None
        elif dsv4_capacity_context is not None:
            # DeepSeek-V4 runs one Scheduler group per cache lifecycle class
            # (review-06 R1); the attention layout remains the MLA-style
            # compressed contract.
            self._dsv4_groups, self._dsv4_model = dsv4_capacity_context
            self.attention_kv_layout = "mla"
            if len(kv_groups) != len(self._dsv4_groups):
                raise RuntimeError(
                    "DeepSeek-V4 Scheduler group count disagrees with the "
                    f"ModelConfig cache groups: scheduler={len(kv_groups)}, "
                    f"model={len(self._dsv4_groups)}")
        elif self._prepared_v4:
            self._dsv4_groups = None
            self._dsv4_model = prepared_model
            self.attention_kv_layout = "mla"
        else:
            self._dsv4_groups = None
            self._dsv4_model = None
            if len(kv_groups) != 1:
                raise NotImplementedError(
                    "the normalized vLLM bridge requires one KV cache group")
            kv_spec = kv_groups[0].kv_cache_spec
            if isinstance(kv_spec, MLAAttentionSpec):
                self.attention_kv_layout = "mla"
            elif type(kv_spec) is FullAttentionSpec:
                self.attention_kv_layout = "paged_varlen"
            else:
                raise NotImplementedError(
                    "the normalized vLLM bridge does not support KV spec "
                    f"{type(kv_spec).__name__}")
        if scheduler_config.scheduler_version == "0.30.0":
            if prepared_kv_geometry is None or len(prepared_kv_geometry) != len(kv_groups):
                raise ValueError("0.30 bridge requires complete worker cache traffic geometry")
            self._kv_group_geometry = prepared_kv_geometry
            if len(kv_groups) == 1:
                from vllm.v1.core import kv_cache_coordinator, kv_cache_manager
                from vllm.v1.core.kv_cache_utils import KVCacheBlock
                from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
                from vllm.v1.request import Request

                self._native_request_type = Request
                self._empty_kv_blocks = self.scheduler.kv_cache_manager.empty_kv_cache_blocks
                self._match_live_pages = _native_page_matcher(kv_cache_manager.KVCacheBlocks, KVCacheBlock)
                self._bind_native_group = _native_group_reader(
                    kv_cache_manager, kv_cache_coordinator, FullAttentionManager, KVCacheBlock)
            from vllm.v1.kv_cache_interface import MambaSpec, SlidingWindowMLASpec, UniformTypeKVCacheSpecs
            sliding = []
            for group in kv_groups:
                spec = group.kv_cache_spec
                members = tuple(spec.kv_cache_specs.values()) if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
                flags = {isinstance(member, SlidingWindowMLASpec) or (
                    self._prepared_k3 and scheduler_config.enable_prefix_caching
                    and isinstance(member, MambaSpec)) for member in members}
                if len(flags) != 1:
                    raise ValueError("0.30 cache group mixes full and sliding lifecycles")
                sliding.append(next(iter(flags)))
            self._sliding_cache_groups = tuple(sliding)
        else:
            self._kv_group_geometry = tuple(
                (group.kv_cache_spec.block_size,
                 group.kv_cache_spec.page_size_bytes)
                for group in kv_groups)
            if self._dsv4_groups is None:
                # A uniform Scheduler group shares block IDs across layers;
                # its spec page is per layer (or already aggregate for DSA).
                # Capacity events charge the actual worker tensor rows once.
                native_cache = self.scheduler.kv_cache_config
                row_bytes, remainder = divmod(sum(tensor.size for tensor in native_cache.kv_cache_tensors),
                    native_cache.num_blocks)
                if remainder or row_bytes <= 0:
                    raise ValueError("0.11 worker KV tensors must contain whole positive cache rows")
                group, = kv_groups
                self._kv_group_geometry = ((group.kv_cache_spec.block_size, row_bytes),)
            self._sliding_cache_groups = (tuple(group.lifecycle == "sliding_window" for group in self._dsv4_groups)
                if self._dsv4_groups is not None else (False,) * len(kv_groups))
        self._requests: dict[str, RequestSpec] = {}
        self._deferred_requests: deque[RequestSpec] = deque()
        self._first_schedule: set[str] = set()
        # EngineCore queues scheduled futures in FIFO completion order.  The
        # simulator mirrors that control-plane queue so a pipeline-depth
        # scheduler can submit a later step before output processing releases
        # the earliest slot.
        self._pending: deque[tuple[BackendStep, Any]] = deque()
        self._pd_retained_blocks = {}
        self._pd_reserved_requests = {}
        self._initial_kv_entries = {}
        self._initial_kv_pins = {}
        self._v4_pd_pending_imports = {}
        self._v4_pd_tail_pending = {}
        # Empty native preemption decisions have no executor work. Preserve
        # their actual releases until the next model step, before allocations.
        self._empty_preemption_releases: list[KVCacheEvent] = []
        self._empty_preemption_ids: tuple[str, ...] = ()
        self._unpublished_empty_preemptions: list[str] = []
        self._step_index = 0
        self._dspark_request_rows = _VLLM030RequestRows.empty(self.config.max_requests)
        self._accepted_request_ids: set[str] = set()
        self._computed_high_watermark: dict[str, int] = {}
        self._trace_prefix_hit_tokens: dict[str, int] = {}
        self._scheduler_prefix_hit_tokens: dict[str, int] = {}
        self._prefix_replay_active: dict[str, bool] = {}
        self._accepted_requests: list[RequestSpec] = []
        self._nohit_marker_by_id: dict[str, int] = {}
        self._mtp_request_scope_validated = False
        self._service_measurement_samples: dict[str, list[int]] | None = None
        self._modeled_simple_cpu_offload_enabled = False
        self._simple_cpu_cpu_owner: dict[int, tuple[str, int, int]] = {}
        self._simple_cpu_finished_sources: dict[int, tuple[tuple[str, int, int], ...]] = {}
        self._simple_cpu_completed_releases: list[KVCacheEvent] = []
        self._pending_kv_transfers = {}
        self._prefix_admission = None
        self._kv_observer = None
        self._scheduled_block_checks = {}
        self._checked_block_ids = {} if len(self._kv_group_geometry) == 1 else None
        self._async_transcripts: dict[str, _AsyncTranscript] = {}
        self._pd_prefixes = {}
        self._pd_draft_pending = set()
        self._draft_validity = None
        if (prepared_model is not None and scheduler_config.emit_glm_mtp_source_inputs
                and (config.role == "colocated" and scheduler_config.prefix_cache_mode == "token_ids"
                     or config.role in ("prefill", "decode") and scheduler_config.supports_glm_pd_draft_kv(
                         prepared_model, destination=config.role == "decode"))):
            self._enable_block_observer()
            self._draft_validity = self._kv_observer.draft
        self._zero_draft_rows: set[str] = set()
        self._pd_load_submission = set()
        self._pd_load_pending = set()
        if (scheduler_config.scheduler_version == "0.30.0"
                and self._dsv4_model is not None
                and self._prepared_v4
                and scheduler_config.prefix_cache_mode == "token_ids"
                and scheduler_config.enable_prefix_caching):
            self._install_v4_native_allocation_observer()

    def _install_v4_native_allocation_observer(self):
        """Witness successful real allocations without changing their decisions.

        Native block objects/IDs are recycled and provide no generation field.
        These counters describe observed native allocation events, never a
        native version or proof that any model/cache write was executed.
        """
        if "_v4_native_allocation_generations" in vars(self):
            raise ValueError("V4 native allocation observer cannot be installed twice")
        if self.scheduler.requests:
            raise ValueError("V4 allocation observation must precede native requests")
        pool = self.scheduler.kv_cache_manager.block_pool
        actual_allocate = pool.get_new_blocks
        self._v4_native_allocation_generations = {}
        self._v4_received_hashes = {}

        def observed_allocate(num_blocks):
            blocks = actual_allocate(num_blocks)
            for block in blocks:
                if block.is_null:
                    raise RuntimeError("native allocation returned its protected null block")
                block_id = block.block_id
                if block_id in self._v4_received_hashes:
                    del self._v4_received_hashes[block_id]
                self._v4_native_allocation_generations[block_id] = (
                    self._v4_native_allocation_generations[block_id] + 1
                    if block_id in self._v4_native_allocation_generations else 1)
            return blocks

        pool.get_new_blocks = observed_allocate

    def _v4_group_facts(self, index, group, native_manager, blocks):
        layers = tuple(group.layer_names)
        if self.scheduler_config.pipeline_parallel_size > 1:
            # The scheduler retained worker 0 as its representative. Group
            # IDs are global, but each PP stage contributes its own layers.
            tp = self.scheduler_config.tensor_parallel_size
            groups = tuple(worker.kv_cache_groups[index] for worker in self._v4_native_worker_cache_configs[::tp])
            layers = tuple(name for owner in groups for name in owner.layer_names)
            if (not layers or len(layers) != len(set(layers))
                    or any(owner.kv_cache_spec.block_size != native_manager.block_size
                           or owner.is_eagle_group != group.is_eagle_group for owner in groups)):
                raise ValueError("V4 PP stage groups must cover distinct layers at a common page size")
        return V4NativePrefixGroupFacts(
            group_index=index, layer_names=layers,
            block_size_tokens=native_manager.block_size,
            is_eagle_group=group.is_eagle_group,
            block_ids=tuple(block.block_id for block in blocks),
            null_mask=tuple(block.is_null for block in blocks),
            block_hash_hex=tuple(None if block.block_hash is None
                else bytes(block.block_hash).hex() for block in blocks),
            block_hash_num_tokens=tuple(block.block_hash_num_tokens for block in blocks),
            ref_counts=tuple(block.ref_cnt for block in blocks))

    def snapshot_v4_native_cache(self, request_id, token_start, token_end):
        """Return (logical first page, existing group facts, observed generations).

        Only the requested physical range is read, including any nulls there.
        A million-token request does not cause per-step scans of its discarded
        sliding history. Unhashed pages require the observed allocation event;
        IDs/refcounts alone cannot identify their lifetime across recycling.
        """
        if "_v4_native_allocation_generations" not in vars(self):
            raise ValueError("V4 native cache snapshot requires its original allocation observer")
        if (type(request_id) is not str or not request_id
                or type(token_start) is not int or type(token_end) is not int
                or not 0 <= token_start < token_end <= self.scheduler_config.max_model_len):
            raise ValueError("V4 native cache snapshot requires an actual request and valid logical range")
        manager = self.scheduler.kv_cache_manager
        result = []
        for index, (group, native) in enumerate(zip(manager.kv_cache_config.kv_cache_groups,
                manager.coordinator.single_type_managers, strict=True)):
            if request_id not in native.req_to_blocks:
                raise ValueError("V4 native snapshot has no actual owned request cache")
            owned = native.req_to_blocks[request_id]
            circular = ("kv_cache_spec" in vars(group)
                and type(group.kv_cache_spec).__name__ == "CircularBufferSpec")
            first = 0 if circular else token_start // native.block_size
            end = len(owned) if circular else (token_end + native.block_size - 1) // native.block_size
            if end > len(owned):
                raise ValueError(
                    f"V4 native snapshot range exceeds actually allocated pages: group={index}, "
                    f"block_size={native.block_size}, required={end}, owned={len(owned)}")
            blocks = owned[first:end]
            generations = []
            for block in blocks:
                if block.is_null:
                    generations.append(0)
                elif block.block_id not in self._v4_native_allocation_generations:
                    raise RuntimeError("V4 owned native page predates allocation observation")
                else:
                    generations.append(self._v4_native_allocation_generations[block.block_id])
            result.append((first, self._v4_group_facts(index, group, native, blocks), tuple(generations)))
        return tuple(result)

    def scheduled_v4_prefix(self, step_id, request_id):
        if not self._modeled_simple_cpu_offload_enabled or not self._prepared_v4:
            raise ValueError("scheduled V4 prefix requires the native SimpleCPU bridge")
        batch = [row for step, _ in self._pending if step.schedule.step_id == step_id
                 for row in step.schedule.requests]
        rows = [row for row in batch if row.request_id == request_id]
        if len(rows) != 1 or not rows[0].content_prefix_hit_tokens or (
                rows[0].computed_tokens != rows[0].content_prefix_hit_tokens):
            raise ValueError("V4 prefix requires the pending native receiver's first model row")
        hit = rows[0].computed_tokens
        pages = self.snapshot_v4_native_cache(request_id, 0, hit)
        # vLLM may assign freshly hashed pages to another request in
        # this batch. There is no completed Forward producer for them yet.
        for writer in batch:
            if writer.request_id == request_id or writer.computed_tokens >= hit:
                continue
            blocks = self._block_ids(writer.request_id)
            for index, (_, group, _) in enumerate(pages):
                size = group.block_size_tokens
                start = writer.computed_tokens // size
                end = -(-(writer.computed_tokens + writer.scheduled_tokens) // size)
                writing = set(blocks[index][start:end])
                if any(page in writing and not null for page, null in zip(group.block_ids, group.null_mask, strict=True)):
                    raise NotImplementedError(
                        f"{request_id}: V4 prefix in group {index} requires unfinished writes by "
                        f"{writer.request_id} in the same batch")
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        groups, events = [], []
        request = self.scheduler.requests[request_id]
        for index, (_, group, generations) in enumerate(pages):
            spec = self.scheduler.kv_cache_manager.kv_cache_config.kv_cache_groups[index].kv_cache_spec
            if not spec.prefix_cacheable:
                # CircularBufferManager allocates a new scratch row, never
                # a hit. Leave it out of the producer proof exactly as the
                # native coordinator does for an HBM-only admission.
                if type(spec).__name__ != "CircularBufferSpec":
                    raise NotImplementedError("unknown V4 non-cacheable state")
                group = replace(group, block_ids=(), null_mask=(), block_hash_hex=(),
                                block_hash_num_tokens=(), ref_counts=())
                generations = ()
            else:
                # Sliding-window rows restored by the connector can be
                # unhashed on GPU. The completed CPU hit supplies their
                # actual lookup hash. Never install that hash in the GPU pool.
                hashes, lengths = list(group.block_hash_hex), list(group.block_hash_num_tokens)
                for logical, gpu in enumerate(group.block_ids):
                    if group.null_mask[logical]:
                        continue
                    end = (logical + 1) * group.block_size_tokens
                    unit = self.scheduler.hash_block_size
                    expected = make_block_hash_with_group_id(request.block_hashes[end // unit - 1], index)
                    if gpu in self._v4_received_hashes:
                        generation, digest, length = self._v4_received_hashes.pop(gpu)
                        if (generation != generations[logical] or digest != expected or length != end
                                or hashes[logical] not in (None, bytes(digest).hex())):
                            raise ValueError("V4 CPU hit disagrees with the admitted page or receiver hash")
                        hashes[logical], lengths[logical] = bytes(digest).hex(), length
                    if hashes[logical] != bytes(expected).hex() or group.ref_counts[logical] < 1:
                        raise ValueError("V4 receiver does not own the matched prefix content")
                group = replace(group, block_hash_hex=tuple(hashes), block_hash_num_tokens=tuple(lengths))
            groups.append(group)
            events.append(generations)
        return V4NativePrefixFacts(self.config.pool_name, request_id,
            self._requests[request_id].input_tokens, hit, None, hit, 0, False, tuple(groups)), tuple(events)

    def take_modeled_simple_cpu_releases(self) -> tuple[KVCacheEvent, ...]:
        if not self._modeled_simple_cpu_offload_enabled:
            raise ValueError("SimpleCPU releases require the modeled connector")
        # Only native completion/PD-release callbacks populate this queue.
        # An independent in-flight store may still pin other source pages.
        events = tuple(self._simple_cpu_completed_releases)
        self._simple_cpu_completed_releases.clear()
        return events

    def enable_modeled_simple_cpu_offload(self) -> None:
        if self.scheduler_config.simple_cpu_offload_bytes_per_rank is None:
            raise ValueError("modeled SimpleCPU offload requires the native connector")
        if self._modeled_simple_cpu_offload_enabled:
            raise ValueError("modeled SimpleCPU offload was already enabled")
        if self._requests or self._deferred_requests or self._pending:
            raise ValueError("modeled SimpleCPU offload must bind before requests")
        self._modeled_simple_cpu_offload_enabled = True

        if self.scheduler_config.simple_cpu_policy == "lazy" or len(self._kv_group_geometry) > 1:
            self._enable_block_observer()

    def _enable_block_observer(self):
        if self._kv_observer is None:
            self._kv_observer = NativeBlockObserver(self.scheduler, self._simple_cpu_cpu_owner,
                tuple(tokens for tokens, _ in self._kv_group_geometry))
            # The observer must independently prove ownership and positions.
            self._checked_block_ids = None

    def collect_native_kv_state(self):
        self._enable_block_observer()
        if not self._kv_observer.recording and self.scheduler_config.scheduler_version == "0.30.0":
            self._kv_observer._track_free_pages()
        return self._kv_observer.snapshot(self._pd_retained_blocks, self._pd_prefixes)

    def _retire_simple_cpu_finished_sources(self) -> None:
        manager = self.scheduler.connector.scheduler_manager
        if manager is None:
            raise RuntimeError("modeled SimpleCPU lost its Scheduler manager")
        pinned_gpu_ids = (manager._in_flight_store_gpu_blocks if not manager._lazy_mode else {
            bid for transfer in manager._store_event_to_blocks.values()
            for bid in transfer.gpu_block_ids})
        sources = self._simple_cpu_finished_sources
        held = self._pd_retained_blocks
        # Only the keys need a snapshot. A poll can delete pages, but each
        # page's owner tuple is immutable until we replace it below.
        for gpu_id in tuple(sources):
            # Native cached prefixes can be shared by several request owners.
            # A store pin protects the physical page; independent PD source
            # holds protect only their actual logical owner references.
            if gpu_id in pinned_gpu_ids:
                continue
            owners = sources[gpu_id]
            retained = []
            for request_id, start, group_index in owners:
                block_tokens, page_bytes = self._kv_group_geometry[group_index]
                if (request_id in held
                        and start // block_tokens < len(held[request_id])):
                    retained.append((request_id, start, group_index))
                    continue
                self._simple_cpu_completed_releases.append(KVCacheEvent(
                    request_id=request_id, action=KVCacheAction.RELEASE,
                    tier="hbm", token_start=start,
                    token_end=start + block_tokens, bytes=page_bytes,
                    group_index=group_index if len(self._kv_group_geometry) > 1 else None,
                    hbm_physical_page_ids=(self._native_hbm_page_id(group_index, gpu_id),)))
            if not retained:
                del sources[gpu_id]
            elif len(retained) != len(owners):
                sources[gpu_id] = tuple(retained)

    def _simple_cpu_store_events(
        self,
        native_output: Any,
        blocks_after_native: dict[str, tuple[tuple[int, ...], ...]],
    ) -> tuple[KVCacheEvent, ...]:
        from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

        meta = native_output.kv_connector_metadata
        if not isinstance(meta, SimpleCPUOffloadMetadata):
            raise TypeError("native SimpleCPU Scheduler returned unexpected metadata")
        if meta.load_event < 0 and (meta.load_gpu_blocks or meta.load_cpu_blocks):
            raise ValueError("SimpleCPU load blocks lack an event ID")
        if meta.store_event < 0:
            if meta.store_gpu_blocks or meta.store_cpu_blocks:
                raise ValueError("SimpleCPU store blocks lack an event ID")
            return ()
        if (not meta.store_gpu_blocks
                or len(meta.store_gpu_blocks) != len(meta.store_cpu_blocks)
                or len(set(meta.store_cpu_blocks)) != len(meta.store_cpu_blocks)):
            raise ValueError("native SimpleCPU store metadata has invalid block pairs")
        manager = self.scheduler.connector.scheduler_manager
        if manager is None:
            raise RuntimeError("native SimpleCPU store has no Scheduler manager")
        request_ids = (manager._store_event_to_reqs[meta.store_event]
            if meta.store_event in manager._store_event_to_reqs else ())
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("native eager store request provenance is ambiguous")
        positions = _simple_cpu_page_positions(meta.store_gpu_blocks, (
            (request_id, blocks_after_native[request_id])
            for request_id in request_ids if request_id in blocks_after_native))
        # Eager request IDs identify the connector's store cursors. After
        # a sliding-window page is recycled in this schedule, the pinned
        # GPU ID can already hold a different request's suffix. The observer
        # records the new allocations only later in _decision_outcomes.
        # _select_eager_blocks_to_store checks the in-flight set before
        # adding a request's whole batch. Recycled IDs may occur twice in
        # that batch. The native worker copies each pair and completion
        # releases one GPU reference per destination.
        from collections import Counter
        counts = Counter(meta.store_gpu_blocks)
        verify = tuple(gpu for gpu, matches in positions.items() if counts[gpu] > 1
                       or (not matches and gpu not in self._simple_cpu_finished_sources
                           and self._kv_observer is not None and gpu not in self._kv_observer.gpu_owners))
        if verify:
            from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

            active = _simple_cpu_page_positions(verify, blocks_after_native.items())
            pool = self.scheduler.kv_cache_manager.block_pool
            pinned = manager._store_event_to_blocks[meta.store_event]
            if (tuple(pinned.gpu_block_ids) != tuple(meta.store_gpu_blocks)
                    or tuple(pinned.cpu_block_ids) != tuple(meta.store_cpu_blocks)):
                raise RuntimeError("SimpleCPU store event changed its native block pairs")
            for gpu, cpu in zip(meta.store_gpu_blocks, meta.store_cpu_blocks, strict=True):
                if counts[gpu] > 1:
                    target = manager.cpu_block_pool.blocks[cpu]
                    if (target.block_id != cpu or target.is_null or target.block_hash is not None
                            or target.ref_cnt != 1):
                        raise RuntimeError("SimpleCPU repeated store requires fresh exclusive Host destinations")
            for gpu, owners in active.items():
                page = pool.blocks[gpu]
                if (page.block_id != gpu or page.is_null or page.block_hash is None or page.ref_cnt < 1
                        or not manager._lazy_mode and gpu not in manager._in_flight_store_gpu_blocks):
                    raise RuntimeError("SimpleCPU selected a page without a live copy pin")
                if counts[gpu] > 1 and (manager._lazy_mode or not owners
                        or page.ref_cnt < len(owners) + counts[gpu]):
                    raise RuntimeError("SimpleCPU repeated store requires current owners and one pin per copy")
                for owner, group, logical in owners:
                    tokens, _ = self._kv_group_geometry[group]
                    end, partial = divmod((logical + 1) * tokens, self.scheduler.hash_block_size)
                    hashes = self.scheduler.requests[owner].block_hashes
                    if (partial or not end or end > len(hashes)
                            or make_block_hash_with_group_id(hashes[end - 1], group) != page.block_hash):
                        raise RuntimeError("SimpleCPU store page differs from its current native owner hash")
                positions[gpu] = owners
        host_releases = []
        events = []
        for gpu_id, cpu_id in zip(
                meta.store_gpu_blocks, meta.store_cpu_blocks, strict=True):
            if cpu_id in self._simple_cpu_cpu_owner:
                old_request_id, old_start, old_group = self._simple_cpu_cpu_owner.pop(cpu_id)
                old_block_tokens, old_page_bytes = self._kv_group_geometry[old_group]
                host_releases.append(KVCacheEvent(
                    request_id=old_request_id,
                    action=KVCacheAction.RELEASE,
                    tier="host",
                    token_start=old_start,
                    token_end=old_start + old_block_tokens,
                    bytes=old_page_bytes, group_index=old_group if len(self._kv_group_geometry) > 1 else None,
                    released_host_slot=cpu_id if len(self._kv_group_geometry) > 1 else None,
                ))
            matches = positions[gpu_id]
            if matches:
                if len({(group_index, index) for _, group_index, index in matches}) != 1:
                    raise NotImplementedError("shared native store page has inconsistent owner positions")
                # The native GPU slot proves content equivalence. Copy it
                # once from an actual owner; do not duplicate its physical DMA
                # merely because the computed prefix has several references.
                request_id, group_index, index = matches[0]
                block_tokens, page_bytes = self._kv_group_geometry[group_index]
                token_start = index * block_tokens
            elif gpu_id in self._simple_cpu_finished_sources:
                owners = self._simple_cpu_finished_sources[gpu_id]
                if len({owner[1:] for owner in owners}) != 1:
                    raise RuntimeError("finished native store page owners disagree on geometry")
                request_id, token_start, group_index = owners[0]
                block_tokens, page_bytes = self._kv_group_geometry[group_index]
                # Keep logical references through the actual worker event.
                # request_finished can run long before the DMA completes.
            elif self._kv_observer is not None and gpu_id in self._kv_observer.gpu_owners:
                # Sliding windows can drop the table entry before Eager
                # selects its hashed page. Lazy walks the free queue. Both
                # paths require the original allocation and a live pin.
                page = self.scheduler.kv_cache_manager.block_pool.blocks[gpu_id]
                if page.block_hash is None or page.ref_cnt < 1:
                    raise RuntimeError("SimpleCPU selected a page without a live copy pin")
                request_id, token_start, group_index = self._kv_observer.gpu_owners[gpu_id]
                block_tokens, page_bytes = self._kv_group_geometry[group_index]
            else:
                raise NotImplementedError(
                    "native SimpleCPU store block has no source provenance: "
                    f"gpu_id={gpu_id}, request_ids={request_ids!r}")
            events.append(KVCacheEvent(
                request_id=request_id,
                action=KVCacheAction.STORE,
                tier="host",
                token_start=token_start,
                token_end=token_start + block_tokens,
                bytes=page_bytes,
                source_tier="hbm",
                destination_tier="host",
                ready_event=(f"simple-cpu-store:{meta.store_event}:"
                             f"gpu-{gpu_id}:cpu-{cpu_id}"),
                group_index=group_index if len(self._kv_group_geometry) > 1 else None,
                hbm_physical_page_ids=(self._native_hbm_page_id(group_index, gpu_id),),
            ))
        return tuple(host_releases + events)

    def _record_kv_transfers(self, meta, loads, stores):
        """Preserve native stream-event boundaries, including multi-request events."""
        for action, events in ((KVCacheAction.LOAD, loads), (KVCacheAction.STORE, stores)):
            group = tuple(event for event in events if event.action is action)
            if not group:
                continue
            keys = tuple(event.ready_event for event in group)
            if keys in self._pending_kv_transfers:
                raise RuntimeError("native KV event submitted twice")
            if action is KVCacheAction.LOAD:
                receivers = tuple(meta.load_event_to_reqs[meta.load_event])
                if set(receivers) != {event.request_id for event in group}:
                    raise RuntimeError("native load group lost receiver provenance")
                pairs = tuple(zip(meta.load_gpu_blocks, meta.load_cpu_blocks, strict=True))
                self._pending_kv_transfers[keys] = (receivers, None, (), pairs)
            else:
                owners = tuple((event.request_id, event.token_start, event.group_index or 0) for event in group)
                slots = tuple(zip(meta.store_cpu_blocks, owners, strict=True))
                pairs = tuple(zip(meta.store_gpu_blocks, meta.store_cpu_blocks, strict=True))
                self._pending_kv_transfers[keys] = ((), meta.store_event, slots, pairs)

    def complete_kv_transfers(self, ready_events):
        """Invoke the Scheduler's own completion path once per all-worker event."""
        from vllm.v1.outputs import KVConnectorOutput
        from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata

        if (not self._modeled_simple_cpu_offload_enabled or not isinstance(ready_events, tuple)
                or ready_events not in self._pending_kv_transfers):
            raise ValueError("unknown, incomplete or repeated KV transfer feedback")
        receivers, store, slots, pairs = self._pending_kv_transfers.pop(ready_events)
        if self._draft_validity is not None:
            self._draft_validity.copy(pairs, load=store is None)
        completed = {} if store is None else {store: self.vllm_config.parallel_config.world_size}
        # A D reservation lives outside scheduler.requests until both the
        # fabric and the local read have completed. Retire its native load
        # pins through the connector, without promoting an unadmitted request.
        reserved = self._pd_load_pending.intersection(receivers)
        if reserved:
            self.scheduler.connector.update_connector_output(KVConnectorOutput(finished_recving=reserved))
            self._pd_load_pending.difference_update(reserved)
        self.scheduler._update_from_kv_xfer_finished(KVConnectorOutput(
            finished_recving=set(receivers).difference(reserved) or None,
            kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(completed)))
        for cpu_id, owner in slots:
            if cpu_id in self._simple_cpu_cpu_owner:
                raise RuntimeError("completed CPU slot was already owned")
            self._simple_cpu_cpu_owner[cpu_id] = owner
        self._retire_simple_cpu_finished_sources()
        if self._prepared_v4:
            if store is None:
                pool = self.scheduler.connector.scheduler_manager.cpu_block_pool
                for gpu, cpu in pairs:
                    page = pool.blocks[cpu]
                    self._v4_received_hashes[gpu] = (self._v4_native_allocation_generations[gpu],
                        page.block_hash, page.block_hash_num_tokens)
            return tuple((gpu, cpu, self._v4_native_allocation_generations[gpu]) for gpu, cpu in pairs)

    def _simple_cpu_load_events(
        self, meta: Any, blocks_after_native: dict[str, tuple[tuple[int, ...], ...]],
    ) -> tuple[KVCacheEvent, ...]:
        # Native metadata concatenates per-receiver copies. One completed CPU
        # page may fan out to several distinct newly allocated GPU pages; only
        # duplicate write destinations conflict in this uniform-group bridge.
        if (meta.load_event < 0
                or not meta.load_gpu_blocks
                or len(meta.load_gpu_blocks) != len(meta.load_cpu_blocks)
                or len(set(meta.load_gpu_blocks)) != len(meta.load_gpu_blocks)
                or meta.load_event not in meta.load_event_to_reqs):
            raise ValueError("native SimpleCPU load-only metadata is incomplete")
        request_ids = meta.load_event_to_reqs[meta.load_event]
        if not request_ids or len(request_ids) != len(set(request_ids)):
            raise ValueError("native SimpleCPU load request identities are invalid")
        # A decode-side reservation can receive a load before admission.
        # Read its live table without adding it to the decision scope.
        positions = _simple_cpu_page_positions(meta.load_gpu_blocks, (
            (request_id, blocks_after_native[request_id] if request_id in blocks_after_native
             else self._block_ids(request_id)) for request_id in request_ids))
        events = []
        for gpu_id, cpu_id in zip(
                meta.load_gpu_blocks, meta.load_cpu_blocks, strict=True):
            if cpu_id not in self._simple_cpu_cpu_owner:
                raise RuntimeError(
                    "native CPU load references a slot without a completed store")
            source_request_id, source_start, source_group = self._simple_cpu_cpu_owner[cpu_id]
            matches = positions[gpu_id]
            if len(matches) != 1:
                raise NotImplementedError(
                    "native CPU load GPU slot lacks one destination position: "
                    f"gpu_id={gpu_id}, matches={matches!r}")
            request_id, group_index, index = matches[0]
            block_tokens, page_bytes = self._kv_group_geometry[group_index]
            token_start = index * block_tokens
            if (source_group, source_start) != (group_index, token_start):
                raise NotImplementedError(
                    "modeled SimpleCPU load requires a matching Host block position")
            events.append(KVCacheEvent(
                request_id=request_id,
                action=KVCacheAction.LOAD,
                tier="host",
                token_start=token_start,
                token_end=token_start + block_tokens,
                bytes=page_bytes,
                source_tier="host",
                destination_tier="hbm",
                ready_event=(f"simple-cpu-load:{meta.load_event}:"
                             f"cpu-{cpu_id}:gpu-{gpu_id}"),
                # A recompute-preempted request reloads its own completed
                # Host copy.  Cross-request prefix reuse retains the explicit
                # logical source identity; request-private loads are already
                # proven by the CPU slot owner and manager residency.
                source_request_id=(source_request_id
                    if source_request_id != request_id else None),
                group_index=group_index if len(self._kv_group_geometry) > 1 else None,
                hbm_physical_page_ids=(self._native_hbm_page_id(group_index, gpu_id),),
            ))
        return tuple(events)

    def _without_shared_load_allocations(
        self, events: list[KVCacheEvent], loads: tuple[KVCacheEvent, ...],
    ) -> list[KVCacheEvent]:
        # D handoffs reserve the non-LOAD intervals outside the model batch.
        ordinary = [event for event in loads if event.request_id not in self._pd_load_pending]
        load_blocks = {(event.request_id, event.group_index, event.token_start, event.hbm_physical_page_ids)
                       for event in ordinary}
        if len(load_blocks) != len(ordinary):
            raise ValueError("native SimpleCPU load positions are duplicated")
        retained = []
        removed = set()
        for event in events:
            if event.action is not KVCacheAction.ALLOCATE:
                retained.append(event)
                continue
            if event.hbm_physical_page_ids is None:
                raise RuntimeError(
                    "native SimpleCPU allocation lacks physical HBM identity")
            block_tokens, page_bytes = self._kv_group_geometry[event.group_index or 0]
            starts = range(event.token_start, event.token_end, block_tokens)
            if len(starts) != len(event.hbm_physical_page_ids):
                raise RuntimeError(
                    "native SimpleCPU allocation identity count changed")
            for start, page_id in zip(starts, event.hbm_physical_page_ids, strict=True):
                key = (event.request_id, event.group_index, start, (page_id,))
                if key in load_blocks:
                    removed.add(key)
                else:
                    # An allocation has no copy endpoints or ready event.
                    retained.append(KVCacheEvent(
                        request_id=event.request_id, action=event.action, tier=event.tier,
                        token_start=start, token_end=start + block_tokens,
                        bytes=page_bytes, group_index=event.group_index,
                        hbm_physical_page_ids=(page_id,)))
        if removed != load_blocks:
            raise RuntimeError(
                "native SimpleCPU load blocks lack matching GPU allocations")
        return retained

    def probe_simple_cpu_connector(
        self, requests: tuple[RequestSpec, ...],
    ) -> tuple[dict[str, object], ...]:
        """Observe native eager connector decisions with instant test completions.

        This is a CPU control-plane probe, not a simulated transfer timeline.
        Requests are admitted serially so a later request can see completed
        stores from an earlier one. The returned block IDs are native pool
        slots, not stable content identities.
        """
        if self.scheduler_config.simple_cpu_offload_bytes_per_rank is None:
            raise ValueError("SimpleCPU probe requires the native connector")
        if self._requests or self._pending:
            raise ValueError("SimpleCPU probe requires an unused control plane")
        if not isinstance(requests, tuple) or not requests or any(
                not isinstance(request, RequestSpec) for request in requests):
            raise TypeError("SimpleCPU probe requires nonempty RequestSpec tuple")
        from vllm.v1.outputs import KVConnectorOutput
        from vllm.v1.simple_kv_offload.metadata import (
            SimpleCPUOffloadMetadata, SimpleCPUOffloadWorkerMetadata,
        )

        records: list[dict[str, object]] = []
        world_size = self.vllm_config.parallel_config.world_size
        for request in requests:
            self.add_request(request)
            steps = 0
            while (self.scheduler.get_num_unfinished_requests()
                   or self.scheduler.connector.has_pending_push_work()):
                steps += 1
                if steps > request.input_tokens + request.output_tokens + 16:
                    raise RuntimeError("SimpleCPU probe exceeded its bounded step count")
                output = self.scheduler.schedule()
                meta = output.kv_connector_metadata
                if not isinstance(meta, SimpleCPUOffloadMetadata):
                    raise TypeError("native SimpleCPU Scheduler returned unexpected metadata")
                if (len(meta.store_gpu_blocks) != len(meta.store_cpu_blocks)
                        or len(meta.load_gpu_blocks) != len(meta.load_cpu_blocks)):
                    raise ValueError("native SimpleCPU metadata has unequal block pairs")
                records.append({
                    "request_id": request.request_id,
                    "scheduled_tokens": dict(output.num_scheduled_tokens),
                    "load_event": meta.load_event,
                    "load_gpu_blocks": tuple(meta.load_gpu_blocks),
                    "load_cpu_blocks": tuple(meta.load_cpu_blocks),
                    "load_event_to_reqs": tuple(sorted((event, tuple(reqs)) for event, reqs in meta.load_event_to_reqs.items())),
                    "store_event": meta.store_event,
                    "store_gpu_blocks": tuple(meta.store_gpu_blocks),
                    "store_cpu_blocks": tuple(meta.store_cpu_blocks),
                    "request_statuses": tuple(sorted(
                        (req_id, native.status.name)
                        for req_id, native in self.scheduler.requests.items())),
                    "computed_tokens_after_schedule": tuple(sorted(
                        (req_id, native.num_computed_tokens)
                        for req_id, native in self.scheduler.requests.items())),
                })
                generated = {
                    req_id: int(
                        self.scheduler.requests[req_id].num_computed_tokens
                        >= self.scheduler.requests[req_id].num_tokens)
                    for req_id in output.num_scheduled_tokens
                }
                runner = _fake_model_runner_output(
                    output, generated, self.scheduler_config.dummy_token_id)
                finished_recving = (
                    set(meta.load_event_to_reqs[meta.load_event])
                    if meta.load_event >= 0 else set())
                completed_stores = (
                    {meta.store_event: world_size}
                    if meta.store_event >= 0 else {})
                runner.kv_connector_output = KVConnectorOutput(
                    finished_recving=finished_recving,
                    kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(completed_stores),
                )
                self.scheduler.update_from_output(output, runner)
        return tuple(records)

    def _scheduler_host_service_s(self, schedule, operation: str) -> float:
        profile = self.scheduler_host_profile
        if profile is None:
            return _VIRTUAL_SCHEDULER_CPU_S
        if schedule.is_transfer_only:
            raise NotImplementedError(
                f"timing.scheduler_host_profiles lacks {operation} service for a transfer-only "
                f"step on {profile.hardware_id} ({schedule.step_id})")
        return profile.service_time_s(schedule, operation)

    def _engine_core_host_round_s(self, schedule) -> tuple[float, float]:
        """Return one step's EngineCore submit/wake Host service.

        Hardware without an independently measured EngineCore host-round
        profile is explicitly schema-gated off: the wiring registry only
        registers measured hardware, so those steps carry zero EngineCore
        Host pacing and stay bit-identical.
        """

        if self.scheduler_host_profile is not None:
            service = self.scheduler_host_profile.sync_tp8_service_for(schedule)
            if service is not None:
                return service.fanout_first_s, service.reply_s
        profile = self.engine_core_host_round_profile
        if profile is None:
            return 0.0, 0.0
        return profile.service_times_s(schedule)

    def _validate_request_extent(self, request: RequestSpec) -> None:
        """Reject permanent context exhaustion before pinning a prefix or a D receive."""
        outputs = 1 if self.config.is_prefill_only else max(1, request.output_tokens)
        required = request.input_tokens + outputs
        limit = self.scheduler_config.max_model_len
        if limit is None:
            limit = self.scheduler.max_model_len
        if required > limit:
            raise ValueError(f"vLLM {self.config.pool_name} request {request.request_id!r} needs "
                             f"{request.input_tokens} input + {outputs} output tokens, "
                             f"exceeding max_model_len={limit}")

    def add_request(self, request: RequestSpec) -> None:
        if self._hbframe_state is not None and request.prefix_hit_tokens:
            raise ValueError("HBFrame vLLM requires native token identity for a reusable KV prefix")
        if self._initial_kv_pins:
            raise RuntimeError(
                "temporary initial KV pins must be released before request admission: "
                f"{sorted(self._initial_kv_pins)!r}")
        if (self.scheduler_config.scheduler_version == "0.30.0"
                and self.scheduler_config.async_scheduling and request.prefix_hit_tokens
                and request.private_prefix is None):
            raise NotImplementedError("0.30 prepared bridge has no bound prefix-oracle replay contract")
        if self.scheduler_config.speculative_method in ("ngram", "eagle3"):
            if (request.prompt_token_ids is None or request.output_token_ids is None
                    or request.prefix_hit_tokens or request.private_prefix is not None or request.cache_namespace is not None):
                raise ValueError(f"K3 {self.scheduler_config.speculative_method} requires private complete prompt and output token IDs without prefix hits")
        if self.scheduler_config.speculative_method == "dspark" and request.output_token_ids is not None:
            raise NotImplementedError("DSpark CPU source currently requires explicit synthetic output feedback")
        if self.scheduler_config.prefix_cache_mode == "trace_no_hit" and (
                request.prefix_hit_tokens != 0 or request.prompt_token_ids is not None
                or request.output_token_ids is not None or request.private_prefix is not None):
            raise ValueError("trace_no_hit accepts only length-only requests with observed zero hits")
        if self._mtp_request_scope_validated:
            raise RuntimeError(
                "hash-bound MTP request scope was already "
                "validated; later request admission is unsupported")
        if request.request_id in self._accepted_request_ids:
            raise ValueError(f"duplicate vLLM request ID {request.request_id!r}")
        if request.request_id in self._v4_pd_pending_imports:
            raise RuntimeError(
                "V4 PD destination cannot be admitted before its real "
                "prefix import completes")
        if (self.scheduler_config.emit_v4_mtp_source_inputs and self.scheduler_config.enable_prefix_caching
                and request.request_id not in self._v4_pd_tail_pending):
            raise ValueError("V4 prefix source admission requires its completed native import and pending real tail bootstrap")
        self._validate_decode_seed(request)
        self._validate_request_extent(request)
        if self.scheduler_config.prefix_cache_mode == "trace_no_hit":
            # A distinct first token makes every complete prompt block hash
            # distinct across requests. vLLM chains later block hashes over
            # that first block. The representative only drives native cache
            # misses; its values are never exposed as model input identities.
            self._nohit_marker_by_id[request.request_id] = len(self._accepted_requests) + 1
        self._accepted_requests.append(request)
        self._accepted_request_ids.add(request.request_id)
        self._deferred_requests.append(request)
        self._materialize_waiting_prefix()

    def _materialize_waiting_prefix(self) -> None:
        # WAITING_FOR_REMOTE_KVS does not consume a running slot. With
        # SimpleCPU one schedule() may submit reads for more than the
        # model batch limit before it finds the first runnable row.
        while (self._deferred_requests
               and (self._modeled_simple_cpu_offload_enabled
                    or len(self.scheduler.waiting) < self.config.max_requests)):
            self._materialize_request(self._deferred_requests.popleft())

    def _validate_decode_seed(self, request: RequestSpec) -> None:
        if self.config.is_decode_only:
            if request.output_tokens < 2:
                raise ValueError("decode-only admission requires remaining output after the transferred first token")
            if request.prefix_hit_tokens:
                raise NotImplementedError("decode-only vLLM pools cannot re-inject a trace prefix hit")
            if self.scheduler_config.emit_glm_mtp_source_inputs and (
                    self._draft_validity is None or request.request_id not in self._pd_reserved_requests
                    or request.request_id in self._pd_draft_pending):
                raise RuntimeError("GLM decode requires a completed PD draft KV receipt")

    def _materialize_request(self, request: RequestSpec) -> None:
        self._validate_decode_seed(request)
        if self.config.is_prefill_only:
            logical_output_limit = min(1, request.output_tokens)
        else:
            logical_output_limit = request.output_tokens
        # Pinned vLLM requires max_tokens > 0 and its prompt-completion step
        # always produces one raw terminal sample.  A length-only Trace may
        # legitimately request zero emitted tokens, so drive that native step
        # with one physical slot and truncate the raw sample at the adapter
        # boundary.  The prompt/KV work remains scheduled and observable.
        native_output_limit = max(1, logical_output_limit)
        native_input = request
        if self.scheduler_config.prefix_cache_mode == "trace_no_hit":
            marker = self._nohit_marker_by_id[request.request_id]
            vocab_size = self.vllm_config.model_config.get_vocab_size()
            if marker >= vocab_size:
                raise ValueError("trace_no_hit request count exceeds the model vocabulary")
            native_input = replace(request,
                prompt_token_ids=(marker,) + (self.scheduler_config.dummy_token_id,) * (request.input_tokens - 1),
                output_token_ids=(self.scheduler_config.dummy_token_id,) * request.output_tokens)
        # V4 and K3 salts belong to the native multi-group block hasher.
        # ScopedPrefixAdmission instead owns uniform-page placement and DMA.
        if (request.private_prefix is not None or request.cache_namespace is not None and not (self._prepared_v4 or self._prepared_k3)
                or self.scheduler_config.simple_cpu_offload_bytes_per_rank is not None and len(self._kv_group_geometry) == 1):
            if len(self._kv_group_geometry) != 1:
                raise ValueError("scoped prefixes require one uniform native KV group")
            if (self.scheduler_config.scheduler_version == "0.30.0"
                    and self.scheduler_config.prefix_cache_mode == "token_ids"
                    and self._prefix_admission is None):
                from .vllm_prefix import ScopedPrefixAdmission
                self._prefix_admission = ScopedPrefixAdmission(self.scheduler, self._requests,
                    self._kv_group_geometry[0], self._simple_cpu_cpu_owner, self._kv_observer,
                    effective_hits=self._scheduler_prefix_hit_tokens,
                    destination=self.config.is_decode_only)
        reserved = request.request_id in self._pd_reserved_requests
        if reserved:
            native, original = self._pd_reserved_requests.pop(request.request_id)
            if replace(request, arrival_time_s=original.arrival_time_s) != original:
                raise ValueError("PD destination admission changed the reserved request identity")
            if request.request_id in self._pd_prefixes:
                if request.request_id in self._pd_load_pending or request.request_id in self._pd_draft_pending:
                    raise RuntimeError("PD admission before local prefix or draft KV completion")
                if self.scheduler_config.prefix_cache_mode == "token_ids":
                    self.scheduler.kv_cache_manager.cache_blocks(native, request.input_tokens)
                del self._pd_prefixes[request.request_id]
        else:
            native = _make_native_request(
                self.vllm_config, native_input,
                dummy_token_id=self.scheduler_config.dummy_token_id,
                plain_greedy=(self.scheduler_config.vllm_model_runner == "v2"
                              or self.scheduler_config.speculative_method == "eagle3"),
                max_output_tokens=native_output_limit,
                scheduler_version=self.scheduler_config.scheduler_version,
                hash_block_size=(
                    self.scheduler.hash_block_size
                    if self.scheduler_config.scheduler_version == "0.30.0"
                    else self.vllm_config.cache_config.block_size))
        if self.scheduler_config.prefix_cache_mode == "trace":
            _verify_content_hash_state_disabled(native, self.scheduler_config.scheduler_version)
        if self.config.is_decode_only:
            # Metadata-only PD connector: the prefill pool has already produced
            # the first token and the transfer edge has delivered all prompt KV.
            # Seeding these two pieces of native Request state makes vLLM
            # allocate/account the transferred blocks and schedule decode only.
            if not reserved:
                native.num_computed_tokens = request.input_tokens
                if request.output_token_ids is not None:
                    native.append_output_token_ids(request.output_token_ids[0])
                else:
                    native.append_output_token_ids(self.scheduler_config.dummy_token_id)
            trace_prefix_hit_tokens = 0
            scheduler_prefix_hit_tokens = 0
            computed_high_watermark = native.num_computed_tokens
        else:
            trace_prefix_hit_tokens = request.prefix_hit_tokens
            scheduler_prefix_hit_tokens = scheduler_effective_prefix_hit_tokens(
                request, self.config.kv_block_size_tokens)
            private = request.private_prefix
            if private is not None and not self._modeled_simple_cpu_offload_enabled and (
                    private.hbm_tokens != scheduler_prefix_hit_tokens or private.initial_host_backup):
                raise ValueError(f"Host prefix for {request.request_id!r} requires a bound SimpleCPU connector")
            # A positive computed count bypasses vLLM's content-hash lookup.
            # The native Scheduler still allocates private blocks atomically
            # with the remaining prompt work, so capacity and admission remain
            # under Scheduler control without fabricating token identities.
            native.num_computed_tokens = (0 if private is not None and self._prefix_admission is not None
                                          else scheduler_prefix_hit_tokens)
            computed_high_watermark = native.num_computed_tokens
        self.scheduler.add_request(native)
        if self._kv_observer is not None and self._kv_observer.recording:
            self._kv_observer.admissions.append((request.request_id, request.arrival_time_s))
        self._requests[request.request_id] = request
        self._computed_high_watermark[request.request_id] = _vllm_integer(
            computed_high_watermark, "initial computed token high-water mark")
        self._trace_prefix_hit_tokens[
            request.request_id] = trace_prefix_hit_tokens
        self._scheduler_prefix_hit_tokens[
            request.request_id] = scheduler_prefix_hit_tokens
        self._prefix_replay_active[request.request_id] = (
            trace_prefix_hit_tokens > scheduler_prefix_hit_tokens)

    def initialize_prefix_cache(self, request, *, retain=False):
        """Allocate externally supplied initial KV with the native block pool.

        No request is admitted and no model completion is fabricated. Native
        hash lookup, eviction and refcounts define the resulting resident set.
        Only complete prompt blocks are cacheable after the temporary owner is
        freed; a future request still recomputes its native final prompt block.
        """
        if self._dsv4_model is not None:
            return self._initialize_v4_prefix_cache(request,retain=retain)
        if (self.scheduler_config.scheduler_version != "0.30.0"
                or self.scheduler_config.prefix_cache_mode != "token_ids"
                or not self.scheduler_config.enable_prefix_caching
                or self.config.is_decode_only):
            raise NotImplementedError("initial KV requires native0.30 token-prefix ingress")
        if self.scheduler_config.speculative_method == 'dspark':
            raise NotImplementedError('DSV4 initial KV requires its separate typed native-page/source initial-state binding')
        if (not isinstance(request, RequestSpec) or request.prompt_token_ids is None
                or request.output_tokens != 0 or request.prefix_hit_tokens != 0
                or type(retain) is not bool):
            raise ValueError("initial KV requires an explicit zero-output prompt and retain flag")
        if self._accepted_request_ids or self._pending or self._deferred_requests:
            raise ValueError("initial KV must precede all native request admission")
        if request.request_id in self._initial_kv_entries:
            raise ValueError("initial KV identity imported twice")
        native = _make_native_request(self.vllm_config, request,
            dummy_token_id=self.scheduler_config.dummy_token_id,
            max_output_tokens=1, scheduler_version="0.30.0", hash_block_size=self.scheduler.hash_block_size)
        manager = self.scheduler.kv_cache_manager
        if self._prepared_k3 and self._initial_kv_entries:
            # Earlier declared checkpoints are already complete. End the
            # native same-step KDA exclusion before looking up the next
            # endpoint, keeping residency, pins and both allocation checks.
            manager.new_step_starts()
        cached, hits, _ = manager.get_computed_blocks(native)
        allocated = manager.allocate_slots(native, request.input_tokens - hits,
            num_new_computed_tokens=hits, new_computed_blocks=cached,
            delay_cache_blocks=True, full_sequence_must_fit=True)
        if allocated is None:
            raise ValueError("initial KV prompt cannot fit the bounded native cache")
        native.num_computed_tokens = request.input_tokens
        if self._prepared_k3:
            # The aligned KDA checkpoint is the explicitly declared shared
            # junction. A normal final prompt token is reserved for replay.
            if request.input_tokens % self.scheduler.block_size:
                raise ValueError("K3 declared recurrent history must end at a native block boundary")
            native.shared_prefix_boundary = request.input_tokens
        manager.cache_blocks(native, request.input_tokens)
        groups = manager.get_blocks(native.request_id).blocks
        block_ids = tuple(tuple(block.block_id for block in group) for group in groups)
        if self._kv_observer is not None:
            self._kv_observer.remember(request.request_id, block_ids)
        host_events, host_rows = self._initialize_host_prefix_cache(request, groups)
        if retain:
            pins = tuple({id(block): block for group in groups for block in group
                if not block.is_null}.values())
            manager.block_pool.touch(pins)
            self._initial_kv_pins[request.request_id] = pins
        manager.free(native)
        receipt = {"request_id": request.request_id, "pool": self.config.pool_name,
            "source": "declared_initial_kv_state", "input_tokens": request.input_tokens,
            "reused_native_tokens": hits, "block_groups_at_import": block_ids,
            "retained": retain, "model_forward_executed": False,
            "generated_output_tokens": 0, "admitted_requests": 0,
            "initial_host_capacity_events": tuple(
                kv_cache_event_manifest(event) for event in host_events),
            **({"initial_host_rows": host_rows} if self._prepared_k3 or host_rows else {}),
            "free_native_blocks_after": manager.block_pool.get_num_free_blocks(),
            "residency": ("native hash cache; retained imports are pinned only "
                "through the import batch and released before admission; "
                "native LRU is authoritative during measurement")}
        self._initial_kv_entries[request.request_id] = receipt
        return receipt

    def release_initial_prefix_cache_pins(
        self,
        request_ids: tuple[str, ...],
    ) -> None:
        """Release only temporary import-order pins into native prefix LRU.

        The cached hashes and KV data remain resident until the native block
        pool reuses them. Genuine admitted requests and P/D retained owners do
        not enter ``_initial_kv_pins`` and are therefore outside this lifecycle.
        """
        if (not isinstance(request_ids, tuple)
                or any(not isinstance(request_id, str) or not request_id
                       for request_id in request_ids)):
            raise TypeError(
                "initial KV pin release requires a tuple of non-empty request IDs")
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("initial KV pin release request IDs must be unique")
        if self._accepted_request_ids or self._pending or self._deferred_requests:
            raise RuntimeError(
                "initial KV pins must be released before native request admission")
        missing = set(request_ids) - set(self._initial_kv_pins)
        if missing:
            raise ValueError(
                f"initial KV pin release has unknown owners: {sorted(missing)!r}")
        pool = self.scheduler.kv_cache_manager.block_pool
        for request_id in request_ids:
            # Tail pages are the first useful eviction candidates. Preserve
            # native hashes while returning the artificial owner reference.
            pool.free_blocks(reversed(self._initial_kv_pins.pop(request_id)))

    def _initialize_v4_prefix_cache(self, request, *, retain):
        """Declare time-zero values in actual sparse native P/D cache pages.

        This is neither a scheduled historical request nor an observed model
        write/transfer. Future lookups still use native hashes and allocation
        generations, including the ordinary NextN group's lookahead/drop.
        """
        self._validate_v4_native_prefix_scope(request,destination=self.config.is_decode_only)
        if (request.output_tokens != 0 or type(retain) is not bool
                or self._accepted_request_ids or self._pending or self._deferred_requests
                or request.request_id in self._initial_kv_entries):
            raise ValueError("V4 initial KV requires a fresh zero-output declaration before admission")
        if "_v4_native_worker_cache_configs" not in vars(self):
            raise ValueError("V4 initial KV requires its validated native worker arena descriptors")
        native = _make_native_request(self.vllm_config,request,
            dummy_token_id=self.scheduler_config.dummy_token_id,max_output_tokens=1,
            scheduler_version="0.30.0",hash_block_size=self.scheduler.hash_block_size)
        manager = self.scheduler.kv_cache_manager
        cached,hits,_ = manager.get_computed_blocks(native)
        alignment=max(owner.block_size for owner in manager.coordinator.single_type_managers)
        external=max(0,request.input_tokens-hits-alignment)
        initial_rows=request.input_tokens-hits-external
        allocated = manager.allocate_slots(native,initial_rows,num_new_computed_tokens=hits,
            new_computed_blocks=cached,num_external_computed_tokens=external,
            delay_cache_blocks=True,full_sequence_must_fit=True)
        if allocated is None:
            raise ValueError("V4 initial KV does not fit the bounded native sparse cache")
        native.num_computed_tokens=request.input_tokens
        # The final shifted NextN row needs a token beyond the declaration.
        # Do not cache that incomplete page as an initialized initial state.
        initialized_tail_end=request.input_tokens-1 if self.config.is_decode_only else request.input_tokens
        # vLLM 0.30 sparse retention normally keeps only replayable
        # (prompt - 1) boundaries. A declared time-zero segment also
        # supplies state at its explicitly shared terminal junction.
        if isinstance(request, TieredInitialHistory):
            native.shared_prefix_boundary = request.input_tokens
        manager.cache_blocks(native,request.input_tokens)
        snapshots=self.snapshot_v4_native_cache(request.request_id,0,request.input_tokens)
        groups=manager.get_blocks(native.request_id).blocks
        host_events, host_rows = (), ()
        if self.scheduler_config.simple_cpu_offload_bytes_per_rank is not None:
            block_ids = tuple(tuple(b.block_id for b in group) for group in groups)
            self._kv_observer.remember(request.request_id, block_ids)
            host_events, host_rows = self._initialize_host_prefix_cache(request, groups)
        if retain:
            pins=tuple({id(block):block for group in groups for block in group if not block.is_null}.values())
            manager.block_pool.touch(pins);self._initial_kv_pins[request.request_id]=pins
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import vllm030_worker_cache_specs
        specs_by_rank=vllm030_worker_cache_specs(self.vllm_config,self._dsv4_model)
        storage=[]
        for rank,(worker,specs) in enumerate(zip(self._v4_native_worker_cache_configs,specs_by_rank,strict=True)):
            layers=[]
            for tensor in worker.kv_cache_tensors:
                for index,name in enumerate(tensor.layers):
                    spec=specs[name]
                    if str(spec.dtype)=='torch.uint8':dtype='uint8'
                    elif str(spec.dtype)=='torch.float32':dtype='fp32'
                    else:raise NotImplementedError('V4 initial native storage requires uint8 or FP32 source states')
                    frequency=spec.tokens_per_state
                    width=(spec.state_content_bytes if dtype=='uint8' and spec.state_content_bytes is not None else spec.head_size)
                    layers.append((name,tensor.offset+index*tensor.layer_stride,tensor.block_stride,
                        spec.page_size_bytes,spec.block_size,frequency,dtype,width))
            if {row[0] for row in layers}!=set(specs) or len(layers)!=len(specs):
                raise ValueError("V4 initial cache storage lost or duplicated native layer descriptors")
            storage.append((rank,worker.kv_cache_tensors[0].size,tuple(layers)))
        manager.free(native)
        receipt={"request_id":request.request_id,"pool":self.config.pool_name,
            "source":"declared_initial_kv_state","input_tokens":request.input_tokens,
            "reused_native_tokens":hits,"block_groups_at_import":tuple(tuple(block.block_id for block in group) for group in groups),
            "retained":retain,"model_forward_executed":False,"generated_output_tokens":0,"admitted_requests":0,
            "initial_host_capacity_events":tuple(kv_cache_event_manifest(event) for event in host_events),
            "initial_host_rows":host_rows, "free_native_blocks_after":manager.block_pool.get_num_free_blocks(),
            "residency":"bounded sparse native hash cache; unpinned pages remain evictable",
            "v4_model_sha256":self._dsv4_model.config_sha256,"v4_initial_epoch":len(self._initial_kv_entries)+1,
            "v4_native_pages":tuple((first,asdict(facts),events) for first,facts,events in snapshots),
            "v4_native_storage":tuple(storage),"v4_nextn_initialized_end":initialized_tail_end,
            "native_initial_allocation_rows":initial_rows,"native_external_initial_tokens":external,
            "native_initial_hash_alignment_tokens":alignment}
        self._initial_kv_entries[request.request_id]=receipt
        return receipt

    def _initialize_host_prefix_cache(self, request, groups):
        """Populate native Host hashes without manufacturing STORE completions.

        A tiered declaration must fit in full and leaves only its leading
        extent searchable in HBM. Ordinary session imports populate the
        bounded Host LRU, including touches and replacements across imports.
        """
        tiered = isinstance(request, TieredInitialHistory)
        if self.scheduler_config.simple_cpu_offload_bytes_per_rank is None:
            if tiered:
                raise ValueError("tiered initial_history requires a Host cache")
            return (), ()
        if not self._modeled_simple_cpu_offload_enabled:
            raise ValueError("initial Host KV requires the modeled native connector")
        if tiered:
            if (self.scheduler_config.simple_cpu_policy != "eager"
                    or request.hbm_tokens % self.scheduler.block_size
                    or request.input_tokens % self.scheduler.block_size):
                raise ValueError("SimpleCPU requires aligned initial_history and eager backup")
        elif self._prepared_k3 or self._prepared_v4 or len(groups) != 1:
            raise ValueError("mixed SimpleCPU requires a tiered initial_history")
        from vllm.v1.core.kv_cache_utils import get_block_hash
        connector = self.scheduler.connector.scheduler_manager
        if connector is None:
            raise RuntimeError("initial Host KV lost its native Scheduler owner")
        cpu_pool = connector.cpu_block_pool
        owners = self._simple_cpu_cpu_owner
        events, rows, evict = [], [], set()
        for group, (blocks, (size, width)) in enumerate(zip(groups, self._kv_group_geometry, strict=True)):
            group_index = group if len(groups) > 1 else None
            for index, block in enumerate(blocks):
                if block.is_null or block.block_hash is None:
                    continue
                start = index * size
                end = start + size
                if tiered and (block.block_hash_num_tokens != end or end > request.input_tokens):
                    raise ValueError("initial cache lost its exact group boundary")
                previous = cpu_pool.get_cached_block(get_block_hash(block.block_hash), (group,))
                if previous is None:
                    cpu, = cpu_pool.get_new_blocks(1)
                    if cpu.block_id in owners:
                        if tiered:
                            raise ValueError("initial_history exceeds the bounded native Host cache")
                        old_request, old_start, _ = owners.pop(cpu.block_id)
                        events.append(KVCacheEvent(old_request, KVCacheAction.RELEASE, "host",
                                                   old_start, old_start + size, width))
                    cpu_pool._insert_block_hash(block.block_hash, cpu, num_tokens=block.block_hash_num_tokens)
                    owners[cpu.block_id] = (request.request_id, start, group)
                    events.append(KVCacheEvent(request.request_id, KVCacheAction.ALLOCATE, "host",
                                               start, end, width, group_index=group_index))
                    if tiered:
                        rows.append((group, index, block.block_id, cpu.block_id))
                    cpu_pool.free_blocks((cpu,))
                elif tiered:
                    cpu, = previous
                    if owners[cpu.block_id][1:] != (start, group) or cpu.block_hash_num_tokens != end:
                        raise ValueError("initial Host lookup changed group or position")
                else:
                    cpu_pool.touch(previous)
                    cpu_pool.free_blocks(previous)
                if tiered and start >= request.hbm_tokens:
                    evict.add(block.block_id)
        if evict:
            self.scheduler.kv_cache_manager.block_pool.evict_blocks(evict)
        return tuple(events), tuple(rows)

    def retain_pd_kv(self, request_id):
        """Hold native physical blocks across the P Scheduler's finish/free."""
        if not self.config.is_prefill_only or request_id in self._pd_retained_blocks:
            raise ValueError("PD source retention requires a fresh prefill request")
        manager = self.scheduler.kv_cache_manager
        groups = manager.get_blocks(request_id).blocks
        if self._draft_validity is not None:
            # P's uncommitted lookahead is not part of the prompt and is
            # never exported. Let the native finish free those surplus pages.
            pages, = groups
            size = self.config.kv_block_size_tokens
            count = -(-self._requests[request_id].input_tokens // size)
            if len(pages) < count or any(b.is_null for b in pages[:count]):
                raise RuntimeError("GLM handoff requires physical pages for the entire prompt")
            groups = (pages[:count],)
        blocks = tuple({id(block): block for group in groups for block in group
            if not block.is_null}.values())
        if not blocks:
            raise ValueError("PD source has no allocated KV to retain")
        if self.scheduler_config.scheduler_version == "0.11.0":
            manager.block_pool.touch((list(blocks),))
        elif self.scheduler_config.scheduler_version == "0.30.0":
            manager.block_pool.touch(blocks)
        else:
            raise ValueError("PD retention requires a version-bound block pool API")
        self._pd_retained_blocks[request_id] = blocks
        return tuple(tuple(block.block_id for block in group) for group in groups)

    def release_pd_kv(self, request_id):
        if request_id not in self._pd_retained_blocks:
            raise ValueError("PD source release has no matching retained blocks")
        blocks = self._pd_retained_blocks.pop(request_id)
        self.scheduler.kv_cache_manager.block_pool.free_blocks(blocks)
        if self._modeled_simple_cpu_offload_enabled:
            self._retire_simple_cpu_finished_sources()
        return tuple(block.block_id for block in blocks)

    def pd_destination_prefix(self, request_id):
        if request_id not in self._pd_prefixes:
            raise ValueError("missing PD native destination reservation")
        ready = request_id not in self._pd_load_pending and request_id not in self._pd_draft_pending
        return (*self._pd_prefixes[request_id], ready)

    def export_pd_draft_gaps(self, request_id, start, end):
        if self._draft_validity is None or request_id not in self._pd_retained_blocks:
            raise ValueError("PD draft export requires a pinned GLM source")
        pages = tuple(block.block_id for block in self._pd_retained_blocks[request_id])
        return self._draft_validity.intervals(pages, start, end)

    def complete_pd_draft_kv(self, request_id, gaps):
        if self._draft_validity is None or request_id not in self._pd_draft_pending:
            raise ValueError("missing or repeated PD draft KV receipt")
        _, original = self._pd_reserved_requests[request_id]
        begin = sum(self._pd_prefixes[request_id])
        if begin and not self.scheduler_config.enable_prefix_caching:
            raise ValueError("PD destination without prefix caching cannot report local hits")
        if self.scheduler_config.kv_cache_dtype == "auto":
            expected = ((begin, original.input_tokens),) if begin < original.input_tokens else ()
            if gaps != expected:
                raise ValueError("BF16 target-only receipt must cover the entire imported draft gap")
        for start, end in gaps:
            if not begin <= start < end <= original.input_tokens:
                raise ValueError("invalid draft KV gap in PD transfer")
            begin = end
        pages, = self._block_ids(request_id)
        for start, end in gaps:
            self._draft_validity.skip(pages, start, end)
        self._pd_draft_pending.remove(request_id)

    def _reserve_scoped_pd_destination(self, native, request):
        """Pin native D hits and reserve just the missing prefix and seed.

        The CPU lookup pins a contiguous suffix after the local GPU hit. D
        owns all destination pages before either transport can begin, but
        only publishes hashes when both have completed.
        """
        from .vllm_prefix import first_query_tokens, pd_completed_prefix, pd_recovery_headroom

        scheduler = self.scheduler
        manager = scheduler.kv_cache_manager
        native.append_output_token_ids(request.output_token_ids[0]
            if request.output_token_ids is not None else self.scheduler_config.dummy_token_id)
        local, host = 0, 0
        modern = self.scheduler_config.scheduler_version == "0.30.0"
        cached = manager.empty_kv_cache_blocks if modern else manager.create_empty_block_list()
        connector = scheduler.connector
        if request.prompt_token_ids is not None and self.scheduler_config.prefix_cache_mode == "token_ids":
            cached, local = pd_completed_prefix(scheduler, native, self._pending)
            if connector is not None:
                host, asynchronous = connector.get_num_new_matched_tokens(native, local)
                if host is None or bool(host) != asynchronous:
                    raise RuntimeError("unexpected SimpleCPU D prefix lookup result")
        if not 0 <= local <= local + host <= request.input_tokens:
            raise RuntimeError("invalid local PD prefix range")
        # Reserve a runnable first D iteration. The native WAITING path
        # pads an admitted seed to 1+K if sampling fits, then reserves the
        # drafter lookahead. Reserving only the prompt can strand every
        # non-preemptible handoff one page short of its first runnable row.
        native_reserved = scheduler._inflight_prefill_reserved_blocks() if modern else 0
        reserved = pd_recovery_headroom(scheduler, self._pd_reserved_requests, native_reserved)
        if modern:
            first_query = first_query_tokens(scheduler, native, request.input_tokens)
            allocated = manager.allocate_slots(native, first_query,
                num_new_computed_tokens=local, new_computed_blocks=cached,
                num_external_computed_tokens=request.input_tokens-local,
                num_lookahead_tokens=scheduler.num_lookahead_tokens,
                delay_cache_blocks=True, reserved_blocks=reserved,
                has_scheduled_reqs=bool(scheduler.running))
        else:
            # 0.11 includes external tokens in num_new_tokens and has no
            # reserved_blocks argument. Keep the next sample runnable and
            # let the native coordinator count evictable local hits.
            extent = min(scheduler.max_model_len, native.num_tokens + scheduler.num_lookahead_tokens)
            pages = manager.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id, num_tokens=extent,
                new_computed_blocks=cached.blocks, num_encoder_tokens=0)
            allocated = (None if pages + reserved > manager.block_pool.get_num_free_blocks() else
                manager.allocate_slots(native, native.num_tokens - local,
                    num_new_computed_tokens=local, new_computed_blocks=cached,
                    num_lookahead_tokens=scheduler.num_lookahead_tokens, delay_cache_blocks=True))
        if allocated is None:
            if self._kv_observer is not None and self._kv_observer.recording:
                self._kv_observer.blocked.append(dict(request_id=request.request_id,
                    reason="destination_capacity", hbm_free=manager.block_pool.get_num_free_blocks(),
                    recovery_headroom=reserved, native_reserved=native_reserved))
            if host:
                owner = connector.scheduler_manager
                owner._free_pending_cpu_hit(owner._pending_cpu_hits.pop(request.request_id))
            return None
        request_id = request.request_id
        if host:
            connector.update_state_after_alloc(native, manager.get_blocks(request_id), host)
            self._pd_load_submission.add(request_id)
            self._pd_load_pending.add(request_id)
        native.num_computed_tokens = request.input_tokens
        self._pd_reserved_requests[request_id] = native, request
        self._pd_prefixes[request_id] = local, host
        if self._draft_validity is not None:
            self._pd_draft_pending.add(request_id)
        blocks = self._block_ids(request_id)
        if self._kv_observer is not None:
            self._kv_observer.remember(request_id, blocks)
        return blocks

    def reserve_pd_destination(self, request):
        """Allocate the destination's real native cache before its copy starts."""
        result = self.try_reserve_pd_destination(request)
        if result is None:
            raise ValueError("insufficient destination KV capacity for PD handoff")
        return result

    def try_reserve_pd_destination(self, request):
        """Attempt an atomic native allocation without fabricating free KV.

        A fresh request rejected by allocate_slots owns no blocks. Keep it out
        of the reserved/admitted maps until a later causal completion frees KV.
        Existing full-ISL native recompute admission also precedes new copies.
        Invalid identities and mode declarations still raise immediately.
        """
        if (not self.config.is_decode_only or request.output_tokens < 2
                or request.prefix_hit_tokens or request.request_id in self._accepted_request_ids
                or request.request_id in self._pd_reserved_requests):
            raise ValueError("invalid or duplicate PD destination reservation")
        self._validate_request_extent(request)
        if (self.scheduler_config.scheduler_version == "0.30.0"
                and self.scheduler.scheduler_reserve_full_isl):
            for head in self.scheduler.waiting:
                if head.status.name == "PREEMPTED":
                    # A full-ISL native head must reclaim its sequence before
                    # later external handoffs consume its just-freed pages.
                    # Otherwise WAITING transferred prefixes can pin the
                    # pool while native FCFS cannot readmit its local head.
                    return None
                break
        native = _make_native_request(self.vllm_config, request,
            dummy_token_id=self.scheduler_config.dummy_token_id,
            plain_greedy=self.scheduler_config.vllm_model_runner == "v2",
            max_output_tokens=request.output_tokens,
            scheduler_version=self.scheduler_config.scheduler_version)
        unit = self.config.kv_block_size_tokens
        prompt_capacity = -(-request.input_tokens // unit) * unit
        needs_growth = (request.input_tokens + request.output_tokens - 1
                        + self.scheduler_config.mtp_num_speculative_tokens > prompt_capacity)
        if (_uses_pd_prefix(request, self.scheduler_config.prefix_cache_mode)
                or self.scheduler_config.emit_glm_mtp_source_inputs
                or needs_growth and self.scheduler_config.prefix_cache_mode == "trace"
                and len(self._kv_group_geometry) == 1
                and not self.scheduler_config.emit_v4_mtp_source_inputs):
            # Length-only receivers also need first-query and recovery
            # headroom for growth or MTP, without a D prefix lookup.
            return self._reserve_scoped_pd_destination(native, request)
        manager = self.scheduler.kv_cache_manager
        if self.scheduler_config.scheduler_version == "0.30.0":
            # This is an externally computed prefix, not a local prefill.
            # Use the native async-connector allocation path so heterogeneous
            # stream/window managers retain only their real imported state;
            # treating the whole prompt as new work transiently asks sliding
            # groups for every historical page and rejects otherwise fitting
            # long-context handoffs.
            allocated = manager.allocate_slots(native, 0,
                num_external_computed_tokens=request.input_tokens,
                delay_cache_blocks=True,
                reserved_blocks=self.scheduler._inflight_prefill_reserved_blocks())
        elif self.scheduler_config.scheduler_version == "0.11.0":
            allocated = manager.allocate_slots(native, request.input_tokens)
        else:
            raise ValueError("unsupported native PD reservation Scheduler version")
        if allocated is None:
            return None
        native.num_computed_tokens = request.input_tokens
        native.append_output_token_ids(request.output_token_ids[0]
            if request.output_token_ids is not None else self.scheduler_config.dummy_token_id)
        self._pd_reserved_requests[request.request_id] = (native, request)
        return tuple(tuple(block.block_id for block in group)
            for group in manager.get_blocks(request.request_id).blocks)

    def _validate_v4_native_prefix_scope(self, request, *, destination):
        """Require full local layer ownership or the separate TP8 P/D contract."""
        from astermind.engine.compute.uni3sim.src.serving.workload.model_config import is_deepseek_v4_parallel_model_scope
        if not isinstance(request, RequestSpec):
            raise TypeError("V4 native prefix lookup requires RequestSpec")
        if (request.prompt_token_ids is None
                or len(request.prompt_token_ids) != request.input_tokens):
            raise ValueError(
                "V4 native prefix lookup requires all real prompt token IDs")
        model = self._dsv4_model
        colocated = not destination and self.config.role == "colocated"
        role_ok = (
            self.config.is_decode_only if destination
            else self.config.is_prefill_only or colocated)
        expected_mtp = 5 if destination else 0
        tp = self.scheduler_config.tensor_parallel_size
        pp = self.scheduler_config.pipeline_parallel_size
        # The non-colocated native connector has an exact vLLM 0.30 Flash
        # TP8 source contract. V4.1 shares the colocated symbolic graph, but
        # its compressed/SWA/indexer/candidate state has no matching host-page
        # provider in vLLM 0.30, so it must remain fail-closed here.
        target = (is_deepseek_v4_parallel_model_scope(model, tp, pp,
                  expert_parallel=self.scheduler_config.enable_expert_parallel) if colocated else
                  model is not None and tp == 8
                  and model.model_id == "deepseek-ai/DeepSeek-V4-Flash")
        if (self.scheduler_config.scheduler_version != "0.30.0" or not target
                or self.scheduler_config.decode_context_parallel_size != 1
                or pp != 1 and (not colocated or model.model_type != "deepseek_v4")
                or self.scheduler_config.context_parallel_size != 1
                or self.scheduler_config.data_parallel_size != 1
                or self.scheduler_config.enable_expert_parallel and not colocated
                or self.scheduler_config.async_scheduling
                or not self.scheduler_config.enable_prefix_caching
                or self.scheduler_config.prefix_cache_mode != "token_ids"
                or self.scheduler_config.speculative_method != "mtp"
                or self.scheduler_config.mtp_num_speculative_tokens != expected_mtp
                or not role_ok):
            side = (
                "D with ordinary NextN5" if destination
                else "colocated or P without speculation")
            raise NotImplementedError(
                "native V4 prefix recovery requires exact Flash TP8 "
                "PP/CP/DP1 EP-off synchronous 1P1D or full-layer colocated TP shards "
                f"({side})")
        if request.prefix_hit_tokens:
            raise ValueError(
                "native V4 prefix recovery rejects oracle prefix_hit_tokens")

    @staticmethod
    def _validate_v4_hit_cap(max_hit_tokens, prompt_tokens):
        if max_hit_tokens is None:
            return None
        if (type(max_hit_tokens) is not int or max_hit_tokens < 0
                or max_hit_tokens > prompt_tokens):
            raise ValueError(
                "V4 native prefix cap must be an integer within the prompt")
        return max_hit_tokens

    def _v4_native_prefix_lookup(self, request, max_hit_tokens, *, destination):
        self._validate_v4_native_prefix_scope(
            request, destination=destination)
        cap = self._validate_v4_hit_cap(
            max_hit_tokens, request.input_tokens)
        native = _make_native_request(
            self.vllm_config, request,
            dummy_token_id=self.scheduler_config.dummy_token_id,
            max_output_tokens=(max(1, request.output_tokens)
                if destination or self.config.role == "colocated" else 1),
            scheduler_version="0.30.0",
            hash_block_size=self.scheduler.hash_block_size)
        manager = self.scheduler.kv_cache_manager
        maximum = request.input_tokens - 1
        _, candidate, _ = manager.coordinator.find_longest_cache_hit(
            native.block_hashes, maximum)
        if cap is None:
            wrapped, actual, boundary = manager.get_computed_blocks(native)
            groups = wrapped.blocks
            uncached = boundary - actual if boundary else 0
        else:
            # Cap means the final usable prefix, not the hash lookahead.
            # The pinned coordinator checks one extra EAGLE unit then drops
            # it (kv_cache_coordinator.py/find_longest_cache_hit); this also
            # proves the shifted token dependency in the last retained tail
            # row. Clipping that lookahead makes every capped D query lose
            # another block and incorrectly drives paired convergence to0.
            lookup_maximum = min(maximum, cap)
            if destination and cap:
                margins = tuple(self.scheduler.hash_block_size
                    if manager.coordinator.enable_partial_hash_hits
                        and native_manager.supports_fine_grained_hash_lookup
                        and native_manager.block_size > self.scheduler.hash_block_size
                    else native_manager.block_size
                    for group, native_manager in zip(manager.kv_cache_config.kv_cache_groups,
                        manager.coordinator.single_type_managers, strict=True) if group.is_eagle_group)
                if not margins or len(set(margins)) != 1:
                    raise NotImplementedError("V4 capped D lookup requires its common native EAGLE drop unit")
                lookup_maximum = min(maximum, cap + margins[0])
            raw_groups, actual, uncached = manager.coordinator.find_longest_cache_hit(
                native.block_hashes, lookup_maximum)
            if actual > cap:
                raise RuntimeError("V4 native capped lookup exceeded its final usable prefix bound")
            wrapped = manager.create_kv_cache_blocks(raw_groups)
            groups = wrapped.blocks
        facts_groups = []
        for index, (group, blocks, native_manager) in enumerate(zip(
                manager.kv_cache_config.kv_cache_groups, groups,
                manager.coordinator.single_type_managers, strict=True)):
            facts_groups.append(self._v4_group_facts(index, group, native_manager, blocks))
        facts = V4NativePrefixFacts(
            pool_name=self.config.pool_name,
            request_id=request.request_id,
            prompt_tokens=request.input_tokens,
            candidate_hit_tokens=candidate,
            requested_cap_tokens=cap,
            actual_hit_tokens=actual,
            uncached_shared_prefix_tokens=uncached,
            cap_requeried=cap is not None,
            groups=tuple(facts_groups),
        )
        return native, wrapped, facts

    def query_v4_native_prefix(self, request, max_hit_tokens=None):
        destination = self.config.is_decode_only
        _, _, facts = self._v4_native_prefix_lookup(
            request, max_hit_tokens, destination=destination)
        return facts

    def query_v4_native_prefix_with_allocation_events(self, request, max_hit_tokens=None):
        if "_v4_native_allocation_generations" not in vars(self):
            raise ValueError("V4 native prefix identity requires its original allocation observer")
        _, blocks, facts = self._v4_native_prefix_lookup(request, max_hit_tokens,
            destination=self.config.is_decode_only)
        groups = []
        for group in blocks.blocks:
            events = []
            for block in group:
                if block.is_null:
                    events.append(0)
                elif block.block_id not in self._v4_native_allocation_generations:
                    raise RuntimeError("V4 native hit predates its actual allocation observation")
                else:
                    events.append(self._v4_native_allocation_generations[block.block_id])
            groups.append(tuple(events))
        return facts, tuple(groups)

    def try_add_request_with_v4_native_prefix(self, request, max_hit_tokens):
        if (request.request_id in self._accepted_request_ids
                or request.request_id in self._pd_reserved_requests
                or request.request_id in self._v4_pd_pending_imports):
            raise ValueError("duplicate V4 native-prefix request")
        native, blocks, facts = self._v4_native_prefix_lookup(
            request, max_hit_tokens, destination=False)
        actual = facts.actual_hit_tokens
        allocated = self.scheduler.kv_cache_manager.allocate_slots(
            native, 1,
            num_new_computed_tokens=actual,
            new_computed_blocks=blocks,
            delay_cache_blocks=True,
            full_sequence_must_fit=self.scheduler.scheduler_reserve_full_isl,
            reserved_blocks=self.scheduler._inflight_prefill_reserved_blocks(),
            has_scheduled_reqs=bool(self.scheduler.running))
        if allocated is None:
            return facts, False
        native.num_computed_tokens = actual
        # This request has already completed the explicit capped lookup and
        # adopted its exact result. A zero-hit cap must not trigger a second,
        # now-uncapped Scheduler lookup after the real suffix slot is attached.
        native.skip_reading_prefix_cache = True
        self.scheduler.add_request(native)
        self._accepted_request_ids.add(request.request_id)
        self._accepted_requests.append(request)
        self._requests[request.request_id] = request
        self._computed_high_watermark[request.request_id] = actual
        self._trace_prefix_hit_tokens[request.request_id] = 0
        self._scheduler_prefix_hit_tokens[request.request_id] = 0
        self._prefix_replay_active[request.request_id] = False
        return facts, True

    def try_reserve_pd_destination_with_v4_native_prefix(
            self, request, max_hit_tokens):
        if (request.request_id in self._accepted_request_ids
                or request.request_id in self._pd_reserved_requests
                or request.request_id in self._v4_pd_pending_imports):
            raise ValueError("duplicate V4 PD native-prefix reservation")
        if request.output_tokens < 2:
            raise ValueError("V4 PD decode reservation requires output tokens")
        native, blocks, facts = self._v4_native_prefix_lookup(
            request, max_hit_tokens, destination=True)
        if self.scheduler.scheduler_reserve_full_isl:
            for head in self.scheduler.waiting:
                if head.status.name == "PREEMPTED":
                    return facts, None
                break
        actual = facts.actual_hit_tokens
        manager = self.scheduler.kv_cache_manager
        allocated = manager.allocate_slots(
            native, 0,
            num_new_computed_tokens=actual,
            new_computed_blocks=blocks,
            num_external_computed_tokens=request.input_tokens - actual,
            delay_cache_blocks=True,
            reserved_blocks=self.scheduler._inflight_prefill_reserved_blocks())
        if allocated is None:
            return facts, None
        native.num_computed_tokens = request.input_tokens
        native.append_output_token_ids(
            request.output_token_ids[0] if request.output_token_ids is not None
            else self.scheduler_config.dummy_token_id)
        self._v4_pd_pending_imports[request.request_id] = (native, request)
        block_ids = tuple(tuple(block.block_id for block in group)
            for group in manager.get_blocks(request.request_id).blocks)
        return facts, block_ids

    def cancel_v4_pd_prefix_reservation(self, request_id):
        """Undo only an unimported D reservation, without inventing a finish.

        Native free drops its actual block references and request ownership.
        Existing shared APC hashes survive free; unrelated hashes evicted by
        the real preceding allocation are not reconstructed by this rollback.
        """
        if not isinstance(request_id, str) or not request_id:
            raise TypeError("V4 reservation rollback requires a request ID")
        if request_id not in self._v4_pd_pending_imports:
            raise ValueError("V4 reservation rollback has no unimported destination")
        if (request_id in self._accepted_request_ids or request_id in self._pd_reserved_requests
                or request_id in self._v4_pd_tail_pending):
            raise RuntimeError("V4 rollback cannot cancel imported or admitted state")
        native, _ = self._v4_pd_pending_imports[request_id]
        manager = self.scheduler.kv_cache_manager
        groups = tuple(tuple(block.block_id for block in group)
            for group in manager.get_blocks(request_id).blocks)
        manager.free(native)
        del self._v4_pd_pending_imports[request_id]
        return groups

    def complete_v4_pd_prefix_import(self, request_id):
        if not isinstance(request_id, str) or not request_id:
            raise TypeError("V4 PD completion requires a request ID")
        if request_id not in self._v4_pd_pending_imports:
            raise ValueError("V4 PD completion has no pending prefix import")
        native, request = self._v4_pd_pending_imports[request_id]
        manager = self.scheduler.kv_cache_manager
        # External allocation may contain placeholder history for sparse SWA
        # groups. Remove it with the pinned native lifecycle before publishing
        # hashes. At this stage only arrived non-tail target groups may become
        # recoverable cache state.
        manager.remove_skipped_blocks(
            request_id, request.input_tokens,
            num_prompt_tokens=request.input_tokens)
        coordinator = manager.coordinator
        eagle_managers = tuple(native_manager
            for group, native_manager in zip(
                manager.kv_cache_config.kv_cache_groups,
                coordinator.single_type_managers, strict=True)
            if group.is_eagle_group)
        if not eagle_managers:
            raise RuntimeError(
                "V4 PD NextN destination has no native EAGLE cache group")
        prior_cached_counts = tuple(
            native_manager.num_cached_block[request_id]
            if request_id in native_manager.num_cached_block else 0
            for native_manager in eagle_managers)
        # The target wire is now real, but the mixed target/tail EAGLE group
        # still contains unwritten tail state. Publish only the other target
        # groups. The worker is serialized during this native cache operation.
        for native_manager in eagle_managers:
            native_manager.enable_caching = False
        try:
            coordinator.cache_blocks(native, request.input_tokens)
        finally:
            for native_manager in eagle_managers:
                native_manager.enable_caching = True
        # Suppress the Scheduler's pre-execution cache publication for the
        # deferred mixed group. The real baseline count is restored only after
        # the parent confirms that the scheduled tail bootstrap executed.
        for native_manager in eagle_managers:
            native_manager.num_cached_block[request_id] = len(
                native_manager.req_to_blocks[request_id])
        self._v4_pd_tail_pending[request_id] = (
            native, request, eagle_managers, prior_cached_counts)
        self._pd_reserved_requests[request_id] = (native, request)
        self._v4_pd_pending_imports.pop(request_id)

    def complete_v4_pd_tail_bootstrap(self, request_id):
        if not isinstance(request_id, str) or not request_id:
            raise TypeError("V4 PD tail completion requires a request ID")
        if request_id not in self._v4_pd_tail_pending:
            raise ValueError("V4 PD tail completion has no pending bootstrap")
        native, request, eagle_managers, prior_cached_counts = (
            self._v4_pd_tail_pending[request_id])
        if request_id not in self._accepted_request_ids:
            raise RuntimeError(
                "V4 PD tail bootstrap cannot complete before native admission")
        scheduled = any(any(
            row.request_id == request_id for row in step.schedule.requests)
            for step, _ in self._pending)
        if not scheduled:
            raise RuntimeError(
                "V4 PD tail bootstrap requires its actual pending source step")
        for native_manager, prior in zip(
                eagle_managers, prior_cached_counts, strict=True):
            native_manager.num_cached_block[request_id] = prior
        self.scheduler.kv_cache_manager.coordinator.cache_blocks(
            native, request.input_tokens)
        self._v4_pd_tail_pending.pop(request_id)

    def add_requests(self, requests: tuple[RequestSpec, ...]) -> None:
        if self._hbframe_state is not None and any(request.prefix_hit_tokens for request in requests):
            raise ValueError("HBFrame vLLM requires native token identity for a reusable KV prefix")
        for request in requests:
            self.add_request(request)

    def drain_steps(
        self,
        max_steps: int,
    ) -> tuple[tuple[BackendStep, ...], bool]:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("vLLM tail batch size must be an integer")
        if max_steps < 1:
            raise ValueError("vLLM tail batch size must be positive")
        steps = []
        pending = [step for step, _ in self._pending]
        while len(steps) < max_steps and self.has_work():
            if len(pending) < self.config.scheduler_pipeline_depth:
                step = self.plan_step(0.0)
                if step is None:
                    if not pending:
                        raise RuntimeError(
                            "vLLM tail has work but plan_step returned no step")
                    break
                steps.append(step)
                pending.append(step)
            else:
                self.complete_step(
                    pending.pop(0),
                    0.0,
                    execute_model=False,
                    execute_transfers=False,
                    sample_tokens=False,
                )
        has_more = bool(self._deferred_requests) or self.scheduler.has_unfinished_requests()
        while pending and not has_more:
            self.complete_step(
                pending.pop(0),
                0.0,
                execute_model=False,
                execute_transfers=False,
                sample_tokens=False,
            )
        return tuple(steps), self.has_work()

    def pending_step_ids(self) -> tuple[str, ...]:
        return tuple(step.schedule.step_id for step, _ in self._pending)

    def hbframe_update_state(self, state):
        if self._hbframe_state is None:
            raise ValueError("vLLM HBFrame tier state requires the tiered Scheduler")
        return self._hbframe_state.update_state(state)

    def hbframe_complete_transfer(self, uid):
        if self._hbframe_state is None:
            raise ValueError("vLLM HBFrame transfer completion requires the tiered Scheduler")
        return self._hbframe_state.complete_transfer(uid)

    def take_hbframe_schedule(self):
        if self._hbframe_state is None:
            raise ValueError("vLLM HBFrame schedule data requires the tiered Scheduler")
        return self._hbframe_state.take_schedule()

    def plan_step(self, virtual_time_s: float) -> BackendStep | None:
        seen = set()
        while True:
            self._empty_preemption_ids = ()
            if len(self._kv_group_geometry) != 1:
                step = self._plan_step_once(virtual_time_s)
            else:
                with _check_scheduled_blocks(self._scheduled_block_checks):
                    step = self._plan_step_once(virtual_time_s)
            if step is not _EMPTY_NATIVE_PREEMPTION_PROGRESS:
                return step
            preempted = set(self._empty_preemption_ids)
            if (not preempted or not preempted.issubset(self._requests)
                    or seen.intersection(preempted)):
                raise RuntimeError("native empty preemption control did not advance")
            seen.update(preempted)

    def _async_transcript(self, request: RequestSpec) -> _AsyncTranscript | tuple[int, ...]:
        prompt, output = request.prompt_token_ids, request.output_token_ids
        if type(prompt) is not tuple or type(output) is not tuple or _BYPASS_REUSE.get():
            return prompt + output
        request_id = request.request_id
        if request_id in self._async_transcripts:
            previous = self._async_transcripts[request_id]
            if previous.prompt is prompt and previous.output is output:
                return previous
        transcript = _AsyncTranscript(prompt, output, self._read_native_tokens)
        self._async_transcripts[request_id] = transcript
        return transcript

    def _fixed_name_status_type(self):
        """Share adjacent names only for the native, unmodified IntEnum."""
        cls = self._request_status_type
        if cls is None or _BYPASS_REUSE.get():
            return None
        fields = vars(cls)
        return cls if "name" not in fields and "__getattribute__" not in fields else None

    def _unallocated_waiting(self, tail, leading, missing_tail):
        """Prove both the native progress and the absence of allocated pages."""
        request_type = self._native_request_type
        status_type = self._fixed_name_status_type()
        if request_type is None or status_type is None or request_type.__bases__ != (object,):
            return None
        checks = source_checks()
        waiting = status_type.WAITING
        if checks is None or waiting.name != "WAITING":
            return None
        # Inspect only plain fields ahead of the per-row page read. A
        # descriptor, missing field or changed value needs ordered validation.
        ids = checks.uniform_labels(tail, request_type, "request_id", (
            ("status", waiting), ("num_computed_tokens", 0),
            ("spec_token_ids", []), ("num_output_placeholders", 0)))
        if ids is None:
            return None
        rows = dict.fromkeys(ids, waiting.name)
        # With key views on both sides, disjointness can scan the smaller
        # active table even when the waiting tail spans thousands of rows.
        waiting_ids = rows.keys()
        if (len(rows) == len(ids) and all(type(key) is str for key in leading)
                and leading.keys().isdisjoint(waiting_ids) and missing_tail(waiting_ids)):
            return rows
        return None

    def _running_inputs(self, rows, status_type, checked_prefix):
        """Read live progress for a uniform running batch without drafts."""
        request_type = self._native_request_type
        if (request_type is None or status_type is None or "RUNNING" not in vars(status_type)
                or "num_computed_tokens" in vars(request_type)
                or "num_output_placeholders" in vars(request_type)):
            return None
        checks = source_checks()
        running = status_type.RUNNING
        name = running.name
        if checks is None or name != "RUNNING":
            return None
        ids = checks.uniform_labels(rows, request_type, "request_id", (
            ("status", running), ("spec_token_ids", [])))
        if ids is None:
            return None
        progress = {}
        try:
            for rid, row in zip(ids, rows, strict=True):
                computed = row.num_computed_tokens
                placeholders = row.num_output_placeholders
                if type(computed) is not int or type(placeholders) is not int:
                    return None
                progress[rid] = computed, (), placeholders
        except AttributeError:
            # Preserve the first contract failure in the ordered walk.
            return None
        if len(progress) != len(ids):
            return None
        blocks = checked_prefix(ids)
        if len(blocks) == len(ids):
            return dict.fromkeys(ids, name), progress, blocks, set()
        return None

    def _decision_inputs(self, decision_scope):
        # Snapshot the three progress fields together before schedule().
        # The scheduler can change the counts and edit the draft list in place.
        status_type = self._fixed_name_status_type()
        read_blocks, split, missing_tail, checked = self._decision_block_reader(with_tail=True)
        # A full running prefix can also be followed by waiting requests.
        # The table length only proposes a boundary. Read every prefix row
        # and page before treating the remainder as possible unallocated work.
        running = None
        if checked is not None and split <= len(decision_scope):
            running = self._running_inputs(decision_scope[:split], status_type, checked)
        if running is not None:
            if split == len(decision_scope):
                return running
            status_before_native, progress_before_native, blocks_before_native, reloaded_preemptions = running
            remaining = islice(decision_scope, split, None)
        else:
            status_before_native = {}
            progress_before_native = {}
            blocks_before_native = {}
            reloaded_preemptions = set()
            remaining = decision_scope
        previous_status = None
        tail_start = decision_scope[split] if split is not None and split < len(decision_scope) else None
        for native in remaining:
            if native is tail_start and len(status_before_native) == split:
                waiting = self._unallocated_waiting(decision_scope[split:], status_before_native, missing_tail)
                if waiting is not None:
                    status_before_native.update(waiting)
                    # Filling the ordered table and overwriting its prefix
                    # visits the prefix twice and the suffix just once.
                    if len(waiting) > 2 * len(progress_before_native):
                        progress = dict.fromkeys(status_before_native, _WAITING_PROGRESS)
                        progress.update(progress_before_native)
                        blocks = dict.fromkeys(status_before_native, _UNALLOCATED_GROUP)
                        blocks.update(blocks_before_native)
                        return status_before_native, progress, blocks, reloaded_preemptions
                    progress_before_native.update(dict.fromkeys(waiting, _WAITING_PROGRESS))
                    blocks_before_native.update(dict.fromkeys(waiting, _UNALLOCATED_GROUP))
                    break
            request_id = native.request_id
            if type(request_id) is not str or not request_id:
                _vllm_request_id(request_id)
            if request_id in status_before_native:
                raise RuntimeError("vLLM decision scope contains duplicate request IDs")
            member = native.status
            if member is not previous_status or type(member) is not status_type:
                status = member.name
                previous_status = member
            status_before_native[request_id] = status
            # 0.30 can promote a completed reload to PREEMPTED and then
            # RUNNING inside schedule(), or fail allocation and leave it
            # PREEMPTED. Both require the real pre-schedule identity.
            if (self._modeled_simple_cpu_offload_enabled
                    and status == "WAITING_FOR_REMOTE_KVS"
                    and native.num_preemptions > 0
                    and request_id in self.scheduler.finished_recving_kv_req_ids):
                reloaded_preemptions.add(request_id)
            computed = native.num_computed_tokens
            if type(computed) is not int:
                _vllm_integer(computed, "computed token count before schedule")
            blocks_before_native[request_id] = read_blocks(request_id, observer=self._kv_observer)
            drafts = native.spec_token_ids
            proposal = () if type(drafts) is list and not drafts else tuple(
                _vllm_integer(token_id, "MTP proposed token ID")
                for token_id in drafts)
            placeholders = native.num_output_placeholders
            if type(placeholders) is not int:
                _vllm_integer(placeholders, "output placeholder count before schedule")
            progress_before_native[request_id] = computed, proposal, placeholders
        return status_before_native, progress_before_native, blocks_before_native, reloaded_preemptions

    def _still_unallocated(self, first_id, progress, blocks, requests, waiting):
        """Recheck the remaining ordered suffix against live post-schedule rows."""
        checks = source_checks()
        request_type = self._native_request_type
        if (checks is None or type(requests) is not dict or type(progress) is not dict
                or type(blocks) is not dict or len(blocks) != len(progress)
                or request_type is None or request_type.__bases__ != (object,)):
            return False
        scheduler = type(self.scheduler)
        if (scheduler.__getattribute__ is not object.__getattribute__
                or any("requests" in vars(cls) or "__getattr__" in vars(cls) for cls in scheduler.__mro__)):
            return False

        # Only the verified waiting suffix carries the progress marker.
        # The allocation table was read independently after schedule().
        ids = tuple(progress)
        if not checks.same_prefix(tuple(blocks), ids):
            return False
        start = ids.index(first_id)
        tail = ids[start:]
        if (not checks.same_prefix(tuple(progress.values())[start:], (_WAITING_PROGRESS,) * len(tail))
                or not checks.same_prefix(tuple(blocks.values())[start:], (_UNALLOCATED_GROUP,) * len(tail))):
            return False
        # Re-read the current table by ID, including replacements made
        # inside schedule(). Missing or custom keys require the ordered walk.
        return checks.uniform_labels(tail, request_type, "request_id", (
            ("status", waiting), ("num_computed_tokens", 0)), requests) == tail

    def _decision_outcomes(self, status_before_native, progress_before_native, blocks_before_native,
                           reloaded_preemptions, blocks_after_native, read_blocks):
        """Re-read every request and validate all transitions after schedule()."""
        status_type = self._fixed_name_status_type()
        waiting = None
        observer = self._kv_observer
        if (status_type is not None and self._modeled_simple_cpu_offload_enabled
                and progress_before_native and next(reversed(progress_before_native.values())) is _WAITING_PROGRESS
                and type(observer) is NativeBlockObserver and "remember" not in vars(observer)
                and NativeBlockObserver.remember is _REMEMBER_PAGES and _REMEMBER_PAGES.__code__ is _REMEMBER_CODE
                and status_type.WAITING.name == "WAITING"):
            # A verified queue suffix makes repeated values common. Initialize
            # the ordered result from the current enum, then check every row.
            waiting = status_type.WAITING
            status_after_native = dict.fromkeys(progress_before_native, waiting.name)
            computed_after_native = dict.fromkeys(progress_before_native, 0)
        else:
            status_after_native = {}
            computed_after_native = {}
        preempted_request_ids = []
        retained_preempted_request_ids = []
        previous_status = None
        checked_suffix = False
        for request_id, progress in progress_before_native.items():
            requests = self.scheduler.requests
            if request_id not in requests:
                raise RuntimeError(
                    "vLLM removed a request during schedule() before model "
                    f"output: {request_id!r}")
            native_request = requests[request_id]
            computed_after = native_request.num_computed_tokens
            if type(computed_after) is not int:
                _vllm_integer(computed_after, "computed token count after schedule")
            member = native_request.status
            computed_before = progress[0]
            if (member is waiting and waiting is not None and progress is _WAITING_PROGRESS
                    and computed_after is computed_before and self._kv_observer is observer
                    and blocks_after_native[request_id] is _UNALLOCATED_GROUP):
                # The post-schedule allocation was independently checked.
                # An empty immutable group records no page positions.
                if not checked_suffix:
                    checked_suffix = True
                    if self._still_unallocated(request_id, progress_before_native, blocks_after_native,
                                               requests, waiting):
                        break
                continue
            if member is not previous_status or type(member) is not status_type:
                status_name = member.name
                previous_status = member
            status_after_native[request_id] = status_name
            computed_after_native[request_id] = computed_after
            if not self._modeled_simple_cpu_offload_enabled:
                blocks_after_native[request_id] = read_blocks(request_id, observer=self._kv_observer)
            if self._kv_observer is not None:
                self._kv_observer.remember(request_id, blocks_after_native[request_id])
            newly_preempted = (
                status_before_native[request_id] != "PREEMPTED"
                and request_id not in reloaded_preemptions
                and status_name == "PREEMPTED"
            )
            if computed_after < computed_before:
                if status_name != "PREEMPTED" or computed_after != 0:
                    raise RuntimeError(
                        "vLLM regressed computed tokens without canonical "
                        f"recompute preemption for {request_id!r}: "
                        f"before={computed_before}, after={computed_after}, "
                        f"status_before={status_before_native[request_id]!r}, "
                        f"status_after={status_name!r}, "
                        f"blocks_before={blocks_before_native[request_id]}, "
                        f"blocks_after={blocks_after_native[request_id]}")
                newly_preempted = True
            if newly_preempted:
                if any(blocks_after_native[request_id]):
                    if self._hbframe_state is None:
                        raise RuntimeError(
                            "vLLM preempted request retained KV blocks: "
                            f"{request_id!r}")
                    if computed_after != computed_before or blocks_after_native[request_id] != blocks_before_native[request_id]:
                        raise RuntimeError("HBFrame retained preemption changed its computed KV prefix")
                    retained_preempted_request_ids.append(request_id)
                preempted_request_ids.append(request_id)
                self._prefix_replay_active[request_id] = False
        return status_after_native, computed_after_native, preempted_request_ids, retained_preempted_request_ids

    def _draft_context_limit(self):
        """The effective limit used for the runner's batch-wide proposal guard."""
        speculative_config = self.vllm_config.speculative_config
        if speculative_config is None:
            raise RuntimeError("effective vLLM MTP config disappeared")
        draft = speculative_config.draft_model_config
        if draft is None:
            raise RuntimeError("effective vLLM MTP draft model disappeared")
        limit = draft.max_model_len
        if limit is None:
            limit = self.vllm_config.model_config.max_model_len
        return _vllm_integer(limit, "MTP drafter max model length")

    def _plan_step_once(self, virtual_time_s: float) -> Any:
        if (self.scheduler_config.simple_cpu_offload_bytes_per_rank is not None
                and not self._modeled_simple_cpu_offload_enabled):
            raise NotImplementedError(
                "0.30 SimpleCPU offload needs modeled connector store/load metadata and transfer completion before request execution")
        if (not self._mtp_request_scope_validated
                and self.scheduler_config.mtp_acceptance_policy in ("fixed_count", "token_prefix")
                and self.scheduler_config.request_stream_sha256 is not None):
            accepted_requests = RequestStream(self._accepted_requests)
            _validate_fixed_count_mtp_submitted_requests(
                self.scheduler_config.request_stream_sha256,
                accepted_requests,
            )
            self._mtp_request_scope_validated = True
        self._materialize_waiting_prefix()
        if not self.has_work():
            return None
        if (self._modeled_simple_cpu_offload_enabled and self._pending_kv_transfers
                and not self._pd_load_submission and not self.scheduler.has_unfinished_requests()
                and not self.scheduler.connector.scheduler_manager._pending_finished_stores):
            # has_pending_push_work also covers copies already dispatched.
            # Poll those at their physical completion event. Calling schedule
            # just to poll would let Lazy select new optional stores forever
            # when a small Host pool keeps evicting the preceding batch.
            return None

        if self._hbframe_state is not None:
            self._hbframe_state.begin_schedule()
            decision_scope = tuple(self.scheduler.requests.values())
        elif self._modeled_simple_cpu_offload_enabled:
            # Async receivers do not count as RUNNING, so native schedule()
            # can skip/promote more waiting entries than max_requests. Snapshot
            # all actually admitted candidates, including skipped receivers.
            decision_scope = (tuple(self.scheduler.running)
                + tuple(self.scheduler.waiting) + tuple(self.scheduler.skipped_waiting))
        else:
            decision_scope = tuple(self.scheduler.running) + tuple(islice(
                self.scheduler.waiting,
                self.config.max_requests,
            ))
        (status_before_native, progress_before_native, blocks_before_native,
         reloaded_preemptions) = self._decision_inputs(decision_scope)
        plan_started_ns = (
            time.perf_counter_ns()
            if self._service_measurement_samples is not None else None)
        guarded_terminal_requests = []
        if self.scheduler_config.async_terminal_guard_source is not None:
            # The versioned RUNNING loop skips a request whose
            # pending async output already guarantees max_tokens.  The
            # pinned 0.11 Scheduler lacks that branch.  Suppress only its
            # one-token, no-MTP terminal placeholder during schedule();
            # restore the native request before output processing.
            for native_request in self.scheduler.running:
                pending = native_request.num_output_placeholders
                if (pending > 0
                        and native_request.num_computed_tokens + 2 - pending
                        >= native_request.num_prompt_tokens
                        + native_request.max_tokens):
                    if (pending != 1
                            or native_request.num_tokens_with_spec
                            != native_request.num_computed_tokens):
                        raise NotImplementedError(
                            "vLLM terminal guard bridge encountered "
                            "an unsupported pending-output state")
                    guarded_terminal_requests.append(native_request)
        try:
            for native_request in guarded_terminal_requests:
                native_request.num_output_placeholders = 0
            native_output = self.scheduler.schedule()
        finally:
            for native_request in guarded_terminal_requests:
                native_request.num_output_placeholders = 1
        if any(native_request.request_id in native_output.num_scheduled_tokens
               for native_request in guarded_terminal_requests):
            raise RuntimeError(
                "vLLM terminal guard did not suppress a terminal row")
        blocks_after_native = {}
        read_blocks = None
        if self._modeled_simple_cpu_offload_enabled:
            from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata
            decision_scope_ids = tuple(status_before_native)
            meta = native_output.kv_connector_metadata
            if not isinstance(meta, SimpleCPUOffloadMetadata):
                raise TypeError("native SimpleCPU Scheduler returned unexpected metadata")
            # The event builders only observe native state. Share the checked
            # post-schedule tables with the subsequent decision validation.
            blocks_after_native = self._decision_block_snapshot(decision_scope_ids)
            load_events = (self._simple_cpu_load_events(meta, blocks_after_native)
                           if meta.load_event >= 0 else ())
            store_events = self._simple_cpu_store_events(native_output, blocks_after_native)
            self._record_kv_transfers(meta, load_events, store_events)
            self._pd_load_submission.difference_update(event.request_id for event in load_events)
        else:
            read_blocks = self._decision_block_reader()
            load_events = []
            store_events = ()
        if plan_started_ns is not None:
            plan_finished_ns = time.perf_counter_ns()
            self._service_measurement_samples["schedule_ns"].append(plan_finished_ns - plan_started_ns)
            if "schedule_start_ns" in self._service_measurement_samples:
                self._service_measurement_samples["schedule_start_ns"].append(plan_started_ns)
                self._service_measurement_samples["schedule_end_ns"].append(plan_finished_ns)
        (status_after_native, computed_after_native, preempted_request_ids,
         retained_preempted_request_ids) = self._decision_outcomes(
            status_before_native, progress_before_native, blocks_before_native, reloaded_preemptions,
            blocks_after_native, read_blocks)
        if self._kv_observer is not None:
            self._kv_observer.decision(native_output, status_before_native, status_after_native,
                                       load_events, store_events, preempted_request_ids)
        cached_request_ids = tuple(
            _vllm_request_id(request_id)
            for request_id in native_output.scheduled_cached_reqs.req_ids)
        resumed_request_ids = _resumed_native_request_ids(
            native_output.scheduled_cached_reqs, cached_request_ids,
            self.scheduler_config.scheduler_version)
        scheduled_counts = {}
        for request_id, count in native_output.num_scheduled_tokens.items():
            normalized_id = _vllm_request_id(request_id)
            if normalized_id in scheduled_counts:
                raise ValueError(
                    f"vLLM returned duplicate request ID {normalized_id!r}")
            scheduled_counts[normalized_id] = _vllm_integer(
                count, "scheduled token count")
        if self._hbframe_state is not None:
            self._hbframe_state.publish_schedule(
                native_output, preempted_request_ids, retained_preempted_request_ids, status_before_native)
            if not scheduled_counts:
                # The native scheduler may have performed reclaim or moved
                # requests to its blocked queue without issuing model work.
                self.scheduler.update_from_output(native_output, _fake_model_runner_output(
                    native_output, {}, self.scheduler_config.dummy_token_id))
                return None
        if not scheduled_counts:
            if (preempted_request_ids
                    and self.scheduler_config.scheduler_version == "0.30.0"
                    and not (load_events or store_events)):
                releases = tuple(event for request_id in preempted_request_ids
                    for event in self._capacity_events(request_id,
                        KVCacheAction.RELEASE, blocks_before_native[request_id],
                        blocks_after_native[request_id]))
                if not releases:
                    raise RuntimeError("empty native preemption freed no KV capacity")
                if set(preempted_request_ids).intersection(self._unpublished_empty_preemptions):
                    raise RuntimeError("native empty preemption repeated before model progress")
                self._empty_preemption_releases.extend(releases)
                self._unpublished_empty_preemptions.extend(preempted_request_ids)
                self._empty_preemption_ids = tuple(preempted_request_ids)
                # v0.30 skips WAITING after any RUNNING preemption. Repeat
                # only this proven state transition, at the same virtual time.
                return _EMPTY_NATIVE_PREEMPTION_PROGRESS
            if (self._pending or self._pd_retained_blocks) and not (load_events or store_events):
                # EngineCore can ask the Scheduler for another batch while an
                # earlier executor future is still outstanding.  An empty
                # decision is the source state machine's signal to wait for
                # the oldest future; it does not consume another slot.
                return None
            if self._pd_reserved_requests and not (load_events or store_events):
                if not self.config.is_decode_only:
                    raise RuntimeError("PD destination capacity wait requires a decode pool")
                # These blocks belong to already reserved, in-transit
                # handoffs. Only their real dispatch/completion can unblock
                # the native waiting queue; the multi-pool event owner must
                # provide that cause or report its ordinary deadlock.
                return None
            if self._modeled_simple_cpu_offload_enabled:
                if not load_events and not any(
                        event.action is KVCacheAction.STORE for event in store_events):
                    if self._pending_kv_transfers or not self.has_work():
                        return None
                    raise RuntimeError(
                        "native SimpleCPU returned empty work without a transfer: "
                        f"pool={self.config.pool_name}, decision_scope={decision_scope_ids}")
                cache_events = []
                for request_id in sorted({event.request_id for event in load_events} - self._pd_load_pending):
                    cache_events.extend(self._capacity_events(request_id,
                        KVCacheAction.ALLOCATE, blocks_before_native[request_id],
                        blocks_after_native[request_id]))
                if load_events:
                    cache_events = self._without_shared_load_allocations(cache_events, tuple(load_events))
                if self._prefix_admission is not None:
                    cache_events[:0] = self._prefix_admission.take_events()
                cache_events.extend(load_events)
                cache_events.extend(store_events)
                # The first real executor work following an empty
                # preemption may itself be a reload. Publish its releases
                # before reallocation, keeping STORE sources through their
                # own copy intent.
                preempted_request_ids, releases = self._preemption_step_payload(
                    preempted_request_ids, blocks_before_native, blocks_after_native)
                storing = {e.request_id for e in store_events if e.action is KVCacheAction.STORE}
                cache_events[:0] = [e for e in releases if e.request_id not in storing]
                cache_events.extend(e for e in releases if e.request_id in storing)
                schedule = ScheduleStep(
                    step_id=f"{self.config.pool_name}:vllm:{self._step_index}",
                    pool_name=self.config.pool_name, requests=(),
                    preempted_request_ids=tuple(preempted_request_ids),
                    attention_kv_layout=self.attention_kv_layout,
                    transfer_only=True)
                step = BackendStep(
                    schedule, kv_cache_events=tuple(cache_events), generated_tokens={},
                    scheduler_plan_cpu_s=self._scheduler_host_service_s(schedule, "plan"))
                self._pending.append((step, native_output))
                self._empty_preemption_releases.clear()
                self._unpublished_empty_preemptions.clear()
                self._step_index += 1
                return step
            raise RuntimeError(
                "vLLM Scheduler returned an empty step while work remains: "
                f"pool={self.config.pool_name!r}, role={self.config.role!r}")
        preempted_request_ids, preemption_releases = self._preemption_step_payload(
            preempted_request_ids, blocks_before_native, blocks_after_native)
        for rid in preempted_request_ids:
            if rid in self._k3_committed:
                del self._k3_committed[rid]
        if not scheduled_counts.keys() <= status_before_native.keys():
            untracked_scheduled_ids = scheduled_counts.keys() - status_before_native.keys()
            raise RuntimeError(
                "vLLM scheduled requests outside the bounded decision scope: "
                f"{sorted(untracked_scheduled_ids)!r}")
        scheduled_spec_tokens = {}
        scheduled_padding_tokens = {}
        if self.scheduler_config.emit_glm_mtp_source_inputs:
            self._zero_draft_rows.difference_update(preempted_request_ids)
        for request_id, token_ids in (
                native_output.scheduled_spec_decode_tokens.items()):
            normalized_id = _vllm_request_id(request_id)
            if normalized_id in scheduled_spec_tokens:
                raise ValueError(
                    "vLLM returned duplicate speculative request ID "
                    f"{normalized_id!r}")
            if normalized_id not in scheduled_counts:
                raise RuntimeError(
                    "vLLM returned speculative tokens for an unscheduled "
                    f"request: {normalized_id!r}")
            normalized_tokens = tuple(
                _vllm_integer(token_id, "MTP verified token ID")
                for token_id in token_ids
            )
            _, proposed_tokens, _ = progress_before_native[normalized_id]
            # Scheduler.schedule (0.30) may pad any newly admitted single
            # anchor, including a prefix-hit prompt tail and a resumed row.
            # Require the native placeholder IDs and exact token boundary.
            new_anchor = (
                self.scheduler_config.scheduler_version == "0.30.0"
                and not proposed_tokens
                and normalized_tokens == (-1,) * len(normalized_tokens)
                and len(normalized_tokens) == self.scheduler_config.mtp_num_speculative_tokens)
            # A length-guarded GPUModelRunner publishes zero placeholders
            # to the synchronous Scheduler. They may be clipped at the
            # model limit. Never infer this state from a token value alone.
            cleared = (self.scheduler_config.emit_glm_mtp_source_inputs
                       and normalized_id in self._zero_draft_rows)
            if cleared and (proposed_tokens != (0,) * self.scheduler_config.mtp_num_speculative_tokens
                            or normalized_tokens != proposed_tokens[:len(normalized_tokens)]):
                raise RuntimeError("guarded GLM draft tokens disagree with the Scheduler")
            padding = (
                (new_anchor or cleared) and bool(normalized_tokens)
                and scheduled_counts[normalized_id] == len(normalized_tokens) + 1
                and computed_after_native[normalized_id]
                    == self.scheduler.requests[normalized_id].num_tokens + len(normalized_tokens))
            if padding:
                if self.scheduler_config.mtp_acceptance_replay is not None:
                    raise NotImplementedError("MTP replay schema does not represent native padding rows")
                scheduled_padding_tokens[normalized_id] = len(normalized_tokens)
            elif normalized_tokens != proposed_tokens[:len(normalized_tokens)]:
                raise RuntimeError(
                    "vLLM scheduled speculative tokens are not a prefix of "
                    f"the installed proposal for {normalized_id!r}")
            scheduled_spec_tokens[normalized_id] = normalized_tokens
        if (self.scheduler_config.mtp_num_speculative_tokens == 0
                and scheduled_spec_tokens):
            raise RuntimeError(
                "vLLM scheduled speculative tokens while MTP is disabled")
        if self.scheduler_config.mtp_num_speculative_tokens:
            effective_drafter_max_model_len = self._draft_context_limit()
            max_scheduled_sequence_length = max(
                computed_after_native[request_id]
                for request_id in scheduled_counts)
            mtp_drafter_executes = (
                max_scheduled_sequence_length
                + self.scheduler_config.mtp_num_speculative_tokens
                <= effective_drafter_max_model_len
            )
        else:
            mtp_drafter_executes = False
        replay_step = None
        replay = self.scheduler_config.mtp_acceptance_replay
        if replay is not None:
            replay_step = replay.step_for(self._step_index)
            actual_step_id = (
                f"{self.config.pool_name}:vllm:{self._step_index}")
            if replay_step.step_id != actual_step_id:
                raise RuntimeError(
                    "MTP acceptance replay step ID disagrees with the native "
                    f"Scheduler: expected={replay_step.step_id!r}, "
                    f"actual={actual_step_id!r}")
            selected_request_ids = tuple(scheduled_counts)
            if replay_step.selected_request_ids != selected_request_ids:
                raise RuntimeError(
                    "MTP acceptance replay selected request order disagrees "
                    f"with the native Scheduler: "
                    f"expected={replay_step.selected_request_ids}, "
                    f"actual={selected_request_ids}")
            if (replay_step.preempted_request_ids
                    != tuple(preempted_request_ids)):
                raise RuntimeError(
                    "MTP acceptance replay preempted requests disagree with "
                    f"the native Scheduler: "
                    f"expected={replay_step.preempted_request_ids}, "
                    f"actual={tuple(preempted_request_ids)}")
            if replay_step.mtp_drafter_executed != mtp_drafter_executes:
                raise RuntimeError(
                    "MTP acceptance replay drafter execution disagrees with "
                    f"the native Scheduler at step {self._step_index}")
        if (self.scheduler_config.scheduler_version == "0.30.0"
                and self.scheduler.use_v2_model_runner):
            # Pinned Scheduler.schedule moves resumed requests into
            # scheduled_new_reqs for MRV2 and clears its cached resume set.
            # Preserve the native PREEMPTED transition rather than treating
            # a freshly transferred worker record as a newly arrived request.
            resumed_request_ids = _vllm030_v2_resumed_request_ids(
                native_output.scheduled_new_reqs, resumed_request_ids,
                status_before_native, reloaded_preemptions)
        resumed_set = set(resumed_request_ids)
        scheduled_ids = scheduled_counts.keys()
        if resumed_set and not resumed_set.issubset(scheduled_ids):
            raise RuntimeError(
                "vLLM marked an unscheduled request as resumed from preemption")
        for request_id in resumed_request_ids:
            if status_before_native[request_id] != "PREEMPTED" and request_id not in reloaded_preemptions:
                raise RuntimeError(
                    "vLLM resumed flag lacks a PREEMPTED source state for "
                    f"{request_id!r}")
            if status_after_native[request_id] != "RUNNING":
                raise RuntimeError(
                    "vLLM resumed request did not return to RUNNING: "
                    f"{request_id!r}")
        transitioned_to_running = {
            request_id
            for request_id in scheduled_counts
            if (status_before_native[request_id] == "PREEMPTED" or request_id in reloaded_preemptions)
            and status_after_native[request_id] == "RUNNING"
        }
        if transitioned_to_running != resumed_set:
            raise RuntimeError(
                "vLLM resumed flags disagree with native request states: "
                f"flags={sorted(resumed_set)}, "
                f"states={sorted(transitioned_to_running)}")
        proven_resumed_preemptions = tuple(
            request_id for request_id in self._unpublished_empty_preemptions
            if request_id in resumed_set
        )
        preempted_scheduled_ids = scheduled_ids & preempted_request_ids
        if preempted_scheduled_ids != set(proven_resumed_preemptions):
            raise RuntimeError(
                "only a previously unpublished native empty preemption may "
                "resume in the folded executor step: "
                f"overlap={sorted(preempted_scheduled_ids)}, "
                f"folded_resumes={sorted(proven_resumed_preemptions)}")

        scheduled_requests = []
        generated_tokens = {}
        finished_request_ids = []
        cache_events = list(preemption_releases)
        # One worker role and one draft launch decision cover this batch.
        # Each row still owns its proposed, verified and accepted counts.
        prefill_only = self.config.is_prefill_only
        decode_only = self.config.is_decode_only
        token_prefix = self.scheduler_config.prefix_cache_mode == "token_ids"
        draft_depth = self.scheduler_config.mtp_num_speculative_tokens
        proposer_tokens = draft_depth if mtp_drafter_executes else 0
        # A uniform non-windowed cache can publish its physical page observation
        # on ordinary rows. Hybrid layouts keep their typed source metadata.
        publish_blocks = (len(self._kv_group_geometry) == 1 and not self._sliding_cache_groups[0]
                          and draft_depth == 0)
        block_size = self._kv_group_geometry[0][0] if publish_blocks else 0
        block_count = self.config.num_kv_blocks if publish_blocks else 0
        rows = _ScheduledRequestBatch(source_checks() if publish_blocks and len(scheduled_counts) > 1 else None)
        for request_id, count in scheduled_counts.items():
            if count <= 0:
                raise ValueError(
                    f"vLLM scheduled non-positive token count for {request_id!r}")
            request = self._requests[request_id]
            if request_id not in self.scheduler.requests:
                raise RuntimeError(f"vLLM lost scheduled request {request_id!r}")
            native_request = self.scheduler.requests[request_id]

            computed_after_schedule = computed_after_native[request_id]
            computed_before_schedule = computed_after_schedule - count
            if computed_before_schedule < 0:
                raise ValueError(
                    f"vLLM computed-token count regressed for {request_id!r}: "
                    f"after={computed_after_schedule}, scheduled={count}")
            content_hit = 0
            initial_prefix_state = (status_before_native[request_id] == "WAITING"
                or ((self._modeled_simple_cpu_offload_enabled or self._hbframe_state is not None)
                    and status_before_native[request_id] == "WAITING_FOR_REMOTE_KVS"
                    and status_after_native[request_id] == "RUNNING"
                    and request_id not in self._first_schedule))
            if token_prefix and not decode_only and (initial_prefix_state or request_id in resumed_set):
                if request.private_prefix is not None:
                    if initial_prefix_state and computed_before_schedule != self._scheduler_prefix_hit_tokens[request_id]:
                        raise RuntimeError("native prefix lookup disagrees with the declared private hit")
                elif initial_prefix_state:
                    content_hit = computed_before_schedule
                self._computed_high_watermark[request_id] = max(
                    self._computed_high_watermark[request_id], computed_before_schedule)
            computed_before, proposal, placeholders = progress_before_native[request_id]
            if (computed_before_schedule != computed_before
                    and not (token_prefix and computed_before == 0)):
                raise RuntimeError(
                    "vLLM scheduled-token base disagrees with native request "
                    f"state for {request_id!r}: "
                    f"before={computed_before}, "
                    f"derived={computed_before_schedule}")
            high_watermark = self._computed_high_watermark[request_id]
            if high_watermark < computed_before_schedule:
                raise RuntimeError(
                    "vLLM computed high-water mark regressed for "
                    f"{request_id!r}: high={high_watermark}, "
                    f"before={computed_before_schedule}")
            # Only the part of this positive-length interval below the
            # previous high-water mark is recomputation. Both endpoints
            # above are already checked against its start.
            recomputed_tokens = 0
            if high_watermark > computed_before_schedule:
                recomputed_tokens = (
                    min(computed_after_schedule, high_watermark)
                    - computed_before_schedule)
            prefix_replay_tokens = 0
            if self._prefix_replay_active[request_id]:
                scheduler_prefix_end = self._scheduler_prefix_hit_tokens[
                    request_id]
                trace_prefix_end = self._trace_prefix_hit_tokens[request_id]
                replay_start = max(
                    computed_before_schedule,
                    scheduler_prefix_end,
                )
                replay_end = min(
                    computed_after_schedule,
                    trace_prefix_end,
                )
                prefix_replay_tokens = max(0, replay_end - replay_start)
                if computed_after_schedule >= trace_prefix_end:
                    self._prefix_replay_active[request_id] = False
            prompt_tokens = request.input_tokens
            phase = (
                "prefill" if computed_before_schedule < prompt_tokens else "decode"
            )
            if phase == "prefill":
                input_tokens = min(
                    count, prompt_tokens - computed_before_schedule)
            elif phase == "decode":
                input_tokens = 0
            else:
                raise RuntimeError(f"vLLM produced unknown phase: {phase!r}")
            output_tokens = count - input_tokens
            first_schedule = request_id not in self._first_schedule
            generated_tokens[request_id] = 0

            before_blocks = blocks_before_native[request_id]
            after_blocks = blocks_after_native[request_id]
            if before_blocks != after_blocks:
                # Equal native snapshots already prove retention for every
                # group. Windowed groups may release slots as the window moves.
                for group_index, (before_group, after_group) in enumerate(
                        zip(before_blocks, after_blocks, strict=True)):
                    if (not self._sliding_cache_groups[group_index]
                            and after_group[:len(before_group)] != before_group):
                        raise RuntimeError(
                            "vLLM replaced retained KV blocks without preemption "
                            f"for {request_id!r}: before={before_blocks}, "
                            f"after={after_blocks}")
                if self._prepared_v4 or (self._prepared_k3 and self.scheduler_config.enable_prefix_caching):
                    cache_events.extend(self._capacity_events(
                        request_id, KVCacheAction.RELEASE, before_blocks, after_blocks))
                cache_events.extend(self._capacity_events(
                    request_id, KVCacheAction.ALLOCATE, before_blocks, after_blocks))

            if first_schedule:
                self._first_schedule.add(request_id)
                cached_tokens = min(computed_before_schedule, prompt_tokens)
                # The target delivered by P does not establish a local D hit.
                if cached_tokens and not (decode_only and (token_prefix or self._draft_validity is not None)):
                    cache_events.append(
                        self._cache_event(
                            request_id,
                            KVCacheAction.HIT,
                            0,
                            cached_tokens,
                        )
                    )
            if input_tokens:
                miss_start = min(computed_before_schedule, prompt_tokens)
                miss_end = miss_start + input_tokens
                if miss_end > prompt_tokens:
                    raise RuntimeError(
                        "vLLM prefill chunk exceeds the prompt boundary for "
                        f"{request_id!r}: start={miss_start}, end={miss_end}, "
                        f"prompt={prompt_tokens}")
                cache_events.append(
                    self._cache_event(
                        request_id,
                        KVCacheAction.MISS,
                        miss_start,
                        miss_end,
                    )
                )

            generation_boundary = _vllm_integer(
                native_request.num_tokens,
                "request token count before model output",
            )
            proposed_tokens = (0 if self.scheduler_config.emit_glm_mtp_source_inputs
                and request_id in self._zero_draft_rows else len(proposal))
            verified_tokens = (
                len(scheduled_spec_tokens[request_id])
                if request_id in scheduled_spec_tokens
                else 0
            )
            padding_tokens = (scheduled_padding_tokens[request_id]
                if request_id in scheduled_padding_tokens else 0)
            # 0.11 resumes via WAITING. Its retained draft IDs describe the
            # old attempt. Only a subsequent RUNNING step may verify drafts.
            if (request_id in resumed_set and verified_tokens
                    and self.scheduler_config.scheduler_version == "0.11.0"):
                raise RuntimeError(f"vLLM verified stale draft tokens on resume for {request_id!r}")
            if verified_tokens > proposed_tokens + padding_tokens:
                raise RuntimeError(
                    "vLLM verified more MTP tokens than were proposed for "
                    f"{request_id!r}")
            accepted_tokens = 0
            retained_proposed_tokens = len(native_request.spec_token_ids)
            next_proposed_tokens = retained_proposed_tokens
            raw_model_output_tokens = 0
            expected_replay_request = None
            if replay_step is not None:
                expected_replay_request = replay_step.request_for(request_id)
                actual_pre_acceptance_identity = (
                    request_id,
                    phase,
                    input_tokens,
                    output_tokens,
                    computed_before_schedule,
                    recomputed_tokens,
                    prefix_replay_tokens,
                    request_id in resumed_set,
                    self._trace_prefix_hit_tokens[request_id]
                    if first_schedule else 0,
                    self._scheduler_prefix_hit_tokens[request_id]
                    if first_schedule else 0,
                    proposed_tokens,
                    verified_tokens,
                    proposer_tokens,
                )
                if (expected_replay_request.pre_acceptance_identity
                        != actual_pre_acceptance_identity):
                    raise RuntimeError(
                        "MTP acceptance replay request identity disagrees "
                        f"with the native Scheduler at step {self._step_index} "
                        f"for {request_id!r}: "
                        f"expected={expected_replay_request.pre_acceptance_identity}, "
                        f"actual={actual_pre_acceptance_identity}")
            # The pinned model runner discards samples while the scheduled
            # sequence length is still behind Request.num_tokens.  This is
            # stricter than the prompt boundary during chunked recomputation.
            if computed_after_schedule >= generation_boundary:
                generated_before = (
                    len(native_request.output_token_ids)
                    + placeholders
                )
                if prefill_only:
                    logical_output_limit = min(1, request.output_tokens)
                else:
                    logical_output_limit = request.output_tokens
                # Even a zero-output request needs one native sample.
                native_output_limit = logical_output_limit if logical_output_limit > 1 else 1
                native_output_remaining = native_output_limit - generated_before
                model_remaining = (
                    (self.vllm_config.model_config.max_model_len
                     if self.scheduler_config.scheduler_version == "0.30.0"
                     else self.vllm_config.scheduler_config.max_model_len)
                    - generation_boundary
                )
                raw_output_capacity = (model_remaining if model_remaining < native_output_remaining
                                       else native_output_remaining)
                if raw_output_capacity <= 0:
                    if (not self.scheduler_config.async_scheduling
                            or placeholders <= 0
                            or native_output_remaining > 0):
                        raise RuntimeError(
                            "vLLM scheduled a generation boundary with no "
                            f"output capacity for {request_id!r}")
                    # AsyncScheduler may submit one more decode while the
                    # terminal token is still an unresolved output
                    # placeholder.  The model executes that step, but
                    # update_from_output drops its sample after the earlier
                    # future finishes and removes the request.
                    raw_generated_tokens = 1
                    raw_model_output_tokens = raw_generated_tokens
                    generated_tokens[request_id] = 0
                    next_proposed_tokens = 0
                else:
                    if padding_tokens:
                        accepted_tokens = 0
                    elif expected_replay_request is not None:
                        accepted_tokens = (
                            expected_replay_request.mtp_accepted_tokens)
                    elif (verified_tokens
                          and self.scheduler_config.mtp_acceptance_policy
                          == "maximum_entropy"):
                        assumption = (
                            self.scheduler_config.mtp_acceptance_assumption)
                        if assumption is None:
                            raise AssertionError(
                                "validated maximum-entropy assumption disappeared")
                        accepted_tokens = assumption.accepted_count(
                            step_id=(
                                f"{self.config.pool_name}:vllm:"
                                f"{self._step_index}"),
                            request_id=request_id,
                            proposed_tokens=verified_tokens,
                            output_tokens_before=(generated_before if assumption.sampling_key
                                == "request_output_prefix_v1" else None),
                        )
                    elif verified_tokens and self.scheduler_config.mtp_acceptance_policy == "token_prefix":
                        # Only the matching transcript prefix can commit. The next
                        # sample is the correction or the bonus, still uncomputed.
                        remaining = request.output_token_ids[generated_before:generated_before + verified_tokens]
                        for proposed, target in zip(scheduled_spec_tokens[request_id], remaining):
                            if proposed != target:
                                break
                            accepted_tokens += 1
                    elif verified_tokens:
                        accepted_tokens = min(
                            self.scheduler_config.mtp_fixed_accepted_tokens,
                            verified_tokens,
                        )
                    raw_generated_tokens = accepted_tokens + 1
                    raw_model_output_tokens = raw_generated_tokens
                    # Positive output limits already contributed to the
                    # capacity check. Only a native-only sample or a clipped
                    # speculative batch needs the logical limit again.
                    if logical_output_limit > 0 and raw_generated_tokens <= raw_output_capacity:
                        generated_tokens[request_id] = raw_generated_tokens
                    else:
                        generated_tokens[request_id] = min(
                            raw_generated_tokens,
                            max(0, logical_output_limit - generated_before),
                            model_remaining,
                        )
                    if raw_generated_tokens >= raw_output_capacity:
                        finished_request_ids.append(request_id)
                        next_proposed_tokens = 0
                    elif proposer_tokens:
                        next_proposed_tokens = proposer_tokens
            elif proposer_tokens:
                next_proposed_tokens = proposer_tokens

            if self.scheduler_config.speculative_method == "eagle3":
                if not mtp_drafter_executes:
                    raise NotImplementedError("K3 EAGLE3 requires room for the full draft at the context limit")
                if raw_model_output_tokens > generated_tokens[request_id]:
                    raise ValueError("K3 EAGLE3 requires the terminal correction or bonus ID before output clipping")
            if self.scheduler_config.speculative_method == "ngram":
                drafts = ()
                if raw_model_output_tokens and request_id not in finished_request_ids:
                    if not mtp_drafter_executes:
                        raise NotImplementedError("K3 ngram cannot model zero-filled drafts at the context limit")
                    visible = request.output_token_ids[generated_before:generated_before + raw_model_output_tokens]
                    drafts = self._ngram_proposal(native_request, visible)
                self._ngram_drafts[request_id] = drafts
                proposer_tokens = next_proposed_tokens = len(drafts)
            if draft_depth and (proposed_tokens or verified_tokens or padding_tokens or proposer_tokens):
                mtp_proposer_mode = "ngram" if self.scheduler_config.speculative_method == "ngram" else "padded"
                mtp_source_kind = (
                    "replay_observation"
                    if replay_step is not None
                    else "explicit_assumption"
                )
                mtp_source_id = (
                    self.scheduler_config.mtp_acceptance_source_id)
            else:
                mtp_proposer_mode = "disabled"
                mtp_source_kind = "disabled"
                mtp_source_id = "disabled"
            scheduled_requests.append(rows.make(
                request_id, computed_before_schedule, after_blocks if publish_blocks else (),
                ("phase", "input_tokens", "output_tokens",
                 "recomputed_tokens", "prefix_replay_tokens", "content_prefix_hit_tokens",
                 "resumed_from_preemption", "trace_prefix_hit_tokens", "scheduler_prefix_hit_tokens",
                 "raw_model_output_tokens", "mtp_proposed_tokens", "mtp_verified_tokens",
                 "mtp_padding_tokens", "mtp_accepted_tokens", "mtp_proposer_tokens",
                 "mtp_next_proposed_tokens", "mtp_proposer_mode",
                 "mtp_acceptance_source_kind", "mtp_acceptance_source_id",
                 "kv_block_size_tokens", "kv_block_count"),
                (phase, input_tokens, output_tokens,
                 recomputed_tokens, prefix_replay_tokens, content_hit,
                 request_id in resumed_set,
                 self._trace_prefix_hit_tokens[request_id] if first_schedule else 0,
                 self._scheduler_prefix_hit_tokens[request_id] if first_schedule else 0,
                 raw_model_output_tokens, proposed_tokens, verified_tokens,
                 padding_tokens, accepted_tokens, proposer_tokens,
                 next_proposed_tokens, mtp_proposer_mode,
                 mtp_source_kind, mtp_source_id,
                 block_size, block_count)))
            if computed_after_schedule > high_watermark:
                self._computed_high_watermark[request_id] = computed_after_schedule

        if load_events:
            # Native async receivers own their allocated GPU pages even while
            # absent from this decision's model rows. Publish that capacity now;
            # LOAD intents reserve/retire the copied blocks, without inventing
            # model tokens for those waiting receivers.
            receiver_ids = {event.request_id for event in load_events}
            for request_id in sorted(receiver_ids - set(scheduled_counts) - self._pd_load_pending):
                cache_events.extend(self._capacity_events(request_id,
                    KVCacheAction.ALLOCATE, blocks_before_native[request_id],
                    blocks_after_native[request_id]))
            cache_events = self._without_shared_load_allocations(
                cache_events, tuple(load_events))
            cache_events.extend(load_events)
        if self._prefix_admission is not None:
            cache_events[:0] = self._prefix_admission.take_events()
        cache_events.extend(store_events)
        for request_id in finished_request_ids:
            if not self._modeled_simple_cpu_offload_enabled:
                cache_events.extend(self._capacity_events(
                    request_id,
                    KVCacheAction.RELEASE,
                    blocks_after_native[request_id],
                    tuple(() for _ in blocks_after_native[request_id]),
                ))

        model_source_inputs = None
        if self.scheduler_config.dspark_source_inputs_by_step is not None:
            name=f"{self.config.pool_name}:vllm:{self._step_index}"
            frames=self.scheduler_config.dspark_source_inputs_by_step
            if name not in frames:
                raise ValueError("native DSpark Scheduler produced a step without an explicit source frame")
            model_source_inputs=frames[name]
            if len(scheduled_requests)!=1 or model_source_inputs.request_ids!=(scheduled_requests[0].request_id,):
                raise ValueError("native DSpark source currently requires one matching complete request")
        if self._prepared_k3:
            scheduled_requests.sort(key=lambda request: 0 if request.phase == "decode" else 1)
        schedule = ScheduleStep(
            step_id=f"{self.config.pool_name}:vllm:{self._step_index}",
            pool_name=self.config.pool_name,
            requests=tuple(scheduled_requests),
            finished_request_ids=tuple(finished_request_ids),
            preempted_request_ids=tuple(preempted_request_ids),
            attention_kv_layout=self.attention_kv_layout,
        )
        if self.scheduler_config.speculative_method == "dspark":
            from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import DSparkReplicaInputs, DSparkSourceInputs
            draft, sizes, target_group, draft_groups = self._dspark_cache_metadata
            if any(self._requests[request.request_id].output_token_ids is not None for request in schedule.requests):
                raise NotImplementedError("DSpark native source frame currently requires declared synthetic output feedback")
            declared = _fake_model_runner_output(native_output,
                {request.request_id: request.raw_model_output_tokens for request in schedule.requests}, self.scheduler_config.dummy_token_id)
            sampled = dict(zip(declared.req_ids, declared.sampled_token_ids, strict=True))
            request_rows=self._dspark_request_rows.advance(
                finished_ids=tuple(set(native_output.finished_req_ids).union(native_output.preempted_req_ids)),
                new_ids=tuple(data.req_id for data in native_output.scheduled_new_reqs))
            resident_indices=dict(request_rows.residents)
            if any(request.request_id not in resident_indices for request in schedule.requests):
                raise ValueError('DSpark native schedule lost its actual RequestState row admission')
            frame = DSparkReplicaInputs(tuple(request.request_id for request in schedule.requests),
                tuple(self._requests[request.request_id].input_tokens for request in schedule.requests),
                tuple(tuple(sampled[request.request_id]) for request in schedule.requests),
                tuple(tuple(tuple(blocks_after_native[request.request_id][group]) for request in schedule.requests)
                    for group in range(len(sizes))), sizes, target_group, draft_groups, self.config.num_kv_blocks,self.config.max_requests,
                request_state_indices=tuple(resident_indices[request.request_id] for request in schedule.requests))
            frame=replace(frame,admitted_request_ids=tuple(data.req_id for data in native_output.scheduled_new_reqs))
            model_source_inputs = DSparkSourceInputs(draft, (frame,))
            self._dspark_request_rows=request_rows
        engine_submit_host_s, engine_wake_host_s = (
            self._engine_core_host_round_s(schedule))
        if self.scheduler_host_profile is not None and self.scheduler_host_profile.sync_token_return is not None:
            # _to_list copies the whole sampled tensor, including rows that the
            # runner later discards. The output rank must materialize it before
            # posting the ready reply that the synchronous Host clock prices.
            if any(generated_tokens.values()):
                engine_wake_host_s += self.scheduler_host_profile.sync_token_return.service_time_s(
                    len(schedule.requests))
        embedding_ids = None
        explicit_tokens = True
        # All ordinary frontends have Scheduler-owned Request.all_token_ids.
        # Their identity is independent of KV layout. trace_no_hit markers
        # are private cache keys and must never become embedding inputs.
        if self.scheduler_config.prefix_cache_mode != "trace_no_hit":
            input_ids = []
            unresolved_input_ids = False
            pending_allowed = (self.scheduler_config.async_scheduling
                and self.config.scheduler_pipeline_depth > 1
                and self.scheduler_config.mtp_num_speculative_tokens == 0)
            for request in schedule.requests:
                # Scheduler Request.all_token_ids excludes the speculative
                # suffix. GPUModelRunner appends the actual scheduled draft
                # IDs after the non-speculative prefix for each query.
                ordinary_rows = request.scheduled_tokens - request.mtp_verified_tokens
                native_request = self.scheduler.requests[request.request_id]
                original = self._requests[request.request_id]
                if original.prompt_token_ids is None:
                    explicit_tokens = False
                num_tokens = _vllm_integer(native_request.num_tokens, "native token count")
                # Only an unresolved suffix can require a full transcript.
                # Keep the native prefix check for every such async query.
                transcript = None
                if (original.output_token_ids is not None
                        and request.computed_tokens + ordinary_rows > num_tokens):
                    transcript = self._async_transcript(original)
                _, _, placeholders = progress_before_native[request.request_id]
                ordinary = _scheduled_ordinary_token_ids(
                    native_request.all_token_ids,
                    computed_tokens=request.computed_tokens, rows=ordinary_rows,
                    num_tokens=num_tokens,
                    pending_outputs=placeholders,
                    allow_pending_outputs=pending_allowed and request.mtp_verified_tokens == 0,
                    declared_token_ids=transcript)
                if ordinary is None:
                    unresolved_input_ids = True
                else:
                    input_ids.extend(ordinary)
                if request.mtp_verified_tokens:
                    drafts = scheduled_spec_tokens[request.request_id]
                    if len(drafts) != request.mtp_verified_tokens:
                        raise RuntimeError("native scheduled draft IDs do not cover the declared verification rows")
                    # GPUModelRunner._calc_spec_decode_metadata gathers the
                    # original -1 IDs, then _preprocess clamps embedding IDs.
                    input_ids.extend(max(0, _vllm_integer(token_id,
                        "scheduled speculative input token ID")) for token_id in drafts)
            if not unresolved_input_ids:
                embedding_ids = tuple(input_ids)
        if self._prepared_k3:
            model_source_inputs = self._k3_source_inputs(schedule.requests, blocks_after_native, embedding_ids)
        worker_request_state = None
        if self.scheduler_config.emit_glm_mtp_source_inputs or self.scheduler_config.emit_v4_mtp_source_inputs:
            if model_source_inputs is not None:
                raise ValueError("GLM MTP source frame has two owners")
            if embedding_ids is None or len(embedding_ids) != schedule.token_count:
                raise ValueError("GLM MTP source frames require every actual scheduled target input ID")
            if self._dsv4_model is None:
                for request in schedule.requests:
                    output_ids = self._requests[request.request_id].output_token_ids
                    if output_ids is not None and any(token != self.scheduler_config.dummy_token_id for token in output_ids):
                        raise NotImplementedError("automatic GLM MTP source frames require declared dummy-token output feedback")
            from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import PaddedMTPSourceInputs
            depth = self.scheduler_config.mtp_num_speculative_tokens
            ids = (self.scheduler_config.dummy_token_id,) * len(schedule.requests)
            expected_ids = tuple(token for request in schedule.requests
                for token in ((self.scheduler_config.dummy_token_id,)
                    * (request.scheduled_tokens - request.mtp_padding_tokens)
                    + (0,) * request.mtp_padding_tokens))
            if (all(self._requests[r.request_id].prompt_token_ids is None for r in schedule.requests)
                    and embedding_ids != expected_ids):
                raise ValueError("GLM synthetic frame IDs disagree with native placeholder clamp")
            discarded_rows = tuple(_vllm030_discard_sampled_tokens(
                computed_tokens=request.computed_tokens,
                scheduled_tokens=request.scheduled_tokens,
                num_tokens=self.scheduler.requests[request.request_id].num_tokens)
                for request in schedule.requests)
            discarded_last_known = None
            if self._dsv4_model is not None:
                discarded_last_known = tuple(
                    _vllm030_last_nondraft_token_id(self.scheduler.requests[request.request_id])
                    if discarded else None
                    for request, discarded in zip(
                        schedule.requests, discarded_rows, strict=True))
            if any(request.mtp_proposer_mode == "padded" for request in schedule.requests):
                # GPUModelRunner runs the step-global first-pass shift on the
                # same packed batch the target forward consumes, and replaces
                # one retained row per request in packed request order.
                prompt_lengths = None
                if self.scheduler_config.emit_v4_mtp_source_inputs:
                    first_draft_ids = _v4_mtp_first_pass_input_ids(
                        schedule, embedding_ids, depth=depth,
                        dummy_token_id=self.scheduler_config.dummy_token_id,
                        drafter_executes=mtp_drafter_executes,
                        discarded_last_known_token_ids=discarded_last_known)
                else:
                    # llm_base_proposer.prepare_next_token_ids_padded reads the
                    # last non-speculative Request token when sampling is discarded.
                    # This can be an actual prompt ID, not the synthetic output ID.
                    next_token_ids = {request.request_id: (
                        _vllm_integer(self.scheduler.requests[request.request_id].all_token_ids[
                            self.scheduler.requests[request.request_id].num_tokens - 1], "GLM discarded backup token")
                        if discarded else self.scheduler_config.dummy_token_id)
                        for request, discarded in zip(schedule.requests, discarded_rows, strict=True)}
                    prompt_lengths = tuple(
                        _vllm_integer(
                            self.scheduler.requests[request.request_id].num_prompt_tokens,
                            "native prompt token count")
                        for request in schedule.requests)
                    if any(
                            prompt_length
                            != self._requests[request.request_id].input_tokens
                            for request, prompt_length in zip(
                                schedule.requests, prompt_lengths, strict=True)):
                        raise RuntimeError(
                            "native GLM prompt lengths disagree with admitted requests")
                    first_draft_ids = _glm_mtp_first_pass_input_ids(
                        schedule, embedding_ids, depth=depth,
                        dummy_token_id=self.scheduler_config.dummy_token_id,
                        drafter_executes=mtp_drafter_executes,
                        next_token_ids_by_request=next_token_ids,
                        prompt_lengths=prompt_lengths)
                draft_starts = None
                if self._draft_validity is not None and self._draft_validity.missing["hbm"]:
                    draft_starts = tuple(self._draft_validity.context_start(
                        self._block_ids(r.request_id)[0], r.computed_tokens) for r in schedule.requests)
                model_source_inputs = PaddedMTPSourceInputs(
                    request_ids=tuple(r.request_id for r in schedule.requests),
                    source_kind="declared_synthetic",
                    source_id="vllm030-declared-token-feedback/" + self.scheduler_config.mtp_acceptance_source_id,
                    draft_input_token_ids=(tuple(first_draft_ids),) + (ids,) * (depth - 1),
                    discarded_rows=discarded_rows,
                    prompt_lengths=prompt_lengths,
                    draft_context_starts=draft_starts,
                    block_size_tokens=self.config.kv_block_size_tokens,
                    parallel_drafting=False, use_local_argmax_reduction=False, probabilistic=False)
        if (self.scheduler_config.scheduler_version == "0.30.0"
                and self.scheduler_config.mtp_num_speculative_tokens == 0
                and self.scheduler_config.pipeline_parallel_size == 1
                and self.scheduler_config.max_model_len is not None):
            # The ordinary fresh V2 worker receives the whole prompt, even
            # when only a chunk is scheduled. Resumed/prefix-hit admissions
            # require their actual extended payload and remain unavailable.
            new_data = native_output.scheduled_new_reqs
            new_ids = tuple(data.req_id for data in new_data)
            worker_ids = set(new_ids + cached_request_ids)
            if (all(data.num_computed_tokens == 0 and data.prompt_token_ids is not None for data in new_data)
                    and len(worker_ids) == len(new_ids) + len(cached_request_ids)
                    and worker_ids == scheduled_ids):
                from astermind.engine.compute.uni3sim.src.serving.host_timing import WorkerRequestState
                worker_request_state = WorkerRequestState("vllm_0_30_0", self.config.max_requests,
                    self.scheduler_config.max_model_len, len(cached_request_ids),
                    len(set(native_output.finished_req_ids).union(native_output.preempted_req_ids)),
                    len(new_ids), sum(len(data.prompt_token_ids) for data in new_data), self.config.kv_block_size_tokens)
        step = BackendStep(
            schedule=schedule,
            kv_cache_events=tuple(cache_events),
            generated_tokens=generated_tokens,
            # Native Scheduler elapsed time is never a Forward input. A
            # versioned profile may instead supply deterministic service for
            # the exact Scheduler state emitted by this step.
            scheduler_plan_cpu_s=(
                self._scheduler_host_service_s(schedule, "plan")
            ),
            # Same contract for the EngineCore busy-loop segments no other
            # Host profile owns: an independently measured versioned profile
            # supplies deterministic submit/wake service, never a trace
            # duration.
            engine_submit_host_s=engine_submit_host_s,
            engine_wake_host_s=engine_wake_host_s,
            embedding_token_ids=embedding_ids,
            embedding_token_source=(("vllm_explicit_request_token_ids"
                if explicit_tokens
                else "vllm_length_only_simulation")
                if embedding_ids is not None else None),
            model_source_inputs=model_source_inputs,
            worker_request_state=worker_request_state,
        )
        if replay_step is not None:
            actual_replay_step = mtp_acceptance_step_from_backend_step(
                self._step_index, step)
            if actual_replay_step != replay_step:
                raise RuntimeError(
                    "MTP acceptance replay outcome disagrees with the native "
                    f"Scheduler at step {self._step_index}: "
                    f"expected={replay_step!r}, actual={actual_replay_step!r}")
        self._empty_preemption_releases.clear()
        self._unpublished_empty_preemptions.clear()
        self._pending.append((step, native_output))
        self._step_index += 1
        return step

    def complete_step(
        self,
        step: BackendStep,
        virtual_time_s: float,
        *,
        execute_model: bool,
        execute_transfers: bool,
        sample_tokens: bool,
    ) -> float:
        if execute_model or execute_transfers or sample_tokens:
            raise ValueError(
                "the vLLM simulator backend never executes a data plane")
        if not self._pending or self._pending[0][0] is not step:
            raise ValueError("completion does not match the pending vLLM step")
        _, native_output = self._pending[0]
        scheduled_by_id = {}
        proposer_depths = set()
        for request in step.schedule.requests:
            scheduled_by_id[request.request_id] = request
            proposer_depths.add(request.mtp_proposer_tokens)
        present_before_update = set()
        raw_generated_tokens = {}
        has_transcript = False
        for request_id in native_output.num_scheduled_tokens:
            expected_raw_generated = scheduled_by_id[request_id].raw_model_output_tokens
            raw_generated_tokens[request_id] = expected_raw_generated
            if (not has_transcript and request_id in self._requests
                    and self._requests[request_id].output_token_ids is not None):
                has_transcript = True
            if request_id not in self.scheduler.requests:
                if step.generated_tokens[request_id] != 0:
                    raise RuntimeError(
                        "vLLM lost a pending request with visible output "
                        f"before update: {request_id!r}")
                continue
            present_before_update.add(request_id)
            actual_emitted = step.generated_tokens[request_id]
            if not 0 <= actual_emitted <= expected_raw_generated:
                raise RuntimeError(
                    "vLLM generated-token contract disagrees with prompt "
                    f"completion for {request_id!r}: "
                    f"raw={expected_raw_generated}, emitted={actual_emitted}")
        runner_output = _fake_model_runner_output(
            native_output,
            raw_generated_tokens,
            self.scheduler_config.dummy_token_id,
        )
        # Transfer feedback is delivered by the resource calendar, never by
        # the completion of an unrelated model row or empty worker round.
        if has_transcript:
            for index, request_id in enumerate(runner_output.req_ids):
                if request_id not in present_before_update:
                    # A pending asynchronous tail can finish after the
                    # preceding update retired its request. Its discarded
                    # sample cannot consume another transcript position.
                    if (not self.scheduler_config.async_scheduling
                            or not is_non_mtp_async_terminal_placeholder(scheduled_by_id[request_id])):
                        raise RuntimeError("only an async terminal placeholder may outlive its request")
                    continue
                request = self._requests[request_id]
                if request.output_token_ids is None:
                    continue
                if raw_generated_tokens[request_id] and request.output_tokens:
                    native_request = self.scheduler.requests[request_id]
                    offset = len(native_request.output_token_ids)
                    visible = step.generated_tokens[request_id]
                    real_tokens = list(request.output_token_ids[offset:offset + visible])
                    if len(real_tokens) != visible:
                        raise ValueError("real output transcript does not cover the native generated tokens")
                    accepted = min(scheduled_by_id[request_id].mtp_accepted_tokens, visible)
                    scheduled_drafts = native_output.scheduled_spec_decode_tokens
                    if accepted and tuple(real_tokens[:accepted]) != tuple(scheduled_drafts[request_id][:accepted]):
                        raise ValueError("accepted MTP draft IDs disagree with the real output transcript")
                    # Native update computes rejection from the raw count, then
                    # appends one token at a time and stops at max_tokens/model
                    # length. Slots beyond that stop are never appended or hashed.
                    runner_output.sampled_token_ids[index] = real_tokens + [
                        self.scheduler_config.dummy_token_id
                    ] * (raw_generated_tokens[request_id] - visible)
                elif raw_generated_tokens[request_id]:
                    # Zero-output prompt completion still needs a terminal sample.
                    # Disable hashing before its dummy identity reaches native state.
                    self.scheduler.requests[request_id].get_hash_new_full_blocks = None
        ngram = self.scheduler_config.speculative_method == "ngram"
        if ngram or step.schedule.is_transfer_only or proposer_depths == {0}:
            mtp_drafter_executed = False
        elif proposer_depths == {
                self.scheduler_config.mtp_num_speculative_tokens}:
            mtp_drafter_executed = True
        else:
            raise RuntimeError(
                "padded vLLM MTP requires one step-global proposer depth: "
                f"{sorted(proposer_depths)}")
        guarded = (not step.schedule.is_transfer_only and not mtp_drafter_executed
                   and self.scheduler_config.emit_glm_mtp_source_inputs
                   and (self.scheduler_config.prefix_cache_mode == "token_ids" or self._draft_validity is not None))
        draft_rows = None
        if ngram:
            draft_rows = [list(self._ngram_drafts.pop(rid)) for rid in native_output.num_scheduled_tokens]
        elif guarded:
            if self._draft_validity is None:
                raise RuntimeError("scoped GLM draft guard requires native page validity")
            for row in step.schedule.requests:
                # Discarded verification rows never enter the committed prefix.
                end = row.computed_tokens + row.scheduled_tokens - row.mtp_rejected_tokens
                self._draft_validity.skip(self._block_ids(row.request_id)[0], row.computed_tokens, end)
            # gpu_model_runner.py: _copy_draft_token_ids_to_cpu(zeros_only=True).
            # No proposer ran. Supply its exact control-plane rows, without
            # counting them as candidates or sampling an acceptance length.
            draft_rows = [[0] * self.scheduler_config.mtp_num_speculative_tokens
                          for _ in native_output.num_scheduled_tokens]
        elif mtp_drafter_executed:
            if self.scheduler_config.dspark_source_inputs_by_step is not None:
                state=step.model_source_inputs
                if state is None or len(native_output.num_scheduled_tokens)!=1:
                    raise ValueError("DSpark completion lost its actual paired source state")
                draft_rows=[[ids[0] for ids in state.draft_token_ids]]
            elif self.scheduler_config.speculative_method == "eagle3":
                state = step.model_source_inputs
                # The source packs decode before prefill. Restore the native
                # Scheduler order explicitly before installing the proposals.
                proposals = dict(zip(state.request_ids, state.eagle3_draft_ids, strict=True))
                draft_rows = [list(proposals[rid]) for rid in native_output.num_scheduled_tokens]
            elif (self.scheduler_config.prefix_cache_mode == "token_ids"
                    and not (self.scheduler_config.emit_glm_mtp_source_inputs or self.scheduler_config.emit_v4_mtp_source_inputs)):
                draft_rows = _validated_mtp_draft_rows(
                    self.scheduler_config.mtp_draft_token_ids_by_step,
                    step.schedule.step_id, tuple(native_output.num_scheduled_tokens),
                    self.scheduler_config.mtp_num_speculative_tokens,
                    self.vllm_config.model_config.get_vocab_size())
            else:
                draft_rows = [[self.scheduler_config.dummy_token_id]
                    * scheduled_by_id[request_id].mtp_proposer_tokens
                    for request_id in native_output.num_scheduled_tokens]
        update_started_ns = (
            time.perf_counter_ns()
            if self._service_measurement_samples is not None else None)
        if self._modeled_simple_cpu_offload_enabled:
            # Capture the actual retiring owners just before native free.
            # DMA completion during the step must not release future output.
            sources = self._simple_cpu_finished_sources
            for request_id in step.schedule.finished_request_ids:
                for group_index, group in enumerate(self._block_ids(request_id)):
                    block_tokens, page_bytes = self._kv_group_geometry[group_index]
                    for index, gpu_id in enumerate(group):
                        if gpu_id == self.scheduler.kv_cache_manager.block_pool.null_block.block_id:
                            continue
                        owner = (request_id, index * block_tokens, group_index)
                        if gpu_id not in sources:
                            sources[gpu_id] = (owner,)
                            continue
                        owners = sources[gpu_id]
                        if owner in owners or any(prior[1:] != owner[1:] for prior in owners):
                            raise RuntimeError("finished native GPU owner repeated or changed page geometry")
                        sources[gpu_id] = owners + (owner,)
        native_results = self.scheduler.update_from_output(
            native_output, runner_output)
        if self._hbframe_state is not None:
            self._hbframe_state.finish(native_output.num_scheduled_tokens)
        if self._modeled_simple_cpu_offload_enabled:
            self._retire_simple_cpu_finished_sources()
        if update_started_ns is not None:
            update_finished_ns = time.perf_counter_ns()
            self._service_measurement_samples["update_ns"].append(update_finished_ns - update_started_ns)
            if "scheduler_update_start_ns" in self._service_measurement_samples:
                self._service_measurement_samples["scheduler_update_start_ns"].append(update_started_ns)
                self._service_measurement_samples["scheduler_update_end_ns"].append(update_finished_ns)
        if draft_rows is not None:
            from vllm.v1.outputs import DraftTokenIds
            self.scheduler.update_draft_token_ids(DraftTokenIds(
                req_ids=list(native_output.num_scheduled_tokens),
                draft_token_ids=draft_rows,
            ))
        self._pending.popleft()
        # See plan_step(): do not feed local wall-clock measurement noise
        # back into the virtual scheduler timeline.
        update_cpu_s = self._scheduler_host_service_s(step.schedule, "update")
        expected_finished = set(step.finished_request_ids)
        released = {
            request_id for request_id in present_before_update
            if request_id not in self.scheduler.requests
        }
        output_finished = set()
        emitted_tokens = dict.fromkeys(step.generated_tokens, 0)
        for client_results in native_results.values():
            for output in client_results.outputs:
                if output.finish_reason is not None:
                    output_finished.add(output.request_id)
                if output.request_id not in emitted_tokens:
                    raise RuntimeError(
                        "vLLM emitted output for an unscheduled request: "
                        f"{output.request_id!r}")
                request = self._requests[output.request_id]
                if request.output_tokens == 0:
                    emitted_count = 0
                else:
                    emitted_count = len(output.new_token_ids)
                emitted_tokens[output.request_id] += emitted_count
        if emitted_tokens != step.generated_tokens:
            raise RuntimeError(
                "vLLM emitted-token counts disagree with the planned step: "
                f"planned={step.generated_tokens}, emitted={emitted_tokens}")
        if released != expected_finished or output_finished != expected_finished:
            raise RuntimeError(
                "vLLM finish/release state disagrees with the planned step: "
                f"planned={sorted(expected_finished)}, "
                f"released={sorted(released)}, "
                f"output_finished={sorted(output_finished)}")
        for request_id in native_output.num_scheduled_tokens:
            if self.scheduler_config.emit_glm_mtp_source_inputs:
                self._zero_draft_rows.discard(request_id)
            if request_id in self.scheduler.requests:
                computed_tokens = _vllm_integer(
                    self.scheduler.requests[request_id].num_computed_tokens,
                    "computed token count after model output",
                )
                if self.scheduler_config.mtp_acceptance_policy == "token_prefix":
                    scheduled = scheduled_by_id[request_id]
                    self._k3_committed[request_id] = step.model_source_inputs.committed_prefix(scheduled, computed_tokens)
                if guarded and self.scheduler.requests[request_id].spec_token_ids:
                    self._zero_draft_rows.add(request_id)
                if computed_tokens > self._computed_high_watermark[request_id]:
                    self._computed_high_watermark[request_id] = computed_tokens
        for request_id in step.finished_request_ids:
            if request_id in self._k3_committed:
                del self._k3_committed[request_id]
            if self._checked_block_ids is not None and request_id in self._checked_block_ids:
                del self._checked_block_ids[request_id]
            if request_id in self._async_transcripts:
                del self._async_transcripts[request_id]
            del self._requests[request_id]
            del self._computed_high_watermark[request_id]
            del self._trace_prefix_hit_tokens[request_id]
            del self._scheduler_prefix_hit_tokens[request_id]
            del self._prefix_replay_active[request_id]
        return update_cpu_s

    def measure_scheduler_service(
        self,
        *,
        sample_count: int,
        requests_per_batch: int,
        prompt_tokens: int,
        output_tokens: int,
        include_step_records: bool = False,
    ) -> dict[str, tuple[int, ...]]:
        """Measure Scheduler-only service over a synthetic control workload."""

        for name, value in (
                ("sample_count", sample_count),
                ("requests_per_batch", requests_per_batch),
                ("prompt_tokens", prompt_tokens),
                ("output_tokens", output_tokens)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Scheduler microbenchmark {name} must be an integer")
            if value < 1:
                raise ValueError(f"Scheduler microbenchmark {name} must be positive")
        if self._pending:
            raise RuntimeError(
                "Scheduler microbenchmark requires no pending model output")
        if self.has_work():
            raise RuntimeError(
                "Scheduler microbenchmark requires a newly constructed backend")
        if requests_per_batch > self.config.max_requests:
            raise ValueError(
                "Scheduler microbenchmark requests_per_batch exceeds capacity")
        if prompt_tokens > self.config.max_batched_tokens:
            raise ValueError(
                "Scheduler microbenchmark prompt_tokens exceeds batch capacity")

        if type(include_step_records) is not bool:
            raise TypeError("include_step_records must be boolean")
        samples: dict[str, list[int]] = {"schedule_ns": [], "update_ns": []}
        if include_step_records:
            samples.update({name: [] for name in ("schedule_start_ns", "schedule_end_ns",
                "scheduler_update_start_ns", "scheduler_update_end_ns", "scheduled_request_count",
                "prefill_request_count", "decode_request_count")})
        self._service_measurement_samples = samples
        request_index = 0
        try:
            while len(samples["schedule_ns"]) < sample_count:
                if not self.has_work():
                    self.add_requests(tuple(
                        RequestSpec(
                            0.0,
                            f"scheduler-microbench-{request_index + offset}",
                            prompt_tokens,
                            output_tokens,
                        )
                        for offset in range(requests_per_batch)
                    ))
                    request_index += requests_per_batch
                step = self.plan_step(0.0)
                if step is None:
                    raise RuntimeError(
                        "Scheduler microbenchmark failed to produce a step")
                self.complete_step(
                    step,
                    0.0,
                    execute_model=False,
                    execute_transfers=False,
                    sample_tokens=False,
                )
                if include_step_records:
                    samples["scheduled_request_count"].append(len(step.schedule.requests))
                    samples["prefill_request_count"].append(sum(request.phase == "prefill" for request in step.schedule.requests))
                    samples["decode_request_count"].append(sum(request.phase == "decode" for request in step.schedule.requests))
            # The sample boundary may fall within a request's decode run.
            # Finish it without measuring the tail so the isolated native
            # Scheduler can close with no outstanding requests.
            self._service_measurement_samples = None
            while self.has_work():
                step = self.plan_step(0.0)
                if step is None:
                    raise RuntimeError(
                        "Scheduler microbenchmark failed to drain a request")
                self.complete_step(
                    step, 0.0, execute_model=False,
                    execute_transfers=False, sample_tokens=False,
                )
        finally:
            self._service_measurement_samples = None
        if (len(samples["schedule_ns"]) != sample_count
                or len(samples["update_ns"]) != sample_count):
            raise RuntimeError("Scheduler microbenchmark sample counts disagree")
        return {
            name: tuple(values[:sample_count])
            for name, values in samples.items()
        }

    def has_work(self) -> bool:
        if self._pending or self._pd_load_submission:
            return True
        if self._deferred_requests:
            return True
        if not callable(self.scheduler.has_unfinished_requests):
            raise TypeError(
                "vLLM scheduler has_unfinished_requests must be callable")
        result = self.scheduler.has_unfinished_requests()
        if not isinstance(result, bool):
            raise TypeError(
                "vLLM scheduler has_unfinished_requests() must return boolean")
        if self._modeled_simple_cpu_offload_enabled:
            pending_push = self.scheduler.connector.has_pending_push_work()
            if not isinstance(pending_push, bool):
                raise TypeError("SimpleCPU pending push status must be boolean")
            return result or pending_push
        return result

    def request_queue_snapshot(self) -> dict:
        """Snapshot actual Scheduler containers without scheduling or feedback.

        Native running membership may include a submitted executor step. It
        is a control-plane state, not a measurement of physical GPU activity.
        PD ownership not yet admitted to the Scheduler stays separate.
        """
        if self.scheduler_config.scheduler_version != "0.30.0":
            raise NotImplementedError("native queue snapshots currently bind vLLM0.30")
        result = {
            "waiting_request_ids": tuple(request.request_id for request in self.scheduler.waiting),
            "running_request_ids": tuple(request.request_id for request in self.scheduler.running),
            "deferred_request_ids": tuple(request.request_id for request in self._deferred_requests),
            "pending_step_ids": tuple(step.schedule.step_id for step, _ in self._pending),
            "P_retained_request_ids": tuple(sorted(self._pd_retained_blocks)),
            "D_reserved_request_ids": tuple(sorted(
                set(self._pd_reserved_requests).union(
                    self._v4_pd_pending_imports))),
        }
        return _validated_request_queue_snapshot(result)

    def released_kv_snapshot(self) -> dict:
        if self.scheduler_config.scheduler_version != "0.30.0" or (
                self.scheduler_config.enable_prefix_caching and not self._prepared_k3):
            raise NotImplementedError("released KV snapshot requires CPU0.30 with prefix caching disabled or K3 align")
        if self.has_work() or self.scheduler.requests:
            raise RuntimeError("Scheduler still owns live requests")
        pool = self.scheduler.kv_cache_manager.block_pool
        reserved = sum(block.is_null for block in pool.blocks)
        references = sum(block.ref_cnt for block in pool.blocks if not block.is_null)
        free = pool.get_num_free_blocks()
        if reserved != 1 or references or free + reserved != pool.num_gpu_blocks:
            raise RuntimeError("Scheduler did not release all request-owned KV blocks")
        return {"total_blocks": pool.num_gpu_blocks, "unusable_null_blocks": reserved,
                "free_blocks": free, "request_owned_references": references}

    def close(self, *, routed_mtp: tuple[RequestStream, dict[str, set[str]]] | None = None) -> None:
        if self.has_work():
            raise RuntimeError("cannot close a prepared vLLM bridge with unfinished work")
        if self._prepared_k3:
            self.released_kv_snapshot()
        if (self._pd_retained_blocks or self._pd_reserved_requests or self._pd_draft_pending
                or self._pd_load_pending or self._pd_load_submission or self._pd_prefixes
                or self._v4_pd_pending_imports or self._v4_pd_tail_pending):
            raise RuntimeError("cannot close a vLLM bridge with live PD cache ownership")
        if (self._modeled_simple_cpu_offload_enabled
                and (self._pending_kv_transfers or self._simple_cpu_finished_sources
                     or self._simple_cpu_completed_releases)):
            raise RuntimeError(
                "cannot close SimpleCPU bridge with unretired finished KV pages")
        self.assert_mtp_contract_exhausted(routed_mtp=routed_mtp)

    def assert_mtp_contract_exhausted(self, *, routed_mtp: tuple[RequestStream, dict[str, set[str]]] | None = None) -> None:
        if routed_mtp is not None:
            _validate_routed_mtp_submitted_requests(
                self.config, self.scheduler_config, self._accepted_requests, *routed_mtp)
            return
        replay = self.scheduler_config.mtp_acceptance_replay
        if replay is not None:
            if self._pending:
                raise RuntimeError(
                    "cannot close vLLM Scheduler with a pending replay step")
            replay.assert_exhausted(self._step_index)
            if self.has_work():
                raise RuntimeError(
                    "MTP acceptance replay is exhausted while the native "
                    "Scheduler still has unfinished requests")
            _validate_mtp_replay_submitted_requests(
                replay.scheduler_context,
                RequestStream(self._accepted_requests),
            )
        elif self.scheduler_config.mtp_acceptance_policy == "maximum_entropy":
            assumption = self.scheduler_config.mtp_acceptance_assumption
            if assumption is None:
                raise AssertionError(
                    "validated maximum-entropy assumption disappeared")
            if not self._accepted_requests and self.config.is_decode_only:
                if self.scheduler_config.decode_admission_contract_sha256 != (
                        pd_decode_admission_contract_sha256((), allow_empty=True)):
                    raise RuntimeError("empty decode pool disagrees with the planned MTP admissions")
                return
            _validate_assumption_mtp_submitted_requests(
                assumption,
                self.scheduler_config.decode_admission_contract_sha256,
                RequestStream(self._accepted_requests),
                self.scheduler_config.closed_loop_admission_contract_sha256,
            )
        elif self.scheduler_config.request_stream_sha256 is not None:
            if (self.scheduler_config.mtp_acceptance_policy == "token_prefix"
                    and self.scheduler_config.speculative_method == "eagle3"
                    and len(self.scheduler_config.mtp_draft_token_ids_by_step) != self._step_index):
                raise ValueError("K3 EAGLE3 candidate transcript has unused proposer frames")
            if not self._mtp_request_scope_validated:
                raise RuntimeError(
                    "hash-bound MTP request scope was never "
                    "validated")
            accepted_requests = RequestStream(self._accepted_requests)
            if self.scheduler_config.mtp_acceptance_policy in ("fixed_count", "token_prefix"):
                _validate_fixed_count_mtp_submitted_requests(
                    self.scheduler_config.request_stream_sha256,
                    accepted_requests)
            else:
                raise AssertionError(
                    "request-scoped MTP policy is not fixed-count")

    def _cache_event(
        self,
        request_id: str,
        action: KVCacheAction,
        start: int,
        end: int,
    ) -> KVCacheEvent:
        if self._dsv4_model is not None:
            # Lifecycle-exact reporting charge: streams across the whole
            # range, windowed caches only their in-window intersection
            # (review-06 R1).
            exact_bytes = self._dsv4_model.dsv4_cache_event_bytes(start, end)
            event_bytes = (
                -(-exact_bytes.numerator // exact_bytes.denominator))
        else:
            event_bytes = (end - start) * self.config.kv_bytes_per_token
        return KVCacheEvent(
            request_id=request_id,
            action=action,
            tier="hbm",
            token_start=start,
            token_end=end,
            bytes=event_bytes,
        )

    def _preemption_step_payload(self, current_ids, before_blocks, after_blocks):
        """Publish prior empty controls with the next actual executor step."""
        ids = tuple(self._unpublished_empty_preemptions) + tuple(current_ids)
        if len(ids) != len(set(ids)):
            raise RuntimeError("native preemption repeated before publication")
        releases = tuple(self._empty_preemption_releases) + tuple(
            event for request_id in current_ids
            for event in self._capacity_events(request_id, KVCacheAction.RELEASE,
                before_blocks[request_id], after_blocks[request_id]))
        return ids, releases

    def _capacity_events(
        self,
        request_id: str,
        action: KVCacheAction,
        before_blocks: tuple[tuple[int, ...], ...],
        after_blocks: tuple[tuple[int, ...], ...],
    ) -> list[KVCacheEvent]:
        """Emit capacity events for changed pages in each cache group.

        Each group's block range is expressed in that group's own block
        tokens; bytes charge the group's real page bytes, so windowed
        DeepSeek-V4 caches report their bounded per-request footprint. Native
        mixed groups charge physical pool rows and exclude null placeholders;
        separate contiguous slot runs preserve sliding-window release ranges.
        """

        if action not in (KVCacheAction.ALLOCATE, KVCacheAction.RELEASE):
            raise ValueError(
                "capacity events support only allocate/release actions")
        events = []
        if self._prepared_v4 or (self._prepared_k3 and self.scheduler_config.enable_prefix_caching):
            null_id = self.scheduler.kv_cache_manager.block_pool.null_block.block_id
            for group_index, (before, after) in enumerate(zip(before_blocks, after_blocks, strict=True)):
                target, other = (after, before) if action is KVCacheAction.ALLOCATE else (before, after)
                # A freed sliding-window row can be immediately recycled at
                # a different logical position within the same allocation.
                changed = [index for index, block_id in enumerate(target)
                           if block_id != null_id and (index >= len(other) or other[index] != block_id)]
                block_tokens, pool_row_bytes = self._kv_group_geometry[group_index]
                runs = []
                for index in changed:
                    if runs and runs[-1][1] == index:
                        runs[-1][1] = index + 1
                    else:
                        runs.append([index, index + 1])
                for start, end in runs:
                    events.append(KVCacheEvent(request_id=request_id, action=action, tier="hbm",
                        token_start=start * block_tokens, token_end=end * block_tokens,
                        bytes=(end - start) * pool_row_bytes, group_index=group_index,
                        hbm_physical_page_ids=(tuple(
                            self._native_hbm_page_id(group_index, block_id)
                            for block_id in target[start:end])
                            if self._modeled_simple_cpu_offload_enabled
                            else None)))
            return events
        for group_index, (before, after) in enumerate(
                zip(before_blocks, after_blocks, strict=True)):
            if action is KVCacheAction.ALLOCATE:
                start_block, end_block = len(before), len(after)
            else:
                start_block, end_block = 0, len(before)
            if end_block <= start_block:
                continue
            block_tokens, page_bytes = self._kv_group_geometry[group_index]
            events.append(KVCacheEvent(
                request_id=request_id,
                action=action,
                tier="hbm",
                token_start=start_block * block_tokens,
                token_end=end_block * block_tokens,
                bytes=(end_block - start_block) * page_bytes,
                hbm_physical_page_ids=(tuple(
                    self._native_hbm_page_id(group_index, block_id)
                    for block_id in (
                        after[start_block:end_block]
                        if action is KVCacheAction.ALLOCATE
                        else before[start_block:end_block]))
                    if self._modeled_simple_cpu_offload_enabled
                    else None),
            ))
        return events

    @staticmethod
    def _native_hbm_page_id(group_index: int, block_id: int) -> str:
        return _native_hbm_page_id(group_index, block_id)

    def _ngram_proposal(self, native_request, visible):
        """Run the pinned CPU proposer's lookup on the committed transcript only."""
        import numpy as np
        from vllm.v1.spec_decode.ngram_proposer import _find_longest_matched_ngram_and_propose_tokens

        cfg = self.vllm_config.speculative_config
        tokens = np.asarray((*native_request.all_token_ids, *visible), dtype=np.int32)
        return tuple(map(int, _find_longest_matched_ngram_and_propose_tokens(
            tokens, cfg.prompt_lookup_min, cfg.prompt_lookup_max,
            self.vllm_config.model_config.max_model_len, cfg.num_speculative_tokens)))

    def _k3_source_capacities(self):
        """Native Scheduler address extents; GPU arena binding is separate."""
        if not self._prepared_k3 or self._k3_mla_group is None:
            raise RuntimeError("K3 source coordinates require the prepared hybrid Scheduler")
        mla_block_tokens,_=self._kv_group_geometry[self._k3_mla_group]
        return self.config.num_kv_blocks*mla_block_tokens,self.config.num_kv_blocks

    def _k3_eagle_inputs(self, requests, target_ids, blocks_by_request):
        """Mirror padded LLMBaseProposer's first-pass IDs and last persistent writes."""
        depth = self.scheduler_config.mtp_num_speculative_tokens
        ids = tuple(r.request_id for r in requests)
        rows = _validated_mtp_draft_rows(self.scheduler_config.mtp_draft_token_ids_by_step,
            f"{self.config.pool_name}:vllm:{self._step_index}", ids, depth,
            self.vllm_config.model_config.get_vocab_size())
        if target_ids is None or len(target_ids) != sum(r.scheduled_tokens for r in requests):
            raise ValueError("K3 EAGLE3 requires every target input ID in packed order")
        size, _ = self._kv_group_geometry[self._k3_mla_group]
        next_ids, pages = [], []
        # llm_base_proposer.py::set_inputs_first_pass shifts the entire
        # packed vector, then replaces the last retained row per request.
        buffer = self._eagle_input_ids
        if len(target_ids) > len(buffer):
            raise ValueError("K3 EAGLE3 target inputs exceed the native proposer capacity")
        buffer[:len(target_ids) - 1] = target_ids[1:]
        stop = 0
        for req in requests:
            native = self.scheduler.requests[req.request_id]
            end = req.computed_tokens + req.scheduled_tokens
            if _vllm030_discard_sampled_tokens(computed_tokens=req.computed_tokens,
                    scheduled_tokens=req.scheduled_tokens, num_tokens=native.num_tokens):
                next_id = _vllm030_last_nondraft_token_id(native)
            else:
                output = self._requests[req.request_id].output_token_ids
                pos = len(native.output_token_ids) + req.raw_model_output_tokens - 1
                if not req.raw_model_output_tokens or pos >= len(output):
                    raise ValueError("K3 EAGLE3 lacks the sampled correction or bonus token")
                next_id = output[pos]
            next_ids.append(next_id)
            stop += req.scheduled_tokens
            buffer[stop - 1 - req.mtp_rejected_tokens] = next_id
            # First pass writes all padded target rows. Later passes start
            # at the first rejected row or immediately after the full query.
            extent = max(end, end - req.mtp_rejected_tokens + depth - 1)
            count = (extent + size - 1) // size
            blocks = blocks_by_request[req.request_id][self._k3_mla_group]
            if len(blocks) < count:
                raise ValueError("K3 EAGLE3 lacks allocated MLA lookahead pages")
            pages.append(tuple(blocks[:count]))
        first_ids = tuple(buffer[:stop])
        if depth > 1:
            # The last pass embeds the penultimate candidate for each row.
            buffer[:len(rows)] = [row[-2] for row in rows]
        return dict(eagle3=True, draft_mla_block_table=tuple(pages),
            eagle3_draft_ids=tuple(map(tuple, rows)), eagle3_next_ids=tuple(next_ids),
            eagle3_first_ids=first_ids)

    def _k3_source_inputs(self, requests, blocks_by_request, embedding_ids=None):
        from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import K3SourceInputs

        cache_capacity,state_capacity=self._k3_source_capacities()
        slot_mapping = []
        state_indices_by_layer = [[] for _ in range(self._k3_layer_count)]
        mla_group = self._k3_mla_group
        mla_block_tokens, _ = self._kv_group_geometry[mla_group]
        depth = self.scheduler_config.mtp_num_speculative_tokens
        columns = [[] for _ in state_indices_by_layer]
        tables, previous_accepted = [], []
        precopies = []
        for row, request in enumerate(requests):
            blocks = blocks_by_request[request.request_id]
            end = request.computed_tokens + request.scheduled_tokens
            previous = (request.computed_tokens - 1) // mla_block_tokens
            index = (end - 1) // mla_block_tokens
            for layer, group_index in self._k3_kda_group_by_layer.items():
                state_block = blocks[group_index]
                if self.scheduler_config.enable_prefix_caching:
                    # Align mode retains only the last matched recurrent
                    # state and allocates a private destination for updates.
                    null = self.scheduler.kv_cache_manager.block_pool.null_block.block_id
                    if (len(state_block) != index + 1 or state_block[index] == null
                            or previous >= 0 and state_block[previous] == null):
                        raise ValueError("K3 continuation lacks a live aligned convolution/recurrent state")
                    if previous >= 0 and previous != index:
                        precopies.append((row, layer, state_block[previous]))
                    state_indices_by_layer[layer].append(state_block[index])
                else:
                    if len(state_block) != 1 + depth:
                        raise RuntimeError("K3 requires one recurrent block per verification column")
                    if depth:
                        columns[layer].append(tuple(state_block))
                    state_indices_by_layer[layer].append(state_block[0])
            mla_blocks = blocks[mla_group]
            required_blocks = -(-(request.computed_tokens + request.scheduled_tokens) // mla_block_tokens)
            if (len(mla_blocks) < required_blocks or any(
                    not 0 < block < state_capacity for block in mla_blocks[:required_blocks])):
                raise RuntimeError("K3 Scheduler did not allocate the complete MLA context")
            # Draft lookahead pages are separate from the committed target history.
            tables.append(tuple(mla_blocks[:required_blocks] if depth or self._k3_mla_stride is not None else mla_blocks))
            if depth:
                if request.computed_tokens:
                    if request.request_id not in self._k3_committed:
                        raise ValueError("K3 verification cannot resume an unowned state")
                    previous_accepted.append(self._k3_committed[request.request_id].accepted)
                else:
                    previous_accepted.append(1)
            for position in range(request.computed_tokens, request.computed_tokens + request.scheduled_tokens):
                slot_mapping.append(mla_blocks[position // mla_block_tokens] * mla_block_tokens
                                    + position % mla_block_tokens)
        eagle = (self._k3_eagle_inputs(requests, embedding_ids, blocks_by_request)
                 if self.scheduler_config.speculative_method == "eagle3" else {})
        inputs = K3SourceInputs(
            **eagle, verification_max_requests=self.config.max_requests if depth else None,
            state_stride_bytes=self._k3_state_stride if depth else None,
            spec_state_indices=tuple(map(tuple, columns)) if depth else (),
            previous_accepted=tuple(previous_accepted), mla_block_table=tuple(tables),
            mla_block_stride_bytes=self._k3_mla_stride,
            request_ids=tuple(request.request_id for request in requests),
            slot_mapping=tuple(slot_mapping),
            state_indices_by_layer=tuple(tuple(indices) for indices in state_indices_by_layer),
            cache_capacity_tokens=cache_capacity,
            state_pool_slots=state_capacity, state_precopies=tuple(precopies),
            prefill_output_source=("supports_out" if any(request.phase == "prefill" for request in requests) else None),
        )

        if depth:
            inputs.validate_verification(requests, self._k3_committed)
        return inputs

    def _decision_block_reader(self, *, with_tail=False):
        """Bind the current allocation lookup on one side of schedule()."""
        bound = None
        if (self._bind_native_group is not None and self._kv_observer is not None
                and len(self._kv_group_geometry) == 1 and not _BYPASS_REUSE.get()):
            bound = self._bind_native_group(self, _vllm_integer)
        if bound is None:
            return (self._block_ids, None, None, None) if with_tail else self._block_ids
        if not with_tail:
            return bound[0]
        read, split, missing_tail, checked = bound
        if (split < _MIN_CHECKED_PAGE_ROWS or _vllm_integer is not _CHECK_INTEGER
                or _vllm_integer.__code__ is not _CHECK_INTEGER_CODE):
            return read, split, missing_tail, None
        return bound

    def _decision_block_snapshot(self, request_ids):
        read, split, missing_tail, checked = self._decision_block_reader(with_tail=True)
        result = {}
        if checked is not None and type(request_ids) is tuple and split <= len(request_ids):
            result = checked(request_ids[:split])
        for rid in request_ids[len(result):split]:
            result[rid] = read(rid, observer=self._kv_observer)
        if split is not None and split < len(request_ids):
            tail = request_ids[split:]
            if all(type(rid) is str for rid in request_ids):
                pending = dict.fromkeys(tail, _UNALLOCATED_GROUP)
                if missing_tail(pending.keys()):
                    result.update(pending)
                    return result
            for rid in tail:
                result[rid] = read(rid, observer=self._kv_observer)
        return result

    def _block_ids(self, request_id: str, *, observer=None) -> tuple[tuple[int, ...], ...]:
        manager = self.scheduler.kv_cache_manager
        blocks = manager.get_blocks(request_id)
        # Read the current allocation on both sides of schedule(). For an
        # unchanged group, compare every live ID without building a list.
        if (blocks is self._empty_kv_blocks and not _BYPASS_REUSE.get()
                and (block_groups := blocks.blocks) is not None
                and (block_groups is self._checked_empty_groups or (
                    type(block_groups) is tuple and len(block_groups) == 1
                    and type(block_groups[0]) is tuple and not block_groups[0]))):
            # The wrapper can change its contents. Only the nested tuple is
            # immutable. An observer owns its position table and never records
            # an empty row, so there is no prior page prefix to compare here.
            self._checked_empty_groups = block_groups
            if observer is not None and len(self._kv_group_geometry) == 1:
                _vllm_integer(manager.block_pool.null_block.block_id, "KV null block ID")
                return ((),)
        else:
            getter = blocks.get_block_ids
            if (self._match_live_pages is not None and len(self._kv_group_geometry) == 1
                    and not _BYPASS_REUSE.get()):
                checked = (observer._checked_positions if observer is not None
                           else self._checked_block_ids)
                if checked is not None and request_id in checked:
                    previous = checked[request_id]
                    known, = previous
                    if self._match_live_pages(blocks, getter, known):
                        _vllm_integer(manager.block_pool.null_block.block_id, "KV null block ID")
                        return previous
            block_groups = getter()
        if len(block_groups) != len(self._kv_group_geometry):
            raise RuntimeError(
                "vLLM KV cache group count changed after construction: "
                f"{len(block_groups)} vs {len(self._kv_group_geometry)}")
        null_block_id = _vllm_integer(
            manager.block_pool.null_block.block_id,
            "KV null block ID")
        checked = None
        if type(block_groups) is tuple and len(block_groups) == 1:
            pages, = block_groups
            if (type(pages) is list or type(pages) is tuple) and not _BYPASS_REUSE.get():
                checked = (observer._checked_positions if observer is not None
                           else self._checked_block_ids)
                if checked is not None and request_id in checked:
                    previous = checked[request_id]
                    # Numeric equality also accepts bools, floats and integer
                    # subclasses. Compare every freshly read ID by identity.
                    known, = previous
                    if len(pages) == len(known):
                        if _same_page_prefix(pages, known):
                            return previous
                    elif (len(pages) == len(known) + 1 and type(pages[-1]) is int
                          and _same_page_prefix(pages, known) and pages[-1] not in known):
                        # The prefix already has unique integer IDs. A new
                        # distinct page preserves that proof, even if the
                        # null ID changed. Repeated IDs need the full check.
                        extended = (tuple(pages),)
                        if observer is None:
                            checked[request_id] = extended
                        return extended
                    if observer is None:
                        del checked[request_id]
                if not pages:
                    return ((),)
            normalized = (tuple(pages),)
        else:
            normalized = tuple(map(tuple, block_groups))
        for group_index, group in enumerate(normalized):
            native_ids = True
            for block_id in group:
                if type(block_id) is not int:
                    _vllm_integer(block_id, "KV block ID")
                    native_ids = False
            # A unique group has unique live pages regardless of its null
            # slot. Only repeated IDs need the null-page exception. Validate
            # integer subclasses with the original filtering order.
            if native_ids and len(group) == len(set(group)):
                # Only unique rows are independent of the current null ID.
                # Observed rows enter the position table in remember() only.
                if checked is not None and observer is None and group:
                    checked[request_id] = normalized
                continue
            live = group
            if null_block_id in group:
                live = [block_id for block_id in group if block_id != null_block_id]
            if len(live) != len(set(live)):
                raise RuntimeError(
                    "vLLM allocated duplicate KV block IDs within a group: "
                    f"request={request_id} group={group_index} ids={group}")
        return normalized


def _vllm011_scheduler_model(
    config: BackendConfig,
    scheduler_config: VLLMSchedulerConfig,
) -> ModelConfig:
    """Bind the local model at ingress and again from the isolated worker's copy.

    The central Scheduler owns one logical queue and a common block count.
    Rank placement, weight sharding and the per-worker budgets belong to the
    deployment and allocator. Here we need the actual attention geometry.
    """
    if scheduler_config.scheduler_version != "0.11.0":
        raise NotImplementedError("from_model remains the pinned 0.11 path; use the explicit prepared 0.30 bridge")
    from astermind.engine.compute.uni3sim.src.serving.workload.model_config import load_model_config
    model = load_model_config(scheduler_config.model)
    if scheduler_config.prefix_cache_mode == "token_ids" and model.model_type == "deepseek_v4":
        raise NotImplementedError("token prefix cache requires a supported single KV cache group; V4 mixed cache is unsupported")
    if model.attention_layout == "hybrid_kda_mla":
        raise NotImplementedError("official Kimi-K3 requires hybrid KDA/NoPE MLA vLLM 0.30 capacity and Scheduler contracts")
    if model.config_sha256 == KIMI_K2_7_CODE_CONFIG_SHA256:
        raise NotImplementedError(
            "official Kimi-K2.7-Code has no bound vLLM 0.30 normal Scheduler adapter; "
            "the existing from_model Scheduler is pinned to 0.11")
    if model.config_sha256 in GLM_BLOCK_FP8_CONFIG_SHA256S:
        raise NotImplementedError(
            "official GLM block-FP8 requires the explicit vLLM 0.30 adapter; "
            "the existing production Scheduler is pinned to 0.11")
    validate_named_target_identity(model)
    if worker_role_operator_group(config.role) == "ffn":
        raise NotImplementedError("the vLLM Scheduler cannot attach to an FFN-only pool")
    if scheduler_config.trust_remote_code:
        raise NotImplementedError("the isolated Scheduler requires local model config without remote code")
    vllm_batch_limit(version=scheduler_config.scheduler_version,
        max_model_len=scheduler_config.max_model_len or model.max_position_embeddings,
        max_requests=config.max_requests, max_batched_tokens=config.max_batched_tokens,
        explicit=True, enable_chunked_prefill=scheduler_config.enable_chunked_prefill, profile_run=False)
    tp = scheduler_config.tensor_parallel_size
    pp = scheduler_config.pipeline_parallel_size
    if pp > 1 and "VLLM_PP_LAYER_PARTITION" in os.environ:
        raise NotImplementedError("vLLM 0.11 uses the plan's layer ranges and rejects VLLM_PP_LAYER_PARTITION")
    # vllm/config/model.py::verify_with_parallel_config and
    # vllm/engine/arg_utils.py::create_engine_config.
    if model.num_attention_heads % tp:
        raise ValueError(f"model attention heads must be divisible by tensor parallel size: {model.num_attention_heads} vs {tp}")
    if pp > model.num_hidden_layers:
        raise ValueError(f"pipeline parallel size {pp} exceeds {model.num_hidden_layers} decoder layers")
    if scheduler_config.enable_expert_parallel and model.num_experts < 1:
        raise ValueError("vLLM expert parallelism requires a model with routed experts")
    if scheduler_config.async_scheduling and (pp > 1 or scheduler_config.mtp_num_speculative_tokens):
        raise ValueError("vLLM 0.11 async scheduling cannot use pipeline parallelism or speculation")
    if model.compute_dtype != {"bfloat16": "bf16", "float16": "fp16"}[scheduler_config.dtype]:
        raise ValueError("vLLM requested dtype disagrees with the canonical model config: "
                         f"requested={scheduler_config.dtype!r}, model={model.compute_dtype!r}")
    if scheduler_config.max_model_len is not None and scheduler_config.max_model_len > model.max_position_embeddings:
        raise ValueError("vLLM max_model_len exceeds the canonical model limit: "
                         f"requested={scheduler_config.max_model_len}, model={model.max_position_embeddings}")
    if model.attention_layout == "standard_gqa":
        model.kv_heads_per_tensor_parallel_rank(tp)
        if model.weight_dtype != model.compute_dtype:
            raise NotImplementedError("scheduler-only standard GQA requires matching compute and weight dtype")
    elif model.attention_layout == "dsv4_sparse_mla":
        if model.model_type != "deepseek_v4" or pp > 1 or scheduler_config.mtp_num_speculative_tokens:
            raise NotImplementedError("0.11 V4 lifecycle groups require one stage of target layers without draft KV")
    elif model.attention_layout not in ("mla", "dsa_mla"):
        raise NotImplementedError(f"no vLLM 0.11 Scheduler cache for {model.attention_layout!r}")
    # The isolated 0.11 Scheduler and FullAttentionSpec take the same unit.
    # vllm/config/cache.py::BlockSize defines the CPU configuration domain.
    # A device backend may separately require a narrower page layout.
    if config.kv_block_size_tokens not in (1, 8, 16, 32, 64, 128):
        raise ValueError(f"vLLM 0.11 BlockSize does not support {config.kv_block_size_tokens} tokens")
    refresh = scheduler_config.ascend_018_cache_block_size
    if refresh is not None and (config.kv_block_size_tokens != refresh.effective_tokens
            or model.model_type not in ("qwen3", "qwen3_moe", "llama")
            or model.attention_layout != "standard_gqa" or config.role not in ("colocated", "prefill", "decode")
            or scheduler_config.mtp_num_speculative_tokens != 0):
        raise ValueError("Ascend 0.18 cache refresh requires a GQA block128 Scheduler without draft tokens")
    if scheduler_config.mtp_num_speculative_tokens:
        if model.mtp_architecture not in ("glm4_moe_mtp", "glm_moe_dsa_mtp", "deepseek_mtp") or model.num_mtp_layers != 1:
            raise NotImplementedError("vLLM 0.11 speculation requires one source-backed GLM or DeepSeek-V3 MTP layer")
        if config.is_prefill_only:
            raise NotImplementedError("vLLM 0.11 prefill hands off prompt KV and one seed without draft state")
        if (worker_role_operator_group(config.role) == "attention" and not config.is_decode_only
                and scheduler_config.mtp_acceptance_policy != "fixed_count"):
            raise NotImplementedError("standalone AF attention vLLM MTP requires fixed_count acceptance")
        replay = scheduler_config.mtp_acceptance_replay
        if config.is_decode_only and replay is not None and (
                replay.schema_version != 2 or replay.scheduler_context.adapter_contract != PD_DECODE_MTP_REPLAY_ADAPTER_CONTRACT):
            raise NotImplementedError("decode-only vLLM MTP replay requires the PD decode replay schema v2 adapter contract")
        if scheduler_config.mtp_acceptance_policy in ("maximum_entropy", "replay") and (
                config.is_decode_only != (scheduler_config.decode_admission_contract_sha256 is not None)):
            raise ValueError("MTP decode admission contract must match the seeded decode role")
    return model


def _vllm011_kv_stage(model: ModelConfig, tp: int, pp: int) -> tuple[int, int, int]:
    """Return the stage with the largest KV footprint and its absolute layer interval."""
    ranges = pipeline_layer_ranges_for_model(model, pp)
    # Mixed lifecycle groups have a single, unpartitioned layer inventory.
    if pp == 1:
        return 0, *ranges[0]
    stage = max(range(pp), key=lambda i: model.kv_bytes_per_token_for_layer_range(tp, *ranges[i]))
    return stage, *ranges[stage]


def _construct_native_scheduler(
    config: BackendConfig,
    scheduler_config: VLLMSchedulerConfig,
):
    from astermind.engine.compute.uni3sim.src.serving.backend.vllm_scheduler_process import (
        _WORKER_ENVIRONMENT_FLAG,
    )
    import os

    if (_WORKER_ENVIRONMENT_FLAG not in os.environ
            or os.environ[_WORKER_ENVIRONMENT_FLAG] != "1"):
        raise RuntimeError(
            "native vLLM Scheduler construction is restricted to the "
            "isolated CPU worker")
    try:
        import torch
        from vllm.config import (
            CacheConfig,
            ParallelConfig,
            SchedulerConfig,
            StructuredOutputsConfig,
        )
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            KVCacheConfig,
            KVCacheGroupSpec,
            KVCacheTensor,
            MLAAttentionSpec,
            SlidingWindowSpec,
        )
        from vllm.v1.structured_output import StructuredOutputManager
    except ImportError as exc:
        raise RuntimeError(
            "vLLMBackend.from_model requires a vLLM v1 installation"
        ) from exc

    model = _vllm011_scheduler_model(config, scheduler_config)
    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[scheduler_config.dtype]
    effective_max_model_len = scheduler_config.max_model_len or model.max_position_embeddings

    from vllm.platforms import current_platform
    if not current_platform.is_cpu():
        raise RuntimeError(
            "isolated vLLM Scheduler worker did not select CpuPlatform")

    native_mtp_engine_config = (
        scheduler_config.mtp_num_speculative_tokens > 0
        and model.mtp_architecture == "glm4_moe_mtp")
    representative_stage, layer_start, layer_end = _vllm011_kv_stage(
        model, scheduler_config.tensor_parallel_size, scheduler_config.pipeline_parallel_size)
    dsv4_capacity_context = None
    if native_mtp_engine_config:
        from vllm.engine.arg_utils import EngineArgs

        engine_args = EngineArgs(
            model=scheduler_config.model,
            tensor_parallel_size=scheduler_config.tensor_parallel_size,
            pipeline_parallel_size=scheduler_config.pipeline_parallel_size,
            enable_expert_parallel=scheduler_config.enable_expert_parallel,
            dtype=scheduler_config.dtype,
            max_model_len=effective_max_model_len,
            gpu_memory_utilization=scheduler_config.gpu_memory_utilization,
            enforce_eager=True,
            trust_remote_code=scheduler_config.trust_remote_code,
            enable_chunked_prefill=scheduler_config.enable_chunked_prefill,
            enable_prefix_caching=(scheduler_config.prefix_cache_mode == "token_ids"),
            max_num_batched_tokens=config.max_batched_tokens,
            max_num_seqs=config.max_requests,
            block_size=config.kv_block_size_tokens,
            load_format="auto",
            skip_tokenizer_init=True,
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": (
                    scheduler_config.mtp_num_speculative_tokens),
            },
        )
        vllm_config = engine_args.create_engine_config()
        native_model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        num_kv_heads = native_model_config.get_num_kv_heads(parallel_config)
        head_size = native_model_config.get_head_size()
        cache_dtype = native_model_config.dtype
        kv_spec_layout = "standard_gqa"
    else:
        native_scheduler_config = SchedulerConfig(
            runner_type="generate",
            max_num_batched_tokens=config.max_batched_tokens,
            max_num_seqs=config.max_requests,
            max_model_len=effective_max_model_len,
            max_num_partial_prefills=1,
            max_long_partial_prefills=1,
            long_prefill_token_threshold=0,
            enable_chunked_prefill=(
                scheduler_config.enable_chunked_prefill),
            is_multimodal_model=False,
            policy="fcfs",
            num_lookahead_slots=(
                scheduler_config.mtp_num_speculative_tokens),
            disable_chunked_mm_input=False,
            disable_hybrid_kv_cache_manager=False,
            async_scheduling=scheduler_config.async_scheduling,
        )
        cache_config = CacheConfig(
            block_size=config.kv_block_size_tokens,
            gpu_memory_utilization=scheduler_config.gpu_memory_utilization,
            cache_dtype="auto",
            is_attention_free=False,
            sliding_window=None,
            enable_prefix_caching=(scheduler_config.prefix_cache_mode == "token_ids"),
        )
        parallel_config = ParallelConfig(
            tensor_parallel_size=scheduler_config.tensor_parallel_size,
            pipeline_parallel_size=scheduler_config.pipeline_parallel_size,
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_rank=0,
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            enable_expert_parallel=(
                scheduler_config.enable_expert_parallel),
            enable_eplb=False,
            distributed_executor_backend="uni",
            decode_context_parallel_size=1,
        )
        if (scheduler_config.pipeline_parallel_size > 1
                and model.attention_layout == "standard_gqa"):
            from vllm.engine.arg_utils import EngineArgs

            native_model_config = EngineArgs(
                model=scheduler_config.model,
                tensor_parallel_size=scheduler_config.tensor_parallel_size,
                pipeline_parallel_size=(
                    scheduler_config.pipeline_parallel_size),
                dtype=scheduler_config.dtype,
                max_model_len=effective_max_model_len,
                trust_remote_code=False,
                load_format="auto",
                skip_tokenizer_init=True,
            ).create_model_config()
            native_model_config.verify_with_parallel_config(parallel_config)
        model_view = _SchedulerModelView(
            max_model_len=effective_max_model_len,
            vocab_size=model.vocab_size,
            dtype=torch_dtype,
        )
        if scheduler_config.mtp_num_speculative_tokens:
            speculative_config = _SchedulerSpeculativeConfig(
                method="mtp",
                num_speculative_tokens=(
                    scheduler_config.mtp_num_speculative_tokens),
                draft_model_config=_SchedulerDraftModelConfig(
                    hf_config=_SchedulerDraftHFConfig(
                        model_type=model.mtp_architecture,
                        num_nextn_predict_layers=model.num_mtp_layers,
                    ),
                    max_model_len=effective_max_model_len,
                ),
            )
        else:
            speculative_config = None
        vllm_config = _SchedulerOnlyVllmConfig(
            model_config=model_view,
            cache_config=cache_config,
            parallel_config=parallel_config,
            scheduler_config=native_scheduler_config,
            structured_outputs_config=StructuredOutputsConfig(),
            kv_geometry_representative_pipeline_stage_rank=(
                representative_stage),
            kv_geometry_representative_layer_start=layer_start,
            kv_geometry_representative_layer_end=layer_end,
            speculative_config=speculative_config,
        )
        if model.attention_layout == "standard_gqa":
            num_kv_heads = model.kv_heads_per_tensor_parallel_rank(
                scheduler_config.tensor_parallel_size)
            head_size = model.head_dim
            kv_spec_layout = "standard_gqa"
        elif model.attention_layout == "mla":
            num_kv_heads = 1
            head_size = model.kv_lora_rank + model.qk_rope_head_dim
            kv_spec_layout = "mla"
        elif model.attention_layout == "dsa_mla":
            # The pinned control-plane Scheduler only consumes block counts.
            # Represent DSA as one manager group whose page is the exact sum
            # of every compressed-MLA and full-indexer cache page; the tensor
            # list below still preserves the real per-layer ownership/bytes.
            dsa_bytes_per_token = (
                model.kv_bytes_per_token_for_layer_range(
                    scheduler_config.tensor_parallel_size,
                    layer_start,
                    layer_end,
                ))
            if dsa_bytes_per_token % model.dtype_bytes:
                raise RuntimeError(
                    "GLM-5.2 DSA KV bytes must be representable by the "
                    "Scheduler aggregate cache dtype")
            num_kv_heads = 1
            head_size = dsa_bytes_per_token // model.dtype_bytes
            kv_spec_layout = "dsa_aggregate"
        elif model.attention_layout == "dsv4_sparse_mla":
            # DeepSeek-V4 decomposes into per-lifecycle Scheduler cache
            # groups (ModelConfig.dsv4_scheduler_cache_groups): windowed
            # caches (SWA window, FP32 compressor partial states) become
            # SlidingWindow groups whose per-request footprint caps at the
            # upstream window, and unbounded streams (compressed KV,
            # indexer K) become FullAttention groups with the upstream
            # 576-byte-aligned page geometry.  With prefix caching disabled
            # the pinned 0.11.0 coordinator imposes no group-type
            # constraints, so each group gets its real manager lifecycle.
            dsv4_groups = model.dsv4_scheduler_cache_groups(
                config.kv_block_size_tokens)
            dsv4_capacity_context = (dsv4_groups, model)
            num_kv_heads = 1
            head_size = 0
            kv_spec_layout = "dsv4_lifecycle"
        else:
            raise AssertionError(
                "validated scheduler layout changed before KV construction")
        cache_dtype = torch_dtype

    if not isinstance(vllm_config.model_config.dtype, torch.dtype):
        raise TypeError(
            "vLLM model_config.dtype must be a torch.dtype, got "
            f"{type(vllm_config.model_config.dtype).__name__}")
    if kv_spec_layout == "standard_gqa":
        cache_spec = FullAttentionSpec(
            block_size=config.kv_block_size_tokens,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=cache_dtype,
        )
    elif kv_spec_layout in ("mla", "dsa_aggregate"):
        cache_spec = MLAAttentionSpec(
            block_size=config.kv_block_size_tokens,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=cache_dtype,
            cache_dtype_str=None,
        )
    elif kv_spec_layout == "dsv4_lifecycle":
        cache_spec = None
    else:
        raise AssertionError(
            f"unhandled Scheduler KV spec layout: {kv_spec_layout!r}")
    if kv_spec_layout == "dsv4_lifecycle":
        # One Scheduler group per cache lifecycle class; virtual layer names
        # carry the component kind so each physical layer's caches join the
        # groups of their real lifecycle (review-06 R1).
        dsv4_kv_group_specs = []
        dsv4_kv_tensors = []
        for group in dsv4_groups:
            if group.lifecycle == "sliding_window":
                # SlidingWindowSpec pages charge the K+V pair
                # (2 * block * head * dtype); the FP32 state pages divide
                # exactly, the SWA row is ceiled to an even 586 bytes in the
                # ModelConfig group table.
                if group.page_bytes % (2 * group.block_tokens):
                    raise RuntimeError(
                        "DeepSeek-V4 sliding cache group page must cover "
                        f"whole K+V token bytes: kind={group.kind!r}, "
                        f"page={group.page_bytes}, "
                        f"block_tokens={group.block_tokens}")
                group_spec = SlidingWindowSpec(
                    block_size=group.block_tokens,
                    num_kv_heads=1,
                    head_size=group.page_bytes // (2 * group.block_tokens),
                    dtype=torch.uint8,
                    sliding_window=group.window_tokens,
                )
            elif group.lifecycle == "stream":
                # MLAAttentionSpec pages charge the single compressed
                # latent row (block * head * dtype), matching the upstream
                # compressed-KV/indexer-K storage.
                if group.page_bytes % group.block_tokens:
                    raise RuntimeError(
                        "DeepSeek-V4 stream cache group page must cover "
                        f"whole token bytes: kind={group.kind!r}, "
                        f"page={group.page_bytes}, "
                        f"block_tokens={group.block_tokens}")
                group_spec = MLAAttentionSpec(
                    block_size=group.block_tokens,
                    num_kv_heads=1,
                    head_size=group.page_bytes // group.block_tokens,
                    dtype=torch.uint8,
                    cache_dtype_str=None,
                )
            else:
                raise AssertionError(
                    f"unhandled DeepSeek-V4 cache lifecycle: "
                    f"{group.lifecycle!r}")
            if group_spec.page_size_bytes != group.page_bytes:
                raise RuntimeError(
                    "DeepSeek-V4 Scheduler spec page disagrees with the "
                    f"ModelConfig cache group: kind={group.kind!r}, "
                    f"spec={group_spec.page_size_bytes}, "
                    f"model={group.page_bytes}")
            group_layer_names = [
                f"model.layers.{index}.self_attn.attn:{group.kind}"
                for index in group.layer_indices
            ]
            dsv4_kv_group_specs.append(KVCacheGroupSpec(
                layer_names=group_layer_names, kv_cache_spec=group_spec))
            dsv4_kv_tensors.extend(
                KVCacheTensor(
                    size=config.num_kv_blocks * group.page_bytes,
                    shared_by=[layer_name],
                )
                for layer_name in group_layer_names
            )
        kv_cache_config = KVCacheConfig(
            num_blocks=config.num_kv_blocks,
            kv_cache_tensors=dsv4_kv_tensors,
            kv_cache_groups=dsv4_kv_group_specs,
        )
        layer_names = [
            layer_name
            for group in dsv4_kv_group_specs
            for layer_name in group.layer_names
        ]
        page_bytes = None
    else:
        layer_names = [
            f"model.layers.{index}.self_attn.attn"
            for index in range(layer_start, layer_end)
        ]
    if kv_spec_layout != "dsv4_lifecycle":
        page_bytes = cache_spec.page_size_bytes
    if kv_spec_layout == "dsa_aggregate":
        compressed_page_bytes = (
            config.kv_block_size_tokens
            * (model.kv_lora_rank + model.qk_rope_head_dim)
            * model.dtype_bytes
        )
        index_page_bytes = config.kv_block_size_tokens * (
            model.index_head_dim + model.index_head_dim // 128 * 4)
        dsa_tensor_page_bytes = []
        for indexer_type in model.indexer_types[layer_start:layer_end]:
            if indexer_type == "full":
                layer_page_bytes = (
                    compressed_page_bytes + index_page_bytes)
            elif indexer_type == "shared":
                layer_page_bytes = compressed_page_bytes
            else:
                raise AssertionError(
                    f"unhandled GLM-5.2 indexer type: {indexer_type!r}")
            dsa_tensor_page_bytes.append(layer_page_bytes)
        tensor_page_bytes = tuple(dsa_tensor_page_bytes)
        if sum(tensor_page_bytes) != page_bytes:
            raise RuntimeError(
                "GLM-5.2 per-layer DSA cache tensors disagree with the "
                "aggregate Scheduler cache spec")
    elif kv_spec_layout in ("standard_gqa", "mla"):
        tensor_page_bytes = (page_bytes,) * len(layer_names)
    elif kv_spec_layout == "dsv4_lifecycle":
        tensor_page_bytes = None
    else:
        raise AssertionError(
            f"unhandled Scheduler tensor layout: {kv_spec_layout!r}")
    if kv_spec_layout != "dsv4_lifecycle":
        kv_cache_config = KVCacheConfig(
            num_blocks=config.num_kv_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=config.num_kv_blocks * layer_page_bytes,
                    shared_by=[layer_name],
                )
                for layer_name, layer_page_bytes in zip(
                    layer_names, tensor_page_bytes, strict=True)
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=layer_names, kv_cache_spec=cache_spec)
            ],
        )
    actual_tensor_owners = tuple(
        tuple(tensor.shared_by)
        for tensor in kv_cache_config.kv_cache_tensors
    )
    expected_tensor_owners = tuple((layer_name,) for layer_name in layer_names)
    if actual_tensor_owners != expected_tensor_owners:
        raise RuntimeError(
            "vLLM Scheduler KV tensors must be owned one per layer: "
            f"actual={actual_tensor_owners!r}, "
            f"expected={expected_tensor_owners!r}")
    if kv_spec_layout != "dsv4_lifecycle":
        if page_bytes % config.kv_block_size_tokens:
            raise RuntimeError(
                "vLLM Scheduler KV page bytes must divide by block tokens")
    total_tensor_bytes = sum(
        tensor.size for tensor in kv_cache_config.kv_cache_tensors)
    capacity_denominator = (
        config.num_kv_blocks * config.kv_block_size_tokens)
    if model.attention_layout == "dsv4_sparse_mla":
        # The lifecycle groups no longer have a uniform per-token byte rate:
        # windowed caches cap per request at their window, streams charge
        # 576-aligned pages.  The constructed tensors are validated
        # component-by-component against the ModelConfig group table above;
        # BackendConfig keeps the conservative ceiled full-rate per-token
        # total as the cross-lane reporting charge (evaluation computes it
        # from the same ModelConfig Fraction).
        model_kv_bytes_per_token = (
            model.kv_bytes_per_token_per_parallel_rank(
                scheduler_config.tensor_parallel_size,
                scheduler_config.pipeline_parallel_size))
        model_kv_bytes_per_token_ceiled = (
            -(-model_kv_bytes_per_token.numerator
              // model_kv_bytes_per_token.denominator))
        if config.kv_bytes_per_token != model_kv_bytes_per_token_ceiled:
            raise RuntimeError(
                "BackendConfig KV bytes disagree with the ceiled DeepSeek-V4 "
                "per-rank attention-cache capacity: "
                f"backend={config.kv_bytes_per_token}, "
                f"model={model_kv_bytes_per_token_ceiled}")
    else:
        if total_tensor_bytes % capacity_denominator:
            raise RuntimeError(
                "vLLM Scheduler KV tensor bytes must divide by its block "
                "capacity")
        constructed_kv_bytes_per_token = (
            total_tensor_bytes // capacity_denominator)
        model_kv_bytes_per_token = model.kv_bytes_per_token_for_layer_range(
            scheduler_config.tensor_parallel_size,
            layer_start,
            layer_end,
        )
        if constructed_kv_bytes_per_token != model_kv_bytes_per_token:
            raise RuntimeError(
                "vLLM Scheduler KV spec disagrees with ModelConfig capacity: "
                f"constructed={constructed_kv_bytes_per_token}, "
                f"model={model_kv_bytes_per_token}")
        if config.kv_bytes_per_token != model_kv_bytes_per_token:
            raise RuntimeError(
                "BackendConfig KV bytes disagree with the representative "
                "maximum-KV-geometry pipeline stage: "
                f"backend={config.kv_bytes_per_token}, "
                f"model={model_kv_bytes_per_token}")
    vllm_config.cache_config.num_gpu_blocks = config.num_kv_blocks
    vllm_config.cache_config.num_gpu_blocks_override = config.num_kv_blocks
    _validate_effective_scheduler_config(
        vllm_config,
        config,
        scheduler_config,
    )
    scheduler_class = (
        AsyncScheduler if scheduler_config.async_scheduling else Scheduler
    )
    scheduler = scheduler_class(
        vllm_config,
        kv_cache_config,
        StructuredOutputManager(vllm_config),
    )
    return scheduler, vllm_config, dsv4_capacity_context


def _validate_effective_scheduler_config(
    vllm_config: Any,
    config: BackendConfig,
    requested: VLLMSchedulerConfig,
) -> None:
    """Fail if pinned vLLM rewrites a scheduler limit outside our contract."""

    scheduler = vllm_config.scheduler_config
    cache = vllm_config.cache_config
    parallel = vllm_config.parallel_config
    if requested.enable_chunked_prefill is not True:
        raise RuntimeError("requested vLLM chunked prefill must be true")
    if scheduler.enable_chunked_prefill is not True:
        raise RuntimeError("vLLM effective enable_chunked_prefill is not true")
    if scheduler.chunked_prefill_enabled is not True:
        raise RuntimeError("vLLM effective chunked_prefill_enabled is not true")
    if scheduler.max_num_batched_tokens != config.max_batched_tokens:
        raise RuntimeError(
            "vLLM rewrote max_num_batched_tokens: "
            f"requested={config.max_batched_tokens}, "
            f"effective={scheduler.max_num_batched_tokens}")
    if scheduler.max_num_seqs != config.max_requests:
        raise RuntimeError(
            "vLLM rewrote max_num_seqs: "
            f"requested={config.max_requests}, "
            f"effective={scheduler.max_num_seqs}")
    expected_max_model_len = requested.max_model_len
    if expected_max_model_len is None:
        expected_max_model_len = vllm_config.model_config.max_model_len
    if scheduler.max_model_len != expected_max_model_len:
        raise RuntimeError(
            "vLLM rewrote max_model_len: "
            f"expected={expected_max_model_len}, "
            f"effective={scheduler.max_model_len}")
    if scheduler.policy != "fcfs":
        raise RuntimeError(
            f"vLLM scheduler policy must be 'fcfs', got {scheduler.policy!r}")
    if (scheduler.max_num_partial_prefills != 1
            or scheduler.max_long_partial_prefills != 1
            or scheduler.long_prefill_token_threshold != 0):
        raise RuntimeError(
            "vLLM partial-prefill policy differs from the pinned baseline")
    if scheduler.disable_chunked_mm_input is not False:
        raise RuntimeError(
            "vLLM chunked multimodal input must remain disabled")
    if scheduler.async_scheduling is not requested.async_scheduling:
        raise RuntimeError(
            "vLLM effective async scheduling disagrees with the requested "
            "Scheduler control-plane mode")
    expected_lookahead = requested.mtp_num_speculative_tokens
    if scheduler.num_lookahead_slots != expected_lookahead:
        raise RuntimeError(
            "vLLM speculative lookahead disagrees with MTP config: "
            f"requested={expected_lookahead}, "
            f"effective={scheduler.num_lookahead_slots}")
    speculative = vllm_config.speculative_config
    if requested.mtp_num_speculative_tokens == 0:
        if speculative is not None:
            raise RuntimeError("vLLM speculative decoding must be disabled")
    else:
        if speculative is None:
            raise RuntimeError("vLLM dropped the requested MTP configuration")
        if speculative.method != "mtp":
            raise RuntimeError(
                "vLLM speculative method must remain 'mtp', got "
                f"{speculative.method!r}")
        if (speculative.num_speculative_tokens
                != requested.mtp_num_speculative_tokens):
            raise RuntimeError(
                "vLLM rewrote the requested MTP proposal count")
        if speculative.disable_padded_drafter_batch is not False:
            raise RuntimeError(
                "pinned vLLM MTP workload requires padded drafter batches")
        draft_model_config = speculative.draft_model_config
        if draft_model_config is None:
            raise RuntimeError("vLLM MTP requires an effective draft model")
        draft_hf_config = draft_model_config.hf_config
        if draft_hf_config.model_type not in (
                "glm4_moe_mtp", "glm_moe_dsa_mtp", "deepseek_mtp"):
            raise NotImplementedError(
                "Serving MTP workload requires a source-backed GLM or "
                "DeepSeek-V3 MTP architecture")
        if draft_hf_config.num_nextn_predict_layers != 1:
            raise NotImplementedError(
                "Serving GLM/DeepSeek MTP workload currently supports one "
                "MTP layer")
        if draft_hf_config.model_type == "glm4_moe_mtp":
            if draft_hf_config.num_hidden_layers != 0:
                raise RuntimeError(
                    "vLLM GLM4 MTP draft config must start at decoder layer "
                    "zero")
        elif draft_hf_config.model_type in ("glm_moe_dsa_mtp", "deepseek_mtp"):
            if not isinstance(
                    draft_model_config, _SchedulerDraftModelConfig):
                raise RuntimeError(
                    "GLM-5.2/DeepSeek-V3 MTP must use the scheduler-only "
                    "draft contract")
        else:
            raise AssertionError("validated MTP draft architecture changed")
        effective_draft_max_model_len = draft_model_config.max_model_len
        if effective_draft_max_model_len is None:
            effective_draft_max_model_len = vllm_config.model_config.max_model_len
        if (isinstance(effective_draft_max_model_len, bool)
                or not isinstance(effective_draft_max_model_len, int)
                or effective_draft_max_model_len <= 0):
            raise RuntimeError(
                "vLLM MTP draft max model length must be a positive integer")
    if vllm_config.kv_transfer_config is not None:
        raise RuntimeError("vLLM native KV transfer must be disabled")
    if cache.enable_prefix_caching != (requested.prefix_cache_mode == "token_ids"):
        raise RuntimeError("vLLM effective prefix caching disagrees with requested mode")
    if cache.block_size != config.kv_block_size_tokens:
        raise RuntimeError(
            "vLLM rewrote KV block size: "
            f"requested={config.kv_block_size_tokens}, "
            f"effective={cache.block_size}")
    if cache.gpu_memory_utilization != requested.gpu_memory_utilization:
        raise RuntimeError(
            "vLLM rewrote gpu_memory_utilization: "
            f"requested={requested.gpu_memory_utilization}, "
            f"effective={cache.gpu_memory_utilization}")
    if cache.num_gpu_blocks != config.num_kv_blocks:
        raise RuntimeError(
            "vLLM effective KV block count disagrees with BackendConfig")
    if cache.num_gpu_blocks_override != config.num_kv_blocks:
        raise RuntimeError(
            "vLLM KV block override disagrees with BackendConfig")
    if cache.cache_dtype != "auto":
        raise RuntimeError("vLLM KV cache dtype must remain model-derived")
    if cache.is_attention_free is not False:
        raise RuntimeError("vLLM text baseline requires attention KV cache")
    if cache.sliding_window is not None:
        raise NotImplementedError(
            "the vLLM scheduler baseline does not support sliding-window KV")
    expected_world_size = (
        requested.tensor_parallel_size * requested.pipeline_parallel_size)
    if (parallel.tensor_parallel_size != requested.tensor_parallel_size
            or parallel.pipeline_parallel_size
            != requested.pipeline_parallel_size
            or parallel.data_parallel_size != 1
            or parallel.data_parallel_rank != 0
            or parallel.decode_context_parallel_size != 1
            or parallel.world_size != expected_world_size):
        raise RuntimeError(
            "vLLM effective parallel config disagrees with the requested "
            "Scheduler control-plane scope")
    if (parallel.enable_expert_parallel
            is not requested.enable_expert_parallel):
        raise RuntimeError(
            "vLLM effective expert-parallel enablement disagrees with the "
            "requested Scheduler control-plane scope")


def _make_native_request(
    vllm_config: Any,
    request: RequestSpec,
    *,
    dummy_token_id: int,
    max_output_tokens: int | None = None,
    scheduler_version: str = "0.11.0",
    hash_block_size: int | None = None,
    plain_greedy: bool = False,
):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    dummy_token_id = _vllm_integer(dummy_token_id, "dummy_token_id")
    if not hasattr(vllm_config.model_config, "get_vocab_size"):
        raise TypeError("vLLM model_config.get_vocab_size must be callable")
    get_vocab_size = vllm_config.model_config.get_vocab_size
    if not callable(get_vocab_size):
        raise TypeError("vLLM model_config.get_vocab_size must be callable")
    vocab_size = _vllm_integer(
        get_vocab_size(),
        "model vocab_size",
    )
    if vocab_size <= 0:
        raise ValueError("vLLM model vocab_size must be positive")
    if not 0 <= dummy_token_id < vocab_size:
        raise ValueError(
            "vLLM dummy_token_id must be within the model vocabulary")
    if max_output_tokens is not None:
        max_output_tokens = _vllm_integer(
            max_output_tokens, "max_output_tokens")
        if max_output_tokens <= 0:
            raise ValueError("vLLM max_output_tokens must be positive")
    output_limit = (
        request.output_tokens
        if max_output_tokens is None
        else max_output_tokens
    )
    block_hasher = None
    scoped = request.private_prefix is not None or request.cache_namespace is not None
    if scoped and not vllm_config.cache_config.enable_prefix_caching:
        raise ValueError("scoped prefix identity requires native prefix caching")
    if request.private_prefix is not None and scheduler_version != "0.30.0":
        raise ValueError("private prefix placement requires native vLLM 0.30 prefix caching")
    request.validate_token_identity(vocab_size,
        require_complete=(vllm_config.cache_config.enable_prefix_caching
                          and request.private_prefix is None and request.prompt_token_ids is None))
    if vllm_config.cache_config.enable_prefix_caching:
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher
        if scheduler_version == "0.30.0":
            from vllm.utils.hashing import get_hash_fn_by_name
        elif scheduler_version == "0.11.0":
            from vllm.utils import get_hash_fn_by_name
        else:
            raise ValueError("unsupported vLLM prefix hash API version")
        hash_fn = get_hash_fn_by_name(vllm_config.cache_config.prefix_caching_hash_algo)
        if hash_block_size is None:
            hash_block_size = vllm_config.cache_config.block_size
        hash_block_size = _vllm_integer(
            hash_block_size, "prefix hash block size")
        if hash_block_size < 1:
            raise ValueError("vLLM prefix hash block size must be positive")
        block_hasher = get_request_block_hasher(hash_block_size, hash_fn)
    version_fields = {}
    if request.private_prefix is not None and block_hasher is not None:
        version_fields["cache_salt"] = "private:" + request.request_id
    elif request.prompt_token_ids is not None and block_hasher is not None:
        if request.cache_namespace is not None:
            version_fields["cache_salt"] = "shared:" + request.cache_namespace
        if request.output_token_ids is None:
            # No transcript is available. Only full prompt blocks establish
            # shared identity. The simulator's sampled IDs must stay private.
            original_hasher = block_hasher
            def block_hasher(native):
                return [key if (index + 1) * hash_block_size <= request.input_tokens
                        else hash_fn(("private-output", request.request_id, key))
                        for index, key in enumerate(original_hasher(native), len(native.block_hashes))]
    if scheduler_version == "0.11.0":
        version_fields["eos_token_id"] = None
    elif scheduler_version != "0.30.0":
        raise ValueError("unsupported vLLM Request API version")
    return Request(
        request_id=request.request_id,
        prompt_token_ids=(list(request.prompt_token_ids) if request.prompt_token_ids is not None
                          else [dummy_token_id] * request.input_tokens if request.private_prefix is not None
                          else _LengthOnlyTokenIds(dummy_token_id, request.input_tokens)),
        sampling_params=(SamplingParams(max_tokens=output_limit, temperature=0.0)
                         if plain_greedy else SamplingParams(max_tokens=output_limit)),
        pooling_params=None,
        arrival_time=request.arrival_time_s,
        block_hasher=block_hasher,
        **version_fields,
    )


def _vllm030_v2_resumed_request_ids(new_requests, cached_resumed_ids,
                                   status_before, reloaded_preemptions=()):
    """Read MRV2 resume ownership from native new records and prior states."""
    if cached_resumed_ids:
        raise RuntimeError("vLLM 0.30 MRV2 cannot retain cached resume flags")
    new_ids = tuple(_vllm_request_id(request.req_id) for request in new_requests)
    if len(new_ids) != len(set(new_ids)):
        raise ValueError("vLLM 0.30 MRV2 new request IDs contain duplicates")
    if not set(new_ids).issubset(status_before):
        raise ValueError("vLLM 0.30 MRV2 new record has an unknown request")
    return tuple(request_id for request_id in new_ids
                 if status_before[request_id] == "PREEMPTED" or request_id in reloaded_preemptions)


def _vllm030_last_nondraft_token_id(request: Any) -> int:
    """Read the scheduler Request equivalent of CachedRequestState.get_token_id(num_tokens - 1)."""
    if request.output_token_ids:
        return request.output_token_ids[-1]
    if request.prompt_token_ids is None:
        raise ValueError("MTP backup token ID is unknown for a prompt supplied via embeddings")
    if not request.prompt_token_ids:
        raise ValueError("MTP backup requires at least one prompt or output token")
    return request.prompt_token_ids[-1]


def _vllm030_discard_sampled_tokens(*, computed_tokens, scheduled_tokens, num_tokens):
    """GMR _prepare_inputs discard mask, before sampling/output clipping.

    gpu_model_runner.py uses optimistic_seq_lens < CachedRequestState.num_tokens.
    The bridge's schedule base plus its physical row count is that same
    optimistic sequence length. Native Request.num_tokens excludes drafts.
    """
    computed = _vllm_integer(computed_tokens, "sample discard computed tokens")
    scheduled = _vllm_integer(scheduled_tokens, "sample discard scheduled tokens")
    boundary = _vllm_integer(num_tokens, "sample discard native token boundary")
    if computed < 0 or scheduled <= 0 or boundary < 0:
        raise ValueError("sample discard requires nonnegative native positions and positive scheduled rows")
    return computed + scheduled < boundary


def _resumed_native_request_ids(cached: Any, request_ids: tuple[str, ...],
                                scheduler_version: str) -> tuple[str, ...]:
    if len(request_ids) != len(set(request_ids)):
        raise ValueError("vLLM cached request IDs contain duplicates")
    if scheduler_version == "0.30.0":
        resumed = cached.resumed_req_ids
        if not isinstance(resumed, set) or any(not isinstance(value, str) for value in resumed):
            raise TypeError("vLLM 0.30 resumed_req_ids must be a set of request IDs")
        if not resumed.issubset(request_ids):
            raise ValueError("vLLM 0.30 resumed an uncached request")
        return tuple(request_id for request_id in request_ids if request_id in resumed)
    if scheduler_version == "0.11.0":
        flags = tuple(cached.resumed_from_preemption)
        if len(request_ids) != len(flags):
            raise RuntimeError("vLLM returned inconsistent resumed-from-preemption metadata")
        if any(not isinstance(flag, bool) for flag in flags):
            raise TypeError("vLLM resumed-from-preemption flags must be boolean")
        return tuple(request_id for request_id, resumed in zip(request_ids, flags, strict=True) if resumed)
    raise ValueError("unsupported vLLM cached request API version")


def _verify_content_hash_state_disabled(native_request: Any,
                                        scheduler_version: str = "0.11.0") -> None:
    """Fail if a synthetic length-only request acquires content identity."""

    if native_request.block_hashes != []:
        raise RuntimeError(
            "length-only vLLM request unexpectedly contains block hashes")
    if scheduler_version == "0.11.0":
        hasher = native_request.get_hash_new_full_blocks
    elif scheduler_version == "0.30.0":
        hasher = native_request._block_hasher
    else:
        raise ValueError("unsupported vLLM request hashing API version")
    if hasher is not None:
        raise RuntimeError(
            "length-only vLLM request unexpectedly enables content hashing")


def _validated_mtp_draft_rows(frames, step_id, request_ids, depth, vocab_size):
    """Validate the actual executed proposer batch immediately before feedback."""
    if frames is None or step_id not in frames:
        raise ValueError(f"executed MTP proposer requires real draft IDs for step {step_id!r}")
    frame = frames[step_id]
    if not isinstance(frame, Mapping) or set(frame) != set(request_ids):
        raise ValueError("MTP draft request IDs must exactly match the executed proposer batch")
    if any(not isinstance(tokens, tuple) or len(tokens) != depth
            or any(type(token) is not int or token < 0 for token in tokens)
            for tokens in frame.values()):
        raise ValueError("MTP draft IDs must be nonnegative integer tuples covering proposer depth")
    if any(token >= vocab_size for tokens in frame.values() for token in tokens):
        raise ValueError("MTP draft IDs must be within the model vocabulary")
    return [list(frame[request_id]) for request_id in request_ids]


def _fake_model_runner_output(
    native_output: Any,
    generated_tokens: dict[str, int],
    dummy_token_id: int,
):
    from vllm.v1.outputs import ModelRunnerOutput

    request_ids = list(native_output.num_scheduled_tokens)
    if tuple(generated_tokens) != tuple(request_ids):
        raise ValueError(
            "generated_tokens must preserve native vLLM request order: "
            f"native={request_ids}, normalized={list(generated_tokens)}")
    scheduled_spec_tokens = native_output.scheduled_spec_decode_tokens
    sampled_token_ids = []
    for request_id in request_ids:
        generated = _vllm_integer(
            generated_tokens[request_id], "generated token count")
        draft_token_ids = (
            list(scheduled_spec_tokens[request_id])
            if request_id in scheduled_spec_tokens
            else []
        )
        if draft_token_ids:
            if not 1 <= generated <= len(draft_token_ids) + 1:
                raise ValueError(
                    "speculative vLLM output must contain an accepted draft "
                    "prefix followed by one terminal token")
            sampled_token_ids.append(
                draft_token_ids[:generated - 1] + [dummy_token_id])
        elif generated in (0, 1):
            sampled_token_ids.append([dummy_token_id] * generated)
        else:
            raise ValueError(
                "non-speculative vLLM steps must generate zero or one token")
    return ModelRunnerOutput(
        req_ids=request_ids,
        req_id_to_index={request_id: index for index, request_id in enumerate(request_ids)},
        sampled_token_ids=sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def vllm_batch_limit(*, version: str, max_model_len: int, max_requests: int,
                     max_batched_tokens: int, explicit: bool, enable_chunked_prefill: bool,
                     profile_run: bool) -> int:
    """Check the native scheduler and startup profile against the chosen context."""
    tokens = max_batched_tokens
    if version == "0.30.0" and profile_run:
        # profile_run assigns the entire remainder to the last dummy row.
        per_row, extra = divmod(tokens, max_requests)
        if per_row + extra > max_model_len:
            if explicit:
                raise ValueError(f"vLLM {version} startup profile with max_batched_tokens={tokens} and "
                                 f"max_requests={max_requests} needs a row of {per_row + extra} tokens, "
                                 f"exceeding context {max_model_len} (scheduler.max_model_len)")
            tokens = min(per_row, max_model_len) * max_requests
    elif version not in ("0.11.0", "0.30.0"):
        raise ValueError(f"unsupported vLLM Scheduler version {version!r}")
    if tokens < max_requests:
        raise ValueError(f"vLLM max_batched_tokens={tokens} must cover max_requests={max_requests}")
    if not enable_chunked_prefill and tokens < max_model_len:
        raise ValueError(f"vLLM unchunked prefill requires max_batched_tokens={tokens} "
                         f"to cover max_model_len={max_model_len}")
    return tokens


def observed_gqa_requires_vllm030(hardware) -> bool:
    """The FA3 forward partition is defined by the vLLM 0.30 caller."""
    return hardware.supports_source_contract("vllm_0_30_fa3_gqa_fresh_prefill")


def resolve_vllm_version(model, hardware, deployment, *, version, connector, launch_strategy,
                         needs_identity, enable_chunked_prefill):
    """Select one compatible native scheduler release for the engine group."""
    if version not in (None, "0.11.0", "0.30.0"):
        raise ValueError(f"unsupported vLLM Scheduler version {version!r}")
    requirements = []
    if connector == "simple_cpu":
        requirements.append("SimpleCPU")
    if not enable_chunked_prefill:
        requirements.append("unchunked prefill")
    if needs_identity and deployment.mode != "colocated":
        requirements.append("scoped prefix admission at disaggregated pools")
    if (model.attention_layout in ("hybrid_kda_mla", "dsv4_sparse_mla", "dsa_mla")
            or model.attention_layout == "mla" and model.weight_dtype == "mixed_int4_bf16"):
        requirements.append("native cache specification")
    if model.attention_layout == "standard_gqa" and launch_strategy == "observed":
        for hw in hardware.values():
            if observed_gqa_requires_vllm030(hw):
                requirements.append(f"{hw.hardware_id} observed FA3 GQA source")
    if (len(hardware) > 1 and model.attention_layout == "standard_gqa"
            and deployment.mode in ("pd_disagg", "pd_af_disagg")):
        requirements.append("native layout evidence at heterogeneous PD endpoints")
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_capacity import pool_layer_partition

    # Preserve automatic device-program selection for existing experiments.
    # An explicit 0.11 Scheduler may use the same uniform target pages for
    # every TP degree and every native PP stage, including uneven stages.
    preferences = []
    for pool in deployment.worker_pools.values():
        config = pool.parallel_plan.config
        if not config.is_rank_local or config.independent_expert_axis:
            requirements.append(f"{pool.name} projected cache allocation")
        if pool_layer_partition(model, pool) is not None:
            requirements.append(f"{pool.name} explicit pipeline partition")
        if (model.attention_layout == "mla" and model.weight_dtype == "fp8"
                and (config.enable_expert_parallel or config.pipeline_parallel_size > 1
                     or config.data_parallel_size > 1 or config.context_parallel_size > 1)):
            preferences.append(f"{pool.name} distributed MLA cache placement")
        if model.attention_layout == "standard_gqa" and (
                config.tensor_parallel_size > 2 or (model.num_experts and config.tensor_parallel_size > 1
                    and not config.enable_expert_parallel)):
            preferences.append(f"{pool.name} parallel Scheduler geometry")

    if version is None:
        if requirements or preferences:
            return "0.30.0", requirements + preferences
        if model.attention_layout == "standard_gqa" and any(
                observed_gqa_requires_vllm030(hw) for hw in hardware.values()):
            return "0.30.0", ["default native FA3 GQA program"]
        if model.attention_layout == "standard_gqa" and any(
                p.parallel_plan.config.pipeline_parallel_size > 1 for p in deployment.worker_pools.values()):
            return "0.30.0", ["general contiguous GQA pipeline source"]
        return "0.11.0", ["native vLLM default"]
    if requirements and version != "0.30.0":
        raise ValueError(f"scheduler.version={version} conflicts with {', '.join(requirements)} requiring vLLM 0.30.0")
    return version, ["explicit scheduler.version", *requirements]


def scheduler_dtype_for_model(model) -> str:
    if model.compute_dtype == "bf16":
        return "bfloat16"
    if model.compute_dtype == "fp16":
        return "float16"
    raise NotImplementedError(f"vLLM Scheduler requires BF16 or FP16 compute, got {model.compute_dtype!r}")


def simple_cpu_host_limit(pool, model, policy, block, *, cache_dtype, include_draft, host_bytes, requests):
    """Return a whole-page quota with the native SimpleCPU null page reserved."""
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import worker_role_phase
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_config import host_capacity_per_rank
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_capacity import pool_cache_strides

    if model.attention_layout in ("dsv4_sparse_mla", "hybrid_kda_mla"):
        # Native worker placement determines the padded row size at startup.
        # Pass the per-rank byte ceiling, then bind only addressable rows.
        if host_bytes < len(pool.ranks):
            raise ValueError("insufficient Host bytes per worker for SimpleCPU")
        return host_bytes // len(pool.ranks)
    strides = pool_cache_strides(model, policy.binding, cache_dtype=cache_dtype, include_draft=include_draft)
    page = block * max(strides)
    host = host_capacity_per_rank(host_bytes, len(pool.ranks), page)
    if host < 2 * page:
        raise ValueError(f"Host capacity for {pool.name} needs a null page and a usable page per rank")
    pages = tuple(host // (block * stride) for stride in strides)
    if pages[0] > min(pages):
        raise ValueError(f"{pool.name}: SimpleCPU allocates Host page IDs on stage 0 but PP stages "
                         f"hold {pages} pages. Omit pipeline_layer_partition for automatic placement, "
                         "or assign the widest KV row to stage 0.")
    if worker_role_phase(pool.role) != "decode":
        for request in requests:
            if request.private_prefix is None:
                continue
            hit = min(request.prefix_hit_tokens, request.input_tokens - 1) // block
            required = hit if request.private_prefix.initial_host_backup else hit - request.private_prefix.hbm_tokens // block
            if required >= host // page:
                raise ValueError(f"initial Host prefix for {request.request_id} exceeds usable Host capacity")
    return host


def vllm_cache_layout(model, version):
    """Only the prepared 0.30 allocator requires an explicit axis order."""
    if version == "0.11.0":
        return None
    if version != "0.30.0":
        raise ValueError(f"unsupported vLLM Scheduler version {version!r}")
    if model.attention_layout in ("mla", "dsa_mla"):
        return "LBHNC"
    if model.attention_layout in ("standard_gqa", "hybrid_kda_mla", "dsv4_sparse_mla"):
        return "BLHNC"
    raise NotImplementedError(f"no ordinary native cache layout for {model.attention_layout!r}")


def vllm_pool_settings(*, path, model, parallel, role, policy, version, enable_chunked_prefill,
                       cache_dtype, prefix_mode, refresh, host_bytes, host_policy, requests,
                       assumption, closed_loop, max_model_len=None):
    """Bind user-independent Scheduler options to one pool and phase."""
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import worker_role_phase

    if policy is None:
        # Explicit page and byte budgets carry no normal memory policy.
        if type(max_model_len) is not int or max_model_len <= 0:
            raise ValueError("a replay budget requires a positive max_model_len")
        memory = dict(max_model_len=max_model_len)
    else:
        if max_model_len is not None:
            raise ValueError("normal max_model_len comes from the pool memory policy")
        memory = dict(max_model_len=policy.binding.max_model_len,
            pipeline_layer_partition=policy.binding.pipeline_layer_partition,
            gpu_memory_utilization=policy.gpu_memory_utilization_numerator / policy.gpu_memory_utilization_denominator)
    draft = {}
    if assumption is not None:
        decode = worker_role_phase(role) == "decode"
        draft = dict(mtp_num_speculative_tokens=assumption.proposal_depth,
            mtp_acceptance_policy="maximum_entropy", mtp_acceptance_source_id=assumption.source_id,
            mtp_acceptance_assumption=assumption, request_stream_sha256=assumption.request_stream_sha256,
            decode_admission_contract_sha256=pd_decode_admission_contract_sha256(requests, allow_empty=True) if decode else None,
            closed_loop_admission_contract_sha256=(_closed_loop_admission_contract_sha256(requests)
                if closed_loop and not decode else None),
            emit_glm_mtp_source_inputs=True)
    packed = cache_dtype == "fp8_ds_mla"
    return VLLMSchedulerConfig(str(path), tensor_parallel_size=parallel.tensor_parallel_size,
        pipeline_parallel_size=parallel.pipeline_parallel_size, data_parallel_size=parallel.data_parallel_size,
        context_parallel_size=parallel.context_parallel_size,
        enable_expert_parallel=parallel.enable_expert_parallel and not parallel.independent_expert_axis,
        scheduler_version=version,
        dtype=scheduler_dtype_for_model(model), vllm_model_runner="v1" if packed else None,
        kv_cache_dtype=cache_dtype if packed else "auto", ascend_018_cache_block_size=refresh,
        enable_chunked_prefill=enable_chunked_prefill, enable_prefix_caching=prefix_mode == "token_ids",
        prefix_cache_mode=prefix_mode, simple_cpu_offload_bytes_per_rank=host_bytes if host_bytes else None,
        simple_cpu_policy=host_policy if host_bytes else "eager",
        **memory, **draft)


def build_vllm_replay_backend(settings, *, pool, hardware, max_batched_tokens, max_requests,
                              kv_block_size_tokens, available_memory_by_rank, supported_layouts,
                              python_executable, source_root, nextn_requests=None):
    """Bind explicit byte budgets to the actual pool before native allocation.

    This checks the physical ceiling of each KV arena. No unobserved
    weight, workspace or startup reserve is inferred from a replay budget.
    """
    parallel = pool.parallel_plan.config
    if settings.scheduler_version != "0.30.0" or pool.hardware_id != hardware.hardware_id:
        raise ValueError(f"{pool.name}: byte replay requires the 0.30 Scheduler and the pool's hardware")
    if (settings.tensor_parallel_size, settings.pipeline_parallel_size, settings.data_parallel_size,
            settings.context_parallel_size, settings.enable_expert_parallel) != (
            parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size,
            parallel.context_parallel_size,
            parallel.enable_expert_parallel and not parallel.independent_expert_axis):
        raise ValueError(f"{pool.name}: byte replay Scheduler disagrees with the physical pool")
    if settings.pipeline_layer_partition is not None:
        from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
        plan = pool.parallel_plan
        stages = pipeline_layer_ranges_for_plan(plan, num_layers=plan.num_layers)
        if settings.pipeline_layer_partition != tuple(end - start for start, end in stages):
            raise ValueError(f"{pool.name}: byte replay layer partition disagrees with the physical pool")
    if len(available_memory_by_rank) != len(pool.ranks):
        raise ValueError(f"{pool.name}: provide one KV byte budget per physical rank")
    ceiling = hardware.resource_by_role("dram").size_bytes
    for rank, budget in zip(pool.ranks, available_memory_by_rank, strict=True):
        if type(budget) is not int or not 0 < budget <= ceiling:
            raise ValueError(f"{pool.name} rank {rank}: KV budget must be positive and fit {ceiling} bytes")
    if settings.hbframe_tiers is not None:
        # The tier manager owns the physical replicas. Its content index
        # needs metadata slots for blocks outside the HBM arena as well.
        memory = settings.hbframe_tiers.memory_config
        index_bytes = memory.l1_kv_capacity_bytes + max(memory.l1e_capacity_bytes, memory.l2_kv_capacity_bytes)
        available_memory_by_rank = tuple(max(budget, index_bytes) for budget in available_memory_by_rank)
    physical_layouts = (supported_layouts,) * len(pool.ranks)
    independent = parallel.independent_expert_axis
    width = parallel.expert_parallel_size if independent else 1
    native_budgets, native_layouts = _native_attention_lanes(available_memory_by_rank, physical_layouts, width)
    backend = VLLMBackend.from_vllm030_byte_budget(settings, pool_name=pool.name, role=pool.role,
        python_executable=python_executable, source_root=source_root,
        max_batched_tokens=max_batched_tokens, max_requests=max_requests, kv_block_size_tokens=kv_block_size_tokens,
        available_memory_by_rank=native_budgets, supported_layouts_by_rank=native_layouts,
        nextn_requests=nextn_requests)
    if not independent:
        return backend
    try:
        from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates

        info = backend.runtime_info
        receipts = (info["native_allocations_by_data_parallel_rank"] if parallel.data_parallel_size > 1
                    else (info["native_allocation"],))
        coordinates = tuple(rank_coordinates(parallel, rank) for rank in range(parallel.worker_count))
        native_backing = tuple(
            receipts[c.data]["worker_allocated_tensor_bytes"][
                c.pipeline * parallel.tensor_parallel_size + c.tensor]
            for c in coordinates)
        return _project_expert_cache(backend, width=width, tp=parallel.tensor_parallel_size,
            budgets=available_memory_by_rank, layouts=physical_layouts, coordinates=coordinates,
            backing=native_backing)
    except BaseException as primary_error:
        try:
            backend.close()
        except BaseException as cleanup_error:
            raise primary_error from cleanup_error
        raise


@check_serving_options
def build_vllm_pool_backend(
    settings: VLLMSchedulerConfig, *, model, hardware, hardware_config_sha256,
    pool, deployment, policy, scheduler_pipeline_depth=1,
    python_executable=None, source_root=None, cache_layout=None, expert_routing=None,
    model_execution_version=None,
    kv_limit_bytes_per_rank=None, v4_weight_storage_profile=None, isolated_scheduler=False,
    dp_mtp_requests: RequestStream | None = None, _scheduler_session=None,
    _startup_projection_cache: dict | None = None,
):
    """Build one scheduler from its pool and normal memory budget.

    Only the selected SDK is loaded. The caller owns the returned backend.
    Allocation receipts and scheduler state are reconciled by the versioned
    adapters before the first request can be admitted.
    """
    from contextlib import ExitStack
    from functools import partial
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_capacity import (
        resolve_analytical_kv_capacity_plan, resolve_glm_block_fp8_kv_capacity_plan, uses_block_fp8_startup,
    )
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import allocate_vllm_kv_cache, allocate_vllm030_kv_cache

    if type(isolated_scheduler) is not bool:
        raise TypeError("isolated_scheduler must be boolean")
    binding = policy.binding
    parallel = pool.parallel_plan.config
    if (settings.max_model_len != binding.max_model_len or pool.name != policy.pool_name
            or settings.dtype != scheduler_dtype_for_model(model)
            or (settings.tensor_parallel_size, settings.pipeline_parallel_size, settings.data_parallel_size,
                settings.context_parallel_size, settings.pipeline_layer_partition) != (
                    parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size,
                    parallel.context_parallel_size, binding.pipeline_layer_partition)
            or pool.role != binding.worker_role or deployment != binding.deployment
            or pool.hardware_id != hardware.hardware_id or hardware.hardware_id != binding.hardware_id
            or model.config_sha256 != binding.model_config_sha256):
        raise ValueError(f"{pool.name}: runtime memory policy disagrees with scheduler, model or placement")
    depth = settings.mtp_num_speculative_tokens
    version = settings.scheduler_version
    with ExitStack() as pending:
        prepared = []

        def retain(process):
            pending.callback(process.close)
            if prepared:
                raise RuntimeError("multiple allocator processes for a single scheduler")
            prepared.append(process)

        if version == "0.30.0":
            if python_executable is None or source_root is None or cache_layout is None:
                raise ValueError("vLLM 0.30.0 requires its installed SDK and physical cache layout")
            layouts = ((cache_layout,),) * parallel.worker_count
            sdk = dict(python_executable=python_executable, source_root=source_root,
                       max_batched_tokens=binding.max_batched_tokens, max_requests=binding.max_requests)
            # The CPU allocator sees one DP replica. Capacity and model
            # execution still own all physical ranks and the full EP group.
            local_settings = (_dp_scheduler_configs(settings, dp_mtp_requests)[0]
                              if parallel.data_parallel_size > 1 else settings)
            # The planner already took the minimum across all physical
            # copies. The allocator consumes exactly one CP1 x TP x PP row.
            if local_settings.context_parallel_size > 1:
                local_settings = replace(local_settings, context_parallel_size=1,
                    enable_expert_parallel=local_settings.enable_expert_parallel and parallel.tensor_parallel_size > 1)
            allocator = partial(allocate_vllm030_kv_cache, scheduler_config=local_settings, **sdk,
                supported_layouts_by_rank=layouts[:parallel.tensor_parallel_size * parallel.pipeline_parallel_size],
                pool_name=pool.name, worker_role=pool.role,
                process_consumer=retain if settings.uses_direct_allocation else None,
                _scheduler_session=(_scheduler_session if settings.uses_direct_allocation
                    and not isolated_scheduler and deployment == "pd_disagg" else None))
        elif version == "0.11.0":
            if any(x is not None for x in (python_executable, source_root, cache_layout)):
                raise ValueError("vLLM 0.11.0 does not consume the 0.30 SDK or layout")
            allocator = partial(allocate_vllm_kv_cache, in_process=True)
        else:
            raise ValueError(f"unsupported vLLM Scheduler version {version!r}")
        source_report = None
        if uses_block_fp8_startup(model):
            if version != "0.30.0":
                raise NotImplementedError("block FP8 DSA requires the vLLM 0.30.0 allocator")
            policy, plan, source_report = resolve_glm_block_fp8_kv_capacity_plan(
                policy, model=model, hardware=hardware, hardware_config_sha256=hardware_config_sha256,
                parallelism=parallel, parallel_plan=pool.parallel_plan, allocator=allocator,
                expert_routing=expert_routing, sharding=pool.sharding,
                mtp_num_speculative_tokens=depth, kv_limit_bytes_per_rank=kv_limit_bytes_per_rank,
                kv_cache_dtype="fp8_ds_mla" if settings.kv_cache_dtype == "fp8_ds_mla" else "bf16",
                startup_projection_cache=_startup_projection_cache)
        else:
            plan = resolve_analytical_kv_capacity_plan(pool.name, hardware=hardware,
                hardware_config_sha256=hardware_config_sha256, model=model, parallelism=parallel,
                deployment=deployment, worker_role=pool.role, kv_block_size_tokens=binding.kv_block_size_tokens,
                max_model_len=settings.max_model_len, max_batched_tokens=binding.max_batched_tokens,
                max_requests=binding.max_requests, policy=policy, allocator=allocator, scheduler_version=version,
                model_execution_version=model_execution_version,
                ascend_018_cache_block_size=settings.ascend_018_cache_block_size,
                v4_weight_storage_profile=v4_weight_storage_profile,
                kv_limit_bytes_per_rank=kv_limit_bytes_per_rank,
                pipeline_layer_partition=settings.pipeline_layer_partition, parallel_plan=pool.parallel_plan, worker_pool=pool,
                # The legacy Scheduler also accepts explicit draft feedback
                # without running a resident proposer. Preserve that distinction.
                include_mtp=bool(depth) and settings.speculative_method != "ngram"
                    and (version == "0.30.0" or model.model_type == "glm_moe_dsa"))
        if version == "0.30.0":
            backend = VLLMBackend.from_vllm030_capacity_plan(plan, settings, **sdk,
                supported_layouts_by_rank=layouts, prepared_process=prepared[0] if prepared else None,
                dp_mtp_requests=dp_mtp_requests)
        else:
            config = BackendConfig(pool.name, pool.role, binding.max_batched_tokens, binding.max_requests,
                plan.num_kv_blocks, kv_block_size_tokens=plan.kv_block_size_tokens,
                kv_bytes_per_token=plan.kv_bytes_per_token, scheduler_pipeline_depth=scheduler_pipeline_depth)
            backend = VLLMBackend.from_model(config, settings, in_process=not isolated_scheduler)
        pending.pop_all()
    return backend, policy, plan, source_report


def v4_runtime_inputs(model, deployment, scheduler, requests, *, routing, program, depth, cache_dtype,
                      use_deep_gemm, concurrency, all_token_ids_storage):
    """Bind the cold source state and declared histories before the first native step."""
    from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import RuntimeInputs

    source, sampler, version = program
    length = scheduler["max_model_len"]
    width = scheduler["max_requests"]
    lanes = min(width, concurrency if concurrency is not None else len(requests))
    ranks = {len(pool.ranks) for pool in deployment.worker_pools.values()}
    if len(ranks) != 1:
        raise NotImplementedError("V4 cold workspaces require a separate width per heterogeneous pool")
    extra = {}
    if source == "vllm_0_30_v4_dspark":
        extra.update(dspark_all_token_ids_storage=all_token_ids_storage,
                     mtp_draft_sampling_source="vllm_0_30_dspark_greedy_full_vocab")
    else:
        # Each retained target has its own aligned start, including admissions
        # after another client finishes. NextN uses its separate arena below.
        initial_slots = (model.dsv4_cache_lane_stride_tokens(length) * lanes
            if not depth and deployment.mode == "colocated" else -(-length * lanes // 8) * 8)
        extra.update(v4_source_prompt_lengths_by_request={r.request_id: r.input_tokens for r in requests},
            v4_initial_cache_capacity_tokens=max(128, initial_slots),
            v4_nextn_num_speculative_tokens=depth,
            v4_nextn_cache_capacity_tokens=-(-length * lanes // 256) * 256 if depth else None)
        if model.v41_semantics is not None:
            feedback = scheduler["feedback_token_id"]
            histories = {}
            for r in requests:
                if r.prompt_token_ids is None:
                    raise ValueError(f"{r.request_id}: V4.1 Engram requires actual prompt token_ids")
                if r.output_token_ids is not None:
                    output = r.output_token_ids
                elif feedback is not None:
                    output = (feedback,) * r.output_tokens
                elif r.output_tokens > 1:
                    raise ValueError(f"{r.request_id}: V4.1 Engram decode requires output_token_ids "
                                     "or explicit scheduler.feedback_token_id")
                else:
                    output = ()
                histories[r.request_id] = r.prompt_token_ids + output
            extra.update(v41_source_max_requests=width, v41_token_ids_by_request=histories)
    runtime = RuntimeInputs(routing, "mla", "uniform", attention_cache_dtype=cache_dtype,
        model_execution_version=version, symbolic_forward_source=source, target_sampling_source=sampler,
        v4_eager_metadata_source="vllm_0_30_eager_dict_all_valid",
        v4_routing_source="vllm_0_30_modular_cuda_top6_pure_text",
        v4_source_max_model_len=length, v4_source_max_batched_tokens=scheduler["max_batched_tokens"],
        v4_source_use_deep_gemm=use_deep_gemm, v4_indexer_selection_source="declared_causal_topk",
        symbolic_workspace_initial_capacity_bytes=(0,) * next(iter(ranks)), **extra)
    return runtime


def v4_pool_settings(*, path, pool, scheduler, prefix_mode, requests, assumption, mtp, draft_path, closed_loop):
    """Use the same target, draft and replica geometry for inspection and native startup."""
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan

    parallel = pool.parallel_plan.config
    partition = None
    if parallel.pipeline_parallel_size > 1:
        ranges = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=pool.parallel_plan.num_layers)
        partition = tuple(end - first for first, end in ranges)
    options = {}
    if scheduler["feedback_token_id"] is not None:
        options["dummy_token_id"] = scheduler["feedback_token_id"]
    if draft_path is not None:
        options.update(speculative_method="dspark", dspark_draft_model=str(draft_path),
            mtp_num_speculative_tokens=mtp["depth"], mtp_acceptance_policy="fixed_count",
            mtp_fixed_accepted_tokens=mtp["fixed_accepted_tokens"], mtp_acceptance_source_id=mtp["source_id"])
    elif assumption is not None:
        options.update(mtp_num_speculative_tokens=assumption.proposal_depth, emit_v4_mtp_source_inputs=True,
            mtp_acceptance_policy="maximum_entropy", mtp_acceptance_source_id=assumption.source_id,
            mtp_acceptance_assumption=assumption, request_stream_sha256=assumption.request_stream_sha256,
            closed_loop_admission_contract_sha256=(_closed_loop_admission_contract_sha256(requests)
                if closed_loop or parallel.data_parallel_size > 1
                else None))
    config = VLLMSchedulerConfig(str(path), max_model_len=scheduler["max_model_len"],
        tensor_parallel_size=parallel.tensor_parallel_size, pipeline_parallel_size=parallel.pipeline_parallel_size,
        pipeline_layer_partition=partition, context_parallel_size=parallel.context_parallel_size,
        decode_context_parallel_size=parallel.decode_context_parallel_size, data_parallel_size=parallel.data_parallel_size,
        enable_expert_parallel=parallel.enable_expert_parallel and not parallel.independent_expert_axis,
        scheduler_version=scheduler["version"], kv_cache_dtype="fp8_ds_mla",
        enable_chunked_prefill=scheduler["enable_chunked_prefill"],
        enable_prefix_caching=prefix_mode == "token_ids", prefix_cache_mode=prefix_mode, **options)
    if config.uses_v4_nextn_dp:
        _dp_scheduler_configs(config, None, requests)
    return config
