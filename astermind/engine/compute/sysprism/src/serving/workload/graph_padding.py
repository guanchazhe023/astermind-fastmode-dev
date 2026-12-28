"""Serving graph dispatch and token-shape domains."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field, replace
from typing import Tuple

from .step_operator_graph import OperatorType


_GRAPH_RUNTIME_MODES = ("NONE", "FULL", "PIECEWISE")
_CONFIGURED_MODE_DISPATCH = {
    "NONE": ("NONE", "NONE"),
    "PIECEWISE": ("PIECEWISE", "PIECEWISE"),
    "FULL": ("FULL", "FULL"),
    "FULL_DECODE_ONLY": ("FULL", "NONE"),
    "FULL_AND_PIECEWISE": ("FULL", "PIECEWISE"),
}
GRAPH_MODES = tuple(_CONFIGURED_MODE_DISPATCH)


def _token_grid(limit):
    """VllmConfig._set_cudagraph_sizes, default (non-interactivity) grid."""
    return [size for size in (1, 2, 4) if size <= limit] + list(
        range(8, min(256, limit + 1), 8)) + list(range(256, limit + 1, 16))


def _sglang_request_sizes(max_requests, draft_depth):
    """SGLang 0.5.19 H200 TP runner, without DP attention or two-batch overlap."""
    # memory_hook selects 512 for the TP8 runner. base_cuda_graph_runner
    # adds the request pool limit when it lies below the largest bucket.
    if draft_depth == 0:
        sizes = [1, 2, 4, 8, 12, *range(16, 257, 8), *range(272, 512, 16), 512]
    elif draft_depth == 2:
        sizes = [*range(1, 9), *range(10, 33, 2), *range(40, 65, 4),
                 *range(72, 257, 8), *range(272, 513, 16)]
    else:
        raise NotImplementedError("SGLang EAGLE capture requires the bound two-step draft and verify calls")
    return tuple(sorted({min(max_requests, size) for size in sizes}))


def _capture_sizes(version, requests, tokens, width, full_decode):
    if version == "vllm_0_11_0":
        # SchedulerConfig.cuda_graph_sizes supplies one ceiling. VllmConfig
        # always seeds 1/2/4 before filtering by the token budget.
        return tuple(i for i in (1, 2, 4, *range(8, min(512, 2 * requests) + 1, 8))
                     if i <= tokens)
    # The supported CUDA devices are pre-SM100. The vendor programs use
    # the 512-row, 8/16-stride grid recorded in their execution manifests.
    limit = min(tokens, 512, 2 * requests * width)
    sizes = set(_token_grid(limit))
    if version == "vllm_0_30_0":
        if tokens == limit:
            sizes.add(tokens)
        if width > 1:
            # Default static speculation. The extra grid is in *requests*.
            sizes.update(n * width for n in (*_token_grid(min(requests, 512)), requests)
                         if n * width <= limit)
            if full_decode:
                # V1 CompilationConfig.adjust_cudagraph_sizes_for_spec_decode.
                ceiling = max(sizes)
                sizes = {n for size in sizes if (n := -(-size // width) * width) <= ceiling}
    return tuple(sorted(sizes))


def vllm_v2_worker_requests(requests):
    """GPUModelRunner.sort_batch_req_ids without drafts, decode_query_len=1."""
    if any(r.mtp_proposer_mode != "disabled" for r in requests):
        raise ValueError("ordinary V2 worker input projection cannot pack speculative rows")
    return tuple(sorted(requests, key=lambda r: r.scheduled_tokens))


def _reorder_scheduled_ids(token_ids, source_ids, requests):
    """Gather contiguous token spans by request, preserving within-request order."""
    lengths = {r.request_id: r.scheduled_tokens for r in requests}
    if len(source_ids) != len(requests) or set(source_ids) != lengths.keys():
        raise ValueError("worker inputs must cover the scheduled request order")
    if token_ids is None:
        return None
    if len(token_ids) != sum(lengths.values()):
        raise ValueError("scheduled IDs must cover all current worker token rows")
    if source_ids == tuple(r.request_id for r in requests):
        return token_ids
    spans = {}
    offset = 0
    for request_id in source_ids:
        stop = offset + lengths[request_id]
        spans[request_id] = token_ids[offset:stop]
        offset = stop
    return tuple(token for r in requests for token in spans[r.request_id])


@dataclass(frozen=True)
class VLLMDenseGraphInputs:
    """Explicit prepared/retained IDs for a legacy model input buffer.

    Scheduled IDs remain a separate optional port; padding never supplies
    missing target rows. These values declare a source scenario; neither
    a Scheduler transcript nor a provider is inferred.
    """

    request_ids: tuple[str, ...]
    source_kind: str
    source_id: str
    retained_padding_token_ids: tuple[int, ...]
    fa3_full_max_num_seqs: int | None = None
    fa3_full_capture_max_seq_len: int | None = None
    fa3_full_capture_id: str | None = None
    scheduled_token_ids: tuple[int, ...] | None = None

    def in_request_order(self, requests):
        ids = tuple(r.request_id for r in requests)
        scheduled = _reorder_scheduled_ids(self.scheduled_token_ids, self.request_ids, requests)
        return self if ids == self.request_ids else replace(self, request_ids=ids, scheduled_token_ids=scheduled)

    def __post_init__(self):
        if (not isinstance(self.request_ids, tuple) or not self.request_ids
                or any(not isinstance(value, str) or not value for value in self.request_ids)
                or len(set(self.request_ids)) != len(self.request_ids)
                or self.source_kind not in ("declared_synthetic", "explicit_assumption", "worker_input_buffer")
                or not isinstance(self.source_id, str) or not self.source_id):
            raise ValueError("dense graph inputs require ordered request identities and explicit source declaration")
        if (not isinstance(self.retained_padding_token_ids, tuple)
                or any(type(value) is not int or not 0 <= value < 2**31
                    for value in self.retained_padding_token_ids)):
            raise ValueError("dense graph retained padding requires explicit INT32 token-ID metadata")
        if self.scheduled_token_ids is not None and (
                not isinstance(self.scheduled_token_ids, tuple) or not self.scheduled_token_ids
                or any(type(value) is not int or not 0 <= value < 2**31 for value in self.scheduled_token_ids)):
            raise ValueError("scheduled source IDs require a nonempty explicit INT32 tuple")
        fields = (self.fa3_full_max_num_seqs, self.fa3_full_capture_max_seq_len, self.fa3_full_capture_id)
        if any(value is not None for value in fields):
            if (any(type(value) is not int or value <= 0 for value in fields[:2])
                    or not isinstance(fields[2], str) or not fields[2]):
                raise ValueError("FA3 FULL requires complete explicit capture bounds and identity")


def vllm_v2_worker_inputs(step, runtime, hbm_kv_slots):
    """Project the scheduler's request/ID/slot axes onto the ordinary V2 worker batch."""
    worker_requests = vllm_v2_worker_requests(step.requests)
    frame = runtime.model_source_inputs
    if frame is not None and not isinstance(frame, VLLMDenseGraphInputs):
        raise ValueError("ordinary V2 worker projection requires a dense input frame")
    scheduler_ids = tuple(r.request_id for r in step.requests)
    if worker_requests == step.requests and (frame is None or (frame.request_ids == scheduler_ids
            and (frame.scheduled_token_ids is None or frame.scheduled_token_ids is runtime.embedding_token_ids))):
        return step, runtime, hbm_kv_slots
    ids = runtime.embedding_token_ids
    if worker_requests != step.requests:
        step = replace(step, requests=worker_requests)
        ids = _reorder_scheduled_ids(ids, scheduler_ids, worker_requests)
        if hbm_kv_slots is not None:
            slots_by_id = dict(zip(scheduler_ids, hbm_kv_slots[0], strict=True))
            hbm_kv_slots = tuple(slots_by_id[r.request_id] for r in worker_requests), hbm_kv_slots[1]
    if frame is not None:
        if frame.request_ids not in (scheduler_ids, tuple(r.request_id for r in worker_requests)):
            raise ValueError("V2 frame must declare Scheduler or worker request order")
        frame = frame.in_request_order(worker_requests)
        if frame.scheduled_token_ids is not None:
            if ids is not None and frame.scheduled_token_ids != ids:
                raise ValueError("scheduled source IDs conflict with known V2 worker IDs")
            ids = frame.scheduled_token_ids
    if ids is not runtime.embedding_token_ids or frame is not runtime.model_source_inputs:
        runtime = replace(runtime, embedding_token_ids=ids, model_source_inputs=frame)
    return step, runtime, hbm_kv_slots


def bind_vllm030_replica_buffers(step, runtime, previous, replicas):
    """Prepare one run-owned V1 input history per DP queue, including idle queues."""
    if (runtime.model_source_inputs is not None or runtime.dense_source_input_policy is not None
            or runtime.worker_input_history is not None or runtime.vllm_model_runner is not None):
        raise ValueError("automatic DP input history requires unbound V1 worker buffers")
    size = runtime.graph_execution.capture_sizes[-1]
    if previous is None:
        previous = ((0,) * size,) * replicas
    if len(previous) != replicas or any(len(buffer) != size for buffer in previous):
        raise ValueError("DP worker count or capture capacity changed during execution")
    ids = runtime.embedding_token_ids
    if ids is not None and len(ids) != step.token_count:
        raise ValueError("scheduled IDs must cover all DP worker token rows")
    written = [[] for _ in previous]
    offset = 0
    for request in step.requests:
        dp, count = request.data_parallel_rank, request.scheduled_tokens
        if not 0 <= dp < replicas:
            raise ValueError("request outside deployed DP queues")
        end = offset + min(size - len(written[dp]), count)
        written[dp].extend((None,) * (end - offset) if ids is None else ids[offset:end])
        offset += count
    updated = tuple(tuple(prefix) + old[len(prefix):] for prefix, old in zip(written, previous, strict=True))
    return replace(runtime, worker_input_history=previous), updated


def bind_vllm030_worker_buffer(step, runtime, previous):
    """Bind the retained tail of the runner's actual INT32 input buffer.

    V1 CpuGpuBuffer and V2 InputBuffers start zeroed. The runner overwrites
    scheduled positions only, including on uncaptured calls. Keep just the
    prefix reachable by a capture. None marks an unknown previous write.
    """
    if runtime.model_source_inputs is not None or runtime.dense_source_input_policy is not None:
        raise ValueError("automatic worker input history conflicts with a supplied capture frame")
    graph = runtime.graph_execution
    size = graph.capture_sizes[-1]
    if previous is None:
        previous = (0,) * size
    if len(previous) != size:
        raise ValueError("the worker capture capacity changed during execution")
    ids = runtime.embedding_token_ids
    if ids is not None and len(ids) != step.token_count:
        raise ValueError("scheduled IDs must cover all current worker token rows")
    if runtime.vllm_model_runner == "v2":
        ids = _reorder_scheduled_ids(ids, tuple(r.request_id for r in step.requests),
                                     vllm_v2_worker_requests(step.requests))
    rows = step.token_count
    written = (None,) * min(rows, size) if ids is None else ids[:size]
    updated = written + previous[rows:]
    shape = graph.resolve_step(step)
    if ids is None or shape.runtime_mode == "NONE":
        return runtime, updated
    tail = previous[rows:shape.model_input_tokens]
    if None in tail:
        raise NotImplementedError(f"{step.pool_name} cannot resolve retained embedding IDs from an unknown prior write")
    limits = runtime.dense_source_capture_limits if shape.runtime_mode == "FULL" else None
    source = "InputBuffers" if runtime.vllm_model_runner == "v2" else "CpuGpuBuffer"
    frame = VLLMDenseGraphInputs(
        tuple(r.request_id for r in step.requests), "worker_input_buffer", f"vllm_0_30_0:{step.pool_name}:{source}",
        tail, None if limits is None else limits[0], None if limits is None else limits[1],
        None if limits is None else f"vllm_0_30_0:{step.pool_name}:FULL:{shape.model_input_tokens}:Q1")
    return replace(runtime, model_source_inputs=frame), updated


@dataclass(frozen=True)
class GraphTokenShape:
    """Token domains resolved from one runtime graph dispatch.

    ``logical_tokens`` counts the worker's unpadded queries. An idle V1
    worker dispatches one dummy query and advances no request or KV. In contrast,
    ``model_input_tokens`` is the captured model-input tensor extent.  It is
    the only token count allowed to size replayed tensors, grids, workspaces,
    and temporary buffers.
    """

    runtime_mode: str
    logical_tokens: int
    model_input_tokens: int
    attention_active_tokens: int
    kv_write_tokens: int
    vllm_model_runner: str | None = None
    # vLLM 0.11 pads the model input before dispatching its graph key.
    # The mode and physical row count already distinguish every valid
    # prepad. Preserve the source program namespace for existing shapes.
    worker_prepad: bool = field(default=False, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        if self.vllm_model_runner not in (None, "v2"):
            raise ValueError("unsupported graph input model runner")
        if self.runtime_mode not in _GRAPH_RUNTIME_MODES:
            raise ValueError(
                f"unknown graph runtime mode: {self.runtime_mode!r}")
        for name in (
                "logical_tokens", "model_input_tokens",
                "attention_active_tokens", "kv_write_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"graph {name} must be an integer")
            if value <= 0 and not (name == "kv_write_tokens" and self.idle_decode):
                raise ValueError(f"graph {name} must be positive")
        if self.model_input_tokens < self.logical_tokens:
            raise ValueError("graph model input cannot shrink logical tokens")
        if self.attention_active_tokens != self.logical_tokens:
            raise ValueError(
                "graph attention metadata must preserve logical rows")
        if self.kv_write_tokens != self.logical_tokens and not self.idle_decode:
            raise ValueError(
                "graph KV metadata must preserve logical writes")
        if type(self.worker_prepad) is not bool or (self.worker_prepad and (
                self.runtime_mode != "NONE" or self.vllm_model_runner is not None or not self.padding_tokens)):
            raise ValueError("worker prepadding requires an uncaptured padded V1 input")
        if self.runtime_mode == "NONE" and self.padding_tokens and not self.worker_prepad:
            raise ValueError("eager execution cannot carry graph padding")

    @property
    def idle_decode(self) -> bool:
        return (self.runtime_mode == "FULL" and self.vllm_model_runner is None
                and self.logical_tokens == 1 and self.kv_write_tokens == 0)

    @property
    def padding_tokens(self) -> int:
        return self.model_input_tokens - self.logical_tokens

    def attention_shape(
        self,
        logical_q_lens: tuple[int, ...],
        logical_kv_lens: tuple[int, ...],
        *,
        uniform_decode_query_len: int,
    ) -> "GraphAttentionShape":
        """Derive the separate active and model-input FA ABI domains.

        Graph replay pads a uniform decode by appending masked one-query
        slots.  For non-uniform work it extends the largest query segment so
        the captured tensor has the selected total extent.  The latter is a
        tensor-layout fact only: logical request lengths remain the sole
        source of valid attention and KV work.
        """

        return GraphAttentionShape.from_token_shape(
            self,
            logical_q_lens,
            logical_kv_lens,
            uniform_decode_query_len=uniform_decode_query_len,
        )


@dataclass(frozen=True)
class GraphAttentionShape:
    """Logical and captured FlashAttention request-length domains."""

    runtime_mode: str
    logical_q_lens: tuple[int, ...]
    logical_kv_lens: tuple[int, ...]
    model_input_q_lens: tuple[int, ...]
    model_input_kv_lens: tuple[int, ...]
    source_program: str = "cuda_graph_v1"

    def __post_init__(self) -> None:
        ascend_full = self.source_program == "ascend_0_18_full_fia"
        if self.source_program not in ("cuda_graph_v1", "ascend_0_18_full_fia"):
            raise ValueError("unknown graph attention source program")
        if self.runtime_mode not in _GRAPH_RUNTIME_MODES:
            raise ValueError(
                f"unknown graph runtime mode: {self.runtime_mode!r}")
        for name in (
                "logical_q_lens", "logical_kv_lens",
                "model_input_q_lens", "model_input_kv_lens"):
            values = getattr(self, name)
            if not isinstance(values, tuple):
                raise TypeError(f"graph {name} must be a tuple")
            if not values:
                raise ValueError(f"graph {name} cannot be empty")
            minimum = 0 if ascend_full and name.startswith("model_input_") else 1
            if any(isinstance(value, bool) or not isinstance(value, int)
                   or value < minimum for value in values):
                raise ValueError(
                    f"graph {name} must contain positive integers")
        if len(self.logical_q_lens) != len(self.logical_kv_lens):
            raise ValueError("logical attention request lengths must align")
        if len(self.model_input_q_lens) != len(self.model_input_kv_lens):
            raise ValueError("model-input attention request lengths must align")
        if any(query > key_value for query, key_value in zip(
                self.logical_q_lens, self.logical_kv_lens)):
            raise ValueError("logical attention query length exceeds KV length")
        if not ascend_full and any(query > key_value for query, key_value in zip(
                self.model_input_q_lens, self.model_input_kv_lens)):
            raise ValueError(
                "model-input attention query length exceeds KV length")
        if ascend_full:
            count = len(self.logical_q_lens)
            dummy = self.model_input_tokens != count
            fresh = self.logical_q_lens == self.logical_kv_lens
            if (self.runtime_mode != "FULL"
                    or self.model_input_q_lens[:count] != self.logical_q_lens
                    or self.model_input_kv_lens[:count] != self.logical_kv_lens
                    or len(self.model_input_q_lens) != count + int(dummy)
                    or (dummy and self.model_input_kv_lens[-1] != (self.model_input_q_lens[-1] if fresh else 0))):
                raise ValueError("Ascend FULL must preserve real requests and one source dummy tail")
        if self.runtime_mode == "NONE" and (
                self.logical_q_lens != self.model_input_q_lens
                or self.logical_kv_lens != self.model_input_kv_lens):
            raise ValueError("eager attention cannot carry graph padding")

    @property
    def logical_tokens(self) -> int:
        return sum(self.logical_q_lens)

    @property
    def model_input_tokens(self) -> int:
        return sum(self.model_input_q_lens)

    @classmethod
    def from_ascend_full(cls, token_shape, logical_q_lens, logical_kv_lens, *, prefill_no_cache):
        """model_runner_v1._pad_query_start_loc_for_fia, configured FULL.

        A nonuniform FULL bucket appends one request, even when its tail
        has zero rows. Fresh prefill uses Q boundaries for K/V; cache-based
        paths retain the source's zero dummy seq_len. No real KV is added.
        """
        if type(prefill_no_cache) is not bool or token_shape.runtime_mode != "FULL":
            raise ValueError("Ascend FIA metadata requires explicit FULL and prefill state")
        q_lens, kv_lens = tuple(logical_q_lens), tuple(logical_kv_lens)
        if (sum(q_lens) != token_shape.logical_tokens or len(q_lens) != len(kv_lens)
                or prefill_no_cache != (q_lens == kv_lens)):
            raise ValueError("Ascend FIA logical lengths disagree with the source attention state")
        # FULL forces num_reqs_padded=num_reqs before testing uniformity.
        dummy = token_shape.model_input_tokens != len(q_lens)
        tail = token_shape.padding_tokens
        return cls("FULL", q_lens, kv_lens, q_lens + ((tail,) if dummy else ()),
            kv_lens + (((tail if prefill_no_cache else 0),) if dummy else ()),
            source_program="ascend_0_18_full_fia")

    @classmethod
    def from_token_shape(
        cls,
        token_shape: GraphTokenShape,
        logical_q_lens: tuple[int, ...],
        logical_kv_lens: tuple[int, ...],
        *,
        uniform_decode_query_len: int,
    ) -> "GraphAttentionShape":
        for name, values in (
                ("logical_q_lens", logical_q_lens),
                ("logical_kv_lens", logical_kv_lens)):
            if not isinstance(values, (list, tuple)):
                raise TypeError(f"graph {name} must be a sequence")
            if not values:
                raise ValueError(f"graph {name} cannot be empty")
            if any(isinstance(value, bool) or not isinstance(value, int)
                   or value <= 0 for value in values):
                raise ValueError(
                    f"graph {name} must contain positive integers")
        q_lens = tuple(logical_q_lens)
        kv_lens = tuple(logical_kv_lens)
        if len(q_lens) != len(kv_lens):
            raise ValueError("logical attention request lengths must align")
        if sum(q_lens) != token_shape.attention_active_tokens:
            raise ValueError(
                "logical attention lengths disagree with graph active tokens")
        if token_shape.idle_decode:
            if uniform_decode_query_len != 1 or (q_lens, kv_lens) != ((1,), (1,)):
                raise ValueError("idle FULL requires the one-query, one-key V1 dummy")
        elif sum(q_lens) != token_shape.kv_write_tokens:
            raise ValueError(
                "logical attention lengths disagree with graph KV writes")
        if (isinstance(uniform_decode_query_len, bool)
                or not isinstance(uniform_decode_query_len, int)
                or uniform_decode_query_len <= 0):
            raise ValueError("uniform decode query length must be positive")
        if token_shape.padding_tokens == 0 or token_shape.worker_prepad:
            return cls(token_shape.runtime_mode, q_lens, kv_lens, q_lens, kv_lens)
        if token_shape.runtime_mode == "NONE":
            raise ValueError("eager graph shape cannot carry padding")
        if all(length == uniform_decode_query_len for length in q_lens):
            padding = token_shape.padding_tokens
            if padding % uniform_decode_query_len:
                raise ValueError(
                    "graph bucket cannot represent uniform decode padding")
            padded_requests = padding // uniform_decode_query_len
            model_q_lens = q_lens + (
                uniform_decode_query_len,
            ) * padded_requests
            model_kv_lens = kv_lens + (
                uniform_decode_query_len,
            ) * padded_requests
        else:
            padded_index = max(range(len(q_lens)), key=q_lens.__getitem__)
            model_q_lens = list(q_lens)
            model_kv_lens = list(kv_lens)
            model_q_lens[padded_index] += token_shape.padding_tokens
            model_kv_lens[padded_index] = max(
                model_kv_lens[padded_index], model_q_lens[padded_index])
            model_q_lens = tuple(model_q_lens)
            model_kv_lens = tuple(model_kv_lens)
        result = cls(
            token_shape.runtime_mode,
            q_lens,
            kv_lens,
            model_q_lens,
            model_kv_lens,
        )
        if result.model_input_tokens != token_shape.model_input_tokens:
            raise RuntimeError(
                "model-input attention lengths disagree with graph token shape")
        return result


@dataclass(frozen=True)
class GraphExecutionConfig:
    """Resolved graph-runtime inputs used to derive physical token rows."""

    configured_mode: str
    capture_sizes: Tuple[int, ...]
    piecewise_eager_operator_types: Tuple[str, ...]
    uniform_decode_query_len: int = 1
    max_num_seqs: int | None = field(default=None, kw_only=True)
    device_version: str | None = field(default=None, kw_only=True)
    eager_reason: str | None = field(default=None, kw_only=True)
    piecewise_reason: str | None = field(default=None, kw_only=True)
    eagle_request_sizes: tuple[int, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if self.configured_mode not in GRAPH_MODES:
            raise ValueError(
                f"unknown configured graph mode: {self.configured_mode!r}")
        if not isinstance(self.piecewise_eager_operator_types, (list, tuple)):
            raise TypeError(
                "piecewise eager workload kinds must be a sequence")
        piecewise_kinds = tuple(self.piecewise_eager_operator_types)
        if any(not isinstance(kind, str) or not kind for kind in piecewise_kinds):
            raise TypeError(
                "piecewise eager workload kinds must be non-empty strings")
        if len(piecewise_kinds) != len(set(piecewise_kinds)):
            raise ValueError("piecewise eager workload kinds must be unique")
        try:
            normalized_piecewise_kinds = tuple(
                OperatorType(kind).value for kind in piecewise_kinds)
        except ValueError as error:
            raise ValueError(
                "piecewise eager workload kind is unsupported") from error
        uses_piecewise = "PIECEWISE" in (
            _CONFIGURED_MODE_DISPATCH[self.configured_mode])
        if uses_piecewise != bool(normalized_piecewise_kinds):
            raise ValueError(
                "piecewise Graph modes require explicit eager workload kinds, "
                "and non-piecewise modes forbid them")
        object.__setattr__(
            self, "piecewise_eager_operator_types",
            normalized_piecewise_kinds)
        if (isinstance(self.uniform_decode_query_len, bool)
                or not isinstance(self.uniform_decode_query_len, int)):
            raise TypeError("uniform decode query length must be an integer")
        if self.uniform_decode_query_len <= 0:
            raise ValueError("uniform decode query length must be positive")
        if self.max_num_seqs is not None and (type(self.max_num_seqs) is not int or self.max_num_seqs < 1):
            raise ValueError("graph max_num_seqs must be a positive integer")
        if ((self.device_version is None) != (self.max_num_seqs is None)
                or self.device_version not in (None, "vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0",
                                               "vllm_0_30_0", "sglang_0_5_19")):
            raise ValueError("automatic graph dispatch requires a known device version and scheduler limit")
        if self.eager_reason is not None and (self.enabled or not isinstance(self.eager_reason, str)
                                              or not self.eager_reason.strip()):
            raise ValueError("only an eager device program can declare a capture limitation")
        if self.piecewise_reason is not None and (self.configured_mode != "PIECEWISE"
                or not isinstance(self.piecewise_reason, str) or not self.piecewise_reason.strip()):
            raise ValueError("a piecewise capture limitation requires a PIECEWISE device program")
        if not isinstance(self.capture_sizes, (list, tuple)):
            raise TypeError("graph capture_sizes must be a sequence")
        sizes = tuple(self.capture_sizes)
        if any(isinstance(size, bool) or not isinstance(size, int)
               for size in sizes):
            raise TypeError("graph capture sizes must be integers")
        if any(size <= 0 for size in sizes):
            raise ValueError("graph capture sizes must be positive")
        if len(sizes) != len(set(sizes)):
            raise ValueError("graph capture sizes must be unique")
        sizes = tuple(sorted(sizes))
        if not self.enabled and sizes:
            raise ValueError("disabled graph execution cannot carry buckets")
        if self.enabled and not sizes:
            raise ValueError("enabled graph execution requires capture buckets")
        if self.eagle_request_sizes != ():
            if (self.device_version != "sglang_0_5_19" or self.configured_mode != "FULL_DECODE_ONLY"
                    or self.eagle_request_sizes != _sglang_request_sizes(self.max_num_seqs, 2)
                    or set(sizes) != set(self.eagle_request_sizes) | {3 * n for n in self.eagle_request_sizes}):
                raise ValueError("EAGLE needs the worker request grid and aligned B/3B token buckets")
        object.__setattr__(self, "capture_sizes", sizes)

    @classmethod
    def disabled(cls, *, reason=None) -> "GraphExecutionConfig":
        return cls("NONE", (), (), eager_reason=reason)

    @classmethod
    def for_device(cls, model_execution_version, *, max_requests, max_batched_tokens,
                   graph_mode=None, draft_depth=0):
        """Bind the device program, independently of the CPU scheduler release."""
        if (type(max_requests) is not int or max_requests < 1
                or type(max_batched_tokens) is not int or max_batched_tokens < 1
                or type(draft_depth) is not int or draft_depth < 0):
            raise ValueError("graph dispatch requires positive scheduler limits and nonnegative draft depth")
        if graph_mode is not None and graph_mode not in GRAPH_MODES:
            raise ValueError(f"graph_mode must be one of {GRAPH_MODES}")
        if graph_mode == "NONE":
            return cls.disabled()
        if model_execution_version == "sglang_0_5_19":
            if graph_mode not in (None, "FULL_DECODE_ONLY"):
                raise NotImplementedError(f"graph_mode={graph_mode} lacks SGLang prefill graph ports")
            batches = _sglang_request_sizes(max_requests, draft_depth)
            rows = set(batches) | {size * (draft_depth + 1) for size in batches}
            return cls("FULL_DECODE_ONLY", tuple(sorted(rows)), (), max_num_seqs=max_requests,
                       device_version=model_execution_version, eagle_request_sizes=batches if draft_depth else ())
        if model_execution_version not in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_30_0"):
            raise NotImplementedError(f"no graph_mode rules for device program {model_execution_version}")
        ascend = model_execution_version == "vllm_0_18_0"
        mode = graph_mode or ("FULL" if ascend else "FULL_AND_PIECEWISE")
        if ascend and mode not in ("FULL", "PIECEWISE"):
            raise NotImplementedError(f"graph_mode={mode} has no Ascend FIA capture binding")
        if draft_depth and model_execution_version != "vllm_0_30_0":
            raise NotImplementedError(f"no speculative graph binding for {model_execution_version}")
        width = draft_depth + 1
        sizes = _capture_sizes(model_execution_version, max_requests, max_batched_tokens, width,
                               _CONFIGURED_MODE_DISPATCH[mode][0] == "FULL")
        if not sizes:
            raise ValueError(f"no legal graph_mode={mode} bucket for query width {width} and budget {max_batched_tokens}")
        return cls(mode, sizes, ("flash_attn", "kv_update") if "PIECEWISE" in mode else (),
                   width, max_num_seqs=max_requests, device_version=model_execution_version)

    @property
    def uniform_decode_mode(self) -> str:
        return _CONFIGURED_MODE_DISPATCH[self.configured_mode][0]

    @property
    def non_uniform_mode(self) -> str:
        return _CONFIGURED_MODE_DISPATCH[self.configured_mode][1]

    @property
    def enabled(self) -> bool:
        return self.configured_mode != "NONE"

    def uniform_batch(self, requests):
        # GPUModelRunner._is_uniform_decode checks the maximum and the
        # total, equivalent to checking every scheduler span. Historical
        # manifests used the scheduler phase as an additional predicate.
        return all(r.scheduled_tokens == self.uniform_decode_query_len
                   and (self.device_version in ("vllm_0_11_0", "vllm_0_30_0") or r.phase == "decode") for r in requests)

    def resolve_step(self, step, *, context_parallel_size=1):
        if context_parallel_size == 1:
            return self.resolve(step.token_count, uniform_decode=self.uniform_batch(step.requests))
        # PCPManager.get_num_tokens_for_dispatch precedes graph padding.
        # Even a one-token prefill can require a mirrored restore.
        counts = context_query_counts(step.requests, context_parallel_size)
        return self.resolve(max(counts), uniform_decode=self.uniform_batch(step.requests)
                            and all(r.phase == "decode" for r in step.requests))

    def eagle_capture_batch(self, state):
        from .traced_sglang import resolve_eagle_capture_batch
        if self.device_version is None:
            return resolve_eagle_capture_batch(state, self.capture_sizes)
        # Token-row grids overlap. For example, B=9 can occur as 3*3 and
        # 3B=27 as the pool limit without a nine-request executable.
        batches = self.eagle_request_sizes
        if not batches:
            raise ValueError("the selected worker lacks EAGLE graph bindings")
        index = bisect_left(batches, len(state.request_ids))
        if index == len(batches):
            if state.target_graph_inputs is not None:
                raise ValueError("uncaptured EAGLE cannot consume a retained graph tail")
            return None
        selected = batches[index]
        return resolve_eagle_capture_batch(state, (selected, 3 * selected))

    def resolve(
        self,
        logical_tokens: int,
        *,
        uniform_decode: bool,
    ) -> GraphTokenShape:
        if isinstance(logical_tokens, bool) or not isinstance(logical_tokens, int):
            raise TypeError("logical graph tokens must be an integer")
        if logical_tokens <= 0:
            raise ValueError("logical graph tokens must be positive")
        if not isinstance(uniform_decode, bool):
            raise TypeError("uniform_decode must be a boolean")
        runtime_mode = (self.uniform_decode_mode if uniform_decode else
                        self.non_uniform_mode)
        bucket_index = bisect_left(self.capture_sizes, logical_tokens)
        if bucket_index == len(self.capture_sizes):
            return GraphTokenShape(
                "NONE", logical_tokens, logical_tokens, logical_tokens,
                logical_tokens)
        physical_tokens = self.capture_sizes[bucket_index]
        if (self.max_num_seqs is not None and uniform_decode
                and self.configured_mode in ("FULL_AND_PIECEWISE", "FULL_DECODE_ONLY")
                and physical_tokens > self.max_num_seqs * self.uniform_decode_query_len):
            # Separate FULL keys cover only valid request counts. The more
            # general mixed key can still be captured for this token count.
            runtime_mode = self.non_uniform_mode
        if runtime_mode == "NONE" and self.device_version != "vllm_0_11_0":
            physical_tokens = logical_tokens
        return GraphTokenShape(
            runtime_mode, logical_tokens, physical_tokens, logical_tokens, logical_tokens,
            worker_prepad=runtime_mode == "NONE" and physical_tokens > logical_tokens)

    def manifest(self) -> dict[str, object]:
        return {
            "schema_version": 5,
            **({"max_num_seqs": self.max_num_seqs, "device_version": self.device_version}
               if self.device_version is not None else {}),
            **({"eagle_request_sizes": list(self.eagle_request_sizes)} if self.eagle_request_sizes else {}),
            "configured_mode": self.configured_mode,
            "uniform_decode_query_len": self.uniform_decode_query_len,
            "capture_sizes": list(self.capture_sizes),
            "piecewise_eager_operator_types": list(
                self.piecewise_eager_operator_types),
        }


def context_query_counts(requests, degree):
    from astermind.engine.compute.sysprism.src.serving.parallelism.cp import context_query_intervals
    return tuple(sum(end - start for r in requests
                     for start, end in context_query_intervals(r.scheduled_tokens, r.phase, degree, lane))
                 for lane in range(degree))


def resolve_vllm030_data_parallel_graph_shape(
    config: GraphExecutionConfig,
    logical_tokens_by_replica: tuple[int, ...],
    uniform_decode_by_replica: tuple[bool, ...],
    *,
    tensor_parallel_size: int,
    compilation_sequence_parallel: bool = False,
    max_num_seqs: int | None = None,
) -> tuple[str, tuple[int, ...]]:
    """Resolve the vLLM 0.30 V1 DP graph mode and worker input row counts.

    Inputs describe an active engine iteration with ordinary no-LoRA graph
    dispatch and without Dual Batch Overlap. Capture sizes are the resolved
    runtime sizes. The optional scheduler limit caps the separate FULL decode
    keys. Sequence sharding performed inside the model is outside this step;
    only the compiler's SP pass pads token counts before graph dispatch.
    """
    if not isinstance(config, GraphExecutionConfig):
        raise TypeError("DP graph dispatch requires a graph execution config")
    if (not isinstance(logical_tokens_by_replica, tuple)
            or len(logical_tokens_by_replica) < 2
            or any(type(count) is not int or count < 0
                   for count in logical_tokens_by_replica)
            or not any(logical_tokens_by_replica)):
        raise ValueError("DP graph dispatch requires live work on at least one of two or more replicas")
    if (not isinstance(uniform_decode_by_replica, tuple)
            or len(uniform_decode_by_replica) != len(logical_tokens_by_replica)
            or any(type(flag) is not bool for flag in uniform_decode_by_replica)):
        raise ValueError("DP graph dispatch requires one uniform-decode flag per replica")
    if type(tensor_parallel_size) is not int or tensor_parallel_size < 1:
        raise ValueError("tensor parallel size must be a positive integer")
    if type(compilation_sequence_parallel) is not bool:
        raise TypeError("compiler sequence parallel flag must be boolean")
    if max_num_seqs is not None and (type(max_num_seqs) is not int or max_num_seqs < 1):
        raise ValueError("scheduler maximum sequence count must be a positive integer")

    if config.max_num_seqs is not None and max_num_seqs not in (None, config.max_num_seqs):
        raise ValueError("DP scheduler maximum sequence count conflicts with the graph plan")
    query_len = config.uniform_decode_query_len
    sequence_alignment = tensor_parallel_size if compilation_sequence_parallel else 1
    separate_full = config.configured_mode in ("FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
    local_modes = []
    local_rows = []
    for logical_tokens, uniform_decode in zip(
            logical_tokens_by_replica, uniform_decode_by_replica, strict=True):
        # DPEngineCore executes a uniform dummy batch on an idle replica.
        tokens = logical_tokens or query_len
        uniform_decode = uniform_decode or logical_tokens == 0
        padded_tokens = -(-tokens // sequence_alignment) * sequence_alignment
        shape = config.resolve(padded_tokens, uniform_decode=uniform_decode)
        mode, rows = shape.runtime_mode, shape.model_input_tokens
        if separate_full and uniform_decode and mode == "FULL":
            if rows % query_len:
                raise ValueError("separate FULL decode bucket must align to the uniform query length")
            if max_num_seqs is not None and rows // query_len > max_num_seqs:
                mode = config.non_uniform_mode
                if mode == "NONE":
                    rows = padded_tokens
        if rows % sequence_alignment:
            raise ValueError("graph capture bucket must align to the compiler's TP sequence size")
        local_modes.append(mode)
        local_rows.append(rows)

    # GPUModelRunner redispatches with dp_utils' forced minimum runtime mode.
    # In NONE that redispatch retains each rank's first local padded extent.
    mode = min(local_modes, key=("NONE", "PIECEWISE", "FULL").index)
    if mode == "NONE":
        return mode, tuple(local_rows)
    return mode, (max(local_rows),) * len(local_rows)


def vllm030_dp_token_rows(config, by_replica, *, tensor_parallel_size, context_parallel_size):
    """Dispatch the largest real PCP shard of each DP queue before V1 consensus.

    PCPManager.get_num_tokens_for_dispatch counts mirrored prefill chunks
    and replicated decodes. An idle queue contributes no queries. The V1
    runner dispatches its dummy separately, including on overflow to NONE.
    Return scheduled rows per queue, real queries per (queue, context),
    the agreed mode and the physical width of one worker in each queue.
    """
    cp = context_parallel_size
    logical = tuple(sum(r.scheduled_tokens for r in requests) for requests in by_replica)
    counts = (tuple(context_query_counts(requests, cp) for requests in by_replica)
              if cp > 1 else tuple((count,) for count in logical))
    dispatch = tuple(map(max, counts))
    if config is None or not config.enabled:
        return logical, counts, "NONE", tuple(count or 1 for count in dispatch)
    if cp > 1 and (config.device_version != "vllm_0_30_0" or config.uniform_decode_query_len != 1):
        raise ValueError("joint DP and context capture requires the ordinary vLLM 0.30 device graph")
    uniform = tuple(config.uniform_batch(requests) and (cp == 1 or all(r.phase == "decode" for r in requests))
                    for requests in by_replica)
    mode, work = resolve_vllm030_data_parallel_graph_shape(
        config, dispatch, uniform, tensor_parallel_size=tensor_parallel_size)
    return logical, counts, mode, work


def _independent_graph_receipt(config, step, ranks, layouts):
    """Check independent queues separately. An idle queue never joins expert dispatch."""
    queues = {}
    for rank, layout in layouts.items():
        dp = layout.coordinates.data
        if dp not in queues:
            queues[dp] = {}
        queues[dp][rank] = layout
    logical, physical, modes, regions, copies = [], [], [], [], 0
    if set(map(int, ranks)) != set(layouts):
        raise RuntimeError("independent execution must account for every worker's storage")
    for dp in range(len(queues)):
        selected = tuple(r for r in step.requests if r.data_parallel_rank == dp)
        if not selected:
            if any("source_capture" in ranks[str(r)] or "source_captures" in ranks[str(r)] for r in queues[dp]):
                raise RuntimeError("dormant expert queues cannot have capture regions")
            logical.append(0)
            physical.append(0)
            modes.append(None)
            continue
        local = replace(step, requests=selected, preempted_request_ids=(),
            finished_request_ids=tuple(r.request_id for r in selected if r.request_id in step.finished_request_ids))
        workers = queues[dp]
        facts = {str(rank): ranks[str(rank)] for rank in workers}
        cp = len(next(iter(workers.values())).groups["context"])
        receipt = graph_execution_receipt(config, local, facts, context_layouts=workers if cp > 1 else None)
        logical.append(local.token_count)
        physical.append(receipt["model_input_tokens"])
        modes.append(receipt["runtime_mode"])
        regions.extend(receipt["regions"])
        if cp > 1:
            copies += receipt["replicated_query_tokens"]
    if sum(logical) != step.token_count:
        raise RuntimeError("independent capture disagrees with the active request queues")
    # A mixture of full and eager workers covers part of the step. Keep
    # each worker's exact mode in the receipt and its capture segments.
    active = set(modes) - {None}
    mode = next(iter(active)) if len(active) == 1 else "PIECEWISE"
    return dict(runtime_mode=mode, reason="independent_queues", logical_tokens=step.token_count,
                model_input_tokens=sum(physical), padding_tokens=sum(physical) - step.token_count - copies,
                replicated_query_tokens=copies, runtime_mode_by_replica=tuple(modes),
                logical_tokens_by_replica=tuple(logical), model_input_tokens_by_replica=tuple(physical), regions=regions)


def graph_execution_receipt(config, step, ranks, *, dp_scope=None, eagle_state=None, context_layouts=None,
                            independent_layouts=None):
    """Check the actual worker regions against the plan, preserving logical progress."""
    if independent_layouts is not None:
        return _independent_graph_receipt(config, step, ranks, independent_layouts)
    regions = []
    for rank, facts in ranks.items():
        if "source_capture" in facts:
            captures = (facts["source_capture"],)
        elif "source_captures" in facts:
            captures = facts["source_captures"]
        else:
            captures = ()
        for capture in captures:
            regions.append(dict(
                rank=int(rank), key=capture["key"], runtime_mode=capture["runtime_mode"],
                stage=capture["source_stage"], worker_query_tokens=capture["logical_tokens"],
                model_input_tokens=capture["model_input_tokens"], segments=len(capture["source_segments"]),
                eager_nodes=len(capture["eager_node_ids"]), replay=capture["logical_replay"]))

    required = {int(rank) for rank in ranks}
    extra = {}
    copies = 0
    if context_layouts is not None and dp_scope is not None:
        # The DP consensus operates on one maximum per queue. Verify it
        # against the scheduled batch and each physical rank's actual shard.
        owners = dp_scope["source_data_parallel_rank_by_worker"]
        if required != set(context_layouts) or owners != {
                rank: layout.coordinates.data for rank, layout in context_layouts.items()}:
            raise RuntimeError("DP context capture must cover the deployed worker groups")
        groups = next(iter(context_layouts.values())).groups
        degree = len(groups["context"])
        queues = tuple(tuple(r for r in step.requests if r.data_parallel_rank == dp)
                       for dp in range(len(groups["data"])))
        logical, counts, mode, work = vllm030_dp_token_rows(
            config, queues, tensor_parallel_size=len(groups["tensor"]), context_parallel_size=degree)
        if "source_context_query_rows" in dp_scope:
            # Legacy CP1 stages have a dummy row. With PCP, idle ranks
            # only service the other queues' expert shards.
            if (config.enabled or "source_cuda_v1_graph_mode" in dp_scope
                    or counts != dp_scope["source_context_query_rows"]):
                raise RuntimeError("analytical PCP query rows disagree with scheduled context shards")
            if degree > 1:
                work = tuple(map(max, counts))
        elif (mode != dp_scope["source_cuda_v1_graph_mode"]
                or mode != dp_scope["source_cuda_v1_dummy_graph_mode"]):
            raise RuntimeError("DP context graph receipt disagrees with worker dispatch")
        if (sum(logical) != step.token_count or logical != dp_scope["source_data_parallel_rows"]
                or work != dp_scope["source_model_rows_including_dummy"]
                or len(regions) != (len(required) if mode != "NONE" else 0)):
            raise RuntimeError("DP context graph receipt disagrees with scheduled or executed rows")
        for region in regions:
            rank = region["rank"]
            dp = owners[rank]
            actual = counts[dp][context_layouts[rank].coordinates.context]
            capture = ranks[str(rank)]["source_capture"]
            if (region["worker_query_tokens"] != (max(counts[dp]) or 1)
                    or region["model_input_tokens"] != work[dp]
                    or capture["output"]["shape"][0] != work[dp]
                    or capture["context_query_tokens"] != actual):
                raise RuntimeError("DP context capture disagrees with rank-local dispatch")
            # An empty shard of an active queue has zero queries. Only
            # a completely idle queue invokes the one-row V1 dummy.
            region["worker_query_tokens"] = actual if logical[dp] else 1
            region["scheduled_query_tokens"] = actual
        reason = "dp_consensus" if config.enabled else "eager_source" if config.eager_reason else "disabled"
        physical = tuple(degree * rows for rows in work)
        queries = tuple(n for lanes in counts for n in lanes)
        copies = sum(queries) - step.token_count
        if degree > 1:
            extra = dict(query_tokens_by_context=queries, replicated_query_tokens=copies,
                         model_input_tokens_by_context=tuple(n for n in work for _ in range(degree)))
    elif context_layouts is not None:
        if required != set(context_layouts):
            raise RuntimeError("context capture must cover every deployed rank")
        degree = len(next(iter(context_layouts.values())).groups["context"])
        counts = context_query_counts(step.requests, degree)
        shape = config.resolve_step(step, context_parallel_size=degree)
        mode = shape.runtime_mode
        reason = ("disabled" if not config.enabled else "captured" if mode != "NONE"
                  else "above_largest_bucket" if shape.logical_tokens > config.capture_sizes[-1]
                  else "non_uniform_batch")
        logical, physical = (step.token_count,), (degree * shape.model_input_tokens,)
        for region in regions:
            lane = context_layouts[region["rank"]].coordinates.context
            if (region["worker_query_tokens"] != max(counts)
                    or region["model_input_tokens"] != shape.model_input_tokens):
                raise RuntimeError("PCP graph receipt disagrees with rank-local dispatch")
            actual = ranks[str(region["rank"])]["source_capture"]["context_query_tokens"]
            if actual != counts[lane]:
                raise RuntimeError("PCP worker query rows disagree with the distributed rank")
            region["worker_query_tokens"] = actual
        copies = sum(counts) - step.token_count
        extra = dict(query_tokens_by_context=counts, model_input_tokens_by_context=(shape.model_input_tokens,) * degree,
                     replicated_query_tokens=copies)
    elif dp_scope is not None:
        logical = dp_scope["source_data_parallel_rows"]
        physical = dp_scope["source_model_rows_including_dummy"]
        mode = dp_scope["source_cuda_v1_graph_mode"]
        owners = dp_scope["source_data_parallel_rank_by_worker"]
        counts = [0] * len(logical)
        for request in step.requests:
            counts[request.data_parallel_rank] += request.scheduled_tokens
        # A V1 dummy dispatches one input row but advances no request.
        # The provider declares whether it captures the dummy backbone.
        idle_mode = dp_scope["source_cuda_v1_dummy_graph_mode"]
        if idle_mode not in ("NONE", mode):
            raise RuntimeError("idle backbone graph mode disagrees with DP consensus")
        if idle_mode == "NONE":
            required = {rank for rank in required if logical[owners[rank]]}
        if (tuple(counts) != logical or len(physical) != len(logical)
                or any(rows < active for rows, active in zip(physical, logical, strict=True))
                or any(r["model_input_tokens"] != physical[owners[r["rank"]]]
                       or r["worker_query_tokens"] != (logical[owners[r["rank"]]] or 1) for r in regions)):
            raise RuntimeError("DP graph receipt disagrees with scheduled or executed rows")
        for region in regions:
            region["scheduled_query_tokens"] = logical[owners[region["rank"]]]
        reason = "dp_consensus" if config.enabled else "disabled"
    elif (config.enabled and eagle_state is not None and eagle_state.phase == "verify"
          and (batch := config.eagle_capture_batch(eagle_state)) is not None):
        logical, physical = (step.token_count,), (3 * batch,)
        mode, reason = "FULL", "eagle_verify"
        # The target determines scheduler progress. Keep the other two
        # invocations as separate regions, never sum them into target rows.
        expected = (("sglang_eagle_draft_decode", len(step.requests), batch),
                    ("sglang_eagle_target_verify", step.token_count, 3 * batch),
                    ("sglang_eagle_draft_extend", step.token_count, 3 * batch))
        for rank in required:
            if tuple((r["stage"], r["worker_query_tokens"], r["model_input_tokens"])
                     for r in regions if r["rank"] == rank) != expected:
                raise RuntimeError("incomplete EAGLE draft, target or extend capture")
    else:
        shape = config.resolve_step(step)
        logical, physical = (shape.logical_tokens,), (shape.model_input_tokens,)
        mode = shape.runtime_mode
        if not config.enabled:
            reason = "eager_source" if config.eager_reason else "disabled"
        elif mode != "NONE":
            reason = "captured"
        elif step.token_count > config.capture_sizes[-1]:
            reason = "above_largest_bucket"
        elif not config.uniform_batch(step.requests) and config.non_uniform_mode == "NONE":
            reason = "non_uniform_batch"
        else:
            reason = "no_full_decode_key"
        if any(r["worker_query_tokens"] != step.token_count or r["model_input_tokens"] != physical[0]
               for r in regions):
            raise RuntimeError("graph receipt disagrees with scheduled or executed rows")
    if (bool(regions) != (mode != "NONE") or any(r["runtime_mode"] != mode for r in regions)
            or mode != "NONE" and {r["rank"] for r in regions} != required):
        raise RuntimeError(f"graph dispatch {mode} for {step.step_id} lacks matching source capture evidence")
    return dict(runtime_mode=mode, reason=reason, logical_tokens=step.token_count,
                model_input_tokens=sum(physical), padding_tokens=sum(physical) - step.token_count - copies,
                logical_tokens_by_replica=logical, model_input_tokens_by_replica=physical, regions=regions, **extra)
