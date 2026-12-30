"""Worker storage declarations from startup traces and physical operator layouts.

These routines describe non-KV allocations. The caller intersects them
with runtime policy and physical capacity. A missing sweep stays explicit.
"""

from dataclasses import dataclass, replace

from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_workload import has_fa3_mla_model_source
from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering import physical_storage
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.physical_storage import (
    MissingPoolMemoryPolicy, PhysicalStorage, _k31_reserved_storage, _pipeline_transient, _workspace_compute_units,
    glm_workspace_startup, resolve_startup_implementation,
)
from astermind.engine.compute.uni3sim.src.serving.kv_cache.model_residency import (
    dsv4_context_workspace_bytes, dsv4_model_buffer_bytes, dsv4_parallel_model_buffer_bytes,
    glm_block_fp8_constructor_buffer_bytes, glm_block_fp8_moe_workspace_bytes,
    projection_weight_deltas, uses_block_fp8_startup, pool_layer_partition, v41_rank_storage,
    routed_weight_floors,
)
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges, pipeline_layer_ranges_for_model, pipeline_layer_ranges_for_plan
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import ModelConfig
from astermind.engine.compute.uni3sim.src.serving.workload.traced_token_layout import mla_context_workspace_rows, mla_context_chunk_share


@dataclass(frozen=True, slots=True)
class StartupStorage:
    """Rank-ordered (persistent, peak temporary) bytes, excluding weights and cache."""

    # None explicitly defers startup to the final limits or to replay.
    by_rank: tuple[tuple[int, int], ...] | None
    source: str
    uncovered: tuple[str, ...]
    inputs: dict | None = None
    model_buffers: tuple[int, ...] | None = None
    implementation: PhysicalStorage | None = None
    caller_peaks: tuple[int, ...] | None = None
    layer_partition: tuple[int, ...] | None = None

    def __post_init__(self):
        if not self.source or not self.uncovered:
            raise ValueError("a conditional startup requires its source and uncovered storage")
        if self.by_rank is None:
            if any(x is not None for x in (self.inputs, self.model_buffers, self.caller_peaks)):
                raise ValueError("deferred storage cannot declare startup measurements")
            return
        if (not isinstance(self.by_rank, tuple) or not self.by_rank
                or any(not isinstance(pair, tuple) or len(pair) != 2
                       or any(type(n) is not int or n < 0 for n in pair) for pair in self.by_rank)):
            raise ValueError("startup requires retained and temporary bytes for every local rank")
        for sizes in (self.model_buffers, self.caller_peaks):
            if sizes is not None and (len(sizes) != len(self.by_rank)
                    or any(type(n) is not int or n < 0 for n in sizes)):
                raise ValueError("startup components require one byte count per local rank")
        if self.model_buffers is not None and any(held < buffers for (held, _), buffers in
                zip(self.by_rank, self.model_buffers, strict=True)):
            raise ValueError("startup retained storage omits model buffers")
        if (self.implementation is None or self.implementation.workspace is None) != (self.caller_peaks is None):
            raise ValueError("an additional workspace requires the separate caller peaks")

    def evidence(self):
        details = {}
        if self.inputs is not None:
            details["source_profile_inputs"] = self.inputs
        if self.model_buffers is not None:
            details["model_owned_persistent_bytes_by_rank"] = self.model_buffers
        if self.implementation is not None:
            details.update(self.implementation.evidence())
        if self.caller_peaks is not None:
            details["fresh_prompt_caller_bound_bytes_by_rank"] = self.caller_peaks
        return details


def cold_workspace_bytes(model, policy, *, max_model_len, max_batched_tokens):
    """Additional bound for the cold BF16 DSA program's two live buffers.

    DeepseekV32Attention and the PCP query path request 64 padded heads.
    traced_operators._fp8_indexer_gather_workspace requests 40 context rows
    per token at compression ratio one. ForwardWorkspace rounds every port
    to 256 bytes. During growth a retained query view keeps both arenas
    alive. A smaller gather reuses the query arena. This is a source bound
    for that workspace, not an estimate of all runtime activation storage.
    """
    if not ((policy.aggregate_reserve_assumption or policy.replay_only and not policy.non_kv_reserve_bytes)
            and model.attention_layout == "dsa_mla"
            and model.compute_dtype == model.weight_dtype == "bf16"):
        return 0

    def aligned(size):
        return -(-size // 256) * 256

    query = aligned(max_batched_tokens * 64 * (model.kv_lora_rank + model.qk_rope_head_dim) * 2)
    rows = 40 * max_model_len
    gather = aligned(rows * model.index_head_dim) + aligned(rows * 4)
    return query + (gather if gather > query else 0)


def _source_prefill_lengths(tokens, max_requests, max_model_len):
    slots = min(max_requests, tokens)
    count = min(tokens, slots * max_model_len)
    return tuple(count // slots + int(i < count % slots) for i in range(slots))


def _hybrid_profile_step_inputs(model, config, count, *, page=None, context=None):
    from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import K3DataParallelSourceInputs, K3SourceInputs

    def provide(step, batch, idle):
        def source_state(requests):
            indices = tuple((tuple(range(1, len(requests) + 1)) if kind == "kda" else ()
                for kind in model.kimi_k3_semantics.layer_attention_types))
            ids = tuple(request.request_id for request in requests)
            if page is not None:
                from astermind.engine.compute.uni3sim.src.serving.workload.traced_operators import _fa3_mla_slots, _fa3_mla_table_width

                # Disjoint profile coordinates only. The scheduler still
                # owns the real KV arena, page sharing and state lifetimes.
                queries = tuple(r.scheduled_tokens for r in requests)
                lengths = tuple(r.computed_tokens + r.scheduled_tokens for r in requests)
                start = len(requests) + 1  # null and private recurrent slots
                tables = []
                for length in lengths:
                    stop = start + -(-length // page)
                    tables.append(tuple(range(start, stop)))
                    start = stop
                table = tuple(tables)
                pages = start, page, _fa3_mla_table_width(page, context), table
                slots = _fa3_mla_slots(pages, queries, lengths, context, backend="K3 MLA profile")
                return K3SourceInputs(ids, slots, indices, start * page, start, "supports_out",
                                      mla_block_table=table)
            rows = sum(request.scheduled_tokens for request in requests)
            return K3SourceInputs(ids, tuple(range(rows)), indices, rows, len(requests) + 1, "supports_out")

        if config.data_parallel_size == 1:
            return {"model_source_inputs": source_state(step.requests)}
        slots = len(batch) // config.data_parallel_size
        states = tuple(source_state(tuple(request for request in batch
            if request.data_parallel_rank == replica)) if replica != idle else None
            for replica in range(config.data_parallel_size))
        return {"model_source_inputs": K3DataParallelSourceInputs(states,
            cache_capacity_tokens_by_replica=tuple(count for _ in states),
            state_pool_slots_by_replica=tuple(slots + 1 for _ in states))}

    return provide


def _v4_tp_startup_storage(model, pool, runtime, hardware, *, tokens, requests, context, storage, profile_inputs):
    """Compare the no-metadata startup sweep with the separate eager prefill.

    The compiled forward charges its own workspace in the live peak. Use
    the same partition for startup, keeping only worker/model constructors
    in framework. The final arena and the nonretained peak are charged
    together once, including any earlier arena still live through views.
    """
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import symbolic_v4_startup_activation_peak
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_sampling import vllm030_worker_storage_bytes

    source = "vllm_0_30_v4_sync_no_metadata_pytorch_sort_fp32_noise"
    # vLLM 0.30 envs.py VLLM_SPARSE_INDEXER_MAX_LOGITS_MB default.
    report = symbolic_v4_startup_activation_peak(model, pool.parallel_plan.config, hardware=hardware,
        pool_name=pool.name, tokens=tokens, max_requests=requests, source_max_model_len=context,
        source_profile=source, source_use_deep_gemm=runtime.v4_source_use_deep_gemm,
        workspace_initial_capacity_bytes=runtime.symbolic_workspace_initial_capacity_bytes,
        indexer_max_logits_mb=512, expert_routing=runtime.expert_routing)
    worker = sum(vllm030_worker_storage_bytes(tokens=tokens, max_requests=requests,
        inputs_embeds_size=model.hidden_size, dtype=model.compute_dtype).values())
    budgets, details = [], []
    for rank, (buffers, prefill) in enumerate(storage):
        row = report["ranks"][str(rank)]
        measurements = row["profile_storage_measurements"]
        retained = buffers + worker
        workspace = sum(row["source_workspace_capacity_bytes"].values())
        if (measurements["before_profile_source_bytes"] != retained
                or measurements["after_profile_source_bytes"] != retained + workspace):
            raise ValueError(f"{pool.name} rank {rank}: V4 startup storage disagrees with constructor or workspace bytes")
        transient = measurements["nonretained_source_peak_bytes"]
        budgets.append((retained, max(prefill, workspace + transient)))
        details.append(dict(worker_bytes=worker, workspace_bytes=workspace,
            nonretained_peak_bytes=transient, prefill_peak_including_workspace_bytes=prefill))
    profile_inputs.update(startup_source=source, startup_inputs=report["source_inputs"],
        startup_storage_by_rank=tuple(details))
    return tuple(budgets)


def hybrid_startup_storage(model, pool, program, runtime, hardware, launch_strategy, *, implementation, tokens,
                           requests, context, mla_request_limit=None):
    """Combine the separate workspace envelope with caller liveness on each pipeline stage."""
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import compiled_forward_storage
    cfg = pool.parallel_plan.config
    device = hardware[pool.hardware_id]
    projected = device.is_aggregate_gpu_projection
    # Rank-local K3 prefill holds the FP32 initial and final KDA states
    # for every request, including the BF16 source-math projections.
    # Cross-replica/SP startup retains its single-prompt source scope.
    packed = (model.is_kimi_k31_pro or projected
              or cfg.is_rank_local and (device.projects_kimi_k3
                  or device.supports_source_contract("vllm_0_30_kimi_k3_triton_mixed")))
    # K3 has no one-token fresh-prompt branch. K3.1 admits those rows.
    slots = requests if model.is_kimi_k31_pro else min(requests, max(1, tokens // 2))
    lengths = (_source_prefill_lengths(tokens, slots, context) if packed else (min(tokens, context),))
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import UnboundMLALaunch
    from astermind.engine.compute.uni3sim.src.serving.workload.runtime_inputs import k3_capacity_tail_tier

    capacity_tier = k3_capacity_tail_tier(runtime.k3_latent_tail_tier, cfg)
    profile_runtime = (runtime if capacity_tier == runtime.k3_latent_tail_tier
                       else replace(runtime, k3_latent_tail_tier=capacity_tier))

    # GPUModelRunner.profile_run uses intermediate_tensors directly, but
    # the serving reserve must cover an executing pipeline at the same
    # row limit. Either the caller sweep or the separate PP workspace
    # owns the receive and postprocess gather backings, never both.
    caller_managed = physical_storage.uses_k3_call_workspaces(model, cfg, pool.hardware_id)
    if caller_managed:
        if not implementation.workspace.evidence["caller_managed_workspace"]:
            raise ValueError("K3 projected storage requires the matching caller workspace binding")
        reserved = None
    elif cfg.pipeline_parallel_size == 1:
        reserved = physical_storage._k31_indexer_arena if model.is_kimi_k31_pro else None
    else:
        reserved = _k31_reserved_storage if model.is_kimi_k31_pro else _pipeline_transient

    def profile_caller(provider, queries, histories=None, page=None):
        return compiled_forward_storage(program, pool, profile_runtime, tokens=tokens, max_requests=requests,
            max_model_len=context, hardware=provider, prefill_lengths=queries, context_lengths=histories,
            step_inputs=_hybrid_profile_step_inputs(model, cfg, sum(queries), page=page, context=context),
            persistent_pipeline_receive=False,
            exclude_transient=reserved)

    # A scheduler limit is not a submitted request. Include the actual
    # provider's tensors where its launch exists. Otherwise the caller's
    # output is known, but its private library buffers are unverified.
    def profile(queries, histories=None, page=None):
        try:
            return profile_caller(hardware, queries, histories, page)
        except UnboundMLALaunch as error:
            if model.is_kimi_k31_pro:
                raise
            storage, inputs, gaps = profile_caller(None, queries, histories, page)
            inputs["attention_scope"] = "caller tensors excluding provider-private FA3 workspace"
            inputs["unbound_profile_launch"] = str(error)
            return storage, inputs, (*gaps, "FA3 length metadata and workspace at the scheduler limit")

    profile_storage, profile_inputs, uncovered = profile(lengths)
    caller = tuple(peak for _, peak in profile_storage)
    reserve = caller
    if mla_request_limit is not None and not model.is_kimi_k31_pro and cfg.data_parallel_size == 1:
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import k3_aligned_cache_geometry
        page, _ = k3_aligned_cache_geometry(model, cfg.tensor_parallel_size)
        geometry = _k3_context_profile(tokens, requests, context, mla_request_limit, page)
        if geometry is not None:
            fa3 = has_fa3_mla_model_source(device, runtime.model_execution_version)
            continuations = (_k3_continuation_profiles(geometry[0], context, mla_request_limit, page)
                             if fa3 else ())
            witnesses = []
            for queries, histories in (geometry, *continuations):
                historical, inputs, gaps = profile(queries, histories, page)
                if tuple(r for r, _ in historical) != tuple(r for r, _ in profile_storage):
                    raise ValueError(f"{pool.name}: K3 history changed persistent worker storage")
                if fa3 and "unbound_profile_launch" not in inputs:
                    historical = _reserve_mla_length_vectors(historical, inputs, context, mla_request_limit,
                                                             alignment=page)
                peaks = tuple(peak for _, peak in historical)
                reserve = tuple(max(a, b) for a, b in zip(reserve, peaks, strict=True))
                witnesses.append(dict(inputs, request_length_limit=mla_request_limit,
                    block_tokens=page, fresh_peak_bytes_by_rank=caller, context_peak_bytes_by_rank=peaks))
                uncovered = (*uncovered, *gaps)
            profile_inputs["mla_context_profile"] = witnesses[0]
            if continuations:
                profile_inputs["mla_continuation_profiles"] = tuple(witnesses[1:])
            uncovered = (*uncovered, "other K3 history lengths and page sharing")
    if model.is_kimi_k31_pro:
        for rank, arenas in zip(implementation.workspace.ranks,
                profile_inputs["workspace_capacity_by_rank"], strict=True):
            if arenas["k31.indexer.workspace"] != rank.indexer_retained:
                raise ValueError("K3.1 startup indexer arena disagrees with its retained workspace")
    profile_inputs["launch_strategy"] = launch_strategy
    if projected:
        uncovered = (*uncovered, "native weight packing, expert alignment and provider-private workspace")
        profile_inputs["expert_storage_scope"] = "logical BF16 intermediates with reference packed weights"
        if caller_managed:
            profile_inputs["pipeline_storage_scope"] = "live receive and gather with distinct retained runner buffers"
    if profile_runtime is not runtime:
        profile_inputs["k3_capacity_tail_tier"] = capacity_tier
    workspace = implementation.workspace.evidence
    if "eagle3_draft_caller_bytes" in workspace:
        # Target captures extend the target lifetime. The proposal runs
        # after the target, so only the larger of the two peaks is live.
        capture = workspace["eagle3_target_capture_extra_bytes"]
        draft = sum(workspace["eagle3_draft_caller_bytes"].values())
        profile_inputs["target_only_caller_bytes_by_rank"] = caller
        caller = tuple(max(peak + capture, draft) for peak in caller)
        reserve = tuple(max(peak + capture, draft) for peak in reserve)
        uncovered = (*uncovered, "EAGLE3 provider-private buffers and weight equality at load time")
    # A caller without a request bound cannot sweep actual continuations.
    # In that case reserve two INT32 length vectors for one context chunk.
    if (mla_request_limit is None and not model.is_kimi_k31_pro and context > tokens >= 512
            and cfg.pipeline_parallel_size == 1 and has_fa3_mla_model_source(device, runtime.model_execution_version)):
        length_bytes = 2 * (1 + 1) * 4
        profile_inputs["fa3_context_length_bytes_per_rank"] = length_bytes
        reserve = tuple(peak + length_bytes for peak in reserve)
    uncovered = tuple(dict.fromkeys(("different request mixtures and routing", *uncovered)))
    storage = tuple((rank.retained, rank.temporary + peak)
                    for rank, peak in zip(implementation.workspace.ranks, reserve, strict=True))
    return StartupStorage(storage, runtime.symbolic_forward_source, uncovered, profile_inputs, implementation=implementation,
                          caller_peaks=caller)


def _v41_continued_prefill(program, pool, runtime, hardware, storage, profile_inputs, *,
                           tokens, requests, context, lengths, threshold):
    """Profile a scored prompt chunk and the next prefill with its actual workspace capacity."""
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import compiled_forward_storage

    prompts = runtime.v4_source_prompt_lengths_by_request
    if prompts is None or runtime.v41_token_ids_by_request is None:
        raise ValueError("V4.1 chunked startup requires declared prompts and token IDs")
    # Only use slices within declared prompts. Never extend a short prompt
    # with generated tokens or treat a profiling row as an observed cache hit.
    keys = sorted(prompts, key=prompts.__getitem__, reverse=True)[:len(lengths)]
    starts = (threshold,) + (0,) * (len(lengths) - 1)
    if len(keys) != len(lengths) or any(start + n > min(context, prompts[k])
            for k, start, n in zip(keys, starts, lengths, strict=True)):
        return storage

    def sweep(rows, offsets, provider=None):
        return compiled_forward_storage(program, pool, runtime,
            tokens=tokens, max_requests=requests, max_model_len=context, hardware=hardware,
            prefill_lengths=rows, persistent_pipeline_receive=False, step_inputs=provider,
            v41_prompt_starts=tuple(zip(keys[:len(rows)], offsets, strict=True)))

    scored, first, _ = sweep((tokens,), (threshold - tokens,))
    capacities = tuple(row["worker.workspace"] for row in first["workspace_capacity_by_rank"])
    continued, second, _ = sweep(lengths, starts,
        lambda step, batch, idle: dict(symbolic_workspace_initial_capacity_bytes=capacities))
    frames = tuple(zip(storage, scored, continued, strict=True))
    if any(a != b or b != c for (a, _), (b, _), (c, _) in frames):
        raise ValueError("V4.1 prefill changed the worker persistent storage contract")
    profile_inputs["v41_continued_prefill"] = dict(
        scored_prompt_end=threshold, scored=first, continued=second,
        cold_activation_bytes=tuple(peak for _, peak in storage),
        scored_activation_bytes=tuple(peak for _, peak in scored),
        continued_activation_bytes=tuple(peak for _, peak in continued))
    return tuple((held, max(x, y, z)) for (held, x), (_, y), (_, z) in frames)


def _v41_mixed_prefill(program, pool, runtime, hardware, storage, profile_inputs, *,
                       tokens, requests, context, threshold):
    """One scored decode activates the indexer projections on the entire packed batch."""
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import compiled_forward_storage

    prompts = runtime.v4_source_prompt_lengths_by_request
    histories = runtime.v41_token_ids_by_request
    if prompts is None or histories is None:
        raise ValueError("V4.1 mixed startup requires declared prompts and token IDs")
    # The compressed context first exceeds top-k after the prompt. The
    # decoder needs a further output, not just the final token in history.
    eligible = (k for k, size in prompts.items() if size < threshold < len(histories[k]))
    decoder = next(eligible, None)
    if decoder is None:
        return storage
    lengths = _source_prefill_lengths(tokens - 1, requests - 1, context)
    keys = sorted((k for k in prompts if k != decoder), key=prompts.__getitem__, reverse=True)[:len(lengths)]
    if (len(keys) != len(lengths) or sum(lengths) != tokens - 1
            or any(n > prompts[k] for k, n in zip(keys, lengths, strict=True))):
        return storage
    capacities = tuple(row["worker.workspace"] for row in profile_inputs["workspace_capacity_by_rank"])
    mixed, evidence, _ = compiled_forward_storage(program, pool, runtime,
        tokens=tokens, max_requests=requests, max_model_len=context, hardware=hardware,
        prefill_lengths=lengths, persistent_pipeline_receive=False,
        step_inputs=lambda step, batch, idle: dict(symbolic_workspace_initial_capacity_bytes=capacities),
        v41_prompt_starts=tuple((key, 0) for key in keys), v41_decode_start=(decoder, threshold - 1))
    if any(a != b for (a, _), (b, _) in zip(storage, mixed, strict=True)):
        raise ValueError("V4.1 mixed profile changed the worker persistent storage contract")
    profile_inputs["v41_mixed_prefill"] = dict(
        mixed=evidence, cold_activation_bytes=tuple(peak for _, peak in storage),
        mixed_activation_bytes=tuple(peak for _, peak in mixed))
    return tuple((held, max(x, y)) for (held, x), (_, y) in zip(storage, mixed, strict=True))


def _k3_context_profile(tokens, requests, context, request_limit, page):
    """Sweep aligned ordinary K3 prefill with up to two live context chunks."""
    if type(request_limit) is not int or request_limit <= 0:
        raise ValueError("K3 startup requires a positive declared request length")
    pages = min(context, request_limit) // page
    workspace = mla_context_workspace_rows(context, page) // page
    slots = min(requests, tokens // page, 2 * workspace)
    if pages < 2 or not slots:
        return None
    queries = _source_prefill_lengths(tokens // page, slots, pages - 1)
    histories = _mla_profile_histories(queries, pages, workspace)
    return tuple(q * page for q in queries), tuple(k * page for k in histories)


def _k3_continuation_profiles(queries, context, request_limit, page):
    """Expose two consecutive K3 continuation outputs beside a full expansion.

    The middle chunk starts in the first request and reaches the last.
    Its O/LSE remain live while the last request fills the third chunk.
    Probe both a long trailing query and a one-page trailing query, which
    can allocate FA3 split scratch. All lengths are legal per-request pages.
    """
    slots = len(queries)
    workspace = mla_context_workspace_rows(context, page) // page
    if not 2 <= slots <= workspace:
        return ()
    limit = min(context, request_limit) // page
    long_query = sum(queries) // page - slots + 1
    profiles = []
    for index in (slots - 1, 0):
        q = [1] * slots
        q[index] = long_query
        # Leave room for at least one page from each later request
        # in the middle chunk. The final request crosses its far edge.
        first = min(limit - q[0], 2 * workspace - (slots - 1))
        last = 3 * workspace - first - (slots - 2)
        if first <= workspace or last + q[-1] > limit:
            continue
        k = (first,) + (1,) * (slots - 2) + (last,)
        profile = tuple(n * page for n in q), tuple(n * page for n in k)
        if profile not in profiles:
            profiles.append(profile)
    return tuple(profiles)


def _mla_context_profile(profile, *, tokens, requests, context, request_limit=None):
    """Exercise expansion and overlapping O/LSE using legal per-request lengths.

    The new rows and request count come from the same scheduler limits as
    the fresh sweep. A prior K/V expansion is still referenced while the
    next one is built. Also reach the first reuse of alternating merge
    buffers where the source allocates them.
    """
    if profile == "vllm_0_27_1_deepseek_v3_sync_fp8":
        threshold = 1
    elif profile == "vllm_0_30_k2_6_int4_sync_explicit_allreduce":
        threshold = 128
    else:
        return None
    if request_limit is not None and (type(request_limit) is not int or request_limit <= 0):
        raise ValueError("MLA startup requires a positive declared request length")
    # Prefix, appended rows and any preemption replay all lie within the
    # declared sequence. Unused positional capacity cannot produce history.
    length_limit = context if request_limit is None else min(context, request_limit)
    workspace = mla_context_workspace_rows(context)
    slots = min(requests, tokens // (threshold + 1), 2 * workspace)
    if not slots or length_limit < threshold + 2:
        return None
    queries = _source_prefill_lengths(tokens, slots, length_limit - 1)
    if profile == "vllm_0_27_1_deepseek_v3_sync_fp8":
        # At the third expansion both alternating O/LSE buffers and the
        # second partial can still be live. The second expansion alone
        # precedes allocation of the independent merge destination.
        share = mla_context_chunk_share(workspace, len(queries), 1)
        return queries, tuple(min(3 * share, length_limit - q) for q in queries)
    return queries, _mla_profile_histories(queries, length_limit, workspace)


def _mla_profile_histories(queries, length_limit, workspace):
    # Fill the final request first, so both chunks can touch its query
    # rows. Keep at least one historical row per participating request.
    slots = len(queries)
    remaining = min(2 * workspace, slots * length_limit - sum(queries))
    histories = []
    for i in reversed(range(slots)):
        length = min(length_limit - queries[i], remaining - i)
        histories.append(length)
        remaining -= length
    return tuple(reversed(histories))


def _kimi_extension_profile(*, tokens, requests, context, request_limit, fa3, prefill_slots):
    """Exercise short extensions at the same scheduler and sequence limits."""
    limit = context if request_limit is None else min(context, request_limit)
    if fa3:
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import _FA3_MLA_DECODE_THRESHOLD

        if limit < 2:
            return None
        # FlashAttnMLAMetadataBuilder packs the entire short-query group.
        # Its split scratch uses total rows and the maximum Q and KV lengths.
        # One long history supplies that maximum without requiring a full
        # context on every concurrent request.
        queries = _source_prefill_lengths(tokens, requests, min(limit - 1, _FA3_MLA_DECODE_THRESHOLD))
        return queries, (limit - queries[0],) + (1,) * (len(queries) - 1)

    # Uniform decode stops at the first different query length. A leading
    # one-token row thus sends even short extensions to the prefill suffix.
    # The first suffix query needs two tokens and the others at least one.
    workspace = mla_context_workspace_rows(context)
    slots = min(requests - 1, tokens - 2, 2 * workspace)
    if limit < 3 or slots <= prefill_slots:
        return None
    queries = _source_prefill_lengths(tokens - 1, slots, limit - 1)
    return (1, *queries), (1, *_mla_profile_histories(queries, limit, workspace))


def _mla_context_length_bytes(slots, context, request_limit, *, alignment=1, equal_shares=False):
    """Bound the FA3 query/key prefix sums retained across attention layers.

    A historical prefill has at least two new tokens. Each request adds
    at most ceil(history / workspace) new chunks, even if its initial
    segment fills the preceding chunk. A boundary duplicates at most one
    request and every chunk needs a leading zero. Within one workspace
    each gap between nonempty runs consumes at least one fresh request.
    """
    workspace = mla_context_workspace_rows(context, alignment)
    history = (context if request_limit is None else min(context, request_limit)) - 2
    if equal_shares:
        share = mla_context_chunk_share(workspace, slots, alignment)
        return 2 * 4 * (slots + 1) * -(-history // share)
    chunks = 1 if slots * history <= workspace else slots * -(-history // workspace)
    return 2 * 4 * (slots + (chunks - 1) + chunks)


def _reserve_mla_length_vectors(storage, inputs, context, request_limit, *, alignment=1, equal_shares=False):
    """Extend the witnessed peak to all live FA3 prefix sums exactly once."""
    slots = len(inputs["prefill_lengths_per_replica"])
    bound = _mla_context_length_bytes(slots, context, request_limit, alignment=alignment, equal_shares=equal_shares)
    witnessed = inputs["fa3_context_length_peak_bytes_by_rank"]
    if any(n > bound for n in witnessed):
        raise ValueError("history length vectors exceed the FA3 metadata bound")
    inputs["fa3_context_length_upper_bound_bytes"] = bound
    extra = 0
    if equal_shares:
        # build_mla_chunked_context_metadata retains INT32 context lengths,
        # starts and padded token_to_seq. cu_seq_lens is the FA3 key vector
        # above. At most one chunk's boolean query mask is live at a time.
        workspace = mla_context_workspace_rows(context)
        share = mla_context_chunk_share(workspace, slots, alignment)
        history = (context if request_limit is None else min(context, request_limit)) - 2
        chunks = -(-history // share)
        max_tokens = min(workspace, slots * history)
        extra = 4 * (slots + chunks * (slots + max_tokens))
        if slots > 1:
            extra += sum(inputs["prefill_lengths_per_replica"])
        inputs["mla_chunk_index_and_mask_upper_bound_bytes"] = extra
    return tuple((retained, peak + bound + extra - n)
                 for (retained, peak), n in zip(storage, witnessed, strict=True))


def compiled_startup_storage(model, pool, program, runtime, hardware, launch_strategy, *, tokens, requests, context,
                             mla_request_limit=None):
    """Live transient trace, including workspace arenas and overlapping old views."""
    cfg = pool.parallel_plan.config
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import compiled_forward_storage
    profile = runtime.symbolic_forward_source
    lengths = _source_prefill_lengths(tokens, requests, context)
    persistent_receive = model.attention_layout != "dsv4_sparse_mla"
    storage, profile_inputs, uncovered = compiled_forward_storage(program, pool, runtime,
        tokens=tokens, max_requests=requests, max_model_len=context, hardware=hardware,
        prefill_lengths=lengths, persistent_pipeline_receive=persistent_receive)
    profile_inputs["launch_strategy"] = launch_strategy
    device = hardware[pool.hardware_id]
    # A balanced batch can miss storage reached by a single prompt at the
    # same token limit. For BF16 DSA, one row per request takes the decode
    # path and skips the prefill gather entirely.
    single_profile = None
    kimi_context = None
    if (model.attention_layout == "dsv4_sparse_mla" and model.v41_semantics is None
            and runtime.v4_indexer_selection_source == "declared_causal_topk"
            and 4 in model.compress_ratios[:model.num_hidden_layers]
            and max(lengths) // 4 <= model.index_topk < tokens // 4):
        single_profile = "scored_c4_prefill"
    elif (profile == "vllm_0_30_v32_bf16_sync_explicit_allreduce" and model.attention_layout == "dsa_mla"
            and tokens > 1 and max(lengths) == 1):
        single_profile = "dsa_gather_prefill"
    elif (profile == "vllm_0_30_k2_6_int4_sync_explicit_allreduce" and pool.kv_cache is None
            and not has_fa3_mla_model_source(device, runtime.model_execution_version)):
        from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_config import VLLM_DEFAULT_BLOCK_TOKENS
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import KIMI_MLA_DECODE_THRESHOLD
        # After the first chunk, the running output and LSE survive into
        # the next KV expansion. Profile the longest page-aligned history
        # that fits alongside a full prefill, with no assumed cache hits.
        limit = context if mla_request_limit is None else min(context, mla_request_limit)
        history = (limit - tokens) // VLLM_DEFAULT_BLOCK_TOKENS * VLLM_DEFAULT_BLOCK_TOKENS
        if tokens > KIMI_MLA_DECODE_THRESHOLD and history > mla_context_workspace_rows(context):
            single_profile = "kimi_context_prefill"
            kimi_context = history
    if (single_profile is not None and tokens <= context
            and (device.is_aggregate_gpu_projection or kimi_context is not None)
            and pool.role == "colocated" and launch_strategy == "heuristic"
            and cfg.is_rank_local and not cfg.enable_expert_parallel):
        single, evidence, gaps = compiled_forward_storage(program, pool, runtime,
            tokens=tokens, max_requests=requests, max_model_len=context, hardware=hardware,
            prefill_lengths=(tokens,), persistent_pipeline_receive=persistent_receive,
            context_lengths=None if kimi_context is None else (kimi_context,))
        if kimi_context is not None:
            evidence.update(context_tokens=kimi_context, logical_block_tokens=VLLM_DEFAULT_BLOCK_TOKENS)
        if gaps != uncovered or any(a != b for (a, _), (b, _) in zip(storage, single, strict=True)):
            raise ValueError(f"{pool.name}: {single_profile} changed the worker storage contract")
        profile_inputs[single_profile] = dict(evidence,
            balanced_activation_bytes=tuple(peak for _, peak in storage),
            single_activation_bytes=tuple(peak for _, peak in single),
            peak_layout_by_rank=tuple("single" if y > x else "balanced"
                for (_, x), (_, y) in zip(storage, single, strict=True)))
        storage = tuple((held, max(x, y)) for (held, x), (_, y) in zip(storage, single, strict=True))
    # A cold chunk below the C2 boundary cannot reach both scored V4.1
    # tiers. The C1 gather arena survives into earlier layers of the next
    # chunk and can coexist with Engram and C2 scoring there.
    if (model.v41_semantics is not None and device.is_aggregate_gpu_projection
            and pool.role == "colocated" and launch_strategy == "heuristic"
            and cfg.is_rank_local and cfg.pipeline_parallel_size == 1 and cfg.data_parallel_size == 1
            and runtime.v4_indexer_selection_source == "declared_causal_topk"
            and {1, 2}.issubset(model.compress_ratios[:model.num_hidden_layers])
            and min(lengths) >= 2 and max(lengths) < 2 * (model.index_topk + 1) < context):
        threshold = 2 * (model.index_topk + 1)
        if tokens < threshold:
            storage = _v41_continued_prefill(program, pool, runtime, hardware, storage, profile_inputs,
                tokens=tokens, requests=requests, context=context, lengths=lengths, threshold=threshold)
        elif requests > 1:
            storage = _v41_mixed_prefill(program, pool, runtime, hardware, storage, profile_inputs,
                tokens=tokens, requests=requests, context=context, threshold=threshold)
    elif model.v41_semantics is not None and runtime.v4_indexer_selection_source == "declared_causal_topk":
        # A single long context makes the index source project queries
        # for *all* scheduled rows. Equal fresh prompts can miss this
        # branch, including the overlap of index K, compressor output
        # and the query projection's reduction scratch. Keep both peaks.
        lengths = profile_inputs["prefill_lengths_per_replica"]
        ratios = {model.compress_ratios[i] for i in model.v41_semantics.index_source_layer_ids}
        if any(context // ratio > model.index_topk for ratio in ratios):
            histories = None

            def indexed_profile(entry):
                result, inputs, _ = compiled_forward_storage(program, pool, entry,
                    tokens=tokens, max_requests=requests, max_model_len=context, hardware=hardware,
                    prefill_lengths=lengths, context_lengths=histories, persistent_pipeline_receive=False)
                if tuple(r for r, _ in result) != tuple(r for r, _ in storage):
                    raise ValueError(f"{pool.name}: V4.1 indexed prefill changed persistent storage")
                return result, inputs

            scored, inputs = storage, profile_inputs
            if any(max(lengths) // ratio <= model.index_topk < context // ratio for ratio in ratios):
                histories = (context - lengths[0],) + (0,) * (len(lengths) - 1)
                scored, inputs = indexed_profile(runtime)
            evidence = dict(inputs, fresh_peak_bytes_by_rank=tuple(peak for _, peak in storage),
                scored_peak_bytes_by_rank=tuple(peak for _, peak in scored))
            # The synchronous worker keeps the final arena between steps.
            # A late index gather can therefore overlap earlier projections
            # on the next forward. Replay with that arena instead of adding
            # it to a peak that already includes workspace allocations.
            if runtime.symbolic_workspace_initial_capacity_bytes is not None:
                capacities = tuple(row["worker.workspace"] for row in inputs["workspace_capacity_by_rank"])
                if capacities != runtime.symbolic_workspace_initial_capacity_bytes:
                    warm, repeated = indexed_profile(replace(runtime, symbolic_workspace_initial_capacity_bytes=capacities))
                    if repeated["workspace_capacity_by_rank"] != inputs["workspace_capacity_by_rank"]:
                        raise ValueError(f"{pool.name}: repeated V4.1 profile changed workspace capacity")
                    evidence["warm_peak_bytes_by_rank"] = tuple(peak for _, peak in warm)
                    storage = tuple((held, max(peak, warm_peak))
                        for (held, peak), (_, warm_peak) in zip(storage, warm, strict=True))
            profile_inputs["v41_indexed_prefill"] = evidence
            storage = tuple((retained, max(prior, peak))
                for (retained, prior), (_, peak) in zip(storage, scored, strict=True))
            # Persist the arena and the identity of each rank's actual peak.
            # The capacity sweep is independent of any request's token history.
            profile_inputs["workspace_capacity_by_rank"] = inputs["workspace_capacity_by_rank"]
            profile_inputs["peak_profile_by_rank"] = tuple(
                "capacity-v41-context" if peak > fresh else label
                for (_, peak), fresh, label in zip(storage, evidence["fresh_peak_bytes_by_rank"],
                    profile_inputs["peak_profile_by_rank"], strict=True))
            uncovered = (*uncovered, "other V4.1 request mixtures and index workspace histories")
    local_mla = (cfg.context_parallel_size == cfg.decode_context_parallel_size == cfg.data_parallel_size == 1
                 and not cfg.independent_expert_axis and runtime.mtp_draft_sampling_source is None)
    if local_mla:
        geometry = _mla_context_profile(profile, tokens=tokens, requests=requests, context=context,
                                        request_limit=mla_request_limit)
        if geometry is not None:
            queries, histories = geometry
            historical, inputs, _ = compiled_forward_storage(program, pool, runtime,
                tokens=tokens, max_requests=requests, max_model_len=context, hardware=hardware,
                prefill_lengths=queries, context_lengths=histories)
            if tuple(r for r, _ in historical) != tuple(r for r, _ in storage):
                raise ValueError(f"{pool.name}: history changed persistent worker storage")
            if has_fa3_mla_model_source(device, runtime.model_execution_version):
                equal_shares = runtime.model_execution_version == "vllm_0_27_1"
                # vLLM 0.30 Scheduler CUDA default before binding the HBM tier.
                page = 16 if equal_shares else 1
                if equal_shares and pool.kv_cache is not None:
                    page, = (tier.block_size_tokens for tier in pool.kv_cache.tiers if tier.name.lower() == "hbm")
                historical = _reserve_mla_length_vectors(historical, inputs, context, mla_request_limit,
                                                         alignment=page, equal_shares=equal_shares)
            profile_inputs["mla_context_profile"] = dict(inputs, request_length_limit=mla_request_limit,
                fresh_peak_bytes_by_rank=tuple(peak for _, peak in storage),
                context_peak_bytes_by_rank=tuple(peak for _, peak in historical))
            storage = tuple((retained, max(fresh, prior))
                for (retained, fresh), (_, prior) in zip(storage, historical, strict=True))
            uncovered = (*uncovered, "other MLA request mixtures and page packing")
    kimi = profile == "vllm_0_30_k2_6_int4_sync_explicit_allreduce"
    fa3 = kimi and has_fa3_mla_model_source(device, runtime.model_execution_version)
    if fa3 and not device.is_specification_projection and cfg.context_parallel_size == 1:
        # A decode group's packet can live through unpaged prefill. Apply
        # this bound before comparing with the paged sweep, which traces
        # the allocation itself.
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import fa3_mla_packet_upper_bound_bytes
        packet = fa3_mla_packet_upper_bound_bytes(min(requests, tokens))
        profile_inputs["fa3_mla_packet_upper_bound_bytes"] = packet
        storage = tuple((retained, peak + packet) for retained, peak in storage)
    if kimi and local_mla and not runtime.graph_execution.enabled:
        extension = _kimi_extension_profile(tokens=tokens, requests=requests, context=context,
            request_limit=mla_request_limit, fa3=fa3, prefill_slots=0 if geometry is None else len(geometry[0]))
        if extension is not None:
            queries, histories = extension
            extended, inputs, _ = compiled_forward_storage(program, pool, runtime,
                tokens=tokens, max_requests=requests, max_model_len=context, hardware=hardware,
                prefill_lengths=queries, context_lengths=histories, fa3_mla_pages=fa3)
            if tuple(r for r, _ in extended) != tuple(r for r, _ in storage):
                raise ValueError(f"{pool.name}: short extensions changed persistent worker storage")
            profile_inputs["kimi_extension_profile"] = dict(inputs, request_length_limit=mla_request_limit,
                activation_peak_bytes_by_rank=tuple(peak for _, peak in extended))
            storage = tuple((retained, max(prior, peak))
                for (retained, prior), (_, peak) in zip(storage, extended, strict=True))
    if kimi and physical_storage.uses_kimi_int4_marlin(model, cfg, device, runtime, launch_strategy):
        # SymbolicRoutedExperts only traces public operands. The two BF16
        # workspaces are retained across layers and steps. Bound the serial
        # FP32 scratch and alignment once on top of the public peak, even
        # when the peak occurs outside MoE or its output aliases workspace13.
        budget = physical_storage.marlin_workspace(model, tokens, model.hidden_size,
            model.moe_intermediate_size // cfg.expert_tensor_parallel_size,
            _workspace_compute_units(device, "Marlin expert"))
        profile_inputs["kimi_marlin_workspace_upper_bound"] = budget
        storage = tuple((held, peak + budget["marlin_upper_bound_bytes"]) for held, peak in storage)
    return StartupStorage(storage, profile, uncovered, profile_inputs)


def glm_worker_storage(model, parallelism, *, tokens, requests, context, layer_partition, depth):
    """Worker and constructor buffers coexist with the full indexer at startup."""
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import glm_replay_worker_storage
    held, peak = glm_replay_worker_storage(model, max_model_len=context, max_batched_tokens=tokens,
        max_requests=requests, indexer_max_logits_mb=512)
    return tuple((held + sum(glm_block_fp8_constructor_buffer_bytes(
        model, parallelism, logical_rank=rank, pipeline_layer_partition=layer_partition,
        max_batched_tokens=tokens, max_requests=requests, include_mtp=bool(depth),
        num_speculative_tokens=depth).values()), peak) for rank in range(parallelism.worker_count))


def glm_reference_storage(trace, model, pool, *, tokens, requests, context, layer_partition):
    cfg = pool.parallel_plan.config
    worker = glm_worker_storage(model, cfg, tokens=tokens, requests=requests, context=context,
                                layer_partition=layer_partition, depth=0)
    # The dummy indexer and forward are disjoint phases.
    storage = tuple((retained + held, max(startup, peak)) for (held, startup), (retained, peak)
                    in zip(worker, trace.by_rank, strict=True))
    inputs = dict(trace.inputs, weight_storage=trace.implementation.weight_profile)
    return replace(trace, by_rank=storage, inputs=inputs, uncovered=(*trace.uncovered,
        "native weight repacking and provider-private workspace", "startup beyond worker and full-indexer buffers"))


def v4_startup_storage(trace, model, pool, runtime, hardware, *, tokens, requests, context, layer_partition,
                       v41_storage):
    reference = trace.implementation.reference
    cfg = pool.parallel_plan.config
    tp = cfg.tensor_parallel_size
    storage, uncovered, profile_inputs = trace.by_rank, trace.uncovered, dict(trace.inputs)
    if reference:
        profile_inputs["weight_storage"] = trace.implementation.weight_profile
        uncovered = (*uncovered, "native weight repacking and provider-private workspace")
    if v41_storage is not None:
        v4_model_buffers = tuple(row["buffer_bytes"] + row["engram_table_bytes"] for row in v41_storage)
        profile_inputs.update(v41_storage_by_rank=v41_storage,
            engram_placement="device" if reference else "pinned_host_uva",
            engram_token_map_entries=model.vocab_size,
            engram_history_tokens_per_worker=requests * context)
        uncovered = (*uncovered, "native tokenizer extent beyond reference vocabulary")
        if cfg.data_parallel_size > 1:
            uncovered = (*uncovered, "idle V4.1 replicas are unsupported")
        if not reference:
            uncovered = (*uncovered, "host capacity for pinned Engram tables and request histories")
    else:
        v4_model_buffers = tuple(sum(dsv4_parallel_model_buffer_bytes(model, cfg, rank,
            max_batched_tokens=tokens, pipeline_layer_partition=layer_partition).values())
            for rank in range(cfg.worker_count))
    additional = 0
    if cfg.context_parallel_size > 1:
        budget = dsv4_context_workspace_bytes(model, cfg, max_batched_tokens=tokens,
            source_multiprocessors=_workspace_compute_units(hardware[pool.hardware_id], "Marlin expert"))
        profile_inputs["context_workspace_budget"] = budget
        additional = budget["activation_workspace_upper_bound_bytes"]
    storage = tuple((retained + buffers, peak + additional) for (retained, peak), buffers in zip(
        storage, v4_model_buffers, strict=True))
    # The synchronous startup program owns a whole TP group. Other
    # layouts retain their existing compiled-forward scope only.
    if (v41_storage is None and not reference and cfg.is_rank_local and cfg.pipeline_parallel_size == 1
            and not cfg.enable_expert_parallel and tp > 1):
        storage = _v4_tp_startup_storage(model, pool, runtime, hardware[pool.hardware_id],
            tokens=tokens, requests=requests, context=context, storage=storage, profile_inputs=profile_inputs)
        uncovered = tuple(item for item in uncovered if item != "startup_sampler")
    else:
        uncovered = (*uncovered, "no-metadata worker startup")
    return replace(trace, by_rank=storage, uncovered=uncovered, inputs=profile_inputs, model_buffers=v4_model_buffers)


def dense_startup_storage(model, pool, hardware_path, model_execution_version, *, tokens, requests):
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import symbolic_startup_activation_peak
    tp = pool.parallel_plan.config.tensor_parallel_size
    profile_inputs = None
    profiles = {"vllm_0_11_0": "cuda_eager_inplace_fa_no_metadata_pytorch_sort_fp32_noise",
                "vllm_0_30_0": "cuda_eager_inplace_fa_no_metadata_pytorch_sort_fp32_noise",
                "vllm_0_18_0": "vllm_ascend_0_18_no_metadata_head_only",
                "vllm_0_24_0": "vllm_metax_0_24_no_metadata_native_triton_fp32_noise_cold_cache"}
    profile = profiles[model_execution_version]
    units = (_workspace_compute_units(HWSpec(str(hardware_path)), "activation")
             if model_execution_version == "vllm_0_24_0" else None)
    report = symbolic_startup_activation_peak(model, ParallelConfig(tensor_parallel_size=tp),
        tokens=tokens, max_requests=requests, collective_configs=pool.collectives, num_compute_units=units,
        source_profile=profile, model_execution_version=model_execution_version)
    measurements = tuple(report["ranks"][str(rank)]["profile_storage_measurements"] for rank in range(tp))
    storage = tuple((m["after_profile_source_bytes"], m["nonretained_source_peak_bytes"])
                    for m in measurements)
    if model_execution_version == "vllm_0_30_0":
        # The startup trace owns persistent INT32 token IDs and INT64
        # positions. The live dense trace includes those same input
        # views in its transient peak, plus an INT32 row per request
        # for selecting logits. Move the views between ledger columns
        # so their backing is charged once, even at the batch limit.
        from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES
        inputs = tokens * (DTYPE_BYTES["int32"] + DTYPE_BYTES["int64"])
        indices = min(tokens, requests) * DTYPE_BYTES["int32"]
        for rank in range(tp):
            retained = report["ranks"][str(rank)]["persistent_source_objects"]
            views = [item["bytes"] for item in retained if item["allocation_id"].endswith(
                ("profile.input_ids", "profile.positions"))]
            if len(views) != 2 or sum(views) != inputs:
                raise ValueError("dense startup must retain the token and position buffers")
        storage = tuple((held - inputs, peak + inputs + indices) for held, peak in storage)
        profile_inputs = dict(worker_input_views_in_activation_bytes=inputs, logits_indices_bytes=indices)
    uncovered = report["uncovered"]
    return StartupStorage(storage, profile, uncovered, profile_inputs)


def glm_unbound_startup(model, projection_deltas, parallel, sharding):
    """Describe the physical input missing from the expert or projection trace."""
    if projection_deltas and not sharding:
        return f"explicit matrix shard at TP={parallel.tensor_parallel_size}"
    if parallel.enable_expert_parallel:
        ep = parallel.expert_parallel_size
        if not parallel.independent_expert_axis and model.num_experts % ep:
            return f"nonuniform CUTLASS expert ownership ({model.num_experts} experts across EP={ep})"
        if (not parallel.independent_expert_axis and parallel.data_parallel_size > 1
                and parallel.sequence_parallel_size not in (1, parallel.tensor_parallel_size)):
            return (f"partial MoE sequence dispatch SP={parallel.sequence_parallel_size}, "
                    f"TP={parallel.tensor_parallel_size}, EP={ep}")
    return None


@dataclass(frozen=True, slots=True)
class WorkerStartup:
    """Additional worker storage to combine with the original runtime reserves."""

    storage: StartupStorage
    activation_source: str
    framework_source: str
    report: dict | None = None
    replay_reason: str | None = None


def glm_storage_requirements(policy, *, model, parallelism, hardware, depth, expert_routing, kv_cache_dtype,
                             glm_loop, sharding, floor_only):
    """Resolve the known worker floor or the final two-point sweep for the bound implementation."""
    binding = policy.binding
    reason = glm_unbound_startup(model, policy.projection_weight_delta_by_rank, parallelism, sharding)
    if policy.implementation.reference:
        if not floor_only and (glm_loop is not None or reason is not None):
            raise NotImplementedError("GLM reference storage requires a fully specified ordinary target")
        if depth or binding.deployment != "colocated" or policy.replay_only or not policy.source_storage_by_rank:
            raise MissingPoolMemoryPolicy("GLM reference packing requires colocated target-only source storage")
        return None
    if not floor_only and reason is None:
        # The two startup probes build transient allocation, view and event
        # tables for every physical rank. Let them leave scope before the
        # next cyclic scan. The native allocator runs outside this window.
        from astermind.engine.compute.uni3sim.src.serving.execution import metadata_collection_scope
        with metadata_collection_scope():
            return glm_startup_storage(binding, pool_name=policy.pool_name,
                projection_deltas=policy.projection_weight_delta_by_rank, model=model, parallelism=parallelism,
                hardware=hardware, expert_routing=expert_routing, mtp_num_speculative_tokens=depth,
                kv_cache_dtype=kv_cache_dtype, glm_loop=glm_loop, sharding=sharding)
    if type(depth) is not int or depth < 0:
        raise ValueError("GLM storage requires an explicit nonnegative MTP depth")
    if policy.source_storage_by_rank:
        raise ValueError("GLM storage requires a base policy before applying known worker storage")
    if glm_loop is not None:
        raise NotImplementedError(f"{policy.pool_name}: {reason} lacks conditional loop buffer ownership")
    worker = glm_worker_storage(model, parallelism, context=binding.max_model_len,
        tokens=binding.max_batched_tokens, requests=binding.max_requests,
        layer_partition=binding.pipeline_layer_partition, depth=depth)
    scope = "Explicit replay only" if reason is not None else "Lower bound before full startup"
    source = (f"{scope}: base reserves, GLM constructor, vLLM 0.30 worker and simultaneous full-indexer buffers."
              + (f" Unbound startup peak for {reason}." if reason is not None else ""))
    floor = StartupStorage(tuple(worker), source, ("full startup peak",))
    return WorkerStartup(floor, source, source, replay_reason=reason)


def glm_startup_storage(binding, *, pool_name, projection_deltas, model, parallelism, hardware, expert_routing,
                        mtp_num_speculative_tokens, kv_cache_dtype, glm_loop, sharding):
    """Trace both ends of the batch range and remove all shared parameter and arena aliases."""
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import glm_startup_placement, symbolic_glm_startup_activation_peak
    if type(mtp_num_speculative_tokens) is not int or mtp_num_speculative_tokens < 0:
        raise ValueError("GLM FP8 capacity requires an explicit nonnegative MTP depth")
    include_mtp = mtp_num_speculative_tokens > 0
    preallocate, workspace_source = glm_workspace_startup(model, parallelism)
    if not hardware.supports_source_contract("vllm_0_30_sm90_block_fp8_storage") or not uses_block_fp8_startup(model):
        raise NotImplementedError(f"GLM block-FP8 postload needs SM90 storage, got {hardware.hardware_id}")
    if binding.hardware_id != hardware.hardware_id or binding.model_config_sha256 != model.config_sha256:
        raise ValueError(f"{pool_name}: GLM startup policy disagrees with the deployed model or hardware")
    if binding.expert_parallel_size != parallelism.expert_parallel_size:
        raise ValueError(f"policy EP={binding.expert_parallel_size} disagrees with expert group "
            f"size={parallelism.expert_parallel_size}")
    if (binding.deployment, binding.worker_role) not in (
            ("pd_disagg", "prefill"), ("pd_disagg", "decode"), ("colocated", "colocated")):
        raise NotImplementedError(f"GLM startup needs target and FFN in one pool, got {binding.worker_role}")
    if include_mtp and (model.mtp_architecture != "glm_moe_dsa_mtp" or model.num_mtp_layers != 1
            or not model.index_share_for_mtp_iteration):
        raise NotImplementedError("GLM FP8 MTP requires one appended layer with shared iteration indices")
    from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates
    pp = parallelism.pipeline_parallel_size
    ranges = (pipeline_layer_ranges_for_model(model, pp) if binding.pipeline_layer_partition is None
        else pipeline_layer_ranges(model.num_hidden_layers, pp, binding.pipeline_layer_partition))
    stages = tuple(rank_coordinates(parallelism, r).pipeline for r in range(parallelism.worker_count))
    moe_layers = tuple(sum(model.layer_uses_moe(i) for i in range(start, end))
        + int(include_mtp and end == model.num_hidden_layers and model.mtp_layer_uses_moe(0))
        for start, end in ranges)
    maximum_tokens = binding.max_batched_tokens
    independent = parallelism.independent_expert_axis and parallelism.enable_expert_parallel
    placement = glm_startup_placement(model, parallelism, hardware, pool_name,
        binding.pipeline_layer_partition, sharding)
    pool, compiled = placement
    if compiled is not None and projection_weight_deltas(model, pool, compiled.distributed) != projection_deltas:
        raise ValueError(f"{pool.name}: startup placement disagrees with the weight inventory")
    # The scratch geometry depends on the local expert count and TP,
    # not the DP replica or pipeline stage. Use the placed expert sets
    # to size each distinct workspace once, including empty shards.
    ranks = range(parallelism.worker_count)
    owners = tuple(len(compiled.pools[pool.name].ranks[pool.ranks[r]].expert_ids)
                   for r in ranks) if independent else (model.num_experts,) * len(ranks)
    workspace_by_rank_tokens = {}
    workspace_by_tokens = {}
    for tokens in dict.fromkeys((1, maximum_tokens)):
        per_count = {}
        for rank, count in enumerate(owners):
            if count not in per_count:
                per_count[count] = glm_block_fp8_moe_workspace_bytes(
                    model, parallelism, hardware_id=hardware.hardware_id, tokens=tokens, logical_rank=rank)
        workspace_by_rank_tokens[tokens] = tuple(per_count[count] for count in owners)
        workspace_by_tokens[tokens] = {
            "worker.shared_moe_workspace": max(row["worker.shared_moe_workspace"] for row in per_count.values())}
    common = dict(
        model=model, parallelism=parallelism, hardware=hardware, placement=placement,
        pool_name=pool_name, source_max_model_len=binding.max_model_len,
        source_profile="vllm_0_30_v32_fp8_sync_explicit_allreduce",
        indexer_max_logits_mb=512, expert_routing=expert_routing, pipeline_layer_partition=binding.pipeline_layer_partition)
    from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
    decoders = None
    if not _BYPASS_REUSE.get():
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import compile_glm_startup_frames, source_placement_scope
        with source_placement_scope(compiled):
            decoders = compile_glm_startup_frames(model, pool, mtp_num_speculative_tokens)
    common["decoders"] = decoders

    def initial_workspace(tokens):
        return tuple(0 if not preallocate or not moe_layers[stage] else
                     workspace_by_rank_tokens[tokens][rank]["worker.shared_moe_workspace"]
                     for rank, stage in enumerate(stages))

    large = symbolic_glm_startup_activation_peak(
        tokens=maximum_tokens, max_requests=binding.max_requests,
        workspace_initial_capacity_bytes=initial_workspace(maximum_tokens),
        include_mtp=include_mtp, num_speculative_tokens=mtp_num_speculative_tokens,
        **common)
    small = symbolic_glm_startup_activation_peak(
        tokens=1, max_requests=1,
        workspace_initial_capacity_bytes=initial_workspace(1),
        include_mtp=include_mtp, num_speculative_tokens=mtp_num_speculative_tokens,
        **common)
    large_nonretained = max(
        row["profile_storage_measurements"]["nonretained_source_peak_bytes"]
        for row in large["ranks"].values())
    small_nonretained = max(
        row["profile_storage_measurements"]["nonretained_source_peak_bytes"]
        for row in small["ranks"].values())
    shared_workspace_bytes = max(
        row["source_workspace_capacity_bytes"]["worker.workspace"]
        for prediction in (large, small) for row in prediction["ranks"].values())
    parameters = tuple(model.num_experts * 4 * moe_layers[stage] for stage in stages)

    def retained_without_owned(row, rank):
        source_parameters = sum(item["bytes"] for item in row["persistent_source_objects"]
            if item["allocation_id"].endswith(":mlp:route:correction-bias"))
        if source_parameters != parameters[rank]:
            raise RuntimeError(f"GLM rank {rank}: retained routing bias storage {source_parameters} disagrees "
                f"with post-load ownership {parameters[rank]}")
        after = row["profile_storage_measurements"]["after_profile_source_bytes"]
        workspace = row["source_workspace_capacity_bytes"]["worker.workspace"]
        if after < workspace + source_parameters:
            raise RuntimeError("GLM retained source is smaller than its owned workspace/parameters")
        return after - workspace - source_parameters

    framework_source = (
        "Base non-Torch scenario reserve plus maximum after-profile retained storage "
        "excluding the separately owned workspace and postload parameter objects, plus target sparse index groups")
    constructor_by_rank = {
        str(rank): glm_block_fp8_constructor_buffer_bytes(
            model, parallelism, max_batched_tokens=maximum_tokens,
            max_requests=binding.max_requests, logical_rank=rank,
            pipeline_layer_partition=binding.pipeline_layer_partition)
        for rank in range(parallelism.worker_count)
    }
    mtp_constructor_by_rank = None
    if include_mtp:
        framework_source = (
            "vLLM0.30 DeepseekV32MTP constructor state minus the top-k backing "
            f"the K{mtp_num_speculative_tokens} startup profile already persists (profile.mtp.topk); "
            f"physical/count/request group objects and K{mtp_num_speculative_tokens} workspace-row growth "
            "only; source projection, not observed residency")
        mtp_constructor_by_rank = {
            str(rank): glm_block_fp8_constructor_buffer_bytes(
                model, parallelism, max_batched_tokens=maximum_tokens,
                max_requests=binding.max_requests, logical_rank=rank,
                pipeline_layer_partition=binding.pipeline_layer_partition,
                include_mtp=True, num_speculative_tokens=mtp_num_speculative_tokens)
            for rank in range(parallelism.worker_count)
        }
    loop_residency = None
    if glm_loop is not None:
        glm_loop.validate_model(model)
        if include_mtp or binding.deployment != "colocated" or kv_cache_dtype != "bf16":
            raise NotImplementedError("conditional GLM loop capacity requires colocated BF16 KV and MTP off")
        loop_residency = glm_loop.additional_residency(model, max_requests=binding.max_requests,
            max_batched_tokens=maximum_tokens)
        framework_source = (
            "Conditional GLM loop retained BF16 window, chunk staging, retained first-pass indices and gate weights")
    storage = []
    rank_details = []
    for ordinal in range(parallelism.worker_count):
        rank = str(ordinal)
        source = large["ranks"][rank]["profile_storage_measurements"]
        small_source = small["ranks"][rank]["profile_storage_measurements"]
        constructor_bytes = sum(constructor_by_rank[rank].values())
        large_row, small_row = large["ranks"][rank], small["ranks"][rank]
        retained_excluding_owned = retained_without_owned(large_row, ordinal)
        small_retained = retained_without_owned(small_row, ordinal)
        retained = max(retained_excluding_owned, small_retained)
        workspace = max(row["source_workspace_capacity_bytes"]["worker.workspace"] for row in (large_row, small_row))
        temporary = max(source["nonretained_source_peak_bytes"], small_source["nonretained_source_peak_bytes"])
        # The no-metadata profile allocates the shared target top-k and
        # RoPE cache but never enters the sparse index groups. Account for
        # those constructor objects as well, regardless of worker buffer size.
        target = constructor_by_rank[rank]
        traced = {f"glm-startup:rank-{rank}:topk": target["model.topk_indices_buffer"],
                  f"glm-startup:rank-{rank}:rotary_cache": target["model.shared_rotary.cos_sin_cache"]}
        actual = {obj["allocation_id"]: obj["bytes"] for obj in large_row["persistent_source_objects"]
                  if obj["allocation_id"] in traced}
        if actual != traced or not traced.keys() <= set(source["after_profile_allocation_ids"]):
            raise RuntimeError(f"GLM rank {rank}: startup shared buffers disagree with constructor storage")
        index_bytes = sum(size for name, size in target.items() if name.startswith("model.index_groups."))
        if sum(traced.values()) + index_bytes != constructor_bytes:
            raise RuntimeError(f"GLM rank {rank}: unmatched constructor storage")
        retained += index_bytes
        delta = 0
        if include_mtp:
            # Only the final stage owns the drafter. All target index groups
            # use the enlarged speculative request-row bound.
            inventory = mtp_constructor_by_rank[rank]
            topk = inventory["draft.retained_constructor_topk_indices"] if stages[ordinal] == pp - 1 else 0
            startup_topk = tuple(item["bytes"] for item in large_row["persistent_source_objects"]
                if item["allocation_id"] == f"glm-startup:rank-{rank}:profile.mtp.topk")
            if startup_topk != ((topk,) if topk else ()):
                raise RuntimeError("GLM MTP constructor and startup top-k owner disagree")
            delta = sum(inventory.values()) - constructor_bytes - topk
            if delta < 0 or topk and not delta:
                raise RuntimeError("GLM FP8 MTP constructor projection lost its appended index group")
        storage.append((retained + delta + (sum(loop_residency.values()) if loop_residency else 0),
                        workspace + temporary))
        rank_details.append({
            "rank": ordinal,
            "constructor_buffer_bytes": constructor_bytes,
            "constructor_buffers": constructor_by_rank[rank],
            "index_group_constructor_bytes": index_bytes,
            "mtp_constructor_buffer_bytes": (
                sum(mtp_constructor_by_rank[rank].values())
                if mtp_constructor_by_rank is not None else 0),
            "source_retained_after_profile_bytes": source["after_profile_source_bytes"],
            "source_retained_excluding_owned_bytes": retained_excluding_owned,
            "source_retained_parameter_bytes": parameters[ordinal],
            "source_retained_budget_bytes": retained,
            "mtp_constructor_delta_bytes": delta,
            "small_m_retained_after_profile_bytes": small_source["after_profile_source_bytes"],
            "small_m_retained_excluding_owned_bytes": small_retained,
            "shared_workspace_bytes": workspace,
            "small_m_nonretained_bytes": small_source["nonretained_source_peak_bytes"],
            "large_m_nonretained_bytes": source["nonretained_source_peak_bytes"],
            "temporary_nonretained_budget_bytes": temporary,
            "activation_budget_bytes": workspace + temporary,
            "accounting": "weights + base + retained excluding owned + target index groups + shared workspace once + max(M1,Mmax) nonretained + other reserves"
                + (" + MTP weights/constructor" if include_mtp else ""),
        })
    activation_bytes = max(row[1] for row in storage)
    source_retained = max(row["source_retained_budget_bytes"] for row in rank_details)
    mtp_constructor_delta = max(row["mtp_constructor_delta_bytes"] for row in rank_details)
    report = {
        "source": "glm_block_fp8_small_large_startup_to_native_kv",
        "scope": f"analytical normal HBM budget; not measured {hardware.hardware_id.removeprefix('nvidia_').upper()} runtime acceptance",
        "normal_capacity_accepted": False,
        "mtp_num_speculative_tokens": mtp_num_speculative_tokens,
        "mtp_decode_only": include_mtp and binding.worker_role == "decode",
        "mtp_worker_role": binding.worker_role if include_mtp else None,
        "workspace_requests_by_tokens": {str(tokens): entries for tokens, entries in workspace_by_tokens.items()},
        **({"workspace_requests_by_rank_and_tokens": {
            str(tokens): list(by_rank)
            for tokens, by_rank in workspace_by_rank_tokens.items()}} if independent else {}),
        "shared_workspace_bytes_per_rank": shared_workspace_bytes,
        "source_retained_excluding_owned_bytes_per_rank": source_retained,
        "source_retained_parameter_bytes_per_rank": max(parameters),
        "constructor_buffers_by_rank": constructor_by_rank,
        "mtp_constructor_buffers_by_rank": mtp_constructor_by_rank,
        "mtp_constructor_delta_bytes_per_rank": mtp_constructor_delta,
        "small_m_prediction": small,
        "large_m_prediction": large,
        "activation_budget_bytes_per_rank": activation_bytes,
        **({"conditional_glm_loop_bytes_per_rank": loop_residency} if loop_residency is not None else {}),
        "small_m_nonretained_bytes_per_rank": small_nonretained,
        "large_m_nonretained_bytes_per_rank": large_nonretained,
        "rank_budgets": rank_details,
        "uncovered": (
            "actual provider selection and CUDA library scratch are not observed",
            "external communication/allocator/fragmentation reserves remain scenario inputs",
            "uniform HBM budget uses the minimum physical rank headroom",
            *(("PCP replicas are projected from CP1 native cache receipts. vLLM 0.30 GPU PCP requires PP1.",)
                if parallelism.context_parallel_size > 1 else ()),
            *(("MTP drafter runtime state beyond the source startup program and draft index cache",)
                if include_mtp else ()),
        ),
    }
    declaration = StartupStorage(tuple(storage), report["source"], report["uncovered"])
    return WorkerStartup(declaration, workspace_source, framework_source, report=report)


def symbolic_startup_storage(binding, *, pool_name, graph_bytes, framework_bytes, model: ModelConfig,
        parallelism: ParallelConfig, hardware: HWSpec, source_profile: str, framework_source_epoch=None,
        source_use_deep_gemm=None, workspace_initial_capacity_bytes=None, indexer_max_logits_mb=None, expert_routing=None,
        collective_configs=(), mtp_num_speculative_tokens=0, model_execution_version="vllm_0_30_0",
        source_lifetime_policy=None, source_compilation_options=None):
    """Validate the explicit source against the bound worker before tracing it."""
    if model_execution_version not in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_30_0"):
        raise NotImplementedError("startup policy requires its version-bound source")
    flashinfer011 = source_profile == "cuda_eager_inplace_fa_no_metadata_flashinfer_0_4_1_top_k_first"
    ascend018 = source_profile == "vllm_ascend_0_18_no_metadata_head_only"
    metax024 = source_profile == "vllm_metax_0_24_no_metadata_native_triton_fp32_noise_cold_cache"
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import (
        symbolic_startup_activation_peak, symbolic_v4_startup_activation_peak, symbolic_glm_startup_activation_peak,
    )
    if not isinstance(model, ModelConfig):
        raise TypeError("symbolic activation projection requires normalized policy and model")
    if model_execution_version != "vllm_0_30_0" and model.model_type not in ("qwen3", "llama"):
        raise NotImplementedError("startup0.11 source is limited to ordinary dense models")
    if not isinstance(parallelism, ParallelConfig) or not isinstance(hardware, HWSpec):
        raise TypeError("symbolic activation projection requires normalized parallelism and hardware")
    if flashinfer011 and (model_execution_version != "vllm_0_11_0" or hardware.hardware_id != "nvidia_a800"):
        raise NotImplementedError("FlashInfer0.4.1 startup policy requires explicit A8000.11 source")
    if metax024:
        if (model_execution_version != "vllm_0_24_0" or hardware.hardware_id != "metax_c500"
                or parallelism.tensor_parallel_size != 1 or parallelism.pipeline_parallel_size != 1
                or parallelism.enable_expert_parallel):
            raise NotImplementedError("MetaX startup policy requires explicit C5000.24 BF16 dense TP1 source")
    elif model_execution_version == "vllm_0_24_0":
        raise ValueError("MetaX0.24 startup cannot borrow another version's sampler profile")
    if ascend018:
        if (model_execution_version != "vllm_0_18_0" or hardware.hardware_id != "ascend_910b"
                or model.model_type != "qwen3" or model.compute_dtype != model.weight_dtype or model.compute_dtype != "bf16"
                or parallelism.tensor_parallel_size != 1 or parallelism.pipeline_parallel_size != 1
                or parallelism.enable_expert_parallel):
            raise NotImplementedError("Ascend startup policy requires explicit Qwen3 BF16 TP1 Ascend0.18 source")
    elif model_execution_version == "vllm_0_18_0" or source_lifetime_policy is not None or source_compilation_options is not None:
        raise ValueError("source lifetime/compilation options require the explicit Ascend0.18 startup source")
    if type(mtp_num_speculative_tokens) is not int or mtp_num_speculative_tokens not in (0, 2):
        raise ValueError("startup source requires explicit zero or two speculative tokens")
    glm_source = source_profile in ("vllm_0_30_v32_bf16_sync_explicit_allreduce",
        "vllm_0_30_v32_fp8_sync_explicit_allreduce")
    if not glm_source and mtp_num_speculative_tokens:
        raise ValueError("startup speculative passes require the GLM source")
    sm90_storage = (source_profile == "vllm_0_30_v32_fp8_sync_explicit_allreduce"
        and hardware.supports_source_contract("vllm_0_30_sm90_block_fp8_storage")
        or source_profile == "vllm_0_30_v4_sync_no_metadata_pytorch_sort_fp32_noise"
        and hardware.supports_source_contract("vllm_0_30_sm90_deepgemm_marlin_storage"))
    if ((hardware.hardware_id not in ("nvidia_a800", "nvidia_h200") and not (ascend018 or metax024 or sm90_storage))
            or binding.hardware_id != hardware.hardware_id
            or binding.model_config_sha256 != model.config_sha256
            or (binding.tensor_parallel_size, binding.pipeline_parallel_size, binding.expert_parallel_size)
            != (parallelism.tensor_parallel_size, parallelism.pipeline_parallel_size, parallelism.expert_parallel_size)
            or binding.deployment != "colocated" or binding.worker_role != "colocated"
            or model.config_extraction_path != "$"):
        raise ValueError("symbolic activation policy binding disagrees with the supported source")
    # The explicit0.11 worker profiles before capture. Its eager source
    # storage can coexist with an independently supplied graph reserve;
    # inheriting that reserve does not derive capture or warmup memory.
    if graph_bytes != 0 and not (flashinfer011 or ascend018 or metax024):
        raise NotImplementedError("eager source activation cannot inherit a nonzero CUDA graph reserve")
    if glm_source:
        if collective_configs or source_use_deep_gemm is not None:
            raise ValueError("GLM startup owns its collective declaration and does not consume V4 branches")
        if framework_source_epoch not in ("before_profile", "after_profile"):
            raise ValueError("GLM policy requires an explicit framework source epoch; no complete runtime policy is inferred")
        if any(value is None for value in (workspace_initial_capacity_bytes, indexer_max_logits_mb, expert_routing)):
            raise ValueError("GLM policy requires explicit workspace history, logits MiB and routing")
        prediction = symbolic_glm_startup_activation_peak(model, parallelism, hardware=hardware,
            pool_name=pool_name, tokens=binding.max_batched_tokens, max_requests=binding.max_requests,
            source_max_model_len=binding.max_model_len, source_profile=source_profile,
            workspace_initial_capacity_bytes=workspace_initial_capacity_bytes,
            indexer_max_logits_mb=indexer_max_logits_mb, expert_routing=expert_routing,
            pipeline_layer_partition=binding.pipeline_layer_partition,
            include_mtp=mtp_num_speculative_tokens > 0, num_speculative_tokens=mtp_num_speculative_tokens)
        return prediction, framework_source_epoch
    if source_profile == "vllm_0_30_v4_sync_no_metadata_pytorch_sort_fp32_noise":
        if collective_configs:
            raise ValueError("V4 startup source owns its separate collective storage declaration")
        if not sm90_storage:
            raise NotImplementedError("V4 startup storage source requires its explicit SM90 branch")
        if framework_source_epoch not in ("before_profile", "after_profile"):
            raise ValueError("V4 policy requires an explicit framework source epoch; no complete runtime policy is inferred")
        if any(value is None for value in (source_use_deep_gemm, workspace_initial_capacity_bytes,
                indexer_max_logits_mb, expert_routing)):
            raise ValueError("V4 policy requires explicit source branch, workspace history, logits MiB and routing")
        known_buffers = sum(dsv4_model_buffer_bytes(model, parallelism, max_batched_tokens=binding.max_batched_tokens).values())
        if framework_bytes < known_buffers:
            raise ValueError("V4 framework reserve is below source-defined persistent model buffers")
        prediction = symbolic_v4_startup_activation_peak(model, parallelism, hardware=hardware, pool_name=pool_name,
            tokens=binding.max_batched_tokens, max_requests=binding.max_requests, source_max_model_len=binding.max_model_len,
            source_profile=source_profile, source_use_deep_gemm=source_use_deep_gemm,
            workspace_initial_capacity_bytes=workspace_initial_capacity_bytes, indexer_max_logits_mb=indexer_max_logits_mb,
            expert_routing=expert_routing)
        return prediction, framework_source_epoch
    if model.num_mtp_layers or any(value is not None for value in (source_use_deep_gemm,
            workspace_initial_capacity_bytes, indexer_max_logits_mb, expert_routing)):
        raise ValueError("dense activation source does not consume V4 inputs or MTP")
    fp16_sort_source = (model.model_type == "qwen3" and model.compute_dtype == model.weight_dtype == "fp16"
        and source_profile == "cuda_eager_inplace_fa_no_metadata_pytorch_sort_fp32_noise")
    if (model.model_type not in ("qwen3", "llama") or model.num_experts
            or not (model.compute_dtype == model.weight_dtype == "bf16" or fp16_sort_source)):
        raise NotImplementedError("dense activation source requires unquantized BF16 Qwen3/Llama or explicit FP16 Qwen3 sort")
    if framework_source_epoch not in (None, "after_profile"):
        raise ValueError("dense activation source requires the existing after_profile framework contract")
    if source_profile == "cuda_eager_inplace_fa_no_metadata_pytorch_sort_fp32_noise" or flashinfer011 or ascend018:
        units = None
    elif source_profile == "cuda_eager_inplace_fa_no_metadata_native_triton_fp32_noise_cold_cache" or metax024:
        units = _workspace_compute_units(hardware, "activation")
    else:
        raise NotImplementedError("analytical activation needs an explicit supported source profile")
    prediction = symbolic_startup_activation_peak(model, parallelism,
        tokens=binding.max_batched_tokens, max_requests=binding.max_requests,
        source_profile=source_profile, num_compute_units=units, collective_configs=collective_configs,
        model_execution_version=model_execution_version,
        source_lifetime_policy=source_lifetime_policy, source_compilation_options=source_compilation_options)
    if flashinfer011 or ascend018 or metax024:
        prediction["profile_budget_scope"] = {
            "activation_source": "explicit_segment_profile_only" if source_lifetime_policy is not None else "eager_profile_only",
            "source_lifetime_policy": source_lifetime_policy,
            "source_compilation_options": source_compilation_options,
            "framework_source_epoch": "after_profile",
            "source_resident_storage_required_in_framework": True,
            "native_profile_budget_equivalence": False,
            "inherited_cuda_graph_reserve_bytes": graph_bytes,
            "cuda_graph_reserve_derived": False,
            "capture_and_warmup_memory_predicted": False,
        }
    if metax024:
        prediction["sampling_source_conditions"] = {"platform": "metax_out_of_tree", "HAS_TRITON": True,
            "logprobs_mode": "raw_logprobs", "use_fp64_gumbel": False, "sampler_calls": 2,
            "filter": "PyTorch_inplace_sort_below8_rows_otherwise0.24_Triton_no_split_workspace",
            "initial_cache": "cold", "actual_runtime_branch_observed": False}
    return prediction, "after_profile"


def _compiled_storage(model, pool, implementation, *, program, runtime, hardware, launch_strategy,
                      model_execution_version, layer_partition, inventory, limits, mla_request_limit):
    """The caller trace and a separately owned workspace have different lifetimes."""
    if (program is None or runtime is None or hardware is None or program.model is not model
            or program.pools[pool.name].pool is not pool or runtime.model_execution_version != model_execution_version):
        raise ValueError(f"{pool.name}: capacity requires the deployed source program")
    if implementation.workspace is not None:
        return hybrid_startup_storage(model, pool, program, runtime, hardware, launch_strategy,
                                      implementation=implementation, mla_request_limit=mla_request_limit, **limits)
    trace = compiled_startup_storage(model, pool, program, runtime, hardware, launch_strategy, **limits,
                                     mla_request_limit=mla_request_limit)
    trace = replace(trace, implementation=implementation)
    if uses_block_fp8_startup(model):
        return glm_reference_storage(trace, model, pool, layer_partition=layer_partition, **limits)
    if model.attention_layout == "dsv4_sparse_mla":
        return v4_startup_storage(trace, model, pool, runtime, hardware, layer_partition=layer_partition,
                                  v41_storage=inventory, **limits)
    return trace


def resolve_source_storage(model, pool, *, deployment, scheduler, hardware_path, model_execution_version,
                           program, runtime_for_pool, hardware, launch_strategy, validate_floors, replay_only=False,
                           mla_request_limit=None):
    """Bind a provider first, then trace only the allocations that it does not already own.

    The compiled program is requested lazily. A lower bound that already fails
    HBM admission must not require tracing a complete worker.
    """
    cfg = pool.parallel_plan.config
    partition = pool_layer_partition(model, pool)
    if model.attention_layout == "dsv4_sparse_mla" and cfg.pipeline_parallel_size > 1:
        partition = tuple(end - start for start, end in pipeline_layer_ranges_for_plan(
            pool.parallel_plan, num_layers=model.num_hidden_layers))
    implementation = resolve_startup_implementation(model, pool, hardware, deployment=deployment,
        scheduler=scheduler, model_execution_version=model_execution_version, launch_strategy=launch_strategy,
        replay_only=replay_only, layer_partition=partition)
    if replay_only:
        return StartupStorage(None, "explicit_replay_without_startup_measurement",
            ("normal startup and runtime reserves", "provider workspace", "allocator reservation"),
            implementation=implementation, layer_partition=partition)
    if uses_block_fp8_startup(model) and not implementation.reference:
        # Both batch endpoints must use the final intersected scheduler limits.
        return StartupStorage(None, "glm_block_fp8_small_large_startup_to_native_kv",
            ("external framework storage", "communication", "allocator reservation", "fragmentation"),
            implementation=implementation, layer_partition=partition)
    context, tokens, requests = (scheduler[k] for k in ("max_model_len", "max_batched_tokens", "max_requests"))
    if not model.num_experts and cfg.pipeline_parallel_size == 1 and cfg.is_rank_local:
        trace = dense_startup_storage(model, pool, hardware_path, model_execution_version,
                                      tokens=tokens, requests=requests)
        return replace(trace, implementation=implementation, layer_partition=partition)
    if program is None or hardware is None:
        raise MissingPoolMemoryPolicy(f"{pool.name}: missing compiled deployment for source storage")
    device = hardware[pool.hardware_id]
    inventory = None
    if model.v41_semantics is not None:
        inventory = v41_rank_storage(model, pool, device, max_batched_tokens=tokens,
                                    max_model_len=context, max_requests=requests)
    floors = ()
    if implementation.workspace is not None and cfg.context_parallel_size > 1:
        floors = routed_weight_floors(model, pool, program.distributed)
    validate_floors(model, pool, device, deployment=deployment, distributed=program.distributed,
        scheduler=scheduler, inventory=inventory, routed_floors=floors, workspace=implementation.workspace)
    trace = _compiled_storage(model, pool, implementation, program=program, runtime=runtime_for_pool(),
        hardware=hardware, launch_strategy=launch_strategy, model_execution_version=model_execution_version,
        layer_partition=partition, inventory=inventory, limits=dict(tokens=tokens, requests=requests, context=context),
        mla_request_limit=mla_request_limit)
    return replace(trace, layer_partition=partition)


def bind_configured_storage(policy, model, parallelism, hardware):
    """Resolve only the physical resources missing from a configured reserve envelope."""
    if policy.implementation is not None:
        return policy
    b = policy.binding
    implementation = physical_storage.resolve_physical_storage(model, parallelism, hardware, max_model_len=b.max_model_len,
        max_batched_tokens=b.max_batched_tokens, max_requests=b.max_requests,
        pipeline_layer_partition=b.pipeline_layer_partition)
    return replace(policy, implementation=implementation)
