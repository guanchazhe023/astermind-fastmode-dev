"""vLLM0.30 MLA context/data rows on the existing virtual tensor owners."""

from dataclasses import dataclass
from itertools import islice
from math import prod

from astermind.engine.compute.uni3sim.src.serving.parallelism.cp import context_query_intervals


@dataclass(frozen=True)
class PCPQueryChunk:
    request_id: str
    phase: str
    query_offset: int
    rows: int
    local_start: int
    original_row_start: int
    computed_tokens: int
    cache_base: int
    context_tokens: int

    def __post_init__(self):
        if not isinstance(self.request_id, str) or not self.request_id or self.phase not in ("prefill", "decode"):
            raise ValueError("PCP chunks require an original request identity and phase")
        values = (self.query_offset, self.rows, self.local_start, self.original_row_start,
            self.computed_tokens, self.cache_base, self.context_tokens)
        if any(type(value) is not int or value < 0 for value in values) or not self.rows:
            raise ValueError("PCP chunk extents must be nonnegative integers with positive query rows")
        if self.computed_tokens + self.query_offset + self.rows > self.context_tokens:
            raise ValueError("PCP chunk causal positions must fit its original request context")

    @property
    def absolute_start(self):
        return self.computed_tokens + self.query_offset


@dataclass(frozen=True)
class PCPModelRows:
    """One original batch; chunks refer to its original requests and arena."""
    chunks_by_rank: tuple[tuple[PCPQueryChunk, ...], ...]
    input_ids_by_rank: tuple[tuple[int, ...] | None, ...]
    positions_by_rank: tuple[tuple[int, ...], ...]
    slots_by_rank: tuple[tuple[int, ...], ...]
    is_padding_by_rank: tuple[tuple[bool, ...], ...]
    hidden_restore_indices: tuple[int, ...]
    physical_rows: int
    cache_capacity_tokens: int

    @property
    def real_rows_by_rank(self):
        return tuple(sum(chunk.rows for chunk in chunks) for chunks in self.chunks_by_rank)


def pcp_model_rows(step, input_ids, context_parallel_size, *, hybrid_verification=False):
    if input_ids is None:
        raise ValueError("PCP source rows require the complete nonempty original token batch")
    return context_model_rows(step, input_ids, context_parallel_size, hybrid_verification=hybrid_verification)


def context_model_rows(step, input_ids, context_parallel_size, *, graph_shape=None, hybrid_verification=False):
    """PCPManager._iter_rank_chunks with DCP=1, including short prefills.

    With PCP, prefill takes chunks c and2*C-1-c from2*C ceil-sized chunks. Decode
    is replicated. IDs/positions are padded with0 to the actual maximum M;
    PAD_SLOT=-1 cannot become a real cache update or request.
    CP1 is the ordinary unsharded request batch, used by the shared DP path.
    """
    cp = context_parallel_size
    from astermind.engine.compute.uni3sim.src.serving.schedule.schedule_step import ScheduleStep
    if not isinstance(step, ScheduleStep):
        raise TypeError("PCP source rows require a canonical ScheduleStep")
    if type(cp) is not int or cp < 1:
        raise ValueError("MLA source rows require a positive context group size")
    if (not step.requests or input_ids is not None and (not isinstance(input_ids, tuple)
            or len(input_ids) != step.token_count or any(type(token) is not int or token < 0 for token in input_ids))):
        raise ValueError("PCP source rows require the complete nonempty original token batch")
    requests = []
    offset = capacity = 0
    for request in step.requests:
        if (request.phase not in ("decode", "prefill") or request.scheduled_tokens < 1
                or hybrid_verification and (cp != 1 or graph_shape is not None)
                or (request.phase == "decode" and request.scheduled_tokens != 1 + request.mtp_verified_tokens)
                or not hybrid_verification and (request.mtp_proposed_tokens or request.mtp_proposer_tokens or request.mtp_verified_tokens)):
            raise ValueError("PCP source requires ordinary nonempty prefill/decode requests")
        requests.append((request, offset, capacity))
        offset += request.scheduled_tokens
        capacity += request.computed_tokens + request.scheduled_tokens
    chunks_by_rank, ids_by_rank, positions_by_rank, slots_by_rank = [], [], [], []
    global_rows = [None] * step.token_count
    for rank in range(cp):
        chunks, ids, positions, slots = [], [], [], []
        for request, original, base in requests:
            count = request.scheduled_tokens
            for start, end in context_query_intervals(count, request.phase, cp, rank):
                rows = end - start
                local = len(positions)
                chunks.append(PCPQueryChunk(request.request_id, request.phase, start, rows, local,
                    original + start, request.computed_tokens, base, request.computed_tokens + count))
                if input_ids is not None:
                    ids.extend(input_ids[original + start:original + start + rows])
                positions.extend(range(request.computed_tokens + start, request.computed_tokens + start + rows))
                slots.extend(range(base + request.computed_tokens + start, base + request.computed_tokens + start + rows))
                # Decode rows have multiple real copies. Only the canonical
                # CP0 copy belongs to global logits/hidden restore order.
                for row in range(rows):
                    global_row = original + start + row
                    if request.phase == "prefill" or rank == 0:
                        if global_rows[global_row] is not None:
                            raise ValueError("PCP query chunks overlap an original prefill row")
                        global_rows[global_row] = (rank, local + row)
        chunks_by_rank.append(tuple(chunks))
        ids_by_rank.append(tuple(ids))
        positions_by_rank.append(tuple(positions))
        slots_by_rank.append(tuple(slots))
    maximum = max(map(len, positions_by_rank))
    if not maximum or any(row is None for row in global_rows):
        raise ValueError("PCP chunks must cover every original global row exactly once before replica selection")
    if graph_shape is not None:
        if graph_shape.logical_tokens != maximum:
            raise ValueError("PCP graph dispatch must use the largest real rank-local batch")
        maximum = graph_shape.model_input_tokens
    padding = tuple((False,) * len(ids) + (True,) * (maximum - len(ids)) for ids in positions_by_rank)
    return PCPModelRows(tuple(chunks_by_rank),
        tuple(None if input_ids is None else ids + (0,) * (maximum - len(ids)) for ids in ids_by_rank),
        tuple(values + (0,) * (maximum - len(values)) for values in positions_by_rank),
        tuple(values + (-1,) * (maximum - len(values)) for values in slots_by_rank),
        padding, tuple(rank * maximum + local for rank, local in global_rows), maximum, capacity)


class GLMPCPContext:
    """One rank's existing context group and original batch row projection."""
    def __init__(self, rows, rank, group, collective, *, dispatch=None, combine=None,
            tensor_group=None, tensor_collective=None, data_group=None,
            data_parallel_rank=0, physical_rows_by_data_rank=None,
            sequence_parallel=False, expert_group=None, analytical_global_expert_parallel=False,
            moe_sequence_parallel=None, dummy_run=False, request_rows_by_data_rank=None,
            cuda_v1_graph_mode=None, tensor_scatter=None):
        from .traced_forward import ForwardCollectiveGroup
        if group is not None and not isinstance(group, ForwardCollectiveGroup):
            raise TypeError("GLM context group must be the actual source collective group")
        cp = 1 if group is None else len(group.traces)
        if type(dummy_run) is not bool or dummy_run and rows is not None:
            raise ValueError("GLM dummy context cannot have request/cache coordinates")
        self.dummy_run = dummy_run
        if cuda_v1_graph_mode is not None and (cp != 1 or data_group is None
                or cuda_v1_graph_mode not in ("NONE", "PIECEWISE", "FULL")
                or sequence_parallel and (tensor_scatter is None or tensor_scatter.operation != "reduce_scatterv")
                or not sequence_parallel and tensor_scatter is not None):
            raise ValueError("GLM CUDA DP graph mode requires the data group and a TP scatter only with SP")
        self.cuda_v1_graph_mode = cuda_v1_graph_mode
        self.tensor_scatter = combine if tensor_scatter is None else tensor_scatter
        if ((group is not None and not isinstance(group, ForwardCollectiveGroup)) or type(rank) is not int
                or not 0 <= rank < cp or (collective is not None and collective.operation != "all_gather")
                or (group is not None and collective is None)
                or (rows is not None and (not isinstance(rows, PCPModelRows)
                    or cp != len(rows.chunks_by_rank)))):
            raise ValueError("GLM PCP context requires its complete row layout and actual ordered context group")
        if physical_rows_by_data_rank is None:
            if rows is None or data_group is not None or data_parallel_rank != 0:
                raise ValueError("empty or distributed PCP rows require an explicit complete DP row declaration")
            physical_rows_by_data_rank = (rows.physical_rows,)
        if (not isinstance(physical_rows_by_data_rank, tuple) or not physical_rows_by_data_rank
                or any(type(value) is not int or value < 0 for value in physical_rows_by_data_rank)
                or not sum(physical_rows_by_data_rank) or type(data_parallel_rank) is not int
                or not 0 <= data_parallel_rank < len(physical_rows_by_data_rank)
                or (physical_rows_by_data_rank[data_parallel_rank] < 1 if dummy_run else
                    (physical_rows_by_data_rank[data_parallel_rank] != (0 if rows is None else rows.physical_rows)
                        if cuda_v1_graph_mode is None else
                        rows is None or physical_rows_by_data_rank[data_parallel_rank] < rows.physical_rows))
                or (len(physical_rows_by_data_rank) > 1 and (not isinstance(data_group, ForwardCollectiveGroup)
                    or len(data_group.traces) != len(physical_rows_by_data_rank)))):
            raise ValueError("GLM PCP DP context requires actual rank rows including explicit idle replicas")
        self.rows, self.rank, self.group, self.collective = rows, rank, group, collective
        self.dispatch, self.combine = dispatch, combine
        self.tensor_group, self.tensor_collective = tensor_group, tensor_collective
        self.data_group, self.data_parallel_rank = data_group, data_parallel_rank
        self.physical_rows_by_data_rank = physical_rows_by_data_rank
        self.request_rows_by_data_rank = physical_rows_by_data_rank if request_rows_by_data_rank is None else request_rows_by_data_rank
        if (type(self.request_rows_by_data_rank) is not tuple or len(self.request_rows_by_data_rank) != len(physical_rows_by_data_rank)
                or any(type(real) is not int or real < 0 or real > work
                    or cuda_v1_graph_mode is None and real != work and (real != 0 or work < 1)
                    for real, work in zip(self.request_rows_by_data_rank, physical_rows_by_data_rank, strict=True))
                or dummy_run and self.request_rows_by_data_rank[data_parallel_rank] != 0
                or dummy_run and cp > 1 and (any(self.request_rows_by_data_rank)
                    or len(set(physical_rows_by_data_rank)) != 1)):
            raise ValueError("GLM dummy/request geometry must distinguish actual rows from one-row dummy work")
        if group is None and (data_group is None or len(physical_rows_by_data_rank) < 2):
            raise ValueError("CP1 distributed context requires its actual nontrivial data group")
        if type(sequence_parallel) is not bool or type(analytical_global_expert_parallel) is not bool:
            raise TypeError("GLM PCP sequence-parallel source must be explicit boolean")
        self.sequence_parallel, self.expert_group = sequence_parallel, expert_group
        self.moe_sequence_parallel = sequence_parallel if moe_sequence_parallel is None else moe_sequence_parallel
        if type(self.moe_sequence_parallel) is not bool or sequence_parallel and not self.moe_sequence_parallel:
            raise ValueError("GLM model SP requires MoE SP; each source flag must be boolean")
        self.analytical_global_expert_parallel = analytical_global_expert_parallel
        tp = 1 if tensor_group is None else len(tensor_group.traces)
        physical_rank = group.participants[rank] if group is not None else data_group.participants[data_parallel_rank]
        self.tensor_rank = 0 if tensor_group is None else tensor_group.participants.index(physical_rank)
        self.tensor_slices = {}
        self.expert_rank = (data_parallel_rank * cp + rank) * tp + self.tensor_rank
        if expert_group is not None and (not isinstance(expert_group, ForwardCollectiveGroup)
                or len(expert_group.traces) != tp * cp * len(physical_rows_by_data_rank)
                or expert_group.participants[self.expert_rank] != physical_rank):
            raise ValueError("GLM distributed experts require their complete ordered physical group")
        if self.moe_sequence_parallel and (tp < 2 or len(physical_rows_by_data_rank) < 2
                or not isinstance(expert_group, ForwardCollectiveGroup)
                or len(expert_group.traces) != tp * cp * len(physical_rows_by_data_rank)
                or expert_group.participants[self.expert_rank] != physical_rank):
            raise ValueError("GLM PCP SP requires its complete ordered TP*PCP*DP expert group")
        if analytical_global_expert_parallel and (sequence_parallel or tp != 1 or cp == 1
                or len(physical_rows_by_data_rank) < 2 or not isinstance(expert_group, ForwardCollectiveGroup)
                or len(expert_group.traces) != cp * len(physical_rows_by_data_rank)
                or expert_group.participants[self.expert_rank] != physical_rank):
            raise ValueError("GLM PCP analytical EP projection requires its actual TP1 PCP*DP expert group")

    @property
    def physical_rows(self):
        return self.physical_rows_by_data_rank[self.data_parallel_rank]

    @property
    def tensor_parallel_size(self):
        return 1 if self.tensor_group is None else len(self.tensor_group.traces)

    @property
    def context_parallel_size(self):
        return 1 if self.group is None else len(self.group.traces)

    @property
    def shard_rows(self):
        return -(-self.physical_rows // self.tensor_parallel_size) if self.sequence_parallel else self.physical_rows

    @property
    def moe_shard_rows(self):
        return -(-self.physical_rows // self.tensor_parallel_size) if self.moe_sequence_parallel else self.physical_rows

    @property
    def expert_rows_by_rank(self):
        tp, cp = self.tensor_parallel_size, self.context_parallel_size
        return tuple((-(-rows // tp) if self.moe_sequence_parallel else rows)
            for rows in self.physical_rows_by_data_rank for _ in range(cp * tp))

    def _pad_hidden(self, trace, hidden, *, pool, name, for_moe=False):
        from .traced_operators import SymbolicCopy, SymbolicFillZero
        target = (self.moe_shard_rows if for_moe else self.shard_rows) * self.tensor_parallel_size
        if (not (self.moe_sequence_parallel if for_moe else self.sequence_parallel)
                or hidden.shape[0] != self.physical_rows or hidden.dtype != "bf16"):
            raise ValueError("GLM SP padding requires the actual full PCP hidden rows")
        if target == hidden.shape[0]:
            return hidden
        padded = trace.tensor(trace.unique_name(name + ":padded"), (target, hidden.shape[1]), "bf16")
        if self.cuda_v1_graph_mode is not None:
            # sp_shard / sp_reduce_scatter invoke constant_pad_nd after the
            # hidden producer. The fill orders the copy but reads no hidden bytes.
            initialized = SymbolicFillZero(trace, name + ":pad-zero", pool)(
                padded, torch213_fill=True, controls=(hidden,))
            SymbolicCopy(trace, name + ":copy", pool)(
                hidden, initialized.narrow(0, 0, hidden.shape[0]), torch213_copy=True)
        else:
            SymbolicCopy(trace, name + ":copy", pool)(hidden, padded.narrow(0, 0, hidden.shape[0]))
            SymbolicFillZero(trace, name + ":pad-zero", pool)(padded.narrow(0, hidden.shape[0], target - hidden.shape[0]))
        return padded

    def _tensor_slice(self, padded, rows):
        shard = padded.narrow(0, self.tensor_rank * rows, rows)
        # Only the narrow is rank-relative. Other views of this allocation
        # can still span the complete padded tensor.
        self.tensor_slices[shard.view.view_id] = (padded.view.offset_bytes, rows * padded.view.strides_bytes[0])
        return shard

    def shard_embedding(self, trace, hidden, *, pool):
        padded = self._pad_hidden(trace, hidden, pool=pool, name="sp-embedding")
        return self._tensor_slice(padded, self.shard_rows)

    def _tp_mnnvl_implementation(self, operation, tensor):
        from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import VLLM_MNNVL_LAMPORT, vllm_mnnvl_lamport_payload_supported
        pool = tensor.trace.collective_pool
        if (self.cuda_v1_graph_mode is not None and (pool is None or pool.collective_for(
                operation, participants=self.tensor_group.participants).link == "nvlink")
                and vllm_mnnvl_lamport_payload_supported(
                    operation, prod(tensor.shape) * tensor.view.element_bytes, self.tensor_parallel_size)):
            return VLLM_MNNVL_LAMPORT
        return None

    def gather_hidden(self, trace, hidden, *, pool, name):
        if (not self.sequence_parallel or hidden.shape[0] != self.shard_rows
                or trace not in self.tensor_group.traces):
            raise ValueError("GLM SP gather requires this rank's complete local hidden shard")
        gathered = self.tensor_group.call(name, hidden, pool_name=pool, config=self.collective,
            inplace=False, dim=0, implementation=self._tp_mnnvl_implementation("all_gather", hidden))
        return gathered if gathered.shape[0] == self.physical_rows else gathered.narrow(0, 0, self.physical_rows)

    def scatter_attention(self, trace, hidden, *, pool, name, partial=True):
        padded = self._pad_hidden(trace, hidden, pool=pool, name=name)
        if not partial:
            return self._tensor_slice(padded, self.shard_rows)
        return self.tensor_group.call_variable(name + ":reduce-scatter", trace, padded, pool_name=pool,
            config=self.tensor_scatter, rows_by_rank=(self.shard_rows,) * self.tensor_parallel_size,
            row_shape=(hidden.shape[1],), dtype="bf16", group_dimension="tensor",
            implementation=self._tp_mnnvl_implementation("reduce_scatterv", padded))

    def shard_moe_input(self, trace, hidden, *, pool, name):
        padded = self._pad_hidden(trace, hidden, pool=pool, name=name, for_moe=True)
        return self._tensor_slice(padded, self.moe_shard_rows)

    def gather_moe_output(self, trace, hidden, *, pool, name):
        if (not self.moe_sequence_parallel or self.sequence_parallel
                or hidden.shape[0] != self.moe_shard_rows or trace not in self.tensor_group.traces):
            raise ValueError("GLM internal MoE SP restore requires its actual local token shard")
        gathered = self.tensor_group.call(name, hidden, pool_name=pool, config=self.collective,
            inplace=False, dim=0)
        descriptor = {"logical_rows": self.physical_rows, "gathered_rows": gathered.shape[0],
            "tensor_parallel_size": self.tensor_parallel_size}
        writer = trace._writers[gathered.view.allocation_id]
        node = trace._nodes[writer]
        trace._nodes[writer] = node.with_attributes({**node.attributes, "symbolic_glm_moe_sp_restore": descriptor})
        identifiers = tuple(identifier for identifier, submissions in self.tensor_group._submissions.items()
            if trace.rank in submissions and submissions[trace.rank] == writer)
        if len(identifiers) != 1:
            raise ValueError("GLM MoE SP restore must belong to its actual TP gather submission")
        identifier, = identifiers
        # Keep the in-progress collective contract comparable for subsequent
        # ranks; publish its shared descriptor when its last source rank joins.
        if len(self.tensor_group._submissions[identifier]) == len(self.tensor_group.participants):
            contract = self.tensor_group._contracts[identifier]
            self.tensor_group._contracts[identifier] = contract.with_attributes({**contract.attributes,
                "symbolic_glm_moe_sp_restore": descriptor})
        return gathered if gathered.shape[0] == self.physical_rows else gathered.narrow(0, 0, self.physical_rows)

    def attention(self, *args, **kwargs):
        if self.context_parallel_size == 1:
            from .traced_models import DeepseekV32Attention
            return DeepseekV32Attention(*args, **kwargs)
        return GLMPCPAttention(*args, context=self, **kwargs)


class GLMPCPAttention:
    """PCP normalization, gathered cache insertion and original causal queries.

    Source cache updates are aggregated by real logical query interval. PAD
    slots never become writes; small negative-slot metadata checks are omitted.
    These intervals do not claim a separate native launch per source chunk.
    """
    def __init__(self, trace, model, pool, prefix, *, context, layer_index, tp_size, q_lens, kv_lens,
            request_phases, cache, index_cache, topk_buffer, rotary_cache, index_rotary_cache, slot_mapping,
            dummy_index_q, dummy_index_weights, workspace, max_batched_tokens, selection_source,
            prefill_attention_source=None, source_max_model_len=None, num_speculative_tokens=0,
            packed_index_capacity=None, first_attention_layer=0):
        from .traced_models import DeepseekV32AttentionInput, _v32_output_projection
        from .traced_operators import SymbolicConcat, SymbolicBatchedLinear
        if (not isinstance(context, GLMPCPContext) or model.weight_dtype not in ("bf16", "fp8") or num_speculative_tokens
                or selection_source != "declared_causal_topk" or prefill_attention_source != "force_sparse_mqa"):
            raise NotImplementedError("PCP GLM requires an explicit BF16-compute, MTP-off causal sparse-MQA source")
        if ((model.weight_dtype == "fp8") != (cache.dtype == "uint8")
                or cache.dtype == "uint8" and cache.shape[-1] != 656):
            raise ValueError("PCP GLM cache dtype must match its BF16 or packed FP8 source")
        self.trace, self.model, self.pool, self.prefix, self.context = trace, model, pool, prefix, context
        self.layer_index, self.tp_size = layer_index, tp_size
        self.cache, self.index_cache, self.topk_buffer, self.workspace = cache, index_cache, topk_buffer, workspace
        self.source_max_model_len = source_max_model_len
        self.packed_index_capacity = packed_index_capacity
        self.first_attention_layer = first_attention_layer
        self.inputs = DeepseekV32AttentionInput(trace, model, pool, prefix, layer_index=layer_index, tp_size=tp_size,
            cache=cache, index_cache=index_cache, topk_buffer=topk_buffer, rotary_cache=rotary_cache,
            index_rotary_cache=index_rotary_cache, slot_mapping=slot_mapping, dummy_index_q=dummy_index_q,
            dummy_index_weights=dummy_index_weights, pcp_outputs_only=True)
        self.heads = self.inputs.local_heads
        self.concat = SymbolicConcat(trace, prefix + ":concat-query", pool)
        self.packed = cache.dtype == "uint8"
        if self.packed and packed_index_capacity is None:
            raise ValueError("packed PCP requires the eager index-group workspace capacity")
        self.query_buffer, = workspace.get_simultaneous(
            ((max_batched_tokens, self.heads if self.packed else 64, model.kv_lora_rank + model.qk_rope_head_dim), "bf16"))
        self.v_up = SymbolicBatchedLinear(trace, prefix + ":v-up", pool, self.heads, model.kv_lora_rank, model.v_head_dim)
        self.o_proj = _v32_output_projection(trace, model, pool, prefix, layer_index, self.heads)

    def _cache_layout(self):
        rows, rank = self.context.rows, self.context.rank
        local = rows.chunks_by_rank[rank]
        decodes = sum(chunk.rows for chunk in local if chunk.phase == "decode")
        if any(chunk.phase == "decode" and chunk.local_start >= decodes for chunk in local):
            raise ValueError("PCP cache source requires the original decode-prefix batch order")
        extent = rows.physical_rows - decodes
        slot_values = rows.slots_by_rank[rank][:decodes] + tuple(
            slot for values in rows.slots_by_rank for slot in values[decodes:])
        # vLLM keeps the decode prefix local, then appends the gathered
        # prefill suffix in rank order, including holes for padded rows.
        spans = []
        def append(chunk, start):
            end = start + chunk.rows
            base = chunk.cache_base + chunk.absolute_start
            if slot_values[start:end] != tuple(range(base, base + chunk.rows)):
                raise ValueError("PCP cache insertion must preserve each original request's absolute slot interval")
            # Packed inserts can span disjoint target slots. Split input
            # views only at a padding hole or a change of backing storage.
            if self.packed and spans and start != decodes and spans[-1][1] == start:
                spans[-1] = spans[-1][0], end
            else:
                spans.append((start, end))
        for chunk in local:
            if chunk.phase == "decode":
                append(chunk, chunk.local_start)
        for lane, chunks in enumerate(rows.chunks_by_rank):
            for chunk in chunks:
                if chunk.phase == "prefill":
                    append(chunk, lane * extent + chunk.local_start)
        return decodes, extent, slot_values, spans

    def _insert_cache(self, layout, *, latent=None, rope=None, index_key=None, slots=None):
        from .traced_operators import SymbolicMLACacheUpdate, SymbolicDSAIndexCacheUpdate
        context, trace, model = self.context, self.trace, self.model
        decodes, extent, slot_values, spans = layout

        def gather(name, tensor):
            if tensor is None or extent == 0:
                return None
            return context.group.call(self.prefix + ":pcp-gather:" + name,
                tensor.narrow(0, decodes, extent), pool_name=self.pool, config=context.collective,
                inplace=False, dim=0, group_dimension="context")

        # Keys remain BF16 across the wire. Quantization belongs only to
        # the destination cache writer, never to the outputs-only norm.
        gathered_index = gather("index-k", index_key)
        gathered_latent = gather("latent", latent)
        gathered_rope = gather("rope", rope)
        if slots is None:
            slots = trace.tensor(self.prefix + ":pcp-cache-slots", (len(slot_values),), "int64", persistent=True)
        for ordinal, (start, end) in enumerate(spans):
            count = end - start
            values = slot_values[start:end]
            mapping = slots.narrow(0, start, count)
            offset = start if start < decodes else start - decodes
            if index_key is not None:
                index = index_key if start < decodes else gathered_index
                SymbolicDSAIndexCacheUpdate(trace, self.prefix + f":pcp-index-insert:{ordinal}", self.pool,
                    self.index_cache, mapping, slots=values)(index.narrow(0, offset, count))
            if latent is not None:
                key, kpe = (latent, rope) if start < decodes else (gathered_latent, gathered_rope)
                SymbolicMLACacheUpdate(trace, self.prefix + f":pcp-mla-insert:{ordinal}", self.pool, self.cache,
                    mapping, slots=values, latent_dim=model.kv_lora_rank, rope_dim=model.qk_rope_head_dim)(
                        key.narrow(0, offset, count), kpe.narrow(0, offset, count).unsqueeze(1))
        return slots

    def __call__(self, positions, hidden_states):
        from .traced_operators import SymbolicDSAIndexer, SymbolicDSASparseAttention, SymbolicFillZero
        context, trace, model = self.context, self.trace, self.model
        with self.inputs(positions, hidden_states) as prepared:
            _, _, _, ql_nope, index_q, index_weights, mqa_q, latent, rope, output, index_key = prepared
            chunks = context.rows.chunks_by_rank[context.rank]
            layout = self._cache_layout()
            slots = None
            if not self.packed:
                self._insert_cache(layout, latent=latent, rope=rope, index_key=index_key)
            elif self.inputs.has_indexer:
                slots = self._insert_cache(layout, index_key=index_key)
            # V32 runs the packed backend once on [:num_actual]. Each local
            # segment retains its original causal endpoint and cache arena.
            groups = (chunks,) if self.packed and chunks else tuple((chunk,) for chunk in chunks)
            if self.packed and not chunks:
                self._insert_cache(layout, latent=latent, rope=rope, slots=slots)
            decode_layout = trace.mla_decode_layout
            for ordinal, group in enumerate(groups):
                if decode_layout is not None:
                    trace.mla_decode_layout = decode_layout.for_chunks(group)
                chunk = group[0]
                queries = tuple(item.rows for item in group)
                phases = tuple(item.phase for item in group)
                lengths = tuple(item.absolute_start + item.rows for item in group)
                start, count = chunk.local_start, sum(queries)
                prefix = self.prefix + f":pcp-query:{ordinal}"
                topk = self.topk_buffer.narrow(0, start, count)
                if self.inputs.has_indexer:
                    # The complete replica is populated first. A decode
                    # scorer may subsequently consume a local interval.
                    SymbolicDSAIndexer(trace, prefix + ":indexer", self.pool, model, q_lens=queries, kv_lens=lengths,
                        request_phases=phases, cache=self.index_cache if self.packed else
                            self.index_cache.narrow(0, chunk.cache_base, chunk.context_tokens),
                        topk_buffer=topk, selection_source="declared_causal_topk", prefill_attention_source="force_sparse_mqa",
                        workspace=self.workspace, source_max_model_len=self.source_max_model_len,
                        pcp_replicated_cache=self.packed)(
                            index_q.narrow(0, start, count), index_weights.narrow(0, start, count))
                if self.packed:
                    self._insert_cache(layout, latent=latent, rope=rope, slots=slots)
                packed = self.query_buffer.narrow(0, start, count).narrow(1, 0, self.heads)
                query = self.concat(ql_nope.narrow(0, start, count), mqa_q.narrow(0, start, count),
                    out=packed, mla_q_kernel=self.packed)
                sparse = SymbolicDSASparseAttention(trace, prefix + ":sparse", self.pool, model, tp_size=self.tp_size,
                    q_lens=queries, kv_lens=lengths, request_phases=phases,
                    cache=self.cache if self.packed else self.cache.narrow(0, chunk.cache_base, chunk.context_tokens), topk_buffer=topk,
                    indexer_type="full" if self.inputs.has_indexer else "shared", selection_source="declared_causal_topk",
                    prefill_attention_source="force_sparse_mqa", pcp_source=True,
                    packed_schedule_build=(self.layer_index == self.first_attention_layer
                        if self.packed_index_capacity is not None else None),
                    packed_index_capacity=self.packed_index_capacity,
                    packed_prefill_workspace=(5 * self.source_max_model_len
                        if self.packed_index_capacity is not None and self.heads in (32, 64) else None))
                # The sparse call appends to the ordered ForwardTrace. Only
                # its new nodes belong to this chunk, including any scratch
                # preparation. Do not rescan the preceding layers per chunk.
                first = len(trace._nodes)
                if trace.mla_decode_layout is None:
                    sparse_output = sparse(query)
                else:
                    sparse.project(self.layer_index, query, self.v_up, output.narrow(0, start, count))
                origins = tuple({"request_id": item.request_id, "absolute_start": item.absolute_start,
                    "rows": item.rows, "cache_base": item.cache_base, "context_tokens": item.context_tokens}
                    for item in group)
                origin = {"pcp_query_origins": origins} if self.packed else {"pcp_query_origin": origins[0]}
                for identifier in islice(reversed(trace._nodes), len(trace._nodes) - first):
                    node = trace._nodes[identifier]
                    trace._nodes[identifier] = node.with_attributes({**node.attributes, **origin})
                if trace.mla_decode_layout is None:
                    self.v_up(sparse_output.transpose(0, 1),
                        out=output.narrow(0, start, count).view_as_shape(count, self.heads, model.v_head_dim).transpose(0, 1))
            trace.mla_decode_layout = decode_layout
            actual = context.rows.real_rows_by_rank[context.rank]
            if actual < context.rows.physical_rows:
                SymbolicFillZero(trace, self.prefix + ":pcp-output-padding", self.pool)(
                    output.narrow(0, actual, context.rows.physical_rows - actual))
            return self.o_proj(output)[0]


@dataclass(frozen=True)
class _GLMLegacyInputState:
    pool: object
    model_sha256: str
    step_ids: tuple
    first_token_ids: tuple
    value_origins: tuple
    runner_limits: tuple


def _glm_legacy_input_state(model, step, pool, ids_by_replica, source_program_cache, *, runner_limits):
    """The default legacy dummy reads its own last prepared ID-buffer prefix."""
    from .traced_forward import SourceProgramCache
    if source_program_cache is not None and type(source_program_cache) is not SourceProgramCache:
        raise TypeError("GLM retained inputs require the run-owned SourceProgramCache")
    previous = None
    key = id(pool)
    if source_program_cache is not None and key in source_program_cache.glm_legacy_inputs:
        previous = source_program_cache.glm_legacy_inputs[key]
        if (type(previous) is not _GLMLegacyInputState or previous.pool is not pool
                or previous.model_sha256 != model.config_sha256
                or len(previous.first_token_ids) != len(ids_by_replica)
                or len(previous.value_origins) != len(ids_by_replica)
                or previous.runner_limits != runner_limits
                or step.step_id in previous.step_ids):
            raise ValueError("GLM retained inputs require their own unreplayed model/pool history")
    # CpuGpuBuffer.__init__ uses zeros. _prepare_inputs writes only the
    # current scheduled prefix; _dummy_run reads it without resetting it.
    # The pinned default VLLM_RANDOMIZE_DP_DUMMY_INPUTS is false. An isolated
    # warm graph has no constructor/history declaration and stays unknown.
    retained = ((None,) * len(ids_by_replica) if source_program_cache is None
        else (0,) * len(ids_by_replica)) if previous is None else previous.first_token_ids
    first = tuple(ids[0] if ids else retained[replica] for replica, ids in enumerate(ids_by_replica))
    origins = tuple("provided_source_input" if ids else
        ("unknown_warm_input" if source_program_cache is None else "declared_constructor_zero")
        if previous is None else ("declared_constructor_zero" if previous.value_origins[replica] == "declared_constructor_zero"
            else "retained_source_input") for replica, ids in enumerate(ids_by_replica))
    return _GLMLegacyInputState(pool, model.config_sha256,
        (() if previous is None else previous.step_ids) + (step.step_id,), first, origins, runner_limits)


def _glm_dp_dispatch(graph, requests, live, *, tp, max_requests, max_tokens, cache_dtype, packed_index_capacity):
    """GPUModelRunner coordinates worker rows before entering any decoder stage."""
    from .graph_padding import resolve_vllm030_data_parallel_graph_shape
    from .traced_models import _glm_packed_index_capacity

    if (type(max_requests) is not int or max_requests <= 0 or type(max_tokens) is not int
            or any(len(queue) > max_requests for queue in requests)
            or graph.device_version not in (None, "vllm_0_30_0")
            or graph.uniform_decode_query_len != 1 or graph.configured_mode == "FULL"):
        raise ValueError("GLM DP needs vLLM 0.30 uniform q1 capture and the Scheduler's per-replica limits")
    mode, counts = resolve_vllm030_data_parallel_graph_shape(graph, live,
        tuple(all(r.scheduled_tokens == 1 for r in queue) for queue in requests),
        tensor_parallel_size=tp, max_num_seqs=max_requests)
    if max(counts) > max_tokens:
        raise ValueError("GLM DP worker rows exceed max_batched_tokens")
    # SparseMLAIndexGroupBuilder owns one conversion workspace per producing
    # layer. Graph capture changes the stream wait, not the constructor limit.
    capacity = _glm_packed_index_capacity(max_tokens, max_requests, 0)
    if cache_dtype == "bf16":
        for replica, (active, work) in enumerate(zip(live, counts, strict=True)):
            if active < work and (active or mode == "FULL"):
                raise NotImplementedError(f"DP{replica} {mode} dsv32_fused_norm_rope requires masked BF16 "
                    f"MLA cache stores for {active} valid slots in {work} rows. KernelSpec valid_cache_rows "
                    "only binds fp8_ds_mla")
    elif cache_dtype != "fp8_ds_mla":
        raise ValueError(f"unknown GLM DP cache dtype {cache_dtype}")
    if packed_index_capacity is not None and (cache_dtype != "fp8_ds_mla" or packed_index_capacity != capacity):
        raise ValueError("GLM DP packed index capacity disagrees with the Scheduler and cache layout")
    # FlashMLASparseMetadataBuilder splits the actual queries using the
    # local head count and query lengths. Overflow disables replay but keeps
    # the versioned runner's packed index workspace and prefill/decode split.
    # Unversioned capture buckets declare no eager attention workspace.
    if mode == "NONE" and graph.device_version is None:
        return mode, counts, packed_index_capacity
    return mode, counts, capacity


def _glm_dp_graph_fields(node, mode, index_capacity):
    """BF16 FlashMLA also shares physical indices, including their valid counts."""
    if mode is None:
        return {}
    fields = {"source_cuda_v1_graph_mode": mode}
    attrs = node.attributes
    if (mode != "NONE" and "source_kv_cache_layout" in attrs
            and attrs["source_kv_cache_layout"] == "paged_bf16_rows_576"
            and attrs["source_component"] == "vllm_0_30_symbolic_dsa_sparse"):
        from .traced_operators import _sparse_remap
        queries = attrs["q_lens"]
        remap = _sparse_remap(queries, index_capacity, node.shape["num_query_heads"], attrs["indexer_type"], False)
        if remap != "vllm_index_remap_caller":
            fields["source_index_remap_stream"] = "index_group_side_stream"
        if remap == "vllm_index_group_reuse":
            rows = sum(queries)
            fields.update(source_index_remap_state="provided_current_indices_and_counts",
                source_physical_indices_shape=(rows, attrs["topk_capacity"]), source_valid_counts_shape=(rows,),
                source_index_producer_state="same_current_logical_indices_ready")
    return fields


def _glm_dp_inputs(context, input_state, *, max_model_len, max_tokens, logits_mb):
    """Bind retained inputs, actual slots and dummy metadata for one V1 worker."""
    from .traced_glm_mtp import GLMLegacyDummyAttentionFactory

    replica, mode = context.data_parallel_rank, context.cuda_v1_graph_mode
    count, rows = context.physical_rows, context.rows
    if rows is not None:
        pad = count - rows.physical_rows
        ids = None if pad else rows.input_ids_by_rank[context.rank]
        return ids, rows.slots_by_rank[context.rank] + (-1,) * pad, None
    if mode == "FULL":
        return None, (-1,) * count, None
    retained = input_state.first_token_ids[replica]
    ids = (retained,) if retained is not None and mode is None else None
    factory = GLMLegacyDummyAttentionFactory(tokens=count, source_max_model_len=max_model_len,
        max_batched_tokens=max_tokens, indexer_max_logits_mb=logits_mb, torch213_fill=mode is not None)
    return ids, None, factory


def _run_glm_dp_backbone(trace, pool, context, graph, network, ids, positions, *, stage=None, incoming=None):
    """Capture only the local model, after DP consensus and before PP sends or sampling."""
    from itertools import islice
    from .traced_forward import trace_vllm030_dp_coordination
    from .step_operator_graph import OperatorEdge

    mode = context.cuda_v1_graph_mode
    count = context.physical_rows
    live = context.request_rows_by_data_rank[context.data_parallel_rank]
    ready = trace_vllm030_dp_coordination(trace, context.data_group, pool, padded=mode != "NONE")
    offset = len(trace._nodes)
    if mode != "NONE":
        slots = network.slot_mapping
        if slots is None:
            # _dummy_run fills its worker mapping with -1 even when the
            # PIECEWISE attention branch receives no attention metadata.
            if live or mode != "PIECEWISE":
                raise ValueError("GLM capture requires its actual slot mapping")
            slots = trace.tensor("slot_mapping", (count,), "int64", persistent=True)
        ports = {"input_ids": ids} if network.first_stage else incoming
        key = "vllm030-glm-dp" if stage is None else f"vllm030-glm-dp-stage-{stage}"
        trace.begin_capture(key=f"{key}-{mode}:{count}", logical_tokens=live or 1, model_input_tokens=count,
            runtime_mode=mode, eager_kinds=graph.piecewise_eager_operator_types if mode == "PIECEWISE" else (),
            inputs={**ports, "positions": positions, "slot_mapping": slots},
            source_stage=None if stage is None else "vllm_pipeline")
    output = network(ids, positions, intermediate_tensors=incoming)
    if mode == "NONE":
        # Captured regions already order their first operation after the D2H.
        trace._edges.append(OperatorEdge(ready, next(islice(trace._nodes, offset, None)), "barrier"))
    elif stage is None:
        trace.end_capture(output)
    else:
        trace.end_capture(outputs={"hidden_states": output} if network.last_stage else output)
    return output


def _glm_idle_storage(model, pool, routing, requests, expert_rows):
    """BF16 EP-off gathers full hidden rows and returns the same shape.

    Every worker owns all experts with a distinct, equal-width intermediate
    slice. CP1 idle executes one dummy row with unknown warm inputs. PCP
    idle services only experts. In both cases the first idle trace supplies
    the exact padded expert batch; no rank allocates by histogram.
    """
    from .traced_models import _idle_storage_permutation, _pool_placement, _source_expert_resolutions
    from .traced_operators import SymbolicRoutedExperts

    placement = _pool_placement(model, pool)
    if placement.expert_shards:
        return None

    def check_routes(step, active):
        invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
        resolutions = _source_expert_resolutions(model, step, pool, routing, invocations, expert_rows)
        for layer, _, participants in placement.expert_layers:
            SymbolicRoutedExperts.routing_fields(model, expert_rows, resolutions[layer], invocations[layer],
                placement.ranks[participants[0]].expert_ids)

    return _idle_storage_permutation(model, pool, placement, routing, requests, check_routes)


def bind_glm_parallel_groups(model, pool, traces, tensor_groups, rows_by_dp, counts, namespace):
    """Bind the deployed fabric and norm shards before PP slices its receive buffers.

    Only the norms and residual use these rows. The attention and FFN
    projections receive the restored batch of this DP queue and PCP lane.
    """
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import separate_sequence_backbone
    from .expert_execution import expert_frame
    from .traced_forward import ForwardCollectiveGroup
    from .traced_models import _SOURCE_PLACEMENT
    from .traced_token_layout import TokenLayout

    config = pool.parallel_plan.config
    fp8_dp = model.weight_dtype == "fp8" and config.data_parallel_size > 1 and not config.independent_expert_axis
    if model.weight_dtype != "bf16" and not (fp8_dp or config.context_parallel_size > 1):
        return ()
    frame = expert_frame()
    owner = frame.program.pool if frame is not None else pool
    explicit_sequence = separate_sequence_backbone(config)
    if (config.context_parallel_size > 1 or explicit_sequence or fp8_dp) and len(set(owner.node_ids)) > 1:
        for trace in traces:
            trace.collective_pool = owner
    if not explicit_sequence:
        return ()
    scope = _SOURCE_PLACEMENT.get()
    if frame is None and scope is None:
        raise ValueError("sequence parallelism requires a compiled CompiledOperatorProgram")
    program = frame.program if frame is not None else scope[0].pools[pool.name]
    by_rank = {trace.rank: trace for trace in traces}
    groups = {group.participants: group for group in tensor_groups}
    subgroups = []
    for trace in traces:
        rank = program.ranks[trace.rank]
        replica = 0 if frame is not None else rank.coordinates.data
        if not counts[replica]:
            continue  # Idle PCP workers submit only expert shards.
        members = rank.groups["sequence"]
        if members not in groups:
            group = ForwardCollectiveGroup(tuple(by_rank[r] for r in members),
                namespace=f"{namespace}:sequence-{members[0]}")
            groups[members] = group
            subgroups.append(group)
        trace.token_layout = TokenLayout(program, trace, groups, counts[replica], rows_by_dp[replica],
            None, None, model_execution_version="vllm_0_30_0")
    return tuple(subgroups)


def trace_glm_pcp_forward(model, step, pool, expert_routing, *, input_ids, positions, slot_mapping,
        cache_capacity_tokens, source_max_model_len, max_batched_tokens, workspace_initial_capacity_bytes,
        selection_source, source_profile, target_sampling_source=None, source_prompt_lengths=None,
        prefill_attention_source=None, include_lm_head=True, indexer_max_logits_mb=512, source_program_cache=None,
        cuda_graph_execution=None, cuda_graph_max_num_seqs=None, cache_dtype="bf16", packed_index_capacity=None):
    """Full decoder with original request rows and replicated PCP cache.

    Communication uses the existing physical process groups. Independent
    mathematical attention intervals retain each original causal offset;
    provider launch/scratch and metadata preparation remain unbound.
    """
    from .traced_forward import ForwardCollectiveGroup, ForwardPipelineGroup, _TensorRankFrame
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
    from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates, rank_from_coordinates
    from .traced_models import _glm_eager_target_embedding, _run_vllm030_pipeline_stages
    from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE
    from .traced_models import (DeepseekV32Model, _glm_dsa_pages, _source_expert_resolutions,
        _plain_greedy_target, _vllm030_fused_embedding)
    from .traced_operators import SymbolicGather, SymbolicRoutedExperts
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import linear_expert_partition
    from .step_operator_graph import OperatorType
    from .runtime_inputs import vllm_0_30_source_model_inputs
    config = pool.parallel_plan.config
    tp, cp, dp = config.tensor_parallel_size, config.context_parallel_size, config.data_parallel_size
    from .expert_execution import expert_frame, source_trace
    independent_frame = expert_frame()
    independent = independent_frame is not None
    expert_config = independent_frame.program.pool.parallel_plan.config if independent else config
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import source_model_sequence_parallel, source_moe_sequence_parallel
    moe_sp = source_moe_sequence_parallel(model, config)
    pp = config.pipeline_parallel_size
    ranges = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
    partition = tuple(end - start for start, end in ranges)
    sequence_parallel = source_model_sequence_parallel(config, moe_sequence_parallel=moe_sp)
    analytical_global_ep = config.enable_expert_parallel and dp > 1 and tp == 1 and cp > 1
    from astermind.engine.compute.uni3sim.src.serving.deployment.validated_scope import is_glm_fp8_distributed_source_scope
    fp8_target = is_glm_fp8_distributed_source_scope(pool, model)
    if fp8_target and any(request.mtp_proposer_mode != "disabled" or request.mtp_proposed_tokens
            or request.mtp_proposer_tokens or request.mtp_verified_tokens or request.mtp_next_proposed_tokens
            for request in step.requests):
        raise NotImplementedError("ordinary GLM FP8 DP source requires MTP-off requests")
    if (model.model_type != "glm_moe_dsa" or model.weight_dtype != "bf16" and not fp8_target or model.compute_dtype != "bf16"
            or cp < 1 or (cp == 1 and (dp == 1 or pp > 1))
            or model.num_attention_heads % tp or model.moe_intermediate_size % expert_config.expert_tensor_parallel_size
            or source_profile != f"vllm_0_30_v32_{model.weight_dtype}_sync_explicit_allreduce"
            or selection_source != "declared_causal_topk" or prefill_attention_source != "force_sparse_mqa"):
        raise NotImplementedError("GLM PCP requires explicit BF16-compute sparse-MQA and its source TP/DP/EP/SP relation")
    if target_sampling_source not in (None, "vllm_0_30_plain_greedy_bf16", "vllm_0_30_plain_sampler_bf16"):
        raise NotImplementedError("GLM PCP target requires its explicit plain BF16 source")
    expected_positions = tuple(p for r in step.requests for p in range(r.computed_tokens, r.computed_tokens + r.scheduled_tokens))
    if (step.pool_name != pool.name or positions != expected_positions or not isinstance(input_ids, tuple)
            or len(input_ids) != step.token_count or any(type(value) is not int or not 0 <= value < model.vocab_size for value in input_ids)):
        raise ValueError("GLM PCP must consume original request IDs, token IDs and absolute positions")
    expected_slots, base = [], 0
    for request in step.requests:
        expected_slots.extend(range(base + request.computed_tokens, base + request.computed_tokens + request.scheduled_tokens))
        base += request.computed_tokens + request.scheduled_tokens
    if (slot_mapping != tuple(expected_slots) or type(cache_capacity_tokens) is not int or cache_capacity_tokens < base
            or type(source_max_model_len) is not int or not max(r.computed_tokens + r.scheduled_tokens for r in step.requests)
                <= source_max_model_len <= model.max_position_embeddings):
        raise ValueError("GLM PCP source requires the complete declared logical request cache arenas")
    original_step = step
    step, input_ids, input_order = vllm_0_30_source_model_inputs(step, embedding_token_ids=input_ids,
        prompt_lengths=source_prompt_lengths)
    phases_by_request = dict(zip((request.request_id for request in step.requests),
        input_order["model_attention_phases"], strict=True))
    from dataclasses import replace
    requests_by_dp, ids_by_dp = [[] for _ in range(dp)], [[] for _ in range(dp)]
    offset = 0
    for request in step.requests:
        if request.data_parallel_rank >= dp:
            raise ValueError("GLM PCP request DP owner is outside its deployment")
        requests_by_dp[request.data_parallel_rank].append(request)
        ids_by_dp[request.data_parallel_rank].extend(input_ids[offset:offset + request.scheduled_tokens])
        offset += request.scheduled_tokens
    steps_by_dp = tuple(replace(step, requests=tuple(requests), finished_request_ids=(), preempted_request_ids=())
        if requests else None for requests in requests_by_dp)
    input_state = (_glm_legacy_input_state(model, step, pool, ids_by_dp, source_program_cache,
        runner_limits=(source_max_model_len, max_batched_tokens))
        if cp == 1 else None)
    rows_by_dp = tuple(pcp_model_rows(local_step, tuple(ids), cp) if local_step is not None else None
        for local_step, ids in zip(steps_by_dp, ids_by_dp, strict=True))
    request_rows_by_dp = tuple(0 if rows is None else rows.physical_rows for rows in rows_by_dp)
    physical_rows_by_dp = tuple(1 if cp==1 and count==0 else count for count in request_rows_by_dp)
    cuda_v1_graph_mode = None
    index_capacity = packed_index_capacity
    if cuda_graph_execution is not None:
        if not fp8_target or cp != 1 or config.decode_context_parallel_size != 1 or independent:
            raise ValueError("GLM CUDA DP graph mode requires the exact FP8 V1 source")
        cuda_v1_graph_mode, physical_rows_by_dp, index_capacity = _glm_dp_dispatch(
            cuda_graph_execution, requests_by_dp, request_rows_by_dp, tp=tp, max_requests=cuda_graph_max_num_seqs,
            max_tokens=max_batched_tokens, cache_dtype=cache_dtype, packed_index_capacity=packed_index_capacity)
    tp1_embedding_table = _glm_eager_target_embedding(pool, model, cache_dtype, prefill_attention_source,
        index_capacity, mnnvl_fused_allreduce=False)
    if (type(max_batched_tokens) is not int or max_batched_tokens < max(physical_rows_by_dp)
            or not isinstance(workspace_initial_capacity_bytes, tuple) or len(workspace_initial_capacity_bytes) != len(pool.ranks)
            or any(type(value) is not int or value < 0 for value in workspace_initial_capacity_bytes)):
        raise ValueError("GLM PCP needs actual per-rank source batch and workspace capacities")
    traces = tuple(source_trace(rank=rank, namespace=f"{step.step_id}:rank-{rank}") for rank in pool.ranks)
    by_rank = {trace.rank: trace for trace in traces}
    def groups(dimension):
        unique = tuple(dict.fromkeys(pool.physical_rank_group(dimension, pool.logical_rank_for_physical_rank(rank)) for rank in pool.ranks))
        return tuple(ForwardCollectiveGroup(tuple(by_rank[rank] for rank in ranks),
            namespace=f"{step.step_id}:{dimension}-{index}") for index, ranks in enumerate(unique))
    context_groups = groups("context") if cp > 1 else ()
    tensor_groups = groups("tensor") if tp > 1 else ()
    sequence_groups = bind_glm_parallel_groups(model, pool, traces, tensor_groups, rows_by_dp,
                                               physical_rows_by_dp, step.step_id)
    data_groups = groups("data") if dp > 1 else ()
    expert_groups = groups("expert") if config.enable_expert_parallel and dp > 1 and pp > 1 else ()
    from .traced_token_layout import replica_decode_groups
    decode_groups = replica_decode_groups(pool, step, traces, (*context_groups, *tensor_groups, *sequence_groups), "vllm_0_30_0")
    root = ForwardCollectiveGroup(traces, namespace=step.step_id,
        subgroups=(*context_groups, *tensor_groups, *sequence_groups, *decode_groups, *data_groups, *expert_groups))
    idle_dense_ranks = set()
    invocations = tuple(f"{step.step_id}:layer-{layer}:moe" for layer in range(model.num_hidden_layers))
    from astermind.engine.compute.uni3sim.src.serving.parallelism.ep import dispatched_expert_rows
    expert_rows = dispatched_expert_rows(model, config, physical_rows_by_dp)
    resolutions = (None if independent else
        _source_expert_resolutions(model, step, pool, expert_routing, invocations, expert_rows))
    gather = pool.collective_for("all_gather") if cp > 1 or tp > 1 else None
    reduce = pool.collective_for("all_reduce") if tp > 1 else None
    tensor_scatter = (replace(pool.collective_for("reduce_scatterv"), resource_id=gather.resource_id)
        if cuda_graph_execution is not None and sequence_parallel else None)
    # Within a tensor group, ranks see the same requests, cache slots and
    # physical rows. Only the shared expert group and TP group participate
    # in this eager path. CP would introduce separate per-lane groups.
    replicated = cp == 1 and sequence_parallel and cuda_v1_graph_mode is None
    reuse = replicated and not _BYPASS_REUSE.get()
    rank_templates = {}
    fused_embedding = _vllm030_fused_embedding(pool)


    def stage_fields(rank):
        if pp == 1:
            return {}
        coords = rank_coordinates(config, pool.logical_rank_for_physical_rank(rank))
        return {"source_pipeline_stage": coords.pipeline, "pipeline_layer_partition": partition}

    def run_stage(trace, stage, incoming):
        capacity = workspace_initial_capacity_bytes[pool.logical_rank_for_physical_rank(trace.rank)]
        context_group = next(group for group in context_groups if trace in group.traces) if cp > 1 else None
        tensor_group = next(group for group in tensor_groups if trace in group.traces) if tp > 1 else None
        data_group = next(group for group in data_groups if trace in group.traces) if dp > 1 else None
        data_rank = 0 if data_group is None else data_group.participants.index(trace.rank)
        rows, local_step = rows_by_dp[data_rank], steps_by_dp[data_rank]
        context_rank = context_group.participants.index(trace.rank) if context_group is not None else 0
        context = GLMPCPContext(rows, context_rank, context_group, gather,
            dispatch=None if independent else pool.collective_for("all_gatherv"),
            combine=None if independent else pool.collective_for("reduce_scatterv"),
            tensor_group=tensor_group, tensor_collective=reduce, data_group=data_group,
            data_parallel_rank=data_rank, physical_rows_by_data_rank=physical_rows_by_dp,
            sequence_parallel=sequence_parallel, moe_sequence_parallel=moe_sp,
            expert_group=(next(group for group in expert_groups if trace in group.traces)
                if expert_groups else root if config.enable_expert_parallel and dp > 1 else None),
            analytical_global_expert_parallel=analytical_global_ep,dummy_run=cp==1 and rows is None,
            request_rows_by_data_rank=request_rows_by_dp, cuda_v1_graph_mode=cuda_v1_graph_mode,
            tensor_scatter=tensor_scatter)
        if rows is None and cp>1:
            # No request, hidden row, attention cache or sampling state exists
            # on this replica. It still owns expert parameter shards and
            # services the other replicas through zero-row DP submissions.
            from .traced_forward import ForwardWorkspace
            if stage:
                for role in ("hidden_states", "residual"):
                    trace.tensor("worker.intermediate:" + role, (max_batched_tokens, model.hidden_size),
                                 "bf16", persistent=True)
            elif not any(model.layer_uses_moe(layer) for layer in range(*ranges[stage])):
                # The first stage has neither a receive buffer nor an expert
                # submission. An empty workspace then owns no live storage.
                idle_dense_ranks.add(trace.rank)
            idle_workspace = ForwardWorkspace(trace, "worker.workspace", alignment_bytes=256,
                initial_capacity_bytes=capacity, locked=False)
            for layer in range(*ranges[stage]):
                if model.layer_uses_moe(layer):
                    GLMPCPMoE(trace, model, pool.name, f"layer-{layer}:mlp", context=context,
                        layer_index=layer, tp_size=tp, resolution=resolutions[layer],
                        invocation_id=invocations[layer], expert_parallel_size=config.expert_parallel_size,
                        expert_rank=context.expert_rank if config.enable_expert_parallel else 0,
                        startup_moe_workspace=idle_workspace if fp8_target and config.enable_expert_parallel else None)(None)
            for identifier, node in tuple(trace._nodes.items()):
                trace._nodes[identifier] = node.with_attributes({**node.attributes,
                    "model_execution_version": "vllm_0_30_0", "model_source_profile": source_profile,
                    "source_projection_only": True, **({"pcp_source": True} if cp > 1 else {"glm_parallel_source": True}),
                    **({"source_glm_fp8_target_only": True} if fp8_target else {}),
                    "source_glm_context_parallel_size": cp,
                    "pcp_context_rank": context_rank, "pcp_data_parallel_rank": data_rank,
                    "pcp_physical_rows": 0, "pcp_real_rows": 0, **stage_fields(trace.rank),
                    "source_pcp_sequence_parallel": sequence_parallel,
                    **({"source_pcp_expert_communication_scope": "analytical_global_expert_projection",
                        "native_provider_equivalence": False} if analytical_global_ep else {}),
                    "pcp_original_model_input_order": input_order})
            del idle_workspace
            return
        dummy=rows is None
        dummy_full = dummy and cuda_v1_graph_mode == "FULL"
        count=physical_rows_by_dp[data_rank]
        rank_resolutions = independent_frame.for_context(context_rank) if independent else resolutions
        if reuse and trace.mla_decode_layout is None:
            owned = linear_expert_partition(model.num_experts, config.expert_parallel_size, context.expert_rank)
            key = (tensor_group, capacity, len(owned))
            if key in rank_templates:
                frame, slices = rank_templates[key]

                def bind_rank_attributes(node, attrs, names):
                    if node.variant == "vllm_masked_embedding":
                        attrs["tensor_parallel_rank"] = context.tensor_rank
                    if node.kind is OperatorType.FUSED_MOE:
                        attrs["expert_rank"] = context.expert_rank
                        attrs["owned_experts"] = owned
                        attrs["local_tokens_per_expert"] = SymbolicRoutedExperts.local_counts(
                            attrs["tokens_per_expert"], owned)

                offsets = {name: base + context.tensor_rank * stride for name, (base, stride) in slices.items()}
                frame.bind(trace, bind_rank_attributes, view_offsets=offsets)
                tensor_group._bind_rank_submissions(frame.source, trace)
                root._bind_rank_submissions(frame.source, trace)
                return
        token_ids, slots, dummy_factory = _glm_dp_inputs(context, input_state,
            max_model_len=source_max_model_len, max_tokens=max_batched_tokens, logits_mb=indexer_max_logits_mb)
        phases = (("decode",) if dummy else tuple(phases_by_request[r.request_id] for r in local_step.requests)
            if cp == 1 else ("prefill",))
        dsa_pages = (_glm_dsa_pages(local_step, pool, phases, prefill_attention_source,
            source_max_model_len, indexer_max_logits_mb) if cache_dtype == "bf16" and cuda_graph_execution is None else None)
        network = DeepseekV32Model(trace, model, pool.name, tensor_group, reduce,
            hardware_id=pool.hardware_id,
            token_ids=token_ids, fused_embedding=fused_embedding, tp1_embedding_table=tp1_embedding_table,
            q_lens=((1,) if dummy_full else (count,)) if dummy else (tuple(request.scheduled_tokens for request in local_step.requests) if cp == 1 else (rows.physical_rows,)),
            kv_lens=((1,) if dummy_full else (count,)) if dummy else (tuple(request.computed_tokens + request.scheduled_tokens for request in local_step.requests) if cp == 1 else
                (max(r.computed_tokens + r.scheduled_tokens for r in local_step.requests),)),
            request_phases=phases, dsa_pages=dsa_pages,
            slot_mapping=slots,
            cache_capacity_tokens=1 if dummy_full else
                None if dummy else (cache_capacity_tokens if dp == 1 else rows.cache_capacity_tokens),
            source_max_model_len=source_max_model_len, max_batched_tokens=max_batched_tokens,
            resolutions=rank_resolutions, invocation_ids=invocations, workspace_initial_capacity_bytes=capacity,
            selection_source=None if dummy and not dummy_full else selection_source, source_profile=source_profile,
            prefill_attention_source=None if dummy else prefill_attention_source,
            model_input_order=None, pcp_context=context, layer_range=ranges[stage],
            expert_parallel_size=expert_config.expert_parallel_size,
            expert_rank=independent_frame.program.ranks[trace.rank].coordinates.expert if independent else None,
            expert_tp_size=expert_config.expert_tensor_parallel_size if independent else None,
            startup_attention_factory=dummy_factory,
            cache_dtype=cache_dtype,
            packed_index_capacity=index_capacity if cache_dtype == "fp8_ds_mla" else None)
        ids = trace.tensor("input_ids", (count,), "int32") if network.first_stage else None
        positions_tensor = trace.tensor("positions", (count,), "int64")
        hidden = (_run_glm_dp_backbone(trace, pool, context, cuda_graph_execution, network, ids, positions_tensor)
            if cuda_graph_execution is not None else network(ids, positions_tensor, intermediate_tensors=incoming))
        if network.last_stage and context_group is not None:
            gathered = context_group.call("pcp-hidden-gather", hidden, pool_name=pool.name, config=gather,
                inplace=False, dim=0, group_dimension="context")
            hidden = SymbolicGather(trace, "pcp-hidden-restore", pool.name)(gathered, local_step.token_count,
                indices=rows.hidden_restore_indices)
        if dummy and cuda_v1_graph_mode is None:
            SymbolicGather(trace,"dummy:selected-hidden",pool.name)(hidden,1,indices=(0,))
        elif network.last_stage and not dummy and include_lm_head:
            indices = trace.tensor("logits_indices", (len(local_step.requests),), "int32")
            _plain_greedy_target(trace, model, pool.name, tensor_group, gather, hidden, indices,
                tuple(request.scheduled_tokens for request in local_step.requests),
                sample_logits=target_sampling_source == "vllm_0_30_plain_greedy_bf16",
                cast_logits=target_sampling_source == "vllm_0_30_plain_sampler_bf16")
        for identifier, node in tuple(trace._nodes.items()):
            trace._nodes[identifier] = node.with_attributes({**node.attributes,
                "model_execution_version": "vllm_0_30_0", "model_source_profile": source_profile,
                "source_projection_only": True, **({"pcp_source": True} if cp > 1 else {"glm_parallel_source": True}),
                **({"source_glm_fp8_target_only": True} if fp8_target else {}),
                **_glm_dp_graph_fields(node, cuda_v1_graph_mode, index_capacity),
                "source_glm_context_parallel_size": cp,
                **({"source_dummy_run":True,"source_actual_request_count":0} if dummy
                    and node.kind not in (OperatorType.COLLECTIVE,OperatorType.P2P) else {}),
                **({"source_cuda_v1_dummy_full_cache_read": "single_source_query_at_most_one_cache_row"}
                    if dummy_full and node.variant == "dsa_sparse_decode" else {}),
                "pcp_context_rank": context_rank, "pcp_data_parallel_rank": data_rank,
                "pcp_physical_rows": count, **stage_fields(trace.rank),
                "source_pcp_sequence_parallel": sequence_parallel,
                **({"source_pcp_expert_communication_scope": "analytical_global_expert_projection",
                    "native_provider_equivalence": False} if analytical_global_ep else {}),
                "pcp_real_rows": 0 if dummy else rows.real_rows_by_rank[context_rank],
                "pcp_original_model_input_order": input_order})
        if replicated:
            # Close rank-local lifetimes in the same order even with reuse disabled.
            network = ids = positions_tensor = hidden = indices = None
        if reuse and trace.mla_decode_layout is None:
            rank_templates[key] = (_TensorRankFrame(trace), context.tensor_slices)
        if stage + 1 < pp:
            return hidden

    if pp == 1:
        for trace in traces:
            run_stage(trace, 0, None)
    else:
        # Only TP slices a wire tensor. Keep each PCP lane's padded rows
        # through every stage and restore the request order once at the head.
        for replica, count in enumerate(physical_rows_by_dp):
            for lane in range(cp):
                workers = tuple(traces[rank_from_coordinates(config, data=replica, pipeline=stage,
                    context=lane, tensor=t)] for stage in range(pp) for t in range(tp))
                if not count:
                    for i, trace in enumerate(workers):
                        run_stage(trace, i // tp, None)
                    continue
                stage_groups = tuple(next(group for group in tensor_groups if trace in group.traces)
                    for trace in workers[::tp]) if tp > 1 else ()
                pipeline = ForwardPipelineGroup(workers, namespace=f"{step.step_id}:dp{replica}:cp{lane}:pipeline",
                    collective_groups=stage_groups)
                _run_vllm030_pipeline_stages(pipeline, pool, rows=count, hidden_size=model.hidden_size,
                    max_batched_tokens=max_batched_tokens, run_stage=run_stage, mark_source_projection=False)
                for trace in workers:
                    for identifier, node in tuple(trace._nodes.items()):
                        if node.kind is OperatorType.P2P:
                            trace._nodes[identifier] = node.with_attributes({**node.attributes,
                                "model_execution_version": "vllm_0_30_0", "model_source_profile": source_profile,
                                "source_projection_only": True, "pcp_source": True, **stage_fields(trace.rank),
                                **({"source_glm_fp8_target_only": True} if fp8_target else {}),
                                **({"source_pcp_expert_communication_scope": "analytical_global_expert_projection",
                                    "native_provider_equivalence": False} if analytical_global_ep else {})})
    # Joined collective nodes originate in the shared contracts rather than
    # the per-rank submission nodes. Preserve the same explicit source scope.
    for group in (root, *root.subgroups):
        for identifier, node in tuple(group._contracts.items()):
            group._contracts[identifier] = node.with_attributes({**node.attributes, **stage_fields(node.rank),
                "model_execution_version": "vllm_0_30_0", "model_source_profile": source_profile,
                "source_projection_only": True, **({"pcp_source": True} if cp > 1 else {"glm_parallel_source": True}),
                **({"source_glm_fp8_target_only": True} if fp8_target else {}),
                **({"source_cuda_v1_graph_mode": cuda_v1_graph_mode} if cuda_v1_graph_mode is not None else {}),
                "source_glm_context_parallel_size": cp,
                "source_pcp_sequence_parallel": sequence_parallel,
                **({"source_pcp_expert_communication_scope": "analytical_global_expert_projection",
                    "native_provider_equivalence": False} if analytical_global_ep else {})})
    if idle_dense_ranks:
        root._idle_dense_ranks = frozenset(idle_dense_ranks)
    for trace in traces:
        trace.token_layout = None
    root.source_scope={"model_execution_version":"vllm_0_30_0","source_projection_only":True,
        "source_data_parallel_rows":request_rows_by_dp,"source_model_rows_including_dummy":physical_rows_by_dp,
        **({"pipeline_layer_partition": partition, "numerical_tp_pp_equivalence_bound": False} if pp > 1 else {}),
        "source_expert_physical_rows":expert_rows,"indexer_max_logits_mb":indexer_max_logits_mb,
        **({"source_cuda_v1_graph_mode": cuda_v1_graph_mode,
            "source_cuda_v1_dummy_graph_mode": cuda_v1_graph_mode,
            "source_cuda_v1_padding_values": "retained_input_ids_and_zero_positions",
            "source_cuda_v1_padding_slots": -1,
            **({"source_cuda_v1_tp_provider": "mnnvl_lamport_within_source_limits_otherwise_native_collective",
                "source_cuda_v1_tp_service": "nvlink_payload_capacity_bound_startup_and_polling_unpriced"}
                if sequence_parallel else {}),
            "source_cuda_v1_dummy_output": "unused_one_row_selection_and_index_transfer_omitted"}
           if cuda_v1_graph_mode is not None else {}),
        "idle_source_scope": ("V1 CUDA FULL dummy query uses one-token metadata and -1 slots; other CP1 idle uses metadata=None"
            if cuda_v1_graph_mode is not None else "full legacy metadata=None CP1 target; PCP>1 idle remains expert-only"),
        "normal_capacity_accepted":False,"actual_provider_bound":False,
        "dummy_input_history_bound":cp == 1 and source_program_cache is not None,
        "dummy_input_randomization":False,
        "dummy_input_randomization_source":"pinned_default_environment_false",
        "dummy_input_runtime_observation_bound":False,
        "retained_input_value_origins":None if input_state is None else input_state.value_origins,
        "retained_first_token_ids":None if input_state is None else input_state.first_token_ids}
    if fp8_target and dp > 1 and not independent:
        root.source_scope["source_data_parallel_rank_by_worker"] = {
            rank: index for group in data_groups for index, rank in enumerate(group.participants)}
        if cuda_v1_graph_mode is None:
            # PCP replicates decode queries. Keep the scheduled batch and
            # each context lane's actual work separate from its padded width.
            root.source_scope["source_data_parallel_rows"] = tuple(len(ids) for ids in ids_by_dp)
            root.source_scope["source_context_query_rows"] = tuple(
                rows.real_rows_by_rank if rows is not None else (0,) * cp for rows in rows_by_dp)
    if cp == 1 and source_program_cache is not None:
        root.graph  # Validate joined source before committing run history.
        source_program_cache.glm_legacy_inputs[id(pool)] = input_state
    from .traced_models import _GLM_PCP_STORAGE_SOURCE, _STORAGE_PROFILE
    if (_STORAGE_PROFILE.get() is original_step and step == original_step and not _BYPASS_REUSE.get()
            and not requests_by_dp[0] and not independent and not config.enable_expert_parallel
            and not sequence_parallel and model.weight_dtype == cache_dtype == "bf16"
            and source_program_cache is None and cuda_graph_execution is None
            and not any(workspace_initial_capacity_bytes) and _GLM_PCP_STORAGE_SOURCE.unchanged()):
        from .traced_glm_mtp import _MTP_RANK_SOURCE
        # The packed source's decode prefix is global. A one-token prefix
        # can assign different attention phases to queues of equal length.
        phases = {tuple(phases_by_request[r.request_id] for r in queue) for queue in requests_by_dp[1:]}
        if len(phases) == 1 and (cp > 1 or _MTP_RANK_SOURCE.unchanged()):
            permutation = _glm_idle_storage(model, pool, expert_routing, requests_by_dp, expert_rows)
            if permutation is not None:
                root._idle_storage_permutation = permutation
    return root


def glm_fp8_refined_expert_source_metadata(block):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import REFINED_FP8_MOE_QUANT
    return {"source_fp8_expert_implementation": "vllm_0_30_triton",
        "source_fp8_defer_input_quant": False, "source_fp8_dispatch_input_dtype": "fp8",
        "source_fp8_weight_block_shape": (block, block), "source_fp8_activation_group_size": block,
        "source_fp8_provider_bound": False, "source_dispatched_input_dtype": "fp8",
        "source_input_quantization": REFINED_FP8_MOE_QUANT}


def glm_fp8_deferred_expert_source_metadata():
    """Pinned0.30 FlashInferCutlassExperts block128 input/prepare facts.

    expects_unquantized_inputs is true for W8A8 block quantization. Naive
    prepare therefore dispatches BF16 and no activation scales; the callee
    owns its quantization. This is a declared source variant, not a selected
    GPU provider or the mapped Triton EP mathematical pricing program.
    """
    return {"source_fp8_expert_implementation": "vllm_0_30_flashinfer_cutlass_block128",
        "source_fp8_defer_input_quant": True, "source_fp8_dispatch_input_dtype": "bf16",
        "source_fp8_weight_block_shape": (128, 128), "source_fp8_activation_group_size": 128,
        "source_fp8_provider_bound": False}


class GLMPCPMoERunner:
    """PCP modular Runner's local shared branch and dispatched routed branch.

    EP-off gathers hidden rows and FP32 gate logits over PCP before routing;
    DP additionally gathers hidden rows and the resulting top-k weights/IDs.
    Refined Triton quantizes locally and transmits row-major FP32 scales.
    Experts execute one TP*PCP*DP intermediate shard; sum-scatter reverses
    those two collectives in DP-then-PCP order. EP-on DP1 routes locally, then the
    modular prepare/finalize path gathers hidden rows, FP32 weights and
    INT32 expert IDs over PCP before running complete owned experts.
    Both paths sum-scatter routed outputs to their original PCP row owner.
    Shared experts consume only local rows with ordinary TP weight shards.

    The EP-on source Runner also performs its final TP all-reduce because
    the naive modular output_is_reduced() is false. The decoder's following
    late TP all-reduce remains present in source; these two source costs are
    retained without claiming numerical equivalence of a real provider.

    TP1 with multiple DP and PCP ranks uses an explicit analytical global
    expert dependency projection. It includes required cross-PCP reduction,
    and does not claim equivalence to the naive DP-only modular provider.

    The variable collective projection uses the existing explicit backend
    contract, preserving exact per-peer payloads and producer dependencies;
    it does not assert selection of a real communication provider.
    """

    def __init__(self, trace, model, pool, prefix, *, context, layer_index, tp_size,
                 resolution, invocation_id, expert_parallel_size=1, expert_rank=0, startup_moe_workspace=None):
        from .traced_models import DeepseekV2MLP, _v32_router_projection
        from .traced_operators import SymbolicAdd, SymbolicCopy, SymbolicGroupedRouting, SymbolicRoutedExperts, SymbolicTorchBinary

        if (not isinstance(context, GLMPCPContext) or model.model_type != "glm_moe_dsa"
                or model.compute_dtype != "bf16" or model.weight_dtype not in ("bf16", "fp8")
                or model.num_shared_experts != 1 or type(tp_size) is not int or tp_size < 1
                or type(expert_parallel_size) is not int or type(expert_rank) is not int):
            raise NotImplementedError("PCP GLM Runner requires BF16 DP1 and ordinary TP shared experts")
        cp_size, dp_size = context.context_parallel_size, len(context.physical_rows_by_data_rank)
        if model.weight_dtype == "fp8":
            from .model_config import glm_fp8_dp_expert_limitation, is_glm_fp8_attention_model_scope
            shared_tp = 1 if context.moe_sequence_parallel else tp_size
            if expert_parallel_size < 1:
                raise ValueError("expert parallel size must be positive")
            limitation = glm_fp8_dp_expert_limitation(model, tp_size, dp_size * cp_size, expert_parallel_size)
            if limitation:
                raise NotImplementedError(limitation)
            if (cp_size * dp_size < 2 or not is_glm_fp8_attention_model_scope(model, tp_size)
                    or model.moe_intermediate_size % (128 * shared_tp)
                    or expert_parallel_size == 1 and (context.sequence_parallel or context.moe_sequence_parallel)
                    or expert_parallel_size > 1 and (tp_size > 1 and dp_size > 1) != context.moe_sequence_parallel):
                raise NotImplementedError("GLM block-FP8 DP requires whole128 blocks or uniform EP with its actual TP sequence shards")
        if (expert_parallel_size not in (1, tp_size * cp_size * dp_size)
                or not 0 <= expert_rank < expert_parallel_size
                or (expert_parallel_size == 1 and expert_rank != 0)):
            raise ValueError("PCP GLM experts must use EP-off or the complete ordinary TP times PCP expert axis")
        self.refined_block = None
        self.fp8_source = {}
        self.pcp_cutlass = model.weight_dtype == "fp8" and cp_size > 1 and expert_parallel_size > 1
        if model.weight_dtype == "fp8":
            from .model_config import glm_fp8_expert_block
            block = glm_fp8_expert_block(model, tp_size * cp_size * dp_size if expert_parallel_size == 1 else 1)
            if block == 128:
                # Without DP/EP the Runner gathers BF16 hidden and FP32
                # logits first. The local backend has no modular dispatch.
                if dp_size > 1 or expert_parallel_size > 1:
                    self.fp8_source = glm_fp8_deferred_expert_source_metadata()
            else:
                if block is None or context.data_group is None or startup_moe_workspace is None:
                    raise ValueError("refined GLM experts require DP dispatch and this rank's workspace")
                self.refined_block, self.workspace = block, startup_moe_workspace
                self.fp8_source = glm_fp8_refined_expert_source_metadata(block)
        self.enable_expert_parallel = expert_parallel_size > 1
        if (cp_size < 1 or context.group is not None and context.group.traces[context.rank] is not trace
                or context.data_group is not None and context.data_group.traces[context.data_parallel_rank] is not trace
                or context.dispatch is None or context.dispatch.operation != "all_gatherv"
                or context.combine is None or context.combine.operation != "reduce_scatterv"
                or (context.rows is not None and cp_size != len(context.rows.chunks_by_rank))):
            raise ValueError("PCP GLM Runner requires its complete context group and explicit dispatch/combine contracts")
        if (not self.enable_expert_parallel and model.moe_intermediate_size % (tp_size * cp_size * dp_size)):
            raise ValueError("PCP GLM routed intermediate dimension must divide ordinary TP times PCP")
        self.trace, self.model, self.pool, self.prefix = trace, model, pool, prefix
        self.context, self.tp_size, self.invocation_id = context, tp_size, invocation_id
        self.rows_by_rank = (context.physical_rows,) * cp_size
        self.data_rows = tuple(cp_size * rows for rows in context.physical_rows_by_data_rank)
        self.cp_dimension = "context" if dp_size > 1 else "data_context"
        self.gate = _v32_router_projection(trace, model, pool, prefix, layer_index)
        self.shared_experts = DeepseekV2MLP(trace, model, pool, prefix + ":shared", tp_size=1 if context.moe_sequence_parallel else tp_size,
            intermediate_size=model.moe_intermediate_size * model.num_shared_experts,
            module_path=f"model.layers.{layer_index}.mlp.shared_experts", reduce_results=False)
        self.router = SymbolicGroupedRouting(trace, prefix + ":route", pool, model)
        self.routed_experts = SymbolicRoutedExperts(trace, prefix + ":routed", pool, model,
            tp_size=tp_size * cp_size * dp_size, layer_index=layer_index, resolution=resolution,
            invocation_id=invocation_id, routing_source_stage="dsv32_moe_route",
            expert_parallel_size=expert_parallel_size, expert_rank=expert_rank, pcp_source=cp_size > 1,
            refined_block=self.refined_block)
        if self.pcp_cutlass and startup_moe_workspace is None:
            raise ValueError("GLM PCP CUTLASS requires the worker's shared workspace")
        if startup_moe_workspace is not None and self.refined_block is None:
            from .traced_glm_mtp import GLMCutlassStartupExperts
            self.routed_experts = GLMCutlassStartupExperts(self.routed_experts, startup_moe_workspace,
                dispatched=self.pcp_cutlass)
        add = SymbolicTorchBinary if context.cuda_v1_graph_mode is not None and model.weight_dtype == "fp8" else SymbolicAdd
        self.add = add(trace, prefix + ":shared-add", pool)
        self.combine_copy = SymbolicCopy(trace, prefix + ":ep-combine-copy", pool)

    def _quantize_input(self, hidden, weights, ids):
        from .traced_operators import SymbolicOperator
        from .step_operator_graph import OperatorType
        rows, columns = hidden.shape
        block = self.refined_block
        op = SymbolicOperator(self.trace, self.prefix + ":input-quant", self.pool)
        node = op.node(OperatorType.VECTOR, {"rows": rows, "hidden": columns, "elements": rows * columns},
            "bf16", "fp8_group_quant", {"source_component": "vllm_0_30_glm_expert_input_quant",
                "group_size": block, "output_dtype": "fp8", "scale_dtype": "fp32",
                "scale_layout": "logical_row_major_unswizzled", "symbolic_workspace_complete": False})
        return self.trace.call_outputs(node, (hidden,), controls=(weights, ids),
            outputs=(("values", hidden.shape, "fp8"), ("scales", (rows, columns // block), "fp32")))

    def __call__(self, *, hidden_states, router_logits):
        if router_logits is not hidden_states:
            raise ValueError("PCP GLM Runner owns its gate and requires the source hidden-state placeholder")
        if (self.context.moe_sequence_parallel and not self.context.sequence_parallel and hidden_states is not None):
            hidden_states = self.context.shard_moe_input(self.trace, hidden_states,
                pool=self.pool, name=self.prefix + ":moe-sp-input")
        rows = self.context.moe_shard_rows
        if (rows and (hidden_states is None or hidden_states.shape != (rows, self.model.hidden_size) or hidden_states.dtype != "bf16")):
            raise ValueError("PCP GLM Runner requires the complete padded rows of its original context rank")
        if not rows and hidden_states is not None:
            raise ValueError("idle PCP replicas cannot invent a hidden-state payload")
        logits = self.gate(hidden_states)[0] if rows else None
        context = self.context
        if self.pcp_cutlass and rows:
            output = self.trace.tensor(self.prefix + ":ep-combine-output", hidden_states.shape, hidden_states.dtype)
        if context.expert_group is not None:
            if not self.enable_expert_parallel:
                raise ValueError("GLM PCP sequence-parallel Runner requires its source EP group")
            if rows:
                shared_output = self.shared_experts(hidden_states)
                local_weights, local_ids = self.router(hidden_states, logits)
            else:
                shared_output = local_weights = local_ids = None
            partitions = context.expert_rows_by_rank
            pool = self.trace.collective_pool
            hidden_graph_service = ({"implementation": "vllm_pynccl_ep_hidden_graph"}
                if context.cuda_v1_graph_mode == "FULL" and len(partitions) == 8
                    and (pool is None or pool.collective_for("all_gatherv",
                        participants=context.expert_group.participants).link == "nvlink")
                    and len(set(partitions)) == 1 and 0 < sum(partitions) <= 64 else {})
            def expert_dispatch(name, tensor, width, dtype, *, controls=()):
                return context.expert_group.call_variable(self.prefix + ":ep-dispatch-" + name,
                    self.trace, tensor, pool_name=self.pool, config=context.dispatch,
                    rows_by_rank=partitions, row_shape=(width,), dtype=dtype,
                    group_dimension="expert", controls=controls,
                    **(hidden_graph_service if name == "hidden" else {}))
            # The CUDA communicator submits hidden, weights and IDs as one NCCL group.
            dispatched = expert_dispatch("hidden", hidden_states, self.model.hidden_size, "bf16",
                controls=(local_weights, local_ids) if rows else ())
            weights = expert_dispatch("weights", local_weights, self.model.num_experts_per_tok, "fp32")
            ids = expert_dispatch("ids", local_ids, self.model.num_experts_per_tok, "int32")
            partial = self.routed_experts(dispatched, weights, ids)
            producer = self.trace._writers[partial.view.allocation_id]
            node = self.trace._nodes[producer]
            self.trace._nodes[producer] = node.with_attributes({**node.attributes, **self.fp8_source,
                "source_pcp_physical_rows": self.rows_by_rank,
                "source_pcp_data_rows": self.data_rows,
                "source_pcp_request_rows": context.request_rows_by_data_rank,
                "source_pcp_expert_rows": context.expert_rows_by_rank,
                "source_pcp_sequence_parallel": context.sequence_parallel,
                "source_pcp_row_order": ("data_then_context_then_tensor_lane_then_local_row_including_padding"
                    if context.moe_sequence_parallel else "data_then_context_then_local_row_including_padding"),
                "source_pcp_routing_payload": "hidden_weights_ids",
                "source_tensor_parallel_size": self.tp_size,
                "source_padding_routing": "declared_routing_for_physical_rows_including_padding_not_observed_topk"})
            reduced = context.expert_group.call_variable(self.prefix + ":ep-combine", self.trace, partial,
                pool_name=self.pool, config=context.combine, rows_by_rank=partitions,
                row_shape=(self.model.hidden_size,), dtype="bf16", moe_invocation_id=self.invocation_id,
                group_dimension="expert", **hidden_graph_service)
            if not rows:
                return None
            if context.cuda_v1_graph_mode is not None:
                output = self.trace.tensor(self.prefix + ":ep-combine-output", reduced.shape, reduced.dtype)
            if context.cuda_v1_graph_mode is not None or self.pcp_cutlass:
                reduced = self.combine_copy(reduced, output, torch213_copy=True)
            result = self.add(shared_output, reduced)
            if context.moe_sequence_parallel and not context.sequence_parallel:
                result = context.gather_moe_output(self.trace, result,
                    pool=self.pool, name=self.prefix + ":moe-sp-restore")
            return result
        def dispatch(name, tensor, width, dtype, *, controls=()):
            return context.group.call_variable(self.prefix + ":pcp-dispatch-" + name, self.trace, tensor,
                pool_name=self.pool, config=context.dispatch, rows_by_rank=self.rows_by_rank,
                row_shape=(width,), dtype=dtype, group_dimension=self.cp_dimension, controls=controls)
        if self.enable_expert_parallel:
            shared_output = self.shared_experts(hidden_states)
            local_weights, local_ids = self.router(hidden_states, logits)
            # AgRsAll2AllManager.dispatch submits the three payloads together.
            dispatched = dispatch("hidden", hidden_states, self.model.hidden_size, "bf16",
                controls=(local_weights, local_ids) if self.pcp_cutlass else ())
            weights = dispatch("weights", local_weights, self.model.num_experts_per_tok, "fp32")
            ids = dispatch("ids", local_ids, self.model.num_experts_per_tok, "int32")
        else:
            if rows:
                dispatched = dispatch("hidden", hidden_states, self.model.hidden_size, "bf16") if context.group is not None else hidden_states
                dispatched_logits = dispatch("logits", logits, self.model.num_experts, "fp32") if context.group is not None else logits
                shared_output = self.shared_experts(hidden_states)
                weights, ids = self.router(dispatched, dispatched_logits)
            else:
                dispatched = weights = ids = shared_output = None
            if context.data_group is not None:
                def data_dispatch(name, tensor, width, dtype):
                    return context.data_group.call_variable(self.prefix + ":dp-dispatch-" + name,
                        self.trace, tensor, pool_name=self.pool, config=context.dispatch,
                        rows_by_rank=self.data_rows, row_shape=(width,), dtype=dtype,
                        group_dimension="data")
                if self.refined_block is not None:
                    # ModularKernel allocates empty_like before prepare. The
                    # four source tensors remain live through grouped dispatch.
                    output = self.trace.tensor(self.prefix + ":combine-output", dispatched.shape, "bf16")
                    local_x, local_scales = self._quantize_input(dispatched, weights, ids)
                    local_weights, local_ids = weights, ids
                    dispatched = data_dispatch("hidden", local_x, self.model.hidden_size, "fp8")
                else:
                    dispatched = data_dispatch("hidden", dispatched, self.model.hidden_size, "bf16")
                weights = data_dispatch("weights", weights, self.model.num_experts_per_tok, "fp32")
                ids = data_dispatch("ids", ids, self.model.num_experts_per_tok, "int32")
                if self.refined_block is not None:
                    scales = data_dispatch("scales", local_scales, self.model.hidden_size // self.refined_block, "fp32")
                    del local_x, local_scales
        partial = (self.routed_experts(dispatched, weights, ids) if self.refined_block is None else
            self.routed_experts(dispatched, weights, ids, scales=scales, workspace=self.workspace))
        producer = self.trace._writers[partial.view.allocation_id]
        node = self.trace._nodes[producer]
        self.trace._nodes[producer] = node.with_attributes({**node.attributes, **self.fp8_source,
            "source_pcp_physical_rows": self.rows_by_rank,
            "source_pcp_row_order": ("data_then_context_then_local_row_including_padding"
                if context.data_group is not None else "context_then_local_row_including_padding"),
            "source_pcp_data_rows": self.data_rows,
            "source_pcp_request_rows": context.request_rows_by_data_rank,
            "source_pcp_routing_payload": ("hidden_weights_ids_scales" if self.refined_block is not None
                else "hidden_weights_ids" if self.enable_expert_parallel else "hidden_logits"),
            "source_tensor_parallel_size": self.tp_size,
            "source_padding_routing": "declared_routing_for_physical_rows_including_padding_not_observed_topk"})
        if context.data_group is not None:
            partial = context.data_group.call_variable(self.prefix + ":dp-combine", self.trace, partial,
                pool_name=self.pool, config=context.combine, rows_by_rank=self.data_rows,
                row_shape=(self.model.hidden_size,), dtype="bf16", moe_invocation_id=self.invocation_id,
                group_dimension="data")
        if not rows:
            return None
        reduced = (context.group.call_variable(self.prefix + ":pcp-combine", self.trace, partial,
            pool_name=self.pool, config=context.combine, rows_by_rank=self.rows_by_rank,
            row_shape=(self.model.hidden_size,), dtype="bf16", moe_invocation_id=self.invocation_id,
            group_dimension=self.cp_dimension) if context.group is not None else partial)
        if self.refined_block is not None or self.pcp_cutlass:
            reduced = self.combine_copy(reduced, output, torch213_copy=True)
        result = self.add(shared_output, reduced)
        if self.enable_expert_parallel and self.tp_size > 1:
            if (context.tensor_group is None or len(context.tensor_group.traces) != self.tp_size
                    or context.tensor_collective is None or context.tensor_collective.operation != "all_reduce"):
                raise ValueError("PCP EP Runner final all-reduce requires its complete ordinary TP group")
            result = context.tensor_group.call(self.prefix + ":runner-all-reduce", result,
                pool_name=self.pool, config=context.tensor_collective, inplace=False,
                moe_invocation_id=self.invocation_id)
        return result


class GLMPCPMoE:
    """DeepseekV2MoE row-preserving wrapper around the PCP Runner."""

    def __init__(self, trace, model, pool, prefix, *, context, layer_index, tp_size,
                 resolution, invocation_id, expert_parallel_size=1, expert_rank=0, startup_moe_workspace=None):
        self.experts = GLMPCPMoERunner(trace, model, pool, prefix, context=context,
            layer_index=layer_index, tp_size=tp_size, resolution=resolution,
            invocation_id=invocation_id, expert_parallel_size=expert_parallel_size, expert_rank=expert_rank,
            startup_moe_workspace=startup_moe_workspace)

    def __call__(self, hidden_states):
        if hidden_states is None:
            return self.experts(hidden_states=None, router_logits=None)
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view_as_shape(num_tokens, hidden_dim)
        output = self.experts(hidden_states=hidden_states, router_logits=hidden_states)
        # The explicit SP path reduces this very output before narrowing
        # the norm input. Keep the producer port for the PP frontier check.
        if output.trace.token_layout is not None and output.shape == (num_tokens, hidden_dim):
            return output
        return output.view_as_shape(num_tokens, hidden_dim)
