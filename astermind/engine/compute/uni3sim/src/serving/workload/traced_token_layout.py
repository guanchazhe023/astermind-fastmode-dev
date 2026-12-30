"""Bind distributed token views to the existing rank-local source operators."""

from dataclasses import asdict, dataclass, replace
from itertools import accumulate, groupby
from math import prod

from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_lane

from .traced_forward import ForwardCollectiveGroup, _SourceAxis
from .traced_operators import (
    SymbolicAttentionStateMerge, SymbolicCopy, SymbolicFillZero, SymbolicGather, SymbolicOperator,
)
from .step_operator_graph import OperatorType


@dataclass(frozen=True)
class ContextPorts:
    """Balanced PCP prefill has two mirrored chunks. Decode is replicated."""
    chunk: int | _SourceAxis
    prefill: bool
    real_rows_by_rank: tuple
    input_ids: _SourceAxis | None

    @property
    def local_start(self):
        # The declared single decode query begins at the first local row.
        return 0

    @property
    def rows(self):
        return self.chunk * 2 if self.prefill else self.chunk


def token_group(traces, namespace, program, step, input_ids, graph_shape, read_slots=None, *,
                external_groups=None, joined_subgroups=None, dummy_rows=None, price_declared_tp_ring=False, source_rows=None, context_ports=None,
                transfer_shards=None, model_execution_version=None):
    """Join each physical group once, including overlapping TP, SP, PCP and DCP."""
    from .traced_glm_pcp import context_model_rows

    by_rank = {trace.rank: trace for trace in traces}
    stage = tuple(by_rank)
    groups = {}
    for trace in traces:
        rank = program.ranks[trace.rank]
        for dimension in ("tensor", "sequence", "context", "decode_context"):
            members = rank.groups[dimension]
            if len(members) > 1 and members != stage and members not in groups:
                local = tuple(by_rank[i] for i in members)
                if external_groups is not None:
                    # Independent EP joins these at the outer group, once.
                    groups[members] = external_groups[members]
                    if groups[members].traces != local:
                        raise ValueError("sequence subgroup must share the active expert traces")
                else:
                    groups[members] = ForwardCollectiveGroup(local, namespace=f"{namespace}:{dimension}-{members[0]}")
    if joined_subgroups is not None:
        # A DP graph registers all TP/SP/DCP communicators as direct siblings.
        joined_subgroups.extend(groups.values())
    # SP changes the token layout. The stage's original tensor group still
    # uses the declared TP service for its own reductions and gathers.
    root = ForwardCollectiveGroup(traces, namespace=namespace, price_declared_tp_ring=price_declared_tp_ring,
                                  subgroups=tuple(groups.values()) if external_groups is None and joined_subgroups is None else ())
    groups[root.participants] = root
    config = program.pool.parallel_plan.config
    context = None
    if source_rows is not None:
        if step is not None or dummy_rows is not None or any(trace._sequence_ports is None for trace in traces):
            raise ValueError("token layout declaration requires open sequence ports")
        rows, context = source_rows, context_ports
    elif dummy_rows is not None:
        if (step is not None or graph_shape is not None or read_slots is not None or input_ids is not None
                or type(dummy_rows) is not int or dummy_rows <= 0):
            raise ValueError("idle sequence shards require only a positive physical row count")
        rows = dummy_rows
    else:
        rows = step.token_count if graph_shape is None else graph_shape.model_input_tokens
    if source_rows is None and dummy_rows is None and (config.context_parallel_size > 1 or config.decode_context_parallel_size > 1
            and any(request.phase == "decode" for request in step.requests)):
        context = context_model_rows(step, input_ids, config.context_parallel_size, graph_shape=graph_shape)
        rows = context.physical_rows
    if read_slots is not None:
        read_slots = {r.request_id: slots for r, slots in zip(step.requests, read_slots, strict=True)}
        for request in step.requests:
            slots = read_slots[request.request_id]
            if (not isinstance(slots, tuple) or len(slots) != request.computed_tokens + request.scheduled_tokens
                    or any(type(slot) is not int or slot < 0 for slot in slots)):
                raise ValueError("context attention requires each request's complete KV slot history")
    for trace in traces:
        trace.token_layout = TokenLayout(program, trace, groups, rows, context, read_slots, graph_shape,
            transfer_shards=transfer_shards, model_execution_version=model_execution_version)
    return root


@dataclass(frozen=True)
class MLAReplicaContext:
    traces: tuple
    tensor_groups: tuple
    distribution_groups: dict
    layouts: dict
    rows: tuple
    rank: int
    resolutions: tuple
    invocations: tuple
    expert_size: int
    moe_sequence_parallel: bool


def mla_context_workspace_rows(max_model_len, alignment=1):
    """vLLM context gather budget, rounded down for whole-page continuations."""
    if type(max_model_len) is not int or max_model_len <= 0 or type(alignment) is not int or alignment <= 0:
        raise ValueError("MLA context workspace needs positive length and alignment")
    return min(8 * max_model_len, 65536) // alignment * alignment


def mla_context_chunk_share(workspace, sequences, page):
    """vLLM 0.27.1 shared row budget per nonempty history, in whole pages."""
    if any(type(n) is not int or n < 1 for n in (workspace, sequences, page)):
        raise ValueError("MLA history allocation requires positive workspace, request count and page size")
    share = workspace // sequences // page * page
    if not share:
        raise ValueError("MLA context workspace cannot hold one page per history")
    return share


def mla_dispatch_rows(work_rows, layouts, sources, tp, moe_sp):
    cp = len(layouts[sources[0]].groups["context"])
    counts = tuple(work_rows[c.data * cp + c.context] for c in
                   (layouts[rank].coordinates for rank in sources))
    return tuple(-(-count // tp) for count in counts) if moe_sp else counts


def replica_layouts(model, pool):
    """Compiled ranks own every lane. Standalone traces use the same layout derivation."""
    from astermind.engine.compute.uni3sim.src.serving.parallelism.tensor_layout import rank_layouts
    from .traced_models import _SOURCE_PLACEMENT

    scope = _SOURCE_PLACEMENT.get()
    if scope is None:
        return None, {layout.physical_rank: layout for layout in rank_layouts(pool, model)}
    program = scope[0].pools[pool.name]
    if program.pool is not pool or scope[0].model is not model or set(program.ranks) != set(pool.ranks):
        raise ValueError("replica groups require the current compiled ranks, model and pool")
    return program, program.ranks


def mla_replica_groups(model, pool, step, traces, requests, moe_sp, version):
    """Bind ordinary MLA replicas to the same TP, SP and expert lanes as the program."""
    config = pool.parallel_plan.config
    program, layouts = replica_layouts(model, pool)
    explicit = config.sequence_parallel_size > 1 and not moe_sp
    if explicit and (program is None or not program.operations):
        raise ValueError("MLA sequence shards require a compiled CompiledOperatorProgram")
    by_rank = {trace.rank: trace for trace in traces}
    tensor, distribution, subgroups = {}, {}, []
    for rank in pool.ranks:
        layout = layouts[rank]
        coord = layout.coordinates
        key = coord.data, coord.pipeline
        if config.tensor_parallel_size > 1 and key not in tensor:
            namespace = f"{step.step_id}:dp{coord.data}:stage{coord.pipeline}:tp"
            members = layout.groups["tensor"]
            local = tuple(by_rank[r] for r in members)
            if explicit:
                queue = requests[coord.data]
                active = replace(step, requests=tuple(queue), finished_request_ids=(),
                                 preempted_request_ids=()) if queue else None
                tensor[key] = token_group(local, namespace, program, active, None, None,
                    joined_subgroups=subgroups, dummy_rows=None if queue else 1, model_execution_version=version)
                for trace in local:
                    if trace.token_layout.shards_decode:
                        trace.mla_decode_layout = trace.token_layout
            else:
                tensor[key] = ForwardCollectiveGroup(local, namespace=namespace)
        sources = layout.groups["expert" if moe_sp else "data"]
        if sources not in distribution:
            lane = 0 if moe_sp else coord.tensor
            distribution[sources] = ForwardCollectiveGroup(tuple(by_rank[r] for r in sources),
                namespace=f"{step.step_id}:stage{coord.pipeline}:distribution{lane}")
    decode = () if explicit else replica_decode_groups(pool, step, traces, tensor.values(), version)
    joined = ForwardCollectiveGroup(traces, namespace=f"{step.step_id}:joined",
        subgroups=(*tensor.values(), *decode, *subgroups, *distribution.values()))
    return layouts, tensor, distribution, joined


def replica_decode_groups(pool, step, traces, groups, version):
    """Join decode lanes within each active queue, preserving existing TP/PCP groups."""
    from .traced_glm_pcp import context_model_rows
    from .traced_models import _SOURCE_PLACEMENT

    config = pool.parallel_plan.config
    if config.decode_context_parallel_size == 1 or not any(r.phase == "decode" for r in step.requests):
        return ()
    program = _SOURCE_PLACEMENT.get()[0].pools[pool.name]
    by_rank = {trace.rank: trace for trace in traces}
    joined = {group.participants: group for group in groups}
    extra = []
    contexts = {}
    for trace in traces:
        rank = program.ranks[trace.rank]
        owner = rank.coordinates.data if config.data_parallel_size > 1 else 0
        if owner not in contexts:
            # Queue-local attention reads only scheduled rows. Completion and
            # preemption belong to the original scheduler batch, across all queues.
            requests = (step.requests if config.data_parallel_size == 1 else
                        tuple(r for r in step.requests if r.data_parallel_rank == owner))
            context = None
            if any(r.phase == "decode" for r in requests):
                local = (step if requests is step.requests else replace(step, requests=requests,
                    finished_request_ids=(), preempted_request_ids=()))
                context = context_model_rows(local, None, config.context_parallel_size)
            contexts[owner] = context
        context = contexts[owner]
        if context is None:
            continue
        members = rank.groups["decode_context"]
        if members not in joined:
            joined[members] = ForwardCollectiveGroup(tuple(by_rank[r] for r in members),
                namespace=f"{step.step_id}:decode-{members[0]}")
            extra.append(joined[members])
        # DP sources already own their MoE sequence and prefill layouts.
        trace.mla_decode_layout = TokenLayout(program, trace, joined, context.physical_rows, context, None, None,
                                               model_execution_version=version, attention_only=True)
    return tuple(extra)


class TokenLayout:
    """Step-local handles. Only the compiled operands decide row ownership."""

    ordered_context = False

    def __init__(self, program, trace, groups, rows, context, read_slots, graph_shape, *,
                 model_execution_version, transfer_shards=None, attention_only=False):
        self.model_execution_version = model_execution_version
        self.transfer_shards = transfer_shards
        self.program = program
        self.rank = program.ranks[trace.rank]
        self.trace = trace
        self.groups = groups
        self.rows = rows
        self.pool = program.pool
        self.gather = self.pool.collective_for("all_gather")
        self.context = context
        self.read_slots = read_slots
        self._decode_slots = None
        self._validated_slots = None
        self.local_views = set()
        # A narrowed view has its own leading axis and offset. Both are
        # expressed in rows of the original tensor, before flattening.
        self.sequence_slices = {}
        self.sequence_writes = {}
        trace._sequence_local_views = self.local_views
        self.prefill_slots = None
        self.decode_slot_port = None
        self.has_prefill = context.prefill if isinstance(context, ContextPorts) else context is not None and any(
            c.phase == "prefill" for chunks in context.chunks_by_rank for c in chunks)
        # Replicated decode uses ordinary Q1 attention, including FULL
        # metadata, if the rank already owns the complete key interval.
        self.full_decode = (not self.has_prefill and graph_shape is not None
            and graph_shape.runtime_mode == "FULL" and len(self.rank.groups["decode_context"]) == 1)
        tensor = self.rank.groups["tensor"]
        self.tensor_group = groups[tensor] if len(tensor) > 1 else None
        self.lane = self.rank.coordinates.context
        if isinstance(context, ContextPorts):
            if rows != context.rows:
                raise ValueError("context declaration requires whole local query rows")
            self.input_ids, self.positions = context.input_ids, None
            self.chunks = ()
            self.decodes = () if context.prefill else (context,)
            self.decode_rows = () if context.prefill else (0,)
        else:
            self.positions = None if context is None else context.positions_by_rank[self.lane]
            self.input_ids = None if context is None else context.input_ids_by_rank[self.lane]
        if context is not None and not isinstance(context, ContextPorts):
            self.chunks = context.chunks_by_rank[self.lane]
            self.decodes = tuple(c for c in self.chunks if c.phase == "decode")
            self.decode_rows = tuple(c.local_start for c in self.decodes)
            self.decode_intervals = tuple(self.rank.decode_interval(c.context_tokens) for c in self.decodes)
            if self.has_prefill and len(self.rank.groups["context"]) > 1:
                # Gather only prefill plus trailing padding. Index the same
                # original rows as the final hidden restore, minus decode copies.
                decode = set(self.decode_rows)
                self.send_rows = tuple(i for i in range(rows) if i not in decode)
                prefill = [None] * len(context.hidden_restore_indices)
                for lane, chunks in enumerate(context.chunks_by_rank):
                    offset = lane * len(self.send_rows)
                    for chunk in chunks:
                        if chunk.phase == "prefill":
                            start = chunk.original_row_start
                            prefill[start:start + chunk.rows] = range(offset, offset + chunk.rows)
                            offset += chunk.rows
                self.prefill_rows = tuple(i for i, index in enumerate(prefill) if index is not None)
                self.prefill_restore = tuple(prefill[i] for i in self.prefill_rows)
        self.sequence = not attention_only and len(self.rank.groups["sequence"]) > 1
        self.sequence_output = False
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
        self.sm90_source = (model_execution_version == "vllm_0_30_0"
            and HWSpec.source_contract_supported("h200_partial_source_programs", self.pool.hardware_id))
        if not self.sequence:
            return
        layer = self.rank.layer_range[0]
        shards = [op.outputs[0].shard for op in program.operations[trace.rank, layer, "norm"]
                  if op.outputs[0].shard.layout.layout == "sequence"]
        if not shards:
            raise ValueError("SP requires a compiled sequence norm output")
        shard = shards[0]
        if any(other.lane != shard.lane or other.layout.degree != shard.layout.degree for other in shards):
            raise ValueError("local norms must agree on sequence row ownership")
        members = self.rank.groups["sequence"]
        if shard.layout.degree != len(members) or members[shard.lane] != trace.rank:
            raise ValueError("sequence shard must own its compiled group lane")
        self.sequence_shard = shard
        if type(rows) is _SourceAxis:
            self.width = rows // shard.layout.degree
            self.start = shard.lane * self.width if shard.lane else 0
            self.stop = (shard.lane + 1) * self.width
        else:
            self.start, self.stop = shard.sequence_interval(rows)
            self.width = -(-rows // shard.layout.degree)

    def shard(self, hidden, name):
        """Narrow a replicated sum. Materialize and zero only a short final shard."""
        if not self.sequence:
            return hidden
        if hidden.shape[0] != self.rows:
            raise ValueError(f"{name}: expected all {self.rows} rows before SP")
        live = self.stop - self.start if type(self.width) is int else self.width
        if live == self.width:
            local = hidden.narrow(0, self.start, live)
            self.local_views.add(local.view.view_id)
            self.sequence_slices[local.view.view_id] = ("L", "sequence_start", hidden.view.offset_bytes)
            return local
        padded = self.trace.tensor(self.trace.unique_name(name + ":padded"),
            (self.width, *hidden.shape[1:]), hidden.dtype)
        if live:
            # vLLM 0.30 pins Torch 2.13. Preserve the actual narrowed views
            # so the copy selector can distinguish dense and strided rows.
            source = hidden.narrow(0, self.start, live)
            destination = padded.narrow(0, 0, live)
            self.sequence_slices[source.view.view_id] = ("sequence_live", "sequence_start", hidden.view.offset_bytes)
            self.sequence_slices[destination.view.view_id] = ("sequence_live", None, 0)
            SymbolicCopy(self.trace, name + ":copy", self.pool.name)(
                source, destination, torch213_copy=self.sm90_source)
            self.sequence_writes[self.trace._writers[padded.view.allocation_id]] = "sequence_live"
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
        tail = padded.narrow(0, live, self.width - live)
        self.sequence_slices[tail.view.view_id] = ("sequence_pad", "sequence_live", 0)
        SymbolicFillZero(self.trace, name + ":pad", self.pool.name)(
            tail,
            torch213_fill=HWSpec.source_contract_supported(
                "pytorch_2_13_sm90_contiguous_fill_launch", self.pool.hardware_id),
            controls=(hidden,))
        self.sequence_writes[self.trace._writers[padded.view.allocation_id]] = "sequence_pad"
        self.local_views.add(padded.view.view_id)
        return padded

    def _transfer_shard(self, edge):
        if self.transfer_shards is None:
            return edge.payload.for_rank(self.rank)
        return self.transfer_shards[self.trace.rank, id(edge)]

    def restore(self, hidden, name, layer, role, *, packed_streams=1):
        if type(packed_streams) is not int or not self.sequence and packed_streams != 1:
            raise ValueError("packed streams require a sequence gather")
        if not self.sequence:
            return hidden
        op = self.program.operation(self.trace.rank, layer, role)
        edge, = (edge for edge in op.incoming if edge.dimension == "sequence")
        target = self._transfer_shard(edge)
        expected = edge.value.shape[1:]
        if packed_streams != 1:
            # K3 packs target and three auxiliary hidden states before its
            # final SP gather. Sequence ownership is identical for all four.
            if (packed_streams != 4 or role != "select" or layer is not None or len(expected) != 1
                    or self.model_execution_version != "vllm_0_30_0"):
                raise ValueError("packed sequence gather requires the four K3 output streams")
            expected = (packed_streams * expected[0],)
        if ((target.lane != self.sequence_shard.lane or target.layout.degree != self.sequence_shard.layout.degree)
                or type(self.rows) is int and target.sequence_interval(self.rows) != (self.start, self.stop)
                or hidden.shape != (self.width, *expected)):
            raise ValueError(f"{name}: incompatible sequence gather")
        return self.exchange(edge, hidden, name).narrow(0, 0, self.rows)

    def exchange(self, edge, tensor, name, *, dim=0):
        members = self.rank.groups[edge.dimension]
        if (edge.operation != "all_gather" or members not in edge.groups
                or edge.value.dtype != tensor.dtype):
            raise ValueError(f"{name}: token exchange disagrees with the compiled transfer")
        if not tensor.is_contiguous:
            tensor = SymbolicGather(self.trace, name + ":pack", self.pool.name)(
                tensor, tensor.shape[0], contiguous_slice=True)
            # Bind before the source graph is frozen, including retained MLA programs.
            if self.sm90_source and tensor.dtype in ("bf16", "fp16"):
                writer = self.trace._writers[tensor.view.allocation_id]
                SymbolicGather.bind_pack_views(self.trace, self.trace._nodes[writer])
        return self.groups[members].call(name, tensor, pool_name=self.pool.name,
            config=self.gather, inplace=False, dim=dim, group_dimension=edge.dimension)

    def receive(self, tensor, role):
        """Record the actual worker-buffer slice and any last-lane materialization."""
        if not self.sequence:
            return tensor
        local = self.shard(tensor, "receive:sp-" + role)
        writer = self.trace._writers[tensor.view.allocation_id]
        copy = self.trace._nodes[writer]
        self.trace._nodes[writer] = copy.with_attributes({**copy.attributes,
            "sequence_receive": (asdict(tensor.view), asdict(local.view), self.start, self.stop,
                                 self.trace._writers[local.view.allocation_id])})
        return local

    def _pipeline_edges(self, role):
        layer = self.rank.layer_range[1] - 1
        producer = ("residual" if role == "residual" else
                    "combine" if (self.trace.rank, layer, "combine") in self.program.operations else "down_proj")
        return (edge for op in self.program.operations[self.trace.rank, layer, producer]
                for edge in op.outgoing)

    def pipeline_streams(self, tensor, role="hidden_states"):
        if role not in ("hidden_states", "pre_mix"):
            raise ValueError("mHC pipeline role must be hidden_states or pre_mix")
        operation_role = "hc_post" if role == "hidden_states" else "hc_pre"
        edges = tuple(edge for op in self.program.operations[self.trace.rank, self.rank.layer_range[1] - 1, operation_role]
                      for edge in op.outgoing if edge.dimension == "sequence" and edge.timing == "after"
                      and (role == "hidden_states" or edge.value is op.outputs[-1].value))
        if len(edges) != 1:
            raise ValueError("mHC pipeline requires one declared sequence restore edge per stream")
        edge = edges[0]
        if tensor.shape != (self.width, *edge.value.shape[1:]):
            raise ValueError("mHC pipeline requires the complete local stream bundle")
        name = "send:streams-all-gather" if role == "hidden_states" else "send:pre-mix-all-gather"
        return self.exchange(edge, tensor, name).narrow(0, 0, self.rows)

    def pipeline_blocks(self, prefix, blocks):
        """The source adds the two prefix terms before sending, and packs
        all inherited and newly written blocks in a single row-major arena.
        Both use the compiled sequence lane of the local residual output.
        """
        shard = self.sequence_shard
        members = self.rank.groups["sequence"]
        if (shard.sequence_interval(self.rows) != (self.start, self.stop)
                or prefix.shape != (self.width, *shard.layout.value.shape[1:])
                or len(blocks.shape) != 3 or blocks.shape[::2] != prefix.shape or blocks.dtype != prefix.dtype
                or prefix.dtype != shard.layout.value.dtype):
            raise ValueError("hybrid pipeline requires matching sequence prefix and block rows")

        def gather(tensor, role, controls):
            return self.groups[members].call("send:" + role + "-all-gather", tensor,
                pool_name=self.pool.name, config=self.gather, inplace=False, dim=0,
                group_dimension="sequence", controls=controls).narrow(0, 0, self.rows)

        # Complete the dictionary before the hidden send, including all
        # historical block writes. The collectives share an ordered stream.
        full_blocks = gather(blocks, "blocks", (prefix,))
        return gather(prefix, "prefix", (full_blocks,)), full_blocks

    def pipeline_restore(self, tensor, role):
        edge, = (e for e in self._pipeline_edges(role) if e.dimension == "sequence")
        return self.exchange(edge, tensor, f"send:{role}-all-gather").narrow(0, 0, self.rows)

    def pipeline_slice(self, role, shape):
        peer = self.rank.groups["pipeline"][self.rank.coordinates.pipeline + 1]
        layer = self.rank.layer_range[1]
        if (peer, layer, "attention_residual") in self.program.operations:
            # The two terms of the incoming prefix use the very same lane.
            # The block arena interleaves one hidden row per received block.
            blocks = role == "residual"
            consumer = "attention_residual" if blocks else "residual"
            edges = tuple(e for op in self.program.operations[peer, layer, consumer]
                          for e in op.incoming if e.operation == "send_recv")
            count = shape[1] if blocks else 2
            if len(edges) != count or len(shape) != (3 if blocks else 2):
                raise ValueError("hybrid pipeline must carry both prefix terms and every completed block")
            lanes = {e.payload.for_rank(self.rank).flat_interval((self.rows, shape[-1])) for e in edges}
            if (shape[0] != self.rows or len(lanes) != 1
                    or any((self.trace.rank, peer) not in e.groups for e in edges)):
                raise ValueError("hybrid pipeline terms require identical PP lanes")
            start, end = lanes.pop()
            return (start * count, (end - start) * count) if blocks else (start, end - start)
        if (peer, layer, "hc_pre") in self.program.operations:
            consumer_role = ("engram" if role == "hidden_states" and (peer, layer, "engram") in self.program.operations
                             else "hc_pre")
            input_index = 1 if role == "pre_mix" else 0
            edges = tuple(edge for op in self.program.operations[peer, layer, consumer_role]
                          for edge in op.incoming if edge.operation == "send_recv"
                          and edge.value is op.inputs[input_index].value)
            if len(edges) != 1:
                raise ValueError(f"delayed pipeline input {role} is missing its exact stream transfer")
            edge = edges[0]
        else:
            edge, = (e for e in self._pipeline_edges(role) if e.operation == "send_recv")
        if (self.trace.rank, peer) not in edge.groups:
            raise ValueError("pipeline transfer is missing a source/destination pair")
        shard = self._transfer_shard(edge)
        if shape[0] != self.rows:
            raise ValueError("pipeline payload requires the current physical rows")
        if type(shape[0]) is _SourceAxis:
            if edge.payload.layout != "flat" or edge.value.shape != ("T", *shape[1:]):
                raise ValueError("symbolic pipeline payload requires the declared tensor width")
            start, length, _ = pipeline_lane(prod(shape), edge.payload.degree, shard.lane)
        else:
            start, length, _ = shard.pipeline_slice(shape)
        return start, length

    def restore_context(self, hidden):
        if self.context is None or len(self.rank.groups["context"]) == 1 or not self.has_prefill:
            return hidden
        select = self.program.operation(self.trace.rank, None, "select")
        edge, = (edge for edge in select.incoming if edge.dimension == "context" and edge.phase == "prefill")
        gathered = self.exchange(edge, hidden, "pcp-hidden-gather")
        if isinstance(self.context, ContextPorts):
            return SymbolicGather(self.trace, "pcp-hidden-restore", self.pool.name)(
                gathered, self.trace._sequence_ports.rows, indices=_SourceAxis("restore"))
        indices = self.context.hidden_restore_indices
        return SymbolicGather(self.trace, "pcp-hidden-restore", self.pool.name)(
            gathered, len(indices), indices=indices)

    def validate_cache(self, attn):
        if self._validated_slots is not None and self._validated_slots is attn.slot_mapping:
            return
        if len(attn.slot_mapping) != len(self.context.hidden_restore_indices):
            raise ValueError("context cache writes must cover every original query")
        for lane, chunks in enumerate(self.context.chunks_by_rank):
            view = self.program.ranks[self.rank.groups["context"][lane]]
            for chunk in chunks:
                if (chunk.query_offset, chunk.query_offset + chunk.rows) not in view.query_intervals(
                        chunk.context_tokens - chunk.computed_tokens, chunk.phase):
                    raise ValueError("PCP query does not belong to its compiled rank")
                start = chunk.original_row_start
                if self.read_slots is not None:
                    slots = self.read_slots[chunk.request_id]
                    if max(slots) >= attn.cache.shape[1] or (
                            slots[chunk.absolute_start:chunk.absolute_start + chunk.rows]
                            != attn.slot_mapping[start:start + chunk.rows]):
                        raise ValueError("context KV history disagrees with the arena or cache writes")
                else:
                    base = chunk.cache_base + chunk.absolute_start
                    if attn.slot_mapping[start:start + chunk.rows] != tuple(range(base, base + chunk.rows)):
                        raise ValueError("context attention requires the original logical KV arena")
        self._validated_slots = attn.slot_mapping

    def decode_slots(self, chunks, capacity):
        """Only materialize indices for a real cache pack, once for all layers."""
        if self._decode_slots is None:
            if self.read_slots is None and sum(c.context_tokens for c in chunks) == capacity:
                self._decode_slots = ()
            else:
                slots = tuple(i for c in chunks for i in (
                    range(c.cache_base, c.cache_base + c.context_tokens) if self.read_slots is None
                    else self.read_slots[c.request_id]))
                self._decode_slots = (() if len(slots) == capacity
                    and all(i == slot for i, slot in enumerate(slots)) else slots)
        return self._decode_slots

    @property
    def shards_decode(self):
        return (len(self.rank.groups["decode_context"]) > 1 and self.context is not None
                and bool(self.decodes))

    def for_chunks(self, chunks):
        """The BF16 PCP provider runs each query chunk separately."""
        from copy import copy
        selected = tuple(c for c in chunks if c.phase == "decode")
        if not selected:
            return None
        if selected == self.decodes:
            return self
        layout = copy(self)
        layout.decodes = selected
        layout.decode_intervals = tuple(self.rank.decode_interval(c.context_tokens) for c in selected)
        return layout

    def _decode_runs(self):
        for empty, group in groupby(range(len(self.decodes)),
                                    key=lambda i: self.decode_intervals[i][0] == self.decode_intervals[i][1]):
            indices = tuple(group)
            yield empty, indices[0], len(indices)

    def _intervals(self, start, count):
        chunks = self.decodes[start:start + count]
        return {"context_request_ids": tuple(c.request_id for c in chunks),
                "context_query_starts": tuple(c.absolute_start for c in chunks),
                "context_key_intervals": self.decode_intervals[start:start + count],
                "context_participants": self.rank.groups["decode_context"]}

    def sparse_index(self, operator, query, weights):
        """At K >= history the union of local top-K sets is the exact causal set.

        Each prepared scorer and remapper sees one complete logical interval.
        Preserve the FP8 scorer, its own INT32 row buffer and the shared-layer
        dependency. A global top-K cutoff would require cross-rank selection.
        """
        from .traced_operators import SymbolicDSAIndexer

        n = len(self.decodes)
        if (operator.q_lens[:n] != (1,) * n or operator.kv_lens[:n] != tuple(c.context_tokens for c in self.decodes)
                or max(operator.kv_lens[:n]) > operator.model.index_topk):
            raise ValueError("DCP sparse indexer requires a fully selected Q1 decode prefix")

        def score(start, count, queries, histories, phases, context):
            scorer = SymbolicDSAIndexer(self.trace, operator.name, self.pool.name, operator.model,
                q_lens=queries, kv_lens=histories, request_phases=phases, cache=operator.cache,
                topk_buffer=operator.topk_buffer.narrow(0, start, count), selection_source="declared_causal_topk",
                prefill_attention_source=(None if context is not None and not operator.pcp_replicated_cache
                                          else operator.prefill_attention_source), workspace=operator.workspace,
                source_max_model_len=operator.max_model_len, pcp_replicated_cache=operator.pcp_replicated_cache)
            scorer._score(query.narrow(0, start, count), weights.narrow(0, start, count), context=context)

        for empty, start, count in self._decode_runs():
            if not empty:
                context = self._intervals(start, count)
                score(start, count, (1,) * count, tuple(b - a for a, b in context["context_key_intervals"]),
                      ("decode",) * count, context)
        if n < query.shape[0]:
            score(n, query.shape[0] - n, operator.q_lens[n:], operator.kv_lens[n:], operator.phases[n:], None)
        return operator.topk_buffer.narrow(0, 0, query.shape[0])

    def project_mqa(self, layer, operator, query, slots, up, output):
        """A Q1 source may interleave single-token prefills with decode."""
        from .traced_operators import SymbolicMLALatentDecode

        rows = query.shape[0]
        if (operator.q_lens != (1,) * rows or len(self.chunks) < rows
                or any(c.local_start != i or c.rows != 1 for i, c in enumerate(self.chunks[:rows]))):
            raise ValueError("MLA decode needs one source row for each Q1 request")
        for phase, group in groupby(self.chunks[:rows], key=lambda c: c.phase):
            chunks = tuple(group)
            start, count = chunks[0].local_start, len(chunks)
            run = SymbolicMLALatentDecode(self.trace, operator.name, self.pool.name, heads=operator.heads,
                kv_lens=operator.kv_lens[start:start + count], cache=operator.cache,
                source_profile=operator.source_profile, source_batch_invariant=operator.source_batch_invariant)
            operand = query.narrow(0, start, count)
            if phase == "decode":
                latent = self.for_chunks(chunks).latent_attention(layer, run, operand, slots[start:start + count])
            else:
                latent, _ = run(operand)
            up(latent.transpose(0, 1), out=output.narrow(0, start, count).transpose(0, 1))

    def latent_attention(self, layer, operator, query, slots=None):
        """Bind absorbed MLA on post-append cache replicas, before the V up-projection."""
        from .traced_operators import SymbolicMLALatentDecode, SymbolicDSASparseAttention

        op = self.program.operation(self.trace.rank, layer, "attention")
        rows = len(self.decodes)
        heads = op.decode_inputs[0].shape[1]
        local_heads = op.outputs[0].shape[1]
        prefix = f"layer-{layer}:attention"
        if self.decodes[0].local_start:
            prefix += f":row-{self.decodes[0].local_start}"
        cache = operator.cache
        sparse = isinstance(operator, SymbolicDSASparseAttention)
        if (op.inputs[2].shape != ("K", query.shape[-1]) or query.dtype != "bf16"
                or any(c.rows != 1 or c.local_start != self.decodes[0].local_start + i
                       for i, c in enumerate(self.decodes))
                or sparse != any(x.value.axes == ("query", "selection") for x in op.inputs)
                or sparse and max(operator.kv_lens[:rows]) > operator.model.index_topk
                or op.decode_inputs[0].intervals != op.decode_outputs[0].intervals
                or op.inputs[0].intervals != op.outputs[0].intervals
                or query.shape != (rows, local_heads, 576) or operator.q_lens[:rows] != (1,) * rows
                or operator.kv_lens[:rows] != tuple(c.context_tokens for c in self.decodes)):
            raise ValueError(f"{prefix}: absorbed query or decode histories disagree with the compiled MLA heads")
        # The mathematical graph describes Q and expanded KV. Absorption
        # moves K's head projection to Q. The latent cache itself is shared
        # across heads, so only the concatenated query crosses TP lanes.
        edges = tuple(e for e in op.incoming if e.phase == "decode")
        if heads != local_heads:
            if (tuple(e.value for e in edges) != (op.inputs[0].value, op.inputs[1].value)
                    or edges[0].dimension != edges[1].dimension or edges[0].groups != edges[1].groups
                    or edges[1].operation != "all_gather"):
                raise ValueError(f"{prefix}: missing compiled MLA head exchange")
            query = self.exchange(edges[0], query, prefix + ":dcp-q", dim=1)
        if query.shape != (rows, heads, 576) or (heads == local_heads and edges):
            raise ValueError(f"{prefix}: invalid absorbed MLA query group")

        backing = -(-heads // 64) * 64 if sparse else heads
        output = self.trace.tensor(prefix + ":partial", (rows, backing, 512), query.dtype)
        lse = self.trace.tensor(prefix + ":lse", (rows, backing), "fp32")
        for empty, start, count in self._decode_runs():
            target = output.narrow(0, start, count)
            stats = lse.narrow(0, start, count)
            intervals = self.decode_intervals[start:start + count]
            metadata = {"context_layer": layer, **self._intervals(start, count)}
            # Hybrid state receipts specify only append slots. Never infer
            # physical page IDs for earlier keys from a single write.
            if slots is not None:
                writes = slots[start:start + count]
                if len(writes) != count or any(not 0 <= slot < cache.shape[0] for slot in writes):
                    raise ValueError(f"{prefix}: incomplete MLA append slots")
                metadata["context_write_slots"] = writes
                if not sparse and op.placement.op.variant == "mla":
                    bases = tuple(w - pos for w, pos in zip(writes, metadata["context_query_starts"], strict=True))
                    if min(bases) < 0:
                        raise ValueError("MLA logical cache history precedes its arena")
                    metadata["context_cache_ranges"] = tuple((base + lo, base + hi)
                        for base, (lo, hi) in zip(bases, intervals, strict=True))
            if empty:
                self.empty_attention_state(prefix, start, target, stats, query, cache,
                                           self.model_execution_version, metadata)
                continue
            histories = tuple(hi - lo for lo, hi in intervals)
            operand = query.narrow(0, start, count)
            if sparse:
                operator._group(operand, (1,) * count, histories, "decode", target, stats,
                                offset=start, partition=metadata)
            else:
                partial = SymbolicMLALatentDecode(self.trace, operator.name, self.pool.name, heads=heads,
                    kv_lens=histories, cache=cache, source_profile=operator.source_profile,
                    source_batch_invariant=operator.source_batch_invariant)
                partial(operand, partition=(target, stats, metadata))
        if backing != heads:
            output, lse = output.narrow(1, 0, heads), lse.narrow(1, 0, heads)
        result = self.trace.tensor(prefix + ":merged", (rows, local_heads, 512), query.dtype)
        self.merge_attention_states(op, prefix, output, lse, result, local_heads, packed=True)
        return result

    def empty_attention_state(self, prefix, start, target, stats, query, cache, version, metadata=None):
        SymbolicFillZero(self.trace, prefix + f":zero-{start}", self.pool.name)(
            target, controls=(query, cache))
        fill = SymbolicOperator(self.trace, prefix + f":empty-lse-{start}", self.pool.name)
        node = fill.node(OperatorType.ELEMENTWISE, {"elements": prod(stats.shape)}, stats.dtype, "elementwise",
            {"operation": "fill", "reads": 0, "writes": 1, "source_constant": "-inf",
             "source_component": "dcp_empty_lse", "source_input_layout": "contiguous",
             "source_model_execution_version": version, **({} if metadata is None else metadata)})
        self.trace.call(node, (), shape=stats.shape, dtype=stats.dtype, out=stats, controls=(query, cache))

    def merge_attention_states(self, local, prefix, output, lse, result, local_heads, *, packed=False):
        rows, heads, dim = output.shape
        declared = isinstance(self.context, ContextPorts)
        normalizer, partial = (e for e in local.outgoing if e.phase == "decode")
        if (normalizer.reduction != "logsumexp" or partial.reduction != "softmax_merge"
                or normalizer.value.shape[1] != heads or partial.value is not local.outputs[0].value):
            raise ValueError("DCP requires both the local LSE and the matching normalized output")
        all_lse = self.exchange(normalizer, lse, prefix + ":dcp-lse")
        all_outputs = self.exchange(partial, output, prefix + ":dcp-output")
        # Merge only heads consumed on this rank. Each output projection
        # sees its original TP slice, even for a full TP x PCP exchange.
        lo, hi = local.outputs[0].intervals[0]
        offset = lo - local.decode_outputs[0].intervals[0][0]
        owners = self.rank.groups["decode_context"]
        if hi - lo != local_heads or not 0 <= offset <= heads - local_heads:
            raise ValueError("local TP output is outside the DCP attention heads")
        # Decode-only batches merge in one call per peer. A prefill between
        # two decode rows breaks the destination view into separate runs.
        for delta, run in groupby(enumerate(self.decodes), key=lambda pair: pair[1].local_start - pair[0]):
            batch = tuple(run)
            row, length = batch[0][0], len(batch)

            def state(lane):
                start = lane * rows + row
                return (all_outputs.narrow(0, start, length).narrow(1, offset, local_heads),
                        all_lse.narrow(0, start, length).narrow(1, offset, local_heads).transpose(0, 1))

            # W2 partitions from the left. Lane zero contains the first
            # real key, so each successive merge has a nonempty suffix.
            suffix, suffix_lse = state(0)
            for lane in range(1, len(owners)):
                peer = self.program.ranks[owners[lane]]
                empty = 0 if declared else sum(first == last for first, last in (
                    peer.decode_interval(chunk.context_tokens) for _, chunk in batch))
                name = prefix + f":dcp-merge-{row}-{lane}"
                if lane + 1 == len(owners):
                    out = result.narrow(0, row if packed else row + delta, length).view_as_shape(length, local_heads, dim)
                    out_lse = None
                else:
                    out = self.trace.tensor(name + ":out", suffix.shape, output.dtype)
                    out_lse = self.trace.tensor(name + ":lse", suffix_lse.shape, "fp32")
                binding = None
                if packed:
                    binding = {"context_layer": local.placement.op.layer, "context_peer": lane,
                               "context_request_ids": tuple(chunk.request_id for _, chunk in batch)}
                # The CUDA merge consumes two live latent states and produces
                # only the final output. Intermediate merges must also write LSE.
                cuda_merge = (self.sm90_source and output.dtype == "bf16" and dim == 512
                    and not empty and out_lse is None and out.is_contiguous)
                SymbolicAttentionStateMerge(self.trace, name, self.pool.name)(
                    *state(lane), suffix, suffix_lse, out=out, out_lse=out_lse, empty_prefix_rows=empty,
                    cuda_pack_merge=cuda_merge, decode=binding)
                suffix, suffix_lse = out, out_lse

    def attention(self, layer):
        if self.context is None or self.full_decode:
            return None
        return ContextAttention(self, layer)


class CausalTokenLayout(TokenLayout):
    """Restore one ordered attention input, then return only this lane's outputs."""

    ordered_context = True

    def __init__(self, program, trace, groups, context, dispatch, *, model_execution_version):
        super().__init__(program, trace, groups, 1 if context is None else context.physical_rows, context, None, None,
            model_execution_version=model_execution_version)
        self.dispatch = dispatch
        self.split_routes = dispatch == "expert" and len(self.rank.groups["tensor"]) > 1
        self.row_bindings = {}
        if context is None:
            # The source dummy forward uses one masked row and no request state.
            self.input_ids = (0,)
            self.local_indices = ()
            return
        self.local_indices = tuple(i for chunk in self.chunks
                                   for i in range(chunk.original_row_start, chunk.original_row_start + chunk.rows))
        # Validate the inverse against the physical owner, including empty
        # tails and the canonical copy of replicated decode rows.
        for lane, chunks in enumerate(context.chunks_by_rank):
            owner = program.ranks[self.rank.groups["context"][lane]]
            for chunk in chunks:
                interval = chunk.query_offset, chunk.query_offset + chunk.rows
                if interval not in owner.query_intervals(chunk.context_tokens - chunk.computed_tokens, chunk.phase):
                    raise ValueError("causal context chunk disagrees with its query owner")
                if chunk.phase == "decode" and lane:
                    continue
                start = lane * self.rows + chunk.local_start
                offset = chunk.original_row_start
                if context.hidden_restore_indices[offset:offset + chunk.rows] != tuple(range(start, start + chunk.rows)):
                    raise ValueError("causal context restore changed request order")

        self.restore_runs = self._runs(context.hidden_restore_indices)
        self.return_runs = self._runs(self.local_indices)

    @staticmethod
    def _runs(indices):
        """Contiguous source intervals in destination order, coalesced across adjacent chunks."""
        runs = []
        start = 0
        for stop in range(1, len(indices) + 1):
            if stop == len(indices) or indices[stop] != indices[stop - 1] + 1:
                runs.append((indices[start], start, stop - start))
                start = stop
        return tuple(runs)

    def _copy_rows(self, source, rows, runs, name, payload=None):
        # Explicit copy_ on contiguous row slabs. Every write uses the same
        # allocation, so consumers must wait for the entire permutation.
        result = self.trace.tensor(self.trace.unique_name(name + ":output"), (rows, *source.shape[1:]), source.dtype)
        for i, (start, offset, count) in enumerate(runs):
            src = source.narrow(0, start, count)
            dst = result.narrow(0, offset, count)
            part = name if i == len(runs) - 1 else f"{name}:part-{i}"
            SymbolicCopy(self.trace, part, self.pool.name)(src, dst, torch213_copy=True)
            writer = self.trace._writers[result.view.allocation_id]
            self.row_bindings[writer] = (src.view, dst.view, payload)
        return result

    def mlp_tensor_size(self, layer):
        """Read dense/shared ownership independently of routed-expert dispatch."""
        gate = self.program.operation(self.trace.rank, layer, "gate_up_proj")
        weight, = gate.weights
        return weight.shard.layout.degree

    def restore(self, hidden, name, layer, role):
        hidden = super().restore(hidden, name, layer, role)
        if not self.has_prefill or role not in ("in_proj_qkvgfab", "q_a_proj", "engram", "select"):
            return hidden
        op = self.program.operation(self.trace.rank, layer, role)
        edge, = (edge for edge in op.incoming if edge.dimension == "context")
        if (edge.value is not op.inputs[0].value or edge.phase != "prefill"
                or hidden.shape != (self.rows, *edge.value.shape[1:])):
            raise ValueError(f"{name}: invalid causal context gather")
        prefix = "pcp-hidden" if layer is None else f"layer-{layer}:pcp-{role}"
        gathered = self.exchange(edge, hidden, prefix + "-gather")
        return self._copy_rows(gathered, len(self.context.hidden_restore_indices), self.restore_runs,
                               prefix + "-restore", (edge.payload_bytes(self.rank, hidden.shape), gathered.view.view_id))

    def return_context(self, hidden, name):
        if self.context is None:
            return hidden
        if hidden.shape[0] != len(self.context.hidden_restore_indices):
            raise ValueError(f"{name}: causal output must contain every original query")
        if not self.has_prefill:
            return hidden
        n = len(self.local_indices)
        padded = self._copy_rows(hidden, self.rows, self.return_runs, name)
        if n == self.rows:
            return padded
        SymbolicFillZero(self.trace, name + ":pad", self.pool.name)(
            padded.narrow(0, n, self.rows - n), torch213_fill=True, controls=(hidden,))
        return padded


class ContextAttention:
    """GQA over PCP query chunks and DCP key intervals in one cache replica."""

    def __init__(self, layout, layer):
        self.layout = layout
        self.rank = layout.rank
        self.trace = layout.trace
        self.pool = layout.pool.name
        self.local = layout.program.operation(self.trace.rank, layer, "attention")
        self.update = layout.program.operation(self.trace.rank, layer, "kv_update")
        self.prefix = f"layer-{layer}:attention"
        self.chunks = layout.chunks
        self.decodes = layout.decodes
        self.dcp = len(self.rank.groups["decode_context"]) > 1

    def _select(self, tensor, indices, name):
        if indices == tuple(range(indices[0], indices[0] + len(indices))):
            return tensor.narrow(0, indices[0], len(indices))
        return SymbolicGather(self.trace, self.prefix + name, self.pool)(tensor, len(indices), indices=indices)

    def _write(self, attn, k, v):
        layout = self.layout
        if len(self.rank.groups["context"]) == 1 or not layout.has_prefill:
            valid = self.trace._sequence_ports.rows if isinstance(layout.context, ContextPorts) else len(attn.slot_mapping)
            attn.write_cache(k.narrow(0, 0, valid), v.narrow(0, 0, valid), attn.slot_mapping,
                             physical_rows=layout.rows)
            return
        # PCPManager keeps decode replicas local. Gather only the equal-width
        # prefill buffers, then restore real writes in original sequence order.
        if self.decodes:
            indices = layout.decode_rows
            slots = tuple(attn.slot_mapping[c.original_row_start] for c in self.decodes)
            if attn.slot_tensor is not None and layout.decode_slot_port is None:
                layout.decode_slot_port = self._select(attn.slot_tensor, indices, ":decode-slots")
            attn.write_cache(self._select(k, indices, ":decode-k"), self._select(v, indices, ":decode-v"),
                slots, slot_tensor=layout.decode_slot_port)
        edges = tuple(e for e in self.update.incoming if e.dimension == "context" and e.phase == "prefill")
        gathered = []
        for tensor, role, edge, operand in zip((k, v), ("k", "v"), edges, self.update.inputs[1:3], strict=True):
            if edge.value is not operand.value:
                raise ValueError("PCP cache transfer must bind its own key or value")
            local = (tensor.narrow(0, 0, layout.rows) if isinstance(layout.context, ContextPorts)
                else self._select(tensor, layout.send_rows, ":pcp-select-" + role))
            full = layout.exchange(edge, local, self.prefix + ":pcp-" + role)
            if isinstance(layout.context, ContextPorts):
                restored = SymbolicGather(self.trace, self.prefix + ":pcp-restore-" + role, self.pool)(
                    full, self.trace._sequence_ports.rows, indices=_SourceAxis("restore"))
                gathered.append(restored)
                del restored
            else:
                gathered.append(self._select(full, layout.prefill_restore, ":pcp-restore-" + role))
        # Restored K/V uses the global prefill slots. The eager update's
        # batch can exceed the local graph width, even on an empty shard.
        slots = (attn.slot_mapping if isinstance(layout.context, ContextPorts)
            else tuple(attn.slot_mapping[row] for row in layout.prefill_rows))
        attn.write_cache(*gathered, slots,
            slot_tensor=layout.prefill_slots)

    def _compute(self, attn, q, cache, out, *, chunks, intervals, heads, kv_heads, lse=None, packed_bases=None):
        lengths = tuple(c.rows for c in chunks)
        kv_lens = tuple(stop - start for start, stop in intervals)
        if (sum(lengths) != q.shape[0] or any(qn > kn for qn, kn in zip(lengths, kv_lens, strict=True))
                or q.shape[-1] != heads * attn.head_dim or heads % kv_heads):
            raise ValueError("local attention requires whole query heads and nonempty causal key intervals")
        if packed_bases is None and self.layout.read_slots is not None:
            cache_rows = {"context_cache_slots": tuple(self.layout.read_slots[c.request_id][lo:hi]
                for c, (lo, hi) in zip(chunks, intervals, strict=True))}
        else:
            cache_rows = {"context_cache_ranges": tuple((base + lo, base + hi)
                for base, (lo, hi) in zip((c.cache_base for c in chunks) if packed_bases is None else packed_bases,
                                           intervals, strict=True))}
        self._emit(attn, q, cache, out, heads, kv_heads, lse, lengths, kv_lens, intervals,
            tuple(c.request_id for c in chunks), tuple(c.absolute_start for c in chunks), cache_rows)

    def _emit(self, attn, q, cache, out, heads, kv_heads, lse, lengths, kv_lens, intervals, ids, starts, cache_rows):
        node = attn.node(OperatorType.FLASH_ATTN,
            {"batch": len(lengths), "q_len": max(lengths), "kv_len": max(kv_lens),
             "head_dim": attn.head_dim, "num_query_heads": heads, "num_kv_heads": kv_heads},
            q.dtype, "decode" if all(n == 1 for n in lengths) else "prefill",
            {"causal": True, "kv_layout": "paged_varlen", "kv_dist": "uniform",
             "source_component": "symbolic_gqa_mathematical", "source_model_execution_version": attn.model_execution_version,
             "source_output_rows": q.shape[0], "graph_runtime_mode": "NONE", "q_lens": lengths, "kv_lens": kv_lens,
             "context_request_ids": ids, "context_query_starts": starts, **cache_rows,
             "context_key_intervals": intervals, "return_softmax_lse": lse is not None,
             "fa_ksteps": None, "fa_eff_mfrac": 1.0, "split_policy": "serving"})
        self.trace.call(node, (q, cache), shape=out.shape, dtype=out.dtype, out=out,
            writes=() if lse is None else (lse,))

    def __call__(self, attn, q, k, v):
        shape = attn.graph_token_shape
        if (attn.profile_no_metadata or attn.native_cache_geometry is not None
                or any(value.shape[0] != self.layout.rows for value in (q, k, v))
                or shape is not None and (shape.model_input_tokens != self.layout.rows or attn.slot_tensor is None)):
            raise ValueError("context attention requires matching physical query rows and bound cache slots")
        if shape is not None and shape.runtime_mode == "FULL":
            raise NotImplementedError("FULL capture cannot replay dynamic context attention. Use PIECEWISE")
        first = len(self.trace._nodes)
        declared = isinstance(self.layout.context, ContextPorts)
        if not declared:
            self.layout.validate_cache(attn)
        self._write(attn, k, v)
        out = self.trace.tensor(self.prefix + ":output", q.shape, q.dtype)
        if declared and self.dcp:
            self._decode(attn, q, out)
            if shape is not None and shape.runtime_mode == "PIECEWISE":
                self.trace.mark_eager_attention(first)
            return out
        if declared:
            width = self.layout.context.chunk
            for index in range(2 if self.layout.has_prefill else 1):
                start = width if index else 0
                length = _SourceAxis("mirrored_kv" if index else "context_kv")
                self._emit(attn, q.narrow(0, start, width), attn.cache, out.narrow(0, start, width),
                    attn.heads, attn.kv_heads, None, (width,), (length,), ((0, length),),
                    _SourceAxis("request_ids"), _SourceAxis("query_starts"), {"context_cache_ranges": ((0, length),)})
            if shape is not None and shape.runtime_mode == "PIECEWISE":
                self.trace.mark_eager_attention(first)
            return out
        if self.dcp and self.decodes:
            self._decode(attn, q, out)
        for chunk in self.chunks:
            if self.dcp and chunk.phase == "decode":
                continue
            start, rows = chunk.local_start, chunk.rows
            self._compute(attn, q.narrow(0, start, rows), attn.cache, out.narrow(0, start, rows),
                chunks=(chunk,), intervals=((0, chunk.absolute_start + rows),),
                heads=attn.heads, kv_heads=attn.kv_heads)
        live = sum(chunk.rows for chunk in self.chunks)
        if live < self.layout.rows:
            SymbolicFillZero(self.trace, self.prefix + ":pad", self.pool)(
                out.narrow(0, live, self.layout.rows - live), controls=(q, attn.cache))
        if shape is not None and shape.runtime_mode == "PIECEWISE":
            self.trace.mark_eager_attention(first)
        return out

    def _decode_inputs(self, attn, q):
        """Exchange remote query/cache heads before cutting the local key interval."""
        op = self.local
        query = self._select(q, self.layout.decode_rows, ":decode-query")
        cache = attn.cache
        packed_bases = None
        for edge in op.incoming:
            if edge.phase != "decode":
                continue
            if edge.value is op.inputs[0].value:
                query = self.layout.exchange(edge, query, self.prefix + ":dcp-q", dim=1)
            elif edge.value is op.inputs[1].value:
                # A gathered participant supplies its own heads for *all*
                # decode keys. Peers need different intervals of those heads.
                slots = (() if isinstance(self.layout.context, ContextPorts)
                    else self.layout.decode_slots(self.decodes, cache.shape[1]))
                if slots:
                    packed_bases = tuple(accumulate((c.context_tokens for c in self.decodes), initial=0))[:-1]
                    cache = SymbolicGather(self.trace, self.prefix + ":dcp-pack-cache", self.pool)(
                        cache.transpose(0, 1), len(slots), indices=slots)
                axis = 2
                cache = self.layout.exchange(edge, cache, self.prefix + ":dcp-kv", dim=axis)
                # QKVParallelLinear can replicate the same KV head on a
                # contiguous set of TP lanes. Keep one copy of each head.
                start, stop = op.decode_inputs[1].intervals[0]
                owners = {}
                for lane, rank in enumerate(self.rank.groups[edge.dimension]):
                    lo, hi = self.layout.program.ranks[rank].kv_head_range
                    for head in range(lo, hi):
                        if head not in owners:
                            owners[head] = lane * (hi - lo) + head - lo
                indices = tuple(owners[h] for h in range(start, stop))
                if indices != tuple(range(cache.shape[axis])):
                    cache = SymbolicGather(self.trace, self.prefix + ":dcp-unique-kv", self.pool)(
                        cache.transpose(0, axis), len(indices), indices=indices).transpose(0, axis)
            else:
                raise ValueError("DCP head exchange requires the current query or updated KV state")
        heads = op.decode_inputs[0].shape[1]
        kv_heads = op.decode_inputs[1].shape[2]
        if (op.decode_outputs[0].intervals != op.decode_inputs[0].intervals
                or query.shape != (len(self.decodes), heads * attn.head_dim)
                or cache.shape[2:] != (kv_heads, attn.head_dim)):
            raise ValueError("DCP head exchange disagrees with the compiled attention operands")
        return query, cache, heads, kv_heads, packed_bases

    def _decode(self, attn, q, result):
        query, cache, heads, kv_heads, packed_bases = self._decode_inputs(attn, q)
        rows, dim = len(self.decodes), attn.head_dim
        output = self.trace.tensor(self.prefix + ":partial", (rows, heads, dim), q.dtype)
        lse = self.trace.tensor(self.prefix + ":lse", (rows, heads), "fp32")
        # This open branch requires a nonempty key interval on every peer.
        # Empty lanes have real fill and merge work in the concrete branch.
        declared = isinstance(self.layout.context, ContextPorts)
        intervals = None if declared else self.layout.decode_intervals
        # A zero-length key shard has the identity state (0, -infinity).
        # It submits the two collectives even when every local row is empty.
        start = 0
        while start < rows:
            empty = not declared and intervals[start][0] == intervals[start][1]
            end = start + 1
            while end < rows and (intervals[end][0] == intervals[end][1]) == empty:
                end += 1
            length = end - start
            target, stats = output.narrow(0, start, length), lse.narrow(0, start, length)
            if empty:
                self.layout.empty_attention_state(self.prefix, start, target, stats, query, cache,
                                                  attn.model_execution_version)
            elif declared:
                keys = _SourceAxis("context_kv")
                interval = ((_SourceAxis("key_start"), _SourceAxis("key_stop")),)
                self._emit(attn, query.narrow(0, start, length), cache, target,
                    heads, kv_heads, stats, (length,), (keys,), interval,
                    _SourceAxis("request_ids"), _SourceAxis("query_starts"), {"context_cache_ranges": interval})
            else:
                self._compute(attn, query.narrow(0, start, length), cache, target,
                    chunks=self.decodes[start:end], intervals=intervals[start:end], heads=heads, kv_heads=kv_heads,
                    lse=stats, packed_bases=None if packed_bases is None else packed_bases[start:end])
            start = end
        self.layout.merge_attention_states(self.local, self.prefix, output, lse, result, attn.heads)
