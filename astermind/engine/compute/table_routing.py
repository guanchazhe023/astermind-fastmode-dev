"""Bind native MoE workloads to a static rank layout, including WideEP.

A program retains no expert draws. Per-step counts and WideEP traffic are
derived from the same native token stream for each physical routing group.
"""
from dataclasses import dataclass
import hashlib
import json
from src.serving.workload.runtime_inputs import (
    _iter_seeded_expert_routes, _shared_routing_group_id, seeded_expert_token_counts,
    _SEEDED_ROUTING_ALGORITHM, _UNIFORM_ROUTING_DISTRIBUTION,
)
from .ep_routing import _token_matrix, direct_ep_matrices
from .fast_mode.native import group_sampler, uniform_active, uniform_counts


@dataclass(frozen=True, slots=True)
class WorkSize:
    active: int
    rows: int


def _counts(tokens, experts, topk, *, source_id, root_seed, moe_invocation_id, distribution,
            hot_expert_count, hot_expert_weight, sizes_only=False):
    if (distribution == _UNIFORM_ROUTING_DISTRIBUTION and hot_expert_count is None
            and hot_expert_weight is None and type(root_seed) is int and root_seed >= 0
            and isinstance(source_id, str) and source_id and moe_invocation_id):
        prefix = (f"midlayer:{_SEEDED_ROUTING_ALGORITHM}:{source_id}:"
                  f"{root_seed}:{moe_invocation_id}:{distribution}:None:None").encode()
        if sizes_only:
            active = uniform_active(prefix, tokens, experts, topk)
            if active is not None:
                return WorkSize(active, tokens * topk)
        result = uniform_counts(prefix, tokens, experts, topk)
        if result is not None:
            return result
    return seeded_expert_token_counts(tokens, experts, topk, source_id=source_id,
        root_seed=root_seed, moe_invocation_id=moe_invocation_id, distribution=distribution,
        hot_expert_count=hot_expert_count, hot_expert_weight=hot_expert_weight)


def _group_parts(*, step_id, layer_index, **fields):
    """Compile the invariant part of a physical group key, never a draw.

    Check the exact canonical form against the native key builder. The
    format is used only for unescaped decimal schedule indices. Other
    identifiers and incompatible upstream versions keep their own builder.
    """
    data = dict(fields, schema_version=1, block_class="main_decoder", step_id="")
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"),
                         allow_nan=False, ensure_ascii=False).encode()
    before, marker, after = encoded.partition(b'"step_id":""')
    if not marker or layer_index is None:
        return None
    head = hashlib.sha256(before + marker[:-1])
    tail = b'"' + after
    token = step_id.encode()
    saved = head.copy()
    saved.update(token)
    saved.update(tail)
    if saved.hexdigest() != _shared_routing_group_id(step_id=step_id, layer_index=layer_index, **fields):
        return None
    return head, tail


def _size_binding(groups, model, routing, parallel, model_identity, schedule):
    """Prepare the same uniform stream for every rank, with its own step ID."""
    if (routing.distribution != _UNIFORM_ROUTING_DISTRIBUTION
            or routing.hot_expert_count is not None or routing.hot_expert_weight is not None
            or type(routing.root_seed) is not int or routing.root_seed < 0
            or not isinstance(routing.source_id, str) or not routing.source_id):
        return None
    context = (f"midlayer:{_SEEDED_ROUTING_ALGORITHM}:{routing.source_id}:"
               f"{routing.root_seed}:").encode()
    ending = f":{routing.distribution}:None:None".encode()
    experts, topk = model.num_experts, model.num_experts_per_tok
    compiled = []
    for ranks, tokens, layout in groups:
        if layout is not None:
            return None
        parts = _group_parts(step_id=schedule.step_id, layer_index=0, tokens=tokens,
            num_experts=experts, topk=topk, model_config_sha256=model_identity,
            pool_name=schedule.pool_name, tensor_parallel_size=parallel.tensor_parallel_size,
            expert_parallel_size=parallel.expert_parallel_size, expert_rank_group=ranks,
            expert_placement_strategy="linear")
        if parts is None:
            return None
        compiled.append((*parts, tokens, tokens * topk))

    sample = group_sampler(len(context) + 64 + len(ending),
                           [g[2] for g in compiled], experts, topk)
    totals = tuple(g[3] for g in compiled)

    def sizes(identifier, *, dimensions=False):
        step = identifier.encode()
        labels = []
        for head, tail, _, _ in compiled:
            key = head.copy()
            key.update(step)
            key.update(tail)
            labels.append(context + key.hexdigest().encode() + ending)
        if dimensions and sample is not None:
            counts = sample(b"".join(labels))
            if counts is not None:
                return tuple(zip(counts, totals, strict=True))
        histograms = []
        for label, (_, _, tokens, total) in zip(labels, compiled):
            active = uniform_active(label, tokens, experts, topk)
            if active is None:
                return None
            histograms.append((active, total) if dimensions else WorkSize(active, total))
        return tuple(histograms) if dimensions else (histograms, {})

    return sizes


@dataclass(frozen=True, slots=True)
class RoutingProgram:
    groups: tuple
    transfers: tuple
    replica_tokens: tuple

    def invariant_topk(self, operands):
        """Prove the two MoE table coordinates without materializing IDs.

        One token selects k distinct experts. When every consumer sees all
        experts, both active experts and rows are exactly k for every draw.
        A rank-local slice, a traffic matrix or DP padding needs the draw.
        Keep the native routing program in the archive for validation.
        """
        if (not self.groups or self.transfers or self.replica_tokens
                or any(tokens != 1 or layout is not None or len(ranks) != 1
                       for ranks, tokens, layout in self.groups)):
            return None
        groups = set()
        k = None
        for _, x, y, axis, _ in operands:
            if axis is None or axis[0] == "history":
                continue
            index, owned = axis
            if owned or x != y or x < 1 or (k is not None and k != x):
                return None
            k = x
            groups.add(index)
        return k if groups == set(range(len(self.groups))) else None

    def direct_sizes(self, execution, schedule, model_identity):
        """A stable, full-expert rank can use the two physical coordinates."""
        routing = execution.runtime_inputs.expert_routing
        if (self.replica_tokens or self.transfers or routing.source_kind != "explicit_assumption"
                or schedule.pool_name != "main" or not schedule.step_id.startswith("main:vllm:")
                or not schedule.step_id[10:].isdecimal()):
            return None
        parallel = execution.deployment.worker_pools[schedule.pool_name].parallel_plan.config
        return _size_binding(self.groups, execution.model, routing, parallel, model_identity, schedule)

    def bind(self, execution, schedule, *, model_identity=None, sizes_only=False, bindings=None):
        pool = execution.deployment.worker_pools[schedule.pool_name]
        parallel = pool.parallel_plan.config
        routing = execution.runtime_inputs.expert_routing
        model = execution.model
        if routing.source_kind != "explicit_assumption":
            return None
        if self.replica_tokens and self.replica_tokens != _replicas(schedule, parallel.data_parallel_size):
            return None
        if model_identity is None:
            model_identity = model.expert_routing_assumption_semantics_sha256 or model.config_sha256
        if (bindings is not None and sizes_only and not self.transfers
                and not self.replica_tokens and schedule.pool_name == "main"
                and schedule.step_id.startswith("main:vllm:") and schedule.step_id[10:].isdecimal()):
            key = (self.groups, model_identity, model.num_experts, model.num_experts_per_tok,
                   parallel.tensor_parallel_size, parallel.expert_parallel_size, routing.source_id,
                   routing.root_seed, routing.distribution, routing.hot_expert_count, routing.hot_expert_weight)
            if key not in bindings and len(bindings) < 128:
                bindings[key] = _size_binding(self.groups, model, routing, parallel, model_identity, schedule)
            fn = bindings.get(key)
            if fn is not None:
                result = fn(schedule.step_id)
                if result is not None:
                    return result
        histograms = []
        matrices = {}
        for ranks, tokens, layout in self.groups:
            # This is the same group identity used by ExpertRoutingInput and
            # direct_ep_matrices. MTP and profiled routing never enter here.
            group = _shared_routing_group_id(
                step_id=schedule.step_id, layer_index=0, tokens=tokens,
                num_experts=model.num_experts, topk=model.num_experts_per_tok,
                model_config_sha256=model_identity,
                pool_name=schedule.pool_name, tensor_parallel_size=parallel.tensor_parallel_size,
                expert_parallel_size=parallel.expert_parallel_size, expert_rank_group=ranks,
                expert_placement_strategy="linear")
            args = (tokens, model.num_experts, model.num_experts_per_tok)
            kwargs = dict(source_id=routing.source_id, root_seed=routing.root_seed,
                          moe_invocation_id=group, distribution=routing.distribution,
                          hot_expert_count=routing.hot_expert_count, hot_expert_weight=routing.hot_expert_weight)
            if layout:
                matrix, counts = _token_matrix(_iter_seeded_expert_routes(*args, **kwargs), *layout)
                matrices[len(histograms)] = matrix
            else:
                counts = _counts(*args, **kwargs, sizes_only=sizes_only and not self.transfers)
            histograms.append(counts)
        prices, traffic = {}, {}
        for suffix, index, returning, size in self.transfers:
            key = index, returning, size
            if key not in prices:
                matrix = matrices[index]
                flow = zip(*matrix) if returning else matrix
                prices[key] = tuple(tuple(n * size for n in row) for row in flow)
            traffic[schedule.step_id + ":" + suffix] = prices[key]
        return histograms, traffic


def _replicas(schedule, dp):
    rows = [0] * dp
    for request in schedule.requests:
        rows[request.data_parallel_rank] += request.scheduled_tokens
    return tuple(rows)


def compile_routing(execution, schedule, plan, remote):
    """Validate each group against the actual lowered calls before caching it."""
    model = execution.model
    pool = execution.deployment.worker_pools[schedule.pool_name]
    parallel = pool.parallel_plan.config
    dp = parallel.data_parallel_size
    if not model.num_experts:
        return None, {}
    routing = execution.runtime_inputs.expert_routing
    if (routing.source_kind != "explicit_assumption" or
            execution.runtime_inputs.expert_routing.root_seed is None):
        return None
    replicas = _replicas(schedule, dp)
    wide = dp > 1 and parallel.enable_expert_parallel and remote
    physical, expected = {}, {}
    if wide:
        expected = direct_ep_matrices({c.call_id: c for c in plan.calls}, execution,
            schedule.pool_name, schedule.step_id, replica_tokens=replicas,
            source_nodes=plan.wide_ep_source_nodes, templates=physical)
        if not physical:
            return None
    group_for = {}
    for stage in range(parallel.pipeline_parallel_size):
        ranks = tuple(pool.physical_ranks_for_pipeline_stage(stage))
        group_for.update((rank, ranks if parallel.enable_expert_parallel else ranks[:1])
                         for rank in ranks)
    groups, axes, refs = {}, {}, {}
    for call in plan.calls:
        spec = call.kernel_spec
        if spec.kind.value not in ("FUSED_MOE", "UNFUSED_MOE"):
            continue
        attrs = spec.attributes
        counts = attrs.get("tokens_per_expert")
        if not counts or len(counts) != model.num_experts:
            return None
        tokens, remainder = divmod(sum(counts), model.num_experts_per_tok)
        if remainder or not tokens:
            return None
        group = group_for[call.rank], tokens
        index = groups.setdefault(group, len(groups))
        if refs.setdefault(index, counts) != counts:
            return None
        owned = attrs.get("owned_experts")
        local = attrs.get("local_tokens_per_expert", counts)
        if owned is None or len(owned) == len(counts):
            if counts != local:
                return None
            owned = ()
        else:
            # Native backends expose either a masked global histogram or the
            # local expert slice. Both have the same active and row counts.
            owned = tuple(owned)
            if not owned or len(set(owned)) != len(owned):
                return None
            selected = tuple(counts[i] for i in owned)
            if len(local) == len(counts):
                if sum(local) != sum(selected) or tuple(local[i] for i in owned) != selected:
                    return None
            elif local != selected:
                return None
        axes[call.call_id] = index, owned
    if not groups:
        return None
    wires, layouts = [], {}
    for cid, (ranks, tokens, rows, owners, valid, returning, size) in physical.items():
        index = groups.get((tuple(ranks), tokens))
        layout = rows, owners, valid
        if index is None or layouts.setdefault(index, layout) != layout:
            return None
        wires.append((cid[len(schedule.step_id)+1:], index, returning, size))
    program = RoutingProgram(tuple((*g, layouts.get(i)) for g, i in groups.items()),
                             tuple(wires), replicas if dp > 1 else ())
    check = program.bind(execution, schedule)
    if (check is None or any(check[0][i] != counts for i, counts in refs.items())
            or check[1] != expected):
        return None
    return program, axes
