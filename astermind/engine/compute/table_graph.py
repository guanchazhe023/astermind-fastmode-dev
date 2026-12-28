"""Per-Cell programs for length-only, strict kernel-table replay.

The physical table consumes a projection of a native plan. Compile just that
projection, never a batch duration. No mutable scheduler or ISL state is shared.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from time import perf_counter

from src.serving.kernel_lowering.execution_timeline import (
    _logical_schedule, _plan_schedule_inputs, call_reserved_resource_ids,
)
from src.serving.kv_cache.kv_cache_events import KVCacheAction

from astermind.engine.clock import Time, ticks
from .cell_compute import TimedCall, TimedPlan, _native_intervals
from .kernel_table import coordinate, describe
from .fast_mode.cell_isl import finish_ordered
from .runtime import VLLMSchedulerConfig
from .table_routing import compile_routing, RoutingProgram, WorkSize


def _shape(step, lengths, ratios, topk):
    s = step.schedule
    if (s.pool_name != "main" or not s.requests or s.preempted_request_ids
            or step.model_source_inputs is not None
            or any(e.action in (KVCacheAction.LOAD, KVCacheAction.STORE)
                   for e in step.kv_cache_events)):
        return None
    if step.embedding_token_ids is not None and (
            len(step.embedding_token_ids) != s.token_count or
            step.embedding_token_ids.count(VLLMSchedulerConfig.dummy_token_id) != s.token_count):
        return None
    rows = []
    for r, prompt in zip(s.requests, lengths, strict=True):
        if (r.mtp_proposer_mode != "disabled" or r.mtp_proposed_tokens or r.mtp_padding_tokens
                or r.recomputed_tokens or r.resumed_from_preemption or r.prefix_replay_tokens
                or r.data_parallel_rank < 0):
            return None
        if r.phase == "decode":
            if r.scheduled_tokens != 1 or not 0 < prompt <= r.computed_tokens:
                return None
            # Decode history is an operand, not a new graph.
            rows.append((r.phase, r.input_tokens, r.output_tokens, r.raw_model_output_tokens, r.data_parallel_rank))
        else:
            # Keep chunk boundaries, prefix context and logits selection exact.
            rows.append((r.phase, r.input_tokens, r.output_tokens, r.raw_model_output_tokens,
                         r.computed_tokens, prompt, r.scheduler_prefix_hit_tokens,
                         r.content_prefix_hit_tokens, r.data_parallel_rank))
    kinds = {r[0] for r in rows}
    # A compressed KV write can change the payload or insert a kernel. A
    # selector can also switch between direct and scored top-k. Match the
    # native complete-state counts, not a bucket of approximate KV lengths.
    boundaries = []
    if ratios:
        per_replica = {}
        for request in s.requests:
            per_replica.setdefault(request.data_parallel_rank, []).append(request)
        for group in per_replica.values():
            longest = max(r.computed_tokens + r.scheduled_tokens for r in group)
            for ratio, width in ratios:
                writes = sum((r.computed_tokens + r.scheduled_tokens) // ratio
                             - r.computed_tokens // ratio for r in group)
                boundaries.append((writes, bool(topk and longest // ratio > topk),
                                   max(1, (longest // ratio + width - 1) // width) if width else 0))
    boundaries = tuple(boundaries)
    return ("mixed" if len(kinds) > 1 else rows[0][0], s.attention_kv_layout, tuple(rows), boundaries)


@dataclass(frozen=True, slots=True)
class TableGraph:
    # Operator operands, lowered physical calls and execution DAG respectively.
    operands: tuple
    kernels: tuple
    edges: tuple
    routing: RoutingProgram | None
    local_plan: object
    workspace: tuple
    private_dag: object
    input_limits: tuple | None
    indexed_dag: object = None
    fixed: tuple | None = field(init=False, repr=False, compare=False)
    variable: tuple = field(init=False, repr=False, compare=False)
    invariant_topk: int | None = field(init=False, repr=False, compare=False)

    path_program: object = field(init=False, default=None, repr=False, compare=False)
    routed_paths: tuple | None = field(init=False, default=None, repr=False, compare=False)
    wire_aliases: tuple = field(init=False, default=(), repr=False, compare=False)

    def __post_init__(self):
        # Only constant coordinates can be bound at compilation/load. Never
        # serialize prices or a duration from an earlier invocation.
        prices, durations, variable = [], [], []
        counts = Counter(offline_batches=1)
        topk = self.routing.invariant_topk(self.operands) if self.routing is not None else None
        object.__setattr__(self, "invariant_topk", topk)
        if topk is not None:
            counts["invariant_route_batches"] = 1
        for i, (curve, x, y, axis, n) in enumerate(self.operands):
            value = None
            if axis is None or (topk is not None and axis[0] != "history"):
                value, mode = curve.lookup(x, y)
                if value is None:
                    object.__setattr__(self, "fixed", None)
                    object.__setattr__(self, "variable", ())
                    return
                counts["offline_" + mode] += n
            else:
                variable.append((i, curve, x, y, axis, n))
            prices.append(value)
            durations.append(ticks(value.t_total_s) if value is not None else None)
        object.__setattr__(self, "fixed", (tuple(prices), tuple(durations), counts))
        object.__setattr__(self, "variable", tuple(variable))
        if self.private_dag is not None:
            from .table_paths import transfer_aliases
            object.__setattr__(self, "wire_aliases", transfer_aliases(self.private_dag, len(durations)))
        if (self.private_dag is not None and self.input_limits is None
                and (self.routing is None or topk is not None)):
            from .table_paths import PathProgram
            object.__setattr__(self, "path_program",
                               PathProgram.compile(self.private_dag, tuple(durations), self.variable, self.wire_aliases))
        elif (self.private_dag is not None and self.private_dag.tape
              and self.routing is not None and not self.routing.transfers
              and self.input_limits is None and any(axis[0] == "history"
                                                    for _, _, _, _, axis, _ in variable)):
            # A multi-row Decode or Mixed graph cannot assume an invariant
            # number of active experts. Compile the structural paths alone.
            from .table_paths import paths
            slots = tuple(durations) + (None,) * len(self.private_dag.transfers)
            object.__setattr__(self, "routed_paths", paths(self.private_dag.graph, slots, self.wire_aliases))

    @classmethod
    def compile(cls, execution, owners, schedule, plan, source, private):
        if plan.block_repeats or plan.wide_ep_source_nodes:
            return None
        prefix = schedule.step_id + ":"
        curves = execution.kernel_lut.curves
        # A tensor shard sees only its own DP replica's query and history.
        sizes = {}
        for r in schedule.requests:
            s = sizes.setdefault(r.data_parallel_rank, [0, 0, 0, 0])
            s[0] += r.scheduled_tokens
            s[1] += r.computed_tokens
            if r.phase == "decode":
                s[2] += 1
                s[3] += r.computed_tokens
        groups, kernels = {}, []
        routing = compile_routing(execution, schedule, plan, len(set(owners.values())) > 1)
        if routing is None:
            return None
        program, axes = routing
        pool = execution.deployment.worker_pools[schedule.pool_name]
        parallel = pool.parallel_plan.config
        width = parallel.tensor_parallel_size * parallel.pipeline_parallel_size
        external = False
        dynamic = set()
        for call in plan.calls:
            if not call.call_id.startswith(prefix):
                return None
            spec = call.kernel_spec
            kind, transfer = spec.kind.value, spec.transfer
            if transfer is not None and kind != "COMMUNICATION":
                return None
            remote = False
            if transfer is not None:
                ranks = ((transfer.source_rank, transfer.destination_rank)
                         if transfer.operation == "send_recv" else transfer.participants)
                remote = len({owners[call.pool_name, rank] for rank in ranks}) > 1
            if remote:
                external = True
                slot = None
            else:
                group, (x, y) = coordinate(*describe(spec))
                curve = curves.get(group)
                if curve is None:
                    return None
                axis = None
                if kind in ("FUSED_MOE", "UNFUSED_MOE"):
                    axis = axes[call.call_id]
                elif group[2] == ("query_tokens", "cached_tokens"):
                    replica = pool.logical_rank_for_physical_rank(call.rank) // width
                    query, total, decode, history = sizes.get(replica, (0, 0, 0, 0))
                    if decode:
                        split_prompt = (query - decode, total - history)
                        if (x, y) == (decode, history) == split_prompt:
                            return None  # ambiguous which half supplied the history
                        if (x, y) in ((query, total), (decode, history)):
                            axis = "history", replica
                            y -= history
                            dynamic.add(replica)
                        elif (x, y) != split_prompt:
                            return None
                key = curve, x, y, axis
                slot = groups.setdefault(key, len(groups))
            kernels.append((call.call_id[len(prefix):], call.pool_name, call.rank, spec.kind,
                            spec.hardware_id, transfer, slot))
        if any(row[2] and rank not in dynamic for rank, row in sizes.items()):
            return None

        # Compile the exact resource edges of RuntimeBatchExecutor in Kahn order.
        # All-local execution keeps the native fractional-resource arbitration.
        index = {c.call_id: i for i, c in enumerate(plan.calls)}
        edges, last = [], {}
        for (cid, occurrence), deps, position, count in _logical_schedule(plan, *_plan_schedule_inputs(plan)):
            if occurrence != -1:
                return None
            i = index[cid]
            parents = {index[k] for k, _ in deps}
            if external:
                for resource in call_reserved_resource_ids(plan.calls[i]):
                    if resource in last:
                        parents.add(last[resource])
                    last[resource] = i
            edges.append((i, tuple(sorted(parents)), position, count))
        if len(edges) != len(kernels):
            return None
        slots = Counter(k[-1] for k in kernels)
        operands = tuple((*key, slots[i]) for key, i in groups.items())
        dag = None
        if private and external and parallel.data_parallel_size == 1:
            from .table_schedule import PrivateDAG
            dag = PrivateDAG.compile(kernels, edges, len(operands))
        indexed = None
        if not private and external:
            from .table_schedule import IndexedDAG
            indexed = IndexedDAG.compile(kernels, edges)
        workspace = source._source_workspace_capacity_by_pool.get(schedule.pool_name, ())
        source_pool = source.deployment.worker_pools[schedule.pool_name]
        retained = source._source_program_cache.glm_legacy_inputs.get(id(source_pool))
        return cls(operands, tuple(kernels), tuple(edges), program,
                   None if external else plan, workspace, dag,
                   retained.runner_limits if retained is not None else None, indexed)

    def covers_history(self, schedule):
        """Check only the measured attention domain, without sampling MoE."""
        history = Counter()
        for r in schedule.requests:
            if r.phase == "decode":
                history[r.data_parallel_rank] += r.computed_tokens
        for _, curve, x, y, axis, _ in self.variable:
            if axis[0] == "history":
                value, _ = curve.lookup(x, y + history[axis[1]], total_only=True)
                if value is None:
                    return False
        return True

    def ordered_recipe(self, frame):
        recipe = frame.ordered_table(self.private_dag, len(self.operands))
        if recipe is not None and self.wire_aliases:
            from .table_paths import matches_transfers
            if not matches_transfers(recipe, self.wire_aliases):
                return None
        return recipe

    def _routed_duration(self, frame, values, token_count=None):
        if frame is None:
            return None
        if self.routed_paths is None and (
                self.private_dag is None or not self.private_dag.tape
                or self.path_program is not None or self.input_limits is not None):
            return None
        runtime = frame.runtime
        if runtime.tasks or runtime.active or runtime.flows or runtime.isl.usage:
            return None
        recipe = self.ordered_recipe(frame)
        if recipe is None:
            return None
        if self.routed_paths is not None:
            from .table_paths import routed_duration
            elapsed = routed_duration(self.routed_paths, values, recipe.remote)
        else:
            # A wide join may have too many undominated paths to expand.
            # Use the original exact integer tape, with *this* rank's prices
            # at every slot and current-frame ISL services. Avoid allocating
            # TimedCall objects only to bind the same physical transfers.
            elapsed = recipe.solve(tuple(values) + (None,) * len(self.private_dag.transfers))
        if elapsed is None:
            return None
        elapsed = finish_ordered(frame, elapsed, recipe.count, token_count)
        return None if elapsed is None else (elapsed, recipe.count)

    def bind(self, execution, schedule, compact=False, *, model_identity=None, frame=None,
             bindings=None, slot_prices=None, routed_project=None):
        if self.fixed is None:
            return None
        started = perf_counter()
        routes, traffic = (), {}
        if self.invariant_topk is not None:
            if (schedule.token_count != 1 or execution.model.num_experts_per_tok != self.invariant_topk
                    or execution.runtime_inputs.expert_routing.source_kind != "explicit_assumption"):
                return None
        elif self.routing is not None:
            sizes_only = all(axis[0] == "history" or not axis[1]
                             for _, _, _, _, axis, _ in self.variable)
            routed = self.routing.bind(execution, schedule, model_identity=model_identity,
                                       sizes_only=sizes_only, bindings=bindings)
            if routed is None:
                return None
            routes, traffic = routed
            if (routed_project is not None and sizes_only and not traffic and self.routed_paths
                    and routes and all(isinstance(r, WorkSize) for r in routes)):
                result = routed_project(self, schedule, routes)
                if result is not None:
                    execution._phase_wall_time_s["kernel_prediction"] += perf_counter() - started
                    return result
        history = Counter()
        for r in schedule.requests:
            if r.phase == "decode":
                history[r.data_parallel_rank] += r.computed_tokens
        direct = compact and self.private_dag is not None and not traffic
        prices, durations, base_counts = self.fixed
        counts = base_counts.copy()
        values = list(durations if direct else prices)
        # The public trace still needs the original seconds. Convert each
        # changing service to exact ticks once, not once per layer and rank.
        clock_values = list(durations) if self.indexed_dag is not None else None
        for slot, curve, x, y, axis, n in self.variable:
            if axis[0] == "history":
                y += history[axis[1]]
            else:
                index, owned = axis
                histogram = routes[index]
                if not histogram:
                    return None
                if isinstance(histogram, WorkSize):
                    if owned:
                        raise RuntimeError("rank-local demand needs an expert histogram")
                    x, y = histogram.active, histogram.rows
                else:
                    if owned:
                        histogram = tuple(histogram[i] for i in owned)
                    x, y = len(histogram) - histogram.count(0), sum(histogram)
            if direct and axis[0] != "history" and slot_prices is not None:
                # The expert draw is fresh. Only its *exact* two physical
                # coordinates can index a cached, rounded kernel service.
                key = (curve, x, y)
                found = slot_prices.get(key)
                if found is not None:
                    values[slot], mode = found
                    counts["offline_" + mode] += n
                    continue
            value, mode = curve.lookup(x, y, total_only=direct)
            if value is None:
                # The original path owns diagnostics and strict miss semantics.
                return None
            counts["offline_" + mode] += n
            values[slot] = ticks(value) if direct else value
            if (direct and axis[0] != "history" and slot_prices is not None
                    and len(slot_prices) < 1024):
                slot_prices[key] = values[slot], mode
            if clock_values is not None:
                clock_values[slot] = ticks(value.t_total_s)
        if direct:
            result = self._routed_duration(frame, values, schedule.token_count)
            if result is None:
                calls, logical = self.private_dag.bind(schedule.step_id, values)
                counts["offline_isl"] += len(calls)
                native = {}
            else:
                elapsed, transfers = result
                calls, logical = {}, ()
                counts["offline_isl"] += transfers
                counts["routed_path_evaluations"] += 1
                native = dict(duration=Time.from_ticks(elapsed), ordered_path=True)
            counts["compact_dags"] += 1
        else:
            keys, calls = [], {}
            prefix = schedule.step_id + ":"
            for suffix, pool, rank, kind, hw, transfer, slot in self.kernels:
                cid = prefix + suffix
                keys.append((cid, -1))
                duration = None if slot is None else values[slot].t_total_s
                if slot is None:
                    counts["offline_isl"] += 1
                calls[cid] = TimedCall(cid, pool, rank, kind, (), duration, hw, transfer)
            if self.indexed_dag is None:
                logical = tuple((keys[i], tuple(keys[j] for j in parents), position, count)
                                for i, parents, position, count in self.edges)
            else:
                from .table_schedule import IndexedSchedule
                logical = IndexedSchedule(self.indexed_dag, tuple(keys), tuple(clock_values))
                counts["indexed_dags"] += 1
            native = {}
            if self.local_plan is not None:
                original = self.local_plan.calls
                estimates = {c.call_id: values[self.kernels[i][-1]] for i, c in enumerate(original)}
                native = _native_intervals(self.local_plan, execution, estimates)
                native["offsets"] = {keys[i]: native["offsets"][c.call_id, -1]
                                     for i, c in enumerate(original)}
        if self.input_limits is not None:
            # Preserve the native input buffer for idle DP replicas. Only
            # length-only steps with the scheduler's dummy token reach here.
            from src.serving.workload.traced_glm_pcp import _glm_legacy_input_state
            pool = execution.deployment.worker_pools[schedule.pool_name]
            cache = execution._source_program_cache
            active = {r.data_parallel_rank for r in schedule.requests}
            ids = [(VLLMSchedulerConfig.dummy_token_id,) if i in active else ()
                   for i in range(pool.parallel_plan.config.data_parallel_size)]
            cache.glm_legacy_inputs[id(pool)] = _glm_legacy_input_state(
                execution.model, schedule, pool, ids, cache, runner_limits=self.input_limits)
        if self.workspace:
            # Preserve native per-rank high-water marks for future full traces.
            capacities = execution._source_workspace_capacity_by_pool
            previous = capacities.get(schedule.pool_name)
            capacities[schedule.pool_name] = (self.workspace if previous is None else
                tuple(max(a, b) for a, b in zip(previous, self.workspace, strict=True)))
        execution.kernel_lut.stats.update(counts)
        execution._executed_workloads += 1
        execution._phase_wall_time_s["kernel_prediction"] += perf_counter() - started
        # Private ordered steps publish the aggregate profile at the grant
        # boundary, just like the history-only path. Do not copy it per row.
        stats = None if direct and native.get("ordered_path") else execution.performance_stats()
        return TimedPlan(calls, logical, stats, native, traffic or None)


class TableGraphs:
    """Three startup programs and bounded shape variants, scoped to one Cell."""

    def __init__(self, execution, owners, layout=None, *, private=False):
        self.private, self.compact = private, False
        self.local_frame = None
        self.layout = layout
        self.execution, self.owners = execution, owners
        self.stats = execution.kernelplan_templates.stats
        model = execution.model
        # Model semantics are immutable within this Cell. Routing group IDs
        # still include the actual step ID and the rank's physical token count.
        self.model_identity = ((model.expert_routing_assumption_semantics_sha256 or model.config_sha256)
                               if model.num_experts else None)
        ratios = getattr(execution.model, "compress_ratios", ()) or ()
        # Metadata may grow to a different physical curve before reaching
        # the scored selector threshold. Never interpolate across capacities.
        widths = {}
        for identity, fields, axes in execution.kernel_lut.curves:
            if axes == ("query_tokens", "cached_tokens"):
                ratio = dict(fields).get("compress_ratio")
                width = dict(identity[-1]).get("topk_capacity")
                if ratio and width:
                    widths[ratio] = min(width, widths.get(ratio, width))
        self.ratios = tuple((r, widths.get(r)) for r in sorted(set(ratios)) if r > 1)
        self.topk = getattr(execution.model, "index_topk", None)
        self.startup, self.recent = {}, OrderedDict()
        self.routing_bindings, self.slot_prices = {}, {}
        self.routed_programs = {}
        self.group_draws = {}
        self.unit_decode, self.multi_decode = {}, {}
        self.local_prices = ()
        # A switch of physical attention algorithm can split a single
        # logical shape across disjoint measured history domains.
        self.alternatives = {}
        self.families = None

    def add_startup(self, key, graph):
        if key[:3] == ("decode", self.layout, (("decode", 0, 1, 1, 0),)):
            self.local_prices = ()
            self.unit_decode.setdefault(key[3], []).append(graph)
        elif (key[:2] == ("decode", self.layout) and len(key[2]) > 1
              and key[2] == (("decode", 0, 1, 1, 0),) * len(key[2])):
            self.multi_decode.setdefault((len(key[2]), key[3]), []).append(graph)
            if getattr(graph, "routed_paths", None):
                # Sparse histories are independent of expert draws. Build
                # their integer prices at restore, before the first grant.
                for _, curve, x, _, axis, _ in graph.variable:
                    if axis == ("history", 0):
                        curve.clock_column(x)
        if key in self.startup:
            self.alternatives.setdefault(key, []).append(graph)
        else:
            self.startup[key] = graph

    def startup_programs(self):
        for key, graph in self.startup.items():
            yield key, graph
            for other in self.alternatives.get(key, ()):
                yield key, other

    def has_startup(self, step, lengths, *, check_history=False):
        key = _shape(step, lengths, self.ratios, self.topk)
        graph = self.startup.get(key)
        if graph is None:
            return False
        return (not check_history or graph.covers_history(step.schedule)
                or any(g.covers_history(step.schedule) for g in self.alternatives.get(key, ())))

    def remember(self, step, lengths, plan, *, scratch=None, check_history=False):
        startup = scratch is not None
        key = _shape(step, lengths, self.ratios, self.topk)
        if key is None:
            return
        source = scratch if startup else self.execution
        graph = TableGraph.compile(self.execution, self.owners, step.schedule, plan,
                                   source, self.private)
        if graph is not None and (graph.fixed is None or
                                  (check_history and not graph.covers_history(step.schedule))):
            self.stats["graphs_unpriced"] += 1
            return
        if graph is not None:
            if startup:
                self.add_startup(key, graph)
            else:
                # Keep ordinary and cache-write Decode variants side by side.
                self.recent[key] = graph
                self.recent.move_to_end(key)
                if len(self.recent) > 3:
                    self.recent.popitem(last=False)
            self.stats["graphs_prebuilt" if startup else "graphs_compiled"] += 1
        else:
            self.stats["graphs_unsupported"] += 1

    def attach_frame(self, frame, executor=None):
        pool = self.execution.deployment.worker_pools["main"]
        if (pool.parallel_plan.config.data_parallel_size != 1
                or self.execution.host_runtime_prepare_profiles is not None):
            return
        ranks = tuple(pool.physical_ranks_for_pipeline_stage(0))
        if len({self.owners["main", rank] for rank in ranks}) > 1:
            # The public and native-hardware paths need live input records.
            # For a private DP1 frame, first learn each input collective
            # through the existing executor, then carry it as an exact prefix.
            from astermind.engine.comm.native_intra import native_enabled
            if (executor is None or native_enabled(executor.comm.policy, executor.cell_id)
                    or frame.runtime.policy.task_timeout_s is not None):
                return
            frame.input_devices = tuple(executor._device("main", rank) for rank in ranks)
            frame.input_cell = executor.cell_id
            frame.input_prices = {}
        self.local_frame = frame

    def _multi_candidates(self, requests):
        """Same selector as _shape on verified, synchronous rank-zero rows."""
        return self._multi_index(len(requests), (r.computed_tokens for r in requests))

    def _multi_index(self, n, histories):
        boundaries = ()
        if self.ratios:
            lengths = [h + 1 for h in histories]
            longest = max(lengths)
            groups = []
            for ratio, width in self.ratios:
                writes = sum(h % ratio == 0 for h in lengths)
                blocks = longest // ratio
                groups.append((writes, bool(self.topk and blocks > self.topk),
                               max(1, (blocks + width - 1) // width) if width else 0))
            boundaries = tuple(groups)
        return self.multi_decode.get((n, boundaries), ())

    def project_decode(self, schedule, *, multiple=False):
        """Only verified one-token, no-replay native rows can use this index."""
        if (self.local_frame is None or schedule.attention_kv_layout != self.layout
                or schedule.pool_name != "main"):
            return None
        if len(schedule.requests) != 1:
            if multiple and self.compact and self.multi_decode:
                for graph in self._multi_candidates(schedule.requests):
                    plan = self._bind(graph, schedule)
                    if plan is not None:
                        self.stats["startup_graph_hits"] += 1
                        self.stats["decode_graph_hits"] += 1
                        self.stats["multi_decode_steps"] += 1
                        self.stats["graph_slots"] += len(graph.kernels)
                        return plan
            return None
        history = schedule.requests[0].computed_tokens
        graph = self.unit_graph(history)
        if graph is not None:
            plan = self._project(graph, schedule, history)
            if plan is not None:
                self.stats["startup_graph_hits"] += 1
                self.stats["decode_graph_hits"] += 1
                self.stats["graph_slots"] += len(graph.kernels)
                return plan
        return None

    def unit_key(self, history):
        """Use the same compressed-write and selector guards offline and in replay."""
        boundaries = ()
        if self.ratios:
            end = history + 1
            boundaries = []
            for ratio, width in self.ratios:
                blocks, offset = divmod(end, ratio)
                boundaries.append((int(offset == 0), bool(self.topk and blocks > self.topk),
                                   max(1, (blocks + width - 1) // width) if width else 0))
            boundaries = tuple(boundaries)
        return boundaries

    def unit_candidates(self, history):
        return self.unit_decode.get(self.unit_key(history), ())

    def unit_graph(self, history):
        """Same shape boundary and candidate priority as the regular lookup."""
        candidates = self.unit_candidates(history)
        if candidates and candidates[0].path_program is not None:
            return candidates[0]
        return None

    def ordered_source(self, graph):
        execution = self.execution
        if graph.invariant_topk is not None and (
                execution.model.num_experts_per_tok != graph.invariant_topk
                or execution.runtime_inputs.expert_routing.source_kind != "explicit_assumption"):
            return None
        return graph.ordered_recipe(self.local_frame)

    def _project(self, graph, schedule, history=None):
        frame = self.local_frame
        runtime = frame.runtime
        if runtime.tasks or runtime.active or runtime.flows or runtime.isl.usage:
            return None
        recipe = self.ordered_source(graph)
        if recipe is None or (graph.invariant_topk is not None and schedule.token_count != 1):
            return None
        execution = self.execution
        started = perf_counter()
        if history is None:
            history = sum(row.computed_tokens for row in schedule.requests if row.phase == "decode")
        result = graph.path_program.evaluate(recipe, history)
        if result is None:
            return None
        elapsed, point, linear = result
        elapsed = finish_ordered(frame, elapsed, recipe.count, schedule.token_count)
        if elapsed is None:
            return None
        self.record_path(graph, recipe, 1, point, linear, schedule.pool_name)
        execution._phase_wall_time_s["kernel_prediction"] += perf_counter() - started
        return TimedPlan({}, (), None,
                         dict(duration=Time.from_ticks(elapsed), ordered_path=True))

    def group_quote(self, computed, step_id):
        """Evaluate the current issued rows, without synthesizing a schedule.

        Only startup plans for rank-zero pure Decode with one new token per
        request are indexed here. Untested selectors or unsupported routing
        return the same issued decision to the ordinary executor.
        """
        candidates = self._multi_index(len(computed), computed.values())
        if not candidates:
            return None
        graph = candidates[0]
        program = graph.path_program
        constant = None
        if program is None:
            draw = self.group_draws.get(id(graph))
            if draw is None:
                return None
            sizes = draw(step_id, dimensions=True)
            if sizes is None:
                return None
            built = self._routed_program(graph, sizes)
            if built is None:
                return None
            program, constant = built
        elif graph.invariant_topk is not None:
            return None
        recipe = graph.ordered_recipe(self.local_frame)
        if recipe is None:
            return None
        result = program.evaluate(recipe, sum(computed.values()))
        if result is None:
            return None
        duration, point, linear = result
        return graph, recipe, duration, point, linear, constant

    def _project_routed(self, graph, schedule, routes):
        frame = self.local_frame
        runtime = frame.runtime
        if runtime.tasks or runtime.active or runtime.flows or runtime.isl.usage:
            return None
        sizes = tuple((r.active, r.rows) for r in routes)
        built = self._routed_program(graph, sizes)
        if built is None:
            return None
        program, constant = built
        if id(graph) not in self.group_draws:
            self.group_draws[id(graph)] = graph.routing.direct_sizes(self.execution, schedule,
                                                                     self.model_identity)
        history = sum(r.computed_tokens for r in schedule.requests if r.phase == "decode")
        recipe = graph.ordered_recipe(frame)
        if recipe is None:
            return None
        result = program.evaluate(recipe, history)
        if result is None:
            return None
        duration, point, linear = result
        duration = finish_ordered(frame, duration, recipe.count, schedule.token_count)
        if duration is None:
            return None
        self.record_path(graph, recipe, 1, point, linear, schedule.pool_name, routed=constant)
        self.stats["routed_column_steps"] += 1
        return TimedPlan({}, (), None,
                         dict(duration=Time.from_ticks(duration), ordered_path=True))

    def _routed_program(self, graph, sizes):
        # The key includes every group, never just a batch size or hit rate.
        # A strong reference prevents id reuse when the recent bank evicts.
        key = id(graph), sizes
        entry = self.routed_programs.get(key)
        if entry is None:
            if len(self.routed_programs) >= 128:
                return None
            from .table_paths import PathProgram
            built = PathProgram.with_routes(graph.routed_paths, len(graph.operands), graph.variable, sizes)
            entry = self.routed_programs[key] = graph, built
        return entry[1]

    def record_path(self, graph, recipe, n, point, linear, pool, *, routed=None):
        execution = self.execution
        counts = execution.kernel_lut.stats
        if n == 1:
            counts.update(graph.fixed[2])
        else:
            for key, value in graph.fixed[2].items():
                counts[key] += n * value
        if point:
            counts["offline_point"] += point
        if linear:
            counts["offline_linear"] += linear
        counts["offline_isl"] += recipe.count * n
        counts["compact_dags"] += n
        if routed is not None:
            if n == 1:
                counts.update(routed)
            else:
                for key, value in routed.items():
                    counts[key] += n * value
            counts["routed_path_evaluations"] += n
        else:
            counts["path_evaluations"] += n
        if graph.workspace:
            capacities = execution._source_workspace_capacity_by_pool
            previous = capacities.get(pool)
            if previous != graph.workspace:
                capacities[pool] = (graph.workspace if previous is None else
                    tuple(max(a, b) for a, b in zip(previous, graph.workspace, strict=True)))
        execution._executed_workloads += n

    def _bind(self, graph, schedule):
        if self.local_frame is not None and graph.path_program is not None:
            result = self._project(graph, schedule)
            if result is not None:
                return result
        return graph.bind(self.execution, schedule, self.compact, model_identity=self.model_identity,
                          frame=self.local_frame, bindings=self.routing_bindings,
                          slot_prices=self.slot_prices,
                          routed_project=self._project_routed if self.local_frame and self.compact else None)

    def lookup(self, step, lengths):
        key = _shape(step, lengths, self.ratios, self.topk)
        # Several implementation variants (e.g. split attention) can have
        # the same request shape but disjoint physical table domains.
        if self.families is not None and key is not None:
            kind, candidates, bound = self.families.candidates(key)
            for graph in candidates:
                result = self._bind(graph, step.schedule)
                if result is not None:
                    self.stats["startup_graph_hits"] += 1
                    self.stats[key[0] + "_graph_hits"] += 1
                    self.stats[kind + "_family_hits"] += 1
                    if bound:
                        self.stats["family_parameter_hits"] += 1
                    self.stats["graph_slots"] += len(graph.kernels)
                    return result
            self.stats[kind + "_family_misses"] += 1
            banks = (self.recent,)
        else:
            banks = (self.startup, self.recent)
        for bank in banks:
            graph = bank.get(key)
            if graph is None:
                continue
            result = self._bind(graph, step.schedule)
            if result is None and bank is self.startup:
                for graph in self.alternatives.get(key, ()):
                    result = self._bind(graph, step.schedule)
                    if result is not None:
                        break
            if result is not None:
                if bank is self.recent:
                    self.recent.move_to_end(key)
                else:
                    self.stats["startup_graph_hits"] += 1
                self.stats[key[0] + "_graph_hits"] += 1
                self.stats["graph_slots"] += len(graph.kernels)
                return result
        if key is None:
            reason = "graph_ineligible"
        elif key in self.startup or key in self.recent:
            reason = "graph_bind_misses"
        else:
            reason = "graph_shape_misses"
        self.stats[reason] += 1
        self.stats["graph_fallbacks"] += 1
        return None
