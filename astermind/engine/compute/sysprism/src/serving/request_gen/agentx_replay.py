"""Timestamped AgentX session trees on the simulator's elapsed clock.

Implements the agentx-harness sampled-history, primer, pressure, profiling,
spawn/join and idle-watchdog rules. Requests use the existing analytical
model and representative token identities, not the external harness runtime.
Recorded intervals establish ordering only; they never price model work.
"""

from dataclasses import dataclass, field, replace
import hashlib
import heapq
import math
from types import MappingProxyType

import numpy as np

from astermind.engine.compute.sysprism.src.serving.request_gen.agentx_sessions import AgentxPrompts
from astermind.engine.compute.sysprism.src.serving.request_gen.agentx_workload import BLOCK_TOKENS, AgentxWorkload, hash_ids_at
from astermind.engine.compute.sysprism.src.serving.request_gen.closed_loop import ClosedLoopClients
from astermind.engine.compute.sysprism.src.serving.request_gen.request_stream import RequestSpec, RequestStream, RequestStreamDigest


def agentx_profile_output_tokens(turn):
    """Official replay asks for at least one output token; source stays raw."""
    return max(1, turn.out_tokens)


@dataclass
class _Stream:
    turns: tuple
    parent: int | None = None
    join: int | None = None
    marker: float | None = None
    end: float | None = None
    branch_kind: str = 'explicit'
    next_index: int = 0
    active: bool = False


@dataclass
class _Tree:
    lane: int
    trace_id: str
    instance: int
    streams: dict
    origin: float
    completed: set = field(default_factory=set)
    dependencies: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    in_flight: set = field(default_factory=set)
    idle_since: float | None = None
    source_request: dict | None = None


def _session_streams(trace, first=0, stop=None):
    streams = {'root': _Stream(trace.turns, active=True)}
    for index, turn in enumerate(trace.turns):
        for session in turn.subagent_sessions:
            if (session.parent_turn_index != index or session.source_start_s is None
                    or session.source_end_s is None):
                raise ValueError('AgentX child requires source spawn/join metadata')
            if index < first or (stop is not None and index >= stop):
                continue
            if stop is not None and session.join_turn_index is not None and session.join_turn_index >= stop:
                raise ValueError('CC session selection cuts through a child join')
            sid = 'child:' + session.agent_id
            if sid in streams:
                raise ValueError('duplicate AgentX child stream')
            streams[sid] = _Stream(session.turns, index, session.join_turn_index,
                session.source_start_s, session.source_end_s, branch_kind=session.branch_kind)
    return streams


def _session_dependencies(streams, *, first=0, stop=None):
    dependencies = {}
    # Latest known completed interval per other stream (official replay gate).
    for sid, stream in streams.items():
        for index, turn in enumerate(stream.turns):
            if sid == 'root' and (index < first or (stop is not None and index >= stop)):
                continue
            predecessors = set()
            if index:
                predecessors.add((sid, index - 1))
            for other_id, other in streams.items():
                if other_id == sid:
                    continue
                candidates = [(t.timestamp_s + (0. if t.api_time_s is None else t.api_time_s), i)
                    for i, t in enumerate(other.turns)
                    if t.timestamp_s < turn.timestamp_s
                    and t.timestamp_s + (0. if t.api_time_s is None else t.api_time_s) <= turn.timestamp_s + 1e-9]
                if candidates:
                    predecessors.add((other_id, max(candidates)[1]))
            if sid == 'root':
                for child_id, child in streams.items():
                    if child_id != 'root' and child.join == index:
                        predecessors.add((child_id, len(child.turns) - 1))
            dependencies[(sid, index)] = predecessors
    for edges in dependencies.values():
        edges.intersection_update(dependencies)
    return dependencies


def _child_start(streams, child):
    parent = streams['root'].turns[child.parent]
    group_start = min(s.marker for s in streams.values()
        if s.parent == child.parent and s.join == child.join and s.branch_kind == child.branch_kind)
    on_issue = parent.api_time_s is not None and group_start < parent.timestamp_s + parent.api_time_s
    reference = parent.timestamp_s if on_issue else group_start
    return on_issue, max(0., child.turns[0].timestamp_s - reference)


class FiniteAgentxReplay(ClosedLoopClients):
    """Drain a set of session trees, throttling roots or outstanding requests.

    The source time of a completed API call determines precedence. Recorded
    gaps and spawn offsets shift to the simulated issue/completion clock.
    Only released requests materialize their synthetic chunk contents.
    """

    def __init__(self, sessions, root_arrivals, *, concurrency_unit, concurrency):
        if (concurrency_unit not in ("request", "session")
                or type(concurrency) is not int or concurrency < 1):
            raise ValueError("invalid AgentX concurrency limit or unit")
        self._arrival_transform = None
        self.unit = concurrency_unit
        self._client_count = concurrency
        self._ready = []
        self._pending_sessions = []
        self._outstanding = set()
        self._assigned_arrival_s = {}
        self._remaining = {}
        self._active_sessions = set()
        self._ready_roots = set()
        self._completed = set()
        self._turns = {}
        self._prompts = AgentxPrompts("serving-cc-v1")
        self._issued = RequestStreamDigest()
        self._successors = {}
        self._waiting = {}
        self._due = {}
        self.records = {}
        self.peak_requests = self.peak_sessions = 0
        self._requests = {}
        for session, ((trace, first, stop), arrival) in enumerate(
                zip(sessions, root_arrivals, strict=True)):
            if (type(first) is not int or type(stop) is not int
                    or not 0 <= first < stop <= len(trace.turns)):
                raise ValueError(f"invalid turn selection for trace {trace.trace_id}")
            if type(arrival) not in (float, int) or not math.isfinite(arrival) or arrival < 0:
                raise ValueError("session arrival must be finite and nonnegative")
            streams = _session_streams(trace, first, stop)
            deps = _session_dependencies(streams, first=first, stop=stop)
            self._remaining[session] = len(deps)
            names = {node: f"cc-{session}-{node[0]}-{node[1]}" for node in deps}
            for (sid, index), predecessors in deps.items():
                rid = names[(sid, index)]
                stream = streams[sid]
                turn = stream.turns[index]
                self._requests[rid] = RequestSpec(0., rid, turn.in_tokens, agentx_profile_output_tokens(turn))
                self._turns[rid] = stream.turns
                edges = {(names[parent], "complete"): (turn.gap_s if parent[0] == sid else 0.)
                         for parent in sorted(predecessors)}
                if sid != "root" and index == 0:
                    on_issue, delay = _child_start(streams, stream)
                    edges[(names[("root", stream.parent)], "issue" if on_issue else "complete")] = delay
                # A slice may start midway through a chain. Its first turn
                # must carry its own prefix, independent of omitted turns.
                first_in_slice = sid == "root" and index == first
                chunks = tuple(hash_ids_at(stream.turns, index)) if first_in_slice else turn.new_hash_ids
                self.records[rid] = dict(session=session, trace_id=trace.trace_id, stream=sid,
                    turn_index=index, raw_output_tokens=turn.out_tokens, source_gap_s=turn.gap_s,
                    cache_namespace=f"cc:{trace.trace_id}:{session}", chunk_tokens=BLOCK_TOKENS,
                    lcp_chunks=0 if first_in_slice else turn.lcp_blocks, new_chunk_ids=chunks,
                    dependencies=[
                        dict(request_id=parent, event=kind, offset_s=delay)
                        for (parent, kind), delay in edges.items()])
                self._waiting[rid] = len(edges)
                self._due[rid] = 0.
                for edge, delay in edges.items():
                    if edge not in self._successors:
                        self._successors[edge] = []
                    self._successors[edge].append((rid, delay))
            root = names[("root", first)]
            if self._waiting[root]:
                raise ValueError("selected CC session does not start at a free root")
            heapq.heappush(self._pending_sessions, (arrival, session, root))
        self.canonical_stream = RequestStream(self._requests.values())
        self._canonical = self.canonical_stream.requests
        self._release_sessions(0.)

    def _release_sessions(self, now):
        while self._pending_sessions:
            if self.unit == "session" and len(self._active_sessions) + len(self._ready_roots) >= self.client_count:
                break
            due, session, rid = heapq.heappop(self._pending_sessions)
            heapq.heappush(self._ready, (max(now, due), session, rid))
            self._ready_roots.add(session)

    def _satisfy(self, parent, event, now):
        key = parent, event
        if key not in self._successors:
            return
        for rid, delay in self._successors.pop(key):
            self._due[rid] = max(self._due[rid], now + delay)
            self._waiting[rid] -= 1
            if self._waiting[rid] == 0:
                heapq.heappush(self._ready, (self._due[rid], self.records[rid]["session"], rid))

    def next_event_time_s(self, now):
        if self._issue_end_time_s is not None and (now > self._issue_end_time_s
                or self._ready and self._ready[0][0] > self._issue_end_time_s):
            return None
        if self.unit == "request" and len(self._outstanding) >= self.client_count:
            return None
        if self._ready:
            return max(now, self._ready[0][0])
        if not self._outstanding and len(self._completed) != len(self._requests):
            raise RuntimeError("CC session dependencies cannot make progress")
        return None

    def initial_requests(self):
        return self.advance_time(0.)

    def advance_time(self, now):
        issued = []
        while self.next_event_time_s(now) == now:
            due, session, rid = heapq.heappop(self._ready)
            record = self.records[rid]
            self._ready_roots.discard(session)
            self._active_sessions.add(session)
            self._outstanding.add(rid)
            self._assigned_arrival_s[rid] = now
            self.peak_requests = max(self.peak_requests, len(self._outstanding))
            self.peak_sessions = max(self.peak_sessions, len(self._active_sessions))
            record.update(ready_s=due, issued_s=now)
            hashes = tuple(hash_ids_at(self._turns[rid], record["turn_index"]))
            prompt = self._prompts.prompt(record["trace_id"], session, hashes)
            request = replace(self._requests[rid], arrival_time_s=now, prompt_token_ids=prompt,
                              cache_namespace=record["cache_namespace"])
            self._issued.update(request)
            issued.append(self._visible(request))
            self._satisfy(rid, "issue", now)
        return tuple(issued)

    def is_prefill_terminal_request(self, request_id):
        return self._requests[request_id].output_tokens == 1

    def successors_of(self, request_id, finish_time_s):
        if (request_id not in self._outstanding or not math.isfinite(finish_time_s)
                or finish_time_s < self._assigned_arrival_s[request_id]):
            raise ValueError("CC completion must match a currently outstanding request")
        self._outstanding.remove(request_id)
        self._completed.add(request_id)
        self._satisfy(request_id, "complete", finish_time_s)
        record = self.records[request_id]
        record["completed_s"] = finish_time_s
        session = record["session"]
        self._remaining[session] -= 1
        if self._remaining[session] == 0:
            self._active_sessions.remove(session)
            self._prompts.forget(record["trace_id"], session)
            self._release_sessions(finish_time_s)
        # The engine drains all simultaneous completions before issuing.
        return ()

    def effective_request_stream(self):
        if len(self._completed) != len(self._requests) or self._active_sessions:
            raise RuntimeError("finite CC run did not drain every selected request and session")
        # Preserve the actual order of ties (including child releases) without
        # keeping every expanded prompt alive until report generation.
        return RequestStream(self.issued_requests())

    def observed_stream_sha256(self):
        """Digest the actual issued prompts without requiring a complete cohort."""
        return self._issued.hexdigest() if self._assigned_arrival_s else None

    @property
    def issued_stream_sha256(self):
        if len(self._assigned_arrival_s) != len(self._requests):
            raise RuntimeError("finite CC run did not issue every request")
        return self._issued.hexdigest()


class AgentxReplayController(ClosedLoopClients):
    """Replay session trees or independent fixed-concurrency source requests.

    Session warmup and profiling share a tree namespace. Independent natural
    requests share source identities within a corpus cycle, while request IDs
    remain fresh and only real native cache lookup determines cache hits.
    """

    def __init__(self, workload, concurrency, *, max_context_tokens, vocab_size,
                 random_seed=42, start_min_ratio=.25, start_max_ratio=.75,
                 warmup_requests_per_lane=None, controlled_hit_percent=None,
                 prefill_instances=1, profiling_grace_s=0., history_initialization='requests',
                 native_prefix_cache_drop_blocks=0, concurrency_unit='session', preserve_waits=False):
        if not isinstance(workload, AgentxWorkload):
            raise TypeError('AgentX replay requires an AgentxWorkload')
        if concurrency_unit not in ('session', 'request'):
            raise ValueError('AgentX concurrency unit must be session or request')
        if type(preserve_waits) is not bool:
            raise TypeError('preserve_waits must be boolean')
        if preserve_waits and concurrency_unit!='session':
            raise ValueError('preserve_waits applies only to session concurrency')
        if (type(concurrency) is not int or concurrency < 1
                or concurrency_unit == 'session' and concurrency > len(workload.traces)):
            raise ValueError('AgentX lanes require a nonempty source pool')
        if len(workload.traces) != workload.corpus_stats['eligible_traces']:
            raise ValueError('AgentX replay requires the entire eligible corpus')
        if type(max_context_tokens) is not int or max_context_tokens < 64:
            raise ValueError('AgentX context must hold a native block')
        if type(vocab_size) is not int or vocab_size < 3:
            raise ValueError('AgentX vocabulary must hold representative tokens')
        if type(random_seed) is not int or random_seed < 0:
            raise ValueError('AgentX seed must be nonnegative')
        if history_initialization not in ('requests', 'initial_state'):
            raise ValueError('history_initialization must be requests or initial_state')
        if warmup_requests_per_lane is None:
            warmup_requests_per_lane = 0 if history_initialization == 'initial_state' else 10
        if history_initialization == 'initial_state' and warmup_requests_per_lane != 0:
            raise ValueError('initial_state starts profiling without pressure warmup')
        if concurrency_unit == 'request' and (history_initialization != 'initial_state'
                or controlled_hit_percent is not None and prefill_instances != 1):
            raise ValueError('request concurrency requires direct initial_state; controlled Cache requires one P')
        if (type(warmup_requests_per_lane) is not int or warmup_requests_per_lane < 0
                or any(type(ratio) not in (int, float) or not math.isfinite(ratio)
                    for ratio in (start_min_ratio, start_max_ratio))
                or not 0 <= start_min_ratio <= start_max_ratio <= 1):
            raise ValueError('invalid AgentX snapshot or warmup configuration')
        if controlled_hit_percent is not None and (
                type(controlled_hit_percent) is not int or not 0 <= controlled_hit_percent <= 100):
            raise ValueError('controlled hit must be an integer percentage from0through100')
        if type(prefill_instances) is not int or prefill_instances < 1:
            raise ValueError('controlled preload needs positive P instance count')
        if (type(profiling_grace_s) not in (int, float)
                or not math.isfinite(profiling_grace_s) or profiling_grace_s < 0):
            raise ValueError('AgentX profiling grace must be finite and nonnegative')
        self._workload = workload
        self._concurrency_unit = concurrency_unit
        self._preserve_waits = preserve_waits
        self._client_count = concurrency
        self._context = max_context_tokens
        self._vocab = vocab_size
        self._seed = random_seed
        self._ratios = (start_min_ratio, start_max_ratio)
        self._quota = warmup_requests_per_lane
        self._history_initialization = history_initialization
        self._initial_cache_plan = None
        self.initial_cache_receipts = []
        self._initial_cache_ready = False
        self._warm_counts = [0] * concurrency
        self._pool = tuple(workload.traces)  # official default sequential sampler
        self._pool_cursor = 0
        self._instances = {tid: 0 for tid in self._pool}
        self._trees = {}
        self._sessions_started = 0
        self._request_templates = tuple(
            (tid, sid, index, turns)
            for tid, trace in workload.traces.items()
            for sid, turns in (('root', trace.turns), *(
                ('child:' + session.agent_id, session.turns)
                for turn in trace.turns for session in turn.subagent_sessions))
            for index in range(len(turns))) if concurrency_unit == 'request' else ()
        if concurrency_unit == 'request' and not self._request_templates:
            raise ValueError('request concurrency requires nonempty source request templates')
        self._request_template_cursor = 0
        self._request_origins = {}
        self._prompts = AgentxPrompts('agentx-fp8-replay', token_id_range=(1, min(vocab_size, 100000)))
        self._issued = {}
        self._completed_requests = {}
        self._request_nodes = {}
        self._request_phases = {}
        self._lengths = {}
        self._prompt_lengths = {}
        self.prompt_lengths_by_request = MappingProxyType(self._prompt_lengths)
        self.receipts = []
        self.preload_receipts = []
        self._serial = 0
        self._started = False
        self._phase = 'primers'
        self.profile_start_time_s = None
        self._profiling_duration_s = None
        self._profiling_grace_s = float(profiling_grace_s)
        self._admissions_stopped = False
        self._actual_end_time_s = None
        self._cancelled_requests = {}
        self._suppressed_replay_turns = 0
        self._global_idle_since = None
        self._primers = {}
        self._primer_done = set()
        self._primer_base = 0.
        if type(native_prefix_cache_drop_blocks) is not int or native_prefix_cache_drop_blocks not in (0, 1):
            raise ValueError('native prefix-cache source drop must be zero or one block')
        self._native_prefix_cache_drop_blocks = native_prefix_cache_drop_blocks
        self._controlled_hit = controlled_hit_percent
        self.hit_plan = {}
        self._preload_issued = {}
        self._preload_done = set()
        self.preload_tokens = 0
        all_turns = []
        for trace in workload.traces.values():
            for turn in trace.turns:
                all_turns.append(turn)
                for session in turn.subagent_sessions:
                    all_turns.extend(session.turns)
        for turn in all_turns:
            if turn.timestamp_s is None:
                raise ValueError('timestamped AgentX replay requires schema4 source timestamps; rebuild the workload')
            self._effective_input(turn)
        if controlled_hit_percent is not None:
            self.preload_tokens = max(self._hit_for_turn(turn)['shared_prefix_tokens'] for turn in all_turns)
        self._common = self._prompts.prompt('controlled-common-prefix', 0,
            tuple(range(self.preload_tokens // 64)))
        self._preload_pool = ({f'controlled-preload-{i}': f'prefill-{i}' for i in range(prefill_instances)}
            if self.preload_tokens else {})
        self.preload_request_ids = tuple(self._preload_pool)
        if self.preload_request_ids:
            self._phase = 'preloads'
        for lane in range(concurrency):
            tree = self._new_tree(lane, sampled=True)
            self._trees[lane] = tree
        primers = []
        for lane, tree in self._trees.items():
            for sid, stream in tree.streams.items():
                if stream.active and 0 < stream.next_index < len(stream.turns):
                    index = stream.next_index - 1
                    lead = min(10., max(0., tree.origin - stream.turns[index].timestamp_s))
                    primers.append((lane, sid, index, lead))
        max_lead = max((row[3] for row in primers), default=0.)
        for lane, sid, index, lead in primers:
            rid = self._request_id(lane, sid, index, 'primer')
            self._primers[rid] = (lane, sid, index, max_lead - lead)
        # A static shape contract, not a request budget or evidence of issue.
        contracts = []
        for lane, tree in self._trees.items():
            for sid, stream in tree.streams.items():
                for index, turn in enumerate(stream.turns):
                    rid = f'contract-l{lane}-{sid}-t{index}'
                    contracts.append(RequestSpec(0., rid, self._effective_input(turn), agentx_profile_output_tokens(turn)))
                    self._prompt_lengths[rid] = self._effective_input(turn)
        for rid in self.preload_request_ids:
            contracts.append(RequestSpec(0., rid, self.preload_tokens, 0))
            self._prompt_lengths[rid] = self.preload_tokens
        self.canonical_stream = RequestStream(contracts)
        if history_initialization == 'initial_state':
            self._phase = 'initial_state'

    def initial_cache_requests(self, ingress_pools):
        """Explicit initial condition, not issued or completed model requests.

        Histories use deterministic lane-modulo-pool placement. This defines
        an initial state, not equivalence to the old interleaved primer order.
        Controlled common prefixes are pinned only across this import batch so
        later histories cannot displace the declared initial snapshot. The
        simulator releases that artificial owner before request admission;
        native LRU eviction is authoritative during the measured window.
        """
        if self._history_initialization == 'requests':
            return ()
        if (self._started or self._initial_cache_plan is not None
                or not ingress_pools or len(ingress_pools) != len(set(ingress_pools))):
            raise ValueError('initial KV plan requires fresh nonempty ingress pools')
        plan = []
        for rid, pool in self._preload_pool.items():
            if pool not in ingress_pools:
                raise ValueError('controlled initial KV pool is not deployed')
            request = RequestSpec(0., rid, self.preload_tokens, 0,
                prompt_token_ids=self._common, output_token_ids=())
            plan.append((pool, request, True))
        for rid, (lane, sid, index, delay) in sorted(self._primers.items(), key=lambda item: (item[1][3], item[0])):
            tree = self._trees[lane]
            request = self._make_turn_request(rid, tree, sid, index, 0., outputs=0)
            plan.append((ingress_pools[lane % len(ingress_pools)], request, False))
        self._initial_cache_plan = tuple(plan)
        return self._initial_cache_plan

    def acknowledge_initial_cache(self, receipts):
        if self._history_initialization == 'requests':
            if receipts:
                raise ValueError('request-based preparation cannot import initial KV')
            return
        if self._initial_cache_plan is None or self._initial_cache_ready:
            raise ValueError('initial KV acknowledgement requires its unconsumed plan')
        if len(receipts) != len(self._initial_cache_plan):
            raise ValueError('initial KV receipt count disagrees with import plan')
        for (pool, request, retain), receipt in zip(self._initial_cache_plan, receipts, strict=True):
            if (receipt['request_id'] != request.request_id or receipt['pool'] != pool
                    or receipt['source'] != 'declared_initial_kv_state'
                    or receipt['input_tokens'] != request.input_tokens
                    or receipt['retained'] is not retain
                    or receipt['model_forward_executed'] is not False
                    or receipt['generated_output_tokens'] != 0 or receipt['admitted_requests'] != 0):
                raise ValueError('initial KV receipt changed the explicit initial state')
        self.initial_cache_receipts = list(receipts)
        self._initial_cache_ready = True
        self.receipts.append({'event': 'initial_kv_state', 'time_s': 0.,
            'entries': len(receipts), 'source': 'declared_initial_kv_state',
            'placement': 'lane_modulo_ingress_pool', 'initialization_order': 'primer_delay_then_identity',
            'model_forward_executed': False, 'pressure_requests': 0})
        self._begin_profile(0.)

    @property
    def requires_observation_end(self):
        return True

    def effective_observation_end_time_s(self, duration_s):
        if (type(duration_s) not in (int, float)
                or not math.isfinite(duration_s) or duration_s <= 0):
            raise ValueError('AgentX replay requires a finite positive profiling duration')
        if self._profiling_duration_s is not None and duration_s != self._profiling_duration_s:
            raise ValueError('AgentX profiling duration cannot change during replay')
        self._profiling_duration_s = float(duration_s)
        if self.profile_start_time_s is None:
            return None
        if self._actual_end_time_s is not None:
            return self._actual_end_time_s
        return self._nominal_stop_time_s() + self._profiling_grace_s

    @property
    def observation_complete(self):
        return self._actual_end_time_s is not None

    def _nominal_stop_time_s(self):
        if self.profile_start_time_s is None or self._profiling_duration_s is None:
            return None
        return self.profile_start_time_s + self._profiling_duration_s

    def _stop_admissions(self, now):
        nominal = self._nominal_stop_time_s()
        if nominal is None or now < nominal or self._admissions_stopped:
            return
        self._admissions_stopped = True
        self._phase = 'draining'
        self._suppressed_replay_turns = sum(len(tree.pending) for tree in self._trees.values())
        for tree in self._trees.values():
            tree.pending.clear()
        self.receipts.append({'event': 'profiling_admissions_stop', 'time_s': nominal})

    def _finish_drain(self, now, *, cancel_at_deadline=False):
        if not self._admissions_stopped or self.observation_complete:
            return
        outstanding = [rid for tree in self._trees.values() for rid in tree.in_flight]
        deadline = self._nominal_stop_time_s() + self._profiling_grace_s
        if outstanding and (now < deadline or not cancel_at_deadline):
            return
        for rid in outstanding:
            self._cancelled_requests[rid] = now
            lane, sid, _ = self._request_nodes[rid]
            receipt_stream = self._request_origins[rid]['stream'] if self._concurrency_unit == 'request' else sid
            self.receipts.append({'event': 'cancelled', 'request_id': rid, 'lane': lane,
                'stream': receipt_stream, 'phase': self._request_phases[rid], 'cancelled_s': now,
                'reason': 'profiling_grace_expired'})
        for tree in self._trees.values():
            tree.in_flight.clear()
        self._actual_end_time_s = now
        self._phase = 'complete'

    def lifecycle_receipt(self):
        nominal = self._nominal_stop_time_s()
        profile_ids = tuple(rid for rid, phase in self._request_phases.items() if phase == 'profiling')
        completed = tuple(rid for rid in profile_ids if rid in self._completed_requests)
        cancelled = tuple(rid for rid in profile_ids if rid in self._cancelled_requests)
        outstanding = tuple(rid for rid in profile_ids
            if rid not in self._completed_requests and rid not in self._cancelled_requests)
        return {'nominal_stop_time_s': nominal,
            'drain_deadline_time_s': None if nominal is None else nominal + self._profiling_grace_s,
            'actual_end_time_s': self._actual_end_time_s, 'profiling_grace_s': self._profiling_grace_s,
            'admissions_stopped': self._admissions_stopped,
            'issued_requests': len(profile_ids), 'completed_requests': len(completed),
            'cancelled_requests': len(cancelled), 'censored_requests': len(cancelled),
            'outstanding_requests': len(outstanding),
            'completed_request_ids': completed, 'cancelled_request_ids': cancelled,
            'censored_request_ids': cancelled, 'outstanding_request_ids': outstanding,
            'suppressed_replay_turns': self._suppressed_replay_turns}

    def _effective_input(self, turn):
        count = min(turn.in_tokens, (self._context - agentx_profile_output_tokens(turn)) // 64 * 64)
        if count < 64:
            raise ValueError('original AgentX output leaves no input capacity')
        return count

    def _hit_for_turn(self, turn):
        effective = self._effective_input(turn)
        requested = effective * self._controlled_hit // 100
        target_blocks = requested // 64
        # vLLM FullAttentionManager reserves one final prompt/logits block;
        # MTP additionally drops the last cache-hit block (drop_eagle_block).
        # Share that extra block when possible rather than fabricating a hit.
        drop = self._native_prefix_cache_drop_blocks
        shared_blocks = min(target_blocks + drop, (effective - 1) // 64) if target_blocks else 0
        return {'original_requested_hit_tokens': turn.in_tokens * self._controlled_hit // 100,
            'effective_requested_hit_tokens': requested,
            'shared_prefix_tokens': shared_blocks * 64,
            'native_prefix_cache_drop_blocks': drop,
            'native_legal_hit_tokens': max(0, shared_blocks - drop) * 64}

    def _new_tree(self, lane, *, sampled):
        if self._concurrency_unit == 'request':
            return self._new_request_tree(lane)
        tid = self._pool[self._pool_cursor % len(self._pool)]
        self._pool_cursor += 1
        instance = self._instances[tid]
        self._instances[tid] += 1
        trace = self._workload.traces[tid]
        streams = _session_streams(trace)
        times = [turn.timestamp_s for stream in streams.values() for turn in stream.turns]
        low, high = min(times), max(times)
        origin = low
        if sampled:
            seed = int.from_bytes(hashlib.sha256(f'{self._seed}:{tid}:{lane}'.encode()).digest()[:8], 'big')
            origin = float(np.random.default_rng(seed).uniform(
                low + self._ratios[0] * (high - low), low + self._ratios[1] * (high - low)))
        tree = _Tree(lane, tid, instance, streams, origin)
        for sid, stream in streams.items():
            if sampled:
                stream.next_index = next((i for i, t in enumerate(stream.turns)
                    if t.timestamp_s >= origin), len(stream.turns))
                tree.completed.update((sid, i) for i in range(stream.next_index))
                if sid != 'root':
                    stream.active = stream.parent < streams['root'].next_index
            if not stream.active:
                stream.next_index = 0
        tree.dependencies = _session_dependencies(streams)
        self._sessions_started += 1
        self.receipts.append({'event': 'session_start', 'lane': lane, 'trace_id': tid,
            'session_instance': instance, 'sampled_source_time_s': origin,
            'sampled': sampled, 'phase': self._phase,
            'initial_positions': {sid: stream.next_index for sid, stream in streams.items() if stream.active}})
        return tree

    def _new_request_tree(self, lane):
        """One ready source-shaped request, with no replay timing dependencies."""
        ordinal = self._request_template_cursor
        template_index = ordinal % len(self._request_templates)
        tid, sid, index, turns = self._request_templates[template_index]
        self._request_template_cursor += 1
        source = turns[index]
        # Source turns are delta encoded against earlier turns. A standalone
        # request must reconstruct that full logical prompt before rewrapping.
        turn = replace(source, lcp_blocks=0, new_hash_ids=tuple(hash_ids_at(turns, index)),
            timestamp_s=0., gap_s=0.)
        instance = self._instances[tid]
        self._instances[tid] += 1
        origin = {'trace_id': tid, 'stream': sid, 'turn': index,
            'source_timestamp_s': source.timestamp_s, 'recorded_gap_s': source.gap_s,
            'template_index': template_index, 'pool_cycle': ordinal // len(self._request_templates)}
        tree = _Tree(lane, tid, instance, {'root': _Stream((turn,), active=True)}, 0.,
            dependencies={('root', 0): set()}, source_request=origin)
        self._sessions_started += 1
        self.receipts.append({'event': 'request_slot_start', 'lane': lane,
            'request_instance': instance, 'phase': self._phase, **origin})
        return tree

    def _request_id(self, lane, sid, index, phase):
        self._serial += 1
        return f'agentx-l{lane}-{sid}-t{index}-{phase}-r{self._serial}'

    def _issue(self, tree, sid, index, now, *, phase):
        stream = tree.streams[sid]
        turn = stream.turns[index]
        rid = self._request_id(tree.lane, sid, index, phase)
        return self._issue_named(rid, tree, sid, index, now, phase=phase)

    def _issue_named(self, rid, tree, sid, index, now, *, phase):
        turn = tree.streams[sid].turns[index]
        outputs = agentx_profile_output_tokens(turn) if phase == 'profiling' else 1
        request = self._make_turn_request(rid, tree, sid, index, now, outputs=outputs)
        effective = request.input_tokens
        self._issued[rid] = request
        self._lengths[rid] = request
        self._request_nodes[rid] = (tree.lane, sid, index)
        self._request_phases[rid] = phase
        self._prompt_lengths[rid] = effective
        tree.in_flight.add(rid)
        tree.idle_since = None
        self._global_idle_since = None
        self.receipts.append({'event': 'issue', 'request_id': rid, 'lane': tree.lane,
            'trace_id': tree.trace_id, 'session_instance': tree.instance, 'stream': sid,
            'turn': index, 'phase': phase, 'arrival_s': now, 'source_timestamp_s': turn.timestamp_s,
            'original_input_tokens': turn.in_tokens, 'effective_input_tokens': effective,
            'source_output_tokens': turn.out_tokens, 'original_output_tokens': outputs,
            'effective_output_tokens': outputs, 'recorded_gap_s': turn.gap_s})
        if self._concurrency_unit == 'request':
            if tree.source_request is None:
                raise RuntimeError('request concurrency lost source request provenance')
            self._request_origins[rid] = tree.source_request
            self.receipts[-1].update(tree.source_request, applied_gap_s=0.,
                concurrency_unit='request', request_slot=tree.lane)
        if phase != 'primer':
            tree.streams[sid].next_index = index + 1
            if phase == 'pressure':
                self._warm_counts[tree.lane] += 1
            if sid == 'root':
                self._spawn(tree, index, now, on_issue=True)
        return request

    def _make_turn_request(self, rid, tree, sid, index, now, *, outputs):
        turn = tree.streams[sid].turns[index]
        effective = self._effective_input(turn)
        hashes = tuple(hash_ids_at(tree.streams[sid].turns, index))[:effective // 64]
        if self._controlled_hit is None:
            namespace = tree.instance
            if self._concurrency_unit == 'request':
                if tree.source_request is None:
                    raise RuntimeError('natural request lost source prefix provenance')
                # Independent turns of the same source trace retain common
                # prefix identities, but a new corpus pass starts cold.
                namespace = tree.source_request['pool_cycle']
            prompt = self._prompts.prompt(tree.trace_id, namespace, hashes)
        else:
            plan = self._hit_for_turn(turn)
            self.hit_plan[rid] = plan
            count = plan['shared_prefix_tokens']
            prompt = self._common[:count] + self._prompts.prompt('controlled-private:' + rid,
                tree.instance, hashes[count // 64:])
        request = RequestSpec(now, rid, effective, outputs, prompt_token_ids=prompt,
            output_token_ids=(min(42, self._vocab - 1),) * outputs)
        return request

    def _spawn(self, tree, parent_index, now, *, on_issue):
        for sid, child in tree.streams.items():
            if sid == 'root' or child.parent != parent_index or child.active:
                continue
            overlap, offset = _child_start(tree.streams, child)
            if overlap != on_issue:
                continue
            child.active = True
            tree.pending[(sid, 0)] = now + (0. if self._phase == 'pressure' else offset)

    def _queue_live(self, now):
        for tree in self._trees.values():
            for sid, stream in tree.streams.items():
                if stream.active and stream.next_index < len(stream.turns):
                    tree.pending[(sid, stream.next_index)] = now

    def _begin_pressure(self, now):
        self._phase = 'pressure'
        self._queue_live(now)
        if not self._quota:
            self._begin_profile(now)

    def _begin_profile(self, now):
        self._phase = 'profiling'
        self.profile_start_time_s = now
        offsets = []
        for lane, tree in tuple(self._trees.items()):
            if all(s.active and s.next_index == len(s.turns) for s in tree.streams.values()):
                self._trees[lane] = self._new_tree(lane, sampled=False)
        for tree in self._trees.values():
            for sid, stream in tree.streams.items():
                node = (sid, stream.next_index)
                if stream.active and stream.next_index < len(stream.turns):
                    offset = max(0., stream.turns[stream.next_index].timestamp_s - tree.origin)
                    offsets.append((tree, node, offset))
        def join_blocked(tree, node):
            sid, index = node
            return sid == 'root' and any(child_id != 'root' and child.join == index
                and (child_id, len(child.turns) - 1) not in tree.completed
                for child_id, child in tree.streams.items())
        minimum = min((offset for tree, node, offset in offsets if not join_blocked(tree, node)), default=0.)
        for tree, node, offset in offsets:
            tree.pending[node] = now + max(0., offset - minimum)
            if not tree.in_flight:
                tree.idle_since = now
        self._global_idle_since = now
        self.receipts.append({'event': 'profiling_start', 'time_s': now,
            'warmup_requests_per_lane': tuple(self._warm_counts),
            'snapshot_primers': len(self._primers) if self._history_initialization == 'requests' else 0,
            'initial_kv_entries': len(self.initial_cache_receipts)})

    def initial_requests(self):
        if self._started:
            raise RuntimeError('AgentX replay already started')
        if self._history_initialization == 'initial_state' and not self._initial_cache_ready:
            raise RuntimeError('initial KV must be imported before profiling starts')
        self._started = True
        return self.advance_time(0.)

    def _pending_candidates(self):
        for tree in self._trees.values():
            if self._phase == 'pressure' and self._warm_counts[tree.lane] >= self._quota:
                continue
            for node, due in tree.pending.items():
                yield tree, node, due

    def _compress_idle(self, now):
        if self._preserve_waits or self._concurrency_unit == 'request':
            return
        if self._phase != 'profiling':
            return
        for tree in self._trees.values():
            if (tree.in_flight or tree.idle_since is None or now < tree.idle_since + 300.
                    or self._has_ready_request(tree, now)):
                continue
            future = [due for due in tree.pending.values() if due > now]
            if future:
                anchor = min(future)
                skip = anchor - now
                tree.pending = {node: now + (due - anchor) for node, due in tree.pending.items()}
                self.receipts.append({'event': 'tree_idle_compression', 'lane': tree.lane,
                    'time_s': now, 'skipped_source_wait_s': skip})
        if (any(tree.in_flight for tree in self._trees.values()) or self._global_idle_since is None
                or now < self._global_idle_since + 10.
                or any(self._has_ready_request(tree, now) for tree in self._trees.values())):
            return
        future = [due for tree, node, due in self._pending_candidates() if due > now]
        if future:
            anchor = min(future)
            skip = anchor - now
            for tree in self._trees.values():
                tree.pending = {node: now + (due - anchor) for node, due in tree.pending.items()}
            self.receipts.append({'event': 'system_idle_compression', 'time_s': now,
                'skipped_source_wait_s': skip})

    @staticmethod
    def _has_ready_request(tree, now):
        # Due work that can reach the wire ends idleness. Due work retained
        # behind a dependency is different: its future predecessors may still
        # need an idle-cap advance to make progress.
        return any(due <= now and tree.dependencies[node] <= tree.completed
            for node, due in tree.pending.items())

    def next_event_time_s(self, now):
        if self.observation_complete:
            return None
        nominal = self._nominal_stop_time_s()
        if nominal is not None and not self._admissions_stopped and now >= nominal:
            return now
        if self._admissions_stopped:
            return max(now, nominal + self._profiling_grace_s)
        if self._phase == 'preloads':
            return 0. if not self._preload_issued else None
        if self._phase == 'primers':
            times = [self._primer_base + row[3] for rid, row in self._primers.items() if rid not in self._issued]
            if times:
                return max(now, min(times))
            return now if len(self._primer_done) == len(self._primers) else None
        times = []
        if nominal is not None:
            times.append(nominal)
        candidates = list(self._pending_candidates())
        for tree, node, due in candidates:
            if due > now or tree.dependencies[node] <= tree.completed:
                times.append(max(now, due))
        if self._phase == 'profiling' and not self._preserve_waits:
            for tree in self._trees.values():
                if not tree.in_flight and tree.idle_since is not None and any(t > now for t in tree.pending.values()):
                    times.append(max(now, tree.idle_since + 300.))
            if (not any(tree.in_flight for tree in self._trees.values())
                    and self._global_idle_since is not None and any(due > now for tree, node, due in candidates)):
                times.append(max(now, self._global_idle_since + 10.))
        if not times and candidates and not any(t.in_flight for t in self._trees.values()):
            raise RuntimeError('AgentX replay dependency graph has no executable predecessor')
        return min(times) if times else None

    def advance_time(self, now):
        if type(now) not in (int, float) or not math.isfinite(now) or now < 0:
            raise ValueError('AgentX clock must be finite and nonnegative')
        ready = []
        self._stop_admissions(now)
        if self._admissions_stopped:
            self._finish_drain(now, cancel_at_deadline=True)
            return ()
        if self._phase == 'preloads':
            if self._preload_issued:
                return ()
            for rid in self.preload_request_ids:
                request = RequestSpec(now, rid, self.preload_tokens, 0,
                    prompt_token_ids=self._common, output_token_ids=())
                self._preload_issued[rid] = request
                self._lengths[rid] = request
                self.preload_receipts.append({'event': 'issue', 'request_id': rid,
                    'pool': self._preload_pool[rid], 'arrival_s': now,
                    'input_tokens': self.preload_tokens, 'output_tokens': 0})
                ready.append(request)
            return tuple(ready)
        if self._phase == 'primers':
            for rid, (lane, sid, index, delay) in self._primers.items():
                if rid not in self._issued and self._primer_base + delay <= now:
                    ready.append(self._issue_named(rid, self._trees[lane], sid, index, now, phase='primer'))
            if len(self._primer_done) != len(self._primers):
                return tuple(ready)
            self._begin_pressure(now)
        self._compress_idle(now)
        while True:
            dispatchable = [(tree, node) for tree, node, due in self._pending_candidates()
                if due <= now and tree.dependencies[node] <= tree.completed]
            if not dispatchable:
                break
            progress = False
            for tree, node in dispatchable:
                if self._phase == 'pressure' and self._warm_counts[tree.lane] >= self._quota:
                    continue
                del tree.pending[node]
                ready.append(self._issue(tree, *node, now, phase=self._phase))
                progress = True
            if not progress:
                break
        if not ready and not any(t.in_flight for t in self._trees.values()) and self.next_event_time_s(now) is None:
            raise RuntimeError('AgentX replay dependency graph cannot make progress')
        return tuple(ready)

    def successors_of(self, request_id, finish_time_s):
        request = self.canonical_request(request_id)
        if (type(finish_time_s) not in (int, float) or not math.isfinite(finish_time_s)
                or finish_time_s < request.arrival_time_s or request_id in self._completed_requests
                or request_id in self._cancelled_requests):
            raise ValueError('AgentX completion must match one outstanding request')
        self._completed_requests[request_id] = finish_time_s
        if request_id in self._preload_issued:
            self._preload_done.add(request_id)
            self.preload_receipts.append({'event': 'complete', 'request_id': request_id,
                'pool': self._preload_pool[request_id], 'completion_s': finish_time_s})
            if len(self._preload_done) == len(self.preload_request_ids):
                self._phase = 'primers'
                self._primer_base = finish_time_s
            return ()
        lane, sid, index = self._request_nodes[request_id]
        tree = self._trees[lane]
        tree.in_flight.remove(request_id)
        phase = self._request_phases[request_id]
        receipt_stream = self._request_origins[request_id]['stream'] if self._concurrency_unit == 'request' else sid
        self.receipts.append({'event': 'complete', 'request_id': request_id, 'lane': lane,
            'stream': receipt_stream, 'phase': phase, 'completion_s': finish_time_s})
        if phase == 'primer':
            self._primer_done.add(request_id)
        else:
            tree.completed.add((sid, index))
            self._stop_admissions(finish_time_s)
            if self._admissions_stopped:
                self._finish_drain(finish_time_s)
                return ()
            if sid == 'root':
                self._spawn(tree, index, finish_time_s, on_issue=False)
            stream = tree.streams[sid]
            if stream.next_index < len(stream.turns):
                turn = stream.turns[stream.next_index]
                gap = 0. if phase == 'pressure' else turn.gap_s
                tree.pending[(sid, stream.next_index)] = finish_time_s + gap
            if all(s.active and s.next_index == len(s.turns) for s in tree.streams.values()) and not tree.in_flight:
                if phase == 'profiling' or self._warm_counts[lane] < self._quota:
                    tree = self._new_tree(lane, sampled=False)
                    self._trees[lane] = tree
                    tree.pending[('root', 0)] = finish_time_s
            if not tree.in_flight:
                tree.idle_since = finish_time_s
            if not any(t.in_flight for t in self._trees.values()):
                self._global_idle_since = finish_time_s
            if (phase == 'pressure' and all(n == self._quota for n in self._warm_counts)
                    and not any(t.in_flight for t in self._trees.values())):
                self._begin_profile(finish_time_s)
        # Clock callbacks dispatch timers after the complete same-time batch.
        return ()

    def notify_finished(self, request_id, finish_time_s):
        raise RuntimeError('AgentX tree replay requires the multi-successor clock contract')

    def canonical_request(self, request_id):
        if request_id in self._preload_issued:
            return self._preload_issued[request_id]
        if request_id not in self._issued:
            raise ValueError('AgentX ingress must reference an actually issued request')
        return self._issued[request_id]

    def is_prefill_terminal_request(self, request_id):
        return self.canonical_request(request_id).output_tokens <= 1

    def prefill_candidates(self, request_id, candidates):
        if request_id in self._preload_pool:
            pool = self._preload_pool[request_id]
            if pool not in candidates:
                raise ValueError('controlled preload P instance is absent')
            return (pool,)
        return candidates

    def retain_prefill_prefix(self, request_id):
        return request_id in self._preload_pool

    def effective_request_stream(self):
        return RequestStream((*self._preload_issued.values(), *self._issued.values()))

    def measurement_records(self, records):
        if self.profile_start_time_s is None:
            raise ValueError('AgentX profiling did not begin')
        origin = self.profile_start_time_s
        return [dict(row, start_s=row['start_s'] - origin, end_s=row['end_s'] - origin)
            for row in records if row['start_s'] >= origin and row['end_s'] > origin]

    def measurement_receipts(self):
        if self.profile_start_time_s is None:
            raise ValueError('AgentX profiling did not begin')
        rows = []
        for row in self.receipts:
            if 'phase' not in row or row['phase'] != 'profiling' or row['event'] not in ('issue', 'complete', 'cancelled'):
                continue
            field_name = {'issue': 'arrival_s', 'complete': 'completion_s', 'cancelled': 'cancelled_s'}[row['event']]
            rows.append({**row, field_name: row[field_name] - self.profile_start_time_s})
        return rows

    @property
    def counters(self):
        profile_ids = [rid for rid, phase in self._request_phases.items() if phase == 'profiling']
        main_ids = [rid for rid in profile_ids if self._request_nodes[rid][1] == 'root']
        child_ids = [rid for rid in profile_ids if self._request_nodes[rid][1] != 'root']
        counters = {'bootstrap_ready': self.profile_start_time_s is not None,
            'phase': self._phase, 'profile_start_time_s': self.profile_start_time_s,
            'live_session_lanes': self._client_count, 'exhausted_lanes': 0,
            'issued_main_requests': len(main_ids),
            'completed_main_requests': sum(rid in self._completed_requests for rid in main_ids),
            'child_requests': len(child_ids),
            'completed_child_requests': sum(rid in self._completed_requests for rid in child_ids),
            'completed_requests': sum(rid in self._completed_requests for rid in profile_ids),
            'cancelled_requests': len(self._cancelled_requests),
            'censored_requests': len(self._cancelled_requests),
            'nominal_stop_time_s': self._nominal_stop_time_s(),
            'actual_end_time_s': self._actual_end_time_s,
            'outstanding_or_gap_requests': len(self._issued) - len(self._completed_requests) - len(self._cancelled_requests) + len(self._preload_done)
                + sum(len(tree.pending) for tree in self._trees.values()),
            'sessions_started': self._sessions_started,
            'recycled_sessions': self._sessions_started - self._client_count,
            'snapshot_primers': len(self._primers) if self._history_initialization == 'requests' else 0,
            'snapshot_primers_completed': len(self._primer_done),
            'history_initialization': self._history_initialization,
            'initial_kv_entries': len(self.initial_cache_receipts),
            'warmup_requests_per_lane': tuple(self._warm_counts),
            'technical_preloads_issued': len(self._preload_issued),
            'technical_preloads_completed': len(self._preload_done), 'preload_tokens_per_P': self.preload_tokens}
        if self._concurrency_unit == 'request':
            main_ids = [rid for rid in profile_ids if self._request_origins[rid]['stream'] == 'root']
            child_ids = [rid for rid in profile_ids if self._request_origins[rid]['stream'] != 'root']
            counters.update(concurrency_unit='request', request_concurrency=self._client_count,
                live_session_lanes=0, sessions_started=0, recycled_sessions=0,
                source_requests_started=self._sessions_started,
                source_pool_wraps=(self._request_template_cursor - 1) // len(self._request_templates),
                issued_main_requests=len(main_ids), child_requests=len(child_ids),
                completed_main_requests=sum(rid in self._completed_requests for rid in main_ids),
                completed_child_requests=sum(rid in self._completed_requests for rid in child_ids),
                outstanding_requests=sum(len(tree.in_flight) for tree in self._trees.values()),
                pending_immediate_requests=sum(len(tree.pending) for tree in self._trees.values()))
        return counters

    def protocol_manifest(self):
        if self._concurrency_unit == 'request':
            return {'protocol': 'agentx fixed in-flight request concurrency',
                'concurrency_unit': 'in_flight_requests_including_queued_and_running',
                'request_concurrency': self._client_count,
                'sampling_strategy': 'sequential_wrap_flattened_root_then_child_source_turns',
                'source_trace_ids': self._pool, 'source_request_templates': len(self._request_templates),
                'refill': 'one independent ready source request at each completion, zero simulated gap',
                'source_dependencies': 'source shapes and provenance retained; session/tool/spawn/join timing omitted',
                'request_identity': ('fresh request identity; natural token namespace shared by source trace and corpus cycle'
                    if self._controlled_hit is None else 'fresh identity and private token namespace at every issue'),
                'history_initialization': self._history_initialization,
                'history': ('no future KV import or historical Forward; native cache starts empty'
                    if self._controlled_hit is None else
                    'controlled common native KV imported once; no historical Forward or private history preload'),
                'warmup_requests_per_lane': 0, 'profiling_grace_s': self._profiling_grace_s,
                'profiling_window_origin': 'after initial KV metadata import; zero simulated preparation time',
                'controlled_hit_percent': self._controlled_hit,
                'native_prefix_cache_drop_blocks': self._native_prefix_cache_drop_blocks,
                'profiling_output_tokens': 'max(1, source_output_tokens); raw source retained in receipts',
                'input_overflow': 'retain beginning, clip tail, reserve original profiling output',
                'request_stream_binding_scope': 'initial request shape contract; actual admissions recorded separately'}
        return {'protocol': 'agentx timestamped tree replay', 'sampling_strategy': 'sequential_wrap',
            'history_initialization': self._history_initialization,
            'random_seed': self._seed, 'sampling_pool_trace_ids': self._pool,
            'initial_position': 'uniform source-time snapshot over root and child request starts',
            'start_ratio': self._ratios,
            'history': ('one preceding full-prompt primer per live stream; max_output1'
                if self._history_initialization == 'requests' else
                'declared initial native KV; bounded allocation, no historical Forward'),
            'warmup_requests_per_lane': self._quota, 'warmup_output_tokens': 1,
            'profiling_grace_s': self._profiling_grace_s,
            'profiling_window_origin': ('after all charged history requests drain'
                if self._history_initialization == 'requests' else 'after initial KV metadata import; zero simulated preparation time'),
            'session_recycling': 'after entire root/child tree drains; fresh identity',
            'concurrency_unit': 'root_session_trees_including_children_and_waits',
            'subagents': 'executed with source spawn, sequencing, tiered joins and interval dependencies',
            'preserve_waits': self._preserve_waits,
            'tree_idle_cap_s': None if self._preserve_waits else 300.,
            'system_idle_cap_s': None if self._preserve_waits else 10.,
            'idle_caps': ('disabled; retain source gap, spawn, join and timer dependencies'
                if self._preserve_waits else 'advance replay timers only; never elapsed simulation clock or compute events'),
            'request_stream_binding_scope': 'initial tree shape contract; actual admissions recorded separately',
            'profiling_output_tokens': 'max(1, source_output_tokens); raw source retained in receipts',
            'input_overflow': 'user override: retain beginning, clip tail, reserve effective profiling output',
            'controlled_hit_percent': self._controlled_hit,
            'native_prefix_cache_drop_blocks': self._native_prefix_cache_drop_blocks}
