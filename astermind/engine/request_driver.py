"""Request milestones and conservative grants for independent native Cells."""
from collections import Counter, defaultdict, deque
import heapq

from .clock import Time
from .timeline import GlobalTimeline, nanoseconds

REPLAY = "gateway:replay"
ARRIVE = "cell:arrival"
PREFILL = "request:prefill"
DECODE = "request:decode_complete"
RESPONSE = "gateway:response"


def select_request_paths(sim):
    """Resolve once per simulation. Never mix two delivery contracts in a run."""
    cfg = sim.config
    if cfg.timeline_granularity == "batch":
        return None
    summary = getattr(sim, "_fast_summary", None)
    if (cfg.compute_mode not in ("fast_mode", "detail_mode", "kernelplan_mode", "kernel_lut_mode") or cfg.compute_placement == "engine"
            or sim.host.controller or sim.executor.boundary_listeners
            or getattr(summary, "on_step", None) is not None
            or any(not hasattr(c, "supports_cell_compute") or not c.supports_cell_compute()
                   or c.batch_executor._on_batch_complete for c in sim.cells.values())):
        reason = "requires offline colocated DP1 vLLM 0.30 without batch observers"
    elif cfg.communication.task_timeout_s is not None:
        reason = "requires local communication without Engine task deadlines"
    else:
        from .compute.cell_network import private_paths
        paths = {key: private_paths(cell.batch_executor, requests=True)
                 for key, cell in sim.cells.items()}
        if all(paths.values()):
            return paths
        reason = "requires offline placements without device faults"
    if cfg.timeline_granularity == "request" or getattr(cfg, "output_delivery", None) == "on_completion":
        raise ValueError("request timeline " + reason)
    return None


class RequestDriver:
    """A request heap and the network heap use one clock and one tie breaker."""

    lookahead = False

    def __init__(self, sim):
        self.sim, self.host = sim, sim.host
        self.deliver_on_completion = sim.config.output_delivery == "on_completion"
        self.heap = []
        self.ready = {}
        self.migration_triggers = {m.after_request for m in sim.config.migrations}
        self.migration_sources = {}
        self.idle_windows = None
        self.cell_frames = None
        self._active_offsets = {}
        self.transfers = {}
        self.transfer_plans = {}
        self.arrivals, self.replies = defaultdict(list), defaultdict(list)
        self.counts = Counter()
        self.group_outputs = False
        self.summary = getattr(sim, "_fast_summary", None)
        self.pending_inputs = Counter()
        self.sysprism_requests = any(
            getattr(getattr(cell, "execution", None), "sysprism_detail", None) is not None
            for cell in sim.cells.values())
        self.lookahead = (sim.config.compute_mode == "fast_mode" and len(sim.cells) > 1
                          and getattr(sim.config, "fast_cell_lookahead", False)
                          and getattr(sim.config, "fast_isl_scope", "cell") == "cell")
        public = GlobalTimeline(host=self)
        public.events = sim.loop.events
        # The original loop is now private to the network and environment.
        sim.loop.events = deque(maxlen=0)
        sim.loop = public
        sim._admission_fence = None
        if self.summary:
            self.summary.paired_cells.clear()
        for cell in sim.cells.values():
            cell.request_driver = self
        self.host.request_driver = self
        if sim.config.compute_mode == "fast_mode":
            from .comm.event_runtime import RuntimeCommunication
            from .compute.offline.summary import _CountOnly
            from .simulation import Simulation
            self.group_outputs = (type(sim) is Simulation and sim.config.output_delivery == "first_then_rest"
                                  and type(sim.outputs) is _CountOnly and sim.outputs.discard_rows
                                  and getattr(sim.outputs, "count_only", False) and type(self.host.log) is _CountOnly
                                  and self.host.log.discard_rows and "_output" not in vars(sim))
            policy = sim.network.communication_policy
            if type(policy) is RuntimeCommunication:
                # Keep live link allocation and public event ordering for SysPrism.
                policy.prepare_fast_frames(public_events=self.sysprism_requests)
                if policy.shared_bandwidth and getattr(sim.config, "fast_isl_scope", "cell") == "cell":
                    from .compute.fast_mode.cell_isl import CellFrames
                    self.cell_frames = CellFrames(policy, sim.cells)
                elif not self.sysprism_requests and policy.shared_bandwidth and self.host._integer_keys:
                    from .compute.fast_mode.idle_windows import IdleWindows
                    from .compute.fast_mode.wave_windows import WaveWindows
                    self.idle_windows = IdleWindows(policy)
                    policy.fast_frame.wave_windows = WaveWindows(self)
                    policy.fast_frame.plan_capacity = max(256, min(2048, 8*len(sim.cells)))

    @property
    def now(self):
        return self.host.now

    def push(self, time, priority, kind, payload):
        self.host.sequence += 1
        stamp = time.ticks if self.host._integer_keys else time
        heapq.heappush(self.heap, (stamp, priority, self.host.sequence, kind, None, payload))

    def emit(self, at, kind, rid, action, priority=0):
        self.sim.loop.schedule(at, priority, kind, action, owner_id=rid,
                               metadata={"request_id": rid, "cell": self.sim.state[rid].get("cell")})

    def admit(self, key, request, history):
        if request.request_id in self.migration_triggers:
            self.migration_sources[request.request_id] = key
        self.arrivals[key].append((request, history))
        self.ready[key] = self.now

    def _network(self, key, identity, op):
        def reply(result=None, error=None):
            self.replies[key].append((identity, result, error))
            self.ready[key] = self.now
        self.counts["isl_operations"] += 1
        self.sim.network.communication_policy.submit(
            op, reply, lambda error: reply(error=error), task_id=identity)

    def _grant_transfers(self, key, boundary):
        """Mirror LocalQueue.run_before, including its first-release pause."""
        relay = self.transfers.get(key)
        if relay is None:
            return
        at = relay.next_at
        if at is not None and (boundary is None or at < boundary):
            relay.release(self, at)
            at = relay.next_at
        if at is not None and (key not in self.ready or at < self.ready[key]):
            self.ready[key] = at

    def _prefill(self, cell, rid):
        cell._waiting.discard(rid)
        cell._progress[rid]["first_execution_s"] = self.now
        self.sim._update_request(rid, "prefill_started", prefill_start_ns=nanoseconds(self.now),
                                 prefill_start_ticks=str(self.now.ticks))

    def _complete(self, cell, result):
        rid = result.request_id
        cell._completed.add(rid)
        cell._waiting.discard(rid)
        cell._progress[rid].update(generated_tokens=result.generated_tokens,
                                   first_token_s=result.first_token_time_s,
                                   last_token_s=result.last_token_time_s,
                                   prefill_active_s=result.prefill_active_s,
                                   decode_active_s=result.decode_active_s)
        cell.history_store.complete(cell._requests[rid], result.generated_tokens)
        if result.first_token_time_s is not None:
            self.sim.state[rid].update(first_token_generated_ns=nanoseconds(result.first_token_time_s),
                                       first_token_generated_ticks=str(result.first_token_time_s.ticks))
        self.migration_sources.pop(rid, None)
        self.sim._completed(result)
        if len(cell._requests) > len(cell._completed) + len(cell._failed):
            self.ready[cell.cell_id] = self.now

    def _failure(self, cell, failure):
        rid = failure["request_id"]
        self.migration_sources.pop(rid, None)
        cell._failed.add(rid)
        cell._waiting.discard(rid)
        cell.history_store.abort(cell._requests[rid])
        self.sim._cell_failure(failure)
        if not cell._blocked and len(cell._requests) > len(cell._completed) + len(cell._failed):
            self.ready[cell.cell_id] = self.now

    def _publish_output(self, output):
        ids = getattr(output, "count_request_ids", None)
        if ids is None:
            self.host.push(output.produced_time_s, 31, "external_callback",
                           payload=lambda: self.sim._output(output))
            return

        repetitions = getattr(output, "repetitions", 1)
        def counted():
            self.host.log.count += repetitions * len(ids)-1
            self.sim.outputs.count += repetitions * sum(self.sim._attempt_current(rid, 0) for rid in ids)

        # These consecutive same-priority callbacks have no side effects
        # other than counters. Retain their reserved range of FIFO numbers.
        self.host.push(output.produced_time_s, 31, "external_callback", payload=counted)
        self.host.sequence += repetitions * len(ids)-1

    def _power_changed(self, key, packet):
        """While continuously busy, energy_view reads busy(t) = t + offset.

        Compare only successive published intervals for the same private
        Cell. A stop, restart, idle gap or KV update still has its own tick.
        The Cell's counter is reconciled at the next real transition.
        """
        if getattr(self, "cell_frames", None) is None:
            return True
        start = packet.get("active_since")
        if start is None or start > packet["at"].ticks:
            self._active_offsets.pop(key, None)
            return True
        offset = packet["active_ticks"] - start
        previous = self._active_offsets.get(key)
        self._active_offsets[key] = offset
        return previous != offset

    def _receive(self, key, packet):
        cell = self.sim.cells[key]
        self.counts["worker_calls"] += 1
        self.counts.update(packet["counts"])
        cell._kv_bytes, cell._blocked = packet["kv"], packet["blocked"]
        updates = packet.get("sessions")
        if (updates or key in getattr(self.sim.config, "cell_power", {})
                or getattr(self.sim, "gateway_reports", None) is not None):
            publish_energy = self._power_changed(key, packet)
            def publish():
                cell.active_ticks = packet["active_ticks"]
                cell.worker_active_since = packet.get("active_since")
                if updates:
                    self.sim.kv.observe(key, updates, packet["at"])
            if packet["at"] == self.now:
                publish()
            elif updates or publish_energy:
                self.host.push(packet["at"], 0, "external_callback", payload=publish)
            else:
                # Keep FIFO numbers of subsequent public events. No observer
                # can see a change in the integrated power at this timestamp.
                self.host.sequence += 1
        if packet.get("worker_stats") is not None:
            cell.worker_stats = packet["worker_stats"]
        if packet["next_at"] is not None:
            self.ready[key] = packet["next_at"]
        for rid, at in packet["starts"]:
            self.emit(at, PREFILL, rid, lambda r=rid: self._prefill(cell, r), 1)
        receipts = packet.get("receipts")
        outputs = packet.get("outputs", ())
        index = 0
        if receipts:
            for receipt in receipts:
                while index < len(outputs) and outputs[index].produced_time_s.ticks <= receipt[3]:
                    self._publish_output(outputs[index])
                    index += 1
                self.idle_windows.grants.schedule(self, key, receipt)
        for output in outputs[index:]:
            self._publish_output(output)
        for result in packet["completed"]:
            self.emit(result.completion_time_s, DECODE, result.request_id,
                      lambda r=result: self._complete(cell, r), 2)
        for at, identity, operator in packet["releases"]:
            self.host.push(at, 31, "external_callback",
                           payload=lambda i=identity, op=operator: self._network(key, i, op))
        if packet.get("relay") is not None:
            from .compute.fast_mode.relay import ActiveTransfers, TransferUpdate
            tag, program, handle, step, tick, entry = packet["relay"]
            if key in self.transfers:
                raise RuntimeError("Cell already has an active ISL graph")
            if program is not None:
                if type(program) is TransferUpdate:
                    program = program.expand(self.transfer_plans[key, program.reference])
                if self.idle_windows is not None:
                    self.idle_windows.grants.replace(key, tag)
                self.transfer_plans[key, tag] = program
                self.counts["isl_program_builds"] += 1
            self.transfers[key] = ActiveTransfers(self.transfer_plans[key, tag], key, handle, step, tick, entry)
            self.transfers[key].tag = tag
            self.counts["isl_programs"] += 1
        for failure in packet["failures"]:
            self.host.push(failure["time_s"], 32, "external_callback",
                           payload=lambda f=failure: self._failure(cell, f))
        summary = self.summary
        if summary:
            summary.counts.update(packet["counts"])
            summary.tokens.update(packet["tokens"])
            summary.hit_tokens.update(packet["hits"])
            summary.content_hits.update(packet["content"])
            summary.peak_bytes[key] = max(summary.peak_bytes[key], packet["peak"])
            cell.steps.count += packet["counts"]["batches"]
            cell.batch_executor.records.count += packet["counts"]["batches"]
            cell.load_history.count += packet["counts"]["load_samples"]

    def _private_limit(self, key, boundary):
        """Exclusive lower bound on the next possible input, not a time quantum.

        Outstanding uploads and parent/KV waiters count as inputs until actual
        admission. All later selections originate in the request heap. A retry
        on the network heap disables lookahead (see policies.admission).
        """
        if (not self.lookahead or boundary is None or self.pending_inputs[key]
                or self.cell_frames is None or self.transfers):
            return None
        bound = self.host.end
        if self.heap:
            stamp = self.heap[0][0]
            at = Time.from_ticks(stamp) if self.host._integer_keys else stamp
            if bound is None or at < bound:
                bound = at
        if bound is not None and boundary < bound:
            return bound
        return None

    def advance(self, boundary):
        """No batch callback in either host heap. Grants end before external inputs."""
        if not self.ready:
            return False
        if self.host.end is not None and (boundary is None or boundary > self.host.end):
            boundary = Time.from_ticks(self.host.end.ticks + 1)
        # A parent can release another Cell's already uploaded turn directly.
        # In that case use the earliest possible local completion as lookahead.
        # A future migration declaration must not serialize unrelated Cells.
        for source in getattr(self, "migration_sources", {}).values():
            if source in self.ready and len(self.sim.cells) > 1:
                bound = Time.from_ticks(self.ready[source].ticks + 1)
                boundary = min(boundary, bound) if boundary is not None else bound
        if self.sim._parent_waiters and len(self.sim.cells) > 1:
            bound = Time.from_ticks(min(self.ready.values()).ticks + 1)
            boundary = min(boundary, bound) if boundary is not None else bound
        if self.transfers and len(self.ready) == 1 and self.idle_windows is not None:
            key = next(iter(self.ready))
            relay = self.transfers.get(key)
            if (relay is not None and (boundary is None or self.ready[key] < boundary)
                    and self.idle_windows.advance(self, key, relay, boundary)):
                return True
        commands = {}
        order = []
        # External events often precede every ready Cell. Filter the
        # exclusive boundary before sorting, retaining the lexical tie order.
        if boundary is not None and getattr(self.host, "_integer_keys", False):
            cut = boundary.ticks
            eligible = ((key, at) for key, at in self.ready.items() if at.ticks < cut)
        else:
            eligible = ((key, at) for key, at in self.ready.items()
                        if boundary is None or at < boundary)
        for key, at in sorted(eligible):
            if at < self.now:
                raise RuntimeError("missed Cell execution window")
            del self.ready[key]
            # Use the same conservative grant boundary as a private Cell.
            # Arrivals still enter the scheduler while a transfer is pending.
            order.append(key)
            if key in self.transfers and key not in self.arrivals and key not in self.replies:
                continue
            cell = self.sim.cells[key]
            cfg = cell.backend.config
            capacity = cell._kv_capacity
            if capacity is None:
                capacity = cfg.num_kv_blocks * cfg.kv_block_size_tokens * cfg.kv_bytes_per_token
            options = dict(capacity=capacity, storage=cell.storage_enabled,
                           max_model_len=cell.max_model_len, stream_outputs=not self.deliver_on_completion)
            if getattr(self, "group_outputs", False):
                options["group_outputs"] = True
            if (getattr(self.sim.config, "fast_stable_decode", False)
                    and self.sim.config.compute_mode == "fast_mode"):
                options["stable_decode"] = True
                options["decode_burst"] = getattr(self.sim.config, "fast_decode_burst", True)
            window = getattr(self.sim.config, "fast_decode_reuse_window", 0)
            if window > 1:
                options["decode_reuse_window"] = window
            table = getattr(self.sim.config, "fast_decode_table", None)
            if table or (table is None and window > 1):
                options.update(decode_table=True,
                               kv_width=getattr(self.sim.config, "fast_decode_kv_bucket", 512),
                               batch_width=getattr(self.sim.config, "fast_decode_batch_bucket", 4))
            if getattr(self.sim.config, "fast_prefill_reuse", False):
                options["prefill_reuse"] = True
            if getattr(self.sim.config, "fast_wide_batch_reuse", False):
                options["wide_batch_reuse"] = True
            inputs = self.arrivals.pop(key, ())
            replies = self.replies.pop(key, ())
            if getattr(self, "cell_frames", None) is not None:
                replies = self.cell_frames.attach(key, options, replies)
                if options.get("private_isl"):
                    options["isl_latency_tolerance"] = getattr(self.sim.config, "fast_isl_latency_tolerance", 0.01)
            if self.lookahead:
                horizon = self._private_limit(key, boundary)
                if horizon is not None:
                    options["lookahead_until"] = horizon
            commands[key] = (at, boundary, inputs, replies, options)
        # Local schedulers see the same boundary. Publish in timeline order.
        for key in order:
            if key in commands:
                cell = self.sim.cells[key]
                self._receive(key, cell.cell_worker.advance_requests(*commands[key]))
            self._grant_transfers(key, boundary)
        return bool(order)

    def close(self):
        self.transfers.clear()
        self.transfer_plans.clear()
        self.heap.clear()

