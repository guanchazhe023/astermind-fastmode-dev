"""Shared physical network around the existing native Scheduler/Cell seam."""

import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict

from astermind.engine.cell_bridge import CellTransferExecutor
from astermind.engine.cell_events import CellTokenOutput
from astermind.engine.clock import Time
from astermind.engine.cell_migration import NetworkKVMigration
from astermind.engine.timeline import nanoseconds

from astermind.common.bootstrap import activate
from astermind.engine.network_host import DeviceCommunicationRuntime, DeviceRuntimeHost
from astermind.builder.physical.loading import load_physics


@contextmanager
def _fast_event_allocations(enabled):
    """Amortize cyclic GC during dense native initialization or event export.

    Limit this to a standalone, offline interpreter using CPython defaults.
    Cyclic collection stays enabled. Never overwrite a caller's GC policy.
    """
    if not enabled:
        yield
        return
    import gc
    import sys
    import threading

    previous = gc.get_threshold()
    if (sys.implementation.name != "cpython" or not gc.isenabled()
            or previous != (700, 10, 10) or threading.active_count() != 1
            or threading.current_thread() is not threading.main_thread()):
        yield
        return
    burst = (32768, *previous[1:])
    gc.set_threshold(*burst)
    try:
        yield
    finally:
        if gc.get_threshold() == burst:
            gc.set_threshold(*previous)


def _sysprism_fast(config, cell):
    """The explicit DSA precision proxy needs its portable device implementation."""
    return config.compute_mode == "fast_mode" and cell.fast_glm_dsa_score is None


class Simulation:
    request_driver = None
    # Only the offline validation harness supplies a reference or private
    # trace sink. Process-wide environment flags must never change Detail.
    _decode_reference = False
    _decode_expert_scope = None
    _decode_options = None
    gateway_reports = None

    def __init__(
        self,
        config,
        *,
        midlayer_root=None,
        cell_factory=None,
        network_factory=None,
        physical_output_dir=None,
        startup_progress=None,
        on_batch_complete=None,
        cell_init_workers=None,
        preinspect_model=True,
        share_cpu_imports=None,
        replay_output_dir=None,
    ):
        self.cells = {}
        self._inline_runtime = None
        self._replay_tmp = None
        self._replay_dir = replay_output_dir
        self.network = self.host = self._physics_lifetime = None
        try:
            self._initialize(
                config,
                midlayer_root=midlayer_root,
                cell_factory=cell_factory,
                network_factory=network_factory,
                physical_output_dir=physical_output_dir,
                startup_progress=startup_progress,
                on_batch_complete=on_batch_complete,
            )
        except BaseException:
            self.close()
            raise

    def _initialize(
        self,
        config,
        *,
        midlayer_root=None,
        cell_factory=None,
        network_factory=None,
        physical_output_dir=None,
        startup_progress=None,
        on_batch_complete=None,
    ):
        # Legacy constructor hints no longer select a process layout. All
        # native schedulers share this interpreter, including DP and PD pools.
        self.cell_startup_policy = dict(workers=1, source="in_process")
        self.share_cpu_imports = False
        startup = time.perf_counter()
        self.startup_stages = []
        stage_started, previous = startup, None

        def report(phase, **details):
            nonlocal stage_started, previous
            now = time.perf_counter()
            if previous is not None:
                self.startup_stages.append({**previous, "wall_s": now - stage_started})
            stage_started, previous = now, dict(phase=phase, **details)
            if startup_progress is not None:
                startup_progress({**previous, "elapsed_s": now - startup})

        report("bootstrap")
        self.config = config
        self._managed_replay = (self._decode_options is None and config.compute_mode == "fast_mode"
                                and config.fast_backend == "unsure" and config.timeline_granularity == "request")
        if self._managed_replay:
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from experiments.kernel_replay.integrated import prepare
            if cell_factory or on_batch_complete:
                raise ValueError("Projected request replay requires native Cells without batch callbacks")
            if self._replay_dir is None:
                self._replay_tmp = TemporaryDirectory(prefix="astermind-replay-")
                directory = Path(self._replay_tmp.name)
            else:
                directory = Path(self._replay_dir).resolve()
                directory.mkdir(parents=True, exist_ok=False)
            self._decode_options = prepare(config, directory, trace=self._replay_dir is not None)
        self._decode_live = (cell_factory is None and config.compute_mode == "fast_mode"
                             and config.fast_backend == "unsure" and self._decode_options is None)
        if self._decode_options and config.compute_mode != "fast_mode":
            raise ValueError("Replay requires fast_mode")
        if self._decode_live and config.energy.enabled:
            raise ValueError("Rank replay does not export energy counters. Use the TP8 request replay or explainable backend.")
        self._indexed_decode = (self._decode_live or (
            self._decode_options is not None and config.physical_dataset is not None)) and not self._decode_reference
        self.root = activate(midlayer_root)
        from astermind.engine.compute.provenance import inputs
        self.native_inputs = inputs(self.root,config.cells)
        self.cells = {}
        self.network = self.host = self._physics_lifetime = None
        self.topology = config.topology()
        report("physics")
        self.physical, self._physics_lifetime = load_physics(
            config, physical_output_dir
        )
        report("network")
        self.host = DeviceRuntimeHost(self.topology, config, self.physical)
        if (self._indexed_decode and config.compute_mode == "fast_mode"
                and not self.host.controller and not on_batch_complete and not network_factory
                and not hasattr(self.host.net, "fast_device_index")
                and not hasattr(self.host.net, "prepared_route_frames")):
            self.host.net.prepare_static_devices()
            if self.physical is not None:
                self.physical._frame_sample = ()
        self.loop = self.host.timeline
        self.network = (network_factory or DeviceCommunicationRuntime)(
            self.host, self.topology
        )
        from astermind.engine.compute.placement import RankPlacement

        placements = tuple(
            RankPlacement(
                c.id,
                p.pool,
                p.rank,
                self.topology.devices[p.device].satellite,
                p.device,
            )
            for c in config.cells
            for p in c.placements
        )
        from astermind.engine.compute.batch_executor import RuntimeBatchExecutor
        from .energy import Ledger
        supported = ("nvidia_a800", "nvidia_h200")
        self.host.energy_enabled = config.energy.enabled and any(
            cell.hardware_id in supported for cell in config.cells)
        self.energy = Ledger(self) if self.host.energy_enabled else None
        self.executor = CellTransferExecutor(self.loop, self.network)
        self.executors = {
            cell.id: RuntimeBatchExecutor(cell.id, self.loop, self.network.communication_policy,
                tuple(p for p in placements if p.cell_id == cell.id),
                on_batch_boundary=self.executor.notify_batch_boundary,
                on_batch_complete=on_batch_complete)
            for cell in config.cells
        }
        from astermind.engine.record_store import ClockRecords, CompressedRecords
        log_type = (ClockRecords if self._indexed_decode
                    and config.compute_mode == "fast_mode"
                    and not self.host.controller and not on_batch_complete else CompressedRecords)
        self.host.log = log_type()
        self.loop.events = log_type()
        self.cells, self.requests = {}, {r.id: r for r in config.requests}
        self._remaining_requests = len(self.requests)
        self.state = {
            r.id: {
                "status": "pending",
                "arrival_ns": r.arrival_ns,
                "received_tokens": 0,
                "first_token_received_ns": None,
                "last_token_received_ns": None,
            }
            for r in config.requests
        }
        self.completions, self.outputs, self.decisions = [], [], []
        self.request_state_events = CompressedRecords()
        self._kv_waiters = {}
        self._parent_waiters = {}
        self._replay_children = {}
        for req in config.requests:
            if req.replay and req.replay.after_request:
                self._replay_children.setdefault(req.replay.after_request, []).append(req)
        self._request_transfers = {}
        self._failed_cells = set()
        from .onboard import OnboardQueues
        self.onboard = OnboardQueues()
        self._transport_serial = 0
        self._received_chunks = {r.id: set() for r in config.requests}
        self._cell_configs = {c.id: c for c in config.cells}
        from astermind.engine.compute.cell_storage import SessionHistoryStore
        from astermind.engine.state.session_kv import SessionKV

        self.kv = SessionKV(self._cell_configs)
        self.history = SessionHistoryStore()
        self.migrations = NetworkKVMigration(
            self.loop,
            self.executor,
            {c.id: {p.rank: p.device for p in c.placements} for c in config.cells},
        )
        self._session_cells = {}
        if config.compute_mode == "fast_mode" or config.cell_selection == "scored":
            # The request state table includes future and completed traffic.
            # Keep the ordinary policy's exact active and in-transit counts.
            self._assigned_load = Counter()
            self._input_load = Counter()
        self._migration_sessions = frozenset(m.session_id for m in config.migrations)
        self._legacy_cell_local_history = (
            config.fast_cell_local_history or (config.fast_orbital_route_frames is not None
            and config.cell_selection == "least_loaded_per_turn")
        )
        if config.cell_selection == "scored" or (config.compute_mode == "fast_mode" and config.cell_selection == "least_loaded_per_turn"):
            self._case_study_load = Counter()
        if (config.compute_mode == "fast_mode" and network_factory is None
                and config.cell_selection in ("nearest_per_turn", "least_loaded_per_turn",
                                               "least_loaded", "nearest")
                and self.host.orbital_frames is None and self.host.spec.routing_policy == "min_hops"
                and any(r.cell is None for r in config.requests)):
            from astermind.engine.policies.selection_snapshot import SelectionSnapshots
            self.selection_snapshots = SelectionSnapshots(self)
        self.cell_init_workers = self.cell_startup_policy["workers"]
        if cell_factory is None:
            from astermind.engine.compute.inline_cells import InlineRuntime
            self._inline_runtime = InlineRuntime(share_page_numbers=(
                config.compute_mode == "fast_mode" and len(config.cells) > 1))
            # Native page pools contain many long-lived Python objects.
            # Avoid scanning the growing pool after every few hundred
            # allocations. Restore the caller's policy before replay.
            for index, c in enumerate(config.cells, 1):
                report("cell", cell=c.id, index=index, total=len(config.cells))
                self.cells[c.id] = self._inline_runtime.create(self._native_cell, c)
            self._inline_runtime.finish_startup()
        else:
            # Injected factories may mutate shared state during construction.
            self.cell_init_workers = 1
            self.cell_startup_policy.update(workers=1, source="custom_factory")
            for index, c in enumerate(config.cells, 1):
                report("cell", cell=c.id, index=index, total=len(config.cells))
                self.cells[c.id] = cell_factory(
                    c, self.loop, self._completed, self._output, self.executor
                )
        report("ready")
        self.startup_wall_s = time.perf_counter() - startup

    def _native_cell(self, cell):
        from astermind.engine.compute.runtime import MidlayerCellConfig
        from astermind.engine.compute.serving import ServingScheduler
        from astermind.engine.compute.pd_cell import PrefillDecodeCell
        from astermind.engine.compute.deployment import validate_cell_deployment

        p = cell.parallel
        dev = _sysprism_fast(self.config, cell) and not self._decode_live
        method = cell.detail_prediction_method or self.config.executor_compute_mode
        reference = self.config.compute_mode == "detail_mode" and method == "midlayer"
        # Keep Fast's auto scheduler defaults even though the adapter consumes
        # the same native Two-step inputs as the UniSim reference.
        auto = (dev or self._decode_live) and cell.scheduler_adapter == "auto"
        config = MidlayerCellConfig(
            self.root, model_file=cell.model, hardware_file=cell.hardware,
            hardware_id=cell.hardware_id, max_model_len=cell.max_model_len,
            max_batched_tokens=cell.max_batched_tokens, max_requests=cell.max_requests,
            num_kv_blocks=cell.num_kv_blocks, kv_block_size_tokens=cell.kv_block_size_tokens,
            scheduler_adapter="vllm_0_30" if auto else cell.scheduler_adapter,
            enable_prefix_caching=cell.prefix_caching,
            enable_chunked_prefill=(True if auto and p.dp == 1 and cell.enable_chunked_prefill is None
                                    else cell.enable_chunked_prefill),
            long_prefill_token_threshold=cell.long_prefill_token_threshold,
            enable_expert_parallel=cell.expert_parallel_enabled,
            expert_routing_seed=cell.expert_routing_seed, host_launch_profile_file=cell.host_launch_profile,
            memory_policy_file=cell.memory_policy_file, watermark=cell.watermark,
            tensor_parallel_size=p.tp, pipeline_parallel_size=p.pp,
            data_parallel_size=p.dp, sequence_parallel_size=p.sp,
            deployment=cell.deployment, execution_mode=cell.execution_mode,
            decode_live=self._decode_live, decode_reference=self._decode_reference,
            decode_options=self._decode_options, decode_expert_scope=self._decode_expert_scope,
            sysprism_detail=dev, dev_reference=reference,
            compute_mode=("midlayer" if dev or self._decode_live else method),
            fast_glm_dsa_score=cell.fast_glm_dsa_score,
            fast_kv_pool_blocks=(cell.fast_kv_pool_blocks
                                 if self.config.executor_compute_mode == "fast_mode" else None),
            fast_link_contention=cell.fast_link_contention)
        executor = self.executors[cell.id]
        executor.legacy_session_layout = self.config.compute_mode == "fast_mode"
        if cell.deployment == "pd_disagg":
            created = PrefillDecodeCell(cell.id, self.loop, config, executor,
                self._completed, self._output, self._cell_failure,
                submit_handoff=self.executor.submit_transport)
        else:
            created = ServingScheduler.create(cell.id, self.loop, config, self._completed,
                on_output=self._output, on_failure=self._cell_failure,
                batch_executor=executor,
                history_store=None if self._legacy_cell_local_history else self.history)
        try:
            validate_cell_deployment(cell, created.execution, executor.placements.values())
            if cell.deployment == "colocated":
                created.detail_config = config
        except BaseException:
            created.close()
            raise
        return created

    # Prerequisite lifecycle ported from Communication 9c08c9c; the existing
    # selector, native executor, tick clock and migration transaction remain.
    def _cell_failure(self, failure):
        if failure.get('failure_scope')=='pool_fail_stop':
            self._failed_cells.add(failure['cell_id'])
            # Uploads not yet admitted to the Scheduler are invisible to its
            # failure list. Invalidate them here before their ready callbacks.
            for pending_id,pending in tuple(self.state.items()):
                if pending.get('cell')==failure['cell_id'] and pending['status']=='input':
                    self._request_failed(pending_id,pending.get('attempt',0),'cell_failed_during_upload',
                        dict(failure,request_id=pending_id))
        request_id, attempt = failure['request_id'], 0
        self._request_failed(request_id,attempt,'cell_failed',failure)

    def _attempt_current(self,request_id,attempt):
        state=self.state[request_id]
        return state.get('attempt',0)==attempt and state['status'] not in ('failed','completed')

    def _request_failed(self,request_id,attempt,reason,failure):
        if not self._attempt_current(request_id,attempt):return
        self._update_request(request_id,reason,status='failed',failure=failure)
        self._cancel_request_transfers(request_id,attempt)
        for child in getattr(self, "_replay_children", {}).pop(request_id, ()):
            self._request_failed(child.id, 0, "replay_parent_failed", dict(parent=request_id))
        for callback in self._parent_waiters.pop(request_id, ()):
            callback(failure)
        # A failed output delivery does not invalidate an already computed
        # parent context. Only failed computation prevents its KV prerequisite.
        if "compute_complete_ns" not in self.state[request_id]:
            for migration in self.config.migrations:
                if migration.after_request == request_id and migration.before_request is not None:
                    self._request_failed(migration.before_request, 0, 'kv_source_failed', failure)

    def _cancel_request_transfers(self,request_id,attempt):
        pending=getattr(self,'_request_transfers',{}).pop((request_id,attempt),set())
        if pending:
            self.network.cancel(tuple(pending), 'request_failed')

    def _submit(self, source, target, size, operation, request_id, callback, *, output_tokens=0):
        self._transport_serial += 1
        attempt=self.state[request_id].get('attempt',0)
        identity=f'serving-{self._transport_serial}'
        pending=self._request_transfers.setdefault((request_id,attempt),set())
        pending.add(identity)
        def complete():
            pending.discard(identity)
            if not self._attempt_current(request_id,attempt):
                return
            # Streaming chunks still traverse the network at their original
            # times. Publish just the last receipt on the request timeline.
            if self.request_driver and (operation == "request_input" or (
                    output_tokens and self.state[request_id]["received_tokens"] + output_tokens
                    == self.requests[request_id].response_tokens)):
                from .request_driver import ARRIVE, RESPONSE
                kind = ARRIVE if operation == "request_input" else RESPONSE
                self.request_driver.emit(self.loop.now_s, kind, request_id, callback)
            else:
                callback()
        def failed(event):
            pending.discard(identity)
            self._request_failed(request_id,attempt,'transfer_failed',event.model_dump())
        try:
            self.executor.submit_transport(identity, source, target, size,
                operation, request_id, complete, failed)
        except (ValueError, RuntimeError) as error:
            pending.discard(identity)
            self._request_failed(request_id, attempt, 'transfer_submission_failed',
                                 dict(message=str(error), operation=operation))

    def _update_request(self, request_id, reason, **changes):
        # Communication 9c08c9c state trace, retaining the authoritative tick.
        state = self.state[request_id]
        previous = state["status"]
        loads = getattr(self, "_case_study_load", None)
        previous_cell = state.get("cell")
        assigned = getattr(self, "_assigned_load", None)
        if assigned is not None and ("status" in changes or "cell" in changes):
            # Ordinary least_loaded includes a computing request until the
            # status actually changes. The per-turn policy below has a
            # distinct boundary at compute_complete_ns.
            current = changes.get("status", previous)
            cell = changes.get("cell", previous_cell)
            if previous in ("input", "computing") and previous_cell is not None:
                assigned[previous_cell] -= 1
                if previous == "input":
                    self._input_load[previous_cell] -= 1
            if current in ("input", "computing") and cell is not None:
                assigned[cell] += 1
                if current == "input":
                    self._input_load[cell] += 1
        if (loads is not None and previous_cell and previous in ("input", "computing")
                and "compute_complete_ns" not in state):
            loads[previous_cell] -= 1
        state.update(changes)
        driver = getattr(self, "request_driver", None)
        if getattr(driver, "lookahead", False) and (previous == "input" or state["status"] == "input"):
            if previous == "input":
                driver.pending_inputs[previous_cell] -= 1
            if state["status"] == "input":
                driver.pending_inputs[state["cell"]] += 1
        if changes.get("status") in ("completed", "failed") and previous not in ("completed", "failed"):
            self._remaining_requests -= 1
        if (loads is not None and state.get("cell") and state["status"] in ("input", "computing")
                and "compute_complete_ns" not in state):
            loads[state["cell"]] += 1
        event = self.loop.current_event
        self.request_state_events.append(dict(
            request_id=request_id, reason=reason,
            time_ns=nanoseconds(self.loop.now_s), time_ticks=str(self.loop.now_s.ticks),
            event_sequence=event.sequence if event else None,
            previous=previous, status=state["status"], cell_id=state.get("cell"),
            received_tokens=state["received_tokens"], attempt=state.get("attempt", 0),
        ))

    def kv_view(self, cell_id=None, session_id=None):
        return self.kv.view(cell_id, session_id)

    def cell_active_ticks(self, cell):
        """Busy time committed through the current event, including an active step."""
        now = self.loop.now_s.ticks
        started = getattr(cell, "worker_active_since", None)
        if getattr(cell, "_inflight", None) is not None:
            started = cell._inflight[1].ticks
        return min(now, cell.active_ticks + (0 if started is None else max(0, now - started)))

    def energy_view(self):
        """Integrated aggregate Cell power. Never infer watts from token counts."""
        from astermind.engine.clock import TICKS_PER_SECOND
        now = self.loop.now_s.ticks
        result = {}
        if self.energy is not None:
            result.update(self.energy.cells(now))
        for key, cell in self.cells.items():
            if key in result:
                continue
            power = self.config.cell_power.get(key)
            if power is None or not hasattr(cell, "active_ticks"):
                result[key] = dict(energy_j=None, model="not_evaluated")
                continue
            busy = self.cell_active_ticks(cell)
            result[key] = dict(model="cell_active_idle", active_s=busy/TICKS_PER_SECOND,
                               energy_j=(busy*power.active_w + (now-busy)*power.idle_w)/TICKS_PER_SECOND)
        return result

    def global_state(self):
        """Scheduler snapshot at the Engine clock, with no calls to Cell processes."""
        now = self.loop.now_s
        net = self.host.net
        snapshot = net.path_route_snapshot(now)
        policy = self.network.communication_policy
        return dict(time_ticks=str(now.ticks), kv=self.kv_view(), load=self.cell_loads(),
                    energy=self.energy_view(),
                    links=self.link_view() if getattr(policy, "isl", None) is not None else None,
                    topology=dict(revision=net.revision, valid_until_s=snapshot.deadline,
                                  links=snapshot.link_states, edges=snapshot.edges))

    def link_view(self):
        """Latest settled allocation, without a worker RPC or any reservation."""
        comm = self.network.communication_policy
        if getattr(comm, "isl", None) is None:
            raise ValueError("link utilization requires shared bandwidth")
        routes = comm._refresh()
        return dict(time_ticks=str(self.loop.now_s.ticks), frame=routes.frame.revision,
                    version=comm.isl.version, resources=comm.isl.view(comm.capacities))

    def cell_loads(self):
        """Read every colocated Cell without querying its native scheduler."""
        if any(not hasattr(cell, "load_view") for cell in self.cells.values()):
            raise NotImplementedError("Cell load views require colocated serving schedulers")
        in_transit = getattr(self, "_input_load", None)
        if in_transit is None:
            in_transit = Counter(s["cell"] for s in self.state.values() if s["status"] == "input")
        return {key: dict(cell.load_view(), awaiting_admission_count=in_transit[key])
                for key, cell in self.cells.items()}

    def request_view(self, request_id):
        """Engine view of a request, distinguishing generated and delivered tokens."""
        request = self.requests[request_id]
        state = self.state[request_id]
        cell = self.cells.get(state.get("cell"))
        if cell is not None and not hasattr(cell, "request_progress"):
            raise NotImplementedError("Request progress requires a colocated serving scheduler")
        progress = cell.request_progress(request_id) if cell is not None else {}
        return dict(state, request_id=request_id, session_id=request.session_id,
                    context_id=request.context_id or request_id,
                    parent_context_id=request.parent_context_id,
                    **{"generated_tokens": 0, "cell_phase": None, **progress})

    def session_view(self, session_id):
        """Trace identity is stable even if a turn starts cold at a different Cell."""
        if session_id is None:
            raise ValueError("expected a declared session")
        turns = tuple(self.request_view(key) for key, request in self.requests.items()
                      if request.session_id == session_id)
        if not turns:
            raise KeyError(session_id)
        return dict(session_id=session_id, turns=turns,
                    completed_turns=sum(t["status"] == "completed" for t in turns))

    def _select(self, request):
        from astermind.engine.policies.scheduling import select_cell

        return select_cell(self, request)

    def _enqueue_replay(self, request, user_at):
        """The scheduler sees a request only after the ground hop."""
        from astermind.engine.cell_events import ARRIVAL
        from astermind.engine.request_driver import REPLAY
        access = request.replay
        arrival = user_at
        if access:
            arrival = user_at + Time.from_ns(access.ground_delay_ns)
            self.state[request.id].update(
                arrival_ns=nanoseconds(user_at), user_region_id=access.user_region_id,
                access_mode="gateway_sgl" if access.gateway_id else "direct_user_sgl",
                ingress_id=access.gateway_id or access.user_region_id, gateway_id=access.gateway_id,
                ground_delay_ns=access.ground_delay_ns, ingress_arrival_ns=nanoseconds(arrival))
        if access and access.after_request and self.config.cell_selection == "scored":
            self.gateway_reports.last_replay = max(self.gateway_reports.last_replay, arrival)
        if self.request_driver:
            self.request_driver.emit(arrival, REPLAY, request.id, lambda: self._arrive(request))
        else:
            self.loop.schedule(arrival, ARRIVAL, f"arrival:{request.id}", lambda: self._arrive(request))

    def _arrive(self, request):
        from astermind.engine.policies.admission import admit_request

        return admit_request(self, request)

    def _output(self, output):
        if not self._attempt_current(output.request_id, 0):
            return
        if getattr(self.outputs, "count_only", False):
            self.outputs.count += 1
        elif (self.config.compute_mode == "fast_mode" and type(output) is CellTokenOutput
                and type(output.produced_time_s) is Time):
            # CellTokenOutput contains scalars and an exact engine timestamp.
            # Preserve the distinct timestamp object and all original fields.
            row = dict(cell_id=output.cell_id, request_id=output.request_id,
                       token_start=output.token_start, token_count=output.token_count,
                       produced_time_s=Time.from_ticks(output.produced_time_s.ticks),
                       is_final=output.is_final)
            self.outputs.append(row)
        else:
            self.outputs.append(asdict(output))
        request = self.requests[output.request_id]
        if self.config.output_delivery == "first_then_rest":
            first = self._first_stream_token(request)
            if output.token_start <= first < output.token_start + output.token_count:
                self._send_output(request, CellTokenOutput(
                    output.cell_id, request.id, first, 1, output.produced_time_s,
                    first + 1 == request.output_tokens,
                ))
            return
        self._send_output(request, output)

    @staticmethod
    def _first_stream_token(request):
        if request.replay and request.replay.onboard:
            return request.output_tokens - request.response_tokens
        return 0

    def _send_output(self, request, output):
        # Only a visible suffix traverses the downlink. Keep generated token
        # counts unchanged in compute traces and session histories.
        hidden = request.output_tokens - request.response_tokens
        if hidden:
            start = max(output.token_start, hidden)
            end = output.token_start + output.token_count
            if end <= start:
                return
            output = CellTokenOutput(output.cell_id, request.id, start - hidden, end - start,
                                     output.produced_time_s, output.is_final)

        if request.replay and request.replay.onboard:
            self.onboard.detokenize(self, request, output)
        else:
            self._transmit_output(request, output)

    def _transmit_output(self, request, output):
        c = self._cell_configs[output.cell_id]

        def received():
            state = self.state[request.id]
            from astermind.engine.timeline import nanoseconds
            now = nanoseconds(self.loop.now_s)
            if output.token_start in self._received_chunks[request.id]:
                raise RuntimeError("duplicate user delivery")
            self._received_chunks[request.id].add(output.token_start)
            state["received_tokens"] += output.token_count
            if output.token_start == 0:
                state["first_token_received_ns"] = now
                state['first_token_received_ticks'] = str(self.loop.now_s.ticks)
                self._record_request("first_delivered", request.id)
            state["last_token_received_ns"] = now
            state['last_token_received_ticks'] = str(self.loop.now_s.ticks)
            self._update_request(request.id, 'token_delivered')
            if state["received_tokens"] == request.response_tokens:
                self._record_request("output_delivered", request.id)
            self._finish(request.id)

        size = output.token_count * request.output_bytes_per_token
        access = request.replay
        if access:
            # Split the declared response payload exactly across transport chunks.
            start, end = output.token_start, output.token_start + output.token_count
            size = (end * access.output_bytes // request.response_tokens
                    - start * access.output_bytes // request.response_tokens)
            if access.ground_delay_ns:
                deliver = received
                def at_user():
                    if self._attempt_current(request.id, 0):
                        deliver()
                def at_gateway():
                    self.loop.schedule(self.loop.now_s + Time.from_ns(access.ground_delay_ns),
                                       0, "ground:delivery", at_user, owner_id=request.id)
                received = at_gateway
        if self.config.fast_orbital_route_frames is not None and c.output_device != c.ingress_device:
            def relay_finished():
                self._submit(c.ingress_device, request.user_device, size, "request_output", request.id,
                             received, output_tokens=output.token_count)

            self._submit(c.output_device, c.ingress_device, size, "request_relay", request.id, relay_finished)
            return
        self._submit(
            c.output_device,
            request.user_device,
            size,
            "request_output",
            request.id,
            received,
            output_tokens=output.token_count,
        )

    def _completed(self, completion):
        if not self._attempt_current(completion.request_id, 0):
            return
        self.completions.append(asdict(completion))
        from astermind.engine.timeline import nanoseconds
        self._update_request(completion.request_id, 'cell_completed',
            **({"status": "returning"} if self.request_driver else {}),
            compute_complete_ns=nanoseconds(completion.completion_time_s),
            compute_complete_ticks=str(completion.completion_time_s.ticks))
        self._record_request("compute_complete", completion.request_id)
        if self.request_driver and self.request_driver.deliver_on_completion:
            request = self.requests[completion.request_id]
            self._output(CellTokenOutput(completion.cell_id, request.id, 0, completion.generated_tokens,
                                         completion.completion_time_s, True))
        elif (getattr(self.config, "output_delivery", None) == "first_then_rest"
              and (request := self.requests[completion.request_id]).output_tokens > 1
              and (tail := self._first_stream_token(request) + 1) < request.output_tokens):
            self._send_output(request, CellTokenOutput(
                completion.cell_id, request.id, tail, request.output_tokens - tail,
                completion.completion_time_s, True,
            ))
        self._finish(completion.request_id)
        for callback in self._parent_waiters.pop(completion.request_id, ()):
            callback()
        for migration in self.config.migrations:
            if migration.after_request == completion.request_id:
                try:
                    self.migrations.start(
                        migration,
                        self.cells[migration.source_cell],
                        self.cells[migration.target_cell],
                        (None if getattr(self.migrations, "directory", None) is not None else
                         self.history.history(migration.session_id, migration.context_id)),
                        on_complete=lambda record, migration=migration: (
                            self._session_cells.update({migration.session_id: migration.target_cell}),
                            self._kv_terminal(migration.id),
                        ),
                        on_failure=lambda error, mid=migration.id: self._kv_terminal(mid, error),
                    )
                except (ValueError, RuntimeError) as error:
                    # Keep diagnostics and rollback state from the existing transaction.
                    record = self.migrations.records.setdefault(migration.id, {})
                    record.update(state="failed", message=str(error))
                    self._kv_terminal(migration.id, record)

    def _kv_terminal(self, migration_id, error=None):
        for callback in self._kv_waiters.pop(migration_id, ()):
            callback(migration_id,error)

    def _record_request(self, kind, request_id):
        self.host.log.append(
            dict(
                kind=kind,
                request_id=request_id,
                time_s=self.loop.now_s,
                cell_id=self.state[request_id].get("cell"),
            )
        )

    def _finish(self, request_id):
        state = self.state[request_id]
        if state["status"] in {"failed", "completed"}:
            return
        if (
            "compute_complete_ns" in state
            and state["received_tokens"] == self.requests[request_id].response_tokens
        ):
            state["completed_ns"] = max(
                state["compute_complete_ns"], state["last_token_received_ns"] or 0
            )
            state['completed_ticks'] = str(self.loop.now_s.ticks)
            self._update_request(request_id, 'user_completed', status='completed')
            for child in getattr(self, "_replay_children", {}).pop(request_id, ()):
                self._enqueue_replay(child, self.loop.now_s + Time.from_ns(child.replay.gap_ns))
            self.host.log.append(
                dict(
                    kind="request_complete",
                    request_id=request_id,
                    time_s=self.loop.now_s,
                    cell_id=state["cell"],
                )
            )

    def _bind_cell_compute(self, paths):
        for cell in self.cells.values():
            if hasattr(cell, "bind_cell_compute"):
                if paths:
                    cell.bind_cell_compute("cell", request_paths=paths[cell.cell_id])
                else:
                    cell.bind_cell_compute(self.config.compute_placement)
            elif self.config.compute_placement == "cell":
                raise ValueError("Cell compute requires a colocated native scheduler")

    def _compute_backends(self):
        fast = self.config.compute_mode == "fast_mode"
        attribute = "sysprism_detail" if fast else "dev_reference"
        backends = {}
        for key, cell in self.cells.items():
            bridge = getattr(getattr(cell, "execution", None), attribute, None)
            if bridge is not None:
                backends[key] = dict(bridge.stats, reasons=dict(bridge.stats["reasons"]))
        key = "fast_backends" if fast else "detail_backends"
        return {key: backends} if backends else {}

    def run(self, *, drain=False):
        from .energy import active
        token = active.set(self.energy)
        try:
            if self._managed_replay:
                from experiments.kernel_replay.worker import shared_service
                with shared_service(shared=True):
                    return self._run(drain=drain)
            return self._run(drain=drain)
        finally:
            active.reset(token)

    def _run(self, *, drain=False):
        """Drain a finite Fast workload, keeping the topology end as a hard safety limit."""
        from astermind.engine.cell_events import ARRIVAL

        started = time.perf_counter()
        # Resolve placement after optional offline instrumentation, before
        # any arrival can mutate a scheduler or post a paired continuation.
        from .request_driver import RequestDriver, select_request_paths
        paths = select_request_paths(self)
        if self._decode_options and not paths:
            raise ValueError("Projected replay requires a request timeline")
        self.migrations.directory = self.kv
        for cell in self.cells.values():
            if hasattr(cell, "session_directory"):
                cell.session_directory = self.kv
                if self._legacy_cell_local_history and self._migration_sessions:
                    cell.history_store.shared_sessions = self._migration_sessions
                    cell.history_store.shared = self.history
        if not paths and self.host.cell_isl:
            # Batch listeners and non-worker backends
            # keep their existing timeline. Give each executor a dedicated
            # allocator there too. CellTransferExecutor retains the global one.
            from .comm.event_runtime import RuntimeCommunication
            main = self.network.communication_policy
            if type(main) is RuntimeCommunication:
                for key, executor in self.executors.items():
                    if len({p.satellite_id for p in executor.placements.values()}) > 1:
                        runtime = RuntimeCommunication(main.network, self.loop, main.policy)
                        self.host.inference_networks[key] = executor.comm = runtime
        if drain and self.config.compute_mode != "fast_mode":
            raise ValueError("drain requires a Fast workload")
        self._bind_cell_compute(paths)
        indexed_decode = self._indexed_decode and not self.host.controller
        if ((paths or indexed_decode) and self.config.compute_mode == "fast_mode"
                and not self.host._integer_keys and not self.host.controller and not self.host.now):
            self.host.use_integer_keys()
        if paths:
            self.request_driver = RequestDriver(self)
        if (not paths and getattr(self, "_stream_arrivals", False)
                and not any(r.replay for r in self.config.requests)):
            self.loop.enqueue_offline_arrivals(self.config.requests, ARRIVAL, self._arrive)
        else:
            for request in self.config.requests:
                if not (request.replay and request.replay.after_request):
                    self._enqueue_replay(request, Time.from_ns(request.arrival_ns))
        self.positions = {}
        horizon_ns = self.config.horizon_ns
        if self.config.cell_selection == "scored":
            from .policies.gateway import GatewayReports
            self.gateway_reports = GatewayReports(self)
            self.gateway_reports.start()
        for at, positions in self.topology.orbit_grid or ():
            if horizon_ns is None or at <= horizon_ns:
                self.host.timeline.schedule(
                    self.host.now.from_ns(at),
                    ARRIVAL,
                    f"orbit:{at}",
                    lambda positions=positions: self.positions.update(positions),
                )
        if self._indexed_decode and not paths:
            from .comm.event_runtime import RuntimeCommunication
            # Share only fixed routes, transfer descriptors and path budgets
            # within a physical frame. Keep both bandwidth domains and all
            # events, including retries and equal-time arrivals.
            for comm in (self.network.communication_policy, *self.host.inference_networks.values()):
                if type(comm) is RuntimeCommunication and comm.fast_frame is None:
                    comm.prepare_fast_frames(public_events=True)
        # RequestDriver prepares live route caches for Fast request timelines.
        with _fast_event_allocations(self._indexed_decode or (bool(paths) and self.request_driver.sysprism_requests)):
            if drain or (horizon_ns is None and not self.config.migrations):
                self.host.run(stop_when=lambda: self._remaining_requests == 0 and not self.migrations._cleanup)
            else:
                self.host.run()
        self.migrations.close()
        if any(s["status"] not in {"completed", "failed"} for s in self.state.values()):
            if horizon_ns is None:
                raise RuntimeError("Simulation ran out of events before all native requests completed")
            message = "Simulation horizon exceeded before all native requests completed"
            if self.config.compute_mode == "fast_mode":
                pending = Counter((s.get("cell"), s["status"]) for s in self.state.values()
                                  if s["status"] not in {"completed", "failed"})
                message += (f" at {self.config.horizon_ns} ns, {sum(pending.values())} outstanding."
                            f" Most common (Cell, state) counts: {pending.most_common(10)}")
            raise RuntimeError(message)
        # Communication 9c08c9c user-observed metrics; preserve undefined values.
        for request_id, state in self.state.items():
            first, last = state["first_token_received_ns"], state["last_token_received_ns"]
            count = self.requests[request_id].response_tokens
            state["metrics"] = dict(
                ttft_ns=None if first is None else first - state["arrival_ns"],
                tpot_ns=None if (self.request_driver and self.request_driver.deliver_on_completion) or first is None or last is None or count <= 1 or state["status"] != "completed"
                else (last - first) / (count - 1),
                e2e_ns=None if state["status"] != "completed" else state["completed_ns"] - state["arrival_ns"],
            )
        return {
            "schema_version": 2,
            "status": "completed"
            if all(s["status"] == "completed" for s in self.state.values())
            and all(m["state"] == "completed" for m in self.migrations.records.values())
            else "completed_with_failures",
            "configuration": self.config.model_dump(),
            "requests": self.state,
            "decisions": self.decisions,
            **({"gateway_sync": self.gateway_reports.summary()} if self.gateway_reports else {}),
            "request_state_events": self.request_state_events,
            "compute_completions": self.completions,
            "produced_outputs": self.outputs,
            "cells": {key: cell.report() for key, cell in self.cells.items()},
            "transfers": self.executor.transfer_events,
            "batches": [row for executor in self.executors.values() for row in executor.records],
            "input_distributions": [row for executor in self.executors.values() for row in executor.input_distributions],
            "communication_events": self.network.communication_policy.trace,
            "communication_runtime_stats": self.network.communication_policy.stats,
            "migrations": self.migrations.records,
            "session_kv": self.kv_view(),
            "cell_energy": self.energy_view(),
            **(self.energy.report(self.loop.now_s.ticks) if self.energy is not None else {}),
            "network": self.network.snapshot(),
            "event_log": self.loop.events,
            "environment": self.topology.environment_report,
            "final_positions_itrs_km": self.positions,
            "measurement": {
                **self._compute_backends(),
                "timeline_granularity": "request" if self.request_driver else "batch",
                "isl_scope": "cell" if self.host.cell_isl else "global",
                "compute_mode": self.config.compute_mode,
                "output_delivery": "on_completion" if self.request_driver and self.request_driver.deliver_on_completion else self.config.output_delivery,
                "request_execution": dict(self.request_driver.counts) if self.request_driver else None,
                "runtime_startup_wall_s": self.startup_wall_s,
                "compute_placement": {key: "cell" if getattr(c, "cell_worker", None) else "engine"
                                      for key, c in self.cells.items()},
                "startup_stages": self.startup_stages,
                "cell_init_workers": self.cell_init_workers,
                "cell_startup_policy": self.cell_startup_policy,
                "event_loop_wall_s": time.perf_counter() - started,
                "simulated_time_ns": round(self.loop.now_s * 1e9),
            },
            "provenance": {
                "midlayer_root": str(self.root),
                "communication": "runtime_comm",
                "compute_mode": self.config.compute_mode,
                "requested_compute_mode": self.config.compute_mode,
                "compute_modes": {c.id: ("midlayer" if self.config.compute_mode == "fast_mode" else
                                         c.detail_prediction_method or self.config.executor_compute_mode)
                                  for c in self.config.cells},
                "native_inputs": self.native_inputs,
                "source_commit": "9c08c9cad81df5a4fee5e606114753df8dab6c2d",
                "timeline_mode": "orbitserve",
                "timeline_authority": "integer_ticks",
                "graph_backends": {c.id: c.graph_backend for c in self.config.cells},
                "network_model": "orbitserve_dynamic_device_graph",
                "accuracy": "integration tests; no new hardware accuracy claim",
            },
        }

    def close(self):
        from contextlib import ExitStack

        with ExitStack() as cleanup:
            if self._replay_tmp is not None:
                cleanup.callback(self._replay_tmp.cleanup)
                self._replay_tmp = None
            if getattr(self, "_inline_runtime", None) is not None:
                cleanup.callback(self._inline_runtime.close)
                self._inline_runtime = None
            if self._physics_lifetime is not None:
                cleanup.callback(self._physics_lifetime.cleanup)
            if getattr(self, "physical", None) is not None and self.config.fast_orbital_route_frames is not None:
                cleanup.callback(self.physical.close)
            if self.host is not None:
                cleanup.callback(self.host.close)
                for runtime in self.host.inference_networks.values():
                    cleanup.callback(runtime.close)
            if self.request_driver:
                cleanup.callback(self.request_driver.close)
            for cell in self.cells.values():
                cleanup.callback(cell.close)
            if hasattr(self, "migrations"):
                cleanup.callback(self.migrations.close)
            if self.network is not None:
                self.network.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is None or self.config.compute_mode != "fast_mode":
            self.close()
            return
        # At a finite horizon, the caller needs the original cause. Native
        # workers may also report in-flight steps while being cleaned up.
        try:
            self.close()
        except Exception as secondary:
            note = f"Additional cleanup error: {type(secondary).__name__}: {str(secondary)[:400]}"
            if hasattr(exc, "add_note"):
                exc.add_note(note)
            else:
                raise exc from secondary
