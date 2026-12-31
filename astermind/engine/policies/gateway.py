"""Periodic satellite reports and placement from a gateway's last complete round."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from math import dist

from astermind.engine.clock import Time, TICKS_PER_SECOND
from astermind.engine.timeline import nanoseconds
from .gateway_delay import GatewayDelayTable


@dataclass(frozen=True, slots=True)
class SatelliteReport:
    satellite: str
    position_km: tuple | None
    load: int
    soc: float | None


@dataclass(frozen=True, slots=True)
class CellReport:
    satellites: tuple[SatelliteReport, ...]
    prefixes: dict
    available: bool


@dataclass(slots=True)
class Round:
    number: int
    sampled: Time
    reports: dict
    distances: dict
    received: Time | None = None


class GatewayReports:
    """All gateways share immutable samples, never delivery times or pending state."""

    def __init__(self, sim):
        self.sim = sim
        self.cfg = sim.config.gateway_sync
        self.interval = Time(self.cfg.interval_s)
        self.last_replay = Time.from_ns(max(
            (r.arrival_ns + (r.replay.ground_delay_ns if r.replay else 0)
             for r in sim.config.requests if not (r.replay and r.replay.after_request)), default=0))
        self.gateways = set(self.cfg.gateways) | {r.user_device for r in sim.config.requests}
        # Include configured ground stations even when they have no traffic.
        devices = sim.topology.devices
        self.gateways.update(k for k, d in devices.items()
                             if d.satellite in sim.host.net.ground_owners
                             and d.kind == "terminal" and d.external_access)
        self.gateways = sorted(self.gateways)
        self.sources = {}
        for cell in sim.config.cells:
            nodes = self.sources[cell.id] = {}
            for device in (cell.output_device, cell.ingress_device, *(p.device for p in cell.placements)):
                nodes.setdefault(devices[device].satellite, device)
        self.count = sum(map(len, self.sources.values()))
        owners = {s for nodes in self.sources.values() for s in nodes}
        if set(self.cfg.batteries) - owners:
            raise ValueError("unknown computing satellite in gateway_sync.batteries")
        if not set(self.gateways) <= devices.keys():
            raise ValueError("unknown gateway device")
        self.current = {}
        self.pending = 0
        self.sampling_done = False
        self.waiting = defaultdict(list)
        self.stats = Counter()
        self.delays = GatewayDelayTable(sim, self.sources, self.gateways)

    def start(self):
        if self.gateways and self.count:
            self.delays.prepare(self.interval, self.last_replay)
            self._schedule(Time(0), 0)
            if self.sim.host.end is not None:
                self.sim.loop.schedule(self.sim.host.end, 110, "gateway:close",
                                       self._close_waiting)

    def _close_waiting(self):
        for gateway in list(self.waiting):
            for request in self.waiting.pop(gateway):
                self.sim._request_failed(request.id, 0, "gateway_state_unavailable",
                                         dict(stage="gateway_sync", gateway=gateway))

    def _schedule(self, at, number):
        # Use the public heap. Worker lookahead may not pass a sampling tick.
        self.sim.loop.schedule(at, 2, "gateway:sample", partial(self.sample, number),
                               metadata={"round": number})

    def wait_for_first(self, request):
        gateway = request.user_device
        if gateway in self.current:
            return False
        self.waiting[gateway].append(request)
        self.stats["cold_waits"] += 1
        return True

    def _position(self, device, at):
        net = self.sim.host.net
        xyz = net.position(self.sim.topology.egress[device], at)
        return tuple(xyz) if xyz is not None else None

    def _snapshot(self, at):
        sim = self.sim
        reports = {}
        for cid, nodes in self.sources.items():
            cell = sim.cells[cid]
            # A satellite cannot report requests still in flight from a gateway.
            load = sim._case_study_load[cid] - sim._input_load[cid]
            members = []
            for sat, device in nodes.items():
                battery = self.cfg.batteries.get(sat, self.cfg.battery)
                soc = None
                if getattr(sim, "energy", None) is not None and sat in sim.energy.sats:
                    soc = sim.energy.satellite(sat, at.ticks)["soc"]
                elif battery is not None:
                    busy = sim.cell_active_ticks(cell)
                    used = (busy * battery.active_w + (at.ticks - busy) * battery.idle_w) / TICKS_PER_SECOND
                    soc = max(0., battery.initial_soc - used / battery.capacity_j)
                members.append(SatelliteReport(sat, self._position(device, at), load, soc))
            # A full directory replacement also propagates eviction and move-out.
            prefixes = {sid: (row.context_id, row.resident_prefix_tokens)
                        for sid, row in sim.kv.rows[cid].items() if row.resident_prefix_tokens}
            reports[cid] = CellReport(tuple(members), prefixes,
                                      cid not in sim._failed_cells and not getattr(cell, "_closed", False))
        return reports

    def sample(self, number):
        sim = self.sim
        if not sim._remaining_requests:
            return
        at = sim.loop.now_s
        delays = self.delays.at(at)
        reports = self._snapshot(at)
        self.stats["rounds"] += 1
        for gateway in self.gateways:
            delay, fallback = delays[gateway]
            if delay is None:
                self.stats["unreachable_rounds"] += 1
                continue
            received = at + delay
            if sim.host.end is not None and received > sim.host.end:
                self.stats["past_horizon"] += 1
                continue
            position = self._position(gateway, at)
            batch = Round(number, at, reports, {})
            for cid, report in reports.items():
                cfg = sim._cell_configs[cid]
                owner = sim.topology.devices[cfg.ingress_device].satellite
                xyz = next(m.position_km for m in report.satellites if m.satellite == owner)
                if xyz is not None and position is not None:
                    batch.distances[cid] = dist(position, xyz)
                else:
                    batch.distances[cid] = fallback.get(cid)
            self.pending += 1
            self.stats["publication_events"] += 1
            sim.loop.schedule(received, -1, "gateway:publish", partial(self._publish, gateway, batch),
                              owner_id=gateway, metadata={"round": number, "sample_ns": nanoseconds(at),
                                                          "delay_ns": nanoseconds(delay)})
        nxt = at + self.interval
        # In unbounded drain mode do not keep an otherwise empty heap alive
        # indefinitely if the final replay has no path to a gateway.
        if sim.host.end is None:
            # A future turn has no timestamp until its parent's response arrives.
            pending_turns = getattr(sim, "_replay_children", {})
            self.sampling_done = at >= self.last_replay and not pending_turns
            if pending_turns and at >= self.last_replay and not self.current:
                # Don't keep sampling forever if no gateway can admit a root.
                self.sampling_done = all(sim.state[rid]["status"] == "pending" for rid in pending_turns)
        else:
            self.sampling_done = nxt >= sim.host.end
        if not self.sampling_done:
            self._schedule(nxt, number + 1)
        elif sim.host.end is None and not self.pending:
            self._close_waiting()

    def _publish(self, gateway, batch):
        self.pending -= 1
        if self.sim.host.end is None and self.sampling_done and not self.pending:
            self.sim.loop.schedule(self.sim.loop.now_s, 110, "gateway:close", self._close_waiting)
        previous = self.current.get(gateway)
        if previous is not None and previous.number >= batch.number:
            self.stats["obsolete"] += 1
            return
        batch.received = self.sim.loop.now_s
        self.current[gateway] = batch
        self.stats["published"] += 1
        for request in self.waiting.pop(gateway, ()):
            self.sim._arrive(request)

    def select(self, request):
        batch = self.current[request.user_device]
        weights = self.cfg.weights
        best = None
        for cid, report in batch.reports.items():
            cfg = self.sim._cell_configs[cid]
            if not report.available or request.input_tokens + request.output_tokens > cfg.max_model_len:
                continue
            distance = batch.distances[cid]
            if distance is None:
                continue
            # All ranks serve the same Cell queue. The weakest satellite
            # limits the energy margin of a deployment spanning several nodes.
            load = max(m.load for m in report.satellites)
            soc = (min(m.soc for m in report.satellites)
                   if all(m.soc is not None for m in report.satellites) else None)
            ctx, tokens = report.prefixes.get(request.session_id, (None, 0))
            if request.parent_context_id is None or request.parent_context_id != ctx:
                tokens = 0
            if getattr(request, "replay", None):
                tokens = min(tokens, request.replay.history_limit)
            proximity = 1 / (1 + distance / 1000)
            spare = 1 / (1 + load / cfg.max_requests)
            continuity = min(1., tokens / request.input_tokens)
            score = (weights.distance * proximity + weights.load * spare
                     + weights.energy * (soc or 0.) + weights.kv * continuity)
            rank = (-score, distance, cid)
            if best is None or rank < best:
                best = rank
                winner = cfg
                evidence = dict(distance_km=distance, load=load, soc=soc,
                                kv_tokens=tokens, score=score)
        if best is None:
            raise ValueError("no eligible Cell in the last complete gateway report")
        self.sim.state[request.id]["placement"] = dict(
            gateway=request.user_device, report_round=batch.number,
            sample_ns=nanoseconds(batch.sampled), received_ns=nanoseconds(batch.received), **evidence)
        return winner

    def summary(self):
        return dict(self.stats, gateways=self.gateways, satellites=self.count,
                    mode="delay_only", delay_frames=self.delays.builds,
                    latest={g: dict(round=b.number, sample_ns=nanoseconds(b.sampled),
                                    received_ns=nanoseconds(b.received),
                                    delay_ns=nanoseconds(b.received - b.sampled))
                            for g, b in self.current.items()})
