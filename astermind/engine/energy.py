"""Board and satellite accounting. Never schedule a new simulation event."""
import hashlib
import json
from pathlib import Path
from collections import Counter, defaultdict
from contextvars import ContextVar
from math import fsum
from .clock import TICKS_PER_SECOND as SECOND, ticks

active = ContextVar("astermind_energy", default=None)


def sunlight_windows(physical):
    """Read the same windows in live and indexed Fast scenes, without loading ephemerides."""
    trace = getattr(physical, "trace", None)
    if hasattr(trace, "sunlight_windows"):
        return trace.sunlight_windows
    if not getattr(physical, "dataset_root", None):
        return ()
    folder = Path(physical.dataset_root) / "orbit_trace"
    manifest = json.loads((folder / "trace_manifest.json").read_bytes())
    file = (folder / manifest["files"]["sunlight_windows_path"]).resolve()
    if not file.is_relative_to(folder.resolve()):
        raise ValueError("Invalid sunlight window path")
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]["sunlight_windows_sha256"]:
        raise ValueError("Sunlight window digest mismatch")
    payload = json.loads(raw)
    if payload["trace_id"] != manifest["trace_id"] or payload["kind"] != "sunlight_windows":
        raise ValueError("Sunlight windows belong to a different trace")
    return payload["records"]


def solar_w(cfg):
    return (1361 * cfg.area_m2 * cfg.efficiency * cfg.temperature_factor *
            cfg.lifetime_factor * max(0., cfg.incidence_cosine))


def integrate(cfg, duration, gpu_idle, events, *, history=False):
    """Integrate piecewise constant powers on [0,duration). Never net across an eclipse."""
    capacity = cfg.capacity_j
    charge = initial = capacity * cfg.initial_soc
    minimum = initial
    pv = solar_w(cfg)
    totals = Counter()
    previous = 0
    dynamic = 0.
    sun = int(cfg.sunlit)
    states = {"isl": 0, "gsl": 0}
    samples = []
    # Each change is (tick, channel, delta or new sunlight flag).
    def interval(end):
        nonlocal charge, minimum
        dt = (end - previous) / SECOND
        if dt <= 0:
            return
        terms = {}
        for key, busy in states.items():
            terminal = getattr(cfg, key)
            terms[key] = (terminal.off_w if not terminal.enabled else
                          terminal.busy_w if busy else terminal.idle_w)
            if busy and terminal.enabled:
                totals[key + "_busy_s"] += dt
        gpu = gpu_idle + dynamic
        it = cfg.rack_w if cfg.rack_w is not None else gpu + cfg.host_w
        bus = (it + sum(terms.values()) + cfg.platform_w) / cfg.eps_efficiency
        solar = pv * sun
        net = (solar - bus) * dt
        if net >= 0:
            accepted = min(capacity - charge, net * cfg.charge_efficiency)
            charge += accepted
            totals["charged_j"] += accepted
            totals["curtailed_j"] += max(0., net - accepted / cfg.charge_efficiency)
        else:
            drawn = min(charge, -net / cfg.discharge_efficiency)
            charge -= drawn
            totals["discharged_j"] += drawn
            totals["unserved_j"] += max(0., -net - drawn * cfg.discharge_efficiency)
        minimum = min(minimum, charge)
        for key, value in (("solar", solar), ("bus", bus), ("gpu", gpu),
                           ("it", it), ("platform", cfg.platform_w), *terms.items()):
            totals[key + "_j"] += value * dt
        totals["sunlit_s"] += dt * sun
        if history:
            samples.append((end / SECOND, solar, bus, charge / capacity))

    for at, key, value in sorted(events, key=lambda r: r[0]):
        if at >= duration:
            break
        if at > previous:
            interval(at)
            previous = at
        if key == "sun":
            sun = value
        elif key == "gpu":
            dynamic += value
        else:
            states[key] += value
    interval(duration)
    report = dict(totals, duration_s=duration / SECOND, solar_peak_w=pv,
                  battery_initial_j=initial, battery_j=charge, soc=charge / capacity,
                  min_soc=minimum / capacity, gpu_baseline_j=gpu_idle * (duration / SECOND),
                  host_j=cfg.host_w * (duration / SECOND) if cfg.rack_w is None else 0.,
                  it_mode="rack" if cfg.rack_w is not None else "gpu_host")
    for key in ("solar_j", "bus_j", "gpu_j", "it_j", "platform_j", "isl_j", "gsl_j",
                "isl_busy_s", "gsl_busy_s", "charged_j", "discharged_j", "curtailed_j", "unserved_j"):
        report.setdefault(key, 0.)
    if history:
        report["intervals_end_s_solar_w_bus_w_soc"] = samples
    return report


class Ledger:
    def __init__(self, sim):
        from .compute.energy.pricing import _rates
        from .compute.energy.meter import SUPPORTED
        self.config = cfg = sim.config.energy
        self.ground = set(sim.host.net.ground_owners)
        self.owner = {k: v.satellite for k, v in sim.topology.devices.items()}
        self.cards = {}
        self.idle = Counter()
        self.cell_idle = Counter()
        self.pool_idle = Counter()
        self.incomplete = set()
        self.cell_total = defaultdict(Counter)
        self.by_sat = defaultdict(Counter)
        self.events = defaultdict(list)
        self.busy = defaultdict(list)
        self.batches = []
        self.sats = set(sim.topology.satellites) - self.ground
        if set(cfg.satellites) - self.sats:
            raise ValueError("Unknown satellite in energy.satellites")
        devices = set()
        self.cell_owners = {}
        for cell in sim.config.cells:
            self.cell_owners[cell.id] = {self.owner[p.device] for p in cell.placements}
            if cell.hardware_id not in SUPPORTED:
                self.incomplete.update(self.owner[p.device] for p in cell.placements)
                continue
            self.cards[cell.id] = cell.hardware_id
            for p in cell.placements:
                owner = self.owner[p.device]
                if p.device in devices:
                    raise ValueError("GPU assigned twice in energy model")
                devices.add(p.device)
                watts = _rates(cell.hardware_id)["baseline"]
                self.cell_idle[cell.id] += watts
                self.pool_idle[cell.id, p.pool] += watts
                self.idle[owner] += watts
        self.orbit = set()
        for row in sunlight_windows(sim.physical):
            sat = row["satellite_id"]
            if sat not in self.sats:
                continue
            self.orbit.add(sat)
            light = int(row.get("sunlit", not row.get("eclipsed", False)))
            start, end = ticks(row["start_s"]), ticks(row["end_s"])
            self.events[sat].extend(((start, "sun", light), (end, "sun", 1-light)))

    def service(self, path, start, end):
        if end <= start:
            return
        last = None
        for device in path:
            sat = self.owner.get(device, device)
            if last is not None and last != sat:
                kind = "gsl" if last in self.ground or sat in self.ground else "isl"
                for node in (last, sat):
                    if node not in self.sats:
                        continue
                    spans = self.busy[node, kind]
                    if spans and spans[-1][0] <= start <= spans[-1][1]:
                        spans[-1] = spans[-1][0], max(end, spans[-1][1])
                    else:
                        spans.append((start, end))
            last = sat

    def batch(self, key, record, start, end, work):
        if key not in self.cards:
            return
        seconds = (end - start) / SECOND
        if work is None:
            # Never present a latency-only backend as a calibrated result.
            self.cell_total[key]["unaccounted_batches"] += 1
            self.incomplete.update(self.cell_owners[key])
            record["gpu_energy"] = {"status": "unsupported_plan"}
            return
        row = Counter()
        for sat, terms in work.items():
            row.update(terms)
            self.by_sat[sat].update(terms)
            joules = fsum(v for k,v in terms.items() if k.endswith("_j"))
            if seconds > 0:
                power = joules / seconds
                self.events[sat].extend(((start, "gpu", power), (end, "gpu", -power)))
            elif joules:
                raise RuntimeError("Nonzero work in a zero-duration batch")
        row["dynamic_j"] = fsum(v for k,v in row.items() if k.endswith("_j"))
        row["batches"] = 1
        self.cell_total[key].update(row)
        base = self.pool_idle[key, record["pool_name"]] * seconds
        info = dict(row, start_s=start / SECOND, end_s=end / SECOND, baseline_j=base,
                    energy_j=base + row["dynamic_j"])
        record["gpu_energy"] = info
        if self.config.record_batches:
            self.batches.append(dict(info, cell=key, step=record["step_id"], pool=record["pool_name"]))

    def cells(self, now):
        output = {}
        for key, card in self.cards.items():
            row = self.cell_total[key]
            base = self.cell_idle[key] * (now / SECOND)
            complete = not bool(row["unaccounted_batches"])
            output[key] = dict(row, model="sysprism", hardware=card, baseline_j=base,
                energy_j=base + row["dynamic_j"] if complete else None, complete=complete)
        return output

    def satellite(self, sat, now, *, final=False):
        cfg = self.config.satellites.get(sat, self.config.default)
        events = self.events[sat].copy()
        for key in ("isl", "gsl"):
            for start, end in self.busy[sat, key]:
                events.extend(((start, key, 1), (end, key, -1)))
        report = integrate(cfg, now, self.idle[sat], events, history=final and self.config.record_batches)
        report["sunlight_source"] = "orbit" if sat in self.orbit else "static"
        report["complete"] = sat not in self.incomplete
        if final:
            report["gpu_work"] = dict(self.by_sat[sat])
        return report

    def report(self, now):
        return dict(satellite_energy={s:self.satellite(s, now, final=True) for s in sorted(self.sats)},
                    energy_batches=self.batches)
