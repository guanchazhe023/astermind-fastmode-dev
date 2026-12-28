"""Offline, independent ISL operators for a controlled Fast experiment.

Each price includes the competition between the flows of *one* native
operator. There is no reservation against other operators, gateway traffic
or migrations. Live shared bandwidth is the default when no file is set.
"""
from bisect import bisect_right
from dataclasses import asdict, replace
import gzip
import hashlib
import json

from astermind.engine.clock import Time
from astermind.engine.timeline import nanoseconds
from .operator import CommunicationOperator, OperatorEstimate


SCHEMA = "astermind.isolated-isl.v1"


def network_contract(config, cell):
    """Fingerprint an inline topology and its routing and bandwidth policies."""
    if (config.physical_dataset or isinstance(config.physical_network, str)
            or config.fast_orbital_route_frames or config.fast_device_route_frames):
        raise ValueError("isolated ISL tables require an inline physical network")
    manifest = config.model_dump(mode="json", include={
        "physical", "physical_network", "physical_link_bindings", "satellite_roles",
        "ground_owners", "additional_cell_links", "disabled_physical_links",
        "communication", "routing", "runtime_network", "fast_formation_distances_km"})
    manifest["cell"] = cell.model_dump(mode="json", include={
        "id", "hardware_id", "placements", "external_terminals", "parallel",
        "ingress_device", "output_device"})
    encoded = json.dumps(manifest, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def observation(operator, elapsed_ticks, estimate):
    """Retain exact time and shape but no request, sequence or task identifier."""
    return dict(operator=asdict(replace(operator, task_id=None)), ticks=elapsed_ticks,
                estimate=asdict(estimate))


def _operator(raw):
    values = dict(raw)
    for k in ("participants", "partition_bytes", "ring_order"):
        values[k] = tuple(values[k])
    values["traffic_matrix_bytes"] = tuple(tuple(row) for row in values["traffic_matrix_bytes"])
    return CommunicationOperator(**values)


class IsolatedISLTable:
    """Exact price by frame and physical operator, with no extrapolation."""

    def __init__(self, document, contract, stats):
        if document.get("schema") != SCHEMA or not document.get("frames"):
            raise ValueError("invalid isolated ISL table")
        if not contract or document.get("network_sha256") != contract:
            raise ValueError("isolated ISL network, placement or communication policy mismatch")
        self.stats = stats
        self.starts, self.frames = [], []
        previous = 0
        for frame in document["frames"]:
            start, end = frame["start_ticks"], frame["end_ticks"]
            if (type(start) is not int or type(end) is not int or start < previous
                    or end <= start or not frame["observations"]):
                raise ValueError("invalid or overlapping isolated ISL frames")
            prices = {}
            for row in frame["observations"]:
                op = _operator(row["operator"])
                elapsed = row["ticks"]
                if (op in prices or op.task_id is not None or type(elapsed) is not int
                        or not 0 < elapsed < end-start):
                    raise ValueError("invalid isolated ISL observation")
                delta = Time.from_ticks(elapsed)
                estimate = OperatorEstimate(**row["estimate"])
                if estimate.duration_ns != nanoseconds(delta):
                    raise ValueError("inconsistent isolated ISL time")
                prices[op] = delta, estimate
            self.starts.append(start)
            self.frames.append((end, prices))
            previous = end

    @classmethod
    def load(cls, filename, contract, stats):
        with gzip.open(filename, "rt", encoding="utf-8") as stream:
            return cls(json.load(stream), contract, stats)

    def quote(self, operator, at):
        index = bisect_right(self.starts, at.ticks) - 1
        if index >= 0:
            end, prices = self.frames[index]
            hit = prices.get(replace(operator, task_id=None))
            if hit is not None and at.ticks + hit[0].ticks < end:
                self.stats["isolated_isl_hits"] += 1
                return hit
        self.stats["isolated_isl_misses"] += 1
        raise LookupError(f"isolated ISL table miss or frame crossing at {at.ticks} ticks: {operator}")
