"""Strict Midlayer contract adapter for the ProtoBridge upstream surrogate."""

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import math
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import canonical_hardware_id
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelCost, KernelSpec, NCCL_NVLINK_RING
from astermind.engine.compute.uni3sim.src.kernel.launch_config.communication_profile import (
    A800_PROTOBRIDGE_PROXY_BINDING,
    development_protobridge_inputs,
    development_protobridge_inputs_for,
    profile_selector_provenance_version,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import (
    select_collective_launch,
)
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import prediction_from_ns

from .upstream import load_upstream_module_and_verify_license as _load_upstream

_upstream = _load_upstream()
Surrogate = _upstream.Surrogate


def protobridge_pcie_geometry(hardware):
    """The pinned transaction model supports Gen3–5 line coding only."""
    generation, lanes = hardware.host_pcie_geometry()
    if generation not in (3, 4, 5):
        raise NotImplementedError(f"{hardware.hardware_id}: ProtoBridge does not model PCIe Gen{generation} "
                                  "transactions. Use communication_roofline for the link bandwidth bound.")
    return generation, lanes


def gpudirect_services(paths, hardware):
    """Price the two PCIe stages and account for protocol bytes on shared links."""
    remote = resolve_registered_profile(development_profile_config_sha256(
        hardware.hardware_id, "send_recv", link="infiniband"))
    efficiency = remote.model_parameters["wire_efficiency"]
    for index, (key, rate, payload_bytes) in enumerate(paths):
        service = payload_bytes / rate
        if key.startswith("io:gpu:"):
            generation, lanes = protobridge_pcie_geometry(hardware)
            switched = index + 1 < len(paths) and paths[index + 1][0].startswith("io:switch:")
            scenario = _upstream.Scenario(pcieTopology="switch" if switched else "root",
                pcieGeneration=generation, pcieLanes=lanes)
            operation = "read" if key.endswith(":tx") else "write"
            dma = _upstream.pcie_transfer(scenario, operation, math.ceil(payload_bytes))
            service = max(service, dma.duration_ns * 1e-9)
        elif key.startswith(("io:nic:", "io:node:", "io:network:")):
            service /= efficiency
        yield key, service


def host_transfer_ns(transfer, hardware, payload_bytes):
    """Price one aligned GPU-initiated host DMA with upstream PCIe transactions."""
    if transfer.link != "pcie" or transfer.communication != "protobridge_surrogate":
        raise ValueError("ProtoBridge host transfer requires explicit PCIe selection")
    operation = {"load": "read", "h2d": "read", "host_to_device": "read",
                 "evict": "write", "store": "write", "d2h": "write", "device_to_host": "write"}[transfer.direction]
    generation, lanes = protobridge_pcie_geometry(hardware)
    # No switch is inferred from the number of GPUs. The transaction model
    # accounts for link coding, packet overhead, credits and read turnaround.
    switched = any(key.startswith("io:switch:") for key, _ in transfer.io_resources)
    scenario = _upstream.Scenario(pcieTopology="switch" if switched else "root",
        pcieGeneration=generation, pcieLanes=lanes)
    result = _upstream.pcie_transfer(scenario, operation, payload_bytes, host=True)
    if type(result.duration_ns) is not int or result.duration_ns < 0 or (payload_bytes and not result.duration_ns):
        raise ValueError("invalid ProtoBridge PCIe duration")
    return result.duration_ns


_AUTHOR_PROFILE_SOURCE_KIND = "author_profile"
_DEVELOPMENT_PROFILE_SOURCE_KIND = "development_only"
_SYNTHETIC_PROFILE_SOURCE_KIND = "synthetic_test_only"
_TIMELINE_CONTENTION_CONTRACT = "execution_timeline_owns_contention"
_UPSTREAM_OPERATION_CONTRACTS = MappingProxyType({
    (
        "all_reduce",
        "ring",
        "ring",
        "per_rank_input",
        "sum",
    ): ("allreduce", "ring"),
    (
        "all_gather",
        "ring",
        "ring",
        "per_rank_input",
        None,
    ): ("allgather", "ring"),
    (
        "all_reduce",
        "fullmesh",
        "fully_connected",
        "per_rank_input",
        "sum",
    ): ("allreduce", "fullmesh"),
    (
        "all_gather",
        "fullmesh",
        "fully_connected",
        "per_rank_input",
        None,
    ): ("allgather", "fullmesh"),
    (
        "all_reduce",
        "fc2",
        "fully_connected",
        "per_rank_input",
        "sum",
    ): ("allreduce", "fullmesh"),
    (
        "all_gather",
        "fc2",
        "fully_connected",
        "per_rank_input",
        None,
    ): ("allgather", "fullmesh"),
    (
        "all_reduce",
        "mesh",
        "fully_connected",
        "per_rank_input",
        "sum",
    ): ("allreduce", "fullmesh"),
    (
        "all_gather",
        "mesh",
        "fully_connected",
        "per_rank_input",
        None,
    ): ("allgather", "fullmesh"),
    (
        "all_reduce",
        "tree",
        "tree",
        "per_rank_input",
        "sum",
    ): ("allreduce", "tree"),
    # Unequal shards use explicit pairwise P2P rounds. Passing the mean
    # shard to a uniform collective would erase the hot rank.
    ("all_gatherv", "pairwise", "fully_connected", "aggregate_input", None): ("p2p", "p2p"),
    ("reduce_scatterv", "pairwise", "fully_connected", "per_rank_input", "sum"): ("p2p", "p2p"),
    (
        "all_to_all",
        "pairwise",
        "fully_connected",
        "per_rank_input",
        None,
    ): ("alltoall", "direct"),
    (
        "send_recv",
        "send_recv",
        "point_to_point",
        "payload",
        None,
    ): ("p2p", "p2p"),
})
_SURROGATE_PARAMETER_NAMES = (
    "packet_bw_bytes_per_us",
    "ring_bw_bytes_per_us",
    "tree_bw_per_level_bytes_per_us",
    "nvls_bw_bytes_per_us",
    "fullmesh_bw_bytes_per_us",
    "link_latency_us",
    "credit_bdp_ring_packets",
    "credit_bdp_tree_packets",
    "spray_chunk_bytes",
    "bulk_chunk_bytes",
    "num_lanes",
    "t_min_switch_us",
    "fec_n",
    "fec_k",
    "fec_t",
    "fec_symbol_bits",
    "fec_encode_ns",
    "fec_decode_ns",
    "startup_us",
    "nvls_startup_us",
    "retry_source_bw_bytes_per_us",
    "retry_source_latency_us",
    "wire_efficiency",
)
_SURROGATE_INTEGRAL_PARAMETERS = frozenset({
    "spray_chunk_bytes",
    "bulk_chunk_bytes",
    "num_lanes",
    "fec_n",
    "fec_k",
    "fec_t",
    "fec_symbol_bits",
})
_SURROGATE_STRICTLY_POSITIVE_PARAMETERS = frozenset({
    "packet_bw_bytes_per_us",
    "ring_bw_bytes_per_us",
    "tree_bw_per_level_bytes_per_us",
    "nvls_bw_bytes_per_us",
    "fullmesh_bw_bytes_per_us",
    "spray_chunk_bytes",
    "bulk_chunk_bytes",
    "num_lanes",
    "fec_n",
    "fec_k",
    "fec_symbol_bits",
    "retry_source_bw_bytes_per_us",
    "wire_efficiency",
})


@dataclass(frozen=True)
class ProtoBridgeTopology:
    """Immutable Midlayer-owned topology descriptor for one profile."""

    bisection_bw_bytes_per_us: float
    hop_count: float

    def __post_init__(self) -> None:
        for field_name in ("bisection_bw_bytes_per_us", "hop_count"):
            value = getattr(self, field_name)
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0):
                raise ValueError(
                    f"ProtoBridge topology {field_name} must be finite and "
                    "positive")
            object.__setattr__(self, field_name, float(value))


@dataclass(frozen=True)
class ProtoBridgeProtocolPolicy:
    """Internal NCCL protocol timing selected from a collective's byte size.

    Callers provide only the physical collective and its byte count.  The
    adapter selects the vendor protocol and both of its fixed costs here:
    one launch/startup cost and one cost for every ring phase.
    """

    ll_upper_exclusive_bytes: int
    ll128_upper_inclusive_bytes: int
    small_startup_us: float
    ll128_startup_us: float
    simple_startup_us: float
    small_phase_fixed_us: float
    ll128_phase_fixed_us: float
    simple_phase_fixed_us: float
    simple_allreduce_ring_bw_by_participant: Tuple[Tuple[int, float], ...] = ()
    large_message_min_bytes: Optional[int] = None
    large_message_wire_efficiency: Optional[float] = None

    def __post_init__(self) -> None:
        for field_name in (
                "ll_upper_exclusive_bytes", "ll128_upper_inclusive_bytes"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"ProtoBridge protocol {field_name} must be an integer")
            if value <= 0:
                raise ValueError(
                    f"ProtoBridge protocol {field_name} must be positive")
        if self.ll_upper_exclusive_bytes >= self.ll128_upper_inclusive_bytes:
            raise ValueError(
                "ProtoBridge protocol LL boundary must be below the LL128 "
                "boundary")
        for field_name in (
                "small_startup_us", "ll128_startup_us", "simple_startup_us",
                "small_phase_fixed_us", "ll128_phase_fixed_us",
                "simple_phase_fixed_us"):
            value = getattr(self, field_name)
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0):
                raise ValueError(
                    f"ProtoBridge protocol {field_name} must be finite and "
                    "non-negative")
            object.__setattr__(self, field_name, float(value))
        seen_participants = set()
        normalized_bandwidths = []
        for entry in self.simple_allreduce_ring_bw_by_participant:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError(
                    "ProtoBridge simple AllReduce bandwidth entries must be "
                    "(participant_count, bytes_per_us) tuples")
            participant_count, bandwidth = entry
            if (isinstance(participant_count, bool)
                    or not isinstance(participant_count, int)
                    or participant_count < 2):
                raise ValueError(
                    "ProtoBridge simple AllReduce bandwidth participant "
                    "count must be an integer of at least two")
            if participant_count in seen_participants:
                raise ValueError(
                    "ProtoBridge simple AllReduce bandwidth has duplicate "
                    f"participant count {participant_count}")
            if (isinstance(bandwidth, bool)
                    or not isinstance(bandwidth, (int, float))
                    or not math.isfinite(bandwidth)
                    or bandwidth <= 0):
                raise ValueError(
                    "ProtoBridge simple AllReduce bandwidth must be finite "
                    "and positive")
            seen_participants.add(participant_count)
            normalized_bandwidths.append((participant_count, float(bandwidth)))
        object.__setattr__(
            self,
            "simple_allreduce_ring_bw_by_participant",
            tuple(sorted(normalized_bandwidths)),
        )
        minimum = self.large_message_min_bytes
        efficiency = self.large_message_wire_efficiency
        if (minimum is None) != (efficiency is None):
            raise ValueError("large-message threshold and efficiency must be paired")
        if minimum is not None:
            if (isinstance(minimum, bool) or not isinstance(minimum, int)
                    or minimum <= 0):
                raise ValueError("large-message threshold must be positive integer")
            if (isinstance(efficiency, bool)
                    or not isinstance(efficiency, (int, float))
                    or not math.isfinite(efficiency)
                    or not 0 < efficiency <= 1):
                raise ValueError("large-message wire efficiency must be in (0, 1]")
            object.__setattr__(self, "large_message_wire_efficiency", float(efficiency))

    def select(self, message_bytes: int) -> Tuple[str, float]:
        if isinstance(message_bytes, bool) or not isinstance(message_bytes, int):
            raise TypeError("ProtoBridge protocol message bytes must be integer")
        if message_bytes <= 0:
            raise ValueError("ProtoBridge protocol message bytes must be positive")
        if message_bytes < self.ll_upper_exclusive_bytes:
            return "ll", self.small_startup_us
        if message_bytes <= self.ll128_upper_inclusive_bytes:
            return "ll128", self.ll128_startup_us
        return "simple", self.simple_startup_us

    def startup_for_protocol(self, protocol: str) -> float:
        if protocol == "ll":
            return self.small_startup_us
        if protocol == "ll128":
            return self.ll128_startup_us
        if protocol == "simple":
            return self.simple_startup_us
        raise NotImplementedError(
            f"unsupported ProtoBridge vendor protocol: {protocol!r}")

    def phase_fixed_for_protocol(self, protocol: str) -> float:
        if protocol == "ll":
            return self.small_phase_fixed_us
        if protocol == "ll128":
            return self.ll128_phase_fixed_us
        if protocol == "simple":
            return self.simple_phase_fixed_us
        raise NotImplementedError(
            f"unsupported ProtoBridge vendor protocol: {protocol!r}")

    def ring_bandwidth_for(
        self,
        protocol: str,
        operation: str,
        participant_count: int,
        default_bytes_per_us: float,
    ) -> float:
        """Return an internal protocol/rank bandwidth override, if defined."""

        if protocol != "simple" or operation != "all_reduce":
            return default_bytes_per_us
        for count, bandwidth in self.simple_allreduce_ring_bw_by_participant:
            if count == participant_count:
                return bandwidth
        return default_bytes_per_us


def _profile_content_sha256(profile: "ProtoBridgeProfile") -> str:
    if profile.surrogate_topology is None:
        topology_payload = None
    else:
        topology_payload = {
            "bisection_bw_bytes_per_us": (
                profile.surrogate_topology.bisection_bw_bytes_per_us),
            "hop_count": profile.surrogate_topology.hop_count,
        }
    payload = {
        "algorithm": profile.algorithm,
        "bytes_semantics": profile.bytes_semantics,
        "credits": profile.credits,
        "hardware_id": profile.hardware_id,
        "model_parameters": {
            name: profile.model_parameters[name]
            for name in _SURROGATE_PARAMETER_NAMES
        },
        "operation": profile.operation,
        "profile_version": profile.profile_version,
        "provenance": profile.provenance,
        "protocol_policy": {
            "ll128_upper_inclusive_bytes": (
                profile.protocol_policy.ll128_upper_inclusive_bytes),
            "ll_upper_exclusive_bytes": (
                profile.protocol_policy.ll_upper_exclusive_bytes),
            "ll128_phase_fixed_us": (
                profile.protocol_policy.ll128_phase_fixed_us),
            "ll128_startup_us": profile.protocol_policy.ll128_startup_us,
            "simple_phase_fixed_us": (
                profile.protocol_policy.simple_phase_fixed_us),
            "simple_allreduce_ring_bw_by_participant": (
                profile.protocol_policy.simple_allreduce_ring_bw_by_participant),
            "simple_startup_us": profile.protocol_policy.simple_startup_us,
            "small_phase_fixed_us": (
                profile.protocol_policy.small_phase_fixed_us),
            "small_startup_us": profile.protocol_policy.small_startup_us,
        },
        "reduction": profile.reduction,
        "source_kind": profile.source_kind,
        "link": profile.link,
        "surrogate_topology": topology_payload,
        "timeline_contention_contract": (
            profile.timeline_contention_contract),
        "topology": profile.topology,
    }
    if profile.protocol_policy.large_message_min_bytes is not None:
        payload["protocol_policy"]["large_message_min_bytes"] = (
            profile.protocol_policy.large_message_min_bytes)
        payload["protocol_policy"]["large_message_wire_efficiency"] = (
            profile.protocol_policy.large_message_wire_efficiency)
    if profile.parameter_hardware_id != profile.hardware_id:
        payload["parameter_hardware_id"] = profile.parameter_hardware_id
    serialized = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


@dataclass(frozen=True)
class ProtoBridgeProfile:
    """Versioned hardware/profile binding outside the surrogate formula."""

    config_sha256: Optional[str]
    profile_version: str
    provenance: str
    hardware_id: str
    source_kind: str
    link: str
    operation: str
    algorithm: str
    topology: str
    bytes_semantics: str
    reduction: Optional[str]
    credits: int
    timeline_contention_contract: str
    model_parameters: Mapping[str, float | int]
    protocol_policy: ProtoBridgeProtocolPolicy
    surrogate_topology: Optional[ProtoBridgeTopology] = None
    parameter_hardware_id: Optional[str] = None

    @property
    def operation_contract(self) -> tuple:
        return (self.operation, self.algorithm, self.topology,
                self.bytes_semantics, self.reduction)

    def __post_init__(self) -> None:
        supplied_digest = self.config_sha256
        if supplied_digest is not None and (
                not isinstance(supplied_digest, str)
                or len(supplied_digest) != 64
                or any(character not in "0123456789abcdef"
                       for character in supplied_digest)):
            raise ValueError(
                "ProtoBridge profile config_sha256 must be null or a lowercase "
                "SHA256")
        for field_name in ("profile_version", "provenance"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"ProtoBridge profile {field_name} must be non-empty")
            object.__setattr__(self, field_name, value.strip())
        for field_name in (
                "source_kind", "link", "operation", "algorithm", "topology",
                "bytes_semantics", "timeline_contention_contract"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"ProtoBridge profile {field_name} must be non-empty")
            object.__setattr__(self, field_name, value.strip().lower())
        object.__setattr__(
            self, "hardware_id", canonical_hardware_id(self.hardware_id))
        parameter_hardware_id = self.parameter_hardware_id
        if parameter_hardware_id is None:
            parameter_hardware_id = self.hardware_id
        object.__setattr__(self, "parameter_hardware_id",
                           canonical_hardware_id(parameter_hardware_id))
        if self.reduction is not None:
            if not isinstance(self.reduction, str) or not self.reduction.strip():
                raise ValueError(
                    "ProtoBridge profile reduction must be non-empty or null")
            object.__setattr__(
                self, "reduction", self.reduction.strip().lower())
        if self.source_kind not in (
                _AUTHOR_PROFILE_SOURCE_KIND,
                _DEVELOPMENT_PROFILE_SOURCE_KIND,
                _SYNTHETIC_PROFILE_SOURCE_KIND):
            raise ValueError(
                "ProtoBridge profile source_kind must be author_profile, "
                "development_only, or synthetic_test_only")
        if self.link not in ("nvlink", "metaxlink", "hccs", "infiniband"):
            raise ValueError(
                "ProtoBridge profile link must be nvlink, metaxlink, hccs, "
                "or infiniband")
        contract = self.operation_contract
        if contract not in _UPSTREAM_OPERATION_CONTRACTS:
            raise NotImplementedError(
                "unsupported ProtoBridge operation contract: "
                f"{contract!r}")
        if (isinstance(self.credits, bool)
                or not isinstance(self.credits, int)
                or self.credits <= 0):
            raise ValueError(
                "ProtoBridge profile credits must be a positive integer")
        if self.timeline_contention_contract != _TIMELINE_CONTENTION_CONTRACT:
            raise NotImplementedError(
                "ProtoBridge profile must confirm that ExecutionTimeline owns "
                "endpoint and fabric contention")
        if not isinstance(self.model_parameters, Mapping):
            raise TypeError("ProtoBridge model_parameters must be a mapping")
        supplied_parameters = set(self.model_parameters)
        required_parameters = set(_SURROGATE_PARAMETER_NAMES)
        if supplied_parameters != required_parameters:
            raise ValueError(
                "ProtoBridge model_parameters must provide the complete "
                "surrogate profile contract: "
                f"missing={sorted(required_parameters - supplied_parameters)}, "
                f"extra={sorted(supplied_parameters - required_parameters)}")
        normalized_parameters = {}
        for name in _SURROGATE_PARAMETER_NAMES:
            value = self.model_parameters[name]
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise TypeError(
                    f"ProtoBridge model parameter {name} must be finite numeric")
            if name in _SURROGATE_INTEGRAL_PARAMETERS and not isinstance(
                    value, int):
                raise TypeError(
                    f"ProtoBridge model parameter {name} must be an integer")
            if name in _SURROGATE_STRICTLY_POSITIVE_PARAMETERS and value <= 0:
                raise ValueError(
                    f"ProtoBridge model parameter {name} must be positive")
            if name not in _SURROGATE_STRICTLY_POSITIVE_PARAMETERS and value < 0:
                raise ValueError(
                    f"ProtoBridge model parameter {name} cannot be negative")
            if name == "wire_efficiency" and value > 1:
                raise ValueError(
                    "ProtoBridge model parameter wire_efficiency cannot "
                    "exceed one")
            if name in _SURROGATE_INTEGRAL_PARAMETERS:
                normalized_parameters[name] = value
            else:
                normalized_parameters[name] = float(value)
        object.__setattr__(
            self,
            "model_parameters",
            MappingProxyType(normalized_parameters),
        )
        if (self.surrogate_topology is not None
                and not isinstance(
                    self.surrogate_topology, ProtoBridgeTopology)):
            raise TypeError(
                "ProtoBridge surrogate_topology must be an immutable "
                "ProtoBridgeTopology or null")
        if not isinstance(self.protocol_policy, ProtoBridgeProtocolPolicy):
            raise TypeError(
                "ProtoBridge protocol_policy must be an immutable "
                "ProtoBridgeProtocolPolicy")
        expected_digest = _profile_content_sha256(self)
        if supplied_digest is None:
            object.__setattr__(self, "config_sha256", expected_digest)
        elif supplied_digest != expected_digest:
            raise ValueError(
                "ProtoBridge profile config_sha256 does not match normalized "
                f"profile content: expected {expected_digest}, got "
                f"{supplied_digest}")


def _development_model_parameters(
    *,
    per_link_bytes_per_us: float,
    num_lanes: int,
    link_latency_us: float,
    small_startup_us: float,
    spray_chunk_bytes: int,
    t_min_switch_us: float,
    wire_efficiency: float,
) -> Mapping[str, float | int]:
    aggregate = per_link_bytes_per_us * num_lanes
    return {
        "packet_bw_bytes_per_us": 0.40 * aggregate,
        "ring_bw_bytes_per_us": 0.40 * aggregate,
        "tree_bw_per_level_bytes_per_us": 1.05 * per_link_bytes_per_us,
        "nvls_bw_bytes_per_us": 1.20 * aggregate,
        # FullMesh already sends to all peers concurrently. This parameter is
        # therefore one dedicated peer path, not the sum of all peer links.
        "fullmesh_bw_bytes_per_us": per_link_bytes_per_us,
        "link_latency_us": link_latency_us,
        "credit_bdp_ring_packets": 91.5,
        "credit_bdp_tree_packets": 35.5,
        "spray_chunk_bytes": spray_chunk_bytes,
        "bulk_chunk_bytes": 8 * 1024 * 1024,
        "num_lanes": num_lanes,
        "t_min_switch_us": t_min_switch_us,
        "fec_n": 544,
        "fec_k": 514,
        "fec_t": 15,
        "fec_symbol_bits": 10,
        "fec_encode_ns": 50.0,
        "fec_decode_ns": 80.0,
        "startup_us": small_startup_us,
        "nvls_startup_us": small_startup_us,
        "retry_source_bw_bytes_per_us": 4_800_000.0,
        "retry_source_latency_us": 0.3,
        "wire_efficiency": wire_efficiency,
    }


def _development_profile(
    hardware_id: str,
    operation: str,
    algorithm: str,
    link: str,
    per_link_bytes_per_us: float,
    num_lanes: int,
    link_latency_us: float,
    small_startup_us: float,
    ll128_startup_us: float,
    simple_startup_us: float,
    small_phase_fixed_us: float,
    ll128_phase_fixed_us: float,
    simple_phase_fixed_us: float,
    simple_allreduce_ring_bw_by_participant: Tuple[Tuple[int, float], ...],
    spray_chunk_bytes: int,
    t_min_switch_us: float,
    wire_efficiency: float,
    large_message_min_bytes: Optional[int],
    large_message_wire_efficiency: Optional[float],
    provenance_note: str,
    selector_provenance: str,
    surrogate_topology: Optional[ProtoBridgeTopology],
) -> ProtoBridgeProfile:
    if operation == "all_reduce":
        reduction = "sum"
        bytes_semantics = "per_rank_input"
    elif operation == "all_gather":
        reduction = None
        bytes_semantics = "per_rank_input"
    elif operation in ("all_to_all", "all_gatherv", "reduce_scatterv"):
        reduction = "sum" if operation == "reduce_scatterv" else None
        bytes_semantics = "aggregate_input" if operation == "all_gatherv" else "per_rank_input"
    elif operation == "send_recv":
        reduction = None
        bytes_semantics = "payload"
    else:
        raise ValueError(
            f"unsupported development communication operation: {operation!r}")
    if algorithm == "ring":
        topology = "ring"
    elif algorithm == "tree":
        topology = "tree"
    elif algorithm in ("fc2", "mesh", "pairwise"):
        topology = "fully_connected"
    elif algorithm == "send_recv":
        topology = "point_to_point"
    else:
        raise ValueError(
            f"unsupported development collective algorithm: {algorithm!r}")
    return ProtoBridgeProfile(
        config_sha256=None,
        profile_version="midlayer-protobridge-development-v4",
        provenance=(
            provenance_note
            + "development-only profile from user-confirmed wire/topology/"
            "startup inputs; FullMesh uses one per-peer wire path, while "
            "eta_ring=0.40 and remaining H200-derived mechanism parameters "
            "are placeholders requiring later source-backed update; "
            f"vendor selection is bound to {selector_provenance}"),
        hardware_id=hardware_id,
        source_kind=_DEVELOPMENT_PROFILE_SOURCE_KIND,
        link=link,
        operation=operation,
        algorithm=algorithm,
        topology=topology,
        bytes_semantics=bytes_semantics,
        reduction=reduction,
        credits=64,
        timeline_contention_contract=_TIMELINE_CONTENTION_CONTRACT,
        model_parameters=_development_model_parameters(
            per_link_bytes_per_us=per_link_bytes_per_us,
            num_lanes=num_lanes,
            link_latency_us=link_latency_us,
            small_startup_us=small_startup_us,
            spray_chunk_bytes=spray_chunk_bytes,
            t_min_switch_us=t_min_switch_us,
            wire_efficiency=wire_efficiency,
        ),
        protocol_policy=ProtoBridgeProtocolPolicy(
            64 * 1024,
            4 * 1024 * 1024,
            small_startup_us,
            ll128_startup_us,
            simple_startup_us,
            small_phase_fixed_us,
            ll128_phase_fixed_us,
            simple_phase_fixed_us,
            simple_allreduce_ring_bw_by_participant,
            large_message_min_bytes,
            large_message_wire_efficiency,
        ),
        surrogate_topology=surrogate_topology,
    )


def _profile_from_hardware_inputs(
    hardware: Mapping[str, object],
    operation: str,
    algorithm: str,
) -> ProtoBridgeProfile:
    if ("large_message_min_bytes" in hardware) != (
            "large_message_wire_efficiency" in hardware):
        raise ValueError("large-message hardware inputs must be paired")
    if operation == "all_reduce" and "large_message_min_bytes" in hardware:
        large_message_min_bytes = hardware["large_message_min_bytes"]
        large_message_wire_efficiency = hardware["large_message_wire_efficiency"]
    else:
        large_message_min_bytes = None
        large_message_wire_efficiency = None
    bisection = hardware["bisection_bw_bytes_per_us"]
    if bisection is None:
        topology = None
    else:
        topology = ProtoBridgeTopology(
            float(bisection), float(hardware["hop_count"]))
    return _development_profile(
        hardware_id=str(hardware["hardware_id"]),
        operation=operation,
        algorithm=algorithm,
        link=str(hardware["link"]),
        per_link_bytes_per_us=float(hardware["per_link_bytes_per_us"]),
        num_lanes=int(hardware["num_lanes"]),
        link_latency_us=float(hardware["link_latency_us"]),
        small_startup_us=float(hardware["small_startup_us"]),
        ll128_startup_us=float(hardware["ll128_startup_us"]),
        simple_startup_us=float(hardware["simple_startup_us"]),
        small_phase_fixed_us=float(hardware["small_phase_fixed_us"]),
        ll128_phase_fixed_us=float(hardware["ll128_phase_fixed_us"]),
        simple_phase_fixed_us=float(hardware["simple_phase_fixed_us"]),
        simple_allreduce_ring_bw_by_participant=tuple(
            hardware["simple_allreduce_ring_bw_by_participant"]),
        spray_chunk_bytes=int(hardware["spray_chunk_bytes"]),
        t_min_switch_us=float(hardware["t_min_switch_us"]),
        wire_efficiency=float(hardware["wire_efficiency"]),
        large_message_min_bytes=large_message_min_bytes,
        large_message_wire_efficiency=large_message_wire_efficiency,
        provenance_note=str(hardware["provenance_note"]),
        selector_provenance=(
            f"{hardware['communication_library']} "
            f"{hardware['library_version']} / "
            f"{hardware['selector_topology']} / "
            f"{profile_selector_provenance_version(hardware)}"
        ),
        surrogate_topology=topology,
    )


_REGISTERED_PROFILES: Tuple[ProtoBridgeProfile, ...] = tuple(
    _profile_from_hardware_inputs(hardware, operation, algorithm)
    for hardware in development_protobridge_inputs()
    for operation, algorithms in (
        ("all_reduce", hardware["all_reduce_algorithms"]),
        ("all_gather", hardware["all_gather_algorithms"]),
        ("send_recv", ("send_recv",)),
        *((operation, ("pairwise",)) for operation in ("all_to_all", "all_gatherv", "reduce_scatterv")
          if hardware["link"] != "infiniband"),
    )
    for algorithm in algorithms
)

_A800_PROXY_PROFILES: Tuple[ProtoBridgeProfile, ...] = tuple(
    replace(
        profile,
        config_sha256=None,
        profile_version=profile.profile_version + "-h200-baseline-scaling-v1",
        hardware_id=A800_PROTOBRIDGE_PROXY_BINDING["hardware_id"],
        parameter_hardware_id=A800_PROTOBRIDGE_PROXY_BINDING["parameter_hardware_id"],
        provenance=(A800_PROTOBRIDGE_PROXY_BINDING["provenance_prefix"]
            + " H200 baseline binding=" + json.dumps({name: A800_PROTOBRIDGE_PROXY_BINDING[name]
                for name in ("reference_bandwidth_bytes_s", "reference_signal_latency_ns",
                    "signal_latency_field")}, sort_keys=True, separators=(",", ":"))
            + "; " + profile.provenance),
    )
    for profile in _REGISTERED_PROFILES
    if profile.hardware_id == A800_PROTOBRIDGE_PROXY_BINDING["parameter_hardware_id"]
    and profile.link == A800_PROTOBRIDGE_PROXY_BINDING["link"]
    and profile.algorithm == A800_PROTOBRIDGE_PROXY_BINDING["algorithm"]
    and profile.operation in ("all_reduce", "all_gather")
)
_REGISTERED_PROFILES += _A800_PROXY_PROFILES


def a800_proxy_profile_config_sha256(hardware_id: str, operation: str) -> str:
    """Select an explicit H200 profile using unmodified A800 parameters."""

    target = canonical_hardware_id(hardware_id)
    if target != A800_PROTOBRIDGE_PROXY_BINDING["hardware_id"] or operation not in ("all_reduce", "all_gather"):
        raise NotImplementedError(
            f"unsupported A800 ProtoBridge proxy: {target}/{operation}")
    matches = tuple(profile for profile in _A800_PROXY_PROFILES
                    if profile.hardware_id == target
                    and profile.operation == operation)
    if len(matches) != 1:
        raise RuntimeError("A800 ProtoBridge proxy registry is not unique")
    digest = matches[0].config_sha256
    if digest is None:
        raise AssertionError("registered A800 proxy lacks digest")
    return digest


def resolve_registered_profile(config_sha256: str) -> ProtoBridgeProfile:
    matches = tuple(
        profile
        for profile in _REGISTERED_PROFILES
        if profile.config_sha256 == config_sha256
    )
    if not matches:
        raise NotImplementedError(
            "unsupported ProtoBridge backend config: no registered hardware "
            f"profile exists for SHA256 {config_sha256}")
    if len(matches) != 1:
        raise RuntimeError(
            "ProtoBridge profile registry contains duplicate SHA256 "
            f"{config_sha256}")
    profile = matches[0]
    if profile.source_kind not in (
            _AUTHOR_PROFILE_SOURCE_KIND, _DEVELOPMENT_PROFILE_SOURCE_KIND):
        raise RuntimeError(
            "ProtoBridge registry contains a non-runnable profile")
    return profile


def development_profile_config_sha256(
    hardware_id: str,
    operation: str,
    algorithm: Optional[str] = None,
    link: Optional[str] = None,
) -> str:
    """Return the unique development profile digest for one contract."""

    normalized_hardware_id = canonical_hardware_id(hardware_id)
    if operation not in ("all_reduce", "all_gather", "send_recv", "all_to_all", "all_gatherv", "reduce_scatterv"):
        raise ValueError(
            f"unsupported development communication operation: {operation!r}")
    if link is None:
        normalized_link = None
    elif isinstance(link, str) and link.strip():
        normalized_link = link.strip().lower()
    else:
        raise ValueError(
            "development ProtoBridge link must be non-empty or null")
    candidates = tuple(
        profile for profile in _REGISTERED_PROFILES
        if profile.hardware_id == normalized_hardware_id
        and profile.parameter_hardware_id == profile.hardware_id
        and profile.operation == operation
        and profile.source_kind == _DEVELOPMENT_PROFILE_SOURCE_KIND
        and (normalized_link is None or profile.link == normalized_link)
    )
    if not candidates:
        raise NotImplementedError(
            "no development ProtoBridge profile for "
            f"{normalized_hardware_id}/{operation}/link={normalized_link}")
    if algorithm is None:
        candidate_algorithms = {profile.algorithm for profile in candidates}
        if len(candidate_algorithms) == 1:
            normalized_algorithm = next(iter(candidate_algorithms))
        else:
            hardware = development_protobridge_inputs_for(
                normalized_hardware_id, link=normalized_link)
            if operation == "all_reduce":
                default_algorithm = hardware["default_all_reduce_algorithm"]
            elif operation == "all_gather":
                default_algorithm = hardware["default_all_gather_algorithm"]
            else:
                default_algorithm = "send_recv"
            normalized_algorithm = str(default_algorithm)
    elif isinstance(algorithm, str) and algorithm.strip():
        normalized_algorithm = algorithm.strip().lower()
    else:
        raise ValueError(
            "development ProtoBridge algorithm must be non-empty or null")
    matches = tuple(
        profile for profile in candidates
        if profile.algorithm == normalized_algorithm
    )
    if len(matches) != 1:
        raise NotImplementedError(
            "no unique development ProtoBridge profile for "
            f"{normalized_hardware_id}/{operation}/{normalized_algorithm}/"
            f"link={normalized_link}")
    digest = matches[0].config_sha256
    if digest is None:
        raise AssertionError("registered ProtoBridge profile lacks digest")
    return digest


def is_development_profile_sha256(config_sha256: str) -> bool:
    return any(
        profile.config_sha256 == config_sha256
        and profile.source_kind == _DEVELOPMENT_PROFILE_SOURCE_KIND
        for profile in _REGISTERED_PROFILES
    )


def _selected_vendor_protocol(
    transfer,
    profile: ProtoBridgeProfile,
) -> str:
    # DP control and DCP attention use a declared ring outside the observed
    # BF16 tensor selector. Use the registered protocol size thresholds.
    if (profile.source_kind == _SYNTHETIC_PROFILE_SOURCE_KIND
            or transfer.implementation == NCCL_NVLINK_RING or transfer.collective_node_ids
            or transfer.operation not in ("all_reduce", "all_gather")):
        protocol, _startup_us = profile.protocol_policy.select(transfer.bytes)
        return protocol
    hardware = development_protobridge_inputs_for(
        profile.parameter_hardware_id, link=profile.link)
    if transfer.operation == "all_reduce":
        in_place = True
    elif transfer.operation == "all_gather":
        in_place = False
    else:
        raise AssertionError("validated collective operation disappeared")
    selection = select_collective_launch(
        profile.parameter_hardware_id,
        communication_library=str(hardware["communication_library"]),
        library_version=str(hardware["library_version"]),
        operation=transfer.operation,
        message_bytes=transfer.bytes,
        participant_count=len(transfer.participants),
        dtype="bfloat16",
        reduction=transfer.reduction,
        in_place=in_place,
        topology=str(hardware["selector_topology"]),
    )
    if selection.rule_version != hardware["selector_rule_version"]:
        raise RuntimeError(
            "ProtoBridge profile selector provenance changed: "
            f"expected={hardware['selector_rule_version']!r}, "
            f"selected={selection.rule_version!r}")
    if selection.vendor_algorithm != profile.algorithm:
        raise NotImplementedError(
            "ProtoBridge profile does not match the selected vendor "
            f"algorithm: selected={selection.vendor_algorithm!r}, "
            f"profile={profile.algorithm!r}")
    if selection.protocol_status == "selected":
        if selection.vendor_protocol is None:
            raise AssertionError("selected vendor protocol disappeared")
        return selection.vendor_protocol
    if selection.protocol_status == "unobservable":
        protocol, _startup_us = profile.protocol_policy.select(transfer.bytes)
        return protocol
    if selection.protocol_status == "unresolved":
        raise NotImplementedError(
            "ProtoBridge cannot choose startup for an unresolved vendor "
            f"protocol at message_bytes={transfer.bytes}")
    raise AssertionError("validated vendor protocol status disappeared")


def proxy_hardware_parameter_scales(profile: ProtoBridgeProfile, hardware) -> dict:
    """Scale adopted target parameters relative to the fixed target baseline.

    Source hardware is provenance only, never the scale denominator. Signal
    latency scales per-phase service; software/protocol startup stays fixed.
    """
    binding = A800_PROTOBRIDGE_PROXY_BINDING
    if (profile.hardware_id != binding["hardware_id"]
            or profile.parameter_hardware_id != binding["parameter_hardware_id"]
            or profile.link != binding["link"]
            or hardware.hardware_id != profile.hardware_id):
        raise ValueError("unsupported hardware/profile proxy scaling binding")
    reference_bandwidth = float(binding["reference_bandwidth_bytes_s"])
    reference_latency_ns = float(binding["reference_signal_latency_ns"])
    bandwidth = hardware.analytical_link_bandwidth_bytes_s(profile.link)
    configured_latency = hardware.protobridge_signal_latency_ns(binding["signal_latency_field"])
    # Null is an explicitly declared proxy assumption, not observed H200 latency.
    latency_ns = reference_latency_ns if configured_latency is None else configured_latency
    for name, value, positive in (("bandwidth", bandwidth, True),
            ("signal latency", latency_ns, False)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0 or positive and value == 0):
            raise ValueError(f"proxy {name} must be finite and physically valid")
    if reference_bandwidth <= 0 or reference_latency_ns <= 0:
        raise ValueError("proxy H200 baseline references must be positive")
    return {"bandwidth_scale": bandwidth / reference_bandwidth,
        "phase_latency_scale": latency_ns / reference_latency_ns,
        "reference_bandwidth_bytes_s": reference_bandwidth,
        "target_bandwidth_bytes_s": bandwidth,
        "reference_signal_latency_ns": reference_latency_ns,
        "target_signal_latency_ns": latency_ns,
        "signal_latency_source": "target_proxy_baseline_assumption" if configured_latency is None else "hardware_config",
        "startup_scaling": "unchanged_adopted_software_protocol_startup",
        "scaling_origin": "target_hardware_baseline_not_source_hardware",
        "scope": "per-phase sensitivity approximation, not independently measured target propagation"}


def _validated_transfer_contract(
    kernel: KernelSpec,
    hardware,
    profile: ProtoBridgeProfile,
):
    if not isinstance(kernel, KernelSpec):
        raise TypeError(
            "ProtoBridge adapter requires a canonical KernelSpec")
    if kernel.kind is not KernelType.COMMUNICATION:
        raise ValueError(
            "ProtoBridge adapter accepts only COMMUNICATION kernels")
    transfer = kernel.transfer
    if transfer is None:
        raise ValueError(
            "ProtoBridge COMMUNICATION kernel lacks transfer configuration")
    if transfer.backend != "protobridge_surrogate":
        raise ValueError(
            "ProtoBridge adapter requires backend='protobridge_surrogate'")
    if transfer.backend_config_sha256 != profile.config_sha256:
        raise ValueError(
            "ProtoBridge transfer backend_config_sha256 does not match the "
            "resolved profile")
    hardware_id = canonical_hardware_id(hardware.hardware_id)
    if kernel.hardware_id != hardware_id:
        raise ValueError(
            "ProtoBridge KernelSpec hardware_id does not match HWSpec")
    if profile.hardware_id != hardware_id:
        raise NotImplementedError(
            "unsupported ProtoBridge hardware/profile pairing: "
            f"profile={profile.hardware_id}, requested={hardware_id}")
    transfer.validate_scale_up(hardware)
    if transfer.collective_node_ids:
        if profile.link != hardware.intra_node_rank_link(hardware_id):
            raise NotImplementedError("multi-host collective requires its local fabric profile")
        development_profile_config_sha256(hardware_id, "send_recv", link="infiniband")
    elif transfer.link != profile.link:
        raise NotImplementedError(
            "unsupported ProtoBridge hardware/link pairing: "
            f"profile={profile.link}, requested={transfer.link}")
    transfer_contract = (
        transfer.operation,
        transfer.algorithm,
        transfer.topology,
        transfer.bytes_semantics,
        transfer.reduction,
    )
    profile_contract = profile.operation_contract
    if transfer_contract != profile_contract:
        raise NotImplementedError(
            "unsupported ProtoBridge operation contract: "
            f"transfer={transfer_contract!r}, profile={profile_contract!r}")


def validate_protobridge_selection(kernel, hardware, profile):
    """Check the declared collective and resolve the protocol without invoking the cost model."""
    _validated_transfer_contract(kernel, hardware, profile)
    _selected_vendor_protocol(kernel.transfer, profile)


def _link_rate_gbps(bytes_per_us: float, lanes: int) -> int:
    """ProtoBridge serializes each lane at an integer decimal Gbit/s."""
    rate = round(8 * bytes_per_us / (1000 * lanes))
    if rate < 1:
        raise ValueError("ProtoBridge per-lane rate rounds to zero Gbit/s")
    return rate


def _fabric_options(
    profile: ProtoBridgeProfile,
    algorithm: str,
    protocol: str,
    parameters: Mapping[str, float | int],
    bandwidth_scale: float,
) -> dict:
    topology = profile.surrogate_topology
    hops = 1 if topology is None else topology.hop_count
    if hops not in (1, 2):
        raise NotImplementedError(
            f"ProtoBridge profile requires an unsupported {hops}-hop path")
    latency_ns = round(parameters["link_latency_us"] * 1000)
    if algorithm == "tree":
        rate = parameters["tree_bw_per_level_bytes_per_us"]
    elif algorithm == "ring" or (algorithm == "p2p" and profile.link == "nvlink"):
        rate = parameters["ring_bw_bytes_per_us"]
    else:
        # A dedicated path to a peer, or one NIC at each remote endpoint.
        rate = parameters["fullmesh_bw_bytes_per_us"]
    if topology is not None:
        rate = min(rate, topology.bisection_bw_bytes_per_us)
    rate *= bandwidth_scale

    if profile.link == "infiniband":
        if algorithm != "p2p":
            raise NotImplementedError("The scale-out profile only defines Send/Recv")
        # The registered scale-out projection uses a single RoCEv2 rail.
        return dict(
            numNodes=2,
            gpusPerNode=1,
            interNodeTopology="fullmesh" if hops == 1 else "tor",
            interNodeFabricType="RoCE",
            protocolModel="ns3::RoceProtocolModel",
            interNodeBandwidth=_link_rate_gbps(rate, 1),
            interNodeLatency=latency_ns,
            soRoceWireEfficiency=parameters["wire_efficiency"],
        )

    nvlink = profile.link == "nvlink"
    lanes = parameters["num_lanes"] if nvlink and algorithm in ("ring", "p2p") else 1
    # A ring step already includes the profile's complete phase latency.
    # Peer paths in a mesh have a separate bottleneck for each destination.
    local = "ring" if nvlink and algorithm == "ring" else "fullmesh"
    return dict(
        topology="switched" if hops == 2 else local,
        numLanes=lanes,
        linksPerGpu=lanes,
        bandwidth=_link_rate_gbps(rate, lanes),
        latency=latency_ns,
        fabricType="NVLink" if nvlink else "MetaXLink",
        # The upstream non-NCCL format is SIMPLE, including the HCCS proxy.
        protocolModel="ns3::NcclProtocolModel" if nvlink else "ns3::McclProtocolModel",
        forceProtocol={"ll": 1, "ll128": 2, "simple": 3}[protocol] if nvlink else 0,
        protocolWireEfficiency=parameters["wire_efficiency"],
    )


@lru_cache(maxsize=256, typed=True)
def _configured_surrogate(**options):
    """Reuse validation of identical simulator flags, never a prediction."""
    return Surrogate(**options)


def _schedule_latency_ns(
    profile: ProtoBridgeProfile,
    protocol: str,
    message_bytes: int,
    participants: int,
    *,
    bandwidth_scale: float = 1.0,
    phase_latency_scale: float = 1.0,
    node_ids=(),
    line_bytes_s=None,
    port_bandwidth_bytes_s=None,
    port_latency_ns=None,
    scale_up=None,
) -> float:
    """Price a validated call or a forced-protocol mechanism microbenchmark."""
    upstream_collective, upstream_algorithm = (
        _UPSTREAM_OPERATION_CONTRACTS[profile.operation_contract])
    # Only AllGather describes one input shard here and a complete tensor
    # upstream. Vendor protocol selection already used the original size.
    data_bytes = (message_bytes * participants
                  if profile.operation == "all_gather" else message_bytes)
    model_parameters = dict(profile.model_parameters)
    policy = profile.protocol_policy
    if (policy.large_message_min_bytes is not None
            and profile.operation == "all_reduce" and participants == 2
            and message_bytes >= policy.large_message_min_bytes):
        model_parameters["wire_efficiency"] = policy.large_message_wire_efficiency
    model_parameters["link_latency_us"] = (
        policy.phase_fixed_for_protocol(protocol) * phase_latency_scale)
    model_parameters["ring_bw_bytes_per_us"] = policy.ring_bandwidth_for(
        protocol, profile.operation, participants, model_parameters["ring_bw_bytes_per_us"])
    startup_ns = round(policy.startup_for_protocol(protocol) * 1000)
    # P2P stages only price transport. Collective schedules include a launch,
    # with zero startupDelay delegating to the protocol's startup table.
    launch_ns = 0 if upstream_collective == "p2p" else startup_ns
    fabric = _fabric_options(profile, upstream_algorithm, protocol, model_parameters, bandwidth_scale)
    if scale_up is not None:
        if scale_up.link != profile.link:
            raise ValueError("scale_up and ProtoBridge profile links disagree")
        fabric["bandwidth"] = _link_rate_gbps(scale_up.bandwidth_bytes_s / 1e6, fabric["numLanes"])
        if scale_up.latency_ns is not None:
            fabric["latency"] = round(scale_up.latency_ns)
    if node_ids:
        nodes = len(set(node_ids))
        remote = resolve_registered_profile(development_profile_config_sha256(
            profile.hardware_id, "send_recv", link="infiniband"))
        fabric.update(_fabric_options(remote, "p2p", "simple", remote.model_parameters, 1.0))
        fabric.update(numNodes=nodes, gpusPerNode=participants // nodes, interNodeTopology="tor",
            intraNodeAlgorithm=upstream_algorithm, protocolModel="ns3::NcclProtocolModel",
            interNodeStartup=round(remote.protocol_policy.simple_startup_us * 1000))
        upstream_algorithm = "hierarchical"
    if port_bandwidth_bytes_s is not None:
        # The placement supplies the physical line. Keep protocol, startup
        # and switch costs with the registered P2P profile.
        if not node_ids and (profile.link != "infiniband" or upstream_collective != "p2p"):
            raise ValueError("explicit scale_out ports require an inter-node profile")
        fabric["interNodeBandwidth"] = _link_rate_gbps(port_bandwidth_bytes_s / 1e6, 1)
        if port_latency_ns is not None:
            fabric["interNodeLatency"] = round(port_latency_ns)
    if line_bytes_s is not None:
        fabric["interNodeBandwidth"] = min(fabric["interNodeBandwidth"], _link_rate_gbps(line_bytes_s / 1e6, 1))
    surrogate = _configured_surrogate(
        collective=upstream_collective,
        algorithm=upstream_algorithm,
        dataSize=data_bytes,
        numGpus=participants,
        startupLL=launch_ns,
        startupLL128=launch_ns,
        startupSIMPLE=launch_ns,
        switchCutThroughDelay=round(model_parameters["t_min_switch_us"] * 1000),
        sprayChunkSize=model_parameters["spray_chunk_bytes"],
        bulkChunkSize=model_parameters["bulk_chunk_bytes"],
        vcCredits=profile.credits,
        # The execution timeline owns contention across separate calls.
        competing_bw=0.0,
        ber=0.0,
        fecEnabled=0,
        llrEnabled=0,
        **fabric,
    )
    latency_ns = surrogate.estimate().total_ns
    if (isinstance(latency_ns, bool)
            or not isinstance(latency_ns, (int, float))
            or not math.isfinite(latency_ns)
            or latency_ns < 0):
        raise ValueError(
            "ProtoBridge surrogate returned a non-finite or negative latency")
    if upstream_collective == "p2p":
        latency_ns += startup_ns
    return float(latency_ns)


def _pairwise_remote_latency_ns(transfer, hardware, line_bytes_s):
    """Rotate peers using the registered P2P schedules on each actual link."""
    nodes = transfer.collective_node_ids
    size = len(nodes)
    parts = transfer.partition_bytes
    if transfer.operation == "all_to_all":
        parts = (transfer.bytes // size,) * size
    local = resolve_registered_profile(development_profile_config_sha256(
        hardware.hardware_id, "send_recv", link=hardware.intra_node_rank_link(hardware.hardware_id)))
    remote = resolve_registered_profile(development_profile_config_sha256(
        hardware.hardware_id, "send_recv", link="infiniband"))
    # Identical messages on identical fabrics within this call have the same
    # service. No schedule duration is retained for another call or step.
    services = {}
    duration = 0.0
    for step in range(1, size):
        longest = 0.0
        for src in range(size):
            dst = (src + step) % size
            amount = parts[dst if transfer.operation == "reduce_scatterv" else src]
            if not amount:
                continue
            crosses = nodes[src] != nodes[dst]
            key = crosses, amount
            if key not in services:
                profile = remote if crosses else local
                protocol, _ = profile.protocol_policy.select(amount)
                services[key] = _schedule_latency_ns(profile, protocol, amount, 2,
                    line_bytes_s=line_bytes_s if crosses else None, scale_up=None if crosses else transfer.scale_up,
                    port_bandwidth_bytes_s=transfer.port_bandwidth_bytes_s if crosses else None,
                    port_latency_ns=transfer.port_latency_ns if crosses else None)
            longest = max(longest, services[key])
        duration += longest
    return duration


def _predict_with_profile(kernel: KernelSpec, hardware, profile: ProtoBridgeProfile) -> KernelCost:
    _validated_transfer_contract(kernel, hardware, profile)
    transfer = kernel.transfer
    from astermind.engine.compute.uni3sim.src.kernel.memory_communication import has_communication_source
    if has_communication_source(kernel):
        from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import communication_prediction_work
        payload, participants, operation = communication_prediction_work(kernel, hardware)
        if operation != transfer.operation or participants != len(transfer.participants):
            raise ValueError("ProtoBridge source collective contract does not match its call")
        transfer = replace(transfer, bytes=payload)
    ports = [rate for key, rate in transfer.io_resources if key.startswith(("io:nic:", "io:node:"))]
    if transfer.collective_node_ids and len(set(ports)) > 1:
        raise NotImplementedError("ProtoBridge cross-node collectives require equal NIC line rates")
    if transfer.collective_node_ids and transfer.algorithm == "pairwise":
        return prediction_from_ns(_pairwise_remote_latency_ns(
            transfer, hardware, min(ports) if ports else None), "communication")
    if transfer.partition_bytes:
        # The declared pairwise algorithm rotates the destination by one
        # each round. AllGatherV sends the source shard, ReduceScatterV the
        # destination shard. Every nonzero partition occurs exactly once
        # per round in either direction, on disjoint full-duplex ports.
        # This is the network exchange only, with no local reduction price.
        per_round_ns = max((_schedule_latency_ns(profile, profile.protocol_policy.select(size)[0],
            size, 2, scale_up=transfer.scale_up) for size in set(transfer.partition_bytes) if size), default=0)
        return prediction_from_ns((len(transfer.participants) - 1) * per_round_ns, "communication")
    protocol = _selected_vendor_protocol(transfer, profile)
    phase_latency_scale = 1.0
    bandwidth_scale = 1.0
    if profile.parameter_hardware_id != profile.hardware_id:
        scales = proxy_hardware_parameter_scales(profile, hardware)
        bandwidth_scale = scales["bandwidth_scale"]
        phase_latency_scale = scales["phase_latency_scale"]
    elif (hardware.protobridge_native_sensitivity_bandwidth_scaling(profile.link)
            and hardware.sensitivity_parameter == "nvlink_bandwidth"):
        reference = hardware.sensitivity_baseline.analytical_link_bandwidth_bytes_s(profile.link)
        bandwidth_scale = hardware.analytical_link_bandwidth_bytes_s(profile.link) / reference
    latency_ns = _schedule_latency_ns(
        profile, protocol, transfer.bytes, len(transfer.participants),
        bandwidth_scale=bandwidth_scale, phase_latency_scale=phase_latency_scale,
        node_ids=transfer.collective_node_ids, line_bytes_s=min(ports) if ports else None,
        port_bandwidth_bytes_s=transfer.port_bandwidth_bytes_s, port_latency_ns=transfer.port_latency_ns,
        scale_up=transfer.scale_up)
    return prediction_from_ns(latency_ns, "communication")


def predict_protobridge(
    kernel: KernelSpec,
    hardware,
) -> KernelCost:
    """Predict with an explicitly registered profile or fail loud."""

    transfer = kernel.transfer
    if transfer is None or transfer.backend_config_sha256 is None:
        raise ValueError(
            "ProtoBridge production prediction requires backend config SHA256")
    profile = resolve_registered_profile(transfer.backend_config_sha256)
    return _predict_with_profile(kernel, hardware, profile)


def predict_synthetic_for_testing(
    kernel: KernelSpec,
    hardware,
    profile: ProtoBridgeProfile,
) -> KernelCost:
    """Exercise interface mapping with an explicitly non-production profile."""

    if profile.source_kind != _SYNTHETIC_PROFILE_SOURCE_KIND:
        raise ValueError(
            "synthetic ProtoBridge test entry requires synthetic_test_only")
    return _predict_with_profile(kernel, hardware, profile)
