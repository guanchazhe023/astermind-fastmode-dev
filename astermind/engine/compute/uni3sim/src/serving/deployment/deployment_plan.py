"""Normalized deployment plan with one ParallelPlan per pool."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import cached_property
import hashlib
import json
import math
from types import MappingProxyType
from typing import Mapping, Tuple

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import ScaleUpNetwork
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import ParallelPlan, build_parallel_plan
from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan
from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates
from astermind.engine.compute.uni3sim.src.serving.parallelism.sharding import ShardingRule
from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import kv_head_interval

from .deployment_config import (
    CollectiveConfig, SourceCollective, SourcePipeline,
    DeploymentConfig,
    PipelineP2PConfig,
    RouterConfig,
    ScaleOutNetwork,
    normalize_worker_node_ids,
)


@dataclass(frozen=True)
class WorkerPool:
    name: str
    role: str
    hardware_id: str
    ranks: Tuple[int, ...]
    parallel_plan: ParallelPlan
    kv_cache: object = None
    collectives: Tuple[CollectiveConfig | SourceCollective, ...] = ()
    pipeline_p2p: Tuple[PipelineP2PConfig | SourcePipeline, ...] = ()
    kv_transfer_layout: str | None = None
    node_ids: Tuple[str, ...] = ()
    sharding: Tuple[ShardingRule, ...] = ()
    # Subgroups can project the pool onto a subset or permutation of ranks.
    # Preserve physical identities even when local logical ranks are renumbered.
    nic_placement: Tuple[Tuple[int, str], ...] = ()
    scale_out: ScaleOutNetwork | None = None
    # replace(pool, ranks=...) is used by logical subgroups. Keep the
    # physical rank order for the inherited network, including permutations.
    scale_out_ranks: Tuple[int, ...] = ()

    @cached_property
    def source(self):
        """Keep rank/layout receipts while dropping all communication pricing."""
        return replace(self, collectives=tuple(
            SourceCollective(c.operation, c.link, c.resource_id) for c in self.collectives),
            pipeline_p2p=tuple(SourcePipeline(c.source_stage, c.destination_stage, c.link,
                c.resource_id, c.infiniband_endpoint_path) for c in self.pipeline_p2p))

    def matches_source(self, pool):
        return self is pool or self.source is pool or self.source == pool

    def nic_ids_for_ranks(self, ranks):
        if not self.nic_placement:
            return ()
        by_rank = dict(self.nic_placement)
        if any(rank not in by_rank or rank not in self.ranks for rank in ranks):
            raise ValueError("RoCE NIC placement must cover the physical collective participants")
        return tuple(by_rank[rank] for rank in ranks)

    def network_binding(self, participants, *, destination=None):
        """Project the installed ports onto the ordered physical participants."""
        network = self.scale_out
        if network is None:
            return {}
        owners = (self,) * len(participants) if destination is None else (self, destination)
        if destination is not None:
            peer = destination.scale_out
            if peer is None or (peer.link, peer.bandwidth_bytes_s, peer.latency_ns) != (
                    network.link, network.bandwidth_bytes_s, network.latency_ns):
                raise ValueError("scale_out endpoints require the same installed network")
        nodes = tuple(pool.node_id_for_physical_rank(rank)
                      for pool, rank in zip(owners, participants, strict=True))
        if len(set(nodes)) == 1:
            return {}
        return dict(participant_nic_ids=tuple(pool.scale_out_port(rank)
                    for pool, rank in zip(owners, participants, strict=True)),
                    port_bandwidth_bytes_s=network.bandwidth_bytes_s, port_latency_ns=network.latency_ns)

    def scale_out_port(self, rank):
        if self.scale_out is None:
            raise ValueError(f"{self.name}: missing scale_out for physical rank {rank}")
        return self.scale_out.rank_nic_ids[self.logical_rank_for_physical_rank(rank)]

    def __post_init__(self) -> None:
        if self.scale_out is not None:
            previous = self.scale_out_ranks or self.ranks
            if previous != self.ranks:
                ports = dict(zip(previous, self.scale_out.rank_nic_ids, strict=True))
                if any(rank not in ports for rank in self.ranks):
                    raise ValueError("subgroup includes an unplaced scale_out rank")
                object.__setattr__(self, "scale_out", replace(
                    self.scale_out, rank_nic_ids=tuple(ports[r] for r in self.ranks)))
                if len(self.node_ids) == len(previous) and len(self.ranks) != len(previous):
                    nodes = dict(zip(previous, self.node_ids, strict=True))
                    object.__setattr__(self, "node_ids", tuple(nodes[r] for r in self.ranks))
            object.__setattr__(self, "scale_out_ranks", self.ranks)
        object.__setattr__(self, "node_ids", normalize_worker_node_ids(self.node_ids, len(self.ranks)))
        if self.nic_placement:
            if len(dict(self.nic_placement)) != len(self.nic_placement):
                raise ValueError("duplicate physical rank in RoCE NIC placement")
            nics = self.nic_ids_for_ranks(self.ranks)
            object.__setattr__(self, "nic_placement", tuple(zip(self.ranks, nics, strict=True)))
        if self.kv_transfer_layout not in (None, "BLHNC", "BLNHC", "LBHNC"):
            raise ValueError("unknown declared KV transfer layout")
        pipeline_size = self.parallel_plan.config.pipeline_parallel_size
        for config in self.pipeline_p2p:
            if config.destination_stage >= pipeline_size:
                raise ValueError(
                    "pipeline P2P stage pair is outside the configured "
                    f"pipeline: {(config.source_stage, config.destination_stage)!r} "
                    f"vs PP={pipeline_size}")

    def request_ranks(self, data_rank: int) -> Tuple[int, ...]:
        """Participants for one Scheduler queue, including replicated EP lanes."""
        config = self.parallel_plan.config
        if type(data_rank) is not int or not 0 <= data_rank < config.data_parallel_size:
            raise ValueError(f"{self.name}: invalid request data rank {data_rank!r}")
        width = config.worker_count // config.data_parallel_size
        return self.ranks[width * data_rank:width * (data_rank + 1)]

    def physical_rank_for_logical_rank(self, logical_rank: int) -> int:
        """Resolve one plan-local rank through the pool's ordered placement."""

        if isinstance(logical_rank, bool) or not isinstance(logical_rank, int):
            raise TypeError("logical rank must be an integer")
        world_size = self.parallel_plan.rank_groups.world_size
        if not 0 <= logical_rank < world_size:
            raise ValueError(
                f"logical rank {logical_rank} is outside world size "
                f"{world_size}")
        if len(self.ranks) != world_size:
            raise RuntimeError(
                f"pool {self.name!r} placement has {len(self.ranks)} physical "
                f"ranks for logical world size {world_size}")
        return self.ranks[logical_rank]

    def logical_rank_for_physical_rank(self, physical_rank: int) -> int:
        if isinstance(physical_rank, bool) or not isinstance(physical_rank, int):
            raise TypeError("physical rank must be an integer")
        if physical_rank not in self.ranks:
            raise ValueError(
                f"physical rank {physical_rank} is not assigned to pool "
                f"{self.name!r}")
        return self.ranks.index(physical_rank)

    def node_id_for_physical_rank(self, physical_rank: int) -> str:
        if not self.node_ids:
            raise ValueError("physical node placement is unknown; explicit node_ids required")
        return self.node_ids[self.logical_rank_for_physical_rank(physical_rank)]

    def physical_ranks_for_pipeline_stage(
        self,
        stage_index: int,
    ) -> Tuple[int, ...]:
        """Resolve all logical ranks at one PP stage to physical ranks."""

        return tuple(
            self.physical_rank_for_logical_rank(logical_rank)
            for logical_rank in (
                self.parallel_plan.logical_ranks_for_pipeline_stage(
                    stage_index)
            )
        )

    def physical_rank_group(
        self,
        dimension: str,
        logical_rank: int,
    ) -> Tuple[int, ...]:
        """Resolve one ordered logical parallel group to physical ranks."""

        logical_group = self.parallel_plan.rank_groups.for_rank(
            dimension, logical_rank)
        return tuple(
            self.physical_rank_for_logical_rank(group_rank)
            for group_rank in logical_group
        )

    def collective_for(self, operation: str, *, participants=None) -> CollectiveConfig | SourceCollective:
        """Resolve the physical fabric of a particular collective group."""
        if not isinstance(operation, str) or not operation.strip():
            raise TypeError("collective operation must be a non-empty string")
        normalized = operation.strip().lower()
        matches = tuple(
            collective for collective in self.collectives
            if collective.operation == normalized
        )
        if len(matches) != 1:
            raise ValueError(
                f"pool {self.name!r} requires exactly one {normalized!r} "
                f"collective config, found {len(matches)}")
        config = matches[0]
        if participants is None:
            return config
        if (not isinstance(participants, tuple) or len(participants) < 2
                or len(set(participants)) != len(participants)
                or any(type(rank) is not int or rank not in self.ranks for rank in participants)):
            raise ValueError(f"{self.name}: invalid collective participants")
        nodes = (tuple(dict.fromkeys(self.node_id_for_physical_rank(r) for r in participants))
                 if self.node_ids else ())
        if self.nic_placement and not (self.scale_out and len(nodes) > 1):
            from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import validate_roce_paths
            validate_roce_paths(config.operation, self.nic_ids_for_ranks(participants))
        if not self.node_ids or len(set(self.node_ids)) == 1:
            return config
        if len(nodes) == 1:
            return replace(config, resource_id=f"{config.resource_id}:{nodes[0]}")
        if self.scale_out is not None:
            link = self.scale_out.link
            if isinstance(config, CollectiveConfig) and config.backend == "protobridge_surrogate":
                from .resources import protobridge_p2p_profile
                protobridge_p2p_profile(self.hardware_id, link)
            return replace(config, link=link, resource_id=f"{link}:{self.name}:collective-fabric")
        if isinstance(config, CollectiveConfig) and config.backend == "protobridge_surrogate":
            from .resources import protobridge_p2p_profile
            if config.operation not in ("all_reduce", "all_gather", "all_gatherv", "reduce_scatterv", "all_to_all"):
                raise NotImplementedError(f"{self.name}: no inter-node profile for {config.operation}")
            protobridge_p2p_profile(self.hardware_id, "infiniband")
        if config.link in ("infiniband", "roce"):
            return config
        link = HWSpec.configured_rank_link(self.hardware_id, intra_node=False)
        return replace(config, link=link, resource_id=f"{link}:{self.name}:collective-fabric")

    def pipeline_p2p_for(
        self,
        source_stage: int,
        destination_stage: int,
        *, source_rank: int | None = None,
    ) -> PipelineP2PConfig | SourcePipeline:
        for field_name, value in (
                ("source_stage", source_stage),
                ("destination_stage", destination_stage)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"pipeline P2P {field_name} must be an integer")
        matches = tuple(
            config for config in self.pipeline_p2p
            if config.source_stage == source_stage
            and config.destination_stage == destination_stage
        )
        if len(matches) != 1:
            raise ValueError(
                f"pool {self.name!r} requires exactly one pipeline P2P "
                f"config for {(source_stage, destination_stage)!r}, found "
                f"{len(matches)}")
        config = matches[0]
        if source_rank is None:
            return config
        logical = self.logical_rank_for_physical_rank(source_rank)
        pipeline = self.physical_rank_group("pipeline", logical)
        if source_rank != pipeline[source_stage]:
            raise ValueError(f"{self.name}: pipeline sender does not belong to stage {source_stage}")
        if not self.node_ids:
            return config
        destination = pipeline[destination_stage]
        src = self.node_id_for_physical_rank(source_rank)
        dst = self.node_id_for_physical_rank(destination)
        if src == dst:
            if len(set(self.node_ids)) == 1 and config.link != "infiniband" and self.scale_out is None:
                return config
            link = HWSpec.configured_rank_link(self.hardware_id, intra_node=True,
                participant_nic_ids=self.nic_ids_for_ranks((source_rank, destination)))
            resource = f"{link}:{src}"
        else:
            link = (self.scale_out.link if self.scale_out is not None else
                    HWSpec.configured_rank_link(self.hardware_id, intra_node=False,
                        participant_nic_ids=self.nic_ids_for_ranks((source_rank, destination))))
            resource = f"{link}:{src}-to-{dst}"
        if isinstance(config, SourcePipeline):
            return replace(config, link=link, resource_id=resource,
                infiniband_endpoint_path=config.infiniband_endpoint_path if src != dst else "link_only")
        digest = config.backend_config_sha256
        if config.backend == "protobridge_surrogate" and link != config.link:
            from .resources import protobridge_p2p_profile
            _, digest = protobridge_p2p_profile(self.hardware_id, link)
        return replace(config, link=link, resource_id=resource, backend_config_sha256=digest,
            infiniband_endpoint_path=config.infiniband_endpoint_path if src != dst else "link_only")


@dataclass(frozen=True)
class PDKVTransferRankPair:
    """One physical P-to-D edge and its head/layer interval ownership."""

    source_logical_rank: int
    destination_logical_rank: int
    source_rank: int
    destination_rank: int
    kv_head_start: int
    kv_head_end: int
    layer_start: int
    layer_end: int


def pd_kv_transfer_rank_pairs(
    source: WorkerPool,
    destination: WorkerPool,
    num_key_value_heads: int,
    *, source_data_parallel_rank: int | None = None, destination_data_parallel_rank: int | None = None,
    attention_layout: str | None = None,
    kv_transport_scope: str = "shared_fabric",
) -> Tuple[PDKVTransferRankPair, ...]:
    """Intersect cache ownership, selecting each physical source copy once.

    Ordinary GQA shards cache heads over TP. MLA/DSA and the exact V4-Flash
    target cache instead replicate one complete cache inventory on every
    TP/PCP rank, independently of their query-head or expert partitions.
    PCP's post-gather cache is complete.
    """

    if not isinstance(source, WorkerPool) or not isinstance(
            destination, WorkerPool):
        raise TypeError("PD KV rank mapping requires WorkerPool endpoints")
    source_parallelism = source.parallel_plan.config
    destination_parallelism = destination.parallel_plan.config
    if attention_layout is None:
        if any(c.context_parallel_size > 1 for c in (source_parallelism, destination_parallelism)):
            raise NotImplementedError("legacy PCP cache ownership is defined only for MLA, "
                                      "declare attention_layout for a post-gather GQA cache")
        attention_layout = "standard_gqa"
    replicated_layouts = ("mla", "dsa_mla", "dsv4_sparse_mla")
    if attention_layout not in ("standard_gqa",) + replicated_layouts:
        raise ValueError("PD KV rank mapping requires an explicit supported attention layout")
    if source.parallel_plan.num_layers != destination.parallel_plan.num_layers:
        raise ValueError("PD endpoints must describe the same decoder layers")
    for endpoint, parallelism in (
            (source, source_parallelism),
            (destination, destination_parallelism)):
        if len(endpoint.ranks) != parallelism.worker_count:
            raise RuntimeError(
                f"PD KV transfer endpoint {endpoint.name!r} placement "
                "disagrees with its parallel plan")
    if attention_layout == "dsv4_sparse_mla":
        if (source_parallelism.tensor_parallel_size != 8
                or destination_parallelism.tensor_parallel_size != 8
                or any(parallelism.pipeline_parallel_size != 1
                       or parallelism.context_parallel_size != 1
                       for parallelism in (
                           source_parallelism, destination_parallelism))):
            raise NotImplementedError(
                "DeepSeek-V4-Flash PD cache transfer requires equal TP8 "
                "PP1/CP1 complete cache replicas")
    if isinstance(num_key_value_heads, bool) or not isinstance(num_key_value_heads, int):
        raise TypeError("PD KV transfer num_key_value_heads must be an integer")
    if num_key_value_heads < 1:
        raise ValueError("PD KV transfer num_key_value_heads must be positive")

    selected = []
    for config, rank in ((source_parallelism, source_data_parallel_rank),
            (destination_parallelism, destination_data_parallel_rank)):
        if rank is None:
            if config.data_parallel_size != 1:
                raise ValueError("PD transfer must select the actual request's DP replica explicitly")
            rank = 0
        if type(rank) is not int or not 0 <= rank < config.data_parallel_size:
            raise ValueError("PD request DP replica is outside the endpoint placement")
        selected.append(rank)

    def owners(endpoint, replica):
        config = endpoint.parallel_plan.config
        tp = config.tensor_parallel_size
        ranges = pipeline_layer_ranges_for_plan(endpoint.parallel_plan,
            num_layers=endpoint.parallel_plan.num_layers)
        ranks = endpoint.request_ranks(replica)
        for logical, physical in enumerate(ranks, replica * len(ranks)):
            coords = rank_coordinates(config, logical)
            heads = ((0, 1) if attention_layout in replicated_layouts
                     else kv_head_interval(num_key_value_heads, tp, coords.tensor))
            yield logical, physical, heads, ranges[coords.pipeline]

    mappings = []
    # First enumerate disjoint PP/head intervals. Below, equal-TP compressed
    # caches select a matching source replica for each destination copy.
    source_owners = []
    seen = set()
    all_source_owners = tuple(owners(source, selected[0]))
    for owner in all_source_owners:
        identity = owner[2:]
        if identity not in seen:
            seen.add(identity)
            source_owners.append(owner)
    for source_logical, source_rank, source_heads, source_layers in source_owners:
        for destination_logical, destination_rank, destination_heads, destination_layers in owners(destination, selected[1]):
            head_start = max(source_heads[0], destination_heads[0])
            head_end = min(source_heads[1], destination_heads[1])
            layer_start = max(source_layers[0], destination_layers[0])
            layer_end = min(source_layers[1], destination_layers[1])
            if head_start < head_end and layer_start < layer_end:
                mappings.append(PDKVTransferRankPair(
                    source_logical, destination_logical, source_rank, destination_rank,
                    head_start, head_end, layer_start, layer_end))
    if not mappings:
        raise RuntimeError("PD KV transfer produced no ownership edges")
    if (attention_layout in replicated_layouts
            and source_parallelism.tensor_parallel_size == destination_parallelism.tensor_parallel_size):
        # Complete compressed caches exist on every TP rank. Select the
        # matching local replica, independently of whether the NIC fabric
        # is shared or per-rank. Replication does not imply a P0 broadcast.
        paired = []
        for pair in mappings:
            candidates = tuple(owner for owner in all_source_owners
                if rank_coordinates(source_parallelism, owner[0]).tensor
                == rank_coordinates(destination_parallelism, pair.destination_logical_rank).tensor
                and owner[2][0] <= pair.kv_head_start < pair.kv_head_end <= owner[2][1]
                and owner[3][0] <= pair.layer_start < pair.layer_end <= owner[3][1])
            if not candidates:
                raise ValueError("matching TP replica does not own the complete KV interval")
            logical, physical, _, _ = candidates[0]
            paired.append(replace(pair, source_logical_rank=logical, source_rank=physical))
        mappings = paired
    if kv_transport_scope == "tp_rank_paired_links":
        if (attention_layout not in replicated_layouts
                or source_parallelism.tensor_parallel_size != destination_parallelism.tensor_parallel_size
                or any(config.pipeline_parallel_size != 1 or config.data_parallel_size != 1
                    or config.context_parallel_size != 1 or config.worker_count != config.tensor_parallel_size
                    for config in (source_parallelism, destination_parallelism))
                or len(mappings) != destination_parallelism.tensor_parallel_size):
            raise NotImplementedError("rank-paired KV links require equal-TP PP1/DP1/CP1 complete MLA/V4 replicas")
        # Select each matching complete source replica without changing the
        # destination's payload or its head/layer ownership interval.
        mappings = [replace(pair, source_logical_rank=pair.destination_logical_rank,
            source_rank=source.physical_rank_for_logical_rank(pair.destination_logical_rank))
            for pair in mappings]
    elif kv_transport_scope != "shared_fabric":
        raise ValueError("unknown KV transport scope")
    return tuple(mappings)


@dataclass(frozen=True)
class TransferRoute:
    source_pool: str
    destination_pool: str
    payload: str
    algorithm: str
    link: str
    topology: str
    resource_id: str
    backend: str
    backend_config_sha256: str | None
    kv_transport_scope: str = "shared_fabric"

    def physical_resource_id(self, tp_local_rank: int) -> str:
        if type(tp_local_rank) is not int or tp_local_rank < 0:
            raise ValueError("link mapping requires a nonnegative TP local rank")
        if self.kv_transport_scope == "shared_fabric":
            return self.resource_id
        if self.kv_transport_scope == "tp_rank_paired_links":
            return f"{self.resource_id}:tp-rank-{tp_local_rank}"
        raise ValueError("unknown KV transport scope")


@dataclass(frozen=True)
class RankIO:
    """Ports in ascending physical rank order. Equal names share one capacity."""

    nic: str | None = None
    nic_bytes_s: float | None = None
    network_uplink: str | None = None
    network_uplink_bytes_s: float | None = None
    pcie_switch: str | None = None
    pcie_uplink_bytes_s: float | None = None
    host_memory: str | None = None
    host_read_bytes_s: float | None = None
    host_write_bytes_s: float | None = None
    scale_up_uplink: str | None = None
    scale_up_uplink_bytes_s: float | None = None
    # A machine-supplied Grace path. Endpoint and shared port capacities
    # are distinct from peer NVLink, even for a dual-GPU superchip.
    c2c_port: str | None = None
    c2c_endpoint_bytes_s: float | None = None
    c2c_h2d_bytes_s: float | None = None
    c2c_d2h_bytes_s: float | None = None
    c2c_full_duplex: bool | None = None
    c2c_source: str | None = None

    def manifest(self):
        fields = asdict(self)
        if self.c2c_port is None:
            fields = {key: value for key, value in fields.items() if not key.startswith("c2c_")}
        if self.scale_up_uplink is None:
            del fields["scale_up_uplink"], fields["scale_up_uplink_bytes_s"]
        return fields

    def ports(self):
        return (
            ("nic", self.nic, (self.nic_bytes_s, self.network_uplink)),
            ("scale_up", self.scale_up_uplink, (self.scale_up_uplink_bytes_s,)),
            ("network", self.network_uplink, (self.network_uplink_bytes_s,)),
            ("pcie", self.pcie_switch, (self.pcie_uplink_bytes_s,)),
            ("c2c", self.c2c_port, (self.c2c_h2d_bytes_s, self.c2c_d2h_bytes_s,
                self.c2c_full_duplex, self.host_memory, self.c2c_source)),
            ("memory", self.host_memory, (self.host_read_bytes_s, self.host_write_bytes_s)),
        )

    def __post_init__(self):
        if self.network_uplink is not None and self.nic is None:
            raise ValueError("a network uplink requires an explicit NIC")
        if self.c2c_port is None:
            if any(v is not None for v in (self.c2c_endpoint_bytes_s, self.c2c_full_duplex, self.c2c_source)):
                raise ValueError("C2C endpoint needs its physical CPU port")
        elif (self.host_memory is None or self.pcie_switch is not None
                or type(self.c2c_full_duplex) is not bool
                or type(self.c2c_source) is not str or not self.c2c_source.strip()
                or type(self.c2c_endpoint_bytes_s) not in (int, float)
                or not math.isfinite(self.c2c_endpoint_bytes_s) or self.c2c_endpoint_bytes_s <= 0):
            raise ValueError("C2C needs a documented endpoint rate, duplex mode and local host memory without PCIe")
        for kind, name, params in self.ports():
            rates = params[:1] if kind == "nic" else params[:2] if kind == "c2c" else params
            if name is None and all(rate is None for rate in rates):
                continue
            if type(name) is not str or not name or name.strip() != name or ":" in name:
                raise ValueError(f"io_topology requires a valid {kind} identifier")
            if any(type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0 for rate in rates):
                raise ValueError(f"io_topology requires finite positive {kind} bandwidth in bytes/s")


@dataclass(frozen=True)
class DeploymentPlan:
    deployment_id: str
    mode: str
    worker_pools: Mapping[str, WorkerPool]
    routes: Tuple[TransferRoute, ...]
    router: RouterConfig = RouterConfig()
    # A DP request executes on one member pool, not on all replica ranks.
    # The original pool identity and ordered replicas preserve the full
    # requested DP placement while each Scheduler uses a local TP/PP plan.
    data_parallel_groups: Mapping[str, Tuple[str, ...]] | None = None
    communication: str | None = None
    io_topology: Tuple[RankIO, ...] = ()
    scale_up: ScaleUpNetwork | None = None

    @cached_property
    def source(self):
        return SourceDeployment(self.mode,
            {name: pool.source for name, pool in self.worker_pools.items()},
            tuple(SourceRoute(r.source_pool, r.destination_pool, r.payload, r.link,
                              r.resource_id, r.kv_transport_scope) for r in self.routes),
            self.data_parallel_groups)

    def with_communication(self, model, io_topology=(), *, scale_up=None):
        """Bind a single model to both rank traffic and host transfers."""
        if self.communication is not None:
            raise ValueError("communication model already bound")
        topology = tuple(io_topology)
        if any(type(port) is not RankIO for port in topology):
            raise TypeError("io_topology requires physical rank ports")
        if scale_up is not None and type(scale_up) is not ScaleUpNetwork:
            raise TypeError("expected a ScaleUpNetwork")
        components = [self.deployment_id, model, [port.manifest() for port in topology]]
        if scale_up is not None:
            components.append(scale_up.manifest())
        binding = json.dumps(components, sort_keys=True)
        return replace(self, deployment_id=hashlib.sha256(binding.encode()).hexdigest(),
            communication=model, io_topology=topology, scale_up=scale_up)

    @cached_property
    def local_group_sizes(self):
        """Count physical devices, including other pools on the same switch.

        Without node placement, independent replicas have separate domains.
        A local inter-pool edge joins the two implicit domains.
        """
        members = Counter(node for pool in self.worker_pools.values() for node in pool.node_ids)
        domains = {name: {name} for name, pool in self.worker_pools.items() if not pool.node_ids}
        for route in self.routes:
            src, dst = route.source_pool, route.destination_pool
            if route.link in ("infiniband", "roce") or src not in domains or dst not in domains:
                continue
            merged = domains[src] | domains[dst]
            for name in merged:
                domains[name] = merged
        return MappingProxyType({
            name: (max(members[node] for node in pool.node_ids) if pool.node_ids else
                   sum(len(self.worker_pools[peer].ranks) for peer in domains[name]))
            for name, pool in self.worker_pools.items()})

    def local_network(self, pool, hardware):
        """Resolve the same domain for admission and for physical call binding."""
        return hardware.require_scale_up_group(self.local_group_sizes[pool.name], scale_up=self.scale_up)

    def validate_installed_network(self, hardware_by_id):
        for pool in self.worker_pools.values():
            self.local_network(pool, hardware_by_id[pool.hardware_id])

    def route_for_pair(self, route, source_rank, destination_rank):
        """A cross-pool edge can be local even when other lanes leave the node."""
        source = self.worker_pools[route.source_pool]
        destination = self.worker_pools[route.destination_pool]
        if (source.scale_out is None) != (destination.scale_out is None):
            raise ValueError("scale_out needs a physical port at both route endpoints")
        if source.scale_out is None:
            return route
        remote = source.network_binding((source_rank, destination_rank), destination=destination)
        if remote:
            link = source.scale_out.link
        else:
            link = HWSpec.intra_node_rank_link(source.hardware_id)
            if source.hardware_id != destination.hardware_id:
                raise NotImplementedError("cross-hardware local transfer needs a bilateral peer link")
        if link == route.link:
            return route
        if route.kv_transport_scope == "tp_rank_paired_links":
            raise ValueError("rank-paired KV links require distinct endpoint nodes")
        from .resources import p2p_resource_id, protobridge_p2p_profile
        if isinstance(route, SourceRoute):
            return replace(route, link=link, resource_id=p2p_resource_id(link, source.name, destination.name))
        digest = protobridge_p2p_profile(source.hardware_id, link)[1] if route.backend == "protobridge_surrogate" else None
        return replace(route, link=link, backend_config_sha256=digest,
                       resource_id=p2p_resource_id(link, source.name, destination.name))

    @cached_property
    def io_by_rank(self) -> Mapping[int, RankIO]:
        """Preserve sparse physical IDs and permutations of local TP ranks."""
        if not self.io_topology:
            return MappingProxyType({})
        ranks = [rank for pool in self.worker_pools.values() for rank in pool.ranks]
        if (self.communication is None or len(ranks) != len(self.io_topology)
                or any(type(rank) is not int or rank < 0 for rank in ranks)
                or len(set(ranks)) != len(ranks)):
            raise ValueError("io_topology needs communication and one entry per physical rank")
        return MappingProxyType(dict(zip(sorted(ranks), self.io_topology, strict=True)))

    @cached_property
    def instance_by_pool(self) -> Mapping[str, str]:
        """A dense DP split creates schedulers on the original instance."""
        return MappingProxyType({pool: name for name, members in self.data_parallel_groups.items()
                                 for pool in members})

    @cached_property
    def shared_kv_routes(self) -> frozenset[TransferRoute]:
        """Unplaced instance pairs can explicitly name the same fabric."""
        placed = {pool.name for pool in self.worker_pools.values()
                  if pool.node_ids or (self.io_topology and any(
                      self.io_by_rank[rank].nic is not None for rank in pool.ranks))}
        fabrics = defaultdict(list)
        for route in self.routes:
            if (route.payload != "kv" or route.link != "infiniband"
                    or route.kv_transport_scope != "shared_fabric"
                    or route.source_pool in placed or route.destination_pool in placed):
                continue
            fabrics[route.resource_id].append(route)
        shared = set()
        for routes in fabrics.values():
            pairs = {(self.instance_by_pool[r.source_pool], self.instance_by_pool[r.destination_pool])
                     for r in routes}
            if len(pairs) > 1:
                shared.update(routes)
        return frozenset(shared)

    def __post_init__(self) -> None:
        if self.scale_up is not None and (type(self.scale_up) is not ScaleUpNetwork or self.communication is None):
            raise ValueError("scale_up requires a physical network and explicit communication model")
        if type(self.io_topology) is not tuple:
            raise TypeError("io_topology must be a tuple")
        network_ports = {}
        nodes = set()
        for pool in self.worker_pools.values():
            network = pool.scale_out
            if network is None:
                continue
            network.validate_placement(pool.node_ids)
            nodes.update(pool.node_ids)
            for node, nic in zip(pool.node_ids, network.rank_nic_ids, strict=True):
                identity = (node, network.link, network.bandwidth_bytes_s, network.latency_ns)
                if nic in network_ports and network_ports[nic] != identity:
                    raise ValueError(f"scale_out port {nic} has conflicting node or line declarations")
                network_ports[nic] = identity
        if network_ports and len(nodes) < 2:
            raise ValueError("scale_out requires multiple nodes across the deployment")
        if self.io_topology:
            local_nodes = {}
            if any(type(port) is not RankIO for port in self.io_topology):
                raise TypeError("io_topology requires physical rank ports")
            for pool in self.worker_pools.values():
                for rank in pool.ranks:
                    port = self.io_by_rank[rank]
                    if port.scale_up_uplink is not None:
                        node = (pool.node_id_for_physical_rank(rank) if pool.node_ids else None)
                        if port.scale_up_uplink in local_nodes and local_nodes[port.scale_up_uplink] != node:
                            raise ValueError("a scale_up uplink cannot span multiple nodes")
                        local_nodes[port.scale_up_uplink] = node
            shared = {}
            for port in self.io_by_rank.values():
                if port.scale_up_uplink is not None and self.scale_up is None:
                    raise ValueError("a local uplink requires deployment.scale_up")
                for kind, name, params in port.ports():
                    if name is None:
                        continue
                    key = kind, name
                    if key in shared and shared[key] != params:
                        raise ValueError(f"inconsistent shared {kind} port {name}")
                    shared[key] = params
            for pool in self.worker_pools.values():
                network = pool.scale_out
                if network is None:
                    continue
                for rank, nic in zip(pool.ranks, network.rank_nic_ids, strict=True):
                    port = self.io_by_rank[rank]
                    if port.nic is not None and (port.nic != nic or port.nic_bytes_s != network.bandwidth_bytes_s):
                        raise ValueError(f"rank {rank}: io_topology NIC conflicts with scale_out port or rate")
                    # The network also identifies the NIC on ranks where
                    # io_topology specifies only host resources.
                    key = "nic", nic
                    if key in shared and shared[key] != (network.bandwidth_bytes_s, port.network_uplink):
                        raise ValueError(f"inconsistent shared nic port {nic}")
        if self.communication is not None:
            from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import communication_backend
            backend = communication_backend(self.communication)
            for pool in self.worker_pools.values():
                if any(item.backend != backend for item in (*pool.collectives, *pool.pipeline_p2p)):
                    raise ValueError("pool communication backend conflicts with communication")
            if any(route.backend != backend for route in self.routes):
                raise ValueError("route backend conflicts with communication")
        if not isinstance(self.deployment_id, str) or not self.deployment_id:
            raise ValueError("deployment_id must be a non-empty string")
        if not isinstance(self.router, RouterConfig):
            raise TypeError("deployment plan router must be a RouterConfig")
        object.__setattr__(self, "worker_pools", MappingProxyType(dict(self.worker_pools)))
        groups = ({name: (name,) for name in self.worker_pools}
            if self.data_parallel_groups is None else self.data_parallel_groups)
        if not isinstance(groups, Mapping):
            raise TypeError("data_parallel_groups must be a mapping")
        normalized_groups = {}
        members = []
        for group, replicas in groups.items():
            if not isinstance(group, str) or not group:
                raise ValueError("DP group identity must be non-empty")
            if not isinstance(replicas, (list, tuple)) or not replicas:
                raise ValueError("DP group requires an ordered nonempty replica list")
            if any(not isinstance(name, str) or name not in self.worker_pools for name in replicas):
                raise ValueError("DP group references an unknown replica pool")
            normalized_groups[group] = tuple(replicas)
            members.extend(replicas)
            if len(replicas) > 1:
                pools = tuple(self.worker_pools[name] for name in replicas)
                first = pools[0]
                if any(pool.hardware_id != first.hardware_id or pool.role != first.role
                        or pool.kv_transfer_layout != first.kv_transfer_layout
                        or pool.parallel_plan.config != first.parallel_plan.config for pool in pools):
                    raise ValueError("DP replicas must preserve their parent's execution configuration")
                if first.parallel_plan.config.enable_expert_parallel:
                    raise ValueError("independent DP pools cannot replace cross-DP expert ownership")
        if len(members) != len(set(members)) or set(members) != set(self.worker_pools):
            raise ValueError("DP groups must cover every worker pool exactly once")
        object.__setattr__(self, "data_parallel_groups", MappingProxyType(normalized_groups))
        # Without explicit node IDs, CPU ownership follows the original
        # deployment instance, including its normalized default group.
        c2c_memory = {port.host_memory for port in self.io_topology if port.c2c_port is not None}
        if c2c_memory:
            c2c_nodes = {}
            c2c_devices = {pool.hardware_id for pool in self.worker_pools.values()
                           if any(self.io_by_rank[r].c2c_port is not None for r in pool.ranks)}
            for pool in self.worker_pools.values():
                for rank in pool.ranks:
                    port = self.io_by_rank[rank]
                    if pool.hardware_id in c2c_devices and (
                            port.c2c_port is None or self.communication != "communication_roofline"):
                        raise ValueError("C2C needs communication_roofline and one port for every active rank")
                    # PCIe traffic can contend for the same host memory as
                    # Grace. Check both users of the shared calendar entry.
                    if port.host_memory not in c2c_memory:
                        continue
                    node = (("node", pool.node_id_for_physical_rank(rank)) if pool.node_ids
                            else ("instance", self.instance_by_pool[pool.name]))
                    keys = [("memory", port.host_memory)]
                    if port.c2c_port is not None:
                        keys.append(("port", port.c2c_port))
                    for key in keys:
                        if key in c2c_nodes and c2c_nodes[key] != node:
                            raise ValueError("C2C ports and host memory cannot span nodes")
                        c2c_nodes[key] = node
        if (self.mode == "colocated"
                and len(self.worker_pools) == 1
                and self.router.dispatch_service_time_s != 0.0):
            raise ValueError(
                "router dispatch service requires a routed multi-pool "
                "deployment")
        for route in self.routes:
            if route.source_pool not in self.worker_pools:
                raise ValueError(f"unknown source pool {route.source_pool!r}")
            if route.destination_pool not in self.worker_pools:
                raise ValueError(f"unknown destination pool {route.destination_pool!r}")
            if route.kv_transport_scope not in ("shared_fabric", "tp_rank_paired_links"):
                raise ValueError("unknown KV transport scope")
            if route.kv_transport_scope == "tp_rank_paired_links":
                if self.mode != "pd_disagg":
                    raise NotImplementedError("rank-paired KV links require plain PD deployment")
                if (route.payload != "kv" or route.link != "infiniband"
                        or route.backend not in ("communication_roofline", "protobridge_surrogate")):
                    raise ValueError("rank-paired KV links require InfiniBand KV transport")
                source = self.worker_pools[route.source_pool].parallel_plan.config
                destination = self.worker_pools[route.destination_pool].parallel_plan.config
                if (source.tensor_parallel_size != destination.tensor_parallel_size
                        or any(len(self.data_parallel_groups[self.instance_by_pool[name]]) > 1
                            for name in (route.source_pool, route.destination_pool))
                        or any(config.pipeline_parallel_size != 1 or config.data_parallel_size != 1
                            or config.context_parallel_size != 1 or config.worker_count != config.tensor_parallel_size
                            for config in (source, destination))):
                    raise NotImplementedError("rank-paired links require equal-TP PP1/DP1/CP1 pools")
                if self.io_topology or network_ports:
                    ports = []
                    for name in (route.source_pool, route.destination_pool):
                        pool = self.worker_pools[name]
                        if pool.scale_out is not None:
                            ports.extend(pool.scale_out.rank_nic_ids)
                        elif self.io_topology:
                            ports.extend(self.io_by_rank[r].nic for r in pool.ranks if self.io_by_rank[r].nic is not None)
                    if len(set(ports)) != len(ports):
                        raise ValueError("tp_rank_paired_links requires distinct NICs at every endpoint. "
                                         "Use shared_fabric for shared NICs.")
        collective_resource_contracts = {}
        physical_resource_contracts = {}
        operation_profile_contracts = {}
        for pool in self.worker_pools.values():
            for collective in pool.collectives:
                contract = (
                    pool.hardware_id,
                    collective.link,
                    collective.topology,
                    collective.backend,
                )
                if collective.resource_id in collective_resource_contracts:
                    if (collective_resource_contracts[collective.resource_id]
                            != contract):
                        raise ValueError(
                            "collective resource "
                            f"{collective.resource_id!r} has inconsistent "
                            "hardware/link/backend contracts")
                else:
                    collective_resource_contracts[
                        collective.resource_id] = contract
                physical_contract = (
                    (pool.hardware_id,),
                    collective.link,
                    collective.backend,
                )
                if collective.resource_id in physical_resource_contracts:
                    if (physical_resource_contracts[collective.resource_id]
                            != physical_contract):
                        raise ValueError(
                            "communication resource "
                            f"{collective.resource_id!r} has inconsistent "
                            "cross-category physical contracts")
                else:
                    physical_resource_contracts[
                        collective.resource_id] = physical_contract
                profile_key = (
                    collective.resource_id, collective.operation)
                if profile_key in operation_profile_contracts:
                    if (operation_profile_contracts[profile_key]
                            != collective.backend_config_sha256):
                        raise ValueError(
                            "communication resource operation has "
                            "inconsistent backend profiles: "
                            f"{profile_key!r}")
                else:
                    operation_profile_contracts[profile_key] = (
                        collective.backend_config_sha256)
            for pipeline_p2p in pool.pipeline_p2p:
                physical_contract = (
                    (pool.hardware_id,),
                    pipeline_p2p.link,
                    pipeline_p2p.backend,
                )
                if pipeline_p2p.resource_id in physical_resource_contracts:
                    if (physical_resource_contracts[
                            pipeline_p2p.resource_id] != physical_contract):
                        raise ValueError(
                            "communication resource "
                            f"{pipeline_p2p.resource_id!r} has inconsistent "
                            "cross-category physical contracts")
                else:
                    physical_resource_contracts[
                        pipeline_p2p.resource_id] = physical_contract
                profile_key = (pipeline_p2p.resource_id, "send_recv")
                if profile_key in operation_profile_contracts:
                    if (operation_profile_contracts[profile_key]
                            != pipeline_p2p.backend_config_sha256):
                        raise ValueError(
                            "communication resource operation has "
                            "inconsistent backend profiles: "
                            f"{profile_key!r}")
                else:
                    operation_profile_contracts[profile_key] = (
                        pipeline_p2p.backend_config_sha256)
        resource_contracts = {}
        for route in self.routes:
            source_hardware = self.worker_pools[
                route.source_pool].hardware_id
            destination_hardware = self.worker_pools[
                route.destination_pool].hardware_id
            contract = (
                tuple(sorted((source_hardware, destination_hardware))),
                route.link,
                route.topology,
                route.backend,
                route.backend_config_sha256,
            )
            resources = ((route.resource_id,)
                if route.kv_transport_scope == "shared_fabric" else tuple(
                    route.physical_resource_id(i) for i in range(
                        self.worker_pools[route.source_pool].parallel_plan.config.tensor_parallel_size)))
            for link_resource_id in resources:
                if link_resource_id in resource_contracts:
                    if resource_contracts[link_resource_id] != contract:
                        raise ValueError(
                            f"communication resource {link_resource_id!r} has "
                            "inconsistent hardware/link/backend contracts")
                else:
                    resource_contracts[link_resource_id] = contract
                physical_contract = (
                    tuple(sorted(set((
                        source_hardware,
                        destination_hardware,
                    )))),
                    route.link,
                    route.backend,
                )
                if link_resource_id in physical_resource_contracts:
                    if (physical_resource_contracts[link_resource_id]
                            != physical_contract):
                        raise ValueError(
                            "communication resource "
                            f"{link_resource_id!r} has inconsistent "
                            "cross-category physical contracts")
                else:
                    physical_resource_contracts[
                        link_resource_id] = physical_contract
                profile_key = (link_resource_id, "send_recv")
                if profile_key in operation_profile_contracts:
                    if (operation_profile_contracts[profile_key]
                            != route.backend_config_sha256):
                        raise ValueError(
                            "communication resource operation has inconsistent "
                            f"backend profiles: {profile_key!r}")
                else:
                    operation_profile_contracts[profile_key] = (
                        route.backend_config_sha256)

    def pools_for_role(self, role: str) -> Tuple[WorkerPool, ...]:
        return tuple(pool for pool in self.worker_pools.values() if pool.role == role)


@dataclass(frozen=True, slots=True)
class SourceRoute:
    source_pool: str
    destination_pool: str
    payload: str
    link: str
    resource_id: str
    kv_transport_scope: str

    physical_resource_id = TransferRoute.physical_resource_id


@dataclass(frozen=True, slots=True)
class SourceDeployment:
    """Topology for model execution, with no pricing model or physical protocol."""
    mode: str
    worker_pools: Mapping[str, WorkerPool]
    routes: tuple[SourceRoute, ...]
    data_parallel_groups: Mapping[str, tuple[str, ...]]

    def __post_init__(self):
        if self.mode not in ("colocated", "pd_disagg", "af_disagg", "pd_af_disagg"):
            raise ValueError("unknown source deployment mode")
        if (not self.worker_pools or any(type(pool) is not WorkerPool or name != pool.name
                or any(type(c) is not SourceCollective for c in pool.collectives)
                or any(type(c) is not SourcePipeline for c in pool.pipeline_p2p)
                for name, pool in self.worker_pools.items())
                or any(type(r) is not SourceRoute for r in self.routes)):
            raise TypeError("source deployment requires logical pools and routes")
        if any(route.source_pool not in self.worker_pools or route.destination_pool not in self.worker_pools
               for route in self.routes):
            raise ValueError("source route requires deployed endpoints")
        object.__setattr__(self, "worker_pools", MappingProxyType(dict(self.worker_pools)))
        object.__setattr__(self, "routes", tuple(self.routes))
        object.__setattr__(self, "data_parallel_groups", MappingProxyType(dict(self.data_parallel_groups)))

    route_for_pair = DeploymentPlan.route_for_pair
    pools_for_role = DeploymentPlan.pools_for_role


def deployment_plan_manifest(plan: DeploymentPlan) -> dict[str, object]:
    """Return the resolved, JSON-safe deployment needed to replay a run."""

    if not isinstance(plan, DeploymentPlan):
        raise TypeError("deployment manifest requires a DeploymentPlan")
    worker_pools = []
    for pool_name in sorted(plan.worker_pools):
        pool = plan.worker_pools[pool_name]
        worker_pools.append({
            "name": pool.name,
            "role": pool.role,
            "hardware_id": pool.hardware_id,
            "ranks": list(pool.ranks),
            **({"rank_nic_ids": list(pool.nic_ids_for_ranks(pool.ranks))} if pool.nic_placement else {}),
            **({"scale_out": {**asdict(pool.scale_out), "rank_nic_ids": list(pool.scale_out.rank_nic_ids)}}
               if pool.scale_out is not None else {}),
            **({"node_ids": list(pool.node_ids)} if pool.node_ids else {}),
            "kv_transfer_layout": pool.kv_transfer_layout,
            "parallelism": {k: v for k, v in asdict(pool.parallel_plan.config).items()
                if not (k == "expert_parallel_degree" and v is None
                        or k == "decode_context_parallel_size" and v == 1)},
            "pipeline_layer_partition": [hi - lo for lo, hi in pipeline_layer_ranges_for_plan(
                pool.parallel_plan, num_layers=pool.parallel_plan.num_layers)],
            "sharding": [rule.manifest() for rule in pool.sharding],
            "kv_cache": (
                None if pool.kv_cache is None else pool.kv_cache.manifest()
            ),
            "collectives": [
                asdict(collective)
                for collective in sorted(
                    pool.collectives,
                    key=lambda item: item.operation,
                )
            ],
            "pipeline_p2p": [
                asdict(config)
                for config in sorted(
                    pool.pipeline_p2p,
                    key=lambda item: (
                        item.source_stage,
                        item.destination_stage,
                    ),
                )
            ],
        })
    routes = [
        {key: value for key, value in asdict(route).items()
            if key != "kv_transport_scope" or value != "shared_fabric"}
        for route in sorted(
            plan.routes,
            key=lambda route: (
                route.source_pool,
                route.destination_pool,
                route.payload,
                route.algorithm,
                route.link,
                route.topology,
                route.resource_id,
            ),
        )
    ]
    return {
        "schema_version": 7,
        "deployment_id": plan.deployment_id,
        **({"communication": plan.communication} if plan.communication is not None else {}),
        **({"scale_up": plan.scale_up.manifest()} if plan.scale_up is not None else {}),
        **({"io_topology": [port.manifest() for port in plan.io_topology]} if plan.io_topology else {}),
        "mode": plan.mode,
        "router": asdict(plan.router),
        "worker_pools": worker_pools,
        "data_parallel_groups": {name: list(replicas)
            for name, replicas in sorted(plan.data_parallel_groups.items())},
        "routes": routes,
    }


def build_deployment_plan(config: DeploymentConfig, *, num_layers: int,
                          num_experts: int = 0,
                          pipeline_layer_partition=None) -> DeploymentPlan:
    config_fields = asdict(config)
    # The optional layout's None value denotes the unchanged legacy logical
    # contract, so preserve pre-extension deployment identities in that case.
    for pool, pool_fields in zip(config.worker_pools, config_fields["worker_pools"], strict=True):
        if pool.kv_cache is not None:
            pool_fields["kv_cache"] = pool.kv_cache.manifest()
        if pool_fields["parallelism"]["expert_parallel_degree"] is None:
            del pool_fields["parallelism"]["expert_parallel_degree"]
        if not pool_fields["sharding"]:
            del pool_fields["sharding"]
        if pool_fields["parallelism"]["decode_context_parallel_size"] == 1:
            del pool_fields["parallelism"]["decode_context_parallel_size"]
        if pool_fields["scale_out"] is None:
            del pool_fields["scale_out"]
        if not pool_fields["rank_nic_ids"]:
            del pool_fields["rank_nic_ids"]
        if not pool_fields["node_ids"]:
            del pool_fields["node_ids"]
        if pool_fields["kv_transfer_layout"] is None:
            del pool_fields["kv_transfer_layout"]
        if pool_fields["pipeline_layer_partition"] is None:
            del pool_fields["pipeline_layer_partition"]
    for route_fields in config_fields["routes"]:
        if route_fields["kv_transport_scope"] == "shared_fabric":
            del route_fields["kv_transport_scope"]
    if pipeline_layer_partition is None:
        config_identity = config_fields
    else:
        config_identity = {
            "config": config_fields,
            "pipeline_layer_partition": pipeline_layer_partition,
        }
    config_payload = json.dumps(
        config_identity,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    deployment_id = hashlib.sha256(config_payload).hexdigest()
    next_rank = 0
    pools = {}
    replica_groups = {}
    used_ranks = set()
    for pool_config in config.worker_pools:
        partition = pool_config.pipeline_layer_partition
        if pipeline_layer_partition is not None:
            if partition is not None and partition != tuple(pipeline_layer_partition):
                raise ValueError("pool and deployment pipeline layer partitions disagree")
            partition = pipeline_layer_partition
        if pool_config.ranks:
            ranks = pool_config.ranks
        else:
            ranks = tuple(range(next_rank, next_rank + pool_config.parallelism.worker_count))
            next_rank += pool_config.parallelism.worker_count
        overlap = used_ranks.intersection(ranks)
        if overlap:
            raise ValueError(f"physical ranks assigned to multiple pools: {sorted(overlap)}")
        used_ranks.update(ranks)
        split_dp = (num_experts == 0
            and not pool_config.parallelism.enable_expert_parallel
            and pool_config.parallelism.data_parallel_size > 1)
        replica_count = pool_config.parallelism.data_parallel_size if split_dp else 1
        local_parallel = (replace(pool_config.parallelism, data_parallel_size=1)
            if split_dp else pool_config.parallelism)
        names = tuple(f"{pool_config.name}:dp{index}" for index in range(replica_count)) if split_dp else (pool_config.name,)
        replica_groups[pool_config.name] = names
        for replica_index, name in enumerate(names):
            if name in pools:
                raise ValueError("expanded DP pool identities collide")
            local_ranks = (ranks[replica_index * local_parallel.worker_count:
                (replica_index + 1) * local_parallel.worker_count] if split_dp else ranks)
            pools[name] = WorkerPool(
                name=name,
                role=pool_config.role,
                hardware_id=pool_config.hardware_id,
                ranks=local_ranks,
                parallel_plan=build_parallel_plan(
                    local_parallel,
                    num_layers=num_layers,
                    num_experts=num_experts,
                    pipeline_layer_partition=partition),
                kv_cache=pool_config.kv_cache,
                sharding=pool_config.sharding,
                nic_placement=(tuple(zip(ranks, pool_config.rank_nic_ids, strict=True))
                    if pool_config.rank_nic_ids else ()),
                scale_out=pool_config.scale_out,
                scale_out_ranks=ranks if pool_config.scale_out else (),
                collectives=pool_config.collectives,
                pipeline_p2p=pool_config.pipeline_p2p,
                kv_transfer_layout=pool_config.kv_transfer_layout,
                node_ids=(pool_config.node_ids[replica_index * local_parallel.worker_count:
                    (replica_index + 1) * local_parallel.worker_count]
                    if split_dp else pool_config.node_ids),
            )
    routes = []
    for route in config.routes:
        if route.source_pool not in replica_groups or route.destination_pool not in replica_groups:
            raise ValueError("deployment route references an unknown original pool")
        sources = replica_groups[route.source_pool]
        destinations = replica_groups[route.destination_pool]
        if route.payload == "activation":
            # A hidden/residual exchange stays in the same DP replica.
            # KV handoffs may target any independently routed decoder.
            if len(sources) != len(destinations):
                raise ValueError("AF activation routes require equal Attention and FFN replica counts")
            endpoints = zip(sources, destinations, strict=True)
        else:
            endpoints = ((src, dst) for src in sources for dst in destinations)
        for source, destination in endpoints:
            routes.append(TransferRoute(**replace(route, source_pool=source,
                destination_pool=destination).__dict__))
    return DeploymentPlan(
        deployment_id, config.mode, pools, tuple(routes), config.router, replica_groups)
