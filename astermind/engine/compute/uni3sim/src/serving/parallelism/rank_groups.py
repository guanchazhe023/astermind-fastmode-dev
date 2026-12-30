"""Named rank groups for TP/PP/EP/SP/CP/DP."""

from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from math import gcd, prod
from typing import Dict, Iterable, NamedTuple, Tuple

from .parallel_config import ParallelConfig

RankGroup = Tuple[int, ...]


@dataclass(frozen=True)
class RankGroups:
    world_size: int
    tensor: Tuple[RankGroup, ...]
    pipeline: Tuple[RankGroup, ...]
    expert: Tuple[RankGroup, ...]
    sequence: Tuple[RankGroup, ...]
    context: Tuple[RankGroup, ...]
    decode_context: Tuple[RankGroup, ...]
    data: Tuple[RankGroup, ...]
    data_context: Tuple[RankGroup, ...]

    def for_rank(self, dimension: str, rank: int) -> RankGroup:
        if not isinstance(dimension, str):
            raise TypeError("parallel dimension must be a string")
        dimensions = {
            "tensor": self.tensor,
            "pipeline": self.pipeline,
            "expert": self.expert,
            "sequence": self.sequence,
            "context": self.context,
            "decode_context": self.decode_context,
            "data": self.data,
            "data_context": self.data_context,
        }
        if dimension not in dimensions:
            raise ValueError(f"unknown parallel dimension: {dimension!r}")
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError("rank must be an integer")
        if not 0 <= rank < self.world_size:
            raise ValueError(
                f"rank {rank} is outside world size {self.world_size}")
        groups = dimensions[dimension]
        matches = [group for group in groups if rank in group]
        if len(matches) != 1:
            raise ValueError(
                f"rank {rank} belongs to {len(matches)} {dimension} groups")
        return matches[0]


def _deduplicate(groups: Iterable[RankGroup]) -> Tuple[RankGroup, ...]:
    return tuple(dict.fromkeys(tuple(group) for group in groups))


def _physical_axis_sizes(config):
    return (config.data_parallel_size, config.pipeline_parallel_size,
            config.context_parallel_size, config.tensor_parallel_size,
            config.expert_parallel_size if config.independent_expert_axis else 1)


class RankCoordinates(NamedTuple):
    data: int
    pipeline: int
    context: int
    tensor: int
    expert: int  # Orthogonal coordinate only. Shared EP uses the expert group index.


def rank_coordinates(config: ParallelConfig, rank: int) -> RankCoordinates:
    """Inverse of rank_from_coordinates in pool-local logical rank order."""
    if type(rank) is not int or not 0 <= rank < config.worker_count:
        raise ValueError(f"logical rank {rank!r} is outside world size {config.worker_count}")
    coordinates = []
    for size in reversed(_physical_axis_sizes(config)):
        rank, lane = divmod(rank, size)
        coordinates.append(lane)
    return RankCoordinates(*reversed(coordinates))


def rank_from_coordinates(config: ParallelConfig, *, data, pipeline, context, tensor, expert=0) -> int:
    """Map physical axis coordinates to the rank used by the corresponding rank groups."""
    rank = 0
    for index, size in zip((data, pipeline, context, tensor, expert), _physical_axis_sizes(config)):
        if type(index) is not int or not 0 <= index < size:
            raise ValueError("rank coordinate must be an integer in its physical axis")
        rank = rank * size + index
    return rank


def build_rank_groups(config: ParallelConfig) -> RankGroups:
    """Construct orthogonal groups, with SP explicitly reusing TP ranks."""
    sizes = _physical_axis_sizes(config)
    coordinates = list(product(*(range(size) for size in sizes)))
    rank_by_coordinate: Dict[Tuple[int, ...], int] = {
        coordinate: rank for rank, coordinate in enumerate(coordinates)
    }

    def vary_axes(axes: Tuple[int, ...]) -> Tuple[RankGroup, ...]:
        grouped: Dict[Tuple[int, ...], list[int]] = defaultdict(list)
        for coordinate, rank in rank_by_coordinate.items():
            key = tuple(
                value for index, value in enumerate(coordinate)
                if index not in axes
            )
            grouped[key].append(rank)
        return _deduplicate(tuple(values) for values in grouped.values())

    def vary(axis: int) -> Tuple[RankGroup, ...]:
        return vary_axes((axis,))

    tensor = vary(3)
    if config.independent_expert_axis:
        expert = vary(4)
    elif config.enable_expert_parallel:
        expert = vary_axes((0, 2, 3))
    else:
        expert = tuple((rank,) for rank in range(config.worker_count))
    sp_size = config.sequence_parallel_size
    sequence = _deduplicate(
        tuple(group[start:start + sp_size])
        for group in tensor
        for start in range(0, len(group), sp_size)
    )
    dcp = config.decode_context_parallel_size
    if dcp == 1:
        decode_context = tuple((rank,) for rank in range(config.worker_count))
    elif config.context_parallel_size == 1:
        decode_context = tuple(group[start:start + dcp]
            for group in tensor for start in range(0, len(group), dcp))
    elif dcp == config.context_parallel_size:
        decode_context = vary(2)
    else:
        decode_context = vary_axes((2, 3))
    return RankGroups(
        world_size=config.worker_count,
        tensor=tensor,
        pipeline=vary(1),
        expert=expert,
        sequence=sequence,
        context=vary(2),
        decode_context=decode_context,
        data=vary(0),
        data_context=vary_axes((0, 2)),
    )


def stage_peer_offsets(parallel, stage, axis, node_size, context_lane):
    """Stream independent-axis peers up to node translations, even for large scans."""
    if not parallel.independent_expert_axis:
        raise ValueError("offset enumeration requires independent expert coordinates")
    sizes = _physical_axis_sizes(parallel)
    index = {"pipeline": 1, "context": 2, "tensor": 3, "expert": 4}[axis]
    members = (stage, stage + 1) if axis == "pipeline" else range(sizes[index])
    if len(members) == 1:
        return
    strides = tuple(prod(sizes[i+1:]) for i in range(len(sizes)))
    offsets = [range(min(size, node_size // gcd(stride, node_size)))
               for size, stride in zip(sizes, strides)]
    offsets[1] = (stage,)
    if context_lane is not None:
        offsets[2] = (context_lane,)
    offsets[index] = (0,)
    for base in product(*offsets):
        coords = list(base)
        peers = []
        for member in members:
            coords[index] = member
            peers.append(rank_from_coordinates(parallel, data=coords[0], pipeline=coords[1],
                context=coords[2], tensor=coords[3], expert=coords[4]))
        yield tuple(peers)
