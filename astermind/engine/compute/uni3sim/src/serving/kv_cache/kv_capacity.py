"""Analytical HBM-to-KV capacity contract for production Serving."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Optional

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.serving.kv_cache.kv_cache_config import FLASH_MLA_FP8_BLOCK_TOKENS, VLLM_DEFAULT_BLOCK_TOKENS
from astermind.engine.compute.uni3sim.src.serving.kv_cache import startup_storage as startup
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.physical_storage import (
    ExecutionWorkspace, MissingPoolMemoryPolicy, PhysicalStorage,
)
from astermind.engine.compute.uni3sim.src.serving.kv_cache.model_residency import (
    dsv4_parallel_model_buffer_bytes,
    outer_model_parameter_bytes, model_rank_residencies, projection_weight_deltas, matches_v4_storage,
    v4_worker_storage_supported, glm_draft_storage_supported,
    uses_block_fp8_startup, worker_residencies, pool_resident_inventory, pool_layer_partition, v4_buffer_requirements,
)
from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import (
    Ascend018CacheBlockSize,
    VLLMKVAllocation,
    allocate_vllm_kv_cache, glm_mla_cache_bytes_per_token, vllm030_uses_plain_mla_cache,
)
from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_model, pipeline_layer_ranges, pipeline_layer_ranges_for_plan
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_plan import ParallelPlan
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import (
    KIMI_K3_CONFIG_SHA256, KIMI_K31_PRO_CONFIG_SHA256, ModelConfig,
    kimi_k3_execution_geometry_gap,
)


_PROVENANCE_FIELDS = {"source_kind", "source_reference", "source_sha256"}
_POLICY_FIELDS = {
    "pool_name", "binding", "gpu_memory_utilization", "non_kv_reserves",
    "reserve_scope", "completeness_assertion",
}
_OPTIONAL_POLICY_FIELDS = {"runtime_visible_hbm"}
_VISIBLE_HBM_FIELDS = {"bytes", "provenance"}
_BINDING_FIELDS = {
    "hardware_id", "hardware_config_sha256", "model_config_sha256",
    "deployment", "worker_role", "tensor_parallel_size",
    "pipeline_parallel_size", "expert_parallel_size", "max_model_len",
    "max_batched_tokens", "max_requests", "kv_block_size_tokens",
}
_UTILIZATION_FIELDS = {"numerator", "denominator", "provenance"}
_RESERVE_FIELDS = {"kind", "bytes", "provenance"}
_REQUIRED_RESERVE_KINDS = {
    "activation", "cuda_graph", "communication", "allocator",
    "fragmentation", "framework",
}
_VERIFIED_RESERVE_SCOPE = "verified_uniform_across_pool_ranks"
_UNVERIFIED_RESERVE_SCOPE = "assumed_uniform_across_pool_ranks_unverified"
_VERIFIED_COMPLETENESS = "all_non_kv_reserves_for_bound_runtime"
_UNVERIFIED_COMPLETENESS = (
    "reserves_inherited_unverified_not_complete_for_bound_runtime")
_EVIDENCE_STATUS_BY_SCOPE = {
    (_VERIFIED_RESERVE_SCOPE, _VERIFIED_COMPLETENESS):
        "verified_runtime_evidence",
    (_UNVERIFIED_RESERVE_SCOPE, _UNVERIFIED_COMPLETENESS):
        "unverified_analytical_assumption",
}
_SOURCE_KINDS = {
    "runtime_configuration", "architecture_document", "compiler_source",
    "framework_source", "microbenchmark",
}


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    normalized = {}
    for key, value in pairs:
        if key in normalized:
            raise ValueError(
                f"duplicate runtime memory policy JSON field: {key!r}")
        normalized[key] = value
    return normalized


def _require_integer(name: str, value: object, *, positive: bool) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"KV capacity {name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"KV capacity {name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"KV capacity {name} cannot be negative")
    return value


@dataclass(frozen=True)
class CapacityEvidence:
    """Provenance for one runtime memory-policy value."""

    source_kind: str
    source_reference: str
    source_sha256: Optional[str]

    def __post_init__(self) -> None:
        if self.source_kind not in _SOURCE_KINDS:
            raise ValueError(
                f"unsupported capacity evidence source_kind: "
                f"{self.source_kind!r}")
        if (not isinstance(self.source_reference, str)
                or not self.source_reference):
            raise ValueError(
                "capacity evidence source_reference must be non-empty")
        if self.source_sha256 is not None and (
                not isinstance(self.source_sha256, str)
                or len(self.source_sha256) != 64
                or any(character not in "0123456789abcdef"
                       for character in self.source_sha256)):
            raise ValueError(
                "capacity evidence source_sha256 must be null or a lowercase "
                "SHA256")


@dataclass(frozen=True)
class RuntimeMemoryReserve:
    """One explicit non-KV runtime allocation in bytes per physical rank."""

    kind: str
    bytes: int
    provenance: CapacityEvidence

    def __post_init__(self) -> None:
        if self.kind not in _REQUIRED_RESERVE_KINDS:
            raise ValueError(
                f"unsupported runtime reserve kind: {self.kind!r}")
        _require_integer(
            f"{self.kind} reserve bytes", self.bytes, positive=False)
        if not isinstance(self.provenance, CapacityEvidence):
            raise TypeError("runtime reserve provenance must be CapacityEvidence")


@dataclass(frozen=True)
class RuntimeMemoryPolicyBinding:
    """Exact runtime identity for which a reserve policy is valid."""

    hardware_id: str
    hardware_config_sha256: str
    model_config_sha256: str
    deployment: str
    worker_role: str
    tensor_parallel_size: int
    pipeline_parallel_size: int
    expert_parallel_size: int
    max_model_len: int
    max_batched_tokens: int
    max_requests: int
    kv_block_size_tokens: int
    data_parallel_size: int = 1
    context_parallel_size: int = 1
    pipeline_layer_partition: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("hardware_id", "deployment", "worker_role"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"runtime memory policy binding {name} must be non-empty")
        for name in ("hardware_config_sha256", "model_config_sha256"):
            value = getattr(self, name)
            if (not isinstance(value, str)
                    or len(value) != 64
                    or any(character not in "0123456789abcdef"
                           for character in value)):
                raise ValueError(
                    f"runtime memory policy binding {name} must be a "
                    "lowercase SHA256")
        for name in (
                "tensor_parallel_size", "pipeline_parallel_size",
                "expert_parallel_size", "max_model_len",
                "max_batched_tokens", "max_requests",
                "kv_block_size_tokens", "data_parallel_size", "context_parallel_size"):
            _require_integer(name, getattr(self, name), positive=True)
        if self.pipeline_layer_partition is not None and (not isinstance(self.pipeline_layer_partition, tuple)
                or len(self.pipeline_layer_partition) != self.pipeline_parallel_size
                or any(type(count) is not int or count < 1 for count in self.pipeline_layer_partition)):
            raise ValueError("runtime memory policy pipeline partition requires one positive integer per PP stage")


@dataclass(frozen=True)
class RuntimeMemoryPolicy:
    """Complete per-rank runtime memory policy for one scheduler pool."""

    pool_name: str
    binding: RuntimeMemoryPolicyBinding
    gpu_memory_utilization_numerator: int
    gpu_memory_utilization_denominator: int
    gpu_memory_utilization_provenance: CapacityEvidence
    non_kv_reserves: tuple[RuntimeMemoryReserve, ...]
    reserve_scope: str
    completeness_assertion: str
    runtime_visible_hbm_bytes: Optional[int] = None
    runtime_visible_hbm_provenance: Optional[CapacityEvidence] = None
    # In-memory projections carry (retained, transient) pairs in physical order.
    # The on-disk policy format only describes uniform component envelopes.
    source_storage_by_rank: tuple[tuple[int, int], ...] = ()
    projection_weight_delta_by_rank: tuple[int, ...] = ()
    replay_only: bool = False
    # Runtime-only physical layout and supplemental bytes. File reserves remain unchanged.
    implementation: PhysicalStorage | None = None

    def __post_init__(self) -> None:
        if self.implementation is not None and not isinstance(self.implementation, PhysicalStorage):
            raise TypeError("runtime storage must be a resolved physical declaration")
        if not isinstance(self.pool_name, str) or not self.pool_name:
            raise ValueError("runtime memory policy pool_name must be non-empty")
        if not isinstance(self.binding, RuntimeMemoryPolicyBinding):
            raise TypeError(
                "runtime memory policy binding must be RuntimeMemoryPolicyBinding")
        numerator = _require_integer(
            "gpu_memory_utilization numerator",
            self.gpu_memory_utilization_numerator,
            positive=True,
        )
        denominator = _require_integer(
            "gpu_memory_utilization denominator",
            self.gpu_memory_utilization_denominator,
            positive=True,
        )
        if numerator > denominator:
            raise ValueError("gpu_memory_utilization cannot exceed one")
        if not isinstance(
                self.gpu_memory_utilization_provenance, CapacityEvidence):
            raise TypeError(
                "gpu_memory_utilization provenance must be CapacityEvidence")
        if (self.runtime_visible_hbm_bytes is None) != (self.runtime_visible_hbm_provenance is None):
            raise ValueError("runtime visible HBM requires paired bytes and provenance")
        if self.runtime_visible_hbm_bytes is not None:
            _require_integer("runtime_visible_hbm bytes", self.runtime_visible_hbm_bytes, positive=True)
            if not isinstance(self.runtime_visible_hbm_provenance, CapacityEvidence):
                raise TypeError("runtime visible HBM provenance must be CapacityEvidence")
        if not isinstance(self.non_kv_reserves, tuple):
            raise TypeError("non_kv_reserves must be a tuple")
        if any(not isinstance(item, RuntimeMemoryReserve)
               for item in self.non_kv_reserves):
            raise TypeError(
                "non_kv_reserves must contain RuntimeMemoryReserve values")
        kinds = tuple(item.kind for item in self.non_kv_reserves)
        if set(kinds) != _REQUIRED_RESERVE_KINDS or len(kinds) != len(set(kinds)):
            raise ValueError(
                "runtime policy must account for each non-KV reserve kind "
                f"exactly once: {sorted(_REQUIRED_RESERVE_KINDS)}")
        if (not isinstance(self.source_storage_by_rank, tuple)
                or any(not isinstance(pair, tuple) or len(pair) != 2
                       or any(type(v) is not int or v < 0 for v in pair) for pair in self.source_storage_by_rank)):
            raise ValueError("source storage must have one retained and transient byte pair per rank")
        # Replay may still have independently known per-worker lower bounds.
        # It always requires exact bytes and cannot establish a normal budget.
        if type(self.replay_only) is not bool or self.replay_only and self.reserve_scope != _UNVERIFIED_RESERVE_SCOPE:
            raise ValueError("a replay without startup evidence cannot claim observed normal reserves")
        if (not isinstance(self.projection_weight_delta_by_rank, tuple)
                or any(type(v) is not int for v in self.projection_weight_delta_by_rank)
                or self.projection_weight_delta_by_rank and self.reserve_scope != _UNVERIFIED_RESERVE_SCOPE):
            raise ValueError("explicit weight placement requires unverified per-rank byte adjustments")
        if self.source_storage_by_rank:
            if self.reserve_scope != _UNVERIFIED_RESERVE_SCOPE:
                raise ValueError("a projected source budget cannot claim verified runtime evidence")
            for axis, kind in enumerate(("framework", "activation")):
                component = next(r.bytes for r in self.non_kv_reserves if r.kind == kind)
                if component != max(pair[axis] for pair in self.source_storage_by_rank):
                    raise ValueError(f"source storage disagrees with {kind} envelope")
        if self.reserve_scope not in (
                _VERIFIED_RESERVE_SCOPE, _UNVERIFIED_RESERVE_SCOPE):
            raise ValueError(
                "runtime policy reserve_scope must be "
                f"{_VERIFIED_RESERVE_SCOPE!r} or {_UNVERIFIED_RESERVE_SCOPE!r}")
        if self.completeness_assertion not in (
                _VERIFIED_COMPLETENESS, _UNVERIFIED_COMPLETENESS):
            raise ValueError(
                "runtime policy completeness_assertion must be "
                f"{_VERIFIED_COMPLETENESS!r} or {_UNVERIFIED_COMPLETENESS!r}")
        if (self.reserve_scope, self.completeness_assertion) not in (
                _EVIDENCE_STATUS_BY_SCOPE):
            raise ValueError(
                "runtime policy reserve_scope and completeness_assertion "
                "must agree on the evidence status; mixed verified/unverified "
                "states fail closed")

    @property
    def evidence_status(self) -> str:
        """Evidence grade of this policy's values for the bound runtime."""

        return _EVIDENCE_STATUS_BY_SCOPE[
            (self.reserve_scope, self.completeness_assertion)]

    @property
    def non_kv_reserve_bytes(self) -> int:
        return sum(reserve.bytes for reserve in self.non_kv_reserves)

    def rank_reserve_bytes(self, rank):
        if not self.source_storage_by_rank:
            return self.non_kv_reserve_bytes
        return sum(self.source_storage_by_rank[rank]) + sum(r.bytes for r in self.non_kv_reserves
            if r.kind not in ("framework", "activation"))

    @property
    def hbm_capacity_basis(self) -> str:
        """Absent runtime visibility is a nominal assumption, not a measurement."""
        return ("nominal_hardware_assumption" if self.runtime_visible_hbm_bytes is None
            else "explicit_runtime_visible_hbm")

    @property
    def has_combined_non_kv_reserve(self) -> bool:
        """Only a configured, unmeasured envelope can cover other components.

        A source projection may augment that envelope with a workspace.
        A measured framework allocation is never an activation allowance.
        """
        utilization = self.gpu_memory_utilization_provenance
        if (self.runtime_visible_hbm_bytes is not None or self.non_kv_reserve_bytes <= 0
                or utilization.source_kind != "runtime_configuration" or utilization.source_sha256 is not None):
            return False
        for row in self.non_kv_reserves:
            if row.provenance.source_sha256 is not None or (row.kind != "framework" and row.bytes):
                return False
            if row.provenance.source_kind != "runtime_configuration" and not (
                    row.kind == "framework" and row.provenance.source_kind == "framework_source"
                    and self.reserve_scope == _UNVERIFIED_RESERVE_SCOPE):
                return False
        return True

    @property
    def aggregate_reserve_assumption(self) -> bool:
        """A configured per-card envelope with no component-specific measurements."""
        return self.has_combined_non_kv_reserve and all(
            row.provenance.source_kind == "runtime_configuration" for row in self.non_kv_reserves)

    def utilized_hbm_bytes(self, physical_hbm_bytes: int) -> int:
        """Apply utilization to an explicit visible limit or nominal assumption.

        Runtime visibility limits capacity; it is not an allocated buffer or a
        reserve. Preserve the hardware's physical capacity separately.
        """
        _require_integer("physical_hbm_bytes", physical_hbm_bytes, positive=True)
        capacity = physical_hbm_bytes
        if self.runtime_visible_hbm_bytes is not None:
            if self.runtime_visible_hbm_bytes > physical_hbm_bytes:
                raise ValueError("runtime visible HBM cannot exceed physical HBM")
            capacity = self.runtime_visible_hbm_bytes
        return capacity * self.gpu_memory_utilization_numerator // self.gpu_memory_utilization_denominator

    def validate_resident_floor(self, ranks, resident_bytes, *, physical_hbm_bytes, kv_limit_bytes_per_rank):
        """Reject impossible placements before allocating native cache pages.

        The lower bound can overlap startup reserves, so compare it directly.
        Only explicit replay commits to allocating the declared KV bytes.
        """
        if self.replay_only:
            for rank, size, declared in zip(ranks, resident_bytes, kv_limit_bytes_per_rank, strict=True):
                excess = size + declared - physical_hbm_bytes
                if excess > 0:
                    raise ValueError(f"{self.pool_name} rank {rank}: known resident {size} + replay KV {declared} "
                                     f"exceeds physical HBM {physical_hbm_bytes} bytes by {excess} B")
            return
        available = self.utilized_hbm_bytes(physical_hbm_bytes)
        for rank, size in zip(ranks, resident_bytes, strict=True):
            if size >= available:
                raise ValueError(f"{self.pool_name} rank {rank}: known resident floor {size} bytes leaves no KV "
                                 f"capacity in utilized HBM {available} bytes (physical HBM {physical_hbm_bytes} bytes, "
                                 f"deficit {size - available} bytes)")


def project_runtime_limits(
    policy: RuntimeMemoryPolicy, *, model: ModelConfig, max_model_len: int,
    max_batched_tokens: int, max_requests: int,
) -> RuntimeMemoryPolicy:
    """Apply scheduler limits without changing the captured policy or its identity.

    The weights and allocator are recomputed for the actual placement. The
    six external reserves are fixed byte *assumptions* outside the captured
    runtime, even when a smaller context will probably use less memory.
    Source-owned storage (e.g. GLM workspaces) is projected afterwards.
    No extrapolation to a larger batch or a different model is implied.
    """
    binding = policy.binding
    if binding.model_config_sha256 != model.config_sha256:
        raise ValueError(f"{policy.pool_name}: runtime memory policy model binding disagrees with ModelConfig")
    for key, limit in (("max_model_len", max_model_len), ("max_batched_tokens", max_batched_tokens),
                       ("max_requests", max_requests)):
        _require_integer(key, limit, positive=True)
    if max_model_len > model.max_position_embeddings:
        raise ValueError(f"{policy.pool_name}: max_model_len={max_model_len} exceeds model limit "
                         f"{model.max_position_embeddings}")
    if max_batched_tokens > binding.max_batched_tokens or max_requests > binding.max_requests:
        raise ValueError(f"{policy.pool_name}: requested batch ({max_batched_tokens} tokens, "
                         f"{max_requests} requests) exceeds runtime memory policy limits "
                         f"({binding.max_batched_tokens} tokens, {binding.max_requests} requests)")
    effective = replace(binding, max_model_len=max_model_len,
                        max_batched_tokens=max_batched_tokens, max_requests=max_requests)
    extra = startup.cold_workspace_bytes(model, policy, max_model_len=max_model_len,
        max_batched_tokens=max_batched_tokens)
    if effective == binding and not extra and not policy.aggregate_reserve_assumption:
        return policy
    reserves = policy.non_kv_reserves
    if extra:
        # The original aggregate has no independently measured breakdown.
        # Retain it conservatively for the remaining components and expose
        # the modeled workspace as an additional, unverified allowance.
        evidence = CapacityEvidence("framework_source",
            ("Explicit replay without startup observations, " if policy.replay_only else
             f"Original aggregate {policy.non_kv_reserve_bytes} bytes retained for other non-KV storage plus ")
            + f"{extra} bytes for the cold vLLM 0.30 BF16 DSA query/indexer workspace", None)
        reserves = tuple(replace(row, bytes=row.bytes + extra, provenance=evidence)
                         if row.kind == "framework" else row for row in reserves)
    return replace(policy, binding=effective, non_kv_reserves=reserves,
                   reserve_scope=_UNVERIFIED_RESERVE_SCOPE, completeness_assertion=_UNVERIFIED_COMPLETENESS)


def _stage_cache_strides(model, tp, ranges, cache_dtype, include_draft):
    if model.attention_layout in ("hybrid_kda_mla", "dsv4_sparse_mla"):
        raise NotImplementedError("mixed cache groups require the native arena for capacity and transfers")
    if cache_dtype == "fp8_ds_mla" or include_draft:
        return tuple(glm_mla_cache_bytes_per_token(model, cache_dtype=cache_dtype, include_draft=include_draft,
            layer_start=start, layer_end=end) for start, end in ranges)
    return tuple(model.kv_bytes_per_token_for_layer_range(tp, start, end) for start, end in ranges)


def pool_cache_strides(model: ModelConfig, binding: RuntimeMemoryPolicyBinding, *,
                       cache_dtype: str, include_draft: bool) -> tuple[int, ...]:
    """Physical bytes per token on each PP stage before native allocation."""
    ranges = (pipeline_layer_ranges_for_model(model, binding.pipeline_parallel_size)
              if binding.pipeline_layer_partition is None else pipeline_layer_ranges(
                  model.num_hidden_layers, binding.pipeline_parallel_size, binding.pipeline_layer_partition))
    return _stage_cache_strides(model, binding.tensor_parallel_size, ranges, cache_dtype, include_draft)


def pool_cache_stride(model: ModelConfig, binding: RuntimeMemoryPolicyBinding, *,
                      cache_dtype: str, include_draft: bool) -> int:
    """Size the common pool for the widest physical row."""
    return max(pool_cache_strides(model, binding, cache_dtype=cache_dtype, include_draft=include_draft))


def simple_cpu_pipeline_partition(model, tp, pp, *, cache_dtype, include_draft):
    """Place the widest cache row on rank zero, which issues SimpleCPU page IDs.

    Keep an already safe framework split. Otherwise move the first boundary
    to the next legal layer and balance the remaining contiguous stages.
    The native allocator still verifies actual page geometry on every rank.
    """
    if pp == 1 or model.attention_layout in ("hybrid_kda_mla", "dsv4_sparse_mla"):
        return None
    stages = pipeline_layer_ranges_for_model(model, pp)

    def safe(ranges):
        widths = _stage_cache_strides(model, tp, ranges, cache_dtype, include_draft)
        return widths[0] == max(widths)

    if safe(stages):
        return None
    n = model.num_hidden_layers
    starts = [i for i in range(1, n) if not model.indexer_types or model.indexer_types[i] == "full"]
    for pos, first in enumerate(starts):
        if first < stages[0][1] or len(starts) - pos < pp - 1:
            continue
        cuts = [0, first]
        for index in range(1, pp - 1):
            remaining = pp - 2 - index
            candidates = starts[pos + 1:len(starts) - remaining]
            target = (n - first) * index
            boundary = min(candidates, key=lambda i: abs((i - first) * (pp - 1) - target))
            cuts.append(boundary)
            pos = starts.index(boundary, pos + 1)
        cuts.append(n)
        ranges = tuple(zip(cuts, cuts[1:]))
        if safe(ranges):
            return [end - start for start, end in ranges]
    raise ValueError("SimpleCPU needs a first PP stage at least as wide as the other cache rows. "
                     "Specify a compatible pipeline_layer_partition or change the PP degree.")


def usable_kv_tokens(*, limit_bytes: int, block_tokens: int, bytes_per_token: int,
                     reserved_blocks: int) -> int:
    """Whole native pages available for one sequence within a per-rank cap."""
    for name, value in (("limit_bytes", limit_bytes), ("block_tokens", block_tokens),
                        ("bytes_per_token", bytes_per_token)):
        _require_integer(name, value, positive=True)
    _require_integer("reserved_blocks", reserved_blocks, positive=False)
    usable = limit_bytes // (block_tokens * bytes_per_token) - reserved_blocks
    if usable <= 0:
        raise ValueError(f"KV capacity of {limit_bytes} bytes needs at least "
                         f"{(reserved_blocks + 1) * block_tokens * bytes_per_token} bytes per rank")
    return usable * block_tokens


@dataclass(frozen=True)
class RuntimeMemoryPolicyConfig:
    """Strict versioned runtime-memory policy file."""

    source_path: str
    source_sha256: str
    policies: Mapping[str, RuntimeMemoryPolicy]

    def __post_init__(self) -> None:
        if not isinstance(self.source_path, str) or not self.source_path:
            raise ValueError("runtime memory policy source_path must be non-empty")
        if (not isinstance(self.source_sha256, str)
                or len(self.source_sha256) != 64
                or any(character not in "0123456789abcdef"
                       for character in self.source_sha256)):
            raise ValueError(
                "runtime memory policy source_sha256 must be a lowercase SHA256")
        if not isinstance(self.policies, Mapping) or not self.policies:
            raise ValueError("runtime memory policy requires scheduler pools")
        normalized = dict(self.policies)
        for pool_name, policy in normalized.items():
            if not isinstance(pool_name, str) or not pool_name:
                raise ValueError(
                    "runtime memory policy keys must be non-empty strings")
            if not isinstance(policy, RuntimeMemoryPolicy):
                raise TypeError(
                    "runtime memory policy values must be RuntimeMemoryPolicy")
            if policy.pool_name != pool_name:
                raise ValueError(
                    f"runtime policy key {pool_name!r} disagrees with "
                    f"pool_name {policy.pool_name!r}")
        object.__setattr__(self, "policies", MappingProxyType(normalized))

    def policy_for_pool(self, pool_name: str) -> RuntimeMemoryPolicy:
        if pool_name not in self.policies:
            raise ValueError(
                f"runtime memory policy has no scheduler pool {pool_name!r}")
        return self.policies[pool_name]

    def validate_scheduler_pools(self, pool_names: Iterable[str]) -> None:
        normalized = tuple(pool_names)
        if (not normalized
                or any(not isinstance(name, str) or not name
                       for name in normalized)):
            raise ValueError(
                "runtime memory scheduler pools must be non-empty strings")
        if len(normalized) != len(set(normalized)):
            raise ValueError("runtime memory scheduler pool names must be unique")
        expected = set(self.policies)
        actual = set(normalized)
        if actual != expected:
            raise ValueError(
                "runtime memory policy must cover scheduler pools exactly: "
                f"missing={sorted(actual - expected)}, "
                f"unexpected={sorted(expected - actual)}")


def _unprojected_activation_policy(policy: RuntimeMemoryPolicy) -> bool:
    """Only unmeasured scenario inputs may survive a change in expert placement."""
    utilization = policy.gpu_memory_utilization_provenance
    if (policy.reserve_scope != _UNVERIFIED_RESERVE_SCOPE
            or policy.runtime_visible_hbm_bytes is not None
            or utilization.source_kind != "runtime_configuration" or utilization.source_sha256 is not None):
        return False
    for reserve in policy.non_kv_reserves:
        if reserve.provenance.source_sha256 is not None:
            return False
        if reserve.kind == "activation":
            if reserve.bytes or reserve.provenance.source_kind != "framework_source":
                return False
        elif reserve.provenance.source_kind != "runtime_configuration":
            return False
    return True


def bind_cache_block_size(policy, block_tokens):
    _require_integer("kv_block_size_tokens", block_tokens, positive=True)
    if block_tokens == policy.binding.kv_block_size_tokens:
        return policy
    return replace(policy, binding=replace(policy.binding, kv_block_size_tokens=block_tokens),
        reserve_scope=_UNVERIFIED_RESERVE_SCOPE, completeness_assertion=_UNVERIFIED_COMPLETENESS)


def bind_pool_projection_weights(policy, model, pool, distributed):
    deltas = projection_weight_deltas(model, pool, distributed)
    if not deltas:
        return policy
    return replace(policy, projection_weight_delta_by_rank=deltas,
        reserve_scope=_UNVERIFIED_RESERVE_SCOPE, completeness_assertion=_UNVERIFIED_COMPLETENESS)


def _adjust_projection_residency(rows, deltas):
    if not deltas:
        return rows
    return tuple(replace(row, decoder_layer_bytes=row.decoder_layer_bytes + delta)
                 for row, delta in zip(rows, deltas, strict=True))


_VLLM030_UTILIZATION_PERCENT = 92  # vLLM 0.30.0 CacheConfig.gpu_memory_utilization


def _source_chunked_prefill(scheduler):
    if "enable_chunked_prefill" not in scheduler:
        raise ValueError("startup requires resolved scheduler.enable_chunked_prefill")
    enabled = scheduler["enable_chunked_prefill"]
    if type(enabled) is not bool:
        raise TypeError("scheduler.enable_chunked_prefill must be boolean")
    return enabled


def source_profile_limits(model, scheduler):
    """Resolve vLLM SchedulerConfig defaults for a conditional profile."""
    context = scheduler["max_model_len"] or model.max_position_embeddings
    tokens = scheduler["max_batched_tokens"] or 2048
    # One state block must cover an entire unchunked hybrid request.
    if model.kimi_k3_semantics is not None and scheduler["max_model_len"] is None:
        context = min(context, tokens)
    if not _source_chunked_prefill(scheduler) and scheduler["max_batched_tokens"] is None:
        tokens = max(tokens, context)
    requests = scheduler["max_requests"] or min(128, tokens)
    return dict(max_model_len=context, max_batched_tokens=tokens, max_requests=requests)


def validate_startup_floors(model, pool, device, *, deployment, distributed, scheduler, inventory,
                            routed_floors, workspace):
    """Reject independently known deficits before collecting caller liveness."""
    physical = device.resource_by_role("dram").size_bytes
    if inventory is not None:
        available = physical * _VLLM030_UTILIZATION_PERCENT // 100
        for rank, row in zip(pool.ranks, inventory, strict=True):
            if sum(row.values()) >= available:
                error = ValueError(f"{pool.name} rank {rank}: V4.1 post-load weights {row['parameter_bytes']} + "
                    f"device buffers and tables {row['buffer_bytes'] + row['engram_table_bytes']} "
                    f"leave no KV capacity in utilized HBM {available} bytes before temporary storage "
                    f"(required {sum(row.values())} bytes, deficit {sum(row.values()) - available} bytes)")
                error.memory_budget = {pool.name: pool_memory_budget(model, pool, device,
                    deployment=deployment, distributed=distributed, scheduler=scheduler,
                    policy=None, evidence=dict(source_profile_inputs=dict(v41_storage_by_rank=inventory)),
                    kv_limit=None, block_tokens=None, utilized_bytes=available)}
                raise error
    if workspace is not None and workspace.common_temporary >= physical:
        raise ValueError(f"{pool.name}: hybrid workspace bound leaves no physical HBM at "
                         f"{scheduler['max_batched_tokens']} rows")
    for rank, count, packed in routed_floors:
        if packed >= physical:
            raise ValueError(f"{pool.name} rank {rank}: K3 routed MXFP4 values alone require {packed} bytes "
                             f"for {count} experts, leaving no KV in physical HBM "
                             f"{physical} bytes (excess >= {packed - physical} bytes)")


def derive_source_pool_policy(model, pool, *, deployment, scheduler, hardware_path, model_execution_version,
                              declared: startup.StartupStorage, replay_only=False):
    """Apply scheduler page semantics and utilization to an already resolved storage declaration."""
    if not isinstance(declared, startup.StartupStorage):
        raise TypeError("derived capacity requires declared worker storage")
    cfg = pool.parallel_plan.config
    version = scheduler["version"]
    hybrid = (model.attention_layout == "hybrid_kda_mla" and version == "0.30.0"
              and model_execution_version == "vllm_0_30_0" and pool.role == deployment == "colocated"
              and model.config_extraction_path == "text_config" and not replay_only)
    block_fp8 = uses_block_fp8_startup(model)
    ordinary_mla = (model.attention_layout in ("mla", "dsa_mla", "dsv4_sparse_mla") and not block_fp8
                    and (version == "0.30.0" or model_execution_version == "vllm_0_27_1"))
    if (scheduler["backend"] != "vllm" or version not in ("0.11.0", "0.30.0")
            or model.attention_layout != "standard_gqa" and not (block_fp8 or ordinary_mla or hybrid)):
        raise MissingPoolMemoryPolicy(f"{pool.name}: no runtime memory policy or applicable startup source")
    outer = (0 if replay_only and model.attention_layout == "dsv4_sparse_mla"
             else outer_model_parameter_bytes(model, cfg, version))
    context, tokens, requests = (scheduler[k] for k in ("max_model_len", "max_batched_tokens", "max_requests"))
    if hybrid and not _source_chunked_prefill(scheduler) and tokens < context:
        raise ValueError(f"unchunked prefill requires max_batched_tokens={tokens} to cover max_model_len={context}")
    tp = cfg.tensor_parallel_size
    layer_partition = declared.layer_partition
    storage = () if declared.by_rank is None else declared.by_rank
    profile, uncovered = declared.source, declared.uncovered
    if declared.by_rank is None and not (replay_only or block_fp8):
        raise ValueError(f"{pool.name}: normal capacity requires declared startup storage")
    if declared.by_rank is not None and len(storage) != len(pool.ranks):
        raise ValueError(f"{pool.name}: startup storage must cover each physical rank")
    if cfg.context_parallel_size > 1 and (hybrid or model.attention_layout == "dsv4_sparse_mla"):
        uncovered = (*uncovered, "native GPU PCP manager, block tables and provider-private communication storage")
    hardware_digest = hashlib.sha256(hardware_path.read_bytes()).hexdigest()
    block_tokens = (context if hybrid else FLASH_MLA_FP8_BLOCK_TOKENS if block_fp8
                    else 256 if model.attention_layout == "dsv4_sparse_mla" else VLLM_DEFAULT_BLOCK_TOKENS)
    binding = RuntimeMemoryPolicyBinding(pool.hardware_id, hardware_digest, model.config_sha256,
        deployment, pool.role, tp, cfg.pipeline_parallel_size, cfg.expert_parallel_size,
        context, tokens, requests, block_tokens,
        cfg.data_parallel_size, cfg.context_parallel_size, layer_partition)
    utilization = CapacityEvidence("framework_source", f"vLLM {version} CacheConfig.gpu_memory_utilization", None)
    source = CapacityEvidence("framework_source", f"{model_execution_version} {profile}, "
        "per-rank retained storage and peak temporary storage excluding weights and cache", None)
    unknown = CapacityEvidence("framework_source", "outside the source storage sweep, no independent bytes "
        "charged or observed", None)
    sizes = (dict(framework=max(row[0] for row in storage), activation=max(row[1] for row in storage))
             if storage else {})
    reserves = tuple(RuntimeMemoryReserve(kind, sizes[kind], source) if kind in sizes
                     else RuntimeMemoryReserve(kind, 0, unknown) for kind in sorted(_REQUIRED_RESERVE_KINDS))
    policy = RuntimeMemoryPolicy(pool.name, binding, _VLLM030_UTILIZATION_PERCENT if version == "0.30.0" else 90, 100,
        utilization, reserves, _UNVERIFIED_RESERVE_SCOPE, _UNVERIFIED_COMPLETENESS,
        source_storage_by_rank=storage, replay_only=replay_only, implementation=declared.implementation)
    evidence = dict(path=str(hardware_path.resolve()), sha256=hardware_digest, original_pool=pool.name,
        original_status=policy.evidence_status, original_binding=asdict(binding), original_aggregate_reserve=False,
        original_non_kv_bytes=policy.non_kv_reserve_bytes, source_storage_by_rank=storage,
        source_program=profile, model_execution_version=model_execution_version,
        scope=("explicit replay only, unknown startup reserves excluded" if replay_only else
               "conditional source storage, hardware configuration digest, no startup observation"),
        defaults=f"vLLM {version} SchedulerConfig, CacheConfig and "
            + ("one Mamba state block per request, native MLA pages" if hybrid else
               "FlashMLA page" if block_fp8 else "mixed sparse native pages"
               if model.attention_layout == "dsv4_sparse_mla" else "ordinary platform page"),
        uncovered=uncovered, normal_capacity_accepted=False)
    evidence.update(declared.evidence())
    if outer:
        evidence.update(outer_parameters_per_rank_bytes=outer,
            outer_loader="vLLM 0.30 KimiK25 active vision_chunk, weights TP, no offload on every PP stage",
            uncovered=uncovered + ("vision runtime buffers", "provider post-load repacking"))
    return policy, evidence


def select_pool_memory_policy(configs, *, model: ModelConfig, pool, deployment: str,
                              max_model_len: int | None = None, max_batched_tokens: int | None = None,
                              max_requests: int | None = None):
    """Select a source by physical binding, never file name or pool order.

    Replicas have independent allocations. A GQA engine can reuse a whole
    model reserve for a P, D or Attention instance, or a smaller shard. We keep the
    entire per-rank reserve and recompute residency, layer ownership and KV.
    This is an assumption, not a measurement of the new runtime. Source
    projected DSA instances may use equivalent P/D inputs for colocation.
    An explicitly configured aggregate reserve has no shape-specific byte
    observations. A colocated envelope may be applied independently to
    complete target replicas, including the two phases of PD. Keep the
    original amount per rank and recompute residency, workspaces and
    allocator backing at each endpoint. Role-specific measurements never
    become generic envelopes.
    """
    parallel = pool.parallel_plan.config
    shape = (parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.expert_parallel_size,
             parallel.data_parallel_size, parallel.context_parallel_size)
    matches = []
    for config in configs:
        for original in config.policies.values():
            binding = original.binding
            if (binding.hardware_id != pool.hardware_id or binding.model_config_sha256 != model.config_sha256):
                continue
            # Context storage can be reprojected. Batch and request limits
            # bound the applicability of the captured non-KV reserves.
            if ((max_batched_tokens is not None and max_batched_tokens > binding.max_batched_tokens)
                    or (max_requests is not None and max_requests > binding.max_requests)):
                continue
            same_role = (binding.deployment, binding.worker_role) == (deployment, pool.role)
            same_shape = shape == (binding.tensor_parallel_size, binding.pipeline_parallel_size,
                binding.expert_parallel_size, binding.data_parallel_size, binding.context_parallel_size)
            # A text-only aggregate from a different placement cannot
            # establish the outer loader's storage. Orthogonal EP workers
            # also have no counterpart in a measured shared-axis policy.
            if (not same_shape and original.aggregate_reserve_assumption
                    and model.config_extraction_path != "$" and model.attention_layout == "mla"):
                continue
            block_projection = (uses_block_fp8_startup(model)
                and binding.pipeline_layer_partition is None and _unprojected_activation_policy(original))
            if (parallel.independent_expert_axis and parallel.enable_expert_parallel
                    and not (original.aggregate_reserve_assumption or block_projection)):
                continue
            whole_model = (binding.deployment, binding.worker_role) == ("colocated", "colocated")
            gqa = (model.attention_layout == "standard_gqa" and whole_model
                   and pool.role in ("colocated", "prefill", "decode", "attention",
                                     "prefill-attention", "decode-attention"))
            projected_dsa = (model.attention_layout == "dsa_mla" and model.weight_dtype == "fp8"
                and deployment == "colocated" and binding.deployment == "pd_disagg"
                and binding.worker_role in ("prefill", "decode"))
            aggregate = (whole_model and original.aggregate_reserve_assumption
                         and binding.pipeline_layer_partition is None
                         and (same_role or deployment == "pd_disagg" and pool.role in ("prefill", "decode")))
            if not same_role and not (gqa or projected_dsa or aggregate):
                continue
            # Only carry placement-independent declarations. Recompute
            # weights, activation, workspace and page ownership on this pool.
            if uses_block_fp8_startup(model) and not block_projection and (
                    not same_shape or not same_role or parallel.independent_expert_axis):
                continue
            if not same_shape and not aggregate and not block_projection and not (gqa and binding.pipeline_parallel_size == 1
                    and binding.tensor_parallel_size <= parallel.tensor_parallel_size
                    and binding.data_parallel_size == binding.context_parallel_size == 1
                    and binding.expert_parallel_size <= parallel.expert_parallel_size):
                continue
            if binding.pipeline_layer_partition is not None:
                mapping = pool.parallel_plan.layer_to_pipeline_stage
                if binding.pipeline_layer_partition != tuple(mapping.count(i) for i in range(shape[1])):
                    continue
            # An exact runtime beats a projection. When two input files
            # describe the same placement prefer the smaller sufficient
            # context. Contradictory evidence at equal priority is an error.
            limit = binding.max_model_len
            priority = (same_role, same_shape, binding.tensor_parallel_size == shape[0],
                        binding.expert_parallel_size == shape[2], original.pool_name == pool.name,
                        max_model_len is None or limit >= max_model_len, -limit)
            matches.append((priority, config, original))
    if not matches:
        raise MissingPoolMemoryPolicy(f"{pool.name}: no runtime memory policy for {model.model_id or model.model_type} "
                         f"(model SHA256 {model.config_sha256}) on deployment.hardware={pool.hardware_id} "
                         f"with TP/PP/EP/DP/CP={shape}, role={pool.role}, max_batched_tokens={max_batched_tokens}, "
                         f"max_requests={max_requests}")
    best = max(priority for priority, _, _ in matches)
    selected = [(config, original) for priority, config, original in matches if priority == best]

    def derive(original):
        stages = pool_layer_partition(model, pool)
        binding = replace(original.binding, deployment=deployment, worker_role=pool.role,
            pipeline_layer_partition=stages if stages is not None else original.binding.pipeline_layer_partition,
            tensor_parallel_size=shape[0], pipeline_parallel_size=shape[1], expert_parallel_size=shape[2],
            data_parallel_size=shape[3], context_parallel_size=shape[4])
        if binding == original.binding and not parallel.independent_expert_axis:
            return replace(original, pool_name=pool.name)
        return replace(original, pool_name=pool.name, binding=binding,
                       reserve_scope=_UNVERIFIED_RESERVE_SCOPE, completeness_assertion=_UNVERIFIED_COMPLETENESS)

    # A projected policy can be an annotated copy of the original
    # evidence. Prefer the verified source only for identical projections
    # with matching evidence hashes. Never collapse distinct byte budgets.
    def pinned_values(policy, *, parent_digest=None):
        # An inherited envelope may pin the complete parent file instead of
        # each item's source. Compare all values and evidence kinds either way.
        def evidence(item):
            digest = item.source_sha256 if parent_digest is None else parent_digest
            return item if digest is None else replace(item, source_reference=digest, source_sha256=digest)

        return replace(policy, gpu_memory_utilization_provenance=evidence(policy.gpu_memory_utilization_provenance),
            non_kv_reserves=tuple(replace(row, provenance=evidence(row.provenance)) for row in policy.non_kv_reserves))

    selected.sort(key=lambda pair: pair[1].reserve_scope != _VERIFIED_RESERVE_SCOPE)
    source, original = selected[0]
    projected = derive(original)
    for _, other in selected[1:]:
        candidate = derive(other)
        if candidate == projected:
            continue
        if original.reserve_scope != other.reserve_scope:
            pinned = pinned_values(candidate)
            if pinned == pinned_values(projected):
                continue
            if (len(source.policies) == 1
                    and pinned == pinned_values(projected, parent_digest=source.source_sha256)):
                continue
        raise ValueError(f"{pool.name}: ambiguous runtime memory policy evidence for placement {shape}")
    return source, original, projected


@dataclass(frozen=True)
class KVCapacityRankBudget:
    """Analytical byte accounting for one physical model rank."""

    rank: int
    tensor_parallel_rank: int
    pipeline_parallel_rank: int
    expert_parallel_rank: int
    layer_start: int
    layer_end: int
    physical_hbm_bytes: int
    utilized_hbm_bytes: int
    model_weight_resident_bytes: int
    non_kv_reserve_bytes: int
    available_kv_bytes: int
    data_parallel_rank: int = 0
    context_parallel_rank: int = 0
    withheld_kv_bytes: int = 0

    def __post_init__(self) -> None:
        for name in (
                "rank", "tensor_parallel_rank", "pipeline_parallel_rank",
                "expert_parallel_rank", "layer_start", "layer_end",
                "physical_hbm_bytes", "utilized_hbm_bytes",
                "model_weight_resident_bytes", "non_kv_reserve_bytes",
                "available_kv_bytes", "data_parallel_rank", "context_parallel_rank", "withheld_kv_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"rank budget {name} must be an integer")
            if value < 0:
                raise ValueError(f"rank budget {name} cannot be negative")
        if self.available_kv_bytes != (
                self.utilized_hbm_bytes
                - self.model_weight_resident_bytes
                - self.non_kv_reserve_bytes - self.withheld_kv_bytes):
            raise ValueError("rank available KV bytes disagree with components")
        if self.layer_end <= self.layer_start:
            raise ValueError("rank budget layer range must be non-empty")
        if self.utilized_hbm_bytes > self.physical_hbm_bytes:
            raise ValueError("rank utilized HBM bytes exceed physical HBM")
        if self.available_kv_bytes <= 0:
            raise ValueError("rank available KV bytes must be positive")

    def allocation_manifest(self, physical_rank: int, allocated_bytes: int) -> dict[str, int]:
        """Reconcile native backing, user limits and physical HBM without double charging."""
        _require_integer("physical rank", physical_rank, positive=False)
        _require_integer("native backing bytes", allocated_bytes, positive=True)
        if allocated_bytes > self.available_kv_bytes:
            raise ValueError(f"rank {physical_rank}: native KV backing exceeds its normal rank budget")
        unused = self.available_kv_bytes - allocated_bytes
        return dict(asdict(self), physical_rank=physical_rank, native_kv_backing_bytes=allocated_bytes,
                    remaining_kv_bytes=unused, physical_hbm_remaining_bytes=(
                        self.physical_hbm_bytes - self.utilized_hbm_bytes + self.withheld_kv_bytes + unused))


@dataclass(frozen=True)
class KVCapacityPlan:
    """Resolved capacity consumed by one native framework scheduler.

    kv_block_bytes is the maximum physical allocation row across workers.
    Native0.30 hybrid PP workers may have different rows and still share a
    Scheduler block count. Exact per-worker arenas remain in native receipts;
    this conservative scalar need not equal the representative token block
    size times logical kv_bytes_per_token.
    """

    pool_name: str
    source_mode: str
    kv_block_size_tokens: int
    kv_bytes_per_token: int
    kv_block_bytes: int
    num_kv_blocks: int
    hardware_id: Optional[str]
    model_config_sha256: Optional[str]
    tensor_parallel_size: Optional[int]
    pipeline_parallel_size: Optional[int]
    expert_parallel_size: Optional[int]
    worker_role: Optional[str]
    rank_budgets: tuple[KVCapacityRankBudget, ...]
    native_allocation: Optional[VLLMKVAllocation]
    v4_weight_storage_profile: str | None = None
    data_parallel_size: int = 1
    native_allocations: tuple[VLLMKVAllocation, ...] = ()
    context_parallel_size: int = 1
    pipeline_layer_partition: tuple[int, ...] | None = None
    ascend_018_cache_block_size: Ascend018CacheBlockSize | None = None
    independent_expert_axis: bool = False

    @property
    def cache_replication_width(self):
        """Physical copies of one native TP lane, sharing a single block table."""
        return self.expert_parallel_size if self.independent_expert_axis else 1

    def native_backing_bytes(self, budget: KVCapacityRankBudget) -> int:
        """CP replicas have complete caches, each DP replica owns one receipt."""
        if budget.rank >= len(self.rank_budgets) or self.rank_budgets[budget.rank] != budget:
            raise ValueError("native KV backing requires a rank from this capacity plan")
        receipt = self.native_allocations[budget.data_parallel_rank]
        worker = budget.pipeline_parallel_rank * self.tensor_parallel_size + budget.tensor_parallel_rank
        return receipt.worker_allocated_tensor_bytes[worker]

    def __post_init__(self) -> None:
        if type(self.independent_expert_axis) is not bool or (
                self.independent_expert_axis and self.source_mode != "analytical"):
            raise ValueError("an independent expert axis requires analytical rank budgets")
        refresh = self.ascend_018_cache_block_size
        if refresh is not None and (not isinstance(refresh, Ascend018CacheBlockSize)
                or self.kv_block_size_tokens != refresh.effective_tokens
                or self.source_mode == "analytical" and self.hardware_id != "ascend_910b"):
            raise ValueError("Ascend cache configuration disagrees with the physical KV capacity")
        _require_integer("data_parallel_size", self.data_parallel_size, positive=True)
        _require_integer("context_parallel_size", self.context_parallel_size, positive=True)
        if self.pipeline_layer_partition is not None and (not isinstance(self.pipeline_layer_partition, tuple)
                or self.source_mode != "analytical" or self.pipeline_parallel_size is None
                or len(self.pipeline_layer_partition) != self.pipeline_parallel_size
                or any(type(count) is not int or count < 1 for count in self.pipeline_layer_partition)):
            raise ValueError("capacity pipeline partition requires one positive integer per PP stage")
        if self.native_allocations == () and self.native_allocation is not None:
            object.__setattr__(self, "native_allocations", (self.native_allocation,))
        if (not isinstance(self.native_allocations, tuple)
                or any(not isinstance(allocation, VLLMKVAllocation) for allocation in self.native_allocations)):
            raise TypeError("capacity native allocations must contain actual allocator receipts")
        if not isinstance(self.pool_name, str) or not self.pool_name:
            raise ValueError("KV capacity plan pool_name must be non-empty")
        if self.source_mode not in (
                "analytical", "debug_explicit_block_count"):
            raise ValueError(
                f"unknown KV capacity source_mode: {self.source_mode!r}")
        if self.v4_weight_storage_profile is not None and (
                not matches_v4_storage(self.hardware_id, self.v4_weight_storage_profile) or self.source_mode != "analytical"
                or self.native_allocation is None
                or self.native_allocation.version != "0.30.0"):
            raise ValueError("V4 storage profile requires matching hardware and analytical native 0.30 capacity")
        for name in (
                "kv_block_size_tokens", "kv_bytes_per_token",
                "kv_block_bytes", "num_kv_blocks"):
            _require_integer(name, getattr(self, name), positive=True)
        source_mixed_pool = (self.source_mode == "analytical"
            and (self.model_config_sha256 in (KIMI_K3_CONFIG_SHA256, KIMI_K31_PRO_CONFIG_SHA256) or self.v4_weight_storage_profile is not None))
        if self.kv_block_bytes != self.kv_block_size_tokens * self.kv_bytes_per_token or source_mixed_pool:
            allocation = self.native_allocation
            if (allocation is None or allocation.version != "0.30.0"
                    or allocation.kv_spec_type not in ("UniformTypeKVCacheSpecs", "MambaSpec")):
                raise ValueError("KV capacity block bytes disagree with token geometry or native shared-pool arena")
            if source_mixed_pool:
                rows = tuple(divmod(size, receipt.num_kv_blocks) for receipt in self.native_allocations
                    for size in receipt.worker_allocated_tensor_bytes)
                if (not rows or any(row <= 0 or remainder for row, remainder in rows)
                        or any(receipt.version != "0.30.0" or receipt.kv_spec_type not in (
                            "UniformTypeKVCacheSpecs", "MambaSpec") for receipt in self.native_allocations)
                        or max(row for row, _ in rows) != self.kv_block_bytes):
                    raise ValueError("KV capacity block bytes disagree with token geometry or native shared-pool arena")
            elif (allocation.num_kv_blocks != self.num_kv_blocks or not allocation.worker_allocated_tensor_bytes
                    or any(size != self.num_kv_blocks * self.kv_block_bytes for size in allocation.worker_allocated_tensor_bytes)):
                raise ValueError("KV capacity block bytes disagree with token geometry or native shared-pool arena")
        if self.source_mode == "analytical":
            if (not self.rank_budgets
                    or self.native_allocation is None
                    or not self.native_allocations
                    or min(allocation.num_kv_blocks for allocation in self.native_allocations) != self.num_kv_blocks
                    or len(self.native_allocations) != self.data_parallel_size
                    or self.native_allocations[0] != self.native_allocation):
                raise ValueError(
                    "analytical KV capacity requires rank budgets and the "
                    "matching native allocation")
            if any(value is None for value in (
                    self.hardware_id, self.model_config_sha256,
                    self.tensor_parallel_size, self.pipeline_parallel_size,
                    self.expert_parallel_size, self.worker_role)):
                raise ValueError(
                    "analytical KV capacity requires all bound identities")
            if (not isinstance(self.hardware_id, str) or not self.hardware_id
                    or not isinstance(self.worker_role, str)
                    or not self.worker_role):
                raise ValueError(
                    "analytical KV capacity identities must be non-empty")
            if (not isinstance(self.model_config_sha256, str)
                    or len(self.model_config_sha256) != 64
                    or any(character not in "0123456789abcdef"
                           for character in self.model_config_sha256)):
                raise ValueError(
                    "analytical KV capacity model identity must be a SHA256")
            for name in (
                    "tensor_parallel_size", "pipeline_parallel_size",
                    "expert_parallel_size"):
                _require_integer(name, getattr(self, name), positive=True)
            width = self.cache_replication_width
            expected_rank_count = (self.tensor_parallel_size * self.pipeline_parallel_size
                * self.context_parallel_size * self.data_parallel_size * width)
            if len(self.rank_budgets) != expected_rank_count:
                raise ValueError(
                    "analytical KV capacity rank count disagrees with DP x PP x PCP x TP")
            if tuple(budget.rank for budget in self.rank_budgets) != tuple(
                    range(expected_rank_count)):
                raise ValueError(
                    "analytical KV capacity ranks must be contiguous and "
                    "ordered")
            for budget in self.rank_budgets:
                lane, expert = divmod(budget.rank, width)
                lane, expected_tp_rank = divmod(lane, self.tensor_parallel_size)
                lane, expected_cp_rank = divmod(lane, self.context_parallel_size)
                expected_dp_rank, expected_pp_rank = divmod(lane, self.pipeline_parallel_size)
                expected_ep_rank = (expert if self.independent_expert_axis or self.expert_parallel_size == 1
                    else (expected_dp_rank * self.context_parallel_size + expected_cp_rank)
                    * self.tensor_parallel_size + expected_tp_rank)
                if self.pipeline_layer_partition is not None:
                    expected_start = sum(self.pipeline_layer_partition[:expected_pp_rank])
                    if (budget.layer_start, budget.layer_end) != (expected_start,
                            expected_start + self.pipeline_layer_partition[expected_pp_rank]):
                        raise ValueError("capacity rank budget disagrees with its explicit pipeline partition")
                if (budget.tensor_parallel_rank != expected_tp_rank
                        or budget.pipeline_parallel_rank != expected_pp_rank
                        or budget.data_parallel_rank != expected_dp_rank
                        or budget.context_parallel_rank != expected_cp_rank
                        or budget.expert_parallel_rank != expected_ep_rank):
                    raise ValueError(
                        "analytical KV capacity rank coordinates disagree "
                        "with TP/PP/EP")
            if (not self.independent_expert_axis and self.expert_parallel_size not in (
                    1, self.tensor_parallel_size * self.data_parallel_size * self.context_parallel_size)):
                raise ValueError(
                    "analytical KV capacity supports EP disabled or EP=TP x DP x PCP")
            if any(len(allocation.worker_num_kv_blocks) != self.tensor_parallel_size * self.pipeline_parallel_size
                    for allocation in self.native_allocations):
                raise ValueError(
                    "native KV allocation worker count disagrees with TP x PP")
        elif self.source_mode == "debug_explicit_block_count":
            if (self.rank_budgets or self.data_parallel_size != 1 or self.context_parallel_size != 1
                    or self.native_allocations != (() if self.native_allocation is None else (self.native_allocation,))):
                raise ValueError(
                    "debug explicit capacity cannot claim analytical rank budgets")
            if self.native_allocation is not None and (
                    self.native_allocation.version != "0.30.0"
                    or self.native_allocation.num_kv_blocks != self.num_kv_blocks
                    or any(size != self.num_kv_blocks * self.kv_block_bytes
                        for size in self.native_allocation.worker_allocated_tensor_bytes)):
                raise ValueError("debug native allocation disagrees with its explicit shared-pool geometry")
            if any(value is not None for value in (
                    self.hardware_id, self.model_config_sha256,
                    self.tensor_parallel_size, self.pipeline_parallel_size,
                    self.expert_parallel_size, self.worker_role)):
                raise ValueError(
                    "debug explicit capacity cannot claim analytical bindings")
        else:
            raise AssertionError("validated KV capacity mode disappeared")


def _load_provenance(raw: object, label: str) -> CapacityEvidence:
    if not isinstance(raw, dict):
        raise TypeError(f"{label} must be a mapping")
    if set(raw) != _PROVENANCE_FIELDS:
        raise ValueError(
            f"{label} fields must be exactly {sorted(_PROVENANCE_FIELDS)}")
    return CapacityEvidence(
        source_kind=raw["source_kind"],
        source_reference=raw["source_reference"],
        source_sha256=raw["source_sha256"],
    )


def load_runtime_memory_policy(
    path: str | Path,
) -> RuntimeMemoryPolicyConfig:
    """Load a complete, provenance-bearing runtime memory policy."""

    source_path = Path(path)
    payload = source_path.read_bytes()
    raw = json.loads(payload, object_pairs_hook=_reject_duplicate_json_keys)
    if not isinstance(raw, dict):
        raise TypeError("runtime memory policy root must be a mapping")
    expected_root_fields = {"schema_version", "scheduler_pools"}
    if set(raw) != expected_root_fields:
        raise ValueError(
            "runtime memory policy fields must be exactly "
            f"{sorted(expected_root_fields)}, got {sorted(raw)}")
    _require_integer("schema_version", raw["schema_version"], positive=True)
    if raw["schema_version"] != 2:
        raise ValueError("runtime memory policy schema_version must be 2")
    entries = raw["scheduler_pools"]
    if not isinstance(entries, list) or not entries:
        raise TypeError(
            "runtime memory policy scheduler_pools must be a non-empty list")
    policies = {}
    for index, entry in enumerate(entries):
        label = f"runtime memory policy scheduler_pools[{index}]"
        if not isinstance(entry, dict):
            raise TypeError(f"{label} must be a mapping")
        if not _POLICY_FIELDS <= set(entry) or set(entry) - _POLICY_FIELDS - _OPTIONAL_POLICY_FIELDS:
            raise ValueError(
                f"{label} fields require {sorted(_POLICY_FIELDS)}, "
                f"optional {sorted(_OPTIONAL_POLICY_FIELDS)}; got {sorted(entry)}")
        visible_bytes = visible_provenance = None
        if "runtime_visible_hbm" in entry:
            visible = entry["runtime_visible_hbm"]
            if not isinstance(visible, dict):
                raise TypeError(f"{label}.runtime_visible_hbm must be a mapping")
            if set(visible) != _VISIBLE_HBM_FIELDS:
                raise ValueError(f"{label}.runtime_visible_hbm fields must be exactly {sorted(_VISIBLE_HBM_FIELDS)}")
            visible_bytes = _require_integer("runtime_visible_hbm bytes", visible["bytes"], positive=True)
            visible_provenance = _load_provenance(visible["provenance"], f"{label}.runtime_visible_hbm.provenance")
        utilization = entry["gpu_memory_utilization"]
        if not isinstance(utilization, dict):
            raise TypeError(f"{label}.gpu_memory_utilization must be a mapping")
        if set(utilization) != _UTILIZATION_FIELDS:
            raise ValueError(
                f"{label}.gpu_memory_utilization fields must be exactly "
                f"{sorted(_UTILIZATION_FIELDS)}")
        binding_raw = entry["binding"]
        if not isinstance(binding_raw, dict):
            raise TypeError(f"{label}.binding must be a mapping")
        if not _BINDING_FIELDS <= set(binding_raw) or set(binding_raw) - _BINDING_FIELDS - {"data_parallel_size", "context_parallel_size", "pipeline_layer_partition"}:
            raise ValueError(
                f"{label}.binding fields must be exactly "
                f"{sorted(_BINDING_FIELDS)}")
        reserves_raw = entry["non_kv_reserves"]
        if not isinstance(reserves_raw, list):
            raise TypeError(f"{label}.non_kv_reserves must be a list")
        reserves = []
        for reserve_index, reserve_raw in enumerate(reserves_raw):
            reserve_label = f"{label}.non_kv_reserves[{reserve_index}]"
            if not isinstance(reserve_raw, dict):
                raise TypeError(f"{reserve_label} must be a mapping")
            if set(reserve_raw) != _RESERVE_FIELDS:
                raise ValueError(
                    f"{reserve_label} fields must be exactly "
                    f"{sorted(_RESERVE_FIELDS)}")
            reserves.append(RuntimeMemoryReserve(
                kind=reserve_raw["kind"],
                bytes=reserve_raw["bytes"],
                provenance=_load_provenance(
                    reserve_raw["provenance"],
                    f"{reserve_label}.provenance",
                ),
            ))
        if "pipeline_layer_partition" in binding_raw:
            declared = binding_raw["pipeline_layer_partition"]
            if declared is not None and not isinstance(declared, list):
                raise TypeError("runtime policy pipeline_layer_partition must be a list or null")
            binding_raw = {**binding_raw, "pipeline_layer_partition": None if declared is None else tuple(declared)}
        policy = RuntimeMemoryPolicy(
            pool_name=entry["pool_name"],
            binding=RuntimeMemoryPolicyBinding(**binding_raw),
            gpu_memory_utilization_numerator=utilization["numerator"],
            gpu_memory_utilization_denominator=utilization["denominator"],
            gpu_memory_utilization_provenance=_load_provenance(
                utilization["provenance"],
                f"{label}.gpu_memory_utilization.provenance",
            ),
            non_kv_reserves=tuple(reserves),
            reserve_scope=entry["reserve_scope"],
            completeness_assertion=entry["completeness_assertion"],
            runtime_visible_hbm_bytes=visible_bytes, runtime_visible_hbm_provenance=visible_provenance,
        )
        if policy.pool_name in policies:
            raise ValueError(
                f"duplicate runtime memory policy pool_name: "
                f"{policy.pool_name!r}")
        policies[policy.pool_name] = policy
    return RuntimeMemoryPolicyConfig(
        source_path=str(source_path.resolve()),
        source_sha256=hashlib.sha256(payload).hexdigest(),
        policies=policies,
    )


def runtime_memory_policy_payload(policies: tuple[RuntimeMemoryPolicy, ...]) -> dict[str, object]:
    """Serialize the existing policy schema, including generated candidates."""
    if not isinstance(policies, tuple) or not policies or any(not isinstance(p, RuntimeMemoryPolicy) for p in policies):
        raise TypeError("runtime policy payload requires explicit RuntimeMemoryPolicy objects")
    if any(p.source_storage_by_rank or p.projection_weight_delta_by_rank or p.replay_only for p in policies):
        raise ValueError("a per-rank projection cannot be written as a uniform runtime policy")
    if len({p.pool_name for p in policies}) != len(policies):
        raise ValueError("runtime policy payload cannot repeat a scheduler pool")
    return {"schema_version": 2, "scheduler_pools": [{
        "pool_name": policy.pool_name, "binding": {key: list(value) if key == "pipeline_layer_partition" and value is not None else value
            for key, value in asdict(policy.binding).items()
            if (key not in ("data_parallel_size", "context_parallel_size") or value != 1)
                and (key != "pipeline_layer_partition" or value is not None)},
        "gpu_memory_utilization": {"numerator": policy.gpu_memory_utilization_numerator,
            "denominator": policy.gpu_memory_utilization_denominator,
            "provenance": asdict(policy.gpu_memory_utilization_provenance)},
        "non_kv_reserves": [asdict(reserve) for reserve in policy.non_kv_reserves],
        "reserve_scope": policy.reserve_scope, "completeness_assertion": policy.completeness_assertion,
        **({"runtime_visible_hbm": {"bytes": policy.runtime_visible_hbm_bytes,
            "provenance": asdict(policy.runtime_visible_hbm_provenance)}}
            if policy.runtime_visible_hbm_bytes is not None else {}),
    } for policy in policies]}


def project_native_model_loading_policy(
    policy: RuntimeMemoryPolicy, *, pure_parameter_bytes: int,
    known_constructor_buffer_bytes: int,
    observed_model_loading_allocated_increase_bytes: int,
    observed_non_torch_increase_bytes: int,
    framework_coverage: str,
    model_loading_provenance: CapacityEvidence,
    non_torch_provenance: CapacityEvidence,
) -> tuple[RuntimeMemoryPolicy, dict[str, object]]:
    """Charge measured nonparameter loading bytes once in framework.

    The base framework must explicitly represent only the supplied native
    non-Torch counter. Loading covers parameters plus constructor buffers and
    possibly other allocations: its unexplained remainder stays unnamed but
    is still part of that measured increment. No KV geometry, parameter field
    or other reserve changes, and source constructor bytes are not added twice.

    The combined framework_source provenance describes the static accounting
    rule N + (L - P), not the origin of the measured byte values. Both original
    native runtime counter references are retained in that provenance and the
    diagnostic. Its distinct kind also prevents projecting a composed reserve
    again as though it were the original non-Torch-only runtime counter.
    """
    if not isinstance(policy, RuntimeMemoryPolicy):
        raise TypeError("native loading projection requires RuntimeMemoryPolicy")
    if framework_coverage != "non_torch_only":
        raise ValueError("native loading projection requires explicit non_torch_only framework coverage")
    for name, value, positive in (
            ("pure_parameter_bytes", pure_parameter_bytes, True),
            ("known_constructor_buffer_bytes", known_constructor_buffer_bytes, False),
            ("observed_model_loading_allocated_increase_bytes", observed_model_loading_allocated_increase_bytes, True),
            ("observed_non_torch_increase_bytes", observed_non_torch_increase_bytes, False)):
        _require_integer(name, value, positive=positive)
    for evidence in (model_loading_provenance, non_torch_provenance):
        if not isinstance(evidence, CapacityEvidence):
            raise TypeError("native counter provenance requires CapacityEvidence")
        if evidence.source_kind != "runtime_configuration":
            raise ValueError("native counter provenance must identify actual runtime configuration evidence")
    framework = next(item for item in policy.non_kv_reserves if item.kind == "framework")
    if (framework.provenance.source_kind != "runtime_configuration"
            or framework.bytes != observed_non_torch_increase_bytes):
        raise ValueError("base framework must contain only the supplied native non-Torch counter; opaque or composed reserves cannot be combined")
    nonparameter = observed_model_loading_allocated_increase_bytes - pure_parameter_bytes
    if nonparameter < known_constructor_buffer_bytes:
        raise ValueError("observed model-loading increment is below parameters plus known constructor buffers")
    unassigned = nonparameter - known_constructor_buffer_bytes
    evidence = {"base_framework": asdict(framework.provenance),
        "model_loading_counter": asdict(model_loading_provenance),
        "non_torch_counter": asdict(non_torch_provenance)}
    composed = RuntimeMemoryReserve("framework", observed_non_torch_increase_bytes + nonparameter,
        CapacityEvidence("framework_source",
            "native_non_torch_plus_model_loading_nonparameter; N=" + str(observed_non_torch_increase_bytes)
            + "; L=" + str(observed_model_loading_allocated_increase_bytes) + "; P=" + str(pure_parameter_bytes)
            + "; constructor_is_subset=" + str(known_constructor_buffer_bytes)
            + "; unassigned_loading_subset=" + str(unassigned)
            + "; provenance=" + json.dumps(evidence, sort_keys=True), None))
    candidate = replace(policy,
        non_kv_reserves=tuple(composed if item.kind == "framework" else item for item in policy.non_kv_reserves),
        reserve_scope=_UNVERIFIED_RESERVE_SCOPE, completeness_assertion=_UNVERIFIED_COMPLETENESS)
    return candidate, {"framework_coverage": "non_torch_plus_observed_model_nonparameter_loading",
        "pure_parameter_bytes": pure_parameter_bytes,
        "known_constructor_buffer_bytes": known_constructor_buffer_bytes,
        "observed_model_loading_allocated_increase_bytes": observed_model_loading_allocated_increase_bytes,
        "observed_non_torch_increase_bytes": observed_non_torch_increase_bytes,
        "model_loading_nonparameter_bytes": nonparameter,
        "unassigned_model_loading_increment_bytes": unassigned,
        "framework_reserve_bytes": composed.bytes, "provenance": evidence,
        "normal_capacity_accepted": False,
        "scope": "measured loading increment charged once; runtime/KV identity and remaining startup coverage independently required"}


def _project_source_storage_reserves(policy, prediction, *, framework_source_epoch):
    """Partition the actual source allocations; never subtract traffic or views.

    The source budget charges final resident objects in framework once and
    simultaneous nonretained objects in activation. It covers this declared
    source program only, not unknown runtime/workspace or warmup programs.
    """
    if framework_source_epoch not in ("before_profile", "after_profile"):
        raise ValueError("source policy requires explicit before_profile/after_profile framework epoch")
    records = tuple(row["profile_storage_measurements"] for row in prediction["ranks"].values())
    framework = next(reserve for reserve in policy.non_kv_reserves if reserve.kind == "framework")
    epoch_field = "before_profile_source_bytes" if framework_source_epoch == "before_profile" else "after_profile_source_bytes"
    if framework.bytes < max(record[epoch_field] for record in records):
        raise ValueError("framework reserve is below source-defined retained objects at its declared epoch")
    if framework_source_epoch == "before_profile":
        if any(record["retained_source_growth_bytes"] < 0 for record in records):
            raise NotImplementedError("source framework projection does not infer how external reserves release with negative growth")
        growth = max(record["retained_source_growth_bytes"] for record in records)
        framework = RuntimeMemoryReserve("framework", framework.bytes + growth,
            CapacityEvidence("framework_source", "base framework before_profile: " + framework.provenance.source_reference
                + "; add maximum per-rank source retained growth=" + str(growth)
                + "B once; inherited external reserve scope remains unverified", None))
    activation_bytes = max(record["nonretained_source_peak_bytes"] for record in records)
    for record in records:
        if (framework.bytes < record["after_profile_source_bytes"]
                or framework.bytes + activation_bytes < record["peak_source_storage_bytes"]):
            raise AssertionError("projected source ledger does not cover a physical rank's source peak")
    prediction["activation_policy_budget"] = {"bytes": activation_bytes,
        "framework_bytes": framework.bytes, "framework_source_epoch": framework_source_epoch,
        "semantics": "source_budget_bound_final_resident_once_plus_peak_nonretained_storage",
        "observed_point_estimate": False, "normal_capacity_accepted": False}
    activation = RuntimeMemoryReserve("activation", activation_bytes, CapacityEvidence("framework_source",
        "symbolic startup source_program=" + prediction["source_program"]
        + ("; model_execution_version=" + prediction["model_execution_version"] if "model_execution_version" in prediction else "")
        + "; maximum per-rank simultaneous nonretained source allocation bytes; "
        "final resident allocations charged in framework only; source inputs and witness in the source report; "
        "not an observed point estimate; library/compiler/runtime completeness and inherited external reserves unverified", None))
    projected = replace(policy,
        non_kv_reserves=tuple(activation if item.kind == "activation" else framework if item.kind == "framework" else item
            for item in policy.non_kv_reserves), reserve_scope=_UNVERIFIED_RESERVE_SCOPE,
        completeness_assertion=_UNVERIFIED_COMPLETENESS)
    return projected, prediction


def project_symbolic_activation_policy(policy: RuntimeMemoryPolicy, *, model: ModelConfig,
        parallelism: ParallelConfig, hardware: HWSpec, source_profile: str, framework_source_epoch=None,
        source_use_deep_gemm=None, workspace_initial_capacity_bytes=None, indexer_max_logits_mb=None, expert_routing=None,
        collective_configs=(), mtp_num_speculative_tokens=0, model_execution_version="vllm_0_30_0",
        source_lifetime_policy=None, source_compilation_options=None):
    """Replace source storage reserves with an explicit, unverified projection.

    Other reserves remain external inputs inherited from the supplied policy;
    an explicitly before-profile framework reserve gains source retained
    growth once. An after-profile reserve already owns that storage.
    This incomplete source projection always downgrades their combined evidence
    grade. A framework reserve below the represented retained state is rejected;
    passing that lower bound does not prove workspace/runtime completeness.
    No observed activation value influences the new source-derived byte count.
    Final residency plus maximum nonretained source storage bounds the
    declared startup program; it does not bound unknown runtime programs.
    The dense CUDA source is shared by declared A800/H200 scenarios; accepting
    that source does not rebind an inherited 0.11 policy to a 0.30 runtime.
    V4 and block-FP8 storage require their respective SM90 sources.
    GLM target-only or two-pass MTP storage shares this projection only;
    it does not establish normal residency or native allocator support.
    """
    if not isinstance(policy, RuntimeMemoryPolicy):
        raise TypeError("symbolic activation projection requires normalized policy and model")
    reserves = {item.kind: item.bytes for item in policy.non_kv_reserves}
    prediction, epoch = startup.symbolic_startup_storage(policy.binding, pool_name=policy.pool_name,
        graph_bytes=reserves["cuda_graph"], framework_bytes=reserves["framework"], model=model,
        parallelism=parallelism, hardware=hardware, source_profile=source_profile,
        framework_source_epoch=framework_source_epoch, source_use_deep_gemm=source_use_deep_gemm,
        workspace_initial_capacity_bytes=workspace_initial_capacity_bytes, indexer_max_logits_mb=indexer_max_logits_mb,
        expert_routing=expert_routing, collective_configs=collective_configs,
        mtp_num_speculative_tokens=mtp_num_speculative_tokens, model_execution_version=model_execution_version,
        source_lifetime_policy=source_lifetime_policy, source_compilation_options=source_compilation_options)
    return _project_source_storage_reserves(policy, prediction, framework_source_epoch=epoch)


def project_dsv4_pd_source_memory_policy(
        policy: RuntimeMemoryPolicy, *, model: ModelConfig,
        parallelism: ParallelConfig, hardware: HWSpec, expert_routing,
        framework_coverage: str, source_use_deep_gemm: bool,
        workspace_initial_capacity_bytes: tuple[int, ...],
        indexer_max_logits_mb: int, mtp_num_speculative_tokens: int,
) -> tuple[RuntimeMemoryPolicy, dict[str, object]]:
    """Charge the Flash PD source's actual storage above non-Torch overhead.

    The caller explicitly identifies an inherited non-Torch-only reserve.
    Its evidence remains unverified for this DS runtime. Target startup final
    resident objects, the P capture/ring or D owned MTP buffers are added once;
    simultaneous nonretained target startup objects replace activation only.
    This is source accounting, not a measured complete H200 runtime budget.
    """
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.activation_memory import symbolic_v4_startup_activation_peak
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.model_residency import (
        dsv4_pd_prefill_mtp_capture_buffer_bytes, dsv4_mtp_model_buffer_bytes, dsv4_pd_hidden_receive_buffer_bytes,
    )
    if not isinstance(policy, RuntimeMemoryPolicy):
        raise TypeError("V4 PD source memory requires RuntimeMemoryPolicy")
    binding = policy.binding
    if (model.model_id != "deepseek-ai/DeepSeek-V4-Flash"
            or hardware.hardware_id != "nvidia_h200"
            or binding.model_config_sha256 != model.config_sha256
            or binding.hardware_id != hardware.hardware_id
            or binding.deployment != "pd_disagg"
            or binding.worker_role not in ("prefill", "decode")
            or parallelism.tensor_parallel_size != 8
            or binding.tensor_parallel_size != 8
            or any(value != 1 for value in (
                parallelism.pipeline_parallel_size, parallelism.data_parallel_size,
                parallelism.context_parallel_size, parallelism.sequence_parallel_size,
                binding.pipeline_parallel_size, binding.expert_parallel_size,
                binding.data_parallel_size, binding.context_parallel_size))
            or parallelism.enable_expert_parallel):
        raise NotImplementedError("V4 PD source memory requires exact Flash H200 TP8 PP/DP/CP1 EP-off")
    if type(mtp_num_speculative_tokens) is not int or mtp_num_speculative_tokens != (
            0 if binding.worker_role == "prefill" else 5):
        raise ValueError("V4 PD source memory requires P MTP-off and D ordinary NextN5")
    framework = next(item for item in policy.non_kv_reserves if item.kind == "framework")
    if (framework_coverage != "non_torch_only"
            or framework.provenance.source_kind != "runtime_configuration"):
        raise ValueError("V4 PD source memory requires explicit uncomposed non_torch_only framework evidence")
    prediction = symbolic_v4_startup_activation_peak(
        model, parallelism, hardware=hardware, pool_name=policy.pool_name,
        tokens=binding.max_batched_tokens, max_requests=binding.max_requests,
        source_max_model_len=binding.max_model_len,
        source_profile="vllm_0_30_v4_sync_no_metadata_pytorch_sort_fp32_noise",
        source_use_deep_gemm=source_use_deep_gemm,
        workspace_initial_capacity_bytes=workspace_initial_capacity_bytes,
        indexer_max_logits_mb=indexer_max_logits_mb, expert_routing=expert_routing)
    if set(prediction["ranks"]) != {str(rank) for rank in range(parallelism.worker_count)}:
        raise ValueError("V4 PD startup source report must cover every actual worker rank")
    records = tuple(prediction["ranks"][str(rank)]["profile_storage_measurements"]
        for rank in range(parallelism.worker_count))
    extra_buffers = (dsv4_pd_prefill_mtp_capture_buffer_bytes(
        model, max_batched_tokens=binding.max_batched_tokens,
        rolling_request_capacity=binding.max_requests)
        if binding.worker_role == "prefill" else dsv4_mtp_model_buffer_bytes(
            model, max_batched_tokens=binding.max_batched_tokens))
    if binding.worker_role == "decode":
        extra_buffers = {**extra_buffers, **dsv4_pd_hidden_receive_buffer_bytes(model,
            max_batched_tokens=binding.max_batched_tokens)}
    extra = sum(extra_buffers.values())
    retained = max(record["after_profile_source_bytes"] for record in records)
    activation_bytes = max(record["nonretained_source_peak_bytes"] for record in records)
    for rank, record in enumerate(records):
        target_buffers = sum(dsv4_parallel_model_buffer_bytes(model, parallelism, rank,
            max_batched_tokens=binding.max_batched_tokens).values())
        if record["after_profile_source_bytes"] < target_buffers:
            raise ValueError("V4 startup source report omits known target persistent buffers")
        if record["peak_source_storage_bytes"] > record["after_profile_source_bytes"] + activation_bytes:
            raise ValueError("V4 source resident plus nonretained accounting does not cover its peak")
    evidence = {"inherited_non_torch": asdict(framework.provenance),
        "source_program": prediction["source_program"],
        "source_inputs": prediction["source_inputs"], "additional_owned_buffers": extra_buffers}
    composed = RuntimeMemoryReserve("framework", framework.bytes + retained + extra,
        CapacityEvidence("framework_source",
            "V4_PD_source_memory_once; inherited_non_torch=" + str(framework.bytes)
            + "; source_final_resident=" + str(retained) + "; additional_owned_buffers=" + str(extra)
            + "; inherited non-Torch DS applicability and complete runtime overhead unverified; evidence="
            + json.dumps(evidence, sort_keys=True), None))
    activation = RuntimeMemoryReserve("activation", activation_bytes,
        CapacityEvidence("framework_source", "V4 target startup simultaneous nonretained source peak; "
            "final resident charged only in framework; complete MTP/runtime peak remains unverified; source_program="
            + prediction["source_program"], None))
    projected = replace(policy,
        non_kv_reserves=tuple(composed if item.kind == "framework" else activation
            if item.kind == "activation" else item for item in policy.non_kv_reserves),
        reserve_scope=_UNVERIFIED_RESERVE_SCOPE, completeness_assertion=_UNVERIFIED_COMPLETENESS)
    diagnostic = {"source_profile": prediction,
        "inherited_non_torch_bytes": framework.bytes,
        "source_final_resident_bytes": retained, "additional_owned_buffers": extra_buffers,
        "source_nonretained_peak_bytes": activation_bytes, "framework_bytes": composed.bytes,
        "accounting": "non_torch_plus_target_final_resident_plus_role_owned_buffers_once",
        "normal_capacity_accepted": False,
        "uncovered": ("inherited_non_torch_applicability_to_DSV4",
            "complete_MTP_and_compiler_library_runtime_peak", "all_routing_workspace_maximum")}
    return projected, diagnostic


def _cache_payload(model, pool, first, end, context, *, k3_spec_depth=0, eagle3_row_bytes=0):
    """One context on this stage, before native page packing and sharing."""
    cfg = pool.parallel_plan.config
    tp = cfg.tensor_parallel_size
    if context is None or cfg.context_parallel_size != 1 or cfg.decode_context_parallel_size != 1:
        return None
    if model.kimi_k3_semantics is not None:
        payload = model.kimi_k3_source_cache_payload(tensor_parallel_size=tp,
            kda_state_slots=1 + k3_spec_depth, spec_depth=k3_spec_depth, mla_tokens=context, mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto", mla_cache_dtype="bfloat16", use_kda_recoverssm=False,
            layer_start=first, layer_end=end)
        if eagle3_row_bytes:
            payload["eagle3_mla_cache"] = context * eagle3_row_bytes
        return payload
    if model.attention_layout == "standard_gqa":
        return dict(kv=context * model.kv_bytes_per_token_for_layer_range(tp, first, end))
    if model.v41_semantics is None:
        return None
    # Completed compressed rows can cross PP boundaries. Charge each local
    # replica once, even if several layers consume the same source.
    from astermind.engine.compute.uni3sim.src.serving.kv_cache.vllm_allocation import v41_pp_cache_source_layers
    compressed, indexer = v41_pp_cache_source_layers(model, first, end)
    components = {}
    for layer in sorted(set(range(first, end)) | compressed | indexer):
        for kind, rate, window in model.dsv4_layer_cache_components(layer):
            if kind in ("compressed_kv_cache", "indexer_k_cache"):
                if layer not in (compressed if kind == "compressed_kv_cache" else indexer):
                    continue
                tokens = context - context % model.compress_ratios[layer]
            elif first <= layer < end:
                tokens = min(context, window)
            else:
                continue
            if kind not in components:
                components[kind] = 0
            components[kind] += int(tokens * rate)
    return components


@dataclass(frozen=True, slots=True)
class RankMemoryRequirement:
    """Non-KV requirements in bytes. Unknown categories remain absent from the lower bound."""

    weight_bytes: int
    resident_state_bytes: int | None
    workspace_bytes: int | None
    framework_reserve_bytes: int | None
    aggregate_reserve_bytes: int | None
    other_reserves: tuple[int | None, ...]

    def __post_init__(self):
        _require_integer("weight_bytes", self.weight_bytes, positive=False)
        components = (self.resident_state_bytes, self.workspace_bytes, self.framework_reserve_bytes,
                      *self.other_reserves)
        for value in (*components, self.aggregate_reserve_bytes):
            if value is not None:
                _require_integer("non-KV bytes", value, positive=False)
        if self.aggregate_reserve_bytes is not None and any(value is not None for value in components):
            raise ValueError("aggregate reserve overlaps itemized storage")

    @property
    def resident_floor_bytes(self):
        if self.resident_state_bytes is None:
            return self.weight_bytes
        return self.weight_bytes + self.resident_state_bytes

    @property
    def reserve_bytes(self):
        if self.aggregate_reserve_bytes is not None:
            return self.aggregate_reserve_bytes
        return sum(n for n in (self.resident_state_bytes, self.workspace_bytes,
                              self.framework_reserve_bytes, *self.other_reserves) if n is not None)

    @property
    def non_kv_bytes(self):
        return self.weight_bytes + self.reserve_bytes

    def available_kv_bytes(self, available):
        _require_integer("available HBM bytes", available, positive=True)
        return available - self.non_kv_bytes


def rank_memory_requirements(weights, policy, *, model_buffers=()):
    """Combine source storage and external reserves once, in local worker order."""
    if not weights or model_buffers and len(model_buffers) != len(weights):
        raise ValueError("model storage must cover every physical rank")
    source = policy.source_storage_by_rank if policy is not None else ()
    if source and len(source) != len(weights):
        raise ValueError(f"{policy.pool_name}: startup source storage needs one pair per physical rank")
    if policy is not None:
        _workspace_for_policy(policy, len(weights))
    # An unverified policy may use zero to leave a category outside its
    # sweep. Only explicit evidence can establish a measured zero.
    reserves = {kind: None for kind in sorted(_REQUIRED_RESERVE_KINDS)}
    if policy is not None:
        for reserve in policy.non_kv_reserves:
            if reserve.bytes or policy.evidence_status == "verified_runtime_evidence":
                reserves[reserve.kind] = reserve.bytes
    other = {k: v for k, v in reserves.items() if k not in ("activation", "framework")}
    rows = []
    for local, weight in enumerate(weights):
        retained = (_require_integer("model buffer bytes", model_buffers[local], positive=False)
                    if model_buffers else None)
        workspace = framework = aggregate = None
        extras = tuple(other.values())
        if source:
            held, workspace = source[local]
            if retained is not None and held < retained:
                raise ValueError(f"{policy.pool_name} rank {local}: retained storage omits model buffers")
            retained = held
        elif policy is not None and policy.aggregate_reserve_assumption:
            aggregate = policy.non_kv_reserve_bytes
            extras = ()
        elif policy is not None:
            framework, workspace = reserves["framework"], reserves["activation"]
        rows.append(RankMemoryRequirement(weight, retained, workspace, framework, aggregate, extras))
    return tuple(rows), other


def pool_memory_budget(model, pool, hardware, *, deployment, distributed, scheduler, policy, evidence,
                       kv_limit, block_tokens, utilized_bytes=None):
    """Conditional per-device ledger. No scheduler, allocator or kernel launch is needed.

    A missing policy leaves only physical HBM and independently owned bytes.
    Source envelopes and replay declarations are distinct from measured peaks.
    """
    from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates

    cfg = pool.parallel_plan.config
    physical = hardware.resource_by_role("dram").size_bytes
    replay = isinstance(kv_limit, tuple)
    if policy is not None and not policy.replay_only:
        utilized_bytes = policy.utilized_hbm_bytes(physical)
    available = physical if utilized_bytes is None else utilized_bytes
    context = scheduler["max_model_len"]
    ranges = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
    deltas = (policy.projection_weight_delta_by_rank if policy is not None
              else projection_weight_deltas(model, pool, distributed))
    basis, weights, model_buffers = pool_resident_inventory(model, pool, hardware, deployment=deployment,
        scheduler=scheduler, evidence=evidence, replay_only=policy is not None and policy.replay_only)
    if deltas:
        weights = tuple(size + delta for size, delta in zip(weights, deltas, strict=True))
    requirements, other = rank_memory_requirements(weights, policy, model_buffers=model_buffers)
    spec_depth = eagle3_row_bytes = 0
    if model.kimi_k3_semantics is not None and "source_workspace_budget" in evidence:
        workspace = evidence["source_workspace_budget"]
        if "spec_depth" in workspace:
            spec_depth = workspace["spec_depth"]
        if "eagle3_weight_bytes_per_rank" in workspace:
            eagle3_row_bytes = workspace["eagle3_cache_bytes_per_token"]
    payloads = tuple(_cache_payload(model, pool, first, end, context, k3_spec_depth=spec_depth,
                                    eagle3_row_bytes=eagle3_row_bytes)
                     for first, end in ranges)
    rows = []
    for local, (rank, demand) in enumerate(zip(pool.ranks, requirements, strict=True)):
        stage = rank_coordinates(cfg, local).pipeline
        first, end = ranges[stage]
        payload = payloads[stage]
        logical = None if payload is None else sum(payload.values())
        non_kv = demand.non_kv_bytes
        # Only a resolved policy establishes the cache contract. An exact
        # replay already includes payload and allocator overhead.
        cap = kv_limit[local] if replay else kv_limit
        kv = logical if policy is not None and block_tokens is not None else None
        if replay:
            kv = cap
        elif logical is not None and model.attention_layout == "standard_gqa" and block_tokens:
            pages = -(-context // block_tokens) + int(scheduler["backend"] == "vllm")
            kv = pages * block_tokens * (logical // context)
        required = non_kv if kv is None else non_kv + kv
        space = demand.available_kv_bytes(available)
        rows.append(dict(physical_rank=rank, layers=(first, end), physical_hbm_bytes=physical,
            available_bytes=available, weight_bytes=demand.weight_bytes, resident_state_bytes=demand.resident_state_bytes,
            resident_floor_bytes=demand.resident_floor_bytes, workspace_bytes=demand.workspace_bytes,
            framework_reserve_bytes=demand.framework_reserve_bytes,
            aggregate_reserve_bytes=demand.aggregate_reserve_bytes, non_kv_budget_bytes=non_kv,
            cache_payload=payload, logical_cache_bytes=logical, required_kv_bytes=kv,
            kv_limit_bytes=cap, available_kv_bytes=None if policy is None or block_tokens is None else
                max(0, space if cap is None else min(space, cap)),
            required_bytes=required, deficit_bytes=max(0, required - available),
            kv_limit_deficit_bytes=None if cap is None or kv is None else max(0, kv - cap)))
    if replay:
        cache_basis = "declared replay"
    elif policy is None or model.attention_layout != "standard_gqa" or not block_tokens:
        cache_basis = "one context, logical payload only"
    else:
        cache_basis = "one context with whole pages and scheduler reservation"
    return dict(weight_basis=basis, context_tokens=context, cache_basis=cache_basis,
        budget_basis="physical HBM" if utilized_bytes is None else "policy utilization",
        other_reserves=other,
        framework_peak_bytes=None, native_cache_allocated_bytes=None,
        normal_capacity_accepted=False, ranks=rows)


def _rank_memory_budgets(hardware, policy, residencies, *, kv_limit_bytes_per_rank):
    """The common physical byte ledger, before any framework allocation."""
    pool_name = policy.pool_name
    if policy.replay_only and not isinstance(kv_limit_bytes_per_rank, tuple):
        raise MissingPoolMemoryPolicy(f"{pool_name}: missing normal startup evidence requires replay_kv_bytes_by_rank")
    residencies = _adjust_projection_residency(residencies, policy.projection_weight_delta_by_rank)
    dram = hardware.resource_by_role("dram")
    physical_hbm_bytes = dram.size_bytes
    _require_integer("physical_hbm_bytes", physical_hbm_bytes, positive=True)
    utilized_hbm_bytes = policy.utilized_hbm_bytes(physical_hbm_bytes)
    requirements, _ = rank_memory_requirements(tuple(row.weight_resident_bytes for row in residencies), policy)
    for local, (residency, demand) in enumerate(zip(residencies, requirements, strict=True)):
        if residency.rank != local:
            raise ValueError(f"{pool_name}: residency order disagrees with local worker ranks")
        reserve = demand.reserve_bytes
        needed = demand.non_kv_bytes
        if needed >= utilized_hbm_bytes:
            raise ValueError(f"{pool_name} rank {residency.rank}: available_kv_bytes cannot be negative or zero. "
                             f"Weights ({residency.weight_resident_bytes}) "
                             f"+ non-KV reserves ({reserve}) leave no KV capacity "
                             f"within the {utilized_hbm_bytes}-byte HBM budget "
                             f"(physical HBM {physical_hbm_bytes} bytes, required {needed} bytes before KV, "
                             f"deficit {needed - utilized_hbm_bytes} bytes)")
    rank_budgets = tuple(
        KVCapacityRankBudget(
            rank=residency.rank,
            data_parallel_rank=residency.data_parallel_rank,
            context_parallel_rank=residency.context_parallel_rank,
            tensor_parallel_rank=residency.tensor_parallel_rank,
            pipeline_parallel_rank=residency.pipeline_parallel_rank,
            expert_parallel_rank=residency.expert_parallel_rank,
            layer_start=residency.layer_start,
            layer_end=residency.layer_end,
            physical_hbm_bytes=physical_hbm_bytes,
            utilized_hbm_bytes=utilized_hbm_bytes,
            model_weight_resident_bytes=demand.weight_bytes,
            non_kv_reserve_bytes=demand.reserve_bytes,
            available_kv_bytes=demand.available_kv_bytes(utilized_hbm_bytes),
        )
        for residency, demand in zip(residencies, requirements, strict=True)
    )
    if isinstance(kv_limit_bytes_per_rank, tuple):
        # A replay is exact. Never silently clip it to an ordinary cap.
        if len(kv_limit_bytes_per_rank) != len(rank_budgets):
            raise ValueError(f"{pool_name}: replay_kv_bytes_by_rank requires one budget per physical rank")
        replay = []
        for row, space in zip(rank_budgets, kv_limit_bytes_per_rank, strict=True):
            _require_integer("replay_kv_bytes_by_rank", space, positive=True)
            if space > row.available_kv_bytes:
                raise ValueError(f"{pool_name} rank {row.rank}: replay_kv_bytes_by_rank={space} exceeds "
                                 f"available HBM after weights and reserves ({row.available_kv_bytes})")
            replay.append(replace(row, available_kv_bytes=space, withheld_kv_bytes=row.available_kv_bytes - space))
        return tuple(replay)
    if kv_limit_bytes_per_rank is not None:
        _require_integer("kv_limit_bytes_per_rank", kv_limit_bytes_per_rank, positive=True)
        # A limit withholds unused HBM, independently for each PP stage.
        # It is neither an observed allocator reserve nor a weight reduction.
        rank_budgets = tuple(replace(budget,
            available_kv_bytes=min(budget.available_kv_bytes, kv_limit_bytes_per_rank),
            withheld_kv_bytes=max(0, budget.available_kv_bytes - kv_limit_bytes_per_rank))
            for budget in rank_budgets)
    return rank_budgets


def _analytical_rank_budgets(hardware, policy, model, parallelism, *, scheduler_version, plain_mla,
                             include_mtp, v4_weight_storage_profile, kv_limit_bytes_per_rank, parallel_plan=None,
                             model_execution_version=None):
    binding = policy.binding
    residencies = worker_residencies(model, parallelism, worker_role=binding.worker_role,
        deployment=binding.deployment, pipeline_layer_partition=binding.pipeline_layer_partition,
        hardware_id=hardware.hardware_id, scheduler_version=scheduler_version, plain_mla=plain_mla,
        include_mtp=include_mtp, v4_weight_storage_profile=v4_weight_storage_profile,
        implementation=policy.implementation, parallel_plan=parallel_plan, model_execution_version=model_execution_version)
    return _rank_memory_budgets(hardware, policy, residencies,
        kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)


def validate_glm_block_fp8_residency(model, hardware, pool, policy, *, scheduler_version, draft_depth,
                                     kv_limit_bytes_per_rank, startup_projection_cache=None):
    """Validate the final placement before tracing the two startup peaks.

    The startup trace replaces this lower bound at allocation. A scalar KV
    ceiling withholds space. Only replay commits to an exact byte count.
    """
    plan = pool.parallel_plan
    floor, _ = _project_glm_block_fp8_startup_cached(policy, model=model, hardware=hardware, parallelism=plan.config,
        mtp_num_speculative_tokens=draft_depth, sharding=pool.sharding, floor_only=True,
        kv_limit_bytes_per_rank=kv_limit_bytes_per_rank, cache=startup_projection_cache)
    _analytical_rank_budgets(hardware, floor, model, plan.config, parallel_plan=plan,
        scheduler_version=scheduler_version, plain_mla=False, include_mtp=bool(draft_depth),
        v4_weight_storage_profile=None, kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)


def project_pool_policy(model, hardware, pool, policy, *, scheduler_version, kv_limit_bytes_per_rank,
                        max_model_len, max_batched_tokens, max_requests):
    """Bind final scheduler limits and validate mixed-cache budgets before native startup."""
    projected = project_runtime_limits(policy, model=model, max_model_len=max_model_len,
        max_batched_tokens=max_batched_tokens, max_requests=max_requests)
    bound = startup.bind_configured_storage(projected, model, pool.parallel_plan.config, hardware)
    if model.attention_layout == "hybrid_kda_mla":
        # A hybrid arena cannot use the ordinary uniform stride calculation.
        _analytical_rank_budgets(hardware, bound, model, pool.parallel_plan.config, parallel_plan=pool.parallel_plan,
            scheduler_version=scheduler_version, plain_mla=False, include_mtp=False,
            v4_weight_storage_profile=None, kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)
    return bound


def uniform_pool_context_limit(model, hardware, pool, policy, *, scheduler_version, block_tokens,
                               kv_limit_bytes_per_rank, cache_dtype, draft_depth, reserved_blocks,
                               max_batched_tokens, max_requests, expert_routing, automatic_context,
                               model_execution_version=None, startup_projection_cache=None):
    """Whole usable pages on the tightest physical rank of an ordinary pool.

    The native allocator remains authoritative. Mixed arenas and constructor-
    owned storage need native startup facts. An explicit limit can still bound
    a uniform packed cache before startup. A user-supplied context is never
    truncated to the bound.
    """
    if model.attention_layout in ("hybrid_kda_mla", "dsv4_sparse_mla"):
        return None
    if uses_block_fp8_startup(model):
        from astermind.engine.compute.uni3sim.src.serving.parallelism.rank_groups import rank_coordinates
        parallel = pool.parallel_plan.config
        limits = kv_limit_bytes_per_rank
        if limits is None:
            # The source default already budgets the packed cache. A wider
            # cache needs its own upper bound. Size the startup buffers at
            # the source context, then reprofile at the final common context.
            # Never use this conservative projection to reject an explicit
            # length. In that case the actual native allocator decides.
            if not automatic_context or startup.glm_unbound_startup(model, policy.projection_weight_delta_by_rank, parallel, pool.sharding) or (
                    cache_dtype == "fp8_ds_mla" and policy.gpu_memory_utilization_provenance.source_kind == "runtime_configuration"):
                return None
            candidate = project_runtime_limits(policy, model=model, max_model_len=policy.binding.max_model_len,
                max_batched_tokens=max_batched_tokens, max_requests=max_requests)
            projected, _ = _project_glm_block_fp8_startup_cached(candidate, model=model, hardware=hardware,
                parallelism=parallel, expert_routing=expert_routing, mtp_num_speculative_tokens=draft_depth,
                kv_cache_dtype=cache_dtype, sharding=pool.sharding,
                cache=startup_projection_cache)
            rows = _analytical_rank_budgets(hardware, projected, model, pool.parallel_plan.config,
                scheduler_version=scheduler_version, plain_mla=False, include_mtp=bool(draft_depth),
                v4_weight_storage_profile=None, kv_limit_bytes_per_rank=None, parallel_plan=pool.parallel_plan)
            limits = tuple(row.available_kv_bytes for row in rows)
        if not isinstance(limits, tuple):
            limits = (limits,) * parallel.worker_count
        if len(limits) != parallel.worker_count:
            raise ValueError(f"{pool.name}: replay_kv_bytes_by_rank requires one budget per physical rank")
        ranges = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
        strides = tuple(glm_mla_cache_bytes_per_token(model, cache_dtype=cache_dtype,
            include_draft=bool(draft_depth), layer_start=start, layer_end=end) for start, end in ranges)
        return min(usable_kv_tokens(limit_bytes=limit, block_tokens=block_tokens,
            bytes_per_token=strides[rank_coordinates(parallel, rank).pipeline], reserved_blocks=reserved_blocks)
            for rank, limit in enumerate(limits))
    parallel = pool.parallel_plan.config
    rows = _analytical_rank_budgets(hardware, policy, model, parallel,
        scheduler_version=scheduler_version, plain_mla=model.attention_layout == "mla",
        model_execution_version=model_execution_version,
        parallel_plan=pool.parallel_plan, include_mtp=False, v4_weight_storage_profile=None, kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)
    lanes = tuple((row.available_kv_bytes, model.kv_bytes_per_token_for_layer_range(
        parallel.tensor_parallel_size, row.layer_start, row.layer_end)) for row in rows)
    upper = min(usable_kv_tokens(limit_bytes=space, block_tokens=block_tokens,
        bytes_per_token=stride, reserved_blocks=reserved_blocks) for space, stride in lanes)
    if not startup.cold_workspace_bytes(model, policy,
            max_model_len=upper, max_batched_tokens=max_batched_tokens):
        return upper

    # Only the automatically selected context may be bounded this way. KV
    # and source workspace are both monotonic in context, in integer bytes.
    lower = 0
    while lower < upper:
        length = (lower + upper + 1) // 2
        extra = startup.cold_workspace_bytes(model, policy, max_model_len=length, max_batched_tokens=max_batched_tokens)
        tokens = (-(-length // block_tokens) + reserved_blocks) * block_tokens
        if all(max(tokens * stride, space if isinstance(kv_limit_bytes_per_rank, tuple) else 0)
               + extra <= space + row.withheld_kv_bytes
               for (space, stride), row in zip(lanes, rows, strict=True)):
            lower = length
        else:
            upper = length - 1
    if not lower:
        raise ValueError(f"{pool.name}: insufficient HBM for source workspace and usable KV pages")
    return lower


def sglang_token_capacity(model, hardware, pool, policy, *, kv_limit_bytes_per_rank):
    """TokenToKVPoolAllocator uses single tokens, independently of vLLM pages.

    This CPU Scheduler replay uses the dense model's normal physical weights
    and external per-rank reserves as explicit, unverified assumptions.
    """
    binding = policy.binding
    parallelism = pool.parallel_plan.config
    if not (model.attention_layout == "standard_gqa" and not model.num_experts
            and model.config_extraction_path == "$" and pool.role == "colocated"
            and parallelism.worker_count == 1 and not parallelism.enable_expert_parallel):
        raise NotImplementedError("SGLang CPU replay requires a complete dense GQA single-rank colocated pool")
    if (binding.model_config_sha256 != model.config_sha256 or binding.hardware_id != hardware.hardware_id
            or pool.hardware_id != hardware.hardware_id or pool.name != policy.pool_name
            or binding.worker_role != pool.role or binding.deployment != "colocated"
            or (binding.tensor_parallel_size, binding.pipeline_parallel_size, binding.expert_parallel_size,
                binding.context_parallel_size, binding.data_parallel_size) != (1, 1, 1, 1, 1)):
        raise ValueError("SGLang memory policy binding disagrees with model, hardware or scheduler pool")
    projected = replace(policy, reserve_scope=_UNVERIFIED_RESERVE_SCOPE,
                        completeness_assertion=_UNVERIFIED_COMPLETENESS)
    residency = model_rank_residencies(model, parallelism, worker_role=pool.role)
    budget, = _rank_memory_budgets(hardware, projected, residency, kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)
    stride = model.kv_bytes_per_token_per_parallel_rank(1, 1)
    tokens = budget.available_kv_bytes // stride
    if tokens < binding.max_model_len:
        raise ValueError(f"{pool.name}: SGLang KV capacity {tokens} is below max_model_len={binding.max_model_len}")
    return projected, budget, stride, tokens


def _native_lane_limits(rows, parallelism):
    """One native budget per (DP, PP, TP), constrained by every physical copy."""
    tp = parallelism.tensor_parallel_size
    limits = [[None] * (parallelism.pipeline_parallel_size * tp) for _ in range(parallelism.data_parallel_size)]
    for row in rows:
        replica = limits[row.data_parallel_rank]
        lane = row.pipeline_parallel_rank * tp + row.tensor_parallel_rank
        if replica[lane] is None or row.available_kv_bytes < replica[lane]:
            replica[lane] = row.available_kv_bytes
    if any(None in replica for replica in limits):
        raise ValueError("missing physical budgets for a native attention lane")
    return tuple(map(tuple, limits))


def resolve_analytical_kv_capacity_plan(
    pool_name: str,
    *,
    hardware: HWSpec,
    hardware_config_sha256: str,
    model: ModelConfig,
    parallelism: ParallelConfig,
    deployment: str,
    worker_role: str,
    kv_block_size_tokens: int,
    max_model_len: int,
    max_batched_tokens: int,
    max_requests: int,
    policy: RuntimeMemoryPolicy,
    include_mtp: bool = False,
    include_pd_mtp_prefill_capture: bool = False,
    allocator: Callable[..., VLLMKVAllocation] = allocate_vllm_kv_cache,
    scheduler_version: str = "0.11.0",
    v4_weight_storage_profile: str | None = None,
    pipeline_layer_partition: tuple[int, ...] | None = None,
    kv_cache_dtype: str = "bf16",
    ascend_018_cache_block_size: Ascend018CacheBlockSize | None = None,
    kv_limit_bytes_per_rank: int | tuple[int, ...] | None = None,
    model_execution_version: str | None = None,
    parallel_plan: ParallelPlan | None = None,
    worker_pool=None,
) -> KVCapacityPlan:
    """Derive rank budgets and require the selected version's native facts.

    The 0.30 SDK allocator must be supplied explicitly by its isolated owner;
    the legacy default cannot establish 0.30 capacity. A matching receipt does
    not establish complete runtime reserve or provider provenance.
    """

    if worker_role == "ffn":
        raise NotImplementedError("AF FFN weight residency is non-KV; no Scheduler KV plan is defined")
    if not isinstance(pool_name, str) or not pool_name:
        raise ValueError("KV capacity pool_name must be non-empty")
    if not isinstance(hardware, HWSpec):
        raise TypeError("analytical KV capacity requires HWSpec")
    if not isinstance(model, ModelConfig):
        raise TypeError("analytical KV capacity requires ModelConfig")
    k3_source = model.kimi_k3_semantics is not None
    # The native cache is a Scheduler contract. Ordinary V3 still runs
    # its declared FP8 target program and owns the same target parameters.
    plain_mla = scheduler_version == "0.30.0" and vllm030_uses_plain_mla_cache(model)
    if not isinstance(parallelism, ParallelConfig):
        raise TypeError("analytical KV capacity requires ParallelConfig")
    if not isinstance(policy, RuntimeMemoryPolicy):
        raise TypeError("analytical KV capacity requires RuntimeMemoryPolicy")
    if not isinstance(include_mtp, bool):
        raise TypeError("analytical KV capacity include_mtp must be boolean")
    if not isinstance(include_pd_mtp_prefill_capture, bool):
        raise TypeError(
            "analytical KV capacity include_pd_mtp_prefill_capture must be "
            "boolean")
    if include_mtp and include_pd_mtp_prefill_capture:
        raise ValueError(
            "P target capture and D ordinary MTP residency are distinct "
            "capacity roles")
    if scheduler_version not in ("0.11.0", "0.30.0"):
        raise ValueError("unsupported analytical KV Scheduler version")
    v4 = model.attention_layout == "dsv4_sparse_mla"
    if ((uses_block_fp8_startup(model) or v4)
            and model_execution_version not in (None, "vllm_0_30_0")):
        raise ValueError("block-FP8 and V4 storage require the vLLM 0.30.0 model source")
    eagle3 = (policy.implementation is not None and policy.implementation.workspace is not None
              and "eagle3_weight_bytes_per_rank" in policy.implementation.workspace.evidence)
    if eagle3 and (not k3_source or model.is_kimi_k31_pro or scheduler_version != "0.30.0"
            or model_execution_version not in (None, "vllm_0_30_0") or hardware.hardware_id != "nvidia_h200"
            or worker_role != "colocated" or deployment != "colocated" or kv_cache_dtype != "bf16"
            or not policy.source_storage_by_rank):
        raise NotImplementedError("K3 EAGLE3 requires paired H200 vLLM 0.30 startup and BF16 MLA storage")
    if k3_source:
        gap = kimi_k3_execution_geometry_gap(model, parallelism)
        if gap is not None:
            raise NotImplementedError(f"K3 cache requires a complete model TP/PP source and legal expert groups ({gap})")
        if include_mtp != eagle3:
            raise NotImplementedError("K3 resident draft selection requires matching external EAGLE3 storage")
    if pipeline_layer_partition is not None and scheduler_version != "0.30.0":
        raise NotImplementedError("explicit pipeline partition requires the vLLM0.30 native allocator")
    v4_scope = v4 and v4_worker_storage_supported(model, parallelism, hardware, deployment=deployment,
        worker_role=worker_role, include_mtp=include_mtp, include_pd_mtp_prefill_capture=include_pd_mtp_prefill_capture,
        has_startup_storage=bool(policy.source_storage_by_rank))
    if scheduler_version == "0.30.0":
        if allocator is allocate_vllm_kv_cache:
            raise NotImplementedError("0.30 analytical KV capacity requires an explicit native 0.30 allocator")
        # A whole GLM instance owns its appended MTP weights and full
        # indexer cache whenever this pool runs the proposer. Legacy PD
        # plans can still select target-only prefill explicitly.
        glm_fp8_whole_model_mtp = glm_draft_storage_supported(model, hardware, deployment, worker_role)
        v4_decode_mtp = (v4_scope and model.model_id == "deepseek-ai/DeepSeek-V4-Flash"
            and deployment == "pd_disagg" and worker_role == "decode"
            and model.mtp_architecture == "deepseek_mtp" and model.num_mtp_layers == 1
            and parallelism.tensor_parallel_size == 8 and parallelism.pipeline_parallel_size == 1
            and parallelism.data_parallel_size == 1 and parallelism.context_parallel_size == 1
            and parallelism.sequence_parallel_size == 1 and not parallelism.enable_expert_parallel
            and kv_cache_dtype == "fp8_ds_mla")
        v4_prefill_mtp_capture = (
            v4_scope
            and model.model_id == "deepseek-ai/DeepSeek-V4-Flash"
            and deployment == "pd_disagg" and worker_role == "prefill"
            and model.mtp_architecture == "deepseek_mtp"
            and model.num_mtp_layers == 1
            and parallelism.tensor_parallel_size == 8
            and parallelism.pipeline_parallel_size == 1
            and parallelism.data_parallel_size == 1
            and parallelism.context_parallel_size == 1
            and parallelism.sequence_parallel_size == 1
            and not parallelism.enable_expert_parallel
            and kv_cache_dtype == "fp8_ds_mla")
        if include_mtp and not (glm_fp8_whole_model_mtp or v4_decode_mtp or eagle3):
            raise NotImplementedError("0.30 MTP normal capacity requires the GLM FP8 SM90 full instance, "
                                      "V4 Flash H200 PD decoder or K3 H200 EAGLE3 profile")
        if (include_pd_mtp_prefill_capture
                and not v4_prefill_mtp_capture):
            raise NotImplementedError(
                "0.30 P target capture capacity requires the exact V4 Flash "
                "H200 TP8 PD prefill source profile")
        if include_mtp and not glm_fp8_whole_model_mtp and pipeline_layer_partition is not None:
            raise NotImplementedError("0.30 decode MTP capacity requires the whole-model PP1 layer placement")
        # The allocator consumes attention storage, independently of the
        # device program. Model residency and the versioned native cache
        # specification each validate their own tensors and placement.
    if v4:
        if policy.implementation is not None:
            declared_profile = policy.implementation.weight_profile
            if v4_weight_storage_profile is not None and v4_weight_storage_profile != declared_profile:
                raise ValueError("V4 weight storage profile disagrees with the physical declaration")
            v4_weight_storage_profile = declared_profile
        buffer_bytes_by_rank = v4_buffer_requirements(model, parallelism, hardware, pool_name=pool_name,
            scheduler_version=scheduler_version, v4_scope=v4_scope, v4_weight_storage_profile=v4_weight_storage_profile,
            deployment=deployment, worker_pool=worker_pool, parallel_plan=parallel_plan,
            has_startup_storage=bool(policy.source_storage_by_rank), max_batched_tokens=max_batched_tokens,
            max_model_len=max_model_len, max_requests=max_requests, include_mtp=include_mtp,
            include_pd_mtp_prefill_capture=include_pd_mtp_prefill_capture, pipeline_layer_partition=pipeline_layer_partition)
        framework = next(reserve for reserve in policy.non_kv_reserves if reserve.kind == "framework")
        if (framework.bytes < max(buffer_bytes_by_rank) or policy.source_storage_by_rank
                and any(pair[0] < buffers for pair, buffers in zip(
                    policy.source_storage_by_rank, buffer_bytes_by_rank, strict=True))):
            raise ValueError("V4 framework reserve is smaller than source-defined persistent model buffers")
    elif v4_weight_storage_profile is not None:
        raise ValueError("V4 weight storage profile requires a V4 model")
    if policy.pool_name != pool_name:
        raise ValueError(
            f"runtime memory policy pool {policy.pool_name!r} disagrees with "
            f"requested pool {pool_name!r}")
    _require_integer(
        "kv_block_size_tokens", kv_block_size_tokens, positive=True)
    _require_integer("max_model_len", max_model_len, positive=True)
    _require_integer("max_batched_tokens", max_batched_tokens, positive=True)
    _require_integer("max_requests", max_requests, positive=True)
    if max_model_len > model.max_position_embeddings:
        raise ValueError(
            "KV capacity max_model_len exceeds the canonical model limit")
    expected_binding = RuntimeMemoryPolicyBinding(
        hardware_id=hardware.hardware_id,
        # The policy records the source file digest for provenance, but a
        # serving simulation is selected by the live HWSpec, not YAML bytes.
        # Do not reject a current model solely because that provenance field
        # changed after policy capture.
        hardware_config_sha256=policy.binding.hardware_config_sha256,
        model_config_sha256=model.config_sha256,
        deployment=deployment,
        worker_role=worker_role,
        tensor_parallel_size=parallelism.tensor_parallel_size,
        pipeline_parallel_size=parallelism.pipeline_parallel_size,
        expert_parallel_size=parallelism.expert_parallel_size,
        data_parallel_size=parallelism.data_parallel_size,
        context_parallel_size=parallelism.context_parallel_size,
        pipeline_layer_partition=pipeline_layer_partition,
        max_model_len=max_model_len,
        max_batched_tokens=max_batched_tokens,
        max_requests=max_requests,
        kv_block_size_tokens=kv_block_size_tokens,
    )
    if policy.binding != expected_binding:
        raise ValueError(
            "runtime memory policy binding disagrees with analytical runtime")
    if ascend_018_cache_block_size is not None:
        refresh = ascend_018_cache_block_size
        if (not isinstance(refresh, Ascend018CacheBlockSize) or scheduler_version != "0.11.0"
                or refresh.requested_tokens != kv_block_size_tokens
                or Ascend018CacheBlockSize.for_model(hardware.hardware_id, "vllm_0_18_0", model,
                    kv_block_size_tokens, enable_prefix_caching=refresh.enable_prefix_caching,
                    enable_chunked_prefill=refresh.enable_chunked_prefill) != refresh):
            raise ValueError("Ascend block size refresh disagrees with the bound model or requested configuration")
        kv_block_size_tokens = refresh.effective_tokens
    rank_budgets = _analytical_rank_budgets(hardware, policy, model, parallelism,
        model_execution_version=model_execution_version,
        scheduler_version=scheduler_version, plain_mla=plain_mla, include_mtp=include_mtp,
        parallel_plan=parallel_plan, v4_weight_storage_profile=v4_weight_storage_profile, kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)
    local_rank_count = parallelism.tensor_parallel_size * parallelism.pipeline_parallel_size
    independent = parallelism.independent_expert_axis
    projected = (independent or parallelism.data_parallel_size > 1 or parallelism.context_parallel_size > 1
                 or parallelism.sequence_parallel_size > 1 or parallelism.decode_context_parallel_size > 1)
    if projected and scheduler_version != "0.30.0":
        raise NotImplementedError("replicated cache allocation requires the vLLM 0.30 control plane")
    local_parallelism = (ParallelConfig(tensor_parallel_size=parallelism.tensor_parallel_size,
        pipeline_parallel_size=parallelism.pipeline_parallel_size,
        enable_expert_parallel=parallelism.enable_expert_parallel and not independent
            and parallelism.tensor_parallel_size > 1) if projected else parallelism)
    # All PCP and orthogonal EP lanes in a DP replica share the native
    # block table. Only DP has independent queues and block counts.
    def _allocator_with_role(budgets):
        kwargs = {"available_memory_by_rank": budgets}
        if pipeline_layer_partition is not None or include_mtp:
            kwargs["pipeline_layer_partition"] = pipeline_layer_partition
        if include_mtp or include_pd_mtp_prefill_capture:
            # Decode-stage MTP requires the native 0.30 allocator, which
            # understands worker_role. P's separate target capture keeps its
            # allocator MTP-off but still binds the actual prefill role.
            kwargs["worker_role"] = policy.binding.worker_role
        return allocator(model, local_parallelism,
            kv_block_size_tokens=kv_block_size_tokens, max_model_len=max_model_len,
            **kwargs)
    allocations = tuple(_allocator_with_role(row) for row in _native_lane_limits(rank_budgets, parallelism))
    if any(not isinstance(allocation, VLLMKVAllocation) for allocation in allocations):
        raise TypeError("native KV allocator must return VLLMKVAllocation")
    allocation = allocations[0]
    if scheduler_version == "0.30.0":
        expected_spec_type = ("MLAAttentionSpec" if plain_mla else
            "FullAttentionSpec" if model.attention_layout == "standard_gqa" else "UniformTypeKVCacheSpecs")
    elif model.attention_layout == "standard_gqa":
        expected_spec_type = "FullAttentionSpec"
    elif model.attention_layout == "mla":
        expected_spec_type = "MLAAttentionSpec"
    elif model.attention_layout == "dsa_mla":
        expected_spec_type = "HeterogeneousMLAAttentionSpec"
    else:
        raise AssertionError("model residency accepted an unsupported attention layout")
    for receipt in allocations:
        if receipt.version != scheduler_version:
            raise RuntimeError("native KV allocation version disagrees with the selected Scheduler")
        if (receipt.kv_spec_type != expected_spec_type
                and not (k3_source and scheduler_version == "0.30.0" and receipt.kv_spec_type == "MambaSpec")
                or receipt.kv_block_size_tokens != kv_block_size_tokens or receipt.max_model_len != max_model_len
                or len(receipt.worker_num_kv_blocks) != local_rank_count
                or any(blocks != receipt.num_kv_blocks for blocks in receipt.worker_num_kv_blocks)
                or len(receipt.worker_allocated_tensor_bytes) != local_rank_count):
            raise RuntimeError("native vLLM KV allocation disagrees with the analytical inputs")
        if not k3_source and not v4 and (
                receipt.num_kv_blocks - 1) * kv_block_size_tokens < max_model_len:
            raise ValueError(f"{pool_name}: native usable KV capacity cannot hold max_model_len after the null page")
    allocated_bytes_by_rank = tuple(allocations[budget.data_parallel_rank].worker_allocated_tensor_bytes[
        budget.pipeline_parallel_rank * parallelism.tensor_parallel_size + budget.tensor_parallel_rank]
        for budget in rank_budgets)
    layer_ranges = (pipeline_layer_ranges(model.num_hidden_layers, parallelism.pipeline_parallel_size, pipeline_layer_partition)
        if pipeline_layer_partition is not None else pipeline_layer_ranges_for_model(model, parallelism.pipeline_parallel_size))
    if k3_source:
        stage_kv_bytes_per_token = (0,) * parallelism.pipeline_parallel_size
    else:
        # Logical rates follow actual PP owners. Native mixed-group arenas
        # below determine physical bytes including padding and aliasing.
        stage_kv_bytes_per_token = tuple(
            model.kv_bytes_per_token_for_layer_range(
                parallelism.tensor_parallel_size,
                *layer_range,
            )
            for layer_range in layer_ranges
        )
    if kv_cache_dtype == "fp8_ds_mla":
        if (model.attention_layout == "dsa_mla" and scheduler_version == "0.30.0"
                and kv_block_size_tokens == FLASH_MLA_FP8_BLOCK_TOKENS):
            stage_kv_bytes_per_token = tuple(
                glm_mla_cache_bytes_per_token(model, cache_dtype=kv_cache_dtype, include_draft=False,
                    layer_start=first, layer_end=end) for first, end in layer_ranges)
        elif not v4 or scheduler_version != "0.30.0":
            raise NotImplementedError("FP8 cache capacity requires native GLM block64 or V4 mixed groups")
    elif kv_cache_dtype != "bf16":
        raise ValueError("unknown cache dtype")
    block_fp8 = uses_block_fp8_startup(model) and scheduler_version == "0.30.0"
    if block_fp8 and include_mtp:
        stage_kv_bytes_per_token = tuple(glm_mla_cache_bytes_per_token(model, cache_dtype=kv_cache_dtype,
            include_draft=True, layer_start=first, layer_end=end) for first, end in layer_ranges)
    rank_kv_bytes_per_token = tuple(
        stage_kv_bytes_per_token[budget.pipeline_parallel_rank]
        for budget in rank_budgets
    )
    logical_rate = max(rank_kv_bytes_per_token)
    kv_bytes_per_token = -(-logical_rate.numerator // logical_rate.denominator) if v4 else logical_rate
    kv_block_bytes = kv_block_size_tokens * kv_bytes_per_token
    if v4 or k3_source:
        row_sizes = tuple(divmod(size, receipt.num_kv_blocks) for receipt in allocations
            for size in receipt.worker_allocated_tensor_bytes)
        if not row_sizes or any(remainder or row <= 0 for row, remainder in row_sizes):
            raise RuntimeError("native mixed-cache arenas must contain positive integral pool rows")
        # PP changes actual hybrid-cache ownership and row widths. The native
        # allocator reconciles block counts, not physical bytes per worker.
        kv_block_bytes = max(row for row, _ in row_sizes)
        if k3_source or include_mtp:
            # Mixed arena rates follow the physical page, including any draft.
            kv_bytes_per_token = -(-kv_block_bytes // kv_block_size_tokens)
        if any(size > budget.available_kv_bytes for size, budget in zip(
                allocated_bytes_by_rank, rank_budgets, strict=True)):
            raise RuntimeError("native mixed-cache arena exceeds its rank-local budget")
    elif model.attention_layout != "dsa_mla":
        for budget, bytes_per_token in zip(
                rank_budgets, rank_kv_bytes_per_token, strict=True):
            local_layers = budget.layer_end - budget.layer_start
            native_bytes_per_block = (
                allocations[budget.data_parallel_rank].kv_page_size_bytes_per_layer * local_layers)
            if native_bytes_per_block != (
                    kv_block_size_tokens * bytes_per_token):
                raise RuntimeError(
                    "native vLLM KV spec bytes disagree with ModelConfig: "
                    f"native={native_bytes_per_block}, "
                    f"model={kv_block_size_tokens * bytes_per_token}")
    for budget, allocated_bytes, bytes_per_token in zip(rank_budgets,
            allocated_bytes_by_rank, rank_kv_bytes_per_token, strict=True):
        if v4 or k3_source:
            # Native mixed groups have different logical token block sizes;
            # the full arena/row validation above owns physical capacity.
            continue
        if allocated_bytes > budget.available_kv_bytes:
            raise RuntimeError(f"{pool_name} rank {budget.rank}: native KV backing exceeds its normal rank budget")
        receipt = allocations[budget.data_parallel_rank]
        # 0.11 get_kv_cache_configs reduces the usable block count to
        # the common minimum without shrinking the per-worker tensors.
        # Surplus complete pages are resident, but never schedulable.
        alignment = (kv_block_size_tokens * bytes_per_token
                     if receipt.version == "0.11.0" else receipt.num_kv_blocks)
        if allocated_bytes % alignment:
            raise RuntimeError(f"{pool_name} rank {budget.rank}: native KV backing contains a partial page")
        if block_fp8 and allocated_bytes != (receipt.num_kv_blocks
                * kv_block_size_tokens * bytes_per_token):
            raise RuntimeError(f"{pool_name} rank {budget.rank}: native GLM cache backing disagrees with "
                f"{bytes_per_token} bytes/token on layers [{budget.layer_start}, {budget.layer_end})")
        if allocated_bytes < receipt.num_kv_blocks * kv_block_size_tokens * bytes_per_token:
            raise RuntimeError(
                "native KV allocation cannot hold its rank-local Scheduler "
                "block count")
    return KVCapacityPlan(
        pool_name=pool_name,
        source_mode="analytical",
        kv_block_size_tokens=kv_block_size_tokens,
        kv_bytes_per_token=kv_bytes_per_token,
        kv_block_bytes=kv_block_bytes,
        num_kv_blocks=min(receipt.num_kv_blocks for receipt in allocations),
        hardware_id=hardware.hardware_id,
        model_config_sha256=model.config_sha256,
        tensor_parallel_size=parallelism.tensor_parallel_size,
        pipeline_parallel_size=parallelism.pipeline_parallel_size,
        expert_parallel_size=parallelism.expert_parallel_size,
        worker_role=worker_role,
        rank_budgets=rank_budgets,
        ascend_018_cache_block_size=ascend_018_cache_block_size,
        native_allocation=allocation,
        native_allocations=allocations,
        independent_expert_axis=independent,
        data_parallel_size=parallelism.data_parallel_size,
        context_parallel_size=parallelism.context_parallel_size,
        pipeline_layer_partition=pipeline_layer_partition,
        v4_weight_storage_profile=v4_weight_storage_profile,
    )


def resolve_glm_block_fp8_kv_capacity_plan(
    policy: RuntimeMemoryPolicy,
    *,
    model: ModelConfig,
    parallelism: ParallelConfig,
    hardware: HWSpec,
    hardware_config_sha256: str,
    allocator: Callable[..., VLLMKVAllocation],
    expert_routing,
    mtp_num_speculative_tokens: int = 0,
    kv_cache_dtype: str = "bf16",
    glm_loop=None,
    sharding=(),
    kv_limit_bytes_per_rank: int | tuple[int, ...] | None = None,
    parallel_plan: ParallelPlan | None = None,
    startup_projection_cache: dict | None = None,
) -> tuple[RuntimeMemoryPolicy, KVCapacityPlan, dict[str, object] | None]:
    """Bind GLM FP8 source residency and small/large-M peaks to normal KV.

    The base framework reserve covers non-Torch runtime state. Source-retained
    constructor state is added once; weights remain a separate rank budget.
    Shared MoE workspace is charged once alongside the larger of the M=1
    and maximum-M nonretained startup peaks of the selected provider. Other reserves
    stay explicit scenario inputs and retain their unverified evidence grade.
    Depth is per instance. A PD producer transferring draft KV includes
    the same draft-layer inventory as its consumer.
    """
    if not isinstance(policy, RuntimeMemoryPolicy) or not isinstance(parallelism, ParallelConfig):
        raise TypeError("GLM capacity requires a runtime memory policy and a physical parallel layout")
    binding = policy.binding
    projected, report = _project_glm_block_fp8_startup_cached(policy, model=model, hardware=hardware,
        parallelism=parallelism, expert_routing=expert_routing, mtp_num_speculative_tokens=mtp_num_speculative_tokens,
        kv_cache_dtype=kv_cache_dtype, glm_loop=glm_loop, sharding=sharding,
        kv_limit_bytes_per_rank=kv_limit_bytes_per_rank, cache=startup_projection_cache)
    plan = resolve_analytical_kv_capacity_plan(
        policy.pool_name, hardware=hardware,
        hardware_config_sha256=hardware_config_sha256, model=model,
        parallelism=parallelism, deployment=binding.deployment,
        worker_role=binding.worker_role,
        kv_block_size_tokens=binding.kv_block_size_tokens,
        max_model_len=binding.max_model_len,
        max_batched_tokens=binding.max_batched_tokens, max_requests=binding.max_requests,
        policy=projected, allocator=allocator, scheduler_version="0.30.0",
        pipeline_layer_partition=binding.pipeline_layer_partition, parallel_plan=parallel_plan,
        include_mtp=mtp_num_speculative_tokens > 0, kv_cache_dtype=kv_cache_dtype, kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)
    if report is None:
        return projected, plan, None
    for budget, detail in zip(plan.rank_budgets, report["rank_budgets"], strict=True):
        if detail["rank"] != budget.rank:
            raise RuntimeError("GLM startup rank order disagrees with analytical capacity")
        detail.update(asdict(budget), native_num_kv_blocks=plan.native_allocations[budget.data_parallel_rank].num_kv_blocks,
            native_allocated_tensor_bytes=plan.native_backing_bytes(budget))
    report.update(native_kv_blocks=plan.num_kv_blocks,
                  native_allocations=[asdict(allocation) for allocation in plan.native_allocations])
    return projected, plan, report


def _projection_cache_token(value):
    """Make a conservative, run-local key component for startup inputs."""
    if isinstance(value, dict):
        return tuple(sorted((str(key), _projection_cache_token(item)) for key, item in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_projection_cache_token(item) for item in value)
    if hasattr(value, "__dataclass_fields__"):
        return (type(value).__qualname__, tuple(
            (field.name, _projection_cache_token(getattr(value, field.name)))
            for field in fields(value)))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _projection_cache_component(value):
    try:
        hash(value)
    except TypeError:
        return _projection_cache_token(value)
    return value


def _startup_projection_cache_key(policy, *, model, hardware, parallelism,
                                  expert_routing, mtp_num_speculative_tokens,
                                  kv_cache_dtype, glm_loop, sharding,
                                  kv_limit_bytes_per_rank, floor_only):
    # pool_name is a reporting label. Every other policy field, including rank
    # budgets and physical storage, remains part of the key. Hardware and model
    # objects are run-local inputs, so identity-sensitive hashing is conservative.
    shared_policy = replace(policy, pool_name="<identical-pool>")
    return (
        _projection_cache_component(shared_policy),
        _projection_cache_component(model),
        _projection_cache_component(hardware),
        _projection_cache_component(parallelism),
        _projection_cache_token(expert_routing),
        mtp_num_speculative_tokens,
        kv_cache_dtype,
        _projection_cache_token(glm_loop),
        _projection_cache_token(sharding),
        _projection_cache_token(kv_limit_bytes_per_rank),
        floor_only,
    )


def _project_glm_block_fp8_startup_cached(policy, *, model, hardware, parallelism,
                                          mtp_num_speculative_tokens,
                                          expert_routing=None, kv_cache_dtype=None,
                                          glm_loop=None, sharding=(), floor_only=False,
                                          kv_limit_bytes_per_rank=None, cache=None):
    if cache is None:
        return _project_glm_block_fp8_startup(
            policy, model=model, hardware=hardware, parallelism=parallelism,
            mtp_num_speculative_tokens=mtp_num_speculative_tokens,
            expert_routing=expert_routing, kv_cache_dtype=kv_cache_dtype,
            glm_loop=glm_loop, sharding=sharding, floor_only=floor_only,
            kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)
    key = _startup_projection_cache_key(
        policy, model=model, hardware=hardware, parallelism=parallelism,
        expert_routing=expert_routing,
        mtp_num_speculative_tokens=mtp_num_speculative_tokens,
        kv_cache_dtype=kv_cache_dtype, glm_loop=glm_loop, sharding=sharding,
        kv_limit_bytes_per_rank=kv_limit_bytes_per_rank, floor_only=floor_only)
    if key in cache:
        projected, report = cache[key]
        # The resolver appends native allocation details to report. Return
        # copies so each pool keeps its own report and mutable nested records.
        return replace(copy.deepcopy(projected), pool_name=policy.pool_name), copy.deepcopy(report)
    projected, report = _project_glm_block_fp8_startup(
        policy, model=model, hardware=hardware, parallelism=parallelism,
        mtp_num_speculative_tokens=mtp_num_speculative_tokens,
        expert_routing=expert_routing, kv_cache_dtype=kv_cache_dtype,
        glm_loop=glm_loop, sharding=sharding, floor_only=floor_only,
        kv_limit_bytes_per_rank=kv_limit_bytes_per_rank)
    cache[key] = (copy.deepcopy(projected), copy.deepcopy(report))
    return projected, report


def _project_glm_block_fp8_startup(policy, *, model, parallelism, hardware, mtp_num_speculative_tokens,
                                  expert_routing=None, kv_cache_dtype=None, glm_loop=None, sharding=(),
                                  floor_only=False, kv_limit_bytes_per_rank=None):
    """Apply worker bytes to the existing external framework and activation reserves once."""
    policy = startup.bind_configured_storage(policy, model, parallelism, hardware)
    requirements = startup.glm_storage_requirements(
        policy, model=model, parallelism=parallelism, hardware=hardware, depth=mtp_num_speculative_tokens,
        expert_routing=expert_routing, kv_cache_dtype=kv_cache_dtype, glm_loop=glm_loop, sharding=sharding,
        floor_only=floor_only)
    if requirements is None:
        # Storage already includes the startup trace.
        return policy, None
    reason, report = requirements.replay_reason, requirements.report
    if reason is not None and not isinstance(kv_limit_bytes_per_rank, tuple):
        raise MissingPoolMemoryPolicy(f"{policy.pool_name}: {reason} needs startup workspace evidence "
            "or explicit replay_kv_bytes_by_rank")
    base_framework = next(r.bytes for r in policy.non_kv_reserves if r.kind == "framework")
    minimum = next(r.bytes for r in policy.non_kv_reserves if r.kind == "activation") if reason is not None else 0
    storage = tuple((base_framework + held, max(minimum, peak)) for held, peak in requirements.storage.by_rank)
    activation_evidence = CapacityEvidence("framework_source", requirements.activation_source, None)
    framework_evidence = CapacityEvidence("framework_source", requirements.framework_source,
        None if glm_loop is None else glm_loop.config_sha256)
    # Keep the public uniform envelope for reporting. Each allocator rank
    # consumes its own retained and transient components, never their cross-rank maxima.
    framework_bytes = max(row[0] for row in storage)
    activation_bytes = max(row[1] for row in storage)
    projected = replace(policy, non_kv_reserves=tuple(
        RuntimeMemoryReserve("activation", activation_bytes, activation_evidence)
        if reserve.kind == "activation" else
        RuntimeMemoryReserve("framework", framework_bytes, framework_evidence)
        if reserve.kind == "framework" else reserve
        for reserve in policy.non_kv_reserves),
        source_storage_by_rank=storage if report is None or len(set(storage)) > 1 else (),
        replay_only=reason is not None,
        reserve_scope=_UNVERIFIED_RESERVE_SCOPE, completeness_assertion=_UNVERIFIED_COMPLETENESS)
    if report is None:
        return projected, None
    report.update(base_framework_reserve_bytes=base_framework,
                  non_kv_reserves=[asdict(reserve) for reserve in projected.non_kv_reserves],
                  policy_evidence_status=projected.evidence_status)
    return projected, report


def resolve_symbolic_kv_capacity_plan(
    policy: RuntimeMemoryPolicy,
    *,
    model: ModelConfig,
    parallelism: ParallelConfig,
    hardware: HWSpec,
    hardware_config_sha256: str,
    source_profile: str,
    scheduler_version: str,
    allocator: Callable[..., VLLMKVAllocation],
    framework_source_epoch=None,
    source_use_deep_gemm=None,
    workspace_initial_capacity_bytes=None,
    indexer_max_logits_mb=None,
    expert_routing=None,
    v4_weight_storage_profile=None,
    collective_configs=(),
    model_execution_version="vllm_0_30_0",
    source_lifetime_policy=None,
    source_compilation_options=None,
    ascend_018_cache_block_size=None,
) -> tuple[RuntimeMemoryPolicy, KVCapacityPlan, dict[str, object]]:
    """Use traced startup lifetimes in the ordinary physical KV budget.

    Constructor limits come only from the bound policy. No debug block count
    or observed activation bytes enter the source calculation. External
    non-activation policy values remain explicit unverified budget inputs;
    this function does not derive them from a startup accounting remainder.
    The returned native allocation is usable by the existing CPU Scheduler,
    while missing complete runtime reserves still reject normal acceptance.
    """
    projected, prediction = project_symbolic_activation_policy(policy, model=model,
        parallelism=parallelism, hardware=hardware, source_profile=source_profile,
        framework_source_epoch=framework_source_epoch, source_use_deep_gemm=source_use_deep_gemm,
        workspace_initial_capacity_bytes=workspace_initial_capacity_bytes,
        indexer_max_logits_mb=indexer_max_logits_mb, expert_routing=expert_routing,
        collective_configs=collective_configs, model_execution_version=model_execution_version,
        source_lifetime_policy=source_lifetime_policy, source_compilation_options=source_compilation_options)
    binding = projected.binding
    plan = resolve_analytical_kv_capacity_plan(projected.pool_name, hardware=hardware,
        hardware_config_sha256=hardware_config_sha256, model=model, parallelism=parallelism,
        deployment=binding.deployment, worker_role=binding.worker_role,
        kv_block_size_tokens=binding.kv_block_size_tokens, max_model_len=binding.max_model_len,
        max_batched_tokens=binding.max_batched_tokens, max_requests=binding.max_requests,
        policy=projected, allocator=allocator, scheduler_version=scheduler_version,
        v4_weight_storage_profile=v4_weight_storage_profile, ascend_018_cache_block_size=ascend_018_cache_block_size)
    external = tuple({"kind": reserve.kind, "bytes": reserve.bytes,
        "provenance": asdict(reserve.provenance), "analytically_derived": False,
        "runtime_binding_verified": False} for reserve in policy.non_kv_reserves if reserve.kind != "activation")
    report = {"source": "symbolic_startup_lifetimes_to_native_kv_allocation",
        "capacity_mode": plan.source_mode, "scheduler_version": scheduler_version,
        "model_execution_version": model_execution_version,
        "startup_prediction": prediction, "activation_budget": prediction["activation_policy_budget"],
        "weight_resident_bytes_by_rank": {str(rank.rank): rank.model_weight_resident_bytes for rank in plan.rank_budgets},
        "available_kv_bytes_by_rank": {str(rank.rank): rank.available_kv_bytes for rank in plan.rank_budgets},
        "native_kv_blocks": plan.num_kv_blocks, "non_activation_policy_inputs": external,
        "unknown_source_memory_categories": tuple(prediction["uncovered"]),
        "normal_capacity_accepted": False,
        "normal_capacity_rejection_reasons": (
            "inherited non-activation policy inputs are not a complete independently bound runtime ledger",
            "source startup allocation lifetimes do not establish the uncovered runtime memory categories"),
        "startup_log_comparison": None,
        "startup_log_comparison_unavailable_reason": "no matching source-profile and constructor-bound startup observation supplied"}
    return projected, plan, report


def resolve_debug_kv_capacity_plan(
    pool_name: str,
    *,
    kv_block_size_tokens: int,
    kv_bytes_per_token: int,
    num_kv_blocks: int,
    ascend_018_cache_block_size: Ascend018CacheBlockSize | None = None,
) -> KVCapacityPlan:
    """Construct the explicitly named fixture/debug-only capacity path."""

    for name, value in (
            ("kv_block_size_tokens", kv_block_size_tokens),
            ("kv_bytes_per_token", kv_bytes_per_token),
            ("num_kv_blocks", num_kv_blocks)):
        _require_integer(name, value, positive=True)
    return KVCapacityPlan(
        pool_name=pool_name,
        source_mode="debug_explicit_block_count",
        ascend_018_cache_block_size=ascend_018_cache_block_size,
        kv_block_size_tokens=kv_block_size_tokens,
        kv_bytes_per_token=kv_bytes_per_token,
        kv_block_bytes=kv_block_size_tokens * kv_bytes_per_token,
        num_kv_blocks=num_kv_blocks,
        hardware_id=None,
        model_config_sha256=None,
        tensor_parallel_size=None,
        pipeline_parallel_size=None,
        expert_parallel_size=None,
        worker_role=None,
        rank_budgets=(),
        native_allocation=None,
    )


def resolve_debug_vllm030_byte_budget_capacity_plan(
    pool_name: str,
    *,
    native_allocation: VLLMKVAllocation,
) -> KVCapacityPlan:
    """Represent a mathematical byte-budget run without normal-capacity claims."""

    if not isinstance(native_allocation, VLLMKVAllocation) or native_allocation.version != "0.30.0":
        raise TypeError("debug native byte-budget capacity requires a vLLM0.30 allocation")
    sizes = native_allocation.worker_allocated_tensor_bytes
    if not sizes or any(size != sizes[0] for size in sizes):
        raise ValueError("debug native byte-budget capacity requires a uniform shared arena")
    if sizes[0] % native_allocation.num_kv_blocks:
        raise ValueError("debug native arena must contain whole shared-pool blocks")
    kv_block_bytes = sizes[0] // native_allocation.num_kv_blocks
    kv_bytes_per_token = -(-kv_block_bytes // native_allocation.kv_block_size_tokens)
    return KVCapacityPlan(
        pool_name=pool_name,
        source_mode="debug_explicit_block_count",
        kv_block_size_tokens=native_allocation.kv_block_size_tokens,
        kv_bytes_per_token=kv_bytes_per_token,
        kv_block_bytes=kv_block_bytes,
        num_kv_blocks=native_allocation.num_kv_blocks,
        hardware_id=None,
        model_config_sha256=None,
        tensor_parallel_size=None,
        pipeline_parallel_size=None,
        expert_parallel_size=None,
        worker_role=None,
        rank_budgets=(),
        native_allocation=native_allocation,
    )


def project_ffn_capacity(model, deployment, hardware_by_id, attention_policies, *, distributed=None):
    """Budget non-Scheduler AF workers, including replicas that receive no requests.

    No FFN startup measurements are present. Retain the full corresponding
    Attention worker's six reserve assumptions for each matching FFN lane.
    The independent executed-source lower bound below remains a separate
    check and never becomes a measured reserve or an extra allocation.
    """
    from astermind.engine.compute.uni3sim.src.serving.deployment.af_disagg import reciprocal_activation_routes
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import worker_role_operator_group

    routes = reciprocal_activation_routes(deployment)
    if deployment.mode not in ("af_disagg", "pd_af_disagg") or not routes:
        raise ValueError("FFN capacity requires paired AF workers")
    result = {}
    for pool in deployment.worker_pools.values():
        if worker_role_operator_group(pool.role) != "ffn":
            continue
        peer = deployment.worker_pools[routes[pool.name].destination_pool]
        policy = attention_policies[peer.name]
        hardware = hardware_by_id[pool.hardware_id]
        parallel = pool.parallel_plan.config
        if hardware.hardware_id != pool.hardware_id or pool.hardware_id != peer.hardware_id:
            raise NotImplementedError(f"{pool.name}: AF reserve projection needs the same hardware source")
        attention = peer.parallel_plan.config
        binding = policy.binding
        if (policy.pool_name != peer.name or binding.model_config_sha256 != model.config_sha256
                or binding.hardware_id != pool.hardware_id or binding.worker_role != peer.role
                or binding.deployment != deployment.mode or binding.tensor_parallel_size != attention.tensor_parallel_size
                or binding.pipeline_parallel_size != attention.pipeline_parallel_size):
            raise ValueError(f"{pool.name}: AF reserve source disagrees with its Attention peer")
        physical = hardware.resource_by_role("dram").size_bytes
        utilized = policy.utilized_hbm_bytes(physical)
        reserve = policy.non_kv_reserve_bytes
        rows = []
        deltas = projection_weight_deltas(model, pool, distributed)
        workers = model_rank_residencies(model, parallel, worker_role="ffn", af_deployment=deployment.mode,
            parallel_plan=pool.parallel_plan,
            pipeline_layer_partition=pool_layer_partition(model, pool), model_execution_version="vllm_0_30_0")
        for rank, residency in zip(pool.ranks, _adjust_projection_residency(workers, deltas), strict=True):
            available = utilized - residency.weight_resident_bytes - reserve
            if available < 0:
                raise ValueError(f"{pool.name} rank {rank}: FFN weights ({residency.weight_resident_bytes}) "
                                 f"plus assumed non-KV reserves ({reserve}) exceed HBM budget {utilized}")
            rows.append(dict(physical_rank=rank, rank=residency.rank, physical_hbm_bytes=physical,
                layer_start=residency.layer_start, layer_end=residency.layer_end,
                tensor_parallel_rank=residency.tensor_parallel_rank, pipeline_parallel_rank=residency.pipeline_parallel_rank,
                data_parallel_rank=residency.data_parallel_rank, expert_parallel_rank=residency.expert_parallel_rank,
                context_parallel_rank=residency.context_parallel_rank,
                utilized_hbm_bytes=utilized, model_weight_resident_bytes=residency.weight_resident_bytes,
                non_kv_reserve_bytes=reserve, native_kv_backing_bytes=0,
                remaining_budget_bytes=available, physical_hbm_remaining_bytes=physical - utilized + available))
        result[pool.name] = dict(role=pool.role, hardware=pool.hardware_id, ranks=pool.ranks, rank_budgets=rows,
            **({"projection_weight_delta_by_rank": deltas} if deltas else {}),
            reserve_source_pool=peer.name, evidence_status="unverified_analytical_assumption",
            reserve_scope="same non-KV allowances and utilization as the paired Attention worker",
            normal_capacity_accepted=False)
    return result


def validate_ffn_source_capacity(source_memory, *, model, deployment, hardware_by_id, ffn_capacity=None):
    """Reject impossible known FFN storage; never infer absent runtime reserves."""
    from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import worker_role_operator_group
    if not isinstance(source_memory, Mapping) or not isinstance(model, ModelConfig):
        raise TypeError("FFN source capacity requires canonical model and source memory")
    ffns = tuple(pool for pool in deployment.worker_pools.values()
        if worker_role_operator_group(pool.role) == "ffn")
    if not ffns:
        return {"pools": {}, "normal_capacity_accepted": False}
    reported, total = source_memory["reported_steps"], source_memory["total_simulation_steps"]
    all_reported = source_memory["all_steps_reported"]
    if (type(reported) is not int or type(total) is not int or total <= 0 or not 0 <= reported <= total
            or type(all_reported) is not bool or all_reported != (reported == total)
            or source_memory["complete"] is not False or source_memory["normal_capacity_accepted"] is not False):
        raise ValueError("FFN source capacity requires honest observed-step coverage without normal acceptance")
    pools = {}
    for pool in ffns:
        if pool.name not in source_memory["pools"]:
            pools[pool.name] = {"status": "unavailable_unexecuted_ffn_source", "ranks": {},
                "normal_capacity_accepted": False}
            continue
        hardware = hardware_by_id[pool.hardware_id]
        if not isinstance(hardware, HWSpec) or hardware.hardware_id != pool.hardware_id:
            raise ValueError("FFN source capacity requires its actual pool HWSpec")
        capacity = hardware.resource_by_role("dram").size_bytes
        _require_integer("FFN physical_hbm_bytes", capacity, positive=True)
        records = source_memory["pools"][pool.name]["ranks"]
        if (not isinstance(records, Mapping) or set(records) != {str(rank) for rank in pool.ranks}
                or len(set(pool.ranks)) != len(pool.ranks)):
            raise ValueError("FFN source capacity requires every physical rank exactly")
        peaks = {rank: _validated_source_peak_witness(record) for rank, record in records.items()}
        # Unsupported inventories remain explicit; no zero/reserve surrogate.
        try:
            residency = model_rank_residencies(model, pool.parallel_plan.config, worker_role="ffn",
                af_deployment=deployment.mode, pipeline_layer_partition=pool_layer_partition(model, pool),
                model_execution_version="vllm_0_30_0")
        except NotImplementedError as error:
            pools[pool.name] = {"status": "unsupported_ffn_weight_residency", "reason": str(error),
                "ranks": {rank: {"known_activation_peak_bytes": peak, "witness_step_id": step,
                    "model_weight_resident_bytes": None, "runtime_reserves_bytes": None}
                    for rank, (peak, step) in peaks.items()}, "normal_capacity_accepted": False}
            continue
        if ffn_capacity is not None and "projection_weight_delta_by_rank" in ffn_capacity[pool.name]:
            residency = _adjust_projection_residency(residency, ffn_capacity[pool.name]["projection_weight_delta_by_rank"])
        if len(residency) != len(pool.ranks):
            raise ValueError("FFN source residency disagrees with physical placement")
        rows = {}
        for local, weights in enumerate(residency):
            rank = pool.ranks[local]
            peak, step_id = peaks[str(rank)]
            lower_bound = weights.weight_resident_bytes + peak
            if lower_bound > capacity:
                raise ValueError(f"known FFN weights plus source peak exceed physical HBM: pool={pool.name} "
                    f"rank={rank} step={step_id} known={lower_bound} capacity={capacity}")
            rows[str(rank)] = {"capacity_local_rank": local,
                "model_weight_resident_bytes": weights.weight_resident_bytes,
                "known_activation_peak_bytes": peak, "witness_step_id": step_id,
                "physical_hbm_bytes": capacity, "known_weight_plus_source_peak_bytes": lower_bound,
                "physical_hbm_lower_bound_margin_bytes": capacity - lower_bound,
                "runtime_reserves_bytes": None, "normal_capacity_accepted": False}
        pools[pool.name] = {"status": "known_source_lower_bound_fits_physical_hbm_unknown_reserves",
            "ranks": rows, "normal_capacity_accepted": False}
    return {"pools": pools, "normal_capacity_accepted": False,
        "reported_steps": reported, "total_simulation_steps": total, "all_steps_reported": all_reported,
        "scope": "ffn_weights_plus_observed_source_lower_bound_not_complete_worker_budget",
        "limitations": ("runtime_utilization_and_reserves_not_supplied", "no_KV_plan_for_FFN",
            "executed_request_peak_is_not_startup_or_all_workloads_bound")}


def _validated_source_peak_witness(record):
    peak, witness, step_id = record["known_activation_peak_bytes"], record["peak_live_storage"], record["step_id"]
    if (type(peak) is not int or peak < 0 or not isinstance(step_id, str) or not step_id
            or not isinstance(witness, (tuple, list))
            or any(not isinstance(item, Mapping)
                or not isinstance(item["allocation_id"], str) or not item["allocation_id"]
                or type(item["size_bytes"]) is not int or item["size_bytes"] <= 0 for item in witness)
            or len({item["allocation_id"] for item in witness}) != len(witness)
            or sum(item["size_bytes"] for item in witness) != peak):
        raise ValueError("source capacity peak requires its unique live-storage witness")
    return peak, step_id


def validate_v4_context_replay_peaks(source_pool, pool, *, resident_floor, replay_by_rank, physical_hbm):
    """Check the known live storage on top of each declared mixed-cache budget.

    Resident floors use deployment order, while replay bytes are keyed by
    physical rank. The unknown part of residency and startup remains open.
    """
    ranks = pool.ranks
    records = source_pool["ranks"]
    if set(records) != {str(rank) for rank in ranks} or set(replay_by_rank) != set(ranks):
        raise ValueError(f"{pool.name}: V4 context replay requires every physical rank")
    _require_integer("physical_hbm", physical_hbm, positive=True)
    for rank, floor in zip(ranks, resident_floor, strict=True):
        _require_integer("resident_floor", floor, positive=True)
        declared = replay_by_rank[rank]
        _require_integer("replay_kv_bytes", declared, positive=True)
        peak, step = _validated_source_peak_witness(records[str(rank)])
        remaining = physical_hbm - floor - declared
        if peak > remaining:
            raise ValueError(f"{pool.name} rank {rank} step {step}: known activation peak {peak} bytes "
                             f"exceeds remaining V4 context replay headroom {remaining} bytes")


def _inactive_source_ranks(source_pool, placement, plan):
    """Reconcile complete idle DP queues separately from executed witnesses."""
    if "inactive_physical_ranks" not in source_pool:
        return ()
    idle = source_pool["inactive_physical_ranks"]
    if (not isinstance(plan, KVCapacityPlan) or not plan.independent_expert_axis
            or plan.data_parallel_size <= 1 or len(plan.rank_budgets) != len(placement)
            or not isinstance(idle, tuple) or any(type(r) is not int for r in idle)
            or len(set(idle)) != len(idle) or not set(idle) < set(placement)):
        raise ValueError("inactive source ranks require independent expert replicas")
    inactive = set(idle)
    replicas = {b.data_parallel_rank for b in plan.rank_budgets if placement[b.rank] in inactive}
    if any((placement[b.rank] in inactive) != (b.data_parallel_rank in replicas) for b in plan.rank_budgets):
        raise ValueError("inactive source ranks must cover whole DP replicas")
    return idle


def validate_known_activation_peaks(source_pool, policy, placement, *, ffn_pool=None, replay_plan=None):
    """Validate known storage even without a separate native workspace bound."""
    name = policy.pool_name if ffn_pool is None else ffn_pool
    records = source_pool["ranks"]
    idle = _inactive_source_ranks(source_pool, placement, replay_plan)
    if set(records) != {str(rank) for rank in placement if rank not in idle}:
        raise ValueError(f"{name}: source activation coverage disagrees with physical ranks")
    component = next(row.bytes for row in policy.non_kv_reserves if row.kind == "activation")
    limit = policy.non_kv_reserve_bytes if policy.has_combined_non_kv_reserve else component
    peaks = {}
    workspace = _workspace_for_policy(policy, len(placement)) if ffn_pool is None else None
    if policy.replay_only and (not isinstance(replay_plan, KVCapacityPlan)
            or replay_plan.pool_name != name or len(replay_plan.rank_budgets) != len(placement)):
        raise ValueError(f"{name}: explicit replay needs its actual physical rank budgets")
    if policy.replay_only:
        # Startup scratch and a later request peak need not coexist. Both
        # must fit after permanently held buffers and the declared KV cap.
        headroom = tuple(row.withheld_kv_bytes + (policy.source_storage_by_rank[row.rank][1]
            if policy.source_storage_by_rank else 0) for row in replay_plan.rank_budgets)
    for index, physical in enumerate(placement):
        if physical in idle:
            continue
        rank = str(physical)
        record = records[rank]
        if policy.replay_only:
            limit = headroom[index]
        elif policy.source_storage_by_rank and ffn_pool is None:
            limit = policy.source_storage_by_rank[index][1]
        peak, step_id = _validated_source_peak_witness(record)
        if workspace is not None:
            required, _ = workspace.ranks[index].reconcile(peak, record)
            if required > limit:
                raise ValueError(f"{name} rank {rank} step {step_id}: known activation plus workspace "
                                 f"requires {required} bytes, exceeding the reserve of {limit} bytes")
        if peak > limit:
            if policy.replay_only:
                raise ValueError(f"{name} rank {rank} step {step_id}: known activation peak {peak} bytes "
                                 f"exceeds remaining replay headroom {limit}")
            raise ValueError(f"{name} rank {rank} step {step_id}: known activation peak "
                             f"{peak} bytes exceeds {'activation' if component else 'aggregate non-KV'} "
                             f"reserve of {limit} bytes")
        peaks[rank] = peak
    coverage = {"inactive_physical_ranks": idle} if idle else {}
    if policy.replay_only:
        return dict(**coverage, status="explicit_replay_known_peak_only", known_activation_peak_bytes=peaks,
                    headroom_bytes=headroom,
                    normal_capacity_accepted=False)
    status = "token_allocator" if component else "aggregate_reserve"
    return dict(**coverage, status=status if ffn_pool is None else "paired_attention_reserve_assumption",
                known_activation_peak_bytes=peaks, reserve_bytes=(
                    tuple(v for _, v in policy.source_storage_by_rank) if policy.source_storage_by_rank
                    and ffn_pool is None else limit), normal_capacity_accepted=False)


def _workspace_for_policy(policy, count, explicit=None):
    """A separate workspace fits inside the policy, never on top of its reserves."""
    workspace = policy.implementation.workspace if policy.implementation is not None else None
    if explicit is not None:
        if workspace is not None:
            raise ValueError("cannot override a bound workspace with a second declaration")
        workspace = ExecutionWorkspace.bind(explicit, count)
    if workspace is None:
        return None
    if len(workspace.ranks) != count:
        raise ValueError("workspace needs one declaration per physical rank")
    envelope = {r.kind: r.bytes for r in policy.non_kv_reserves}
    if workspace.communication > envelope["communication"]:
        raise ValueError("source pipeline working storage exceeds the communication reserve")
    for local, demand in enumerate(workspace.ranks):
        retained, temporary = (policy.source_storage_by_rank[local] if policy.source_storage_by_rank
                               else (envelope["framework"], envelope["activation"]))
        if demand.retained > retained:
            raise ValueError("source worker persistent storage and sparse workspace exceed the framework reserve")
        if demand.temporary > temporary:
            raise ValueError(f"source activation exceeds normal activation budget: pool={policy.pool_name} "
                             f"rank={local} required={demand.temporary} budget={temporary}")
    return workspace


def validate_source_activation_capacity(
    source_memory: Mapping[str, object],
    *,
    plans: Iterable[KVCapacityPlan],
    policy_config: RuntimeMemoryPolicyConfig,
    pool_ranks: Mapping[str, tuple[int, ...]],
    source_workspace_budget: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Require executed source peaks to fit the existing normal rank ledger.

    Native KV backing bytes and all existing non-activation reserves stay
    charged. A complete source workspace bound is required before a verified
    policy can establish normal analytical capacity; peaks alone cannot.
    """
    if not isinstance(source_memory, Mapping):
        raise TypeError("normal source capacity requires the actual source memory report")
    if not isinstance(policy_config, RuntimeMemoryPolicyConfig):
        raise TypeError("normal source capacity requires a bound runtime policy")
    normalized = tuple(plans)
    if not normalized or any(not isinstance(plan, KVCapacityPlan) for plan in normalized):
        raise TypeError("normal source capacity requires canonical capacity plans")
    names = tuple(plan.pool_name for plan in normalized)
    if len(set(names)) != len(names):
        raise ValueError("normal source capacity requires unique scheduler pools")
    policy_config.validate_scheduler_pools(names)
    if (not isinstance(pool_ranks, Mapping) or set(pool_ranks) != set(names)
            or any(not isinstance(ranks, tuple) or not ranks
                or any(type(rank) is not int or rank < 0 for rank in ranks)
                for ranks in pool_ranks.values())):
        raise ValueError("normal source capacity requires exact physical rank placement")
    physical_ranks = tuple(rank for ranks in pool_ranks.values() for rank in ranks)
    if len(set(physical_ranks)) != len(physical_ranks):
        raise ValueError("normal source capacity pools cannot share physical ranks")
    reported, total = source_memory["reported_steps"], source_memory["total_simulation_steps"]
    if (type(reported) is not int or type(total) is not int or total <= 0
            or reported != total or source_memory["all_steps_reported"] is not True):
        raise ValueError("normal source capacity requires every executed forward's memory report")
    if source_memory["complete"] is not False or source_memory["normal_capacity_accepted"] is not False:
        raise ValueError("source peaks cannot claim complete normal capacity")
    source_pools = source_memory["pools"]
    if not isinstance(source_pools, Mapping) or set(source_pools) != set(names):
        raise ValueError("normal source capacity must cover every source pool exactly")
    reconciled = {}
    workspaces = []
    for plan in normalized:
        if plan.source_mode != "analytical" or plan.native_allocation is None:
            raise ValueError("normal source capacity cannot validate debug block-count capacity")
        policy = policy_config.policy_for_pool(plan.pool_name)
        binding = policy.binding
        if (plan.hardware_id, plan.model_config_sha256, plan.tensor_parallel_size,
                plan.pipeline_parallel_size, plan.expert_parallel_size, plan.data_parallel_size, plan.context_parallel_size, plan.pipeline_layer_partition, plan.worker_role,
                (plan.ascend_018_cache_block_size.requested_tokens if plan.ascend_018_cache_block_size is not None
                    else plan.kv_block_size_tokens), plan.native_allocation.max_model_len) != (
                binding.hardware_id, binding.model_config_sha256, binding.tensor_parallel_size,
                binding.pipeline_parallel_size, binding.expert_parallel_size, binding.data_parallel_size, binding.context_parallel_size, binding.pipeline_layer_partition, binding.worker_role,
                binding.kv_block_size_tokens, binding.max_model_len):
            raise ValueError("normal source capacity plan disagrees with its runtime policy binding")
        placement = pool_ranks[plan.pool_name]
        records = source_pools[plan.pool_name]["ranks"]
        idle = _inactive_source_ranks(source_pools[plan.pool_name], placement, plan)
        if (len(placement) != len(plan.rank_budgets) or not isinstance(records, Mapping)
                or set(records) != {str(rank) for rank in placement if rank not in idle}):
            raise ValueError("normal source capacity requires every physical rank of its pool")
        workspace = _workspace_for_policy(policy, len(plan.rank_budgets), source_workspace_budget)
        workspaces.append(workspace)
        combined = policy.has_combined_non_kv_reserve and workspace is None
        # A combined allocation can bound the known peak, but cannot
        # certify a separate activation or complete workspace allowance.
        activation = (policy.non_kv_reserve_bytes if combined else
            next(item.bytes for item in policy.non_kv_reserves if item.kind == "activation"))
        other_reserves = policy.non_kv_reserve_bytes - activation
        rank_results = {}
        for budget in plan.rank_budgets:
            physical_rank = placement[budget.rank]
            if (budget.non_kv_reserve_bytes != policy.rank_reserve_bytes(budget.rank)
                    or budget.utilized_hbm_bytes != policy.utilized_hbm_bytes(budget.physical_hbm_bytes)):
                raise ValueError("normal source capacity rank budget lost its bound runtime reserves")
            native_bytes = plan.native_backing_bytes(budget)
            if physical_rank in idle:
                if native_bytes > budget.available_kv_bytes:
                    raise ValueError("native KV backing exceeds its normal rank budget")
                continue
            record = records[str(physical_rank)]
            peak, step_id = _validated_source_peak_witness(record)
            required_activation, detail = ((peak, {}) if workspace is None
                                           else workspace.ranks[budget.rank].reconcile(peak, record))
            if policy.source_storage_by_rank:
                activation = policy.source_storage_by_rank[budget.rank][1]
                other_reserves = policy.rank_reserve_bytes(budget.rank) - activation
            headroom = (budget.utilized_hbm_bytes - budget.model_weight_resident_bytes
                - native_bytes - other_reserves)
            if required_activation > activation:
                kind = "aggregate non-KV" if combined else "activation"
                raise ValueError(f"source activation exceeds normal {kind} budget: pool={plan.pool_name} "
                    f"rank={physical_rank} step={step_id} required={required_activation} budget={activation}")
            if required_activation > headroom:
                raise ValueError(f"source activation exceeds normal non-KV headroom: pool={plan.pool_name} "
                    f"rank={physical_rank} step={step_id} required={required_activation} headroom={headroom}")
            if native_bytes > budget.available_kv_bytes:
                raise ValueError("native KV backing exceeds its normal rank budget")
            row = {
                "capacity_local_rank": budget.rank, "known_activation_peak_bytes": peak,
                "witness_step_id": step_id, "activation_budget_bytes": activation,
                "model_weight_resident_bytes": budget.model_weight_resident_bytes,
                "native_kv_backing_bytes": native_bytes, "other_reserve_bytes": other_reserves,
                "utilized_hbm_bytes": budget.utilized_hbm_bytes,
                "source_non_kv_headroom_bytes": headroom,
                "required_activation_bytes": required_activation,
                "activation_budget_margin_bytes": activation - required_activation,
                "headroom_margin_bytes": headroom - required_activation}
            if combined:
                row["aggregate_non_kv_bytes"] = row.pop("activation_budget_bytes")
                row["aggregate_margin_over_known_peak_bytes"] = row.pop("activation_budget_margin_bytes")
            row.update(detail)
            rank_results[str(physical_rank)] = row
        reconciled[plan.pool_name] = {"ranks": rank_results,
            "policy_evidence_status": policy.evidence_status}
        if idle:
            reconciled[plan.pool_name]["inactive_physical_ranks"] = idle
        if combined:
            reconciled[plan.pool_name]["reserve_basis"] = "aggregate_non_kv_assumption"
    # The legacy complete report carries a single shared bound. Different
    # pool declarations still have their individual checked peak ledgers.
    complete_policy = (all(w is not None and w.evidence == workspaces[0].evidence for w in workspaces)
        and all("inactive_physical_ranks" not in pool for pool in reconciled.values())
        and all(policy_config.policy_for_pool(name).evidence_status == "verified_runtime_evidence"
            for name in names))
    if complete_policy:
        return {"reported_steps": reported, "total_simulation_steps": total,
            "pools": reconciled, "normal_capacity_accepted": True,
            "source_workspace_budget": dict(workspaces[0].evidence),
            "scope": "complete_bound_source_reserve_ledger_and_all_executed_forward_peaks_fit",
            "limitations": ("analytical_source_budget_not_measured_h200_runtime_acceptance",
                "executed_peaks_are_validation_witnesses_not_fitted_reserve_parameters")}
    return {"reported_steps": reported, "total_simulation_steps": total,
        "pools": reconciled, "normal_capacity_accepted": False,
        "scope": "executed_forward_known_source_peaks_fit_existing_normal_budget_only",
        "limitations": ("executed_request_maximum_is_not_a_startup_or_all_workloads_bound",
            "unrepresented_compiler_workspace_and_runtime_memory_remain_unknown",
            "existing_policy_reserves_and_evidence_status_are_unchanged")}


def _capacity_source_sequence_axes(plan: KVCapacityPlan, model: ModelConfig) -> tuple[int, bool, bool]:
    """Describe the actual family program; CP alone never enables SP."""
    if not (plan.data_parallel_size > 1 and plan.expert_parallel_size > 1 and plan.tensor_parallel_size > 1):
        return 1, False, False
    if model.model_type == "qwen3_moe":
        model_sp, moe_sp = False, True
    elif model.model_type in ("glm_moe_dsa", "deepseek_v3", "kimi_k2"):
        model_sp, moe_sp = plan.pipeline_parallel_size == 1, True
    elif model.model_type in ("kimi_linear", "deepseek_v4", "deepseek_v41"):
        model_sp = moe_sp = plan.pipeline_parallel_size == 1
    else:
        raise NotImplementedError("capacity manifest has no source sequence-parallel semantics for this model family")
    return plan.tensor_parallel_size if moe_sp else 1, model_sp, moe_sp


def kv_capacity_manifest(
    plans: Iterable[KVCapacityPlan],
    policy_config: Optional[RuntimeMemoryPolicyConfig],
    *,
    models_by_pool: Mapping[str, ModelConfig] | None = None,
) -> dict[str, object]:
    """Serialize capacity and source axes bound to each actual model config.

    Analytical plans require complete model bindings. Debug plans carry no
    source model identity and must leave models_by_pool unset.
    """

    normalized = tuple(plans)
    if not normalized or any(
            not isinstance(plan, KVCapacityPlan) for plan in normalized):
        raise ValueError("KV capacity manifest requires resolved plans")
    pool_names = tuple(plan.pool_name for plan in normalized)
    if len(pool_names) != len(set(pool_names)):
        raise ValueError("KV capacity manifest pool names must be unique")
    modes = {plan.source_mode for plan in normalized}
    if policy_config is None:
        if modes != {"debug_explicit_block_count"}:
            raise ValueError(
                "KV capacity manifest without a runtime policy is debug-only")
        source_path = None
        source_sha256 = None
    elif isinstance(policy_config, RuntimeMemoryPolicyConfig):
        if modes != {"analytical"}:
            raise ValueError(
                "runtime memory policy requires analytical capacity plans")
        policy_config.validate_scheduler_pools(pool_names)
        source_path = policy_config.source_path
        source_sha256 = policy_config.source_sha256
    else:
        raise TypeError(
            "policy_config must be RuntimeMemoryPolicyConfig or null")
    if modes == {"analytical"}:
        if not isinstance(models_by_pool, Mapping) or set(models_by_pool) != set(pool_names):
            raise ValueError("analytical capacity manifest requires exact models_by_pool bindings")
        for plan in normalized:
            model = models_by_pool[plan.pool_name]
            if not isinstance(model, ModelConfig):
                raise TypeError("capacity manifest model binding must be ModelConfig")
            if (model.config_sha256 != plan.model_config_sha256
                    or model.config_sha256 != policy_config.policy_for_pool(plan.pool_name).binding.model_config_sha256):
                raise ValueError("capacity manifest model binding disagrees with the plan or policy identity")
    elif modes == {"debug_explicit_block_count"}:
        if models_by_pool is not None:
            raise ValueError("debug capacity manifest cannot claim source model bindings")
    else:
        raise AssertionError("validated capacity manifest source modes disappeared")
    entries = []
    for plan in sorted(normalized, key=lambda item: item.pool_name):
        if plan.source_mode == "analytical":
            source_sp, model_sp, moe_sp = ((1, False, False) if plan.independent_expert_axis else
                _capacity_source_sequence_axes(plan, models_by_pool[plan.pool_name]))
        elif plan.source_mode == "debug_explicit_block_count":
            source_sp, model_sp, moe_sp = 1, False, False
        else:
            raise AssertionError("validated capacity plan mode disappeared")
        policy = (
            None
            if policy_config is None
            else policy_config.policy_for_pool(plan.pool_name)
        )
        entries.append({
            "pool_name": plan.pool_name,
            "source_mode": plan.source_mode,
            "hardware_id": plan.hardware_id,
            "model_config_sha256": plan.model_config_sha256,
            "worker_role": plan.worker_role,
            "tensor_parallel_size": plan.tensor_parallel_size,
            "pipeline_parallel_size": plan.pipeline_parallel_size,
            "expert_parallel_size": plan.expert_parallel_size,
            "data_parallel_size": plan.data_parallel_size,
            "context_parallel_size": plan.context_parallel_size,
            "pipeline_layer_partition": plan.pipeline_layer_partition,
            "source_sequence_parallel_size": source_sp,
            "source_model_sequence_parallel": model_sp,
            "source_moe_sequence_parallel": moe_sp,
            **({"independent_expert_axis": True} if plan.independent_expert_axis else {}),
            "native_allocation_scope": ("shared_native_block_table_with_physical_expert_copies"
                if plan.independent_expert_axis else "native_cp1_projection_with_complete_physical_cache_replicas"
                if plan.context_parallel_size > 1 else "native_rank_allocation"),
            "kv_block_size_tokens": plan.kv_block_size_tokens,
            **({"ascend_018_cache_block_size": asdict(plan.ascend_018_cache_block_size)}
                if plan.ascend_018_cache_block_size is not None else {}),
            "kv_bytes_per_token": plan.kv_bytes_per_token,
            "kv_block_bytes": plan.kv_block_bytes,
            "num_kv_blocks": plan.num_kv_blocks,
            "num_kv_blocks_semantics": "minimum_per_replica; actual capacities retained in native receipts",
            "runtime_memory_policy": (
                None if policy is None else {
                    "binding": asdict(policy.binding),
                    "gpu_memory_utilization": {
                        "numerator": policy.gpu_memory_utilization_numerator,
                        "denominator": policy.gpu_memory_utilization_denominator,
                        "provenance": asdict(
                            policy.gpu_memory_utilization_provenance),
                    },
                    "non_kv_reserves": [
                        asdict(reserve) for reserve in policy.non_kv_reserves
                    ],
                    "non_kv_reserve_bytes": policy.non_kv_reserve_bytes,
                    "reserve_scope": policy.reserve_scope,
                    "completeness_assertion": policy.completeness_assertion,
                    "evidence_status": policy.evidence_status,
                    **({"runtime_visible_hbm": {"bytes": policy.runtime_visible_hbm_bytes,
                        "provenance": asdict(policy.runtime_visible_hbm_provenance)}}
                        if policy.runtime_visible_hbm_bytes is not None else {}),
                }
            ),
            "rank_budgets": [asdict(budget) for budget in plan.rank_budgets],
            "native_vllm_allocations_by_data_parallel_rank": [asdict(allocation) for allocation in plan.native_allocations],
            "native_vllm_allocation": (
                None
                if plan.native_allocation is None
                else asdict(plan.native_allocation)
            ),
        })
        if plan.v4_weight_storage_profile is not None:
            entries[-1]["v4_weight_storage_profile"] = plan.v4_weight_storage_profile
            entries[-1]["kv_geometry_semantics"] = "native_shared_pool_row_bytes; bytes_per_token is logical_average_rounded_up"
    return {
        "schema_version": 2,
        "source": {
            "mode": next(iter(modes)),
            "runtime_memory_policy_path": source_path,
            "runtime_memory_policy_sha256": source_sha256,
        },
        "scheduler_pools": entries,
    }
