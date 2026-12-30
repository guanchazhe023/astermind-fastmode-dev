"""HBFrame tier policy bindings for Midlayer's existing vLLM 0.30 worker."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from inspect import getfile, signature
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from memory_hierarchy.result import LogicalMemoryConfig


@dataclass(frozen=True)
class VLLMHBFrameTiers:
    memory_config: LogicalMemoryConfig
    policy: str
    reclaim_target_bytes: int
    max_content_blocks: int | None = None

    def __post_init__(self):
        from memory_hierarchy.result import LogicalMemoryConfig

        if not isinstance(self.memory_config, LogicalMemoryConfig):
            raise TypeError("vLLM HBFrame tiers require a LogicalMemoryConfig")
        if self.policy not in ("direct", "promote") or not self.memory_config.l1e_direct_supported:
            raise ValueError("vLLM HBFrame tiers require direct or promote on an L1E topology")
        if self.policy == "promote" and not self.memory_config.l1e_promote_supported:
            raise ValueError("vLLM HBFrame promotion requires an L1 working pool or prefetch window")
        if type(self.reclaim_target_bytes) is not int or self.reclaim_target_bytes < 0:
            raise ValueError("vLLM HBFrame reclaim target must be non-negative bytes")
        if self.max_content_blocks is not None and (
                type(self.max_content_blocks) is not int or self.max_content_blocks < 2):
            raise ValueError("vLLM HBFrame content index needs at least two slots")

    @property
    def source_root(self):
        return Path(getfile(type(self.memory_config))).resolve().parents[1]


def make_tiered_scheduler(native_class, scheduler_cache, settings, *, block_size, block_bytes, tp_size):
    from system.serving.adapters import tier_costs, vllm_tiers

    if ("kv_cache_manager_cls" not in signature(native_class).parameters
            or not all(hasattr(native_class, name) for name in (
                "_request_kv_ready", "_preempt_kv", "_request_blocks_can_be_freed"))):
        raise ValueError("HBFrame tiered vLLM requires the HBFrame scheduler patch on the pinned source")
    memory = settings.memory_config
    l1_limit = memory.l1_kv_capacity_bytes
    index_bytes = l1_limit + max(memory.l1e_capacity_bytes, memory.l2_kv_capacity_bytes // tp_size)
    blocks = 1 + index_bytes // block_bytes
    if settings.max_content_blocks is not None:
        blocks = min(blocks, settings.max_content_blocks)
    if blocks < 2:
        raise ValueError("vLLM HBFrame content index needs a null and a usable slot")
    request_ids = {}

    def logical_request_id(request_id: str) -> int:
        if request_id not in request_ids:
            request_ids[request_id] = len(request_ids) + 1
        return request_ids[request_id]

    tier_config = {
        "policy": settings.policy, "block_size": block_size, "block_bytes": block_bytes,
        "reclaim_target_bytes": settings.reclaim_target_bytes, "cache_layout": (),
        "l1_limit": l1_limit, "tp_size": tp_size, "l2_scope": memory.l2_scope,
        "retains_backing": memory.l2_retains_l1, "offload_reserve_per_rank": 0,
    }
    scheduler_class, manager_factory = vllm_tiers.tiered_scheduler(
        native_class, tier_config, logical_request_id=logical_request_id)
    # Scheduler slots index token content. The original worker cache receipt
    # still describes physical allocation for the Midlayer capacity planner.
    virtual_cache = replace(scheduler_cache, num_blocks=blocks)
    provenance = {
        "policy": settings.policy, "content_index_blocks": blocks, "l1_limit_bytes": l1_limit,
        "scheduler_sha256": sha256(Path(getfile(native_class)).read_bytes()).hexdigest(),
        "tier_manager_sha256": sha256(Path(vllm_tiers.__file__).read_bytes()).hexdigest(),
        "tier_costs_sha256": sha256(Path(tier_costs.__file__).read_bytes()).hexdigest(),
    }
    return scheduler_class, manager_factory, virtual_cache, request_ids, provenance


class VLLMHBFrameState:
    """Track native slot lifetimes and collect side-band tier decisions."""

    def __init__(self, scheduler, request_ids):
        self.scheduler = scheduler
        self.manager = scheduler.kv_cache_manager
        self.request_ids = request_ids
        self.data_ids = {}
        self.block_hashes = {}
        self.next_data_id = 1
        self.active_slots = set()
        self.allocated_slots = set()
        self.changed_slots = set()
        self.source_changes = set()
        self._sideband = None
        self._inflight_transfers = set()
        pool = self.manager.block_pool
        allocate = pool.get_new_blocks
        remove_hash = pool._remove_cached_block_hashes

        def observe_allocation(count):
            blocks = allocate(count)
            self.allocated_slots.update(block.block_id for block in blocks)
            return blocks

        def observe_removal(block):
            self.changed_slots.add(block.block_id)
            return remove_hash(block)

        pool.get_new_blocks = observe_allocation
        pool._remove_cached_block_hashes = observe_removal

    def update_state(self, state):
        self.manager.update_tier_state(state, self.data_ids, self.source_changes)
        self.source_changes.clear()

    def complete_transfer(self, uid):
        if uid not in self._inflight_transfers:
            raise ValueError(f"Unknown or already completed vLLM HBFrame transfer {uid!r}")
        self.manager.complete_transfer(uid)
        self._inflight_transfers.remove(uid)

    def begin_schedule(self):
        if not self.manager.pools:
            raise RuntimeError("initialize HBFrame tier state before scheduling vLLM")
        if self._sideband is not None:
            raise RuntimeError("consume the previous HBFrame vLLM decision before scheduling again")
        self.manager.begin_schedule()

    def _reconcile(self):
        pool = self.manager.block_pool
        tables = {
            rid: tuple(self.manager.get_blocks(rid).get_block_ids()[0])
            for rid in self.scheduler.requests
        }
        active = {bid for bids in tables.values() for bid in bids}
        touched = active | self.active_slots | self.allocated_slots | self.changed_slots
        live = {bid for bid in touched if bid in active or pool.blocks[bid].block_hash is not None}
        retired = sorted(bid for bid in touched if bid in self.data_ids and (
            bid not in live or bid in self.allocated_slots or (
                self.block_hashes[bid] is not None
                and self.block_hashes[bid] != pool.blocks[bid].block_hash)))
        freed = tuple(self.data_ids.pop(bid) for bid in retired)
        allocated = sorted(live.difference(self.data_ids))
        for bid in allocated:
            self.data_ids[bid] = self.next_data_id
            self.next_data_id += 1
        self.source_changes.update(retired)
        self.source_changes.update(allocated)
        for bid in touched:
            if bid in live:
                self.block_hashes[bid] = pool.blocks[bid].block_hash
            elif bid in self.block_hashes:
                del self.block_hashes[bid]
        self.active_slots = active
        self.allocated_slots.clear()
        self.changed_slots.clear()
        return tables, tuple(self.data_ids[bid] for bid in allocated), freed

    def publish_schedule(self, output, preempted, retained, status_before):
        tables, allocated, freed = self._reconcile()
        manager = self.manager
        deferred = {group["request_id"] for group in manager.background_transfers
                    if "reclaim" not in group or not group["reclaim"]}
        rows = {rid: count for rid, count in output.num_scheduled_tokens.items()}
        for rid in manager.pending:
            if self.request_ids[rid] in deferred and rid not in rows:
                rows[rid] = 0
        requests = []
        for rid, count in rows.items():
            request = self.scheduler.requests[rid]
            computed = request.num_computed_tokens - count
            prefix_hit = computed if status_before[rid] == "WAITING" else 0
            if rid in manager.pending:
                if not count:
                    computed = manager.pending[rid]["computed"]
                prefix_hit = manager.pending[rid]["cache_hit"]
            requests.append({
                "id": self.request_ids[rid], "midlayer_request_id": rid, "scheduled_tokens": count,
                "num_computed_tokens": computed, "is_prefill": computed < request.num_prompt_tokens,
                "prefix_cache_hit": prefix_hit,
                "block_ids": tuple(self.data_ids[bid] for bid in tables[rid]),
                "raw_block_ids": tables[rid], "execution_pool": manager.choices[rid],
            })
        self._publish(freed, allocated=allocated, preempted=preempted, retained=retained, requests=requests,
                      tier_transfers=manager.transfers(), background_transfers=manager.background_transfers,
                      batch_pending=bool(output.num_scheduled_tokens))

    def finish(self, request_ids):
        for rid in request_ids:
            self.manager.finish_request_step(rid)
        _, _, freed = self._reconcile()
        if freed:
            self._publish(freed)

    def _publish(self, freed, *, allocated=(), preempted=(), retained=(), requests=(),
                 tier_transfers=(), background_transfers=(), batch_pending=False):
        if self._sideband is not None:
            raise RuntimeError("the previous HBFrame vLLM decision was not consumed")
        self._inflight_transfers.update(group["transfer_uid"] for group in background_transfers)
        waits = {self.request_ids[rid]: tuple(sorted(value["waits"]))
                 for rid, value in self.manager.pending.items() if value["waits"]}
        self._sideband = {
            "request_id_map": dict(self.request_ids), "requests": tuple(requests),
            "tier_transfers": tuple(tier_transfers), "background_transfers": tuple(background_transfers),
            "preempted_request_ids": tuple(self.request_ids[rid] for rid in preempted),
            "retained_preempted_request_ids": tuple(self.request_ids[rid] for rid in retained),
            "new_block_ids": allocated, "freed_block_ids": freed,
            "waiting_transfers": waits, "batch_pending": batch_pending,
        }

    def take_schedule(self):
        result = self._sideband
        self._sideband = None
        return result
