"""Modeled Host-tier residency for full KV blocks and shared prefix loads."""

from dataclasses import dataclass, replace
import math
import re
from numbers import Real
from operator import attrgetter
from typing import NamedTuple

from .kv_cache_config import KVCacheConfig, split_prefix_blocks
from .kv_cache_events import KVCacheAction, KVCacheEvent, _TRANSFER_ACTIONS


class _KVCacheBlock(NamedTuple):
    """Immutable ledger key, ordered by request and token interval."""

    request_id: str
    token_start: int
    token_end: int
    group_index: int | None = None


def _validate_transfer_time(value: float, name: str) -> None:
    numeric = type(value) is float or (
        not isinstance(value, bool) and isinstance(value, Real))
    if not numeric or not math.isfinite(value) or value < 0:
        raise ValueError(
            f"physical KV transfer completion {name} must be finite and non-negative")


@dataclass(frozen=True)
class KVCachePhysicalTransferCompletion:
    node_id: str
    call_id: str
    pool_name: str
    rank: int
    bytes: int
    link: str
    start_time_s: float
    end_time_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id:
            raise ValueError("physical KV transfer completion node_id must be non-empty")
        if not isinstance(self.call_id, str) or not self.call_id:
            raise ValueError("physical KV transfer completion call_id must be non-empty")
        if not isinstance(self.pool_name, str) or not self.pool_name:
            raise ValueError("physical KV transfer completion pool_name must be non-empty")
        if not isinstance(self.link, str) or not self.link:
            raise ValueError("physical KV transfer completion link must be non-empty")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError(
                "physical KV transfer completion rank must be an integer")
        if self.rank < 0:
            raise ValueError(
                "physical KV transfer completion rank cannot be negative")
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int):
            raise TypeError(
                "physical KV transfer completion bytes must be an integer")
        if self.bytes <= 0:
            raise ValueError(
                "physical KV transfer completion bytes must be positive")
        _validate_transfer_time(self.start_time_s, "start_time_s")
        _validate_transfer_time(self.end_time_s, "end_time_s")
        if self.end_time_s <= self.start_time_s:
            raise ValueError(
                "physical KV transfer completion interval must be positive")


_physical_rank = attrgetter("rank")
_transfer_start = attrgetter("start_time_s")
_transfer_end = attrgetter("end_time_s")


@dataclass(frozen=True)
class KVCacheTransferCompletion:
    """Atomic completion of one logical event across all owner ranks."""

    ready_event: str
    action: KVCacheAction
    bytes: int
    source_tier: str
    destination_tier: str
    link: str
    physical_transfers: tuple[KVCachePhysicalTransferCompletion, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.ready_event, str) or not self.ready_event:
            raise ValueError("KV transfer completion ready_event must be non-empty")
        if not isinstance(self.source_tier, str) or not self.source_tier:
            raise ValueError("KV transfer completion source_tier must be non-empty")
        if not isinstance(self.destination_tier, str) or not self.destination_tier:
            raise ValueError("KV transfer completion destination_tier must be non-empty")
        if not isinstance(self.link, str) or not self.link:
            raise ValueError("KV transfer completion link must be non-empty")
        if type(self.action) is not KVCacheAction:
            object.__setattr__(self, "action", KVCacheAction(self.action))
        if self.action not in _TRANSFER_ACTIONS:
            raise ValueError("KV transfer completion requires load, evict or store")
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int):
            raise TypeError("KV transfer completion bytes must be an integer")
        if self.bytes <= 0:
            raise ValueError("KV transfer completion bytes must be positive")
        if not isinstance(self.physical_transfers, (list, tuple)):
            raise TypeError(
                "KV transfer physical completions must be a list or tuple")
        physical_transfers = tuple(self.physical_transfers)
        if not physical_transfers:
            raise ValueError(
                "KV transfer completion requires canonical physical "
                "completions")
        if physical_transfers is not self.physical_transfers:
            object.__setattr__(self, "physical_transfers", physical_transfers)
        # Validate each owner once. Strict order proves rank uniqueness, but
        # two ranks can still incorrectly name the same node or call.
        node_ids, call_ids = set(), set()
        previous_rank = None
        ordered = same_pool = same_link = True
        largest = 0
        for item in physical_transfers:
            if not isinstance(item, KVCachePhysicalTransferCompletion):
                raise ValueError(
                    "KV transfer completion requires canonical physical completions")
            if previous_rank is not None and item.rank <= previous_rank:
                ordered = False
            previous_rank = item.rank
            node_ids.add(item.node_id)
            call_ids.add(item.call_id)
            if item.pool_name != physical_transfers[0].pool_name:
                same_pool = False
            if item.link != self.link:
                same_link = False
            if item.bytes > largest:
                largest = item.bytes
        if not ordered:
            raise ValueError(
                "KV transfer physical completions require unique ranks in "
                "ascending order")
        if len(node_ids) != len(physical_transfers):
            raise ValueError(
                "KV transfer physical completion node IDs must be unique")
        if len(call_ids) != len(physical_transfers):
            raise ValueError(
                "KV transfer physical completion call IDs must be unique")
        if not same_pool:
            raise ValueError("KV transfer physical completions must belong to one pool")
        # The rank-free block ledger uses the largest worker page. The
        # owning manager validates every local payload before retirement.
        if largest != self.bytes or not same_link:
            raise ValueError(
                "KV transfer physical completion bytes/link disagree with "
                "the logical event")

    @property
    def pool_name(self) -> str:
        return self.physical_transfers[0].pool_name

    @property
    def ranks(self) -> tuple[int, ...]:
        if len(self.physical_transfers) == 1:
            return (self.physical_transfers[0].rank,)
        return tuple(map(_physical_rank, self.physical_transfers))

    @property
    def start_time_s(self) -> float:
        parts = self.physical_transfers
        if len(parts) == 1:
            return parts[0].start_time_s
        return min(map(_transfer_start, parts))

    @property
    def end_time_s(self) -> float:
        parts = self.physical_transfers
        if len(parts) == 1:
            return parts[0].end_time_s
        return max(map(_transfer_end, parts))

    @property
    def call_id(self) -> str:
        if len(self.physical_transfers) != 1:
            raise ValueError(
                "multi-rank KV completion has no singular call_id")
        return self.physical_transfers[0].call_id


@dataclass(frozen=True)
class _KVCacheInflightTransfer:
    event: KVCacheEvent
    pool_name: str
    ranks: tuple[int, ...]


class KVCacheTierManager:
    """Track HBM and Host residency, including completed dual-copy stores.

    The caller remains responsible for request admission, batching,
    preemption, and production victim selection.  This manager owns block
    residency, destination-capacity reservation, and transfer completion;
    its LRU preparation API is a modeled fixture helper.
    """

    def __init__(
        self, config: KVCacheConfig, *, fixed_prefix_hbm_percent: int | None = None,
    ) -> None:
        if not isinstance(config, KVCacheConfig):
            raise TypeError("KV tier manager requires KVCacheConfig")
        if config.offload_policy != "lru":
            raise ValueError(
                "modeled Host KV offload currently requires policy 'lru'")
        if fixed_prefix_hbm_percent is not None and (
                type(fixed_prefix_hbm_percent) is not int
                or not 0 <= fixed_prefix_hbm_percent <= 100):
            raise ValueError("fixed prefix HBM percent must be an integer from 0 to 100")
        self.fixed_prefix_hbm_percent = fixed_prefix_hbm_percent
        self._initial_state_open = True
        tiers_by_name = {
            tier.name.lower(): tier for tier in config.tiers
        }
        if set(tiers_by_name) != {"hbm", "host"}:
            raise ValueError(
                "modeled Host KV offload requires exactly hbm and host tiers")
        if any(tier.name != tier.name.lower() for tier in config.tiers):
            raise ValueError(
                "modeled Host KV offload requires lowercase tier names")
        hbm = tiers_by_name["hbm"]
        host = tiers_by_name["host"]
        if hbm.link is not None:
            raise ValueError("HBM KV tier cannot declare an offload link")
        if host.link not in ("pcie", "nvlink_c2c"):
            raise ValueError(
                "modeled Host KV offload requires the PCIe link or NVLink-C2C")
        if hbm.block_size_tokens != host.block_size_tokens:
            raise NotImplementedError(
                "modeled Host KV offload currently requires equal HBM and "
                "Host block sizes")
        self.config = config
        self._tiers_by_name = tiers_by_name
        self._block_size_tokens = hbm.block_size_tokens
        self._block_bytes = config.block_bytes
        for tier in (hbm, host):
            if tier.capacity_bytes < self._block_bytes:
                raise ValueError(
                    f"KV tier {tier.name!r} must hold at least one block")
            if tier.capacity_bytes % self._block_bytes:
                raise ValueError(
                    f"KV tier {tier.name!r} capacity must be an exact block "
                    "multiple")
        self._resident_tier: dict[_KVCacheBlock, str] = {}
        self._require_physical_hbm_page_ids = False
        self._native_strides: dict[int, int] | None = None
        self._hbm_physical_page_by_block: dict[_KVCacheBlock, str] = {}
        self._hbm_owners_by_physical_page: dict[str, set[_KVCacheBlock]] = {}
        # Physical copy references survive native preemption independently
        # of the logical request, which may already be recomputing elsewhere.
        self._store_pin_by_page: dict[str, str] = {}
        self._hbm_reserved_page_by_event: dict[str, tuple[str, ...]] = {}
        self._hbm_reservation_event_by_page: dict[str, str] = {}
        self._host_replicas: set[_KVCacheBlock] = set()
        # One native store can copy a pinned row to multiple CPU slots.
        # Track each physical destination while sharing one logical source.
        self._parallel_stores: dict[_KVCacheBlock, set[str]] = {}
        self._parallel_host_slots: dict[_KVCacheBlock, set[int]] = {}
        self._completed_store_blocks: set[_KVCacheBlock] = set()
        self._host_alias_source: dict[_KVCacheBlock, _KVCacheBlock] = {}
        # A Host block can supply several independent HBM loads. A release
        # needs only its own readers, even for a many-page shared prefix.
        self._host_aliases_by_source: dict[_KVCacheBlock, set[_KVCacheBlock]] = {}
        self._saw_store = False
        self._saw_shared_load = False
        self._used_bytes = {"hbm": 0, "host": 0}
        self._reserved_bytes = {"hbm": 0, "host": 0}
        self._last_touch: dict[_KVCacheBlock, int] = {}
        self._inflight_by_event: dict[str, _KVCacheInflightTransfer] = {}
        self._inflight_by_block: dict[_KVCacheBlock, str] = {}
        self._seen_ready_events: set[str] = set()
        self._sequence = 0
        self._touch_sequence = 0

    @property
    def block_bytes(self) -> int:
        return self._block_bytes

    @property
    def block_size_tokens(self) -> int:
        return self._block_size_tokens

    def fixed_prefix_block_counts(self, effective_hit_tokens: int) -> tuple[int, int]:
        """Round HBM blocks to nearest integer, ties upward; Host gets the rest."""

        percent = self.fixed_prefix_hbm_percent
        if percent is None:
            raise ValueError("fixed prefix placement is not configured")
        if (type(effective_hit_tokens) is not int
                or effective_hit_tokens < 0
                or effective_hit_tokens % self._block_size_tokens):
            raise ValueError("effective prefix hit must be non-negative full blocks")
        return split_prefix_blocks(effective_hit_tokens // self._block_size_tokens, percent / 100)

    @property
    def native_strides(self) -> dict[int, int] | None:
        """Bytes per token (uniform) or per physical pool row (mixed) by rank."""
        return None if self._native_strides is None else self._native_strides.copy()

    def require_physical_hbm_page_ids(self, *, native_strides: dict[int, int] | None = None) -> None:
        """Require native physical identity before any runtime HBM ownership.

        Native prefix sharing cannot safely fall back to logical request keys.
        Initial Host-only state remains valid because it owns no HBM page.
        """

        if (not self._initial_state_open or self._inflight_by_event
                or any(tier == "hbm" for tier in self._resident_tier.values())):
            raise ValueError(
                "physical HBM identity must bind before runtime HBM state")
        if native_strides is not None:
            if (not isinstance(native_strides, dict) or not native_strides
                    or any(type(rank) is not int or rank < 0 or type(width) is not int or width <= 0
                           for rank, width in native_strides.items())
                    or max(native_strides.values()) != (self.block_bytes if self.config.group_tokens
                                                       else self.config.bytes_per_token)
                    or self.config.group_tokens and tuple(native_strides.values()) != self.config.pool_row_bytes_by_rank
                    or self._native_strides is not None):
                raise ValueError("native worker strides must bind once at the maximum stage rate")
            self._native_strides = native_strides.copy()
        self._require_physical_hbm_page_ids = True

    def allocate(
        self,
        request_id: str,
        token_start: int,
        token_end: int,
    ) -> KVCacheEvent:
        block = self._block(request_id, token_start, token_end)
        return self.apply_capacity_event(
            self._capacity_event(block, KVCacheAction.ALLOCATE, "hbm"))

    def apply_capacity_event(self, event: KVCacheEvent) -> KVCacheEvent:
        """Atomically apply one aligned full-block range capacity intent."""

        self._initial_state_open = False
        return self._apply_capacity_event(event, initial_state=False)

    def apply_recompute_allocation(self, event: KVCacheEvent) -> KVCacheEvent:
        """Allocate resumed HBM while retaining proven completed Host stores."""

        self._acquire_native_hbm(event)
        return event

    def _acquire_native_hbm(
        self, event: KVCacheEvent,
    ) -> tuple[tuple[_KVCacheBlock, ...], tuple[str, ...]]:
        self._initial_state_open = False
        if not isinstance(event, KVCacheEvent):
            raise TypeError("recompute allocation requires a KVCacheEvent")
        if event.action is not KVCacheAction.ALLOCATE or event.tier != "hbm":
            raise ValueError("recompute allocation requires an HBM allocate event")
        blocks = self._blocks(
            event.request_id, event.token_start, event.token_end, event.group_index)
        physical_page_ids = self._physical_hbm_page_ids(event, blocks)
        if physical_page_ids is None:
            raise ValueError(
                "native recompute allocation requires physical HBM page IDs")
        expected_bytes = len(blocks) * self._block_bytes
        if event.bytes != expected_bytes:
            raise ValueError(
                "recompute allocation bytes disagree with its full-block range")
        conflicts = tuple(
            block for block in blocks
            if (block in self._inflight_by_block
                or (block in self._resident_tier
                    and (self._resident_tier[block] != "host"
                        or block not in self._completed_store_blocks
                        or block in self._host_alias_source))))
        if conflicts:
            raise ValueError(
                "recompute allocation requires free or completed-store Host "
                f"blocks: {conflicts!r}")
        self._validate_new_hbm_owners(blocks, physical_page_ids)
        new_page_count = sum(
            page_id not in self._hbm_owners_by_physical_page
            for page_id in physical_page_ids)
        if new_page_count:
            self._require_destination_capacity("hbm", new_page_count)
        for block, page_id in zip(blocks, physical_page_ids, strict=True):
            if block in self._resident_tier:
                self._host_replicas.add(block)
            self._resident_tier[block] = "hbm"
            self._touch(block)
            self._bind_hbm_owner(block, page_id)
        return blocks, physical_page_ids

    def initialize_capacity(self, events: tuple[KVCacheEvent, ...]) -> None:
        """Import explicitly existing pages before any runtime activity.

        Initial Host residence is a starting-state assumption, not a completed
        DMA. Capacity checks and native eviction releases remain mandatory.
        """
        if not self._initial_state_open or self._inflight_by_event:
            raise ValueError('initial KV capacity must precede runtime events')
        if not isinstance(events, tuple):
            raise TypeError('initial KV capacity requires normalized event tuple')
        for event in events:
            self._apply_capacity_event(event, initial_state=True)

    def place_native_host_prefix(self, event: KVCacheEvent) -> None:
        """Import a declared first-use copy without manufacturing a DMA."""
        if event.action is not KVCacheAction.ALLOCATE or event.tier != "host":
            raise ValueError("native Host prefix placement requires a Host allocation")
        self._initial_state_open = False
        self._apply_capacity_event(event, initial_state=True)
        self._completed_store_blocks.update(self._blocks(
            event.request_id, event.token_start, event.token_end, event.group_index))

    def _apply_capacity_event(self, event: KVCacheEvent, *, initial_state: bool) -> KVCacheEvent:

        if not isinstance(event, KVCacheEvent):
            raise TypeError("KV capacity intent must be a KVCacheEvent")
        if event.action not in (
                KVCacheAction.ALLOCATE, KVCacheAction.RELEASE):
            raise ValueError(
                "KV capacity intent requires allocate or release")
        blocks = self._blocks(
            event.request_id, event.token_start, event.token_end, event.group_index)
        physical_page_ids = self._physical_hbm_page_ids(event, blocks)
        expected_bytes = len(blocks) * self._block_bytes
        if event.bytes != expected_bytes:
            raise ValueError(
                "KV capacity intent bytes disagree with its full-block range")
        tier = event.tier
        if tier not in self._tiers_by_name:
            raise ValueError(
                f"KV capacity intent references unknown tier {tier!r}")
        if event.action is KVCacheAction.ALLOCATE:
            if tier != "hbm" and self.fixed_prefix_hbm_percent is None and not initial_state:
                raise NotImplementedError(
                    "modeled KV allocation currently requires the HBM tier")
            conflicts = tuple(
                block for block in blocks
                if (block in self._resident_tier
                    or block in self._inflight_by_block)
            )
            if conflicts:
                raise ValueError(
                    "cannot allocate resident or in-flight KV blocks: "
                    f"{conflicts!r}")
            if tier == "hbm" and physical_page_ids is not None:
                new_page_count = sum(
                    page_id not in self._hbm_owners_by_physical_page
                    for page_id in physical_page_ids)
                self._validate_new_hbm_owners(blocks, physical_page_ids)
                if new_page_count:
                    self._require_destination_capacity(tier, new_page_count)
            else:
                self._require_destination_capacity(tier, len(blocks))
            for block in blocks:
                self._resident_tier[block] = tier
                self._touch(block)
            if tier == "hbm" and physical_page_ids is not None:
                for block, page_id in zip(
                        blocks, physical_page_ids, strict=True):
                    self._bind_hbm_owner(block, page_id)
            else:
                self._used_bytes[tier] += expected_bytes
        elif event.action is KVCacheAction.RELEASE:
            self._validate_release(blocks, tier, event.released_host_slot)
            readers = self._host_aliases_by_source
            if tier == "hbm" and physical_page_ids is not None:
                self._validate_bound_hbm_owners(blocks, physical_page_ids)
                for block, page_id in zip(
                        blocks, physical_page_ids, strict=True):
                    self._unbind_hbm_owner(block, page_id)
            else:
                self._used_bytes[tier] -= expected_bytes
                if self._used_bytes[tier] < 0:
                    raise RuntimeError("KV tier used-byte ledger became negative")
            for block in blocks:
                if tier == "host":
                    if block in self._parallel_host_slots:
                        slots = self._parallel_host_slots[block]
                        slots.remove(event.released_host_slot)
                        if slots:
                            continue
                        del self._parallel_host_slots[block]
                    self._completed_store_blocks.discard(block)
                if block in self._host_alias_source:
                    self._remove_host_alias(block)
                retains_host = (block in self._host_replicas
                    and block in self._completed_store_blocks and tier == "hbm")
                if not retains_host and block in readers:
                    for alias in readers.pop(block):
                        del self._host_alias_source[alias]
                if block in self._host_replicas:
                    self._host_replicas.remove(block)
                    if tier == "host":
                        # The CPU pool evicted a stored copy while its GPU
                        # source block is still owned by a live request.
                        continue
                    if retains_host:
                        # Native eager stores survive request completion as
                        # CPU prefix-cache entries. A later CPU eviction must
                        # explicitly release this Host-resident block.
                        self._resident_tier[block] = "host"
                        continue
                    self._used_bytes["host"] -= self._block_bytes
                del self._resident_tier[block]
                del self._last_touch[block]
        else:
            raise RuntimeError(
                f"unknown KV capacity action: {event.action.value!r}")
        return event

    @staticmethod
    def _native_load_slot(event: KVCacheEvent) -> int:
        pair = re.fullmatch(r"simple-cpu-load:[0-9]+:cpu-([1-9][0-9]*):gpu-([1-9][0-9]*)", event.ready_event)
        if (not pair or event.hbm_physical_page_ids != (f"vllm-group-{event.group_index}:gpu-block-{pair[2]}",)):
            raise ValueError("parallel Host copies require a native LOAD slot and destination")
        return int(pair[1])

    def _pins_release(self, block: _KVCacheBlock, slot: int | None) -> bool:
        if slot is None:
            return True
        event = self._inflight_by_event[self._inflight_by_block[block]].event
        return event.action is not KVCacheAction.LOAD or self._native_load_slot(event) == slot

    def _validate_release(self, blocks: tuple[_KVCacheBlock, ...], tier: str, host_slot: int | None) -> None:
        # Check the whole range before mutating the ledger. Preserve the
        # priority and order of conflicts even for a mixed invalid release.
        if host_slot is not None and len(blocks) != 1:
            raise ValueError("one Host slot can release only one physical row")
        non_resident, inflight, wrong_tier, pinned_sources = [], [], [], []
        readers = self._host_aliases_by_source
        for block in blocks:
            if block not in self._resident_tier:
                non_resident.append(block)
                continue
            slot = None
            if tier == "host" and block in self._parallel_host_slots:
                if block not in self._completed_store_blocks or host_slot not in self._parallel_host_slots[block]:
                    raise ValueError("release must identify a completed parallel Host slot")
                slot = host_slot
            if block in self._inflight_by_block and self._pins_release(block, slot):
                inflight.append(block)
                continue
            current = self._resident_tier[block]
            if current != tier and not (
                    tier == "host" and current == "hbm" and block in self._host_replicas):
                wrong_tier.append(block)
                continue
            if (block in readers and (tier == "host" or block not in self._completed_store_blocks)
                    and any(self._pins_release(alias, slot) if alias in self._inflight_by_block
                            else self._resident_tier[alias] == "host"
                            for alias in readers[block])):
                pinned_sources.append(block)
        if non_resident:
            raise ValueError(f"cannot release non-resident KV blocks: {tuple(non_resident)!r}")
        if inflight:
            raise ValueError(f"cannot release in-flight KV blocks: {tuple(inflight)!r}")
        if wrong_tier:
            raise ValueError(
                f"KV release tier disagrees with current residency: {tuple(wrong_tier)!r}")
        if pinned_sources:
            raise ValueError(
                "cannot release Host source with an unfinished shared load: "
                f"{tuple(pinned_sources)!r}")

    def _remove_host_alias(self, block: _KVCacheBlock) -> None:
        source = self._host_alias_source.pop(block)
        readers = self._host_aliases_by_source[source]
        readers.remove(block)
        if not readers:
            del self._host_aliases_by_source[source]

    def release_native_hbm(self, event: KVCacheEvent) -> None:
        """Retire request references, preserving real asynchronous STORE pins."""
        if event.action is not KVCacheAction.RELEASE or event.tier != "hbm":
            raise ValueError("native HBM retirement requires a release")
        blocks = self._blocks(event.request_id, event.token_start, event.token_end, event.group_index)
        pages = self._physical_hbm_page_ids(event, blocks)
        if pages is None or event.bytes != len(blocks) * self.block_bytes:
            raise ValueError("native retirement requires physical page provenance")
        self._retire_native_hbm(event, blocks, pages)

    def _retire_native_hbm(
        self, event: KVCacheEvent, blocks: tuple[_KVCacheBlock, ...], pages: tuple[str, ...],
    ) -> None:
        self._validate_bound_hbm_owners(blocks, pages)
        if not any(block in self._inflight_by_block for block in blocks):
            if event.action is KVCacheAction.ALLOCATE:
                # A rejected idle STORE still needs a real capacity release.
                event = replace(event, action=KVCacheAction.RELEASE)
            self.apply_capacity_event(event)
            return
        # Validate the entire release before detaching any owner.
        for block, page in zip(blocks, pages, strict=True):
            if block not in self._inflight_by_block:
                continue
            key = self._inflight_by_block[block]
            transfer = self._inflight_by_event[key].event
            if (transfer.action is not KVCacheAction.STORE
                    or transfer.hbm_physical_page_ids != (page,)
                    or page in self._store_pin_by_page):
                raise ValueError("cannot detach a page without a matching native STORE pin")
        for block, page in zip(blocks, pages, strict=True):
            if block not in self._inflight_by_block:
                self.apply_capacity_event(replace(event, token_start=block.token_start,
                    token_end=block.token_end, bytes=self.block_bytes, hbm_physical_page_ids=(page,)))
                continue
            self._store_pin_by_page[page] = self._inflight_by_block[block]
            self._unbind_hbm_owner(block, page)
            del self._resident_tier[block]
            del self._last_touch[block]
            del self._inflight_by_block[block]

    def native_store_has_owner(self, event: KVCacheEvent) -> bool:
        """An Eager copy may outlive the sliding-window table entry."""
        if event.action is not KVCacheAction.STORE or event.bytes != self.block_bytes:
            raise ValueError("native store requires one physical row")
        blocks = self._blocks(event.request_id, event.token_start, event.token_end, event.group_index)
        pages = self._physical_hbm_page_ids(event, blocks)
        if len(blocks) != 1 or pages is None:
            raise ValueError("native store requires physical page provenance")
        if blocks[0] not in self._hbm_physical_page_by_block:
            return False
        self._validate_bound_hbm_owners(blocks, pages)
        return True

    def register_native_idle_store(self, event: KVCacheEvent, *, pool_name: str,
                                   ranks: tuple[int, ...]) -> None:
        """Mirror SimpleCPU's touch of a cached, unreferenced GPU page."""
        if event.action is not KVCacheAction.STORE or event.bytes != self.block_bytes:
            raise ValueError("native idle store requires one page")
        pin = KVCacheEvent(event.request_id, KVCacheAction.ALLOCATE, "hbm",
            event.token_start, event.token_end, event.bytes,
            hbm_physical_page_ids=event.hbm_physical_page_ids, group_index=event.group_index)
        blocks, pages = self._acquire_native_hbm(pin)
        try:
            self.register_transfer_intent(event, pool_name=pool_name, ranks=ranks)
        finally:
            # Only the pin's range is fixed. Check its live ownership and
            # transfer state again before detaching the temporary owner.
            self._retire_native_hbm(pin, blocks, pages)

    def register_transfer_intent(
        self,
        event: KVCacheEvent,
        *,
        pool_name: str,
        ranks: tuple[int, ...],
    ) -> KVCacheEvent:
        """Validate and reserve one framework-specified load/evict intent."""

        self._initial_state_open = False

        if not isinstance(event, KVCacheEvent):
            raise TypeError("KV transfer intent must be a KVCacheEvent")
        if event.action not in _TRANSFER_ACTIONS:
            raise ValueError("KV transfer intent requires load, evict or store")
        if (event.action is KVCacheAction.STORE
                and self.fixed_prefix_hbm_percent is not None):
            raise ValueError("native store cannot combine with fixed prefix tiers")
        pool_name, ranks = self._transfer_owner(pool_name, ranks)
        blocks = self._blocks(
            event.request_id, event.token_start, event.token_end, event.group_index)
        physical_page_ids = self._physical_hbm_page_ids(event, blocks)
        transfer_bytes = len(blocks) * self._block_bytes
        if event.bytes != transfer_bytes:
            raise ValueError(
                "KV transfer intent bytes disagree with its full blocks")
        if event.tier != "host":
            raise NotImplementedError(
                "modeled KV transfer intent currently requires the Host tier")
        if event.action is KVCacheAction.LOAD:
            expected_source = "host"
            expected_destination = "hbm"
        elif event.action in (KVCacheAction.EVICT, KVCacheAction.STORE):
            expected_source = "hbm"
            expected_destination = "host"
        else:
            raise RuntimeError(
                f"unknown KV transfer action: {event.action.value!r}")
        source = event.source_tier
        destination = event.destination_tier
        if source is None or destination is None:
            raise RuntimeError("validated KV transfer intent lacks endpoints")
        if source != expected_source or destination != expected_destination:
            raise ValueError(
                "KV transfer intent direction disagrees with its action")
        shared_sources = ()
        if event.action is KVCacheAction.LOAD and event.source_request_id is not None:
            shared_sources = self._blocks(
                event.source_request_id, event.token_start, event.token_end, event.group_index)
            if any(block in self._resident_tier for block in blocks):
                raise ValueError("shared KV load destination is already resident")
            if any(source_block not in self._resident_tier
                   or (self._resident_tier[source_block] != "host"
                       and source_block not in self._host_replicas)
                   for source_block in shared_sources):
                raise ValueError("shared KV load source is not Host-resident")
            for source_block in shared_sources:
                if source_block not in self._inflight_by_block:
                    continue
                # A resumed owner and a different request can both read
                # the same completed CPU slot. Only the HBM destinations
                # are exclusive. An unfinished write cannot supply a read.
                key = self._inflight_by_block[source_block]
                active = self._inflight_by_event[key].event
                if (active.action is not KVCacheAction.LOAD or active.source_request_id is not None
                        or source_block not in self._completed_store_blocks):
                    raise ValueError("shared KV load source is still in flight")
        # Verify the current ownership before reserving any space. A missing
        # source anywhere in the range takes precedence over a stale tier.
        wrong_tier = inflight = replicated = False
        for block in blocks:
            if not shared_sources:
                if block not in self._resident_tier:
                    raise ValueError("KV transfer source block is not resident")
                if self._resident_tier[block] != source:
                    wrong_tier = True
            if block in self._inflight_by_block:
                inflight = True
            if event.action is KVCacheAction.STORE and block in self._host_replicas:
                replicated = True
        if wrong_tier:
            raise ValueError("KV transfer source disagrees with residency")
        if event.action is KVCacheAction.LOAD and self._parallel_host_slots:
            sources = shared_sources or blocks
            for block in sources:
                if block in self._parallel_host_slots and (len(sources) != 1
                        or self._native_load_slot(event) not in self._parallel_host_slots[block]):
                    raise ValueError("LOAD must identify a resident parallel Host slot")
        parallel_store = None
        if (inflight and event.action is KVCacheAction.STORE and self._native_strides is not None
                and event.group_index is not None and len(blocks) == 1 and physical_page_ids is not None):
            # Only the same native event, owner, physical row, and worker
            # set may share a read pin. Each destination still needs a DMA.
            prior = self._inflight_by_block[blocks[0]]
            active = self._inflight_by_event[prior]
            pair = re.fullmatch(r"(simple-cpu-store:[0-9]+:gpu-([1-9][0-9]*)):cpu-[1-9][0-9]*", prior)
            if (pair and re.fullmatch(pair[1] + r":cpu-[1-9][0-9]*", event.ready_event)
                    and physical_page_ids == (f"vllm-group-{event.group_index}:gpu-block-{pair[2]}",)
                    and active.pool_name == pool_name and active.ranks == ranks
                    and replace(active.event, ready_event=event.ready_event) == event):
                parallel_store = prior
        if inflight and parallel_store is None:
            raise ValueError("cannot transfer an in-flight KV block")
        if replicated:
            raise ValueError("cannot store a KV block that already has a Host copy")
        ready_event = event.ready_event
        if ready_event is None:
            raise RuntimeError("validated KV transfer intent lacks ready_event")
        if ready_event in self._seen_ready_events:
            raise ValueError("KV transfer ready_event values must be unique")
        if source == "hbm" and physical_page_ids is not None:
            self._validate_bound_hbm_owners(blocks, physical_page_ids)
            if not self._store_pin_by_page.keys().isdisjoint(physical_page_ids):
                raise ValueError("cannot transfer an HBM page already pinned for STORE")
        if destination == "hbm" and physical_page_ids is not None:
            conflicting_pages = tuple(
                page_id for page_id in physical_page_ids
                if (page_id in self._hbm_owners_by_physical_page
                    or page_id in self._hbm_reservation_event_by_page))
            if conflicting_pages:
                raise ValueError(
                    "physical HBM LOAD destination is already owned or "
                    f"reserved: {conflicting_pages!r}")
            self._validate_new_hbm_owners(blocks, physical_page_ids)
            self._require_destination_capacity(
                destination, len(physical_page_ids))
        else:
            self._require_destination_capacity(destination, len(blocks))
        if shared_sources:
            self._saw_shared_load = True
            for block, source_block in zip(blocks, shared_sources, strict=True):
                self._resident_tier[block] = "host"
                if block in self._host_alias_source:
                    self._remove_host_alias(block)
                self._host_alias_source[block] = source_block
                if source_block not in self._host_aliases_by_source:
                    self._host_aliases_by_source[source_block] = set()
                self._host_aliases_by_source[source_block].add(block)
                self._touch(block)
        if destination == "hbm" and physical_page_ids is not None:
            reserved_bytes = len(physical_page_ids) * self._block_bytes
            self._hbm_reserved_page_by_event[ready_event] = physical_page_ids
            for page_id in physical_page_ids:
                self._hbm_reservation_event_by_page[page_id] = ready_event
        else:
            reserved_bytes = transfer_bytes
        self._reserved_bytes[destination] += reserved_bytes
        self._inflight_by_event[ready_event] = _KVCacheInflightTransfer(
            event, pool_name, ranks)
        if parallel_store is not None:
            block, = blocks
            if block not in self._parallel_stores:
                self._parallel_stores[block] = {parallel_store}
            self._parallel_stores[block].add(ready_event)
        for block in blocks:
            self._inflight_by_block[block] = ready_event
        self._seen_ready_events.add(ready_event)
        if event.action is KVCacheAction.STORE:
            self._saw_store = True
        return event

    def assert_quiescent(self) -> None:
        """Reject a completed run with unfinished transfers or reservations."""

        if self._inflight_by_event or self._inflight_by_block or self._store_pin_by_page or self._parallel_stores:
            raise RuntimeError(
                "KV tier manager has in-flight transfers at run completion")
        if any(self._reserved_bytes[tier] for tier in self._reserved_bytes):
            raise RuntimeError(
                "KV tier manager has reserved capacity at run completion")
        if self._host_alias_source or self._host_aliases_by_source:
            raise RuntimeError("KV tier manager retains shared load request aliases")
        if (self._hbm_reserved_page_by_event
                or self._hbm_reservation_event_by_page):
            raise RuntimeError(
                "KV tier manager retains physical HBM reservations")

    def touch(
        self,
        request_id: str,
        token_start: int,
        token_end: int,
    ) -> None:
        block = self._block(request_id, token_start, token_end)
        if block not in self._resident_tier:
            raise ValueError("cannot touch a non-resident KV block")
        if block in self._inflight_by_block:
            raise ValueError("cannot touch an in-flight KV block")
        self._touch(block)

    def prepare_evict(
        self,
        *,
        pool_name: str,
        ranks: tuple[int, ...],
    ) -> KVCacheEvent:
        candidates = sorted(
            (
                block for block, tier in self._resident_tier.items()
                if tier == "hbm" and block not in self._inflight_by_block
            ),
            key=lambda block: (self._last_touch[block], block),
        )
        if not candidates:
            raise ValueError("no resident HBM KV block is available for eviction")
        self._require_destination_capacity("host")
        return self._prepare_transfer(
            candidates[0], KVCacheAction.EVICT, "hbm", "host",
            pool_name=pool_name, ranks=ranks)

    def prepare_load(
        self,
        request_id: str,
        token_start: int,
        token_end: int,
        *,
        pool_name: str,
        ranks: tuple[int, ...],
    ) -> KVCacheEvent:
        block = self._block(request_id, token_start, token_end)
        if block not in self._resident_tier:
            raise ValueError("cannot load a non-resident KV block")
        if self._resident_tier[block] != "host":
            raise ValueError("KV load requires a Host-resident source block")
        if block in self._inflight_by_block:
            raise ValueError("cannot load an in-flight KV block")
        self._require_destination_capacity("hbm")
        return self._prepare_transfer(
            block, KVCacheAction.LOAD, "host", "hbm",
            pool_name=pool_name, ranks=ranks)

    def prepare_store(
        self,
        request_id: str,
        token_start: int,
        token_end: int,
        *,
        pool_name: str,
        ranks: tuple[int, ...],
    ) -> KVCacheEvent:
        block = self._block(request_id, token_start, token_end)
        if block not in self._resident_tier:
            raise ValueError("cannot store a non-resident KV block")
        if self._resident_tier[block] != "hbm":
            raise ValueError("KV store requires an HBM-resident source block")
        if block in self._host_replicas:
            raise ValueError("KV block is already stored in Host")
        if block in self._inflight_by_block:
            raise ValueError("cannot store an in-flight KV block")
        self._require_destination_capacity("host")
        return self._prepare_transfer(
            block, KVCacheAction.STORE, "hbm", "host",
            pool_name=pool_name, ranks=ranks)

    def complete_transfer(
        self,
        completion: KVCacheTransferCompletion,
    ) -> KVCacheEvent:
        if not isinstance(completion, KVCacheTransferCompletion):
            raise TypeError(
                "KV transfer completion must come from the canonical "
                "execution timeline")
        ready_event = completion.ready_event
        if ready_event not in self._inflight_by_event:
            raise ValueError(f"unknown KV transfer completion: {ready_event!r}")
        inflight = self._inflight_by_event[ready_event]
        event = inflight.event
        if (completion.pool_name != inflight.pool_name
                or completion.ranks != inflight.ranks):
            raise ValueError(
                "KV transfer completion owner ranks disagree with its intent")
        # Every worker must acknowledge the same execution. A substring
        # match can accidentally accept a different event or rank suffix.
        step_id = None
        suffix = f":kv-offload:{ready_event}"
        strides = self._native_strides
        units = event.token_end - event.token_start
        if self.config.group_tokens:
            units //= self.config.page_tokens(event.group_index)
        wrong_workers = strides is not None and len(strides) != len(inflight.ranks)
        wrong_bytes = False
        for physical in completion.physical_transfers:
            ending = suffix if len(inflight.ranks) == 1 else f"{suffix}:tp-rank-{physical.rank}"
            step, separator, tail = physical.call_id.rpartition(ending)
            if (physical.call_id != physical.node_id or not step or not separator or tail
                    or step_id is not None and step != step_id):
                raise ValueError("KV transfer completion call IDs disagree with the step, ready_event or rank")
            step_id = step
            # The ranks already match the unique, ordered intent. With equal
            # cardinality each rank must have a bound native stride.
            if strides is None:
                if physical.bytes != event.bytes:
                    wrong_bytes = True
            elif physical.rank not in strides:
                wrong_workers = True
            elif physical.bytes != strides[physical.rank] * units:
                wrong_bytes = True
        if wrong_workers:
            raise ValueError("KV transfer owner ranks differ from the bound native workers")
        if (completion.action is not event.action
                or completion.bytes != event.bytes
                or wrong_bytes
                or completion.source_tier != event.source_tier
                or completion.destination_tier != event.destination_tier
                or completion.link != self._tiers_by_name["host"].link):
            raise ValueError(
                "KV transfer completion provenance disagrees with its intent")
        blocks = self._blocks(
            event.request_id, event.token_start, event.token_end, event.group_index)
        physical_page_ids = self._physical_hbm_page_ids(event, blocks)
        source = event.source_tier
        destination = event.destination_tier
        if source is None or destination is None:
            raise RuntimeError("in-flight KV transfer lacks tier endpoints")
        if event.action is KVCacheAction.STORE and len(blocks) == 1 and blocks[0] in self._parallel_stores:
            block, = blocks
            page, = physical_page_ids
            copies = self._parallel_stores[block]
            # A worker callback may report the physical transfers in
            # either order. Leave the source pinned until the last one.
            remaining = copies - {ready_event}
            if not remaining or ready_event not in copies:
                raise RuntimeError("native store lost a pending physical destination")
            if page in self._store_pin_by_page and self._store_pin_by_page[page] in copies:
                self._store_pin_by_page[page] = min(remaining)
            elif block in self._inflight_by_block and self._inflight_by_block[block] in copies:
                self._validate_bound_hbm_owners(blocks, physical_page_ids)
                self._inflight_by_block[block] = min(remaining)
            else:
                raise RuntimeError("native store lost its shared source pin")
            if len(remaining) == 1:
                del self._parallel_stores[block]
            else:
                self._parallel_stores[block] = remaining
            del self._inflight_by_event[ready_event]
            self._reserved_bytes[destination] -= event.bytes
            self._used_bytes[destination] += event.bytes
            if block not in self._parallel_host_slots:
                self._parallel_host_slots[block] = set()
            self._parallel_host_slots[block].add(int(ready_event.rsplit(":cpu-", 1)[1]))
            return event
        detached = (event.action is KVCacheAction.STORE and physical_page_ids is not None
                    and physical_page_ids[0] in self._store_pin_by_page
                    and self._store_pin_by_page[physical_page_ids[0]] == ready_event)
        if detached:
            page, = physical_page_ids
            del self._store_pin_by_page[page]
            if not self._hbm_owners_by_physical_page[page]:
                del self._hbm_owners_by_physical_page[page]
                self._used_bytes["hbm"] -= self.block_bytes
        else:
            for block in blocks:
                if self._resident_tier[block] != source:
                    raise RuntimeError("in-flight KV source residency changed")
        retain_source_copy = (event.action is KVCacheAction.STORE
            or (event.action is KVCacheAction.LOAD and (
                self.fixed_prefix_hbm_percent is not None
                or all(block in self._completed_store_blocks for block in blocks)))
            or (event.action is KVCacheAction.LOAD
                and event.source_request_id is not None))
        if (source == "hbm" and physical_page_ids is not None
                and not retain_source_copy):
            self._validate_bound_hbm_owners(blocks, physical_page_ids)
            for block, page_id in zip(
                    blocks, physical_page_ids, strict=True):
                self._unbind_hbm_owner(block, page_id)
        elif not retain_source_copy:
            self._used_bytes[source] -= event.bytes
        if destination == "hbm" and physical_page_ids is not None:
            if ready_event not in self._hbm_reserved_page_by_event:
                raise RuntimeError(
                    "physical HBM LOAD completion lacks its reservation")
            reserved_page_ids = self._hbm_reserved_page_by_event[ready_event]
            if reserved_page_ids != physical_page_ids:
                raise RuntimeError(
                    "physical HBM LOAD reservation identity changed")
            reserved_bytes = len(physical_page_ids) * self._block_bytes
            self._reserved_bytes[destination] -= reserved_bytes
            for block, page_id in zip(
                    blocks, physical_page_ids, strict=True):
                self._bind_hbm_owner(block, page_id)
            del self._hbm_reserved_page_by_event[ready_event]
            for page_id in physical_page_ids:
                del self._hbm_reservation_event_by_page[page_id]
        else:
            self._reserved_bytes[destination] -= event.bytes
            self._used_bytes[destination] += event.bytes
        if min(
                self._used_bytes[source],
                self._reserved_bytes[destination]) < 0:
            raise RuntimeError("KV tier capacity ledger became negative")
        for block in blocks:
            if detached and block not in self._resident_tier:
                self._resident_tier[block] = destination
                self._touch(block)
                continue
            if event.action is not KVCacheAction.STORE:
                self._resident_tier[block] = destination
            if retain_source_copy and event.source_request_id is None:
                self._host_replicas.add(block)
        if event.action is KVCacheAction.STORE:
            if len(blocks) == 1 and blocks[0] in self._parallel_host_slots:
                self._parallel_host_slots[blocks[0]].add(int(ready_event.rsplit(":cpu-", 1)[1]))
            self._completed_store_blocks.update(blocks)
        elif source == "host" and not retain_source_copy:
            self._completed_store_blocks.difference_update(blocks)
        del self._inflight_by_event[ready_event]
        if not detached:
            for block in blocks:
                del self._inflight_by_block[block]
        if event.action is KVCacheAction.LOAD:
            for block in blocks:
                self._touch(block)
        elif event.action is KVCacheAction.EVICT:
            pass
        elif event.action is KVCacheAction.STORE:
            pass
        else:
            raise RuntimeError(
                f"unknown in-flight KV action: {event.action.value!r}")
        return event

    def release(
        self,
        request_id: str,
        token_start: int,
        token_end: int,
    ) -> KVCacheEvent:
        block = self._block(request_id, token_start, token_end)
        if block not in self._resident_tier:
            raise ValueError("cannot release a non-resident KV block")
        if block in self._inflight_by_block:
            raise ValueError("cannot release an in-flight KV block")
        tier = self._resident_tier[block]
        return self.apply_capacity_event(
            self._capacity_event(block, KVCacheAction.RELEASE, tier))

    def manifest(self) -> dict[str, object]:
        residency = []
        for block in sorted(self._resident_tier):
            if block in self._inflight_by_block:
                inflight_ready_event = self._inflight_by_block[block]
            else:
                inflight_ready_event = None
            row = {
                "request_id": block.request_id,
                "token_start": block.token_start,
                "token_end": block.token_end,
                "tier": self._resident_tier[block],
                "inflight_ready_event": inflight_ready_event,
            }
            if block.group_index is not None:
                row["group_index"] = block.group_index
            if block in self._hbm_physical_page_by_block:
                row["hbm_physical_page_id"] = (
                    self._hbm_physical_page_by_block[block])
            if (self.fixed_prefix_hbm_percent is not None or self._saw_store
                    or block in self._host_alias_source):
                row["valid_copies"] = (
                    ("hbm", "host") if (block in self._host_replicas
                        or (block in self._host_alias_source
                            and self._resident_tier[block] == "hbm"))
                    else (self._resident_tier[block],))
            residency.append(row)
        manifest = {
            "schema_version": (4 if self._saw_store or self._saw_shared_load else
                               3 if self.fixed_prefix_hbm_percent is not None else 2),
            "configured_policy": "lru",
            "victim_policy_validation": (
                "external_transfer_intent_not_validated"),
            "validation_status": ("modeled_shared_prefix_full_blocks"
                if self._saw_shared_load else "modeled_request_private_full_blocks"),
            "block_size_tokens": self._block_size_tokens,
            "block_bytes": self._block_bytes,
            "tiers": {
                tier: {
                    "capacity_bytes": self._tiers_by_name[tier].capacity_bytes,
                    "used_bytes": self._used_bytes[tier],
                    "reserved_bytes": self._reserved_bytes[tier],
                    "resident_blocks": (
                        (len(self._hbm_owners_by_physical_page) + sum(
                            resident == "hbm"
                            and block not in self._hbm_physical_page_by_block
                            for block, resident in self._resident_tier.items()))
                        if tier == "hbm" else
                        (sum(
                            resident == "host"
                            and block not in self._host_alias_source
                            for block, resident in self._resident_tier.items())
                         + len(self._host_replicas)
                         + sum(len(slots) - (block in self._completed_store_blocks)
                               for block, slots in self._parallel_host_slots.items()))),
                }
                for tier in ("hbm", "host")
            },
            "residency": residency,
            "inflight_ready_events": tuple(sorted(self._inflight_by_event)),
        }
        if self.fixed_prefix_hbm_percent is not None:
            manifest["fixed_prefix_hbm_percent"] = self.fixed_prefix_hbm_percent
        return manifest

    def _physical_hbm_page_ids(
        self,
        event: KVCacheEvent,
        blocks: tuple[_KVCacheBlock, ...],
    ) -> tuple[str, ...] | None:
        touches_hbm = (
            event.tier == "hbm"
            or event.source_tier == "hbm"
            or event.destination_tier == "hbm"
        )
        page_ids = event.hbm_physical_page_ids
        if not touches_hbm:
            if page_ids is not None:
                raise ValueError(
                    "non-HBM event cannot carry physical HBM identity")
            return None
        if page_ids is None:
            if self._require_physical_hbm_page_ids:
                raise ValueError(
                    "native shared HBM lifecycle requires physical page IDs")
            return None
        if len(page_ids) != len(blocks):
            raise ValueError(
                "physical HBM page IDs must match the full-block range")
        return page_ids

    def _validate_new_hbm_owners(
        self,
        blocks: tuple[_KVCacheBlock, ...],
        page_ids: tuple[str, ...],
    ) -> None:
        reserved_pages = tuple(
            page_id for page_id in page_ids
            if page_id in self._hbm_reservation_event_by_page)
        if reserved_pages:
            raise ValueError(
                "physical HBM page is reserved by an unfinished LOAD: "
                f"{reserved_pages!r}")
        for block, page_id in zip(blocks, page_ids, strict=True):
            if page_id in self._store_pin_by_page:
                transfer = self._inflight_by_event[self._store_pin_by_page[page_id]].event
                if (transfer.token_start, transfer.token_end, transfer.group_index) != (
                        block.token_start, block.token_end, block.group_index):
                    raise ValueError("pinned STORE source cannot change physical page geometry")
            if block in self._hbm_physical_page_by_block:
                raise ValueError(
                    "logical HBM owner already has a physical page")
            owners = (self._hbm_owners_by_physical_page[page_id]
                if page_id in self._hbm_owners_by_physical_page else ())
            if owners and any(
                    (owner.token_start, owner.token_end, owner.group_index)
                    != (block.token_start, block.token_end, block.group_index)
                    for owner in owners):
                raise ValueError(
                    "shared physical HBM page owners disagree on geometry")

    def _validate_bound_hbm_owners(
        self,
        blocks: tuple[_KVCacheBlock, ...],
        page_ids: tuple[str, ...],
    ) -> None:
        conflicts = []
        for block, page_id in zip(blocks, page_ids, strict=True):
            if (block not in self._hbm_physical_page_by_block
                    or self._hbm_physical_page_by_block[block] != page_id
                    or page_id not in self._hbm_owners_by_physical_page
                    or block not in self._hbm_owners_by_physical_page[page_id]):
                conflicts.append((block, page_id))
        if conflicts:
            raise ValueError(
                "logical HBM owner disagrees with physical page identity: "
                f"{tuple(conflicts)!r}")

    def _bind_hbm_owner(
        self,
        block: _KVCacheBlock,
        page_id: str,
    ) -> None:
        if page_id not in self._hbm_owners_by_physical_page:
            self._hbm_owners_by_physical_page[page_id] = set()
        owners = self._hbm_owners_by_physical_page[page_id]
        if not owners and page_id not in self._store_pin_by_page:
            self._used_bytes["hbm"] += self._block_bytes
        owners.add(block)
        self._hbm_physical_page_by_block[block] = page_id

    def _unbind_hbm_owner(
        self,
        block: _KVCacheBlock,
        page_id: str,
    ) -> None:
        owners = self._hbm_owners_by_physical_page[page_id]
        owners.remove(block)
        del self._hbm_physical_page_by_block[block]
        if not owners and page_id not in self._store_pin_by_page:
            del self._hbm_owners_by_physical_page[page_id]
            self._used_bytes["hbm"] -= self._block_bytes
            if self._used_bytes["hbm"] < 0:
                raise RuntimeError("KV tier used-byte ledger became negative")

    def _block(
        self,
        request_id: str,
        token_start: int,
        token_end: int,
    ) -> _KVCacheBlock:
        blocks = self._blocks(request_id, token_start, token_end)
        if len(blocks) != 1:
            raise ValueError("KV transfer requires exactly one full block")
        return blocks[0]

    def _blocks(
        self,
        request_id: str,
        token_start: int,
        token_end: int,
        group_index: int | None = None,
    ) -> tuple[_KVCacheBlock, ...]:
        unit = self.config.page_tokens(group_index)
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("KV block request_id must be non-empty")
        exact_range = type(token_start) is int and type(token_end) is int
        if not exact_range:
            for name, value in (
                    ("token_start", token_start), ("token_end", token_end)):
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"KV block {name} must be an integer")
        if token_start < 0 or token_end <= token_start:
            raise ValueError("KV block token range must be positive")
        if token_start % unit:
            raise ValueError("KV block token_start must be block-aligned")
        if token_end % unit:
            raise ValueError("KV block token_end must be block-aligned")
        if exact_range and type(unit) is int and token_end - token_start == unit:
            return (_KVCacheBlock(request_id, token_start, token_end, group_index),)
        return tuple(
            _KVCacheBlock(
                request_id,
                block_start,
                block_start + unit, group_index,
            )
            for block_start in range(
                token_start, token_end, unit)
        )

    def _touch(self, block: _KVCacheBlock) -> None:
        self._last_touch[block] = self._touch_sequence
        self._touch_sequence += 1

    def _require_destination_capacity(
        self,
        tier: str,
        block_count: int = 1,
    ) -> None:
        if (isinstance(block_count, bool)
                or not isinstance(block_count, int)):
            raise TypeError("KV destination block_count must be an integer")
        if block_count < 1:
            raise ValueError("KV destination block_count must be positive")
        config = self._tiers_by_name[tier]
        available = (
            config.capacity_bytes
            - self._used_bytes[tier]
            - self._reserved_bytes[tier]
        )
        if available < block_count * self._block_bytes:
            raise ValueError(f"KV tier {tier!r} has no free block capacity")

    def _prepare_transfer(
        self,
        block: _KVCacheBlock,
        action: KVCacheAction,
        source: str,
        destination: str,
        *,
        pool_name: str,
        ranks: tuple[int, ...],
    ) -> KVCacheEvent:
        if self._resident_tier[block] != source:
            raise ValueError("KV transfer source disagrees with residency")
        ready_event = (
            f"kv-transfer-{self._sequence:08d}:{action.value}:"
            f"{block.request_id}:{block.token_start}-{block.token_end}"
        )
        self._sequence += 1
        event = KVCacheEvent(
            request_id=block.request_id,
            action=action,
            tier="host",
            token_start=block.token_start,
            token_end=block.token_end,
            bytes=self._block_bytes,
            source_tier=source,
            destination_tier=destination,
            ready_event=ready_event,
        )
        return self.register_transfer_intent(
            event, pool_name=pool_name, ranks=ranks)

    @staticmethod
    def _transfer_owner(
        pool_name: str,
        ranks: tuple[int, ...],
    ) -> tuple[str, tuple[int, ...]]:
        if not isinstance(pool_name, str) or not pool_name:
            raise ValueError("KV transfer owner pool_name must be non-empty")
        if not isinstance(ranks, (list, tuple)):
            raise TypeError("KV transfer owner ranks must be a list or tuple")
        normalized_ranks = tuple(ranks)
        if not normalized_ranks:
            raise ValueError(
                "KV transfer owner ranks must be non-negative integers")
        ordered = True
        previous = None
        for rank in normalized_ranks:
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                raise ValueError(
                    "KV transfer owner ranks must be non-negative integers")
            if previous is not None and rank <= previous:
                ordered = False
            previous = rank
        if not ordered:
            raise ValueError(
                "KV transfer owner ranks must be unique and ascending")
        return pool_name, normalized_ranks

    def _capacity_event(
        self,
        block: _KVCacheBlock,
        action: KVCacheAction,
        tier: str,
    ) -> KVCacheEvent:
        physical_page_ids = (
            (self._hbm_physical_page_by_block[block],)
            if (tier == "hbm"
                and block in self._hbm_physical_page_by_block) else None)
        return KVCacheEvent(
            request_id=block.request_id,
            action=action,
            tier=tier,
            token_start=block.token_start,
            token_end=block.token_end,
            bytes=self._block_bytes,
            hbm_physical_page_ids=physical_page_ids,
        )
