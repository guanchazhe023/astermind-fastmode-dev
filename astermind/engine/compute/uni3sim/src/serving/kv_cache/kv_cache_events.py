"""Cross-framework facts emitted by cache managers."""

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE

from .kv_cache_config import KVCacheConfig, KVCacheTierConfig


class KVCacheAction(str, Enum):
    HIT = "hit"
    MISS = "miss"
    ALLOCATE = "allocate"
    RELEASE = "release"
    LOAD = "load"
    EVICT = "evict"
    STORE = "store"


_TRANSFER_ACTIONS = (KVCacheAction.LOAD, KVCacheAction.EVICT, KVCacheAction.STORE)
_CAPACITY_ACTIONS = (KVCacheAction.ALLOCATE, KVCacheAction.RELEASE)


@dataclass(frozen=True)
class KVCacheEvent:
    request_id: str
    action: KVCacheAction
    tier: str
    token_start: int
    token_end: int
    bytes: int
    source_tier: Optional[str] = None
    destination_tier: Optional[str] = None
    ready_event: Optional[str] = None
    # Native content-cache loads may read a Host block saved by another
    # request at the same prefix position. None keeps request-private loads.
    source_request_id: Optional[str] = None
    # Native schedulers may let several logical requests reference one physical
    # GPU KV page.  IDs are ordered one-for-one with the event's full HBM
    # blocks; legacy/request-private lifecycles leave this null.
    hbm_physical_page_ids: Optional[tuple[str, ...]] = None

    # Multi-group caches can own several independent rows at the same offset.
    group_index: int | None = None
    # SimpleCPU may store the same content in multiple Host slots. Native
    # reclamation names the individual slot returned to its allocator.
    released_host_slot: int | None = None

    def __post_init__(self) -> None:
        if self.group_index is not None and (type(self.group_index) is not int or self.group_index < 0):
            raise ValueError("KV cache group_index must be a nonnegative integer")
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("KV cache event request_id must be a non-empty string")
        if not isinstance(self.tier, str) or not self.tier:
            raise ValueError("KV cache event tier must be a non-empty string")
        if type(self.action) is not KVCacheAction:
            object.__setattr__(self, "action", KVCacheAction(self.action))
        if self.released_host_slot is not None and (
                self.action is not KVCacheAction.RELEASE or self.tier != "host"
                or self.group_index is None or type(self.released_host_slot) is not int
                or self.released_host_slot < 1):
            raise ValueError("released_host_slot requires a positive mixed-group Host release slot")
        if type(self.token_start) is not int or type(self.token_end) is not int or type(self.bytes) is not int:
            for name in ("token_start", "token_end", "bytes"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"KV cache event {name} must be an integer")
        if self.token_start < 0 or self.token_end < self.token_start:
            raise ValueError("invalid KV cache token range")
        if self.bytes < 0:
            raise ValueError("KV cache event bytes cannot be negative")
        source, destination, ready = self.source_tier, self.destination_tier, self.ready_event
        if source is not None and (not isinstance(source, str) or not source):
            raise ValueError("KV cache event source_tier must be non-empty or null")
        if destination is not None and (not isinstance(destination, str) or not destination):
            raise ValueError("KV cache event destination_tier must be non-empty or null")
        if ready is not None and (not isinstance(ready, str) or not ready):
            raise ValueError("KV cache event ready_event must be non-empty or null")
        if self.source_request_id is not None:
            if (not isinstance(self.source_request_id, str)
                    or not self.source_request_id
                    or self.source_request_id == self.request_id):
                raise ValueError("shared KV source request must be distinct and non-empty")
            if self.action is not KVCacheAction.LOAD:
                raise ValueError("shared KV source request requires a load event")
        if self.hbm_physical_page_ids is not None:
            if not isinstance(self.hbm_physical_page_ids, (list, tuple)):
                raise TypeError(
                    "physical HBM page IDs must be a list, tuple or null")
            page_ids = tuple(self.hbm_physical_page_ids)
            # Native transfers and releases usually name one physical page.
            if len(page_ids) == 1 and type(page_ids[0]) is str:
                valid = bool(page_ids[0])
            else:
                valid = (bool(page_ids) and all(isinstance(page_id, str) and page_id for page_id in page_ids)
                         and len(page_ids) == len(set(page_ids)))
            if not valid:
                raise ValueError(
                    "physical HBM page IDs must be non-empty unique strings")
            if page_ids is not self.hbm_physical_page_ids:
                object.__setattr__(self, "hbm_physical_page_ids", page_ids)
        if self.action in _TRANSFER_ACTIONS:
            if not source or not destination:
                raise ValueError(f"{self.action.value} requires source and destination tiers")
            if source.lower() == destination.lower():
                raise ValueError(
                    f"{self.action.value} requires distinct tier endpoints")
            if self.token_end == self.token_start or self.bytes == 0:
                raise ValueError(
                    f"{self.action.value} requires a positive transfer")
            if ready is None:
                raise ValueError(
                    f"{self.action.value} requires a ready_event")
        elif source is not None or destination is not None:
            raise ValueError(
                f"{self.action.value} cannot carry source/destination tiers")
        elif ready is not None:
            raise ValueError(
                f"{self.action.value} cannot carry a ready_event")
        touches_hbm = self.tier == "hbm" or source == "hbm" or destination == "hbm"
        if self.hbm_physical_page_ids is not None and not touches_hbm:
            raise ValueError(
                "physical HBM page IDs require an HBM capacity endpoint")
        if self.action in _CAPACITY_ACTIONS:
            if self.token_end == self.token_start or self.bytes == 0:
                raise ValueError(
                    f"{self.action.value} requires positive cache capacity")


def kv_cache_event_manifest(event: KVCacheEvent) -> dict[str, object]:
    """Serialize one event without changing legacy null-identity payloads."""

    if not isinstance(event, KVCacheEvent):
        raise TypeError("KV cache event manifest requires a KVCacheEvent")
    payload = asdict(event)
    if event.hbm_physical_page_ids is None:
        del payload["hbm_physical_page_ids"]
    if event.group_index is None:
        del payload["group_index"]
    if event.released_host_slot is None:
        del payload["released_host_slot"]
    return payload


def host_kv_transfer_batch(intents, *, pool, model, cache_dtype, include_draft, scheduled_request_ids):
    """Project a shared block ID onto the layer and head owners of each rank.

    The native Scheduler records capacity at the maximum stage width. Each
    worker only copies its local tensors. The completion owner independently
    verifies these widths against the native allocation receipt.
    """
    from astermind.engine.compute.uni3sim.src.serving.parallelism.pp import pipeline_layer_ranges_for_plan

    parallel = pool.parallel_plan.config
    tp = parallel.tensor_parallel_size
    if pool.kv_cache is None:
        raise ValueError("virtual Host KV requires an explicit cache tier plan")
    if (parallel.data_parallel_size != 1 or parallel.context_parallel_size != 1
            or len(pool.ranks) != parallel.worker_count):
        raise NotImplementedError("virtual Host KV requires one rank-local cache group")
    if model.num_attention_heads % tp:
        raise ValueError("virtual Host KV requires query heads divisible by tensor parallel size")
    stages = pipeline_layer_ranges_for_plan(pool.parallel_plan, num_layers=model.num_hidden_layers)
    if pool.kv_cache.group_tokens:
        if include_draft or model.attention_layout not in ("dsv4_sparse_mla", "hybrid_kda_mla"):
            raise NotImplementedError("mixed KV DMA requires target-only native rows on each rank")
        entries = tuple(host_kv_transfer_attributes(event, cache_config=pool.kv_cache,
            model_bytes_per_token=pool.kv_cache.bytes_per_token, scheduled_request_ids=scheduled_request_ids)
            for event in intents)
        rows = pool.kv_cache.pool_row_bytes_by_rank
        if not rows and len(stages) == 1:
            return {rank: entries for rank in pool.ranks}
        if len(rows) != len(pool.ranks):
            raise ValueError("mixed KV DMA requires a physical pool row on every rank")
        maximum = pool.kv_cache.block_bytes
        by_width = {width: entries if width == maximum else tuple(
            dict(entry, bytes=width * (entry["bytes"] // maximum)) for entry in entries) for width in set(rows)}
        return {rank: by_width[width] for rank, width in zip(pool.ranks, rows, strict=True)}
    if model.attention_layout == "dsa_mla":
        from .vllm_allocation import glm_mla_cache_bytes_per_token
        widths = tuple(glm_mla_cache_bytes_per_token(model, cache_dtype=cache_dtype, include_draft=include_draft,
                       layer_start=start, layer_end=end) for start, end in stages)
    elif model.attention_layout in ("standard_gqa", "mla") and not include_draft and cache_dtype != "fp8_ds_mla":
        widths = tuple(model.kv_bytes_per_token_for_layer_range(tp, start, end) for start, end in stages)
    else:
        raise NotImplementedError("virtual Host KV needs one worker page for all target and draft layers")
    maximum = max(widths)
    entries = tuple(_host_kv_entries(intents, pool.kv_cache, maximum, scheduled_request_ids))
    by_stage = tuple(entries if width == maximum else tuple(
        dict(entry, bytes=width * (entry["token_end"] - entry["token_start"])) for entry in entries)
        for width in widths)
    # Each native page spans the TP head owners and all their EP copies.
    # Physical IDs need not be contiguous or ordered by pipeline stage.
    return {rank: transfers for stage, transfers in enumerate(by_stage)
            for rank in pool.physical_ranks_for_pipeline_stage(stage)}


def host_kv_transfer_attributes(event, *, cache_config, model_bytes_per_token, scheduled_request_ids):
    """Validate one externally owned Host/HBM DMA intent before graph emission.

    Page storage and transfer retirement belong to KVCacheTierManager. This
    projects its exact per-rank payload, not tensor addresses or DMA scratch.
    """
    return next(_host_kv_entries((event,), cache_config, model_bytes_per_token, scheduled_request_ids))


def _host_kv_entries(intents, cache_config, model_bytes_per_token, scheduled_request_ids):
    # The allocation layout belongs to this batch. Each page still carries
    # its own source, destination, range, byte count and receiver proof.
    share_layout = (
        type(intents) is tuple and len(intents) > 1 and not _BYPASS_REUSE.get()
        and type(cache_config) is KVCacheConfig and type(cache_config.bytes_per_token) is int
        and all(type(tier) is KVCacheTierConfig and type(tier.name) is str
                and type(tier.block_size_tokens) is int for tier in cache_config.tiers))
    layout = None
    for event in intents:
        if not isinstance(event, KVCacheEvent) or event.action not in _TRANSFER_ACTIONS:
            raise TypeError("Host KV transfer requires a normalized load/evict/store event")
        prepare = layout is None or not share_layout
        if prepare:
            if not isinstance(cache_config, KVCacheConfig):
                raise ValueError("KV offload event requires a configured cache tier plan")
            if (type(model_bytes_per_token) is not int or model_bytes_per_token < 0
                    or not cache_config.group_tokens and model_bytes_per_token == 0):
                raise ValueError("Host KV transfer needs positive per-rank model bytes per token")
            if cache_config.bytes_per_token != model_bytes_per_token:
                raise ValueError("KV offload bytes_per_token disagrees with the model KV layout")
        _check_host_kv_endpoints(event)
        if prepare:
            layout = _host_kv_layout(cache_config)
        yield _host_kv_entry(event, layout, scheduled_request_ids)


def _check_host_kv_endpoints(event):
    source = event.source_tier
    destination = event.destination_tier
    if source is None or destination is None:
        raise RuntimeError("validated KV offload event lacks endpoints")
    source_name = source.lower()
    destination_name = destination.lower()
    source_is_hbm = source_name == "hbm"
    destination_is_hbm = destination_name == "hbm"
    if (event.action in (KVCacheAction.EVICT, KVCacheAction.STORE)
            and source_is_hbm and not destination_is_hbm):
        offload_tier_name = destination_name
    elif (event.action is KVCacheAction.LOAD
            and destination_is_hbm and not source_is_hbm):
        offload_tier_name = source_name
    else:
        raise ValueError(
            "KV load/evict direction disagrees with its tier endpoints")
    if offload_tier_name != "host":
        raise NotImplementedError(
            "modeled KV offload currently supports only the Host tier")
    if event.tier.lower() != offload_tier_name:
        raise ValueError(
            "KV offload event tier disagrees with its non-HBM endpoint")


def _host_kv_layout(cache_config):
    matching_tiers = [
        tier for tier in cache_config.tiers
        if tier.name.lower() == "host"
    ]
    if len(matching_tiers) != 1:
        raise ValueError(
            "KV offload event must match exactly one configured tier")
    offload_tier = matching_tiers[0]
    if offload_tier.link is None:
        raise ValueError("KV offload tier requires a physical link")
    hbm_tiers = [
        tier for tier in cache_config.tiers
        if tier.name.lower() == "hbm"
    ]
    if len(hbm_tiers) != 1:
        raise ValueError(
            "KV offload event requires exactly one configured HBM tier")
    hbm_tier = hbm_tiers[0]
    if offload_tier.block_size_tokens != hbm_tier.block_size_tokens:
        raise NotImplementedError(
            "modeled Host KV offload currently requires equal HBM "
            "and Host block sizes")
    return cache_config, offload_tier.link


def _host_kv_entry(event, layout, scheduled_request_ids):
    cache_config, link = layout
    transfer_token_count = event.token_end - event.token_start
    unit = cache_config.page_tokens(event.group_index)
    if event.token_start % unit or transfer_token_count % unit:
        raise ValueError(
            "KV offload event must cover aligned full HBM blocks")
    expected_bytes = transfer_token_count // unit * cache_config.block_bytes
    if event.bytes != expected_bytes:
        raise ValueError(
            "KV offload event bytes disagree with its token range")
    physical_page_ids = event.hbm_physical_page_ids
    if (physical_page_ids is not None
            and len(physical_page_ids)
            != transfer_token_count // unit):
        raise ValueError(
            "KV offload physical HBM page count disagrees with its token range")
    inactive_load = event.action is KVCacheAction.LOAD and event.request_id not in scheduled_request_ids
    if inactive_load and event.source_request_id is None and physical_page_ids is None:
        raise ValueError("modeled KV demand load must target an active request in the same scheduler step")
    # Native SimpleCPU can submit request-private asynchronous receivers before
    # they get a model row.  Their exact physical HBM destinations, or an
    # explicitly owned cross-request prefix source, prove the inactive LOAD;
    # native completion rather than a fabricated model row releases it.
    attributes = {
        "bytes": event.bytes,
        "direction": event.action.value,
        "source_tier": event.source_tier,
        "destination_tier": event.destination_tier,
        "tier": event.tier,
        "algorithm": "dma",
        "link": link,
        "request_id": event.request_id,
        "token_start": event.token_start,
        "token_end": event.token_end,
        "ready_event": event.ready_event,
    }
    if event.source_request_id is not None:
        attributes["source_request_id"] = event.source_request_id
    if inactive_load:
        attributes["async_receiver"] = True
    return attributes
