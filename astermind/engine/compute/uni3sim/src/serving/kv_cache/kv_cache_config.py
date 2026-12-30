"""KV-cache capacity and offload configuration passed to a backend."""

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional, Tuple


# vLLM CacheConfig's ordinary GPU page before any backend-specific override.
VLLM_DEFAULT_BLOCK_TOKENS = 16


# FlashMLA sparse storage keeps the 512 latent values as FP8 with one
# FP32 scale per 128 values, followed by 64 BF16 rotary coordinates.
FLASH_MLA_FP8_BLOCK_TOKENS = 64
FLASH_MLA_FP8_STATE_BYTES = 512 + (512 // 128) * 4 + 64 * 2


def mla_cache_interval_bytes_per_token(
    layers: int, compressed_dim: int, cache_dtype: str, *,
    index_head_dim: int, indexer_layers: int, draft_layers: int,
) -> int:
    """Payload of one replicated MLA layer interval, including full indexers."""
    if (any(type(x) is not int for x in (
            layers, compressed_dim, index_head_dim, indexer_layers, draft_layers))
            or layers <= 0 or compressed_dim <= 0 or not 0 <= indexer_layers <= layers
            or index_head_dim < 0 or index_head_dim % 128 or draft_layers not in (0, 1)
            or (indexer_layers or draft_layers) and index_head_dim == 0):
        raise ValueError("MLA cache requires valid layers and complete indexer group128 scales")
    if cache_dtype == "fp8_ds_mla":
        if compressed_dim != 512 + 64:
            raise ValueError("packed ds MLA requires 512 latent and 64 rotary coordinates")
        latent = FLASH_MLA_FP8_STATE_BYTES
    elif cache_dtype == "bf16":
        latent = compressed_dim * 2
    else:
        raise ValueError(f"unsupported MLA cache dtype {cache_dtype!r}")
    # A draft layer owns a complete indexer even if the last target
    # layer shares its index with an earlier target layer.
    indexer = index_head_dim + index_head_dim // 128 * 4
    return (layers + draft_layers) * latent + (indexer_layers + draft_layers) * indexer


def split_prefix_blocks(blocks: int, hbm_ratio: float) -> tuple[int, int]:
    """Split a reusable prefix into whole pages, rounding HBM ties up."""
    if type(blocks) is not int or blocks < 0:
        raise ValueError("prefix requires a nonnegative number of whole KV blocks")
    if type(hbm_ratio) not in (int, float) or not 0 <= hbm_ratio <= 1:
        raise ValueError("prefix HBM ratio must be between zero and one")
    hbm = int((blocks * Decimal(str(hbm_ratio))).to_integral_value(rounding=ROUND_HALF_UP))
    return hbm, blocks - hbm


@dataclass(frozen=True)
class KVCacheTierConfig:
    name: str
    capacity_bytes: int
    block_size_tokens: int
    link: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("KV cache tier name must be a non-empty string")
        for name in ("capacity_bytes", "block_size_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"KV cache tier {name} must be an integer")
        if self.link is not None and (
                not isinstance(self.link, str) or not self.link.strip()):
            raise ValueError("KV cache tier link must be non-empty or null")
        if self.capacity_bytes < 0:
            raise ValueError("KV cache tier capacity cannot be negative")
        if self.block_size_tokens < 1:
            raise ValueError("block_size_tokens must be positive")
        if self.name.lower() != "hbm" and not self.link:
            raise ValueError(f"offload tier {self.name!r} requires a link")


@dataclass(frozen=True)
class KVCacheConfig:
    tiers: Tuple[KVCacheTierConfig, ...]
    bytes_per_token: int
    offload_policy: Optional[str] = None
    # A single shared allocator can serve groups with different token spans.
    # The nominal reporting rate does not determine the row width in this case.
    group_tokens: tuple[int, ...] = ()
    pool_row_bytes: int | None = None
    pool_row_bytes_by_rank: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.tiers, (list, tuple)):
            raise TypeError("KVCacheConfig tiers must be a list or tuple")
        object.__setattr__(self, "tiers", tuple(self.tiers))
        if not self.tiers:
            raise ValueError("KVCacheConfig requires at least one tier")
        if any(not isinstance(tier, KVCacheTierConfig) for tier in self.tiers):
            raise TypeError("KVCacheConfig tiers must be KVCacheTierConfig objects")
        names = [tier.name.lower() for tier in self.tiers]
        if len(names) != len(set(names)):
            raise ValueError("KV cache tier names must be unique")
        if "hbm" not in names:
            raise ValueError("KVCacheConfig requires an HBM tier")
        if isinstance(self.bytes_per_token, bool) or not isinstance(
                self.bytes_per_token, int):
            raise TypeError("bytes_per_token must be an integer")
        if self.bytes_per_token < 0 or not self.group_tokens and self.bytes_per_token == 0:
            raise ValueError("bytes_per_token must be positive for uniform caches")
        if self.offload_policy is not None and (
                not isinstance(self.offload_policy, str)
                or not self.offload_policy.strip()):
            raise ValueError("offload_policy must be non-empty or null")

        if (type(self.group_tokens) is not tuple or len(self.group_tokens) == 1
                or any(type(n) is not int or n < 1 for n in self.group_tokens)
                or bool(self.group_tokens) != (self.pool_row_bytes is not None)
                or self.group_tokens and (type(self.pool_row_bytes) is not int or self.pool_row_bytes <= 0
                    or any(tier.block_size_tokens % n for tier in self.tiers for n in self.group_tokens))):
            raise ValueError("mixed KV cache requires aligned native groups and a physical pool row width")
        if (type(self.pool_row_bytes_by_rank) is not tuple
                or self.pool_row_bytes_by_rank and (not self.group_tokens
                    or any(type(size) is not int or size <= 0 for size in self.pool_row_bytes_by_rank)
                    or max(self.pool_row_bytes_by_rank) != self.pool_row_bytes)):
            raise ValueError("mixed KV rank widths must match the maximum native pool row")

    def manifest(self) -> dict[str, object]:
        """Keep the original single-group deployment and replay identity."""
        payload = asdict(self)
        if not self.pool_row_bytes_by_rank:
            del payload["pool_row_bytes_by_rank"]
        if not self.group_tokens:
            del payload["group_tokens"]
            del payload["pool_row_bytes"]
        return payload

    def page_tokens(self, group_index):
        if not self.group_tokens and group_index is None:
            return next(tier.block_size_tokens for tier in self.tiers if tier.name.lower() == "hbm")
        if type(group_index) is not int or not 0 <= group_index < len(self.group_tokens):
            raise ValueError("KV event must identify its native cache group")
        return self.group_tokens[group_index]

    @property
    def block_bytes(self):
        if self.pool_row_bytes is not None:
            return self.pool_row_bytes
        return self.bytes_per_token * self.page_tokens(None)

    @property
    def hbm_blocks(self) -> int:
        hbm = next(tier for tier in self.tiers if tier.name.lower() == "hbm")
        return hbm.capacity_bytes // self.block_bytes


def host_capacity_per_rank(instance_capacity_bytes: int, worker_count: int, block_bytes: int) -> int:
    """Partition an instance's physical Host budget into replicated whole pages.

    SimpleCPUOffloadConnector creates one buffer per native world-size worker.
    Round down before handing it a per-rank budget; never multiply a nominal
    instance capacity by TP. Zero means no connector, including sub-page budgets.
    """
    for name, value in (("instance_capacity_bytes", instance_capacity_bytes),
                        ("worker_count", worker_count), ("block_bytes", block_bytes)):
        if type(value) is not int:
            raise TypeError(f"Host budget {name} must be an integer")
    if instance_capacity_bytes < 0 or worker_count <= 0 or block_bytes <= 0:
        raise ValueError("Host budget must be nonnegative with positive workers and page bytes")
    return instance_capacity_bytes // (worker_count * block_bytes) * block_bytes
