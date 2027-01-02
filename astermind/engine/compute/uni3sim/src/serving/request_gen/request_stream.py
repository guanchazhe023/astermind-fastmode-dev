"""Common output contract for synthetic and production request sources."""

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import math
from typing import Iterable, Iterator, Tuple


def prefix_tokens_from_fraction(input_tokens: int, fraction: float) -> int:
    """Floor the decimal fraction of the prompt before cache alignment."""
    if type(input_tokens) is not int or input_tokens < 1:
        raise ValueError("input_tokens must be a positive integer")
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("prefix_hit_fraction must be in [0, 1]")
    # Binary multiplication can put an exact block boundary one token short.
    numerator, denominator = Decimal(str(fraction)).as_integer_ratio()
    return input_tokens * numerator // denominator


@dataclass(frozen=True)
class PrivatePrefix:
    """Declared initial placement. HBM is the leading part of the aligned hit."""

    hbm_tokens: int
    initial_host_backup: bool

    def __post_init__(self) -> None:
        if type(self.hbm_tokens) is not int or self.hbm_tokens < 0:
            raise ValueError("private prefix HBM tokens must be a nonnegative integer")
        if type(self.initial_host_backup) is not bool:
            raise TypeError("initial Host backup must be boolean")


@dataclass(frozen=True)
class RequestSpec:
    arrival_time_s: float
    request_id: str
    input_tokens: int
    output_tokens: int
    prefix_hit_tokens: int = 0
    prompt_token_ids: Tuple[int, ...] | None = None
    output_token_ids: Tuple[int, ...] | None = None
    private_prefix: PrivatePrefix | None = None
    cache_namespace: str | None = None
    # A logical placement request has no page geometry. Only the ingress
    # pool can turn it into a concrete PrivatePrefix for the scheduler.
    prefix_hit_fraction: float | None = None
    prefix_hbm_ratio: float | None = None

    def __post_init__(self) -> None:
        if (isinstance(self.arrival_time_s, bool)
                or not isinstance(self.arrival_time_s, (int, float))
                or not math.isfinite(self.arrival_time_s)
                or self.arrival_time_s < 0):
            raise ValueError(
                "request arrival time must be finite and non-negative")
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        for name in ("input_tokens", "output_tokens", "prefix_hit_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"request {name} must be an integer")
        if self.input_tokens < 1:
            raise ValueError("request input_tokens must be positive")
        if self.output_tokens < 0:
            raise ValueError("request output_tokens cannot be negative")
        if not 0 <= self.prefix_hit_tokens <= self.input_tokens:
            raise ValueError(
                "request prefix_hit_tokens must be between zero and "
                "input_tokens")

        for name, length in (("prompt_token_ids", self.input_tokens),
                             ("output_token_ids", self.output_tokens)):
            ids = getattr(self, name)
            if ids is not None:
                if not isinstance(ids, tuple):
                    raise TypeError(f"request {name} must be a tuple or null")
                if len(ids) != length:
                    raise ValueError(f"request {name} length disagrees with token count")
                if any(type(token) is not int or token < 0 for token in ids):
                    raise ValueError(f"request {name} requires nonnegative integer IDs")
        if self.output_token_ids is not None and self.prompt_token_ids is None:
            raise ValueError("output token identity requires prompt token identity")
        if self.prompt_token_ids is not None and self.prefix_hit_tokens:
            raise ValueError("token identity cannot be mixed with trace prefix hits")
        if self.prefix_hit_fraction is not None:
            if prefix_tokens_from_fraction(self.input_tokens, self.prefix_hit_fraction) != self.prefix_hit_tokens:
                raise ValueError("prefix_hit_fraction disagrees with prefix_hit_tokens")
        if self.prefix_hbm_ratio is not None and (
                type(self.prefix_hbm_ratio) not in (int, float) or not 0 <= self.prefix_hbm_ratio <= 1):
            raise ValueError("prefix_hbm_ratio must be in [0, 1]")
        if self.prefix_hit_fraction is not None or self.prefix_hbm_ratio is not None:
            if self.prompt_token_ids is not None or self.private_prefix is not None:
                raise ValueError("logical prefix ratios cannot accompany token identity or a placed prefix")
        if self.private_prefix is not None:
            if (not isinstance(self.private_prefix, PrivatePrefix)
                    or self.private_prefix.hbm_tokens > self.prefix_hit_tokens
                    or self.prompt_token_ids is not None or self.cache_namespace is not None):
                raise ValueError("private prefix placement requires length-only requests and a bounded HBM hit")
        if self.cache_namespace is not None and (
                not isinstance(self.cache_namespace, str) or not self.cache_namespace
                or self.prompt_token_ids is None):
            raise ValueError("cache namespace requires a name and prompt identity")

    def validate_token_identity(self, vocab_size: int, *, require_complete: bool) -> None:
        """Validate optional identity against the selected model vocabulary."""
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("model vocabulary size must be a positive integer")
        for ids in (self.prompt_token_ids, self.output_token_ids):
            if ids is not None and any(token >= vocab_size for token in ids):
                raise ValueError("request token ID outside model vocabulary")
        if require_complete and (self.prompt_token_ids is None or (
                self.output_tokens and self.output_token_ids is None)):
            raise ValueError("token prefix cache requires real prompt and output token IDs")


@dataclass(frozen=True)
class TieredInitialHistory(RequestSpec):
    """Time-zero prompt with a leading HBM extent and a declared Host backup."""

    hbm_tokens: int = 0

    def __post_init__(self):
        super().__post_init__()
        if (self.arrival_time_s != 0 or self.output_tokens or self.prompt_token_ids is None
                or type(self.hbm_tokens) is not int or not 0 <= self.hbm_tokens <= self.input_tokens):
            raise ValueError("tiered history requires a zero-work token identity and a bounded HBM extent")


@dataclass(frozen=True)
class RequestStream:
    requests: Tuple[RequestSpec, ...]

    def __init__(self, requests: Iterable[RequestSpec]):
        supplied = tuple(requests)
        if not supplied:
            raise ValueError("RequestStream requires at least one request")
        if any(not isinstance(request, RequestSpec) for request in supplied):
            raise TypeError("RequestStream requires RequestSpec objects")
        # ``sorted`` is stable, so equal-arrival requests retain source order.
        # That order is observable because the router reserves load after every
        # decision; using request_id as a secondary key would rewrite a
        # production trace's same-time ordering.
        ordered = tuple(sorted(
            supplied,
            key=lambda request: request.arrival_time_s))
        ids = [request.request_id for request in ordered]
        if len(ids) != len(set(ids)):
            raise ValueError("request IDs must be unique")
        object.__setattr__(self, "requests", ordered)

    def __iter__(self) -> Iterator[RequestSpec]:
        return iter(self.requests)

    def __len__(self) -> int:
        return len(self.requests)


class RequestStreamDigest:
    """Hash the same JSON array incrementally as lazy clients issue requests."""

    def __init__(self):
        self._digest = hashlib.sha256(b"[")
        self._last_time = None

    def update(self, request: RequestSpec) -> None:
        if not isinstance(request, RequestSpec):
            raise TypeError("request stream hash requires RequestSpec")
        if self._last_time is not None:
            if request.arrival_time_s < self._last_time:
                raise ValueError("request stream hash requires ordered arrivals")
            self._digest.update(b",")
        self._last_time = request.arrival_time_s
        record = {
            "arrival_time_s": request.arrival_time_s,
            "request_id": request.request_id,
            "input_tokens": request.input_tokens,
            "output_tokens": request.output_tokens,
            "prefix_hit_tokens": request.prefix_hit_tokens,
        }
        if request.prefix_hit_fraction is not None:
            record["prefix_hit_fraction"] = request.prefix_hit_fraction
        if request.prefix_hbm_ratio is not None:
            record["prefix_hbm_ratio"] = request.prefix_hbm_ratio
        if request.private_prefix is not None:
            record["private_prefix"] = (request.private_prefix.hbm_tokens,
                                         request.private_prefix.initial_host_backup)
        if request.cache_namespace is not None:
            record["cache_namespace"] = request.cache_namespace
        if request.prompt_token_ids is not None:
            record["prompt_token_ids"] = request.prompt_token_ids
            record["output_token_ids"] = request.output_token_ids
        self._digest.update(json.dumps(record, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode("utf-8"))

    def hexdigest(self) -> str:
        if self._last_time is None:
            raise ValueError("request stream hash requires at least one request")
        digest = self._digest.copy()
        digest.update(b"]")
        return digest.hexdigest()


def request_stream_sha256(requests: RequestStream) -> str:
    """Hash the canonical ordered request-stream contract."""
    if not isinstance(requests, RequestStream):
        raise TypeError("request stream hash requires RequestStream")
    digest = RequestStreamDigest()
    for request in requests:
        digest.update(request)
    return digest.hexdigest()
