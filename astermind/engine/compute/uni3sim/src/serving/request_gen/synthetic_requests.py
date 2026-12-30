"""Synthetic lengths, explicit token identities and fixed prefix-hit requests."""

from dataclasses import dataclass, replace
import hashlib
import math
import random
from typing import Tuple

from .request_stream import RequestSpec, RequestStream, prefix_tokens_from_fraction


@dataclass(frozen=True)
class SyntheticRequestConfig:
    num_requests: int
    request_rate: float
    input_lengths: Tuple[int, ...]
    output_lengths: Tuple[int, ...]
    prefix_hit_fraction: float = 0.0
    arrival_distribution: str = "poisson"
    seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.num_requests, bool) or not isinstance(
                self.num_requests, int):
            raise TypeError("num_requests must be an integer")
        if (isinstance(self.request_rate, bool)
                or not isinstance(self.request_rate, (int, float))
                or not math.isfinite(self.request_rate)):
            raise TypeError("request_rate must be a finite number")
        if self.num_requests < 1 or self.request_rate <= 0:
            raise ValueError("num_requests and request_rate must be positive")
        for name, lengths in (
                ("input_lengths", self.input_lengths),
                ("output_lengths", self.output_lengths)):
            if (not isinstance(lengths, (list, tuple))
                    or any(isinstance(length, bool)
                           or not isinstance(length, int)
                           for length in lengths)):
                raise TypeError(f"{name} must contain integers")
        object.__setattr__(self, "input_lengths", tuple(self.input_lengths))
        object.__setattr__(self, "output_lengths", tuple(self.output_lengths))
        if not self.input_lengths or any(length < 1 for length in self.input_lengths):
            raise ValueError("input_lengths must contain positive values")
        if not self.output_lengths or any(length < 0 for length in self.output_lengths):
            raise ValueError("output_lengths must contain non-negative values")
        if (isinstance(self.prefix_hit_fraction, bool)
                or not isinstance(self.prefix_hit_fraction, (int, float))
                or not math.isfinite(self.prefix_hit_fraction)):
            raise TypeError("prefix_hit_fraction must be a finite number")
        if not 0.0 <= self.prefix_hit_fraction <= 1.0:
            raise ValueError("prefix_hit_fraction must be in [0, 1]")
        if not isinstance(self.arrival_distribution, str):
            raise TypeError("arrival_distribution must be a string")
        if self.arrival_distribution not in ("poisson", "constant"):
            raise ValueError("arrival_distribution must be poisson or constant")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")


def generate_synthetic_requests(config: SyntheticRequestConfig) -> RequestStream:
    rng = random.Random(config.seed)
    now = 0.0
    requests = []
    for index in range(config.num_requests):
        if index:
            if config.arrival_distribution == "poisson":
                now += rng.expovariate(config.request_rate)
            elif config.arrival_distribution == "constant":
                now += 1.0 / config.request_rate
            else:
                raise ValueError(
                    "unknown arrival distribution: "
                    f"{config.arrival_distribution!r}")
        input_length = config.input_lengths[index % len(config.input_lengths)]
        requests.append(RequestSpec(
            arrival_time_s=now,
            request_id=f"request-{index}",
            input_tokens=input_length,
            output_tokens=config.output_lengths[index % len(config.output_lengths)],
            prefix_hit_tokens=prefix_tokens_from_fraction(input_length, config.prefix_hit_fraction),
        ))
    return RequestStream(requests)


class SyntheticTokenBlocks:
    """Deterministic block content, scoped by source and session instance."""

    def __init__(self, nonce: str, *, block_tokens: int, token_id_range: tuple[int, int]):
        if not isinstance(nonce, str) or not nonce:
            raise ValueError("token block nonce must be a non-empty string")
        if type(block_tokens) is not int or block_tokens < 1:
            raise ValueError("block_tokens must be a positive integer")
        lo, hi = token_id_range
        if type(lo) is not int or type(hi) is not int or not 1 <= lo < hi:
            raise ValueError("token id range must be 1 <= lo < hi")
        self._nonce = nonce
        self._block_tokens = block_tokens
        self._token_id_range = (lo, hi)
        self._blocks: dict[tuple[str, int, int], tuple[int, ...]] = {}

    def block(self, trace_id: str, instance: int, hash_id: int) -> Tuple[int, ...]:
        key = (trace_id, instance, hash_id)
        if key not in self._blocks:
            seed = hashlib.blake2b(
                f"{self._nonce}|{trace_id}|{instance}|{hash_id}".encode(),
                digest_size=8).digest()
            # Keep the original AgentX xorshift sequence and seed byte order.
            state = int.from_bytes(seed, "little") or 0x9E3779B97F4A7C15
            lo, hi = self._token_id_range
            span = hi - lo
            tokens = []
            for _ in range(self._block_tokens):
                state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
                state ^= (state >> 7)
                state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
                tokens.append(lo + state % span)
            self._blocks[key] = tuple(tokens)
        return self._blocks[key]

    def prompt(self, trace_id: str, instance: int, hash_ids: Tuple[int, ...]) -> Tuple[int, ...]:
        out: list[int] = []
        for hid in hash_ids:
            out.extend(self.block(trace_id, instance, hid))
        return tuple(out)

    def forget(self, trace_id: str, instance: int) -> None:
        for key in [k for k in self._blocks if k[0] == trace_id and k[1] == instance]:
            del self._blocks[key]

    def controlled_prompt(self, request_id, instance, hash_ids, common, shared_tokens):
        """Replace only complete source blocks, keeping the original private suffix."""
        if (type(shared_tokens) is not int or not 0 <= shared_tokens <= len(common)
                or shared_tokens % self._block_tokens or shared_tokens > len(hash_ids) * self._block_tokens):
            raise ValueError("controlled prefix must fit the prompt and the shared block sequence")
        private = self.prompt("controlled-private:" + request_id, instance,
                              hash_ids[shared_tokens // self._block_tokens:])
        return common[:shared_tokens] + private


def with_deterministic_token_ids(
        requests: RequestStream, *, namespace: str = "synthetic",
        block_tokens: int = 64, token_id_range: tuple[int, int] = (1000, 100000),
) -> RequestStream:
    """Attach deterministic prompt and output identities to a length stream.

    This is an explicit identity opt-in for synthetic workloads.  It gives
    each request a stable block stream derived from its request ID, while
    preserving the requested lengths and arrival times.  It does not declare
    a cache hit and it does not claim that the generated IDs came from a
    tokenizer.  Callers that need shared content should use
    :func:`with_shared_prefix`, which has a separate explicit contract.

    The construction mirrors the AgentX block identity scheme.  A request's
    prompt is made from 64-token deterministic blocks and its output uses a
    separate deterministic stream.  The request ID and namespace are the
    complete identity inputs, so rebuilding an identical length workload
    produces byte-for-byte identical token IDs.
    """
    if not isinstance(requests, RequestStream):
        raise TypeError("deterministic token identity requires a RequestStream")
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("synthetic token namespace must be a nonempty string")
    if type(block_tokens) is not int or block_tokens < 1:
        raise ValueError("synthetic token block size must be a positive integer")
    if (not isinstance(token_id_range, tuple) or len(token_id_range) != 2
            or any(type(value) is not int for value in token_id_range)):
        raise TypeError("synthetic token ID range must be a pair of integers")
    lo, hi = token_id_range
    if lo < 1 or lo >= hi:
        raise ValueError("synthetic token ID range must satisfy 1 <= lo < hi")
    blocks = SyntheticTokenBlocks(
        "agentx-synthetic:" + namespace,
        block_tokens=block_tokens,
        token_id_range=token_id_range,
    )

    result = []
    for request in requests:
        if (request.prompt_token_ids is not None or request.output_token_ids is not None
                or request.prefix_hit_tokens or request.prefix_hit_fraction is not None
                or (request.prefix_hbm_ratio is not None
                    and not (request.prefix_hbm_ratio == 1 and not request.prefix_hit_tokens))
                or request.private_prefix is not None
                or request.cache_namespace is not None):
            raise ValueError(
                "deterministic token identity requires length-only requests without "
                "fixed hits, placement, namespace or existing token IDs")
        prompt_blocks = (request.input_tokens + block_tokens - 1) // block_tokens
        prompt = blocks.prompt(
            "prompt:" + request.request_id, 0, tuple(range(prompt_blocks)))
        prompt = prompt[:request.input_tokens]
        output = blocks.prompt(
            "output:" + request.request_id, 0,
            tuple(range((request.output_tokens + block_tokens - 1) // block_tokens)))
        output = output[:request.output_tokens]
        result.append(replace(
            request,
            prompt_token_ids=prompt,
            output_token_ids=output,
            cache_namespace="token_ids:" + namespace,
            prefix_hbm_ratio=None,
        ))
    return RequestStream(result)


def with_shared_prefix(requests: RequestStream, fraction: float, *, namespace: str = "prefix",
                       prefix_vocab_size: int = 1024, feedback_token_id: int | None = None) -> RequestStream:
    """Give a length-only stream deterministic content without declaring cache hits.

    The InferenceX inputs use a periodic shared sequence (IDs 1..prefix_vocab_size),
    distinct per-request tails starting at 18000 and feedback starting at 25000.
    Use 16001 for the archived 1K inputs. The caller chooses whether to preload
    any of this content. Placement and native page alignment happen at admission.
    A declared constant feedback ID replaces only the synthetic output sequence.
    """
    if not isinstance(requests, RequestStream):
        raise TypeError("shared prefix requires a RequestStream")
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("shared prefix namespace must be a nonempty string")
    if type(prefix_vocab_size) is not int or not 1 <= prefix_vocab_size < 18000:
        raise ValueError("prefix_vocab_size must keep shared token IDs below 18000")
    if feedback_token_id is not None and (type(feedback_token_id) is not int or feedback_token_id < 0):
        raise ValueError("feedback_token_id must be a nonnegative integer")
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("shared_prefix_fraction must be in [0, 1]")
    lengths = [prefix_tokens_from_fraction(r.input_tokens, fraction) for r in requests]
    prefix = tuple(1 + i * 83 % prefix_vocab_size for i in range(max(lengths)))
    result = []
    for i, (r, count) in enumerate(zip(requests, lengths, strict=True)):
        if (r.prompt_token_ids is not None or r.prefix_hit_tokens or r.prefix_hit_fraction is not None
                or r.prefix_hbm_ratio is not None or r.private_prefix is not None):
            raise ValueError("shared prefix requires length-only requests without fixed hits or placement")
        output_id = 25000 + i if feedback_token_id is None else feedback_token_id
        result.append(replace(r, prompt_token_ids=prefix[:count] + (18000 + i,) * (r.input_tokens - count),
                              output_token_ids=(output_id,) * r.output_tokens,
                              cache_namespace="token_ids:" + namespace))
    return RequestStream(result)
