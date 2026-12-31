"""Compile host and media service demands from a workload payload."""
from typing import Annotated
from pydantic import Field, model_validator

from astermind.common.contracts import Contract, Nanoseconds
from astermind.workload import Payload


class EncoderCost(Contract):
    fixed_ns: Nanoseconds = 0
    ns_per_byte: Nanoseconds = 0
    ns_per_token: Nanoseconds = 0

    @model_validator(mode="after")
    def nonzero(self):
        if not (self.fixed_ns or self.ns_per_byte or self.ns_per_token):
            raise ValueError("media processing requires a nonzero service cost")
        return self


class OnboardWork(Contract):
    payload: Payload
    tokenize_ns: Nanoseconds
    encode_media_ns: Nanoseconds
    detokenize_ns_per_token: Nanoseconds


class OnboardProfile(Contract):
    # Rounded host_request_path_20260920, A800 host (Xeon 8358), primitives only.
    tokenize_fixed_ns: Nanoseconds = 30468
    tokenize_ns_per_token: Annotated[int, Field(strict=True, gt=0)] = 1849
    detokenize_ns_per_token: Annotated[int, Field(strict=True, gt=0)] = 2153
    image: EncoderCost | None = None
    audio: EncoderCost | None = None
    video: EncoderCost | None = None

    def compile(self, payload, new_tokens):
        text = payload.text_tokens(new_tokens)
        media_ns = 0
        for item in payload.media:
            cost = getattr(self, item.kind)
            if cost is None:
                raise ValueError(f"configure onboard_processing.{item.kind} for this workload")
            media_ns += cost.fixed_ns + cost.ns_per_byte * item.size_bytes + cost.ns_per_token * item.tokens
        return OnboardWork(payload=payload,
                           tokenize_ns=self.tokenize_fixed_ns + text * self.tokenize_ns_per_token if text else 0,
                           encode_media_ns=media_ns, detokenize_ns_per_token=self.detokenize_ns_per_token)
