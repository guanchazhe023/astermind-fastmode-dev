"""Workload requests and explicit KV migration declarations."""
from typing import Literal
from pydantic import model_validator
from astermind.common.contracts import Contract, Identifier, Nanoseconds
from .deployment import Positive
from .onboard import OnboardWork

class ReplayAccess(Contract):
    """Optional access and release data on a native request imported from a bundle."""
    user_region_id: Identifier
    gateway_id: Identifier | None = None
    ground_delay_ns: Nanoseconds = 0
    after_request: Identifier | None = None
    gap_ns: Nanoseconds = 0
    history_limit: Nanoseconds
    output_bytes: Nanoseconds
    visible_tail_tokens: Positive | None = None
    onboard: OnboardWork | None = None


class Request(Contract):
    replay: ReplayAccess | None = None
    id: Identifier
    arrival_ns: Nanoseconds = 0
    user_device: Identifier
    input_tokens: Positive
    output_tokens: Positive = 1
    input_bytes: Nanoseconds = 0
    output_bytes_per_token: Nanoseconds = 4
    cell: Identifier | None = None
    session_id: str | None = None
    context_id: str | None = None
    parent_context_id: str | None = None
    prefix_hit_tokens: Nanoseconds = 0

    @property
    def response_tokens(self):
        if self.replay and self.replay.visible_tail_tokens is not None:
            return min(self.output_tokens, self.replay.visible_tail_tokens)
        return self.output_tokens

    @model_validator(mode="after")
    def validate_history(self):
        if self.replay and self.replay.onboard:
            payload = self.replay.onboard.payload
            if self.input_bytes != payload.input_bytes or self.replay.output_bytes != payload.text_output_bytes:
                raise ValueError("request bytes disagree with physical payload")
            payload.text_tokens(self.input_tokens - self.replay.history_limit)
        if self.prefix_hit_tokens > self.input_tokens:
            raise ValueError("prefix hit exceeds prompt")
        if (self.context_id or self.parent_context_id) and not self.session_id:
            raise ValueError("context identity requires session_id")
        return self


class Migration(Contract):
    id: Identifier
    after_request: Identifier
    before_request: Identifier | None = None
    source_cell: Identifier
    target_cell: Identifier
    session_id: str
    context_id: str
    mode: Literal["copy", "move"] = "copy"


# Preserve public serialization identities across the file-only move.
Request.__module__ = 'astermind.builder.config'
Migration.__module__ = 'astermind.builder.config'
