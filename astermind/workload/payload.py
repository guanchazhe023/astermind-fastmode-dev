"""Application payloads. Token lengths describe the result of on-board encoding."""
from math import ceil
from typing import Annotated, Literal

from pydantic import Field, model_validator
from astermind.common.contracts import Contract

Count = Annotated[int, Field(strict=True, ge=0)]
Rate = Annotated[float, Field(gt=0, allow_inf_nan=False)]
KINDS = ("image", "audio", "video")
FORMAT = "raw_payload_v1"


class ByteRates(Contract):
    # Proxy from ShareChat UTF-8 plain text. Override for other tokenizers/languages.
    input_bytes_per_token: Rate = 175815070 / 44109866
    output_bytes_per_token: Rate = 1616705093 / 371461580
    image_bytes_per_token: Rate | None = None
    audio_bytes_per_token: Rate | None = None
    video_bytes_per_token: Rate | None = None


class Media(Contract):
    kind: Literal["image", "audio", "video"]
    tokens: Annotated[int, Field(strict=True, gt=0)]
    size_bytes: Annotated[int, Field(strict=True, gt=0)]
    estimated: bool = False


class Payload(Contract):
    text_input_bytes: Count
    text_output_bytes: Count
    input_estimated: bool
    output_estimated: bool
    media: tuple[Media, ...] = ()

    @property
    def input_bytes(self):
        return self.text_input_bytes + sum(item.size_bytes for item in self.media)

    def text_tokens(self, new_tokens):
        count = new_tokens - sum(item.tokens for item in self.media)
        if count < 0 or bool(count) != bool(self.text_input_bytes):
            raise ValueError("inconsistent text/media breakdown for new_user_tokens")
        return count


class Measurements(Contract):
    """Optional per-request sidecar. Never persist text or source identifiers."""
    text_input_bytes: Count | None = None
    text_output_bytes: Count | None = None
    media: tuple[Media, ...] | None = None

    @model_validator(mode="before")
    @classmethod
    def measure_utf8(cls, values):
        if not isinstance(values, dict):
            return values
        data = values.copy()
        for field in ("text_input", "text_output"):
            if field in data:
                if field + "_bytes" in data or not isinstance(data[field], str):
                    raise ValueError(f"provide either {field} or its byte count")
                data[field + "_bytes"] = len(data.pop(field).encode("utf-8"))
        return data


def measure_payload(row, info, visible, rates, measurements):
    """Use this turn's content. Never infer file size from a legacy transport total."""
    media = measurements.media
    expected = [(k, n) for k in KINDS for n in info.get(k + "_tokens", ()) if n]
    if media is None:
        items = []
        for kind, tokens in expected:
            rate = getattr(rates, kind + "_bytes_per_token")
            if rate is None:
                raise ValueError(f"supply actual {kind} bytes or {kind}_bytes_per_token")
            items.append(Media(kind=kind, tokens=tokens, size_bytes=ceil(rate * tokens), estimated=True))
        media = tuple(items)
    elif expected and sorted(expected) != sorted((i.kind, i.tokens) for i in media):
        raise ValueError("media does not match source token counts")
    if not media and info.get("media_bytes"):
        raise ValueError("missing media token counts")
    text = row["new_user_tokens"] - sum(i.tokens for i in media)
    if text < 0 or info.get("text_tokens", text) != text:
        raise ValueError("invalid text and media token split")
    if type(visible) is not int or not 1 <= visible <= row["output_tokens"]:
        raise ValueError("invalid visible token count")
    up, down = measurements.text_input_bytes, measurements.text_output_bytes
    result = Payload(
        text_input_bytes=ceil(text * rates.input_bytes_per_token) if up is None else up,
        text_output_bytes=ceil(visible * rates.output_bytes_per_token) if down is None else down,
        input_estimated=up is None and text > 0, output_estimated=down is None, media=media)
    result.text_tokens(row["new_user_tokens"])
    return result
