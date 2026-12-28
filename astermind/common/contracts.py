from __future__ import annotations

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


Identifier = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9_.:/-]+$")]


Nanoseconds = Annotated[int, Field(strict=True, ge=0, le=2**64 - 1)]


Bandwidth = Annotated[float, Field(ge=1e-6, allow_inf_nan=False)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


PUBLIC_COMPUTE_MODES = (("detail_mode", "Detail Mode"), ("fast_mode", "Fast Mode"))


def _compute_mode_schema(schema):
    # Offer only the two current choices. Old files may omit the mode and
    # rely on the original midlayer dispatch, so keep that default internal.
    schema["enum"] = [key for key, _ in PUBLIC_COMPUTE_MODES]
    schema.pop("default", None)


class ComputeModeConfig(Contract):
    compute_mode: Literal[
        "detail_mode", "fast_mode", "midlayer", "roofline", "kernelplan_mode", "kernel_lut_mode"
    ] = Field(default="midlayer", json_schema_extra=_compute_mode_schema)
    detail_prediction_method: Literal["midlayer", "roofline"] | None = None

    @field_validator("compute_mode", mode="wrap")
    @classmethod
    def validate_public_mode(cls, value, handler):
        try:
            return handler(value)
        except ValidationError:
            # A Literal error would advertise every historical spelling.
            choices = " or ".join(key for key, _ in PUBLIC_COMPUTE_MODES)
            raise ValueError(f"Choose {choices}") from None

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_compute_mode(cls, value):
        if not isinstance(value, dict):
            return value
        legacy = value.get("compute_mode")
        if legacy in ("kernalplanmode", "kernelplanmode", "kernalplan_mode"):
            return {**value, "compute_mode": "kernelplan_mode"}
        if "compute_mode" not in value and value.get("detail_prediction_method") is not None:
            return {**value, "compute_mode": "detail_mode"}
        if legacy in ("midlayer", "roofline"):
            explicit = value.get("detail_prediction_method")
            if explicit is not None and explicit != legacy:
                raise ValueError("legacy compute_mode conflicts with detail_prediction_method")
        if legacy == "batch_roofline":
            return {**value, "compute_mode": "fast_mode"}
        return value

    @model_validator(mode="after")
    def check_detail_prediction_method(self):
        if self.compute_mode == "fast_mode" and self.detail_prediction_method is not None:
            raise ValueError("detail_prediction_method requires detail_mode")
        return self

    @property
    def executor_compute_mode(self):
        if self.compute_mode in ("detail_mode", "kernelplan_mode", "kernel_lut_mode"):
            return self.detail_prediction_method or "midlayer"
        return self.compute_mode
