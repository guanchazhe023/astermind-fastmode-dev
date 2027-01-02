"""Satellite power budgets. SI units except where the name specifies otherwise."""
from typing import Annotated
from pydantic import Field
from astermind.common.contracts import Contract, Identifier

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Power = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Efficiency = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Terminal(Contract):
    enabled: bool = True
    off_w: Power = 0
    idle_w: Power
    busy_w: Power


class SatellitePower(Contract):
    area_m2: Power = 52.64
    efficiency: Fraction = .22
    temperature_factor: Fraction = 1
    lifetime_factor: Fraction = 1
    incidence_cosine: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)] = 1
    # Static scenarios without a trace. A trace takes precedence.
    sunlit: bool = True
    host_w: Power = 200
    platform_w: Power = 105
    rack_w: Power | None = None
    eps_efficiency: Efficiency = .95
    capacity_j: Positive = 72_000_000
    initial_soc: Fraction = .8
    charge_efficiency: Efficiency = .95
    discharge_efficiency: Efficiency = .95
    isl: Terminal = Terminal(idle_w=20, busy_w=100)
    gsl: Terminal = Terminal(idle_w=10, busy_w=50)


class EnergyConfig(Contract):
    enabled: bool = True
    default: SatellitePower = SatellitePower()
    satellites: dict[Identifier, SatellitePower] = Field(default_factory=dict)
    # GPU-side bidirectional port cost, per transmitted or received byte.
    intra_pj_per_byte: Power = 20
    inter_pj_per_byte: Power = 80
    # Explicit sensitivity assumptions for kernels without any resource mapping.
    unmapped_dynamic_w: dict[str, Power] = Field(default_factory=lambda: {
        "nvidia_a800": 150., "nvidia_h200": 250.})
    record_batches: bool = False
    reuse: bool = True
