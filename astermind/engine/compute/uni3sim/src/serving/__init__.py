"""Framework-independent serving performance simulation."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .simulation import Simulation, SimulationConfig, SimulationResult

__all__ = ["Simulation", "SimulationConfig", "SimulationResult"]


def __dir__():
    return sorted(set(globals()).union(__all__))


def __getattr__(name: str):
    # Scheduler and input-only processes need the data contracts without
    # importing the simulator, lowering, and all kernel predictors.
    if name in __all__:
        from . import simulation

        return getattr(simulation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
