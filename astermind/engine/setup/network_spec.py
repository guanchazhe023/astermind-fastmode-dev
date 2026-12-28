"""Compatibility imports; network input definitions belong to Builder."""
from dataclasses import InitVar  # LinkProfile annotations resolve in this module.
from typing import Any
from astermind.builder.config.network import (
    NetworkNodeSpec,
    LinkProfile,
    NetworkSpec,
)

__all__ = ['NetworkNodeSpec', 'LinkProfile', 'NetworkSpec']
