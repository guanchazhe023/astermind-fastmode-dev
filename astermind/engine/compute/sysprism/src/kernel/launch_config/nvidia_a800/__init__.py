"""NVIDIA A800 launch selection."""

from .collective_rules import COLLECTIVE_RULES
from .protobridge_inputs import DEVELOPMENT_PROTOBRIDGE_INPUTS

__all__ = [
    "COLLECTIVE_RULES",
    "DEVELOPMENT_PROTOBRIDGE_INPUTS",
]

# Installed ATen build for the versioned advanced-indexing source.
TENSOR_ITERATOR_BUILDS = {"vllm_0_11_0": "pytorch_2_8_sm80"}
