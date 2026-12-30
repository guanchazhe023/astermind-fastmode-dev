"""MetaX C500 launch selection."""

from .collective_rules import COLLECTIVE_RULES
from .protobridge_inputs import DEVELOPMENT_PROTOBRIDGE_INPUTS

__all__ = [
    "COLLECTIVE_RULES",
    "DEVELOPMENT_PROTOBRIDGE_INPUTS",
]

# Installed ATen build for the versioned advanced-indexing source.
TENSOR_ITERATOR_BUILDS = {"vllm_0_24_0": "pytorch_2_4_maca_3_7_2"}
