"""Independent NVIDIA H200 launch selection.

Every H200 launch request resolves within this package. A source/runtime or
compiler domain which is not bound remains an explicit unsupported request;
no selector or collective rules are projected from another hardware package.
"""

from .collective_rules import COLLECTIVE_RULES

# Retained ATen builds for legacy vLLM indexing and explicit Torch 2.13 wrappers.
TENSOR_ITERATOR_BUILDS = {"vllm_0_11_0": "pytorch_2_8_sm90", "pytorch_2_13": "pytorch_2_13_sm90"}
