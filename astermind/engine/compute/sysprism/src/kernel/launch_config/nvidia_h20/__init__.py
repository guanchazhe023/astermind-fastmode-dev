"""NVIDIA H20 launch selection from source-equivalent SM90 programs.

Every H20 launch request resolves within this package. H200 launch observations
are explicit proxies for the same source/runtime/compiler domain; unsupported
domains remain unsupported rather than importing another hardware package.
"""

from .collective_rules import COLLECTIVE_RULES

# Retained ATen builds for legacy vLLM indexing and explicit Torch 2.13 wrappers.
TENSOR_ITERATOR_BUILDS = {"vllm_0_11_0": "pytorch_2_8_sm90", "pytorch_2_13": "pytorch_2_13_sm90"}
