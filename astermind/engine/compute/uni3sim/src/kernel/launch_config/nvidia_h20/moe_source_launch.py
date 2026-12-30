"""vLLM 0.30 expert source bindings for H20."""

from astermind.engine.compute.uni3sim.src.kernel.launch_config import moe_source_sm90 as sm90
from astermind.engine.compute.uni3sim.src.kernel.launch_config.moe_source_sm90 import moe_alignment_capacity


_DEVICE = "nvidia_h20"


def source_moe_config(tokens, local_experts, intermediate):
    return sm90.source_moe_config(_DEVICE, tokens, local_experts, intermediate)


def modular_expert_map_elements(shape, attributes):
    return sm90.modular_expert_map_elements(_DEVICE, shape, attributes)


def select_modular_expert_map_launch(elements, role):
    return sm90.select_modular_expert_map_launch(_DEVICE, elements, role)


def select_source_moe_recipe(shape, attributes, hardware):
    return sm90.select_source_moe_recipe(_DEVICE, shape, attributes, hardware)


def select_source_expert_launch_recipe(shape, dtype, attributes, hardware):
    return sm90.select_source_expert_launch_recipe(_DEVICE, shape, dtype, attributes, hardware)


def source_fp8_moe_config(tokens, local_experts, intermediate):
    return sm90.source_fp8_moe_config(_DEVICE, tokens, local_experts, intermediate)


def select_source_moe_launch(shape, dtype, variant, attributes, hardware):
    return sm90.select_source_moe_launch(_DEVICE, shape, dtype, variant, attributes, hardware)
