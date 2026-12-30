"""NVIDIA H200 bindings for the source-equivalent SM90 programs."""

from functools import partial

from astermind.engine.compute.uni3sim.src.kernel.launch_config import flash_attn_sm90 as sm90
from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_sm90 import (
    owns_select_flash_attn_launch,
    owns_select_target_mla_launch,
    select_fa3_prepare_varlen_launch,
    select_flash_attn_launch,
    select_target_mla_launch,
    select_v030_gqa_fresh_prefill_launch,
    validate_fa3_source_spec,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.hardware_skeleton import normalize_flash_attn_execution_attributes


_DEVICE = "nvidia_h200"
select_flash_attn_forward_partition = partial(sm90.select_flash_attn_forward_partition, "H200")
select_v030_gqa_forward_specs = partial(sm90.select_v030_gqa_forward_specs, _DEVICE)
select_fa3_mla_forward_specs = partial(sm90.select_fa3_mla_forward_specs, _DEVICE)
select_v030_sparse_mla_forward_specs = partial(sm90.select_v030_sparse_mla_forward_specs, _DEVICE)
