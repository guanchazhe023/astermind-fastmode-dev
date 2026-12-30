"""Dispatch the vLLM 0.30 SM90 mHC program on H200."""

from astermind.engine.compute.uni3sim.src.kernel.launch_config import dsv4_mhc
from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_mhc import (
    compute_mhc_prenorm_splits as compute_mhc_prenorm_splits,
    mhc_fused_source_config as mhc_fused_source_config,
    select_mhc_prenorm_launch as select_mhc_prenorm_launch,
)


def has_ordinary_mhc_tilelang_launch(kernel, hardware):
    from .vector_launch import select_target_vector_launch

    return dsv4_mhc.has_ordinary_mhc_tilelang_launch(kernel, hardware, select_target_vector_launch)


def validate_mhc_tilelang_stage(shape, variant, attributes, launch):
    from .vector_launch import select_target_vector_launch

    dsv4_mhc.validate_mhc_tilelang_stage(
        shape, variant, attributes, launch, select_target_vector_launch, device_name="H200")


def select_mhc_source_recipe(shape, dtype, variant, attributes, hardware):
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("mHC source requires H200 HWSpec")
    return dsv4_mhc.select_mhc_source_recipe(shape, dtype, variant, attributes, hardware)
