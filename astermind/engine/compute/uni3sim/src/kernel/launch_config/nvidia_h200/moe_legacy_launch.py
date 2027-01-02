"""vLLM 0.11 expert dispatch for H200. Post-routing tiles are device-specific."""

from functools import partial

from astermind.engine.compute.uni3sim.src.kernel.launch_config import moe_legacy_sm90 as sm90


_DEVICE = "nvidia_h200"
legacy_moe_config = partial(sm90.legacy_moe_config, _DEVICE)
select_legacy_moe_recipe = partial(sm90.select_legacy_moe_recipe, _DEVICE)
select_legacy_chunked_moe_recipe = partial(sm90.select_legacy_chunked_moe_recipe, _DEVICE)
legacy_expert_map_elements = partial(sm90.legacy_expert_map_elements, _DEVICE)
select_legacy_moe_launch = partial(sm90.select_legacy_moe_launch, _DEVICE)
select_legacy_moe_aux_launch = partial(sm90.select_legacy_moe_aux_launch, _DEVICE)
select_legacy_moe_reduce = partial(sm90.select_legacy_moe_reduce, _DEVICE)
