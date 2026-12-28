"""Check Fast's retained aggregate against the full routed tile pipeline."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from astermind.common.bootstrap import activate

activate()
from src.kernel import memory_access_builder as builder
from src.kernel import memory_routed_moe as routed
from src.kernel.kernel_spec import KernelKind
from src.kernel.memory_access import Granularity


def inputs(dtype="mxfp4", tokens=1, experts=256, topk=6, block=8):
    name = "w4a16" if dtype == "int4" else "mxfp4"
    counts = (tokens,) * topk + (0,) * (experts - topk)
    hw = SimpleNamespace(hardware_id="nvidia_h200", kernel_memory_model="gpu_mshr",
                         num_compute_units=132, max_smem_per_block_bytes=232448)
    kernel = SimpleNamespace(
        kind=KernelKind.FUSED_MOE, variant="routed_experts", execution_support="supported",
        hardware_id=hw.hardware_id,
        shape=dict(tokens=tokens, experts=experts, topk=topk, hidden=4096, intermediate=1024),
        attributes=dict(routed_weight_dtype=dtype, expert_parallel_size=1, local_tokens_per_expert=counts),
        launch=SimpleNamespace(algorithm=f"vllm_marlin_moe_{name}_aggregate",
                               tiling=SimpleNamespace(tile_shape={"m": block})))
    return kernel, hw


class RoutedProjection(TestCase):
    def test_same_demand_for_small_regular_and_unbound_alignment(self):
        for args in (("int4", 3, 32, 2, 8), ("mxfp4", 1, 256, 6, 8),
                     ("mxfp4", 4096, 256, 8, 64), ("int4", 128, 1024, 4, 32)):
            with self.subTest(args=args):
                kernel, hw = inputs(*args)
                if args[1] == 4096:
                    kernel.attributes["local_tokens_per_expert"] = (128,) * 256
                binding = routed.standalone_routed_moe_bindings(kernel, call_id="a", binding_id="b")
                program = routed.build_routed_moe_source(
                    kernel, hw, binding, Granularity.KERNEL, program_id="test")
                full = routed.routed_moe_source_demands(
                    program, expected_kernel=kernel, expected_hardware=hw, expected_bindings=binding)
                with builder.routed_moe_projection_scope():
                    fast = builder.routed_moe_prediction_work(kernel, hw)
                self.assertEqual(fast, {key: full[key] for key in ("routing", "geometry", "routed_traffic")})

    def test_default_and_caller_bound_paths_keep_the_program(self):
        kernel, hw = inputs()
        with patch.object(builder, "fused_moe_memory_access_program", side_effect=RuntimeError("full")):
            with builder.routed_moe_projection_scope():
                with patch.object(builder, "_prediction_bindings", return_value=(object(), "bound")):
                    with self.assertRaisesRegex(RuntimeError, "full"):
                        builder.routed_moe_prediction_work(kernel, hw)
            with self.assertRaisesRegex(RuntimeError, "full"):
                builder.routed_moe_prediction_work(kernel, hw)

    def test_reject_unsupported_or_inconsistent_rows(self):
        for update in (dict(expert_parallel_size=2), dict(local_tokens_per_expert=(0,) * 256),
                       dict(local_tokens_per_expert=(-1, 7) + (0,) * 254)):
            kernel, hw = inputs()
            kernel.attributes.update(update)
            with self.assertRaises(ValueError):
                routed.implicit_routed_moe_demands(kernel, hw)
