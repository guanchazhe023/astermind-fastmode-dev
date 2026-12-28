"""Uniform routing in Fast uses the joint count law, scoped to a single plan."""
from collections import Counter
from dataclasses import replace
from itertools import combinations, product
from unittest import TestCase
from unittest.mock import patch

from astermind.common.bootstrap import activate

ROOT = activate()
from astermind.engine.compute.runtime import MidlayerCellConfig, _runtime_inputs
from src.serving.workload import runtime_inputs as routing
from src.serving.workload.model_config import load_model_config


def resolve(policy, layer=0, rank=0, tokens=256, experts=16, k=4):
    return policy.resolve(
        step_id="main:0", layer_index=layer, moe_layer_ordinal=layer,
        moe_invocation_id=f"main:0:layer-{layer}:moe", schedule_step_sha256="1"*64,
        tokens=tokens, num_experts=experts, topk=k, model_config_sha256="2"*64,
        pool_name="main", tensor_parallel_size=2, expert_parallel_size=1,
        expert_rank_group=(rank,), expert_placement_strategy="linear")


class GroupedCounts(TestCase):
    def test_all_configured_moe_shapes_and_default_detail(self):
        tested = 0
        cfg = MidlayerCellConfig(ROOT, compute_mode="fast_mode", scheduler_adapter="vllm_0_30",
                                 expert_routing_seed=42, max_batched_tokens=4096)
        for path in sorted((ROOT / "configs/model").glob("*.json")):
            model = load_model_config(path)
            if not model.num_experts:
                continue
            with self.subTest(path=path.name):
                fast = _runtime_inputs(cfg, model, fast_mode=True).expert_routing
                self.assertEqual(fast.algorithm, routing._GROUPED_ROUTING_ALGORITHM)
                hist = resolve(fast, tokens=4096, experts=model.num_experts,
                               k=model.num_experts_per_tok).tokens_per_expert
                self.assertEqual(len(hist), model.num_experts)
                self.assertEqual(sum(hist), 4096 * model.num_experts_per_tok)
                self.assertTrue(all(0 <= value <= 4096 for value in hist))
                tested += 1
        self.assertGreaterEqual(tested, 10)
        model = load_model_config(ROOT / "configs/model/deepseek-v3.json")
        detail = _runtime_inputs(replace(cfg, compute_mode="midlayer"), model).expert_routing
        wide = _runtime_inputs(replace(cfg, enable_expert_parallel=True, data_parallel_size=2),
                               model, fast_mode=True).expert_routing
        self.assertEqual(wide, detail)
        self.assertEqual(detail.algorithm, routing._SEEDED_ROUTING_ALGORITHM)

    def test_histograms_are_shared_without_sharing_layer_records(self):
        policy = routing.ExpertRoutingInput.seeded_assumption("test", 7, grouped_counts=True)
        with patch.object(routing, "_grouped_expert_counts", wraps=routing._grouped_expert_counts) as fn:
            with routing.expert_count_scope():
                a = resolve(policy)
                b = resolve(policy, layer=1)
                self.assertEqual(a.tokens_per_expert, b.tokens_per_expert)
                self.assertNotEqual(a.routing_provenance["record_sha256"],
                                    b.routing_provenance["record_sha256"])
                self.assertEqual(fn.call_count, 1)
                resolve(policy, rank=2)
                resolve(replace(policy, root_seed=8))
                resolve(policy, tokens=257)
                self.assertEqual(fn.call_count, 4)
            self.assertEqual(resolve(policy).tokens_per_expert, a.tokens_per_expert)
            self.assertEqual(fn.call_count, 5)

    def test_short_decode_and_nonuniform_inputs(self):
        plain = routing.ExpertRoutingInput.seeded_assumption("test", 3)
        fast = routing.ExpertRoutingInput.seeded_assumption("test", 3, grouped_counts=True)
        self.assertEqual(resolve(plain, tokens=1).tokens_per_expert,
                         resolve(fast, tokens=1).tokens_per_expert)
        with self.assertRaises(ValueError):
            replace(fast, distribution=routing._SKEW_ROUTING_DISTRIBUTION,
                    hot_expert_count=1, hot_expert_weight=3)

    def test_joint_frequencies_against_enumerated_token_routes(self):
        # All 36 equiprobable pairs, including identical and disjoint sets.
        choices = tuple(combinations(range(4), 2))
        expected = Counter(tuple(int(i in a) + int(i in b) for i in range(4))
                           for a, b in product(choices, repeat=2))
        draws = 18000
        observed = Counter(routing._grouped_expert_counts(2, 4, 2, "policy", str(seed))
                           for seed in range(draws))
        self.assertEqual(observed.keys(), expected.keys())
        for counts, weight in expected.items():
            p = weight / 36
            self.assertLess(abs(observed[counts] - draws*p), 6*(draws*p*(1-p))**0.5)
        self.assertEqual(routing._grouped_expert_counts(9, 4, 4, "a", "b"), (9,)*4)
        self.assertEqual(sum(routing._grouped_expert_counts(9, 4, 3, "a", "b")), 27)
