"""The accelerators can be tested without importing either simulator tree."""

import hashlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from astermind.engine.compute import moe_reuse as moe


def reference(prefix, tokens):
    counts = [0] * 256
    for token in range(tokens):
        pool = list(range(256))
        counter = 0
        while len(pool) > 248:
            digest = hashlib.sha256(prefix + f"{token}:{counter}".encode()).digest()
            counter += 1
            value = int.from_bytes(digest[:8], "big")
            if value < (1 << 64) // len(pool) * len(pool):
                counts[pool.pop(value % len(pool))] += 1
    return tuple(counts)


class TestExpertReuse(unittest.TestCase):
    def test_uniform_counts(self):
        if moe.native_sampler() is None:
            self.skipTest("requires cc and OpenSSL development files")
        for width in (1, 128, 709, 8192):
            for step in (0, 27):
                prefix = f"midlayer:source:deployment:{step}:None:None:".encode()
                with self.subTest(tokens=width, step=step):
                    self.assertEqual(moe.uniform_counts(prefix, width), reference(prefix, width))

    def test_unavailable_sampler(self):
        with patch.object(moe, "native_sampler", return_value=None):
            self.assertIsNone(moe.uniform_counts(b"prefix:", 8192))

    def test_only_equal_expert_inputs_hit(self):
        for variant in moe.ExpertCache.variants:
            cache = moe.ExpertCache()
            evaluate = Mock(side_effect=lambda _: object())
            spec = dict(variant=variant, shape={"tokens": 3}, launch=(8,), attributes={"group": 128})
            initial = cache.predict(SimpleNamespace(**spec), evaluate)
            self.assertIs(cache.predict(SimpleNamespace(**spec), evaluate), initial)
            for change in (dict(launch=(4,)), dict(shape={"tokens": 4}), dict(attributes={"group": 64})):
                self.assertIsNot(cache.predict(SimpleNamespace(**(spec | change)), evaluate), initial)
            self.assertEqual((cache.hits, evaluate.call_count), (1, 4))
            self.assertIsNot(moe.ExpertCache().predict(SimpleNamespace(**spec), evaluate), initial)

    def test_bypass_and_bound(self):
        cache = moe.ExpertCache()
        evaluate = Mock()
        for variant in ("w1", "w2", "moe_align", "dsa_sparse_decode", "future_variant"):
            for _ in range(2):
                cache.predict(SimpleNamespace(variant=variant), evaluate)
        self.assertEqual(evaluate.call_count, 10)
        for width in (1, 2, 3, 4, 5, 1):
            cache.predict(SimpleNamespace(variant="moe_sum", width=width), evaluate)
        self.assertEqual(cache.hits, 0)
        self.assertEqual(len(cache.entries["moe_sum"]), 4)
