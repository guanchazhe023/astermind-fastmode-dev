"""Check the serial worker boundary without importing a SysPrism source tree."""

import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from .preparation import prepared_price


class TestPreparation(unittest.TestCase):
    def setUp(self):
        self.owners = []
        self.active = None

        @contextmanager
        def scope(*, preparation):
            self.assertIsNone(self.active)
            self.owners.append(preparation)
            self.active = {}
            try:
                yield
            finally:
                self.active = None

        api = SimpleNamespace(PredictionPreparation=object, prediction_cache_scope=scope)
        modules = patch.dict(sys.modules, {"src.kernel.prediction_cache": api})
        modules.start()
        self.addCleanup(modules.stop)

    def quote(self, rows, seq):
        self.assertEqual(self.active, {})
        self.active["step"] = seq
        return {"device_ps": rows[0][2] + seq}

    def test_reuse_builders_only_within_worker(self):
        first = prepared_price(self.quote)
        other = prepared_price(self.quote)
        rows = [["decode", 1, 128, 0, 1]]
        for seq in range(3):
            result = first(rows, seq)
            self.assertEqual(result["device_ps"], 128 + seq)
            self.assertGreaterEqual(result["inside"], 0)
            self.assertIsNone(self.active)
        other(rows, 0)
        self.assertEqual(len(self.owners), 4)
        self.assertIs(self.owners[0], self.owners[1])
        self.assertIs(self.owners[0], self.owners[2])
        self.assertIsNot(self.owners[0], self.owners[3])

    def test_exception_closes_batch_scope(self):
        predict = prepared_price(self.quote)
        with self.assertRaises(IndexError):
            predict([], 0)
        self.assertIsNone(self.active)
        self.assertEqual(predict([["decode", 1, 10, 0, 1]], 1)["device_ps"], 11)
