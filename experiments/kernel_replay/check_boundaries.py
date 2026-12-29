"""Boundary tests, run from the checked dev root with this directory on sys.path."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from catalog import canonical, contract, load
from check_transfer import audit
from ep_decode import signature
import expert_profiles
from layout import Layout
from packed_step import key
from traffic import compact, tp_waves


def fake(tp=8, pp=2):
    d = SimpleNamespace(
        tp=tp,
        pp=pp,
        original=[39, 39],
        geometry={"block_size": 16, "block_count": 64000},
        stages=[2, 1],
        compact=True,
        project=True,
    )
    return SimpleNamespace(device=d, mode="kernel", by_width={}, packed={})


class Guards(unittest.TestCase):
    def test_catalog_identity_and_corruption(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "table")
            engine = fake()
            body = dict(contract=contract(engine.device), entries=[])
            body["sha256"] = sha256(canonical(body)).hexdigest()
            path.write_bytes(canonical(body))
            self.assertEqual(load(path, engine)["widths"], [])
            for other in (fake(pp=4), fake(tp=4), fake(tp=16)):
                with self.assertRaises(ValueError):
                    load(path, other)
            engine.device.geometry["block_count"] += 1
            with self.assertRaises(ValueError):
                load(path, engine)
            body["entries"].append({"width": 1})
            path.write_bytes(canonical(body))
            with self.assertRaises(ValueError):
                load(path, fake())

    def test_reject_prompt_catalog(self):
        with TemporaryDirectory() as tmp:
            engine = fake()
            path = Path(tmp, "table")
            for field in ("fixed", "chunks"):
                body = dict(contract=contract(engine.device), entries=[], **{field: []})
                body["sha256"] = sha256(canonical(body)).hexdigest()
                path.write_bytes(canonical(body))
                with self.assertRaisesRegex(ValueError, "only Decode"):
                    load(path, engine)

    def test_expert_catalog_binding(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "classes")
            engine = fake()
            engine.by_width[8] = SimpleNamespace(experts={})
            body = dict(identity=expert_profiles.identity("a"), classes={"8": [[False, 48, 0.001]]})
            body["sha256"] = sha256(canonical(body)).hexdigest()
            path.write_bytes(canonical(body))
            with self.assertRaises(ValueError):
                expert_profiles.load(path, engine, "b")
            self.assertEqual(expert_profiles.load(path, engine, "a")["count"], 1)
            with self.assertRaises(ValueError):
                expert_profiles.load(path, engine, "a")

    def test_single_local_limits(self):
        from single import Single

        c = Single(1e-6, 3e-6, [2e-6, 4e-6], 9, 16, 9)
        self.assertEqual(c.one([["decode", 1, 1, 0, 1]], 7)["device_ps"], 6000000)
        self.assertEqual(c.one([["decode", 1, 2, 0, 1]], 8)["device_ps"], 8000000)
        for row in [
            ["decode", 1, 3, 0, 1],
            ["decode", 1, 1, 1, 1],
            ["prefill", 1, 1, 0, 1],
            ["decode", 1, 1, 0, 0],
            ["decode", 1, 0, 0, 1],
        ]:
            self.assertIsNone(c.one([row], 1))
        self.assertIsNone(c.vector([1, 1], 1, 1, None, 0))
        self.assertIsNone(c.vector([1], 1, 3, None, 0))
        self.assertEqual(len(c.vector([1], 1, 2, 6000010, 10)), 1)
        self.assertEqual(c.vector([1], 1, 2, 6000009, 10), [])

    def test_length_table_domain(self):
        from length_prices import binding, restore

        d = fake()
        raw = SimpleNamespace(evaluate=lambda kv: kv[0] * 1.5)
        r = d.by_width[1] = SimpleNamespace(width=1, program=raw)
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "lut")
            doc = dict(binding=binding("test"), prices=[0.001, 0.002])
            doc["sha256"] = sha256(canonical(doc)).hexdigest()
            path.write_bytes(canonical(doc))
            with self.assertRaises(ValueError):
                restore(path, d, "other")
            restore(path, d, "test")
            self.assertEqual([r.program.evaluate((n,)) for n in (2, 3, 4)], [0.001, 0.002, 6.0])
            self.assertEqual((r.program.hits, r.program.misses), (2, 1))
            with self.assertRaises(ValueError):
                restore(path, d, "test")

    def test_shape_not_token_sum(self):
        a = [["decode", 1, 3, 0, 1], ["prefill", 8191, 0, 0, 0]]
        self.assertEqual(key(a), 2)
        self.assertFalse(key(a[::-1]))
        for q, lg in ((8190, 0), (8191, 1), (4095, 0)):
            self.assertFalse(key(a[:1] + [["prefill", q, 0, 0, lg]]))

    def test_pm_template_keys(self):
        from shape_projection import shape_key, synthetic

        d = ["decode", 1, 50, 0, 1]
        p = ["prefill", 45, 99, 0, 1]
        self.assertIsNone(shape_key([d]))
        self.assertEqual(shape_key([d] * 15 + [p, p]), (17, False, "padded"))
        self.assertIsNone(shape_key([d] * 64 + [p]))
        self.assertIsNone(shape_key([["prefill", 8193, 0, 0, 1]]))
        from shape_cases import cases
        keys = [shape_key(r) for r in cases()]
        self.assertEqual(len(keys), 298)
        self.assertEqual(len(set(keys)), 298)
        self.assertNotIn(None, keys)
        self.assertIsNone(shape_key([p, d]))
        self.assertIsNone(shape_key([["prefill", 1, 0, 0, 1]]))
        self.assertIsNone(shape_key([["prefill", 8192, 0, 0, 0]]))
        self.assertEqual(shape_key([d, p, p]), (3, False, "padded"))
        self.assertEqual(shape_key([p, p]), (2, True, "padded"))
        for width in range(1, 65):
            for pure in ((True,) if width == 1 else (True, False)):
                for group in ("aligned", "padded", "short"):
                    if group == "short" and width > (15 if pure else 30):
                        continue
                    tag = (width, pure, group)
                    self.assertEqual(shape_key(synthetic(*tag)), tag)

    def test_dp_shape_includes_idle_shards(self):
        layout = Layout(4, 1, 2, 8)
        x = [["decode", 1, 15, 0, 1], ["decode", 1, 30, 0, 1]]
        self.assertEqual(signature(layout, x), ((16, 31), ()))
        x[1][3] = 1
        self.assertEqual(signature(layout, x), ((16,), (31,)))
        x.append(["prefill", 3, 0, 1, 1])
        self.assertIsNone(signature(layout, x))

    def test_wrong_deployments(self):
        for values in ((32, 1), (8, 22), (4, 1, 2, 4)):
            with self.assertRaises(ValueError):
                Layout(*values)
        for row in (
            ["decode", 2, 3, 0, 1],
            ["decode", 1, 3, 1, 1],
            ["prefill", 8193, 0, 0, 1],
            ["decode", 1, 262144, 0, 1],
            ["decode", 1, 15, 0, 0],
            ["decode", 1.0, 15, 0, 1],
        ):
            with self.assertRaises(ValueError):
                Layout().check_rows([row])

    def test_repeated_pp_operations_and_order(self):
        for pp in (1, 2, 4, 8, 21):
            waves = tp_waves(Layout(8, pp), [["decode", 1, 7, 0, 1]])
            counts = Counter(i[0] for w in waves for i in w)
            self.assertEqual(counts["send_recv"], 16 * (pp - 1))
            self.assertEqual(counts["all_reduce"], 157)
            items, order = compact(waves)
            self.assertEqual([items[k] for k in order], waves)

    def test_counter_alone_is_insufficient(self):
        a = ("all_reduce", (0, 1), 20, "per_rank_input", "sum", ())
        b = ("all_reduce", (0, 1), 10, "per_rank_input", "sum", ())
        calls = []
        intervals = []
        for i, item in enumerate([a, b]):
            fields = ("operation", "participants", "bytes", "bytes_semantics", "reduction", "partition_bytes")
            transfer = SimpleNamespace(**dict(zip(fields, item, strict=True)))
            calls.append(SimpleNamespace(call_id=i, kernel_spec=SimpleNamespace(transfer=transfer)))
            intervals.append(SimpleNamespace(call_id=i, start_time_s=float(i)))
        z = SimpleNamespace(
            physical_kernel_plan=SimpleNamespace(calls=calls),
            execution_timeline=SimpleNamespace(intervals=intervals),
        )
        audit(z, [(a,), (b,)])
        with self.assertRaises(ValueError):
            audit(z, [(b,), (a,)])


if __name__ == "__main__":
    unittest.main()
