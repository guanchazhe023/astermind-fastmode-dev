import json
import tempfile
import unittest
from pathlib import Path

from .fleet import expand


class Sessions(unittest.TestCase):
    def test_distinct_roots_keep_original_placement(self):
        items = [
            ["a", "s", 0, 1, "gw", 4, 1, 3, 0, None],
            ["b", "s", 1, 2, "gw", 4, 1, 3, 0, None],
            ["c", "s", 2, 3, "gw", 32, 8, 3, 4, "b"],
        ]
        base = json.loads(Path(__file__).with_name("base.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.json"
            p.write_text(json.dumps({"trace": items, "anchor": 1, "warm": 0}))
            a, b, c = expand(base, p, 2)["requests"]
        self.assertEqual(a["cell"], b["cell"])
        self.assertNotEqual(a["session_id"], b["session_id"])
        self.assertEqual(c["session_id"], b["session_id"])
        self.assertEqual(c["parent_context_id"], "b")
        self.assertEqual(c["arrival_ns"], 2000000000)
