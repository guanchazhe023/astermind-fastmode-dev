"""Exercise both native scheduler timelines with measured application bytes."""
from unittest import TestCase
from unittest.mock import patch

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from astermind.workload import PAYLOAD_FORMAT
from .test_bundle_access import workload
from .test_gateway_sync import scene


class OnboardReplayTests(TestCase):
    def run_case(self, fast):
        data = scene("two_cells", "request" if fast else "batch", "fast_mode" if fast else "detail_mode")
        data.pop("gateway_sync")
        data.pop("requests")
        bundle = workload(fast)
        bundle.summary = dict(payload_format=PAYLOAD_FORMAT, upload_scope="new_turn", request_features={})
        for i, row in enumerate(bundle.session_requests):
            new = row["prompt_tokens"] - row["context_tokens_before_turn"]
            payload = dict(text_input_bytes=9, text_output_bytes=7, input_estimated=False,
                           output_estimated=False, media=[] if i else [dict(kind="image", size_bytes=50001, tokens=12)])
            row.update(input_bytes=9 if i else 50010, new_user_tokens=new, output_bytes=7)
            bundle.summary["request_features"][row["request_id"]] = dict(payload=payload)
        if fast:
            # First token is hidden. The second must be delivered before the third.
            bundle.session_requests[0]["output_tokens"] = 3
            bundle.summary["request_features"]["r0"]["visible_output_tokens"] = 2
        profile = dict(tokenize_fixed_ns=1000, tokenize_ns_per_token=500,
                       image=dict(fixed_ns=10000, ns_per_token=2000), detokenize_ns_per_token=1000)
        data.update(cell_selection="least_loaded", output_delivery="first_then_rest" if fast else "by_batch",
                    workload_bundle=dict(bundle=bundle, devices={"g": "user"}, onboard_processing=profile))
        with Simulation(SimulationConfig.model_validate(data)) as engine:
            with patch.object(engine, "_submit", wraps=engine._submit) as submit:
                result = engine.run()
        self.assertEqual(result["status"], "completed", result["requests"])
        row = result["requests"]["r0"]
        sent = [(c.args[3], c.args[2]) for c in submit.call_args_list if c.args[4] == "r0"]
        self.assertEqual(sent[0], ("request_input", 50010))
        self.assertEqual(sum(n for op, n in sent if op == "request_output"), 7)
        self.assertEqual(row["input_ready_ns"] - row["upload_complete_ns"], 34000)
        self.assertEqual(row["tokenize_ns"], 3000)
        self.assertEqual(row["detokenize_ns"], 2000)
        self.assertEqual(row["received_tokens"], 2)
        self.assertLess(row["first_token_received_ns"], row["last_token_received_ns"])
        self.assertGreaterEqual(row["last_detokenized_ns"], row["compute_complete_ns"] + 1000)
        self.assertGreaterEqual(row["completed_ns"], row["last_detokenized_ns"])
        if fast:
            second = result["requests"]["r1"]
            self.assertEqual(second["arrival_ns"], row["completed_ns"] + 15_000_000)
            self.assertEqual(second["tokenize_ns"], 2500)
            self.assertEqual(second["upload_bytes"], 9)

    def test_detail_media_by_batch(self):
        self.run_case(False)

    def test_fast_hidden_then_visible_and_next_turn(self):
        self.run_case(True)
