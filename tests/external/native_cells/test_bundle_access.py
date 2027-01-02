"""Native bundle replay on identical radio paths to isolate terrestrial delay."""
import math
from types import SimpleNamespace as NS
from unittest import TestCase

from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from .test_gateway_sync import scene


def workload(multi):
    row = dict(request_id="r0", user_region_id="r", gateway_id=None,
               access_mode="direct_user_sgl", ingress_id="r", arrival_time_s=.1,
               prompt_tokens=16, output_tokens=2, input_bytes=64, output_bytes=8,
               session_id="s" if multi else None, turn_index=0,
               context_tokens_before_turn=0, arrival_time_mode="absolute")
    rows = [row]
    if multi:
        rows.append(dict(row, request_id="r1", turn_index=1, arrival_time_s=99,
                         arrival_time_mode="after_dependency_completion",
                         depends_on_request_id="r0", inter_turn_gap_s=.015,
                         prompt_tokens=21, context_tokens_before_turn=18))
    return NS(regions=[NS(region_id="r", lat_deg=0, lon_deg=0)],
              gateways=[NS(gateway_id="far", lat_deg=0, lon_deg=20),
                        NS(gateway_id="g", lat_deg=0, lon_deg=9)], session_requests=rows)


class BundleAccessTests(TestCase):
    def simulate(self, multi, cache=False, visible=None, colocated=False, **options):
        data = scene("two_cells", "request" if multi else "batch",
                     "fast_mode" if multi else "detail_mode")
        for cell in data["cells"]:
            cell["prefix_caching"] = cache
        data.pop("gateway_sync")
        data.pop("requests")
        bundle = workload(multi)
        if colocated:
            bundle.gateways[1].lon_deg = 0
        if visible:
            bundle.manifest = dict(visible_tail_tokens=visible)
        data.update(cell_selection="least_loaded", workload_bundle=dict(
            bundle=bundle, devices={"r": "user", "g": "user", "far": "user"}, **options))
        with Simulation(SimulationConfig.model_validate(data)) as engine:
            result = engine.run()
        self.assertEqual(result["status"], "completed", result["requests"])
        for decision in result["decisions"]:
            req = result["requests"][decision["request"]]
            self.assertEqual(decision["time_ns"], req["ingress_arrival_ns"])
            self.assertEqual(req["access_mode"], "gateway_sgl")
            self.assertEqual(req["ingress_id"], req["gateway_id"])
            self.assertIsNotNone(req["gateway_id"])
        return result["requests"]

    def test_detail_round_trip(self):
        local = self.simulate(False, colocated=True)["r0"]
        via = self.simulate(False)["r0"]
        self.assertEqual(local["ground_delay_ns"], 0)
        self.assertEqual(local["gateway_id"], "g")
        self.assertEqual(via["ingress_id"], "g")
        delay = math.ceil(6371 * math.radians(9) / 200000 * 1e9)
        self.assertEqual(via["ingress_arrival_ns"], 100_000_000 + delay)
        for key in ("first_token_received_ns", "completed_ns"):
            self.assertEqual(via[key] - local[key], 2 * delay)
        self.assertEqual(via["metrics"]["e2e_ns"] - local["metrics"]["e2e_ns"], 2 * delay)

    def test_per_call_visibility(self):
        from astermind.builder.bundle_replay import bundle_requests
        bundle = workload(True)
        bundle.summary = {"request_features": {"r0": {"visible_output_tokens": 1}}}
        first, second = bundle_requests(bundle, access_mode="gateway_sgl")
        self.assertEqual((first.output_tokens, first.response_tokens), (2, 1))
        self.assertEqual((second.output_tokens, second.response_tokens), (2, 2))
        bundle.summary["request_features"]["r0"]["visible_output_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "invalid visible token count"):
            bundle_requests(bundle, access_mode="gateway_sgl")

    def test_visible_suffix(self):
        row = self.simulate(False, visible=1)["r0"]
        self.assertEqual(row["received_tokens"], 1)
        self.assertEqual(row["first_token_received_ns"], row["completed_ns"])

    def test_fast_causal_replay_with_cache(self):
        rows = self.simulate(True, cache=True)
        self.assertEqual(rows["r1"]["arrival_ns"], rows["r0"]["completed_ns"] + 15_000_000)
        self.assertEqual(rows["r1"]["gateway_id"], "g")
        self.assertGreater(rows["r1"]["ingress_arrival_ns"], rows["r1"]["arrival_ns"])

    def test_public_config_rejects_bypassing_gateway(self):
        with self.assertRaisesRegex(ValueError, "gateway_sgl only"):
            SimulationConfig.model_validate(dict(workload_bundle=dict(
                bundle=workload(False), access_mode="direct_user_sgl")))

    def test_fast_causal_replay(self):
        rows = self.simulate(True, access_mode="gateway_sgl", gateway_by_region={"r": "far"})
        child = rows["r1"]
        self.assertEqual(child["gateway_id"], "far")
        self.assertEqual(child["arrival_ns"], rows["r0"]["completed_ns"] + 15_000_000)
        self.assertEqual(child["ingress_arrival_ns"], child["arrival_ns"] + child["ground_delay_ns"])
        self.assertEqual(child["metrics"]["e2e_ns"], child["completed_ns"] - child["arrival_ns"])
