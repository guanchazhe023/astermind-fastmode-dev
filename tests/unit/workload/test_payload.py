"""Byte measurement, media service costs, queue overlap and canonical conversion."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from astermind.builder.bundle_replay import bundle_requests
from astermind.builder.config.onboard import OnboardProfile
from astermind.engine.clock import Time
from astermind.engine.onboard import OnboardQueues
from astermind.workload import contract as K, load_workload_bundle
from astermind.workload.convert_payload import convert
from astermind.workload.payload import ByteRates, Measurements, measure_payload
from .test_causal_contract import _row


class PayloadTests(TestCase):
    def test_measured_utf8_and_compressed_image(self):
        sizes = Measurements.model_validate(dict(
            text_input="中!", text_output="🙂", media=[dict(kind="image", tokens=16, size_bytes=506)]))
        data = measure_payload(_row(), {}, 8, ByteRates(), sizes)
        self.assertEqual((data.input_bytes, data.text_output_bytes), (510, 4))
        self.assertFalse(data.input_estimated or data.output_estimated)
        with self.assertRaisesRegex(ValueError, "onboard_processing.image"):
            OnboardProfile().compile(data, 20)
        profile = OnboardProfile(image=dict(fixed_ns=10, ns_per_byte=2, ns_per_token=3))
        work = profile.compile(data, 20)
        self.assertEqual(work.encode_media_ns, 1070)
        self.assertEqual(work.tokenize_ns, 30468 + 4 * 1849)

    def test_estimates_use_current_text_and_visible_output(self):
        info = dict(text_tokens=2, audio_tokens=[10], video_tokens=[8])
        with self.assertRaisesRegex(ValueError, "audio_bytes"):
            measure_payload(_row(), info, 3, ByteRates(), Measurements())
        rates = ByteRates(input_bytes_per_token=2.5, output_bytes_per_token=3.5,
                          audio_bytes_per_token=128, video_bytes_per_token=384)
        result = measure_payload(_row(), info, 3, rates, Measurements())
        self.assertEqual(result.input_bytes, 5 + 1280 + 3072)
        self.assertEqual(result.text_output_bytes, 11)
        self.assertTrue(result.input_estimated and result.output_estimated)
        self.assertTrue(all(m.estimated for m in result.media))

    def test_queues_are_cell_local(self):
        queues = OnboardQueues()
        for cell, stage, duration, finish in [
                ("a", "text", 90, 90), ("a", "media", 50, 50),
                ("b", "text", 35, 35), ("a", "text", 15, 105)]:
            self.assertEqual(queues.reserve(cell, stage, Time(0), duration), Time.from_ns(finish))

    def test_round_trip_and_tamper_detection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst, side = root / "src", root / "dst", root / "sizes.jsonl"
            src.mkdir()
            row = _row()
            manifest = dict(workload_id="test", schema_version=K.CAUSAL_BUNDLE_SCHEMA,
                            canonicalization=K.CANONICALIZATION, seed=1)
            (src / "session_requests.jsonl").write_bytes(K.canonical_json_bytes(row))
            (src / "regions.json").write_bytes(K.canonical_json_bytes([
                dict(region_id="region-0", region_name="R", lat_deg=0, lon_deg=0, demand_weight=1)]))
            (src / "gateways.json").write_bytes(K.canonical_json_bytes([
                dict(gateway_id="gateway-0", lat_deg=0, lon_deg=0, served_region_ids=["region-0"])]))
            (src / "timebin_demand.csv").write_bytes(K.canonical_timebin_csv_bytes([]))
            info = {"request_features": {row["request_id"]: {"visible_output_tokens": 3}}}
            (src / "workload_summary.json").write_bytes(K.canonical_json_bytes(info))
            manifest["bundle_sha256"] = K.bundle_hash("test", src)
            (src / K.MANIFEST_FILE).write_bytes(K.canonical_json_bytes(manifest))
            side.write_bytes(K.canonical_json_bytes(dict(request_id=row["request_id"], text_input="你好")))
            convert(src, dst, sizes=side, rates=dict(output_bytes_per_token=3))
            with self.assertRaises(FileExistsError):
                convert(src, dst)
            raw = load_workload_bundle(dst)
            request, = bundle_requests(raw)
            self.assertEqual((request.input_tokens, request.output_tokens), (120, 8))
            self.assertEqual((request.input_bytes, request.replay.output_bytes), (6, 9))
            self.assertNotIn("你好", json.dumps(raw.summary, ensure_ascii=False))
            self.assertIsNone(bundle_requests(src)[0].replay.onboard)
            raw.session_requests[0]["input_bytes"] += 1
            with self.assertRaisesRegex(ValueError, "disagree"):
                bundle_requests(raw)
            (dst / "workload_summary.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "bundle_sha256"):
                load_workload_bundle(dst)
