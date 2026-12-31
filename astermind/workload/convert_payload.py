"""Convert a six-file bundle to application bytes without copying user content."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .contract import MANIFEST_FILE, bundle_hash, canonical_json_bytes, validate_manifest_and_files
from .payload import FORMAT, ByteRates, Measurements, measure_payload


def read_sizes(path):
    sizes = {}
    if path:
        with Path(path).open("rb") as stream:
            for line in stream:
                item = json.loads(line)
                rid = item.pop("request_id")
                if rid in sizes:
                    raise ValueError(f"duplicate measurement for {rid}")
                sizes[rid] = Measurements.model_validate(item)
    return sizes


def convert(source, destination, *, sizes=None, rates=None):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((source / MANIFEST_FILE).read_bytes())
    files = validate_manifest_and_files(source, manifest)
    summary = json.loads(files["summary"].read_bytes())
    if "payload_format" in summary:
        raise ValueError("use the original bundle as the source")
    rates = ByteRates.model_validate(rates or {})
    measured = read_sizes(sizes)
    missing = Measurements()
    features = summary.setdefault("request_features", {})
    summary.update(payload_format=FORMAT, byte_rates=rates.model_dump(), upload_scope="new_turn")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)
        for key in ("regions", "gateways", "timebin_demand"):
            copyfile(files[key], root / files[key].name)
        total_up = total_down = count = 0
        with files["session_requests"].open("rb") as src, (root / files["session_requests"].name).open("wb") as dst:
            for raw in src:
                if not raw.strip():
                    continue
                row = json.loads(raw)
                rid = row["request_id"]
                info = features.setdefault(rid, {})
                visible = info.get("visible_output_tokens", manifest.get("visible_tail_tokens") or row["output_tokens"])
                payload = measure_payload(row, info, visible, rates, measured.pop(rid, missing))
                info["payload"] = payload.model_dump()
                if payload.media:
                    info["media_bytes"] = sum(m.size_bytes for m in payload.media)
                row.update(input_bytes=payload.input_bytes, output_bytes=payload.text_output_bytes)
                total_up += row["input_bytes"]
                total_down += row["output_bytes"]
                count += 1
                dst.write(canonical_json_bytes(row))
        if measured:
            raise ValueError("measurement refers to a request outside this bundle")
        summary.update(upload_bytes=total_up, download_bytes=total_down)
        (root / files["summary"].name).write_bytes(canonical_json_bytes(summary))
        manifest["payload_source_sha256"] = manifest["bundle_sha256"]
        manifest.pop("media_bytes_per_token", None)
        manifest["bundle_sha256"] = bundle_hash(manifest["workload_id"], root)
        (root / MANIFEST_FILE).write_bytes(canonical_json_bytes(manifest))
        validate_manifest_and_files(root, manifest)
        root.rename(destination)
    return dict(requests=count, upload_bytes=total_up, download_bytes=total_down)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sizes", type=Path, help="JSONL keyed by request_id")
    for name in ByteRates.model_fields:
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=argparse.SUPPRESS)
    args = vars(parser.parse_args())
    print(convert(args.pop("source"), args.pop("destination"), sizes=args.pop("sizes"), rates=args))
