"""Lower a validated six-file bundle to native replay requests."""
import math
from pathlib import Path

from astermind.workload import PAYLOAD_FORMAT, Payload, load_workload_bundle
from .config.onboard import OnboardProfile
from .config.requests import Request, ReplayAccess
from .request_batch import seconds_ns


def distance_km(region, gateway):
    a, b = math.radians(region.lat_deg), math.radians(gateway.lat_deg)
    delta = math.radians(gateway.lon_deg - region.lon_deg)
    h = math.sin((b-a)/2)**2 + math.cos(a)*math.cos(b)*math.sin(delta/2)**2
    return 12742 * math.asin(math.sqrt(min(1, max(0, h))))


def bundle_requests(bundle, *, access_mode=None, gateway_by_region=None,
                    devices=None, speed_km_s=200000, onboard_processing=None):
    """Keep absolute and completion-relative triggers distinct from KV dependencies.

    Explicit gateway overrides win, then the gateway supplied by the row.
    A direct row switched to gateway mode uses the nearest configured gateway.
    devices maps logical ingress IDs to terminals in the physical scenario.
    """
    if isinstance(bundle, (str, Path)):
        bundle = load_workload_bundle(Path(bundle))
    if not math.isfinite(speed_km_s) or speed_km_s <= 0:
        raise ValueError("speed_km_s must be finite and positive")
    regions = {r.region_id: r for r in bundle.regions}
    gateways = {g.gateway_id: g for g in bundle.gateways}
    routes = {}
    rows = bundle.session_requests
    visible = getattr(bundle, "manifest", {}).get("visible_tail_tokens")
    # Per-call visible suffixes are in the hashed summary. Keep the original
    # exact request schema and support the older constant suffix as fallback.
    summary = getattr(bundle, "summary", None) or {}
    features = summary.get("request_features", {})
    profile = None
    if "payload_format" in summary:
        if summary["payload_format"] != PAYLOAD_FORMAT or summary.get("upload_scope") != "new_turn":
            raise ValueError("unsupported workload payload format or scope")
        profile = OnboardProfile.model_validate({} if onboard_processing is None else onboard_processing)
    elif onboard_processing is not None:
        raise ValueError("convert the legacy bundle with python -m astermind.workload.convert_payload first")
    contexts = {(r["session_id"], r["turn_index"]): r["request_id"]
                for r in rows if r["session_id"] is not None}
    result = []
    for r in rows:
        region = r["user_region_id"]
        mode = access_mode or r["access_mode"]
        gw = None
        if mode == "gateway_sgl":
            gw = (gateway_by_region or {}).get(region, r["gateway_id"])
        elif mode != "direct_user_sgl":
            raise ValueError(f"unknown access mode {mode}")
        key = (region, mode, gw)
        if key not in routes:
            delay = 0
            if mode == "gateway_sgl":
                if gw is None and gateways:
                    gw = min(gateways, key=lambda k: (distance_km(regions[region], gateways[k]), k))
                if gw not in gateways:
                    raise ValueError(f"unknown or missing gateway {gw} for {region}")
                delay = math.ceil(distance_km(regions[region], gateways[gw]) * 1e9 / speed_km_s)
            routes[key] = (gw or region, gw, delay)
        ingress, gateway, delay = routes[key]
        sid = r["session_id"]
        parent = contexts.get((sid, r["turn_index"] - 1)) if sid else None
        dep = r.get("depends_on_request_id") if r.get("arrival_time_mode") == "after_dependency_completion" else None
        info = features.get(r["request_id"], {})
        response = info.get("visible_output_tokens", visible)
        if "visible_output_tokens" in info and not 1 <= response <= r["output_tokens"]:
            raise ValueError(f"invalid visible token count for {r['request_id']}")
        work = None
        if profile is not None:
            if "payload" not in info:
                raise ValueError(f"missing payload for {r['request_id']}")
            work = profile.compile(Payload.model_validate(info["payload"]), r["new_user_tokens"])
        replay = ReplayAccess(onboard=work, user_region_id=region, gateway_id=gateway, ground_delay_ns=delay,
                              after_request=dep, gap_ns=seconds_ns(r["inter_turn_gap_s"]) if dep else 0,
                              history_limit=r["context_tokens_before_turn"], output_bytes=r["output_bytes"],
                              visible_tail_tokens=response)
        result.append(Request(id=r["request_id"], user_device=(devices or {}).get(ingress, ingress),
                              arrival_ns=0 if dep else seconds_ns(r["arrival_time_s"]), input_tokens=r["prompt_tokens"],
                              output_tokens=r["output_tokens"], input_bytes=r["input_bytes"],
                              session_id=sid, context_id=r["request_id"] if sid else None,
                              parent_context_id=parent, replay=replay))
    return tuple(result)
