"""NVIDIA A800 GEMM launch selection from exact cuBLASLt facts."""

from dataclasses import replace
from functools import lru_cache
from itertools import chain, product
import hashlib
import json
import math
import re
from typing import Mapping, NamedTuple, Optional, Sequence

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import GpuCtaRasterProgram
from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_workload import (
    GEMM_WORKLOAD_KEY_FIELDS,
    LAUNCH_DOMAIN_MODELS,
    SERVING_SCHEDULER_CONTRACT,
    analytical_cublas_tiling,
    cublaslt_main_block_threads,
    gemm_launch_selection_key,
    parse_cublaslt_stages,
    validate_gemm_workload_key,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_launch_selection import (
    GemmLaunchSelection,
    ALGORITHM_FIELDS,
    ARTIFACT_MANIFEST_FIELDS,
    ALGORITHM_INTEGER_FIELDS,
    COVERAGE_SCOPE_FIELDS,
    CROSS_HARDWARE_FIELDS,
    DEVICE_EXECUTION_FIELDS,
    HARDWARE_DOMAIN_FIELDS,
    LIMITATION_FIELDS,
    MODEL_DOMAIN_FIELDS,
    OPERATION_FIELDS,
    POSITION_DOMAIN_FIELDS,
    load_gemm_launch_selection,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import (
    ceil_div, launch_strategy, require_dtype, require_exact_fields as _exact_fields,
    require_mapping as _mapping, require_sequence as _sequence,
    require_sha256 as _require_sha256, require_shape,
    require_variant,
)
from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
    SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
)
from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import EVALUATED_HARDWARE_IDS


_EXPECTED_SEMANTIC_KEY_COUNT = 140544
# The launch-selection CSV carries the ShareGPT semantic domain plus the
# physical keys of the canonical A800 kernel dataset's own GEMM launches.
_EXPECTED_LAUNCH_ROW_COUNT = 140765
_EXPECTED_PHYSICAL_OPERATION_COUNT = 140544
_EXPECTED_SOURCE_CONFIG_SHA256 = (
    "884f01a3efdd980c9730c3a033b89f61968b025bc3b9c37f356312abdcb6072a")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
_CANONICAL_FIELDS = {
    "schema_version", "artifact_type", "hardware_id", "software_revision",
    "cublaslt_version", "source", "generated_by", "candidate_sha256",
    "capture_baseline_commit", "runner_sha256", "query_source_sha256",
    "workload_manifest_sha256", "workload_manifest",
    "workload_key_fields", "selector_contract", "duration_consumed",
    "matmul_executed", "production_kernel_submitted", "max_workspace_bytes",
    "semantic_key_count", "physical_operation_count", "workloads",
    "operations",
}
_PROJECTION_FIELDS = {
    "execution_variant", "logical_tile_m", "logical_tile_n", "tile_k",
    "pipeline_depth", "split_k", "reduction_scheme", "workspace_bytes",
}
_SELECTION_REASON = "cublaslt_rank_0_under_captured_preference"
_GEMV_KERNEL_PREFIX = "_ZN8internal5gemvx6kernelI"
_HARDWARE_IDS = EVALUATED_HARDWARE_IDS


# The thread table and analytical tiler are shared with the projecting
# hardware packages (src/kernel/launch_config/gemm_workload.py).
_cublaslt_main_block_threads = cublaslt_main_block_threads




class _ObservedKernelLaunch(NamedTuple):
    algorithm: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_memory_bytes: int


def _integer(value: object, context: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be an integer")
    if (positive and value <= 0) or (not positive and value < 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{context} must be {qualifier}")
    return value


def _nonempty_string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _canonical_sequence_sha256(values: Sequence[str]) -> str:
    payload = json.dumps(
        list(values), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_root_provenance(raw: Mapping[str, object]) -> None:
    _nonempty_string(raw["source"], "NVIDIA A800 GEMM source")
    if raw["generated_by"] != (
            "scripts/launch_data/nvidia_a800_launch_generator.py"):
        raise ValueError("NVIDIA A800 GEMM generator identity differs")
    for field in (
            "candidate_sha256", "runner_sha256", "query_source_sha256",
            "workload_manifest_sha256"):
        value = raw[field]
        if (not isinstance(value, str)
                or _SHA256_PATTERN.fullmatch(value) is None):
            raise ValueError(f"NVIDIA A800 GEMM {field} is malformed")
    baseline = raw["capture_baseline_commit"]
    if (not isinstance(baseline, str)
            or _COMMIT_PATTERN.fullmatch(baseline) is None):
        raise ValueError(
            "NVIDIA A800 GEMM capture_baseline_commit is malformed")


def _validate_embedded_manifest(
        value: object, workload_keys: set[str], expected_sha256: object,
        ) -> None:
    manifest = _mapping(value, "workload_manifest")
    _exact_fields(manifest, ARTIFACT_MANIFEST_FIELDS, "workload_manifest")
    if (manifest["schema_version"] != 2
            or manifest["artifact_type"] != "gemm_workload_candidate"
            or manifest["source_config"] != (
                "configs/evaluation/experiments/gemm_launch_domain.json")
            or manifest["duration_consumed"] is not False
            or manifest["semantic_key_count"]
            != _EXPECTED_SEMANTIC_KEY_COUNT
            or manifest["physical_operation_count"]
            != _EXPECTED_PHYSICAL_OPERATION_COUNT):
        raise ValueError("NVIDIA A800 embedded workload manifest differs")
    if (_require_sha256(
            manifest["source_config_sha256"],
            "workload_manifest.source_config_sha256")
            != _EXPECTED_SOURCE_CONFIG_SHA256):
        raise ValueError("embedded source config hash differs")
    if tuple(_sequence(
            manifest["workload_key_fields"],
            "workload_manifest.workload_key_fields")) != (
                GEMM_WORKLOAD_KEY_FIELDS):
        raise ValueError("embedded workload manifest key fields differ")
    if tuple(_sequence(
            manifest["physical_operation_fields"],
            "workload_manifest.physical_operation_fields")) != (
                "m", "n", "k", "dtype", "has_bias"):
        raise ValueError("embedded physical operation fields differ")
    scheduler = _mapping(
        manifest["scheduler_contract"],
        "workload_manifest.scheduler_contract")
    _exact_fields(
        scheduler, set(SERVING_SCHEDULER_CONTRACT),
        "workload_manifest.scheduler_contract")
    if scheduler != SERVING_SCHEDULER_CONTRACT:
        raise ValueError("embedded scheduler contract differs")
    coverage = _mapping(
        manifest["coverage_scope"], "workload_manifest.coverage_scope")
    _exact_fields(
        coverage, COVERAGE_SCOPE_FIELDS,
        "workload_manifest.coverage_scope")
    if coverage["kind"] != "static_complete_legal_launch_selector_domain":
        raise ValueError("embedded coverage kind differs")
    for field in COVERAGE_SCOPE_FIELDS - {"kind"}:
        if not isinstance(coverage[field], bool):
            raise TypeError(
                f"workload_manifest.coverage_scope.{field} must be boolean")
    if any(coverage[field] is not False for field in (
            "request_trajectory_consumed", "scheduler_alignment_consumed",
            "operator_trace_consumed", "timing_consumed",
            "fused_moe_included",
            "serving_end_to_end_executability_claimed")):
        raise ValueError("embedded coverage evidence boundary differs")

    expected_models = set(LAUNCH_DOMAIN_MODELS)
    inventory = _mapping(
        manifest["dataset_model_inventory"],
        "workload_manifest.dataset_model_inventory")
    if set(inventory) != set(_HARDWARE_IDS):
        raise ValueError("embedded hardware inventory differs")
    for hardware_id in _HARDWARE_IDS:
        models = _sequence(
            inventory[hardware_id],
            f"workload_manifest.inventory.{hardware_id}")
        if (models != sorted(models) or set(models) != expected_models
                or len(models) != len(expected_models)):
            raise ValueError(
                f"embedded model inventory for {hardware_id} differs")

    model_domains = _sequence(
        manifest["model_domains"], "workload_manifest.model_domains")
    if len(model_domains) != len(expected_models):
        raise ValueError("embedded model domain count differs")
    seen_models = set()
    for index, value in enumerate(model_domains):
        context = f"workload_manifest.model_domains[{index}]"
        model = _mapping(value, context)
        _exact_fields(model, MODEL_DOMAIN_FIELDS, context)
        model_id = _nonempty_string(model["model_id"], f"{context}.model_id")
        if model_id not in expected_models or model_id in seen_models:
            raise ValueError("embedded model domain identity differs")
        seen_models.add(model_id)
        launch_model = LAUNCH_DOMAIN_MODELS[model_id]
        expected_type = launch_model.model_type
        if (model["model_type"] != expected_type
                or model["model_path"] != launch_model.model_path
                or _require_sha256(
                    model["model_config_sha256"],
                    f"{context}.model_config_sha256")
                != launch_model.model_config_sha256):
            raise ValueError("embedded model provenance differs")
        if (model["tensor_parallel_size"] != launch_model.tensor_parallel_size
                or model["expert_parallel_size"]
                != launch_model.expert_parallel_size):
            raise ValueError("embedded model parallelism differs")
        raw_positions = _sequence(
            model["positions"], f"{context}.positions")
        if expected_type == "qwen3_moe":
            expected_positions = ("qkv_proj", "o_proj", "router", "lm_head")
        elif expected_type in ("qwen3", "llama"):
            expected_positions = (
                "qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head")
        else:
            raise AssertionError(f"unhandled model type {expected_type!r}")
        position_names = []
        position_key_count = 0
        for position_index, value in enumerate(raw_positions):
            position_context = f"{context}.positions[{position_index}]"
            position = _mapping(value, position_context)
            _exact_fields(position, POSITION_DOMAIN_FIELDS, position_context)
            name = _nonempty_string(
                position["position"], f"{position_context}.position")
            position_names.append(name)
            if name == "lm_head":
                expected_m_max = 256
                expected_variant = "m1_gemv_else_gemm"
            elif name in expected_positions:
                expected_m_max = 8192
                expected_variant = "gemm"
            else:
                raise ValueError("embedded model position is unknown")
            if (position["m_min"] != 1
                    or position["m_max"] != expected_m_max
                    or position["semantic_key_count"] != expected_m_max
                    or position["dtype"] != "bf16"
                    or position["has_bias"] is not False
                    or position["variant_contract"] != expected_variant):
                raise ValueError("embedded model position contract differs")
            _integer(position["n"], f"{position_context}.n", positive=True)
            _integer(position["k"], f"{position_context}.k", positive=True)
            position_key_count += position["semantic_key_count"]
        if tuple(position_names) != expected_positions:
            raise ValueError("embedded model positions are invalid")
        semantic_key_count = _integer(
            model["semantic_key_count"], f"{context}.semantic_key_count",
            positive=True)
        physical_operation_count = _integer(
            model["physical_operation_count"],
            f"{context}.physical_operation_count", positive=True)
        if (semantic_key_count != position_key_count
                or physical_operation_count > semantic_key_count):
            raise ValueError("embedded model domain counts differ")
    if seen_models != expected_models:
        raise ValueError("embedded model domain set differs")

    limitations = _sequence(
        manifest["limitations"], "workload_manifest.limitations")
    for index, value in enumerate(limitations):
        context = f"workload_manifest.limitations[{index}]"
        limitation = _mapping(value, context)
        _exact_fields(limitation, LIMITATION_FIELDS, context)
        _nonempty_string(limitation["scope"], f"{context}.scope")
        _nonempty_string(limitation["reason"], f"{context}.reason")
        affected_hardware = _sequence(
            limitation["affected_hardware_ids"],
            f"{context}.affected_hardware_ids")
        affected_models = _sequence(
            limitation["affected_model_ids"],
            f"{context}.affected_model_ids")
        if (not affected_hardware
                or any(item not in _HARDWARE_IDS for item in affected_hardware)
                or len(set(affected_hardware)) != len(affected_hardware)
                or not affected_models
                or any(item not in expected_models for item in affected_models)
                or len(set(affected_models)) != len(affected_models)):
            raise ValueError("embedded limitation scope is invalid")
    manifest_keys = _sequence(
        manifest["workload_keys"], "workload_manifest.workload_keys")
    if (len(manifest_keys) != _EXPECTED_SEMANTIC_KEY_COUNT
            or manifest_keys != sorted(manifest_keys)
            or len(set(manifest_keys)) != len(manifest_keys)
            or set(manifest_keys) != workload_keys):
        raise ValueError("embedded workload manifest key set differs")
    for key in manifest_keys:
        validate_gemm_workload_key(key)
    domain_sha256 = _canonical_sequence_sha256(manifest_keys)
    domains = _mapping(
        manifest["hardware_domains"], "workload_manifest.hardware_domains")
    if set(domains) != set(_HARDWARE_IDS):
        raise ValueError("embedded hardware domains differ")
    for hardware_id in _HARDWARE_IDS:
        context = f"workload_manifest.hardware_domains.{hardware_id}"
        domain = _mapping(domains[hardware_id], context)
        _exact_fields(domain, HARDWARE_DOMAIN_FIELDS, context)
        if domain != {
                "status": "exact",
                "domain_sha256": domain_sha256,
                "semantic_key_count": _EXPECTED_SEMANTIC_KEY_COUNT,
                "physical_operation_count": _EXPECTED_PHYSICAL_OPERATION_COUNT,
        }:
            raise ValueError(f"embedded hardware domain {hardware_id} differs")
    cross_hardware = _mapping(
        manifest["cross_hardware"], "workload_manifest.cross_hardware")
    _exact_fields(
        cross_hardware, CROSS_HARDWARE_FIELDS,
        "workload_manifest.cross_hardware")
    if cross_hardware != {
            "status": "exact_equal",
            "hardware_ids": list(_HARDWARE_IDS),
            "domain_sha256": domain_sha256,
            "semantic_key_count": _EXPECTED_SEMANTIC_KEY_COUNT,
            "physical_operation_count": _EXPECTED_PHYSICAL_OPERATION_COUNT,
    }:
        raise ValueError("embedded cross-hardware contract differs")
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    if (_require_sha256(expected_sha256, "workload_manifest_sha256")
            != hashlib.sha256(manifest_bytes).hexdigest()):
        raise ValueError("embedded workload manifest hash differs")


def _validate_algorithm(
        value: object, expected_rank: int, max_workspace_bytes: int,
        context: str) -> Mapping[str, object]:
    algorithm = _mapping(value, context)
    _exact_fields(algorithm, ALGORITHM_FIELDS, context)
    for field in ALGORITHM_INTEGER_FIELDS:
        _integer(algorithm[field], f"{context}.{field}")
    if algorithm["rank"] != expected_rank:
        raise ValueError(f"{context}.rank is not contiguous")
    if algorithm["workspace_bytes"] > max_workspace_bytes:
        raise ValueError(f"{context} exceeds the workspace limit")
    for field in ("tile", "stages"):
        item = algorithm[field]
        if not isinstance(item, str) or not item:
            raise ValueError(f"{context}.{field} must be a non-empty string")
    waves_count = algorithm["waves_count"]
    if (isinstance(waves_count, bool)
            or not isinstance(waves_count, (int, float))
            or not math.isfinite(waves_count) or waves_count < 0):
        raise ValueError(f"{context}.waves_count must be finite and non-negative")
    return algorithm


def _validate_operation_identity(
        operation_key: str, operation: Mapping[str, object], context: str,
        ) -> None:
    _exact_fields(operation, OPERATION_FIELDS, context)
    m = _integer(operation["m"], f"{context}.m", positive=True)
    n = _integer(operation["n"], f"{context}.n", positive=True)
    k = _integer(operation["k"], f"{context}.k", positive=True)
    if operation["dtype"] not in ("bf16", "fp16"):
        raise ValueError(f"{context}.dtype is unsupported")
    if (operation["layout"] != "row_major"
            or operation["trans_a"] is not False
            or operation["trans_b"] is not True
            or not isinstance(operation["has_bias"], bool)):
        raise ValueError(f"{context} has unsupported matrix semantics")
    expected = json.dumps([
        m, n, k, operation["dtype"], operation["has_bias"],
    ], separators=(",", ":"))
    if operation_key != expected:
        raise ValueError(f"{context} does not match its operation key")


def _validate_observed_launch(
        value: object, context: str) -> _ObservedKernelLaunch | None:
    if value is None:
        return None
    launch = _mapping(value, context)
    _exact_fields(
        launch, {"api", "symbol", "grid", "block", "shared_memory_bytes"},
        context)
    if launch["api"] not in (
            "cuLaunchKernel", "cuLaunchKernel_ptsz",
            "cuLaunchKernelEx", "cuLaunchKernelEx_ptsz"):
        raise ValueError(f"{context}.api is unsupported")
    symbol = launch["symbol"]
    if (not isinstance(symbol, str) or not symbol
            or "midlayer_noop" in symbol):
        raise ValueError(f"{context}.symbol is invalid")
    dimensions = {}
    for field in ("grid", "block"):
        raw_dimensions = _sequence(launch[field], f"{context}.{field}")
        if len(raw_dimensions) != 3:
            raise ValueError(f"{context}.{field} must have three dimensions")
        dimensions[field] = tuple(
            _integer(item, f"{context}.{field}[{index}]", positive=True)
            for index, item in enumerate(raw_dimensions)
        )
    shared_memory = _integer(
        launch["shared_memory_bytes"], f"{context}.shared_memory_bytes")
    return _ObservedKernelLaunch(
        algorithm=symbol,
        grid=dimensions["grid"],
        block=dimensions["block"],
        shared_memory_bytes=shared_memory,
    )


def _selected_projection(
        operation: Mapping[str, object], selected: Mapping[str, object],
        main_launch: _ObservedKernelLaunch, context: str,
        ) -> tuple[str, int | None, int | None, int | None, int | None]:
    undefined_tile = (
        selected["tile"] == "undefined"
        and selected["stages"] == "undefined")
    is_gemv = main_launch.algorithm.startswith(_GEMV_KERNEL_PREFIX)
    if undefined_tile:
        if (selected["tile_id"] != 0
                or selected["logical_tile_m"] != 0
                or selected["logical_tile_n"] != 0
                or selected["stages_id"] != 0
                or operation["m"] != 1
                or selected["split_k"] != 1
                or selected["reduction_scheme"] != 0
                or not is_gemv):
            raise NotImplementedError(
                f"{context} has an unsupported undefined-tile rank-0 launch")
        return "gemv", None, None, None, None
    if "undefined" in (selected["tile"], selected["stages"]):
        raise ValueError(f"{context} rank-0 tile metadata is only partly defined")
    tile_k, pipeline_depth = parse_cublaslt_stages(selected["stages"])
    tile_m = selected["logical_tile_m"]
    tile_n = selected["logical_tile_n"]
    if tile_m <= 0 or tile_n <= 0:
        raise ValueError(f"{context} selected an incomplete heuristic")
    if is_gemv:
        raise ValueError(f"{context} GEMV symbol unexpectedly declares a tile")
    return "gemm", tile_m, tile_n, tile_k, pipeline_depth


def _validate_device_execution(
        value: object, expected_count: int, context: str) -> None:
    evidence = _mapping(value, context)
    _exact_fields(evidence, DEVICE_EXECUTION_FIELDS, context)
    if (evidence["evidence_kind"] != "cupti_activity_kernel"
            or evidence["evidence_version"] != 1
            or evidence["all_replacements_observed"] is not True):
        raise ValueError(f"{context} lacks affirmative CUPTI evidence")
    activity_count = _integer(
        evidence["activity_record_count"], f"{context}.activity_record_count")
    dropped_count = _integer(
        evidence["dropped_record_count"], f"{context}.dropped_record_count")
    symbols = _sequence(
        evidence["executed_symbols"], f"{context}.executed_symbols")
    if (dropped_count != 0 or activity_count != expected_count
            or len(symbols) != activity_count
            or any(symbol != "midlayer_noop" for symbol in symbols)):
        raise ValueError(f"{context} does not prove every no-op execution")


@lru_cache(maxsize=1)
def _tiling_lut() -> Mapping[tuple[object, ...], GemmLaunchSelection]:
    result = load_gemm_launch_selection(
        "nvidia_a800", software_revision="cuda_12.2")
    if len(result) != _EXPECTED_LAUNCH_ROW_COUNT:
        raise ValueError(
            "NVIDIA A800 GEMM launch selection must contain "
            f"{_EXPECTED_LAUNCH_ROW_COUNT} rows")
    return result


def select_gemm_launch(shape: Mapping[str, int], dtype: Optional[str],
                       variant: Optional[str], attributes: Mapping[str, object],
                       hardware) -> LaunchConfig:
    b, m, n, k = require_shape(shape, ("b", "m", "n", "k"))
    execution_variant = require_variant(variant, ("gemm", "gemv"), "GEMM")
    dtype_name = require_dtype(dtype, ("bf16", "fp16"))
    # Plain semantic GEMMs need no capture. An explicit injected request
    # remains an exact replay contract, including when the key is absent.
    policy = launch_strategy(attributes) if "launch_strategy" in attributes else "heuristic"
    m_total = b * m
    if policy == "heuristic":
        tile_m, tile_n, tile_k, depth = analytical_cublas_tiling(
            m_total, n, k, hardware=hardware if execution_variant == "gemm" else None)
        algorithm = f"cublas_analytical_{execution_variant}"
        split_k = 1
        partial_element_bytes = 0.0
        observed_main = None
        selected_execution_variant = execution_variant
        # The analytical tiler stands in for a launch nobody captured, so it
        # states no vendor raster map and the traffic model rasters the grid
        # directly.
        cta_raster = GpuCtaRasterProgram("none", 0, False, 1, dense_operand_dtype=dtype_name)
    elif policy == "observed":
        workload_key = gemm_launch_selection_key(
            shape, dtype_name, execution_variant, attributes)
        lut = _tiling_lut()
        if workload_key not in lut:
            raise NotImplementedError(
                "uncharacterized NVIDIA A800 GEMM launch key "
                f"{workload_key}. Use heuristic for an estimated launch.")
        injected = lut[workload_key]
        selected_execution_variant = injected.execution_variant
        tile_m = injected.tile_m
        tile_n = injected.tile_n
        tile_k = injected.tile_k
        depth = injected.pipeline_depth
        algorithm = f"cublaslt_injected_{injected.execution_variant}"
        split_k = injected.split_k
        reduction = injected.reduction
        if reduction in ("none", "in_place"):
            partial_element_bytes = 0.0
        elif reduction == "fp32_external":
            partial_element_bytes = 4.0
        elif reduction == "output_dtype_external":
            partial_element_bytes = 2.0
        else:
            raise AssertionError(
                f"unhandled cuBLASLt reduction contract {reduction!r}")
        raster = injected.cta_raster
        if raster is None:
            if injected.execution_variant != "gemv":
                raise ValueError(
                    "NVIDIA A800 GEMM launch selection lost its CTA raster "
                    "map")
            cta_raster = None
        else:
            cta_raster = GpuCtaRasterProgram(
                raster.convention, raster.log_group, raster.serpentine,
                raster.k_slices, dense_operand_dtype=dtype_name)
        observed_main = None
    else:
        raise ValueError(f"unhandled launch policy: {policy!r}")
    if selected_execution_variant == "gemv":
        grid = (m_total * n, 1, 1)
        block = (hardware.parallel_width, 1, 1)
        shared_memory_bytes = 0
    elif selected_execution_variant == "gemm":
        grid = (
            ceil_div(m_total, tile_m) * ceil_div(n, tile_n), 1, split_k)
        block = (_cublaslt_main_block_threads(tile_m, tile_n), 1, 1)
        shared_memory_bytes = 0
    else:
        raise AssertionError(
            f"unhandled injected execution variant {selected_execution_variant!r}")
    if tile_m is None or tile_n is None or tile_k is None:
        if (selected_execution_variant != "gemv"
                or any(value is not None for value in (
                    tile_m, tile_n, tile_k, depth))
                or split_k != 1):
            raise ValueError("NVIDIA A800 launch has incomplete tiling facts")
        tiling = None
    else:
        tiling = TilingSpec(
            tile_shape={"m": tile_m, "n": tile_n, "k": tile_k},
            pipeline_depth=depth,
            split_k=split_k,
        )
    return LaunchConfig(
        algorithm=algorithm,
        grid=grid,
        block=block,
        tiling=tiling,
        parameters={
            "compulsory_traffic": 0.0,
            "weight_tile_rows": 0.0,
            "mte2_tile_bytes": 0.0,
            "aiv_mixed": 0.0,
            "n_major_traffic": 0.0,
            "split_k_partial_bytes_per_element": partial_element_bytes,
            "split_k_partial_dram_bytes_per_element": 0.0,
        },
        execution_variant=selected_execution_variant,
        source_program=(
            cta_raster if selected_execution_variant == "gemm" else None),
    )


def select_target_gemm_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig:
    """Project target-model GEMM semantics onto the BF16 analytical tiler."""

    execution_variant = require_variant(
        variant, ("batched_gemm", "moe_router"), "A800 target GEMM")
    if execution_variant == "batched_gemm":
        require_dtype(dtype, ("bf16",))
    elif execution_variant == "moe_router":
        require_dtype(dtype, ("bf16", "fp32"))
        if attributes["weight_dtype"] != "bf16":
            raise ValueError("target-model MoE router requires BF16 weights")
    else:
        raise AssertionError(
            f"unhandled target GEMM variant: {execution_variant!r}")
    base = select_gemm_launch(
        shape, "bf16", "gemm", attributes, hardware)
    return replace(
        base,
        algorithm=f"{base.algorithm}:{execution_variant}",
        execution_variant=execution_variant,
    )


def select_gemm_reducer_launch(
        shape: Mapping[str, int], dtype: Optional[str],
        variant: Optional[str], attributes: Mapping[str, object],
        hardware) -> LaunchConfig | None:
    """Return the exact separate cuBLASLt split-K reducer, when present."""

    require_shape(shape, ("b", "m", "n", "k"))
    execution_variant = require_variant(variant, ("gemm", "gemv"), "GEMM")
    dtype_name = require_dtype(dtype, ("bf16", "fp16"))
    if launch_strategy(attributes) != "observed":
        return None
    workload_key = gemm_launch_selection_key(
        shape, dtype_name, execution_variant, attributes)
    lut = _tiling_lut()
    if workload_key not in lut:
        raise NotImplementedError(
            "uncharacterized NVIDIA A800 GEMM launch key "
            f"{workload_key}. Use heuristic for an estimated launch.")
    injected = lut[workload_key]
    if injected.reduction in ("none", "in_place"):
        return None
    if injected.reduction == "fp32_external":
        partial_element_bytes = 4.0
    elif injected.reduction == "output_dtype_external":
        partial_element_bytes = 2.0
    else:
        raise ValueError(
            "separate reducer requires compute-type or output-type partials")
    b, m, n, _ = require_shape(shape, ("b", "m", "n", "k"))
    element_count = b * m * n
    if injected.reduction == "output_dtype_external":
        grid = (ceil_div(n, 32), ceil_div(b * m, 16), 1)
        block = (32, 16, 1)
        source_parameters = (
            cublaslt_output_dtype_reducer_source_parameters(
                element_count=element_count,
                split_k=injected.split_k,
                grid=grid,
                block=block,
            ))
    elif injected.reduction == "fp32_external":
        grid = (ceil_div(element_count, 256), 1, 1)
        block = (256, 1, 1)
        source_parameters = {}
    else:
        raise AssertionError("validated cuBLASLt reduction kind disappeared")
    return LaunchConfig(
        algorithm="logical_gemm_aux:gemm_reduce",
        grid=grid,
        block=block,
        tiling=None,
        parameters={
            "split_k_partial_bytes_per_element": partial_element_bytes,
            "split_k_partial_dram_bytes_per_element": 0.0,
            **source_parameters,
        },
        execution_variant="gemm_reduce",
    )


def cublaslt_output_dtype_reducer_source_parameters(
        *, element_count: int, split_k: int,
        grid: tuple[int, int, int], block: tuple[int, int, int],
        ) -> dict[str, float]:
    """Derive the fixed SM80 output-dtype split-K reducer program.

    The cuBLASLt ``splitKreduce_kernel<32, 16, ..., __half, __half, ...>``
    binary launches sixteen physical warps per CTA.  Each active warp reduces
    one 32-element output segment per row iteration, using two 32-byte L2
    sectors per FP16 partial.  Static SASS groups partials in 16/8/4/tail
    batches and contains at least one load, conversion/FMA, and loop/control
    issue per partial followed by pack/store.
    """

    if (isinstance(element_count, bool)
            or not isinstance(element_count, int)
            or element_count <= 0):
        raise ValueError("cuBLASLt reducer element_count must be positive")
    if (isinstance(split_k, bool)
            or not isinstance(split_k, int)
            or split_k <= 1):
        raise ValueError("cuBLASLt reducer split_k must exceed one")
    if block != (32, 16, 1):
        raise ValueError(
            "cuBLASLt output-dtype reducer requires block=(32, 16, 1)")
    if (len(grid) != 3 or any(
            isinstance(value, bool) or not isinstance(value, int)
            or value <= 0 for value in grid)
            or grid[2] != 1):
        raise ValueError(
            "cuBLASLt output-dtype reducer requires a positive 2D grid")
    if element_count % 32 != 0:
        raise ValueError(
            "cuBLASLt output-dtype reducer requires complete warp segments")
    output_warp_programs = element_count // 32
    physical_warps_per_cta = 16
    row_iterations_per_warp = ceil_div(
        output_warp_programs,
        grid[0] * grid[1] * physical_warps_per_cta,
    )
    active_warps_per_cta = ceil_div(
        output_warp_programs,
        grid[0] * grid[1] * row_iterations_per_warp,
    )
    if active_warps_per_cta > physical_warps_per_cta:
        raise ValueError(
            "cuBLASLt reducer output programs exceed physical warp capacity")
    if split_k == 3:
        # The pinned scalar-FP16/FP32-accumulator SM80 entry takes the
        # three-partial tail directly.  Its host-scalar, beta-zero path
        # executes 82 warp instructions per output segment: 18 entry/guard,
        # 44 reduction setup and tail dispatch, nine load/convert/add
        # instructions, and 11 output/exit instructions.  Other split counts
        # retain the common static lower bound because they take different
        # 16/8/4-way paths.
        warp_instructions_per_output_segment = 82
    else:
        warp_instructions_per_output_segment = 3 * split_k + 64
    return {
        SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER: float(
            2 * split_k * row_iterations_per_warp),
        SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER: float(
            active_warps_per_cta),
        "warp_instructions_lower_bound": float(
            output_warp_programs * warp_instructions_per_output_segment),
    }


def observed_gemm_cta_raster(
        shape: Mapping[str, int], dtype: str, variant: str,
        tile: tuple[int, int, int], split_k: int,
        ) -> Optional[GpuCtaRasterProgram]:
    """Return the retained CTA raster map of one observed A800 GEMM launch.

    A profiler record states the grid, the tile, and the K split of the launch
    it measured, but not the CTA-to-tile map the library applies first: that
    map lives in the kernel's own parameter block.  The canonical launch
    selection retains it for every launch its capture domain covers, keyed by
    the same physical identity.  A launch outside that domain, or one whose
    retained tiling disagrees with the measured launch, mounts no raster map
    and keeps the schedule-free traffic envelope.
    """

    if variant != "gemm":
        return None
    key = (
        dtype, "gemm", int(shape["b"]), int(shape["m"]), int(shape["n"]),
        int(shape["k"]), "row_major", "row_major", "row_major",
        False, True, "none", False,
    )
    lut = _tiling_lut()
    if key not in lut:
        return None
    selection = lut[key]
    if selection.cta_raster is None:
        return None
    if (selection.tile_m, selection.tile_n, selection.tile_k) != tile:
        return None
    if selection.split_k != split_k:
        return None
    raster = selection.cta_raster
    return GpuCtaRasterProgram(
        raster.convention, raster.log_group, raster.serpentine,
        raster.k_slices)


def select_resource_gemm_launches(rows, n, k, dtype, hardware, workspace):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.resource_gemm import gpu_gemm_launches

    if dtype not in ("bf16", "fp16"):
        raise NotImplementedError("unsupported dense matrix precision on nvidia_a800")
    return gpu_gemm_launches(rows, n, k, dtype, hardware, workspace,
        vector="resource_warp_dot")


_SM80_TENSOR_OP_TILES = (
    (256, 128, 32, 4, 2, (3,)), (128, 256, 32, 2, 4, (3,)),
    (256, 64, 32, 4, 1, (3, 4)), (64, 256, 32, 1, 4, (4,)),
    (128, 128, 32, 2, 2, (3, 4, 5)), (128, 64, 32, 2, 2, (6,)),
    (64, 128, 32, 2, 2, (6,)), (64, 64, 32, 2, 2, (10,)),
    (256, 128, 64, 4, 2, (3,)), (128, 256, 64, 2, 4, (3,)),
    (256, 64, 64, 4, 1, (4, 3)), (64, 256, 64, 1, 4, (4, 3)),
    (128, 128, 64, 2, 2, (4, 3)), (128, 64, 64, 2, 2, (3,)),
    (64, 128, 64, 2, 2, (3,)), (64, 64, 64, 2, 2, (5,)))


def _sm80_tile(m, n, panel, wm, wn, depth, raster, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import GpuMatrixTile, warp_registers

    # Lower bound: FP32 accumulators and one pair of packed K16 fragments.
    a, b = m // wm, n // wn
    registers = wm * wn * warp_registers(hardware, a * b + 8 * (a + b))
    return GpuMatrixTile(m, n, panel, depth, wm * wn, registers, 2 * depth * panel * (m + n), raster,
                         operand_elements_per_k=wm * wn * (a + b))


def _sm80_matrix_tiles(rows, dtype, hardware):
    """CUTLASS 4.5.0 GenerateSM80_TensorOp_16816, FP32 accumulator.

    Use the mixed-output, column-major C instantiations on B @ A.T.
    Each entry binds CTA-M/N/K, warp counts and available pipeline depths.
    """
    for x, y, panel, wx, wy, depths in _SM80_TENSOR_OP_TILES:
        # GemmIdentityThreadblockSwizzle<8>::get_log_tile uses C's
        # column count, which is the row count of the requested product.
        columns = ceil_div(rows, y)
        log = 3 if columns >= 6 else 2 if columns >= 3 else 1 if columns >= 2 else 0
        raster = GpuCtaRasterProgram("cutlass_m_group", log, False, 1, dense_operand_dtype=dtype)
        for depth in depths:
            yield _sm80_tile(y, x, panel, wy, wx, depth, raster, hardware)


def _sm80_direct_tiles(dtype, hardware, *, paired=False):
    raster = GpuCtaRasterProgram("none", 0, False, 1, dense_operand_dtype=dtype)
    for layout in _sm80_direct_layouts(paired=paired):
        yield _sm80_tile(*layout, raster, hardware)


def _sm80_direct_layouts(*, paired):
    """Horizontal layouts in stable descending K order, then pair-only shapes."""
    for panel in (64, 32):
        for x, y, h, wx, wy, depths in _SM80_TENSOR_OP_TILES:
            if h == panel:
                for depth in depths:
                    yield y, x, panel, wy, wx, depth
    if not paired:
        return
    # Extend the source warp extents from 32 and 64 to the intermediate
    # 48. Each 16-byte input vector must belong to one thread. The normal
    # shared-memory epilogue does not cover every such output rectangle.
    for panel in (64, 32):
        for wm, wn in ((2, 2), (2, 4), (4, 2), (1, 4), (4, 1)):
            for a, b in product((32, 48, 64), repeat=2):
                m, n = wm * a, wn * b
                vector_group = 8 * 32 * wm * wn
                if 48 in (a, b) and m * panel % vector_group == n * panel % vector_group == 0:
                    yield m, n, panel, wm, wn, 3


def direct_store_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """CUTLASS EpilogueDirectStore with one whole K range per output tile."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import ranked_gpu_launches

    _sm80_split_budget(rows, n, k, dtype, hardware, workspace)
    yield from ranked_gpu_launches(rows, n, k, hardware, 0, "sm80_direct_store_reference",
                                   _sm80_direct_tiles(dtype, hardware, paired=True))


def ogs_dense_gemm_candidates(rows, n, k, dtype, hardware, workspace, *, masked=False, auto=False,
                              constrain_workspace=False):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import ogs_dense_candidates

    return ogs_dense_candidates(rows, n, k, dtype, hardware, workspace, mma_v3=False, masked=masked,
                                auto=auto, constrain_workspace=constrain_workspace)


def partitioned_gemm_candidates(rows, n, k, dtype, hardware, workspace, *, strided_reduction=False, input_line=False,
                                operand_bound=False, short_axis=False, wave_splits=False,
                                distinct_lengths=True, panel_budget=False, whole_grid=False,
                                ogs_tile=False, ogs_consumers=False, grid_columns=False, grid_shape=False):
    """Direct SM80 grids with balanced whole panels and optional FP32 planes."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import ranked_gpu_launches

    if hardware.parallel_width != 32 or dtype not in ("fp16", "bf16"):
        raise NotImplementedError("SM80 references need FP16 or BF16 and warp32")
    if n % 8 or k % 32 or max(rows, n, k) >= 2**31:
        raise NotImplementedError("balanced SM80 requires aligned N8, K32 and signed int dimensions")
    yield from ranked_gpu_launches(rows, n, k, hardware, workspace, "sm80_balanced_reference",
                                   _sm80_direct_tiles(dtype, hardware), balanced_split_k=True,
                                   strided_reduction=strided_reduction, input_line=input_line,
                                   operand_peak_unit=1 if operand_bound else None,
                                   short_axis=short_axis, wave_splits=wave_splits,
                                   distinct_lengths=distinct_lengths, panel_budget=panel_budget, whole_grid=whole_grid,
                                   ogs_tile=ogs_tile, ogs_consumers=ogs_consumers,
                                   grid_columns=grid_columns, grid_shape=grid_shape)


def ordered_split_k_candidates(rows, n, k, dtype, hardware, workspace):
    """Experimental SM80 FP16 matrix programs with ordered in-place writes.

    Each split rounds its result to FP16. The caller must allow intermediate
    rounding and provide one zeroed 32-bit semaphore per split output tile.
    Single-row products also use a matrix kernel in this explicit search.
    """
    yield from _sm80_split_candidates(rows, n, k, dtype, hardware, workspace, external=False)


def mixed_split_k_candidates(rows, n, k, dtype, hardware, workspace, *, bf16=False, wave_splits=False,
                             whole_grid=False):
    """Allow ordered output-type writes or independent output-type/FP32 planes.

    The caller permits rounding before the reduction and provides zeroed
    tile flags if the selected program uses ordered in-place accumulation.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import _ogs_splits
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import select_wave_splits

    if any(type(v) is not bool for v in (bf16, wave_splits, whole_grid)):
        raise TypeError("SM80 mixed split options must be boolean")
    if wave_splits and whole_grid:
        raise ValueError("choose either wave or whole-grid splits")

    def proposal(jobs, workers, panels, limit):
        if whole_grid:
            # Unlike the FP32-only frontier, this domain contains every
            # count up to the flag and panel limit.
            return min(limit, _ogs_splits(jobs, workers, panels))
        return select_wave_splits(jobs, workers, panels, range(1, min(128, workers, limit) + 1))

    yield from _sm80_split_candidates(rows, n, k, dtype, hardware, workspace, external=True,
                                      required_dtype="bf16" if bf16 else "fp16",
                                      propose=proposal if wave_splits or whole_grid else None)


def paired_split_k_candidates(rows, n, k, dtype, hardware, workspace):
    """Mixed FP16 split contract with two outputs per lane and direct stores."""
    yield from _sm80_split_candidates(rows, n, k, dtype, hardware, workspace, external=True, paired=True)


def _sm80_wave_layouts():
    # FlashInfer 0.6.18.post1, TensorRT-LLM cutlass_heuristic.cpp,
    # get_candidate_tiles(Default) and get_candidate_configs(sm=80).
    for x, wm, wn in ((32, 1, 4), (64, 2, 2), (128, 2, 4)):
        for depth in (2, 3, 4):
            yield x, 128, 64, wm, wn, depth


def _sm80_wave_tiles(hardware):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import warp_registers

    raster = GpuCtaRasterProgram("none", 0, False, 1, dense_operand_dtype="fp16")
    for layout in _sm80_wave_layouts():
        tile = _sm80_tile(*layout, raster, hardware)
        # CUTLASS 4.5 direct pair stores, serial K, ptxas 13.0.88 -DNDEBUG.
        # Across stages 2/3/4, 32 accumulators/lane use 128/96/96 registers.
        # With 64 they use 196/158/158 (four warps) or 168/150/150 (eight).
        # The maxima give the same SM80 occupancy as each individual build.
        registers = 128 if tile.m * tile.n == 32 * 32 * tile.warps else 196
        allocated = tile.warps * warp_registers(hardware, 32 * registers)
        # GA100 reserves 1 KiB of shared memory per resident CTA.
        yield replace(tile, registers=allocated, shared_bytes=tile.shared_bytes + 1024)


def _sm80_last_wave(rows, layouts, workers):
    """TensorRT-LLM estimate_best_config_from_occupancies in source order."""
    from ctypes import c_float

    best = None
    score = 1.0
    waves = 2**31 - 1
    slack = c_float(0.1).value
    for main, occupancy, limit in layouts:
        x = main.tiling.tile_shape["m"]
        depth = main.tiling.pipeline_depth
        if best is not None and rows < best[0] < x:
            continue
        capacity = occupancy * workers
        jobs = main.grid_size
        if jobs * limit + capacity - 1 >= 2**31:
            raise NotImplementedError("SM80 last wave exceeds signed CTA count")
        for slices in range(1, limit + 1):
            blocks = jobs * slices
            count = ceil_div(blocks, capacity)
            # The source converts both operands before dividing in float.
            fraction = c_float(c_float(blocks).value / capacity).value
            idle = c_float(c_float(count).value - fraction).value
            if (idle < score or (count < waves and idle < c_float(score + slack).value)
                    or (idle == score and best is not None
                        and (depth > best[1] or slices < best[2] or x > best[0]))):
                score, waves = idle, count
                best = x, depth, slices
    if best is None:
        raise NotImplementedError("no resident SM80 last wave layout")
    return best


def last_wave_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    """Apply the public SM80 chooser to balanced, register-to-output pairs.

    Offer each tile and stage once. The chooser itself visits all allowed
    split counts. Only the winner has a preference over the source order.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import ranked_gpu_launches

    budget = _sm80_split_budget(rows, n, k, dtype, hardware, workspace)
    if k % 64:
        raise NotImplementedError("SM80 last wave requires whole K64 panels")
    workers = hardware.num_compute_units
    tiles = tuple(_sm80_wave_tiles(hardware))
    direct = ranked_gpu_launches(rows, n, k, hardware, 0, "sm80_direct_store_reference", tiles)
    programs = {(main.tiling.tile_shape["m"], main.tiling.pipeline_depth): main for main, in direct}
    layouts = []
    for tile in tiles:
        key = tile.m, tile.stages
        occupancy = tile.resident_blocks(hardware)
        if not occupancy or key not in programs:
            continue
        main = programs[key]
        limit = 1 if n >= workers * 256 else _sm80_ordered_limit(main.grid_size, k // tile.k, budget)
        layouts.append((main, occupancy, limit))
    x, depth, slices = _sm80_last_wave(rows, layouts, workers)
    winner = programs[x, depth]
    yield (_sm80_split_launch(winner, slices, paired=True),)
    for main, _, limit in layouts:
        for count in range(1, limit + 1):
            if main is not winner or count != slices:
                yield (_sm80_split_launch(main, count, paired=True),)


def _reducer_peak_warps(rows, grid, workers):
    """Four warps per 4x256 block, except the final row block of each column."""
    gx, gy, _ = grid
    full, tail = divmod(gx * gy, workers)
    if rows % 4 == 0:
        return 4 * (full + int(tail > 0))
    active = [4 * (full + int(i < tail)) for i in range(workers)]
    # Worker indices of short blocks repeat once per stride orbit.
    period = workers // math.gcd(gx, workers)
    cycles, rem = divmod(gy, period)
    for y in range(min(period, gy)):
        active[((y + 1) * gx - 1) % workers] -= (4 - rows % 4) * (cycles + int(y < rem))
    return max(active)


def _vector_reducer(rows, n, width):
    return LaunchConfig("sm80_vector_split_k_reduce", (ceil_div(rows, 4), ceil_div(n, 256), 1),
        (32, 4, 1), execution_variant="gemm_reduce",
        parameters=dict(split_k_partial_bytes_per_element=width, split_k_partial_dram_bytes_per_element=0))


def validate_sm80_split_launch(shape, launch, splits):
    """Bind the physical reference to its CUTLASS layout and parent product."""
    rows, n, k = shape["b"] * shape["m"], shape["n"], shape["k"]
    width = launch.parameters["split_k_partial_bytes_per_element"]
    if (n % 8 or k % 32 or max(rows, n, k) >= 2**31 or not 1 <= splits <= 65535
            or launch.grid[1] >= 65536 or launch.parameters["split_k_partial_dram_bytes_per_element"]):
        raise ValueError("invalid SM80 split-K dimensions or partial storage")
    if launch.algorithm == "sm80_vector_split_k_reduce":
        if (width not in (2, 4) or splits < 2 or 64 * splits > k
                or launch != _vector_reducer(rows, n, width)):
            raise ValueError("SM80 vector reduction requires packed planes and a 4x256 output tile")
        return
    tile = launch.tiling.tile_shape
    direct = launch.algorithm == "sm80_direct_store_reference"
    paired_split = launch.algorithm in ("sm80_paired_in_place_reference", "sm80_paired_planes_reference")
    if (direct and (splits != 1 or width)) or (paired_split and splits < 2):
        raise ValueError("SM80 direct store split count disagrees with the output program")
    layout = tile["m"], tile["n"], tile["k"], launch.tiling.pipeline_depth
    layouts = _sm80_direct_layouts(paired=direct or paired_split)
    if direct or launch.algorithm == "sm80_paired_in_place_reference":
        layouts = chain(layouts, _sm80_wave_layouts())
    if k % tile["k"] or not any(
            layout == (m, n, h, depth) and launch.block == (32 * wm * wn, 1, 1)
            for m, n, h, wm, wn, depth in layouts):
        raise ValueError("SM80 direct store or split-K requires a supported matrix layout")


def _sm80_split_budget(rows, n, k, dtype, hardware, workspace, *, required_dtype="fp16"):
    if any(type(x) is not int for x in (rows, n, k, workspace)):
        raise TypeError("SM80 dimensions and workspace must be integers")
    if min(rows, n, k) <= 0 or workspace < 0:
        raise ValueError("SM80 requires positive dimensions and nonnegative workspace")
    if hardware.hardware_id != "nvidia_a800" or hardware.parallel_width != 32 or dtype != required_dtype:
        raise NotImplementedError(f"SM80 split reference requires {required_dtype.upper()} on A800")
    if n % 8 or k % 32 or max(rows, n, k) >= 2**31:
        raise NotImplementedError("SM80 split references require aligned N8, K32 and signed int dimensions")
    available = hardware.resource_by_role("dram").size_bytes - 2 * (rows * (k + n) + n * k)
    if available < 0:
        raise NotImplementedError("packed SM80 operands exceed device memory")
    return min(workspace, available)


def _sm80_ordered_limit(jobs, panels, budget):
    return max(1, min(panels // 2, 65535)) if 4 * jobs <= budget else 1


def _sm80_split_launch(main, splits, *, paired):
    if splits == 1:
        return main
    return replace(main, algorithm="sm80_paired_in_place_reference" if paired else main.algorithm,
                   grid=(*main.grid[:2], splits), tiling=replace(main.tiling, split_k=splits),
                   source_program=replace(main.source_program, k_slices=splits, long_first_split_k_tiles=True))


def _sm80_split_candidates(rows, n, k, dtype, hardware, workspace, *, external, paired=False, required_dtype="fp16",
                           propose=None):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import best_first, ranked_gpu_launches

    budget = _sm80_split_budget(rows, n, k, dtype, hardware, workspace, required_dtype=required_dtype)
    tiles = list(_sm80_direct_tiles(dtype, hardware, paired=paired))
    # Several pair-store layouts have identical CTA extents and depth
    # but distribute the accumulators across different numbers of warps.
    source_order = {(t.m, t.n, t.k, t.stages, t.warps): i for i, t in enumerate(tiles)}
    # Share admission of the same horizontal mainloop across epilogues.
    workers = hardware.num_compute_units
    reducers = {}
    peak_warps = 0
    if external and ceil_div(n, 256) < 65536 and budget >= 4 * rows * n:
        reducers = {width: _vector_reducer(rows, n, width) for width in (2, 4)}
        peak_warps = _reducer_peak_warps(rows, reducers[2].grid, workers)
    direct = ranked_gpu_launches(rows, n, k, hardware, 0,
        "sm80_direct_store_reference" if paired else "sm80_serial_split_k_reference", tiles)
    launches = tuple(main for main, in direct)

    def ranks(bounded):
        return _sm80_split_ranks(launches, source_order, rows, n, k, workers, budget, reducers,
                                 peak_warps, paired=paired, bounded=bounded, propose=propose)

    for (_, _, splits, _, _, width), main in best_first(ranks(False), contenders=ranks(True)):
        launch = _sm80_split_launch(main, splits, paired=paired)
        if width:
            algorithm = "sm80_paired_planes_reference" if paired else "sm80_parallel_split_k_reference"
            yield replace(launch, algorithm=algorithm,
                          parameters=dict(launch.parameters, split_k_partial_bytes_per_element=width)), reducers[width]
        else:
            yield (launch,)


def _sm80_split_ranks(launches, source_order, rows, n, k, workers, budget, reducers, peak_warps, *,
                      paired, bounded, propose):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import balanced_worker_load, ordered_split_k_work
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.resource_gemm import packed_tile_bytes

    elements = rows * n
    best = None
    for main in launches:
        shape = main.tiling.tile_shape
        x, y, h = shape["m"], shape["n"], shape["k"]
        depth = main.tiling.pipeline_depth
        warps = main.block_size // 32
        index = source_order[x, y, h, depth, warps]
        area = x * y
        jobs = main.grid_size
        panels = k // h
        limit = _sm80_ordered_limit(jobs, panels, budget)
        # Every split count with space for external planes also fits
        # one 4-byte semaphore per tile. All epilogues share the proposal.
        proposal = propose(jobs, workers, panels, limit) if propose is not None else None
        # Warp instruction counts for m16n8k16, 16-byte copies and
        # pipeline control. Output scales, packs pairs and stores vectors.
        copies = (x + y) * h // (32 * 8)
        panel_work = area * h // (16 * 8 * 16) + copies + 3 * warps
        setup = copies * (depth - 1) + (depth + 4) * warps
        # The register epilogue issues one load or store per pair per
        # lane. Shared output uses eight 16-bit or four FP32 values per lane.
        half_accesses = area // (64 if paired else 256)
        float_stores = area // (64 if paired else 128)
        store = area // 32 + area // 64 + half_accesses
        traffic = packed_tile_bytes(rows, n, k, main.grid[1], main.grid[0])
        minimum_body = ceil_div(jobs * panels, workers) * panel_work
        first_blocks = ceil_div(jobs, workers)
        update_extra = area // 32 + half_accesses
        proposed_only = bounded and proposal is not None
        for splits in ((proposal,) if proposed_only else range(1, limit + 1)):
            # One acquire/release pair and three block synchronizations
            # per split block. Later writes read the preceding rounded result.
            first = store + (2 + 3 * warps if splits > 1 else 0)
            volume = traffic
            if splits > 1:
                volume += 4 * (splits - 1) * elements + 8 * jobs * splits
            if bounded and best is not None:
                # Worker zero receives the most blocks and long slices.
                # Its path alone must include all but its first-slice
                # writes as updates. The global mean panel count rounded
                # up is a lower bound for every remaining split count.
                blocks, peak = balanced_worker_load(jobs, panels, workers, splits)
                fixed = blocks * (setup + first) + (blocks - first_blocks) * update_extra
                if (minimum_body + fixed) * volume > best:
                    break
                # The exact peak and the dependency chain for the first
                # output can decrease later. Skip only the current count.
                serial = (setup + ceil_div(panels, splits) * panel_work
                          + first + (splits - 1) * (first + update_extra))
                if max(peak * panel_work + fixed, serial) * volume > best:
                    continue
            work = ordered_split_k_work(
                jobs, panels, workers, splits, panel_work=panel_work, setup_work=setup,
                first_write=first, update=first + update_extra)
            score = work * volume
            if bounded and (best is None or score < best):
                best = score
            yield (proposal is not None and splits != proposal, score, splits, volume, index, 0), main
        if not reducers:
            continue
        external_limit = min(panels // 2, 65535, budget // (2 * elements))
        if proposed_only and not 2 <= proposal <= external_limit:
            continue
        for splits in ((proposal,) if proposed_only else range(2, external_limit + 1)):
            blocks, peak = balanced_worker_load(jobs, panels, workers, splits)
            if bounded:
                # Across both plane widths, bound stores by FP32 issue
                # work, and bytes and reduction by 16-bit planes. All increase
                # monotonically with the number of planes.
                lower = minimum_body + blocks * (setup + float_stores) + peak_warps * (9 * splits + 13)
                if lower * (traffic + 4 * splits * elements) > best:
                    break
            body = peak * panel_work + blocks * setup
            for width in reducers:
                space = width * splits * elements
                if space > budget:
                    continue
                # ReduceSplitK adds eight values per lane and converts once.
                write = store if width == 2 else float_stores
                reduction = peak_warps * (splits * (8 + width // 2) + 13)
                work = body + blocks * write + reduction
                volume = traffic + 2 * space
                score = work * volume
                if bounded and score < best:
                    best = score
                yield (proposal is not None and splits != proposal, score, splits, volume, index, width), main


def implementation_gemm_candidates(rows, n, k, dtype, hardware, workspace):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import ranked_gpu_launches

    if dtype not in ("fp16", "bf16") or hardware.parallel_width != 32:
        raise NotImplementedError("SM80 references need FP16 or BF16 and warp32")
    if rows == 1:
        yield select_resource_gemm_launches(rows, n, k, dtype, hardware, workspace)
        return
    if n % 8:
        raise NotImplementedError("SM80 vector output requires 16-byte aligned rows")
    yield from ranked_gpu_launches(rows, n, k, hardware, workspace, "sm80_mma_reference",
                                  _sm80_matrix_tiles(rows, dtype, hardware))
