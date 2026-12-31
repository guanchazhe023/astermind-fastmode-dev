"""Opt-in GPU energy from the same analytical work that drives kernel timing."""

from functools import lru_cache
import math
from pathlib import Path
from types import MappingProxyType

import yaml

from typing import Tuple
from dataclasses import dataclass

@dataclass(frozen=True)
class KernelEnergy:
    """Experimental per-call GPU energy in joules. Baseline assumes an isolated call.

    For overlapping calls, sum dynamic_j only and price elapsed time once per GPU.
    """

    tensor_j: float
    smem_read_j: float
    smem_write_j: float
    l2_read_path_j: float
    l2_write_path_j: float
    hbm_read_delta_j: float
    hbm_write_delta_j: float
    baseline_j: float
    limitations: Tuple[str, ...]
    scalar_j: float = 0.0
    service_j: float = 0.0
    unpriced: Tuple[str, ...] = ()
    l1_read_j: float = 0.0
    transfer_j: float = 0.0
    # Scalar/auxiliary operations only. These are included in scalar_j.
    operation_counts: Tuple[Tuple[str, float], ...] = ()

    def __post_init__(self):
        for name, value in vars(self).items():
            if name.endswith("_j") and (
                    type(value) not in (float, int) or not math.isfinite(value) or value < 0):
                raise ValueError(f"invalid energy component {name}")
        if not math.isfinite(self.total_j):
            raise ValueError("nonfinite total energy")

    @property
    def dynamic_j(self) -> float:
        return (self.tensor_j + self.smem_read_j + self.smem_write_j
                + self.l2_read_path_j + self.l2_write_path_j
                + self.hbm_read_delta_j + self.hbm_write_delta_j
                + self.scalar_j + self.service_j + self.l1_read_j + self.transfer_j)

    @property
    def total_j(self) -> float:
        return self.dynamic_j + self.baseline_j


def _directional_memory_traffic(inputs, hardware):
    # These aggregate nodes are produced by the predictor's memory accounting,
    # including its cache/LRU replay where that path uses replay. Never use
    # compulsory logical bytes or resource durations as replacement traffic.
    memory_traffic = {}
    directional_pair = {path.access_kind for path in inputs.memory_paths} == {"read", "write"}
    for name, role in (("l2", "l2_cache"), ("hbm", "dram")):
        directional = {}
        for direction in ("read", "write"):
            nodes = [node for path in inputs.memory_paths if path.access_kind == direction
                for node in path.nodes if node.resource_role == role]
            # MemoryNodeDemand requires strictly positive bytes. The owner
            # omits a downstream node when the exported read/write ledger has
            # zero traffic there (e.g. an LRU hit or retained dirty output).
            # This is a proven zero only with both directional paths present.
            directional[direction + "_bytes"] = sum(node.bytes for node in nodes) if nodes or directional_pair else None
        complete = all(value is not None for value in directional.values())
        memory_traffic[name] = {**directional,
            "availability": "available" if complete else "unavailable",
            "capacity_bytes_per_s": hardware.resource_by_role(role).capacity if complete else None,
            "basis": "predictor aggregate memory-path bytes; same HWSpec configured bandwidth denominator for read, write and total",
            "source": "PredictionInput.memory_paths; MemoryNodeDemand.bytes; role=" + role,
            "limitations": ([] if complete else ["read_or_write_path_not_exported; unknown is not zero"])}
    return memory_traffic


# Units and scopes are part of the mapping. In particular a large-set .cg
# path cannot be substituted for the paired HBM increment.
_TERMS = {
    "baseline": ("W", None, "whole_device_total", "baseline"),
    "mma_bf16": ("pJ/FLOP", "compute_tensor", "register_loop_with_overhead", "candidate"),
    "mma_fp16": ("pJ/FLOP", "compute_tensor", "register_loop_with_overhead", "candidate"),
    "smem_read": ("pJ/B", "smem", "read_path", "candidate"),
    "smem_write": ("pJ/B", "smem", "write_path", "candidate"),
    "cg_read_8": ("pJ/B", "l2_cache", "cg_read_path", "reference_only"),
    "cg_write_8": ("pJ/B", "l2_cache", "cg_write_path", "reference_only"),
    "hbm_read_delta": ("pJ/B", "dram", "paired_path_contrast", "candidate"),
    "hbm_write_delta": ("pJ/B", "dram", "paired_path_contrast", "candidate"),
    "ffma": ("pJ/FLOP", "compute_fma", "register_loop_with_overhead", "candidate"),
    "fmul": ("pJ/FLOP", "compute_fma", "register_loop_with_overhead", "candidate"),
    "rsqrt": ("pJ/op", "compute_sfu", "register_loop_with_overhead", "candidate"),
    "ex2": ("pJ/op", "compute_sfu", "register_loop_with_overhead", "candidate"),
    "prmt_b32_bf16_expand": ("pJ/op", "compute_alu", "register_loop_with_overhead", "reference_only"),
    "block_reduce_first_1024": ("pJ/CTA_round", "compute_reduction", "repeated_reduction_proxy", "reference_only"),
    "silu_scalar_round": ("pJ/CTA_round", "compute_vector", "dependent_service", "reference_only"),
    "bf16_add_square_first_320_block1024": ("pJ/CTA_round", "compute_vector", "includes_memory", "reference_only"),
    "bf16_scale_multiply_first_320_block1024": ("pJ/CTA_round", "compute_vector", "includes_memory", "reference_only"),
    "fadd": ("pJ/FLOP", "compute_fma", "register_loop_with_overhead", "candidate"),
    "fp16x2": ("pJ/FLOP", None, "register_loop_with_overhead", "candidate"),
    "bf16x2": ("pJ/FLOP", None, "register_loop_with_overhead", "candidate"),
    "iadd": ("pJ/op", "compute_alu", "register_loop_with_overhead", "candidate"),
    "imad": ("pJ/op", "compute_alu", "register_loop_with_overhead", "candidate"),
    "cast_f32_bf16": ("pJ/op", None, "register_loop_with_overhead", "reference_only"),
    "fmax": ("pJ/op", None, "register_loop_with_overhead", "candidate"),
    "exp": ("pJ/op", None, "register_loop_with_overhead", "reference_only"),
    "rcp": ("pJ/op", "compute_sfu", "register_loop_with_overhead", "candidate"),
    "lg2": ("pJ/op", "compute_sfu", "register_loop_with_overhead", "reference_only"),
    "sin": ("pJ/op", "compute_sfu", "register_loop_with_overhead", "candidate"),
    "cos": ("pJ/op", "compute_sfu", "register_loop_with_overhead", "candidate"),
    "l1_read": ("pJ/B", "l1_cache", "ca_hot_path", "candidate"),
    "cg_read_512": ("pJ/B", None, "cg_read_path", "reference_only"),
    "cg_write_512": ("pJ/B", None, "cg_write_path", "reference_only"),
    "atomic8": ("pJ/op", "compute_alu", "contended_global", "review"),
    "argmax15": ("pJ/call", None, "15x151936_FP32_includes_memory", "reference_only"),
    "empty_launch": ("pJ/call", None, "submission_and_empty_kernel", "reference_only"),
    "h2d": ("pJ/B", None, "GPU_side_pinned", "reference_only"),
    "d2h": ("pJ/B", None, "GPU_side_pinned", "review"),
}


def _validate_profile(doc, hardware_id):
    if (doc["schema_version"] != 1 or doc["hardware_id"] != hardware_id
            or doc["accounting"]["automatically_apply"] is not False):
        raise ValueError("incompatible energy profile")
    items = doc["measurements"]
    if set(items) != _TERMS.keys() - {"baseline"}:
        raise ValueError("unexpected or missing energy measurements")
    for direction in ("read", "write"):
        pair = items[f"hbm_{direction}_delta"]["subtract_in_each_round"]
        if pair != [f"cg_{direction}_512", f"cg_{direction}_8"]:
            raise ValueError("HBM requires the large minus small working-set contrast")
    rates = {}
    for key, expected in _TERMS.items():
        if hardware_id == "nvidia_h200" and key in ("empty_launch", "d2h"):
            # Stability review belongs to the board on which each path was measured.
            expected = (*expected[:3], "review" if key == "empty_launch" else "reference_only")
        entry = doc["baseline"] if key == "baseline" else items[key]
        if (entry["unit"], entry["role"], entry["scope"], entry["status"]) != expected:
            raise ValueError(f"incompatible measurement scope or units for {key}")
        lo, mid, hi = (entry[name] for name in ("minimum", "median", "maximum"))
        if (not all(type(x) in (int, float) and math.isfinite(x) for x in (lo, mid, hi))
                or not 0 < lo <= mid <= hi):
            raise ValueError(f"invalid energy range for {key}")
        rates[key] = mid if key == "baseline" else mid * 1e-12
    return MappingProxyType(rates)


@lru_cache(maxsize=2)
def _rates(hardware_id):
    if hardware_id not in ("nvidia_a800", "nvidia_h200"):
        raise NotImplementedError("no energy profile for this hardware")
    path = Path(__file__).with_name(hardware_id + ".yaml")
    return _validate_profile(yaml.safe_load(path.read_text(encoding="utf-8")), hardware_id)


def dense_gemm_energy(kernel, hardware, inputs, elapsed_s):
    """Price exported work once, independent of pipeline overlap and tile count."""
    rates = _rates(hardware.hardware_id)
    work = inputs.demand_per_resource
    aggregate = (hardware.hardware_id == "nvidia_h200" and kernel.launch is not None
                 and kernel.launch.algorithm == "h200_cublaslt129_bf16_external_aggregate_gemm"
                 and not work.get("smem"))
    if (kernel.variant != "gemm" or kernel.dtype not in ("bf16", "fp16")
            or work["compute_tensor"] <= 0 or (not aggregate and work.get("smem") != 2 * work["l2_cache"])):
        raise NotImplementedError("energy requires native dense tensor work and paired SMEM traffic")
    extra = {role for role, amount in work.items() if amount
             and role not in ("compute_tensor", "smem", "l2_cache", "dram", "xbar")}
    if extra:
        raise NotImplementedError(f"unpriced GEMM demand: {sorted(extra)}")
    memory = _directional_memory_traffic(inputs, hardware)
    l2, hbm = memory["l2"], memory["hbm"]
    for role, ledger in (("l2_cache", l2), ("dram", hbm)):
        if ledger["availability"] != "available":
            raise NotImplementedError(f"missing directional traffic for {role}")
        if not math.isclose(ledger["read_bytes"] + ledger["write_bytes"], work[role]):
            raise NotImplementedError(f"inconsistent directional traffic for {role}")
    # build_forward_demand uses two SMEM transfers per L2 byte. The
    # directional split is a model assumption, not a hardware counter.
    return KernelEnergy(
        tensor_j=work["compute_tensor"] * rates["mma_" + kernel.dtype],
        **_memory_terms(rates, l2["read_bytes"], l2["write_bytes"], hbm["read_bytes"],
                        hbm["write_bytes"], work.get("smem", 0)),
        unpriced=("External aggregate GEMM omits SMEM demand",) if aggregate else (),
        baseline_j=elapsed_s * rates["baseline"],
        limitations=(
            "Tensor work uses mathematical FLOPs and a warp MMA price, including for WGMMA.",
            "SMEM assumes equal read and write bytes.",
            "L2 uses the 8 MiB .cg path proxy. HBM uses only the paired increment.",
            "XBar and launch have no independent incremental charge. Host excluded.",
            "Per-call baseline assumes no overlap with other GPU work.",
        ),
    )


def gpu_baseline_w(hardware):
    """Idle board power in the measured CUDA context."""
    return _rates(hardware.hardware_id)["baseline"]


# Explicit scope of the single-GPU dense inference path. Never silently
# apply these prices to collectives, host transfers or arbitrary operators.
_DENSE_VARIANTS = {
    "VECTOR": frozenset(("rmsnorm", "add_rmsnorm", "rotary", "elementwise", "gather",
                         "silu", "gemm_reduce", "vllm_embedding_id_widen",
                         "vllm_logits_row_select", "vllm_logits_fp32_cast",
                         "vllm_plain_greedy_sample")),
    "KV_CACHE": frozenset(("paged_kv_cache",)),
    "FLASH_ATTN": frozenset(("prefill", "decode", "combine")),
}
_NORM_PAIR = {"bf16_add_square_first_320_block1024", "bf16_scale_multiply_first_320_block1024"}
_PRICED_SERVICES = _NORM_PAIR | {"block_reduce_first_1024", "silu_scalar_round", "prmt_b32_bf16_expand"}


def _memory_terms(rates, l2_read, l2_write, dram_read, dram_write, smem):
    return dict(
        smem_read_j=smem / 2 * rates["smem_read"],
        smem_write_j=smem / 2 * rates["smem_write"],
        l2_read_path_j=l2_read * rates["cg_read_8"],
        l2_write_path_j=l2_write * rates["cg_write_8"],
        hbm_read_delta_j=dram_read * rates["hbm_read_delta"],
        hbm_write_delta_j=dram_write * rates["hbm_write_delta"],
    )


def _traffic_pair(ledger, total, *, fill):
    read, write = ledger["read_bytes"], ledger["write_bytes"]
    if fill:
        # A pure output fill has no load. Its write can remain resident.
        if read not in (None, 0) or (write is None and total != 0):
            raise NotImplementedError("incomplete fill path")
        read, write = 0, 0 if write is None else write
    if read is None or write is None or not math.isclose(read + write, total):
        raise NotImplementedError("missing or inconsistent directional GPU traffic")
    return read, write


def measured_activity_j(hardware, name, count, *, unit, allow_reference=False):
    """Price one explicitly identified activity, without a baseline.

    Counts use the denominator of the measured unit (FLOP, op, B, CTA_round
    or call). An x2 FMA instruction accounts for four FLOPs. Composite,
    full-path and high-variance observations require explicit selection.
    Never add an enclosing measurement to its own component costs.
    """
    if name not in _TERMS or name == "baseline":
        raise ValueError("expected a measured dynamic activity")
    expected, _, _, status = _TERMS[name]
    if expected != "pJ/" + unit:
        raise ValueError(f"{name} requires {expected}")
    if status != "candidate" and allow_reference is not True:
        raise ValueError(f"{name} is {status}, explicit reference selection required")
    if type(count) not in (int, float) or not math.isfinite(count) or count < 0:
        raise ValueError("invalid activity count")
    if unit == "call" and count != int(count):
        raise ValueError("whole-call measurements require an integer count")
    return count * _rates(hardware.hardware_id)[name]


def pinned_copy_energy(hardware, transfer, *, elapsed_s):
    """GPU-side pinned PCIe energy for a known transfer and supplied duration.

    This also accepts a measured duration when the device lacks a stream
    timing table. It does not change the availability of native prediction.
    """
    rates = _rates(hardware.hardware_id)
    if type(elapsed_s) not in (int, float) or not math.isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError("expected a positive finite copy duration")
    if transfer.algorithm != "stream_copy_pinned" or transfer.link != "pcie":
        raise NotImplementedError("only pinned PCIe H2D/D2H energy is available")
    from ..uni3sim.src.kernel.predictors.memcpy import stream_copy_key
    direction = stream_copy_key(transfer).removesuffix("_pinned")
    if direction not in ("h2d", "d2h"):
        raise NotImplementedError("no measured device-local copy energy")
    notes = ["Pinned 64 MiB copy per-byte proxy, GPU endpoint only. No extra memory charge."]
    if direction == "d2h" and hardware.hardware_id == "nvidia_a800":
        notes.append("D2H five-round spread exceeds 15 percent. Review before use.")
    return KernelEnergy(tensor_j=0., baseline_j=elapsed_s * rates["baseline"],
                        transfer_j=transfer.bytes * rates[direction],
                        **_memory_terms(rates, 0, 0, 0, 0, 0), limitations=tuple(notes))


def _fa2_operations(kernel, work, notes, unpriced):
    """Recover FA2 scalar operations from the same tile classes as Midlayer.

    Dependency cycles include arithmetic *and* stalls. Never convert cycles
    to operations. The per-score chain is absent from aggregate FMA/SFU
    work, so account for that source fragment once, outside those totals.
    """
    from ..uni3sim.src.kernel.predictors import flash_attn as fa
    if fa._is_source_bound_fa2_combine(kernel):
        # Match _combine_flops. All LSE lanes execute exp and log, while
        # the final exp is predicated to the active split-by-row rectangle.
        threads = kernel.launch.grid_size * kernel.launch.block_size
        active = kernel.launch.grid_size * fa._fa2_combine_block_m(kernel) * fa._splits(kernel)
        adds = 2 * threads + active
        accum = 2 * active * kernel.shape["head_dim"]
        if work["compute_fma"] != adds + accum or work["compute_sfu"] != adds:
            raise ValueError("FA2 combine operation ledger changed")
        notes.append("Combine uses EXP and LG2 proxies for the source exponential and log.")
        unpriced.add("FA2 combine reduction and control")
        return dict(fadd=adds, ffma=accum, exp=threads + active, lg2=threads)
    if not fa._is_source_bound_fa2_pipeline(kernel):
        return None
    q, kv = fa._attention_tile(kernel)
    dim = kernel.shape["head_dim"]
    classes, _ = fa._pipeline_cta_class_counts(
        kernel, q, kv, grouped_mla=False, include_empty_splits=True)
    blocks = sum(n for item, n in classes if item.step_count)
    later = sum(n * max(0, item.step_count - 1) for item, n in classes)
    first = fa._fa2_scalar_stage_operations(q, kv, dim, 0)
    repeat = fa._fa2_scalar_stage_operations(q, kv, dim, 1)
    end = fa._fa2_scalar_epilogue_operations(q, dim)
    for role, index in (("compute_fma", 1), ("compute_sfu", 2)):
        expected = blocks * (first[index] + end[index - 1]) + later * repeat[index]
        if not math.isclose(expected, work[role]):
            raise ValueError(f"FA2 {role} ledger changed")
    scores = blocks * first[3] + later * repeat[3]
    rows = blocks * 4 * q  # lane-local rows in the quad reduction
    rescale = later * repeat[2]
    # LSE update and online sum rescaling each use two FLOPs per row.
    # Remaining scalar FLOPs include scaling the output and prior maximum.
    counts = dict(ffma=2 * (rows + rescale), fadd=rescale,
                  fmul=work["compute_fma"] - 2 * rows - 3 * rescale,
                  ex2=rescale, rcp=rows, lg2=rows)
    # Source-shaped score FMA -> EX2 -> local sum, plus two XOR adds
    # per lane-local row. Only the arithmetic inside the reductions is priced.
    counts["ffma"] += 2 * scores
    counts["ex2"] += scores
    counts["fadd"] += scores + 2 * rows
    counts["fmax"] = blocks * first[0] + later * repeat[0]
    if kernel.dtype == "bf16":
        counts["cast_f32_bf16"] = scores + blocks * end[2]
    else:
        unpriced.add("FP32 to output conversion")
    notes.append("FA2 source counts. LG2 proxies log, FFMA proxies two-FLOP updates. "
                 "Dependency cycles, shuffles, barriers and predicates have no separate price.")
    unpriced.add("FA2 shuffle and control")
    return counts


def _arithmetic_operations(kernel, amount, notes):
    """Split only work with known arithmetic semantics. Validate its FLOP sum."""
    name = kernel.variant
    params = kernel.launch.parameters
    if name == "rmsnorm":
        elements = kernel.shape["hidden"] * kernel.shape["rows"]
        counts = dict(ffma=2 * elements, fmul=2 * elements)
        if kernel.launch.algorithm in ("vllm_0_30_sm90_source_rmsnorm", "vllm_0_11_sm90_source_rmsnorm"):
            counts["fadd"] = amount - 4 * elements
            notes.append("RMSNorm excess scalar FLOPs use the reduction-add proxy.")
        elif "source_bound_block_reduction" not in params:
            counts["fadd"] = params.get("norm_reduction_tree_flops", 0) + params.get(
                "norm_epsilon_add_flops", 0)
    elif name in ("rotary", "rope"):
        elements = kernel.shape["element_count"]
        counts = dict(fmul=2 * elements, fadd=elements)
    elif name == "gemm_reduce":
        scale = (kernel.shape["element_count"]
                 if params.get("split_k_partial_bytes_per_element") == 4
                 and "warp_instructions_lower_bound" in params else 0)
        counts = dict(fadd=amount - scale, fmul=scale)
    elif name == "silu":
        counts = dict(fmul=amount)
    elif name == "elementwise" and kernel.attributes["operation"] in ("add", "mul"):
        counts = {"f" + kernel.attributes["operation"]: amount}
    else:
        notes.append("Unsplit compute_fma uses the FFMA per-FLOP proxy.")
        return dict(ffma=amount)
    if not math.isclose(math.fsum(counts.values()), amount):
        raise ValueError(f"arithmetic demand changed for {name}")
    notes.append("Source FLOPs use matching FP32 microbenchmarks as proxies.")
    return counts


def energy_for_prediction(kernel, hardware, prediction, *, predictor=None):
    """Project a completed native Midlayer call. Never rerun latency prediction."""
    from ..uni3sim.src.kernel.kernel_base import create_predictor
    if kernel.hardware_id != hardware.hardware_id:
        raise ValueError("energy hardware mismatch")
    if getattr(prediction, "energy", None) is not None:
        return prediction.energy
    rates = _rates(hardware.hardware_id)
    family = kernel.kind.value
    elapsed = prediction.t_total_s
    if family == "MEMCPY":
        return pinned_copy_energy(hardware, kernel.transfer, elapsed_s=elapsed)
    h200_aux = (hardware.hardware_id == "nvidia_h200" and family == "VECTOR"
                and kernel.variant in ("rope", "fa3_prepare_varlen"))
    if not h200_aux and family != "GEMM" and kernel.variant not in _DENSE_VARIANTS.get(family, ()):
        raise NotImplementedError(f"no energy mapping for {family}/{kernel.variant}")
    if kernel.launch is None:
        if (kernel.variant != "vllm_plain_greedy_sample" or kernel.attributes["stage"] != "argmax"
                or prediction.bottleneck_group != "analytical_sampler_memory"):
            raise NotImplementedError("no traffic evidence for launchless call")
        # Match VectorPredictor.analytical_without_launch: a scan of FP32
        # logits and one INT64 index per row. No reduction proxy is implied.
        write = 8 * kernel.shape["rows"]
        read = 4 * kernel.shape["rows"] * kernel.shape["vocab"]
        return KernelEnergy(tensor_j=0., baseline_j=elapsed * rates["baseline"],
            **_memory_terms(rates, read, write, read, write, 0),
            limitations=("Logical scan traffic projected through L2 and HBM.",),
            unpriced=("argmax reduction",))
    if predictor is None:
        predictor = create_predictor(kernel.kind)
    inputs, _ = predictor.resource_input(kernel, hardware)
    if family == "GEMM":
        return dense_gemm_energy(kernel, hardware, inputs, elapsed)
    work = inputs.demand_per_resource
    notes = [f"{hardware.hardware_id} path proxies. No separate charge for XBar, warp issue or launch.",
             "Only extra compute with a matching operation or service is priced."]
    unpriced = set()
    service_j = 0.
    identified = {}
    names = set()
    for demand in inputs.compute_demands:
        for item in demand.service_demands:
            name = item.service
            if name not in _PRICED_SERVICES:
                unpriced.add(name)
                continue
            role = demand.resource_role
            if role != _TERMS[name][1]:
                raise ValueError(f"unexpected service role for {name}")
            identified[role] = identified.get(role, 0.) + item.operations
            service_j += item.operations * rates[name]
            names.add(name)
    composite = bool(names & _NORM_PAIR)
    fa3 = (family == "FLASH_ATTN" and hardware.hardware_id == "nvidia_h200"
           and kernel.launch.algorithm in ("vllm_030_fa3_sm90_gqa_observed_partial",
                "vllm_030_fa3_sm90_gqa_observed_split_partial", "vllm_030_fa3_sm90_gqa_combine_partial"))
    if fa3:
        # The FA3 native predictor exports aggregate demand without directional paths.
        # Take directions from the very same GQA source work, not from measured timings.
        from ..uni3sim.src.kernel.predictors.flash_attn import _fa3_gqa_observed_work
        traffic = _fa3_gqa_observed_work(kernel, hardware)
        read = traffic["read_bytes"]
        write = traffic["write_bytes"] + traffic["semaphore_reset_bytes"]
        if any(not math.isclose(work[role], read + write) for role in ("l2_cache", "dram")):
            raise ValueError("FA3 traffic and resource demand disagree")
        mem = _memory_terms(rates, read, write, read, write, work["smem"])
        notes.append("FA3 aggregate bytes, no cache reuse credit. Warp MMA proxies WGMMA.")
        unpriced.add("FA3 synchronization and control")
    elif composite:
        if not _NORM_PAIR <= names or kernel.variant != "add_rmsnorm":
            raise NotImplementedError("incomplete Add+RMSNorm service pair")
        notes.append("Both Add+RMSNorm microbenchmarks include memory. No extra traffic charge.")
        mem = _memory_terms(rates, 0, 0, 0, 0, 0)
    else:
        memory = _directional_memory_traffic(inputs, hardware)
        fill = kernel.variant == "elementwise" and kernel.attributes["operation"] == "fill"
        l2 = _traffic_pair(memory["l2"], work["l2_cache"], fill=fill)
        hbm = _traffic_pair(memory["hbm"], work["dram"], fill=fill)
        mem = _memory_terms(rates, *l2, *hbm, work["smem"])
        notes.append("L2 path plus HBM increments. SMEM uses equal read and write volumes.")
    tensor_j = l1_read_j = 0.
    counts = {}
    fa_ops = None
    if family == "FLASH_ATTN" and not identified and not fa3:
        fa_ops = _fa2_operations(kernel, work, notes, unpriced)
        if fa_ops is not None:
            counts.update(fa_ops)
    for role, amount in work.items():
        if not amount or role in ("dram", "l2_cache", "xbar", "smem", "warp_issue"):
            continue
        remaining = amount - identified.get(role, 0.)
        if remaining < 0:
            raise ValueError("service work exceeds aggregate resource work")
        if remaining == 0:
            continue
        if fa_ops is not None and role in ("compute_fma", "compute_sfu", "compute_reduction"):
            continue
        if role == "compute_tensor" and kernel.dtype in ("bf16", "fp16"):
            tensor_j = remaining * rates["mma_" + kernel.dtype]
        elif role == "compute_fma":
            counts.update(_arithmetic_operations(kernel, remaining, notes))
        elif role == "compute_sfu" and kernel.variant == "rmsnorm":
            counts["rsqrt"] = remaining
        elif (role == "compute_sfu" and kernel.variant == "silu"
              and kernel.launch.algorithm == "vllm_0_30_sm90_source_silu"):
            counts["exp"] = remaining
            notes.append("SiLU source SFU demand uses the measured exponential proxy.")
        elif role == "compute_sfu" and family == "FLASH_ATTN":
            counts["ex2"] = remaining
            notes.append("Unsplit softmax SFU work uses the EX2 proxy.")
        elif role == "l1_cache":
            # _vector_demand gives L1 and L2 the same write volume.
            # Only L1-only reads are disjoint from the .cg path charge.
            extra = amount - work["l2_cache"]
            if not composite and extra > 0:
                if kernel.variant in ("rmsnorm", "rotary", "rope", "paged_kv_cache"):
                    l1_read_j = extra * rates["l1_read"]
                    notes.append("L1-only reads use the hot .ca path proxy.")
                else:
                    unpriced.add("extra L1 traffic")
        elif (role == "compute_alu" and kernel.variant == "paged_kv_cache"
              and "source_bound_l2_read_warps_per_cta" in kernel.launch.parameters):
            # In vector._regular_model_body the two vec8 loops have one
            # integer increment each. The other address/control operations
            # have no individually resolved instruction counts.
            increments = 2 * (kernel.shape["element_count"] // 8)
            if increments > remaining:
                raise ValueError("KV loop increments exceed aggregate ALU work")
            counts["iadd"] = increments
            notes.append("IADD proxies the two vec8 loop increments per pack.")
            if remaining > increments:
                unpriced.add("KV address and control excluding increments")
        elif role == "compute_sfu" and kernel.variant == "paged_kv_cache":
            unpriced.add("KV integer slot div/rem")
        else:
            unpriced.add(role)
    if any(n < 0 or not math.isfinite(n) for n in counts.values()):
        raise ValueError("invalid scalar work")
    operations = tuple(sorted((key, n) for key, n in counts.items() if n))
    scalar_j = math.fsum(n * rates[key] for key, n in operations)
    if not (tensor_j + scalar_j + service_j + l1_read_j + sum(mem.values())):
        raise NotImplementedError("no priced activity for this call")
    return KernelEnergy(tensor_j=tensor_j, scalar_j=scalar_j, service_j=service_j,
                        l1_read_j=l1_read_j, operation_counts=operations, **mem,
                        baseline_j=elapsed * rates["baseline"],
                        limitations=tuple(notes), unpriced=tuple(sorted(unpriced)))
