"""Selection and model binding for semantic kernel requests."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Callable

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import (
    v41_prefill_chunks, v41_prefill_rows,
    _selected_vector_spec, fa3_logical_decode_shape, flashinfer_fp8_partition_limitation,
    DTYPE_BYTES, FP8_GROUP_QUANT_PROGRAMS, NORM_INPUT_MATERIALIZATION_FIELDS, KernelType, KernelSpec, PhysicalTransferConfig,
    UNIDENTIFIED_GEMM_OBSERVATION, UNQUANTIZED_16BIT_GEMM_DTYPES, _KDA_CHUNK_VARIANTS, _is_kda_chunk_source, kernel_variants,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config import CannGemmLaunchProgram, CannGemmTilePipelineProgram, LaunchConfig
from astermind.engine.compute.uni3sim.src.kernel.launch_config.gemm_workload import CUBLASLT129_OBSERVED_HARDWARE, TORCH213_FP16_OBSERVED_HARDWARE
from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import (BlockStageProgram, FiaCrossDomainLaunchProgram,
    IndexedRowsProgram, StripedCopyProgram, VectorCoreStageProgram)
from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import SM90_SOURCE_HARDWARE_IDS
from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import UnboundGemmLaunch
from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
    DEEPGEMM_1D2D_ALGORITHM,
    DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM,
    FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX,
    MXFP8_MARLIN_ALGORITHM,
    MXFP8_MARLIN_SOURCE_ALGORITHM,
    PER_TOKEN_GROUP_QUANT_ALGORITHM,
    PER_TOKEN_GROUP_QUANT_GROUP_SIZE,
    SGLANG_FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX,
    TRTLLM_SWAP_AB_ALGORITHM,
    VLLM027_EXPERT_QUANT, VLLM027_GROUP_CUDA, VLLM027_GROUP_TRITON,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_c128 import dsv4_c128_stage_operands
from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import (
    compiled_dsv4_marlin_launches, kimi_marlin_launch_contract, mapped_kimi_marlin_launches,
    validate_kimi_marlin_launches)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import dsv41_sparse_launch_groups
from astermind.engine.compute.uni3sim.src.kernel.launch_config.ascend_910b.flash_attn_launch import (
    _SPLIT_FUSE_RUNTIME_VARIANTS, _STANDARD_GQA_SOFTMAX_WITH_BRC,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.ascend_910b.vector_launch import CANN_COMPARE_CAST_ALGORITHMS
from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_workload import (
    has_fa3_mla_model_source,
    validate_fa3_gqa_prefill_launch,
    DENSE_FLASHMLA_030_PREFIX, DENSE_FLASHMLA_BF16_PREFIX, DENSE_FLASHMLA_PREFIXES, dense_flashmla_stage,
    FA3_COMBINE_ALGORITHM,
    FA3_DECODE_ALGORITHM,
    FA3_GQA_COMBINE_030_ALGORITHM,
    FA3_GQA_OBSERVED_030_ALGORITHM,
    FA3_GQA_OBSERVED_SPLIT_030_ALGORITHM,
    FA3_GQA_PREFILL_030_ALGORITHM,
    FA3_GQA_TMA_030_ALGORITHM,
    FA3_GQA_TMA_COMBINE_030_ALGORITHM,
    FA3_GQA_TMA_SPLIT_030_ALGORITHM,
    FA3_PREFILL_ALGORITHM,
    FA3_PREFILL_COMBINE_ALGORITHM,
    FA3_PREFILL_SPLIT_ALGORITHM,
    FA3_SPARSE_MLA_030_ALGORITHM,
    FA3_SPARSE_MLA_COMBINE_030_ALGORITHM,
    FLASHINFER_MLA_PREFILL_ALGORITHM,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.kda_launch import (
    KDA_DECODE_CONV, KDA_DECODE_RECURRENCE, KDA_OUTPUT_NORM, KDA_PREFILL_CONV, KDA_STATE_GATHER,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.kda_chunk_launch import KDA_CHUNK_ALGORITHMS
from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.moe_aux_launch import COUNT_SORT_VALID_GLOBAL_ALGORITHM
from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    K3_NOPE_GATE_VARIANTS, K3_NOPE_KEY_VARIANTS, K3_NOPE_QUERY_VARIANTS, K3_NOPE_VARIANTS,
    CANN_ROTARY_MUL_ALGORITHM,
    MACA_INDUCTOR_LLAMA_ROTARY,
    MACA_VLLM024_PAGED_KV_ALGORITHM,
    METAX_MOE_SUM_ALGORITHM,
    SM80_PARALLEL_GEMM, SM90_LINEAR_CLUSTER_GEMM, DENSE_OGS_GEMM, MASKED_OGS_GEMM, PERSISTENT_OGS_GEMM,
    MACA_PARTITIONED_GEMM,
    SM90_DEEPGEMM_BF16,
    SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER, SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
    SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
    SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER,
    SOURCE_CANN_BF16_ELEMENTWISE_DAG_PARAMETER, SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER,
    SOURCE_QK_ROPE_LOOP_PARAMETER,
    SOURCE_SCALAR_KV_LOOP_PARAMETER,
    SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import (
    dsa_decode_topk_source_route, normalize_flash_attn_execution_attributes,
    select_fa3_gqa_forward_specs, select_fa3_mla_forward_specs,
    select_bf16_sparse_tile_recipe,
    select_block_fp8_input_quant_launch, select_bounded_dsa_indexer_recipe,
    select_dsv4_decode_split_counts, select_flash_attn_copy_launches,
    select_flash_attn_forward_partition, select_flash_attn_output_fill_launches,
    select_flash_attn_setup_launches, select_fused_moe_input_quant_launch, select_fused_moe_recipe,
    select_gemm_reducer_launch, select_launch_config, select_mhc_stage_launches,
    select_source_flash_attn_partial_launch, select_vllm030_deepgemm_input_quant_launch,
    select_workload_source_launch_recipe, source_launch_function, tensor_iterator_build, torch213_wrapper_attributes,
)


COMPUTE_MODELS = ("operator_roofline", "impl_aware_roofline", "two_step")


def implementation_method(compute):
    """Both implementation-aware models bind the same concrete calls."""
    return "two_step" if compute == "impl_aware_roofline" else compute


def _transfer_method(compute):
    """Both peak models price the selected transfer without startup service."""
    return "operator_roofline" if compute == "impl_aware_roofline" else compute


@dataclass(frozen=True)
class KernelRequest:
    """Logical work and deployment inputs, before implementation selection.

    The optional execution shape describes the operand extent (for example
    CUDA Graph padding). It does not describe tiles, threads or grids.
    """

    kind: KernelType
    variant: str | None = None
    shape: Mapping[str, int] = field(default_factory=dict)
    dtype: str | None = None
    attributes: Mapping[str, object] = field(default_factory=dict)
    execution_shape: Mapping[str, int] | None = None
    deployment: Mapping[str, object] = field(default_factory=dict)
    transfer: PhysicalTransferConfig | None = None

    def __post_init__(self):
        object.__setattr__(self, "kind", KernelType.parse(self.kind))
        if self.kind in (KernelType.COMMUNICATION, KernelType.MEMCPY, KernelType.KV_OFFLOAD):
            if isinstance(self.transfer, Mapping):
                object.__setattr__(self, "transfer", PhysicalTransferConfig(**self.transfer))
            if not isinstance(self.transfer, PhysicalTransferConfig):
                raise ValueError(f"{self.kind.value} requires physical transfer configuration")
            if (self.variant is not None or self.dtype is not None or self.shape or self.attributes
                    or self.execution_shape is not None or self.deployment):
                raise ValueError(f"{self.kind.value} accepts only PhysicalTransferConfig fields")
            for name in ("shape", "attributes", "deployment"):
                if not isinstance(getattr(self, name), Mapping):
                    raise TypeError(f"KernelRequest {name} must be a mapping")
                object.__setattr__(self, name, MappingProxyType({}))
            return
        if self.transfer is not None:
            raise ValueError(f"{self.kind.value} cannot carry a transfer")
        if not isinstance(self.variant, str) or not self.variant.strip():
            raise ValueError("KernelRequest requires a variant")
        object.__setattr__(self, "variant", self.variant.strip().lower())
        if self.dtype not in DTYPE_BYTES:
            raise ValueError(f"unknown KernelRequest dtype {self.dtype!r}")
        for name in ("shape", "execution_shape", "attributes", "deployment"):
            value = getattr(self, name)
            if name == "execution_shape" and value is None:
                continue
            if not isinstance(value, Mapping):
                raise TypeError(f"KernelRequest {name} must be a mapping")
            if name in ("shape", "execution_shape") and any(
                    type(extent) is not int or extent < 0 for extent in value.values()):
                raise ValueError(f"KernelRequest {name} requires nonnegative integer extents")
            if name in ("attributes", "deployment") and any(
                    key in value for key in ("launch", "algorithm", "implementation", "injected_grid_size",
                        "injected_block_size", "observed", "observed_algorithm")):
                raise ValueError("KernelRequest cannot supply an implementation or launch")
            object.__setattr__(self, name, MappingProxyType(dict(value)))
        if self.kind is KernelType.VECTOR and self.variant in K3_NOPE_VARIANTS:
            if "stage" not in self.attributes:
                raise ValueError("K3 NoPE requires an explicit source stage")
            if self.execution_shape is not None and self.execution_shape != self.shape:
                raise ValueError("K3 NoPE requires the exact stage extent")
            if any(k not in self.attributes or self.attributes[k] != v for k, v in self.deployment.items()):
                raise ValueError("K3 NoPE deployment disagrees with its stage attributes")

    def transfer_spec(self, hardware_id):
        """Bind an explicitly routed byte transfer without choosing compute geometry."""
        if self.transfer is None:
            raise ValueError(f"{self.kind.value} has no physical transfer")
        return KernelSpec(self.kind, hardware_id, transfer=self.transfer)


@dataclass(frozen=True)
class CostModelBinding:
    model: str
    entrypoint: str
    condition: str
    applies: Callable[[KernelSpec, HWSpec], bool] | None = None
    uncovered: str | None = None
    mechanism: str | None = None

    def __post_init__(self):
        if (self.applies is None) != (self.uncovered is None):
            raise ValueError("conditional model bindings require a coverage predicate and gap description")

    def needs_rated_dram_check(self, hardware: HWSpec, compute: str | None = None) -> bool:
        """Peak bindings require a declared Roofline rate for external traffic.

        Native Two-Step C500 programs may use their independently measured
        mechanism service. Impl-Aware peak bindings must use a real rated
        Roofline peak and therefore cannot inherit that measured capacity.
        """
        router = self.entrypoint == "gpu_auxiliary_peak" and self.mechanism == "block_stage_pipeline"
        copy_peak = self is _TRANSFER_BINDINGS[KernelType.MEMCPY, "operator_roofline"]
        c500_impl_aware_peak = (
            compute == "impl_aware_roofline"
            and hardware.hardware_id == "metax_c500"
            and (self.entrypoint.endswith("_peak") or self.entrypoint == "impl_aware_roofline"))
        return ((router or copy_peak or self.entrypoint in (
                    "marlin_peak", "kda_composite_peak", "kda_child_peak", "kda_outer_peak", "fp8_expert_peak",
                    "grouped_expert_peak", "cuda_expert_aux_peak", "torch213_transfer_peak"))
                and hardware.hardware_id in SM90_SOURCE_HARDWARE_IDS
                and not hardware.has_rated_dram_bandwidth) or c500_impl_aware_peak


@dataclass(frozen=True)
class KernelImplementation:
    kind: KernelType
    variant: str
    identity: str
    evidence: str
    two_step: CostModelBinding | None
    operator_roofline: CostModelBinding | None
    two_step_gap: str | None = None
    operator_roofline_gap: str | None = None
    reduction: str | None = None
    launch_algorithms: tuple[str, ...] = ()
    hardware_ids: tuple[str, ...] = ("nvidia_h200", "nvidia_h20")
    source_stage_patterns: tuple[str, ...] = ()
    contextual_two_step: CostModelBinding | None = None
    identifies: Callable[[KernelSpec], bool] | None = None

    two_step_gap_kind: str | None = None

    def binding(self, method):
        if method in ("two_step", "impl_aware_roofline"):
            return self.two_step
        if method == "operator_roofline":
            return self.operator_roofline
        raise ValueError(f"unknown compute model {method!r}")


@dataclass(frozen=True)
class ResolvedKernel:
    """Selected call with any physical submissions inside its operator boundary."""

    spec: KernelSpec
    implementation: KernelImplementation | None
    source_launches: tuple[tuple[str, LaunchConfig | PhysicalTransferConfig], ...] = ()

    @property
    def launch(self) -> LaunchConfig | None:
        return self.spec.launch


@dataclass(frozen=True)
class KernelSelection:
    """Execution order and dependencies, indexed by launch position."""

    calls: tuple[ResolvedKernel, ...]
    dependencies: tuple[tuple[int, ...], ...]


_GAP_KINDS = {
    "implementation_undetermined": "unidentified_implementation",
    "selection_unavailable": "unidentified_implementation",
    "hardware_parameter_missing": "missing_hardware_capability",
    "model_missing": "missing_execution_stage",
    "unknown_variant": "outside_source_domain",
    "model_condition": "outside_source_domain",
    "external_memory": "external_memory_contract",
}


class Unsupported(NotImplementedError):
    def __init__(self, kind, variant, hardware_id, compute, category, condition,
                 *, dtype, shape, implementation=None, location=None, deployment=None,
                 plan_progress=None, gap_kind=None):
        self.kind = kind
        self.variant = variant
        self.hardware_id = hardware_id
        self.compute = compute
        self.category = category
        self.gap_kind = _GAP_KINDS[category] if gap_kind is None else gap_kind
        if self.gap_kind not in _GAP_KINDS.values():
            raise ValueError(f"unknown kernel gap kind {self.gap_kind!r}")
        self.condition = condition
        self.dtype = dtype
        self.shape = dict(shape)
        self.implementation = implementation
        self.location = location
        self.deployment = {} if deployment is None else dict(deployment)
        self.plan_progress = plan_progress
        progress = "" if plan_progress is None else (
            f" (plan calls completed {plan_progress['completed']}; "
            f"unchecked {plan_progress['unchecked']})")
        super().__init__(
            f"{location or 'kernel'} [{compute}, {hardware_id}] {kind.value}/{variant} "
            f"({implementation or 'implementation undetermined'}), {dtype} {self.shape}, "
            f"unsupported ({category}): {condition}{progress}")

    def at(self, location, *, plan_progress=None, compute=None):
        return type(self)(self.kind, self.variant, self.hardware_id, self.compute if compute is None else compute,
            self.category, self.condition, dtype=self.dtype, shape=self.shape, gap_kind=self.gap_kind,
            implementation=self.implementation, location=location, deployment=self.deployment,
            plan_progress=self.plan_progress if plan_progress is None else plan_progress)

    def record(self):
        return {
            "kind": self.kind.value, "variant": self.variant, "hardware_id": self.hardware_id,
            "compute": self.compute, "dtype": self.dtype, "shape": self.shape,
            "category": self.category, "condition": self.condition, "gap_kind": self.gap_kind,
            "implementation": self.implementation, "location": self.location,
            "deployment": self.deployment, "plan_progress": self.plan_progress,
        }

    @classmethod
    def from_record(cls, record):
        return cls(**{**record, "kind": KernelType.parse(record["kind"])})

    def __reduce__(self):
        return self.from_record, (self.record(),)


class OutsideSourceDomain(Unsupported, ValueError):
    """A well-formed request outside the selected source program's range."""


class MissingHardwareParameter(Unsupported, KeyError, ValueError):
    """A required hardware value is absent or unspecified in its profile."""


@dataclass(frozen=True)
class KernelCoverage:
    location: str
    selected: ResolvedKernel | None
    binding: CostModelBinding | None
    failure: Unsupported | None
    source_launches: tuple[tuple[str, LaunchConfig | PhysicalTransferConfig], ...] = ()
    source_failures: tuple[tuple[str, Unsupported], ...] = ()

    def failures(self):
        if self.source_failures:
            return tuple(failure for _, failure in self.source_failures)
        return () if self.failure is None else (self.failure,)

    def supported_calls(self):
        if _coverage_uses_source_stages(self):
            return len(self.source_launches) - len(self.source_failures)
        return int(self.binding is not None)


def _launch_record(launch: LaunchConfig | PhysicalTransferConfig | None):
    if launch is None:
        return None
    if isinstance(launch, PhysicalTransferConfig):
        return {"algorithm": launch.algorithm, "bytes": launch.bytes,
                "direction": launch.direction, "link": launch.link}
    return {
        "algorithm": launch.algorithm, "grid": launch.grid,
        "block": launch.block, "cluster": launch.cluster,
        "tiling": None if launch.tiling is None else {
            "tile_shape": dict(launch.tiling.tile_shape),
            "pipeline_depth": launch.tiling.pipeline_depth,
            "split_k": launch.tiling.split_k,
            "num_kv_splits": launch.tiling.num_kv_splits,
        },
        "parameters": dict(launch.parameters),
        "program_type": None if launch.source_program is None else type(launch.source_program).__name__,
    }


@dataclass(frozen=True)
class Preflight:
    calls: tuple[KernelCoverage, ...]
    no_op_locations: tuple[str, ...] = ()
    compute: str = "two_step"

    def for_compute(self, compute):
        """Keep the user's model name on failures from the shared physical binding."""
        if compute != "impl_aware_roofline":
            return self if self.compute == compute else replace(self, compute=compute)

        def label(failure):
            if failure is None or failure.compute != "two_step":
                return failure
            return failure.at(failure.location, compute=compute)

        return replace(self, compute=compute, calls=tuple(
            replace(call, failure=label(call.failure),
                    source_failures=tuple((role, label(error)) for role, error in call.source_failures))
            if call.failure is not None or call.source_failures else call
            for call in self.calls))

    def counts(self):
        failures = [failure for call in self.calls for failure in call.failures()]
        supported = sum(call.supported_calls() for call in self.calls)
        return {
            "checked": supported + len(failures),
            "supported": supported,
            "unsupported": len(failures),
            "affected_implementations": len({
                (failure.kind, failure.variant, failure.implementation)
                for failure in failures if failure.implementation is not None}),
            "undetermined_unsupported_calls": sum(
                failure.implementation is None for failure in failures),
        }

    def record(self):
        """Machine-readable details derived from the same resolutions as totals."""
        rows = []
        supported_implementations = set()
        supported_models = set()
        for call in self.calls:
            launch = None if call.selected is None else call.selected.launch
            implementation = None if call.selected is None else call.selected.implementation
            spec = None if call.selected is None else call.selected.spec
            uses_source_stages = _coverage_uses_source_stages(call)
            if implementation is not None and call.binding is not None and not uses_source_stages:
                supported_implementations.add((implementation.kind.value, implementation.variant,
                                                implementation.identity))
            source_rows = []
            failures_by_stage = dict(call.source_failures)
            for stage, stage_launch in call.source_launches:
                selected_stage = _source_stage_implementation(spec, stage_launch)
                failure = failures_by_stage[stage] if stage in failures_by_stage else None
                binding = None
                if uses_source_stages and failure is None:
                    binding = (_TRANSFER_BINDINGS[KernelType.MEMCPY, _transfer_method(self.compute)].model
                        if isinstance(stage_launch, PhysicalTransferConfig) else call.binding.model)
                    supported_models.add(binding)
                    if selected_stage is not None:
                        supported_implementations.add((selected_stage.kind.value, selected_stage.variant,
                                                        selected_stage.identity))
                source_rows.append({"stage": stage, "launch": _launch_record(stage_launch),
                    "identity": None if selected_stage is None else selected_stage.identity,
                    "model": binding, "failure": None if failure is None else failure.record()})
            if call.binding is not None and not uses_source_stages:
                supported_models.add(call.binding.model)
            rows.append({
                "location": call.location,
                "kernel": None if spec is None else {
                    "kind": spec.kind.value, "variant": spec.variant, "dtype": spec.dtype,
                    "hardware_id": spec.hardware_id, "shape": dict(spec.shape),
                },
                "identity": None if implementation is None else implementation.identity,
                "model": None if call.binding is None else call.binding.model,
                "mechanism": None if call.binding is None else (call.binding.mechanism or call.binding.model),
                "binding_scope": None if call.binding is None else _binding_scope(spec, call.binding, implementation),
                "launch": _launch_record(launch),
                "transfer": None if spec is None else _launch_record(spec.transfer),
                "source_launches": source_rows,
                "failure": None if call.failure is None else call.failure.record(),
            })
        return {
            "counts": self.counts(),
            "calls": rows,
            "pricing_boundaries": len(self.calls),
            "selected_compute_submissions": sum(
                sum(isinstance(stage_launch, LaunchConfig) for _, stage_launch in call.source_launches)
                if call.source_launches else int(call.selected is not None and call.selected.launch is not None
                    and not _is_sm80_marlin_aggregate(call.selected.spec))
                for call in self.calls),
            "distinct_supported_models": len(supported_models),
            "supported_implementations": [
                {"kind": kind, "variant": variant, "identity": identity}
                for kind, variant, identity in sorted(supported_implementations)],
            "no_op_locations": list(self.no_op_locations),
        }


def _coverage_uses_source_stages(call: KernelCoverage) -> bool:
    if call.binding is None or not call.source_launches:
        return False
    return _binding_scope(call.selected.spec, call.binding, call.selected.implementation) == "source_stage_plan"


def _binding_scope(spec, binding, implementation):
    if binding is _TYPED_MATERIALIZATION:
        return "analytical_materialization"
    if binding is _GREEDY_SCAN:
        return "analytical_sampler_memory"
    if _is_index_reuse(spec):
        return "zero_work_alias"
    if spec.transfer is not None:
        return "transfer"
    if binding.entrypoint in ("roofline_source_stages", "marlin_peak", "kda_composite_peak") or (
            (_is_v41_sparse_plan(spec) or _is_v4_marlin_plan(spec)) and binding.entrypoint == "two_step"):
        return "source_stage_plan"
    if binding.entrypoint == "roofline_without_launch":
        return "variant"
    if implementation is not None or binding.mechanism is not None and spec.launch is not None:
        return "kernel"
    if spec.source_launches is not None:
        return "source_stage_plan"
    return "variant"


_GEMM_TWO_STEP = CostModelBinding("GEMMPredictor.two_step", "two_step", "Bound vLLM 0.30 SM90 BF16 GateLinear operands")
_GEMM_ROOFLINE = CostModelBinding("GEMMPredictor.operator_roofline", "operator_roofline", "Bound vLLM 0.30 SM90 BF16 GateLinear operands")
_GATE_SOURCE = "vLLM 0.30 ll_bf16.py SM90 dispatch"
GATE_DOTPROD = KernelImplementation(KernelType.GEMM, "gemm",
    "vllm030_ll_bf16_dotprod", _GATE_SOURCE, _GEMM_TWO_STEP, _GEMM_ROOFLINE)
GATE_CLUSTER_SPLITK = KernelImplementation(KernelType.GEMM, "gemm",
    "vllm030_ll_bf16_cluster_splitk", _GATE_SOURCE, _GEMM_TWO_STEP, _GEMM_ROOFLINE,
    reduction="intra_cluster")
CUDA129_EXTERNAL_BF16 = KernelImplementation(KernelType.GEMM, "gemm",
    "h200_cublaslt129_bf16_external_aggregate_gemm",
    "CUDA 12.9 cuBLASLt external FP32 partial output and separately observed reducer",
    CostModelBinding("GEMMPredictor.two_step", "two_step",
        "Configured split count with modeled FP32 partial writes; "
        "native K partitions and the partial-buffer ABI remain unbound"),
    CostModelBinding("GEMMPredictor.operator_roofline", "operator_roofline", "Released BF16 grid-only external-reduction shapes"),
    reduction="external", hardware_ids=CUBLASLT129_OBSERVED_HARDWARE)
CUDA129_EXTERNAL_BF16_REDUCER = KernelImplementation(KernelType.VECTOR, "gemm_reduce",
    "h200_cublaslt129_bf16_external_aggregate_reduce",
    "CUDA 12.9 cuBLASLt FP32 external partial reducer dispatch",
    CostModelBinding("VectorPredictor.two_step", "two_step",
        "Configured split count with modeled FP32 partial reads, additions and a 16-bit output write; "
        "the native partial-buffer ABI and CTA schedule remain unbound"),
    CostModelBinding("VectorPredictor.operator_roofline", "operator_roofline", "Released BF16 external FP32 partial layouts"),
    hardware_ids=CUBLASLT129_OBSERVED_HARDWARE)
CUDA131_EXTERNAL_FP16 = replace(CUDA129_EXTERNAL_BF16,
    hardware_ids=TORCH213_FP16_OBSERVED_HARDWARE,
    identity="h200_vllm030_torch213_fp16_external_aggregate_gemm",
    evidence="Torch 2.13 CUDA 13.1 cuBLAS GEMM with a separate FP32 partial reducer",
    operator_roofline=replace(CUDA129_EXTERNAL_BF16.operator_roofline, condition="Declared FP16 operands and modeled FP32 partial outputs"))
CUDA131_EXTERNAL_FP16_REDUCER = replace(CUDA129_EXTERNAL_BF16_REDUCER,
    hardware_ids=TORCH213_FP16_OBSERVED_HARDWARE,
    identity="h200_vllm030_torch213_fp16_external_aggregate_reduce",
    evidence="Torch 2.13 CUDA 13.1 cuBLAS FP32 external partial reducer",
    operator_roofline=replace(CUDA129_EXTERNAL_BF16_REDUCER.operator_roofline, condition="Modeled FP32 partial reads and final FP16 stores"))


def _physical_implementation(kind, variant, identity, evidence, condition, *,
                             launch_algorithms=(), hardware_ids=("nvidia_h200", "nvidia_h20"),
                             two_step_applies=None, two_step_uncovered=None, identifies=None):
    predictor = {
        KernelType.GEMM: "GEMMPredictor",
        KernelType.VECTOR: "VectorPredictor",
        KernelType.FLASH_ATTN: "FlashAttentionPredictor",
        KernelType.KV_CACHE: "KVCacheUpdatePredictor",
        KernelType.FUSED_MOE: "FusedMoEPredictor",
    }[kind]
    return KernelImplementation(kind, variant, identity, evidence,
        CostModelBinding(predictor + ".two_step", "two_step", condition, two_step_applies, two_step_uncovered),
        CostModelBinding(predictor + ".operator_roofline", "operator_roofline", condition),
        launch_algorithms=launch_algorithms, hardware_ids=hardware_ids, identifies=identifies)


H200_BF16_TILED = _physical_implementation(KernelType.GEMM, "gemm",
    "h200_bf16_tiled_reference", "analytical_cublas_tiling and shape-derived CTA grid",
    "H200 explicit unbiased BF16 tile reference, BF16 or FP32 output",
    launch_algorithms=("cublas_analytical_gemm:gemm", "cublas_analytical_gemm:bf16_fp32"))
H200_BF16_BATCHED_TILED = _physical_implementation(KernelType.GEMM, "batched_gemm",
    "h200_bf16_batched_tiled_reference", "analytical_cublas_tiling with independent batch grid axis",
    "H200 explicit BF16 batched tile reference and declared operand layouts",
    launch_algorithms=("cublas_analytical_gemm:batched_gemm",))
H200_MXFP8_MARLIN = _physical_implementation(KernelType.GEMM, "gemm",
    "h200_marlin_mxfp8_group32", "SM90 Marlin W8A16 compiled template selection",
    "SM90 BF16 activation with declared MXFP8 group32 weights",
    launch_algorithms=(MXFP8_MARLIN_ALGORITHM, MXFP8_MARLIN_SOURCE_ALGORITHM))
H200_DEEPGEMM = _physical_implementation(KernelType.GEMM, "gemm",
    DEEPGEMM_1D2D_ALGORITHM, "DeepGEMM SM90 get_best_config and fp8_gemm_nt",
    "SM90 block-scaled FP8 1D2D operand contract")
H200_DEEPGEMM_BATCHED = _physical_implementation(KernelType.GEMM, "batched_gemm",
    DEEPGEMM_FP8_EINSUM_BATCHED_ALGORITHM, "DeepGEMM SM90 fp8_einsum over local groups",
    "SM90 BHR,HDR->BHD group128 operand contract")
H200_TRTLLM_FP8 = _physical_implementation(KernelType.GEMM, "gemm",
    TRTLLM_SWAP_AB_ALGORITHM, "FlashInfer TensorRT-LLM fp8_gemm_run swapAB dispatch",
    "SM90 BF16 input quantized to FP8 by separate scale_1x128 launch")
H200_FP8_QUANTIZER = _physical_implementation(KernelType.VECTOR, "fp8_group_quant",
    PER_TOKEN_GROUP_QUANT_ALGORITHM, "vLLM per_token_group_quant_8bit CUDA dispatch",
    "H200 supported group128 quantizer launch and BF16 source operands")
H200_DEEPGEMM_INPUT_QUANTIZER = _physical_implementation(KernelType.VECTOR, "fp8_group_quant",
    "vllm_0_30_sm90_deepgemm_group128_cuda_reference",
    "vLLM dynamic group128 CUDA quantizer writes the column-major FP32 activation scale",
    "Contiguous BF16 activations using the matched DeepGEMM CUDA wrapper")
H200_VLLM027_QUANTIZERS = tuple(
    _physical_implementation(KernelType.VECTOR, "fp8_group_quant", algorithm,
        "vLLM 0.27.1 per_token_group_quant_fp8 with column-major FP32 scales",
        condition, hardware_ids=("nvidia_h200",))
    for algorithm, condition in (
        (VLLM027_GROUP_CUDA, "Contiguous BF16 group128 CUDA producer"),
        (VLLM027_GROUP_TRITON, "Strided BF16 rows with contiguous groups, one Triton warp per group")))


def _has_deepgemm_scale_alignment(spec, hardware):
    del hardware
    return "deepgemm_scale_alignment" in spec.attributes and spec.attributes["deepgemm_scale_alignment"] is True


def _has_fp32_copy_layout(spec, hardware):
    return _has_deepgemm_scale_alignment(spec, hardware) or "torch213_copy_views" in spec.attributes


_SM90_FP32_COPY_DECLARATIONS = (
    _physical_implementation(KernelType.VECTOR, "gather", "deepgemm_sm90_transpose_single_fp32_scale",
        "DeepGEMM e1f418c2 single-column scale transpose",
        "FP32 scale aligned for the selected TMA GEMM and a separately materialized output",
        two_step_applies=_has_deepgemm_scale_alignment,
        two_step_uncovered="The launch requires the DeepGEMM scale layout and shape"),
    _physical_implementation(KernelType.VECTOR, "gather", "pytorch_2_13_sm90_strided_copy_fp32",
        "ATen CUDA strided FP32 direct-copy TensorIterator dispatch",
        "DeepGEMM scale alignment or FP32 views with aligned row slices",
        two_step_applies=_has_fp32_copy_layout,
        two_step_uncovered="The FP32 copy needs a scale layout or two declared strided views"),
)


def _has_matrix_tiles(spec, hardware):
    del hardware
    return spec.launch.tiling is not None


def _is_tiled_observation(spec):
    return spec.launch.tiling is not None


def _has_observed_sm90_reducer(spec, hardware):
    parameters = spec.launch.parameters
    return (hardware.kernel_memory_model == "gpu_mshr" and spec.attributes["split_k"] > 1
            and "split_k_count_observed" not in parameters
            and {"split_k_partial_bytes_per_element", "split_k_partial_dram_bytes_per_element"}.issubset(parameters)
            and parameters["split_k_partial_bytes_per_element"] == 4.0
            and parameters["split_k_partial_dram_bytes_per_element"] in (0.0, 4.0))


def _has_cann_matrix_program(spec, hardware):
    del hardware
    return isinstance(spec.launch.source_program, (CannGemmLaunchProgram, CannGemmTilePipelineProgram))


# The resource search constructs reference programs. Their physical ABIs
# reuse the existing cost models without claiming a vendor dispatch identity.
_PACKED_GPU_GEMM_DECLARATIONS = (
    _physical_implementation(KernelType.GEMM, "gemm", SM90_DEEPGEMM_BF16,
        "DeepGEMM SM90 BF16 with a controlled M/N tile proposal and merged device stages",
        "Normal packed NT, one persistent block per SM, whole device K panels and no multicast",
        hardware_ids=("nvidia_h200",), identifies=lambda spec: spec.dtype == "bf16",
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM90 DeepGEMM tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "triton_dense_ogs",
        "vLLM 0.30.0 non-persistent OGS with an eight-row band and interleaved K panels",
        "Single expert, whole packed 16-bit tiles, no gather, scales, bias or activation",
        hardware_ids=("nvidia_a800", "nvidia_h200"),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing dense OGS tile"),
    _physical_implementation(KernelType.GEMM, "gemm", PERSISTENT_OGS_GEMM,
        "vLLM 0.30.0 persistent single-expert OGS with TMA descriptor loads and stores",
        "One block per SM and a strided traversal of at least two complete waves",
        hardware_ids=("nvidia_h200",),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing persistent OGS tile"),
    *(_physical_implementation(KernelType.GEMM, "gemm", algorithm,
        "Controlled OGS with predicated row loads" + (" and column loads" if algorithm == "triton_masked_ogs" else ""),
        "Single expert, unwrapped 16-bit loads, whole K panels and predicated stores",
        hardware_ids=("nvidia_a800", "nvidia_h200"),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing masked OGS tile")
      for algorithm in sorted(MASKED_OGS_GEMM)),
    _physical_implementation(KernelType.GEMM, "gemm", "sm80_mma_reference",
        "CUTLASS 4.5 SM80 m16n8k16 and Identity8 raster",
        "Transposed packed 16-bit output and aligned panels", hardware_ids=("nvidia_a800",),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM80 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm80_balanced_reference",
        "CUTLASS 4.5 SM80 horizontal or identity grid with balanced whole panels",
        "Packed inputs and optional independent FP32 planes",
        hardware_ids=("nvidia_a800",), identifies=lambda spec: spec.dtype in ("fp16", "bf16"),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM80 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm80_direct_store_reference",
        "CUTLASS 4.5 SM80 horizontal grid and register-to-output pairs",
        "FP32 accumulators converted to packed FP16 after one whole K range",
        hardware_ids=("nvidia_a800",), identifies=lambda spec: spec.dtype == "fp16",
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM80 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm80_paired_in_place_reference",
        "CUTLASS 4.5 SM80 direct pair stores with ordered FP16 updates",
        "Balanced whole panels, intermediate rounding and pre-zeroed tile semaphores",
        hardware_ids=("nvidia_a800",), identifies=lambda spec: spec.dtype == "fp16",
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM80 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm80_paired_planes_reference",
        "CUTLASS 4.5 SM80 direct pair stores to independent partial matrices",
        "Packed FP16 or FP32 planes, followed by a vector reduction",
        hardware_ids=("nvidia_a800",), identifies=lambda spec: spec.dtype == "fp16",
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM80 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm80_serial_split_k_reference",
        "CUTLASS 4.5 SM80 horizontal grid with ordered FP16 or BF16 writes",
        "Balanced whole panels, intermediate rounding and pre-zeroed tile semaphores",
        hardware_ids=("nvidia_a800",), identifies=lambda spec: spec.dtype in ("fp16", "bf16"),
        two_step_applies=_has_matrix_tiles,
        two_step_uncovered="Missing SM80 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm80_parallel_split_k_reference",
        "CUTLASS 4.5 SM80 horizontal grid with balanced parallel partitions",
        "Independent packed output-type or FP32 partial matrices",
        hardware_ids=("nvidia_a800",), identifies=lambda spec: spec.dtype in ("fp16", "bf16"),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM80 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm90_cooperative_reference",
        "CUTLASS 4.5 SM90 cooperative warp groups, TMA and persistent clusters",
        "Transposed packed 16-bit output and aligned panels", hardware_ids=("nvidia_h200",),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM90 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm90_pingpong_reference",
        "CUTLASS 4.5 SM90 Pingpong warp groups with direct output",
        "Static two-dimensional clusters, uniform K slices and optional FP32 planes",
        hardware_ids=("nvidia_h200",), identifies=lambda spec: spec.dtype in ("fp16", "bf16"),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM90 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "sm90_cooperative_direct_reference",
        "CUTLASS 4.5 SM90 cooperative warp groups with direct output",
        "Two groups partition the output tile, with optional uniform FP32 planes",
        hardware_ids=("nvidia_h200",), identifies=lambda spec: spec.dtype in ("fp16", "bf16"),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM90 tile"),
    *(_physical_implementation(KernelType.GEMM, "gemm", name,
        "SM90 direct output with one-dimensional physical clusters",
        "Static rank decoding for TMA, stage release and tile scheduling",
        hardware_ids=("nvidia_h200",), identifies=lambda spec: spec.dtype in ("fp16", "bf16"),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing SM90 tile")
      for name in SM90_LINEAR_CLUSTER_GEMM.values()),
    _physical_implementation(KernelType.GEMM, "gemm", "maca_wave_mma_reference",
        "MACA 3.7.2 wave64 BF16 fragments and independent accumulator sweep",
        "Packed BF16 operands with double buffering", hardware_ids=("metax_c500",),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing wave64 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "maca_wave_staged_reference",
        "Wave64 BF16 matrix fragments with 128-bit vector transfers",
        "One shared operand pair and one prefetched register pair", hardware_ids=("metax_c500",),
        identifies=lambda spec: spec.dtype == "bf16", two_step_applies=_has_matrix_tiles,
        two_step_uncovered="Missing wave64 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "maca_wave_exchange_reference",
        "Wave64 BF16 matrix fragments with 128-bit vector transfers",
        "Two register pairs with a shared K16 exchange", hardware_ids=("metax_c500",),
        identifies=lambda spec: spec.dtype == "bf16", two_step_applies=_has_matrix_tiles,
        two_step_uncovered="Missing wave64 tile"),
    _physical_implementation(KernelType.GEMM, "gemm", "resource_gpu_tiled",
        "Direct CTA raster, four cooperating warps or waves, double-buffered packed operands",
        "Packed 16-bit operands and equal, integral K panels",
        hardware_ids=("nvidia_a800", "nvidia_h200", "metax_c500"),
        two_step_applies=_has_matrix_tiles, two_step_uncovered="Missing reference tile"),
)
# These implementations specify a physical block and grid even when their
# persistent scheduler visits more output tiles than there are blocks.
PACKED_GPU_GEMM_ALGORITHMS = frozenset(impl.identity for impl in _PACKED_GPU_GEMM_DECLARATIONS)

_RESOURCE_MATRIX_DECLARATIONS = (
    *_PACKED_GPU_GEMM_DECLARATIONS,
    _physical_implementation(KernelType.GEMM, "gemv", "resource_warp_dot",
        "One warp reduces each packed row dot product", "One contiguous vector and packed weights",
        hardware_ids=("nvidia_a800", "nvidia_h200")),
    _physical_implementation(KernelType.GEMM, "gemv", "resource_wave_dot",
        "One wave reduces each packed row dot product", "One contiguous vector and packed weights",
        hardware_ids=("metax_c500",)),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "resource_fp32_reduce",
        "One thread sums the partial planes for one output",
        "Separate FP32 partial buffer and packed 16-bit output",
        hardware_ids=("nvidia_a800", "nvidia_h200", "metax_c500")),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "strided_fp32_reduce",
        "One warp or wave per output row segment with a grid-stride row loop",
        "FP32 partial planes and one packed 16-bit output",
        hardware_ids=("nvidia_a800", "nvidia_h200", "metax_c500")),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "input_line_fp32_reduce",
        "One 128-byte FP32 row segment per 32 lanes with a grid-stride row loop",
        "Packed FP32 planes and one 16-bit output per valid lane",
        hardware_ids=("nvidia_a800", "nvidia_h200", "metax_c500")),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "ogs_row_fp32_reduce",
        "One warp or wave per output row, iterating over 512-column tiles",
        "Ordered FP32 plane sum and packed 16-bit output, no routing or scaling",
        hardware_ids=("nvidia_a800", "nvidia_h200", "metax_c500")),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "sm80_strided_output_reduce",
        "One warp per 32 columns with a grid-stride row loop",
        "FP16 or BF16 planes summed in order in FP32 and converted to the output type",
        hardware_ids=("nvidia_a800",)),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "sm80_vector_split_k_reduce",
        "CUTLASS 4.5 ReduceSplitK with eight output elements per thread",
        "Output-type or FP32 planes reduced into packed FP16 or BF16",
        hardware_ids=("nvidia_a800",), identifies=lambda spec: spec.dtype in ("fp16", "bf16")),
    _physical_implementation(KernelType.GEMM, "gemm", "cube_asw_reference",
        "CANN 8.5.1 MatMulV3 ASW macro tile, L2 regions and snake traversal",
        "BF16 whole K64 panels with a full region worker grid", hardware_ids=("ascend_910b",),
        two_step_applies=_has_cann_matrix_program, two_step_uncovered="Missing ASW region program"),
    _physical_implementation(KernelType.GEMM, "gemm", "resource_cube_tiled",
        "Rectangular persistent AIC worker partition, joint A and B L1 panel",
        "BF16 Cube program with explicit worker traversal and buffering",
        hardware_ids=("ascend_910b",), two_step_applies=_has_cann_matrix_program,
        two_step_uncovered="Missing reference worker program"),
)


_CUBLAS_MATRIX_DECLARATIONS = (
    *(
        _physical_implementation(KernelType.GEMM, variant, "cublaslt_tiled_gemm",
            "cuBLASLt tiled GEMM dispatch and CTA raster or declared tile reference",
            "Unquantized operands with a validated CTA tile and split layout",
            launch_algorithms=algorithms, hardware_ids=hardware_ids,
            two_step_applies=_has_matrix_tiles,
            two_step_uncovered="The launch does not identify the CTA tile or K partition")
        for variant, hardware_ids, algorithms in (
            ("gemm", ("nvidia_a800", "nvidia_h200", "nvidia_h20"),
                ("nvidia_cublaslt_gemm", "cublas_analytical_gemm", "cublaslt_injected_gemm")),
            ("batched_gemm", ("nvidia_a800",),
                ("nvidia_cublaslt_gemm", "nvidia_cublaslt_gemm:batched_gemm",
                    "cublaslt_injected_gemm:batched_gemm", "cublas_analytical_gemm:batched_gemm")),
            ("moe_router", ("nvidia_a800", "nvidia_h200", "nvidia_h20"),
                ("nvidia_cublaslt_gemm", "nvidia_cublaslt_gemm:moe_router",
                    "cublaslt_injected_gemm:moe_router", "cublas_analytical_gemm:moe_router")),
        )
    ),
    _physical_implementation(KernelType.GEMM, "gemv", "cublas_simt_gemv",
        "cuBLAS GEMV SIMT reduction dispatch and analytical one-row kernel geometry",
        "Unquantized matrix-vector operands and the selected row reduction",
        launch_algorithms=("nvidia_cublas_gemv", "cublas_analytical_gemv", "cublaslt_injected_gemv"),
        hardware_ids=("nvidia_a800", "nvidia_h200", "nvidia_h20")),
    _physical_implementation(KernelType.GEMM, "gemm", "sm90_cublaslt129_tiled_dense",
        "CUDA 12.9 cuBLASLt retained main launch with independently recorded CTA tile and split facts",
        "The tiled-grid observation establishes tile, K partition and pipeline inputs",
        launch_algorithms=("h200_cublaslt129_injected_gemm",), identifies=_is_tiled_observation,
        hardware_ids=CUBLASLT129_OBSERVED_HARDWARE),
    _physical_implementation(KernelType.GEMM, "moe_router", "vllm_dsv3_router_gemm_float_out",
        "vLLM DSV3 router BF16-input and FP32-output SIMT dispatch",
        "Declared small-row SIMT block and vector accumulator reduction"),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "cublaslt_split_k_reduce",
        "cuBLASLt external splitKreduce and separate FP32 or output-width partial buffer",
        "Known split count, output mapping, partial width and reducer launch",
        launch_algorithms=("observed_gemm_aux:gemm_reduce", "logical_gemm_aux:gemm_reduce"),
        hardware_ids=("nvidia_a800",)),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "sm90_cublaslt_fp32_split_k_reduce",
        "Observed SM90 cuBLAS reduction with explicit FP32 partial buffers and actual split count",
        "Separate FP32 partial reads, reduction dependency and final output stores",
        launch_algorithms=("observed_gemm_aux:gemm_reduce", "logical_gemm_aux:gemm_reduce"),
        two_step_applies=_has_observed_sm90_reducer,
        two_step_uncovered="The reducer lacks the actual split count and FP32 partial-output ABI"),
)
_MCBLAS_MATRIX_DECLARATIONS = (
    _physical_implementation(KernelType.GEMM, "gemm", "mcblas_tiled_gemm",
        "mcBLAS MACA aligned and unaligned tiled BF16 dispatch and declared analytical tile reference",
        "Unquantized operands with a validated CTA tile and split layout",
        launch_algorithms=("metax_mcblas_gemm", "mcblas_analytical_gemm"),
        hardware_ids=("metax_c500",), two_step_applies=_has_matrix_tiles,
        two_step_uncovered="The observed MACA launch does not establish its CTA tile"),
    _physical_implementation(KernelType.GEMM, "gemv", "mcblas_gemv",
        "mcBLAS wave/workgroup GEMV dispatch and exact selected launch",
        "Unquantized matrix-vector operands with the selected workgroup geometry",
        launch_algorithms=("metax_mcblas_gemv", "mcblas_injected_gemm:gemm"),
        hardware_ids=("metax_c500",)),
    _physical_implementation(KernelType.VECTOR, "gemm_reduce", "mcblas_dev_dst_elementwise_add",
        "mcBLAS DevDstElementwiseAdd consumes the main launch's FP32 DRAM partials",
        "Known split count, FP32 partials and 32x16 output tiles",
        launch_algorithms=("observed_mcblas_gemm_aux:gemm_reduce", "logical_gemm_aux:gemm_reduce"),
        hardware_ids=("metax_c500",)),
)
_CANN_MATRIX_DECLARATIONS = (
    *(
        _physical_implementation(KernelType.GEMM, variant, algorithm, evidence,
            "Typed CANN launch program with AIC worker and tile traversal",
            hardware_ids=("ascend_910b",), two_step_applies=_has_cann_matrix_program,
            two_step_uncovered="The launch needs a typed CANN worker, tile and workspace program")
        for variant, algorithm, evidence in (
            *((variant, "ascend_cann_matmul", "CANN MatMulV2/V3 persistent AIC tile traversal")
              for variant in ("gemm", "gemv")),
            ("gemm", "cann_matmul_v3_deterministic_split_k", "MatMulV3 tiling key 65584, mixed AIC/AIV split-K"),
            ("gemm", "cann_matmul_v3_single_core_split_k", "MatMulV3 tiling key 65632, single-core split-K"),
        )
    ),
    _physical_implementation(KernelType.GEMM, "gemv", "cann_aic_matmul_vector",
        "CANN single-row MatMulV3 selector with AIC tile geometry",
        "The selected AIC tile retains the one-row matrix-vector operands",
        launch_algorithms=("cann_matmul_v3", "ascend_cann_gemv"), hardware_ids=("ascend_910b",)),
)


_SM90_DENSE_FLASHMLA = tuple(
    KernelImplementation(KernelType.FLASH_ATTN, "mla_decode", prefix + name,
        f"vLLM {version} pinned FlashMLA SM90 dense_decode.h, splitkv_mla.cuh and combine.cu",
        CostModelBinding("FlashAttentionPredictor.dense_flashmla_two_step", "dense_flashmla_two_step",
            "Native CTA work by scheduled KV partition and packed query/head tile"),
        CostModelBinding("FlashAttentionPredictor.dense_flashmla_roofline", "dense_flashmla_roofline",
            "The selected stage's matrix work and global traffic"),
        launch_algorithms=tuple(prefix + alias for alias in aliases), hardware_ids=devices)
    for prefix, version, devices in (
        (DENSE_FLASHMLA_BF16_PREFIX, "0.27.1", ("nvidia_h200",)),
        (DENSE_FLASHMLA_030_PREFIX, "0.30.0", ("nvidia_h200", "nvidia_h20")),
    )
    for name, aliases in (
        ("metadata", ("metadata",)),
        ("bf16_main", ("bf16_single_query", "bf16_causal")),
        ("combine_bf16", tuple(f"combine_bf16_s{width}" for width in (32, 64, 96, 128, 160))),
    )
)

H200_FA3_PREFILL = _physical_implementation(KernelType.FLASH_ATTN, "mla_prefill",
    "sm90_fa3_expanded_mla_prefill", "FA3 run_mha_fwd_<90,bf16,192,128> source dispatch",
    "Expanded 192/128 MLA operands and the selected varlen split regime",
    launch_algorithms=(FA3_PREFILL_ALGORITHM, FA3_PREFILL_SPLIT_ALGORITHM))
H200_FA3_DECODE = _physical_implementation(KernelType.FLASH_ATTN, "mla_decode",
    FA3_DECODE_ALGORITHM, "FA3 run_mha_fwd_<90,bf16,64,512> latent and rotary views",
    "Absorbed BF16 MLA, including valid graph-padded source captures")
H200_FA3_SPARSE_MLA = _physical_implementation(KernelType.FLASH_ATTN, "mla_decode",
    FA3_SPARSE_MLA_030_ALGORITHM, "FA3 page-size-one sparse MLA wrapper and physical block table ABI",
    "BF16 latent and rotary source with declared valid physical-index extents")
H200_FA3_COMBINE = _physical_implementation(KernelType.FLASH_ATTN, "combine",
    "sm90_fa3_varlen_split_combine", "hopper/flash_fwd_combine_kernel.h shared varlen reducer",
    "Known SM90 variable-length FP32 partial-O/LSE layouts and launch scheduler",
    launch_algorithms=(FA3_COMBINE_ALGORITHM, FA3_PREFILL_COMBINE_ALGORITHM,
        FA3_GQA_COMBINE_030_ALGORITHM, FA3_GQA_TMA_COMBINE_030_ALGORITHM, FA3_SPARSE_MLA_COMBINE_030_ALGORITHM))
H200_FA3_GQA_PREFILL = _physical_implementation(KernelType.FLASH_ATTN, "prefill",
    "sm90_fa3_varlen_gqa_prefill", "FA3 cuda varlen GQA prefill template with ordinary asynchronous operand ingress",
    "BF16 fresh/expanded GQA varlen and supported source observations",
    launch_algorithms=(FA3_GQA_PREFILL_030_ALGORITHM, FA3_GQA_OBSERVED_030_ALGORITHM,
        FA3_GQA_OBSERVED_SPLIT_030_ALGORITHM))
H200_FA3_GQA_TMA_PREFILL = _physical_implementation(KernelType.FLASH_ATTN, "prefill",
    "sm90_fa3_paged_tma_gqa_prefill", "FA3 paged TMA branch with page-aligned bulk operand copy",
    "Bound BF16 paged TMA varlen calls and a legal page extent",
    launch_algorithms=(FA3_GQA_TMA_030_ALGORITHM, FA3_GQA_TMA_SPLIT_030_ALGORITHM))
H200_FA3_GQA_DECODE = replace(H200_FA3_GQA_PREFILL, variant="decode",
    launch_algorithms=(FA3_GQA_OBSERVED_030_ALGORITHM, FA3_GQA_OBSERVED_SPLIT_030_ALGORITHM))
H200_FA3_GQA_TMA_DECODE = replace(H200_FA3_GQA_TMA_PREFILL, variant="decode")
H200_FLASHINFER_PAGED_MLA = _physical_implementation(KernelType.FLASH_ATTN, "mla_absorbed_prefill",
    FLASHINFER_MLA_PREFILL_ALGORITHM, "FlashInfer hopper scheduler.cuh MLAPlan persistent kernel",
    "Absorbed MLA with in-kernel grid-synchronized merge")
H200_FLASHINFER_PAGED_MLA_DECODE = replace(H200_FLASHINFER_PAGED_MLA, variant="mla_decode")
H200_FA3_PREPARE = _physical_implementation(KernelType.VECTOR, "fa3_prepare_varlen",
    "vllm_fa3_prepare_varlen_num_blocks", "FA3 prepare_varlen_num_blocks_kernel",
    "H200 varlen INT32 scheduling metadata with declared static split bound")


def _has_sm80_attention_schedule(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import has_sm80_attention_schedule
    return has_sm80_attention_schedule(spec, hardware)


def _has_metax_attention_schedule(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import has_metax_attention_schedule
    return has_metax_attention_schedule(spec, hardware)


def _has_cann_attention_schedule(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import has_cann_attention_schedule
    return has_cann_attention_schedule(spec, hardware)


def _has_fa2_framework_copy_program(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_tensor_iterator_copy_task_service

    return spec.attributes["operation"] == "copy" and has_tensor_iterator_copy_task_service(spec, hardware)


def _has_fa2_framework_fill_program(spec, hardware):
    del hardware
    return spec.attributes["operation"] == "fill"


_ORDINARY_ATTENTION_DECLARATIONS = (
    _physical_implementation(KernelType.VECTOR, "elementwise", "fa3_semaphore_reset",
        "FA3 source resets the precomputed scheduler semaphore after unsplit execution",
        "One INT32 zero write with the source wrapper's selected launch"),
    _physical_implementation(KernelType.VECTOR, "elementwise",
        "flash_attention_output_fill", "Source-selected framework output-buffer fill before FA2",
        "A separate dense output fill with its selected CTA and element count",
        hardware_ids=("nvidia_a800", "metax_c500"),
        launch_algorithms=("observed_flash_attention_output_fill:elementwise",),
        two_step_applies=_has_fa2_framework_fill_program,
        two_step_uncovered="The selected output initialization requires its nullary fill operation"),
    _physical_implementation(KernelType.VECTOR, "elementwise",
        "sm80_fa2_tensoriterator_copy", "ATen CUDA direct_copy_kernel_cuda for FA2 or grouped-strided Norm inputs",
        "A source-bound tensor rank and a separate TensorIterator copy submission",
        hardware_ids=("nvidia_a800",), launch_algorithms=("observed_flash_attention_copy:elementwise",
            "observed_norm_input_materialization_copy:elementwise"),
        two_step_applies=_has_fa2_framework_copy_program,
        two_step_uncovered="The framework copy requires its TensorIterator task mapping within the qualified launch domain"),
    *(
        _physical_implementation(KernelType.FLASH_ATTN, phase, algorithm, evidence,
            "Bound FA2 CTA classes with the selected cache layout",
            hardware_ids=("nvidia_a800",), two_step_applies=_has_sm80_attention_schedule,
            two_step_uncovered=(
                "The FA2 decode launch lacks a complete source CTA program for its active and masked slots"
                if phase == "decode" and algorithm == "vllm_flash_attn_splitkv"
                else "The FA2 launch lacks a complete source CTA or reducer program"))
        for phase, algorithm, evidence in (
            *((phase, "flash_attn_dense", "FA2 SM80 contiguous dense forward")
                for phase in ("prefill", "decode")),
            *((phase, "flash_attn_splitkv", "FA2 SM80 contiguous split-KV forward")
                for phase in ("prefill", "decode")),
            *((phase, "vllm_flash_attn_splitkv", "FA2 SM80 paged split-KV forward")
                for phase in ("prefill", "decode")),
            ("combine", "flash_attn_splitkv_combine", "FA2 SM80 separate FP32 O/LSE combine"),
        )
    ),
    *(
        _physical_implementation(KernelType.FLASH_ATTN, phase, algorithm, evidence,
            "Grouped MLA source tiles and split scratch with the complete CTA program",
            hardware_ids=("nvidia_a800",), two_step_applies=_has_sm80_attention_schedule,
            two_step_uncovered="The launch lacks a complete grouped MLA CTA or reducer program")
        for phase, algorithm, evidence in (
            ("decode", "triton_grouped_mla_stage1", "Triton grouped MLA decode partial-output CTA"),
            ("combine", "triton_grouped_mla_stage2", "Triton grouped MLA final split reducer"),
        )
    ),
    _physical_implementation(KernelType.FLASH_ATTN, "mla_prefill", "sm80_fa2_expanded_mla_prefill",
        "vLLM 0.27.1 SM80 FA2 expanded MLA with unequal QK/V head padding",
        "FA2 query tiles stream K and padded V panels through online softmax into padded O and LSE",
        hardware_ids=("nvidia_a800",), launch_algorithms=("vllm_flash_attn_v2_mla_prefill",)),
    _physical_implementation(KernelType.FLASH_ATTN, "mla_decode", "triton_grouped_mla_stage1",
        "vLLM 0.27.1 _fwd_grouped_kernel_stage1 with shared latent K/V",
        "Triton grouped 16-head/32-key tile writes live FP32 partial output and LSE before a separate reducer",
        hardware_ids=("nvidia_a800",), launch_algorithms=("vllm_triton_grouped_mla_decode",)),
    *(
        _physical_implementation(KernelType.FLASH_ATTN, phase, identity, evidence,
            "Validated MACA source worker, tile and dependency envelope",
            hardware_ids=("metax_c500",), launch_algorithms=algorithms,
            two_step_applies=_has_metax_attention_schedule,
            two_step_uncovered="The MACA variant lacks a bound worker or reducer schedule for these operands")
        for phase, identity, evidence, algorithms in (
            ("prefill", "metax_fa2_direct", "MACA direct static-trait CTA dispatch",
                ("metax_flash_attention_trait_direct:prefill",
                 "metax_flash_attention_trait_direct:prefill_q64_full_tile",
                 "metax_flash_attention_trait_direct:prefill_q128_full_tile",
                 "metax_flash_attention_trait_direct:prefill_q128_split_full_tile")),
            ("decode", "metax_fa2_direct", "MACA direct static-trait CTA dispatch",
                ("metax_flash_attention_trait_direct:decode",
                 "metax_flash_attention_trait_direct:decode_q64_full_tile")),
            ("prefill", "metax_fa2_packed", "MACA packed-varlen static-trait CTA dispatch",
                ("metax_flash_attention_trait_packed:prefill_q64_full_tile",)),
            ("combine", "metax_fa2_combine", "MACA FA2 separate split-KV reducer",
                ("metax_flash_attention_generic", "metax_flash_attn_lut")),
            *((phase, f"metax_fa2_{schedule}", evidence,
                (f"metax_flash_attention_{schedule}",))
                for phase in ("prefill", "decode")
                for schedule, evidence in (
                    ("grouped_direct", "MACA grouped-direct work distribution"),
                    ("persistent_queue", "MACA persistent variable-length work queue"),
                    ("packed_varlen_queue", "MACA packed variable-length work queue"),
                ) if (phase, schedule) != ("decode", "persistent_queue")),
        )
    ),
    *(
        _physical_implementation(KernelType.FLASH_ATTN, phase, identity, evidence,
            "BF16 causal MLA with 576/512 channels, exact persistent scheduler and FP32 split scratch",
            hardware_ids=("metax_c500",), launch_algorithms=(algorithm,),
            two_step_applies=_has_metax_attention_schedule,
            two_step_uncovered="The selected MLA call lacks the source scheduler or reducer geometry")
        for phase, identity, evidence, algorithm in (
            ("decode", "metax_flash_mla_persistent", "MACA FlashMLA persistent partition workers",
                "metax_flash_attention_persistent_queue"),
            ("combine", "metax_flash_mla_combine", "MACA FlashMLA variable partition reduction",
                "metax_flash_mla_combine"),
        )
    ),
    *(
        _physical_implementation(KernelType.FLASH_ATTN, phase, identity, evidence,
            "CANN source task stages and AIC/AIV operand handoffs",
            hardware_ids=("ascend_910b",), two_step_applies=_has_cann_attention_schedule,
            two_step_uncovered="The selected FIA launch lacks a closed task schedule or terminal reducer",
            launch_algorithms=tuple("cann_flash_attention_score:" + key for key in sorted(keys)))
        for phase, identity, evidence, keys in (
            ("prefill", "cann_fia_split_fuse", "CANN fused prompt SplitFuse AIC/AIV source",
                _SPLIT_FUSE_RUNTIME_VARIANTS),
            ("decode", "cann_fia_split_fuse", "CANN fused prompt SplitFuse AIC/AIV source",
                _SPLIT_FUSE_RUNTIME_VARIANTS),
            ("decode", "cann_fia_grouped_decode", "CANN grouped-query decode tiling programs",
                {key for key in _STANDARD_GQA_SOFTMAX_WITH_BRC if key.startswith("103")}),
            ("decode", "cann_fia_mla_decode", "CANN FiaKernelNonQuantMla source and dispatch keys",
                {key for key in _STANDARD_GQA_SOFTMAX_WITH_BRC if key.startswith("105")}),
        )
    ),
)


def _has_paged_cache_copy_schedule(spec, hardware):
    if spec.launch.algorithm == "vllm_nhd_bf16_row_cache_copy":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.kv_cache_update import has_nhd_row_copy_schedule
        return has_nhd_row_copy_schedule(spec, hardware)
    parameters = spec.launch.parameters
    return (any(key in parameters for key in (
        SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER, SOURCE_SCALAR_KV_LOOP_PARAMETER, "cann_tiling_key"))
        or (spec.launch.algorithm == "vllm_0_11_sm90_source_kv_cache"
            and {"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"}.issubset(parameters))
        or (hardware.analytical_vector_dependency_paths
            and spec.launch.algorithm in ("kv_cache", "vllm_0_27_sm90_source_kv_cache", "vllm_0_30_sm90_source_kv_cache")
            and spec.launch.grid == (spec.shape["seq_len"], 1, 1)
            and spec.launch.block == (min(spec.shape["num_kv_heads"] * spec.shape["head_dim"], 512), 1, 1)))


_PAGED_CACHE_OBSERVATION = "observed_vector:paged_kv_cache"
_PAGED_CACHE_OBSERVATION_ROOFLINE = CostModelBinding("KVCacheUpdatePredictor.operator_roofline", "operator_roofline",
    "Typed K/V payload and proved distinct destination slots from the H200 runner")


_PAGED_CACHE_DECLARATIONS = (
    *(
        _physical_implementation(KernelType.KV_CACHE, "paged_kv_cache", identity, evidence,
            "Bound cache-write CTA or AIV copy dependency program",
            hardware_ids=(hardware_id,), launch_algorithms=aliases,
            two_step_applies=_has_paged_cache_copy_schedule,
            two_step_uncovered="The cache update establishes payload and geometry without a bound copy program")
        for hardware_id, identity, evidence, aliases in (
            ("nvidia_a800", "sm80_reshape_and_cache_flash", "vLLM CUDA aligned NHD reshape_and_cache_flash",
                ("kv_cache", _PAGED_CACHE_OBSERVATION)),
            ("metax_c500", "maca_reshape_and_cache_flash", "vLLM MACA reshape_and_cache_flash with retained source selection",
                ("kv_cache", _PAGED_CACHE_OBSERVATION)),
            ("ascend_910b", "cann_reshape_and_cache", "CANN ReshapeAndCache keys 200000000 and 202000000",
                ("aclnn_kv_cache", _PAGED_CACHE_OBSERVATION)),
            ("nvidia_h20", "h20_sm90_reshape_and_cache_flash", "vLLM v0.30 reshape_and_cache_flash wrapper",
                ("vllm_0_30_sm90_source_kv_cache",)),
            ("nvidia_h200", "sm90_reshape_and_cache_flash", "vLLM v0.11, v0.27 and v0.30 reshape_and_cache_flash wrappers",
                ("vllm_0_11_sm90_source_kv_cache", "vllm_0_27_sm90_source_kv_cache",
                 "vllm_0_30_sm90_source_kv_cache", "vllm_nhd_bf16_row_cache_copy")),
        )
    ),
    _physical_implementation(KernelType.KV_CACHE, "paged_kv_cache", MACA_VLLM024_PAGED_KV_ALGORITHM,
        "C500 vLLM 0.24 15-argument reshape_and_cache_flash with 16-bit auto-cache storage",
        "Typed K/V and INT64 slot traffic, one CTA per token and observed block extent; copy instructions unbound",
        hardware_ids=("metax_c500",)),
    _physical_implementation(KernelType.KV_CACHE, "paged_kv_cache", "pim_tensor_cache_copy",
        "PIM compatibility ABI with separate K and V bank copy dependencies",
        "Tensor-only bank-stream replay with no declared slot ABI",
        hardware_ids=("samsung_hbm_pim",), launch_algorithms=(_PAGED_CACHE_OBSERVATION,)),
)


H200_V41_KV_INSERT = _physical_implementation(KernelType.KV_CACHE, "dsv4_qnorm_rope_kv_insert",
    "dsv41_fused_rope_kv_insert", "vLLM 0.30 V4.1 SM90 fused RoPE and SWA cache insertion",
    "Declared valid SM90 584-byte slots and pre-normalized BF16 query")

H200_C128_COMPRESS = _physical_implementation(KernelType.KV_CACHE, "dsv4_compressed_state_cache",
    "vllm_dsv4_c128_compress_block8_cutedsl", "V4 SM90 C128 CuTeDSL scratch production",
    "Eight 64-column CTAs per token, request-local boundary guards and FP32 scratch writer")
H200_C128_STORE = _physical_implementation(KernelType.KV_CACHE, "dsv4_compressed_state_cache",
    "vllm_dsv4_c128_norm_rope_store_cutedsl", "V4 SM90 C128 CuTeDSL cache finish",
    "Boundary CTAs read FP32 scratch, normalize, rotate and write packed 584-byte cache records")


def _has_mla_append_stream(spec, hardware):
    del hardware
    return "mla_append_source" in spec.attributes


def _has_partial_state_save_schedule(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.kv_cache_update import has_partial_state_save_schedule
    return has_partial_state_save_schedule(spec, hardware)


H200_MLA_CACHE_APPEND = _physical_implementation(KernelType.KV_CACHE, "mla_kv_cache",
    "sm90_concat_and_cache_mla", "vLLM concat_and_cache_mla_kernel matching-storage CTA copy",
    "BF16 latent512/RoPE64 paged append with live slots",
    launch_algorithms=("vllm_0_11_sm90_concat_and_cache_mla", "vllm_0_27_sm90_concat_and_cache_mla",
        "vllm_0_30_sm90_concat_and_cache_mla"),
    two_step_applies=_has_mla_append_stream,
    two_step_uncovered="The append requires the source slot-broadcast and latent/rotary copy contract")
H200_KIMI_INDEX_CACHE = _physical_implementation(KernelType.KV_CACHE, "dsa_fp8_index_cache",
    "kimi_k31_fused_k_norm_quant_insert", "vLLM K3.1 dsa_indexer.py fused key normalization and insert",
    "Affine FP32 LN128, BF16 conversion, UE8M0 scaling and top2048 row initialization")
H200_V4_SAVE_PARTIAL = _physical_implementation(KernelType.KV_CACHE, "dsv4_compressor_state_cache",
    "vllm_0_30_sm90_v4_save_partial_states", "vLLM V4 compressor Triton save_partial_states dispatch",
    "V4 SM90 compressor state and positional bias update",
    two_step_applies=_has_partial_state_save_schedule,
    two_step_uncovered="Saving FP32 partial states requires one four-warp CTA per token and a 2048, 4096 or 8192 byte record")
H200_V41_COMPRESSED_STORE = _physical_implementation(KernelType.KV_CACHE, "dsv4_compressed_state_cache",
    "vllm_dsv41_rope_quant_insert_triton", "vLLM 0.30 V4.1 Triton latent store",
    "C1/C2 584-byte FP8 MLA cache records with source boundary metadata")
H200_V41_INDEX_STORE = _physical_implementation(KernelType.KV_CACHE, "dsv4_compressed_state_cache",
    "vllm_dsv41_index_k_norm_rope_store_triton", "vLLM 0.30 V4.1 Triton normalized index K store",
    "C1/C2 132-byte index records with UE8M0 scale and completed state metadata")
H200_V4_C4_FINISH = _physical_implementation(KernelType.KV_CACHE, "dsv4_compressed_state_cache",
    "vllm_dsv4_c4_norm_rope_store_cutedsl", "vLLM 0.30 CuTeDSL fused C4 weighted pooling and store",
    "C4 584-byte FP8 MLA latent with typed state and output payloads")

def _has_index_quantization_groups(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.kv_cache_update import has_warp_quantized_append
    return has_warp_quantized_append(spec, hardware)


def _has_swa_slot_program(spec, hardware):
    return (hardware.parallel_width == 32 and spec.shape["cache_token_bytes"] == 584
        and spec.launch.block == (256, 1, 1))


_SOURCE_CACHE_MODEL_GAPS = (
    _physical_implementation(KernelType.KV_CACHE, "dsv4_qnorm_rope_kv_insert", "dsv4_fused_qnorm_rope_kv_insert",
        "vLLM fused query normalization, rotary and SWA store",
        "Warp per padded query/KV slot with a packed 584-byte SWA record",
        two_step_applies=_has_swa_slot_program,
        two_step_uncovered="SWA insert needs the BF16 584-byte warp slot program"),
    _physical_implementation(KernelType.KV_CACHE, "dsv4_compressed_state_cache", "vllm_dsv4_c4_indexer_norm_rope_store_triton",
        "V4 C4 Triton index state materialization with 132-byte output records",
        "One warp per token, four- or eight-row pooling, RMSNorm, RoPE and E4M3 output with FP32 scale"),
    *(_physical_implementation(KernelType.KV_CACHE, "dsa_fp8_index_cache", algorithm,
        "vLLM indexer_k_quant_and_cache CUDA group quantization and paged append",
        "Four warps per CTA with one 128-value group per active warp",
        hardware_ids=hardware_ids, two_step_applies=_has_index_quantization_groups,
        two_step_uncovered="Indexed append needs a 128-value BF16 group, one FP32 scale, and the four-warp launch")
        for algorithm, hardware_ids in (("vllm_0_30_sm90_indexer_k_quant_and_cache", ("nvidia_h200", "nvidia_h20")),
                                        ("vllm_indexer_k_quant_and_cache", ("nvidia_a800",)))),
)


def _has_fp8_expert_tile_progress(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import (
        _glm_fp8_naive_sm90_program, fp8_block_tile_support_reason,
    )

    return (_glm_fp8_naive_sm90_program(spec, hardware)
            or fp8_block_tile_support_reason(spec, hardware) is None)


def _has_prepared_bf16_expert_progress(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import prepared_expert_operand_resource
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_prepared_bf16_projection

    table = hardware.prepared_moe_operand_resources
    if table is None or not has_prepared_bf16_projection(spec):
        return False
    launch = spec.launch
    params = launch.parameters
    resource = prepared_expert_operand_resource(table, spec.shape, spec.variant,
        local_experts=len(spec.attributes["owned_experts"]), parallel_size=spec.attributes["expert_parallel_size"],
        group_size=params["group_size_m"], tile=tuple(launch.tiling.tile_shape[k] for k in ("m", "n", "k")),
        threads=launch.block_size, stages=params["num_stages"])
    return (resource is not None and launch.tiling.pipeline_depth == resource["operand_ring_slots"]
            and params["registers_per_thread"] == resource["registers_per_thread"]
            and params["static_shared_bytes"] == resource["static_shared_bytes"]
            and params["dynamic_shared_memory_bytes"] == resource["dynamic_shared_bytes"])


_H200_FP8_EXPERT_DECLARATIONS = (
    *(
        _physical_implementation(KernelType.FUSED_MOE, projection,
            f"vllm_0_27_1_sm90_{program}_{assignment}_{projection}",
            "vLLM 0.27.1 modular TritonExperts with prepared grouped routing",
            "H200 TP8 block128 FP8 weights, per-row scales and BF16 output",
            hardware_ids=("nvidia_h200",), two_step_applies=_has_fp8_expert_tile_progress,
            two_step_uncovered="The V3 tile requires a measured pipeline or matching compiled program")
        for program in ("fp8_block128", "fp8_block128_swap_ab")
        for assignment in ("naive", "aligned")
        for projection in ("w1", "w2")
    ),
    *(
        _physical_implementation(KernelType.FUSED_MOE, projection,
            f"{SGLANG_FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX}_{assignment}_{projection}",
            "SGLang 0.5.12 aligned Triton fused_moe_kernel with source-specific operand ingress",
            "Selected grouped FP8 CTA tile and resident K-panel pipeline",
            two_step_applies=_has_fp8_expert_tile_progress,
            two_step_uncovered="The selected tile has no matching independent pipeline service")
        for projection, assignment in (("w1", "aligned"), ("w2", "aligned_tma"))
    ),
    *(
        _physical_implementation(KernelType.FUSED_MOE, projection,
            f"sm90_vllm_fp8_grouped_expert_{assignment}_{projection}",
            "vLLM 0.24 fused_experts_impl and vLLM 0.30 SM90 Triton grouped source",
            "BF16 and block128 FP8 grouped tiles, with expert maps only on aligned vLLM 0.30 launches",
            launch_algorithms=(
                f"{FP8_BLOCK_FUSED_MOE_ALGORITHM_PREFIX}_{assignment}_{projection}",
                f"vllm_0_30_sm90_fp8_block128_{assignment}_{projection}"),
            two_step_applies=_has_fp8_expert_tile_progress,
            two_step_uncovered="The selected tile has no measured pipeline or compiled progress model")
        for assignment in ("naive", "aligned")
        for projection in ("w1", "w2")
    ),
    *(
        _physical_implementation(KernelType.FUSED_MOE, projection,
            f"vllm_0_30_sm90_fp8_block128_swap_ab_{assignment}_{projection}",
            "vLLM 0.30 SM90 operand-swapped 64x8 grouped tile with the selected route assignment",
            "BF16 and block128 FP8 swapped tiles, with expert maps only on aligned launches",
            two_step_applies=_has_fp8_expert_tile_progress,
            two_step_uncovered="The selected tile needs a matching independent pipeline or compiled progress model")
        for assignment in ("naive", "aligned")
        for projection in ("w1", "w2")
    ),
)
_SM90_BF16_EXPERT_DECLARATIONS = tuple(
    _physical_implementation(KernelType.FUSED_MOE, projection,
        f"vllm_0_30_sm90_unquantized_{assignment}_{projection}", "vLLM 0.30 prepared BF16 Triton source",
        "BF16 routed tiles with a compiled resident operand ring required for detailed progress",
        identifies=(lambda spec: spec.dtype == "bf16" and spec.attributes["expert_parallel_size"] == 1)
            if assignment == "naive" else None,
        two_step_applies=_has_prepared_bf16_expert_progress,
        two_step_uncovered="The selected expert tiles have no bound shared/register facts for a resident operand ring")
    for assignment in ("aligned", "naive")
    for projection in ("w1", "w2")
)


def _has_h200_observed_grouped_moe_schedule(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import has_h200_observed_grouped_moe_schedule

    return has_h200_observed_grouped_moe_schedule(spec, hardware)


_H200_OBSERVED_BF16_EXPERT_DECLARATIONS = tuple(
    _physical_implementation(KernelType.FUSED_MOE, projection,
        f"sm90_triton_observed_bf16_grouped_{projection}",
        "Observed vLLM Triton fused_moe_kernel, decoded W1/W2 operands and group/CTA facts",
        "BF16 expert operand tiles and an allocation-constrained resident CTA K loop",
        launch_algorithms=(f"triton_grouped_gemm:{projection}", f"vllm_0_11_sm90_unquantized_{projection}"),
        two_step_applies=_has_h200_observed_grouped_moe_schedule,
        two_step_uncovered="The observed expert launch lacks a qualified operand ring or a complete tile and resident resource contract")
    for projection in ("w1", "w2")
)


def _has_gpu_grouped_expert_work(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_native_grouped_moe_analytical_work
    return has_native_grouped_moe_analytical_work(spec, hardware)


_GPU_EXPERT_DECLARATIONS = tuple(
    _physical_implementation(KernelType.FUSED_MOE, projection,
        f"{hardware_id}_triton_aligned_expert_{projection}", evidence,
        "BF16 aligned expert matmul with bound routed operand and output controls",
        launch_algorithms=(f"triton_fused_moe_{projection}", f"triton_grouped_gemm:{projection}"),
        hardware_ids=(hardware_id,),
        two_step_applies=_has_gpu_grouped_expert_work,
        two_step_uncovered="The grouped source lacks its audited operand or routed-output controls")
    for hardware_id, evidence in (
        ("nvidia_a800", "vLLM CUDA Triton fused_moe_kernel aligned route program"),
        ("metax_c500", "vLLM MetaX Triton fused_moe_kernel on MACA with selected routed-weight ABI"),
    )
    for projection in ("w1", "w2")
)
_ASCEND_EXPERT_DECLARATIONS = tuple(
    _physical_implementation(KernelType.FUSED_MOE, projection,
        f"cann_grouped_matmul_{projection}", "vLLM Ascend CANN GroupedMatmul operator and AIC tiling",
        "Grouped BF16 expert operands, local histogram and physical AIC cache/panel contract",
        launch_algorithms=(f"cann_grouped_matmul_{projection}", f"cann_grouped_matmul:{projection}"),
        hardware_ids=("ascend_910b",))
    for projection in ("w1", "w2")
)

_KDA_DECODE_VARIANT = "kimi_k3_kda_decode"
_KDA_VARIANTS = (_KDA_DECODE_VARIANT, *_KDA_CHUNK_VARIANTS)
_KDA_NATIVE_CONDITION = "Bound SM90 Triton KDA stage with FP32 recurrent state"
_KDA_NO_DIRECTIONAL_PEAKS = "KDA Roofline requires the GPU directional L2 peak capacities"
_KDA_CHILD_ROOFLINE_GAP = "KDA chunk child has no whole-parent operator_roofline fallback"

_TRANSFER_MODEL_NAMES = MappingProxyType({
    KernelType.COMMUNICATION: "CommunicationPredictor",
    KernelType.MEMCPY: "MemcpyPredictor",
    KernelType.KV_OFFLOAD: "KVOffloadPredictor",
})
_TRANSFER_BINDINGS = MappingProxyType({
    (kind, method): CostModelBinding(f"{name}.{method}", method,
        "Typed transfer with its selected operation, direction and link")
    for kind, name in _TRANSFER_MODEL_NAMES.items()
    for method in ("two_step", "operator_roofline")
})

_SOFTMAX_ROOFLINE = CostModelBinding("VectorPredictor.operator_roofline", "operator_roofline",
    "Declared element count and storage width for the standalone score normalization")
_DECOMPOSED_OBSERVATIONS = MappingProxyType({
    KernelType.EAGER_ATTN: ("observed_eager_attn:decomposed", "EagerAttentionPredictor"),
    KernelType.UNFUSED_MOE: ("observed_unfused_moe:decomposed", "UnfusedMoEPredictor"),
})
_DECOMPOSED_PLAN_BINDINGS = MappingProxyType({
    (kind, method): CostModelBinding(f"{name}.{method}", method,
        "Observed decomposed program on bank-attached or systolic hardware")
    for kind, (_, name) in _DECOMPOSED_OBSERVATIONS.items() for method in ("two_step", "operator_roofline")
})


def _is_ordinary_softmax(spec):
    return (spec.kind is KernelType.VECTOR and spec.variant == "softmax" and spec.launch is not None
        and spec.launch.algorithm in ("softmax", "aclnn_softmax"))


def _is_decomposed_observation(spec):
    return (spec.kind in _DECOMPOSED_OBSERVATIONS and spec.variant == "decomposed"
        and spec.launch is not None and spec.launch.algorithm == _DECOMPOSED_OBSERVATIONS[spec.kind][0])


def _is_kda(spec):
    return spec.kind is KernelType.VECTOR and spec.variant in _KDA_VARIANTS


def _kda_l2_gap(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap

    fill = (_is_kda_chunk_source(spec.kind, spec.variant, spec.attributes)
            and spec.attributes["source_stage"] == "zero_Akk")
    return directional_l2_gap(hardware, "KDA", reads=not fill)


def _has_kda_roofline(spec, hardware):
    if hardware.is_aggregate_gpu_projection and spec.launch is None and spec.source_launches is None:
        return True
    if hardware.is_specification_projection and spec.launch is None:
        return all(role in hardware._role_map for role in ("compute_fma", "compute_sfu", "compute_alu"))
    return hardware.kernel_memory_model == "gpu_mshr" and _kda_l2_gap(spec, hardware) is None


_KDA_STAGE_ROOFLINE = CostModelBinding("VectorPredictor.operator_roofline", "operator_roofline",
    "Compulsory stage input and output footprint with directional hierarchy capacities",
    _has_kda_roofline, _KDA_NO_DIRECTIONAL_PEAKS)
_KDA_MATH_ROOFLINE = replace(_KDA_STAGE_ROOFLINE, model="VectorPredictor.roofline_without_launch",
    entrypoint="roofline_without_launch")
_KDA_STAGE_TWO_STEP = CostModelBinding("VectorPredictor.two_step", "two_step", _KDA_NATIVE_CONDITION)
_KDA_COMPOSITE_TWO_STEP = CostModelBinding("VectorPredictor.predict_kda_composite", "predict_kda_composite",
    "Pinned static Triton child submissions or exact Torch FP32 indexed state scatter")
_KDA_CHILD_TWO_STEP = CostModelBinding("VectorPredictor.predict_kda_child", "predict_kda_child",
    "Prepared compiler configuration and independently modeled KDA stage resources")
def _kda_child_implementation(variant, stage, algorithm):
    bounded_gate = stage != "intra_token_parallel"
    return KernelImplementation(KernelType.VECTOR, variant, algorithm,
        "Prepared vLLM KDA chunk or a Torch scratch initializer",
        _KDA_CHILD_TWO_STEP if bounded_gate else None,
        _KDA_STAGE_ROOFLINE if bounded_gate else None,
        None if bounded_gate else "The token-parallel stage is outside the prepared bounded-gate program",
        None if bounded_gate else _KDA_CHILD_ROOFLINE_GAP,
        contextual_two_step=_KDA_COMPOSITE_TWO_STEP if bounded_gate else None)


_KDA_DECLARATIONS = (
    *(
        KernelImplementation(KernelType.VECTOR, variant, algorithm, evidence,
            _KDA_STAGE_TWO_STEP, _KDA_STAGE_ROOFLINE)
        for variant, algorithm, evidence in (
            (_KDA_DECODE_VARIANT, KDA_DECODE_CONV, "causal_conv1d_update packed Q/K/V convolution"),
            (_KDA_DECODE_VARIANT, KDA_DECODE_RECURRENCE, "Triton packed recurrent state update with BV32"),
            (_KDA_DECODE_VARIANT, "vllm_0_30_sm90_kda_spec_causal_conv1d_update",
                "causal_conv1d_update with the previous acceptance offset and retained candidate history"),
            *((_KDA_DECODE_VARIANT, f"vllm_0_30_sm90_kda_spec_recurrent_bv{bv}",
                "Triton fused_recurrent_kda with one FP32 state write per token") for bv in (4, 8, 16)),
            *((variant, KDA_OUTPUT_NORM, "Triton fused gated RMSNorm with BT16") for variant in _KDA_VARIANTS),
            *((variant, KDA_PREFILL_CONV, "causal_conv1d_fwd on packed query segments") for variant in _KDA_CHUNK_VARIANTS),
            *((variant, KDA_STATE_GATHER, "gather_initial_states Triton dense FP32 state copy") for variant in _KDA_CHUNK_VARIANTS),
        )
    ),
    *(
        _kda_child_implementation(variant, stage, algorithm)
        for variant in _KDA_CHUNK_VARIANTS
        for stage, algorithm in KDA_CHUNK_ALGORITHMS.items()
    ),
)


def _has_torch213_indexed_rows(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import torch213_indexed_rows_two_step_gap

    return torch213_indexed_rows_two_step_gap(spec) is None


_TORCH213_ARGMAX = "pytorch_2_13_sm90_argmax_float_long"


def _has_sm90_row_broadcast_program(spec, hardware):
    spec.validate_vllm030_vector_launch(hardware)
    columns = spec.shape["element_count"] // spec.attributes["source_rows"]
    return columns % 512 == 0


_H200_TARGET_VECTOR_DECLARATIONS = (
    *(_physical_implementation(KernelType.VECTOR, "moe_topk", f"vllm_0_27_1_sm90_grouped_topk_{dtype}",
        "vLLM 0.27.1 grouped_topk_fused_small_expert_count_kernel with UseGroups=true",
        f"{dtype.upper()} logits, FP32 correction bias, eight groups of 32 and normalized top8 from four groups",
        hardware_ids=("nvidia_h200",)) for dtype in ("bf16", "fp32")),
    *(_physical_implementation(KernelType.VECTOR, "kimi_moe_route",
        "vllm_0_30_sm90_kimi_sigmoid_bias_single_group_e384_k8_" + path,
        "vLLM 0.30 single_group_topk_" + path + "_kernel<BF16,float,int,SIGMOID,384,8>",
        "BF16 logits, FP32 correction bias, normalized top-8 with downstream scaling",
        hardware_ids=("nvidia_h200",)) for path in ("warp", "block")),
    _physical_implementation(KernelType.VECTOR, "gather", "vllm_0_30_sm90_k3_mla_context_key_concat_bf16",
        "vLLM 0.30 fusedKimiK3MLAKVConcatPackKernel<bf16,false,false>",
        "Aligned 128-wide split keys and shared 64-wide positional rows", hardware_ids=("nvidia_h200",)),
    _physical_implementation(KernelType.VECTOR, "gather", "vllm_0_27_1_sm90_mla_token_gather_bf16",
        "vLLM 0.27.1 CUDA gather_and_maybe_dequant_cache, kAuto with 576 BF16 values",
        "One token per CTA with INT32 token_to_seq and page-aligned starts", hardware_ids=("nvidia_h200",)),
    _physical_implementation(KernelType.VECTOR, "gather", "vllm_0_30_sm90_mla_context_gather_bf16",
        "vLLM 0.30 CUDA gather_and_maybe_dequant_cache_page, kAuto with 576 BF16 values",
        "Page-aligned chunk starts and nonempty native cache slices", hardware_ids=("nvidia_h200",)),
    _physical_implementation(KernelType.VECTOR, "gather", "pytorch_2_13_sm90_matrix_cat_bf16",
        "ATen Shape.cu CatArrayBatchedCopy for last-axis BF16 matrix concatenation",
        "Single input batch, aligned dense or pitched rows and a fresh output",
        hardware_ids=("nvidia_h200",),
        launch_algorithms=("pytorch_2_13_sm90_cat_vec16_bf16", "pytorch_2_13_sm90_cat_strided_bf16")),
    _physical_implementation(KernelType.VECTOR, "gather", "pytorch_2_13_sm90_mla_cat_strided_bf16",
        "ATen Shape.cu CatArrayBatchedCopy for two unequal BF16 last-axis inputs",
        "Token-major BMM, strided rotary slice and fresh dense output"),
    _physical_implementation(KernelType.VECTOR, "elementwise", "pytorch_2_13_sm90_scalar_mul_bf16_vec8",
        "ATen CUDA BinaryMulKernel BF16 AUnaryFunctor with a captured FP32 scalar",
        "Contiguous sector-aligned BF16 input and in-place output", hardware_ids=("nvidia_h200",)),
    _physical_implementation(KernelType.VECTOR, "elementwise", "pytorch_2_13_sm90_bf16_binary_iterator",
        "ATen binary CUDALoops dispatch with matching BF16 operand extents",
        "Nonoverlapping unit-final-stride rows with actual operand alignments",
        launch_algorithms=tuple(f"pytorch_2_13_sm90_bf16_{operation}_{layout}"
            for operation in ("add", "sub", "mul")
            for layout in ("contiguous_vec1", "contiguous_vec2", "contiguous_vec4", "contiguous_vec8", "strided_nocast"))),
    _physical_implementation(KernelType.VECTOR, "elementwise", "pytorch_2_13_sm90_bf16_row_broadcast",
        "ATen binary CUDALoops with a zero stride for the second operand's columns",
        "Contiguous BF16 matrix with a BF16 scalar per row and whole 512-element CTA stripes",
        launch_algorithms=tuple(f"pytorch_2_13_sm90_bf16_{operation}_row_broadcast"
            for operation in ("add", "sub", "mul")),
        two_step_applies=_has_sm90_row_broadcast_program,
        two_step_uncovered="The broadcast CTA program requires complete 512-element stripes within each row"),
    *(
        _physical_implementation(KernelType.VECTOR, variant, algorithm, evidence, condition)
        for variant, algorithm, evidence, condition in (
            ("elementwise", "pytorch_2_13_sm90_sigmoid_bf16_vec8",
                "ATen CUDA sigmoid unary functor and aligned BF16 TensorIterator dispatch",
                "Contiguous aligned BF16 values with whole or partial CTA stripes"),
            *(("gather", f"pytorch_2_13_sm90_strided_copy_{dtype}",
                "ATen CUDA strided direct-copy TensorIterator dispatch",
                f"{dtype.upper()} source and destination views with declared strides and offsets")
                for dtype in ("bf16", "fp16")),
            ("gather", "pytorch_2_13_sm90_int32_vector_index",
                "ATen CUDA IndexKernel scalar advanced indexing",
                "Contiguous INT32 source and output with one materialized Long ID per value"),
            ("gather", "vllm_0_30_sm90_concat_mla_q_d512_r64",
                "vLLM concat_mla_q.cuh warp traversal of contiguous NoPE and RoPE segments",
                "BF16 512-wide latent and 64-wide rotary views with verified address layout"),
            *((variant, "pytorch_2_13_sm90_int32_to_int64", "ATen dynamic-cast TensorIterator on SM90",
                "Contiguous INT32 input and INT64 output")
                for variant in ("vllm_embedding_id_widen", "elementwise")),
            *(("vllm_logits_gather_reorder", f"pytorch_2_13_sm90_strided_copy_{dtype}",
                "ATen compiled TensorIterator rank-major logits reorder",
                f"{dtype.upper()} rank-major input and contiguous gathered output")
                for dtype in ("bf16", "fp16")),
            ("vllm_plain_greedy_sample", "pytorch_2_13_sm90_int64_to_int32",
                "ATen dynamic-cast TensorIterator on SM90", "Contiguous INT64 winning IDs and INT32 output"),
        )
    ),
    _physical_implementation(KernelType.VECTOR, "vllm_logits_fp32_cast", "pytorch_2_13_sm90_logits_to_fp32",
        "ATen direct-copy TensorIterator conversion on SM90", "Contiguous BF16 or FP16 logits and FP32 output",
        launch_algorithms=("pytorch_2_13_sm90_bf16_to_fp32", "pytorch_2_13_sm90_fp16_to_fp32")),
    *(
        _physical_implementation(KernelType.VECTOR, variant, algorithm,
            "ATen CUDA Indexing.cu or IndexKernel.cu indexed-row dispatch",
            "Physical 16-bit embedding rows or BF16 logits rows and source INT64 indices",
            two_step_applies=_has_torch213_indexed_rows,
            two_step_uncovered="The selected index kernel needs an additional striped row traversal model")
        for variant, algorithm in (
            ("gather", "pytorch_2_13_sm90_embedding_small_index_int64"),
            ("gather", "pytorch_2_13_sm90_embedding_vectorized_gather_vec16_int64"),
            ("vllm_logits_row_select", "pytorch_2_13_sm90_row_index_singleton"),
            ("vllm_logits_row_select", "pytorch_2_13_sm90_vectorized_row_index_vec16"),
        )
    ),
    KernelImplementation(KernelType.VECTOR, "vllm_plain_greedy_sample", _TORCH213_ARGMAX,
        "ATen SM90 FP32 ArgMaxOps to INT64 with one terminal CTA per row",
        CostModelBinding("VectorPredictor.predict_torch213_argmax", "predict_torch213_argmax",
            "Finite contiguous FP32 logits, exact reduction geometry and existing segmented device reference"),
        CostModelBinding("VectorPredictor.operator_roofline", "operator_roofline",
            "Compulsory logical logits and INT64 winning IDs")),
)


_H200_MODEL_VECTOR_DECLARATIONS = tuple(
    _physical_implementation(KernelType.VECTOR, variant, identity, evidence, condition,
        launch_algorithms=algorithms)
    for variant, identity, evidence, condition, algorithms in (
        ("dsv32_fused_norm_rope", "vllm_0_30_sm90_dsa_fused_norm_rope", "vLLM DSA fused_norm_rope role grid",
            "BF16 or packed FP8 MLA cache, interleaved RoPE and source-declared slot scope", ()),
        ("dsv32_fused_q", "vllm_v32_fused_q_triton_bf16_sm90", "vLLM DSA fused_q Triton per-head work",
            "BF16 Q and explicit indexer branch on SM90", ()),
        *((variant, f"vllm_0_30_sm90_{variant}_triton_3_7_1", "Offline SM90 compilation of vLLM0.30 EH norm",
            "Aligned BF16 width 6144, one CTA per row and logical source work", ())
            for variant in ("dsv32_eh_norm", "dsv32_embed_eh_norm")),
        ("dsv4_inv_rope_fp8_quant", "dsv4_fused_inv_rope_fp8_quant_analytical", "vLLM SM90 fused inverse RoPE and FP8 output quantization",
            "One warp per token/head, trig handoff and aligned FP32 scale rows", ()),
        ("dsv32_moe_route", "sm90_glm_sigmoid_bias_single_group_warp", "vLLM fused single-group CUDA warp path",
            "Group-one sigmoid and top-8 over 256 experts", ("vllm_0_30_sm90_glm_sigmoid_bias_single_group_e256_k8_warp",)),
        ("dsv32_moe_route", "sm90_glm_sigmoid_bias_single_group_block", "vLLM fused single-group CUDA block path",
            "Group-one sigmoid and top-8 over 256 experts", ("vllm_0_30_sm90_glm_sigmoid_bias_single_group_e256_k8_block",)),
        ("dsv4_moe_route", "vllm_dsv4_hash_top6_cuda_source_projection", "vLLM SM90 pure-text CUDA hash dispatch",
            "INT32 token IDs and top-6 pure-text expert routing", ()),
        ("dsv4_moe_route", "vllm_dsv4_top6_triton_source_projection", "vLLM SM90 Triton softplus-square-root route",
            "FP32 logits, static top-6 and released pure-text source", ()),
        ("dsv41_save_compress_norm", "vllm_0_30_sm90_v41_fused_save_compress_norm", "V4.1 fused save/pool/RMS Triton program",
            "C1/C2 grouped rows with BF16 width 512", ()),
        ("dsv4_inv_rope_fp8_quant", "dsv41_fused_inv_rope_bf16", "V4.1 fused BF16 inverse RoPE source",
            "BF16 outputs with explicit row, rotary and head geometry", ()),
        ("dsv4_indexer_q_rope_quant", "sm90_v4_indexer_q_fp8_cutedsl", "V4 fused RoPE and FP8 CuTeDSL dispatch",
            "BF16 Q and GPT-J RoPE with bound head coarsening",
            ("vllm_0_30_sm90_v4_indexer_q_fp8_cutedsl_coarsen1", "vllm_0_30_sm90_v4_indexer_q_fp8_cutedsl_coarsen4")),
        ("dsv4_indexer_q_rope_quant", "vllm_0_30_sm90_v4_indexer_q_fp8_triton", "V4 fused RoPE and FP8 Triton dispatch",
            "BF16 Q and GPT-J RoPE with bound per-head source geometry", ()),
        ("dsv4_short_context_topk", "vllm_dsv4_short_context_topk_triton", "V4/V4.1 short-context Triton overwrite",
            "All C1/C2/C4 INT32 TopK output rows and sentinel tails", ()),
        ("rmsnorm", "vllm_0_30_sm90_v4_mtp_shared_head_rmsnorm", "V4 MTPSharedHeadRMSNormKernel Triton source",
            "One BF16 input row and one shared weight per CTA", ()),
        ("dsv4_mtp_input_norm", "vllm_0_30_sm90_fused_mtp_input_rmsnorm", "vLLM fused four-stream MTP input normalization",
            "Position-masked embedding and four independent hidden RMS rows with two shared weight vectors", ()),
        ("dsv4_q_kv_rmsnorm", "vllm_fused_q_kv_rmsnorm_triton", "vLLM independent Q and KV row CTA dispatch",
            "Paired BF16 projections with distinct norm weights", ()),
        ("fp8_group_quant", "kimi_k31_fused_q_quant_weight_fold", "Kimi K3.1 fused index-query quantizer and weight fold",
            "Complete BF16 query rows with 32 heads of width 128 and an FP32 folded weight output", ()),
        ("kimi_k3_attn_res", "vllm_0_30_sm90_triton_k3_attn_res", "Kimi Triton per-row residual mixing",
            "BF16 hidden width 7168 and source number of residual blocks", ()),
        ("kimi_k3_moe_route", "vllm_0_30_sm90_k3_sigmoid_bias_single_group_e896_k16_block",
            "Kimi SM90 fused CUDA group-one TopK", "FP32 sigmoid/bias, 896 experts and top-16", ()),
        *((variant, "vllm_fused_q_kv_rmsnorm_triton", "Kimi fused Q/KV RMSNorm dispatch",
            "BF16 Q and KV LoRA row geometry", ()) for variant in K3_NOPE_VARIANTS),
        *((variant, "vllm_0_30_sm90_k3_bf16_k_concat_cache_insert", "Kimi K and cache concat/insert CUDA source",
            "BF16 NoPE 192-element full keys and 576-element cache entries", ()) for variant in K3_NOPE_KEY_VARIANTS),
        *((variant, "vllm_0_30_sm90_k3_bf16_q_concat_cache_insert", "Kimi Q and cache concat/insert CUDA source",
            "BF16 Q/rotary/cache rows and declared warp slicing", ()) for variant in K3_NOPE_QUERY_VARIANTS),
        *((variant, "torch_2_13_sm90_inductor_static_k3_sigmoid_mul", "Torch Inductor static sigmoid multiply",
            "BF16 output with dense gate or source-bound packed QKV suffix", ()) for variant in K3_NOPE_GATE_VARIANTS),
        ("kimi_k3_situ", "vllm_0_30_sm90_kimi_k3_situ_scalar", "vLLM scalar SiTU CUDA source",
            "BF16 gate/up, explicit beta values and complete row output", ()),
        ("vllm_attention_state_merge", "vllm_0_30_sm90_merge_attn_states_cuda_bf16_to_bf16",
            "vLLM SM90 CUDA pack merge of two attention states", "Aligned BF16 and FP32 LSE views for latent or context merges", ()),
    )
)


def _is_v41_sparse_plan(spec, hardware=None):
    del hardware
    return (spec.kind is KernelType.SPARSE_ATTN and spec.launch is not None
        and "source_flashmla_schedule" in spec.attributes)


def _is_dsv4_sparse_launch(spec, hardware):
    return (_is_v41_sparse_plan(spec)
        or hardware.hardware_id == "nvidia_h20" and spec.launch is not None)


_V4_SPARSE_DECLARATIONS = tuple(
    KernelImplementation(KernelType.SPARSE_ATTN, variant, algorithm, evidence,
        CostModelBinding("SparseAttentionPredictor.two_step", "two_step",
            "SM90 packed cache with bound V4.1 FlashMLA schedule and the complete source launch plan",
            _is_dsv4_sparse_launch, "The legacy FlashMLA launch lacks a source-bound main pipeline"),
        CostModelBinding("SparseAttentionPredictor.operator_roofline", "operator_roofline",
            "Typed sparse Q/K/V with declared positions and storage"))
    for variant, algorithm, evidence in (
        ("dsv4_sparse_prefill", "flashmla_dsv4_sparse_prefill", "FlashMLA BF16 Phase1 QK512 packed prefill"),
        ("dsv4_sparse_decode", "flashmla_dsv4_splitkv_sparse_decode", "FlashMLA SM90 persistent Split-KV decode"),
    )
)


def _has_mhc_tilelang_stage(spec, hardware):
    return ("v4_tilelang_stage" in spec.attributes or "v41_tilelang_stage" in spec.attributes
            or spec.has_ordinary_mhc_tilelang_launch(hardware))


def _has_mhc_deepgemm_prenorm_schedule(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_mhc_deepgemm_prenorm_schedule
    return has_mhc_deepgemm_prenorm_schedule(spec, hardware)


_H200_MHC_DECLARATIONS = (
    *(
        _physical_implementation(KernelType.VECTOR, variant, f"vllm_{variant}_tilelang",
            "vLLM mHC TileLang post, fused post-projection or normalization source",
            "Exact source-selected V4 or V4.1 TileLang launch with typed operands and CTA workload",
            two_step_applies=_has_mhc_tilelang_stage,
            two_step_uncovered="The selected stage lacks its source-backed TileLang operand program")
        for variant in ("mhc_post", "mhc_post_prenorm", "mhc_pre_norm")
    ),
    *(
        _physical_implementation(KernelType.VECTOR, variant, f"vllm_{variant}_tilelang",
            "vLLM TileLang mHC per-token broadcast normalization or two-pass final head",
            "Four residual streams, 128-aligned hidden axis, source token grid and CTA width",
            two_step_applies=_has_mhc_tilelang_stage,
            two_step_uncovered="The TileLang broadcast/head program requires four streams, 128-aligned hidden width and its physical token grid")
        for variant in ("mhc_pre_norm_broadcast", "hc_head")
    ),
    *(
        _physical_implementation(KernelType.VECTOR, variant, "vllm_sm90_mhc_tilelang_prenorm",
            "vLLM mHC TileLang prenorm dispatcher",
            "Typed BF16 stream rows with the selected source thread slices",
            launch_algorithms=tuple(f"vllm_0_30_sm90_mhc_tilelang_prenorm_m{rows}_n{tile}"
                for rows, tile in ((1, 4), (1, 12), (2, 12))))
        for variant in ("mhc_prenorm", "mhc_prenorm_broadcast")
    ),
    *(
        _physical_implementation(KernelType.VECTOR, variant, "vllm_0_30_sm90_deepgemm_tf32_hc_prenorm",
            "Pinned DeepGEMM SM90 TF32 mHC projection, split FP32 sums and squared norms",
            "TMA warpgroup/TF32 MMA 12-stage pipeline and FP32 split output stores",
            two_step_applies=_has_mhc_deepgemm_prenorm_schedule,
            two_step_uncovered="The SM90 prenorm source requires its pinned TF32 tile, partial split grid and 227 KiB shared reserve")
        for variant in ("mhc_prenorm", "mhc_prenorm_broadcast")
    ),
    _physical_implementation(KernelType.VECTOR, "mhc_post", "vllm_0_30_hc_collapse_triton",
        "V4.1 weighted residual-stream collapse Triton dispatcher",
        "Declared pre-mix and BF16 residual stream operands"),
)


_V41_INDEXER_AUX_DECLARATIONS = (
    _physical_implementation(KernelType.VECTOR, "elementwise", "pytorch_2_13_sm90_fill",
        "ATen nullary TensorIterator over a contiguous output tensor",
        "One typed write per output element with source CTA stripes",
        launch_algorithms=("pytorch_2_13_sm90_fill_int32", "pytorch_2_13_sm90_fill_fp32", "pytorch_2_13_sm90_fill_bf16",
            "pytorch_2_13_sm90_fill_int64")),
    *(
        _physical_implementation(KernelType.VECTOR, "elementwise", f"v41_candidate_{stage}",
            evidence, "V4.1 single score chunk with at most 2,048 visible candidate blocks")
        for stage, evidence in (
            ("block_max", "V4.1 Triton candidate per-block max"),
            ("select_radix_reference", "TensorTopK declared single-block radix reference"),
            ("order_reference", "ATen declared key ordering reference"),
            ("store", "V4.1 Triton selected candidate row store"),
            ("flags", "V4.1 Triton candidate flags writer"),
            ("mask", "V4.1 Triton finite-score candidate mask"),
        )
    ),
)

_V41_ENGRAM_DECLARATIONS = (
    *(
        _physical_implementation(KernelType.VECTOR, variant, algorithm, evidence, condition)
        for variant, algorithm, evidence, condition in (
            ("gather", "vllm_0_30_engram_uva_lookup",
                "vLLM Engram persistent 16-row table gather with mapped weight and scale storage",
                "H200 UE8M0 table and complete BF16 output rows with declared token and head geometry"),
            ("elementwise", "vllm_0_30_engram_gather_lookback",
                "vLLM Engram gather over three lookback positions per request",
                "Declared request contexts and allocated output rows"),
            ("elementwise", "vllm_0_30_engram_stateless_hash",
                "vLLM Engram stateless hash over packed query tokens and context",
                "Two tables with three n-grams and eight heads per table, with explicit query and context lengths"),
            ("elementwise", "vllm_0_30_engram_post_wkv",
                "vLLM Engram fused post-WKV gate, stream reduction and residual submission",
                "Complete H200 stream rows with declared width and stream count"),
        )
    ),
    _physical_implementation(KernelType.VECTOR, "elementwise", "pytorch_2_13_engram_mask",
        "ATen TensorIterator contiguous Engram token and history predicate dispatch",
        "One typed input and one Boolean mask result per element",
        launch_algorithms=tuple(f"pytorch_2_13_engram_mask_{stage}"
            for stage in ("history_sentinel", "token_sentinel", "keep_tokens"))),
)


def _has_expert_alignment_program(spec, hardware):
    if "alignment_block_size" in spec.attributes:
        return True
    tokens, topk, experts = (spec.shape[name] for name in ("tokens", "topk", "experts"))
    if hardware.kernel_memory_model != "gpu_mshr" or not 0 < experts < 1024:
        return False
    if spec.launch.algorithm == "vllm_0_30_sm90_source_moe_align":
        return spec.launch.grid == (2, 1, 1) and spec.launch.block == (1024, 1, 1)
    if spec.launch.algorithm == "vllm_0_30_sm90_source_moe_count_and_sort":
        return (spec.launch.grid == (1, min(-(-(tokens * topk) // 256), 65535), 1)
                and spec.launch.block == (256, 1, 1))
    return False


def _has_expert_count_sort_program(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_moe_count_sort_source
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _moe_routing_global_atomic_service

    if not has_moe_count_sort_source(spec, hardware):
        return False
    if _moe_routing_global_atomic_service(spec, hardware) is not None:
        return True
    return ("alignment_block_size" in spec.attributes and spec.launch.block == (256, 1, 1)
            and spec.launch.grid == spec.source_count_sort_grid())


def _has_sm90_observed_alignment_program(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_cuda_expert_aux_work

    return has_cuda_expert_aux_work(spec, hardware) and hardware.moe_align_fill_bytes_per_s is not None


def _has_expert_unmasked_sum_program(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_moe_reduction import has_moe_reduction_source, reduction_tokens

    tokens, hidden = reduction_tokens(spec), spec.shape["hidden"]
    if hidden % 8 or not has_moe_reduction_source(spec, hardware):
        return False
    blocks = min(-(-(tokens * (hidden // 8)) // 256), 65535)
    return spec.launch.grid == (blocks, 1, 1) and spec.launch.block == (256, 1, 1)


_H200_EXPERT_AUX_DECLARATIONS = (
    _physical_implementation(KernelType.VECTOR, "fp8_group_quant", VLLM027_EXPERT_QUANT,
        "vLLM 0.27.1 per_token_group_quant_fp8 with row-major FP32 scales",
        "Contiguous BF16 groups of 128 with UE8M0 scale rounding", hardware_ids=("nvidia_h200",)),
    *(
        _physical_implementation(KernelType.VECTOR, variant, f"vllm_0_27_1_sm90_source_{variant}",
            "vLLM 0.27.1 TritonExperts assignment, separate activation and unmasked reduction",
            "H200 TP8 prepared global IDs, aligned BF16 inputs and no expert map",
            hardware_ids=("nvidia_h200",), two_step_applies=applies,
            two_step_uncovered=None if applies is None else "V3 routing requires complete alignment or reduction geometry")
        for variant, applies in (("moe_fill", None), ("moe_align", _has_expert_alignment_program),
            ("moe_count_and_sort", _has_expert_alignment_program), ("moe_act_and_mul", None),
            ("moe_sum", _has_expert_unmasked_sum_program))
    ),
    _physical_implementation(KernelType.VECTOR, "fp8_group_quant", "sm90_group128_fp8_fp32_scale",
        "vLLM per-token FP8 source with row-major FP32 scales",
        "BF16 or FP16 input with complete 128-value groups and FP32 scale writes",
        launch_algorithms=tuple(f"vllm_0_30_sm90_group128_fp8_quant_{dtype}_fp32_g{groups}_{bounds}_pdl"
            for dtype in ("bf16", "fp16") for groups in (1, 2, 4, 8, 16) for bounds in ("full", "bounds"))),
    _physical_implementation(KernelType.VECTOR, "fp8_group_quant", "sm90_group128_fp8_ue8m0_rounding",
        "vLLM per-token group quantization with power-of-two rounding and row-major FP32 scale storage",
        "Complete 128-value groups with source ceil/log2/exp2 operations",
        launch_algorithms=tuple(f"vllm_0_30_sm90_group128_fp8_quant_{dtype}_ue8m0_g{groups}_{bounds}_pdl"
            for dtype in ("bf16", "fp16") for groups in (1, 2, 4, 8, 16) for bounds in ("full", "bounds"))),
    _physical_implementation(KernelType.VECTOR, "fp8_group_quant", "sm90_silu_mul_group128_fp8_quant",
        "vLLM fused SiLU, expert projection multiply and group128 FP8 quantization on SM90",
        "Typed gate/up BF16 or FP16 input and separate FP8 values with FP32 scales",
        launch_algorithms=tuple(f"vllm_0_30_sm90_silu_mul_group128_fp8_quant_{dtype}"
            for dtype in ("bf16", "fp16"))),
    *(
        _physical_implementation(KernelType.VECTOR, variant, f"vllm_0_30_sm90_source_{variant}", evidence,
            "Single stage of the verified vLLM0.30 BF16 or FP16 expert body")
        for variant, evidence in (
            ("moe_fill", "vLLM SM90 naive routed expert assignment fill"),
            ("moe_act_and_mul", "vLLM SM90 separate SiLU and up multiplication"),
        )
    ),
    *(
        _physical_implementation(KernelType.VECTOR, variant, algorithm, evidence,
            "Expert routing with the resolved alignment block and routed row count",
            two_step_applies=_has_expert_alignment_program,
            two_step_uncovered="The stage needs the selected expert alignment size and routing program")
        for variant, algorithm, evidence in (
            ("moe_align", "vllm_0_30_sm90_source_moe_align", "vLLM SM90 alignment prefix and histogram submission"),
            ("moe_count_and_sort", "vllm_0_30_sm90_source_moe_count_and_sort", "vLLM SM90 per-expert count and sort"),
        )
    ),
    _physical_implementation(KernelType.VECTOR, "moe_count_and_sort", COUNT_SORT_VALID_GLOBAL_ALGORITHM,
        "vLLM SM90 valid-global expert rank and index store",
        "INT32 route-to-slot program with complete alignment metadata or qualified global atomic service",
        launch_algorithms=(COUNT_SORT_VALID_GLOBAL_ALGORITHM, "observed_moe_aux:moe_count_and_sort"),
        two_step_applies=_has_expert_count_sort_program,
        two_step_uncovered="Rank-returning atomics require the complete source program or the published saturation domain"),
    _physical_implementation(KernelType.VECTOR, "moe_align", "sm90_observed_vllm_alignment",
        "vLLM SM90 two-CTA histogram/prefix and sorted-index initialization observation",
        "INT32 routed IDs, selected output capacity and the independent one-CTA fill service",
        launch_algorithms=("observed_moe_aux:moe_align",),
        two_step_applies=_has_sm90_observed_alignment_program,
        two_step_uncovered="The observed alignment needs its two-CTA source and qualified fill service"),
    _physical_implementation(KernelType.VECTOR, "moe_sum", "vllm_0_30_sm90_source_moe_sum",
        "vLLM SM90 unmasked vec8 top-k reduction",
        "All routed outputs are valid and the hidden dimension is vec8-aligned",
        two_step_applies=_has_expert_unmasked_sum_program,
        two_step_uncovered="The output reduction needs its unmasked vec8 source schedule"),
)

_SM90_EXPERT_AUX_IDS = frozenset(
    impl.identity for impl in (*_H200_EXPERT_AUX_DECLARATIONS, *H200_VLLM027_QUANTIZERS))


def _has_sm90_vector_norm(spec, hardware):
    return spec.dtype == "bf16" and hardware.supports_source_contract("vllm_source_vector_launch_binding")


def _has_sm90_observed_norm(spec, hardware):
    return (spec.dtype == "bf16" and hardware.kernel_memory_model == "gpu_mshr"
            and "source_bound_block_reduction" in spec.launch.parameters
            and spec.launch.parameters["source_bound_block_reduction"] == 1.0)


def _has_gpu_vector_norm(spec, hardware):
    del hardware
    return (SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER in spec.launch.parameters
        or SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER in spec.launch.parameters)


def _has_sm80_vector_norm(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_a800_fp16_rmsnorm_single_cta_program

    return (_has_gpu_vector_norm(spec, hardware)
            or has_a800_fp16_rmsnorm_single_cta_program(spec, hardware))


def _has_cann_vector_norm(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_cann_normalization import has_cann_normalization_source
    return has_cann_normalization_source(spec, hardware) and "cann_tiling_key" in spec.launch.parameters


def _has_sm80_vector_task(spec, hardware):
    del hardware
    return SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER in spec.launch.parameters


def silu_block_issue_counts(spec, hardware):
    """Read the compiled wave counts for an already bound SiLU call."""
    if (spec.hardware_id != hardware.hardware_id or spec.variant != "silu"
            or not hardware.supports_source_contract("maca_wave64_vector_issue")):
        raise ValueError("SiLU block issue requires a bound MACA source")
    return source_launch_function(spec.hardware_id, "silu_block_issue_counts")(spec.shape["intermediate"])


def _identifies_maca_silu(spec):
    return (spec.launch.algorithm == "observed_vector:silu"
            or SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER in spec.launch.parameters)


def _has_maca_silu_program(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (
        _metax_full_graph_norm_execution_kernel, has_maca_silu_dependency_services,
    )

    execution = _metax_full_graph_norm_execution_kernel(spec, hardware)
    return has_maca_silu_dependency_services(execution, hardware)


def _identifies_sm80_silu(spec):
    return (SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER in spec.launch.parameters
        or SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER in spec.launch.parameters)


def _has_sm80_prmt_cast(spec, hardware):
    del spec
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_sm80_logits_prmt_service

    return has_sm80_logits_prmt_service(hardware)


def _has_gpu_rotary_dependency(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_rotary import has_gpu_rotary_source

    return (hardware.analytical_vector_dependency_paths
            and has_gpu_rotary_source(spec, hardware))


def _has_maca_rope_program(spec, hardware):
    del hardware
    return SOURCE_QK_ROPE_LOOP_PARAMETER in spec.launch.parameters


def _has_cann_rotary_program(spec, hardware):
    del hardware
    return (SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER in spec.launch.parameters
        or "source_bound_atb_bf16_rope_dag" in spec.launch.parameters)


def _has_cann_swiglu_program(spec, hardware):
    del hardware
    return "swiglu_total_tiles" in spec.launch.parameters


def _has_cann_expert_token_program(spec, hardware):
    del hardware
    return "cann_moe_compute_expert_tokens_mix_aiv_1_0" in spec.launch.parameters


def _has_cann_elementwise_program(spec, hardware):
    return (hardware.kernel_memory_model == "npu_tile" and spec.dtype == "bf16"
            and SOURCE_CANN_BF16_ELEMENTWISE_DAG_PARAMETER in spec.launch.parameters)


def _has_cann_compare_cast_service(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_cann_compare_cast_service
    return has_cann_compare_cast_service(spec, hardware)


def _has_maca_moe_sum_program(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import _metax_moe_sum_source_service

    mechanism = hardware.imcontinuous_vec4_reduction_source_service
    return (mechanism is not None and spec.dtype == "bf16" and spec.shape["tokens"] == 1
        and spec.shape["topk"] in mechanism["programs"]
        and _metax_moe_sum_source_service(spec, hardware) is not None)


def _has_moe_activation_scalar_round(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_moe_activation_scalar_round_service

    return has_moe_activation_scalar_round_service(spec, hardware)


_COMMON_VECTOR_DECLARATIONS = (
    _physical_implementation(KernelType.VECTOR, "elementwise", CANN_ROTARY_MUL_ALGORITHM,
        "CANN 8.5.1 BF16 ND head broadcast Mul",
        "Compiled AIV tile ownership with separate Cast, Mul and round stages",
        hardware_ids=("ascend_910b",)),
    _physical_implementation(KernelType.VECTOR, "rotary", MACA_INDUCTOR_LLAMA_ROTARY,
        "vLLM-MetaX 0.24 Llama-3.1-8B TP1 Inductor foreach dual-output RoPE, selected Triton TTGIR",
        "One K/Q grid with packed BF16 input, INT64 positions, BF16 table and separate BF16 outputs",
        hardware_ids=("metax_c500",)),

    _physical_implementation(KernelType.VECTOR, "reduce", "cann_argmax_v2_fp32_int32_key3",
        "CANN 8.5.1 ArgOpsTiling and TIK ArgCommon on Ascend 910B",
        "Large contiguous FP32 last axis with INT64 axis operand and INT32 index output",
        hardware_ids=("ascend_910b",)),
    _physical_implementation(KernelType.VECTOR, "qkv_rmsnorm_rope", "ascend_fused_qkv_rmsnorm_rope",
        "vLLM-Ascend fused Q/K normalization and NeoX rotary followed by a tiled V copy",
        "Source-selected row tiles with directional loads, vector arithmetic and stores",
        hardware_ids=("ascend_910b",), launch_algorithms=("vllm_ascend_split_qkv_rmsnorm_rope",),
        two_step_applies=lambda spec, hw: isinstance(spec.launch.source_program, VectorCoreStageProgram),
        two_step_uncovered="The source V tile must fit at least one row in its 85 KiB UB budget"),
    _physical_implementation(KernelType.VECTOR, "vllm_logits_fp32_cast", "sm80_torch28_prmt_logits_cast",
        "Torch 2.8 SM80 BF16-to-FP32 Copy with one PRMT per value",
        "Contiguous BF16 logits with independently characterized PRMT issue service at 1140 MHz",
        launch_algorithms=("pytorch_2_8_sm80_bfloat_to_float_prmt",), hardware_ids=("nvidia_a800",),
        two_step_applies=_has_sm80_prmt_cast,
        two_step_uncovered="The static PRMT lane service is qualified only at 1140 MHz on A800"),
    _physical_implementation(KernelType.VECTOR, "moe_count_and_sort", "sm80_vllm_count_and_sort",
        "vLLM SM80 CUDA rank-returning expert count and sort",
        "INT32 routes with a source-defined output slot and qualified global atomic service",
        hardware_ids=("nvidia_a800",),
        launch_algorithms=("moe_count_and_sort", "observed_moe_aux:moe_count_and_sort"),
        two_step_applies=_has_expert_count_sort_program,
        two_step_uncovered="The global atomic service requires its qualified counter count and saturated CTA grid"),
    *(
        _physical_implementation(KernelType.VECTOR, "elementwise", CANN_COMPARE_CAST_ALGORITHMS[operation], evidence,
            "Typed routing-mask operands and a single serialized AIV completion service",
            hardware_ids=("ascend_910b",), two_step_applies=_has_cann_compare_cast_service,
            two_step_uncovered="The selected compare or cast has no bound serialized AIV service")
        for operation, evidence in (
            ("notequal_int32_bool", "CANN aclnnNeScalar_NotEqual INT32-to-BOOL source"),
            ("cast_bool_bf16", "CANN dynamic Cast BOOL-to-BF16 source"),
        )
    ),
    _physical_implementation(KernelType.VECTOR, "rmsnorm", "sm90_observed_vec8_weighted_row_norm",
        "vLLM BF16 vec8 weighted 2D RMSNorm with CUB block reduction",
        "The recorded launch uses one block per input row with SM90 register and shared-memory limits",
        hardware_ids=("nvidia_h200", "nvidia_h20"), launch_algorithms=("observed_sm90_vllm_bf16_vec8_rmsnorm",),
        two_step_applies=_has_sm90_vector_norm,
        two_step_uncovered="The weighted vec8 row entry requires SM90 BF16 normalization services"),
    *(
        _physical_implementation(KernelType.VECTOR, variant, f"{source}_{variant}", evidence,
            "Selected normalization rows, source reduction and typed loads and stores",
            launch_algorithms=algorithms, hardware_ids=(hardware_id,), two_step_applies=applies,
            two_step_uncovered="The selected normalization lacks its priced source reduction program")
        for variant in ("rmsnorm", "add_rmsnorm")
        for hardware_id, source, evidence, algorithms, applies in (
            ("nvidia_h200", "vllm_0_30_sm90", "vLLM SM90 source normalization dispatch",
                (f"vllm_0_30_sm90_source_{variant}",), _has_sm90_vector_norm),
            ("nvidia_h20", "h20_vllm_0_30_sm90", "vLLM SM90 source normalization dispatch",
                (f"vllm_0_30_sm90_source_{variant}",), _has_sm90_vector_norm),
            ("nvidia_h200", "observed_vllm_sm90", "Observed vLLM SM90 BF16 CUB norm source and CTA width",
                ((f"observed_vector:{variant}", "observed_sm90_vllm_bf16_vec8_add_rmsnorm")
                 if variant == "add_rmsnorm" else (f"observed_vector:{variant}",)), _has_sm90_observed_norm),
            ("nvidia_a800", "vllm_sm80", "vLLM SM80 CTA normalization source",
                (variant, f"observed_vector:{variant}"), _has_sm80_vector_norm),
            ("metax_c500", "vllm_maca", "vLLM MACA BF16 CTA normalization source",
                (variant, f"observed_vector:{variant}"), _has_gpu_vector_norm),
            ("ascend_910b", "cann", "CANN AIV normalization tiling and typed statistics outputs",
                (f"aclnn_{variant}", f"observed_vector:{variant}"), _has_cann_vector_norm),
        )
    ),
    *(
        _physical_implementation(KernelType.VECTOR, variant, identity, evidence,
            "Exact source vector launch and typed execution dependencies",
            launch_algorithms=algorithms, hardware_ids=(hardware_id,), two_step_applies=applies,
            two_step_uncovered="The launch lacks the source condition for the typed vector stages")
        for variant, identity, evidence, hardware_id, algorithms, applies in (
            *( (variant, "sm80_vllm_qk_rotary", "vLLM SM80 Q/K NeoX cache and pair access loop",
                "nvidia_a800", (variant, f"observed_vector:{variant}"), _has_gpu_rotary_dependency)
                for variant in ("rope", "rotary")),
            *((variant, "h20_sm90_vllm_qk_rotary", "vLLM SM90 source Q/K cache and pair access loop",
                "nvidia_h20", tuple(f"vllm_{runtime}_sm90_source_{variant}"
                    for runtime in ("0_11", "0_27", "0_30")), _has_gpu_rotary_dependency)
                for variant in ("rope", "rotary")),
            *((variant, "sm90_vllm_qk_rotary", "vLLM SM90 source Q/K cache and pair access loop",
                "nvidia_h200", (
                    f"observed_sm90_vllm_qk_rotary:{variant}",
                    *(f"vllm_{runtime}_sm90_source_{variant}" for runtime in ("0_11", "0_27", "0_30"))),
                _has_gpu_rotary_dependency)
                for variant in ("rope", "rotary")),
            *( (variant, "maca_vllm_qk_rotary", "vLLM MACA typed Q and K sequential rotary loops",
                "metax_c500", (variant, f"observed_vector:{variant}"), _has_maca_rope_program)
                for variant in ("rope", "rotary")),
            *( (variant, "cann_aiv_rotary", "CANN AIV gather or ATB rotary source program",
                "ascend_910b", (f"aclnn_{variant}", f"observed_vector:{variant}"), _has_cann_rotary_program)
                for variant in ("rope", "rotary")),
            *( (variant, "cann_aiv_swiglu", "CANN SwiGLU tile queue and vector exp/div stages",
                "ascend_910b", (f"aclnn_{variant}", f"observed_vector:{variant}"), _has_cann_swiglu_program)
                for variant in ("activation", "silu", "moe_swiglu")),
            ("silu", "sm80_vllm_silu_and_mul", "vLLM SM80 BF16 source activation task",
                "nvidia_a800", ("silu", "observed_vector:silu"), _has_sm80_vector_task),
            ("elementwise_pytorch_vec4", "sm80_aten_vec4_binary", "ATen SM80 vec4 typed dependency task",
                "nvidia_a800", ("elementwise_pytorch_vec4", "observed_vector:elementwise_pytorch_vec4",
                    "observed_vector:elementwise"), _has_sm80_vector_task),
            ("elementwise", "cann_aiv_broadcast_one_dim", "CANN BF16 Add/Mul BroadcastOneDim source tiling",
                "ascend_910b", ("aclnn_elementwise", "observed_vector:elementwise"), _has_cann_elementwise_program),
            ("moe_compute_expert_tokens", "cann_moe_compute_expert_tokens", "CANN AIV expert token search launch",
                "ascend_910b", ("aclnn_moe_compute_expert_tokens", "observed_moe_aux:moe_compute_expert_tokens"),
                _has_cann_expert_token_program),
        )
    ),
    _physical_implementation(KernelType.VECTOR, "silu", "sm90_vllm_row_silu",
        "vLLM SM90 typed row pointwise SiLU and up multiply",
        "Contiguous source gate and up rows with the matched compiled execution program",
        launch_algorithms=("vllm_0_30_sm90_source_silu", "vllm_0_30_sm90_silu_mul_clamp_vec8")),
    *(_physical_implementation(KernelType.VECTOR, variant, "maca_vllm_bd_opt_silu",
        "MACA vLLM BF16 packed act_and_mul_kernel_bd_opt source",
        "Packed BF16 CTA operand loads, exp/reciprocal and store dependencies",
        launch_algorithms=algorithms, hardware_ids=("metax_c500",), identifies=_identifies_maca_silu,
        two_step_applies=_has_maca_silu_program,
        two_step_uncovered="The packed launch lacks its typed BF16 CTA layout or matching exp/reciprocal service")
      for variant, algorithms in (("activation", ("activation",)), ("silu", ("silu", "observed_vector:silu")))),
    _physical_implementation(KernelType.VECTOR, "activation", "sm80_vllm_silu_and_mul",
        "vLLM SM80 BF16 scalar activation-and-multiply CTA",
        "Matching CTA source reduction and typed scalar SiLU timing services",
        launch_algorithms=("activation",), hardware_ids=("nvidia_a800",), identifies=_identifies_sm80_silu),
    _physical_implementation(KernelType.VECTOR, "flash_mla_metadata", "maca_flash_mla_metadata",
        "MACA FlashMLA scheduler metadata generator",
        "Current request lengths and scheduler/split metadata outputs",
        launch_algorithms=("observed_flash_mla_metadata:flash_mla_metadata",), hardware_ids=("metax_c500",)),
    _physical_implementation(KernelType.VECTOR, "moe_sum", METAX_MOE_SUM_ALGORITHM,
        "PyTorch MACA InputPerOutputImcontinuousReduceKernel BF16 sum specialization",
        "BF16 routed values and an explicitly identified output slice",
        hardware_ids=("metax_c500",), two_step_applies=_has_maca_moe_sum_program,
        two_step_uncovered="The CTA reduction service covers single-token BF16 sums with supported top-k; the multi-token schedule is unbound"),
    _physical_implementation(KernelType.VECTOR, "moe_act_and_mul", "sm80_moe_silu_mul",
        "vLLM 0.11 CUDA scalar SiLU and up multiplication, one CTA per routed row",
        "Selected 1024-thread CTA with a typed scalar SiLU round and ordered load, gate and store",
        launch_algorithms=("moe_act_and_mul", "observed_moe_aux:moe_act_and_mul"),
        hardware_ids=("nvidia_a800",), two_step_applies=_has_moe_activation_scalar_round,
        two_step_uncovered="The selected non-1024-thread launch or hardware lacks a typed scalar SiLU round service"),
)


_PIM_COMPUTE_DECLARATIONS = (
    _physical_implementation(KernelType.GEMM, "gemm", "pim_bank_matmul",
        "UniNDP compatibility observation and bank-attached matmul operand stream",
        "Declared homogeneous matrix operands on the PIM bank model",
        hardware_ids=("samsung_hbm_pim",), launch_algorithms=("observed_gemm:gemm",)),
    *(_physical_implementation(KernelType.GEMM, "gemm", identity, evidence,
        "Bank or scratchpad compatibility model with declared homogeneous matrix operands and tiling",
        hardware_ids=(hardware_id,), launch_algorithms=("observed_gemm:gemm",), identifies=_is_tiled_observation)
      for hardware_id, identity, evidence in (
        ("groq_lpu", "lpu_bank_matmul_reference", "Groq bank-attached matrix compatibility ABI"),
        ("ucb_gemmini", "gemmini_systolic_matmul_reference", "Gemmini systolic scratchpad compatibility ABI"),
      )),
    *(
        _physical_implementation(KernelType.VECTOR, variant, "pim_bank_" + variant,
            "UniNDP compatibility observation and PIM bank stream for the declared vector operation",
            "Typed input/output elements and explicit bank-attached execution stages",
            hardware_ids=("samsung_hbm_pim",), launch_algorithms=(f"observed_vector:{variant}",))
        for variant in ("elementwise", "silu", "rmsnorm", "add_rmsnorm", "rotary")
    ),
)


_SOURCE_VECTOR_ROOFLINE = CostModelBinding("VectorPredictor.operator_roofline", "operator_roofline",
    "Source-defined vector operations and typed operand traffic")
_METAX_MOE_AUX_TWO_STEP = CostModelBinding("VectorPredictor.two_step", "two_step",
    "Observed MACA launch geometry with source-level routing work and typed operand traffic",
    mechanism="aggregate_source_operator")
_METAX_MOE_AUX_PEAK = CostModelBinding(
    "VectorPredictor.moe_auxiliary_peak", "moe_auxiliary_peak",
    "Source-bound C500 auxiliary routing work and typed operand traffic",
    mechanism="aggregate_source_operator")
_METAX_MOE_AUX_VARIANTS = frozenset((
    "moe_topk", "moe_routed_id_extent", "moe_count_and_sort", "moe_align_opt_128"))
_LAUNCHED_VECTOR_MODEL_GAPS = tuple(
    KernelImplementation(KernelType.VECTOR, variant, identity, evidence,
        _METAX_MOE_AUX_TWO_STEP
            if hardware_id == "metax_c500" and variant in _METAX_MOE_AUX_VARIANTS else None,
        _SOURCE_VECTOR_ROOFLINE,
        two_step_gap=(None if hardware_id == "metax_c500" and variant in _METAX_MOE_AUX_VARIANTS else
            "The retained launch has no bound instruction and memory dependency program"),
        hardware_ids=(hardware_id,), launch_algorithms=(algorithm,) if isinstance(algorithm, str) else algorithm)
    for hardware_id, variant, identity, algorithm, evidence in (
        ("nvidia_a800", "moe_align", "sm80_moe_align_histogram", ("moe_align", "observed_moe_aux:moe_align"),
            "vLLM CUDA regular alignment histogram and prefix kernel"),
        ("nvidia_a800", "moe_align_small_batch", "sm80_moe_align_small_batch", ("moe_align_small_batch", "observed_moe_aux:moe_align_small_batch"),
            "vLLM CUDA small-batch alignment entry"),
        ("nvidia_a800", "moe_reduce", "sm80_aten_bf16_expert_reduce", ("pytorch_2_8_sum_out", "observed_moe_aux:moe_reduce"),
            "PyTorch 2.8 CUDA BF16 TensorIterator reduction and source output slices"),
        ("nvidia_a800", "moe_sum", "sm80_vllm_bf16_moe_sum", ("moe_sum", "observed_moe_aux:moe_sum"),
            "vLLM CUDA expert output reduction distinct from ATen reduce_kernel"),
        ("nvidia_a800", "moe_topk", "sm80_vllm_gating_topk", "moe_topk",
            "vLLM CUDA top-k softmax routing with source dtype and CTA geometry"),
        ("nvidia_h200", "moe_align_small_batch", "sm90_moe_align_small_batch", "observed_moe_aux:moe_align_small_batch",
            "vLLM SM90 small-batch expert alignment entry"),
        ("nvidia_h200", "moe_act_and_mul", "sm90_observed_packed_expert_silu",
            ("observed_moe_aux:moe_act_and_mul", "observed_cu129_sm90_packed_bf16_silu"),
            "vLLM SM90 packed BF16 SwiGLU entry in canonical MoE profiles"),
        ("nvidia_h200", "moe_sum", "sm90_observed_indexed_expert_sum",
            ("observed_moe_aux:moe_sum", "observed_cu129_sm90_unmasked_bf16_sum"),
            "vLLM SM90 expert output reduction with an indexed sum ABI"),
        ("nvidia_h200", "moe_fill", "sm90_aten_expert_integer_fill", "observed_moe_aux:moe_fill",
            "ATen vectorized INT32 initialization in the CUDA source recipe"),
        ("metax_c500", "moe_fill", "maca_aten_expert_integer_fill", "observed_moe_aux:moe_fill",
            "MACA ATen vectorized INT32 fill"),
        ("metax_c500", "moe_silu", "maca_aten_expert_silu", "pytorch_2_4_metax_bf16_silu_elementwise",
            "MACA ATen BF16 unary TensorIterator source layout"),
        ("metax_c500", "moe_mul", "maca_aten_expert_mul", "pytorch_2_4_metax_bf16_mul_elementwise",
            "MACA ATen BF16 binary TensorIterator source layout"),
        ("metax_c500", "elementwise", "maca_fa2_attention_tensor_copy", "observed_flash_attention_copy:elementwise",
            "MACA FA2 observed TensorIterator output copies with layout and variant checked"),
        ("metax_c500", "elementwise", "maca_fa_mla_metadata_fill", "observed_flash_mla_bool_fill:elementwise",
            "MACA FlashMLA explicitly observed ATen boolean fill"),
        ("metax_c500", "elementwise", "maca_fa2_scan_init", "observed_cub_device_scan:scan_init",
            "MACA FA2 CUB initializes the per-request prefix scan tile state"),
        ("metax_c500", "elementwise", "maca_fa2_scan_prefix", "observed_cub_device_scan:scan",
            "MACA FA2 CUB reads and writes the per-request prefix array"),
        ("nvidia_h200", "silu", "sm90_cu129_vllm_packed_bf16_silu", "observed_cu129_sm90_packed_bf16_silu",
            "vLLM 0.30 cu129 SM90 unclamped packed BF16 activation with its compiled resources"),
        ("nvidia_h200", "silu", "sm90_vllm_packed_bf16_silu", "observed_sm90_packed_bf16_silu:silu",
            "vLLM SM90 packed BF16 act_and_mul_kernel source symbol"),
        ("metax_c500", "elementwise", "maca_aten_vec4_binary", "observed_maca_aten_vec4_binary:elementwise",
            "MACA ATen BF16 binary vectorized_elementwise_kernel with four lanes"),
        ("nvidia_h200", "elementwise", "sm90_torch213_full_vec8_binary", "observed_torch213_sm90_full_vec8_binary",
            "Torch 2.13 CUDA 12.9 native BF16 full vec8 binary load, opmath and store"),
        ("nvidia_h200", "elementwise", "sm90_aten_vec8_binary", "observed_sm90_aten_vec8_binary:elementwise",
            "CUDA ATen BF16 binary vectorized_elementwise_kernel with eight lanes"),
        ("nvidia_h200", "add_rmsnorm", "sm90_vllm011_fused_norm", "vllm_0_11_sm90_add_rmsnorm_geometry_partial",
            "vLLM 0.11 fused add-RMSNorm host dispatch with unresolved compiled vector alignment"),
        *( (hardware_id, "dsv32_embed_norm", f"{hardware_id}_v32_fused_embedding_rmsnorm", "vllm_v32_fused_embed_norm_triton",
            "vLLM V3.2 fused embedding output and RMSNorm Triton source")
           for hardware_id in ("nvidia_a800", "nvidia_h200", "nvidia_h20")),
        ("nvidia_h200", "rmsnorm", "sm90_vllm011_scalar_rmsnorm", "vllm_0_11_sm90_source_rmsnorm",
            "vLLM 0.11 SM90 scalar RMSNorm host dispatch"),
        *(("nvidia_h200", variant, f"sm90_vllm027_{variant}", f"vllm_0_27_sm90_source_{variant}",
            "vLLM 0.27 SM90 vector launch selector with its validated source layout")
          for variant in ("rmsnorm", "add_rmsnorm", "silu")),
        *(("metax_c500", "elementwise", f"maca_aten_{loop}", f"pytorch_2_4_metax_3_7_2_elementwise_{loop}",
            "ATen MACA arity-two TensorIterator source traversal and broadcast strides")
          for loop in ("2_2_broadcast", "3_2_dim0_contiguous", "3_2_dim0_contiguous_arg1_dim1_broadcast")),
        *(("metax_c500", variant, identity, algorithm, evidence)
          for variant, identity, algorithm, evidence in (
            ("moe_router_logit_cast", "maca_router_logit_widen", "torch_metax_router_logit_widen", "ATen vectorized BF16 router logit cast"),
            ("moe_routing_weight_norm", "maca_routing_weight_row_sum", "torch_metax_routing_weight_row_sum", "ATen output-split routing weight row sum"),
            ("moe_routing_weight_scale", "maca_routing_weight_scale", "torch_metax_routing_weight_scale", "ATen TensorIterator division by the routed-weight row sum"),
            ("moe_routed_id_widen", "maca_routed_id_widen", "torch_metax_routed_id_widen", "ATen unrolled routed-ID widening TensorIterator"),
            ("moe_routed_id_extent", "maca_routed_id_extent_reduce", "torch_metax_routed_id_extent_reduce", "ATen single-output ReduceConfig over routed IDs"),
            ("moe_count_and_sort", "maca_routed_token_histogram", "torch_metax_kernel_histogram1d_routed_token_count", "Observed ATen kernelHistogram1D routed-token counter"),
            ("moe_align_opt_128", "maca_moe_align_128", "vllm_metax_0_24_moe_align_block_size_opt_128_expert", "Observed vLLM MACA 128-expert cooperative alignment"),
            ("moe_expert_map_lookup", "maca_expert_map_lookup", "torch_metax_expert_map_lookup", "ATen TensorIterator over padded expert block IDs"),
            ("moe_act_and_mul", "maca_moe_act_and_mul", "vllm_0_24_metax_bf16_act_and_mul", "vLLM MACA BF16 routed-row activation gate launch"),
            ("moe_fill", "maca_aten_expert_small_integer_fill", "pytorch_2_4_metax_int32_fill", "ATen small INT32 nullary fill"),
            ("moe_fill", "maca_aten_expert_large_integer_fill", "pytorch_2_4_metax_int32_fill_nullary_opt", "ATen large INT32 nullary fill with vector-width selection"),
            ("moe_topk", "maca_moe_routing_topk", "vllm_0_24_metax_topk_gating_softmax", "vLLM MACA topkGatingSoftmax with four compiled 32-lane partitions"),
          )),
        *(("ascend_910b", variant, f"cann_{variant}", f"aclnn_{variant}", source)
            for variant, source in (
                ("moe_cast", "CANN routing Cast"),
                ("moe_finalize_routing", "CANN MoeFinalizeRouting"),
                ("moe_range", "CANN Range with INT32 output"),
                ("moe_abs", "CANN Abs over route weights"),
                ("moe_token_unpermute", "CANN MoeTokenUnpermute source"),
            )),
    )
)


_SOURCE_VECTOR_MODEL_GAPS = tuple(
    KernelImplementation(KernelType.VECTOR, variant, identity, evidence, None,
        CostModelBinding("VectorPredictor.operator_roofline", "operator_roofline",
            "Selected source branch with typed operand traffic and logical work"),
        two_step_gap=gap, hardware_ids=(hardware_id,), launch_algorithms=algorithms)
    for hardware_id, variant, identity, algorithms, evidence, gap in (
        *(("ascend_910b", variant, f"cann_{variant}", (f"aclnn_{variant}",), evidence, gap)
          for variant, evidence, gap in (
            ("moe_init_routing", "CANN legacy three-input, three-output BF16 routing with full active extent",
             "Legacy InitRouting requires its selected full-extent worker program. Larger key0 sorts need grouped merge services; keys 1 and 2 need workspace handoffs, inverse scatter and indexed row copies, with suspended multi-list merging on key2"),
            ("moe_transpose", "CANN legacy dynamic INT32 routing transpose and contiguous output",
             "The request supplies no observed TBE scenario or per-AIV transpose tiling. Compiled legacy scenarios also require independent VNCHWCONV and strided UB-copy services"),
            ("moe_gating_topk", "CANN ungrouped per-row softmax and sorted top-k",
             "Gating requires the FP32 two-output ungrouped ABI, a source-ordered sort for its list geometry, and a single GatherMask repeat for the local ID queue (topk <= 32)"),
            ("moe_init_routing_v2", "CANN MoeInitRouting V2 full-load or workspace routing",
             "V2 requires the full-range public ABI. Multi-group full-load sorts and one-/multi-core workspace handoffs need their selected instruction and synchronization programs"),
            ("moe_init_routing_v3", "CANN MoeInitRouting V3 full-load or workspace routing",
             "V3 requires the full-range public ABI. Multi-group full-load sorts and one-/multi-core workspace handoffs need their selected instruction and synchronization programs"),
          )),
        *(("nvidia_a800", variant, "sm80_aten_int32_to_int64", ("pytorch_2_8_sm80_int32_to_int64",),
            "ATen 2.8 SM80 unrolled INT-to-Long TensorIterator Copy",
            "The sign extension and typed traffic have no per-CTA copy dependency model")
          for variant in ("elementwise", "vllm_embedding_id_widen")),
        *(("metax_c500", variant, identity, algorithms, evidence,
            "The sign extension and typed traffic have no per-CTA copy dependency model")
          for variant in ("elementwise", "vllm_embedding_id_widen")
          for identity, algorithms, evidence in (
              ("maca_aten_int32_to_int64_generic", ("pytorch_2_4_metax_3_7_2_int32_to_int64",),
                "ATen MACA generic INT-to-Long TensorIterator Copy"),
              ("maca_aten_int32_to_int64_packed", ("pytorch_2_4_metax_3_7_2_int32_to_int64_optimized",
                    "pytorch_2_4_metax_3_7_2_int32_to_int64_optimized_tail"),
                "ATen MACA packed INT-to-Long Copy with full or scalar-tail execution"),
          )),
        ("metax_c500", "vllm_logits_fp32_cast", "maca_aten_bf16_to_float_generic",
            ("pytorch_2_4_metax_3_7_2_bfloat_to_float_generic",),
            "ATen MACA generic BF16-to-Float TensorIterator Copy",
            "The bit expansion and typed traffic have no per-CTA copy dependency model"),
        ("metax_c500", "vllm_logits_fp32_cast", "maca_aten_bf16_to_float_packed",
            ("pytorch_2_4_metax_3_7_2_bfloat_to_float", "pytorch_2_4_metax_3_7_2_bfloat_to_float_tail"),
            "ATen MACA packed BF16-to-Float Copy with full or scalar-tail execution",
            "The bit expansion and typed traffic have no per-CTA copy dependency model"),
        ("metax_c500", "vllm_logits_row_select", "maca_aten_scalar_advanced_indexing",
            ("pytorch_2_4_metax_3_7_2_index_elementwise_1_1", "pytorch_2_4_metax_3_7_2_index_elementwise_1_2"),
            "ATen MACA scalar advanced indexing with one or two iterator dimensions",
            "The indexed accesses have no per-CTA address and copy dependency model"),
        *((hardware_id, variant, f"{architecture}_aten_vectorized_row_gather",
            (f"pytorch_2_8_{architecture}_vectorized_row_gather",),
            f"ATen {architecture.upper()} vectorized_gather_kernel<16,long> for advanced indexing or large-index index_select",
            "The indexed accesses have no per-CTA address and copy dependency model")
          for hardware_id, architecture in (("nvidia_a800", "sm80"), ("nvidia_h200", "sm90"))
          for variant in ("gather", "vllm_logits_row_select")),
        *((hardware_id, "gather", f"{architecture}_aten_embedding_small_index",
            (f"pytorch_2_8_{architecture}_embedding_small_index",),
            f"ATen {architecture.upper()} small-index embedding index_select",
            "The repeated index loads and typed traffic have no per-CTA copy dependency model")
          for hardware_id, architecture in (("nvidia_a800", "sm80"), ("nvidia_h200", "sm90"))),
        ("metax_c500", "vllm_plain_greedy_sample", "maca_aten_int64_to_int32",
            ("pytorch_2_4_metax_3_7_2_int64_to_int32",),
            "ATen MACA small Long-to-Int TensorIterator Copy after greedy sampling",
            "The strided low-word loads and INT32 stores have no per-CTA copy dependency model"),
        *((hardware_id, "vllm_plain_greedy_sample", f"{architecture}_aten_int64_to_int32",
            (f"pytorch_2_8_{architecture}_int64_to_int32",),
            f"ATen {architecture.upper()} Long-to-Int TensorIterator Copy after greedy sampling",
            "The strided low-word loads and INT32 stores have no per-CTA copy dependency model")
          for hardware_id, architecture in (("nvidia_a800", "sm80"), ("nvidia_h200", "sm90"))),
        *(("nvidia_h200", variant, "sm90_aten_int32_to_int64", ("pytorch_2_8_sm90_int32_to_int64",),
            "ATen 2.8 SM90 unrolled INT-to-Long TensorIterator Copy",
            "The sign extension and typed traffic have no per-CTA copy dependency model")
          for variant in ("elementwise", "vllm_embedding_id_widen")),
        *(("nvidia_h200", variant, identity, algorithms, evidence,
            "The selected TensorIterator work has no per-CTA copy or index dependency model")
          for variant, identity, algorithms, evidence in (
            ("elementwise", "sm90_aten_legacy_nocast", ("pytorch_2_8_sm90_legacy_nocast",), "ATen 2.8 unrolled no-cast CUDA TensorIterator"),
            ("elementwise", "sm90_aten_vectorized_nocast", ("pytorch_2_8_sm90_vectorized_nocast",), "ATen 2.8 vectorized no-cast CUDA TensorIterator"),
            ("elementwise", "sm90_aten_moe_logits_float", ("pytorch_2_8_sm90_moe_logits_float",), "ATen 2.8 contiguous BF16 router logits promotion"),
            ("vllm_logits_fp32_cast", "sm90_aten_bf16_to_float", ("pytorch_2_8_sm90_bfloat_to_float",), "ATen 2.8 contiguous BF16-to-FP32 Copy"),
          )),
        *(("metax_c500", "gather", f"maca_{algorithm}", (algorithm,), evidence,
            "The index-select branch has no per-CTA address and copy dependency model")
          for algorithm, evidence in (
              ("aten_index_select_small_index", "ATen MACA indexSelectSmallIndex loops over the source index list"),
              ("aten_index_select_large_index", "ATen MACA indexSelectLargeIndex distributes output elements"),
          )),
        ("metax_c500", "gather", "maca_aten_cat_array_batched_copy",
            ("pytorch_2_4_metax_3_7_2_cat_array_batched_copy",),
            "ATen MACA CatArrayBatchedCopy for contiguous BF16 inputs",
            "The concatenation payload has no per-CTA copy dependency model"),
    )
)


_GREEDY_SCAN = CostModelBinding("VectorPredictor.analytical_without_launch", "analytical_without_launch",
    "Plain greedy stage scans FP32 logits or materializes index conversions at their source storage widths")

_TYPED_MATERIALIZATION = CostModelBinding("VectorPredictor.analytical_without_launch", "analytical_without_launch",
    "Separately materialized source operands at declared widths and hardware memory bandwidth",
    mechanism="typed_source_materialization")

_H200_DSV32_IDLE_NORM = CostModelBinding(
    "VectorPredictor.analytical_without_launch", "analytical_without_launch",
    "Single-row idle replica norm and RoPE with no KV cache slots or index K output",
    mechanism="explicit_idle_norm_source_math")

_ANALYTICAL_ROUTER_TOPK = CostModelBinding(
    "VectorPredictor.analytical_without_launch", "analytical_without_launch",
    "Versioned router softmax and top-k mathematical work with no claimed native launch",
    mechanism="explicit_router_mathematical_program")
_COLUMN_ADDMM = CostModelBinding(
    "GEMMPredictor.analytical_without_launch", "analytical_without_launch",
    "BF16 column shard contraction and in-place beta-one addition, including the prior output read",
    mechanism="bf16_inplace_addmm_v1")
_ASCEND018_MOE_SOURCE_AGGREGATE = CostModelBinding(
    "VectorPredictor.analytical_without_launch", "analytical_without_launch",
    "Source-level Ascend0.18 owner-mask and dispatch work at logical operand widths",
    mechanism="ascend_0_18_moe_source_aggregate")


def _analytical_vector_binding(spec):
    if spec.launch is not None or spec.kind is not KernelType.VECTOR:
        return None
    if spec.variant == "vllm_plain_greedy_sample":
        return _GREEDY_SCAN
    if (spec.hardware_id == "nvidia_h200" and spec.variant == "dsv32_fused_norm_rope"
            and spec.shape["rows"] == 1 and spec.attributes["cache_slot_scope"] == "no_metadata_no_cache_slots"):
        return _H200_DSV32_IDLE_NORM
    if (spec.variant == "moe_topk"
            and "source_program" in spec.attributes
            and "mathematical_program" in spec.attributes
            and spec.attributes["source_program"] == "vllm_0_11_fp32_softmax_topk"
            and spec.attributes["mathematical_program"] == "fp32_softmax_topk_flops_bytes_v1"):
        return _ANALYTICAL_ROUTER_TOPK
    owner_mask = (spec.variant == "moe_topk"
        and "source_program" in spec.attributes and "stage" in spec.attributes
        and spec.attributes["source_program"] == "vllm_0_18_bf16_softmax_topk"
        and spec.attributes["stage"] == "owner_mask")
    dispatch = (spec.variant in ("moe_init_routing", "moe_abs", "moe_token_unpermute")
        and "mathematical_program" in spec.attributes
        and spec.attributes["mathematical_program"] == "ascend_0_18_moe_dispatch_math_v1")
    if HWSpec.source_contract_supported("ascend_0_18_moe_dispatch_math", spec.hardware_id) and (
            owner_mask or dispatch):
        return _ASCEND018_MOE_SOURCE_AGGREGATE
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_typed_materialization
    return _TYPED_MATERIALIZATION if has_typed_materialization(spec) else None


_LEGACY_H200_ARGMAX = KernelImplementation(KernelType.VECTOR, "vllm_plain_greedy_sample",
    "sm90_aten_legacy_argmax", "ATen 2.8 FP32 argmax with INT64 winner storage",
    _GREEDY_SCAN, CostModelBinding("VectorPredictor.roofline_without_launch", "roofline_without_launch",
        "FP32 logits scan and INT64 winner footprint"),
    launch_algorithms=("pytorch_2_8_sm90_argmax_float_long",))


_DECLARATIONS = (
    GATE_DOTPROD, GATE_CLUSTER_SPLITK, CUDA129_EXTERNAL_BF16, CUDA129_EXTERNAL_BF16_REDUCER,
    CUDA131_EXTERNAL_FP16, CUDA131_EXTERNAL_FP16_REDUCER,
    *_RESOURCE_MATRIX_DECLARATIONS,
    *_CUBLAS_MATRIX_DECLARATIONS, *_MCBLAS_MATRIX_DECLARATIONS, *_CANN_MATRIX_DECLARATIONS,
    *_ORDINARY_ATTENTION_DECLARATIONS, *_PAGED_CACHE_DECLARATIONS,
    *_KDA_DECLARATIONS, *_H200_TARGET_VECTOR_DECLARATIONS, *_H200_MODEL_VECTOR_DECLARATIONS,
    *(_physical_implementation(KernelType.VECTOR, "vocab_parallel_embedding",
        f"vllm_0_30_{architecture}_vocab_parallel_embedding_int32_vec16",
        "vLLM 0.30 CUDA vocabulary shards read owned rows and zero all other output rows",
        "INT32 IDs and aligned 16-bit weight/output stripes", hardware_ids=devices)
        for architecture, devices in (("sm80", ("nvidia_a800",)), ("sm90", ("nvidia_h200", "nvidia_h20")))),
    KernelImplementation(KernelType.VECTOR, "vllm_mtp_eager", _TORCH213_ARGMAX,
        "ATen SM90 FP32 ArgMaxOps to INT64 after separate stream zeroing",
        CostModelBinding("VectorPredictor.predict_torch213_argmax", "predict_torch213_argmax",
            "Aligned finite FP32 verification logits and split CTA reduction"),
        CostModelBinding("VectorPredictor.roofline_without_launch", "roofline_without_launch",
            "Compulsory logical logits and INT64 winning IDs")),
    KernelImplementation(KernelType.VECTOR, "vllm_mtp_eager", "pytorch_2_13_sm90_argmax_bfloat16_long",
        "ATen SM90 BF16 input with FP32 comparison and INT64 winning index",
        CostModelBinding("VectorPredictor.predict_torch213_argmax", "predict_torch213_argmax",
            "Aligned BF16 logits and an aggregate payload projection of the selected reduction"),
        CostModelBinding("VectorPredictor.roofline_without_launch", "roofline_without_launch",
            "Compulsory logical logits and INT64 winning IDs")),
    _physical_implementation(KernelType.VECTOR, "vllm_mtp_eager", "pytorch_2_13_sm90_int64_to_int32",
        "ATen dynamic-cast TensorIterator on SM90", "One contiguous INT64 draft ID per request, written as INT32"),
    _physical_implementation(KernelType.VECTOR, "vllm_mtp_eager", "sm90_vllm_0_30_eager_mtp_index",
        "ATen Torch2.13 contiguous advanced indexing with Long indices",
        "Kernel launch and aggregate indexed operand service",
        launch_algorithms=("pytorch_2_13_sm90_row_index_singleton",
            "pytorch_2_13_sm90_row_index_scalar", "pytorch_2_13_sm90_vectorized_row_index_vec16",
            "pytorch_2_13_sm90_int32_vector_index", "pytorch_2_13_sm90_int64_vector_index",
            "pytorch_2_13_sm90_mtp_int32_index_put")),
    _physical_implementation(KernelType.VECTOR, "vllm_mtp_eager", "sm90_vllm_0_30_eager_mtp_torch_control",
        "ATen Torch2.13 contiguous integer iterator and aligned single-batch parallel cat",
        "Kernel launch and aggregate typed operand service",
        launch_algorithms=(*(
            f"pytorch_2_13_sm90_int32_{expression}_vec{width}"
            for expression in ("sub_one", "add_one", "clamp_min_zero", "subtract") for width in (1, 2, 4)),
            "pytorch_2_13_sm90_stack_int64_cat_alignedK")),
    _physical_implementation(KernelType.VECTOR, "vllm_mtp_eager", "sm90_vllm_0_30_eager_mtp_control",
        "Pinned vLLM request-control kernels and Triton SM90 launch defaults",
        "Kernel launch and aggregate typed operand service",
        launch_algorithms=("vllm_0_30_sm90_rejection_greedy_int32_bonus",
            "vllm_0_30_sm90_mtp_prepare_next_token_padded", "vllm_0_30_sm90_mtp_prepare_inputs_padded",
            "vllm_0_30_sm90_mtp_step_slot_mapping_metadata")),
    *_V4_SPARSE_DECLARATIONS,
    *_H200_MHC_DECLARATIONS,
    *_V41_INDEXER_AUX_DECLARATIONS, *_V41_ENGRAM_DECLARATIONS,
    *_H200_EXPERT_AUX_DECLARATIONS,
    *_COMMON_VECTOR_DECLARATIONS,
    *_LAUNCHED_VECTOR_MODEL_GAPS,
    *_SOURCE_VECTOR_MODEL_GAPS, _LEGACY_H200_ARGMAX,
    *_PIM_COMPUTE_DECLARATIONS,
    H200_BF16_TILED, H200_BF16_BATCHED_TILED, H200_MXFP8_MARLIN, H200_DEEPGEMM,
    H200_DEEPGEMM_BATCHED, H200_TRTLLM_FP8, H200_FP8_QUANTIZER, H200_DEEPGEMM_INPUT_QUANTIZER,
    *H200_VLLM027_QUANTIZERS,
    *_SM90_FP32_COPY_DECLARATIONS,
    *_SM90_DENSE_FLASHMLA, H200_FA3_PREFILL, H200_FA3_DECODE, H200_FA3_SPARSE_MLA, H200_FA3_COMBINE,
    H200_FA3_GQA_PREFILL, H200_FA3_GQA_TMA_PREFILL, H200_FA3_GQA_DECODE,
    H200_FA3_GQA_TMA_DECODE, H200_FLASHINFER_PAGED_MLA, H200_FLASHINFER_PAGED_MLA_DECODE, H200_FA3_PREPARE,
    H200_V41_KV_INSERT, H200_C128_COMPRESS, H200_C128_STORE, H200_MLA_CACHE_APPEND,
    H200_KIMI_INDEX_CACHE, H200_V4_SAVE_PARTIAL, H200_V41_COMPRESSED_STORE,
    H200_V41_INDEX_STORE, H200_V4_C4_FINISH, *_SOURCE_CACHE_MODEL_GAPS,
    *_H200_FP8_EXPERT_DECLARATIONS, *_SM90_BF16_EXPERT_DECLARATIONS,
    *_H200_OBSERVED_BF16_EXPERT_DECLARATIONS,
    *_GPU_EXPERT_DECLARATIONS, *_ASCEND_EXPERT_DECLARATIONS,
)


def _implementation_index(declarations):
    identities = set()
    index = {}
    for entry in declarations:
        identity = entry.kind, entry.variant, entry.identity
        if identity in identities:
            raise ValueError(f"duplicate kernel implementation {identity!r}")
        identities.add(identity)
        for hardware_id in entry.hardware_ids:
            for algorithm in entry.launch_algorithms or (entry.identity,):
                key = hardware_id, entry.kind, entry.variant, algorithm
                if key in index:
                    raise ValueError(f"two implementations claim launch selection {key!r}")
                index[key] = entry
    return MappingProxyType(index)


_IMPLEMENTATIONS = _implementation_index(_DECLARATIONS)
_UNBOUND_ROOFLINE = MappingProxyType({
    KernelType.GEMM: CostModelBinding("GEMMPredictor.roofline_without_launch",
        "roofline_without_launch", "Source defines the logical matrix operands"),
    KernelType.FLASH_ATTN: CostModelBinding("FlashAttentionPredictor.roofline_without_launch",
        "roofline_without_launch", "Source defines the logical Q/K/V and softmax work"),
    KernelType.KV_CACHE: CostModelBinding("KVCacheUpdatePredictor.roofline_without_launch",
        "roofline_without_launch", "Source defines the typed cache payload and logical stages"),
    KernelType.SPARSE_ATTN: CostModelBinding("SparseAttentionPredictor.roofline_without_launch",
        "roofline_without_launch", "Source defines the logical sparse Q/K/V and selected input rows"),
    KernelType.SPARSE_ATTN_INDEXER: CostModelBinding("SparseAttentionIndexerPredictor.roofline_without_launch",
        "roofline_without_launch", "Logical indexer score, gather and selection payload contracts"),
    KernelType.FUSED_MOE: CostModelBinding("FusedMoEPredictor.roofline_without_launch",
        "roofline_without_launch", "Declared routing, expert operand storage and mathematical stages"),
})
_SPARSE_TILE_TWO_STEP = CostModelBinding("SparseAttentionPredictor.analytical_without_launch",
    "analytical_without_launch", "The BF16 sparse wrapper binds each source launch and transfer")
_MHC_PRENORM_ROOFLINE = CostModelBinding("VectorPredictor.roofline_without_launch",
    "roofline_without_launch", "Logical mHC prenorm projection and FP32 split outputs")
_DENSE_VECTOR_ROOFLINE = CostModelBinding("VectorPredictor.roofline_without_launch",
    "roofline_without_launch", "Dense vector operands and source arithmetic without a selected device kernel")
_PROJECTED_ATTENTION_VECTOR_ROOFLINE = CostModelBinding("VectorPredictor.roofline_without_launch",
    "roofline_without_launch", "Declared projected-attention vector work and typed operands")
_CUTLASS_BLOCK_FP8_EP_ROOFLINE = CostModelBinding("FusedMoEPredictor.roofline_without_launch",
    "roofline_without_launch", "FlashInfer block-FP8 expert stage operands and useful matrix work")
_CUTLASS_BLOCK_FP8_EP_PEAK = CostModelBinding("FusedMoEPredictor.cutlass_fp8_expert_peak",
    "cutlass_fp8_expert_peak", "FlashInfer issued FP8 tiles, directional traffic and active blocks")
_CUTLASS_BLOCK_FP8_EP = CostModelBinding("FusedMoEPredictor.analytical_without_launch",
    "analytical_without_launch", "Hopper block-FP8 expert group with deferred quantization and grouped GEMM waves")
_PREPARED_BF16_EXPERT_TWO_STEP = CostModelBinding("FusedMoEPredictor.analytical_without_launch",
    "analytical_without_launch", "Prepared BF16 expert stages with bound EP2 operand resources")
_INDEXER_STAGE_TWO_STEP = CostModelBinding("SparseAttentionIndexerPredictor.predict_source_stages",
    "predict_source_stages", "Bound FP8 logits and TopK source submissions with prepared metadata")
_KIMI_MARLIN_TWO_STEP = CostModelBinding("FusedMoEPredictor.analytical_without_launch",
    "analytical_without_launch", "Prepared SM90 Marlin matrix streams and the complete ordered auxiliary launches")
_KIMI_MARLIN_ROOFLINE = CostModelBinding("FusedMoEPredictor.roofline_without_launch",
    "roofline_without_launch", "Kimi grouped MXFP4 routing, SiTU and typed expert operand payloads")
_V4_MARLIN_TWO_STEP = CostModelBinding("FusedMoEPredictor.two_step", "two_step",
    "EP-off SM90 packed MXFP4 Marlin with both compiled matrix stages")
_V4_MARLIN_ROOFLINE = CostModelBinding("FusedMoEPredictor.operator_roofline", "operator_roofline",
    "Typed routed BF16 activations and MXFP4 expert operand footprint")
_SM80_MARLIN_ROOFLINE = CostModelBinding("FusedMoEPredictor.operator_roofline", "operator_roofline",
    "SM80 W4A16 packed expert weights, activation rows and group-scale footprint")
_DSA_INDEXER_VARIANTS = ("dsa_indexer_prefill", "dsa_indexer_decode", "dsa_indexer_mixed")
_V4_INDEXER_VARIANTS = ("dsv4_indexer_prefill", "dsv4_indexer_decode")
_INDEX_REUSE_VARIANT = "dsa_index_reuse"
_UNBOUND_VECTOR_VARIANTS = (
    *K3_NOPE_VARIANTS,
    "dsv4_mtp_input_norm", "dsv32_draft_argmax", "vllm_mtp_eager",
    "vllm_mtp_position_mask", "vllm_embedding_id_widen", "vllm_logits_fp32_cast",
    "vllm_logits_row_select", "vllm_logits_gather_reorder", "vocab_parallel_embedding",
    "vllm_masked_embedding", "vllm_plain_greedy_sample", "vllm_rejection_logits_materialize",
)


_PHYSICAL_STAGE_ROOFLINE = {
    kind: CostModelBinding(f"{predictor}.roofline_source_stages", "roofline_source_stages",
        "Roofline for each selected physical launch using its own operations and transfers")
    for kind, predictor in ((KernelType.SPARSE_ATTN_INDEXER, "SparseAttentionIndexerPredictor"),
        (KernelType.SPARSE_ATTN, "SparseAttentionPredictor"), (KernelType.FUSED_MOE, "FusedMoEPredictor"),
        (KernelType.VECTOR, "VectorPredictor"))
}


def _source_plan_stage(kind, variant, identity, evidence, two_step, *patterns):
    return KernelImplementation(kind, variant, identity, evidence, two_step, _PHYSICAL_STAGE_ROOFLINE[kind],
        source_stage_patterns=patterns)


_SOURCE_PLAN_DECLARATIONS = (
    *(_source_plan_stage(KernelType.SPARSE_ATTN_INDEXER, variant, "pytorch_2_13_sm90_fill_int32",
        "ATen INT32 fill of the shared TopK buffer or an empty chunk", _INDEXER_STAGE_TWO_STEP,
        "pytorch_2_13_sm90_fill_int32") for variant in _V4_INDEXER_VARIANTS),
    *(
        _source_plan_stage(KernelType.SPARSE_ATTN_INDEXER, variant, identity, evidence,
            _INDEXER_STAGE_TWO_STEP, *prefixes)
        for variant in (*_DSA_INDEXER_VARIANTS, *_V4_INDEXER_VARIANTS)
        for identity, evidence, prefixes in (
            ("sm90_indexer_cache_gather", "CUDA paged K/scale gather of the selected source chunk",
                ("vllm_0_30_sm90_dsa_cache_gather_y*",)),
            ("sm90_indexer_fp8_mqa_logits", "DeepGEMM SM90 packed-context FP8 MQA score submission",
                ("deepgemm_vllm_0_30_sm90_fp8_mqa_logits_h*",)),
            ("sm90_indexer_fp8_paged_mqa_logits", "DeepGEMM SM90 persistent paged FP8 MQA score submission",
                ("deepgemm_vllm_0_30_sm90_fp8_paged_mqa_logits_n*",)),
            ("sm90_indexer_prefill_insertion_topk", "vLLM C++ prefill TopK insertion body",
                ("vllm_0_30_sm90_dsa_prefill_topk_insertion",)),
            ("sm90_indexer_prefill_radix_topk", "vLLM C++ prefill TopK radix body",
                ("vllm_0_30_sm90_dsa_prefill_topk_radix_offset*",)),
            ("sm90_indexer_decode_cooperative_topk", "vLLM SM90 cooperative decode TopK dispatch",
                ("vllm_0_30_sm90_dsa_cooperative_topk_cs*",)),
            ("sm90_indexer_decode_filtered_topk", "vLLM SM90 filtered decode TopK dispatch",
                ("vllm_0_30_sm90_dsa_filtered_topk_vec*",)),
        )
        if ("decode" not in variant or identity in ("sm90_indexer_fp8_paged_mqa_logits",
                "sm90_indexer_decode_cooperative_topk", "sm90_indexer_decode_filtered_topk"))
        and ("prefill" not in variant or identity in ("sm90_indexer_cache_gather",
                "sm90_indexer_fp8_mqa_logits", "sm90_indexer_prefill_insertion_topk", "sm90_indexer_prefill_radix_topk"))
    ),
    _source_plan_stage(KernelType.SPARSE_ATTN, "dsa_sparse_prefill", "sm90_paged_fp8_kv_gather_upconvert",
        "vLLM SM90 paged packed FP8 KV gather and BF16 workspace conversion",
        _SPARSE_TILE_TWO_STEP, "vllm_0_30_sm90_gather_and_upconvert_fp8_kv_cache"),
    *(
        _source_plan_stage(KernelType.SPARSE_ATTN, variant, identity, evidence, _SPARSE_TILE_TWO_STEP, *prefixes)
        for variant in ("dsa_sparse_prefill", "dsa_sparse_decode", "dsa_sparse_mixed")
        for identity, evidence, prefixes in (
            ("sm90_sparse_phase1_bf16_d576", "FlashMLA SM90 BF16 D576 phase1 and padded head tiles",
                ("flashmla_vllm_0_30_sm90_v32_sparse_prefill_bf16_d576_topk_length",
                 "kimi_k31_flashmla_sm90_bf16_phase1_d576_topk_length")),
            ("sm90_sparse_fp8_main", "FlashMLA SM90 V3.2 packed 656-byte KV main", ("flashmla_vllm_0_30_sm90_v32_sparse_fp8_h*",)),
            ("sm90_sparse_fp8_combine", "FlashMLA SM90 split partial combine", ("flashmla_vllm_0_30_sm90_v32_sparse_combine_s*",)),
            ("sm90_sparse_fp8_metadata", "FlashMLA builds the current persistent schedule", ("flashmla_vllm_0_30_sm90_sparse_metadata",)),
            ("sm90_sparse_fp8_remap", "vLLM noncompacting tiled INT32 index remap", ("vllm_0_30_sm90_sparse_index_remap_tiled",)),
            ("sm90_sparse_q_fill", "ATen BF16 zero padded query", ("pytorch_2_13_sm90_fill_bf16",)),
            ("sm90_sparse_bf16_implicit_window", "Explicit implicit-window reference with contiguous BF16 keys",
                ("sm90_bf16_d576_implicit_causal_window_reference",)),
            ("sm90_sparse_index_remap", "Triton one-CTA index compaction with separate valid-count output",
                ("kimi_k31_sparse_index_remap_count_and_pad", "vllm_0_30_sm90_sparse_index_remap_count_compact")),
            ("sm90_sparse_index_remap_tiled", "Triton tiled index compaction and valid-count handoff",
                ("vllm_0_30_sm90_sparse_index_remap_count_compact_tiled",)),
            ("sm90_sparse_tensoriterator_fill", "ATen nullary INT32 fill for sentinel or valid-count storage",
                ("pytorch_2_13_sm90_fill_int32",)),
            ("sm90_sparse_strided_q_copy", "ATen strided BF16 copy into physical query backing",
                ("pytorch_2_13_sm90_strided_copy_bf16",)),
        )
    ),
    *(
        _source_plan_stage(KernelType.SPARSE_ATTN, variant, algorithm, evidence, declaration.two_step, algorithm)
        for declaration in _V4_SPARSE_DECLARATIONS
        for variant in (declaration.variant,)
        for algorithm, evidence in (
            (("pytorch_2_13_sm90_int32_floor_divide_scalar_v4", "ATen INT32 compressed row extent stage"),
             ("vllm_0_30_sm90_v4_dequant_gather_cutedsl", "CuTeDSL V4.1 compressed or SWA cache gather"),
             ("pytorch_2_13_sm90_fill_int32", "ATen INT32 sentinel fill when the index workspace is allocated"),
             ("vllm_0_30_sm90_v4_combine_topk_swa_indices_triton", "Triton V4.1 combines workspace row indices"))
            if variant == "dsv4_sparse_prefill" else
            (("vllm_0_30_sm90_v4_global_topk_indices_and_lens_triton", "Triton V4.1 compressed index remap"),
             ("flashmla_vllm_0_30_sm90_sparse_metadata", "FlashMLA builds metadata for the current split scheduler"),
             ("flashmla_vllm_0_30_sm90_v4_sparse_combine_s*", "FlashMLA split scratch LSE and output reducer"))
        )
    ),
    *(
        _source_plan_stage(KernelType.FUSED_MOE, variant, identity, evidence, binding, prefix)
        for variant, binding in (("kimi_k3_marlin_experts", _KIMI_MARLIN_TWO_STEP),
                                 ("routed_experts", _V4_MARLIN_TWO_STEP))
        for identity, evidence, prefix in (
            ("sm90_marlin_mxfp4_group32", "Compiled Marlin group32 kernel with source W13 or weighted W2 operands",
                "vllm_0_30_sm90_marlin_bf16_float4_e2m1f_g32_*"),
            ("sm90_marlin_align", "vLLM compiled alignment histogram and shared prefix scan", "vllm_0_30_sm90_marlin_align"),
            ("sm90_marlin_align_small", "vLLM small expert alignment within one CTA", "vllm_0_30_sm90_marlin_align_small"),
            ("sm90_marlin_sort", "vLLM compiled routed index ranking and store", "vllm_0_30_sm90_marlin_sort"),
            ("sm90_marlin_workspace_zero", "ATen INT32 zeros before Marlin lock use", "pytorch_2_13_sm90_fill_int32"),
            ("sm90_marlin_situ", "vLLM scalar SiTU over concatenated gate/up values", "vllm_0_30_sm90_situ_plain"),
            ("sm90_marlin_swiglu", "vLLM SiLU and gated product for the selected expert activation", "vllm_0_30_sm90_source_moe_act_and_mul"),
            ("sm90_marlin_topk_sum", "vLLM unmasked top-k expert output sum", "vllm_0_30_sm90_source_moe_sum"),
            ("sm90_marlin_mapped_sum", "SM90 rank-local expert sum with a top-k map",
                "vllm_0_30_sm90_moe_sum_pad_aware_vec8_*"),
        )
        if (identity != "sm90_marlin_situ" or variant == "kimi_k3_marlin_experts")
        and (identity != "sm90_marlin_swiglu" or variant == "routed_experts")
        and (identity != "sm90_marlin_align_small" or variant == "routed_experts")
    ),
    *(
        _source_plan_stage(KernelType.FUSED_MOE, "routed_experts", identity, evidence, _V4_MARLIN_TWO_STEP, pattern)
        for identity, evidence, pattern in (
            ("sm90_marlin_uint4b8_group32", "Marlin INT4/BF16 group32 conditional compiler recipe",
                "vllm_0_30_sm90_marlin_bf16_uint4b8_g32_*"),
            ("sm90_marlin_vec8_clamped_swiglu", "SM90 aligned clamped SiLU and product",
                "vllm_0_30_sm90_silu_mul_clamp_vec8"),
            ("sm90_marlin_pad_aware_swiglu", "SM90 pad-aware clamped SiLU and product",
                "vllm_0_30_sm90_swiglu_limit_pad_aware"),
        )
    ),
    *(
        _source_plan_stage(KernelType.VECTOR, variant, algorithm, evidence, _KDA_COMPOSITE_TWO_STEP, algorithm)
        for variant in _KDA_CHUNK_VARIANTS
        for algorithm, evidence in (
            ("pytorch_2_13_sm90_int32_to_int64", "ATen state-index cast in prepared KDA scatter"),
            ("pytorch_2_13_sm90_kda_fp32_index_put", "ATen indexed FP32 state scatter"),
        )
    ),
)


def _source_stage_index(declarations):
    """Group stage patterns without choosing a winner for overlapping declarations."""
    groups = {}
    for entry in declarations:
        key = entry.kind, entry.variant
        if key not in groups:
            groups[key] = []
        exact = tuple(p for p in entry.source_stage_patterns if not p.endswith("*"))
        prefixes = tuple(p[:-1] for p in entry.source_stage_patterns if p.endswith("*"))
        groups[key].append((entry, exact, prefixes))
    return MappingProxyType({key: tuple(rows) for key, rows in groups.items()})


_INDEXED_SOURCE_STAGES = _SOURCE_PLAN_DECLARATIONS, _source_stage_index(_SOURCE_PLAN_DECLARATIONS)


def _source_stage_implementation(spec, launch):
    if isinstance(launch, PhysicalTransferConfig):
        return None
    key = spec.hardware_id, spec.kind, spec.variant, launch.algorithm
    if key in _IMPLEMENTATIONS:
        return _IMPLEMENTATIONS[key]
    declarations, index = _INDEXED_SOURCE_STAGES
    if declarations is not _SOURCE_PLAN_DECLARATIONS:
        index = _source_stage_index(_SOURCE_PLAN_DECLARATIONS)
    group = spec.kind, spec.variant
    if group not in index:
        return None
    match = None
    for entry, exact, prefixes in index[group]:
        if entry.kind is not spec.kind or spec.hardware_id not in entry.hardware_ids:
            continue
        if launch.algorithm in exact or (prefixes and launch.algorithm.startswith(prefixes)):
            if match is not None:
                raise ValueError(f"More than one source stage declaration matches {launch.algorithm!r}")
            match = entry
    return match


def selected_source_launches(spec, hardware):
    """Physical submissions of a lowered composite, in execution order."""
    if spec.source_launches is not None:
        return spec.source_launches
    if _is_v41_sparse_plan(spec):
        groups = dsv41_sparse_launch_groups(spec, hardware)
        if len(groups) == 1:
            return groups[0][1]
        return tuple((f"chunk/{index}/{role}", launch) for index, (_, launches) in enumerate(groups)
            for role, launch in launches)
    if _is_v4_marlin_plan(spec) and has_v4_marlin_matrix_plan(spec, hardware):
        return compiled_dsv4_marlin_launches(spec, hardware)
    return ()


def _source_plan_failures(spec, hardware, binding, compute, location, deployment, launches):
    if not launches or _binding_scope(spec, binding, identify_kernel(spec).implementation) != "source_stage_plan":
        return
    method = implementation_method(compute)
    for stage, launch in launches:
        if isinstance(launch, PhysicalTransferConfig):
            transfer = KernelRequest(KernelType.MEMCPY, transfer=launch).transfer_spec(spec.hardware_id)
            stage_location = f"{location or 'kernel'}/{stage}"
            try:
                _select_cost_model_binding(ResolvedKernel(transfer, None), hardware, compute,
                    location=stage_location, deployment=deployment)
            except Unsupported as error:
                yield stage, error
            continue
        implementation = _source_stage_implementation(spec, launch)
        if implementation is None:
            category = "implementation_undetermined"
            condition = f"no declaration for source stage {stage!r} with launch {launch.algorithm!r}"
        elif (implementation.binding(method) is None and (
                method != "two_step" or binding is None or implementation.contextual_two_step is not binding)):
            category = "model_missing"
            gap = implementation.two_step_gap if method == "two_step" else implementation.operator_roofline_gap
            condition = gap or "the selected source stage has no model for this mode"
        else:
            continue
        yield stage, Unsupported(spec.kind, spec.variant, spec.hardware_id, method, category, condition,
            shape=spec.shape, dtype=spec.dtype, location=f"{location or 'kernel'}/{stage}",
            implementation=None if implementation is None else implementation.identity,
            deployment=prediction_conditions(spec) if deployment is None else deployment)


def _is_index_reuse(spec):
    return spec.kind is KernelType.SPARSE_ATTN_INDEXER and spec.variant == _INDEX_REUSE_VARIANT


def project_specification_call(spec: KernelSpec, hardware: HWSpec) -> KernelSpec:
    """Translate a single lowered operator to its typed, launch-free work.

    Keep the operator or stage boundary. A physical recipe with several
    submissions needs its own mathematical definition before it can project.
    """
    if not hardware.is_specification_projection or spec.hardware_id != hardware.hardware_id:
        raise ValueError("specification projection requires matching hardware and an explicit specification profile")
    if spec.transfer is not None:
        return spec
    # Each KDA caller stage already has a logical work definition. A
    # prepared chunk owns multiple launches, but its children do not own
    # that whole-stage work. Keep state slots, row bounds and stage identity.
    if (_is_kda(spec) and spec.variant in _KDA_CHUNK_VARIANTS
            and not _is_kda_chunk_source(spec.kind, spec.variant, spec.attributes)
            and hardware.supports_source_contract("h200_partial_source_programs")
            and (spec.launch is not None and "source_component" in spec.attributes
                 or spec.source_launches is not None and "k31_kda_reference" in spec.attributes)):
        return replace(spec, launch=None, source_launches=None,
            attributes={k: v for k, v in spec.attributes.items()
                        if k not in ("k31_kda_reference", "source_component")},
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    if spec.source_launches is not None:
        raise NotImplementedError(f"{spec.kind.value}/{spec.variant} has a native stage plan without a specification projection")
    if spec.kind is KernelType.VECTOR and spec.variant == "vllm_embedding_id_widen":
        # Each ID has one INT32 read and one INT64 write on every device.
        # The source is logical. Alignment and Copy dispatch only select a launch.
        return replace(spec, launch=None, attributes={"embedding_source": spec.attributes["embedding_source"]},
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    sm90_source = hardware.supports_source_contract("h200_partial_source_programs")
    if spec.launch is not None and not sm90_source:
        raise NotImplementedError(f"{spec.kind.value}/{spec.variant} has no native-to-mathematical projection on {spec.hardware_id}")

    attrs = dict(spec.attributes)
    kind, variant = spec.kind, spec.variant
    algorithm = None if spec.launch is None else spec.launch.algorithm
    dense_program = f"dense_{spec.dtype}_source_flops_bytes_v1"
    omit = ()
    if (kind is KernelType.VECTOR and variant == "gather" and algorithm is None
            and spec.dtype in ("bf16", "fp16") and "rows" in spec.shape
            and attrs in ({"gather_factor": 1, "index_count": spec.shape["rows"], "index_bytes": 8,
                           "scattered": True, "materialized_output": True},
                          {"gather_factor": 1, "index_count": 0, "index_bytes": 8,
                           "scattered": False, "materialized_output": True})):
        attrs["mathematical_program"] = dense_program
    elif kind is KernelType.VECTOR and variant == "vllm_attention_state_merge" and "cuda_merge_views" in attrs:
        omit = ("cuda_merge_views",)
    elif (kind is KernelType.VECTOR and variant == "gather" and "torch213_copy_views" in attrs
            and algorithm == "pytorch_2_13_sm90_strided_copy_fp32"):
        attrs["mathematical_program"] = "materialized_fp32_copy_bytes_v1"
        omit = ("torch213_copy_views",)
    elif kind is KernelType.VECTOR and variant == "gather" and algorithm == "vllm_0_30_sm90_k3_mla_context_key_concat_bf16":
        attrs["mathematical_program"] = dense_program
        omit = ("k3_context_key_heads", "k3_context_key_sms", "model_execution_version",
                "source_component", "source_stage", "source_input_layout")
    elif kind is KernelType.VECTOR and variant == "gather" and algorithm in (
            "vllm_0_30_sm90_mla_context_gather_bf16", "vllm_0_27_1_sm90_mla_token_gather_bf16"):
        attrs["mathematical_program"] = dense_program
        omit = ("mla_context_page_tokens", "mla_context_lengths", "mla_distinct_cache_rows", "mla_token_to_seq_rows",
                "model_execution_version", "source_component")
    elif kind is KernelType.FLASH_ATTN and algorithm == FA3_GQA_PREFILL_030_ALGORITHM:
        # This dispatch covers the whole unsplit GQA computation. A separate
        # split-KV partial/reducer pair cannot use its full-operator budget.
        validate_fa3_gqa_prefill_launch(spec, hardware)
        attrs["mathematical_program"] = "gqa_softmax_v1"
    elif kind is KernelType.VECTOR and variant == "gather" and algorithm in (
            "pytorch_2_13_sm90_embedding_vectorized_gather_vec16_int64",
            "pytorch_2_13_sm90_embedding_small_index_int64", "vllm_0_30_sm90_concat_mla_q_d512_r64",
            "pytorch_2_13_sm90_mla_cat_strided_bf16",
            "pytorch_2_13_sm90_cat_vec16_bf16", "pytorch_2_13_sm90_cat_strided_bf16"):
        # The concatenation reads both non-overlapping logical slices exactly
        # once. The materialized output contains their combined element count.
        attrs["mathematical_program"] = dense_program
        omit = ("torch213_embedding_sms", "embedding_distinct_rows", "mla_q_concat_views", "mla_q_concat_separate_inputs",
            "torch213_mla_cat_views", "torch213_cat_views", "torch213_cat_sms")
    elif kind is KernelType.VECTOR and variant == "elementwise" and algorithm == "pytorch_2_13_sm90_scalar_mul_bf16_vec8":
        omit = ("source_component",)
        attrs["mathematical_program"] = dense_program
    elif (kind is KernelType.VECTOR and variant == "elementwise" and spec.dtype == "bf16" and attrs["operation"] in ("add", "mul")
            and (algorithm is None and attrs.keys() == {"reads", "writes", "operation"}
                 and (sm90_source or (attrs["reads"], attrs["writes"]) == (2, 1))
                 or algorithm in ("pytorch_2_13_sm90_bf16_add_contiguous_vec8", "pytorch_2_13_sm90_bf16_mul_contiguous_vec8")
                 and attrs["pointwise_source_operation"] == attrs["operation"])):
        omit = ("pointwise_source_operation", "source_rows", "source_input_strides_bytes", "source_address_alignments")
        attrs["mathematical_program"] = dense_program
    elif (kind is KernelType.VECTOR and variant == "elementwise" and algorithm == "pytorch_2_13_sm90_int32_to_int64"
            and attrs["operation"] == "cast_int32_int64"):
        attrs["tensor_iterator_source"] = "aten_int32_to_int64"
    elif spec.launch is None:
        return spec
    elif ((kind is KernelType.VECTOR and variant == "elementwise" and algorithm == "pytorch_2_13_sm90_sigmoid_bf16_vec8")
            or (kind is KernelType.VECTOR and variant == "fp8_group_quant" and algorithm == "kimi_k31_fused_q_quant_weight_fold")
            or (kind is KernelType.KV_CACHE and variant == "dsa_fp8_index_cache" and algorithm == "kimi_k31_fused_k_norm_quant_insert")):
        attrs["source_projection_scope"] = "specification_roofline"
    elif kind is KernelType.VECTOR and variant in ("vllm_logits_row_select",
            "vllm_logits_fp32_cast", "vllm_plain_greedy_sample") and algorithm in (
                "pytorch_2_13_sm90_int32_to_int64", "pytorch_2_13_sm90_int64_to_int32",
                "pytorch_2_13_sm90_argmax_float_long", "pytorch_2_13_sm90_bf16_to_fp32", "pytorch_2_13_sm90_fp16_to_fp32",
                "pytorch_2_13_sm90_row_index_singleton", "pytorch_2_13_sm90_row_index_scalar", "pytorch_2_13_sm90_vectorized_row_index_vec16"):
        if variant == "vllm_logits_row_select" and attrs["index_source"] == "query_start_loc_int32_to_int64":
            attrs["mathematical_program"] = "vllm_030_materialized_long_index"
        omit = ("copy_input_contiguous", "torch213_index_aligned", "source_num_compute_units", "source_max_threads_per_unit")
    elif kind is KernelType.VECTOR and variant in ("kimi_k3_attn_res", "kimi_k3_situ", "kimi_k3_moe_route",
            *K3_NOPE_VARIANTS, "kimi_k3_kda_decode"):
        omit = ("source_math_reference", "source_component", "routing_source")
    elif kind is KernelType.VECTOR and variant in ("mhc_pre_norm_broadcast", "mhc_pre_norm", "mhc_post",
            "mhc_post_prenorm", "hc_head", "mhc_prenorm", "mhc_prenorm_broadcast"):
        omit = ("v4_tilelang_stage", "source_prenorm_backend")
    else:
        raise NotImplementedError(f"{kind.value}/{variant} with {algorithm} has no stage-preserving mathematical projection")
    if not sm90_source and spec.dtype == "bf16":
        attrs["source_projection_scope"] = "specification_roofline"
    return replace(spec, variant=variant, launch=None, attributes={k: v for k, v in attrs.items() if k not in omit},
        execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


def _is_unbound_vector_math(kind, variant, attributes):
    return (kind is KernelType.VECTOR and (
        variant in _UNBOUND_VECTOR_VARIANTS
        or ("mathematical_program" in attributes and attributes["mathematical_program"] is not None)
        or (variant == "elementwise" and "tensor_iterator_source" in attributes
            and attributes["tensor_iterator_source"] in ("aten_advanced_indexing_long", "aten_int32_to_int64")
            and attributes["operation"] == "cast_int32_int64")
        or (variant == "fp8_group_quant" and "source_program" in attributes
            and attributes["source_program"] in FP8_GROUP_QUANT_PROGRAMS)))


def _has_additional_vector_roofline(spec, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (
        DSV32_DRAFT_INT32_BOOKKEEPING_VARIANTS, DSV32_DRAFT_MATERIALIZATION_VARIANTS, has_projected_vector_source,
        has_unbound_clamped_silu_source, has_v32_target_fusion_math,
    )

    variant, attributes = spec.variant, spec.attributes
    if hardware.projects_kimi_k3 and variant in (*K3_NOPE_VARIANTS, "kimi_k3_attn_res",
            "kimi_k3_situ", "kimi_k3_moe_route"):
        return True
    if (hardware.is_specification_projection and hardware.supports_source_contract("h200_partial_source_programs")
            and variant in ("kimi_k3_attn_res", "kimi_k3_situ", "kimi_k3_moe_route", "kimi_k3_kda_decode")):
        return True
    if has_projected_vector_source(variant, attributes, hardware) or has_v32_target_fusion_math(spec, hardware):
        return True
    if variant in DSV32_DRAFT_MATERIALIZATION_VARIANTS:
        return True
    if variant in DSV32_DRAFT_INT32_BOOKKEEPING_VARIANTS:
        mode = attributes["index_preparation_mode"]
        return mode != "unbound_metadata" and (variant != "dsv32_draft_seq_rollback" or mode == "padded_spec")
    if hardware.supports_source_contract("programmed_mxfp4_fp8_expert_service"):
        return spec.dtype == "bf16" and (variant in ("silu", "rmsnorm", "softmax")
            or variant == "fp8_group_quant" and attributes["group_size"] == 128)
    if (hardware.is_specification_projection and variant == "elementwise"
            and any(key in attributes for key in ("engram_mask_stage", "engram_query_lens",
                "engram_lookback_contexts", "engram_width"))):
        return True
    if hardware.is_aggregate_gpu_projection and hardware.unpriced_vector_roles:
        return (variant == "moe_sum" and spec.dtype == "bf16" and attributes["routed_weights_dtype"] == "fp32"
                or variant in ("dsv4_q_kv_rmsnorm", "dsv4_inv_rope_fp8_quant",
                    "dsv4_indexer_q_rope_quant", "dsv4_short_context_topk", "dsv41_save_compress_norm")
                or variant == "elementwise" and ("engram_mask_stage" in attributes
                    or "engram_lookback_contexts" in attributes
                    or "engram_query_lens" in attributes or "engram_width" in attributes
                    or spec.is_logical_constant_fill)
                or has_unbound_clamped_silu_source(spec, hardware))
    if (hardware.supports_source_contract("aggregate_gpu_source_roofline")
            and hardware.gpu_vector_memory_only):
        return (variant in ("silu", "rmsnorm", "fp8_group_quant", "reduce", "moe_sum", "dsv4_moe_route",
                "dsv4_q_kv_rmsnorm", "dsv4_inv_rope_fp8_quant", "dsv4_indexer_q_rope_quant", "dsv4_short_context_topk",
                "mhc_post", "hc_head", "mhc_post_prenorm", "mhc_pre_norm", "mhc_pre_norm_broadcast",
                "dsv41_save_compress_norm")
            or variant in ("mhc_pre", "mhc_post_pre")
                and attributes["mathematical_program"] == "vllm_mhc_wrapper_math_v1"
            or variant == "elementwise" and (attributes["operation"] in ("add", "mul", "copy")
                or "engram_mask_stage" in attributes))
    return ((variant == "dsv4_indexer_q_rope_quant"
                and hardware.supports_source_contract("h200_partial_source_programs"))
            or has_unbound_clamped_silu_source(spec, hardware))


def _unbound_vector_gap(spec, hardware, method):
    """Keep source requirements visible without entering a timing model."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import DSV32_DRAFT_INT32_BOOKKEEPING_VARIANTS

    variant, attributes = spec.variant, spec.attributes
    if variant in DSV32_DRAFT_INT32_BOOKKEEPING_VARIANTS:
        mode = attributes["index_preparation_mode"]
        if mode == "unbound_metadata":
            return "draft bookkeeping metadata mode is unbound"
        if variant == "dsv32_draft_seq_rollback" and mode != "padded_spec":
            return "absent draft rollback is not a priced kernel call"
    if method == "two_step" and variant in K3_NOPE_VARIANTS:
        if attributes["stage"] == "output_gate":
            return "K3 output gate lacks a matching Inductor reference for this layout"
    if method != "operator_roofline":
        return None
    if (variant == "gather" and "mathematical_program" in attributes
            and attributes["mathematical_program"] == "v41_device_engram_lookup_v1"
            and not hardware.is_specification_projection):
        return "Device Engram requires an explicit whole-device Roofline projection"
    if variant in ("dsv32_moe_route", "kimi_moe_route") and attributes["mathematical_program"] is None:
        return "source selection requires an explicit mathematical routing program"
    if (variant == "moe_topk" and "source_program" in attributes and "mathematical_program" not in attributes):
        return "source softmax/top-k selection and reduction service is unbound; legacy top-k accounting cannot substitute"
    if (variant == "elementwise" and hardware.supports_source_contract("aggregate_gpu_source_roofline")
            and hardware.gpu_vector_memory_only and attributes["operation"] not in ("add", "mul", "copy")
            and "engram_mask_stage" not in attributes
            and not ("mathematical_program" in attributes and attributes["mathematical_program"] in (
                "v41_engram_elementwise_v1", "v41_fpga_engram_unpack_v1"))
            and not (attributes["operation"] == "cast_int32_int64"
                and attributes["tensor_iterator_source"] == "aten_advanced_indexing_long")):
        return f"memory-only vector model has no {attributes['operation']} operand ledger"
    return None


def _is_kimi_marlin(spec):
    return spec.kind is KernelType.FUSED_MOE and spec.variant == "kimi_k3_marlin_experts"


def _is_v4_marlin_plan(spec):
    return (spec.hardware_id in ("nvidia_h200", "nvidia_h20") and spec.kind is KernelType.FUSED_MOE
        and spec.variant == "routed_experts" and spec.launch is not None
        and spec.launch.algorithm == "vllm_marlin_moe_mxfp4_aggregate")


def _is_sm80_marlin_aggregate(spec):
    return (spec.hardware_id == "nvidia_a800" and spec.kind is KernelType.FUSED_MOE
        and spec.variant == "routed_experts" and spec.launch is not None
        and spec.launch.algorithm == "vllm_marlin_moe_w4a16_aggregate")


def _has_v4_marlin_matrix_plan(spec):
    return ("marlin_matrix_reference" in spec.attributes and spec.attributes["swiglu_limit"] is not None
        and spec.attributes["expert_parallel_size"] == 1)


def has_v4_marlin_matrix_plan(spec, hardware):
    """Whether the selected MXFP4 aggregate fixes compiled W13 and W2.

    The reference-bound plan is the caller-declared compiler contract. A plan
    that omits that caller declaration is admitted only when the aggregate's
    own declared tile, block and two-stage grid are reproduced exactly by the
    hardware's EP-off group32 selection (``declared_mxfp4_expert_matrices``).
    """
    if _has_v4_marlin_matrix_plan(spec):
        return True
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import declared_mxfp4_expert_matrices

    return declared_mxfp4_expert_matrices(spec, hardware) is not None


def _has_indexer_source_stages(spec):
    if spec.source_launches is None:
        return False
    attributes = spec.attributes
    if "source_indexer_inputs" in attributes:
        return True
    if spec.variant in _V4_INDEXER_VARIANTS:
        return "v41_indexer_stage" in attributes
    return (spec.variant in _DSA_INDEXER_VARIANTS
        and attributes["source_cost_model"] == "vllm_0_30_bounded_stage_roofline_v1"
        and "source_component" in attributes
        and attributes["source_component"] == "vllm_0_30_sparse_attn_indexer"
        and attributes["mathematical_program"] != "dsa_weighted_relu_specdecode_v1"
        and (spec.variant == "dsa_indexer_prefill"
             or attributes["source_schedule_metadata"] == "provided_current_context"))


def _declares_mathematical_source(kind, variant, attributes):
    return ((kind is KernelType.GEMM and variant == "kimi_k3_nope_bmm")
            or (kind is KernelType.FLASH_ATTN
                and variant == "kimi_k3_nope_context_attention")
            or (kind in (KernelType.FLASH_ATTN, KernelType.SPARSE_ATTN, KernelType.SPARSE_ATTN_INDEXER, KernelType.VECTOR)
                and variant == "projected_attention_path")
            or (kind is KernelType.VECTOR and (
                variant in K3_NOPE_VARIANTS and attributes["stage"] not in ("q_kv_norm", "key_cache_concat", "query_cache_concat")
                and "source_math_reference" not in attributes
                or "mathematical_program" in attributes and attributes["mathematical_program"] in (
                    "dense_bf16_source_flops_bytes_v1", "dense_fp16_source_flops_bytes_v1")))
            or (kind in _UNBOUND_ROOFLINE and "mathematical_program" in attributes))


def _has_aggregate_cache_roofline(hardware, kind, variant):
    if kind is not KernelType.KV_CACHE:
        return False
    from astermind.engine.compute.uni3sim.src.kernel.predictors.kv_cache_update import has_cache_source_roofline
    return has_cache_source_roofline(hardware, variant)


def _mathematical_tensor_dtype(spec):
    """Precision of the product, which can differ from input/output storage."""
    if (spec.kind is KernelType.GEMM and spec.variant == "batched_gemm"
            and spec.dtype == spec.attributes["weight_dtype"] == "bf16"):
        return "bf16"
    if "mathematical_program" not in spec.attributes:
        return None
    program = spec.attributes["mathematical_program"]
    if spec.kind is KernelType.GEMM and program in UNQUANTIZED_16BIT_GEMM_DTYPES:
        return UNQUANTIZED_16BIT_GEMM_DTYPES[program]
    if (spec.kind is KernelType.FUSED_MOE and program == "kimi_ep_marlin_swiglu_v1"
            or spec.kind is KernelType.FLASH_ATTN and spec.variant in ("mla_prefill", "mla_decode", "mla_absorbed_prefill")):
        return spec.dtype
    if (spec.kind is KernelType.GEMM and program in ("block_fp8_fp32_scales_v1", "mxfp8_group32_ue8m0_v1",
            "block_fp8_quantized_input_fp32_scales_v1", "batched_fp8_quantized_input_fp32_scales_v1")
            or spec.kind is KernelType.FUSED_MOE and program in (
                "block_fp8_swiglu_v1", "block_fp8_replicated_ep_swiglu_v1")):
        return "fp8"
    return None


def _has_unbound_roofline(spec, hardware):
    if spec.kind is KernelType.SPARSE_ATTN_INDEXER:
        if spec.variant in _V4_INDEXER_VARIANTS:
            return any(HWSpec.source_contract_supported(contract, spec.hardware_id) for contract in (
                "multistage_attention_indexer_unbound_source_math", "aggregate_gpu_source_roofline"))
        if spec.variant in _DSA_INDEXER_VARIANTS:
            return (spec.attributes["mathematical_program"] is not None
                    or spec.attributes["source_cost_model"] is not None)
        return spec.variant == "projected_attention_path"
    if _declares_mathematical_source(spec.kind, spec.variant, spec.attributes):
        return True
    if spec.kind is KernelType.GEMM:
        from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import has_mathematical_gemm_source
        return has_mathematical_gemm_source(spec) or (
            spec.variant == "batched_gemm" and spec.dtype == spec.attributes["weight_dtype"] == "bf16")
    if spec.kind is KernelType.SPARSE_ATTN:
        return (spec.variant in ("dsa_sparse_decode", "dsa_sparse_prefill", "dsa_sparse_mixed")
                and ("sparse_tile_model" in spec.attributes
                     or spec.variant == "dsa_sparse_decode" and spec.dtype == "bf16"
                     or spec.attributes["source_cost_model"] == "vllm_0_30_bounded_stage_roofline_v1"))
    return _has_aggregate_cache_roofline(hardware, spec.kind, spec.variant)


def registered_implementations() -> tuple[KernelImplementation, ...]:
    return (*_DECLARATIONS, *_SOURCE_PLAN_DECLARATIONS)


@dataclass(frozen=True)
class _UnresolvedLaunch:
    kind: KernelType
    algorithm: str
    condition: str
    variant: str | None = None
    hardware_ids: tuple[str, ...] = ()
    operator_roofline: CostModelBinding | None = None

    def matches(self, spec):
        if (spec.kind is not self.kind or (self.variant is not None and spec.variant != self.variant)
                or (self.hardware_ids and spec.hardware_id not in self.hardware_ids)):
            return False
        algorithm = spec.launch.algorithm
        if self.algorithm.endswith("*"):
            return algorithm.startswith(self.algorithm[:-1])
        return algorithm == self.algorithm


_UNRESOLVED_LAUNCHES = (
    _UnresolvedLaunch(KernelType.GEMM, UNIDENTIFIED_GEMM_OBSERVATION,
        "the observation establishes only grid and block geometry"),
    *(_UnresolvedLaunch(KernelType.GEMM, algorithm,
        "The observation bounds dense work without a native CTA tile or K partition",
        variant=variant, hardware_ids=("nvidia_h200", "nvidia_h20"),
        operator_roofline=CostModelBinding("GEMMPredictor.operator_roofline", "operator_roofline", "Logical matrix operands and arithmetic"))
        for variant, algorithm in (
            ("gemm", "h200_cublaslt129_injected_gemm"),
            ("gemm", "h200_vllm030_torch213_fp16_observed_gemm"),
            ("moe_router", "cublaslt_observed_grid:moe_router"),
        )),
    _UnresolvedLaunch(KernelType.VECTOR, "unidentified_moe_aux:*",
        "the observation does not establish the retained CUDA routing implementation"),
    _UnresolvedLaunch(KernelType.KV_CACHE, _PAGED_CACHE_OBSERVATION,
        "The H200 observation establishes the cache payload and launch geometry without a source copy program",
        variant="paged_kv_cache", hardware_ids=("nvidia_h200", "nvidia_h20"), operator_roofline=_PAGED_CACHE_OBSERVATION_ROOFLINE),
    _UnresolvedLaunch(KernelType.KV_CACHE, "vllm_mla_cache_append_analytical",
        "Typed MLA cache append operands without a source copy submission",
        variant="mla_kv_cache", hardware_ids=("nvidia_a800",),
        operator_roofline=CostModelBinding("KVCacheUpdatePredictor.operator_roofline", "operator_roofline", "Typed latent, rotary and cache slot operands")),
    _UnresolvedLaunch(KernelType.VECTOR, "unidentified_cann_elementwise",
        "The selected vector work has no identified physical kernel",
        variant="elementwise", hardware_ids=("ascend_910b",), operator_roofline=_SOURCE_VECTOR_ROOFLINE),
    *(_UnresolvedLaunch(KernelType.VECTOR, algorithm,
        "The analytical vector geometry does not identify a native device source",
        variant=variant, hardware_ids=hardware_ids, operator_roofline=_SOURCE_VECTOR_ROOFLINE)
        for variant, algorithm, hardware_ids in (
            ("elementwise", "elementwise", ("nvidia_a800", "metax_c500")),
            ("gather", "gather", ("nvidia_a800", "metax_c500")),
            ("gather", "aclnn_gather", ("ascend_910b",)),
            ("activation", "activation", ("nvidia_a800", "metax_c500")),
            ("reduce", "reduce", ("nvidia_a800",)),
            ("silu", "silu", ("metax_c500",)),
            ("layernorm", "pytorch_layer_norm_analytical", ("nvidia_a800",)),
            *((variant, "vllm_v32_eh_norm_local_triton_3_4_default_projection", ("nvidia_h200", "nvidia_h20"))
              for variant in ("dsv32_eh_norm", "dsv32_embed_eh_norm")),
            *( (variant, variant, ("metax_c500",))
                for variant in ("moe_router_logit_cast", "moe_routing_weight_norm", "moe_routing_weight_scale",
                    "moe_routed_id_widen", "moe_routed_id_extent", "moe_fill", "moe_count_and_sort",
                    "moe_align_opt_128", "moe_expert_map_lookup", "moe_act_and_mul", "moe_sum")),
        )),
    *(_UnresolvedLaunch(KernelType.VECTOR, f"observed_vector:{variant}",
        "The selected vector work has no identified physical kernel",
        variant=variant, hardware_ids=("nvidia_h200", "metax_c500"), operator_roofline=_SOURCE_VECTOR_ROOFLINE)
        for variant in ("elementwise", "silu")),
)


def _unresolved_launch(spec):
    if spec.launch is None:
        return None
    return next((observation for observation in _UNRESOLVED_LAUNCHES if observation.matches(spec)), None)


def implementation_inventory(*, requests=None, hardware=None):
    """List source declarations, with concrete coverage when calls are supplied."""
    if (requests is None) != (hardware is None):
        raise ValueError("concrete inventory requires both requests and their HWSpec")
    implementations = []
    counts = {method: {"bound": 0, "partial": 0, "binding_pending": 0, "missing": 0}
              for method in ("two_step", "operator_roofline")}
    for implementation in sorted(registered_implementations(),
            key=lambda entry: (entry.kind.value, entry.variant, entry.identity)):
        modes = {}
        for method, gap in (("two_step", implementation.two_step_gap),
                            ("operator_roofline", implementation.operator_roofline_gap)):
            binding = implementation.binding(method)
            contextual = implementation.contextual_two_step if method == "two_step" else None
            if binding is None and contextual is not None:
                status, model, condition, uncovered = "partial", contextual.model, contextual.condition, gap
            elif binding is None:
                status = "missing"
                model, condition, uncovered = None, gap, None
            else:
                status = "bound" if binding.uncovered is None else "partial"
                model, condition, uncovered = binding.model, binding.condition, binding.uncovered
            counts[method][status] += 1
            modes[method] = {
                "status": status, "model": model, "condition": condition, "uncovered": uncovered,
                "contextual_model": None if contextual is None else contextual.model,
            }
        implementations.append({
            "kind": implementation.kind.value, "variant": implementation.variant,
            "identity": implementation.identity, "evidence": implementation.evidence,
            "hardware_ids": implementation.hardware_ids,
            "selection_scope": "source_stage" if implementation.source_stage_patterns else "kernel",
            "modes": modes,
        })
    report = {
        "scope": "registered implementations",
        "counts_scope": "Static source declarations. Concrete selection checks the physical program and hardware capabilities.",
        "vector_worker_programs": {cls.__name__: mechanism for cls, mechanism in _VECTOR_WORKER_PROGRAMS.items()},
        "counts": counts,
        "implementations": implementations,
        "named_semantics": {
            kind.value: sorted(kernel_variants(kind)) for kind in KernelType if kernel_variants(kind)},
        "semantic_aliases": [{"kind": "FLASH_ATTN", "variant": "split_combine", "canonical_variant": "combine"}],
        "decomposed_observations": [
            {"kind": kind.value, "variant": "decomposed", "observation": algorithm,
             "models": {method: _DECOMPOSED_PLAN_BINDINGS[kind, method].model for method in ("two_step", "operator_roofline")}}
            for kind, (algorithm, _) in _DECOMPOSED_OBSERVATIONS.items()],
        "unresolved_launches": [
            {"kind": entry.kind.value, "variant": entry.variant, "algorithm": entry.algorithm,
             "hardware_ids": entry.hardware_ids, "condition": entry.condition,
             "roofline_model": None if entry.operator_roofline is None else entry.operator_roofline.model}
            for entry in _UNRESOLVED_LAUNCHES],
        "variant_level_models": [
            {"kind": kind.value, "mode": "operator_roofline", "model": binding.model,
             "condition": binding.condition}
            for kind, binding in _UNBOUND_ROOFLINE.items()] + [
            {"kind": KernelType.VECTOR.value, "variant": variant, "mode": "operator_roofline",
             "model": _DENSE_VECTOR_ROOFLINE.model, "condition": _DENSE_VECTOR_ROOFLINE.condition}
            for variant in _UNBOUND_VECTOR_VARIANTS] + [
            {"kind": KernelType.VECTOR.value, "variant": variant, "mode": "operator_roofline",
             "model": _KDA_MATH_ROOFLINE.model, "condition": _KDA_MATH_ROOFLINE.condition}
            for variant in _KDA_VARIANTS] + [{
                "kind": KernelType.VECTOR.value, "variant": "projected_attention_path", "mode": "operator_roofline",
                "model": _PROJECTED_ATTENTION_VECTOR_ROOFLINE.model,
                "condition": _PROJECTED_ATTENTION_VECTOR_ROOFLINE.condition}, {
                "kind": KernelType.FUSED_MOE.value, "variant": "routed_experts", "mode": "operator_roofline",
                "model": _SM80_MARLIN_ROOFLINE.model, "condition": _SM80_MARLIN_ROOFLINE.condition}],
        "transfers": [kind.value for kind in _TRANSFER_MODEL_NAMES],
        "zero_work_aliases": [{"kind": KernelType.SPARSE_ATTN_INDEXER.value, "variant": _INDEX_REUSE_VARIANT}],
    }
    if requests is not None:
        cases = tuple(requests)
        report["concrete_coverage"] = {
            mode: preflight_kernels(cases, hardware, mode).record() for mode in ("two_step", "operator_roofline")}
    return report


def identify_kernel(spec: KernelSpec, hardware=None) -> ResolvedKernel:
    """Identify the implementation and, with hardware, its physical submissions."""
    launches = (spec.source_launches or ()) if hardware is None else selected_source_launches(spec, hardware)
    if spec.launch is None or (_is_kda(spec) and "source_component" not in spec.attributes):
        return ResolvedKernel(spec, None, launches)
    variant = "combine" if spec.kind is KernelType.FLASH_ATTN and spec.variant == "split_combine" else spec.variant
    key = spec.hardware_id, spec.kind, variant, spec.launch.algorithm
    if key not in _IMPLEMENTATIONS:
        return ResolvedKernel(spec, None, launches)
    implementation = _IMPLEMENTATIONS[key]
    if implementation.identifies is not None and not implementation.identifies(spec):
        return ResolvedKernel(spec, None, launches)
    return ResolvedKernel(spec, implementation, launches)


def prediction_conditions(spec: KernelSpec):
    """Retain validated source identities in prediction diagnostics."""
    return {name: spec.attributes[name] for name in (
        "model_execution_version", "source_model_execution_version", "source_gemm_runtime",
        "source_component", "source_projection_scope", "mathematical_program",
    ) if name in spec.attributes}


# These two retained builds provide the contiguous indexing and sampler
# iterators. Each provider supplies its own disassembly-derived launch.
_TORCH28_CUDA_ITERATORS = frozenset(("pytorch_2_8_sm80", "pytorch_2_8_sm90"))


def select_kernel_spec(request: KernelRequest, hardware) -> KernelSpec:
    """Bind one semantic call to the hardware's production launch selector."""
    if not isinstance(request, KernelRequest):
        raise TypeError("select_kernel_spec requires KernelRequest")
    if request.transfer is not None:
        return request.transfer_spec(hardware.hardware_id)
    if (request.kind is KernelType.VECTOR and request.variant == "elementwise"
            and "tensor_iterator_source" in request.attributes
            and request.attributes["tensor_iterator_source"] == "aten_advanced_indexing_long"
            and request.attributes["operation"] == "cast_int32_int64"):
        facts = request.deployment
        source = (tensor_iterator_build(hardware.hardware_id, facts["model_execution_version"])
            if "model_execution_version" in facts else None)
        execution = request.shape if request.execution_shape is None else request.execution_shape
        elements = execution["element_count"]
        cuda_copy = source in _TORCH28_CUDA_ITERATORS and 8 * (elements - 1) <= 2**31 - 1
        maca_copy = source == "pytorch_2_4_maca_3_7_2" and (elements < 2048 or "copy_dispatch" in request.attributes)
        if cuda_copy or maca_copy:
            attrs = {**request.attributes, "tensor_iterator_source": source}
            return _select_single_kernel_spec(replace(request, attributes=attrs,
                deployment={**facts, **attrs}), hardware)
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, request.variant,
            attributes=request.attributes, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    if _primitive_operation(hardware.primitive_execution_abi, request.kind, request.variant):
        if ("mathematical_program" in request.attributes and (
                request.kind is KernelType.VECTOR and request.variant == "elementwise"
                or request.kind is KernelType.GEMM and request.variant == "gemm"
                and request.attributes["mathematical_program"] in UNQUANTIZED_16BIT_GEMM_DTYPES)):
            return _select_single_kernel_spec(request, hardware)
        return _primitive_spec(request, hardware)
    if (request.kind is KernelType.VECTOR and request.variant == "gather"
            and ("mla_context_page_tokens" in request.attributes or "k3_context_key_heads" in request.attributes)):
        if (hardware.hardware_id != "nvidia_h200" or hardware.is_specification_projection
                or request.deployment["launch_strategy"] != "heuristic"
                or request.execution_shape is not None and request.execution_shape != request.shape):
            raise NotImplementedError("MLA context gather requires an unpadded H200 source launch")
        attrs = request.attributes
        if "k3_context_key_heads" in attrs:
            if "k3_context_key_sms" in attrs:
                raise ValueError("K3 context SM count comes from the selected device")
            attrs = {**attrs, "k3_context_key_sms": int(hardware.num_compute_units)}
            selector = "k3_context_key_launch"
        else:
            selector = "mla_context_gather_launch"
        launch = source_launch_function(hardware.hardware_id, selector)(request.shape, request.dtype, attrs)
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, request.variant,
            attributes=attrs, launch=launch)
    if (request.kind is KernelType.VECTOR and request.variant == "gather"
            and hardware.supports_source_contract("pytorch_2_4_maca_materialized_gather_launch")):
        return _select_maca_materialization_spec(request, hardware)
    if request.kind is KernelType.SPARSE_ATTN:
        return select_sparse_attention_spec(request, hardware)
    if request.kind is KernelType.SPARSE_ATTN_INDEXER:
        return select_sparse_indexer_spec(request, hardware)
    if ("source_component" in request.deployment
            and request.deployment["source_component"] == "vllm_0_11_symbolic_router_logits_cast"):
        # The SM80 float copy is selected from Torch source in either policy.
        # SM90 still has a separate analytical logits program.
        policy = request.deployment["launch_strategy"]
        if (hardware.supports_source_contract("pytorch_2_8_sm80_logits_cast_launch")
                and policy in ("heuristic", "observed")
                or hardware.supports_source_contract("h200_partial_source_programs")
                and policy == "observed"):
            return _select_legacy_router_cast(request, hardware)
    if _is_kimi_marlin(request):
        return select_kimi_marlin_spec(request, hardware)
    if request.kind is KernelType.VECTOR and request.variant in (
            "vllm_masked_embedding", "vllm_logits_row_select", "vllm_logits_gather_reorder", "vllm_embedding_id_widen"):
        return _select_typed_materialization(request, hardware)
    if _is_plain_sampler(request):
        return select_plain_sampler_spec(request, hardware)
    if (request.kind is KernelType.VECTOR and request.variant == "vocab_parallel_embedding"
            and "embedding_source" in request.deployment):
        return select_vocab_embedding_spec(request, hardware)
    if _is_kda(request):
        spec, = select_kda_specs(request, hardware)
        return spec
    if request.kind is KernelType.VECTOR and request.variant == "vllm_attention_state_merge" and "cuda_merge_views" in request.attributes:
        if not hardware.supports_source_contract("h200_partial_source_programs"):
            raise NotImplementedError("packed attention state merge requires its H200 CUDA source")
        if request.dtype != "bf16":
            raise ValueError("packed attention state merge requires BF16 states")
        shape = request.shape if request.execution_shape is None else request.execution_shape
        launch = source_launch_function(hardware.hardware_id, "select_loop_merge_launch")(
            shape, request.attributes["cuda_merge_views"])
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
            request.variant, attributes=request.attributes, launch=launch)
    if (request.kind is KernelType.VECTOR and request.variant == "dsv4_indexer_q_rope_quant"
            and "indexer_q_backend" in request.attributes):
        if not hardware.supports_source_contract("h200_partial_source_programs"):
            raise NotImplementedError("index-query launch requires its vLLM 0.30 SM90 provider")
        if request.attributes.get("source_component") != "vllm_0_30_symbolic_v4_indexer_query":
            raise NotImplementedError(
                "index-query launch requires its symbolic source identity")
        if request.dtype != "bf16":
            raise ValueError("SM90 index-query quantization requires BF16 input")
        shape = request.shape if request.execution_shape is None else request.execution_shape
        launch = source_launch_function(hardware.hardware_id, "indexer_q_launch")(
            shape["seq_len"], shape["num_query_heads"], request.attributes["indexer_q_backend"],
            execution_variant=request.variant)
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
            request.variant, attributes=request.attributes, launch=launch)
    if (request.kind is KernelType.VECTOR and request.variant == "gather"
            and "engram_lookup_layout" in request.deployment):
        if ("source_component" not in request.deployment
                or request.deployment["source_component"] != "vllm_0_30_v41_engram_uva_lookup"):
            raise ValueError("Engram physical lookup requires its exact V4.1 UVA source")
        rows, width = request.shape["rows"], request.shape["hidden"]
        heads = request.deployment["engram_local_heads"]
        if (request.dtype != "bf16" or type(heads) is not int or heads <= 0
                or width != 256 or rows % heads or request.shape["element_count"] != rows * width
                or request.deployment["bytes"] != rows * 264):
            raise ValueError("Engram physical payload disagrees with its source lookup")
        return source_launch_function(hardware.hardware_id, "engram_lookup_spec")(
            hardware, rows // heads, heads, request.deployment["engram_lookup_layout"])
    if (request.kind is KernelType.VECTOR
            and hardware.supports_source_contract("h200_partial_source_programs")
            and _is_vllm030_vector_stage(request)):
        shape = request.shape if request.execution_shape is None else request.execution_shape
        launch = source_launch_function(hardware.hardware_id, "select_vllm030_vector_stage")(
            shape, request.dtype, request.variant, request.attributes, hardware)
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
            request.variant, attributes=request.attributes, launch=launch)
    if (request.kind is KernelType.VECTOR and request.variant == "gather"
            and hardware.supports_source_contract("unbound_materialized_gather_source_math")
            and "launch_strategy" in request.deployment and request.deployment["launch_strategy"] == "heuristic"
            and "index_select_source" not in request.attributes):
        # The CANN tiler identifies materialized rows from the actual
        # operation and its layout. A grid alone does not identify a copy.
        if hardware.supports_source_contract("cann_row_materialization_launch"):
            launch = select_compute_launch(request, hardware)
            if launch.source_program is not None:
                return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
                    request.variant, attributes=request.attributes, launch=launch)
        if request.execution_shape is not None and request.execution_shape != request.shape:
            raise NotImplementedError("generic gather source does not bind graph-padded native execution")
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
            request.variant, attributes=request.attributes, execution_support="unsupported",
            unsupported_reason="launch_selector_unavailable")
    return _select_single_kernel_spec(request, hardware)


def _select_maca_materialization_spec(request, hardware):
    facts = request.deployment
    # Both embedding callers lower to dim-0 index_select on a contiguous
    # vector of Long IDs. The rotary cache uses that operation directly.
    full_rotary = "rope_composite_full_width" in facts and facts["rope_composite_full_width"] is True
    rotary_table = (full_rotary and "source_component" in facts
        and facts["source_component"] == "vllm_symbolic_native_rotary"
        and "source_rows" in request.shape and request.dtype == "bf16")
    rotary_materialization = (full_rotary and "launch_strategy" in facts
        and (facts["launch_strategy"] == "observed"
             or facts["launch_strategy"] == "heuristic" and rotary_table))
    source_embedding = False
    if "embedding_source" in facts:
        source = facts["embedding_source"]
        if source == "vllm_0_24_unquantized_index_select":
            if (not {"model_execution_version", "source_operation", "source_contiguous_id_vector"} <= facts.keys()
                    or facts["model_execution_version"] != "vllm_0_24_0" or facts["source_operation"] != "index_select_dim0"
                    or facts["source_contiguous_id_vector"] is not True):
                raise ValueError("C500 embedding requires the vLLM 0.24 contiguous dim0 index_select source")
            source_embedding = True
        elif source in ("vllm_0_30_unquantized_tp1", "vllm_0_30_masked_unquantized_tp"):
            if source == "vllm_0_30_unquantized_tp1":
                contiguous = "source_contiguous_id_vector" in facts and facts["source_contiguous_id_vector"] is True
            else:
                contiguous = ("source_input_layout" in facts
                    and facts["source_input_layout"] == "contiguous_ids_and_row_major_weight")
            if (not {"model_execution_version", "source_operation"} <= facts.keys()
                    or facts["model_execution_version"] != "vllm_0_30_0" or facts["source_operation"] != "embedding"):
                raise ValueError("C500 vLLM 0.30 embedding requires its unquantized F.embedding source")
            if (not contiguous or "source_rows" not in request.shape or request.dtype != "bf16"
                    or "torch213_fresh_embedding_table" in facts):
                return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
                    request.variant, attributes=request.attributes, execution_support="unsupported",
                    unsupported_reason="launch_selector_unavailable")
            source_embedding = True
    if not (rotary_materialization or source_embedding):
        return _select_single_kernel_spec(request, hardware)
    attrs = request.attributes
    if source_embedding or rotary_table:
        fields = ("gather_factor", "index_count", "index_bytes", "scattered", "materialized_output")
        if any(key not in attrs or key in facts and facts[key] != attrs[key] for key in fields):
            raise ValueError("C500 materialization requires consistent index_select operands")
        if (attrs["gather_factor"] != 1 or attrs["index_bytes"] != 8
                or attrs["index_count"] != request.shape["rows"] or attrs["scattered"] is not True
                or attrs["materialized_output"] is not True):
            raise ValueError("C500 dim0 index_select requires one INT64 index per output row")
        facts = {**facts, **{key: attrs[key] for key in fields}}
    if "source_operation" in facts and facts["source_operation"] == "cat_last_dim":
        source = "pytorch_2_4_maca_cat_last_dim"
    elif (attrs["scattered"] and attrs["index_count"] == request.shape["rows"]
            and "source_rows" in request.shape):
        source = "pytorch_2_4_maca_index_select"
        # A known lookup still has a logical payload outside the device
        # program's verified address range. Never invent a native launch.
        if ("launch_strategy" in facts and facts["launch_strategy"] == "heuristic"
                and (request.execution_shape is None or request.execution_shape == request.shape)
                and source_launch_function(hardware.hardware_id, "index_select_launch_limitation")(request.shape)):
            return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
                request.variant, attributes={**attrs, "materialization_source": source},
                execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    else:
        raise NotImplementedError("C500 source materialization lacks its contiguous source layout")
    return _select_single_kernel_spec(replace(request,
        attributes={**attrs, "materialization_source": source},
        deployment={**facts, "materialization_source": source}), hardware)


def _is_vllm030_vector_stage(request):
    attributes = request.attributes
    deployment = request.deployment
    return ((request.variant == "elementwise" and any(key in attributes for key in (
        "engram_width", "engram_query_lens", "engram_mask_stage", "engram_lookback_contexts",
        "pointwise_source_operation"))) or (request.variant == "silu"
        and "swiglu_limit" in attributes and attributes["swiglu_limit"] is not None
        and {"clamp_16byte_aligned", "source_input_layout", "model_execution_version"}.issubset(deployment)
        and deployment["clamp_16byte_aligned"] is True and deployment["source_input_layout"] == "contiguous"
        and deployment["model_execution_version"] == "vllm_0_30_0"))


def _select_legacy_router_cast(request, hardware):
    deployment = request.deployment
    if (request.kind is not KernelType.VECTOR or request.dtype != "bf16"
            or request.variant != "elementwise" or deployment["model_execution_version"] != "vllm_0_11_0"
            or deployment["source_component"] != "vllm_0_11_symbolic_router_logits_cast"
            or deployment["source_input_layout"] != "contiguous_aligned_16"):
        raise ValueError("0.11 router cast requires its BF16 source contract")
    geometry = deployment["source_moe_router_shape"]
    if (not isinstance(geometry, tuple) or len(geometry) != 3
            or any(type(value) is not int or value <= 0 for value in geometry)):
        raise ValueError("0.11 router cast requires actual tokens/experts/topk")
    tokens, experts, topk = geometry
    execution_shape = request.shape if request.execution_shape is None else request.execution_shape
    if execution_shape != {"element_count": tokens * experts}:
        raise ValueError("0.11 router cast extent differs from its logits matrix")
    if (topk > experts or request.attributes["operation"] != "cast_bf16_float32"
            or request.attributes["reads"] != 1 or request.attributes["writes"] != 1):
        raise ValueError("0.11 router cast requires the complete BF16-to-FP32 logits matrix")
    if hardware.hardware_id == "nvidia_a800":
        # This is the same Torch 2.8 TensorIterator Copy selected for the
        # ordinary A800 BF16 sampler.  Normalize the physical invocation to
        # that already validated ABI instead of treating it as an arbitrary
        # elementwise operation.
        physical_shape = {
            "element_count": tokens * experts,
            "rows": tokens,
            "vocab": experts,
            "dtype_bytes": 2,
        }
        physical_attributes = {
            "sampling_source": "vllm_0_11_plain_sampler_bf16",
            "copy_input_contiguous": True,
        }
        launch = select_launch_config(
            hardware.hardware_id, KernelType.VECTOR, physical_shape, "bf16",
            "vllm_logits_fp32_cast", physical_attributes, hardware=hardware)
        return KernelSpec(
            KernelType.VECTOR, hardware.hardware_id, physical_shape, "bf16",
            "vllm_logits_fp32_cast", attributes=physical_attributes,
            launch=launch)
    # The selection dtype names the FP32 output lambda. The workload still reads BF16.
    launch = select_compute_launch(replace(request, dtype="fp32",
        execution_shape={"tokens": tokens, "experts": experts, "topk": topk, "element_count": tokens * experts},
        deployment={**deployment, "source_moe_router_stage": "logits_cast", "routing_input_dtype": "bf16"}), hardware)
    return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
        request.variant, attributes=request.attributes, launch=launch)


def _is_torch213_helper_request(request):
    return (request.kind is KernelType.VECTOR and (
        request.variant == "vllm_logits_gather_reorder"
        or request.variant == "vllm_logits_row_select" and ("torch213_index_aligned" in request.attributes
            or "source_dummy_run" in request.attributes and request.attributes["source_dummy_run"] is True)
        or request.variant == "gather" and ("torch213_copy_views" in request.attributes
            or "torch213_mla_cat_views" in request.attributes or "torch213_cat_views" in request.attributes
            or "torch213_fresh_embedding_table" in request.deployment
            or "source_component" in request.deployment and request.deployment["source_component"]
                == "vllm_0_27_1_symbolic_masked_embedding_gather")
        or request.variant == "elementwise" and "source_component" in request.attributes
            and request.attributes["source_component"] in (
                "torch213_bf16_contiguous_aligned_sigmoid", "torch213_bf16_inplace_scalar_mul")))


def select_torch213_helper_specs(request: KernelRequest, hardware):
    """Choose the Torch iterator, indexing sequence or transfer for a source helper."""
    if not _is_torch213_helper_request(request):
        raise ValueError("Torch source selection requires bound helper semantics")
    h20_embedding = (hardware.hardware_id == "nvidia_h20" and request.kind is KernelType.VECTOR
        and request.variant == "gather" and "torch213_fresh_embedding_table" in request.deployment)
    if not hardware.supports_source_contract("h200_partial_source_programs") and not h20_embedding:
        raise NotImplementedError("Torch helper selection requires its declared implementation domain")
    hardware_id = hardware.hardware_id
    shape, dtype, variant, attrs = request.shape, request.dtype, request.variant, request.attributes
    if (hardware.is_specification_projection and variant == "gather"
            and (dtype in ("bf16", "fp16") or dtype == "fp32" and "torch213_copy_views" in attrs)):
        logical = {name: attrs[name] for name in ("gather_factor", "index_count", "index_bytes",
                   "scattered", "materialized_output") if name in attrs}
        logical["mathematical_program"] = ("materialized_fp32_copy_bytes_v1" if dtype == "fp32"
            else f"dense_{dtype}_source_flops_bytes_v1")
        return (KernelSpec(request.kind, hardware_id, shape, dtype, variant, attributes=logical,
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable"),)
    if hardware.is_specification_projection and variant == "vllm_logits_row_select":
        # The row selection consumes the graph's indices. Any cast internal
        # to ATen belongs to its mapped implementation only.
        logical = {key: value for key, value in attrs.items() if key != "torch213_index_aligned"}
        return (KernelSpec(request.kind, hardware_id, shape, dtype, variant, attributes=logical,
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable"),)
    if variant == "vllm_logits_row_select":
        dummy = "source_dummy_run" in attrs and attrs["source_dummy_run"] is True
        recipe = source_launch_function(hardware_id, "torch213_logits_index_recipe")(
            shape, dtype, attrs, hardware, index_dtype="int64" if dummy else "int32")
        if dummy:
            launch, = recipe
            return (KernelSpec(request.kind, hardware_id, shape, dtype, variant, launch=launch,
                attributes=attrs),)
        cast, launch = recipe
        return (
            KernelSpec(request.kind, hardware_id, {"element_count": shape["rows"]}, "int32",
                "elementwise", launch=cast, attributes={"reads": 1, "writes": 1,
                    "operation": "cast_int32_int64", "tensor_iterator_source": "pytorch_2_13_sm90"}),
            KernelSpec(request.kind, hardware_id, shape, dtype, variant, launch=launch,
                attributes={**attrs, "index_source": "query_start_loc_int32_to_int64"}),
        )
    if variant == "vllm_logits_gather_reorder":
        if hardware.is_specification_projection:
            return (KernelSpec(request.kind, hardware_id, shape, dtype, variant, attributes=attrs,
                execution_support="unsupported", unsupported_reason="launch_selector_unavailable"),)
        if attrs["model_execution_version"] != "vllm_0_30_0":
            raise NotImplementedError("Torch logits reorder requires the vLLM 0.30 runtime")
        launch = source_launch_function(hardware_id, "torch213_logits_reorder_launch")(shape, dtype)
    elif variant == "elementwise" and attrs["source_component"] == "torch213_bf16_inplace_scalar_mul":
        if dtype != "bf16" or not hardware.supports_source_contract("torch213_bf16_inplace_scalar_mul"):
            raise NotImplementedError("Torch scalar multiply requires its SM90 BF16 source")
        if hardware.is_specification_projection:
            logical = {key: attrs[key] for key in ("operation", "reads", "writes")}
            return (KernelSpec(request.kind, hardware_id, shape, dtype, variant,
                attributes={**logical, "mathematical_program": "dense_bf16_source_flops_bytes_v1"},
                execution_support="unsupported", unsupported_reason="launch_selector_unavailable"),)
        launch = source_launch_function(hardware_id, "torch213_bf16_scalar_mul_geometry")(shape["element_count"])
    elif variant == "elementwise":
        if dtype != "bf16":
            raise ValueError("Torch BF16 sigmoid requires BF16 operands")
        if hardware.is_specification_projection:
            return (KernelSpec(request.kind, hardware_id, shape, dtype, variant,
                attributes={**attrs, "source_projection_scope": "specification_roofline"},
                execution_support="unsupported", unsupported_reason="launch_selector_unavailable"),)
        launch = source_launch_function(hardware_id, "torch213_bf16_sigmoid_geometry")(shape["element_count"])
    elif "torch213_mla_cat_views" in attrs or "torch213_cat_views" in attrs:
        matrix = "torch213_cat_views" in attrs
        component = "vllm_0_30_torch213_cat_bf16" if matrix else "vllm_0_30_flashmla_bf16"
        source = request.deployment
        required = {"launch_strategy", "source_component", "source_model_execution_version", "source_operation"}
        if (not hardware.supports_source_contract("pytorch_2_13_sm90_mla_cat") or not required.issubset(source)
                or request.execution_shape is not None or "torch213_cat_sms" in attrs
                or "torch213_fresh_embedding_table" in source or source["launch_strategy"] != "heuristic"
                or matrix and (hardware_id != "nvidia_h200" or "torch213_mla_cat_views" in attrs)
                or source["source_component"] != component
                or "model_execution_version" in source and source["model_execution_version"] != "vllm_0_30_0"
                or source["source_model_execution_version"] != "vllm_0_30_0"
                or source["source_operation"] != "cat_last_dim"):
            raise ValueError("Torch2.13 cat requires its vLLM0.30 SM90 matrix or FlashMLA caller")
        attrs = {**attrs, "torch213_cat_sms": int(hardware.num_compute_units)}
        selector = "torch213_cat_launch" if matrix else "torch213_mla_cat_launch"
        launch = source_launch_function(hardware_id, selector)(shape, dtype, attrs)
    elif "torch213_copy_views" in attrs:
        submissions = source_launch_function(hardware_id, "torch213_model_buffer_copy_submissions")(
            shape, dtype, attrs["torch213_copy_views"])
        if submissions is None:
            size = DTYPE_BYTES[dtype] * shape["element_count"]
            transfer = PhysicalTransferConfig(algorithm=hardware.eager_d2d_copy_algorithm(size),
                bytes=size, direction="d2d", link="dram")
            return (KernelSpec(KernelType.MEMCPY, hardware_id, transfer=transfer),)
        if len(submissions) > 1:
            return tuple(KernelSpec(request.kind, hardware_id, chunk_shape, dtype, variant,
                launch=launch, attributes={**attrs, "torch213_copy_views": chunk_views})
                for chunk_shape, chunk_views, launch in submissions)
        launch = submissions[0][2]
    else:
        source = request.deployment
        if ("source_component" in source
                and source["source_component"] == "vllm_0_27_1_symbolic_masked_embedding_gather"):
            if (source["model_execution_version"] != "vllm_0_27_1" or dtype != "bf16"
                    or source["embedding_source"] != "vllm_0_27_1_masked_index_select"
                    or source["source_operation"] != "index_select_dim0"
                    or source["embedding_allocator_model"] != "native_cuda_zero_offset_reference"
                    or source["source_input_layout"] != "contiguous_ids_and_row_major_weight"
                    or "embedding_distinct_rows" not in attrs or "torch213_fresh_embedding_table" in source):
                raise ValueError("vLLM0.27.1 masked gather requires its local BF16 shard and masked Long IDs")
        elif (source["torch213_fresh_embedding_table"] is not True
                or (source["embedding_source"], source["model_execution_version"]) not in (
                    ("vllm_0_27_1_unquantized_tp1", "vllm_0_27_1"),
                    ("vllm_0_30_unquantized_tp1", "vllm_0_30_0"))
                or source["source_operation"] != "embedding"):
            raise ValueError("standalone Torch gather requires its unquantized TP1 embedding caller")
        sms = int(hardware.num_compute_units)
        launch = source_launch_function(hardware_id, "torch213_tp1_embedding_geometry")(
            shape["rows"], shape["hidden"], shape["source_rows"], dtype, sms, standalone=True)
        attrs = {**attrs, "torch213_embedding_sms": sms}
    return (KernelSpec(request.kind, hardware_id, shape, dtype, variant, launch=launch, attributes=attrs),)


def _select_typed_materialization(request, hardware):
    """Resolve actual ATen indexing/copy branches before pricing source-level materializations."""
    variant, shape = request.variant, request.shape
    attrs = dict(request.attributes)
    if hardware.is_specification_projection:
        logical = {key: value for key, value in attrs.items()
                   if key not in ("copy_input_contiguous", "copy_dispatch")}
        return KernelSpec(request.kind, hardware.hardware_id, shape, request.dtype, variant,
            attributes=logical, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    if variant == "vllm_embedding_id_widen":
        source, rows = attrs["embedding_source"], shape["rows"]
        torch28 = (source == "vllm_0_11_unquantized_tp1" and 8 * (rows - 1) <= 2**31 - 1
            and tensor_iterator_build(hardware.hardware_id, "vllm_0_11_0") in _TORCH28_CUDA_ITERATORS)
        maca = (hardware.supports_source_contract("pytorch_2_4_maca_int32_int64_launch")
            and source_launch_function(hardware.hardware_id, "can_bind_embedding_id_widen")(rows, attrs))
        torch213 = (hardware.supports_source_contract("vllm_030_torch213_sampler_casts")
            and source == "vllm_0_30_unquantized_tp1"
            and "copy_input_contiguous" in attrs and attrs["copy_input_contiguous"] is True
            and 8 * (rows - 1) < 2**31 - 1)
        if not (torch213 or maca) and "copy_input_contiguous" in attrs:
            del attrs["copy_input_contiguous"]
        if torch28 or maca or torch213:
            return _select_single_kernel_spec(replace(request, attributes=attrs,
                deployment={**request.deployment, **attrs}), hardware)
    elif variant == "vllm_logits_row_select":
        if "torch213_index_aligned" in attrs:
            return _select_single_kernel_spec(replace(request, deployment={**request.deployment, **attrs}), hardware)
        contiguous_long = (request.dtype == "bf16" and attrs["index_source"] == "query_start_loc_int32_to_int64"
            and max(2 * shape["source_rows"] * shape["hidden"], 2 * shape["element_count"], 8 * shape["rows"]) < 2**31)
        torch28 = (attrs["model_execution_version"] == "vllm_0_11_0" and shape["hidden"] % 128 == 0
            and tensor_iterator_build(hardware.hardware_id, attrs["model_execution_version"]) in _TORCH28_CUDA_ITERATORS)
        maca = (hardware.supports_source_contract("pytorch_2_4_maca_scalar_index_launch")
            and attrs["model_execution_version"] == "vllm_0_24_0" and (shape["rows"] == 1 or shape["hidden"] == 1
                or "disable_index_broadcast" in attrs and attrs["disable_index_broadcast"] is True))
        if contiguous_long and (torch28 or maca):
            return _select_single_kernel_spec(replace(request, deployment={**request.deployment, **attrs}), hardware)
    return KernelSpec(request.kind, hardware.hardware_id, shape, request.dtype, variant,
        attributes=attrs, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


def _is_plain_sampler(request):
    return request.kind is KernelType.VECTOR and request.variant in (
        "vllm_logits_fp32_cast", "vllm_plain_greedy_sample")


def select_plain_sampler_spec(request: KernelRequest, hardware) -> KernelSpec:
    """Select the source-supported ATen reductions and contiguous casts."""
    if not _is_plain_sampler(request):
        raise ValueError("plain sampler selection requires logits cast or greedy sample semantics")
    shape, variant = request.shape, request.variant
    attributes = dict(request.attributes)
    source = attributes["sampling_source"]
    if hardware.is_specification_projection:
        logical = {key: value for key, value in attributes.items()
                   if key not in ("copy_input_contiguous", "copy_dispatch")}
        return KernelSpec(request.kind, hardware.hardware_id, shape, request.dtype, variant,
            attributes=logical, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    if variant == "vllm_logits_fp32_cast":
        contiguous = "copy_input_contiguous" in attributes and attributes["copy_input_contiguous"] is True
        torch28 = (source == "vllm_0_11_plain_sampler_bf16" and contiguous
            and 0 < shape["element_count"] <= 2**29
            and tensor_iterator_build(hardware.hardware_id, "vllm_0_11_0") in _TORCH28_CUDA_ITERATORS)
        maca_capable = hardware.supports_source_contract("pytorch_2_4_maca_logits_cast_launch")
        if "copy_dispatch" in attributes and not maca_capable:
            raise ValueError("explicit copy dispatch requires the matching C500 Torch source")
        maca = (maca_capable and source_launch_function(
            hardware.hardware_id, "can_bind_logits_cast")(shape["element_count"], attributes))
        if torch28 or maca:
            return _select_single_kernel_spec(replace(request, deployment=attributes), hardware)
    elif attributes["stage"] == "output_int32":
        torch28 = (source == "vllm_0_11_plain_greedy_bf16" and 0 < shape["rows"] <= 2**28
            and tensor_iterator_build(hardware.hardware_id, "vllm_0_11_0") in _TORCH28_CUDA_ITERATORS)
        maca = (hardware.supports_source_contract("pytorch_2_4_maca_small_int64_int32_launch")
            and source == "vllm_0_24_plain_greedy_bf16" and shape["rows"] < 2048)
        if torch28 or maca:
            return _select_single_kernel_spec(replace(request, deployment=attributes), hardware)
    elif (attributes["stage"] == "argmax"
            and hardware.supports_source_contract("pytorch_2_8_sm90_argmax_source_launch")
            and source == "vllm_0_11_plain_greedy_bf16" and shape["vocab"] > 128
            and max(4 * shape["element_count"], 8 * shape["rows"]) < 2**31):
        attributes.update(source_num_compute_units=int(hardware.num_compute_units),
            source_max_threads_per_unit=int(hardware.max_threads_per_unit))
        launch = select_compute_launch(replace(request, deployment=attributes), hardware)
        return KernelSpec(request.kind, hardware.hardware_id, shape, request.dtype, variant,
            attributes=attributes, launch=launch,
            execution_support="unsupported", unsupported_reason="typed_service_unavailable")
    if hardware.supports_source_contract("vllm_030_torch213_sampler_casts"):
        logits_cast = (variant == "vllm_logits_fp32_cast"
            and source in ("vllm_0_30_plain_sampler_bf16", "vllm_0_30_plain_sampler_fp16")
            and ("copy_input_contiguous" in request.deployment and request.deployment["copy_input_contiguous"] is True
                or "copy_input_contiguous" in attributes and attributes["copy_input_contiguous"] is True)
            and 4 * (shape["element_count"] - 1) < 2**31 - 1)
        greedy_source = (variant == "vllm_plain_greedy_sample"
            and source in ("vllm_0_30_plain_greedy_bf16", "vllm_0_30_plain_greedy_fp16"))
        argmax = (greedy_source and attributes["stage"] == "argmax"
            and shape["vocab"] >= 8192 and shape["vocab"] % 128 == 0
            and shape["element_count"] * 4 < 2**31)
        id_cast = (greedy_source and attributes["stage"] == "output_int32"
            and 8 * (shape["element_count"] - 1) < 2**31 - 1)
        if argmax:
            attributes.update(source_num_compute_units=int(hardware.num_compute_units),
                source_max_threads_per_unit=int(hardware.max_threads_per_unit))
        if logits_cast:
            attributes["copy_input_contiguous"] = True
        if logits_cast or argmax or id_cast:
            return _select_single_kernel_spec(replace(request, attributes=attributes,
                deployment={**request.deployment, **attributes}), hardware)
    return KernelSpec(request.kind, hardware.hardware_id, shape, request.dtype, variant,
        attributes=attributes, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


def select_vocab_embedding_spec(request: KernelRequest, hardware) -> KernelSpec:
    """Resolve the actual embedding shard and its bound source row kernel."""
    shape, deployment = request.shape, request.deployment
    attrs = dict(request.attributes)
    rows, vocab = shape["rows"], attrs["vocab_size"]
    tp, rank = attrs["tensor_parallel_size"], attrs["tensor_parallel_rank"]
    if (type(vocab) is not int or vocab <= 0 or type(tp) is not int or tp <= 0
            or type(rank) is not int or not 0 <= rank < tp):
        raise ValueError("embedding vocabulary, tensor-parallel size and rank must be valid")
    source = deployment["embedding_source"]
    if source not in ("vllm_0_30_cuda_unquantized_tp", "sglang_0_5_19_triton_unquantized_tp",
            "vllm_0_27_1_useful_tp_embedding_aggregate"):
        raise ValueError("unsupported target embedding source")
    tokens = deployment["embedding_token_ids"] if "embedding_token_ids" in deployment else None
    retained_source = (deployment["embedding_input_values_source"]
        if "embedding_input_values_source" in deployment else None)
    dummy = retained_source == "legacy_dummy_retained_buffer"
    if retained_source in ("legacy_dummy_retained_buffer", "legacy_graph_retained_input") and (
            deployment["embedding_token_ids"] is not None
            or deployment["value_dependent_shard_traffic_bound"] is not False):
        raise ValueError("a retained ID buffer cannot bind rank-local token ownership")
    owned = count = distinct = None
    if tokens is not None:
        if not isinstance(tokens, tuple) or len(tokens) != rows:
            raise ValueError("embedding token IDs must cover valid scheduled rows")
        shard_rows = (-(-vocab // 64) * 64) // tp
        start = rank * shard_rows
        # Standalone selection never needs to load a native library. When
        # already available, form all three row projections in a single scan.
        from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import _partition_rows
        projected = None if _partition_rows is None else _partition_rows(tokens, vocab, start, start + shard_rows)
        if projected is not None:
            owned, count, distinct = projected
        else:
            if any(type(token) is not int or not 0 <= token < vocab for token in tokens):
                raise ValueError("embedding token IDs must cover valid scheduled rows")
            owned = tuple(start <= token < start + shard_rows for token in tokens)
            count = sum(owned)
    attrs["owned_token_rows"] = count
    if "retained_weight_read_upper_bound" in attrs:
        # Unknown input IDs on an idle replica bound weight reads. They
        # cannot provide an ownership mask for a native embedding launch.
        retained = (source == "vllm_0_30_cuda_unquantized_tp"
            and hardware.supports_source_contract("vllm_0_30_symbolic_vocab_embedding")
            or source == "vllm_0_27_1_useful_tp_embedding_aggregate"
            and hardware.supports_source_contract("h200_partial_source_programs"))
        if not dummy or not retained:
            raise ValueError("embedding weight bound requires a retained CUDA input buffer")
    if (not dummy and not hardware.roofline_only
            and hardware.supports_source_contract("vllm_0_30_symbolic_vocab_embedding")
            and "embedding_allocator_model" in deployment
            and deployment["embedding_allocator_model"] == "native_cuda_zero_offset_reference"
            and source == "vllm_0_30_cuda_unquantized_tp" and shape["input_id_bytes"] == 4):
        if ("model_execution_version" in deployment and deployment["model_execution_version"] != "vllm_0_30_0"
                or "source_component" in deployment and deployment["source_component"] != "vllm_0_30_symbolic_vocab_embedding"):
            raise ValueError("fused CUDA vocabulary lookup requires its vLLM 0.30 source")
        if owned is not None:
            if distinct is None:
                distinct = len({token for token, local in zip(tokens, owned, strict=True) if local})
            attrs["embedding_distinct_rows"] = distinct
        sms = int(hardware.num_compute_units)
        launch = source_launch_function(hardware.hardware_id, "vocab_parallel_embedding_geometry")(
            rows, 2 * shape["hidden"], 16, "int32", sms, standalone=True)
        attrs.update(embedding_allocator_model=deployment["embedding_allocator_model"],
            embedding_sms=sms, source_owned_row_mask=owned)
        return KernelSpec(request.kind, hardware.hardware_id, shape, request.dtype, request.variant,
            launch=launch, attributes=attrs)
    return KernelSpec(request.kind, hardware.hardware_id, shape, request.dtype, request.variant,
        attributes=attrs, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


def _is_grouped_norm_copy_request(request, hardware):
    facts = request.deployment
    return (request.kind is KernelType.VECTOR and request.variant == "elementwise"
        and "model_execution_version" in facts and facts["model_execution_version"] == "vllm_0_11_0"
        and "input_materialization" in facts and facts["input_materialization"] == "grouped_strided_to_contiguous"
        and hardware.supports_source_contract("pytorch_2_8_grouped_strided_norm_copy_source"))


def _grouped_norm_copy_attributes(facts, shape, dtype):
    groups, rows, group_stride, row_stride = (
        facts[name] for name in NORM_INPUT_MATERIALIZATION_FIELDS[1:])
    if (any(type(value) is not int or value <= 0 for value in (groups, rows, group_stride, row_stride))
            or shape["element_count"] != groups * rows * row_stride
            or group_stride <= rows * row_stride
            or (facts["operation"], facts["reads"], facts["writes"]) != ("copy", 1, 1)):
        raise ValueError("legacy Norm copy must preserve its actual grouped input extent and strides")
    # ATen strided no-cast Copy uses the offset through the last group.
    maximum_offset = DTYPE_BYTES[dtype] * ((groups - 1) * group_stride + rows * row_stride - 1)
    return {**facts, "tensor_iterator_source": "pytorch_2_8_sm90",
        "source_input_layout": "strided_nocast", "source_maximum_offset_bytes": maximum_offset}


def _is_fp8_einsum_request(request):
    # This quantized layout has no separate dense weight_quantization marker.
    return (request.kind is KernelType.GEMM and request.variant == "batched_gemm"
            and "batch_layout" in request.attributes and request.attributes["batch_layout"] == "einsum_bhr_hdr_bhd")


def select_compute_launch(request: KernelRequest, hardware) -> LaunchConfig:
    """Resolve one native submission for a typed source-layout query."""
    if not isinstance(request, KernelRequest):
        raise TypeError("compute launch selection requires KernelRequest")
    execution_shape = request.shape if request.execution_shape is None else request.execution_shape
    facts = request.deployment
    if _is_fp8_einsum_request(request):
        # The launch sees the padded A strides. KernelSpec separately
        # validates the logical rows and strides used for prediction.
        facts = dict(facts)
        for key in ("weight_dtype", "weight_group_size", "batch_layout", "a_batch_stride_elements",
                    "b_batch_stride_elements", "c_batch_stride_elements"):
            if key not in request.attributes:
                raise ValueError(f"FP8 einsum requires {key}")
            value = (execution_shape["m"] * execution_shape["k"] if key == "a_batch_stride_elements"
                     else request.attributes[key])
            if key in facts and facts[key] != value:
                raise ValueError(f"conflicting FP8 einsum field {key}")
            facts[key] = value
    if request.kind is KernelType.VECTOR and request.variant in K3_NOPE_VARIANTS:
        facts = request.attributes
    if (request.kind is KernelType.VECTOR and request.variant == "reduce"
            and "operation" in request.attributes and request.attributes["operation"] == "argmax"):
        if hardware.hardware_id != "ascend_910b" or execution_shape != request.shape:
            raise ValueError("ArgMaxV2 requires its Ascend 910B physical logits extent")
        facts = request.attributes
    if _is_grouped_norm_copy_request(request, hardware):
        facts = _grouped_norm_copy_attributes(facts, execution_shape, request.dtype)
    if (request.kind is KernelType.VECTOR and request.variant == "elementwise"
            and "source_component" in facts and facts["source_component"] in (
                "fa3_full_aot_clear", "vllm_0_30_V4_PP_intermediate_constructor")):
        if (request.attributes["operation"] != "fill" or facts["source_input_layout"] != "contiguous"
                or (facts["source_component"] == "fa3_full_aot_clear"
                    and (request.dtype != "int32" or facts["source_model_execution_version"] != "vllm_0_30_0"))
                or (facts["source_component"] == "vllm_0_30_V4_PP_intermediate_constructor"
                    and (facts["v41_delayed_pp"] is not True or facts["source_constant"] != 0))):
            raise ValueError("pinned contiguous fill disagrees with its source wrapper")
        facts = torch213_wrapper_attributes(hardware.hardware_id, facts)
    return select_launch_config(hardware.hardware_id, request.kind, execution_shape,
        request.dtype, request.variant, facts, hardware=hardware)


def select_vector_source_submissions(request: KernelRequest, hardware, *, required=False):
    """Resolve attached source submissions using operand layouts and runtime facts."""
    if not isinstance(request, KernelRequest):
        raise TypeError("source submission selection requires KernelRequest")
    facts = request.deployment
    is_main = ((request.kind is KernelType.VECTOR and request.variant in (
                "rmsnorm", "add_rmsnorm", "silu", "rotary", "rope"))
        or (request.kind is KernelType.KV_CACHE and request.variant == "paged_kv_cache"))
    if required:
        if not ((is_main or request.kind is KernelType.VECTOR and request.variant == "elementwise")
                and hardware.supports_source_contract("vllm_source_vector_launch_binding")):
            raise NotImplementedError("source vector binding requires a supported operation and hardware")
        return (("native_main", select_compute_launch(request, hardware)),)
    if (request.kind is KernelType.VECTOR and request.variant == "rmsnorm"
            and "source_storage_profile" in facts and facts["source_storage_profile"] == "vllm_0_30_v4_mtp_shared_head_triton"
            and hardware.supports_source_contract("vllm_0_30_symbolic_v4_qkv_norm")):
        return (("native_main", select_compute_launch(request, hardware)),)
    if _is_grouped_norm_copy_request(request, hardware):
        return (("native_input_materialization", select_compute_launch(request, hardware)),)
    if (is_main and request.dtype in ("bf16", "fp16")
            and hardware.supports_source_contract("vllm_source_vector_launch_binding")
            and {"model_execution_version", "source_input_layout"}.issubset(facts)
            and facts["model_execution_version"] in ("vllm_0_11_0", "vllm_0_27_1", "vllm_0_30_0")):
        runtime, layout, variant = facts["model_execution_version"], facts["source_input_layout"], request.variant
        norm = variant in ("rmsnorm", "add_rmsnorm")
        branch_bound = (not norm or runtime == "vllm_0_11_0" or (
            "source_batch_invariant" in facts and facts["source_batch_invariant"] is False))
        layout_bound = (layout == "contiguous_aligned_16"
            or layout == "contiguous" and (variant != "add_rmsnorm" or runtime != "vllm_0_11_0")
            or layout == "unit_final_stride" and (variant in ("rotary", "rope", "paged_kv_cache")
                or variant == "rmsnorm" and runtime != "vllm_0_11_0"))
        unclamped = "swiglu_limit" not in facts or facts["swiglu_limit"] is None
        if branch_bound and layout_bound and unclamped:
            return (("native_main", select_compute_launch(request, hardware)),)
    if (request.kind is KernelType.VECTOR and request.variant == "vllm_mtp_eager"
            and hardware.supports_source_contract("vllm_0_30_symbolic_mtp_eager")
            and facts["source_component"] == "vllm_0_30_symbolic_mtp_eager"):
        operation = facts["operation"]
        bound_triton = operation in ("prepare_next_padded", "prepare_inputs_padded", "step_metadata", "rejection")
        bound_materialization = (operation in ("copy", "cast_ids", "cast_fp32", "fill", "argmax")
            and "source_geometry_program" in facts
            and facts["source_geometry_program"] == "vllm_0_30_torch_2_13_cuda_source"
            and tuple(facts["source_geometry_input_contiguous"]) == (() if operation == "fill" else (True,))
            and (operation != "fill" or request.dtype in ("int32", "int64", "bf16", "fp32"))
            and facts["source_geometry_output_contiguous"] is True)
        bound_indexing = operation in ("gather", "scatter") and "source_index_rank" in facts
        bound_torch_control = operation in ("unary", "subtract", "stack") and "source_control_alignment" in facts
        if bound_triton or bound_materialization or bound_indexing or bound_torch_control:
            return select_source_submissions(request, hardware)
    return None


def _cann_bf16_source_projection(request, hardware):
    """Account for an unpadded linear operation without asserting a native tiling."""
    facts = request.deployment
    if (request.kind is not KernelType.GEMM or request.variant != "gemm" or request.dtype != "bf16"
            or request.shape["b"] != 1
            or request.execution_shape is not None and request.shape != request.execution_shape
            or not hardware.supports_source_contract("cann_bf16_gemm_source_math")
            or not {"launch_strategy", "weight_dtype", "weight_group_size", "has_bias"}.issubset(facts)
            or facts["launch_strategy"] != "heuristic" or facts["weight_dtype"] != "bf16"
            or facts["weight_group_size"] != 0 or facts["has_bias"] is not False
            or {"weight_quantization", "graph_logical_tokens", "graph_model_input_tokens", "graph_runtime_mode"}.intersection(facts)
            or "weight_quantization" in request.attributes
            or any(key in request.attributes and facts[key] != request.attributes[key]
                   for key in ("weight_dtype", "weight_group_size", "has_bias"))
            or "output_dtype" in request.attributes and request.attributes["output_dtype"] not in (None, "bf16")):
        return None
    attributes = {**request.attributes, "mathematical_program": "unquantized_bf16_flops_bytes_v1",
        **{key: facts[key] for key in ("weight_dtype", "weight_group_size", "has_bias")}}
    return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, request.variant,
        attributes=attributes, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


def _select_single_kernel_spec(request, hardware):
    if hardware.is_specification_projection and request.kind is KernelType.VECTOR:
        if request.variant in ("kimi_k3_attn_res", "kimi_k3_situ", "kimi_k3_moe_route", *K3_NOPE_VARIANTS):
            logical = {key: value for key, value in request.attributes.items()
                       if key not in ("source_math_reference", "source_component", "routing_source")}
            return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
                request.variant, attributes=logical, execution_support="unsupported",
                unsupported_reason="launch_selector_unavailable")
        if request.variant == "gather" and "mla_q_concat_views" in request.attributes:
            logical = {key: value for key, value in request.attributes.items()
                       if key not in ("mla_q_concat_views", "mla_q_concat_separate_inputs")}
            logical["mathematical_program"] = f"dense_{request.dtype}_source_flops_bytes_v1"
            return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
                request.variant, attributes=logical, execution_support="unsupported",
                unsupported_reason="launch_selector_unavailable")
    fp16_norm = (request.kind is KernelType.VECTOR and request.variant in ("rmsnorm", "add_rmsnorm")
        and request.dtype == "fp16")
    if fp16_norm and "source_storage_profile" in request.attributes:
        raise ValueError("normalization storage profile must be declared in KernelRequest deployment")
    if (fp16_norm and "source_storage_profile" in request.deployment
            and request.deployment["source_storage_profile"] == "vllm_ascend_cann"):
        facts = request.deployment
        hardware.require_source_contract("cann_fp16_dense_source_math")
        if "launch_strategy" not in facts or facts["launch_strategy"] not in ("heuristic", "observed"):
            raise ValueError("CANN FP16 normalization requires an explicit launch policy")
        if facts["launch_strategy"] != "heuristic":
            raise NotImplementedError("CANN FP16 normalization has no bound native tiling")
        if (request.execution_shape is not None and request.execution_shape != request.shape
                or {"graph_logical_tokens", "graph_model_input_tokens", "graph_runtime_mode",
                    "source_batch_invariant"}.intersection(facts)
                or set(request.attributes) != {"epsilon"}
                or "epsilon" in facts and facts["epsilon"] != request.attributes["epsilon"]):
            raise ValueError("CANN FP16 normalization requires unpadded source rows and their epsilon")
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, request.variant,
            attributes={**request.attributes, "source_storage_profile": facts["source_storage_profile"],
                "mathematical_program": "dense_fp16_source_flops_bytes_v1"},
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    if (hardware.roofline_only and request.kind is KernelType.GEMM
            and "mathematical_program" not in request.attributes
            and not request.deployment and request.execution_shape is None):
        facts = request.attributes
        attributes = None
        if (request.variant == "gemm" and request.dtype in ("bf16", "fp16")
                and {"weight_dtype", "weight_group_size", "has_bias"}.issubset(facts)
                and facts["weight_dtype"] == request.dtype and facts["weight_group_size"] == 0
                and facts["has_bias"] is False):
            attributes = {**facts, "mathematical_program": f"unquantized_{request.dtype}_flops_bytes_v1"}
        elif request.variant == "batched_gemm" and request.dtype == "bf16":
            attributes = facts
        if attributes is not None:
            return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
                request.variant, attributes=attributes, execution_support="unsupported",
                unsupported_reason="launch_selector_unavailable")
    if (request.kind is KernelType.GEMM and hardware.supports_source_contract("bf16_tiled_reference_launch")
            and request.dtype == "bf16" and "source_projection_only" in request.deployment
            and request.deployment["source_projection_only"] is True
            and "output_dtype" in request.attributes and request.attributes["output_dtype"] == "fp32"
            and "weight_quantization" not in request.attributes):
        launch = select_compute_launch(request, hardware)
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
            request.variant, attributes=request.attributes, launch=launch)
    if (_declares_mathematical_source(request.kind, request.variant, request.attributes)
            or _has_aggregate_cache_roofline(hardware, request.kind, request.variant)):
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
            request.variant, attributes=request.attributes, execution_support="unsupported",
            unsupported_reason="launch_selector_unavailable")
    try:
        launch = select_compute_launch(request, hardware)
    except UnboundGemmLaunch:
        projection = _cann_bf16_source_projection(request, hardware)
        if projection is None:
            raise
        return projection
    # A persistent CANN envelope needs a whole number of B steps
    # inside each A step. Keep a physical launch whenever it fits.
    if launch.algorithm == "cann_matmul":
        program = launch.source_program
        if (isinstance(program, CannGemmLaunchProgram) and program.traversal_order == "persistent_n_then_m"
                and program.split_k == 1 and program.a_l1_k_tiles % program.b_l1_k_tiles != 0):
            projection = _cann_bf16_source_projection(request, hardware)
            if projection is not None:
                return projection
    if launch.algorithm == MACA_VLLM024_PAGED_KV_ALGORITHM:
        source = {name: request.deployment[name] for name in ("model_execution_version", "source_input_layout")}
        if any(name in request.attributes and request.attributes[name] != value for name, value in source.items()):
            raise ValueError("C500 KV source attributes disagree with its launch selection")
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, launch.execution_variant,
            launch=launch, attributes={**request.attributes, **source})
    if (request.kind is KernelType.VECTOR and launch.execution_variant == "vllm_plain_greedy_sample"
            and launch.algorithm == _TORCH213_ARGMAX and launch.grid[1] > 1):
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
            launch.execution_variant, launch=launch, attributes=request.attributes,
            execution_support="unsupported", unsupported_reason="typed_service_unavailable")
    return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
        launch.execution_variant, launch=launch, attributes=request.attributes)


# UniNDP's compatibility jobs instantiate a bank primitive or a serial
# sequence of primitives. Timeloop instantiates matrix jobs with unpriced
# glue. The submission geometry names one job, not a CUDA thread mapping.
_PRIMITIVE_OPERATIONS = {
    KernelType.GEMM: ("gemm",),
    KernelType.EAGER_ATTN: ("decomposed",),
    KernelType.UNFUSED_MOE: ("decomposed",),
    KernelType.VECTOR: ("elementwise", "silu", "rotary", "rmsnorm", "add_rmsnorm"),
    KernelType.KV_CACHE: ("paged_kv_cache",),
}


def _primitive_operation(abi, kind, variant):
    return (abi is not None and kind in _PRIMITIVE_OPERATIONS
        and variant in _PRIMITIVE_OPERATIONS[kind]
        and (abi == "unindp_bank_commands" or kind in (
            KernelType.GEMM, KernelType.EAGER_ATTN, KernelType.UNFUSED_MOE)))


def _primitive_elementwise_gap(spec, hardware):
    if spec.kind is KernelType.VECTOR and spec.variant == "elementwise":
        # The UniNDP compatibility job streams one homogeneous binary add/mul.
        # Scalar operands and casts have different source and destination roles.
        if (spec.dtype != hardware.kernel_dtype
                or spec.attributes.keys() != {"operation", "reads", "writes"}
                or spec.attributes["operation"] not in ("add", "mul")):
            return f"{hardware.primitive_execution_abi} elementwise requires a homogeneous {hardware.kernel_dtype} binary add or mul"
    return None


def _primitive_spec(request, hardware):
    abi = hardware.primitive_execution_abi
    if request.dtype != hardware.kernel_dtype:
        raise NotImplementedError(f"{abi} requires the declared {hardware.kernel_dtype} primitive operands")
    if request.execution_shape is not None and request.execution_shape != request.shape:
        raise NotImplementedError(f"{abi} does not declare padded primitive operands")
    if request.deployment:
        raise NotImplementedError(f"{abi} does not define deployment overrides for primitive jobs")
    launch = LaunchConfig(algorithm=abi, grid=(1, 1, 1), block=(1, 1, 1),
        execution_variant=request.variant)
    spec = KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
        request.variant, launch=launch, attributes=request.attributes)
    gap = _primitive_elementwise_gap(spec, hardware)
    if gap is not None:
        raise NotImplementedError(gap)
    return spec


def project_dense_operands(hardware, kind, variant, dtype, attributes, source):
    """Identify launch-free dense work shared by graph nodes and single requests."""
    # Plain BF16 operands and a beta-zero FP32 destination have a complete
    # mathematical byte ledger, independent of CANN launch selection.
    if (kind is KernelType.GEMM and variant == "gemm" and dtype == "bf16"
            and hardware.is_specification_projection and hardware.supports_source_contract("bf16_fp32_specification_math")
            and "output_dtype" in attributes and attributes["output_dtype"] == "fp32"
            and {"weight_dtype", "weight_group_size", "has_bias"} <= source.keys()
            and source["weight_dtype"] == "bf16" and source["weight_group_size"] == 0
            and source["has_bias"] is False and "weight_quantization" not in source):
        return {**attributes, "source_projection_scope": "specification_roofline"}
    # A typed store uses the destination width, independent of which
    # arithmetic programs are available for this dtype.
    if (kind is KernelType.VECTOR and variant == "elementwise" and hardware.is_specification_projection
            and dtype in DTYPE_BYTES and attributes == {"operation": "fill", "reads": 0, "writes": 1}
            and type(attributes["reads"]) is int and type(attributes["writes"]) is int
            and "source_constant" in source and "source_input_layout" in source):
        if "source_component" in source and source["source_component"] == "mla_empty_context_lse":
            # vLLM neutralize_empty_context_partials writes selected columns
            # in every head. Only destination bytes enter Operator Roofline.
            if (dtype != "fp32" or source["source_constant"] != "-inf"
                    or source["source_input_layout"] not in ("contiguous", "strided")):
                raise ValueError("empty MLA context requires an FP32 negative-infinity store")
            return {**attributes, "source_component": "mla_empty_context_lse"}
        if (type(source["source_constant"]) in (int, float) and source["source_constant"] == 0
                and source["source_input_layout"] == "contiguous"):
            return {**attributes, "source_component": "contiguous_zero_fill"}
    if dtype not in ("bf16", "fp16") or "mathematical_program" in attributes:
        return None
    if kind is KernelType.VECTOR and variant == "elementwise":
        operation = attributes["operation"]
        scalar = (operation == "unary" and "scalar_value" in source
                  and attributes["reads"] == attributes["writes"] == 1)
        binary = operation in ("add", "mul") and (attributes["reads"], attributes["writes"]) == (2, 1)
        if operation not in ("copy", "cast_bf16_float32") and not (dtype == "bf16" and (scalar or binary)):
            return None
    elif kind is KernelType.VECTOR and variant == "gather":
        if attributes.keys() != {"gather_factor", "index_count", "index_bytes", "scattered", "materialized_output"}:
            return None
    elif kind is KernelType.VECTOR and variant in ("rotary", "rmsnorm", "add_rmsnorm", "silu"):
        if variant == "silu" and "swiglu_limit" in attributes and attributes["swiglu_limit"] is not None:
            return None
    elif kind is not KernelType.KV_CACHE or variant != "paged_kv_cache":
        return None
    result = {**attributes, "mathematical_program": f"dense_{dtype}_source_flops_bytes_v1"}
    if dtype == "bf16" and not hardware.supports_source_contract("h200_partial_source_programs"):
        result["source_projection_scope"] = "specification_roofline"
    return result


def project_gqa_spec(hardware, variant, shape, dtype, attributes):
    """Keep the causal work and real sequence lengths, without a split recipe."""
    ascend = ("mathematical_program" in attributes
              and attributes["mathematical_program"] == "ascend_0_18_full_fia_softmax_v1")
    full_fa3 = (hardware.is_specification_projection and "source_program" in attributes
                and attributes["source_program"] == "vllm_0_30_fa3_gqa_full_decode")
    if full_fa3:
        # The source validates the captured zero tail. The graph owns the allocation.
        shape = fa3_logical_decode_shape(shape, attributes)
    required = ("causal", "kv_layout", "kv_dist", "q_lens", "kv_lens")
    if not set(required).issubset(attributes):
        raise ValueError(f"GQA requires logical attention fields {sorted(set(required) - attributes.keys())}")
    logical = {key: attributes[key] for key in required}
    logical["mathematical_program"] = "ascend_0_18_full_fia_softmax_v1" if ascend else "gqa_softmax_v1"
    # The mathematical ABI forbids K tiling and a fractional efficiency.
    logical["fa_ksteps"] = attributes["fa_ksteps"] if "fa_ksteps" in attributes else None
    logical["fa_eff_mfrac"] = attributes["fa_eff_mfrac"] if "fa_eff_mfrac" in attributes else 1.0
    if ascend:
        logical["ascend_fia_prefill_no_cache"] = attributes["ascend_fia_prefill_no_cache"]
    if not full_fa3 and ("model_input_q_lens" in attributes or "model_input_kv_lens" in attributes):
        domain = ("graph_runtime_mode", "model_input_q_lens", "model_input_kv_lens")
        if not set(domain).issubset(attributes):
            raise ValueError("GQA graph padding requires both model-input lengths and the runtime mode")
        logical.update({key: attributes[key] for key in domain})
    return KernelSpec(KernelType.FLASH_ATTN, hardware.hardware_id, shape, dtype, variant, attributes=logical,
                      execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


def _projected_request(request, hardware):
    if not hardware.is_specification_projection:
        return None
    attrs = request.attributes
    if request.kind is KernelType.FLASH_ATTN and request.variant in ("prefill", "decode"):
        fields = {"causal", "kv_layout", "kv_dist", "q_lens", "kv_lens", "fa_ksteps", "fa_eff_mfrac",
                  "graph_runtime_mode", "model_input_q_lens", "model_input_kv_lens"}
        if attrs.keys() <= fields:
            return project_gqa_spec(hardware, request.variant, request.shape, request.dtype, attrs)
    if "source_storage_profile" in request.deployment:
        # CANN FP16 normalization has an additional FP32 output.
        return None
    projected = project_dense_operands(hardware, request.kind, request.variant, request.dtype,
                                       attrs, request.deployment)
    if projected is None:
        return None
    return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, request.variant,
                      attributes=projected, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


_WHOLE_GRID_OPTIONS = ("multicast_after_wave", "grid_columns", "grid_shape", "ogs_tile", "ogs_consumers")
_STRIDED_GEMM_STRATEGIES = {
    "partitioned_strided": "strided_fp32_reduce",
    "partitioned_lines": "input_line_fp32_reduce",
    "partitioned_operands": "input_line_fp32_reduce",
    "wave_issue": "input_line_fp32_reduce",
    "wgmma_window": "input_line_fp32_reduce",
    "extended_wgmma": "input_line_fp32_reduce",
    "short_axis": "input_line_fp32_reduce",
    "wave_splits": "input_line_fp32_reduce",
    "balanced_wave_splits": "input_line_fp32_reduce",
    "panel_budget": "input_line_fp32_reduce",
    "linear_cluster": "input_line_fp32_reduce",
    "min_grid": "input_line_fp32_reduce",
    "whole_grid": "input_line_fp32_reduce",
    **dict.fromkeys(_WHOLE_GRID_OPTIONS, "input_line_fp32_reduce"),
    "ogs_row": "ogs_row_fp32_reduce",
    "alternating_wgmma": "input_line_fp32_reduce",
    "alternating_grid": "input_line_fp32_reduce",
}
_PACKED_OGS = ("ogs_dense", "ogs_masked", "ogs_auto", "ogs_workspace")
_PACKED_FP32_REDUCERS = {
    **_STRIDED_GEMM_STRATEGIES,
    **dict.fromkeys(_PACKED_OGS, "ogs_row_fp32_reduce"),
    "ogs_waves": "input_line_fp32_reduce",
}
_PACKED_GEMM_SEARCHES = {
    "deepgemm_grid": "deepgemm_grid_candidates",
    "deepgemm_whole_k": "deepgemm_grid_candidates",
    "implementation": "implementation_gemm_candidates",
    "partitioned": "partitioned_gemm_candidates",
    "ogs_waves": "maca_wave64_gemm_candidates",
    **dict.fromkeys(_PACKED_OGS, "ogs_dense_gemm_candidates"),
    **dict.fromkeys(_STRIDED_GEMM_STRATEGIES, "partitioned_gemm_candidates"),
    "ordered_fp16": "ordered_split_k_candidates",
    "mixed_split_fp16": "mixed_split_k_candidates",
    "mixed_split_bf16": "mixed_split_k_candidates",
    "mixed_wave_splits": "mixed_split_k_candidates",
    "mixed_whole_grid": "mixed_split_k_candidates",
    "mixed_min_grid": "mixed_split_k_candidates",
    "paired_split_fp16": "paired_split_k_candidates",
    "direct_store_fp16": "direct_store_gemm_candidates",
    "last_wave_fp16": "last_wave_gemm_candidates",
    "cube_rectangular": "rectangular_gemm_candidates",
    "cube_disjoint": "disjoint_gemm_candidates",
    "cube_factors": "factor_gemm_candidates",
    "cube_multicore": "factor_gemm_candidates",
    "cube_general": "general_gemm_candidates",
    "cube_intensity": "intensity_gemm_candidates",
    "cube_static": "static_gemm_candidates",
    "cube_ffn_grid": "ffn_grid_gemm_candidates",
    "cube_base_region": "base_region_gemm_candidates",
    "cube_batch_tile": "batch_tile_gemm_candidates",
    "cube_shifted_k": "shifted_k_gemm_candidates",
    "cube_fixed_grid": "fixed_grid_gemm_candidates",
    "cube_host": "host_gemm_candidates",
    "cube_set_shape": "set_shape_gemm_candidates",
    "cube_mc2": "mc2_gemm_candidates",
}
PACKED_GEMM_SEARCHES = (*_PACKED_GEMM_SEARCHES, "grouped_rows", "even_swizzle")
_PACKED_GEMM_STRATEGIES = ("resource", *PACKED_GEMM_SEARCHES)


def _packed_gemm_strategy(request, hardware):
    strategy = request.deployment["launch_strategy"]
    if strategy == "even_swizzle":
        if hardware.hardware_id not in ("nvidia_a800", "metax_c500"):
            raise NotImplementedError("unpadded direct swizzles require A800 or C500")
        return "grid_columns"
    if strategy != "grouped_rows":
        return strategy
    if hardware.hardware_id == "nvidia_a800":
        return "mixed_split_" + request.dtype
    if hardware.hardware_id == "metax_c500":
        return "wave_issue"
    raise NotImplementedError("grouped rows require A800 or C500")


def _packed_gemm_available(hardware, rows, n, k):
    available = hardware.resource_by_role("dram").size_bytes - 2 * (rows * (k + n) + n * k)
    if available < 0:
        raise NotImplementedError("packed GEMM operands exceed device memory")
    return available


def packed_gemm_candidates(request: KernelRequest, hardware):
    """Packed row-major A[B*M,K] @ B[N,K].T, beta zero, no bias.

    Selecting ordered_fp16, mixed_split_fp16 or paired_split_fp16 permits rounding each K slice into FP16
    and declares the workspace available zeroed for tile semaphores.
    mixed_split_fp16 and paired_split_fp16 also permit separate planes and a vector reduction.
    mixed_split_bf16 applies the mixed contract to BF16 inputs and output.
    It permits BF16 rounding after each in-place update, requires zeroed tile
    semaphores for that case, and permits BF16 or FP32 independent planes.
    A800 mixed_wave_splits and mixed_whole_grid require the same
    permissions for the request dtype. They propose a split count per
    layout before ranking write paths, using wave efficiency or the
    whole-grid limit over all available counts, respectively.
    A800 mixed_min_grid keeps mixed_whole_grid mainloops and permissions.
    It reduces external planes at their original precision with the
    min_grid geometry, accumulating in FP32 before the final conversion.
    paired_split_fp16 writes accumulator pairs directly from registers.
    direct_store_fp16 converts FP32 accumulator pairs in registers
    after the full K loop, with no workspace or reduction.
    A800 last_wave_fp16 uses the SM80 occupancy heuristic on direct
    stores. With sufficient zeroed semaphore space it also permits
    ordered FP16 rounding between K slices. Zero space forbids splits.
    partitioned_strided keeps GPU partitioned mainloops and uses one
    warp or wave per row segment for a dependent FP32 reduction.
    partitioned_lines uses 32-column FP32 segments. A wave64 works
    on two successive rows, a warp32 on one. partitioned_operands
    also bounds mainloop work by the consumers' shared operand reads.
    C500 wave_issue additionally bounds matrix issue by the maximum
    resident waves and the independent accumulator chains per wave.
    H200 FP16 wgmma_window uses the active math groups and accumulator
    chains of a K64 loop with at most one outstanding group after waiting.
    H200 BF16 extended_wgmma ranks shared reads for a CUTLASS build
    with extended instruction shapes. Issue remains bounded by peak.
    short_axis offers both direct grid orientations and advances the
    shorter tile axis first. Layouts follow A800 partitioned_operands
    or C500 wave_issue. The reduction order is unchanged.
    wave_splits prioritizes one eligible split count per layout using
    the FlashAttention 2.6.3 wave rule. It uses short_axis on A800/C500
    and wgmma_window (FP16) or extended_wgmma (BF16) on H200.
    balanced_wave_splits on A800 and C500 admits every nondominated
    balanced split within the wave limit, including equal longest slices.
    panel_budget caps balanced_wave_splits on direct grids and wave_splits
    on H200 by the Hopper preparation budget for the full K panel grid.
    H200 linear_cluster emits a physical row of CTAs per cluster before
    each distinct original panel_budget launch. The logical tile schedule,
    multicast groups and partial planes are unchanged.
    min_grid uses linear_cluster on H200 and panel_budget on A800 and
    C500. Each split program offers the first complete grid row reaching
    the occupancy target for each block size, plus its previous reduction.
    whole_grid keeps the min_grid programs and proposes one whole
    output grid per slice with at least four K panels on average.
    H200 multicast_after_wave defers whole_grid multicast layouts
    whose unsplit, unpadded output tiles would fit on the device at once.
    grid_columns prefers whole_grid layouts whose column tile matches
    the number of output columns per compute unit at that row tile.
    even_swizzle groups single-slice grid_columns launches on A800 and
    C500. The largest group dividing both axes comes first. All split
    launches retain their original direct grids and reduction programs.
    grid_shape promotes the dense OGS row proposal within the
    grid_columns width matches, leaving all other candidates in order.
    ogs_consumers promotes whole_grid layouts whose threads sharing
    an output tile match the dense OGS consumer count. Producer warps
    and those computing another tile do not share that output.
    C500 ogs_waves uses two wave64s through 16 rows and eight
    above that, retaining the whole_grid alternatives and GEMV.
    ogs_tile promotes the first whole_grid proposal matching all three
    dense 16-bit Triton OGS tile extents, if such a layout is legal.
    ogs_row keeps ogs_tile producers and tries a single warp or wave
    per output row before the other FP32 plane reductions.
    ogs_dense selects the non-persistent Triton single-expert program
    on A800 and H200. Only whole tiles are supported. A split uses
    interleaved panels, separate FP32 planes and a row reduction.
    ogs_masked retains that program on whole tiles. For row or column
    tails it requests a controlled variant with predicated operand loads
    in place of modulo indexing. K panels must still be complete.
    ogs_auto applies the original two-wave persistent TMA decision on
    H200. It uses ogs_masked on direct grids, including A800.
    ogs_workspace constrains the same source before allocation. Require
    space for one descriptor per persistent worker, otherwise select a
    direct grid. Prefer the largest split up to the source proposal that
    fits every FP32 plane. One slice requires no workspace.
    deepgemm_grid applies the grid_columns width to an H200 BF16
    DeepGEMM instantiation. It requires whole merged device K panels.
    deepgemm_whole_k specializes the same template with the largest
    stage count that preserves whole panels inside the original allocation.
    alternating_wgmma extends H200 BF16 wave_splits with larger
    single-group Pingpong tiles outside cooperative MMA coverage.
    alternating_grid includes those layouts in H200 BF16 min_grid,
    preserving the panel budget and both physical cluster layouts.
    grouped_rows keeps the direct grid and groups the output in eight
    tile rows. It uses A800 mixed_split_fp16 or mixed_split_bf16 with
    the corresponding rounding and zeroed semaphore requirements, or
    C500 wave_issue with FP32 planes and its unchanged single-row GEMV.
    On 910B, cube_rectangular uses the small-M partitioned program and
    replaces the large-M region search with persistent rectangles.
    cube_disjoint requires disjoint output ownership for persistent
    rectangles and keeps the deterministic mixed split when eligible.
    cube_factors uses the generic Ascend C factor proposal for small M,
    preserving the mixed split and the larger partitioned programs.
    cube_multicore prioritizes its direct small-matrix column partition
    within that same candidate set, subject to whole K strips.
    cube_general extends this to large M with the generic two-axis
    partition, widened transfer arithmetic and whole worker tiles.
    It preserves single-core split-K priority and small-M dispatch.
    cube_intensity keeps the mixed launches first. It tries the
    unique 24-core intensity winner or direct small-M column split
    with the Ascend C multicore L1 windows ahead of cube_general.
    cube_static preserves that partition and tries the compile-time
    BF16 ND windows when the persistent schedule supports them.
    cube_ffn_grid keeps those tiles and windows and tests the FFN
    device partition projected onto whole persistent worker tiles.
    cube_base_region promotes the MatMulV3 BASE region schedule for
    supported short-K programs ahead of cube_ffn_grid.
    cube_batch_tile tries the BatchMatMulV3 common tile and full-A
    window on small persistent products ahead of cube_base_region.
    It appends FFN grids with equal work per busiest worker when
    enumerating the remaining alternatives.
    cube_shifted_k places each eligible inward-shifted K group
    immediately before the same rectangle with a clipped final group.
    All earlier candidates retain their relative order.
    cube_fixed_grid tests the generic factor tile as a fixed SPLIT_MN
    input. It retains the shifted-K order within each rectangle.
    cube_host tries the public Ascend C small-M host partition with
    whole K panels and original L1 windows before cube_fixed_grid.
    cube_set_shape tries the generic partition forced by MatMulV3's
    SetShape call before cube_host, retaining the same panel constraints.
    cube_mc2 tries the subsequent MC2 local matrix tile before cube_set_shape
    when every active core owns one output tile. No collective is issued.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import require_shape

    if (request.kind is not KernelType.GEMM or request.variant != "gemm"
            or request.attributes or request.execution_shape is not None
            or set(request.shape) != {"b", "m", "n", "k"}
            or set(request.deployment) != {"launch_strategy", "workspace_bytes"}):
        raise ValueError("packed GEMM requires only b/m/n/k, dtype and a workspace_bytes budget")
    workspace = request.deployment["workspace_bytes"]
    if type(workspace) is not int or workspace < 0:
        raise ValueError("workspace_bytes must be a nonnegative integer")
    b, m, n, k = require_shape(request.shape, ("b", "m", "n", "k"))
    if request.dtype not in ("fp16", "bf16") or k % 16:
        raise NotImplementedError("packed GEMM requires 16-bit operands and whole K16 panels")
    available = _packed_gemm_available(hardware, b * m, n, k)
    args = (b * m, n, k, request.dtype, hardware, min(workspace, available))
    strategy = _packed_gemm_strategy(request, hardware)
    launches = _rank_packed_gemm(strategy, hardware, args)
    if request.deployment["launch_strategy"] == "even_swizzle":
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import even_swizzled_launches
        launches = even_swizzled_launches(launches)
    if request.deployment["launch_strategy"] == "grouped_rows":
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.implementation_gemm import grouped_row_launches
        yield from grouped_row_launches(launches)
    elif strategy in ("min_grid", "mixed_min_grid", "alternating_grid", "whole_grid",
                      "ogs_row", "ogs_waves", *_WHOLE_GRID_OPTIONS):
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.resource_gemm import minimum_grid_launches
        yield from minimum_grid_launches(launches, b * m, n, hardware, ogs_row=strategy == "ogs_row",
                                         mixed_planes=strategy == "mixed_min_grid")
    else:
        yield from launches


def _rank_packed_gemm(strategy, hardware, args):
    if strategy == "resource":
        select = source_launch_function(hardware.hardware_id, "select_resource_gemm_launches")
        yield select(*args)
    elif strategy in _PACKED_GEMM_SEARCHES:
        candidates = source_launch_function(hardware.hardware_id, _PACKED_GEMM_SEARCHES[strategy])
        if strategy in _STRIDED_GEMM_STRATEGIES:
            if hardware.hardware_id not in ("nvidia_a800", "nvidia_h200", "metax_c500"):
                raise NotImplementedError("row-strided reduction needs a packed GPU program")
            options = {}
            if strategy == "multicast_after_wave" and hardware.hardware_id != "nvidia_h200":
                raise NotImplementedError("conditional multicast requires H200")
            if strategy == "ogs_row" or strategy in _WHOLE_GRID_OPTIONS:
                options["ogs_tile" if strategy == "ogs_row" else strategy] = True
                strategy = "whole_grid"
            if strategy in ("alternating_wgmma", "alternating_grid"):
                if hardware.hardware_id != "nvidia_h200" or args[3] != "bf16":
                    raise NotImplementedError("alternating WGMMA requires H200 BF16")
                options.update(alternating=True, wave_splits=True)
                strategy = "min_grid" if strategy == "alternating_grid" else "extended_wgmma"
            if strategy in ("linear_cluster", "min_grid", "whole_grid"):
                if hardware.hardware_id == "nvidia_h200":
                    options["linear_cluster"] = True
                elif strategy == "linear_cluster":
                    raise NotImplementedError("linear clusters require H200")
                if strategy != "whole_grid":
                    strategy = "panel_budget"
            if strategy in ("wave_splits", "balanced_wave_splits", "panel_budget", "whole_grid"):
                if strategy == "whole_grid":
                    options["whole_grid"] = True
                else:
                    options.update(wave_splits=True, panel_budget=strategy == "panel_budget")
                if hardware.hardware_id == "nvidia_h200":
                    if strategy == "balanced_wave_splits":
                        raise NotImplementedError("balanced wave splits require a direct A800 or C500 grid")
                    strategy = "wgmma_window" if args[3] == "fp16" else "extended_wgmma"
                else:
                    options["distinct_lengths"] = strategy in ("wave_splits", "whole_grid")
                    strategy = "short_axis"
            if strategy == "short_axis":
                if hardware.hardware_id not in ("nvidia_a800", "metax_c500"):
                    raise NotImplementedError("short axis requires A800 or C500")
                options["short_axis"] = True
                if hardware.hardware_id == "metax_c500":
                    options["wave_issue"] = True
            elif strategy == "wave_issue":
                if hardware.hardware_id != "metax_c500":
                    raise NotImplementedError("wave issue requires MetaX C500")
                options["wave_issue"] = True
            elif strategy in ("wgmma_window", "extended_wgmma"):
                if hardware.hardware_id != "nvidia_h200":
                    raise NotImplementedError(f"{strategy} requires NVIDIA H200")
                options[strategy] = True
            yield from candidates(*args, strided_reduction=True,
                                  input_line=_STRIDED_GEMM_STRATEGIES[strategy] == "input_line_fp32_reduce",
                                  operand_bound=strategy in ("partitioned_operands", "wave_issue", "wgmma_window",
                                                             "extended_wgmma", "short_axis"),
                                  **options)
        elif strategy in _PACKED_OGS:
            yield from candidates(*args, masked=strategy != "ogs_dense", auto=strategy in ("ogs_auto", "ogs_workspace"),
                                  constrain_workspace=strategy == "ogs_workspace")
        elif strategy == "deepgemm_whole_k":
            yield from candidates(*args, whole_k=True)
        elif strategy in ("mixed_wave_splits", "mixed_whole_grid", "mixed_min_grid"):
            yield from candidates(*args, bf16=args[3] == "bf16", wave_splits=strategy == "mixed_wave_splits",
                                  whole_grid=strategy != "mixed_wave_splits")
        elif strategy == "mixed_split_bf16":
            yield from candidates(*args, bf16=True)
        elif strategy == "cube_multicore":
            yield from candidates(*args, multicore=True)
        else:
            yield from candidates(*args)
    else:
        raise ValueError("unknown packed GEMM strategy")


def _packed_gemm_specs(request, hardware):
    main, *aux = next(packed_gemm_candidates(request, hardware))
    spec = KernelSpec(KernelType.GEMM, hardware.hardware_id, request.shape, request.dtype,
                      main.execution_variant, main)
    attributes = {}
    strategy = _packed_gemm_strategy(request, hardware)
    if (main.algorithm in SM80_PARALLEL_GEMM
            or strategy in _PACKED_FP32_REDUCERS and main.tiling.split_k > 1):
        if strategy == "mixed_min_grid":
            width = main.parameters["split_k_partial_bytes_per_element"]
            expected = {2: "sm80_strided_output_reduce", 4: "input_line_fp32_reduce"}[width]
        elif main.algorithm in SM80_PARALLEL_GEMM:
            expected = "sm80_vector_split_k_reduce"
        else:
            expected = _PACKED_FP32_REDUCERS[strategy]
        if (len(aux) != 1 or aux[0].algorithm != expected
                or aux[0].parameters["split_k_partial_bytes_per_element"]
                != main.parameters["split_k_partial_bytes_per_element"]):
            raise ValueError("split-K requires one matching reduction and partial width")
        attributes["source_gemm_shape"] = request.shape
    if not aux:
        return (spec,)
    reducer, = aux
    return spec, KernelSpec(KernelType.VECTOR, hardware.hardware_id,
        {"element_count": request.shape["b"] * request.shape["m"] * request.shape["n"]},
        request.dtype, reducer.execution_variant, reducer, attributes=dict(attributes, split_k=main.tiling.split_k))


def resolve_kernel(request: KernelRequest, hardware, *, location=None) -> KernelSelection:
    """Select the ordered launches and dependencies from workload and hardware alone."""
    if not isinstance(request, KernelRequest):
        raise TypeError("resolve_kernel requires KernelRequest")
    if request.transfer is not None:
        spec = request.transfer_spec(hardware.hardware_id)
        return KernelSelection((identify_kernel(spec),), ((),))
    if request.variant not in kernel_variants(request.kind):
        raise Unsupported(request.kind, request.variant, hardware.hardware_id, None,
            "unknown_variant", "the backend has no declaration for this semantic variant",
            dtype=request.dtype, shape=request.shape, location=location, deployment=request.deployment)
    try:
        if (request.kind is KernelType.GEMM and "launch_strategy" in request.deployment
                and request.deployment["launch_strategy"] in _PACKED_GEMM_STRATEGIES):
            specs = _packed_gemm_specs(request, hardware)
        elif (projected := _projected_request(request, hardware)) is not None:
            specs = (projected,)
        elif _primitive_operation(hardware.primitive_execution_abi, request.kind, request.variant):
            specs = (select_kernel_spec(request, hardware),)
        elif request.kind is KernelType.EAGER_ATTN:
            specs = select_eager_attention_specs(request, hardware)
        elif request.kind is KernelType.FLASH_ATTN and "fa3_gqa_page_size" in request.deployment:
            specs = select_fa3_gqa_specs(request, hardware)
        elif request.kind is KernelType.FLASH_ATTN and "fa3_mla_scheduler_metadata_precomputed" in request.deployment:
            specs = select_fa3_mla_specs(request, hardware)
        elif (request.kind is KernelType.FLASH_ATTN and request.variant in ("prefill", "decode")
                and not _declares_mathematical_source(request.kind, request.variant, request.attributes)):
            specs = select_flash_attention_specs(request, hardware)
        elif (request.kind is KernelType.FLASH_ATTN and request.variant in ("mla_prefill", "mla_decode", "mla_absorbed_prefill")
                and {"full_cuda_graphs", "max_cudagraph_capture_size"}.issubset(request.attributes)
                and not _declares_mathematical_source(request.kind, request.variant, request.attributes)):
            specs = select_mla_attention_specs(request, hardware)
        elif _is_c128_finish(request):
            specs = select_c128_finish_specs(request, hardware)
        elif _is_mxfp8_weight_request(request):
            specs = select_mxfp8_gemm_specs(request, hardware)
        elif (request.kind is KernelType.VECTOR and request.variant in _MHC_REQUESTS
                and not _declares_mathematical_source(request.kind, request.variant, request.attributes)):
            specs = select_mhc_specs(request, hardware)
        elif (request.kind is KernelType.SPARSE_ATTN_INDEXER and request.variant in _V4_INDEXER_VARIANTS
                and "topk_clear_rows" in request.deployment):
            specs = select_v41_scored_indexer_specs(request, hardware,
                clear_rows=request.deployment["topk_clear_rows"])
        elif _is_kda(request):
            specs = select_kda_specs(request, hardware)
        elif _is_torch213_helper_request(request):
            specs = select_torch213_helper_specs(request, hardware)
        elif (request.kind is KernelType.FUSED_MOE and request.variant == "routed_experts"
                and "mathematical_program" not in request.attributes
                and ("routed_weight_dtype" not in request.attributes
                     or request.attributes["routed_weight_dtype"] in ("bf16", "fp8"))):
            specs = select_fused_moe_specs(request, hardware)
        else:
            spec = select_kernel_spec(request, hardware)
            specs = (spec,)
            if spec.kind is KernelType.GEMM:
                execution_shape = request.shape if request.execution_shape is None else request.execution_shape
                specs = expand_gemm_launches(spec, execution_shape, request.variant,
                                            request.deployment, spec.hardware_id, hardware)
    except NotImplementedError as exc:
        raise Unsupported(request.kind, request.variant, hardware.hardware_id,
            None, "selection_unavailable", str(exc), dtype=request.dtype, shape=request.shape,
            location=location, deployment=request.deployment) from exc
    return KernelSelection(tuple(identify_kernel(spec, hardware) for spec in specs),
        tuple(() if index == 0 else (index - 1,) for index in range(len(specs))))


def require_binding(selected: ResolvedKernel, hardware: HWSpec, method: str, *, location=None,
                    deployment=None) -> CostModelBinding:
    binding = _select_cost_model_binding(selected, hardware, method, location=location, deployment=deployment)
    launches = selected.source_launches or selected_source_launches(selected.spec, hardware)
    for _, failure in _source_plan_failures(selected.spec, hardware, binding, method, location, deployment, launches):
        raise failure
    return binding


_CANN_VECTOR_PROGRAMS = {
    "cann_aiv_broadcast_one_dim": ("VectorPredictor", "cann_elementwise"),
    "cann_aiv_rotary": ("VectorPredictor", "cann_rotary"),
    "cann_rmsnorm": ("VectorPredictor", "cann_norm"),
    "cann_add_rmsnorm": ("VectorPredictor", "cann_norm"),
    "cann_aiv_swiglu": ("VectorPredictor", "cann_swiglu"),
    "cann_reshape_and_cache": ("KVCacheUpdatePredictor", "cann_cache"),
}


_VECTOR_WORKER_PROGRAMS = {
    BlockStageProgram: "block_stage_pipeline",
    VectorCoreStageProgram: "vector_core_stages",
    StripedCopyProgram: "striped_load_convert_store",
    IndexedRowsProgram: "indexed_row_copy",
}


def _gpu_submission_gap(spec, hardware, *, launch=None):
    """Check the launch floor even when matrix work hides it under a maximum."""
    from astermind.engine.compute.uni3sim.src.kernel.formula import small_kernel_span_profile
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import graph_replayed_launch

    if hardware.launch_latency_model is None:
        return "GPU launch requires scheduling.launch_latency_model"
    if spec.hardware_id == "metax_c500":
        return None
    if spec.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20"):
        raise ValueError(f"unknown GPU submission hardware {spec.hardware_id!r}")
    # The differential dispatch measurement is relative to one CTA.
    grid_size = (spec.launch if launch is None else launch).grid_size
    if grid_size > 1 and hardware.cta_dispatch_cost is None:
        return "GPU launch requires scheduling.cta_dispatch_cost"
    replayed = graph_replayed_launch(spec)
    # The standalone SM80 probe starts at 48 CTAs. The single-CTA
    # routing scan is outside that floor's domain (see small_kernel_span_from_table_s).
    if (not replayed and spec.hardware_id == "nvidia_a800" and grid_size == 1
            and spec.variant in ("moe_align", "moe_align_small_batch")):
        return None
    profile, _, field = small_kernel_span_profile(hardware, replayed)
    if profile is None:
        return f"GPU launch requires scheduling.{field}"
    return None


def _sm90_composite_binding(spec, hardware, compute, detailed, location, deployment):
    """Keep one ordered Marlin or KDA recipe across the three pricing models."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap

    marlin = spec.kind is KernelType.FUSED_MOE
    name = "Marlin" if marlin else "KDA"
    if compute == "two_step":
        launches = selected_source_launches(spec, hardware)
        gap = _gpu_submission_gap(spec, hardware, launch=max(
            (launch for _, launch in launches), key=lambda launch: launch.grid_size))
        if gap is None and hardware.dram_latency_ns is None:
            gap = f"{name} requires memory_subsystem.dram_latency_ns"
        if (gap is None and marlin and spec.attributes["expert_parallel_size"] == 1
                and any(role in ("routing_count_fill", "moe_align") for role, _ in launches)
                and hardware.moe_align_fill_bytes_per_s is None):
            gap = "Marlin alignment requires scheduling.moe_align_fill_bytes_per_s"
        if gap is None and marlin and hardware.l2_latency_ns is None:
            from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import marlin_requires_lock_latency
            if spec.attributes["expert_parallel_size"] > 1:
                gap = "Marlin mapped routing requires memory_subsystem.l2_latency_ns"
            elif marlin_requires_lock_latency(spec, launches):
                gap = "Marlin split-column handoff requires memory_subsystem.l2_latency_ns"
        if gap is None:
            return detailed
    else:
        gap = directional_l2_gap(hardware, name)
        if gap is None:
            if compute == "operator_roofline":
                return _PHYSICAL_STAGE_ROOFLINE[spec.kind]
            if marlin:
                return CostModelBinding("FusedMoEPredictor.marlin_peak", "marlin_peak",
                    "Marlin CTA work, padded matrix panels, scratch and mandatory transfers")
            return CostModelBinding("VectorPredictor.kda_composite_peak", "kda_composite_peak",
                "KDA source CTA programs, typed dots and mandatory transfers")
    raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
        "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
        location=location, deployment=deployment)


def _gpu_memory_timing_gap(spec, hardware):
    """Submission and the memory hierarchy used even by a single control access."""
    gap = _gpu_submission_gap(spec, hardware)
    if gap is not None:
        return gap
    if hardware.l2_latency_ns is None:
        return f"{spec.variant} requires memory_subsystem.l2_latency_ns"
    if hardware.dram_latency_ns is None:
        return f"{spec.variant} requires memory_subsystem.dram_latency_ns"
    if spec.variant == "gather" and spec.launch.algorithm == "pytorch_2_13_sm90_int32_vector_index":
        if hardware.l2_conflict_efficiency_moe is None:
            return "scalar indexing requires l2_conflict_efficiency_moe"
    elif hardware.dram_protocol_efficiency_l1cached is None:
        return f"{spec.variant} requires dram_protocol_efficiency_l1cached"
    return None


def _stream_memset_gap(hardware, method, size):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap

    if method == "operator_roofline":
        return directional_l2_gap(hardware, "Stream memset", reads=False, writes=size > 0)
    if hardware.dram_write_capacity_per_clk is None:
        return "Stream memset requires memory_subsystem.dram_write_capacity_per_clk"
    return None


def _torch213_streaming_timing_gap(spec, hardware):
    """Two-step iterator, indexed-row and reduction programs stream both directions."""
    gap = _gpu_memory_timing_gap(spec, hardware)
    if gap is not None:
        return gap
    if hardware.dram_arbitration_mode != "shared_common_capacity":
        if hardware.dram_read_capacity_per_clk is None:
            return f"{spec.variant} requires memory_subsystem.dram_read_capacity_per_clk"
        if hardware.dram_write_capacity_per_clk is None:
            return f"{spec.variant} requires memory_subsystem.dram_write_capacity_per_clk"
    return None


def _torch213_transfer_binding(spec, implementation, hardware, compute, location, deployment):
    """The caller has already checked the selected program's stripe coverage."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap

    identity = implementation.identity
    indexed_rows = (implementation.two_step is not None
                    and implementation.two_step.applies is _has_torch213_indexed_rows
                    and "source_dummy_run" not in spec.attributes)
    scalar_index = identity == "pytorch_2_13_sm90_int32_vector_index" and spec.hardware_id == "nvidia_h200"
    fill = identity == "pytorch_2_13_sm90_fill" and spec.dtype == "bf16"
    cast = (identity in ("pytorch_2_13_sm90_logits_to_fp32", "pytorch_2_13_sm90_int64_to_int32")
            or identity == "pytorch_2_13_sm90_int32_to_int64"
            and spec.variant in ("elementwise", "vllm_embedding_id_widen"))
    # DeepGEMM scale alignment shares the FP32 launch but has a separate
    # sector program for the padded output and partial rows.
    strided_copy = (identity == f"pytorch_2_13_sm90_strided_copy_{spec.dtype}"
                    and (spec.variant == "vllm_logits_gather_reorder" or "torch213_copy_views" in spec.attributes))
    streaming = indexed_rows or cast or strided_copy
    if not (streaming or scalar_index or fill):
        return None
    if compute == "two_step":
        gap = (_torch213_streaming_timing_gap(spec, hardware) if streaming
               else _gpu_memory_timing_gap(spec, hardware))
    elif compute == "operator_roofline" and (
            scalar_index or hardware.is_specification_projection or spec.variant == "vllm_mtp_eager"
            or spec.variant == "vllm_logits_fp32_cast"
            and spec.attributes["sampling_source"] == "vllm_0_30_symbolic_mtp_eager"):
        # Scalar indexing and MTP use logical payloads. Indexed rows keep
        # their actual distinct source rows and cache-residency scope.
        gap = None
    else:
        gap = directional_l2_gap(hardware, "Torch2.13 transfer", reads=not fill)
    if gap is not None:
        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
            implementation=identity, location=location, deployment=deployment)
    if compute == "impl_aware_roofline":
        return CostModelBinding("VectorPredictor.torch213_transfer_peak", "torch213_transfer_peak",
            "Selected SM90 iterator sectors or indexed operands before service timing")
    if compute == "operator_roofline" and scalar_index:
        return CostModelBinding("VectorPredictor.torch213_index_roofline", "torch213_index_roofline",
            "One INT32 input, INT64 index and INT32 output per value")
    return None


def _torch213_argmax_gap(spec, hardware, compute):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap

    # The zero command precedes the reduction. Report its write port
    # first, even when the later FP32 ticket also lacks a read port.
    size = int(spec.launch.parameters["source_global_semaphore_allocation_bytes"])
    if size and compute != "operator_roofline":
        gap = _stream_memset_gap(hardware, _transfer_method(compute), size)
        if gap is not None:
            return gap
    if compute == "two_step":
        return _torch213_streaming_timing_gap(spec, hardware)
    if compute == "operator_roofline":
        # The MTP projection counts the logical payload, without L2 residency.
        if spec.variant == "vllm_plain_greedy_sample" and not hardware.is_specification_projection:
            return directional_l2_gap(hardware, "Argmax")
        return None
    # The mapped scan streams every logit. Split FP32 also publishes a
    # partial and takes a ticket. BF16 only adds the counter initialization.
    if size and spec.dtype == "fp32":
        gap = directional_l2_gap(hardware, "Argmax", writes=False)
        if gap is not None:
            return gap
    if not hardware.has_rated_dram_bandwidth:
        return "Argmax requires memory_subsystem.roofline_dram_peak_bytes_per_s"
    return None


def _validate_expert_matrix_parameters(selected, hardware, compute, location, deployment):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import (
        expert_matrix_parameter_gap, expert_matrix_requires_rated_dram)

    spec, implementation = selected.spec, selected.implementation
    gap = _gpu_memory_timing_gap(spec, hardware) if compute == "two_step" else None
    if gap is None:
        gap = expert_matrix_parameter_gap(spec, hardware, compute)
    if (gap is None and compute == "impl_aware_roofline"
            and expert_matrix_requires_rated_dram(spec, hardware)):
        gap = ("Expert matrix peak pricing requires "
               "memory_subsystem.roofline_dram_peak_bytes_per_s")
    if gap is not None:
        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
            implementation=None if implementation is None else implementation.identity,
            location=location, deployment=deployment)


def _moe_block_parameter_gap(spec, hardware, compute):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap

    if compute == "two_step":
        return _gpu_memory_timing_gap(spec, hardware)
    if compute == "impl_aware_roofline":
        if spec.hardware_id in ("nvidia_a800", "nvidia_h200", "nvidia_h20"):
            writes = True
            if spec.variant == "moe_count_and_sort" and "source_moe_implementation" in spec.attributes:
                from astermind.engine.compute.uni3sim.src.kernel.memory_moe_alignment import prepared_alignment_layouts

                _, outputs = prepared_alignment_layouts(spec)
                writes = bool(outputs)
            return directional_l2_gap(hardware, "expert block program", reads=spec.variant != "moe_fill",
                                      writes=writes)
        return None
    if compute == "operator_roofline":
        return None
    raise ValueError(f"unknown expert block program method {compute!r}")


def _vector_worker_binding(spec, hardware, compute, implementation, location, deployment):
    """Bind the selected worker program independently of its producer or hardware name."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (
        has_cann_route_peak_program, has_moe_block_program, selected_vector_program, tensor_iterator_copy_program,
        vector_program_failure)

    method = implementation_method(compute)
    copy_program = (tensor_iterator_copy_program(spec) if implementation is not None
                    and implementation.identity == "sm80_fa2_tensoriterator_copy" else None)
    peak_copy = copy_program is not None and compute != "two_step"
    if (copy_program is not None and compute == "two_step" and "input_materialization" not in spec.attributes
            and hardware.tensor_iterator_copy_task_latency_model is None):
        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
            "hardware_parameter_missing", "FA2 copy requires scheduling.tensor_iterator_copy_task_latency_model",
            dtype=spec.dtype, shape=spec.shape, implementation=implementation.identity,
            location=location, deployment=prediction_conditions(spec) if deployment is None else deployment)
    program = copy_program if peak_copy else selected_vector_program(spec, hardware)
    if type(program) not in _VECTOR_WORKER_PROGRAMS:
        return None
    mechanism = _VECTOR_WORKER_PROGRAMS[type(program)]
    sm90_topk = spec.variant == "moe_topk" and spec.launch.algorithm == "vllm_0_30_sm90_source_moe_topk"
    if sm90_topk:
        from astermind.engine.compute.uni3sim.src.kernel.memory_moe_routing import matches_sm90_bf16_topk_program

        if not matches_sm90_bf16_topk_program(spec):
            raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, compute,
                "model_condition", "SM90 BF16 top-k requires its physical row classes and selected-weight stages",
                dtype=spec.dtype, shape=spec.shape, implementation=mechanism, location=location, deployment=deployment)
    if (spec.variant == "moe_init_routing" and spec.launch.algorithm == "aclnn_moe_init_routing"
            and not spec.has_legacy_init_worker_launch(hardware)):
        raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, method,
            "model_condition", "legacy InitRouting requires the selected BF16 six-operand worker program",
            gap_kind="outside_source_domain", dtype=spec.dtype, shape=spec.shape,
            implementation=mechanism if implementation is None else implementation.identity,
            location=location, deployment=prediction_conditions(spec) if deployment is None else deployment)
    issued_qkv = (compute == "impl_aware_roofline" and isinstance(program, VectorCoreStageProgram)
                  and spec.launch.algorithm == "vllm_ascend_split_qkv_rmsnorm_rope")
    issued_route = compute == "impl_aware_roofline" and has_cann_route_peak_program(spec, program)
    moe_block = ((sm90_topk or spec.hardware_id in ("nvidia_a800", "nvidia_h200", "metax_c500"))
                 and has_moe_block_program(spec, program))
    if moe_block and spec.variant == "moe_topk" and compute == "impl_aware_roofline":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import gating_peak_program
        program = gating_peak_program(spec, program)
    if method == "two_step" or isinstance(program, (StripedCopyProgram, IndexedRowsProgram, BlockStageProgram)):
        failure = vector_program_failure(spec, hardware, program,
            execution=method == "two_step" and not (issued_qkv or issued_route or peak_copy
                or (sm90_topk and compute == "impl_aware_roofline")))
        if failure is not None:
            gap_kind, condition = failure
            raise Unsupported(spec.kind, spec.variant, spec.hardware_id, method,
                "model_condition", condition, gap_kind=gap_kind, dtype=spec.dtype, shape=spec.shape,
                implementation=mechanism if implementation is None else implementation.identity,
                location=location, deployment=prediction_conditions(spec) if deployment is None else deployment)
    if moe_block:
        gap = _moe_block_parameter_gap(spec, hardware, compute)
        if gap is not None:
            raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                implementation=mechanism if implementation is None else implementation.identity,
                location=location, deployment=prediction_conditions(spec) if deployment is None else deployment)
        if compute == "impl_aware_roofline":
            if spec.variant == "moe_topk":
                return CostModelBinding("VectorPredictor.gpu_auxiliary_peak", "gpu_auxiliary_peak",
                    "Subgroup selection comparisons and live row transfers", mechanism=mechanism)
            return CostModelBinding("VectorPredictor.moe_block_peak", "moe_block_peak",
                "Issued expert block work and directional traffic before dispatch", mechanism=mechanism)
    if peak_copy:
        entrypoint = ("tensor_iterator_copy_peak" if compute == "impl_aware_roofline"
                      else "tensor_iterator_copy_roofline")
        return CostModelBinding(f"VectorPredictor.{entrypoint}", entrypoint,
            "One source read and destination store per TensorIterator value", mechanism=mechanism)
    if issued_qkv:
        return CostModelBinding("VectorPredictor.fused_qkv_peak", "fused_qkv_peak",
            "Full Q/K arithmetic tiles and masked QKV transfers", mechanism=mechanism)
    if issued_route:
        return CostModelBinding("VectorPredictor.cann_route_peak", "cann_route_peak",
            "Routing row work and directional transfers between grid barriers", mechanism=mechanism)
    return CostModelBinding(f"VectorPredictor.{method}", method,
        "Source-defined lane traversal and typed operand widths", mechanism=mechanism)


def _matrix_program_binding(spec, hardware, method):
    """Select a matrix mechanism from the validated operand and work layout."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import has_gpu_nonsplit_gemm_source
    from astermind.engine.compute.uni3sim.src.kernel.memory_gpu_split_gemm import has_gpu_split_gemm_source

    if has_gpu_nonsplit_gemm_source(spec, hardware):
        mechanism = "gpu_tiled_matrix_product"
    elif has_gpu_split_gemm_source(spec, hardware):
        mechanism = "gpu_split_k_matrix_product"
    elif (hardware.kernel_memory_model == "npu_tile" and spec.dtype == "bf16"
            and spec.variant in ("gemm", "gemv") and spec.attributes["output_dtype"] in (None, "bf16")
            and _has_cann_matrix_program(spec, hardware)):
        mechanism = spec.launch.source_program.program_kind
    else:
        return None
    return CostModelBinding(f"GEMMPredictor.{method}", method,
        "Selected matrix tiles, partition and operand interface", mechanism=mechanism)


def _shared_program_binding(spec, hardware, compute):
    """Recognize a reusable execution ABI independently of the provider's identity row."""
    method = implementation_method(compute)
    if spec.launch is None:
        return None
    if spec.kind is KernelType.GEMM:
        return _matrix_program_binding(spec, hardware, method)
    if (spec.kind is KernelType.KV_CACHE and spec.variant == "paged_kv_cache"
            and spec.launch.algorithm == "vllm_nhd_bf16_row_cache_copy"
            and _has_paged_cache_copy_schedule(spec, hardware)):
        predictor, mechanism = "KVCacheUpdatePredictor", "indexed_nhd_row_copy"
    elif (spec.kind is KernelType.FLASH_ATTN
            and isinstance(spec.launch.source_program, FiaCrossDomainLaunchProgram)
            and _has_cann_attention_schedule(spec, hardware)):
        predictor, mechanism = "FlashAttentionPredictor", spec.launch.source_program.program_kind
    elif spec.kind is KernelType.FUSED_MOE and spec.variant in ("w1", "w2"):
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_native_grouped_moe_controls, has_prepared_bf16_projection
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_naive import has_h200_bf16_controls, h200_bf16_naive
        if has_prepared_bf16_projection(spec):
            # An unbound Two-Step launch must retain its provider's rejection.
            if compute == "two_step" and not _has_prepared_bf16_expert_progress(spec, hardware):
                return None
            mechanism = "grouped_routed_matrix"
        elif has_h200_bf16_controls(spec):
            needs_schedule = compute == "two_step" or (
                compute == "impl_aware_roofline" and spec.attributes["expert_parallel_size"] != 1)
            if needs_schedule and not _has_h200_observed_grouped_moe_schedule(spec, hardware):
                return None
            mechanism = "tokenwise_routed_matrix" if h200_bf16_naive(spec) else "grouped_routed_matrix"
        elif has_native_grouped_moe_controls(spec, hardware):
            mechanism = "grouped_routed_matrix"
        else:
            return None
        predictor = "FusedMoEPredictor"
    else:
        return None
    return CostModelBinding(f"{predictor}.{method}", method, "Source-selected physical execution program",
        mechanism=mechanism)


def _aggregate_profile_gap(spec, hardware, method):
    if method != "operator_roofline":
        return "The aggregate hardware profile supports operator_roofline only; native execution services are unknown"
    if spec.execution_support == "unsupported" and spec.launch is None:
        if hardware.is_specification_projection and spec.source_launches is not None:
            return "the mathematical projection cannot price an observed native stage plan"
        return None
    transfer = spec.transfer
    if hardware.is_specification_projection and spec.kind in (KernelType.MEMCPY, KernelType.KV_OFFLOAD):
        # Binding checks endpoint and shared capacities before pricing.
        if transfer.algorithm == "dma" and transfer.link in ("pcie", "nvlink_c2c"):
            return None
        if (spec.kind is KernelType.MEMCPY
                and transfer.algorithm in ("dma", "stream_copy", "d2d_dram_payload_bound")
                and transfer.link == "dram" and transfer.direction == "d2d"):
            return None
    if spec.kind is KernelType.COMMUNICATION and (
            transfer.port_bandwidth_bytes_s is not None or transfer.communication == "protobridge_surrogate"):
        # The run binds its transport independently of the compute projection.
        # The profile or physical rate is validated by the transfer binding.
        return None
    if hardware.is_specification_projection and (hardware.kernel_memory_model != "roofline"
            or hardware.parameter_source == "static_component_tree"):
        if spec.kind is KernelType.COMMUNICATION:
            # A deployment can request a dedicated communication model even
            # when computation uses the specification projection. Its profile
            # and vendor selection are validated at the transfer boundary.
            if transfer.backend == "protobridge_surrogate":
                return None
            from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import is_specification_transfer
            if is_specification_transfer(transfer):
                return None
        return "the specification projection requires unbound mathematical work or a declared bandwidth-only transfer"
    if (spec.kind is KernelType.COMMUNICATION and transfer.backend == "communication_roofline"
            and transfer.implementation is None and "scale_up_link" in hardware.interconnect
            and transfer.link == hardware.interconnect["scale_up_link"]):
        return None
    if spec.kind is KernelType.MEMCPY and transfer.algorithm in ("fpga_staging", "fpga_engram_hbm_read"):
        return None
    if (spec.kind is KernelType.COMMUNICATION and transfer.backend == "communication_roofline"
            and (transfer.link == "roce" or transfer.link in ("pcie", "fpga-intra-card")
                 and transfer.traffic_matrix_bytes)):
        return None
    return "aggregate operator_roofline profile requires mathematical work without a native launch claim"


def _transfer_parameter_gap(spec, hardware, method):
    transfer = spec.transfer
    if transfer.communication is not None:
        # Explicit communication prices never consume compute-method DMA or
        # vendor launch service. ProtoBridge supplies its own protocol costs.
        method = "operator_roofline"
        if transfer.communication == "protobridge_surrogate" and transfer.link == "pcie":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.protobridge.adapter import protobridge_pcie_geometry
            protobridge_pcie_geometry(hardware)
    if spec.kind is KernelType.KV_OFFLOAD and transfer.link == "nvlink_c2c":
        hardware.c2c_bandwidth_bytes_s(transfer)
        return None
    if method == "operator_roofline" and not transfer.bytes and spec.kind in (KernelType.KV_OFFLOAD, KernelType.MEMCPY):
        return None
    if spec.kind is KernelType.KV_OFFLOAD:
        keys = [f"{transfer.link}_bw_bytes_s"]
        if method == "two_step":
            keys.append(f"{transfer.link}_latency_ns")
    elif spec.kind is KernelType.COMMUNICATION and transfer.backend == "communication_roofline":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import validate_analytical_collective

        validate_analytical_collective(transfer, hardware, include_backend_service=method == "two_step")
        if transfer.port_bandwidth_bytes_s is not None:
            return None
        try:
            hardware.analytical_link_bandwidth_bytes_s(transfer.link)
        except (NotImplementedError, KeyError) as exc:
            return str(exc)
        if method == "two_step" and transfer.traffic_matrix_bytes and transfer.link != "fpga-intra-card":
            keys = ["roce_collective_startup_ns"]
        elif transfer.destination_hardware_id is not None:
            keys = ["pcie_bw_bytes_s"]
        else:
            return None
    elif spec.kind is KernelType.MEMCPY and transfer.algorithm not in ("fpga_staging", "fpga_engram_hbm_read"):
        if transfer.algorithm == "stream_memset":
            return _stream_memset_gap(hardware, method, transfer.bytes)
        if transfer.algorithm == "d2d_dram_payload_bound":
            return None
        if transfer.algorithm == "aclrt_sdma_d2d":
            try:
                hardware.aclrt_sdma_d2d_parameters(transfer.bytes)
            except NotImplementedError as exc:
                return str(exc)
            return None
        if method == "two_step" and transfer.algorithm.startswith("stream_copy"):
            from astermind.engine.compute.uni3sim.src.kernel.predictors.memcpy import stream_copy_key
            try:
                hardware.validate_stream_memcpy(stream_copy_key(transfer), transfer.bytes,
                    bulk=transfer.algorithm == "stream_copy_bulk_d2d")
            except (NotImplementedError, KeyError) as exc:
                return str(exc)
            return None
        if transfer.link == "dram":
            if (method == "operator_roofline" and hardware.hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and hardware.kernel_memory_model == "gpu_mshr" and not hardware.is_specification_projection):
                from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap
                return directional_l2_gap(hardware, "D2D copy")
            if method == "two_step" and hardware.memory_subsystem["memcpy_dtod_floor_ns"] is None:
                return "MEMCPY requires memory_subsystem.memcpy_dtod_floor_ns"
            return None
        keys = ["pcie_bw_bytes_s"]
        if method == "two_step":
            keys.append("pcie_latency_ns")
    else:
        return None
    missing = [key for key in keys if key not in hardware.interconnect or hardware.interconnect[key] is None]
    if missing:
        return f"{spec.kind.value} requires " + ", ".join(f"interconnect.{key}" for key in missing)
    return None


def _select_cost_model_binding(selected: ResolvedKernel, hardware: HWSpec, compute: str, *, location,
                          deployment) -> CostModelBinding:
    method = implementation_method(compute)
    if method not in ("two_step", "operator_roofline"):
        raise ValueError(f"unknown compute model {method!r}")
    spec, implementation = selected.spec, selected.implementation
    if spec.launch is not None and spec.launch.algorithm == SM90_DEEPGEMM_BF16:
        candidates = source_launch_function(hardware.hardware_id, "deepgemm_grid_candidates")
        shape = spec.shape
        expected, = next(candidates(shape["b"] * shape["m"], shape["n"], shape["k"], spec.dtype, hardware, 0,
                                    whole_k=True))
        if spec.launch != expected:
            raise ValueError("DeepGEMM grid differs from the device program")
    if spec.launch is not None and spec.launch.algorithm in MACA_PARTITIONED_GEMM:
        validate = source_launch_function(hardware.hardware_id, "validate_maca_wave_launch")
        validate(spec.shape, spec.launch, hardware=hardware)
    if spec.launch is not None and spec.launch.algorithm in DENSE_OGS_GEMM:
        rows = spec.shape["b"] * spec.shape["m"]
        n, k = spec.shape["n"], spec.shape["k"]
        available = _packed_gemm_available(hardware, rows, n, k)
        if deployment is not None:
            # Reproduce the exact request, including its workspace limit.
            strategy = deployment["launch_strategy"]
            if strategy not in _PACKED_OGS:
                raise ValueError("dense OGS requires an OGS launch strategy")
            budget = min(available, deployment["workspace_bytes"])
        else:
            # A concrete direct-grid call can specify a constrained split.
            # Reconstruct it at its minimum allocation, still enforcing the
            # device's unconstrained upper bound and the physical grid.
            from astermind.engine.compute.uni3sim.src.kernel.memory_gpu_split_gemm import split_k_workspace_bytes
            strategy = "ogs_workspace"
            budget = (available if spec.launch.algorithm == PERSISTENT_OGS_GEMM
                      else min(available, split_k_workspace_bytes(spec)))
        proposals = _rank_packed_gemm(strategy, hardware, (rows, n, k, spec.dtype, hardware, budget))
        expected, *_ = next(proposals)
        if spec.launch != expected:
            raise ValueError("dense OGS launch disagrees with device grid, split count or operand slots")
    if spec.kind is KernelType.VECTOR and spec.variant in ("gather", "vocab_parallel_embedding"):
        field = "embedding_sms" if spec.variant == "vocab_parallel_embedding" else "torch213_embedding_sms"
        if field in spec.attributes and spec.attributes[field] != hardware.num_compute_units:
            raise ValueError("embedding launch does not match actual SM count")
    if (hardware.is_specification_projection and method == "operator_roofline" and spec.launch is None
            and spec.kind is KernelType.VECTOR and spec.variant == "reduce"
            and "operation" in spec.attributes and spec.attributes["operation"] == "argmax"):
        return CostModelBinding("VectorPredictor.logical_argmax", "logical_argmax", "FP32 row scan and INT32 index")
    if (hardware.is_specification_projection and method == "operator_roofline" and spec.launch is None
            and spec.kind is KernelType.VECTOR and spec.variant == "qkv_rmsnorm_rope"):
        return CostModelBinding("VectorPredictor.operator_roofline", "operator_roofline", "Fused QKV external operands and arithmetic")
    if (hardware.is_specification_projection and method == "operator_roofline" and spec.launch is None
            and spec.kind is KernelType.VECTOR and spec.variant == "fa3_prepare_varlen"
            and "source_program" not in spec.attributes):
        return CostModelBinding("VectorPredictor.logical_varlen", "logical_varlen", "ragged sequence metadata")
    if (hardware.is_specification_projection and method == "operator_roofline" and spec.launch is None
            and spec.is_logical_constant_fill):
        return CostModelBinding("VectorPredictor.logical_fill", "logical_fill", "materialized constant fill")
    if (method == "operator_roofline" and spec.launch is None
            and spec.kind is KernelType.VECTOR and spec.is_logical_constant_fill
            and "source_component" in spec.attributes
            and spec.attributes["source_component"] == "mla_empty_context_lse"):
        # Empty MLA histories publish FP32 -inf LSE columns without a bound
        # provider launch. Operator Roofline can still price the declared
        # destination bytes analytically. Two-Step remains unsupported until
        # a native fill launch and timing service are bound.
        return CostModelBinding("VectorPredictor.logical_fill", "logical_fill",
            "analytical FP32 LSE fill bytes without a provider launch")
    if (method == "operator_roofline" and hardware.is_specification_projection and spec.launch is None
            and spec.kind is KernelType.VECTOR and spec.variant in ("dsv32_eh_norm", "dsv32_embed_eh_norm",
                "mhc_pre", "mhc_post_pre", "mhc_pre_norm", "mhc_post", "hc_head",
                "vllm_logits_gather_reorder", "dsv4_inv_rope_fp8_quant", "dsv41_save_compress_norm")):
        return _DENSE_VECTOR_ROOFLINE
    if (method == "operator_roofline" and hardware.is_specification_projection and spec.launch is None
            and spec.kind is KernelType.VECTOR and spec.variant == "gather"
            and "engram_lookup_layout" in spec.attributes):
        return _DENSE_VECTOR_ROOFLINE
    projection_only = (
        ("source_projection_scope" in spec.attributes and (spec.kind is KernelType.FUSED_MOE
            or spec.attributes["source_projection_scope"] == "specification_roofline"))
        or (spec.kind is KernelType.GEMM
            and "mathematical_program" in spec.attributes and spec.attributes["mathematical_program"] in
                ("block_fp8_quantized_input_fp32_scales_v1", "batched_fp8_quantized_input_fp32_scales_v1")
            and hardware.supports_source_contract("h200_partial_source_programs"))
        or (spec.kind is KernelType.VECTOR and (
            spec.variant == "dsv4_moe_route" and "mathematical_program" in spec.attributes
            or spec.variant == "vllm_logits_row_select" and "mathematical_program" in spec.attributes
            or spec.variant == "elementwise" and "tensor_iterator_source" in spec.attributes
                and spec.attributes["tensor_iterator_source"] == "aten_int32_to_int64")))
    if projection_only and (method != "operator_roofline" or not hardware.is_specification_projection):
        raise Unsupported(spec.kind, spec.variant, spec.hardware_id, method, "model_condition",
            "This mathematical program requires an explicit hardware specification Roofline projection",
            dtype=spec.dtype, shape=spec.shape, location=location, deployment=deployment)
    if (spec.kind is KernelType.FLASH_ATTN and spec.launch is not None
            and spec.launch.algorithm.startswith(DENSE_FLASHMLA_PREFIXES)):
        version, stage = dense_flashmla_stage(spec.launch.algorithm)
        recipe = source_launch_function(spec.hardware_id, "dense_flashmla_bf16_recipe")
        expected = recipe(spec, hardware, stage == "metadata", version=version)
        if not any(replace(launch, execution_variant=spec.variant) == spec.launch for _, launch in expected):
            raise ValueError("dense FlashMLA launch disagrees with the hardware partition count")
    if (spec.kind is KernelType.VECTOR and spec.variant in ("rmsnorm", "add_rmsnorm")
            and spec.launch is not None
            and spec.launch.algorithm == f"vllm_0_30_sm90_source_{spec.variant}"):
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import source_norm_grid_block

        shape = spec.attributes["model_input_shape"] if "model_input_shape" in spec.attributes else spec.shape
        if (spec.launch.grid, spec.launch.block) != source_norm_grid_block(shape, spec.variant, "vllm_0_30_0"):
            raise ValueError("SM90 Norm launch geometry disagrees with the vLLM source")
    if (spec.kind is KernelType.GEMM and spec.launch is not None and spec.launch.tiling is None
            and spec.launch.algorithm in ("h200_cublaslt129_injected_gemm",
                "h200_vllm030_torch213_fp16_observed_gemm", CUDA131_EXTERNAL_FP16.identity,
                CUDA129_EXTERNAL_BF16.identity)):
        from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import validate_observed_dense_grid

        validate_observed_dense_grid(spec, hardware)
    if spec.launch is not None and spec.launch.algorithm in (
            "h200_vllm030_torch213_fp16_observed_gemm", CUDA131_EXTERNAL_FP16.identity,
            CUDA131_EXTERNAL_FP16_REDUCER.identity):
        try:
            spec.validate_observed_gemm_launch(hardware)
        except NotImplementedError as error:
            raise Unsupported(spec.kind, spec.variant, spec.hardware_id, method, "model_condition",
                str(error), dtype=spec.dtype, shape=spec.shape,
                implementation=None if implementation is None else implementation.identity,
                location=location, deployment=prediction_conditions(spec) if deployment is None else deployment) from error
    if (spec.kind is KernelType.VECTOR and spec.variant == "gather"
            and "torch213_cat_sms" in spec.attributes and spec.attributes["torch213_cat_sms"] != hardware.num_compute_units):
        raise ValueError("Torch2.13 cat requires the current SM count")
    if (spec.kind is KernelType.VECTOR and spec.variant == "gather"
            and "k3_context_key_sms" in spec.attributes and spec.attributes["k3_context_key_sms"] != hardware.num_compute_units):
        raise ValueError("K3 context keys require the current SM count")
    if (spec.kind is KernelType.VECTOR and spec.variant == "gather"
            and "materialization_source" in spec.attributes):
        gap = None
        if spec.launch is None and spec.attributes["materialization_source"] == "pytorch_2_4_maca_index_select":
            gap = source_launch_function(spec.hardware_id, "index_select_launch_limitation")(spec.shape)
        if gap is None:
            spec.validate_materialization_launch(hardware)
        elif method == "two_step":
            raise Unsupported(spec.kind, spec.variant, spec.hardware_id, method, "model_condition",
                gap, dtype=spec.dtype, shape=spec.shape, location=location, deployment=deployment)
    if isinstance(hardware, HWSpec) and hardware.roofline_only:
        condition = _aggregate_profile_gap(spec, hardware, method)
        if condition is not None:
            raise Unsupported(spec.kind, spec.variant, spec.hardware_id, method, "model_condition",
                condition, gap_kind="missing_hardware_capability",
                dtype=spec.dtype, shape=spec.shape,
                implementation=None if implementation is None else implementation.identity,
                location=location, deployment=prediction_conditions(spec) if deployment is None else deployment)
    if spec.kind is KernelType.KV_CACHE and spec.variant == "paged_kv_cache" and spec.launch is not None:
        from astermind.engine.compute.uni3sim.src.kernel.predictors.kv_cache_update import paged_kv_compulsory_hbm_bytes, paged_kv_requires_cache_scope
        if paged_kv_requires_cache_scope(spec):
            if hardware.kernel_memory_model != "gpu_mshr":
                raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, method, "model_condition",
                    "The paged KV cache scope requires a GPU global-memory program", dtype=spec.dtype,
                    shape=spec.shape, implementation=spec.launch.algorithm, location=location, deployment=deployment)
            if (method == "operator_roofline" and hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is None
                    and paged_kv_compulsory_hbm_bytes(spec, hardware) == 0):
                raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, method,
                    "hardware_parameter_missing", "Paged KV can reside in L2 under this memory scope. A positive "
                    "bound requires memory_subsystem.roofline_l2_read_peak_bytes_per_s and "
                    "memory_subsystem.roofline_l2_write_peak_bytes_per_s", dtype=spec.dtype, shape=spec.shape,
                    implementation=spec.launch.algorithm, location=location, deployment=deployment)
    if method == "operator_roofline" and _is_v41_sparse_plan(spec) and implementation is not None:
        return _PHYSICAL_STAGE_ROOFLINE[spec.kind]
    if implementation in _SM90_BF16_EXPERT_DECLARATIONS:
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.moe_source_sm90 import matches_single_rank_bf16_launch
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_naive import has_h200_bf16_controls, is_single_rank_bf16_source

        if is_single_rank_bf16_source(spec) and (
                not has_h200_bf16_controls(spec) or not matches_single_rank_bf16_launch(spec, hardware)):
            raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, compute, "model_condition",
                "Single-rank vLLM 0.30 BF16 experts require the selected assignment, INT32 IDs, "
                "FP32 weights and explicit source_apply_router_weight_on_input=False",
                dtype=spec.dtype, shape=spec.shape, implementation=implementation.identity,
                location=location, deployment=deployment)
    if spec.kind is KernelType.FLASH_ATTN and spec.launch is not None \
            and isinstance(spec.launch.source_program, FiaCrossDomainLaunchProgram):
        # The shared CANN FIA binding is selected before the generic attention
        # binding branch below. Validate finite source services here so that a
        # missing field cannot be hidden by the early shared-program return.
        from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import (
            attention_timing_gap, cann_fia_static_source_gap)

        static_gap = cann_fia_static_source_gap(spec, hardware)
        if static_gap is not None:
            raise MissingHardwareParameter(
                spec.kind, spec.variant, spec.hardware_id, compute,
                "hardware_parameter_missing", static_gap,
                dtype=spec.dtype, shape=spec.shape,
                implementation=None if implementation is None else implementation.identity,
                location=location, deployment=deployment)
        if compute == "two_step":
            timing_gap = attention_timing_gap(spec, hardware)
            if timing_gap is not None:
                raise MissingHardwareParameter(
                    spec.kind, spec.variant, spec.hardware_id, compute,
                    "hardware_parameter_missing", timing_gap,
                    dtype=spec.dtype, shape=spec.shape,
                    implementation=None if implementation is None else implementation.identity,
                    location=location, deployment=deployment)
    if (compute == "impl_aware_roofline" and implementation is not None
            and implementation.identity == "cann_moe_transpose"):
        raise Unsupported(
            spec.kind, spec.variant, spec.hardware_id, compute,
            "model_missing",
            "CANN transpose has no source-bound vector peak",
            dtype=spec.dtype, shape=spec.shape,
            implementation=implementation.identity, location=location,
            deployment=deployment)
    binding = _shared_program_binding(spec, hardware, compute)
    if binding is not None:
        if spec.kind is KernelType.FLASH_ATTN:
            from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import (
                attention_timing_gap, cann_fia_static_source_gap)

            static_gap = cann_fia_static_source_gap(spec, hardware)
            if static_gap is not None:
                raise MissingHardwareParameter(
                    spec.kind, spec.variant, spec.hardware_id,
                    compute, "hardware_parameter_missing", static_gap,
                    dtype=spec.dtype, shape=spec.shape,
                    implementation=None if implementation is None else implementation.identity,
                    location=location, deployment=deployment)
            if compute == "two_step":
                timing_gap = attention_timing_gap(spec, hardware)
                if timing_gap is not None:
                    raise MissingHardwareParameter(
                        spec.kind, spec.variant, spec.hardware_id,
                        compute, "hardware_parameter_missing", timing_gap,
                        dtype=spec.dtype, shape=spec.shape,
                        implementation=None if implementation is None else implementation.identity,
                        location=location, deployment=deployment)
        if (binding.mechanism in ("grouped_routed_matrix", "tokenwise_routed_matrix")
                and (implementation in _GPU_EXPERT_DECLARATIONS
                     or implementation in _SM90_BF16_EXPERT_DECLARATIONS
                     or (spec.hardware_id == "nvidia_h200" and spec.attributes["expert_parallel_size"] == 1))):
            _validate_expert_matrix_parameters(selected, hardware, compute, location, deployment)
            if compute == "impl_aware_roofline":
                return CostModelBinding("FusedMoEPredictor.grouped_expert_peak", "grouped_expert_peak",
                    "Expert tiles, assignment controls and source-bound cache traffic",
                    mechanism=binding.mechanism)
            if compute == "operator_roofline":
                return CostModelBinding("FusedMoEPredictor.grouped_expert_roofline", "grouped_expert_roofline",
                    "Logical expert rows and unique routed operands", mechanism=binding.mechanism)
        return binding
    if spec.kind is KernelType.VECTOR and spec.launch is not None:
        if (spec.hardware_id == "metax_c500" and implementation is not None
                and implementation.identity in (
                    "flash_attention_output_fill", "maca_flash_mla_metadata", "maca_fa_mla_metadata_fill",
                    "maca_fa2_attention_tensor_copy", "maca_fa2_scan_init", "maca_fa2_scan_prefix")
                and compute == "two_step" and hardware.launch_latency_model is None):
            raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                "hardware_parameter_missing", "MACA attention auxiliaries require scheduling.launch_latency_model",
                dtype=spec.dtype, shape=spec.shape, implementation=implementation.identity,
                location=location, deployment=prediction_conditions(spec) if deployment is None else deployment)
        binding = _vector_worker_binding(spec, hardware, compute, implementation, location, deployment)
        if binding is not None:
            return binding
    if spec.launch is not None and _primitive_operation(
            hardware.primitive_execution_abi, spec.kind, spec.variant):
        # Observations retain the classifier's identity. Semantic requests
        # carry the configured command ABI directly. Both run one predictor.
        prefix = "vector" if spec.kind is KernelType.KV_CACHE else spec.kind.value.lower()
        if spec.launch.algorithm in (hardware.primitive_execution_abi, f"observed_{prefix}:{spec.variant}"):
            gap = _primitive_elementwise_gap(spec, hardware)
            if gap is not None:
                raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, method,
                    "model_condition", gap, dtype=spec.dtype, shape=spec.shape,
                    implementation=spec.launch.algorithm, location=location, deployment=deployment)
            return CostModelBinding(f"{spec.kind.value}.{method}", method,
                "Declared primitive jobs and architecture-owned work distribution",
                mechanism=hardware.primitive_execution_abi)
    if spec.transfer is not None:
        if spec.transfer.backend == "protobridge_surrogate":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.protobridge.adapter import resolve_registered_profile, validate_protobridge_selection

            try:
                profile = resolve_registered_profile(spec.transfer.backend_config_sha256)
            except NotImplementedError as exc:
                raise Unsupported(spec.kind, spec.variant, spec.hardware_id, method,
                    "implementation_undetermined", str(exc), dtype=spec.dtype, shape=spec.shape,
                    location=location, deployment=deployment) from exc
            try:
                validate_protobridge_selection(spec, hardware, profile)
            except NotImplementedError as exc:
                raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, method,
                    "model_condition", str(exc), dtype=spec.dtype, shape=spec.shape,
                    implementation=spec.transfer.backend, location=location, deployment=deployment) from exc
        pricing = _transfer_method(compute)
        try:
            condition = _transfer_parameter_gap(spec, hardware, pricing)
        except (ValueError, NotImplementedError) as exc:
            raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, compute,
                "model_condition", str(exc), dtype=spec.dtype, shape=spec.shape,
                implementation=spec.transfer.algorithm, location=location, deployment=deployment) from exc
        if condition is not None:
            raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                "hardware_parameter_missing", condition, dtype=spec.dtype, shape=spec.shape,
                implementation=spec.transfer.algorithm, location=location, deployment=deployment)
        return _TRANSFER_BINDINGS[spec.kind, pricing]
    if _is_index_reuse(spec):
        return CostModelBinding(f"SparseAttentionIndexerPredictor.{method}", method,
            "Alias of already produced TopK indices with no work or submission")
    if method == "two_step" and spec.kind is KernelType.VECTOR and spec.launch is None:
        binding = _analytical_vector_binding(spec)
        if binding is not None:
            return binding
    if (method == "two_step" and spec.kind is KernelType.GEMM and spec.variant == "gemm"
            and spec.launch is None and spec.unsupported_reason == "launch_selector_unavailable"
            and spec.attributes.keys() == {"mathematical_program", "beta", "output_dtype",
                                           "output_row_stride", "output_column_offset"}
            and spec.attributes["mathematical_program"] == "bf16_inplace_addmm_v1"
            and hardware.supports_source_contract("vllm_0_30_kimi_k3_column_addmm_math")
            and not hardware.is_specification_projection):
        # KernelSpec verifies BF16, beta=1, b=1 and the slice bounds.
        # _shard_up_proj_tail narrows one whole shard on each tensor rank.
        # The following all-reduce still consumes all columns of the row.
        stride, width = spec.attributes["output_row_stride"], spec.shape["n"]
        if stride > width and stride % width == 0 and spec.attributes["output_column_offset"] % width == 0:
            return _COLUMN_ADDMM
    if implementation is None:
        category = "implementation_undetermined"
        vector_gap = (_unbound_vector_gap(spec, hardware, method)
            if spec.kind is KernelType.VECTOR and spec.launch is None else None)
        if vector_gap is not None:
            condition = vector_gap
        elif spec.launch is None and _is_unbound_vector_math(spec.kind, spec.variant, spec.attributes):
            condition = "Only logical work is established. The source does not identify a native launch"
            if spec.variant == "vllm_logits_row_select" and (
                    spec.attributes["index_source"] == "unbound_spec_metadata"):
                condition = "target logits row selection index storage is unbound"
            elif spec.variant == "vocab_parallel_embedding" and (
                    spec.attributes["owned_token_rows"] is None and "retained_weight_read_upper_bound" not in spec.attributes):
                condition = "vocab embedding unsupported: scheduled token ownership is unbound"
            elif method == "operator_roofline":
                return _DENSE_VECTOR_ROOFLINE
        elif spec.launch is None and spec.kind is KernelType.VECTOR and spec.variant == "gather":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_unbound_gather_payload

            index_form = "index_select_source" in spec.attributes
            aggregate_gpu = (hardware.supports_source_contract("aggregate_gpu_source_roofline")
                and hardware.gpu_vector_memory_only)
            fpga_copy = (hardware.supports_source_contract("programmed_mxfp4_fp8_expert_service")
                and spec.dtype == "bf16" and spec.attributes["index_count"] == 0
                and spec.attributes["materialized_output"])
            if method == "operator_roofline" and (
                    has_unbound_gather_payload(spec, hardware) or aggregate_gpu or fpga_copy
                    or index_form and spec.attributes["index_select_source"] == "vllm_0_11_embedding"
                    and hardware.supports_source_contract("aten_advanced_indexing_long_math")
                    and hardware.supports_source_contract("vllm_0_11_embedding_index_select_math")):
                return _DENSE_VECTOR_ROOFLINE
            condition = "The gather payload has no selected vendor implementation for this mode"
        elif spec.kind is KernelType.VECTOR and spec.variant == "projected_attention_path" and spec.launch is None:
            if method == "operator_roofline":
                return _PROJECTED_ATTENTION_VECTOR_ROOFLINE
            condition = "The projected attention vector work has no bound physical implementation"
        elif spec.kind is KernelType.VECTOR and spec.launch is None and _has_additional_vector_roofline(spec, hardware):
            if method == "operator_roofline":
                return _DENSE_VECTOR_ROOFLINE
            condition = "Only logical work is established. The source does not identify a native launch"
        elif (spec.kind is KernelType.VECTOR and spec.variant in ("mhc_prenorm", "mhc_prenorm_broadcast")
                and spec.launch is None):
            if method == "operator_roofline":
                return _MHC_PRENORM_ROOFLINE
            condition = "The mHC prenorm provider and its physical launch are undetermined"
        elif _is_ordinary_softmax(spec):
            if method == "operator_roofline":
                return _SOFTMAX_ROOFLINE
            condition = "The standalone softmax launch has no source-bound row reduction schedule"
        elif _is_decomposed_observation(spec):
            if hardware.kernel_memory_model in ("pim_bank", "systolic_scratchpad"):
                return _DECOMPOSED_PLAN_BINDINGS[spec.kind, method]
            category = "model_condition"
            condition = "The observed decomposed program requires bank-attached or systolic hardware"
        elif "modular_marlin_source" in spec.attributes and not _is_kimi_marlin(spec):
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import validate_modular_marlin_launches
            validate_modular_marlin_launches(spec, hardware)
            return _sm90_composite_binding(spec, hardware, compute, _V4_MARLIN_TWO_STEP, location, deployment)
        elif _is_kimi_marlin(spec):
            if (spec.source_launches is not None
                    and ("marlin_matrix_reference" in spec.attributes or "modular_marlin_source" in spec.attributes)
                    and hardware.supports_source_contract(
                        kimi_marlin_launch_contract(spec.attributes["expert_parallel_size"]))):
                validate_kimi_marlin_launches(spec, hardware)
                return _sm90_composite_binding(spec, hardware, compute, _KIMI_MARLIN_TWO_STEP, location, deployment)
            if method == "operator_roofline" and spec.source_launches is None:
                return _KIMI_MARLIN_ROOFLINE
            condition = "The grouped Marlin call requires the source-bound W13 and weighted W2 matrix launches"
        elif _is_v4_marlin_plan(spec):
            if _has_v4_marlin_matrix_plan(spec):
                return _sm90_composite_binding(spec, hardware, compute, _V4_MARLIN_TWO_STEP, location, deployment)
            if method == "operator_roofline":
                return _V4_MARLIN_ROOFLINE
            # Midlayer prices the physical submissions the aggregate declares.
            # Roofline keeps its aggregate boundary, so admitting the derived
            # plan changes no existing Roofline number.
            if method == "two_step" and has_v4_marlin_matrix_plan(spec, hardware):
                return _sm90_composite_binding(spec, hardware, compute, _V4_MARLIN_TWO_STEP, location, deployment)
            category = "model_condition"
            condition = "The V4 Marlin plan requires the compiled W13 and weighted W2 layouts and clamped activation"
        elif _is_sm80_marlin_aggregate(spec):
            if method == "operator_roofline":
                return _SM80_MARLIN_ROOFLINE
            condition = "The SM80 Marlin aggregate grid does not identify the W13, W2 and auxiliary submissions"
        elif _is_kda(spec):
            if spec.source_launches is not None and "k31_kda_reference" in spec.attributes:
                spec.validate_k31_kda_launches(hardware)
                return _sm90_composite_binding(spec, hardware, compute, _KDA_COMPOSITE_TWO_STEP, location, deployment)
            if method == "operator_roofline":
                if _has_kda_roofline(spec, hardware):
                    return _KDA_MATH_ROOFLINE
                category, condition = "model_condition", _KDA_NO_DIRECTIONAL_PEAKS
            else:
                condition = "Only logical work is established. KDA has no bound physical source stage or launch plan"
        elif spec.launch is None:
            if (spec.kind is KernelType.FUSED_MOE and spec.variant == "routed_experts"
                    and "mathematical_program" in spec.attributes
                    and spec.attributes["mathematical_program"] == "flashinfer_0_6_18_sm90_cutlass_block_fp8_ep"):
                from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe_cutlass_fp8 import cutlass_ep_requirements
                gap = cutlass_ep_requirements(spec, hardware, compute)
                if gap is not None:
                    raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                        "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                        location=location, deployment=deployment)
                if method == "operator_roofline":
                    return _CUTLASS_BLOCK_FP8_EP_ROOFLINE
                if hardware.supports_source_contract("bf16_fp8_expert_source_launch_binding"):
                    return _CUTLASS_BLOCK_FP8_EP_PEAK if compute == "impl_aware_roofline" else _CUTLASS_BLOCK_FP8_EP
                category, condition = "model_missing", "FlashInfer block-FP8 EP has no device-bound Midlayer service"
            elif _has_prepared_bf16_expert_reference(spec, hardware):
                return _PREPARED_BF16_EXPERT_TWO_STEP if method == "two_step" else _PHYSICAL_STAGE_ROOFLINE[spec.kind]
            elif (spec.kind is KernelType.SPARSE_ATTN
                    and spec.source_launches is not None and ("sparse_tile_model" in spec.attributes or "packed_sparse_program" in spec.attributes)):
                if "packed_sparse_program" in spec.attributes:
                    spec.validate_packed_sparse_launches(hardware)
                if method == "operator_roofline":
                    return _PHYSICAL_STAGE_ROOFLINE[spec.kind]
                if ("packed_sparse_program" not in spec.attributes
                        or hardware.supports_source_contract("vllm_0_30_glm_packed_mla_pipeline")):
                    return _SPARSE_TILE_TWO_STEP
                category, condition = "model_missing", "Packed GLM FlashMLA has no device-bound Midlayer pipeline"
            elif (spec.kind is KernelType.SPARSE_ATTN_INDEXER
                    and _has_indexer_source_stages(spec)):
                gap = None
                if "source_indexer_inputs" in spec.attributes:
                    spec.validate_indexer_source_inputs(hardware)
                elif spec.variant in _V4_INDEXER_VARIANTS:
                    spec.validate_v41_indexer_launches(hardware)
                elif method == "two_step" and not hardware.supports_source_contract("vllm_0_30_symbolic_dsa_indexer"):
                    # The prepared path calls dsa_indexer_lru_traffic. A
                    # score/TopK launch by itself cannot bind that model.
                    spec.validate_dsa_indexer_launches(hardware)
                    gap = "Prepared DSA indexer requires a device-bound LRU traffic model"
                elif method == "two_step" and spec.variant in ("dsa_indexer_decode", "dsa_indexer_mixed"):
                    from astermind.engine.compute.uni3sim.src.kernel.predictors.sparse_attn_indexer import dsa_decode_selection_gap
                    missing = dsa_decode_selection_gap(spec, hardware)
                    if missing is not None:
                        spec.validate_dsa_indexer_launches(hardware)
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, method,
                            "hardware_parameter_missing", missing, dtype=spec.dtype, shape=spec.shape,
                            location=location, deployment=deployment)
                if gap is None:
                    return _INDEXER_STAGE_TWO_STEP if method == "two_step" else _PHYSICAL_STAGE_ROOFLINE[spec.kind]
                category, condition = "model_condition", gap
            else:
                has_mathematical_work = spec.kind in _UNBOUND_ROOFLINE and _has_unbound_roofline(spec, hardware)
                if method == "operator_roofline" and has_mathematical_work:
                    tensor_dtype = _mathematical_tensor_dtype(spec)
                    if tensor_dtype is not None:
                        try:
                            hardware.dense_tensor_role_for_dtype(tensor_dtype)
                        except NotImplementedError as error:
                            raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, method,
                                "hardware_parameter_missing", str(error), dtype=spec.dtype, shape=spec.shape,
                                location=location, deployment=deployment) from error
                    return _UNBOUND_ROOFLINE[spec.kind]
                condition = ("Only logical work is established. The source does not identify a native launch"
                            if has_mathematical_work else spec.unsupported_reason)
                if has_mathematical_work and _is_grouped_bf16_expert_math(spec):
                    condition = ("Only logical work is established. Prepared BF16 expert launch unavailable: "
                        + _prepared_bf16_expert_gap(spec, hardware))
                if (has_mathematical_work and spec.kind is KernelType.FUSED_MOE
                        and "mathematical_program" in spec.attributes
                        and spec.attributes["mathematical_program"] == "block_fp8_replicated_ep_swiglu_v1"
                        and hardware.supports_source_contract("flashinfer_sm90_block_fp8_ep_math")):
                    gap = flashinfer_fp8_partition_limitation(spec.shape["experts"], spec.attributes["expert_parallel_size"])
                    if gap is not None:
                        condition += f". No native uneven EP binding. {gap}"
                if (not has_mathematical_work and spec.kind is KernelType.GEMM
                        and spec.variant == "gemm" and spec.dtype == "bf16"
                        and spec.attributes["output_dtype"] == "fp32"):
                    condition = "Mixed-output mathematical GEMM requires plain BF16 A/B and beta-zero FP32 C"
        else:
            observation = _unresolved_launch(spec)
            if observation is not None and method == "operator_roofline" and observation.operator_roofline is not None:
                return observation.operator_roofline
            condition = (f"no implementation declaration for {spec.launch.algorithm!r}"
                if observation is None else observation.condition)
    else:
        binding = implementation.binding(method)
        if (compute == "impl_aware_roofline"
                and spec.kind is KernelType.VECTOR
                and spec.variant == "elementwise"
                and implementation.identity in CANN_COMPARE_CAST_ALGORITHMS.values()):
            from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_cann_compare_cast_source

            if has_cann_compare_cast_source(spec, hardware):
                return CostModelBinding(
                    "VectorPredictor.cann_compare_cast_peak",
                    "cann_compare_cast_peak",
                    "CANN compare/cast source bytes and element work without serialized completion timing")
        if (compute == "impl_aware_roofline"
                and spec.kind is KernelType.VECTOR
                and spec.variant == "moe_compute_expert_tokens"
                and spec.dtype == "bf16"
                and implementation.identity == "cann_moe_compute_expert_tokens"
                and _has_cann_expert_token_program(spec, hardware)):
            return CostModelBinding(
                "VectorPredictor.cann_moe_compute_expert_tokens_peak",
                "cann_moe_compute_expert_tokens_peak",
                "CANN expert-token source traffic and static AIV work without InitOutput/SyncAll timing")
        if (compute == "two_step"
                and spec.kind is KernelType.VECTOR
                and spec.variant == "moe_compute_expert_tokens"
                and spec.dtype == "bf16"
                and implementation.identity == "cann_moe_compute_expert_tokens"):
            from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (
                cann_moe_compute_expert_tokens_timing_gap)

            gap = cann_moe_compute_expert_tokens_timing_gap(spec, hardware)
            if gap is not None:
                raise MissingHardwareParameter(
                    spec.kind, spec.variant, spec.hardware_id, compute,
                    "hardware_parameter_missing", gap,
                    dtype=spec.dtype, shape=spec.shape,
                    implementation=implementation.identity,
                    location=location, deployment=deployment)
        if binding is not None:
            if (implementation.two_step is not None
                    and implementation.two_step.entrypoint == "predict_torch213_argmax"):
                gap = _torch213_argmax_gap(spec, hardware, compute)
                if gap is not None:
                    raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                        "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                        implementation=implementation.identity, location=location, deployment=deployment)
                if compute == "impl_aware_roofline":
                    return CostModelBinding("VectorPredictor.torch213_argmax_peak", "torch213_argmax_peak",
                        "Issued reduction work, split scratch and ordered semaphore initialization")
            if implementation.two_step is _KDA_CHILD_TWO_STEP or implementation.two_step is _KDA_STAGE_TWO_STEP:
                child = implementation.two_step is _KDA_CHILD_TWO_STEP
                if compute == "two_step":
                    name = "KDA child" if child else "KDA"
                    gap = _gpu_submission_gap(spec, hardware)
                    if gap is None and hardware.dram_latency_ns is None:
                        gap = f"{name} requires memory_subsystem.dram_latency_ns"
                    # Only the pipeline solver uses L2 latency. The other
                    # outer stages stream their issued CTA operations.
                    ordinary_recurrence = not child and spec.attributes["stage"] == "recurrent" and "spec_depth" not in spec.attributes
                    if gap is None and (child or ordinary_recurrence) and hardware.l2_latency_ns is None:
                        gap = f"{name} requires memory_subsystem.l2_latency_ns"
                else:
                    gap = _kda_l2_gap(spec, hardware)
                if gap is not None:
                    raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                        "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                        implementation=implementation.identity, location=location, deployment=deployment)
                if compute == "impl_aware_roofline":
                    if child:
                        return CostModelBinding("VectorPredictor.kda_child_peak", "kda_child_peak",
                            "Selected Triton or Torch CTA work, typed dots and distinct external operands")
                    return CostModelBinding("VectorPredictor.kda_outer_peak", "kda_outer_peak",
                        "Selected KDA outer program with its declared memory scope")
            if (implementation in _ASCEND_EXPERT_DECLARATIONS and spec.dtype == "bf16"
                    and spec.attributes["expert_parallel_size"] == 1
                    and spec.launch.algorithm == f"cann_grouped_matmul_{spec.variant}"):
                from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import cann_expert_timing_gap

                if compute == "impl_aware_roofline":
                    return CostModelBinding("FusedMoEPredictor.cann_expert_peak", "cann_expert_peak",
                        "CANN expert tiles per AIC, group-list reads and source-order operand residency")
                if compute == "operator_roofline":
                    return CostModelBinding("FusedMoEPredictor.cann_expert_roofline", "cann_expert_roofline",
                        "Logical packed BF16 expert matrices and unique external operands")
                if compute == "two_step":
                    gap = cann_expert_timing_gap(spec, hardware)
                    if gap is not None:
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                            implementation=implementation.identity, location=location, deployment=deployment)
            expert_quant = implementation.identity in (
                "sm90_group128_fp8_fp32_scale", "sm90_group128_fp8_ue8m0_rounding", "sm90_silu_mul_group128_fp8_quant")
            if expert_quant:
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import expert_group128_quant_gap

                condition = expert_group128_quant_gap(spec)
                if condition is not None:
                    raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, compute,
                        "model_condition", condition, dtype=spec.dtype, shape=spec.shape,
                        implementation=implementation.identity, location=location, deployment=deployment)
            if (implementation.identity in _SM90_EXPERT_AUX_IDS
                    or implementation.identity in ("sm80_moe_silu_mul", "sm80_vllm_count_and_sort")
                    and spec.hardware_id in ("nvidia_a800", "nvidia_h200", "nvidia_h20")):
                from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import has_cuda_expert_aux_work, cuda_expert_aux_timing_gap

                if (spec.variant == "moe_sum" and "source_unmasked_expert_sum" in spec.launch.parameters
                        and (spec.attributes["work_fraction"] != 1.0 or not _has_expert_unmasked_sum_program(spec, hardware))):
                    raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, compute,
                        "model_condition", "The unmasked vec8 expert sum requires its complete output grid",
                        dtype=spec.dtype, shape=spec.shape, implementation=implementation.identity,
                        location=location, deployment=deployment)
                if has_cuda_expert_aux_work(spec, hardware):
                    gap = _moe_block_parameter_gap(spec, hardware, compute)
                    if compute == "two_step" and gap is None:
                        gap = cuda_expert_aux_timing_gap(spec, hardware)
                    if gap is not None:
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                            implementation=implementation.identity, location=location, deployment=deployment)
                    if compute == "impl_aware_roofline":
                        return CostModelBinding("VectorPredictor.cuda_expert_aux_peak", "cuda_expert_aux_peak",
                            "Selected expert vector work and local block limits before service timing")
                    if compute == "operator_roofline":
                        return CostModelBinding("VectorPredictor.cuda_expert_aux_roofline", "cuda_expert_aux_roofline",
                            "Typed expert operands and source arithmetic without submission or atomic services")
            if implementation.identity == METAX_MOE_SUM_ALGORITHM and spec.shape["tokens"] == 1:
                from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import metax_single_token_sum_geometry

                _, reduction_threads = metax_single_token_sum_geometry(spec)
                if compute == "impl_aware_roofline":
                    if reduction_threads > 1 and (hardware.parallel_width != 64 or "smem" not in hardware._role_map):
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                            "hardware_parameter_missing", "MACA vec4 sum requires wave64 and shared memory",
                            dtype=spec.dtype, shape=spec.shape, implementation=implementation.identity,
                            location=location, deployment=deployment)
                    return CostModelBinding("VectorPredictor.gpu_auxiliary_peak", "gpu_auxiliary_peak",
                        "Live vec4 columns, FP32 merges and shared partial transfers")
                if compute == "two_step":
                    gap = _gpu_memory_timing_gap(spec, hardware)
                    if gap is None and hardware.imcontinuous_vec4_reduction_source_service is None:
                        gap = "MACA vec4 sum requires scheduling.imcontinuous_vec4_reduction_source_service"
                    if gap is not None:
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                            implementation=implementation.identity, location=location, deployment=deployment)
            if implementation in (H200_TRTLLM_FP8, H200_DEEPGEMM, H200_DEEPGEMM_BATCHED):
                from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm_block_fp8 import block_fp8_gemm_gap

                gap = block_fp8_gemm_gap(spec, hardware, compute)
                if gap is not None:
                    raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                        "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                        implementation=implementation.identity, location=location, deployment=deployment)
                if compute == "impl_aware_roofline":
                    return CostModelBinding("GEMMPredictor.block_fp8_peak", "block_fp8_peak",
                        "Issued block-FP8 matrix tiles and ordered activation conversion without ring timing")
            if implementation in _H200_FP8_EXPERT_DECLARATIONS:
                from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import has_fp8_expert_work

                source_expert = spec.launch.algorithm.startswith((
                    "vllm_0_27_1_sm90_fp8_block128_", "vllm_0_30_sm90_fp8_block128_"))
                if has_fp8_expert_work(spec, hardware):
                    _validate_expert_matrix_parameters(selected, hardware, compute, location, deployment)
                    if compute == "impl_aware_roofline":
                        return CostModelBinding("FusedMoEPredictor.fp8_expert_peak", "fp8_expert_peak",
                            "Issued FP8 expert tiles, scaling, routing and compiled decode work")
                    if compute == "operator_roofline":
                        return CostModelBinding("FusedMoEPredictor.fp8_expert_roofline", "fp8_expert_roofline",
                            "Useful FP8 expert rows, block scales and unique operands")
                    return binding
                if source_expert:
                    # A tile alone does not establish where the router weight
                    # is applied. The prepared vLLM recipe binds it to W2.
                    raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, compute,
                        "model_condition", "vLLM FP8 expert pricing requires explicit "
                        "source_apply_router_weight_on_input=False and the W2 routing program",
                        dtype=spec.dtype, shape=spec.shape, implementation=implementation.identity,
                        location=location, deployment=deployment)
            if implementation.identity in ("sm80_torch28_prmt_logits_cast", H200_FA3_PREPARE.identity):
                if compute == "impl_aware_roofline":
                    return CostModelBinding("VectorPredictor.gpu_auxiliary_peak", "gpu_auxiliary_peak",
                        "Selected CTA bit expansion or FA3 metadata work without dependency timing")
                if compute == "two_step":
                    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import fa3_prepare_timing_gap, sm80_logits_prmt_timing_gap
                    gap = (fa3_prepare_timing_gap(spec, hardware) if implementation.identity == H200_FA3_PREPARE.identity
                           else sm80_logits_prmt_timing_gap(hardware))
                    if gap is not None:
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                            implementation=implementation.identity, location=location, deployment=deployment)
            if (compute == "two_step" and implementation.identity == "sm90_glm_sigmoid_bias_single_group_block"
                    and spec.dtype == "fp32" and hardware.router_warp_selection is None):
                raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, method,
                    "hardware_parameter_missing",
                    f"{spec.hardware_id} block route requires an independent compiled E256 selection warp"
                    " (router_warp_selection)", dtype=spec.dtype, shape=spec.shape,
                    implementation=implementation.identity, location=location, deployment=deployment)
            if binding.applies is None or binding.applies(spec, hardware):
                if (compute == "impl_aware_roofline"
                        and binding is _METAX_MOE_AUX_TWO_STEP
                        and spec.variant in {"moe_routed_id_extent", "moe_count_and_sort", "moe_align_opt_128"}):
                    return _METAX_MOE_AUX_PEAK
                if (compute == "two_step" and (binding is _METAX_MOE_AUX_TWO_STEP
                        or spec.hardware_id == "nvidia_h200" and binding.applies is _has_expert_alignment_program)):
                    gap = _gpu_submission_gap(spec, hardware)
                    if gap is not None:
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                            implementation=implementation.identity, location=location, deployment=deployment)
                if implementation.identity == "maca_flash_mla_metadata":
                    from astermind.engine.compute.uni3sim.src.kernel.memory_metax_mla_metadata import metax_metadata_geometry
                    metax_metadata_geometry(spec)
                    if compute == "impl_aware_roofline":
                        return CostModelBinding("VectorPredictor.gpu_auxiliary_peak", "gpu_auxiliary_peak",
                            "Single-CTA scheduler cursor, shared state and five-field output records")
                if (implementation.identity in _CANN_VECTOR_PROGRAMS and spec.dtype == "bf16"
                        and not ("swiglu_limit" in spec.attributes and spec.attributes["swiglu_limit"] is not None)):
                    if compute != "two_step":
                        owner, program = _CANN_VECTOR_PROGRAMS[implementation.identity]
                        entrypoint = program + ("_peak" if compute == "impl_aware_roofline" else "_roofline")
                        return CostModelBinding(f"{owner}.{entrypoint}", entrypoint,
                            "CANN vector source operands and issued work without task timing")
                    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import cann_vector_timing_gap
                    gap = cann_vector_timing_gap(spec, hardware)
                    if gap is not None:
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                            implementation=implementation.identity, location=location, deployment=deployment)
                if spec.kind is KernelType.VECTOR:
                    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import gpu_row_timing_gap, group128_quant_gap, has_gpu_row_work

                    transfer = _torch213_transfer_binding(spec, implementation, hardware, compute, location, deployment)
                    if transfer is not None:
                        return transfer
                    if implementation in (H200_FP8_QUANTIZER, H200_DEEPGEMM_INPUT_QUANTIZER):
                        gap = group128_quant_gap(spec, hardware, compute)
                        if gap is None and compute == "impl_aware_roofline":
                            return CostModelBinding("VectorPredictor.group128_quant_peak", "group128_quant_peak",
                                "Selected group128 CUDA work, BF16 staging and FP8 plus FP32 outputs")
                    elif not has_gpu_row_work(spec, hardware):
                        return binding
                    elif compute == "impl_aware_roofline":
                        return CostModelBinding("VectorPredictor.gpu_row_peak", "gpu_row_peak",
                            "Issued normalization or rotary work and per-level traffic")
                    elif compute == "operator_roofline":
                        if hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is None:
                            return CostModelBinding("VectorPredictor.gpu_row_roofline", "gpu_row_roofline",
                                "Unique row operands and useful arithmetic")
                        return binding
                    else:
                        gap = gpu_row_timing_gap(spec, hardware)
                    if gap is not None:
                        raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                            "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                            implementation=implementation.identity, location=location, deployment=deployment)
                if spec.kind is KernelType.FLASH_ATTN:
                    from astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn import (
                        attention_timing_gap, cann_fia_static_source_gap,
                        has_issued_attention_work)
                    static_gap = cann_fia_static_source_gap(spec, hardware)
                    if static_gap is not None:
                        raise MissingHardwareParameter(
                            spec.kind, spec.variant, spec.hardware_id,
                            compute, "hardware_parameter_missing", static_gap,
                            dtype=spec.dtype, shape=spec.shape,
                            implementation=implementation.identity,
                            location=location, deployment=deployment)
                    if method == "two_step":
                        if compute == "impl_aware_roofline":
                            if not has_issued_attention_work(spec):
                                return binding
                            return CostModelBinding("FlashAttentionPredictor.impl_aware_roofline", compute,
                                "Issued matrix, scalar and memory work of the selected attention tasks")
                        gap = attention_timing_gap(spec, hardware)
                        if gap is not None:
                            raise MissingHardwareParameter(spec.kind, spec.variant, spec.hardware_id, compute,
                                "hardware_parameter_missing", gap, dtype=spec.dtype, shape=spec.shape,
                                implementation=implementation.identity, location=location, deployment=deployment)
                return binding
            category = "model_condition"
            condition = binding.uncovered
        else:
            gap = implementation.two_step_gap if method == "two_step" else implementation.operator_roofline_gap
            if (method == "two_step" and implementation.identity == "cann_moe_transpose"
                    and "cann_tiling_key" in spec.launch.parameters):
                key = int(spec.launch.parameters["cann_tiling_key"])
                raise OutsideSourceDomain(spec.kind, spec.variant, spec.hardware_id, method,
                    "model_condition",
                    f"TBE transpose scenario {key} has no source-backed per-AIV tile and tail "
                    "program for this shape, launch geometry and UB layout",
                    gap_kind="outside_source_domain",
                    dtype=spec.dtype, shape=spec.shape, implementation=implementation.identity,
                    location=location, deployment=deployment)
            if (method == "two_step" and spec.variant == "moe_init_routing"
                    and spec.launch is not None and "cann_tiling_key" in spec.launch.parameters):
                key = int(spec.launch.parameters["cann_tiling_key"])
                gap = {
                    0: ("Legacy InitRouting key0 needs two full-load sorts per active AIV; the multi-group or unequal-tail merge and copy schedule is unbound for this route extent"
                        if spec.shape["tokens"] * spec.shape["topk"] > 128 else
                        "Legacy InitRouting key0 is missing its selected full-load worker program for the three-input, three-output BF16 call"),
                    1: "Legacy InitRouting key1 needs the single-AIV workspace sort, all-AIV visibility handoffs, inverse INT32 scatter and indexed BF16 row stores",
                    2: "Legacy InitRouting key2 needs the multicore workspace sort, suspended per-list merge progress, all-AIV visibility handoffs, inverse INT32 scatter and indexed BF16 row stores",
                }[key]
            condition = gap if gap is not None else "the selected implementation has no model for this mode"
            category = "model_missing"
    raise Unsupported(spec.kind, spec.variant, spec.hardware_id, method,
        category, condition, dtype=spec.dtype, shape=spec.shape,
        gap_kind=(implementation.two_step_gap_kind if method == "two_step" and implementation is not None
            and category == "model_missing" else None),
        implementation=None if implementation is None else implementation.identity,
        location=location, deployment=prediction_conditions(spec) if deployment is None else deployment)


def require_request_compute(request: KernelRequest, hardware, compute: str, *, location):
    """Reject an incompatible semantic request before any physical selection."""
    if (compute != "operator_roofline" and isinstance(hardware, HWSpec)
            and hardware.is_specification_projection):
        raise Unsupported(request.kind, request.variant, hardware.hardware_id, compute,
            "model_condition", "The explicit specification projection supports operator_roofline only",
            dtype=request.dtype, shape=request.shape, location=location, deployment=request.deployment)


def logical_dense_request(request, hardware):
    """Logical dense storage is independent of the selected physical launch."""
    return (isinstance(request, KernelRequest) and request.kind is KernelType.GEMM
            and not _primitive_operation(hardware.primitive_execution_abi, request.kind, request.variant)
            and request.dtype in ("bf16", "fp16") and request.variant in ("gemm", "gemv", "batched_gemm")
            and "mathematical_program" not in request.attributes
            and not _is_fp8_einsum_request(request)
            and not any("weight_quantization" in facts for facts in (request.attributes, request.deployment)))


def logical_dense_prediction(request, hardware, *, location):
    """Validate the same unbound operands for coverage and prediction."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import dense_peak

    # Deployment can repeat operand facts alongside physical selection inputs.
    # Only the former participate in mathematical pricing.
    operands = {"has_bias", "epilogue", "weight_dtype", "weight_group_size", "output_dtype", "beta"}
    deployment = {k: v for k, v in request.deployment.items() if k in operands}
    for facts in (request.attributes, request.deployment):
        if "has_bias" in facts and type(facts["has_bias"]) is not bool:
            raise ValueError("GEMM has_bias must be boolean")
        if "weight_group_size" in facts and type(facts["weight_group_size"]) is not int:
            raise ValueError("GEMM weight_group_size must be an integer")
    for key, value in deployment.items():
        if key != "beta" and key in request.attributes and request.attributes[key] != value:
            raise ValueError(f"conflicting GEMM field {key}")
    attributes = {**deployment, **request.attributes}
    if "epilogue" in attributes:
        epilogue = attributes.pop("epilogue")
        if epilogue not in ("none", "bias"):
            raise ValueError("GEMM epilogue must be none or bias")
        if "has_bias" in attributes and attributes["has_bias"] != (epilogue == "bias"):
            raise ValueError("GEMM has_bias conflicts with epilogue")
        attributes["has_bias"] = epilogue == "bias"
    has_bias = attributes.pop("has_bias") if "has_bias" in attributes else False
    if ("weight_dtype" in attributes and attributes["weight_dtype"] != request.dtype
            or "weight_group_size" in attributes and attributes["weight_group_size"] != 0):
        raise NotImplementedError("quantized operands require their mathematical storage contract")
    if request.variant != "batched_gemm":
        # Ordinary homogeneous weights are implicit in the KernelSpec dtype.
        attributes = {k: v for k, v in attributes.items() if k not in ("weight_dtype", "weight_group_size")}
    spec = KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
        request.variant, attributes=attributes, execution_support="unsupported",
        unsupported_reason="launch_selector_unavailable")
    if "beta" in request.attributes and "beta" in deployment:
        # Compare normalized values, including decimal strings and the ordinary null alias.
        other = replace(spec, attributes={**attributes, "beta": deployment["beta"]})
        if spec.attributes["beta"] != other.attributes["beta"]:
            raise ValueError("conflicting GEMM field beta")
    try:
        return spec, dense_peak(spec, hardware, has_bias=has_bias)
    except NotImplementedError as error:
        raise MissingHardwareParameter(request.kind, request.variant, hardware.hardware_id,
            "operator_roofline", "hardware_parameter_missing", str(error), dtype=request.dtype, shape=request.shape,
            location=location, deployment=request.deployment) from error


def preflight_kernels(
        requests: Iterable[tuple[str, KernelRequest | KernelSpec]], hardware,
        compute: str = "two_step") -> Preflight:
    method = implementation_method(compute)
    if method not in ("two_step", "operator_roofline"):
        raise ValueError(f"unknown compute model {method!r}")
    if method == "operator_roofline" and isinstance(hardware, HWSpec):
        if hardware.measured_bandwidth_reference:
            raise ValueError("the measured bandwidth reference cannot be counted as specification coverage")
        hardware = hardware.rated_bandwidth_view()
    check_dram_demand = method == "operator_roofline" and isinstance(hardware, HWSpec) and not hardware.has_rated_dram_bandwidth
    results = []
    no_op_locations = []
    for location, request in requests:
        if method == "operator_roofline" and logical_dense_request(request, hardware):
            try:
                spec, _ = logical_dense_prediction(request, hardware, location=location)
            except MissingHardwareParameter as exc:
                results.append(KernelCoverage(location, None, None, exc))
                continue
            results.append(KernelCoverage(location, ResolvedKernel(spec, None),
                CostModelBinding("dense_peak", "dense_peak", "logical dense matrix operands"), None))
            continue
        if isinstance(request, KernelSpec) and request.hardware_id != hardware.hardware_id:
            raise ValueError(f"{location} hardware differs from the preflight HWSpec")
        try:
            if isinstance(request, KernelSpec):
                selection = KernelSelection((identify_kernel(request, hardware),), ((),))
                deployment = None
            else:
                require_request_compute(request, hardware, compute, location=location)
                selection = resolve_kernel(request, hardware, location=location)
                deployment = request.deployment
        except Unsupported as exc:
            results.append(KernelCoverage(location, None, None, exc.at(location, compute=compute)))
            continue
        if not selection.calls:
            no_op_locations.append(location)
        for index, selected in enumerate(selection.calls):
            call_location = location if len(selection.calls) == 1 else f"{location}/{index}"
            spec = selected.spec
            if _has_prepared_bf16_expert_reference(spec, hardware):
                stages = select_prepared_bf16_expert_stages(spec, hardware)
                results.extend(preflight_kernels(
                    ((f"{call_location}/{role}", child) for role, child in stages), hardware, compute).calls)
                continue
            launches = selected.source_launches
            try:
                binding = _select_cost_model_binding(selected, hardware, compute, location=call_location,
                                                deployment=deployment)
            except Unsupported as exc:
                results.append(KernelCoverage(call_location, selected, None, exc, launches))
            else:
                if _is_index_reuse(spec):
                    no_op_locations.append(call_location)
                    continue
                stage_failures = tuple(_source_plan_failures(spec, hardware, binding, compute,
                    call_location, deployment, launches))
                if not stage_failures and (check_dram_demand
                        or binding.needs_rated_dram_check(hardware, compute)):
                    # A binding alone cannot tell whether this invocation has
                    # any external traffic. Use its actual resource calculation
                    # for incomplete specifications, including zero-work cases.
                    from astermind.engine.compute.uni3sim.src.kernel.kernel_base import predict
                    try:
                        predict(spec, hardware, compute, location=call_location)
                    except Unsupported as exc:
                        results.append(KernelCoverage(call_location, selected, None, exc, launches))
                        continue
                first_failure = stage_failures[0][1] if stage_failures else None
                results.append(KernelCoverage(call_location, selected, binding, first_failure, launches, stage_failures))
    return Preflight(tuple(results), tuple(no_op_locations)).for_compute(compute)


def derived_graph_token_attributes(
    parent: KernelSpec,
    physical_shape: Mapping[str, int],
) -> dict[str, object]:
    """Carry a parent's graph domain into a generated physical helper.

    Lowering expands one graph-attributed operation into source-defined
    metadata, copy, and reduction kernels.  Those helpers execute on a
    physical captured buffer, so their own shape remains physical; retaining
    the parent domain prevents the helper from silently becoming a
    single-token-domain KernelSpec.
    """

    if parent.kind is KernelType.FLASH_ATTN:
        names = (
            "model_input_q_lens", "model_input_kv_lens",
            "graph_runtime_mode",
        )
        present = tuple(name for name in names if name in parent.attributes)
        if not present:
            return {}
        if present != names:
            raise ValueError(
                "FLASH_ATTN helper graph token domains are incomplete: "
                f"present={present!r}")
        if "q_lens" not in parent.attributes:
            raise ValueError("FLASH_ATTN helper has no logical request lengths")
        logical_tokens = sum(parent.attributes["q_lens"])
        model_input_tokens = sum(parent.attributes["model_input_q_lens"])
        runtime_mode = parent.attributes["graph_runtime_mode"]
        if model_input_tokens < logical_tokens:
            raise ValueError(
                "FLASH_ATTN helper model-input tokens cannot shrink work")
        return {
            "graph_logical_tokens": logical_tokens,
            "graph_model_input_tokens": model_input_tokens,
            "graph_runtime_mode": runtime_mode,
            "model_input_shape": dict(physical_shape),
        }
    names = (
        "graph_logical_tokens", "graph_model_input_tokens",
        "graph_runtime_mode", "model_input_shape",
    )
    present = tuple(name for name in names if name in parent.attributes)
    if not present:
        return {}
    if present != names:
        raise ValueError(
            "generated helper graph token domains are incomplete: "
            f"present={present!r}")
    return {
        "graph_logical_tokens": parent.attributes["graph_logical_tokens"],
        "graph_model_input_tokens": parent.attributes[
            "graph_model_input_tokens"],
        "graph_runtime_mode": parent.attributes["graph_runtime_mode"],
        "model_input_shape": dict(physical_shape),
    }


def _block_fp8_input_quant_specs(
        main: KernelSpec, selection_shape: Mapping[str, int],
        hardware_id: str, hardware) -> tuple[KernelSpec, ...]:
    """The separate activation quantiser launched before a block-FP8 GEMM."""

    element_count = (
        selection_shape["b"] * selection_shape["m"] * selection_shape["k"])
    quant_launch = select_block_fp8_input_quant_launch(
        hardware_id, main.launch, element_count, hardware)
    if quant_launch is None:
        return ()
    shape = {"element_count": element_count}
    return (KernelSpec(
        kind=KernelType.VECTOR,
        hardware_id=hardware_id,
        shape=shape,
        dtype=main.dtype,
        variant=quant_launch.execution_variant,
        launch=quant_launch,
        attributes={
            "group_size": PER_TOKEN_GROUP_QUANT_GROUP_SIZE,
            **derived_graph_token_attributes(main, shape),
        },
    ),)


def bind_vllm_group_fp8_source_specs(specs, columns, source_attributes, deepgemm_hardware, *, version):
    """Bind versioned activation producers and the shared SM90 scale alignment."""
    if version not in ("vllm_0_27_1", "vllm_0_30_0"):
        raise ValueError("unknown vLLM block FP8 source")
    v3 = version == "vllm_0_27_1"
    if v3 and (deepgemm_hardware is None or not deepgemm_hardware.supports_source_contract(
            "vllm_0_27_1_dynamic_block_fp8") or source_attributes["model_execution_version"] != version):
        raise ValueError("0.27.1 block FP8 requires its matched SM90 source")
    result = []
    for spec in specs:
        if spec.kind is not KernelType.VECTOR or spec.variant != "fp8_group_quant":
            result.append(spec)
            continue
        shape = {**spec.shape, "columns": columns, "rows": spec.shape["element_count"] // columns}
        if v3 or (deepgemm_hardware is not None and "source_quant_input_contiguous" in source_attributes
                and source_attributes["source_quant_input_contiguous"] is True):
            if v3:
                stride = source_attributes["source_quant_row_stride"]
                if source_attributes["source_quant_input_contiguous"] is not (stride == columns):
                    raise ValueError("quantizer contiguity disagrees with its physical row stride")
                launch = source_launch_function(spec.hardware_id, "select_vllm027_group_quant_launch")(shape, stride)
            else:
                launch = select_vllm030_deepgemm_input_quant_launch(spec.hardware_id, shape, deepgemm_hardware)
            result.append(replace(spec, shape=shape, launch=launch))
            # The quantizer publishes (1,M)-strided FP32 scales. SM90
            # fp8_gemm_nt aligns its activation scale before the 1d2d launch.
            rows, groups = shape["rows"], columns // 128
            align = source_launch_function(spec.hardware_id, "select_deepgemm_scale_alignment_launch")(rows, groups)
            if align is not None:
                result.append(KernelSpec(KernelType.VECTOR, spec.hardware_id, dtype="fp32", variant="gather",
                    shape={"rows": rows, "hidden": groups, "element_count": rows * groups},
                    attributes={"deepgemm_scale_alignment": True, "materialized_output": True,
                        "index_count": 0, "index_bytes": 4, "scattered": False, "gather_factor": 1},
                    launch=align))
        else:
            # A strided input can select Triton. Legacy logical nodes with
            # unspecified input layout cannot identify the CUDA template.
            result.append(replace(spec, shape=shape, launch=None,
                attributes={**spec.attributes, "source_program": "vllm_0_30_group_fp8_fp32_scales"},
                execution_support="unsupported", unsupported_reason="launch_selector_unavailable"))
    return tuple(result)


def expand_gemm_launches(
        main: KernelSpec, selection_shape: Mapping[str, int],
        selection_variant: str,
        selection_attributes: Mapping[str, object],
        hardware_id: str, hardware):
    if main.launch is None:
        return (main,)
    return (
        _block_fp8_input_quant_specs(main, selection_shape, hardware_id, hardware)
        + _gemm_main_and_reducer_specs(
            main, selection_shape, selection_variant, selection_attributes,
            hardware_id, hardware))


def _gemm_main_and_reducer_specs(
        main: KernelSpec, selection_shape: Mapping[str, int],
        selection_variant: str,
        selection_attributes: Mapping[str, object],
        hardware_id: str, hardware):
    selected = identify_kernel(main)
    if selected.implementation is not None and selected.implementation.reduction == "intra_cluster":
        return (main,)
    if selected.implementation is CUDA129_EXTERNAL_BF16:
        reducer_launch = select_gemm_reducer_launch(hardware_id, selection_shape,
            main.dtype, selection_variant, selection_attributes, hardware=hardware)
        if reducer_launch is None:
            raise ValueError("legacy BF16 aggregate requires its observed separate reducer")
        reducer = KernelSpec(kind=KernelType.VECTOR, hardware_id=hardware_id,
            shape={"element_count": selection_shape["b"] * selection_shape["m"] * selection_shape["n"]},
            dtype=main.dtype, variant="gemm_reduce", launch=reducer_launch,
            attributes={"split_k": int(main.launch.parameters["modeled_split_k"]),
                "source_gemm_shape": {name: selection_shape[name] for name in ("b", "m", "n", "k")}})
        return main, reducer
    if main.launch.algorithm == "h200_vllm030_torch213_fp16_external_aggregate_gemm":
        reducer_launch = select_gemm_reducer_launch(hardware_id, selection_shape,
            main.dtype, selection_variant, selection_attributes, hardware=hardware)
        if reducer_launch is None:
            raise ValueError("external aggregate main requires its separate source reducer launch")
        reducer = KernelSpec(kind=KernelType.VECTOR, hardware_id=hardware_id,
            shape={"element_count": selection_shape["b"] * selection_shape["m"] * selection_shape["n"]},
            dtype=main.dtype, variant="gemm_reduce", launch=reducer_launch,
            attributes={"split_k": int(main.launch.parameters["modeled_split_k"]),
                "source_gemm_runtime": main.attributes["source_gemm_runtime"],
                "source_gemm_shape": {name: selection_shape[name] for name in ("b", "m", "n", "k")}})
        return main, reducer
    tiling = main.launch.tiling
    if tiling is None:
        if main.variant == "moe_router":
            if main.launch.parameters["split_k_partial_bytes_per_element"] == 0:
                return (main,)
            reducer_launch = select_gemm_reducer_launch(hardware_id, selection_shape,
                main.dtype, selection_variant, selection_attributes, hardware=hardware)
            if reducer_launch is None:
                raise NotImplementedError("router GEMM external partials require the observed reducer launch")
            shape = {"element_count": selection_shape["b"] * selection_shape["m"] * selection_shape["n"]}
            return main, KernelSpec(KernelType.VECTOR, hardware_id, shape, main.dtype,
                reducer_launch.execution_variant, launch=reducer_launch,
                # The observation does not establish the actual split count.
                attributes={"split_k": 2, **derived_graph_token_attributes(main, shape)})
        if (main.hardware_id == hardware_id
                and HWSpec.source_contract_supported("h200_partial_source_programs", hardware_id)
                and main.launch.algorithm in ("h200_cublaslt129_injected_gemm",
                    "h200_vllm030_torch213_fp16_observed_gemm")
                and main.variant == "gemm" and main.dtype in ("bf16", "fp16") and main.shape["b"] == 1
                and main.attributes["output_dtype"] in (None, main.dtype)):
            # The observed ordinary call already contains its whole result.
            # A partial-output main still needs unknown split/reducer facts;
            # do not turn that missing consumer into an omitted zero service.
            if main.launch.parameters["split_k_partial_bytes_per_element"] != 0.0:
                raise NotImplementedError("grid-only GEMM external reduction requires actual split/reducer facts")
            return (main,)
        if main.launch.execution_variant == "gemv":
            return (main,)
        raise ValueError("production GEMM launch must declare tiling")
    if tiling.split_k is None:
        raise ValueError("production GEMM launch must declare split_k")
    if tiling.split_k == 1:
        return (main,)
    reducer_launch = select_gemm_reducer_launch(
        hardware_id, selection_shape, main.dtype, selection_variant,
        selection_attributes, hardware=hardware)
    if reducer_launch is None:
        return (main,)
    reducer = KernelSpec(
        kind=KernelType.VECTOR,
        hardware_id=hardware_id,
        shape={
            "element_count": (
                selection_shape["b"]
                * selection_shape["m"]
                * selection_shape["n"]),
        },
        dtype=main.dtype,
        variant=reducer_launch.execution_variant,
        launch=reducer_launch,
        attributes={
            "split_k": tiling.split_k,
            **derived_graph_token_attributes(
                main,
                {"element_count": (
                    selection_shape["b"]
                    * selection_shape["m"]
                    * selection_shape["n"]),
                },
            ),
        },
    )
    return main, reducer


def _flash_attn_main_and_attributes(request: KernelRequest, hardware):
    """Select from canonical inputs and keep the backend ABI for actual work."""

    selection_attributes = {**request.deployment, **request.attributes}
    model_input_fields = {"model_input_q_lens", "model_input_kv_lens"}
    present_model_input_fields = model_input_fields & set(
        selection_attributes)
    if present_model_input_fields:
        if (present_model_input_fields != model_input_fields
                or "graph_runtime_mode" not in selection_attributes):
            raise ValueError(
                "FLASH_ATTN graph domains must be complete before launch "
                f"selection: present={sorted(present_model_input_fields)}")
        # vLLM-Ascend re-derives the FIA launch at every FULL-graph replay
        # via ``update_graph_params`` with the runtime ``seq_lens_list``:
        # real requests keep their logical lengths and the padded slots are
        # zero-filled (``model_runner_v1.py:732-734``).  Publish the logical
        # request lengths alongside the captured slot arrays so hardware
        # launch selectors can reflect that replay ABI.  The keys are inert
        # for selectors that do not consume them.
        selection_attributes["graph_logical_q_lens"] = tuple(
            selection_attributes["q_lens"])
        selection_attributes["graph_logical_kv_lens"] = tuple(
            selection_attributes["kv_lens"])
        selection_attributes["q_lens"] = tuple(
            selection_attributes["model_input_q_lens"])
        selection_attributes["kv_lens"] = tuple(
            selection_attributes["model_input_kv_lens"])
    selection_attributes["is_decode"] = request.variant.lower() == "decode"
    execution = normalize_flash_attn_execution_attributes(
        hardware.hardware_id, _flash_attn_execution_shape(request), selection_attributes)
    # The launch selector itself normalizes canonical causal=False for MACA
    # FlashMLA. Only the actual kernel and its helpers consume causal=True.
    attributes = request.attributes
    if "causal" in attributes and attributes["causal"] != execution["causal"]:
        attributes = {**attributes, "causal": execution["causal"]}
    main = _select_single_kernel_spec(replace(request, attributes=attributes,
        deployment=selection_attributes), hardware)
    return main, selection_attributes, execution


def _flash_attn_execution_shape(request):
    return request.shape if request.execution_shape is None else request.execution_shape


def select_flash_attention_main(request: KernelRequest, hardware) -> KernelSpec:
    """Bind just the main submission of an explicit FlashAttention call."""
    return _flash_attn_main_and_attributes(request, hardware)[0]


def select_partial_flash_attention_spec(request: KernelRequest, hardware) -> KernelSpec | None:
    """Resolve the existing partial FA3 main when the caller owns no auxiliary launch facts."""
    if request.kind is not KernelType.FLASH_ATTN:
        raise ValueError("partial attention selection requires FlashAttention semantics")
    launch = select_source_flash_attn_partial_launch(hardware.hardware_id,
        _flash_attn_execution_shape(request), request.dtype, request.variant, request.deployment, hardware)
    if launch is None:
        return None
    return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype,
        request.variant, attributes=request.attributes, launch=launch)


def select_fa3_gqa_specs(request: KernelRequest, hardware) -> tuple[KernelSpec, ...]:
    """Bind the FA3 implementation and submissions from the caller's operands."""
    if request.kind is not KernelType.FLASH_ATTN or request.variant not in ("prefill", "decode"):
        raise ValueError("FA3 GQA selection requires prefill or decode attention semantics")
    deployment = request.deployment
    metadata_only = deployment["fa3_gqa_metadata_only"]
    if type(metadata_only) is not bool:
        raise ValueError("FA3 GQA metadata ownership requires an explicit bool")
    specs = select_fa3_gqa_forward_specs(hardware, request.shape, request.dtype, request.attributes,
        page_size=deployment["fa3_gqa_page_size"], num_splits=deployment["fa3_gqa_num_splits"],
        scheduler_metadata_precomputed=deployment["fa3_gqa_scheduler_metadata_precomputed"])
    if metadata_only:
        if specs[0].variant != "fa3_prepare_varlen":
            raise ValueError("FA3 metadata producer requires its prepare submission")
        return (specs[0],)
    return specs


def select_fa3_mla_specs(request: KernelRequest, hardware) -> tuple[KernelSpec, ...]:
    """Bind the FA3 MLA provider and its prepared metadata dependency."""
    if request.kind is not KernelType.FLASH_ATTN or request.variant not in ("mla_prefill", "mla_decode"):
        raise ValueError("FA3 MLA selection requires expanded prefill or absorbed decode semantics")
    prepared = request.deployment["fa3_mla_scheduler_metadata_precomputed"]
    decode = request.variant == "mla_decode"
    if decode:
        if (set(request.deployment) != {"fa3_mla_scheduler_metadata_precomputed", "fa3_mla_page_size",
                "model_execution_version", "source_batch_invariant"}
                or set(request.attributes) != {"q_lens", "kv_lens", "kv_layout", "kv_dist", "causal",
                    "full_cuda_graphs", "max_cudagraph_capture_size"}):
            raise ValueError("FA3 MLA decode requires explicit eager page and scheduler inputs")
        page = request.deployment["fa3_mla_page_size"]
        version = request.deployment["model_execution_version"]
        if (version != "vllm_0_30_0" and not (version == "vllm_0_27_1"
                    and request.shape["num_query_heads"] == 16 and max(request.attributes["q_lens"]) == 1)
                or hardware.is_specification_projection
                or not has_fa3_mla_model_source(hardware, version) or prepared is not True
                or type(page) is not int or page <= 0 or page % 16
                or request.deployment["source_batch_invariant"] is not False
                or request.attributes["kv_dist"] != "uniform" or request.attributes["full_cuda_graphs"] is not False
                or type(request.attributes["max_cudagraph_capture_size"]) is not int
                or request.attributes["max_cudagraph_capture_size"] != 0 or request.execution_shape is not None):
            raise ValueError("FA3 MLA decode requires the versioned eager caller, AOT packet and compatible pages")
    return select_fa3_mla_forward_specs(hardware, request.shape, request.dtype, request.variant,
        request.attributes, scheduler_metadata_precomputed=prepared, page_size=page if decode else None)


def select_flash_attention_specs(request: KernelRequest, hardware):
    """Resolve backend-owned partition, setup, main, reduction and copies."""
    hardware_id = hardware.hardware_id
    facts = {**request.deployment, **request.attributes}
    # The backend partitions the request ABI it is called with: the padded
    # model-input requests inside a FULL Graph replay (vLLM pads attention
    # metadata only there), the logical requests otherwise.
    if ("graph_runtime_mode" in facts
            and facts["graph_runtime_mode"] == "FULL"
            and "model_input_q_lens" in facts):
        q_lens = tuple(facts["model_input_q_lens"])
        kv_lens = tuple(facts["model_input_kv_lens"])
    else:
        q_lens = tuple(facts["q_lens"])
        kv_lens = tuple(facts["kv_lens"])
    parts = select_flash_attn_forward_partition(
        hardware_id, _flash_attn_execution_shape(request), request.variant,
        {**facts, "q_lens": q_lens, "kv_lens": kv_lens})
    if not parts:
        return _whole_flash_attn_specs(
            request, hardware, output_fill_rows=None)
    # The backend runs the call as several pathways over disjoint request
    # subsets, each on its own requests, then (when the backend allocates a
    # fresh result) slice-assigns that result into the shared output buffer.
    # The output buffer belongs to the whole call: it is zero-filled once,
    # ahead of every pathway, over all of the call's query rows.  The first
    # pathway carries that fill; the others share the buffer and emit none.
    call_rows = sum(q_lens)
    specs = []
    for position, part in enumerate(parts):
        part_q_lens = tuple(q_lens[index] for index in part.request_indexes)
        part_kv_lens = tuple(kv_lens[index] for index in part.request_indexes)
        attributes = {
            name: value for name, value in facts.items()
            if name not in ("model_input_q_lens", "model_input_kv_lens")
        }
        attributes.update({
            "q_lens": part_q_lens,
            "kv_lens": part_kv_lens,
            "flash_attn_forward_role": part.role,
        })
        logical_attributes = {
            name: value for name, value in request.attributes.items()
            if name not in ("model_input_q_lens", "model_input_kv_lens", "graph_runtime_mode")
        }
        logical_attributes.update(q_lens=part_q_lens, kv_lens=part_kv_lens)
        part_request = replace(
            request,
            shape={
                **request.shape,
                "batch": len(part_q_lens),
                "q_len": max(part_q_lens),
                "kv_len": max(part_kv_lens),
            },
            variant=part.variant,
            attributes=logical_attributes,
            deployment=attributes,
            execution_shape=None,
        )
        specs.extend(_whole_flash_attn_specs(
            part_request, hardware,
            output_fill_rows=call_rows if position == 0 else 0))
        if part.output_copy_launch is not None:
            if (part.output_copy_launch.algorithm
                    != "native_d2d_flash_attention_copy"):
                raise ValueError(
                    "FlashAttention pathway output copy must be the native "
                    "D2D FlashAttention copy")
            if request.dtype != "bf16":
                raise ValueError(
                    "FlashAttention pathway output copy supports bf16 only")
            specs.append(KernelSpec(
                kind=KernelType.MEMCPY,
                hardware_id=hardware_id,
                transfer=PhysicalTransferConfig(
                    algorithm="native_d2d_flash_attention_copy",
                    bytes=part.output_copy_elements * 2,
                    direction="d2d",
                    link="dram",
                ),
            ))
    return tuple(specs)


def _whole_flash_attn_specs(
        request: KernelRequest, hardware,
        output_fill_rows: int | None):
    """Lower one backend FlashAttention invocation.

    ``output_fill_rows`` is ``None`` for a call lowered whole, whose output
    fill covers its own execution shape; a pathway of a partitioned call
    passes the query rows of the whole call it zero-fills, or ``0`` when an
    earlier pathway of the same call already carries that fill.
    """

    hardware_id = hardware.hardware_id
    facts = {**request.deployment, **request.attributes}
    execution_shape = _flash_attn_execution_shape(request)
    main, selection_attributes, execution_attributes = _flash_attn_main_and_attributes(request, hardware)
    tiling = main.launch.tiling
    if tiling is None or tiling.num_kv_splits is None:
        raise ValueError("FLASH_ATTN launch must declare num_kv_splits")
    splits = tiling.num_kv_splits
    setup_specs = tuple(
        KernelSpec(
            kind=KernelType.VECTOR,
            hardware_id=hardware_id,
            shape=selection.shape,
            dtype=selection.dtype,
            variant=selection.variant,
            launch=selection.launch,
            attributes={
                **selection.attributes,
                **derived_graph_token_attributes(main, selection.shape),
            },
        )
        for selection in select_flash_attn_setup_launches(
            hardware_id, execution_shape, main.dtype, main.variant,
            execution_attributes, hardware)
    )
    compute_specs = [main]
    if splits > 1:
        combine_launch = select_launch_config(
            hardware_id, KernelType.FLASH_ATTN, execution_shape, main.dtype,
            "combine", {**selection_attributes, "num_kv_splits": splits}, hardware=hardware)
        compute_specs.append(KernelSpec(
            kind=KernelType.FLASH_ATTN,
            hardware_id=hardware_id,
            shape=main.shape,
            dtype=main.dtype,
            variant="combine",
            launch=combine_launch,
            attributes=main.attributes,
        ))

    def buffer_spec(dtype: str, elements: int, launch, *, copy: bool) -> KernelSpec:
        if copy and launch.algorithm == "native_d2d_flash_attention_copy":
            dtype_bytes = {"bf16": 2, "float32": 4}
            if dtype not in dtype_bytes:
                raise ValueError(
                    f"unsupported native FlashAttention copy dtype: {dtype!r}")
            # A native copy launch is a physical D2D transfer rather than a
            # Vector compute kernel.  The selector's element count is the
            # source-defined output view: one read and one write per value.
            return KernelSpec(
                kind=KernelType.MEMCPY,
                hardware_id=hardware_id,
                transfer=PhysicalTransferConfig(
                    algorithm="native_d2d_flash_attention_copy",
                    bytes=elements * dtype_bytes[dtype],
                    direction="d2d",
                    link="dram",
                ),
            )
        shape = {"element_count": elements}
        return _selected_vector_spec(
            hardware_id, shape, dtype, "elementwise", launch,
            attributes={
                "reads": int(copy),
                "writes": 1,
                "operation": "copy" if copy else "fill",
                **derived_graph_token_attributes(main, shape),
            },
        )

    # The backend-owned output buffer zero-fill (vLLM Attention.forward
    # use_output branch) runs before the framework copies that surround the
    # captured FA invocation, on the same normalized padded execution shape.
    if output_fill_rows is None:
        fill_shape = execution_shape
    else:
        # One row per query token of the whole call.
        fill_shape = {**execution_shape, "batch": output_fill_rows, "q_len": 1}
    source_managed_buffers = ("source_component" in facts
        and facts["source_component"] == "symbolic_gqa_mathematical")
    legacy_cuda_buffers = (source_managed_buffers
        and "source_model_execution_version" in facts
        and facts["source_model_execution_version"] == "vllm_0_11_0")
    # Source versions own different buffer programs: vLLM0.11 allocates
    # zeros in Attention.forward, and its existing FA2 native model includes
    # the wrapper copies. Newer source profiles use their declared buffers.
    if legacy_cuda_buffers:
        source_rows = facts["source_output_rows"]
        if type(source_rows) is not int or source_rows < sum(facts["q_lens"]):
            raise ValueError("vLLM0.11 output fill requires its complete physical query rows")
        fill_shape = {**execution_shape, "batch": source_rows, "q_len": 1}
    output_fills = () if output_fill_rows == 0 or (source_managed_buffers and not legacy_cuda_buffers) else tuple(
        buffer_spec(dtype, elements, launch, copy=False)
        for dtype, elements, launch in select_flash_attn_output_fill_launches(
            hardware_id, fill_shape, main.dtype, execution_attributes,
            hardware))
    # MetaX0.24 allocates an empty frontend output, but its decode backend
    # returns a fresh result and assigns it into that output. This copy is
    # independent of the removed frontend zero-fill and Q/K norm copies.
    source_backend_copies = legacy_cuda_buffers or (source_managed_buffers
        and facts["source_model_execution_version"] == "vllm_0_24_0")
    copy_launches = () if (source_managed_buffers and not source_backend_copies) else select_flash_attn_copy_launches(
        # A framework copy surrounds the physical captured FA invocation.
        # Keep its selector on the same normalized execution ABI as main,
        # setup, and combine: q_lens/kv_lens here describe the captured
        # request slots, never the logical active-row workload.
        hardware_id, main.shape, execution_attributes, hardware)
    before = tuple(
        buffer_spec(dtype, elements, launch, copy=True)
        for position, dtype, elements, launch in copy_launches
        if position == "before")
    after = tuple(
        buffer_spec(dtype, elements, launch, copy=True)
        for position, dtype, elements, launch in copy_launches
        if position == "after")

    # vLLM-Ascend's ``Attention.forward`` performs source-visible TensorMove
    # assignments around the fused FIA call.  CANN's FIA selector does not
    # expose those framework moves, so the workload builder carries the
    # source-authored logical/physical row plan and 910B materializes it here.
    # This is intentionally a discrete source contract; no serving duration
    # or residual correction participates in the launch choice.
    source_copies = ()
    if (hardware.kernel_memory_model == "npu_tile"
            and hardware.aic_aiv_separated
            and "source_output_copy_plan" in facts):
        source_copy_plan = facts["source_output_copy_plan"]
        if (not isinstance(source_copy_plan, tuple)
                or not source_copy_plan
                or any(role not in ("logical", "physical")
                       for role in source_copy_plan)):
            raise ValueError(
                "910B FlashAttention source_output_copy_plan must contain "
                "logical/physical roles")
        q_lens = facts["q_lens"]
        model_input_q_lens = (
            facts["model_input_q_lens"]
            if "model_input_q_lens" in facts else q_lens)
        if (not isinstance(q_lens, tuple)
                or not isinstance(model_input_q_lens, tuple)):
            raise ValueError(
                "910B FlashAttention output-copy row domains must be tuples")
        logical_rows = sum(q_lens)
        physical_rows = sum(model_input_q_lens)
        if logical_rows <= 0 or physical_rows < logical_rows:
            raise ValueError(
                "910B FlashAttention output-copy rows are inconsistent")
        hidden = request.shape["num_query_heads"] * request.shape["head_dim"]
        selection_attributes = {
            "operation": "copy",
            "reads": 1,
            "writes": 1,
            "launch_strategy": facts["launch_strategy"],
        }
        copy_attributes = {
            "operation": "copy",
            "reads": 1,
            "writes": 1,
        }
        generated = []
        for role in source_copy_plan:
            rows = logical_rows if role == "logical" else physical_rows
            shape = {"element_count": rows * hidden}
            launch = select_launch_config(
                hardware_id,
                KernelType.VECTOR,
                shape,
                request.dtype,
                "elementwise",
                selection_attributes,
                hardware=hardware,
            )
            generated.append(KernelSpec(
                kind=KernelType.VECTOR,
                hardware_id=hardware_id,
                shape=shape,
                dtype=request.dtype,
                variant=launch.execution_variant,
                launch=launch,
                attributes={
                    **copy_attributes,
                    **derived_graph_token_attributes(main, shape),
                },
            ))
        source_copies = tuple(generated)
    return (setup_specs + output_fills + before + tuple(compute_specs)
            + after + source_copies)


def select_mla_attention_specs(request: KernelRequest, hardware):
    """Select the target MLA main and its external split-KV reducer."""
    if request.kind is not KernelType.FLASH_ATTN:
        raise ValueError("MLA selection requires FlashAttention semantics")
    if request.variant not in (
            "mla_prefill", "mla_decode", "mla_absorbed_prefill"):
        raise ValueError(
            f"unknown target MLA attention variant: {request.variant!r}")
    attributes = {
        name: request.attributes[name]
        for name in (
            "causal", "kv_layout", "kv_dist", "q_lens", "kv_lens",
            "full_cuda_graphs", "max_cudagraph_capture_size")
    }
    if "attention_backend" in request.attributes:
        attributes["attention_backend"] = request.attributes["attention_backend"]
    if "return_softmax_lse" in request.attributes:
        attributes["return_softmax_lse"] = request.attributes["return_softmax_lse"]
    graph_fields = (
        "graph_logical_tokens", "graph_model_input_tokens",
        "graph_runtime_mode")
    present_graph_fields = tuple(
        name for name in graph_fields if name in request.attributes)
    if present_graph_fields:
        if present_graph_fields != graph_fields:
            raise ValueError(
                "target MLA graph token domain is incomplete: "
                f"present={present_graph_fields!r}")
        if request.variant != "mla_decode":
            raise ValueError("only MLA decode carries a graph token domain")
        # Padded requests (query 0, seq_len 0) add no attention work; the
        # KernelSpec keeps the logical requests and the replay domain.
        attributes.update({name: request.attributes[name]
                           for name in graph_fields})
    main = select_kernel_spec(replace(request, attributes=attributes), hardware)
    if request.variant in ("mla_prefill", "mla_absorbed_prefill") or main.launch is None:
        return (main,)
    tiling = main.launch.tiling
    if tiling is None or tiling.num_kv_splits is None:
        raise ValueError("A800 MLA decode launch must declare KV splits")
    if tiling.num_kv_splits == 1 and main.launch.algorithm != "vllm_triton_grouped_mla_decode":
        return (main,)
    combine_shape = {
        "batch": request.shape["batch"],
        "q_len": request.shape["q_len"],
        "kv_len": request.shape["kv_len"],
        "head_dim": request.shape["v_head_dim"],
        "num_query_heads": request.shape["num_query_heads"],
        "num_kv_heads": 1,
    }
    combine_attributes = {
        **{name: attributes[name] for name in (
            "causal", "kv_layout", "kv_dist", "q_lens", "kv_lens")},
        "fa_ksteps": None,
        "fa_eff_mfrac": 1.0,
        "num_kv_splits": tiling.num_kv_splits,
    }
    combine_selection_attributes = dict(combine_attributes)
    if present_graph_fields:
        combine_selection_attributes.update(
            {name: request.attributes[name] for name in graph_fields})
    combine = select_kernel_spec(KernelRequest(
        KernelType.FLASH_ATTN, "combine", combine_shape, request.dtype,
        attributes={
            **{name: combine_attributes[name]
               for name in (
                   "causal", "kv_layout", "kv_dist", "fa_ksteps",
                   "fa_eff_mfrac", "q_lens", "kv_lens")},
            **({"graph_runtime_mode": request.attributes["graph_runtime_mode"]}
               if present_graph_fields else {}),
        },
        deployment=combine_selection_attributes,
    ), hardware)
    return main, combine


def select_eager_attention_specs(request: KernelRequest, hardware):
    """Select QK, softmax and PV launches and preserve their serial dependencies."""
    if request.kind is not KernelType.EAGER_ATTN or request.variant != "decomposed":
        raise ValueError("eager attention selection requires decomposed attention semantics")
    hardware_id = hardware.hardware_id
    required = ("batch", "q_len", "kv_len", "head_dim", "num_query_heads")
    missing = [name for name in required if name not in request.shape]
    if missing:
        raise ValueError(f"eager attention missing shape fields: {missing}")
    b = request.shape["batch"]
    h = request.shape["num_query_heads"]
    q = request.shape["q_len"]
    kv = request.shape["kv_len"]
    d = request.shape["head_dim"]
    shapes = (
        {"b": b * h, "m": q, "n": kv, "k": d},
        {"element_count": b * h * q * kv},
        {"b": b * h, "m": q, "n": d, "k": kv},
    )
    result = []
    common_attributes = dict(request.deployment)
    if "launch_strategy" not in common_attributes:
        raise ValueError(
            "eager attention lowering requires explicit launch_strategy")
    for name in ("tensor_parallel_size", "expert_parallel_size"):
        if name not in common_attributes:
            raise ValueError(
                f"eager attention lowering requires explicit {name}")
    for index, (kind, shape, variant) in enumerate((
        (KernelType.GEMM, shapes[0], "gemm"),
        (KernelType.VECTOR, shapes[1], "softmax"),
        (KernelType.GEMM, shapes[2], "gemm"),
    )):
        selection_attributes = dict(common_attributes)
        if index in (0, 2):
            selection_attributes.update({
                "a_layout": "row_major",
                "b_layout": "row_major",
                "c_layout": "row_major",
                "trans_a": False,
                "trans_b": index == 0,
                "epilogue": "none",
                "has_bias": False,
                "position": (
                    "attention_qk" if index == 0 else "attention_pv"),
            })
        spec = select_kernel_spec(KernelRequest(kind, variant, shape, request.dtype,
            deployment=selection_attributes), hardware)
        if kind is KernelType.GEMM:
            result.extend(expand_gemm_launches(
                spec, shape, variant, selection_attributes,
                hardware_id, hardware))
        elif kind is KernelType.VECTOR:
            result.append(spec)
        else:
            raise ValueError(
                f"unhandled eager-attention kernel kind: {kind.value}")
    return tuple(result)


def _is_c128_finish(request):
    return (request.kind is KernelType.KV_CACHE and request.variant == "dsv4_compressed_state_cache"
        and request.shape["compress_ratio"] == 128
        and ("finish_stage" not in request.attributes or request.attributes["finish_stage"] is None))


def select_c128_finish_specs(request: KernelRequest, hardware):
    """Bind both native launches and keep the FP32 scratch handoff explicit."""
    if not _is_c128_finish(request):
        raise ValueError("C128 composite requires the unsplit finish semantics")
    specs = []
    for stage, shape, dtype in dsv4_c128_stage_operands(request.shape, request.dtype, request.attributes):
        selection_shape = request.execution_shape
        attributes = {**request.attributes, "finish_stage": stage}
        if selection_shape is not None:
            selection_shape = {**selection_shape, "element_count": shape["element_count"]}
            if stage == "compress":
                selection_shape["dtype_bytes"] = 4
            if "model_input_shape" in attributes:
                attributes["model_input_shape"] = selection_shape
        specs.append(select_kernel_spec(replace(request,
            shape=shape, dtype=dtype, attributes=attributes, execution_shape=selection_shape,
            deployment={**request.deployment, "finish_stage": stage}), hardware))
    return tuple(specs)



def select_fused_moe_specs(request: KernelRequest, hardware):
    """Bind the dispatch, expert GEMMs and their source-owned auxiliaries."""
    from astermind.engine.compute.uni3sim.src.kernel.fused_moe_physical_specs import build_fused_moe_physical_specs

    if request.kind is not KernelType.FUSED_MOE or request.variant != "routed_experts":
        raise ValueError("FusedMoE recipe selection requires routed expert semantics")
    deployment = request.deployment
    if ({"bf16_expert_model", "source_component", "model_execution_version", "expert_parallel_size"} <= deployment.keys()
            and deployment["bf16_expert_model"] == "triton_reference"
            and deployment["source_component"] == "symbolic_unquantized_experts"
            and deployment["model_execution_version"] == "vllm_0_30_0"
            and request.dtype == "bf16" and deployment["expert_parallel_size"] == 2
            and hardware.prepared_moe_operand_resources is not None):
        if ("source_moe_implementation" in deployment
                and deployment["source_moe_implementation"] != "modular_triton"):
            raise ValueError("the prepared BF16 reference requires modular TritonExperts")
        deployment = torch213_wrapper_attributes(hardware.hardware_id, deployment)
        deployment["source_moe_implementation"] = "modular_triton"
    specs = build_fused_moe_physical_specs(
        hardware_id=hardware.hardware_id, shape=request.shape, selection_shape=request.execution_shape,
        dtype=request.dtype, prediction_attributes=request.attributes,
        selection_attributes=deployment, hardware=hardware)
    return _with_fused_moe_input_quant_specs(specs, hardware.hardware_id, hardware)


def select_prepared_expert_source_launches(shape, dtype, attributes, hardware, *, reference=None,
                                           source_version="vllm_0_30_0"):
    """Select a source recipe over weights and previously prepared router outputs."""
    if reference in ("triton_reference", "modular_triton_no_dp_ep_ue8m0"):
        modular = reference == "modular_triton_no_dp_ep_ue8m0"
        attributes = {
            "model_execution_version": source_version, "source_input_layout": "contiguous_aligned_16",
            "source_scale_layout": "row_major", "source_scale_ue8m0": True,
            "source_quant_output_dtype": "fp8_e4m3",
            "source_moe_implementation": "modular_triton_no_dp_ep" if modular else "fused_experts_impl",
            "routed_weight_dtype": attributes["routed_weight_dtype"], "source_weight_block_shape": (128, 128),
            "source_quantization_emulation": False, "source_per_channel_quant": False,
            "source_activation": "silu", "source_apply_router_weight_on_input": False, "source_bias": "none",
            "source_has_expert_map": False, "expert_parallel_size": attributes["expert_parallel_size"],
            "source_router_state": "prepared_topk_weights_and_ids", "source_moe_config": "bundled_or_default",
            "source_batch_invariant": False, "source_topk_id_dtype": "int32",
            "tensor_iterator_source": "pytorch_2_13_sm90",
        }
        if modular:
            attributes.update(source_lora="none", source_defer_input_quant=False, source_fused_output_alias="same_tensor")
    elif reference is not None:
        raise ValueError(f"unknown prepared expert reference {reference!r}")
    variant = "marlin_routed_experts" if "source_weight_type" in attributes else "routed_experts"
    return select_workload_source_launch_recipe(hardware.hardware_id, shape, dtype, variant, attributes, hardware)


def _is_grouped_bf16_expert_math(spec):
    return (spec.kind is KernelType.FUSED_MOE and spec.variant == "routed_experts"
            and spec.launch is None and spec.dtype == "bf16"
            and "mathematical_program" in spec.attributes
            and spec.attributes["mathematical_program"] == "unquantized_bf16_grouped_swiglu_v1")


def _prepared_bf16_expert_gap(spec, hardware):
    """Match the prepared recipe and explain each incompatible operand."""
    if (hardware.prepared_moe_operand_resources is None
            or not hardware.supports_source_contract("vllm_unquantized_prepared_expert_source_recipe")):
        return f"{hardware.hardware_id} has no device-bound prepared BF16 expert recipe"
    domain = hardware.prepared_moe_operand_resources["domain"]
    attrs = spec.attributes
    if domain["expert_parallel_size"] != 2:
        raise ValueError("prepared BF16 EP2 recipe requires a matching two-owner operand domain")
    mismatches = []
    if not domain["minimum_tokens"] <= spec.shape["tokens"] <= domain["maximum_tokens"]:
        mismatches.append(f"tokens={spec.shape['tokens']} (expected {domain['minimum_tokens']}..{domain['maximum_tokens']})")
    for name, actual, required in (
            ("expert_parallel_size", attrs["expert_parallel_size"], domain["expert_parallel_size"]),
            ("local_experts", len(attrs["owned_experts"]), domain["local_experts"]),
            ("routed_scaling_factor", attrs["routed_scaling_factor"], 1.0),
            *((name, spec.shape[name], domain[name]) for name in ("experts", "topk", "hidden", "intermediate"))):
        if actual != required:
            mismatches.append(f"{name}={actual} (expected {required})")
    return ", ".join(mismatches)


def _has_prepared_bf16_expert_reference(spec, hardware):
    if "bf16_expert_model" in spec.attributes and (
            hardware.hardware_id != "nvidia_h200" or hardware.prepared_moe_operand_resources is None):
        raise ValueError("folded BF16 expert reference requires the declared H200 operand resources")
    if not _is_grouped_bf16_expert_math(spec):
        return False
    supported = not _prepared_bf16_expert_gap(spec, hardware)
    if "bf16_expert_model" in spec.attributes and (
            not supported or "qwen_ep2_compiler_classes" not in hardware.prepared_moe_operand_resources):
        raise ValueError("folded BF16 expert reference lies outside its bound compiler and operand domain")
    return supported


def select_prepared_bf16_expert_stages(spec, hardware):
    """Build the ordered analytical EP2 recipe over the caller's routed operands."""
    from astermind.engine.compute.uni3sim.src.kernel.fused_moe_physical_specs import build_fused_moe_physical_specs

    if not _has_prepared_bf16_expert_reference(spec, hardware):
        return ()
    attributes = {name: spec.attributes[name] for name in (
        "tokens_per_expert", "local_tokens_per_expert", "expert_parallel_size", "expert_rank",
        "owned_experts", "expert_weight_tile_rows")}
    if "source_valid_tokens" in spec.attributes:
        attributes["source_valid_tokens"] = spec.attributes["source_valid_tokens"]
    selection = {**attributes, "launch_strategy": "heuristic", "model_execution_version": "vllm_0_30_0",
        "source_moe_config": "bundled_or_default", "source_routing": "softmax", "source_batch_invariant": False,
        "source_has_expert_map": True, "source_input_layout": "contiguous_aligned_16", "source_topk_id_dtype": "int32",
        "source_router_state": "prepared_topk_weights_and_ids", "tensor_iterator_source": "pytorch_2_13_sm90",
        "routed_weight_dtype": "bf16", "routing_input_dtype": "bf16", "routing_weight_dtype": "fp32"}
    if "bf16_expert_model" in spec.attributes:
        selection.update(bf16_expert_model=spec.attributes["bf16_expert_model"],
                         source_component="symbolic_unquantized_experts", weight_group_size=spec.attributes["weight_group_size"],
                         source_moe_implementation="modular_triton")
    if "graph_runtime_mode" in spec.attributes:
        attributes.update(derived_graph_token_attributes(spec, spec.attributes["model_input_shape"]))
    children = build_fused_moe_physical_specs(hardware_id=hardware.hardware_id, shape=spec.shape, dtype=spec.dtype,
        prediction_attributes=attributes, selection_attributes=selection, hardware=hardware)
    stages = []
    for child in children:
        role = child.variant
        if role == "elementwise":
            if child.launch.algorithm == "pytorch_2_13_sm90_int32_to_int64":
                role = "expert_ids_long"
            elif child.launch.algorithm == "pytorch_2_13_sm90_fill_bf16":
                role = "moe_zero_output"
            else:
                raise NotImplementedError("prepared BF16 reference has an unknown elementwise source stage")
        elif role == "gather":
            if child.launch.algorithm != "pytorch_2_13_sm90_int32_vector_index":
                raise NotImplementedError("prepared BF16 reference has an unknown gather source stage")
            role = "expert_map_lookup"
        stages.append((role, child))
    if len({role for role, _ in stages}) != len(stages):
        raise ValueError("prepared expert source stages must have unique roles")
    return tuple(stages)


def select_source_submissions(request: KernelRequest, hardware):
    """Select source-stage geometry from typed operands and validated runtime facts."""
    shape = request.shape if request.execution_shape is None else request.execution_shape
    return select_workload_source_launch_recipe(hardware.hardware_id, shape, request.dtype,
        request.variant, request.deployment, hardware)


def fused_moe_requires_expert_order(request: KernelRequest, hardware) -> bool:
    """Expose whether a selected recipe reads the ordered expert histogram."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe import ROUTING_ORDER_SENSITIVE_RECIPE_VARIANTS

    if request.kind is not KernelType.FUSED_MOE or request.variant != "routed_experts":
        raise ValueError("Expert order query requires routed expert semantics")
    recipe = select_fused_moe_recipe(hardware.hardware_id, request.shape, hardware, request.deployment)
    return not ROUTING_ORDER_SENSITIVE_RECIPE_VARIANTS.isdisjoint(recipe)


def select_kimi_marlin_spec(request: KernelRequest, hardware):
    """Select the ordered Marlin helper and compiled matrix submissions."""
    if not _is_kimi_marlin(request):
        raise ValueError("Kimi Marlin selection requires grouped MXFP4 expert semantics")
    shape, dtype, attrs = request.shape, request.dtype, request.attributes
    hardware_id = hardware.hardware_id
    if attrs["expert_parallel_size"] > 1:
        if (request.deployment != {"model_execution_version": "vllm_0_30_0",
                "source_component": "vllm_0_30_kimi_k3_marlin_experts", "expert_placement_strategy": "linear"}
                or request.execution_shape is not None or "modular_marlin_source" in attrs):
            raise ValueError("K3 EP requires its unpadded vLLM 0.30 Standard Marlin caller and linear expert map")
        launches, source = mapped_kimi_marlin_launches(shape, dtype, attrs, hardware)
        return KernelSpec(request.kind, hardware_id, shape, dtype, request.variant,
            source_launches=launches, attributes={**attrs, "modular_marlin_source": source},
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    select = source_launch_function(hardware_id, "select_k3_marlin_auxiliary_launches")
    launches = select(shape, dtype, attrs, hardware)
    if "marlin_matrix_reference" in attrs:
        matrices = source_launch_function(hardware_id, "select_compiled_mxfp4_expert_matrices")
        w13, w2 = matrices(shape, dtype, attrs, hardware)
        launches = (*launches[:-2], ("w13", w13), launches[-2], ("weighted_w2", w2), launches[-1])
    return KernelSpec(request.kind, hardware_id, shape, dtype, request.variant,
        source_launches=launches, attributes=attrs, execution_support="unsupported",
        unsupported_reason="launch_selector_unavailable")


def _with_fused_moe_input_quant_specs(
        specs: tuple[KernelSpec, ...], hardware_id: str, hardware,
        ) -> tuple[KernelSpec, ...]:
    """Insert the activation quantiser launched before each fused-MoE GEMM."""

    result = []
    for spec in specs:
        if spec.kind is KernelType.FUSED_MOE and spec.variant in ("w1", "w2"):
            tokens = spec.shape["tokens"]
            if spec.variant == "w1":
                element_count = tokens * spec.shape["hidden"]
            else:
                # A fused shared expert is one more routed column per token.
                kernel_topk = spec.shape["topk"] + (
                    spec.attributes["fused_shared_experts"]
                    if "fused_shared_experts" in spec.attributes else 0)
                element_count = (
                    tokens * kernel_topk * spec.shape["intermediate"])
            quant_launch = select_fused_moe_input_quant_launch(
                hardware_id, spec.launch, element_count, hardware)
            if quant_launch is not None:
                shape = {"element_count": element_count}
                result.append(KernelSpec(
                    kind=KernelType.VECTOR,
                    hardware_id=hardware_id,
                    shape=shape,
                    dtype=spec.dtype,
                    variant=quant_launch.execution_variant,
                    launch=quant_launch,
                    attributes={
                        "group_size": PER_TOKEN_GROUP_QUANT_GROUP_SIZE,
                        **derived_graph_token_attributes(spec, shape),
                    },
                ))
        result.append(spec)
    return tuple(result)



_MHC_REQUESTS = ("mhc_pre", "mhc_post_pre", "mhc_post", "hc_head")


def _select_mhc_stages(request: KernelRequest, hardware):
    if request.kind is not KernelType.VECTOR or request.variant not in _MHC_REQUESTS:
        raise ValueError("mHC launch selection requires a logical mHC request")
    physical_shape = request.shape if request.execution_shape is None else request.execution_shape
    return select_mhc_stage_launches(hardware.hardware_id, physical_shape, request.dtype,
        request.variant, request.deployment, hardware)


def mhc_workspace_splits(request: KernelRequest, hardware) -> int:
    """Return the source scratch extent required by the caller's mHC buffers."""
    return _select_mhc_stages(request, hardware)[-1][1]["n_splits"]


def select_mhc_specs(request: KernelRequest, hardware):
    """Select the source-defined mHC provider and its ordered launch stages."""
    stages = _select_mhc_stages(request, hardware)
    specs = []
    for variant, shape, launch in stages:
        prediction_shape = dict(shape)
        attributes = dict(request.attributes)
        if "model_input_shape" in attributes:
            logical = attributes["graph_logical_tokens"]
            physical = attributes["graph_model_input_tokens"]
            attributes["model_input_shape"] = dict(shape)
            for name in ("rows", "seq_len", "tok", "element_count"):
                if name in shape:
                    ratio, remainder = divmod(shape[name], physical)
                    if remainder:
                        raise ValueError(f"mHC stage {variant} has a nonintegral graph-token extent")
                    prediction_shape[name] = ratio * logical
        deepgemm = launch is not None and launch.algorithm == "vllm_0_30_sm90_deepgemm_tf32_hc_prenorm"
        if ("delayed_pre_mix" in request.deployment and not deepgemm) or ("mathematical_program" in request.deployment
                and request.deployment["mathematical_program"] == "v41_mhc_stage_v1"):
            attributes["v41_tilelang_stage"] = True
        elif (variant in ("mhc_post", "mhc_post_prenorm", "mhc_pre_norm") and request.variant == "mhc_post_pre"
                and "source_component" in request.deployment
                and request.deployment["source_component"] == "vllm_0_30_symbolic_mhc"):
            attributes["v4_tilelang_stage"] = True
        if "delayed_pre_mix" in request.deployment:
            if variant == "mhc_pre_norm":
                attributes["delayed_pre_mix"] = request.deployment["delayed_pre_mix"]
            if variant == "mhc_prenorm_broadcast" and not deepgemm:
                attributes["v41_delayed_projection"] = True
        if variant in ("mhc_prenorm", "mhc_prenorm_broadcast"):
            if "delayed_pre_mix" in request.deployment:
                attributes["delayed_pre_mix"] = request.deployment["delayed_pre_mix"]
            attributes["source_prenorm_backend"] = (
                "deep_gemm" if deepgemm else
                "tilelang" if launch is not None
                    and launch.algorithm.startswith("vllm_0_30_sm90_mhc_tilelang_prenorm_m") else
                "deep_gemm" if variant == "mhc_prenorm_broadcast" else
                "tilelang" if "source_use_deep_gemm" in request.deployment
                    and request.deployment["source_use_deep_gemm"] is False else None)
        specs.append(KernelSpec(
            KernelType.VECTOR, hardware.hardware_id, prediction_shape,
            dtype=request.dtype, variant=variant, launch=launch,
            attributes=attributes,
            execution_support="unsupported" if launch is None else "supported",
            unsupported_reason="launch_selector_unavailable" if launch is None else None))
    return tuple(specs)


def _is_mxfp8_weight_request(request):
    attributes = request.attributes
    return (request.kind is KernelType.GEMM and request.variant in ("gemm", "batched_gemm")
            and request.dtype == "bf16" and "weight_dtype" in attributes and attributes["weight_dtype"] == "fp8"
            and "weight_group_size" in attributes and attributes["weight_group_size"] == 32)


def select_mxfp8_gemm_specs(request: KernelRequest, hardware):
    """Select the declared group32 projection's provider and real M partitions."""
    if not _is_mxfp8_weight_request(request):
        raise ValueError("MXFP8 GEMM requires BF16 compute and group32 FP8 weights")
    if "source_marlin_w8a16" in request.deployment and not hardware.is_specification_projection:
        if request.deployment["source_marlin_w8a16"] is not True or request.variant != "gemm":
            raise ValueError("W8A16 Marlin source requires an ordinary matrix projection")
        selector = source_launch_function(hardware.hardware_id, "select_mxfp8_marlin_source_launches")
        return tuple(KernelSpec(KernelType.GEMM, hardware.hardware_id,
            shape={**request.shape, "m": rows}, dtype="bf16", variant="gemm",
            attributes={"output_dtype": "bf16", "weight_dtype": "fp8", "weight_group_size": 32,
                        "scale_dtype": "ue8m0", "source_marlin_w8a16": True},
            launch=launch) for rows, launch in selector(request.shape, hardware))
    attributes = {"mathematical_program": "mxfp8_group32_ue8m0_v1",
                  "weight_group_size": 32, "scale_dtype": "ue8m0"}
    if request.variant == "batched_gemm":
        attributes.update({name: request.attributes[name] for name in (
            "batch_layout", "a_batch_stride_elements", "b_batch_stride_elements",
            "c_batch_stride_elements", "weight_dtype")})
        if (hardware.is_aggregate_gpu_projection and "source_component" in request.deployment
                and request.deployment["source_component"] == "vllm_0_30_symbolic_v4_grouped_output"):
            attributes["prepared_input"] = "fp8_group128_fp32_scales"
    return (select_kernel_spec(replace(request, attributes=attributes), hardware),)



def select_sparse_attention_spec(request: KernelRequest, hardware):
    """Resolve source head backing, index remap, page metadata and sparse main."""
    attributes = dict(request.attributes)
    if (request.variant.startswith("dsa_")
            and "source_component" in attributes
            and attributes["source_component"] == "vllm_0_30_flashmla_sparse_bf16"
            and hardware.supports_source_contract("vllm_0_30_symbolic_dsa_sparse")):
        attributes = torch213_wrapper_attributes(hardware.hardware_id, attributes)
        attributes["sparse_tile_model"] = "flashmla_sm90_bf16_source"
    if "packed_sparse_program" in attributes:
        selector = source_launch_function(hardware.hardware_id, "select_packed_glm_sparse_recipe")
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, request.variant,
            attributes=attributes, source_launches=selector(request.shape, request.dtype, request.variant, attributes, hardware),
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    if request.variant.startswith("dsa_") or _declares_mathematical_source(request.kind, request.variant, attributes):
        launches = (select_bf16_sparse_tile_recipe(
            hardware.hardware_id, request.shape, request.dtype, request.variant, attributes, hardware)
            if "sparse_tile_model" in attributes else None)
        return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, request.variant,
            attributes=attributes, source_launches=launches, execution_support="unsupported",
            unsupported_reason="launch_selector_unavailable")
    if request.shape["compressed_state_bytes"] == 528:
        attributes["mathematical_program"] = "dsv4_sparse_softmax_flops_bytes_v1"
    elif request.variant == "dsv4_sparse_decode":
        execution_shape = request.shape if request.execution_shape is None else request.execution_shape
        attributes["split_counts"] = select_dsv4_decode_split_counts(
            hardware.hardware_id, execution_shape, None, request.variant, attributes, hardware)
    return _select_single_kernel_spec(replace(request, attributes=attributes,
        deployment={**attributes, **request.deployment}), hardware)


def _v41_indexer_windows(request, width):
    """Partition score and candidate submissions together, in vLLM source order."""
    attrs = request.deployment
    if "v41_prefill_chunk" in request.attributes:
        raise ValueError("V4.1 scoring and candidate requests must describe the original batch")
    if type(width) is not int or width < 0:
        raise ValueError("V4.1 scores require a nonnegative integer extent")
    if request.variant != "dsv4_indexer_prefill" or "v41_prefill_max_model_len" not in attrs:
        yield request, width
        return
    ratio, limit = request.shape["compress_ratio"], attrs["v41_prefill_max_model_len"]
    queries, lengths = tuple(attrs["q_lens"]), tuple(attrs["kv_lens"])
    chunks = v41_prefill_chunks(queries, lengths, ratio, limit)
    if (width != sum(kv // ratio for kv in lengths) or attrs["request_phases"] != ("prefill",) * len(queries)
            or "candidate_mode" in attrs and (type(attrs["candidate_width"]) is not int
                or attrs["candidate_width"] != width)
            or "v41_logits_width" in attrs and attrs["v41_logits_width"] != width):
        raise ValueError("V4.1 prefill requires the complete packed logits and candidate extent")
    if len(chunks) == 1:
        yield request, width
        return
    for ordinal, (first, end, packed, _) in enumerate(chunks):
        rows, contexts = v41_prefill_rows(queries, lengths, first, end)
        view = {"q_lens": rows, "kv_lens": contexts, "request_phases": ("prefill",) * len(rows)}
        deployment = {**attrs, **view, "v41_logits_width": packed}
        if "candidate_mode" in attrs:
            deployment["candidate_width"] = packed
        shape = {**request.shape, "batch": len(rows), "q_len": max(rows), "kv_len": max(contexts)}
        if "topk_capacity" in request.attributes:
            shape["topk"] = min(request.attributes["topk_capacity"], max(contexts) // ratio)
        # A slice of a long query sees fewer causal keys than the gathered
        # workspace holds. Retain the original lengths to verify both views.
        yield replace(request, shape=shape, deployment=deployment, attributes={**request.attributes,
            **view, "v41_prefill_chunk": (queries, lengths, limit, ordinal)}), packed


def select_v41_candidate_specs(request: KernelRequest, hardware):
    if request.kind is not KernelType.SPARSE_ATTN_INDEXER or request.variant not in _V4_INDEXER_VARIANTS:
        raise ValueError("candidate stage selection requires V4 indexer semantics")
    if "candidate_mode" not in request.deployment:
        return ()
    return tuple(stage for part, _ in _v41_indexer_windows(request, request.deployment["candidate_width"])
                 for stage in _v41_candidate_window(part, hardware))


def _v41_candidate_window(request, hardware):
    """Submissions between completed logits and the indexer's row-top-k.

    vLLM skips both candidate functions on a locally empty prefill.
    The writer and mask share bounds and retain at most 2048 blocks per row.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_sparse import v41_candidate_coverage

    if "candidate_mode" not in request.deployment:
        return ()
    attrs = request.deployment
    phase = {"dsv4_indexer_decode": "decode", "dsv4_indexer_prefill": "prefill"}[request.variant]
    queries, lengths = attrs["q_lens"], attrs["kv_lens"]
    if (len(queries) != len(lengths) or not queries or attrs["request_phases"] != (phase,) * len(queries)
            or any(type(q) is not int or type(kv) is not int or q < 1 or kv < q for q, kv in zip(queries, lengths))):
        raise ValueError("candidate bounds disagree with indexer phase and request lengths")
    ratio = request.shape["compress_ratio"]
    rows, width = sum(queries), attrs["candidate_width"]
    if ratio not in (1, 2) or type(width) is not int or width < 0 or attrs["candidate_output_columns"] != 2048:
        raise ValueError("candidate selection requires compressed C1/C2 rows and 2048 output columns")
    if (phase == "prefill" and "v41_prefill_chunk" not in request.attributes
            and width != sum(kv // ratio for kv in lengths)):
        raise ValueError("candidate prefill logits must span the packed KV rows")
    if width == 0:
        return ()
    if phase == "decode" and any(q != 1 or kv // ratio > width for q, kv in zip(queries, lengths)):
        raise NotImplementedError("candidate decode requires native one-token rows within its configured logits width")
    visible, live_blocks, marked = v41_candidate_coverage(queries, lengths, ratio, attrs["candidate_output_columns"])
    mode = attrs["candidate_mode"]
    if mode == "write":
        stages = ("block_max", "select_radix_reference", *(("order_reference",) if width > 8 else ()), "store")
    elif mode == "mask":
        stages = ("flags", "mask")
    else:
        raise ValueError("unknown candidate mode")
    shape = {"element_count": rows * width, "dtype_bytes": 4}
    select = source_launch_function(hardware.hardware_id, "select_vllm030_vector_stage")
    result = []
    for stage in stages:
        fields = {"operation": "unary", "reads": 1, "writes": 1, "candidate_stage": stage,
            "candidate_mode": mode, "candidate_width": width, "candidate_rows": rows, "candidate_output_columns": 2048,
            "candidate_visible_scores": visible, "candidate_visible_blocks": live_blocks,
            "candidate_marked_blocks": marked, "candidate_has_starts": phase == "prefill"}
        result.append(KernelSpec(KernelType.VECTOR, hardware.hardware_id, shape, dtype="fp32", variant="elementwise",
            attributes=fields, launch=select(shape, "fp32", "elementwise", fields, hardware)))
    return tuple(result)


def select_v41_scored_indexer_specs(request: KernelRequest, hardware, *, clear_rows: int):
    """Resolve the clear, score, candidate and selection launches in submission order."""
    if request.kind is not KernelType.SPARSE_ATTN_INDEXER or request.variant not in _V4_INDEXER_VARIANTS:
        raise ValueError("scored indexer selection requires V4 indexer semantics")
    if type(clear_rows) is not int or clear_rows < 0:
        raise ValueError("cleared TopK rows must be a nonnegative integer")
    topk = request.attributes["topk_capacity"]

    def sentinel_fill(count):
        shape = {"element_count": count * topk, "dtype_bytes": 4}
        select = source_launch_function(hardware.hardware_id, "select_torch213_fill_launch")
        launch = select(shape, "int32", {"tensor_iterator_source": "pytorch_2_13_sm90",
            "source_input_layout": "contiguous"}, hardware)
        return KernelSpec(KernelType.VECTOR, hardware.hardware_id, shape, "int32", "elementwise",
            launch=replace(launch, execution_variant="elementwise"),
            attributes={"operation": "fill", "reads": 0, "writes": 1})

    if "v41_prefill_max_model_len" in request.attributes:
        if request.attributes["v41_prefill_max_model_len"] != request.deployment["v41_prefill_max_model_len"]:
            raise ValueError("V4.1 prefill context limit disagrees with its deployment")
        request = replace(request, attributes={k: v for k, v in request.attributes.items()
                                             if k != "v41_prefill_max_model_len"})
    if "v41_prefill_max_model_len" in request.deployment and any(
            tuple(request.attributes[key]) != tuple(request.deployment[key])
            for key in ("q_lens", "kv_lens", "request_phases")):
        raise ValueError("V4.1 prefill request rows disagree with the scoring deployment")
    if "v41_prefill_max_model_len" in request.deployment:
        q, kv = request.attributes["q_lens"], request.attributes["kv_lens"]
        if (request.variant != "dsv4_indexer_prefill" or not q or not kv
                or (request.shape["batch"], request.shape["q_len"], request.shape["kv_len"]) != (len(q), max(q), max(kv))
                or request.shape["topk"] != min(topk, max(kv) // request.shape["compress_ratio"])):
            raise ValueError("V4.1 prefill shape disagrees with the original batch")
    result = [sentinel_fill(clear_rows)] if clear_rows else []
    for part, width in _v41_indexer_windows(request, request.deployment["v41_logits_width"]):
        if part.variant == "dsv4_indexer_prefill" and width == 0:
            result.append(sentinel_fill(sum(part.attributes["q_lens"])))
            continue
        score_attrs = {**part.attributes, "v41_indexer_stage": "score_inputs_and_logits", "v41_logits_width": width}
        result.append(select_kernel_spec(replace(part, attributes=score_attrs), hardware))
        result.extend(_v41_candidate_window(part, hardware))
        result.append(select_kernel_spec(replace(part,
            attributes={**score_attrs, "v41_indexer_stage": "row_topk"}), hardware))
    return tuple(result)


def select_sparse_indexer_spec(request: KernelRequest, hardware):
    """Normalize the indexer source budget and bind its actual submissions."""
    variant = request.variant
    attributes = dict(request.attributes)
    launches = None
    if variant in _V4_INDEXER_VARIANTS and "v41_indexer_stage" in attributes:
        selectors = {"score_inputs_and_logits": "select_v41_logits_recipe",
                     "row_topk": "select_v41_row_topk_recipe"}
        stage = attributes["v41_indexer_stage"]
        if stage not in selectors:
            raise ValueError(f"unknown V4.1 indexer stage {stage!r}")
        select = source_launch_function(hardware.hardware_id, selectors[stage])
        launches = select(request.shape, attributes, hardware)
    elif variant in _DSA_INDEXER_VARIANTS:
        if ("source_cost_model" in attributes
                and attributes["source_cost_model"] == "vllm_0_30_bounded_stage_roofline_v1"):
            launches = _select_bounded_indexer_recipe(request, attributes, hardware)
    elif not (variant in _V4_INDEXER_VARIANTS
            and hardware.supports_source_contract("multistage_attention_indexer_unbound_source_math")):
        return _select_single_kernel_spec(request, hardware)
    return KernelSpec(request.kind, hardware.hardware_id, request.shape, request.dtype, variant,
        attributes=attributes, source_launches=launches, execution_support="unsupported",
        unsupported_reason="launch_selector_unavailable")


def _select_bounded_indexer_recipe(request, attributes, hardware):
    budget = attributes["source_sm_budget"]
    sms = hardware.num_compute_units
    if budget == "h200_132_sm_declared_v1":
        if sms != 132:
            if (hardware.sensitivity_parameter != "sm_count"
                    or hardware.sensitivity_baseline.num_compute_units != 132):
                raise NotImplementedError("declared DSA SM budget applies only to H200 132-SM HWSpec")
            attributes["source_sm_budget"] = "actual_hwspec_num_compute_units"
    elif budget != "actual_hwspec_num_compute_units":
        raise ValueError("DSA source SM budget must be actual HWSpec or the declared H200 132-SM domain")
    else:
        if "source_num_sms" in attributes and (type(attributes["source_num_sms"]) is not int
                or attributes["source_num_sms"] != sms):
            raise ValueError("DSA source SM budget must match this HWSpec")
        if "source_schedule_shape" in attributes:
            shape = attributes["source_schedule_shape"]
            if (not isinstance(shape, (tuple, list)) or any(type(n) is not int for n in shape)
                    or tuple(shape) != (sms + 1, 2)):
                raise ValueError("DSA schedule must match this HWSpec's SM budget")
    attributes["source_num_sms"] = sms
    attributes["source_schedule_shape"] = (sms + 1, 2)
    component = "vllm_0_30_sparse_attn_indexer"
    deployment = request.deployment
    # Both callers prepare Q1 rows before launching the same paged FP8
    # scorer. Verify the original query extents before binding that recipe.
    program = deployment["source_decode_metadata_program"] if "source_decode_metadata_program" in deployment else None
    kimi = program == "vllm_0_30_sm90_k31_prepared_q1_decode"
    prepared_flattened_decode = kimi or program == "vllm_0_30_sm90_k5_prepared_q1_decode"
    if prepared_flattened_decode:
        logical = tuple(zip(deployment["source_logical_q_lens"], deployment["source_logical_kv_lens"],
            deployment["source_logical_request_phases"], strict=True))
        if kimi:
            depth = deployment["source_configured_num_spec"]
            if (hardware.hardware_id != "nvidia_h200" or deployment["source_component"] != "kimi_k31_indexer"
                    or attributes["source_topk_clear_state"] != "upstream_k31_key_norm_quant_insert_ready"
                    or type(depth) is not int or not 1 <= depth <= 127 or depth + 1 in (2, 4)):
                raise ValueError("prepared K3.1 indexer requires uniform flattened SM90 verification")
            maximum = depth + 1
        else:
            if deployment["source_component"] != "vllm_0_30_symbolic_dsa_indexer":
                raise ValueError("prepared GLM indexer requires its real depth-five query extents")
            maximum = 6
        if (any(type(q) is not int or type(kv) is not int or not 0 < q <= kv
                    or phase not in ("decode", "prefill") or (phase == "decode" and q > maximum)
                    for q, kv, phase in logical)
                or not any(phase == "decode" and q > 1 for q, _, phase in logical)):
            raise ValueError("prepared K3.1 indexer has invalid query extents" if kimi else
                             "prepared GLM indexer requires its real depth-five query extents")
        if kimi:
            # IndexerMetadataBuilder flattens only the decode prefix. The
            # first longer query starts the original packed prefill suffix.
            count = sum(phase == "decode" for _, _, phase in logical)
            mixed = count < len(logical)
            if (request.variant != ("dsa_indexer_mixed" if mixed else "dsa_indexer_decode")
                    or any(phase != "decode" for _, _, phase in logical[:count])
                    or len({q for q, _, _ in logical[:count]}) != 1
                    or mixed and logical[count][0] <= maximum):
                raise ValueError("prepared K3.1 indexer requires uniform verification before prefill")
        projected = tuple(row for q, kv, phase in logical for row in (
            tuple((1, context, phase) for context in range(kv - q + 1, kv + 1))
            if phase == "decode" else ((q, kv, phase),)))
        if projected != tuple(zip(attributes["q_lens"], attributes["kv_lens"],
                attributes["request_phases"], strict=True)):
            raise ValueError("prepared K3.1 indexer contexts disagree with the source query rows" if kimi else
                             "prepared GLM indexer contexts disagree with the source query rows")
    prepared = (attributes["mathematical_program"] != "dsa_weighted_relu_specdecode_v1"
        and ("source_decode_metadata_program" not in deployment or prepared_flattened_decode)
        and (("source_component" in deployment and deployment["source_component"] in (
                "vllm_0_30_symbolic_dsa_indexer", "kimi_k31_indexer"))
             or ("source_component" in attributes and attributes["source_component"] == component)))
    has_decode = request.variant in ("dsa_indexer_decode", "dsa_indexer_mixed")
    if not (prepared or has_decode):
        return None
    recipe = select_bounded_dsa_indexer_recipe(hardware.hardware_id, request.variant, request.shape,
        {**attributes, "source_component": component}, hardware)
    if has_decode:
        route = dsa_decode_topk_source_route(hardware.hardware_id, recipe)
        attributes["source_topk_route"] = route
        attributes["source_topk_cluster_size"] = route["cluster"]
    if not prepared:
        return None
    attributes["source_component"] = component
    return recipe


def select_kda_specs(request: KernelRequest, hardware) -> tuple[KernelSpec, ...]:
    """Select a KDA stage, an ordered source recipe, or a proven no-op copy."""
    if not _is_kda(request):
        raise ValueError("KDA selection requires a KDA vector request")
    kind, variant, shape, dtype = request.kind, request.variant, request.shape, request.dtype
    hardware_id = hardware.hardware_id
    attributes = dict(request.attributes)
    deployment = request.deployment
    if variant == _KDA_DECODE_VARIANT and "spec_depth" in attributes:
        if (request.execution_shape is not None and request.execution_shape != shape
                or any(k in deployment and deployment[k] != v for k, v in attributes.items())):
            raise ValueError("K3 verification requires identical live rows and state metadata at deployment")
        fixed = {"source_component": "vllm_0_30_kimi_k3_spec_decode", "model_execution_version": "vllm_0_30_0",
                 "source_checkpoint_state": "disabled", "source_graph_padding": "none", "source_conv_state_layout": "SD"}
        if (any(key in deployment and deployment[key] != value for key, value in fixed.items())
                or "source_recoverssm" in deployment and deployment["source_recoverssm"] is not False):
            raise ValueError("K3 verification requires the private vLLM 0.30 state-column deployment")
    if (hardware.is_specification_projection and (variant in _KDA_CHUNK_VARIANTS
            and not _is_kda_chunk_source(kind, variant, attributes)
            or variant == _KDA_DECODE_VARIANT and attributes["stage"] != "output_copy")):
        logical = {k: v for k, v in attributes.items() if k not in ("k31_kda_reference", "source_component")}
        return (KernelSpec(kind, hardware_id, shape, dtype, variant, attributes=logical,
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable"),)
    if _is_kda_chunk_source(kind, variant, attributes):
        select = source_launch_function(hardware_id, "select_kda_chunk_stage_launch")
        launch = select(shape, dtype, variant, attributes, hardware)
        return (KernelSpec(kind, hardware_id, shape, dtype, variant, attributes=attributes,
            launch=launch, execution_support="unsupported", unsupported_reason="typed_service_unavailable"),)

    if "k31_kda_reference" in attributes:
        select = source_launch_function(hardware_id, "select_k31_prepared_kda_launches")
        launches = select(shape, dtype, attributes, hardware)
        return (KernelSpec(kind, hardware_id, shape, dtype, variant, attributes=attributes,
            source_launches=launches, execution_support="unsupported",
            unsupported_reason="launch_selector_unavailable"),)

    if "k31_source_outer" in deployment and deployment["k31_source_outer"] is not True:
        raise ValueError("K3.1 outer KDA stage requires its traced source binding")
    source_requested = ("source_component" in attributes or
        "source_component" in deployment and
        (variant == _KDA_DECODE_VARIANT or "k31_source_outer" in deployment))
    if not source_requested:
        return (KernelSpec(kind, hardware_id, shape, dtype, variant, attributes=attributes,
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable"),)

    if "source_component" not in attributes:
        attributes["source_component"] = deployment["source_component"]
    if "source_component" in deployment and attributes["source_component"] != deployment["source_component"]:
        raise ValueError("KDA operands and deployment source component disagree")
    if attributes["stage"] == "output_copy":
        # Validate all logical operands before reducing the call to a byte transfer.
        KernelSpec(kind, hardware_id, shape, dtype, variant,
            attributes={name: value for name, value in attributes.items() if name != "source_component"},
            execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
        copy_fields = {name: deployment[name] for name in ("source_input_layout", "source_copy_alias")}
        if "tensor_iterator_source" in deployment:
            copy_fields["tensor_iterator_source"] = deployment["tensor_iterator_source"]
        select = source_launch_function(hardware_id, "select_kda_output_copy_transfer")
        transfer = select(shape, dtype, {**attributes, **copy_fields}, hardware)
        return () if transfer is None else (KernelSpec(KernelType.MEMCPY, hardware_id, transfer=transfer),)

    launch = select_launch_config(hardware_id, kind, shape, dtype, variant, attributes, hardware)
    return (KernelSpec(kind, hardware_id, shape, dtype, variant, launch=launch, attributes=attributes),)
